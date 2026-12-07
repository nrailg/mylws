# Stream + Event 滑动窗口权重预取

演示如何用独立 H2D CUDA stream（`mv_stream`）、固定槽位 ring buffer（`gpu_slots`）和成对 `CUDAEvent` 实现逐层权重预取与计算重叠（overlap），同时避免像 Diffusers `group_offloading.py` 那样每层调用 `mv_stream.synchronize()` 阻塞 CPU，以及 `record_stream` 在 `compute >> H2D` 时引发的 `reserved` 显存膨胀。

核心同步闭环如下（窗口大小 `window=2`）：

- **`h2d_done[slot]`**：`mv_stream` 拷贝完第 `i` 层权重后 `record`，`compute_stream` 计算前 `wait_event`，在 GPU 侧保证“先搬完、再计算”，不阻塞 CPU。
- **`compute_done[slot]`**：`compute_stream` 算完第 `i` 层后 `record`，`mv_stream` 复用该槽位预取第 `i + window` 层前 `wait_event`，在 GPU 侧保证不覆盖正在被计算读取的旧权重，同时把在途显存严格限制在 `window` 层以内。

> 如果各层权重形状不同、无法复用固定 `gpu_slots` 而改为动态 `w.to(device, non_blocking=True)` 分配，则仅靠 `mv_stream.wait_event` 无法阻止 CPU 提前分配全部层权重；此时需将复用槽位前的 `mv_stream.wait_event(compute_done[slot])` 改为 `compute_done[slot].synchronize()` 作为 CPU 背压。

## 运行

在已安装 CUDA 版本 PyTorch 且有至少一张 NVIDIA GPU 的环境中，从仓库根目录运行：

```bash
python examples/stream_event_prefetch/main.py
```

脚本会依次对照 `serial_offload`、`diffusers_stream_sync`（模拟 Diffusers `group_offloading.py` 的 `mv_stream.synchronize()` + 动态 `.to()` + `record_stream`）、`event_ring_buffer (w=2)` 和全常驻 `resident`，校验输出一致性并打印 5 次中位数耗时、`peak_alloc` 与 `peak_reserved` 显存。

## 实测

2026-12-07 在 Gemini `mpi-1898891166-worker-2` 单张 **NVIDIA RTX PRO 5000 72GB Blackwell** 上实测通过（PyTorch `2.11.0+cu128`，`/opt/venvs/carrot`）。共 16 层 × 128 MiB BF16（总权重 2048 MiB），纯 H2D 约 39.7–39.9 ms（~50 GiB/s），所有方案输出与 `serial_offload` 通过 `torch.testing.assert_close` 核对一致。

### 场景 A：计算 ≈ 搬运（`T=4096`，纯计算 ~36 ms，纯 H2D ~40 ms）

| 方案 | 5 次中位数（ms） | 相对 `serial_offload` 加速 | `peak_alloc`（MiB） | `peak_reserved`（MiB） |
| :--- | ---: | ---: | ---: | ---: |
| `serial_offload` | 75.93 | 1.00× | 328.1 | 340.0 |
| `diffusers_stream_sync` | 42.45 | 1.79× | 456.1 | 596.0 |
| **`event_ring_buffer (w=2)`** | **41.68** | **1.82×** | **456.1** | **468.0** |
| `resident`（上限） | 35.96 | 2.11× | 2248.1 | 2260.0 |

### 场景 B：计算主导（`T=16384`，纯计算 ~145 ms，纯 H2D ~40 ms）

| 方案 | 5 次中位数（ms） | 相对 `serial_offload` 加速 | `peak_alloc`（MiB） | `peak_reserved`（MiB） |
| :--- | ---: | ---: | ---: | ---: |
| `serial_offload` | 180.29 | 1.00× | 904.1 | 916.0 |
| `diffusers_stream_sync` | 149.20 | 1.21× | 1032.1 | **2452.0** |
| **`event_ring_buffer (w=2)`** | **147.42** | **1.22×** | **1032.1** | **1044.0** |
| `resident`（上限） | 144.65 | 1.25× | 2824.1 | 2836.0 |

在 `compute >> H2D` 的场景 B 中，`diffusers_stream_sync` 虽然把 H2D 藏进了计算，但 `mv_stream.synchronize()` 只按 H2D 速度限流，导致被 `record_stream` 标记的已释放权重在算完前无法被 allocator 复用，`peak_reserved` 膨胀到 **2452.0 MiB**；而 `event_ring_buffer (w=2)` 借助固定双缓冲与 `compute_done` 事件背压，在保持 **1.22×**（场景 A **1.82×**）overlap 加速的同时，将 `peak_reserved` 压到 **1044.0 MiB**（降低 57%）。
