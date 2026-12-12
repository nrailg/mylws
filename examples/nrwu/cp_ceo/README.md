# Qwen3 MoE 的 Ulysses attention 与 CE overlap

这个独立示例从 projection 和 RoPE 之后的 BF16 Q/K/V 开始，不加载模型权重。
在同机两张支持 P2P 的 GPU 上，可以比较三种 CP2 实现。

| 入口 | 输入与输出交换 | 计算 |
| --- | --- | --- |
| [cp.py](cp.py) | NCCL AllToAll | Transformers 的 FA3 varlen，支持反向 |
| [cp_ceo.py](cp_ceo.py) | [CEExchange](ce_exchange.py) 用 Copy Engine 直接搬运 head slice | 按组调用 FA3，支持一阶反向 |
| [cp_tile.py](cp_tile.py) | CE 发送 Q/K/V，SM 将 O 写回 token owner | [单个 TileLang kernel](ulysses_tile.py) 在 CTA 内按需等待，仅 forward |

## 快速验证

从仓库根目录运行。使用 Python 3.12、带 NCCL 的 CUDA PyTorch 和 FA3。
独立测试另需 Transformers 5.16.1、cuda-bindings 13.4.4、TileLang 0.1.12 和 pytest。
FA2 和 SGLang 仅供各自的对照实验使用。无需安装本仓库。

```bash
python -m pytest -q examples/nrwu/cp_ceo
torchrun --standalone --nproc-per-node=2 --module examples.nrwu.cp_ceo.benchmark_ce --impl ce --window-size 512
```

三个测试分别对照未分片 FA3，`benchmark_ce.py` 输出 `Parity OK` 后才开始计时。
CE 使用固定的通信区和递增的 epoch，各 rank 按相同顺序调用并在退出 `with` 前完成反向。
在当前 GPU 上创建 NCCL group 后，可按下面的方式调用。

```python
from examples.nrwu.cp_ceo.cp_ceo import CEUlysses

with CEUlysses(group, local_tokens=q.size(0), q_heads=32, kv_heads=4, head_dim=128, groups=2) as cp:
    out = cp(q, k, v, cu_seqlens, max_seqlen, deterministic=True)
    out.backward(dout)
```

各 rank 等长切分 token，输入 shape 为 `[T/P, H, 128]`，每行的 head 和 D 连续。
`cu_seqlens` 是全局 pack 从 0 到 T 递增的 CUDA int32 前缀和，`max_seqlen` 为最长文档长度。
KV head 数必须是 `P × groups` 的整数倍。CE 实验限 eager，使用创建实例的 stream。
反向调用 FA3 3.0.1 的私有接口 `_flash_attn_backward`。若某个 rank 提前退出，
其余 rank 的设备端 wait 不会自动超时，需由 launcher 一起终止。

2026-12-12 在两张 H20 上独立运行本目录，三个测试通过。CE、TileLang 和 SGLang 的双卡 SWA 512 对照通过。

## NCCL 基线

[benchmark_cp.py](benchmark_cp.py) 在单机上用随机 BF16 Q/K/V 测单层 Ulysses forward。
输入对应 projection 和 RoPE 之后的 tensor，32 个 Q heads、4 个 KV heads、head dim 128。
计时覆盖 Q/K/V AllToAll、FlashAttention varlen、输出 AllToAll 和 layout copy。
不包含模型权重加载、projection、RoPE、backward 或 CE overlap。

### 运行

从仓库根目录用 2 或 4 张 GPU 启动。依赖 PyTorch 的 NCCL backend、CUDA profiler 和对应版本的 FlashAttention。
总 token 数须能被 CP size 整除，单条序列可跨 rank。
默认使用 FA3 和 full causal attention。`--window-size 512` 只在本次运行启用 SWA，窗口包含当前 token。

```bash
for pack in '1023 3073' '32768'; do
    for fa in 3 2; do
        torchrun --standalone --nproc-per-node=2 --module examples.nrwu.cp_ceo.benchmark_cp --fa "$fa" --seq-lengths $pack
        torchrun --standalone --nproc-per-node=2 --module examples.nrwu.cp_ceo.benchmark_cp --fa "$fa" --seq-lengths $pack --window-size 512
    done
done
```

每个 rank 先用完整 pack 在同一 backend 上算参考输出，逐元素核对自己的 token shard。
通过后脚本输出 CP group 的 tokens/s 和 profiler 分项耗时。
参考计算需要临时容纳完整 Q/K/V 和输出。FA3 的梯度对照见[双卡测试](test_cp.py)。

### 测量口径

- 吞吐使用无 profiler 的 wall time。预热 10 次后测 7 轮，每轮连续执行 50 次，轮末同步。
  每轮取最慢 rank 的平均耗时，再取 7 轮中位数。吞吐为完整 pack 的 token 数除以该耗时。
- 另用 CUDA profiler 测 50 次，按 rank 和迭代取均值。GPU 活动时间取 kernel 区间并集，
  不含对齐 rank 的操作和空闲时间。NCCL 占比不能直接当作可隐藏的时间比例。

### 双卡结果

以下各表记录独立示例抽取前的实测数据，单层 attention 耗时不代表完整模型训练吞吐。

2026-12-12，单机 2×H20（NV18），CP2，Python 3.12.8、PyTorch 2.13.0+cu130、CUDA 13.0、
NCCL 2.29.7、FA2 2.8.3、FA3 3.0.1。以下 8 组均通过各自 backend 的输出对照。

| Pack | Attention | Backend | Wall time (ms) | 百万 tokens/s | GPU 活动 (ms) | NCCL 占 GPU 活动 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1023+3073 | Full | FA2 | 1.040 | 3.937 | 0.941 | 14.8% |
| 1023+3073 | Full | FA3 | 1.078 | 3.798 | 0.556 | 23.2% |
| 1023+3073 | SWA 512 | FA2 | 0.973 | 4.209 | 0.469 | 27.5% |
| 1023+3073 | SWA 512 | FA3 | 1.087 | 3.767 | 0.370 | 34.9% |
| 32768 | Full | FA2 | 51.377 | 0.638 | 51.057 | 1.3% |
| 32768 | Full | FA3 | 32.405 | 1.011 | 32.192 | 2.0% |
| 32768 | SWA 512 | FA2 | 3.273 | 10.011 | 3.262 | 18.7% |
| 32768 | SWA 512 | FA3 | 2.621 | 12.500 | 2.603 | 23.4% |

在 32768 tokens 下，FA3 的 full causal 和 SWA 512 吞吐分别为 FA2 的 1.59 倍和 1.25 倍。
在 `1023+3073` 下，FA3 的 GPU 活动时间更短，实际吞吐却低于 FA2。两种口径不能互换。
本次未测 CP4 或完整训练吞吐。

## CE 与 head group

[benchmark_ce.py](benchmark_ce.py) 用同一份 BF16 输入对照上面的 NCCL 路径。单机 CP2，
每个 rank 在完整 pack 上计算 16Q/2KV。单组只调一次 FA3，双组在两个 stream 上各算 8Q/1KV。
每轮轮换次序，wall time 口径同上。另测预热后单次调用的 PyTorch 临时显存峰值，常驻 workspace 单列。
`--trace-dir` 保存单独预排队的 CUDA trace，每卡取 5 次 P2P copy 与 attention kernel 的区间交集均值。
FA3 的 kernel 数包含 varlen 准备工作。交集不能直接换算成 wall time 的节省量。

同一双卡环境，另用 cuda-bindings 13.4.4、Triton 3.7.1、TileLang 0.1.12。
以下命令演示 32768 SWA 512。将 `--seq-lengths` 改为 `1023 3073` 可测短 pack，
去掉 `--window-size 512` 可测 full causal。每组先核对输出，再单独计时。

### SGLang 对照

用 [SGLang 5726ab3](https://github.com/sgl-project/sglang/blob/5726ab3906cd8eb4afdf826631aee36f008b99e7/python/sglang/multimodal_gen/runtime/distributed/device_communicators/ipc_a2a_multi.py#L579)
的 `IpcA2AMultiState.pipelined_attention`，指定 1、2 组，确认实际发送组数。直接调用底层接口，
不走上层自动选择或 NCCL fallback。需要这个版本的源码、CUDA JIT 工具链和同机 GPU P2P。将 `SGLANG_DIR` 指向 SGLang 仓库根目录。

```bash
PYTHONPATH="$SGLANG_DIR/python:$PWD" torchrun --standalone --nproc-per-node=2 --module examples.nrwu.cp_ceo.benchmark_ce --impl sglang --seq-lengths 32768 --window-size 512 --trace-dir outputs/ce-sg
```

对照未分片 FA3 逐元素相同。每轮 50 次，以下为各路径的 wall time（ms）。

| Pack | Attention | NCCL | sg1 | sg2 |
| --- | --- | ---: | ---: | ---: |
| 1023+3073 | Full | 1.068 | 0.583 | 0.856 |
| 1023+3073 | SWA 512 | 1.080 | 0.585 | 0.862 |
| 32768 | Full | 32.187 | 31.559 | 31.314 |
| 32768 | SWA 512 | 2.617 | 1.998 | 1.755 |

在 32768 SWA 512 上，双组比 NCCL 吞吐高 49.1%，比单组高 13.8%。
单组和双组每卡都发送 144 MiB，双组的 copy 与 FA3 交集约 201 μs。
双组还改变了 FA3 的调用次数和 head 数，不能把它与单组的全部差值归因于 overlap。
单卡 IPC pool 为 450 MiB，双组临时峰值 257 MiB，NCCL 临时峰值 544 MiB。

### CE + FA3

使用[本地 CE 实现](cp_ceo.py)，无需 SGLang。
`ce1` 一组，`ce2_wait` 等全部输入交换完成再顺序执行两组 FA3 和输出交换，
`ce2` 按组在不同 stream 上执行。后两者分组、调用次数和通信量相同。
启用 `--backward` 后计时覆盖 forward 和一阶 backward，使用 `deterministic=True`。

```bash
torchrun --standalone --nproc-per-node=2 --module examples.nrwu.cp_ceo.benchmark_ce --impl ce --seq-lengths 32768 --window-size 512 --trace-dir outputs/ce-fwd
torchrun --standalone --nproc-per-node=2 --module examples.nrwu.cp_ceo.benchmark_ce --impl ce --seq-lengths 32768 --window-size 512 --backward --iters 10 --trace-dir outputs/ce-bwd
```

FA3 各路径的 O 与未分片 FA3 逐元素相同，带反向时也逐元素核对 dQ/dK/dV。
下表耗时单位为 ms。每轮 forward 连续测 50 次，前反向合计连续测 10 次。
最后一列是相同分组下打开 overlap 的吞吐变化，按 `ce2_wait / ce2 - 1` 计算。

| Pack | Attention | 计时范围 | NCCL | ce1 | ce2_wait | ce2 | 双组 overlap |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1023+3073 | Full | forward | 1.095 | 0.472 | 0.655 | 0.664 | −1.3% |
| 1023+3073 | SWA 512 | forward | 1.072 | 0.372 | 0.637 | 0.647 | −1.6% |
| 32768 | Full | forward | 32.188 | 31.607 | 31.724 | 31.449 | +0.9% |
| 32768 | SWA 512 | forward | 2.611 | 2.034 | 2.114 | 1.853 | +14.1% |
| 1023+3073 | Full | forward + backward | 2.693 | 1.813 | 2.269 | 2.245 | +1.1% |
| 1023+3073 | SWA 512 | forward + backward | 2.759 | 1.792 | 2.270 | 2.259 | +0.5% |
| 32768 | Full | forward + backward | 113.018 | 111.990 | 113.903 | 111.641 | +2.0% |
| 32768 | SWA 512 | forward + backward | 40.213 | 39.162 | 40.480 | 39.182 | +3.3% |

在 32768 SWA 512 上，`ce2` 相对 NCCL 的 forward 吞吐提高 40.9%，前反向合计提高 2.6%。
两者的差异还包含 layout copy、通信方式和 host 调度。对 `1023+3073`，单组 CE 最快。
在 32768 上每个 rank 的 forward 发送 144 MiB，双组共 8 次 P2P copy，
SWA 的 copy 与 FA3 交集从串行的 0 增至约 173 μs。
每个 CE 实例每卡常驻 288 MiB。`ce2` 的临时峰值为 forward 192 MiB、前反向 742 MiB，
NCCL 对应为 544 和 1031 MiB。计入常驻区后两者的前反向峰值接近。

### CE + TileLang

[TileUlysses](cp_tile.py) 只测 forward，每轮 20 次。
`tile_wait` 先等待全部输入交换完成，`tile` 在 CTA 中按需等待，二者调用同一个 attention kernel。
Q/K/V 仍由 CE 搬运，SM 在 epilogue 直接写回 O。

```bash
torchrun --standalone --nproc-per-node=2 --module examples.nrwu.cp_ceo.benchmark_ce --impl tile --seq-lengths 32768 --window-size 512 --iters 20 --trace-dir outputs/ce-tile
```

两种调度的输出逐元素相同，与未分片 FA3 按 `rtol=0.02, atol=0.005` 对照通过。
另测单 token 文档、跨 rank 的 tile、窗口 127 和相邻文档的 V 含 NaN 时的隔离。
下表为同轮的 ms，最后一列按 `tile_wait / tile - 1` 计算。

| Pack | Attention | NCCL | ce1 | ce2 | tile_wait | tile | CTA 按需等待 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1023+3073 | Full | 1.092 | 0.485 | 0.686 | 0.527 | 0.494 | +6.8% |
| 1023+3073 | SWA 512 | 1.074 | 0.399 | 0.654 | 0.295 | 0.262 | +12.3% |
| 32768 | Full | 32.221 | 31.615 | 31.460 | 31.526 | 31.444 | +0.3% |
| 32768 | SWA 512 | 2.628 | 2.047 | 1.867 | 1.865 | 1.811 | +3.0% |

32768 SWA 512 每卡每次 6 个 P2P copy 共 80 MiB，另有 64 MiB 的 O 由 SM 直接写给 peer。
trace 中每次只有一个 attention kernel，仍有本地 copy。kernel 与 CE 的交集约 90–101 μs，
包含 CTA 轮询。常驻区 288 MiB，临时峰值 128 MiB。
`tile` 比本轮 `ce2` 吞吐高 3.1%。32768 full causal 两者差距小于 0.1%。
