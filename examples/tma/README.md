# 1D TMA double buffer

[main.cu](main.cu) 用连续的 FP32 数组演示如何在计算当前 tile 时预取下一个 tile。1D copy 只需要地址和字节数，无需 `CUtensorMap`。

## 运行

在仓库根目录使用支持 SM90 的 NVIDIA GPU、CUDA Toolkit 13.0 和兼容的 driver 运行。其他架构需按 GPU 调整编译目标。

```bash
nvcc -O3 -std=c++17 -arch=sm_90 examples/tma/main.cu -o /tmp/mylws_tma
cuobjdump -sass /tmp/mylws_tma | grep -E 'Function :|UBLKCP'
/tmp/mylws_tma
```

在 H20 上，两个 kernel 都应看到 `UBLKCP.S.G`。每行 `PASS` 表示 single buffer 和 double buffer 的输出逐元素相等。该检查无法发现两个版本共有的计算错误。`speedup` 是 single 耗时除以 double 耗时，大于 1 表示该配置下有加速。

## 对照方式

每个 block 有 128 个线程，顺序处理 64 个 16 KiB tile。线程 0 用 `cuda::memcpy_async` 从 global memory 发起 copy。每个 buffer 有独立的 `cuda::barrier`，copy 的完成由 API 自动登记。全部线程用 `arrive_and_wait()` 等数据就绪，用 `__syncthreads()` 确保读完再复用。

- `tma<1>` 计算完当前 tile 后才加载下一个 tile。
- `tma<2>` 先加载 tile 0。当前 tile 就绪后，立即向另一个 buffer 发起下一次 copy，再调用 `fake_compute`。最后一个 tile 只计算。

两者每个线程都累加 32 个元素，再执行指定轮数的串行 FP32 FMA，将结果带入下一个 tile，最后写回 global memory。0 轮仍包含累加。grid 的 block 数等于 SM 数，便于观察单个 block 内的重叠效果。

## 2026-12-25 实测

NVIDIA H20，78 blocks，输入 78 MiB，nvcc 13.0.88，driver 575.57.08。先测 single，再测 double。每个版本预热 10 次后采集 11 组 CUDA events，每组连续运行 100 次，取各组单次平均耗时的中位数。计时不含数据初始化、H2D、D2H 和结果比较。

| 每线程每 tile 的 FMA 轮数 | single (µs) | double (µs) | 加速比 |
| ---: | ---: | ---: | ---: |
| 0 | 49.12 | 44.51 | 1.104× |
| 64 | 59.74 | 44.67 | 1.337× |
| 128 | 68.91 | 45.87 | 1.502× |
| 256 | 88.87 | 62.67 | 1.418× |
| 512 | 128.21 | 102.94 | 1.245× |

128 轮时收益最大。增加到 512 轮后，两个版本仍相差约 25 µs，但计算耗时占比上升，加速比降至 1.245×。该结果只覆盖上述低并发负载，未验证高 occupancy 或实际模型算子。

远端日志位于 `$MY_DFS/work/mylws/outputs/tma/20261225-123826/benchmark.log`。
