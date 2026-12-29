# myfa varlen 在 H20 上的吞吐

2026-12-29，单张 H20，BF16 GQA，32 个 Q heads、4 个 KV heads、head_dim 128。Q 和 K 共用 `cu_seqlens`，关闭 sinks。只测[单层 attention](myfa_varlen_sw_sinks.py)。

**FA3 = 100%**。每格是同组 FA3 耗时 ÷ myfa 耗时 × 100%。最后一行对 16 组等权取几何平均。合计列单独计时，每次重新执行 forward 和 backward。

| 输入 | 窗口 | Forward | Backward | Forward + backward |
| --- | --- | ---: | ---: | ---: |
| 4k | Full causal | 99.7% | 94.5% | 95.4% |
| 8k | Full causal | 99.5% | 94.1% | 95.5% |
| 32k | Full causal | 99.7% | 93.2% | 94.4% |
| pack2 | Full causal | 93.5% | 94.8% | 93.8% |
| pack8 | Full causal | 96.9% | 92.9% | 93.8% |
| pack32 | Full causal | 91.1% | 93.8% | 92.9% |
| pack128 | Full causal | 91.8% | 96.9% | 95.5% |
| equal32 | Full causal | 96.9% | 92.8% | 93.5% |
| 4k | SWA 512 | 100.1% | 97.7% | 97.8% |
| 8k | SWA 512 | 99.0% | 95.8% | 95.6% |
| 32k | SWA 512 | 98.8% | 94.0% | 95.0% |
| pack2 | SWA 512 | 96.9% | 97.7% | 97.2% |
| pack8 | SWA 512 | 95.8% | 93.5% | 94.1% |
| pack32 | SWA 512 | 99.1% | 94.4% | 95.2% |
| pack128 | SWA 512 | 94.3% | 95.8% | 95.1% |
| equal32 | SWA 512 | 104.4% | 93.2% | 95.8% |
| **几何平均** | **16 组** | **97.3%** | **94.7%** | **95.0%** |

- `4k`、`8k`、`32k` 为单条序列。`pack2` 为 1023 + 3073 tokens。`pack8`、`pack32`、`pack128` 按固定种子 42 的 lognormal 权重将 32768 tokens 分给对应数量的序列。`equal32` 为 32 条等长的 1024 tokens。SWA 512 包含当前 token。
- 先核对 O、有效 LSE 和 dQ/dK/dV。用同一组输入，预热 10 次，轮换两端的执行顺序。CUDA event 计时 7 轮，每轮 10 次，取每轮单次平均耗时的中位数。单测 backward 时复用 forward 计算图。排除 JIT 和输入构造。
- H20（SM90，78 SM），未锁频。driver 575.57.08，Python 3.12.8，PyTorch 2.13.0+cu130，TileLang 0.1.12，FA3 3.0.1。

[复现命令与离线 autotune](../../examples/myfa/README.md) · [benchmark 源码](../../examples/myfa/benchmark_varlen.py)
