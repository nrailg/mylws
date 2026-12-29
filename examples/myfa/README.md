# myfa varlen 单卡 benchmark 和离线 autotune

在装有 PyTorch、TileLang、FA3 和 pytest 的 H20 环境中，从仓库根目录运行。输入分布、软件版本与测量条件见 [myfa 相对 FA3 的吞吐](../../src/myfa/README.md)。

```bash
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src
python -m pytest -q tests/myfa/test_myfa_varlen_sw_sinks.py
python -u examples/myfa/benchmark_varlen.py
python -u examples/myfa/autotune_varlen.py
```

- benchmark 可加 `--cases 32k pack32 pack128`。计时前对照 FA3，O 的平均和最大绝对误差须分别小于 0.01 和 0.05，有效 LSE 用 `atol=1e-4, rtol=1e-5`，dQ、dK、dV 相对 L2 误差均须小于 0.012。
- autotune 可用 `--groups short long bwd` 选择分组。每个配置先核对结果，预热 3 次，再用 CUDA event 测 5 轮，每轮 3 次。每组只保留通过全部输入的配置。以每个输入的最快中位数为基准，对相对耗时取等权几何平均，最低者为 `winner`。脚本只打印结果，训练时直接用选好的配置。

## H20 验证

2026-12-29，39 项回归和 16 组 FA3 对照通过。离线搜索耗时约 10 分钟，含 JIT，336 组配置与输入组合全部通过。原始记录位于 `$MY_DFS/work/mylws/outputs/myfa/varlen-trim-cc5b276-20261229/`。

| 分组 | 输入数 | 候选数 | BLOCK_Q | BLOCK_K | num_stages | threads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| short | 6 | 9 | 64 | 64 | 1 | 128 |
| long | 10 | 9 | 128 | 64 | 1 | 256 |
| bwd | 16 | 12 | 64 | 128 | 1 | 256 |

短 pack 指平均长度 ≤ 1024 的多序列输入，按平均长度分配 CTA，超出的 Q tile 分多步处理。其余输入让每个 CTA 处理一个 Q tile。backward 按 K 分块，在 Hopper D128 的 64 × 128 路径通过 TMA reduce 把各块的 dQ 贡献累加到 FP32 buffer。`threads` 是 TileLang 参数，启用 warp specialization 时还会生成 producer threads。

参考 [TileLang GQA varlen backward](https://github.com/tile-ai/tilelang/blob/v0.1.12/examples/flash_attention/example_gqa_bwd_tma_reduce_varlen.py) 和 [FA3 Hopper backward](https://github.com/Dao-AILab/flash-attention/blob/main/hopper/mainloop_bwd_sm90_tma_gmma_ws.hpp)。
