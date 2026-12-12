# Qwen3 MoE Ulysses attention

[benchmark_cp.py](benchmark_cp.py) 在单机上用随机 BF16 Q/K/V 测单层 Ulysses forward。
输入对应 projection 和 RoPE 之后的 tensor，32 个 Q heads、4 个 KV heads、head dim 128。
计时覆盖 Q/K/V AllToAll、FlashAttention varlen、输出 AllToAll 和 layout copy。
不包含模型权重加载、projection、RoPE、backward 或 CE overlap。

## 运行

从仓库根目录用 2 或 4 张 GPU 启动。依赖 PyTorch 的 NCCL backend、CUDA profiler 和对应版本的 FlashAttention。
总 token 数须能被 CP size 整除，单条序列可跨 rank。
默认使用 FA3 和 full causal attention。`--window-size 512` 只在本次运行启用 SWA，窗口包含当前 token。

```bash
for pack in '1023 3073' '32768'; do
    for fa in 3 2; do
        torchrun --standalone --nproc-per-node=2 examples/my_qwen3_moe/benchmark_cp.py --fa "$fa" --seq-lengths $pack
        torchrun --standalone --nproc-per-node=2 examples/my_qwen3_moe/benchmark_cp.py --fa "$fa" --seq-lengths $pack --window-size 512
    done
done
```

每个 rank 先用完整 pack 在同一 backend 上算参考输出，逐元素核对自己的 token shard。
通过后脚本输出 CP group 的 tokens/s 和 profiler 分项耗时。
参考计算需要临时容纳完整 Q/K/V 和输出。FA3 的梯度对照见[双卡测试](../../src/README.md#my_qwen3_moe)。

## 测量口径

- 吞吐使用无 profiler 的 wall time。预热 10 次后测 7 轮，每轮连续执行 50 次，轮末同步。
  每轮取最慢 rank 的平均耗时，再取 7 轮中位数。吞吐为完整 pack 的 token 数除以该耗时。
- 另用 CUDA profiler 测 50 次，按 rank 和迭代取均值。GPU 活动时间取 kernel 区间并集，
  不含对齐 rank 的操作和空闲时间。NCCL 占比不能直接当作可隐藏的时间比例。

## 双卡结果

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
本次未测 CP4 或完整训练吞吐。日志位于 `$MY_DFS/work/mylws/outputs/my_qwen3_moe/fa3-c52c29e-20261212-1306/benchmark.log`。
