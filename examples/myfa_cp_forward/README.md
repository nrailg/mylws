# cuDNN partial attention 和 Ulysses CP forward

cuDNN partial attention 将本地 causal attention 和远端 rectangular attention 分两次计算，再合并 LSE 和 sink。在相同 GPU 和 shape 上，CE overlap 为 2.207–2.213 ms，相同计算使用 NCCL 串行为 2.438–2.443 ms。可用 `alt_benchmark.py --ce` 复测。

## 按 heads 拆分的 Ulysses 和 AllGather 对照

输入为单条 8192 token 序列，BF16，32 个 Q/K/V heads，head dimension 128，dense causal mask 和每个 Q head 一个 sink。Ulysses 使用连续 sequence shard，AllGather 使用四个等长 block 的镜像 zigzag，每组 attention 在同一调用中处理当前 rank 的两个 block。下表包含从各自输入布局出发的 pack、collective、attention 和输出重排。

| 方法 | 未拆组 (ms) | 两组串行 (ms) | 两组 overlap (ms) |
|---|---:|---:|---:|
| Ulysses | 3.5692–3.5699 | 3.7509–3.7552 | 3.6399–3.6420 |
| AllGather | **3.2179–3.2215** | 3.6436–3.6486 | 3.5364–3.5463 |

每项先与单卡全序列 fused forward 核对两个 rank 的本地输出，再 warmup 5 次。每个 sample 用 CUDA event 计时 5 次 forward，取跨 rank 最大值，对 9 个 sample 取中位数。表中区间是两次独立运行的中位数范围。环境为 PyTorch 2.11.0+cu128、NCCL 2.28.9 和 TileLang 0.1.15。

独立的 profiler 运行每条路径记录 5 次 forward。下表给出 NCCL kernel 区间与 TileLang attention kernel 区间的交集；时间为每次 forward 平均值，百分比以该 rank 的 NCCL kernel 总时长为分母。两种串行路径的交集均为零。

| 两组 overlap | rank 0 | rank 1 |
|---|---:|---:|
| Ulysses | 114 µs (24.8%) | 106 µs (31.5%) |
| AllGather | 130 µs (40.8%) | 132 µs (38.7%) |

两种方法每个 rank 均向另一张 GPU 发送 64 MiB。用拆组串行的 CUDA event 估算，Ulysses 可隐藏的时间为 `min(attn0, in1) + min(attn1, out0)`，两轮、两个 rank 为 0.163–0.188 ms；AllGather 为 `min(attn0, in1)`，即 0.156–0.173 ms。端到端相对拆组串行实际节省 0.109–0.115 ms 和 0.102–0.107 ms。

从仓库根目录运行：

```bash
PYTHONPATH=src torchrun --standalone --nproc-per-node=2 examples/myfa_cp_forward/benchmark.py
PYTHONPATH=src torchrun --standalone --nproc-per-node=2 examples/myfa_cp_forward/benchmark.py --trace-dir outputs/myfa-cp-traces
```
