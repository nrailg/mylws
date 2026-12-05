# 8k causal self-attention forward

双卡 H20 上，`MyfaZigzagCPForward` 的 NVLink copy-engine overlap 为 **2.288–2.293 ms**。同一 TileLang 计算、同样裁剪 KV 的 NCCL P2P 串行对照为 **2.464–2.465 ms**。三次独立进程启动，每次 12 组随机顺序配对，36 组中 overlap 均更快。

## 阅读顺序

1. [ce_benchmark.py](ce_benchmark.py) 的 `run` 定义四种对照，可以先看 `nccl_serial` 和 `ce_overlap`。
2. [myfa_zigzag_cp_forward.py](../../src/myfa/myfa_zigzag_cp_forward.py) 的 `forward` 串起 KV 拷贝、attention 和接收区复用。沿着 `begin` 和 `finish` 看 ready/done 两个方向的依赖。
3. [zigzag_tile.py](../../src/myfa/zigzag_tile.py) 的 `attention` 先遍历本地 causal triangle，再等待并读取远端 KV，最后加入 sink。

## 单次 TileLang kernel 的 KV 流水

配置为全局 `S=8192, B=1, Hq=Hkv=32, D=128, BF16, CP=2`，dense causal mask 加每头一个 sink。序列分成等长四块，两个 rank 分别持有块 `[0,3]` 和 `[1,2]`。每个 rank 的本地 Q 对本地 KV 恰好构成一个 causal triangle，可以立即计算。Rank 0 只需向 rank 1 发送块 0 的 KV（32 MiB），rank 1 向 rank 0 发送块 1、2 的 KV（64 MiB）。

两个进程通过 CUDA IPC 相互映射接收区。每次调用都从本次输入拷贝 K/V，每传完一块就发布对应的 ready epoch。计算 CTA 先消费本地 KV，首次读取远端块前 acquire 对应的 epoch。两部分共用寄存器中的 softmax 状态，sink 在归一化时计入一次。接收方完成计算后发布 done epoch，允许发送方复用该槽。

| 双卡 H20 forward | 三次中位数范围 (ms) |
|---|---:|
| NCCL 整体 AllGather，拼接前缀，再运行原 fused kernel | 3.207–3.212 |
| NCCL P2P 交换所需 KV，再运行新的 TileLang kernel | 2.464–2.465 |
| NVLink copy engine 完成收发，再运行新的 TileLang kernel | 2.521–2.524 |
| **NVLink copy engine 与新的 TileLang kernel 重叠** | **2.288–2.293** |

最后两行使用同一传输和同一 kernel，只改变等待位置。相比 copy-engine 串行版，overlap 省 **0.228–0.234 ms**。和第一行的差距还包含省去 KV 前缀拼接、减少传输量和 kernel 本身的收益。每个 sample 连续执行 12 次，包含输出分配、Python 调用提交与跨 stream 同步；每次采样先取最慢 rank，再取 12 个 sample 的中位数。独立的同步墙钟计时为 2.290–2.295 ms。IPC 建连、接收区分配和 JIT 编译属于一次性初始化。测试交替提交两组不同的 Q/K/V，每个 rank 连续保留六次输出，逐个与全序列单卡结果比较（`atol=0.002, rtol=0.016`）。

独立 GPU trace 中，rank 0 和 rank 1 的 incoming peer copy 与本地 attention kernel 区间分别重叠 177 µs 和 119 µs，占对应 copy 时间的 75% 和 99.9%。严格串行对照均为 0。区间交集可以包含 CTA 等待，端到端节省以独立计时为准。

```python
from myfa import MyfaZigzagCPForward

# 两个 rank 在各自 GPU 上按相同顺序构建、调用和释放。
cp = MyfaZigzagCPForward(k_local, cp_group)
try:
    out = cp.forward(q_local, k_local, v_local, sinks)
finally:
    cp.close()
```

本入口针对单机两个 CUDA P2P rank、单条序列、等长 zigzag shard 和 BF16 MHA forward。每个 rank 使用一条固定的计算 stream；工作区可跨调用复用。

```bash
PYTHONPATH=src torchrun --standalone --nproc-per-node=2 examples/myfa_cp_forward/ce_benchmark.py
PYTHONPATH=src torchrun --standalone --nproc-per-node=2 examples/myfa_cp_forward/ce_benchmark.py --trace-dir outputs/myfa-ce-traces
python examples/myfa_cp_forward/ce_trace.py outputs/myfa-ce-traces
```
