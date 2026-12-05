# AllGather + GEMM

每个 rank 持有 `A` 的一部分行和本地的 `B`。将 `A` 的行分成多个 chunk，
让 NCCL Gather 下一块时，GPU 同时用 `torch.mm` 计算已经到齐的一块。
三条路径使用相同的 FP16 输入，每个 rank 都计算完整的 `A @ B_local`。

| 路径 | 调度 |
| --- | --- |
| `full_gather` | 一次 Gather 完整的 `A`，再做一次 GEMM。 |
| `serial` | 每个 chunk 的 Gather 和 GEMM 顺序执行。 |
| `overlap` | 先发起下一块的 Gather，再等当前块到齐并计算。 |

`overlap` 用两个接收 buffer 交替存放 Gather 结果。ProcessGroupNCCL 在内部
通信 stream 上执行 Gather，并继承发起时计算 stream 的依赖。这样，`Gather[i+1]`
会等 `GEMM[i-1]` 读完复用的 buffer。`Work.wait()` 在计算 stream 上等待的是
`Gather[i]` 的完成 event，所以 `GEMM[i]` 可以和 `Gather[i+1]` 并行。
[PyTorch collective 的 CUDA stream 语义](https://docs.pytorch.org/docs/stable/distributed.html#synchronous-and-asynchronous-collective-operations)

## 运行

从仓库根目录运行。需要单机至少 2 张 NVIDIA GPU、带 CUDA 和 NCCL 的 PyTorch
以及 NCCL 2.17+（用于 CTA sweep）。每个进程使用一张 GPU。

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  examples/ag_gemm/main.py --check-only --local-rows 256 --k 512 --n 512

python -m torch.distributed.run --standalone --nproc-per-node=2 \
  examples/ag_gemm/main.py
```

程序先逐项比较两种分块输出和 `full_gather` 的输出，再用 CUDA event 计时。
每次 sample 取最慢 rank 的每轮平均耗时，最终报告多个 sample 的 median。
同配置下用 `serial / overlap` 衡量调度收益，用 `full_gather / overlap` 判断
收益能否覆盖更多 collective 调用和更小 GEMM 带来的开销。

## Symmetric Memory + Triton

`symmetric_triton.py` 用 PyTorch CUDA backend 的 Symmetric Memory 映射各 rank 的 `A`。
通信 stream 用 P2P copy 拉取连续的 FP16 shard，每完成一份便写对应的 ready flag。
原版 Triton persistent GEMM 优先计算本地 shard，读远端 shard 前只等待该 rank 的 flag。
copy 和 tile 按相同的 rank 顺序调度。每轮结束后，计算 stream 会等待通信 stream，
以便下一轮复用接收 buffer 和 flags。 [PyTorch 参考实现](https://github.com/yifuwang/symm-mem-recipes/blob/main/triton_all_gather_matmul.py)

单机 2 或 8 卡需要 CUDA P2P、PyTorch 2.11 和原版 Triton 3.6。benchmark 固定使用
FP16 `(M, N, K) = (8192, 14336, 4096)`，8 卡时每 rank 的 `A` 为 `1024 × 4096`，
`B` 对应 `1792` 个输出列。四条路径共用相同的输入。

| 路径 | 调度 |
| --- | --- |
| `nccl_full` | 一次 NCCL AllGather 后做一次 cuBLAS GEMM。 |
| `nccl_chunked_overlap` | 现有的四 chunk NCCL + cuBLAS 重叠路径。 |
| `ce_serial` | 所有 peer copy 结束后启动 persistent GEMM。 |
| `ce_overlap` | peer copy 和同一个 persistent GEMM 并行，按 shard 等待。 |

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  examples/ag_gemm/symmetric_triton.py --check-only

python -m torch.distributed.run --standalone --nproc-per-node=8 \
  examples/ag_gemm/symmetric_triton.py
```

### 固定 shape 的 8 卡结果

2026-12-05 在单机 8 张 RTX PRO 5000 72GB Blackwell（PCIe）、
PyTorch 2.11.0+cu128、Triton 3.6.0 和 NCCL 2.28.9 上，2 卡和 8 卡输出检查通过。
GEMM 使用 `128×128×64` tile 和 2 个 pipeline stages。每个 sample 做 5 次 warmup
和 30 次计时，报告 5 个 sample 的 median。

| 路径 | 耗时 (ms) |
| --- | ---: |
| `nccl_full` | 2.364 |
| `nccl_chunked_overlap` | 2.498 |
| `ce_serial` | 2.994 |
| `ce_overlap` | 2.526 |

`ce_overlap` 比相同 copy 和 GEMM 的 `ce_serial` 快 **1.19×**，耗时仍比
`nccl_full` 高约 **7%**。Nsight Systems trace 每轮每卡记录到 7 次 8 MiB
的 P2P copy。8 卡中位数中，`ce_serial` 的 copy 总时间和 GEMM 时间分别为
1.991 ms 和 0.953 ms，交集为 0。`ce_overlap` 中两者分别为 1.982 ms 和
2.156 ms，交集为 1.921 ms。重叠路径上的 GEMM kernel 时间包含等待远端
shard 的轮询，时间线交集包含这些等待区间。

独立 benchmark 日志、Nsight trace 和逐卡摘要位于
`$MY_DFS/work/mylws/outputs/ag_gemm_symm.YEl202/`。

## 观察 SM contention

NCCL CUDA kernel 和 GEMM 同时占用 GPU 执行资源。增加 NCCL CTA 可能加快
Gather，也可能延长并行执行的 GEMM。在固定 shape 和 chunk 数的情况下，
先保留默认 NCCL 配置，再重新启动进程做 CTA sweep。

```bash
for ctas in 4 8 16; do
  NCCL_MIN_CTAS=$ctas NCCL_MAX_CTAS=$ctas NCCL_CGA_CLUSTER_SIZE=1 \
    python -m torch.distributed.run --standalone --nproc-per-node=2 \
    examples/ag_gemm/main.py
done
```

`NCCL_MAX_CTAS` 限制 NCCL 的 CTA 数。即使同时设置 `NCCL_MIN_CTAS`，实际
launch 也要看 NCCL 的算法和消息大小。CTA 配额也不会隔离物理 SM。
用 Nsight Systems 查看 `serial` 和 `overlap` NVTX range 中实际的 NCCL grid、
GPU kernel 时间线和持续时间。如果两种配置的 NCCL grid 相同，就不能把耗时差
归因于 CTA 数量。benchmark 使用单独运行的计时结果。
[NCCL 环境变量文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-max-ctas)

```bash
nsys profile --trace=cuda,nvtx --output=ag-gemm \
  python -m torch.distributed.run --standalone --nproc-per-node=2 \
  examples/ag_gemm/main.py --warmup 2 --iters 3 --repeats 1
```

## 验证

2026-12-05 在 Gemini 单机 8 张 RTX PRO 5000 72GB Blackwell（110 SM/卡、PCIe）、
PyTorch 2.11.0+cu128 / NCCL 2.28.9 上，2 卡和 8 卡输出检查通过。
8 卡 benchmark 使用默认 shape（每 rank 的 `A` 为 4096×4096，本地输出列数为
4096，4 个 chunk），每个 sample 做 5 次 warmup 和 50 次计时，取 5 个 sample 的 median。

| NCCL 配置 | `full_gather` (ms) | `serial` (ms) | `overlap` (ms) |
| --- | ---: | ---: | ---: |
| 默认 | 13.461 | 13.491 | 13.253 |
| 4 CTA | 13.410 | 13.463 | 13.137 |
| 8 CTA | 13.653 | 13.406 | 13.107 |
| 16 CTA | 13.687 | 13.377 | 13.094 |

固定 CTA 的测试将 `NCCL_MIN_CTAS` 和 `NCCL_MAX_CTAS` 设为相同值，
`NCCL_CGA_CLUSTER_SIZE=1`。另用 Nsight Systems 在 4 和 16 CTA 两组配置下
分别抓取 trace，确认 Gather grid 分别为 4 和 16。下表统计同一张 GPU 上
Gather 和 GEMM 的时间区间交集，以及每轮各 kernel 的累计时间，取 8 卡 median。

| CTA | 路径 | Gather (ms) | GEMM (ms) | 交集 (ms) |
| ---: | --- | ---: | ---: | ---: |
| 4 | `serial` | 6.926 | 6.508 | 0 |
| 4 | `overlap` | 7.308 | 6.537 | 0.666 |
| 16 | `serial` | 6.809 | 6.565 | 0 |
| 16 | `overlap` | 7.752 | 6.719 | 1.322 |

16 CTA 时，约 17% 的 Gather kernel 时间与 GEMM 重叠。相对同配置串行，
重叠期间两类 kernel 的累计时间都增加，独立 benchmark 的端到端收益约 2%。
trace 能确认共跑与耗时变化，SM 和内存系统各自造成的影响需要硬件指标才能拆分。

benchmark 日志、Nsight trace 和逐卡摘要位于 `$MY_DFS/work/mylws/outputs/ag_gemm.yo4LD5/`。
