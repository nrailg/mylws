# NCCL Simple LSA Kernel

[simple_lsa.cuh](simple_lsa.cuh) 保留 NVIDIA 文档里的 `inPlaceAllReduceKernel`。每个 rank
对分给自己的元素从所有 peer window 读入、求和，再把同一结果写回所有 rank。
[main.cu](main.cu) 在同一台机器上为 8 张 GPU 创建一个 communicator，并检查 8 个 rank
都加入同一个 LSA team。每个 rank 校验每种消息大小的全部输出元素。
[NVIDIA Simple LSA Kernel](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/deviceapi.html#simple-lsa-kernel)

## 运行

在单台 8 GPU 节点上运行。需要 CUDA Toolkit 12.8、NCCL 2.28.9 的开发包，以及节点内
GPU 全互连 CUDA P2P。默认编译目标 `sm_120` 对应 RTX PRO 5000，H20 使用 `sm_90`。

```bash
bash examples/nccl-simple-lsa/run.sh
CUDA_ARCH=sm_90 bash examples/nccl-simple-lsa/run.sh
```

基线使用同一块 `ncclMemAlloc` buffer 调用默认的 in-place `ncclAllReduce`，随后注册
该 buffer，再运行 LSA kernel。每个大小和路径先 warmup 5 次，再测 21 次。每轮先恢复输入，
再用 CUDA events 测一次调用。先取每轮最慢 rank 耗时，再取这 21 个值的中位数。
数据准备、window registration 和结果校验都在计时区间之外。

## 实测

2026-12-05 在 4 台 8× RTX PRO 5000 节点上运行，GPU 均为 PCIe Gen5 x16，
NCCL 版本为 2.28.9。四组各自完成节点内 AllReduce，32 个 rank 的结果全部正确。
表中每个耗时是四台节点各自中位数的中位数，消息大小按每张 GPU 计。

| 每 rank 消息大小 | `ncclAllReduce` | Simple LSA | 加速比 |
| ---: | ---: | ---: | ---: |
| 4 KiB | 37.3 µs | 16.2 µs | 2.30× |
| 1 MiB | 180.3 µs | 61.2 µs | 2.94× |
| 16 MiB | 893.8 µs | 746.0 µs | 1.20× |

16 MiB 时，四台节点的 Simple LSA 耗时为 742.5–754.5 µs。按下面的流量模型，
746.0 µs 对应 **39.4 GB/s** 的单向等效 payload 带宽，约为 Gen5 x16 编码后上限的
**62%**。4 KiB 的 CUDA event 区间还会受各 rank 的 host enqueue 和到达 barrier 的时差影响。
加速比适用于本例的默认 `ncclAllReduce` 基线和 PCIe 拓扑。

原始日志位于 `outputs/nccl-simple-lsa/2026-12-05-pro5000/benchmark.log`。

### H20 NVLink

同日用同一 benchmark 在单台 8× H20 节点跑了三轮，使用 NCCL 2.28.9。
拓扑中每对 GPU 均为 `NV18`，每轮的 8 个 rank 均通过校验。下表取三轮中位数。

| 每 rank 消息大小 | `ncclAllReduce` | Simple LSA | 加速比 |
| ---: | ---: | ---: | ---: |
| 4 KiB | 36.42 µs | 23.74 µs | 1.53× |
| 1 MiB | 43.10 µs | 32.19 µs | 1.34× |
| 16 MiB | 137.25 µs | 129.95 µs | 1.06× |

16 MiB 时，H20 上的 Simple LSA 比 RTX PRO 5000 上快 5.74×，对应 **225.9 GB/s**
单向等效 payload 带宽。NVLink 4 的每 GPU 双向额定带宽为 900 GB/s，按 450 GB/s 单向
上限估算，16 MiB 的理想下限约 65.2 µs。H20 上两条路径的耗时都大幅下降，所以 Simple LSA
相对同机默认 NCCL 基线的提升缩小到约 6%。跨平台结果同时包含 GPU 和互连的差异。
[NVIDIA NVLink 规格](https://www.nvidia.com/en-us/data-center/nvlink/)

原始日志位于 `outputs/nccl-simple-lsa/2026-12-05-h20/benchmark.log`。

## PCIe 带宽估算

设每张 GPU 的消息大小为 `S`，每个 rank 负责 `S/8`。每张 GPU 的 RX 包含本 rank
发起的 `7S/8` remote load 的响应，以及其他 rank 写入的 `7S/8` remote store。
TX 同理。因此收发各 `1.75S`，可用 `1.75S / t` 换算单方向的等效 payload 带宽。
PCIe Gen5 x16 编码后的单向上限是 `32 GT/s × 16 × 128/130 ÷ 8 ≈ 63.0 GB/s`，
均匀分工时的理想下限约为 **29.1 µs/MiB**。这个估算省略了 PCIe 请求和包开销、共享链路、
同步及指令开销。16 MiB 的理想下限约为 **466 µs**。4 KiB 的分工不均匀，主要看
单次调用的实测耗时。
[PCI-SIG 编码与速率](https://pcisig.com/sites/default/files/files/PCIe_Specification_Webinar_Rev%206_FINAL_0.pdf#page=4)
