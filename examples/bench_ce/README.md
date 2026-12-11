# Copy Engine all-to-all

对比单机 2、4、8 卡的 BF16 all-to-all。每个 rank 将本地 `[1, S, 4096]`
分成等长的连续 shard。

- 默认 NCCL 用 `dist.all_to_all_single` 交换 shard。
- 手写 CE 用 CUDA Symmetric Memory 映射 peer buffer，通过 `cuMemcpyDtoDAsync_v2`
  将 `send[peer]` 直接写入对端的 `recv[rank]`。
- NCCL Zero-CTA 用 NCCL Symmetric Memory 注册 send 和 recv buffer，
  在设置了 `NCCL_CTA_POLICY_ZERO` 的 communicator 上调用 `dist.all_to_all_single`。

## 运行

需要 Linux 和支持 CUDA P2P 的同机 NVIDIA GPU。Zero-CTA 使用支持 NCCL Symmetric
Memory 的 PyTorch，编译和运行时的 NCCL 均需 2.28 或更新版本。最大档 `S=524288`
的每个 buffer 为 4 GiB。手写 CE 对照每卡分配三个 buffer，Zero-CTA 对照分配四个。

计时前用 `nvidia-smi` 确认选中的 GPU 空闲。Gemini launcher 上若 `dguard status --local`
显示巡检在运行，先执行 `dguard stop 10 --local`，确认巡检退出后再开始。跑完可用
`dguard on --local` 恢复巡检。

从仓库根目录运行两种 CE 对照。每次启动都与默认 NCCL 交替计时。两个 CE 路径
分别启动 torchrun，因为它们使用不同的 Symmetric Memory backend。

```bash
for ranks in 2 4 8; do
  case "$ranks" in
    2) devices=0,1 ;;
    4) devices=0,1,2,3 ;;
    8) devices=0,1,2,3,4,5,6,7 ;;
  esac
  launch=(
    env -u NCCL_CTA_POLICY CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$devices" OMP_NUM_THREADS=1
    python -m torch.distributed.run
      --standalone --local-addr=127.0.0.1 --nproc-per-node="$ranks" \
      examples/bench_ce/main.py
  )
  "${launch[@]}"
  "${launch[@]}" --zero-cta
done
```

用小档位确认官方路径的 dispatch。按计时使用的 GPU 数量和设备列表运行这一步。
成功时 NCCL 日志包含 `AlltoAll [Copy Engine]`，benchmark 打印 `PASS`。

```bash
env -u NCCL_CTA_POLICY CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 \
  NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=TUNING \
  python -m torch.distributed.run --standalone --nproc-per-node=2 \
  examples/bench_ce/main.py --zero-cta --check-only --sizes 1024
```

在脚本名后加 `--sizes 1024 4096` 可只测指定档位。程序先逐元素核对
两条路径的输出，然后在预热后交替计时 7 个窗口。每个窗口取最慢 rank 的
单次平均时延，再在表格里显示 7 个窗口的中位数，单位为 µs。
`NCCL / CE` 大于 `1.000x` 表示 CE 更快，`PASS` 表示逐元素校验通过。
加 `--json` 可输出原始计时样本和环境信息。手写模式的样本字段是 `ce_us_samples`，
Zero-CTA 模式是 `zero_cta_us_samples`。
手写 CE 的计时包含同卡 copy 和 copy 前后的两个 `mem.barrier()`。这两个 barrier
由 CUDA kernel 执行，会受并发 GPU 任务影响。buffer 分配与 rendezvous 在计时区间外。

## 实测

2026-12-10，单机 H20（NV18），PyTorch 2.13.0+cu130、NCCL 2.29.7。2、4、8 卡均确认
`AlltoAll [Copy Engine]` 派发。18 组输出均逐元素一致。表中默认 NCCL 和 Zero-CTA
来自同一次对照，手写 CE 来自独立启动的对照，时延单位为 µs。

| GPU | 每 rank 的 `S` | 默认 NCCL | Zero-CTA | 手写 CE |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 1k | 30.25 | 39.44 | 33.63 |
| 2 | 4k | 83.26 | 72.88 | 75.47 |
| 2 | 8k | 140.99 | 130.35 | 131.59 |
| 2 | 32k | 486.42 | 446.01 | 448.06 |
| 2 | 64k | 939.66 | 870.05 | 870.98 |
| 2 | 512k | 7,128.50 | 6,769.26 | 6,767.04 |
| 4 | 1k | 36.13 | 47.43 | 48.47 |
| 4 | 4k | 111.49 | 97.70 | 101.92 |
| 4 | 8k | 192.99 | 169.57 | 175.14 |
| 4 | 32k | 694.48 | 583.60 | 588.99 |
| 4 | 64k | 1,375.82 | 1,141.28 | 1,141.14 |
| 4 | 512k | 10,885.65 | 8,868.81 | 8,867.48 |
| 8 | 1k | 57.65 | 91.17 | 68.30 |
| 8 | 4k | 130.41 | 122.37 | 129.54 |
| 8 | 8k | 234.05 | 200.72 | 215.38 |
| 8 | 32k | 857.59 | 662.20 | 681.64 |
| 8 | 64k | 1,698.38 | 1,281.18 | 1,304.62 |
| 8 | 512k | 12,937.10 | 9,940.60 | 9,941.80 |

8 卡 `S=1k` 复测中，默认 NCCL 为 46–48 µs，Zero-CTA 为 72–73 µs，手写 CE 为 68–69 µs。
集成后的入口在同一环境用 2 卡通过了 `S=1k,4k` 的两种 CE 对照，日志确认 Zero-CTA 派发。
全量、复测和入口验证日志保存在 `outputs/ce_alltoall_h20/20261210.zerocta.vnsO2x/`。
