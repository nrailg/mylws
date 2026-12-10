# Copy Engine all-to-all

对比单机 2、4、8 卡的 BF16 all-to-all。每个 rank 将本地 `[1, S, 4096]`
分成等长的连续 shard。CE 路径通过 CUDA Symmetric Memory 映射 peer buffer，
用 `cuMemcpyDtoDAsync_v2` 将 `send[peer]` 直接写入对端的
`recv[rank]`。NCCL 路径用 `dist.all_to_all_single` 交换同样的 shard。

## 运行

需要 Linux、支持 CUDA P2P 的同机 NVIDIA GPU、CUDA Symmetric Memory 和 NCCL。
`S` 是每个 rank 的本地长度。最大的 `S=524288` 档每卡有 4 GiB
输入和两个同样大小的接收 buffer。

从仓库根目录依次运行三组。将 `CUDA_VISIBLE_DEVICES` 设为空闲的 GPU。

```bash
for ranks in 2 4 8; do
  case "$ranks" in
    2) devices=0,1 ;;
    4) devices=0,1,2,3 ;;
    8) devices=0,1,2,3,4,5,6,7 ;;
  esac
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$devices" OMP_NUM_THREADS=1 \
    python -m torch.distributed.run \
      --standalone --local-addr=127.0.0.1 --nproc-per-node="$ranks" \
      examples/bench_ce/main.py
done
```

在脚本名后加 `--sizes 1024 4096` 可只测指定档位。程序先逐元素核对
两条路径的输出，然后在预热后交替计时 7 个窗口。每个窗口取最慢 rank 的
单次平均时延，再在表格里显示 7 个窗口的中位数，单位为 µs。
`NCCL / CE` 大于 `1.000x` 表示 CE 更快，`PASS` 表示逐元素校验通过。
加 `--json` 可输出原始计时样本和环境信息。
计时包含同卡 copy 和交换完成同步。buffer 分配与 rendezvous 在计时区间外。

## 实测

2026-12-10，单机 H20（NV18），PyTorch 2.13.0+cu130、NCCL 2.29.7。18 组输出均逐元素一致。
每格为 NCCL → CE 的时延，单位 µs。

| 每 rank 的 `S` | 2 卡 | 4 卡 | 8 卡 |
| ---: | ---: | ---: | ---: |
| 1k | 30.18 → 33.19 | 36.61 → 48.40 | 42.06 → 68.77 |
| 4k | 83.85 → 74.53 | 111.96 → 101.87 | 130.41 → 129.86 |
| 8k | 140.59 → 131.54 | 193.78 → 174.60 | 232.52 → 213.09 |
| 32k | 483.14 → 448.65 | 696.40 → 590.01 | 854.45 → 679.55 |
| 64k | 937.38 → 869.52 | 1352.56 → 1142.59 | 1683.64 → 1300.10 |
| 512k | 7129.76 → 6765.94 | 10875.94 → 8869.45 | 12935.81 → 9938.93 |

原始计时保存在 `outputs/ce_alltoall_h20/20261210.sweep.GHonSl/timing.log`。
