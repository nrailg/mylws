# NCCL Pure GIN AlltoAll

[pure_gin.cuh](pure_gin.cuh) 保留 NCCL 2.32.3 上游的 `PureGinAlltoAllKernel`。
它通过 world GIN barrier 同步，调用 `gin.put()` 向各个 peer 写入数据，并用 signal 确认接收完成。
[main.cu](main.cu) 用同一批 buffer 对比默认的 `ncclAlltoAll` 和这个 kernel，逐元素校验每个
source rank 发来的分片。[NVIDIA 上游示例](https://github.com/NVIDIA/nccl/blob/v2.32.3-1/docs/examples/06_device_api/02_alltoall_gin/c/main.cu)

## 运行

需要单节点 8× H20、支持 GIN 的网络后端、CUDA Toolkit 12.8，以及同一版本的 NCCL 2.32.3
头文件和动态库。`NCCL_HOME` 指向同时包含 `include/` 和 `lib/` 的目录。Linux 上的
`nvidia-nccl-cu12==2.32.3` wheel 提供这两个目录。

```bash
source /opt/venvs/nccl-gin-2323/bin/activate
export NCCL_HOME="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia/nccl")')"
bash examples/nccl-gin-alltoall/run.sh
```

消息大小按每个 peer 的分片计，每个 rank 分配 8 个分片。每种大小和路径 warmup 5 次，
测量 21 次，先取每次最慢 rank 的 CUDA event 耗时，再取中位数。buffer 初始化、清零、
window registration 和结果校验均在计时区间之外。

## 实测

2026-12-05 在单台 8× H20、NCCL 2.32.3 上跑了三轮，全部 rank 通过校验。
默认 `ncclAlltoAll` 走 NVLink P2P，Pure GIN 走 GDAKI/RoCE。表中取三轮中位数。

| 每 peer 分片 | 默认 `ncclAlltoAll` | Pure GIN | GIN 耗时 / 默认耗时 |
| ---: | ---: | ---: | ---: |
| 4 KiB | 31.84 µs | 105.66 µs | 3.32× |
| 64 KiB | 38.78 µs | 121.76 µs | 3.14× |
| 1 MiB | 65.18 µs | 405.50 µs | 6.22× |

1 MiB 每 peer 时，每个 rank 向其他 7 个 rank 发送 7 MiB。按 `7 MiB / 耗时`，默认
NCCL 和 Pure GIN 分别为 112.6 GB/s 和 18.1 GB/s 的每 rank 有效发送带宽。
GIN 使用的每个 RoCE 端口报告 200 Gb/s 额定速率，18.1 GB/s 约为 25 GB/s 单向额定值的
72%。这个对照同时包含 NVLink 与 RoCE 两种互连的差异。

日志位于 `outputs/nccl-gin-alltoall/2026-12-05-h20/`，`benchmark.log` 记录计时，
`diagnostic.log` 记录实际通信路径和 GDAKI 后端。
