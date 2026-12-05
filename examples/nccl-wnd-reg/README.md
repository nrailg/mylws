# NCCL window registration latency

[main.cpp](main.cpp) 用 8 个 MPI rank 在单机上直接调用 `ncclAllGather`。
每个 rank 发送 128 B FP32 数据，接收 1 KiB。两组都用 `ncclMemAlloc` 分配
send 和 recv buffer。`window=1` 时，两块 buffer 都通过
`ncclCommWindowRegister(..., NCCL_WIN_COLL_SYMMETRIC)` 注册。
[NCCL 2.28.9 文档](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2289/user-guide/docs/usage/bufferreg.html#window-registration)

## 运行

在单机 8 张 NVLink GPU 的环境运行，需要 Open MPI、CUDA Toolkit 和
NCCL 2.27.3 或更新版本。
`run.sh` 编译 C++ 源码，并交替顺序跑三轮对照。

```bash
bash examples/nccl-wnd-reg/run.sh
```

程序热身 50 次，然后用 CUDA events 计时同一 stream 上的 500 次 eager
AllGather，取最慢 rank 的总时间除以 500。初始化、window registration
和结果校验都在计时区间之外。每个 rank 校验完整的接收 buffer。

## 实测

2026-12-05 在单机 8×H20、NCCL 2.28.9 上，三轮配对的中位数从
10.49 µs 降到 5.99 µs，下降 42.9%。三轮均测得延迟下降，六次运行均通过
接收 buffer 校验。

原始日志位于 `outputs/nccl-wnd-reg/2026-12-05-h20-cpp/benchmark.log`。
