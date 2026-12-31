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
该组 FA2/FA3 对照仅测 CP2 forward。日志位于 `$MY_DFS/work/mylws/outputs/my_qwen3_moe/fa3-c52c29e-20261212-1306/benchmark.log`。

## CE 与 head group

[benchmark_ce.py](benchmark_ce.py) 用同一份 BF16 输入对照上面的 NCCL 路径。单机 CP2 下，
每个 rank 在完整 pack 上计算 16Q/2KV。单组只调一次 FA3，双组在两个 stream 上各算 8Q/1KV。
CP4 下每个 rank 计算 8Q/1KV，SGLang、CE 和 TileLang 都只用一组。
每轮轮换次序，wall time 口径同上。另测预热后单次调用的 PyTorch 临时显存峰值，常驻 workspace 单列。
`--trace-dir` 保存单独预排队的 CUDA trace，每卡取 5 次 P2P copy 与 attention kernel 的区间交集均值。
FA3 的 kernel 数包含 varlen 准备工作。交集不能直接换算成 wall time 的节省量。

同一双卡环境，另用 cuda-bindings 13.4.4、Triton 3.7.1、TileLang 0.1.12。
以下命令演示 32768 SWA 512。将 `--seq-lengths` 改为 `1023 3073` 可测短 pack，
去掉 `--window-size 512` 可测 full causal。每组先核对输出，再单独计时。
日志及 trace 位于 `$MY_DFS/work/mylws/outputs/my_qwen3_moe/ce-20261212-1337/`。

### SGLang 对照

用 [SGLang 5726ab3](https://github.com/sgl-project/sglang/blob/5726ab3906cd8eb4afdf826631aee36f008b99e7/python/sglang/multimodal_gen/runtime/distributed/device_communicators/ipc_a2a_multi.py#L579)
的 `IpcA2AMultiState.pipelined_attention`，按 CP size 选择合法的分组数，确认实际发送组数。直接调用底层接口，
不走上层自动选择或 NCCL fallback。需要这个版本的源码、CUDA JIT 工具链和同机 GPU P2P。

```bash
export PYTHONPATH="$SGLANG_DIR/python:$PWD/src"
torchrun --standalone --nproc-per-node=2 examples/my_qwen3_moe/benchmark_ce.py --impl sglang --seq-lengths 32768 --window-size 512 --trace-dir outputs/ce-sg
```

对照未分片 FA3 逐元素相同。每轮 50 次，以下为各路径的 wall time（ms）。

| Pack | Attention | NCCL | sg1 | sg2 |
| --- | --- | ---: | ---: | ---: |
| 1023+3073 | Full | 1.068 | 0.583 | 0.856 |
| 1023+3073 | SWA 512 | 1.080 | 0.585 | 0.862 |
| 32768 | Full | 32.187 | 31.559 | 31.314 |
| 32768 | SWA 512 | 2.617 | 1.998 | 1.755 |

在 32768 SWA 512 上，双组比 NCCL 吞吐高 49.1%，比单组高 13.8%。
单组和双组每卡都发送 144 MiB，双组的 copy 与 FA3 交集约 201 μs。
双组还改变了 FA3 的调用次数和 head 数，不能把它与单组的全部差值归因于 overlap。
单卡 IPC pool 为 450 MiB，双组临时峰值 257 MiB，NCCL 临时峰值 544 MiB。

### CE + FA3

使用[本地 CE 实现](../../src/README.md#my_qwen3_moe_cp_ceo)，无需 SGLang。
`ce1` 一组，`ce2_wait` 等全部输入交换完成再顺序执行两组 FA3 和输出交换，
`ce2` 按组在不同 stream 上执行。后两者分组、调用次数和通信量相同。
启用 `--backward` 后计时覆盖 forward 和一阶 backward，使用 `deterministic=True`。

```bash
export PYTHONPATH="$PWD/src"
torchrun --standalone --nproc-per-node=2 examples/my_qwen3_moe/benchmark_ce.py --impl ce --seq-lengths 32768 --window-size 512 --trace-dir outputs/ce-fwd
torchrun --standalone --nproc-per-node=2 examples/my_qwen3_moe/benchmark_ce.py --impl ce --seq-lengths 32768 --window-size 512 --backward --iters 10 --trace-dir outputs/ce-bwd
```

FA3 各路径的 O 与未分片 FA3 逐元素相同，带反向时也逐元素核对 dQ/dK/dV。
下表耗时单位为 ms。每轮 forward 连续测 50 次，前反向合计连续测 10 次。
最后一列是相同分组下打开 overlap 的吞吐变化，按 `ce2_wait / ce2 - 1` 计算。

| Pack | Attention | 计时范围 | NCCL | ce1 | ce2_wait | ce2 | 双组 overlap |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1023+3073 | Full | forward | 1.095 | 0.472 | 0.655 | 0.664 | −1.3% |
| 1023+3073 | SWA 512 | forward | 1.072 | 0.372 | 0.637 | 0.647 | −1.6% |
| 32768 | Full | forward | 32.188 | 31.607 | 31.724 | 31.449 | +0.9% |
| 32768 | SWA 512 | forward | 2.611 | 2.034 | 2.114 | 1.853 | +14.1% |
| 1023+3073 | Full | forward + backward | 2.693 | 1.813 | 2.269 | 2.245 | +1.1% |
| 1023+3073 | SWA 512 | forward + backward | 2.759 | 1.792 | 2.270 | 2.259 | +0.5% |
| 32768 | Full | forward + backward | 113.018 | 111.990 | 113.903 | 111.641 | +2.0% |
| 32768 | SWA 512 | forward + backward | 40.213 | 39.162 | 40.480 | 39.182 | +3.3% |

在 32768 SWA 512 上，`ce2` 相对 NCCL 的 forward 吞吐提高 40.9%，前反向合计提高 2.6%。
两者的差异还包含 layout copy、通信方式和 host 调度。对 `1023+3073`，单组 CE 最快。
在 32768 上每个 rank 的 forward 发送 144 MiB，双组共 8 次 P2P copy，
SWA 的 copy 与 FA3 交集从串行的 0 增至约 173 μs。
每个 CE 实例每卡常驻 288 MiB。`ce2` 的临时峰值为 forward 192 MiB、前反向 742 MiB，
NCCL 对应为 544 和 1031 MiB。计入常驻区后两者的前反向峰值接近。

### CE + TileLang

[attn_cp_ceo_ulysses_tl](../../src/my_qwen3_moe_cp_ceo/cp_ceo_tl.py) 只测 forward，每轮 20 次。
`tl_wait` 先等待全部输入交换完成，`tl` 在 CTA 中按需等待，二者调用同一个 attention kernel。
Q/K/V 仍由 CE 搬运，SM 在 epilogue 直接写回 O。

```bash
PYTHONPATH=src torchrun --standalone --nproc-per-node=2 examples/my_qwen3_moe/benchmark_ce.py --impl tl --seq-lengths 32768 --window-size 512 --iters 20 --trace-dir outputs/ce-tl
```

两种调度的输出逐元素相同，与未分片 FA3 按 `rtol=0.02, atol=0.005` 对照通过。
另测单 token 文档、跨 rank 的 tile、窗口 127 和相邻文档的 V 含 NaN 时的隔离。
CP2 下 `ce2`、`tl_wait` 和 `tl` 顺序复用同一个双组 `CEExchange`。双卡复测覆盖
`1023+3073` SWA 512 和 32768 full causal，每次 TileLang forward 均观察到 6 次 P2P copy
和 1 个 attention kernel。复测日志见 `$MY_DFS/work/mylws/outputs/my_qwen3_moe/ce-refactor-11f9600f/review5.log`。

CP4 复用 `ce1` 的通信区。每个 rank 向其余三个 peer 各发送 Q/K/V，合计 9 次 P2P copy。
CTA 根据物理 tile 的读区间等待相交的 peer，按全局 token 下标将输出写到对应 rank。

```bash
PYTHONPATH=src torchrun --standalone --nproc-per-node=4 examples/my_qwen3_moe/benchmark_ce.py --impl tl --seq-lengths 1023 3073 --window-size 512 --iters 4 --trace-dir outputs/ce-tl-cp4
```

在 4 张 H20 上，`1023+3073` SWA 512 和 32768 full causal 均通过未分片 FA3 对照，
每个 rank 的 trace 均记录到 9 次 P2P copy 和 1 个 attention kernel。
多卡验证日志位于 `$MY_DFS/work/mylws/outputs/my_qwen3_moe/ce-ed468579/`。

以下为优化版 `589a805` 的历史数据。普通 Ulysses 使用 NCCL all-to-all + FA3。8 组测试中，`tl` 相比普通 Ulysses 的吞吐均有提升。
32K SWA 512 下 CP2 提升 53.5%，CP4 提升 20.6%。固定 TileLang kernel 和通信分组，仅将
`tl_wait` 改为 `tl`，对应提升 3.8% 和 5.0%。Full 32K 下单独 overlap 的收益不足 0.3%。

单机 H20 NV18，PyTorch 2.13.0+cu130、NCCL 2.29.7、FA3 3.0.1、TileLang 0.1.12、cuda-bindings 13.4.4。BF16，32Q/4KV，D=128，4K 为 [1023, 3073]，32K 为单篇 32768。

预热 10 次，轮换各路径顺序，每轮 20 次，取每轮较慢 rank 的平均 wall time，再取 7 轮中位数。全部输出先对照未分片 FA3，tl 与 tl_wait 逐元素相同。吞吐增幅按对照耗时除以 tl 耗时再减一计算。

| CP |输入 | NCCL ms | CE1 ms | CE2 ms | tl_wait ms | tl ms | vs NCCL | vs 最快 CE + FA3 | vs tl_wait | tl 快于 tl_wait 轮数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 4K Full | 1.0738 | 0.4816 | 0.6538 | 0.5192 | 0.4876 | +120.23% | -1.22% | +6.49% | 7/7 |
| 2 | 4K SWA512 | 1.0816 | 0.4043 | 0.6661 | 0.2901 | 0.2581 | +319.09% | +56.64% | +12.41% | 7/7 |
| 2 | 32K Full | 32.2015 | 31.6222 | 31.4540 | 31.4025 | 31.3248 | +2.80% | +0.41% | +0.25% | 7/7 |
| 2 | 32K SWA512 | 2.6258 | 2.0485 | 1.8658 | 1.7755 | 1.7108 | +53.49% | +9.06% | +3.78% | 7/7 |
| 4 | 4K Full | 1.1623 | 0.5569 | — | 0.3477 | 0.3212 | +261.87% | +73.36% | +8.24% | 7/7 |
| 4 | 4K SWA512 | 1.1529 | 0.5559 | — | 0.2883 | 0.2706 | +326.02% | +105.43% | +6.53% | 7/7 |
| 4 | 32K Full | 16.3775 | 16.1420 | — | 16.0385 | 16.0019 | +2.35% | +0.88% | +0.23% | 7/7 |
| 4 | 32K SWA512 | 1.5034 | 1.3442 | — | 1.3096 | 1.2467 | +20.59% | +7.82% | +5.04% | 7/7 |

复测时去掉上面命令中的 `--trace-dir`，统一用 `--iters 20`。Full 省略 `--window-size`。
原始样本见 `$MY_DFS/work/mylws/outputs/my_qwen3_moe/ce-ed468579/multiperf.log`。

#### 最小改动版

从 `myfa_varlen_sw_sinks_fwd` 复用 CTA 布局、正序 KV 遍历和 D128 的 64×64 tile、128 threads、3 stages。
CTA 等待 peer 的输入信号，直接写回 O。为兼容现有 packed 测试，保留非对齐窗口和 K/V 尾块隔离，
并处理 SWA 首块整行不可见时后续 logits 极低的情况。CP2、CP3、CP4 均通过 `test_cp_tile.py`。

在 H20 上，相比 NCCL + TileLang，最小版在 4K 的四组测试中均有加速。
32K SWA512 下，CP2 和 CP4 的吞吐分别提高 25.5% 和 27.3%，32K Full 则分别下降 2.5% 和 2.3%。
相比优化版 `589a805`，最小版在这八组测试中的吞吐下降 12.0%～45.6%。

单层 BF16 forward 使用 32 个 Q heads、4 个 KV heads、head_dim 128。每种 CP 在同一进程组复用输入与 CE workspace，先对照未分片 FA3，
再按上面的 10 次预热、7 轮 × 20 次计时。下表为 ms，后三列为最小版 overlap 相对各对照的吞吐变化。
4K 为 1023+3073，32K 为 32768。
普通 Ulysses 用 NCCL all-to-all 和原版 `myfa_varlen_sw_sinks_forward`，关闭 sinks，仍输出 LSE。
最小版和优化版都直接写回 O，不输出 LSE。仅最后一列固定计算 kernel，比对输入通信是否重叠。
`--impl tl` 只计时 `nccl_tl`、`tl_wait` 和 `tl`，FA3 用于正确性校验。原版 SWA 的窗口
须能被 `min(64, window_size)` 整除，127 窗口仅在 CE 单测中覆盖。

| CP | 输入 | NCCL + TileLang | 589a805 | 最小版等待全部输入 | 最小版 overlap | 相比 589a805 | 相比 NCCL + TileLang | 单独 overlap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 4K SWA512 | 1.3456 | 0.2597 | 0.4572 | 0.4421 | -41.3% | +204.3% | +3.4% |
| 2 | 4K Full | 1.3314 | 0.4910 | 0.8261 | 0.8121 | -39.5% | +63.9% | +1.7% |
| 2 | 32K SWA512 | 3.9891 | 1.7278 | 3.2196 | 3.1778 | -45.6% | +25.5% | +1.3% |
| 2 | 32K Full | 43.7545 | 31.3331 | 44.8938 | 44.8583 | -30.2% | -2.5% | +0.1% |
| 4 | 4K SWA512 | 1.3855 | 0.2602 | 0.3144 | 0.2959 | -12.0% | +368.2% | +6.3% |
| 4 | 4K Full | 1.3809 | 0.3242 | 0.5136 | 0.5003 | -35.2% | +176.0% | +2.7% |
| 4 | 32K SWA512 | 2.2275 | 1.2434 | 1.8772 | 1.7501 | -28.9% | +27.3% | +7.3% |
| 4 | 32K Full | 22.3395 | 15.9767 | 23.0024 | 22.8628 | -30.1% | -2.3% | +0.6% |

另一次对照仅将最小版的配置调回 128×128 tile、256 threads、2 stages。以下各列耗时来自同一轮，单位为 ms。

| CP | 输入 | 589a805 | 最小版 | 仅调配置 | 调配置后相比 589a805 的吞吐变化 |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 | 4K SWA512 | 0.2626 | 0.4416 | 0.3779 | -30.5% |
| 2 | 4K Full | 0.4922 | 0.8113 | 0.7911 | -37.8% |
| 2 | 32K SWA512 | 1.7214 | 3.1801 | 2.5979 | -33.7% |
| 2 | 32K Full | 31.3230 | 44.8889 | 40.2612 | -22.2% |
| 4 | 4K SWA512 | 0.2618 | 0.2965 | 0.2716 | -3.6% |
| 4 | 4K Full | 0.3239 | 0.5019 | 0.5103 | -36.5% |
| 4 | 32K SWA512 | 1.2462 | 1.7482 | 1.4711 | -15.3% |
| 4 | 32K Full | 15.9747 | 22.9109 | 20.7076 | -22.9% |

复测当前版本用上面的 `benchmark_ce.py --impl tl` 命令。两次同进程对照的日志分别为
`$MY_DFS/work/mylws/outputs/my_qwen3_moe/ce-ed468579/tcheck.log` 和同目录的 `cfgcheck.log`。
