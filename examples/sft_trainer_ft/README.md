# 用 TorchFT 弹性扩缩 FSDP2 SFT

参考 GCore `tasks/math_rl_v4/yaml/math_sft_fsdp2.yaml` 的数学 SFT 任务。
用 [Qwen2.5-Math-1.5B](https://huggingface.co/Qwen/Qwen2.5-Math-1.5B) 全参数训练
[NuminaMath-CoT](https://huggingface.co/datasets/AI-MO/NuminaMath-CoT)，不依赖 GCore 或 Ray。

每台机器运行一个独立的 8 卡 FSDP2 replica。组内用 NCCL 做 AllGather 和 ReduceScatter，
组间用 TorchFT 的 NCCL ProcessGroup 对相同 rank 的梯度 shard 做 AllReduce。
增加或移除整台机器时，固定组的 FSDP2 mesh 和进程都保持不变。

## 两台机器复现

两台 Linux 机器各有 8 张可见 GPU，能互相访问 TorchFT 的 TCPStore、gRPC、HTTP 和 NCCL 端口。
只在可信的内网运行。先安装 CUDA 版 PyTorch 2.13.0，再从仓库根目录安装示例依赖。
使用同一 Python 环境中的 `torchft_lighthouse`，不要同时安装 `torchft` 和 `torchft-nightly`。
示例固定使用包含 [TorchFT #378](https://github.com/meta-pytorch/torchft/pull/378) 的 nightly。
在 0.3.1 上遇到过旧的 timeout 回调中止新建的 NCCL communicator。

```bash
python -m pip install -r examples/sft_trainer_ft/requirements.txt
```

两台机器都要有相同的本地模型和 tokenizer 文件、相同的 JSONL 文件及顺序。
每行包含 `problem` 和 `solution`。40 步至少需要 1,280 行。
将下方变量替换为实际值，分别在两台机器上运行，固定节点用 `NODE_RANK=0`，超卖节点用 `NODE_RANK=1`。

```bash
export NODE_RANK=0
export NODE_IP=10.0.0.1                   # 本机可达 IP，第二台改为它自己的地址
export LEADER=10.0.0.1                    # 两台都填固定节点 IP
export RUN_DIR=/shared/runs/sft-ft-001    # 两台相同，由固定节点新建
export MODEL=/models/Qwen2.5-Math-1.5B
export DATA=/datasets/NuminaMath-CoT/train
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false

python examples/sft_trainer_ft/demo.py \
    --node-rank "$NODE_RANK" --leader "$LEADER" --run-dir "$RUN_DIR" \
    --model "$MODEL" --data "$DATA" --steps 40 --gbs 32 --check
```

多网卡环境把 `NCCL_SOCKET_IFNAME` 设为实际通信网卡。默认用端口 29510 启动 Lighthouse，
每台机器用 29511 组建本机进程组，可用 `--port` 一起调整。复跑请换一个新的 `RUN_DIR`。

### 怎样判断扩缩容成功

[demo.py](demo.py) 在训练进程之外模拟节点被收回，只向本次创建的超卖组子进程发送信号。
共享目录只存启动和退出标记，不参与 checkpoint 传输。

1. 固定组单独提交一步，外部脚本拉起第二组，DP 从 8 变为 16。
2. 两组共同提交两步后，超卖组进入下一步。外部脚本向这组 8 个进程发送 `SIGKILL`。
3. 固定组记录 `RETRY`，重新组网，在 DP 8 下提交相同的 `step` 和 `samples`。故障期间可能打印 NCCL abort 和 TorchFT 的异常栈。
4. 超卖组以新进程加入，`RESTORE` 显示从健康组收到的 Adam step，DP 回到 16。

两台命令都应正常退出，固定组末尾输出 `PASS dp=[8, 16, 8, 16] commits=40`。
具体切换步数取决于启动和传输耗时。若任务结束得太早，可增大 `--steps`，上限为原任务的 200 步。

两台机器给 `demo.py` 传相同的 `--kill-at`，可以复现不同的故障时机。外部 launcher
在超卖组完成两个 16 卡 step 后，等待该组 rank 0 的一条进度日志，再向整个组发信号。

| 参数 | 等待的日志 | 含义 |
| --- | --- | --- |
| `begin`（默认） | `BEGIN` | 已完成 quorum 和 batch 准备 |
| `micro` | `MICRO` | 第一轮 backward 已同步 CUDA，当前 step 还有后续 microbatch，要求 GBS 大于总卡数 |
| `voted` | `VOTED` | 超卖组已通过投票，固定组如果顺利完成本步，缩容时会打印 `SURVIVED` |

后两种模式只对被抢占组打开 `--trace`。日志触发与实际收到信号有时差，不能据此确定中断了哪条 CUDA 指令。

### 故障发生时从哪一步恢复

假设固定组已经完成第 K 步的 AdamW 更新，第 K+1 步发生抢占。

- **跨组同步失败时**，`should_commit()` 返回 False，固定组跳过更新，参数和 AdamW 动量仍在第 K 步。
  下次尝试先重新组网，按 K 确定同一批样本和 LR，清空梯度，重算整个 global batch。
  部分完成的 microbatch 也会重算。固定组无需读盘或拷回旧权重。
- **固定组已拿到完整梯度且投票通过时**，可以完成 K+1 的更新，继续 K+2。
  TorchFT 的[投票范围是单个 replica](https://github.com/meta-pytorch/torchft/blob/85fbd2f17be44c399127139b369a726af5347f70/torchft/manager.py#L965-L978)。
  Manager 在调用方执行 `optimizer.step()` 前推进步号，不能回滚执行了一半的 AdamW 更新。
- **超卖组重启时**，各进程先从预训练权重初始化，再在同步 quorum 中，从进度最新的完整 replica
  按对应 rank 通过 HTTPTransport 获取内存 checkpoint，包含 model、optimizer 和 Manager 进度。
  [elastic.py](elastic.py) 检查 Adam step 和各 rank 的步号，下一次 forward 使用恢复后的状态。
  固定组可在新进程启动期间继续训练，所以恢复的步号可能比掉线时更靠后。

demo 的跨组 ProcessGroup timeout 是 20 秒，故障到重新提交的时间还包含组网和重算等开销。
固定组和 Lighthouse 必须存活。没有完整副本可用、固定组自身部分更新失败、超过重试上限或恢复检查失败时，
此 demo 不能保证继续训练。全任务重启需要另外保存持久化 checkpoint。

## 独立启动训练进程

要自己控制第二台机器的上下线，可以跳过 `demo.py`。在固定节点单独启动一个 Lighthouse，
然后在各节点分别用当前 Python 环境启动 `torchrun`。每个节点用不同的 `NODE_RANK`，每组有自己的 rendezvous。
所有节点共享 `LEADER`、训练数据、模型和训练参数，不需要 `RUN_DIR`。

```bash
# 固定节点的独立终端
torchft_lighthouse --bind 0.0.0.0:29510 --min_replicas 1 --join_timeout_ms 2000
```

```bash
# 各节点，环境变量沿用上面的设置
export TORCHFT_LIGHTHOUSE="http://$LEADER:29510"
export TORCH_NCCL_NONBLOCKING_TIMEOUT=180 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m torch.distributed.run --standalone --nproc-per-node=8 \
    examples/sft_trainer_ft/main.py --replica "$NODE_RANK" \
    --model "$MODEL" --data "$DATA" --steps 40
```

## 训练语义

- [data.py](data.py) 按文件名和行号读取固定数据前缀，省略原任务的 shuffle。沿用 system prompt、chat template 和 prompt mask，只监督答案与 `<|im_end|>`。shift 一次后保留末尾最多 4,096 个 token，micro batch size 为 1，无需补齐到固定长度。
- [elastic.py](elastic.py) 使用同步 quorum。各组先从相同预训练权重启动，落后组通过 TorchFT HTTPTransport 获取相同 rank 的 model 和 optimizer state。按恢复后的已提交步数定位下一个 global batch。模型和 AdamW 状态用 FP32，计算用 BF16。
- [main.py](main.py) 每个进程对当前 global batch 做 tokenize，以得到一致的有效 token 总数 `N`。本轮的 DP rank 决定各进程实际计算哪些样本。最后一轮不足时空位仅做零损失的 forward/backward，使 collective 顺序一致。
- 对每个 microbatch，反传 `CE_sum × 组内 GPU 数 / N`。FSDP2 在组内取平均，hook 在组间求和，所以最终梯度对应 global token mean。投票失败丢弃梯度，投票成功才做梯度裁剪和 AdamW 更新。LR 按已提交步数做 200 步线性 warmup，峰值为 `2e-5`。
- `--check` 在每步更新前暂存梯度，同一权重下每个 replica 用组内 FSDP2 重算完整 batch。比较 loss 和裁剪前的全部梯度 shard，要求 loss 绝对误差和梯度相对 L2 误差都小于 `1e-5`，再恢复原梯度更新。
  长测可改用 `--check-steps 58 59 183 200` 只检查选定步数。两个选项均不传时关闭参考计算，均不能和 `--perf` 同时使用。

演示要求各组使用相同的分片布局。

## 测性能

固定 GBS 32、microbatch 1、长度上限 4,096。每步完成 AdamW 后同步 CUDA，
前 10 步预热，计时从第 10 步提交后到第 50 步提交后，含 tokenize、quorum、通信、重试和更新。
不含启动和初次模型加载。用同一批 1,600 条数据，关闭会额外做一次前反向的 `--check`。

以下命令在仓库根目录按组分别运行。8 卡用固定节点，16 卡同时在两台节点执行。
复用前文的模型、数据、IP 和环境变量。

```bash
export TORCH_NCCL_NONBLOCKING_TIMEOUT=180 CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_DEVICE_MAX_CONNECTIONS=8 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
workload=(examples/sft_trainer_ft/main.py --model "$MODEL" --data "$DATA"
          --steps 50 --gbs 32 --perf --warmup 10)

# 原生 8 卡 FSDP2
python -m torch.distributed.run --standalone --nproc-per-node=8 "${workload[@]}" --native

# 原生 16 卡 HSDP，mesh 为 (replicate=2, shard=8)
python -m torch.distributed.run --nnodes=2 --node-rank "$NODE_RANK" \
    --master-addr "$LEADER" --master-port 29520 --nproc-per-node=8 "${workload[@]}" --native

# TorchFT 稳态，先在固定节点的独立终端启动 Lighthouse。8 卡填 1，16 卡填 2。
torchft_lighthouse --bind 0.0.0.0:29510 --min_replicas 2 --join_timeout_ms 2000 --quorum_tick_ms 50

# 对应的每台节点各运行一个独立组
export TORCHFT_LIGHTHOUSE="http://$LEADER:29510"
python -m torch.distributed.run --standalone --nproc-per-node=8 "${workload[@]}" --replica "$NODE_RANK"
```

同一时间只跑一种配置，每轮结束后关闭对应的 Lighthouse。测弹性训练时用开头的 `demo.py` 命令，
替换为 `--steps 50 --gbs 32 --perf --warmup 10`，由它单独管理 `min_replicas=1` 的 Lighthouse。

- `PERF` 取本组最慢 rank 的区间耗时。稳态 16 卡 TorchFT 取两个组中更长的耗时，
  相同 global batch 的 token 只计一次。弹性训练只读固定组的完整区间，缺少完整区间的组输出 `PERF_SKIP`。
- `input_tok_s` 统计实际输入模型的 token，包含 prompt。`target_tok_s` 只计参与 loss 的 token。
  两者都不计空位、失败重试和重复数据。
- `COMMIT` 中 `step_ms` 只包含成功尝试。`quorum_ms` 包括重组、恢复检查和安装 hook，
  `data_ms` 是 batch 准备，`fb_ms` 包括前反向、梯度和统计量通信及投票，
  `update_ms` 包括裁剪与 AdamW。相邻成功提交的 `elapsed_s` 差值才包含之前失败的尝试。

## 验证

2026-12-29 在两台各 8 张 RTX PRO 5000 72GB Blackwell 上验证，Python 3.12.8、PyTorch 2.13.0+cu130、
NCCL 2.29.7、TorchFT nightly 2026.12.29、Transformers 5.16.1。训练数据取 NuminaMath-CoT 训练集首个 JSONL 分片。

按上面的 40 步命令运行，固定组 rank 0 的 PID 不变。第 9 步扩到 16 卡，第 11 步被抢占，
同一步在 8 卡重算样本 `[320,352)`，第 19 步回到 16 卡。共提交 1,280 条样本，550,400 个有效 token。

| 对照 | 最大 loss 绝对误差 | 最大梯度相对 L2 误差 | 最大梯度元素绝对误差 |
| --- | ---: | ---: | ---: |
| 弹性训练与当步同权重的 8 卡参考计算 | 0 | 1.331e-8 | 1.863e-9 |
| 8 卡调用 GCore 原 CE loss 与示例的计算 | 2.199e-8 | 0 | 0 |

另从初始权重单独运行 40 步固定 8 卡 FSDP2，不加载 TorchFT。逐步 token 数相同，loss 和裁剪前 grad norm 在日志的 9 位小数内一致。
GCore 对照调用原任务的数据处理、shift 和 `fsdp2_cross_entropy_loss`，未启动完整的 GCore 作业。
对同一批 1,280 条样本，分别按 4,096 和 128 的长度上限比较有效输入与监督标签，2,560 次检查全部通过。

将示例参数换为 `--steps 50 --gbs 19 --seq-len 512 --check`，重复上述掉卡和恢复流程。
19 不能被 8 或 16 整除，50 步共提交 950 条样本，328,331 个有效 token，loss 和梯度均通过对照。
关闭 `--check` 后，独立 `torchrun` 入口完成 40 步，外部故障注入用 `--steps 48 --gbs 32` 再次通过。

PyTorch 2.13 的自定义 AllReduce hook 需要保护 ReduceScatter 输出的跨 stream 生命周期，见
[PyTorch #198804](https://github.com/pytorch/pytorch/pull/198804)。

日志位于 `$MY_DFS/work/mylws/outputs/sft_trainer_ft/20261229-ft.Fqw8jJ/`。
主实验见 `scale2.log`，逐步对照见 `alignment-40-steps.csv`。

### 稳态性能

同一环境和数据，单机 8 卡分片，跨机复制。每种配置独立运行 3 次，每次 50 步，前 10 步预热。
计时区间内共 1,280 条样本，698,730 个输入 token，546,850 个监督 token。
下表的平均步时和吞吐均取三轮结果的中位数。P95 取固定节点 rank 0 三轮共 120 个提交间隔的第 114 小值。

| 训练配置 | 平均 ms/步 | P95 ms | 输入 token/s | 监督 token/s |
| --- | ---: | ---: | ---: | ---: |
| 原生 FSDP2 8 卡 | 1,095.0 | 1,144 | 15,953 | 12,485 |
| TorchFT 8 卡 | 1,100.0 | 1,173 | 15,880 | 12,428 |
| 原生 HSDP 2 × 8 卡 | 643.6 | 694 | 27,140 | 21,240 |
| TorchFT 2 × 8 卡 | 674.3 | 844 | 25,908 | 20,276 |

固定 GBS 32，以各自 8 卡吞吐为分母，强扩展效率为 `16 卡吞吐 / (2 × 8 卡吞吐)`。
原生 FSDP2 → HSDP 加速 **1.701×**，效率 **85.06%**。TorchFT 加速 **1.631×**，
效率 **81.57%**，低 **3.49 个百分点**。同为 16 卡，TorchFT 达到原生 HSDP 吞吐的 **95.46%**。
相比同卡数的原生对照，TorchFT 平均步时分别增加 0.46% 和 4.76%。16 卡 TorchFT 有 5 个提交间隔超过 1 秒，
原生 HSDP 没有。12 轮逐步对照原生 8 卡，样本、token 数、LR 相同，loss 和裁剪前 grad norm 在日志的 9 位小数内一致。

### workload 对扩展效率的影响

2026-12-30 在同一台固定节点和同一台扩容节点上补测。每行的原生与 TorchFT 使用相同的样本和超参数，
吞吐单位为全局输入 token/s。原始 GBS 32 是上表的 3 轮中位数，其余配置各跑 1 轮，
小幅差异只用于判断趋势。最后一列比较同为 16 卡的吞吐。
相同 workload、相同 DP 的 12 对运行中，原生和 TorchFT 的 loss、裁剪前 grad norm 在日志的 9 位小数内逐步一致。

| 数据与 GBS | 原生 8 → 16 卡 | TorchFT 8 → 16 卡 | 原生扩展效率 | TorchFT 扩展效率 | 16 卡 TorchFT / 原生 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原始，32 | 15,953 → 27,140 | 15,880 → 25,908 | 85.06% | 81.57% | 95.46% |
| 原始，64 | 16,163 → 27,843 | 16,117 → 26,711 | 86.13% | 82.87% | 95.94% |
| 短样本，32 | 16,625 → 28,680 | 16,639 → 27,433 | 86.25% | 82.44% | 95.65% |
| 长样本，32 | 45,095 → 76,910 | 44,948 → 74,571 | 85.28% | 82.95% | 96.96% |

- 原始样本平均 546 token，范围 81–2,522。GBS 64 用 `--steps 25 --warmup 5`，
  和 GBS 32 的 50 步测试都只统计样本 `[320,1600)`。microbatch 始终为 1，
  每个 microbatch 都同步梯度。增加 GBS 会增加同步次数。
- 固定每卡每步 4 条样本，从 8 卡 GBS 32 到 16 卡 GBS 64，按吞吐计算的弱扩展效率为原生 87.27%、TorchFT 84.10%。
- 短、长两组均为 NuminaMath-CoT 完整样本。计时区间短组平均 542 token，范围 512–575，
  长组平均 1,968 token，范围 1,789–2,306。不同分组的样本内容也有变化，不能把全部差异归因于长度。
- 长组 16 卡 TorchFT 吞吐约为原始组的 2.88 倍，8 卡也提高到 2.83 倍，所以扩展效率只提高了 1.38 个百分点。
  每个 rank 都 tokenize 整个 global batch。长组 8 卡和 16 卡 TorchFT 的数据准备均约 111 ms/步。
- 原始 16 卡测试中，配对同一轮相同步号，TorchFT 每轮最慢的两步合计比原生多用 2.93 秒，
  约占三轮累计差值 3.76 秒的 78%。这是按固定节点 rank 0 的相邻提交间隔做的事后统计，所有慢步都计入吞吐。

补测目录为 `$MY_DFS/work/mylws/outputs/sft_trainer_ft/scale.20261230.21MjyX/`。
`scaling.csv` 比较扩展效率，`runs.csv` 和 `stage-times.csv` 记录计时，`accuracy.csv` 逐组核对数值。
复现选样时，将补测目录赋给 `BENCH`。导出环境变量 `MODEL`、`SOURCE_DATA`（原始训练集目录）、`RUN`（新建的空目录），
在仓库根目录用 `PYTHONPATH=examples/sft_trainer_ft python "$BENCH/workload.py"` 生成两份 JSONL。
将每份文件放在各自的空目录，分别作为 `--data`，复用前面的 50 步命令。

### 50 步故障注入

上述环境中分别用三种 `--kill-at` 跑一次。计时取固定组 rank 0 相邻两次提交的间隔，
起点是第 15 步完成，终点是第 16 步完成，包含检测故障、重组和训练本身。

| 信号触发点 | 固定组行为 | 失败尝试 | 15 → 16 提交间隔 | 11–50 步总耗时 |
| --- | --- | ---: | ---: | ---: |
| 第 16 步 `begin` | 8 卡重算第 16 步 | 21.15 s | 23.12 s | 73.76 s |
| 第 16 步 `micro` | 8 卡重算第 16 步 | 21.20 s | 22.91 s | 74.95 s |
| 第 15 步 `voted` | 16 卡梯度提交第 15 步，8 卡继续第 16 步 | 无 | 7.36 s | 58.53 s |

前两次均触发了 20 秒跨组通信 timeout，重算的样本都是 `[480,512)`。第三次没有重算，
第 16 步的 `quorum_ms` 为 6,285 ms。三次都是固定组在 8 卡上继续提交到第 28 步，
恢复组从 `adam_step=28` 入组，第 29 步回到 16 卡。第 28 到第 29 步的提交间隔为 7.22–7.40 秒，
其中包括同步恢复、重新组网和第一步训练。新组首次更新还会导致固定组在下一次 quorum 等待。
三次的所有步均与原生 8 卡对照逐步核对了样本、token 数、LR、loss 和裁剪前 grad norm，
在日志精度内一致。以上只模拟进程组被整体杀掉，网络分区和机器断电未测。

### 200 步训练的累计耗时

将 `--steps` 改为 200，每个配置独立运行一次。每轮 6,400 条样本，计时区间为第 11–200 步，
共 3,284,872 个输入 token 和 2,559,303 个监督 token。弹性组使用 `--kill-at micro`。

| TorchFT 配置 | 计时区间耗时 | 输入 token/s | 监督 token/s | 相对固定 8 卡吞吐 |
| --- | ---: | ---: | ---: | ---: |
| 固定 8 卡 | 207.68 s | 15,817 | 12,323 | 1.00× |
| 固定 16 卡 | 129.94 s | 25,280 | 19,696 | 1.60× |
| 8 → 16 → 8 → 16 卡 | 179.10 s | 18,341 | 14,290 | 1.16× |

第 15 步首次扩容，第 17 步完成首轮 backward 后超卖组被杀，固定组用 8 卡重算 `[512,544)`，
相邻提交间隔 23.01 秒。超卖组重启后从固定组取得第 29 步的状态，第 30 步恢复 16 卡。
按固定节点 rank 0 的 `elapsed_s` 从第 10 步提交后计算，弹性组到第 50 步仍比固定 8 卡多用 31.44 秒，
第 128 步追平并持续领先，第 200 步少用 28.58 秒。追平点取决于这次的掉组时机、机器和数据，
不能直接用作调度阈值。

**同权重的梯度校验与独立训练轨迹是两种比较。** 与固定 8 卡独立训练相比，弹性组从第 58 步起的
grad norm、第 59 步起的 loss 出现可见差异，200 步内最大绝对差分别为 0.09105 和 0.0008042。
无故障的固定 16 卡训练从第 55 步也出现差异。三轮使用相同的样本、监督 token 数和 LR。
改变 DP 会改变梯度求和次序，浮点舍入误差可能随更新累积，独立训练不保证逐位一致。

额外在相同的 16 卡上运行原生 HSDP 200 步，计时区间耗时 121.59 秒，输入吞吐 27,017 token/s。
对比固定 16 卡 TorchFT，200 步的 loss 和裁剪前 grad norm 在日志的 9 位小数内逐步一致。
例如第 183 步，原生 16 卡和 TorchFT 16 卡的 grad norm 均为 0.555832207，
弹性组为 0.554507613，固定 8 卡为 0.645557404。

另跑一轮 200 步弹性校验，将 `--perf --warmup 10` 替换为以下参数，保持 `--kill-at micro`。

```bash
--check-steps 40 50 51 52 53 54 55 56 57 58 59 60 75 100 125 150 175 180 181 182 183 184 185 195 200
```

这轮第 16 步掉组，第 29 步恢复 16 卡。25 个指定步分别在两个 replica 上重算完整梯度，
50 次检查中 loss 绝对误差均为 0，最大梯度相对 L2 误差为 2.072e-8，最大元素绝对误差为 1.863e-9。
第 183 步的相对 L2 误差为 1.604e-8。校验使用该轮当步的权重，未保存或加载计时轮的权重。

### 性能日志

上述日志目录下的 `perf.HUskD5/` 保存各轮原始输出和 CSV。

| 文件 | 内容 |
| --- | --- |
| `summary.csv`、`runs.csv`、`steps.csv` | 50 步任务各配置汇总、各轮及逐步数据，稳态配置的后缀 a、b、c 表示三次独立启动 |
| `transitions.csv` | `dropa`、`microa`、`voteda` 的 DP 切换、失败尝试和恢复步号 |
| `long-runs.csv`、`long-steps.csv`、`long-transitions.csv` | 200 步任务的计时、逐步指标及弹性切换 |
| `cumulative.csv`、`trajectory.csv` | 累计时间差、独立训练的 loss 和 grad norm 对照 |
| `checked-gradients.csv` | 同一权重下完整梯度的逐步误差，两组分别记录 |
