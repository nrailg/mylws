# Lightweight libs

每个子目录放一个独立的 lib，将 `src` 加入 `PYTHONPATH` 后使用。

## my_qwen3_moe

[并行训练](my_qwen3_moe/para.py)的 CP1 和 [Ulysses](my_qwen3_moe/cp.py) 共用 FlashAttention 3 varlen。
环境需安装 Transformers 能识别的 `flash-attn-3`，模型要求 `attention_dropout=0`。
Qwen3-30B-A3B 有 32 个 Q heads 和 4 个 KV heads，CP size 必须同时整除两个 head 数。

在两张 GPU 上直接验证 `_ulysses_attention_forward`，无需构建模型、加载 checkpoint 或启动 Ray。
模型级的 logits、loss 和梯度范数对照见 [test_para.py](../tests/my_qwen3_moe/test_para.py)。

```bash
PYTHONPATH=src python -m pytest -q tests/my_qwen3_moe/test_cp.py
```

2026-12-25 在两张 H20 上使用 PyTorch 2.13.0+cu130、NCCL 2.29.7、Transformers 5.16.1 和
`flash-attn-3` 3.0.1 通过测试。对 BF16 pack `[1023, 3073]`，CP2 的 full causal 和 SWA 512
在 `deterministic=True` 下的输出及 `dQ/dK/dV` 与未分片 FA3 逐元素一致。
SWA 只用于独立测试，模型仍沿用 checkpoint 的 attention 配置。

### 独立 CE 实验

[attn_cp_ceo_ulysses](my_qwen3_moe/cp_ceo.py) 用 FA3 计算每组完整的 GQA heads。
[CEExchange](my_qwen3_moe/ce_exchange.py) 在同机 GPU 间通过 symmetric memory 和
`cudaMemcpy2DAsync` 交换 head slice，`cuStreamWriteValue32` / `cuStreamWaitValue32` 通知对端。
每轮先等对端允许复用 buffer，再按组发布输入到达和结果返回信号。不同轮次使用递增的 epoch。
一阶 backward 交换 dO，调用 FA3 的 `_flash_attn_backward`，再把 dQ/dK/dV 按 token 发回。

```python
from my_qwen3_moe.ce_exchange import CEExchange
from my_qwen3_moe.cp_ceo import attn_cp_ceo_ulysses

with CEExchange(group, local_tokens=q.size(0), q_heads=32, kv_heads=4, head_dim=128) as exchange:
    out = attn_cp_ceo_ulysses(exchange, q, k, v, cu_seqlens, max_seqlen, deterministic=True)
    out.backward(dout)
```

- 需要同机 P2P、NCCL ProcessGroup、PyTorch symmetric memory、`cuda.bindings` 和 FA3 3.0.1。
  初始化前绑定当前 GPU。各 rank 等长切分 token，BF16 输入为本地 `[T/P, H, 128]`，每行 head 和 D 连续。
  CP size `P > 1`，KV head 数必须是 `P × num_groups` 的整数倍。默认能分两组就用两组，否则用一组。
  例如 4 个 KV heads 在 CP2 上可用 1 或 2 组，在 CP4 上只能用 1 组。
- 各 rank 使用相同的完整 pack metadata。`cu_seqlens` 是从 0 到 T 递增的 CUDA int32 前缀和，
  `max_seqlen` 是最长文档长度。调用者保证值正确，热路径不读回 GPU 检查。默认 full causal，
  `window_size` 包含当前 token。
- 同形状的各层可顺序复用同一个 `CEExchange` 的 buffer 和 stream。将 `with` 放在训练循环外，
  每次调用可用 `overlap=False` 切换到串行调度。
- 仅支持 eager。各 rank 在创建实例的 stream 上以相同顺序调用 forward 和 backward，并在退出
  `with` 前完成反向。返回的 tensor 独立于复用的 workspace。若某个 rank 提前退出，其余 rank
  的设备端 wait 不会自动超时，需由分布式 launcher 一起终止。

```bash
PYTHONPATH=src python -m pytest -q tests/my_qwen3_moe/test_cp_ceo.py
```

[attn_cp_ceo_ulysses_tl](my_qwen3_moe/cp_ceo_tl.py) 复用相同的输入和通信区，另需 TileLang 0.1.12。
仅支持 forward。在 `torch.no_grad()` 下调用
`attn_cp_ceo_ulysses_tl(exchange, q, k, v, cu_seqlens, max_seqlen)`。
[单个 attention kernel](myfa/myfa_varlen_cp_ceo_ulysses.py) 中的 CTA 只在读取对端数据时等待对应的 IN，
直接把 O 的每一行写到 token owner。调用 stream 等待所有 peer 写完再复制出独立的 O。

```bash
# 完整测试需要 4 张 GPU。CP3 使用 6 个 KV heads 验证跨三个 shard 的 tile。
# 仅测 CP2 时，使用节点 'tests/my_qwen3_moe/test_cp_tile.py::test_tile_ulysses[2]'。
PYTHONPATH=src python -m pytest -q tests/my_qwen3_moe/test_cp_tile.py
```

[单层计时、显存与 CUDA trace](../examples/my_qwen3_moe/README.md)

## my_gemm

`from my_gemm import my_gemm`，调用 `C = my_gemm(A, B)` 计算 `A @ B`。输入为同一 CUDA 设备上的 BF16 矩阵，形状分别为 `[M, K]` 和 `[K, N]`，输出为 `[M, N]`。三个维度均须大于零，支持非连续输入和尾块。

TileLang NN kernel 用 `T.dynamic` 声明 `M`、`N`、`K`，不同形状复用同一份编译结果。forward 计算 `A @ B`，backward 按需计算 `dC @ B.T` 和 `A.T @ dC`，均用 FP32 累加并返回 BF16。每次调用先将操作数转为连续矩阵，再断言首地址和行步长均按 16 字节对齐。对 BF16，forward 要求 `K` 和 `N` 是 8 的倍数，计算 `dB` 时还要求 `M` 是 8 的倍数。

### my_grouped_mm

按 `C = A @ B` 记。输入 `A[M, K]` 按 expert 排列，权重 `B[E, K, N]` 连续，输出为 `C[M, N]`。M 是所有 expert 的 token 行数之和，K 和 N 分别是输入和输出宽度。输入与输出均为 CUDA BF16，kernel 使用 FP32 累加，支持一阶 autograd。[PyTorch grouped_mm 接口](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.grouped_mm.html) · [TileLang grouped GEMM 示例](https://github.com/tile-ai/tilelang/blob/3f01780f093cc5f6691d106da287a0eeb8e51ad3/examples/grouped_gemm/example_grouped_gemm_bwd.py)

`offs` 是同一设备上长度为 E 的连续 `int32` tensor，按非递减顺序记录每组的累计结束位置，最后一项为 M。例如 `[2, 2, 6, 8]` 对应 2、0、4、2 行。对 expert `g` 分到的行 `s:e`，计算如下。

| 阶段 | 计算 | kernel |
| --- | --- | --- |
| Fwd | `C[s:e] = A[s:e] @ B[g]` | group M |
| backward | `dA[s:e] = dC[s:e] @ B[g].T` | group M |
| backward | `dB[g] = A[s:e].T @ dC[s:e]` | group K |

group M 和 group K 按本次矩阵乘法的分组维度命名。计算 `dB` 时，原来 M 维上的 token 成了归约维度，每组产生一块权重梯度。空组的权重梯度为零。

```python
from my_gemm import my_grouped_mm

C = my_grouped_mm(A, B, offs=offs)
C.backward(dC)  # A.grad 为 dA，B.grad 为 dB（A 和 B 均为需要梯度的叶子 tensor）
```

Qwen3.8-Flash-Next 的 expert 权重 `W` 按 `[E, N, K]` 存储，使用前取 `B = W.mT.contiguous()`。`gate_up_proj` 为 `[512, 1280, 2560]`，`down_proj` 为 `[512, 2560, 640]`。[模型定义](../archived/model/qwen4_exp/modeling_qwen4_exp.py#L1023-L1036) · [Checkpoint 配置](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/config.json)

#### Hopper 上的调度

JIT 按 expert 数和特征宽度编译，M 在运行时传入。两个输入的首地址均按 16 字节对齐时，SM90 上的常用宽度可以使用 TMA 和 warp specialization。

- group M 每个 CTA 只算一个输出 tile。CTA 扫描 `offs`，扣除前面各组尾块的虚拟 padding，找到实际起始行。完整 tile 通过 shared memory 写回，尾块只写当前 expert 的行。expert 数超过 64 或 `grid.y` 超过 65535 时，改用按 expert 分配 CTA 的通用路径。通用路径要求 `ceil(M / (128 × E)) <= 65535`。
- group K 把组内完整的归约块放进流水线。余下的行单独加载、补零，避免读入下一个 expert。通用路径在每个归约块内做边界检查。

### 验证

在仓库根目录运行。测试依赖 PyTorch、TileLang、pytest 和 CUDA GPU。离线 autotune 和性能对比使用 SM90，其中性能对比还依赖 DeepGEMM。

```bash
PYTHONPATH=src python -m pytest -q tests/my_gemm
PYTHONPATH=src python tests/my_gemm/autotune_grouped_mm.py
PYTHONPATH=src python tests/my_gemm/bench_grouped_mm.py
```

[离线 autotune](../tests/my_gemm/autotune_grouped_mm.py) 用 `tilelang.autotune` 搜索 `(BM, BN, BK, stages)`，按 shared memory 用量过滤后每项有 15 个候选。用有效的 `offs` 和 `torch.bmm` 参考结果校验。每行 `Best` 对应一组 shape 的一个算子。TileLang 默认缓存搜索结果，设置 `TILELANG_AUTO_TUNING_DISABLE_CACHE=1` 可重新搜索。正常调用不启动 autotune，也不依赖本地的调优缓存。

通用 kernel、Hopper kernel 和 autotune 共用 [`BlockConfig(bm, bn, bk, num_stages)`](my_gemm/grouped_mm/tiles.py)。`threads` 由输出 tile 的面积决定。[Hopper](my_gemm/grouped_mm/hopper.py) 默认使用 `(64, 256, 32, 4)`。每个 expert 平均不超过 512 行时，group K 和输出宽度至少 4096 的 group M 改用 `(128, 256, 32, 4)`。在下述 12 组等长输入上，按同一轮 autotune 的计时，所选配置比每项最佳候选最多多耗时 0.77%。

#### H20 实测

2026-12-28，单张 H20，PyTorch `2.13.0+cu130`、TileLang `0.1.12`、CUDA Toolkit `13.0.88`、`sgl-deep-gemm==0.2.0`。15 项测试通过。另用 1、8、64 个 expert 验证不等长分组、空组和尾块的正确性。下表为 8 个 expert 均分 M 行的 BF16 输入。

[benchmark](../tests/my_gemm/bench_grouped_mm.py) 先核对 `C`、`dA`、`dB` 相对 PyTorch 参考值的 L2 误差小于 0.005，预热 5 次，用 CUDA Event 测 7 组、每组 10 次，取每组平均耗时的中位数。计时不含 JIT 或 metadata 构造。表中每格为 **my_gemm / DeepGEMM**，单位 ms。

- `dB` 计入 DeepGEMM 在 SM90 执行 group K 前清零累加器的时间。`dB_core` 把清零移到计时区间外。my_gemm 直接写出结果。
- `backward` 对比 my_gemm 的 `torch.autograd.grad` 和 DeepGEMM 依次调用 `dA`、`dB`（含清零）。前者复用 forward 计算图，后者预分配输出。两者均不含向叶子 tensor 的 `.grad` 累加。

| M | K | N | Fwd | dA | dB | dB_core | backward |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | 2048 | 2048 | 0.2980 / 0.3073 | 0.2900 / 0.2862 | 0.3052 / 0.2998 | 0.3038 / 0.2777 | 0.5926 / 0.5887 |
| 4096 | 2048 | 4096 | 0.5533 / 0.5265 | 0.5461 / 0.5603 | 0.5827 / 0.5705 | 0.5752 / 0.5281 | 1.1239 / 1.1283 |
| 4096 | 4096 | 2048 | 0.5558 / 0.6013 | 0.5616 / 0.5299 | 0.5769 / 0.5695 | 0.5820 / 0.5297 | 1.1336 / 1.0960 |
| 4096 | 4096 | 4096 | 1.0756 / 1.0416 | 1.0646 / 1.0357 | 1.1173 / 1.1045 | 1.1113 / 1.0259 | 2.1822 / 2.1368 |
| 16384 | 2048 | 2048 | 1.0520 / 1.0394 | 1.0508 / 1.0395 | 1.0398 / 1.0628 | 1.0469 / 1.0412 | 2.0908 / 2.1002 |
| 16384 | 2048 | 4096 | 2.0455 / 1.9978 | 2.0380 / 2.0635 | 2.0319 / 2.0423 | 2.0291 / 2.0003 | 4.0744 / 4.1004 |
| 16384 | 4096 | 2048 | 2.0365 / 2.0605 | 2.0441 / 1.9974 | 2.0308 / 2.0420 | 2.0276 / 2.0001 | 4.0829 / 4.0373 |
| 16384 | 4096 | 4096 | 3.9908 / 3.9668 | 4.0024 / 3.9966 | 4.0637 / 4.0302 | 4.0575 / 3.9488 | 8.0994 / 8.0231 |
| 32768 | 2048 | 2048 | 2.0613 / 2.0119 | 2.0596 / 2.0123 | 2.0399 / 2.0987 | 2.0388 / 2.0768 | 4.1110 / 4.1098 |
| 32768 | 2048 | 4096 | 4.0974 / 3.9429 | 4.0074 / 3.9944 | 3.9957 / 4.0404 | 3.9943 / 3.9983 | 8.0176 / 8.0367 |
| 32768 | 4096 | 2048 | 4.0079 / 3.9943 | 4.0796 / 3.9419 | 4.0010 / 4.0398 | 3.9991 / 3.9977 | 8.0936 / 7.9788 |
| 32768 | 4096 | 4096 | 8.0083 / 7.8360 | 8.0229 / 7.8388 | 7.9849 / 7.9224 | 7.9710 / 7.8412 | 16.0168 / 15.7545 |

相对原版 `ec6f78d`，12 组吞吐量提升的几何平均值分别为 Fwd 14.8%、`dA` 13.9%、`dB` 15.1%、backward 14.6%。M 为 4096 时，Fwd（K=2048、N=4096）和 `dA`（K=4096、N=2048）比 DeepGEMM 多耗时 5.1% 和 6.0%。这个 M 下单看 `dB_core`，吞吐量是 DeepGEMM 的 91.0%～92.3%。

日志位于 `$MY_DFS/work/mylws/outputs/my_gemm/h20-gpu2-40df77d0/`，对应 `head-ec6f78d.log`、`autotune-final.log`、`tests-and-benchmark.log` 和 `ragged.log`。

#### Expert 间的 token 分布

[查看均分与五种不均匀分布的逐项对照](my_gemm/README.md)，包括 12 组 shape 的原始耗时、相对吞吐量和相对均分的耗时变化。

2026-12-29 在相同 H20 环境下复测。固定 8 个 expert 和总行数 M，对上面的 12 组 shape 分别测 6 种分布。每个非空 expert 都用独立矩阵乘法校验两种实现的 `C`、`dA`、`dB`，空组检查 `dB` 全零。15 项回归测试通过。

```bash
PYTHONPATH=src python tests/my_gemm/bench_grouped_mm.py \
    --distribution uniform skewed heavy heavy_last empty ragged
```

下表为 my_gemm 相对 DeepGEMM 的有效吞吐量，按 12 组耗时比取几何平均。每个 shape 按有效 token 数比较，100% 表示两者耗时相同。

| 分布 | 负载 | Fwd | dA | dB | dB_core | backward |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `uniform` | 均分 | 99.6% | 98.5% | 100.0% | 96.5% | 99.1% |
| `skewed` | 最大组 25% | 99.4% | 98.6% | 103.8% | 100.3% | 101.1% |
| `heavy` | 首组 50% | 99.6% | 98.6% | 106.9% | 103.3% | 102.7% |
| `heavy_last` | 末组 50% | 99.6% | 98.6% | 101.2% | 97.8% | 99.9% |
| `empty` | 首组 50%，两组为空 | 99.7% | 98.7% | 106.8% | 103.2% | 102.7% |
| `ragged` | 不对齐尾块 | 99.6% | 99.6% | 106.4% | 103.0% | 103.0% |

`heavy_last` 将 `heavy` 的分组顺序反转。另用同一批数据，按末组、首组、首组、末组的顺序交替计时。最大组在末位时 my_gemm 的 `dB` 耗时增加 2.4%～9.3%，将梯度按组反转后结果逐元素一致。

`ragged` 在 `skewed` 的相邻组间移动少量 token。my_gemm 按原始 `offs` 计算。DeepGEMM 的输入按每组 128 行对齐，合计多算 512 行，计时不含补零打包和结果裁剪。日志位于 `$MY_DFS/work/mylws/outputs/my_gemm/h20-gpu2-0a373e08/`，包括 `all.log`、`reverse-order.log` 和 `pytest.log`。

## myfa

基于 gcore-dev 的 `gfused/myfa_sw_sinks.py` 和 `gfused/myfa_varlen_sw_sinks.py`，支持 forward、backward、GQA、sliding window 和可选的 attention sinks。定长实现保持原样。varlen 实现针对 H20 上的长序列和多序列 pack 做了优化。

依赖 PyTorch、TileLang 和支持 TileLang 的 CUDA GPU。

```bash
PYTHONPATH=src python -c 'from myfa import myfa_sw_sinks, myfa_varlen_sw_sinks'
```

- `myfa_sw_sinks(q, k, v, ...)`：输入为 `[B, S, H, D]`，Q/K 序列长度须为 64 的倍数。
- `myfa_varlen_sw_sinks(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen, max_seqlen_k, ...)`：输入为 `[total_tokens, H, D]`，`max_seqlen_k` 须为 host int。
- `sinks=None`、`window_size=None` 可关闭对应功能；sliding window 仅支持 causal attention，具体限制沿用原实现。

在 CUDA GPU 环境安装 pytest 后，从仓库根目录运行正确性测试。

```bash
PYTHONPATH=src python -m pytest -v tests/myfa
```

测试对比 PyTorch reference 的输出和 Q/K/V/sinks 梯度，BF16 varlen 测试还核对有效 LSE 和 64 行对齐。见 [H20 与 FA3 的吞吐对比](myfa/README.md)和[单卡 benchmark 与离线 autotune](../examples/myfa/README.md)。

## my_fp8_quant

用 `y, scales = my_fp8_quant(x, round_scale=False)` 对有限的 CUDA BF16/FP32 输入按 128×128 分块量化。输入形状为 `[..., M, N]`，支持非连续输入，每个前导索引上的矩阵独立分块。边界块仅统计有效元素。

`y` 与输入同形状，dtype 为 E4M3FN。`scales` 是形状为 `[..., ceil(M/128), ceil(N/128)]` 的 FP32 tensor。例如，256×384 的矩阵返回 2×3 个 scale。每块的 scale 为 `max(absmax, 1e-4) / 448`，启用 `round_scale` 后向上取到最近的 2 的幂。反量化时将每个 FP8 元素转为 FP32 并乘以所属块的 scale。

依赖 PyTorch、TileLang 和 CUDA GPU。测试额外使用 pytest 和 DeepSeek TileKernels，在仓库根目录运行：

```bash
PYTHONPATH=src python -m pytest -q tests/my_fp8_quant
```

随机 FP32 矩阵和 BF16 单点峰值用例直接对照 DeepSeek TileKernels 的 `per_block_cast`，比较 FP8 编码和 scale。`test_tile_kernels_cast.py` 演示按 128×128 block 或按行进行 FP8 quantization 和 cast back。

2026-12-09 在单张 RTX PRO 5000 Blackwell 上分别通过 7 项量化测试和 2 项 TileKernels 冒烟测试。验证环境为 `/opt/venvs/qwen-image-sglang-0523`、PyTorch 2.14.1+cu130、TileLang 0.1.12，并通过 `PYTHONPATH` 加载 TileKernels `a9dcaf0` 源码。

量化测试日志位于 `$MY_DFS/work/mylws/outputs/my_fp8_quant/20261209-random-matrix.yWwGyr/pytest.log`。

## my_wan

`generate_video` 从 Diffusers `WanPipeline` 取出 text encoder、两套 DiT、scheduler 和 VAE。每个 timestep 根据 `boundary_ratio` 选择 DiT，合并 conditional 和 unconditional 预测，再由 scheduler 更新 latent。最后用 VAE 解码。[Wan2.2 运行命令](../examples/sglang-wan/README.md#diffusers-baseline) · [Diffusers v0.37.0 WanPipeline](https://github.com/huggingface/diffusers/blob/v0.37.0/src/diffusers/pipelines/wan/pipeline_wan.py#L549-L666)
