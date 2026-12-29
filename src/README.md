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

`my_grouped_mm(mat_a, mat_b, *, offs)` 接受按 expert 排列的输入 `[T, D_i]` 和连续的右操作数 `[E, D_i, D_o]`。对 expert `g` 的 token 行 `s:e`，forward 计算 `mat_a[s:e] @ mat_b[g]`，输出形状为 `[T, D_o]`。输入与输出均为 CUDA BF16，kernel 使用 FP32 累加，支持一阶 autograd。TileLang 用 `T.empty` 分配输出。[PyTorch grouped_mm 接口](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.grouped_mm.html) · [TileLang grouped GEMM 示例](https://github.com/tile-ai/tilelang/blob/3f01780f093cc5f6691d106da287a0eeb8e51ad3/examples/grouped_gemm/example_grouped_gemm_bwd.py)

`offs` 是同一设备上长度为 `E` 的连续 `int32` tensor，记录每组的累计结束位置。全部输入行都属于某个 expert，要求 `offs[-1] == T`。例如 `[2, 2, 6, 8]` 给 4 个 expert 分别分配 2、0、4、2 行。空组的权重梯度为零。

forward 和 `dX` 使用 `64 × 128` 的输出 tile。`grid.x` 对应 N tile，`grid.y` 对应 M tile，相邻 CTA 沿 N 复用同一块输入。`grid.y` 须小于等于 65535。forward 在 GPU 上从 `offs` 算出各 expert 的行数、起点和对齐后的起点，`dX` 复用这些 metadata。kernel 按对齐后的起点找到 M tile 所属的 expert。JIT 按 expert 数和特征宽度编译，token 数在运行时传入。

Qwen3.8-Flash-Next 的 expert 权重 `W` 按 `[E, D_o, D_i]` 存储。`gate_up_proj` 为 `[512, 1280, 2560]`，`down_proj` 为 `[512, 2560, 640]`。[模型定义](../archived/model/qwen4_exp/modeling_qwen4_exp.py#L1023-L1036) · [Checkpoint 配置](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/config.json)

backward 用 `T.gemm` 的 `transpose_B=True` 计算每个 expert 的 `dX = dY @ B.T`。权重梯度 kernel 用 `64 × 128` 的输出 tile 计算 `dB = X.T @ dY`，在每个 expert 的 token 归约尾块补零。

```python
from my_gemm import my_grouped_mm

B = W.mT.contiguous()  # [E, D_i, D_o]
y = my_grouped_mm(x, B, offs=offs)  # [T, D_o]
y.backward(dy)  # x.grad [T, D_i]，W.grad [E, D_o, D_i]
```

### 验证

依赖 Python 3.12、PyTorch、TileLang 和 CUDA GPU。测试额外使用 pytest，在仓库根目录运行以下命令。

```bash
PYTHONPATH=src python -m pytest -q tests/my_gemm
```

2026-12-01 在单张 RTX PRO 5000 Blackwell（SM120）上使用 PyTorch `2.14.1+cu130`、TileLang `0.1.12` 通过全部 11 项测试。分组用例用逐 expert 的 CPU FP32 Linear 核对输出、`dX` 和 `dW`，覆盖空组、N tile 的尾块、权重连续性断言和 `grid.y` 的 65535 上限。日志位于 `$MY_DFS/work/mylws/outputs/my_gemm/20261201-fixed-grid.5fg258/pytest.log`。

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
