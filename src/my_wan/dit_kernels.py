# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from types import MethodType

import torch
import triton
import triton.language as tl
from diffusers import WanPipeline
from diffusers.models.activations import GELU
from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.transformers.transformer_wan import (
    WanAttention,
    WanAttnProcessor,
    WanTransformerBlock,
    _get_qkv_projections,
)
from torch.nn.attention import SDPBackend, sdpa_kernel


@triton.jit
def _residual_layer_norm(
    X,
    UPDATE,
    MODULATION,
    WEIGHT,
    BIAS,
    Y,
    RESIDUAL,
    TOKENS: tl.constexpr,
    WIDTH: tl.constexpr,
    EPS: tl.constexpr,
    NORM_INDEX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # 每个 program 处理一个 token，modulation 在同一 batch 内广播。
    row = tl.program_id(0)
    column = tl.arange(0, BLOCK)
    valid = column < WIDTH
    offset = row * WIDTH + column
    mod_offset = row // TOKENS * 6 * WIDTH + column
    x = tl.load(X + offset, valid, 0).to(tl.float32)

    if NORM_INDEX != 1:
        update = tl.load(UPDATE + offset, valid, 0).to(tl.float32)
        if NORM_INDEX == 2:
            gate = tl.load(MODULATION + mod_offset + 2 * WIDTH, valid, 0)
            update = update * gate
        # Diffusers 先保存 BF16 residual，再以 FP32 计算 LayerNorm。
        residual = (x + update).to(tl.bfloat16)
        tl.store(RESIDUAL + offset, residual, valid)
        x = residual.to(tl.float32)

    mean = tl.sum(x, axis=0) / WIDTH
    centered = tl.where(valid, x - mean, 0.0)
    variance = tl.sum(centered * centered, axis=0) / WIDTH
    normalized = centered * tl.rsqrt(variance + EPS)

    if NORM_INDEX == 2:
        weight = tl.load(WEIGHT + column, valid, 0).to(tl.float32)
        bias = tl.load(BIAS + column, valid, 0).to(tl.float32)
        output = tl.fma(normalized, weight, bias)
    else:
        if NORM_INDEX == 3:
            mod_offset += 3 * WIDTH
        shift = tl.load(MODULATION + mod_offset, valid, 0)
        scale = tl.load(MODULATION + mod_offset + WIDTH, valid, 0)
        output = normalized * (1.0 + scale) + shift
    tl.store(Y + offset, output, valid)


@triton.jit
def _ffn_residual(
    X,
    UPDATE,
    MODULATION,
    Y,
    SIZE: tl.constexpr,
    TOKENS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # 保留 Diffusers 的 FP32 乘加顺序，只在写回时转换成 BF16。
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offset < SIZE
    mod_offset = (offset // (TOKENS * WIDTH) * 6 + 5) * WIDTH + offset % WIDTH
    x = tl.load(X + offset, valid, 0).to(tl.float32)
    update = tl.load(UPDATE + offset, valid, 0).to(tl.float32)
    gate = tl.load(MODULATION + mod_offset, valid, 0)
    tl.store(Y + offset, x + update * gate, valid)


@triton.jit
def _rms_norm_rope(
    Q,
    K,
    Q_WEIGHT,
    K_WEIGHT,
    COS,
    SIN,
    TOKENS: tl.constexpr,
    WIDTH: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # RMSNorm 覆盖所有 heads，RoPE 则在单个 head 内旋转相邻的 channel。
    row = tl.program_id(0)
    is_key = tl.program_id(1) == 1
    column = tl.arange(0, BLOCK)
    valid = column < WIDTH
    projection = tl.where(is_key, K, Q) + row * ROW_STRIDE
    weight = tl.where(is_key, K_WEIGHT, Q_WEIGHT)
    x = tl.load(projection + column, valid, 0).to(tl.float32)
    gamma = tl.load(weight + column, valid, 0).to(tl.float32)
    square_mean = tl.sum(x * x, axis=0) / WIDTH
    normalized = (gamma * (x * tl.rsqrt(square_mean + EPS))).to(tl.bfloat16).to(tl.float32)

    real, imag = tl.split(tl.reshape(normalized, (BLOCK // 2, 2)))
    even = tl.arange(0, BLOCK // 2) * 2
    freq_offset = row % TOKENS * HEAD_DIM + even % HEAD_DIM
    cos = tl.load(COS + freq_offset).to(tl.float32)
    sin = tl.load(SIN + freq_offset + 1).to(tl.float32)
    rotated = tl.interleave(real * cos - imag * sin, real * sin + imag * cos)
    tl.store(projection + column, rotated, valid)


def _norm(
    x: torch.Tensor,
    update: torch.Tensor,
    modulation: torch.Tensor,
    norm: torch.nn.LayerNorm,
    norm_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # norm1 直接读取 x，norm2 和 norm3 同时产生后续 residual add 需要的输入。
    batch, tokens, width = x.shape
    output = torch.empty_like(x)
    residual = x if norm_index == 1 else torch.empty_like(x)
    _residual_layer_norm[(batch * tokens,)](
        x,
        update,
        modulation,
        norm.weight,
        norm.bias,
        output,
        residual,
        tokens,
        width,
        norm.eps,
        norm_index,
        triton.next_power_of_2(width),
        enable_fp_fusion=False,
    )
    return output, residual


class _FusedSelfAttention(WanAttnProcessor):
    def __init__(self, *, cudnn_sdpa: bool) -> None:
        super().__init__()
        self.cudnn_sdpa = cudnn_sdpa

    def __call__(
        self,
        attn: WanAttention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        # 原地写入 Q/K projection，保留 packed QKV 的 row stride。
        assert rotary_emb is not None
        query, key, value = _get_qkv_projections(attn, hidden_states, encoder_hidden_states)
        batch, tokens, width = query.shape
        head_dim = width // attn.heads
        cos, sin = rotary_emb
        _rms_norm_rope[(batch * tokens, 2)](
            query,
            key,
            attn.norm_q.weight,
            attn.norm_k.weight,
            cos,
            sin,
            tokens,
            width,
            head_dim,
            query.stride(1),
            attn.norm_q.eps,
            triton.next_power_of_2(width),
            enable_fp_fusion=False,
        )

        attention = sdpa_kernel(SDPBackend.CUDNN_ATTENTION) if self.cudnn_sdpa else nullcontext()
        with attention:
            output = dispatch_attention_fn(
                query.unflatten(2, (attn.heads, head_dim)),
                key.unflatten(2, (attn.heads, head_dim)),
                value.unflatten(2, (attn.heads, head_dim)),
                attn_mask=attention_mask,
                backend=self._attention_backend,
                parallel_config=self._parallel_config,
            )
        output = output.flatten(2, 3).type_as(query)
        return attn.to_out[1](attn.to_out[0](output))


def _fused_block_forward(
    self: WanTransformerBlock,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    temb: torch.Tensor,
    rotary_emb: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    # A14B T2V 的 temb 在同一 batch 的所有 tokens 之间共享。
    assert not torch.is_grad_enabled()
    assert temb.ndim == 3 and hidden_states.dtype == torch.bfloat16
    hidden_states = hidden_states.contiguous()
    modulation = self.scale_shift_table + temb.float()

    normalized, _ = _norm(hidden_states, hidden_states, modulation, self.norm1, 1)
    self_attn = self.attn1(normalized, None, None, rotary_emb)
    normalized, hidden_states = _norm(hidden_states, self_attn, modulation, self.norm2, 2)
    cross_attn = self.attn2(normalized, encoder_hidden_states, None, None)
    normalized, hidden_states = _norm(hidden_states, cross_attn, modulation, self.norm3, 3)
    update = self.ffn(normalized)

    _, tokens, width = hidden_states.shape
    output = torch.empty_like(hidden_states)
    _ffn_residual[(triton.cdiv(output.numel(), 1024),)](
        hidden_states,
        update,
        modulation,
        output,
        output.numel(),
        tokens,
        width,
        1024,
        enable_fp_fusion=False,
    )
    return output


def enable_fused_dit_ops(pipe: WanPipeline, *, cudnn_sdpa: bool = False) -> None:
    """为 Wan2.2 A14B T2V 的 BF16 CUDA inference 启用 DiT norm、residual 和 RoPE fusion。"""
    for transformer in (pipe.transformer, pipe.transformer_2):
        assert transformer.config.cross_attn_norm and transformer.config.added_kv_proj_dim is None
        for block in transformer.blocks:
            processor = _FusedSelfAttention(cudnn_sdpa=cudnn_sdpa)
            processor._attention_backend = block.attn1.processor._attention_backend
            processor._parallel_config = block.attn1.processor._parallel_config
            block.attn1.set_processor(processor)
            block.forward = MethodType(_fused_block_forward, block)


def _linear_gelu_forward(self: GELU, hidden_states: torch.Tensor) -> torch.Tensor:
    # 使用 cuBLASLt 的 tanh GELU epilogue，避免先把 projection 输出写回显存。
    output = torch._addmm_activation(
        self.proj.bias, hidden_states.flatten(0, -2), self.proj.weight.t(), use_gelu=True
    )
    return output.unflatten(0, hidden_states.shape[:-1])


def enable_fused_linear_gelu(pipe: WanPipeline) -> None:
    """为两套 Wan2.2 DiT 的 FFN 启用 linear + GELU fusion。"""
    for transformer in (pipe.transformer, pipe.transformer_2):
        for block in transformer.blocks:
            activation = block.ffn.net[0]
            assert isinstance(activation, GELU) and activation.approximate == 'tanh'
            activation.forward = MethodType(_linear_gelu_forward, activation)
