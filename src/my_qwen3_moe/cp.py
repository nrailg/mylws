# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BSHD zigzag context parallelism for Qwen3 MoE."""

from functools import partial
from types import MethodType
from typing import TYPE_CHECKING, Unpack

import torch
import torch.distributed as dist
from flash_attn.cute.interface import (
    _flash_attn_bwd,  # type: ignore
    _flash_attn_fwd,  # type: ignore
)
from torch.distributed.device_mesh import DeviceMesh
from transformers.models.qwen3_moe.modeling_qwen3_moe import (
    Cache,
    FlashAttentionKwargs,
    Qwen3MoeAttention,
    Qwen3MoeForCausalLM,
    apply_rotary_pos_emb,
)

if TYPE_CHECKING:
    from .para import ParaMeshes


def chunk_data_for_cp(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    mbs: int,
    meshes: 'ParaMeshes',
    rank: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """按固定 DP rank 和当前 CP group 切分 BSHD microbatches（支持 mbs >= 1）。"""
    seq_len = input_ids.size(1)
    dp_rank = rank // meshes.cp_size
    sample_slice = slice(dp_rank, None, meshes.dp_size)
    tokens = input_ids[sample_slice].reshape(-1, mbs, seq_len).to(device)
    targets = labels[sample_slice].reshape(-1, mbs, seq_len).to(device)
    if meshes.cp_size == 1:
        return (
            tokens,  # [num_mb, mbs, seq_len]
            targets,  # [num_mb, mbs, seq_len]
            None,
        )

    cp_size = meshes.cp_size
    cp_rank = meshes.cp_mesh.get_local_rank()
    assert seq_len % (2 * cp_size) == 0, 'seq_len must be a multiple of 2 * cp_size'
    chunk = seq_len // (2 * cp_size)
    chunks = [cp_rank, 2 * cp_size - 1 - cp_rank]
    tokens = tokens.view(-1, mbs, 2 * cp_size, chunk)[:, :, chunks].flatten(2)
    targets = targets.view(-1, mbs, 2 * cp_size, chunk)[:, :, chunks].flatten(2)
    pos = torch.arange(seq_len, device=device).view(2 * cp_size, chunk)[chunks].flatten()
    position_ids = pos[None].expand(mbs, -1).contiguous()
    return (
        tokens,  # [num_mb, mbs, seq_len // cp_size]
        targets,  # [num_mb, mbs, seq_len // cp_size]
        position_ids,  # [mbs, seq_len // cp_size]
    )


def _gather_unshuffle_kv(
    buf: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cp_group: dist.ProcessGroup,
) -> torch.Tensor:
    """All-gather K/V across CP ranks and restore natural sequence order: [2, B, S, H_s, D]."""
    batch, local_seq, kv_heads, head_dim = k.shape
    cp_size = cp_group.size()
    chunk = local_seq // 2
    local_kv = (
        torch.stack((k, v), dim=0)
        .view(2, batch, 2, chunk, kv_heads, head_dim)
        .permute(0, 2, 1, 3, 4, 5)
        .contiguous()
    )
    dist.all_gather_into_tensor(buf, local_kv, group=cp_group)
    # buf: [W, kv=2, half=2, B, chunk, H_s, D] -> blocks [0..W-1, W..2W-1]
    full_blocks = torch.cat((buf[:, :, 0], buf[:, :, 1].flip(0)), dim=0)
    return full_blocks.permute(1, 2, 0, 3, 4, 5).reshape(
        2, batch, cp_size * local_seq, kv_heads, head_dim
    )


class _ZigzagBshdAttn(torch.autograd.Function):
    """BSHD zigzag CP attention (Llama 3 style: gather KV head-groups in fwd and bwd)."""

    @staticmethod
    def forward(ctx, q, k, v, cp_group, heads_k_stride, softmax_scale):
        batch, local_seq, kv_heads, head_dim = k.shape
        q_heads = q.size(2)
        q_heads_per_kv = q_heads // kv_heads
        cp_rank, cp_size = cp_group.rank(), cp_group.size()
        chunk = local_seq // 2
        prefix_lens = ((cp_rank + 1) * chunk, (2 * cp_size - cp_rank) * chunk)
        q_slices = (slice(0, chunk), slice(chunk, None))

        kv_buf = k.new_empty((cp_size, 2, 2, batch, chunk, heads_k_stride, head_dim))
        out = torch.empty_like(q)
        lse = q.new_empty((batch, q_heads, local_seq), dtype=torch.float32)

        for start in range(0, kv_heads, heads_k_stride):
            stop = start + heads_k_stride
            q_head_slice = slice(start * q_heads_per_kv, stop * q_heads_per_kv)
            full_kv = _gather_unshuffle_kv(
                kv_buf, k[:, :, start:stop], v[:, :, start:stop], cp_group
            )
            for q_slice, prefix_len in zip(q_slices, prefix_lens, strict=True):
                out_part, lse_part, *_ = _flash_attn_fwd(
                    q[:, q_slice, q_head_slice].contiguous(),
                    full_kv[0, :, :prefix_len].contiguous(),
                    full_kv[1, :, :prefix_len].contiguous(),
                    softmax_scale=softmax_scale,
                    causal=True,
                    return_lse=True,
                )
                out[:, q_slice, q_head_slice].copy_(out_part)
                lse[:, q_head_slice, q_slice].copy_(lse_part)

        ctx.save_for_backward(q, k, v, out, lse)
        ctx.cp_group = cp_group
        ctx.heads_k_stride = heads_k_stride
        ctx.softmax_scale = softmax_scale
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse = ctx.saved_tensors
        cp_group, heads_k_stride = ctx.cp_group, ctx.heads_k_stride
        batch, local_seq, kv_heads, head_dim = k.shape
        q_heads_per_kv = q.size(2) // kv_heads
        cp_rank, cp_size = cp_group.rank(), cp_group.size()
        chunk = local_seq // 2
        prefix_lens = ((cp_rank + 1) * chunk, (2 * cp_size - cp_rank) * chunk)
        q_slices = (slice(0, chunk), slice(chunk, None))

        kv_buf = k.new_empty((cp_size, 2, 2, batch, chunk, heads_k_stride, head_dim))
        local_dkv = k.new_empty((2, 2, batch, chunk, heads_k_stride, head_dim))
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)

        for start in range(0, kv_heads, heads_k_stride):
            stop = start + heads_k_stride
            q_head_slice = slice(start * q_heads_per_kv, stop * q_heads_per_kv)
            full_kv = _gather_unshuffle_kv(
                kv_buf, k[:, :, start:stop], v[:, :, start:stop], cp_group
            )
            dfull_kv = torch.zeros_like(full_kv)
            for q_slice, prefix_len in zip(q_slices, prefix_lens, strict=True):
                dq_part, dk_part, dv_part = _flash_attn_bwd(
                    q[:, q_slice, q_head_slice].contiguous(),
                    full_kv[0, :, :prefix_len].contiguous(),
                    full_kv[1, :, :prefix_len].contiguous(),
                    out[:, q_slice, q_head_slice].contiguous(),
                    dout[:, q_slice, q_head_slice].contiguous(),
                    lse[:, q_head_slice, q_slice].contiguous(),
                    softmax_scale=ctx.softmax_scale,
                    causal=True,
                )
                dq[:, q_slice, q_head_slice].copy_(dq_part)
                dfull_kv[0, :, :prefix_len].add_(dk_part)
                dfull_kv[1, :, :prefix_len].add_(dv_part)

            # Re-pack [2, B, 2W, chunk, H_s, D] -> [W, kv=2, half=2, B, chunk, H_s, D]
            dfull_blocks = dfull_kv.view(2, batch, 2 * cp_size, chunk, heads_k_stride, head_dim)
            dbuf = (
                torch.stack(
                    (dfull_blocks[:, :, :cp_size], dfull_blocks[:, :, cp_size:].flip(2)), dim=2
                )
                .permute(3, 0, 2, 1, 4, 5, 6)
                .contiguous()
            )
            dist.reduce_scatter_tensor(local_dkv, dbuf, group=cp_group)
            local_dkv_bshd = local_dkv.permute(0, 2, 1, 3, 4, 5).reshape(
                2, batch, local_seq, heads_k_stride, head_dim
            )
            dk[:, :, start:stop].copy_(local_dkv_bshd[0])
            dv[:, :, start:stop].copy_(local_dkv_bshd[1])

        return dq, dk, dv, None, None, None


def cp_attention_forward(
    self: Qwen3MoeAttention,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    past_key_values: Cache | None = None,
    *,
    cp_group: dist.ProcessGroup,
    heads_k_stride: int = 1,
    **kwargs: Unpack[FlashAttentionKwargs],
) -> tuple[torch.Tensor, torch.Tensor | None]:
    assert past_key_values is None and not kwargs.get('use_cache')
    assert attention_mask is None
    assert self.sliding_window is None and (not self.training or self.attention_dropout == 0)

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    # Stay in BSHD [B, S_local, H, D] directly.
    query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape))
    key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape))
    value_states = self.v_proj(hidden_states).view(hidden_shape)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(
        query_states, key_states, cos, sin, unsqueeze_dim=2
    )

    kernel_dtype = torch.float16 if query_states.dtype == torch.float32 else query_states.dtype
    attn_output = _ZigzagBshdAttn.apply(
        query_states.to(kernel_dtype),
        key_states.to(kernel_dtype),
        value_states.to(kernel_dtype),
        cp_group,
        heads_k_stride,
        self.scaling,
    ).to(query_states.dtype)

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, None


def patch_attn(model: Qwen3MoeForCausalLM, cp_mesh: DeviceMesh) -> None:
    """cp_size == 1 保留原版 attention，cp_size > 1 替换为 BSHD zigzag CP attention。"""
    if cp_mesh.size() == 1:
        return
    cp_group = cp_mesh.get_group()
    for layer in model.model.layers:
        attention = layer.self_attn
        attention.forward = MethodType(partial(cp_attention_forward, cp_group=cp_group), attention)
