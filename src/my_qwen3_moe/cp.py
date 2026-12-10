# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen3 MoE attention patch with optional varlen context parallelism."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import accumulate
from types import MethodType
from typing import TYPE_CHECKING, Unpack

import torch
import torch.distributed as dist
from flash_attn.cute.interface import (
    _flash_attn_bwd,  # type: ignore
    _flash_attn_fwd,  # type: ignore
)
from transformers.models.qwen3_moe.modeling_qwen3_moe import (
    ALL_ATTENTION_FUNCTIONS,
    Cache,
    FlashAttentionKwargs,
    Qwen3MoeAttention,
    Qwen3MoeForCausalLM,
    apply_rotary_pos_emb,
    eager_attention_forward,
)

if TYPE_CHECKING:
    from .para import ParaMeshes


@dataclass(frozen=True)
class _KVPrefix:
    indices: torch.Tensor
    cu_seqlens_k: torch.Tensor
    max_seqlen_k: int


@dataclass(frozen=True)
class ZigzagLayout:
    group: dist.ProcessGroup
    token_indices: torch.Tensor
    position_ids: torch.Tensor
    cu_seqlens_q: torch.Tensor
    max_seqlen_q: int
    kv_prefixes: tuple[_KVPrefix, _KVPrefix]


def make_zigzag_layout(
    lengths: Sequence[int],
    group: dist.ProcessGroup,
    device: torch.device,
) -> ZigzagLayout:
    """Build metadata in local packed order: all early chunks, then all late chunks."""
    rank, world_size = group.rank(), group.size()
    chunks_per_doc = 2 * world_size
    if not lengths or any(length <= 0 or length % chunks_per_doc for length in lengths):
        raise ValueError('each document length must be a positive multiple of 2 * CP size')

    chunk_lengths = [length // chunks_per_doc for length in lengths]
    chunk_offsets = list(accumulate(chunk_lengths, initial=0))
    half_tokens = chunk_offsets[-1]
    doc_offsets = list(accumulate(lengths, initial=0))
    token_indices = []
    position_ids = []
    kv_prefixes = []
    for query_chunk in (rank, chunks_per_doc - 1 - rank):
        kv_indices = []
        for doc_offset, chunk_offset, chunk_length in zip(
            doc_offsets, chunk_offsets, chunk_lengths
        ):
            query_start = query_chunk * chunk_length
            query_end = query_start + chunk_length
            position_ids.extend(range(query_start, query_end))
            token_indices.extend(range(doc_offset + query_start, doc_offset + query_end))

            # Reorder each document's prefix from rank-concat order into natural order.
            for block in range(query_chunk + 1):
                owner = min(block, chunks_per_doc - 1 - block)
                half_offset = half_tokens if block >= world_size else 0
                start = owner * (2 * half_tokens) + half_offset + chunk_offset
                kv_indices.extend(range(start, start + chunk_length))

        prefix_chunks = query_chunk + 1
        kv_prefixes.append(
            _KVPrefix(
                indices=torch.tensor(kv_indices, dtype=torch.long, device=device),
                cu_seqlens_k=torch.tensor(
                    [offset * prefix_chunks for offset in chunk_offsets],
                    dtype=torch.int32,
                    device=device,
                ),
                max_seqlen_k=max(chunk_lengths) * prefix_chunks,
            )
        )

    return ZigzagLayout(
        group=group,
        token_indices=torch.tensor(token_indices, dtype=torch.long, device=device),
        position_ids=torch.tensor(position_ids, dtype=torch.long, device=device),
        cu_seqlens_q=torch.tensor(chunk_offsets, dtype=torch.int32, device=device),
        max_seqlen_q=max(chunk_lengths),
        kv_prefixes=(kv_prefixes[0], kv_prefixes[1]),
    )


def chunk_data_for_cp(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    seg_lens: list[list[int]],  # [[seg_len1, seg_len2, ...], ...]
    mbs: int,
    meshes: 'ParaMeshes',
    rank: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, list[ZigzagLayout]]:
    """按固定 DP rank 和当前 CP group 切分本 rank 的 microbatches（THD 固定 mbs=1）。"""
    assert mbs == 1, 'THD expects mbs == 1'
    dp_rank = rank // meshes.cp_size
    sample_slice = slice(dp_rank, None, meshes.dp_size)
    cp_group = meshes.cp_mesh.get_group()

    layouts = [make_zigzag_layout(lengths, cp_group, device) for lengths in seg_lens[sample_slice]]
    mb_ids = torch.arange(len(layouts), device=device)[:, None]  # [num_mb, 1]
    idx = torch.stack([layout.token_indices for layout in layouts])  # [num_mb, seq_len // cp_size]
    tokens = input_ids[sample_slice].to(device)[mb_ids, idx].unsqueeze(1)
    targets = labels[sample_slice].to(device)[mb_ids, idx].unsqueeze(1)
    return (
        tokens,  # [num_mb, 1, seq_len // cp_size]
        targets,  # [num_mb, 1, seq_len // cp_size]
        layouts,  # len = num_mb (gbs // dp_size)
    )


def _gather_kv(
    buffer: torch.Tensor | None, k: torch.Tensor, v: torch.Tensor, group: dist.ProcessGroup
) -> torch.Tensor:
    kv = torch.stack((k, v), dim=1)
    if buffer is None:
        return kv
    dist.all_gather_into_tensor(buffer, kv, group=group)
    return buffer


class _Llama3FlashAttnVarlen(torch.autograd.Function):
    # Follows ring-flash-attention's Llama 3 path: gather KV again in backward.
    # https://github.com/zhuzilin/ring-flash-attention/blob/main/ring_flash_attn/llama3_flash_attn_varlen.py
    @staticmethod
    def forward(ctx, q, k, v, layout, heads_k_stride, softmax_scale):
        tokens, kv_heads, head_dim = k.shape
        q_heads_per_kv = q.size(1) // kv_heads
        cp_size = layout.group.size()
        kv_shape = (tokens * cp_size, 2, heads_k_stride, head_dim)
        kv_buffer = k.new_empty(kv_shape) if cp_size > 1 else None
        out = torch.empty_like(q)
        lse = q.new_empty((q.size(1), tokens), dtype=torch.float32)
        token_slices = (slice(0, tokens // 2), slice(tokens // 2, None))
        for start in range(0, kv_heads, heads_k_stride):
            stop = start + heads_k_stride
            q_heads = slice(start * q_heads_per_kv, stop * q_heads_per_kv)
            kv = _gather_kv(kv_buffer, k[:, start:stop], v[:, start:stop], layout.group)
            for token_slice, prefix in zip(token_slices, layout.kv_prefixes, strict=True):
                keys, values = kv.index_select(0, prefix.indices).unbind(dim=1)
                out_part, lse_part, *_ = _flash_attn_fwd(
                    q[token_slice, q_heads],
                    keys,
                    values,
                    cu_seqlens_q=layout.cu_seqlens_q,
                    cu_seqlens_k=prefix.cu_seqlens_k,
                    max_seqlen_q=layout.max_seqlen_q,
                    max_seqlen_k=prefix.max_seqlen_k,
                    softmax_scale=softmax_scale,
                    causal=True,
                    return_lse=True,
                )
                out[token_slice, q_heads].copy_(out_part)
                lse[q_heads, token_slice].copy_(lse_part)

        ctx.save_for_backward(q, k, v, out, lse)
        ctx.layout = layout
        ctx.heads_k_stride = heads_k_stride
        ctx.softmax_scale = softmax_scale
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse = ctx.saved_tensors
        layout, heads_k_stride = ctx.layout, ctx.heads_k_stride
        tokens, kv_heads, head_dim = k.shape
        q_heads_per_kv = q.size(1) // kv_heads
        cp_size = layout.group.size()
        kv_shape = (tokens * cp_size, 2, heads_k_stride, head_dim)
        kv_buffer = k.new_empty(kv_shape) if cp_size > 1 else None
        dkv_buffer = k.new_empty(kv_shape)
        local_dkv = (
            k.new_empty((tokens, 2, heads_k_stride, head_dim)) if cp_size > 1 else dkv_buffer
        )
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        token_slices = (slice(0, tokens // 2), slice(tokens // 2, None))
        for start in range(0, kv_heads, heads_k_stride):
            stop = start + heads_k_stride
            q_heads = slice(start * q_heads_per_kv, stop * q_heads_per_kv)
            kv = _gather_kv(kv_buffer, k[:, start:stop], v[:, start:stop], layout.group)
            dkv_buffer.zero_()
            for token_slice, prefix in zip(token_slices, layout.kv_prefixes, strict=True):
                keys, values = kv.index_select(0, prefix.indices).unbind(dim=1)
                dq_part, dk_part, dv_part = _flash_attn_bwd(
                    q[token_slice, q_heads],
                    keys,
                    values,
                    out[token_slice, q_heads],
                    dout[token_slice, q_heads],
                    lse[q_heads, token_slice].contiguous(),
                    cu_seqlens_q=layout.cu_seqlens_q,
                    cu_seqlens_k=prefix.cu_seqlens_k,
                    max_seqlen_q=layout.max_seqlen_q,
                    max_seqlen_k=prefix.max_seqlen_k,
                    softmax_scale=ctx.softmax_scale,
                    causal=True,
                )
                dq[token_slice, q_heads].copy_(dq_part)
                # The two query chunks can both attend to the same prefix tokens.
                dkv_buffer.index_add_(0, prefix.indices, torch.stack((dk_part, dv_part), dim=1))
            if cp_size > 1:
                dist.reduce_scatter_tensor(local_dkv, dkv_buffer, group=layout.group)
            dk[:, start:stop].copy_(local_dkv[:, 0])
            dv[:, start:stop].copy_(local_dkv[:, 1])

        return dq, dk, dv, None, None, None


def llama3_flash_attn_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    layout: ZigzagLayout,
    *,
    softmax_scale: float | None = None,
    heads_k_stride: int = 1,
) -> torch.Tensor:
    """Attend over packed THD shards in the order given by ``layout.token_indices``."""
    local_tokens = layout.token_indices.numel()
    assert q.ndim == k.ndim == v.ndim == 3
    assert q.shape[0] == k.shape[0] == v.shape[0] == local_tokens
    assert k.shape == v.shape and q.size(2) == k.size(2)
    num_kv_heads = k.size(1)
    assert num_kv_heads > 0 and q.size(1) % num_kv_heads == 0
    assert heads_k_stride > 0 and num_kv_heads % heads_k_stride == 0
    kernel_dtype = torch.float16 if q.dtype == torch.float32 else q.dtype
    out = _Llama3FlashAttnVarlen.apply(
        q.to(kernel_dtype),
        k.to(kernel_dtype),
        v.to(kernel_dtype),
        layout,
        heads_k_stride,
        softmax_scale,
    )
    return out.to(q.dtype)


def attention_forward(
    self: Qwen3MoeAttention,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    past_key_values: Cache | None = None,
    *,
    cp_layout: ZigzagLayout | None = None,
    **kwargs: Unpack[FlashAttentionKwargs],
) -> tuple[torch.Tensor, torch.Tensor | None]:
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    # [B, S, H, D] -> [B, H, S, D]
    query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if cp_layout is None:
        if past_key_values is not None:
            key_states, value_states = past_key_values.update(
                key_states, value_states, self.layer_idx
            )
        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation,
            eager_attention_forward,
        )
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )
    else:
        assert input_shape[0] == 1, 'CP expects THD'
        assert past_key_values is None and not kwargs.get('use_cache')
        assert attention_mask is None
        assert self.sliding_window is None and (not self.training or self.attention_dropout == 0)
        # [B, H, S, D] -> [H, S, D] -> [S, H, D]
        attn_output = llama3_flash_attn_varlen(
            query_states[0].transpose(0, 1),
            key_states[0].transpose(0, 1),
            value_states[0].transpose(0, 1),
            cp_layout,
            softmax_scale=self.scaling,
        )
        attn_weights = None

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def patch_attn(model: Qwen3MoeForCausalLM) -> None:
    """Enable ``cp_layout`` on packed forwards with ``flash_attention_4`` and no cache.

    Use ``layout.token_indices`` to shard the packed input and pass
    ``layout.position_ids[None]`` as the model's ``position_ids``.
    """
    for layer in model.model.layers:
        attention = layer.self_attn
        attention.forward = MethodType(attention_forward, attention)
