"""Qwen3 MoE 的 THD 切分与 Ulysses attention。"""
# 参考 https://github.com/deepspeedai/Megatron-DeepSpeed/blob/main/megatron/model/transformer.py#L606-L623

from itertools import accumulate
from typing import TYPE_CHECKING, Any

import torch
from torch.distributed._functional_collectives import all_to_all_single
from transformers import AttentionInterface, AttentionMaskInterface
from transformers.masking_utils import flash_attention_mask
from transformers.modeling_flash_attention_utils import _flash_attention_forward

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup
    from torch.distributed.device_mesh import DeviceMesh
    from transformers.models.qwen3_moe.modeling_qwen3_moe import (
        Qwen3MoeAttention,
        Qwen3MoeForCausalLM,
    )

    from .para import ParaMeshes


# CP1 和 Ulysses 使用相同的 varlen backend。
FLASH_ATTN_IMPLEMENTATION = 'flash_attention_3'


def chunk_data_for_dp_cp(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    packed_seq_lengths: list[tuple[int, ...]],
    meshes: 'ParaMeshes',
    rank: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """每个 DP rank 取一个 pack，返回本地 token shard 和完整 pack 的 varlen metadata。"""
    assert input_ids.ndim == 2 and labels.shape == input_ids.shape
    assert len(packed_seq_lengths) == input_ids.size(0) == meshes.dp_size, (
        'Expected one pack per DP rank'
    )

    dp_rank, cp_rank = divmod(rank, meshes.cp_size)
    num_tokens = input_ids.size(1)
    assert num_tokens % meshes.cp_size == 0, 'Pack length must be divisible by CP size'
    seq_lengths = packed_seq_lengths[dp_rank]
    assert seq_lengths and all(length > 0 for length in seq_lengths)
    assert sum(seq_lengths) == num_tokens

    tokens_per_rank = num_tokens // meshes.cp_size
    start = cp_rank * tokens_per_rank
    token_slice = slice(start, start + tokens_per_rank)
    # 从 [dp_size, T] 选取本地连续 shard [1, T / cp_size]。
    input_ids = input_ids[dp_rank : dp_rank + 1, token_slice].to(device)
    labels = labels[dp_rank : dp_rank + 1, token_slice].to(device)
    position_ids = torch.cat([torch.arange(length, device=device) for length in seq_lengths])
    position_ids = position_ids[token_slice].unsqueeze(0)
    cu_seqlens = torch.tensor([0, *accumulate(seq_lengths)], dtype=torch.int32, device=device)
    return input_ids, labels, position_ids, cu_seqlens, max(seq_lengths)


def _tokens_to_heads(states: torch.Tensor, cp_group: 'ProcessGroup') -> torch.Tensor:
    num_tokens, num_heads, head_dim = states.shape
    cp_size = cp_group.size()
    heads_per_rank = num_heads // cp_size
    # [T/P, H, D] -> [P, T/P, H/P, D]
    send = states.view(num_tokens, cp_size, heads_per_rank, head_dim).transpose(0, 1).contiguous()
    received = all_to_all_single(send, None, None, cp_group)
    # 按来源 rank 拼接连续 token shard，得到 [T, H/P, D]。
    return received.flatten(0, 1)


def _heads_to_tokens(states: torch.Tensor, cp_group: 'ProcessGroup') -> torch.Tensor:
    num_tokens, heads_per_rank, head_dim = states.shape
    cp_size = cp_group.size()
    # [T, H/P, D] -> [P, T/P, H/P, D]，首轴为目的 rank。
    send = states.view(cp_size, num_tokens // cp_size, heads_per_rank, head_dim).contiguous()
    received = all_to_all_single(send, None, None, cp_group)
    # 按来源 rank 拼接 head shard，得到 [T/P, H, D]。
    return received.transpose(0, 1).flatten(1, 2)


def _ulysses_attention_forward(
    module: 'Qwen3MoeAttention',
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    dropout: float,
    scaling: float,
    sliding_window: int | None,
    cu_seq_lens_q: torch.Tensor,
    cu_seq_lens_k: torch.Tensor,
    max_length_q: int,
    max_length_k: int,
    use_cache: bool | None = None,
    deterministic: bool | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    assert attention_mask is None and not use_cache, 'Ulysses requires packed THD without KV cache'
    assert query.size(0) == key.size(0) == value.size(0) == 1
    assert query.size(2) == key.size(2) == value.size(2)

    # Q/K 已按原始 position_ids 应用 RoPE，交换后按完整序列的 cu_seqlens 计算。
    cp_group = module.cp_group
    # HF 的 [1, H, T/P, D] -> 本地 [T/P, H, D] -> 完整 token 轴的 [T, H/P, D]。
    query = _tokens_to_heads(query[0].transpose(0, 1), cp_group)
    key = _tokens_to_heads(key[0].transpose(0, 1), cp_group)
    value = _tokens_to_heads(value[0].transpose(0, 1), cp_group)
    output = _flash_attention_forward(
        query.unsqueeze(0),
        key.unsqueeze(0),
        value.unsqueeze(0),
        attention_mask=None,
        query_length=query.size(0),
        is_causal=module.is_causal,
        dropout=dropout,
        softmax_scale=scaling,
        sliding_window=sliding_window,
        deterministic=deterministic,
        cu_seq_lens_q=cu_seq_lens_q,
        cu_seq_lens_k=cu_seq_lens_k,
        max_length_q=max_length_q,
        max_length_k=max_length_k,
        attn_implementation=FLASH_ATTN_IMPLEMENTATION,
    )
    return _heads_to_tokens(output[0], cp_group).unsqueeze(0), None


def patch_attn(model: 'Qwen3MoeForCausalLM', cp_mesh: 'DeviceMesh') -> None:
    """为 CP group 启用 Ulysses attention。"""
    assert model.config.attention_dropout == 0, 'FlashAttention 3 requires zero attention dropout'
    cp_size = cp_mesh.size()
    if cp_size == 1:
        return

    assert model.config.num_attention_heads % cp_size == 0
    assert model.config.num_key_value_heads % cp_size == 0, 'CP must divide the number of KV heads'
    assert model.model.rotary_emb.rope_type == 'default', 'CP only supports default RoPE'
    cp_group = cp_mesh.get_group()
    for layer in model.model.layers:
        layer.self_attn.cp_group = cp_group

    AttentionInterface.register('qwen3_moe_ulysses', _ulysses_attention_forward)
    AttentionMaskInterface.register('qwen3_moe_ulysses', flash_attention_mask)
    model.set_attn_implementation('qwen3_moe_ulysses')
