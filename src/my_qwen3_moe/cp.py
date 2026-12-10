# AI 写的 CP 逻辑非常有问题，没有 THD，后续测试的时候先在 EP 测试做完优化，晚点再来改这里。
"""BSHD zigzag context parallelism for Qwen3 MoE using Llama 3 all-gather KV and FA4."""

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
    """按固定 DP rank 和当前 CP group 做 BSHD zigzag 切分（支持 mbs >= 1）。"""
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
    raise NotImplementedError('CP data chunking is not implemented yet. Use cp_size=1 for now.')


def patch_attn(model: Qwen3MoeForCausalLM, cp_mesh: DeviceMesh) -> None:
    """cp_size == 1 保留原版 attention，cp_size > 1 替换为 Llama 3 CP attention。"""
    if cp_mesh.size() == 1:
        return
    cp_group = cp_mesh.get_group()

    """
    for layer in model.model.layers:
        attention = layer.self_attn
        attention.forward = MethodType(partial(cp_attention_forward, cp_group=cp_group), attention)
    """
    raise NotImplementedError(
        'CP attention patching is not implemented yet. Use cp_size=1 for now.'
    )
