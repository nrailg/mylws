"""准备 Qwen3 MoE 的 THD batch。"""

from itertools import accumulate
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM

    from .para import ParaMeshes


def chunk_data_for_dp_cp(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    packed_seq_lengths: list[tuple[int, ...]],
    meshes: 'ParaMeshes',
    rank: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """按 DP rank 选择 THD packs，并返回本地 tokens、targets 和 varlen metadata。"""
    if meshes.cp_size != 1:
        raise NotImplementedError('CP data chunking is not implemented yet. Use cp_size=1 for now.')

    assert input_ids.ndim == 2 and labels.shape == input_ids.shape
    assert len(packed_seq_lengths) == input_ids.size(0)
    dp_rank = rank // meshes.cp_size
    sample_slice = slice(dp_rank, None, meshes.dp_size)
    input_ids = input_ids[sample_slice]
    labels = labels[sample_slice]
    local_packed_seq_lengths = packed_seq_lengths[sample_slice]
    assert all(sum(lengths) == input_ids.size(1) for lengths in local_packed_seq_lengths)
    seq_lengths = [length for lengths in local_packed_seq_lengths for length in lengths]
    assert seq_lengths and all(length > 0 for length in seq_lengths)

    positions = torch.cat([torch.arange(length, device=device) for length in seq_lengths])
    position_ids = positions.unsqueeze(0)
    cu_seqlens = torch.tensor([0, *accumulate(seq_lengths)], dtype=torch.int32, device=device)
    return (
        input_ids.reshape(1, -1).to(device),
        labels.reshape(1, -1).to(device),
        position_ids,
        cu_seqlens,
        max(seq_lengths),
    )


def patch_attn(model: 'Qwen3MoeForCausalLM', cp_mesh: 'DeviceMesh') -> None:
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
