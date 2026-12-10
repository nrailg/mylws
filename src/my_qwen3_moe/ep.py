"""All-to-all expert parallelism for Qwen3 MoE."""

from functools import partial
from types import MethodType
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed._functional_collectives import all_to_all_single
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor, Shard, distribute_tensor
from transformers.integrations.moe import _grouped_mm

if TYPE_CHECKING:
    from transformers.models.qwen3_moe.modeling_qwen3_moe import (
        Qwen3MoeExperts,
        Qwen3MoeForCausalLM,
    )

    from .para import ParaMeshes


def shard_and_patch_ep(
    model: 'Qwen3MoeForCausalLM', meshes: 'ParaMeshes', precision: MixedPrecisionPolicy
) -> None:
    """对各层 experts 应用 EP 和 expert FSDP。"""
    ep_mesh = meshes.ep_mesh
    if ep_mesh is None:
        return
    assert model.config.num_experts % meshes.ep_size == 0, 'ep_size must divide num_experts'
    ep_group = ep_mesh.get_group()

    for layer in model.model.layers:
        experts = layer.mlp.experts
        # DCP 装载权重前，meta parameters 只提供 shape。
        for name, param in experts.named_parameters():
            local = distribute_tensor(param, ep_mesh, [Shard(0)], src_data_rank=None)
            setattr(experts, name, nn.Parameter(local))

        experts.forward = MethodType(partial(expert_parallel_forward, ep_group=ep_group), experts)
        fully_shard(
            experts,
            mesh=meshes.fsdp_wo_ep_mesh,
            mp_policy=precision,
            shard_placement_fn=lambda _: Shard(1),
        )
        # EP dispatch 汇集各源 rank 的贡献，归约时使用与 dense FSDP 相同的除数。
        experts.set_gradient_divide_factor(meshes.fsdp_mesh.size())


def _inverse_permutation(order: torch.Tensor) -> torch.Tensor:
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(order.numel(), device=order.device)
    return inverse


def _local_experts(
    experts: 'Qwen3MoeExperts',
    rows: torch.Tensor,
    counts: torch.Tensor,
) -> torch.Tensor:
    gate_up_proj = experts.gate_up_proj
    down_proj = experts.down_proj
    if isinstance(gate_up_proj, DTensor):
        gate_up_proj = gate_up_proj.to_local()
    if isinstance(down_proj, DTensor):
        down_proj = down_proj.to_local()

    if rows.size(0) == 0:
        # Empty slices keep both parameters in the graph with zero gradients.
        # FIXME: is that necessary?
        return rows.to(down_proj.dtype) + gate_up_proj[:0].sum() + down_proj[:0].sum()

    offsets = counts.cumsum(0, dtype=torch.int32)
    gate_up = _grouped_mm(rows, gate_up_proj.mT, offs=offsets)
    gate, up = gate_up.chunk(2, dim=-1)
    activated = experts.act_fn(gate) * up
    return _grouped_mm(activated, down_proj.mT, offs=offsets)


def expert_parallel_forward(
    self: 'Qwen3MoeExperts',
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    *,
    ep_group: dist.ProcessGroup,
) -> torch.Tensor:
    """Route tokens to contiguous expert shards and combine their outputs locally."""
    ep_size = ep_group.size()
    num_local_experts = self.num_experts // ep_size
    num_tokens, num_top_k = top_k_index.shape
    expert_ids = top_k_index.flatten()

    # Send each destination just the counts for its experts. Received rows are indexed by source.
    send_counts = expert_ids.bincount(minlength=self.num_experts).view(ep_size, num_local_experts)
    recv_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts, group=ep_group)
    send_sizes, recv_sizes = torch.stack((send_counts.sum(1), recv_counts.sum(1))).tolist()

    # A global expert sort packs routes by destination, then by local expert.
    send_order = expert_ids.argsort()
    # Match the HF grouped path when accumulating gradients for repeated tokens.
    send_rows = hidden_states[send_order // num_top_k]
    recv_rows = all_to_all_single(send_rows, recv_sizes, send_sizes, ep_group)

    # Regroup the received source blocks by local expert for grouped GEMM.
    local_ids = torch.arange(num_local_experts, device=expert_ids.device).repeat(ep_size)
    recv_expert_ids = local_ids.repeat_interleave(
        recv_counts.flatten(),
        output_size=recv_rows.size(0),
    )
    expert_order = recv_expert_ids.argsort()
    expert_rows = recv_rows.index_select(0, expert_order)
    expert_output = _local_experts(self, expert_rows, recv_counts.sum(0))

    send_output = expert_output.index_select(0, _inverse_permutation(expert_order))
    recv_output = all_to_all_single(send_output, send_sizes, recv_sizes, ep_group)
    route_output = recv_output.index_select(0, _inverse_permutation(send_order))
    weighted = route_output.view(num_tokens, num_top_k, hidden_states.size(-1))
    return (weighted * top_k_weights.unsqueeze(-1)).sum(1).to(hidden_states.dtype)
