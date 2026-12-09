"""Device meshes and FSDP2 wrapping for Qwen3 MoE."""

from dataclasses import dataclass
from functools import partial
from types import MethodType

import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import Shard, distribute_tensor
from transformers import Qwen3MoeForCausalLM

from .ep import expert_parallel_forward


@dataclass
class ParaMeshes:
    dense: DeviceMesh
    cp: DeviceMesh
    dp_size: int
    ep_size: int
    cp_size: int
    ep: DeviceMesh | None = None
    expert_fsdp: DeviceMesh | None = None


def make_meshes(fsdp_size: int | None = None, ep_size: int = 1) -> ParaMeshes:
    """按 dense FSDP 的分片规模构建 dense、EP 和 CP mesh。"""
    world_size = dist.get_world_size()
    if fsdp_size is None:
        fsdp_size = world_size
    assert 0 < fsdp_size and world_size % fsdp_size == 0, 'fsdp_size must divide world size'
    assert 0 < ep_size and fsdp_size % ep_size == 0, 'ep_size must divide fsdp_size'
    dp_replica = world_size // fsdp_size
    replica_dims = ('dp_replicate',) if dp_replica > 1 else ()

    # Reserve the CP axis. Each rank still processes a full sequence.
    cp_size = 1
    dense_grid = init_device_mesh(
        'cuda',
        (dp_replica, fsdp_size, cp_size),
        mesh_dim_names=('dp_replicate', 'dp_shard', 'cp'),
    )
    meshes = ParaMeshes(
        dense=dense_grid[(*replica_dims, 'dp_shard')],
        cp=dense_grid['cp'],
        dp_size=dp_replica * fsdp_size,
        ep_size=ep_size,
        cp_size=cp_size,
    )
    if ep_size > 1:
        expert_grid = init_device_mesh(
            'cuda',
            (dp_replica, fsdp_size // ep_size, ep_size),
            mesh_dim_names=('dp_replicate', 'expert_shard', 'ep'),
        )
        meshes.ep = expert_grid['ep']
        meshes.expert_fsdp = expert_grid[(*replica_dims, 'expert_shard')]
    return meshes


def shard_model(
    model: Qwen3MoeForCausalLM, meshes: ParaMeshes, precision: MixedPrecisionPolicy
) -> None:
    """先分片各层的 experts，再包装 decoder layer 和根模块。"""
    assert model.config.num_experts % meshes.ep_size == 0, 'ep_size must divide num_experts'

    for layer in model.model.layers:
        if meshes.ep is not None:
            experts = layer.mlp.experts
            for name, param in experts.named_parameters():
                # Meta weights carry shape only. DCP loads the local slices later.
                local = distribute_tensor(param, meshes.ep, [Shard(0)], src_data_rank=None)
                setattr(experts, name, nn.Parameter(local))
            experts.forward = MethodType(
                partial(expert_parallel_forward, ep_group=meshes.ep.get_group()), experts
            )
            fully_shard(
                experts,
                mesh=meshes.expert_fsdp,
                mp_policy=precision,
                shard_placement_fn=lambda _: Shard(1),
            )
            # EP dispatch 汇集各 DP rank 的梯度贡献。
            experts.set_gradient_divide_factor(meshes.dp_size)
        fully_shard(layer, mesh=meshes.dense, mp_policy=precision)
    fully_shard(model, mesh=meshes.dense, mp_policy=precision)
