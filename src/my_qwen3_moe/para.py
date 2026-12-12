"""Device meshes, FSDP2 wrapping, and distributed loading for Qwen3 MoE."""

from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from transformers import AutoModelForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

from .cp import FLASH_ATTN_IMPLEMENTATION, patch_attn
from .ep import shard_and_patch_ep


@dataclass
class ParaMeshes:
    fsdp_mesh: DeviceMesh
    cp_mesh: DeviceMesh
    dp_size: int
    ep_size: int
    cp_size: int
    ep_mesh: DeviceMesh | None = None
    fsdp_wo_ep_mesh: DeviceMesh | None = None


def make_meshes(fsdp_size: int | None = None, ep_size: int = 1, cp_size: int = 1) -> ParaMeshes:
    """按 dense FSDP 的分片规模构建 dense、EP 和 CP mesh。"""
    world_size = dist.get_world_size()
    if fsdp_size is None:
        fsdp_size = world_size
    assert 0 < fsdp_size and world_size % fsdp_size == 0, 'fsdp_size must divide world size'
    assert 0 < ep_size and fsdp_size % ep_size == 0, 'ep_size must divide fsdp_size'
    assert 0 < cp_size and fsdp_size % cp_size == 0, 'cp_size must divide fsdp_size'
    dp_replica = world_size // fsdp_size
    replica_dims = ('dp_replicate',) if dp_replica > 1 else ()  # fixme

    fsdp_mesh = init_device_mesh(
        'cuda',
        (dp_replica, fsdp_size),
        mesh_dim_names=('dp_replicate', 'dp_shard'),
    )
    cp_grid = init_device_mesh(
        'cuda',
        (world_size // cp_size, cp_size),
        mesh_dim_names=('dp', 'cp'),
    )
    meshes = ParaMeshes(
        fsdp_mesh=fsdp_mesh[(*replica_dims, 'dp_shard')],
        cp_mesh=cp_grid['cp'],
        dp_size=world_size // cp_size,
        ep_size=ep_size,
        cp_size=cp_size,
    )
    if ep_size > 1:
        expert_grid = init_device_mesh(
            'cuda',
            (dp_replica, fsdp_size // ep_size, ep_size),
            mesh_dim_names=('dp_replicate', 'expert_shard', 'ep'),
        )
        meshes.ep_mesh = expert_grid['ep']
        meshes.fsdp_wo_ep_mesh = expert_grid[(*replica_dims, 'expert_shard')]
    return meshes


def shard_model(
    model: Qwen3MoeForCausalLM, meshes: ParaMeshes, precision: MixedPrecisionPolicy
) -> None:
    """用 dense FSDP 包装 decoder layers 和根模块。"""
    grad_divide_factor = meshes.fsdp_mesh.size()
    for layer in model.model.layers:
        fully_shard(layer, mesh=meshes.fsdp_mesh, mp_policy=precision)
        layer.set_gradient_divide_factor(grad_divide_factor)
    fully_shard(model, mesh=meshes.fsdp_mesh, mp_policy=precision)
    model.set_gradient_divide_factor(grad_divide_factor)


def load_model_distributed(
    checkpoint: str,
    device: torch.device,
    meshes: ParaMeshes,
) -> Qwen3MoeForCausalLM:
    """在 meta 上建模和分片，再从 rank 0 装载真实权重。"""
    config = Qwen3MoeConfig.from_pretrained(checkpoint, local_files_only=True)
    with torch.device('meta'):
        model = AutoModelForCausalLM.from_config(
            config,
            dtype=torch.float32,
            attn_implementation=FLASH_ATTN_IMPLEMENTATION,
            experts_implementation='grouped_mm',
        )
    patch_attn(model, meshes.cp_mesh)
    precision = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        cast_forward_inputs=False,
    )
    shard_and_patch_ep(model, meshes, precision)
    shard_model(model, meshes, precision)
    model.to_empty(device=device)

    is_loader = dist.get_rank() == 0
    full_state, buffers = {}, {}
    if is_loader:
        cpu_model = Qwen3MoeForCausalLM.from_pretrained(
            checkpoint,
            local_files_only=True,
            dtype='auto',
        )
        full_state = cpu_model.state_dict()
        buffers = dict(cpu_model.named_buffers())
        del cpu_model
    set_model_state_dict(
        model,
        full_state,
        options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True),
    )
    # 非持久化的 RoPE buffers 由 rank 0 初始化和广播。
    for name, buffer in model.named_buffers():
        assert buffer.device == device, name
        if is_loader:
            buffer.copy_(buffers[name])
        dist.broadcast(buffer, src=0)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    return model.train()
