"""Check Qwen3 MoE parallelism on 8, 16, or 32 GPUs.

PYTHONPATH=src torchrun --standalone --nproc-per-node=8 tests/my_qwen3_moe/test_parallel.py
Use a shared TMPDIR for a multi-node launch.
"""

import os
from contextlib import nullcontext
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.tensor import DTensor, Replicate, Shard
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from my_qwen3_moe.para import make_meshes
from my_qwen3_moe.train import load_model_distributed


def save_checkpoint(checkpoint: str) -> None:
    torch.manual_seed(123)
    config = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        moe_intermediate_size=64,
        num_experts=dist.get_world_size(),
        num_experts_per_tok=2,
        norm_topk_prob=True,
        max_position_embeddings=128,
    )
    Qwen3MoeForCausalLM(config).save_pretrained(checkpoint)


def forward_backward(
    checkpoint: str,
    input_ids: torch.Tensor,
    fsdp_size: int,
    ep_size: int,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    world_size = dist.get_world_size()
    meshes = make_meshes(fsdp_size=fsdp_size, ep_size=ep_size)
    assert meshes.cp.size() == 1
    assert meshes.dense.size() == world_size
    if ep_size > 1:
        assert meshes.ep is not None and meshes.ep.size() == ep_size
        assert meshes.expert_fsdp is not None
        assert meshes.expert_fsdp.size() * ep_size == meshes.dense.size()
    else:
        assert meshes.ep is None and meshes.expert_fsdp is None

    model = load_model_distributed(
        checkpoint,
        input_ids.device,
        meshes,
        precision=MixedPrecisionPolicy(),
        attn_implementation='sdpa',
    )
    loss = model(input_ids=input_ids, labels=input_ids, use_cache=False).loss
    loss.backward()

    gradients = {}
    replicate = (Replicate(),) if fsdp_size < world_size else ()
    for name, param in model.named_parameters():
        assert isinstance(param, DTensor), name
        assert isinstance(param.grad, DTensor), name
        if ep_size > 1 and '.experts.' in name:
            assert param.placements == (*replicate, Shard(1), Shard(0)), name
        else:
            assert param.device_mesh == meshes.dense, name
            assert param.placements == (*replicate, Shard(0)), name
        gradients[name] = param.grad.detach().full_tensor().cpu()
    return loss.detach().cpu(), gradients


def compare_parallelism(checkpoint: str, device: torch.device) -> None:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    generator = torch.Generator().manual_seed(456 + rank)
    input_ids = torch.randint(128, (2, 32), generator=generator)
    input_ids[0, 0] = rank
    input_ids = input_ids.to(device)
    reference_loss, reference_grads = forward_backward(checkpoint, input_ids, world_size, 1)

    for setup, fsdp_size, ep_size in (
        ('HSDP', world_size // 2, 1),
        ('EP', world_size, 2),
        ('HSDP+EP', world_size // 2, 2),
    ):
        loss, grads = forward_backward(checkpoint, input_ids, fsdp_size, ep_size)
        torch.testing.assert_close(
            loss,
            reference_loss,
            atol=1e-6,
            rtol=1e-6,
            msg=lambda details: f'{setup} loss\n{details}',
        )
        assert grads.keys() == reference_grads.keys(), setup
        for name, grad in grads.items():
            torch.testing.assert_close(
                grad,
                reference_grads[name],
                atol=1e-6,
                rtol=1e-4,
                msg=lambda details: f'{setup} {name}\n{details}',
            )
        if rank == 0:
            print(f'{setup} matches FSDP2 loss and gradients', flush=True)


def main() -> None:
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', device_id=device)
    try:
        assert dist.get_world_size() in (8, 16, 32), 'Expected 8, 16, or 32 ranks'
        scratch = TemporaryDirectory() if dist.get_rank() == 0 else nullcontext()
        with scratch as directory:
            checkpoint = [directory]
            if directory is not None:
                save_checkpoint(directory)
            dist.broadcast_object_list(checkpoint, src=0, device=device)
            compare_parallelism(checkpoint[0], device)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
