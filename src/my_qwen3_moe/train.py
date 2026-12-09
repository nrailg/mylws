"""Run with PYTHONPATH=src torchrun --standalone --nproc-per-node=8 -m my_qwen3_moe.train."""

import argparse
import os
import time

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3MoeConfig, Qwen3MoeForCausalLM

from .data import make_input_ids
from .model import patch_model


def load_model_distributed(checkpoint: str, device: torch.device) -> Qwen3MoeForCausalLM:
    model_kwargs = {
        'dtype': torch.float32,
        'attn_implementation': 'flash_attention_2',
        'experts_implementation': 'grouped_mm',
    }
    is_loader = dist.get_rank() == 0
    if is_loader:
        model = Qwen3MoeForCausalLM.from_pretrained(
            checkpoint,
            local_files_only=True,
            **model_kwargs,
        )
        full_state = model.state_dict()
    else:
        config = Qwen3MoeConfig.from_pretrained(checkpoint, local_files_only=True)
        with torch.device('meta'):
            model = AutoModelForCausalLM.from_config(config, **model_kwargs)
        full_state = {}

    patch_model(model)
    dp_mesh = init_device_mesh('cuda', (dist.get_world_size(),), mesh_dim_names=('dp',))
    precision = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for layer in model.model.layers:
        fully_shard(layer, mesh=dp_mesh, mp_policy=precision)
    fully_shard(model, mesh=dp_mesh, mp_policy=precision)

    if not is_loader:
        model.to_empty(device=device)
    set_model_state_dict(
        model,
        full_state,
        options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True),
    )
    # to_empty also clears the non-persistent RoPE buffers.
    for buffer in model.buffers():
        dist.broadcast(buffer, src=0)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    return model.train()


def train(args: argparse.Namespace, device: torch.device) -> None:
    rank = dist.get_rank()
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    input_ids = make_input_ids(tokenizer, args.seq_len).to(device)

    if rank == 0:
        print(f'Loading {args.checkpoint} on {dist.get_world_size()} ranks', flush=True)
    model = load_model_distributed(args.checkpoint, device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, foreach=False)

    torch.cuda.reset_peak_memory_stats(device)
    for step in range(1, args.steps + 1):
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_ids=input_ids, labels=input_ids, use_cache=False).loss
        mean_loss = loss.detach().clone()
        dist.all_reduce(mean_loss, op=dist.ReduceOp.AVG)
        torch._assert_async(mean_loss.isfinite(), f'Non-finite loss at step {step}')

        loss.backward()
        optimizer.step()
        peak_gib = torch.tensor(torch.cuda.max_memory_allocated(device) / 2**30, device=device)
        dist.all_reduce(peak_gib, op=dist.ReduceOp.MAX)
        if rank == 0:
            print(
                f'step={step} seq_len={input_ids.size(1)} loss={mean_loss.item():.6f} '
                f'seconds={time.perf_counter() - started:.2f} peak_gib={peak_gib.item():.2f}',
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, help='Local Qwen3-30B-A3B checkpoint')
    parser.add_argument('--seq-len', type=int, default=32_768)
    parser.add_argument('--steps', type=int, default=1)
    parser.add_argument('--lr', type=float, default=0.01)
    args = parser.parse_args()
    if args.seq_len < 2 or args.steps < 1:
        parser.error('--seq-len must be at least 2 and --steps must be positive')

    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', device_id=device)
    try:
        train(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
