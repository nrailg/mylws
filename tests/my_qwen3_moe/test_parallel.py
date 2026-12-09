"""用本地 Qwen3-30B-A3B checkpoint 检查分布式 loss 和梯度。用 test_parallel.sh 启动两节点测试。"""

import argparse
import gc
import os

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.tensor import DTensor, Replicate, Shard
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3MoeConfig, Qwen3MoeForCausalLM

from my_qwen3_moe.cp import patch_model
from my_qwen3_moe.fake_data import make_input_ids
from my_qwen3_moe.para import ParaMeshes, make_meshes, shard_model

MODEL_KWARGS = {
    'dtype': torch.float32,
    'attn_implementation': 'sdpa',
    'experts_implementation': 'grouped_mm',
}


def load_model_distributed(
    checkpoint: str,
    device: torch.device,
    meshes: ParaMeshes,
) -> Qwen3MoeForCausalLM:
    """在 meta 上建模和分片，再从 rank 0 装载真实权重。"""
    config = Qwen3MoeConfig.from_pretrained(checkpoint, local_files_only=True)
    with torch.device('meta'):
        model = AutoModelForCausalLM.from_config(config, **MODEL_KWARGS)
    patch_model(model)
    shard_model(model, meshes, MixedPrecisionPolicy())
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


def forward_backward(
    checkpoint: str,
    input_ids: torch.Tensor,
    fsdp_size: int,
    ep_size: int,
    reference: tuple[torch.Tensor, dict[str, torch.Tensor]] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """运行一个布局的 forward/backward，记录或比较本 rank 的梯度。"""
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    meshes = make_meshes(fsdp_size=fsdp_size, ep_size=ep_size)
    assert meshes.cp.size() == meshes.cp_size == 1
    assert meshes.dense.size() == meshes.dp_size == world_size
    assert meshes.ep_size == ep_size
    if ep_size > 1:
        assert meshes.ep is not None and meshes.ep.size() == ep_size
        assert meshes.expert_fsdp is not None
        assert meshes.expert_fsdp.size() * ep_size == meshes.dense.size()
    else:
        assert meshes.ep is None and meshes.expert_fsdp is None

    # TODO warmup
    # TODO mbs, gbs
    """ ./training_backend/loss/fsdp2_specific_loss.py
    loss = loss * loss_mask.to(loss.device)
    main_loss = torch.sum(loss) / global_n
    main_loss = main_loss * dp_size
    """
    model = load_model_distributed(checkpoint, input_ids.device, meshes)
    loss = model(input_ids=input_ids, labels=input_ids, use_cache=False).loss
    loss_value = loss.detach().cpu()
    if reference is not None:
        torch.testing.assert_close(loss_value, reference[0], atol=1e-6, rtol=1e-6)
    loss.backward()

    gradients = {}
    replicate = (Replicate(),) if fsdp_size < world_size else ()
    for name, param in model.named_parameters():
        assert isinstance(param, DTensor), name
        assert param.device == input_ids.device, name
        assert isinstance(param.grad, DTensor), name
        if ep_size > 1 and '.experts.' in name:
            assert param.placements == (*replicate, Shard(1), Shard(0)), name
        else:
            assert param.device_mesh == meshes.dense, name
            assert param.placements == (*replicate, Shard(0)), name

        grad = param.grad.detach()
        if reference is None:
            gradients[name] = grad.to_local().cpu()
        else:
            # 按 baseline 的 Shard(0) 顺序，每个 rank 只比较自己的 slice。
            local_grad = grad.full_tensor().chunk(world_size, dim=0)[rank].cpu()
            expected = reference[1][name]
            # EP 改变 grouped GEMM 和梯度规约的累加顺序。
            torch.testing.assert_close(
                local_grad,
                expected,
                atol=2e-5,
                rtol=1e-3,
                msg=lambda details: (
                    f'fsdp_size={fsdp_size} ep_size={ep_size} {name}\n{details}\n'
                    f'Gradient norms: {local_grad.norm().item()} vs {expected.norm().item()}'
                ),
            )
    return loss_value, gradients


def compare_parallelism(checkpoint: str, seq_len: int, device: torch.device) -> None:
    """固定 checkpoint 和每个 rank 的输入，对照 FSDP2 验证 HSDP+EP。"""
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    input_ids = make_input_ids(tokenizer, seq_len).roll(rank, dims=-1)
    input_ids[0, 0] = rank
    input_ids = input_ids.to(device)

    reference = forward_backward(checkpoint, input_ids, world_size, 1)
    for setup, fsdp_size, ep_size in (('HSDP+EP', world_size // 2, 2),):
        # FSDP2 的 hooks 持有循环引用，加载下一套布局前回收上一套模型。

        # fixme: cuda sync -> gc -> cuda sync
        gc.collect()

        forward_backward(checkpoint, input_ids, fsdp_size, ep_size, reference)
        if rank == 0:
            print(f'{setup} matches FSDP2 loss and gradients', flush=True)


def main() -> None:
    """用 torchrun 启动 checkpoint 对照测试。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, help='Local Qwen3-30B-A3B checkpoint')
    parser.add_argument('--seq-len', type=int, default=32)
    args = parser.parse_args()
    assert args.seq_len >= 2, 'seq_len must be at least 2'

    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', device_id=device)
    assert dist.get_world_size() in (8, 16, 32), 'Expected 8, 16, or 32 ranks'
    compare_parallelism(args.checkpoint, args.seq_len, device)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
