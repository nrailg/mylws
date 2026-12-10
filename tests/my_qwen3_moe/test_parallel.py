"""用真实 Qwen3-30B-A3B checkpoint 对照 FSDP2、HSDP+EP 和 FSDP2+CP。

两节点用 test_parallel.sh 启动。SM120 的 packed CP 使用 flash-attn-4 >= 4.0.0b42。
"""

import argparse
import gc
import os
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.tensor import DTensor, Replicate, Shard
from transformers import AutoTokenizer, Qwen3MoeForCausalLM

from my_qwen3_moe.cp import ZigzagLayout, make_zigzag_layout
from my_qwen3_moe.fake_data import make_input_ids
from my_qwen3_moe.para import ParaMeshes, load_model_distributed, make_meshes


@dataclass
class Reference:
    loss: torch.Tensor
    gradients: dict[str, torch.Tensor]


def train_gbs(
    model: Qwen3MoeForCausalLM,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    layout: ZigzagLayout,
    meshes: ParaMeshes,
) -> torch.Tensor:
    """按 gcore 的 SFT loss 对整个 global batch 的有效 target 归一化。"""
    global_n = labels.ne(-100).sum()
    dist.all_reduce(global_n)
    global_n.clamp_min_(1)
    position_ids = layout.position_ids.unsqueeze(0)

    batch_loss = torch.zeros((), device=input_ids.device)
    for tokens, targets in zip(input_ids, labels, strict=True):
        logits = model(
            input_ids=tokens,
            position_ids=position_ids,
            cp_layout=layout,
            use_cache=False,
            output_router_logits=False,
        ).logits
        assert logits.dtype == torch.bfloat16
        # gcore SFT 在 FP32 logits 上计算 CE。
        loss = F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten(), reduction='sum')
        loss = loss / global_n
        del logits
        scaled_loss = loss * meshes.dp_size * meshes.cp_size
        scaled_loss.backward()

        batch_loss += loss.detach()
    dist.all_reduce(batch_loss)
    return batch_loss


def train_and_test(
    model: Qwen3MoeForCausalLM,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    meshes: ParaMeshes,
    layout: ZigzagLayout,
    reference: Reference | None,
) -> Reference:
    """运行一个布局的 forward/backward，记录或比较本 rank 的梯度。"""
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    ep_size = meshes.ep_size
    assert meshes.cp_mesh.size() == meshes.cp_size
    assert meshes.fsdp_mesh.size() == meshes.dp_size * meshes.cp_size == world_size
    if ep_size > 1:
        assert meshes.ep_mesh is not None and meshes.ep_mesh.size() == ep_size
        assert meshes.fsdp_wo_ep_mesh is not None
        assert meshes.fsdp_wo_ep_mesh.size() * ep_size == meshes.fsdp_mesh.size()
    else:
        assert meshes.ep_mesh is None and meshes.fsdp_wo_ep_mesh is None

    model.zero_grad(set_to_none=True)
    loss_value = train_gbs(model, input_ids, labels, layout, meshes).cpu()
    if reference is not None:
        torch.testing.assert_close(loss_value, reference.loss, atol=0, rtol=5e-3)

    # TODO 通过 R3 选专家，更加严格的 Grad 检查。
    gradients = {}
    gradient_squares = torch.zeros(3, dtype=torch.float64)
    replicate = (Replicate(),) if meshes.fsdp_mesh.ndim == 2 else ()
    for name, param in model.named_parameters():
        assert isinstance(param, DTensor), name
        assert param.device == input_ids.device and param.dtype == torch.float32, name
        assert isinstance(param.grad, DTensor), name
        assert param.grad.dtype == torch.float32, name
        if ep_size > 1 and '.experts.' in name:
            assert param.placements == (*replicate, Shard(1), Shard(0)), name
        else:
            assert param.device_mesh == meshes.fsdp_mesh, name
            assert param.placements == (*replicate, Shard(0)), name

        grad = param.grad.detach()
        # 按 FSDP2 baseline 的 Shard(0) 顺序比较每个 rank 的 slice。
        if grad.placements == (Shard(0),):
            local_grad = grad.to_local().cpu()
        else:
            local_grad = grad.full_tensor().chunk(world_size, dim=0)[rank].cpu()
        if reference is None:
            gradients[name] = local_grad
        else:
            expected = reference.gradients[name]
            gradient_squares += torch.stack(
                (
                    (local_grad - expected).square().sum(),
                    local_grad.square().sum(),
                    expected.square().sum(),
                )
            )

    if reference is not None:
        gradient_squares = gradient_squares.to(input_ids.device)
        dist.all_reduce(gradient_squares)
        difference_norm, actual_norm, expected_norm = gradient_squares.sqrt().tolist()
        norm_error = abs(actual_norm / expected_norm - 1)
        relative_l2 = difference_norm / expected_norm
        metrics = (
            f'ep_size={ep_size} cp_size={meshes.cp_size} '
            f'gradient relative L2={relative_l2:.2%}, norm error={norm_error:.2%}'
        )
        # BF16 can change top-k expert choices. Compare the full-model gradient.
        assert relative_l2 <= 0.05 and norm_error <= 0.01, metrics
        if rank == 0:
            print(metrics, flush=True)
    return Reference(loss_value, gradients)


def test_qwen3_moe_para(
    checkpoint: str, seq_len: int, mbs: int, gbs: int, cp_size: int, device: torch.device
) -> None:
    """各布局从同一批全局样本计算 loss，并对照 FSDP2 的参数梯度。"""
    # FIXME: 创建完整数据，再根据不同测试的 cp size 和 rank 去切分。独立两个函数处理，fake_data() chunk_data_for_cp()。
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    sequence = make_input_ids(tokenizer, seq_len)
    input_ids = torch.cat([sequence.roll(sample, dims=-1) for sample in range(gbs)])
    sample_ids = torch.arange(gbs)
    input_ids[:, 0] = sample_ids % tokenizer.vocab_size
    labels = F.pad(input_ids[:, 1:], (0, 1), value=-100)
    labels[sample_ids % 3 == 0, -2] = -100

    # 每条样本由两条不同长度的 document 组成，所有 DP rank 的长度组合相同。
    chunk_alignment = 2 * cp_size
    assert seq_len >= 3 * chunk_alignment and seq_len % chunk_alignment == 0, (
        'seq_len must be a multiple of 2 * cp_size and at least 6 * cp_size'
    )
    lengths = (chunk_alignment, seq_len - chunk_alignment)
    labels[:, chunk_alignment - 1] = -100

    cases = (
        ('FSDP2', world_size, 1, 1),
        ('FSDP2+CP', world_size, 1, cp_size),
        ('HSDP+EP', world_size // 2, 2, 1),
    )

    reference = None
    model = None
    loaded_sharding = None
    for setup, fsdp_size, ep_size, case_cp_size in cases:
        meshes = make_meshes(fsdp_size=fsdp_size, ep_size=ep_size, cp_size=case_cp_size)
        dp_rank = rank // case_cp_size
        # CP peers split more rows so the local token count per microbatch stays fixed.
        rows = mbs * case_cp_size
        tokens = input_ids[dp_rank :: meshes.dp_size].reshape(-1, rows, seq_len).to(device)
        targets = labels[dp_rank :: meshes.dp_size].reshape_as(tokens).to(device)
        layout = make_zigzag_layout(lengths * rows, meshes.cp_mesh.get_group(), device)
        tokens = tokens.flatten(1).index_select(1, layout.token_indices).unsqueeze(1)
        targets = targets.flatten(1).index_select(1, layout.token_indices).unsqueeze(1)

        if rank == 0:
            print(
                f'Checking {setup} (BF16 FA4, MBS={mbs}, GBS={gbs}, CP={case_cp_size})', flush=True
            )
        sharding = (fsdp_size, ep_size)
        if sharding != loaded_sharding:
            if model is not None:
                # FSDP2 的 hooks 持有循环引用，加载下一套布局前回收上一套模型。
                del model
                torch.cuda.synchronize(device)
                gc.collect()
                torch.cuda.synchronize(device)
            model = load_model_distributed(checkpoint, device, meshes)
            loaded_sharding = sharding
        assert model is not None
        result = train_and_test(model, tokens, targets, meshes, layout, reference)
        if reference is None:
            reference = result
        elif rank == 0:
            print(f'{setup} matches FSDP2 loss and gradients (MBS={mbs}, GBS={gbs})', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, help='Local Qwen3-30B-A3B checkpoint')
    parser.add_argument(
        '--cp-size', type=int, default=2, help='CP group size for the FSDP2+CP case'
    )
    parser.add_argument('--seq-len', type=int, default=32)
    parser.add_argument('--mbs', type=int, default=1, help='Sequences per rank per microbatch')
    parser.add_argument(
        '--gbs', type=int, help='Sequences per global batch (default: two microbatches per rank)'
    )
    args = parser.parse_args()
    assert args.seq_len >= 2, 'seq_len must be at least 2'
    assert args.mbs > 0, 'mbs must be positive'

    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', device_id=device)
    world_size = dist.get_world_size()
    assert world_size in (8, 16, 32), 'Expected 8, 16, or 32 ranks'
    # FIXME cp=1 就是没有 CP，很合理。
    assert 1 < args.cp_size < world_size and world_size % args.cp_size == 0, (
        'cp_size must be greater than 1, divide world size, and leave at least two DP ranks'
    )
    global_microbatch = args.mbs * world_size
    gbs = 2 * global_microbatch if args.gbs is None else args.gbs
    assert gbs > 0 and gbs % global_microbatch == 0, (
        'gbs must be a positive multiple of mbs * world size'
    )
    test_qwen3_moe_para(args.checkpoint, args.seq_len, args.mbs, gbs, args.cp_size, device)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
