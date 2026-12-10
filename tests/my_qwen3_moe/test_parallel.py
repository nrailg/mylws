"""用 Ray + 真实 Qwen3-30B-A3B checkpoint 对照固定 DP 下的 FSDP、EP、CP 和 HSDP。

固定 dp_size（默认 8）：cp_size=1 用 8 卡，cp_size=2 用 16 卡，逐 microbatch 严格对齐。
两节点 16 卡用 test_parallel.sh 拉起 Ray 集群后运行。
"""

import argparse
import gc
import os
import random
from itertools import accumulate

import ray
import torch
import torch.distributed as dist
import torch.nn.functional as F
from ray.util.placement_group import PlacementGroup, remove_placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
from ray_utils import create_placement_group, get_bundle_node_ip, wait_for_gpus
from torch.distributed.tensor import DTensor, Replicate, Shard
from transformers import AutoTokenizer, Qwen3MoeForCausalLM

from my_qwen3_moe.cp import ZigzagLayout, make_zigzag_layout
from my_qwen3_moe.fake_data import make_input_ids
from my_qwen3_moe.para import ParaMeshes, load_model_distributed, make_meshes


def fake_data(
    checkpoint: str,
    seq_len: int,
    gbs: int,
    cp_size: int,
) -> tuple[torch.Tensor, torch.Tensor, list[list[int]]]:
    """构造全局 packed fake data，每条样本随机切成 1~8 条对齐到 2 * cp_size 的 document。"""
    chunk_alignment = 2 * cp_size
    assert seq_len > 0 and seq_len % chunk_alignment == 0, (
        'seq_len must be a positive multiple of 2 * cp_size'
    )
    num_units = seq_len // chunk_alignment
    max_docs = min(8, num_units)
    rng = random.Random(0)
    doc_lengths: list[list[int]] = []
    for _ in range(gbs):
        num_docs = rng.randint(1, max_docs)
        cuts = sorted(rng.sample(range(1, num_units), num_docs - 1))
        sample_lengths = [
            (end - start) * chunk_alignment
            for start, end in zip((0, *cuts), (*cuts, num_units), strict=True)
        ]
        doc_lengths.append(sample_lengths)

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    sequence = make_input_ids(tokenizer, seq_len)
    sample_ids = torch.arange(gbs)
    input_ids = torch.cat([sequence.roll(sample, dims=-1) for sample in range(gbs)])
    input_ids[:, 0] = sample_ids % tokenizer.vocab_size
    labels = F.pad(input_ids[:, 1:], (0, 1), value=-100)
    labels[sample_ids % 3 == 0, -2] = -100
    for sample_id, sample_lengths in enumerate(doc_lengths):
        for end in accumulate(sample_lengths):
            labels[sample_id, end - 1] = -100
    return (
        input_ids,
        labels,
        doc_lengths,
    )


def chunk_data_for_cp(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    doc_lengths: list[list[int]],
    mbs: int,
    meshes: ParaMeshes,
    rank: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, list[ZigzagLayout]]:
    """按固定 DP rank 和当前 CP group 切分本 rank 的 microbatches（THD 固定 mbs=1）。"""
    assert mbs == 1, 'THD expects mbs == 1'
    dp_rank = rank // meshes.cp_size
    sample_slice = slice(dp_rank, None, meshes.dp_size)
    cp_group = meshes.cp_mesh.get_group()

    layouts = [
        make_zigzag_layout(lengths, cp_group, device) for lengths in doc_lengths[sample_slice]
    ]
    mb_ids = torch.arange(len(layouts), device=device)[:, None]  # [num_mb, 1]
    idx = torch.stack([layout.token_indices for layout in layouts])  # [num_mb, seq_len // cp_size]
    tokens = input_ids[sample_slice].to(device)[mb_ids, idx].unsqueeze(1)
    targets = labels[sample_slice].to(device)[mb_ids, idx].unsqueeze(1)
    return (
        tokens,  # [num_mb, 1, seq_len // cp_size]
        targets,  # [num_mb, 1, seq_len // cp_size]
        layouts,  # len = num_mb (gbs // dp_size)
    )


def train_gbs(
    model: Qwen3MoeForCausalLM,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    layouts: list[ZigzagLayout],
    meshes: ParaMeshes,
) -> torch.Tensor:
    """按 gcore 的 SFT loss 对整个 global batch 的有效 target 归一化。"""
    global_n = labels.ne(-100).sum()
    dist.all_reduce(global_n)
    global_n.clamp_min_(1)

    batch_loss = torch.zeros((), device=input_ids.device)
    for tokens, targets, layout in zip(input_ids, labels, layouts, strict=True):
        logits = model(
            input_ids=tokens,
            position_ids=layout.position_ids.unsqueeze(0),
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


@ray.remote(num_gpus=1, num_returns=2, max_calls=1)
def _run_case_worker(
    checkpoint: str,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    doc_lengths: list[list[int]],
    mbs: int,
    rank: int,
    world_size: int,
    fsdp_size: int,
    ep_size: int,
    cp_size: int,
    master_addr: str,
    master_port: int,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """在单卡 Ray worker 上跑一次 forward/backward，并把本 rank 的本地梯度回传给 driver。"""
    os.environ['MASTER_ADDR'] = master_addr
    os.environ['MASTER_PORT'] = str(master_port)
    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    os.environ['LOCAL_RANK'] = '0'

    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend='nccl',
        rank=rank,
        world_size=world_size,
        device_id=device,
    )
    model = None
    try:
        meshes = make_meshes(fsdp_size=fsdp_size, ep_size=ep_size, cp_size=cp_size)
        assert meshes.cp_mesh.size() == meshes.cp_size == cp_size
        assert meshes.fsdp_mesh.size() == meshes.dp_size * meshes.cp_size == world_size
        if ep_size > 1:
            assert meshes.ep_mesh is not None and meshes.ep_mesh.size() == ep_size
            assert meshes.fsdp_wo_ep_mesh is not None
            assert meshes.fsdp_wo_ep_mesh.size() * ep_size == meshes.fsdp_mesh.size()
        else:
            assert meshes.ep_mesh is None and meshes.fsdp_wo_ep_mesh is None

        tokens, targets, layouts = chunk_data_for_cp(
            input_ids,
            labels,
            doc_lengths,
            mbs,
            meshes,
            rank,
            device,
        )
        model = load_model_distributed(checkpoint, device, meshes)
        model.zero_grad(set_to_none=True)
        loss_value = train_gbs(model, tokens, targets, layouts, meshes).cpu()

        # TODO 通过 R3 选专家，更加严格的 Grad 检查。
        gradients: dict[str, torch.Tensor] = {}
        replicate = (Replicate(),) if meshes.fsdp_mesh.ndim == 2 else ()
        for name, param in model.named_parameters():
            assert isinstance(param, DTensor), name
            assert param.device == device and param.dtype == torch.float32, name
            assert isinstance(param.grad, DTensor), name
            assert param.grad.dtype == torch.float32, name
            if ep_size > 1 and '.experts.' in name:
                assert param.placements == (*replicate, Shard(1), Shard(0)), name
            else:
                assert param.device_mesh == meshes.fsdp_mesh, name
                assert param.placements == (*replicate, Shard(0)), name

            grad = param.grad.detach()
            if grad.placements == (Shard(0),):
                local_grad = grad.to_local().cpu()
            else:
                local_grad = grad.full_tensor().chunk(world_size, dim=0)[rank].cpu()
            gradients[name] = local_grad

        return loss_value, gradients
    finally:
        del model
        torch.cuda.synchronize(device)
        gc.collect()
        torch.cuda.empty_cache()
        if dist.is_initialized():
            dist.destroy_process_group()


def launch_case(
    pg: PlacementGroup,
    bundle_indices: list[int],
    checkpoint: str,
    input_ids_ref: ray.ObjectRef,
    labels_ref: ray.ObjectRef,
    doc_lengths_ref: ray.ObjectRef,
    mbs: int,
    world_size: int,
    fsdp_size: int,
    ep_size: int,
    cp_size: int,
    master_port: int,
) -> tuple[torch.Tensor, list[ray.ObjectRef]]:
    """使用前 world_size 个 bundle 启动一组 Ray workers，等待完成后返回 loss 与梯度 refs。"""
    master_addr = get_bundle_node_ip(pg, bundle_indices[0])
    loss_refs: list[ray.ObjectRef] = []
    grad_refs: list[ray.ObjectRef] = []
    for rank in range(world_size):
        loss_ref, grad_ref = _run_case_worker.options(
            scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=pg,
                placement_group_bundle_index=bundle_indices[rank],
            )
        ).remote(
            checkpoint,
            input_ids_ref,
            labels_ref,
            doc_lengths_ref,
            mbs,
            rank,
            world_size,
            fsdp_size,
            ep_size,
            cp_size,
            master_addr,
            master_port,
        )
        loss_refs.append(loss_ref)
        grad_refs.append(grad_ref)

    losses = ray.get(loss_refs)
    return losses[0], grad_refs


def compare_gradients(
    setup: str,
    ep_size: int,
    cp_size: int,
    base_loss: torch.Tensor,
    base_grad_refs: list[ray.ObjectRef],
    target_loss: torch.Tensor,
    target_grad_refs: list[ray.ObjectRef | None],
) -> None:
    """逐 baseline shard 对比 loss 和全模型梯度（按需拉取，避免 driver 内存峰值翻倍）。"""
    torch.testing.assert_close(target_loss, base_loss, atol=0, rtol=5e-3)

    base_world = len(base_grad_refs)
    target_world = len(target_grad_refs)
    assert target_world % base_world == 0
    shards_per_base = target_world // base_world

    gradient_squares = torch.zeros(3, dtype=torch.float64)
    for base_rank in range(base_world):
        expected_grads = ray.get(base_grad_refs[base_rank])
        start = base_rank * shards_per_base
        target_parts = [ray.get(target_grad_refs[start + i]) for i in range(shards_per_base)]
        for i in range(shards_per_base):
            target_grad_refs[start + i] = None

        assert set(expected_grads) == set(target_parts[0])
        for name, expected in expected_grads.items():
            if shards_per_base == 1:
                actual = target_parts[0][name]
            else:
                actual = torch.cat([part[name] for part in target_parts], dim=0)
            assert actual.shape == expected.shape, f'{name}: {actual.shape} vs {expected.shape}'
            gradient_squares += torch.stack(
                (
                    (actual - expected).square().sum(),
                    actual.square().sum(),
                    expected.square().sum(),
                )
            )
        del expected_grads, target_parts

    difference_norm, actual_norm, expected_norm = gradient_squares.sqrt().tolist()
    norm_error = abs(actual_norm / expected_norm - 1)
    relative_l2 = difference_norm / expected_norm
    metrics = (
        f'{setup} (ep_size={ep_size} cp_size={cp_size}) '
        f'loss={target_loss.item():.6f} vs {base_loss.item():.6f}, '
        f'gradient relative L2={relative_l2:.2%}, norm error={norm_error:.2%}'
    )
    # BF16 can change top-k expert choices. Compare the full-model gradient.
    assert relative_l2 <= 0.05 and norm_error <= 0.01, metrics
    print(metrics, flush=True)


def test_qwen3_moe_para(
    checkpoint: str,
    seq_len: int,
    mbs: int,
    gbs: int,
    dp_size: int,
    master_port: int,
) -> None:
    """固定 dp_size，用 Ray 对照多种并行布局（FSDP / EP / CP / HSDP）。"""
    # (setup, world_size, fsdp_size, ep_size, cp_size)
    cases = (
        ('FSDP', dp_size, dp_size, 1, 1),
        ('FSDP+EP', dp_size, dp_size, 2, 1),
        ('FSDP+CP', dp_size * 2, dp_size * 2, 1, 2),
        ('HSDP+EP+CP', dp_size * 2, dp_size, 2, 2),
    )

    max_cp_size = max(cp_size for _, _, _, _, cp_size in cases)
    max_gpus = max(world_size for _, world_size, _, _, _ in cases)
    ray.init(address='auto')
    pg = None
    try:
        total_gpus = wait_for_gpus(max_gpus)
        assert total_gpus >= max_gpus, (
            f'Need at least {max_gpus} GPUs in Ray cluster, got {total_gpus}'
        )
        pg, bundle_indices = create_placement_group(max_gpus)

        input_ids, labels, doc_lengths = fake_data(checkpoint, seq_len, gbs, max_cp_size)
        input_ids_ref = ray.put(input_ids)
        labels_ref = ray.put(labels)
        doc_lengths_ref = ray.put(doc_lengths)

        base_loss = None
        base_grad_refs: list[ray.ObjectRef] | None = None
        for idx, (setup, world_size, fsdp_size, ep_size, case_cp_size) in enumerate(cases):
            print(
                f'Checking {setup} (BF16 FA4, GPUs={world_size}, DP={dp_size}, '
                f'FSDP={fsdp_size}, EP={ep_size}, CP={case_cp_size}, MBS={mbs}, GBS={gbs})',
                flush=True,
            )
            loss_value, grad_refs = launch_case(
                pg,
                bundle_indices,
                checkpoint,
                input_ids_ref,
                labels_ref,
                doc_lengths_ref,
                mbs,
                world_size,
                fsdp_size,
                ep_size,
                case_cp_size,
                master_port + idx,
            )
            if base_grad_refs is None:
                base_loss = loss_value
                base_grad_refs = grad_refs
                print(f'{setup} baseline loss={base_loss.item():.6f}', flush=True)
            else:
                assert base_loss is not None
                compare_gradients(
                    setup,
                    ep_size,
                    case_cp_size,
                    base_loss,
                    base_grad_refs,
                    loss_value,
                    grad_refs,
                )
                del grad_refs
                print(
                    f'{setup} matches FSDP loss and gradients (DP={dp_size}, MBS={mbs}, GBS={gbs})',
                    flush=True,
                )
    finally:
        if pg is not None:
            remove_placement_group(pg)
        if ray.is_initialized():
            ray.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, help='Local Qwen3-30B-A3B checkpoint')
    parser.add_argument('--dp-size', type=int, default=8, help='Fixed DP size across all cases')
    parser.add_argument('--seq-len', type=int, default=32)
    parser.add_argument('--mbs', type=int, default=1, help='Sequences per DP rank per microbatch')
    parser.add_argument(
        '--gbs', type=int, help='Sequences per global batch (default: two microbatches per DP rank)'
    )
    parser.add_argument('--master-port', type=int, default=29500)
    args = parser.parse_args()
    assert args.dp_size > 0 and args.dp_size % 2 == 0, 'dp_size must be a positive even integer'
    assert args.seq_len >= 2, 'seq_len must be at least 2'
    assert args.mbs == 1, 'THD expects mbs == 1'

    global_microbatch = args.mbs * args.dp_size
    gbs = 2 * global_microbatch if args.gbs is None else args.gbs
    assert gbs > 0 and gbs % global_microbatch == 0, (
        'gbs must be a positive multiple of mbs * dp_size'
    )
    test_qwen3_moe_para(
        args.checkpoint,
        args.seq_len,
        args.mbs,
        gbs,
        args.dp_size,
        args.master_port,
    )


if __name__ == '__main__':
    main()
