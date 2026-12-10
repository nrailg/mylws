"""用 Ray + pytest 对照 30B Qwen3 MoE 的 BSHD 并行布局（FSDP / EP / CP / HSDP）。

cp_size=1 直接走原生 HF SDPA，cp_size>1 走 zigzag FA4 CP，端到端校验 loss 和逐参数梯度。
两节点 16 卡用 test_parallel.sh 拉起 Ray 集群后运行：
    ./tests/my_qwen3_moe/test_parallel.sh /path/to/Qwen3-30B-A3B
"""

import gc
import os

import pytest
import ray
import torch
import torch.distributed as dist
import torch.nn.functional as F
from fake_data import fake_data
from ray.util.placement_group import PlacementGroup, remove_placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
from ray_utils import create_placement_group, get_bundle_node_ip, wait_for_gpus
from torch.distributed.tensor import DTensor, Replicate, Shard
from transformers import Qwen3MoeForCausalLM

from my_qwen3_moe.cp import ZigzagLayout, chunk_data_for_cp
from my_qwen3_moe.para import ParaMeshes, load_model_distributed, make_meshes


def _init_worker_dist(
    rank: int, world_size: int, master_addr: str, master_port: int
) -> torch.device:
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
    return device


def _assert_replica_grads_match(
    name: str,
    local_grad: torch.Tensor,
    replica_group: dist.ProcessGroup,
) -> None:
    """检查 HSDP 同一 dp_replicate 组内各 replica 的本地梯度 shard 一致。"""
    src_rank = dist.get_global_rank(replica_group, 0)
    ref_local = local_grad.clone()
    dist.broadcast(ref_local, src=src_rank, group=replica_group)
    torch.testing.assert_close(
        local_grad,
        ref_local,
        atol=1e-6,
        rtol=1e-5,
        msg=lambda details: f'HSDP dp_replicate mismatch on {name}\n{details}',
    )


def train_gbs(
    model: Qwen3MoeForCausalLM,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    layouts: list[ZigzagLayout] | None,
    meshes: ParaMeshes,
) -> torch.Tensor:
    """按 gcore 的 SFT loss 对整个 global batch 的有效 target 归一化。"""
    global_n = labels.ne(-100).sum()
    dist.all_reduce(global_n)
    global_n.clamp_min_(1)

    batch_loss = torch.zeros((), device=input_ids.device)
    for mb, (tokens, targets) in enumerate(zip(input_ids, labels, strict=True)):
        if layouts is None:
            logits = model(
                input_ids=tokens,
                use_cache=False,
                output_router_logits=False,
            ).logits
        else:
            layout = layouts[mb]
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


@ray.remote(num_gpus=1, max_calls=1)
def _run_case_worker(
    checkpoint: str,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    mbs: int,
    rank: int,
    world_size: int,
    fsdp_size: int,
    ep_size: int,
    cp_size: int,
    master_addr: str,
    master_port: int,
) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
    """在单卡 Ray worker 上跑一次 forward/backward，校验 HSDP replica 一致性并由 rank 0 回传 BF16 完整梯度。"""
    device = _init_worker_dist(rank, world_size, master_addr, master_port)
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

        model = load_model_distributed(checkpoint, device, meshes)
        if cp_size == 1:
            assert mbs == 1, 'Expected mbs == 1'
            # cp_size=1 直接走原生 HF SDPA，作为 CP 路径的独立参考实现。
            model.set_attn_implementation('sdpa')
            sample_slice = slice(rank, None, meshes.dp_size)
            tokens = input_ids[sample_slice].unsqueeze(1).to(device)
            targets = labels[sample_slice].unsqueeze(1).to(device)
            layouts = None
        else:
            seg_lens = [[input_ids.size(1)]] * input_ids.size(0)
            tokens, targets, layouts = chunk_data_for_cp(
                input_ids,
                labels,
                seg_lens,
                mbs,
                meshes,
                rank,
                device,
            )

        model.zero_grad(set_to_none=True)
        loss_value = train_gbs(model, tokens, targets, layouts, meshes).cpu()

        # TODO 通过 R3 选专家，更加严格的逐参数 Grad 检查。
        gradients: dict[str, torch.Tensor] | None = {} if rank == 0 else None
        is_hsdp = meshes.fsdp_mesh.ndim == 2
        replicate = (Replicate(),) if is_hsdp else ()
        dense_replica_group = meshes.fsdp_mesh.get_group('dp_replicate') if is_hsdp else None
        expert_replica_group = (
            meshes.fsdp_wo_ep_mesh.get_group('dp_replicate')
            if is_hsdp and meshes.fsdp_wo_ep_mesh is not None
            else None
        )
        for name, param in model.named_parameters():
            assert isinstance(param, DTensor), name
            assert param.device == device and param.dtype == torch.float32, name
            assert isinstance(param.grad, DTensor), name
            assert param.grad.dtype == torch.float32, name
            is_expert = ep_size > 1 and '.experts.' in name
            if is_expert:
                assert param.placements == (*replicate, Shard(1), Shard(0)), name
            else:
                assert param.device_mesh == meshes.fsdp_mesh, name
                assert param.placements == (*replicate, Shard(0)), name

            grad = param.grad.detach()
            if is_hsdp:
                replica_group = expert_replica_group if is_expert else dense_replica_group
                assert replica_group is not None
                _assert_replica_grads_match(name, grad.to_local(), replica_group)

            full_grad = grad.full_tensor()
            if gradients is not None:
                gradients[name] = full_grad.to(device='cpu', dtype=torch.bfloat16)
            del full_grad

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
    mbs: int,
    world_size: int,
    fsdp_size: int,
    ep_size: int,
    cp_size: int,
    master_port: int,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """使用前 world_size 个 bundle 启动一组 Ray workers，由 rank 0 返回 loss 和完整梯度。"""
    master_addr = get_bundle_node_ip(pg, bundle_indices[0])
    futures = [
        _run_case_worker.options(
            scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=pg,
                placement_group_bundle_index=bundle_indices[rank],
            )
        ).remote(
            checkpoint,
            input_ids_ref,
            labels_ref,
            mbs,
            rank,
            world_size,
            fsdp_size,
            ep_size,
            cp_size,
            master_addr,
            master_port,
        )
        for rank in range(world_size)
    ]
    results = ray.get(futures)
    loss, grads = results[0]
    assert grads is not None
    return loss, grads


def compare_gradients(
    setup: str,
    ep_size: int,
    cp_size: int,
    ref_loss: torch.Tensor,
    ref_grads: dict[str, torch.Tensor],
    loss: torch.Tensor,
    grads: dict[str, torch.Tensor],
) -> None:
    """在 driver 本地逐参数转 FP32，同时检查逐参数梯度和全模型梯度。"""
    torch.testing.assert_close(loss, ref_loss, atol=0, rtol=5e-3)
    assert set(ref_grads) == set(grads)

    gradient_squares = torch.zeros(3, dtype=torch.float64)
    worst_param = ''
    worst_rel_l2 = 0.0
    for name, expected in ref_grads.items():
        actual = grads[name]
        assert actual.shape == expected.shape, f'{name}: {actual.shape} vs {expected.shape}'
        actual_f32 = actual.float()
        expected_f32 = expected.float()
        diff_sq = (actual_f32 - expected_f32).square().sum()
        actual_sq = actual_f32.square().sum()
        expected_sq = expected_f32.square().sum()
        gradient_squares += torch.stack((diff_sq, actual_sq, expected_sq))

        diff_norm = diff_sq.sqrt().item()
        param_actual_norm = actual_sq.sqrt().item()
        param_expected_norm = expected_sq.sqrt().item()
        if param_expected_norm > 1e-6:
            param_rel_l2 = diff_norm / param_expected_norm
            if param_rel_l2 > worst_rel_l2:
                worst_rel_l2 = param_rel_l2
                worst_param = name
            assert param_rel_l2 <= 0.05 or diff_norm <= 1e-4, (
                f'{setup} per-param grad mismatch on {name}: '
                f'rel_l2={param_rel_l2:.4f} (actual_norm={param_actual_norm:.4g}, '
                f'expected_norm={param_expected_norm:.4g}, diff_norm={diff_norm:.4g})'
            )
        else:
            assert param_actual_norm <= 1e-4, (
                f'{setup} unexpected non-zero grad on {name}: '
                f'actual_norm={param_actual_norm:.4g}, expected_norm={param_expected_norm:.4g}'
            )

    difference_norm, actual_norm, expected_norm = gradient_squares.sqrt().tolist()
    norm_error = abs(actual_norm / expected_norm - 1)
    relative_l2 = difference_norm / expected_norm
    metrics = (
        f'{setup} (ep_size={ep_size} cp_size={cp_size}) '
        f'loss={loss.item():.6f} vs {ref_loss.item():.6f}, '
        f'gradient relative L2={relative_l2:.2%}, norm error={norm_error:.2%}, '
        f'worst param={worst_param} ({worst_rel_l2:.2%})'
    )
    assert relative_l2 <= 0.05 and norm_error <= 0.01, metrics
    print(metrics, flush=True)


def test_qwen3_moe_para(pytestconfig: pytest.Config) -> None:
    """固定 dp_size，用 Ray 对照 30B Qwen3 MoE 的多种并行布局（FSDP / EP / CP / HSDP）。"""
    checkpoint = pytestconfig.getoption('--checkpoint')
    if checkpoint is None:
        pytest.skip('Pass --checkpoint to run the 30B Qwen3 MoE parallel parity test')

    dp_size = int(pytestconfig.getoption('--dp-size'))
    seq_len = int(pytestconfig.getoption('--seq-len'))
    mbs = int(pytestconfig.getoption('--mbs'))
    gbs_opt = pytestconfig.getoption('--gbs')
    master_port = int(pytestconfig.getoption('--master-port'))

    assert dp_size > 0 and dp_size % 2 == 0, 'dp_size must be a positive even integer'
    assert mbs == 1, 'Expected mbs == 1'

    global_microbatch = mbs * dp_size
    gbs = 2 * global_microbatch if gbs_opt is None else int(gbs_opt)
    assert gbs > 0 and gbs % global_microbatch == 0, (
        'gbs must be a positive multiple of mbs * dp_size'
    )

    # (setup, world_size, fsdp_size, ep_size, cp_size)
    ref_case = ('FSDP', dp_size, dp_size, 1, 1)
    target_cases = (
        ('FSDP+EP', dp_size, dp_size, 2, 1),
        ('FSDP+CP', dp_size * 2, dp_size * 2, 1, 2),
        ('HSDP+EP+CP', dp_size * 2, dp_size, 2, 2),
    )

    all_cases = (ref_case, *target_cases)
    max_cp_size = max(cp_size for _, _, _, _, cp_size in all_cases)
    assert seq_len > 0 and seq_len % (2 * max_cp_size) == 0, (
        f'seq_len must be a positive multiple of {2 * max_cp_size}'
    )
    max_gpus = max(world_size for _, world_size, _, _, _ in all_cases)
    ray.init(address='auto')
    pg = None
    try:
        total_gpus = wait_for_gpus(max_gpus)
        assert total_gpus >= max_gpus, (
            f'Need at least {max_gpus} GPUs in Ray cluster, got {total_gpus}'
        )
        pg, bundle_indices = create_placement_group(max_gpus)

        input_ids, labels = fake_data(checkpoint, seq_len, gbs, max_cp_size)
        input_ids_ref = ray.put(input_ids)
        labels_ref = ray.put(labels)

        setup, world_size, fsdp_size, ep_size, case_cp_size = ref_case
        print(
            f'Running baseline {setup} (BF16 SDPA, GPUs={world_size}, DP={dp_size}, '
            f'FSDP={fsdp_size}, EP={ep_size}, CP={case_cp_size}, MBS={mbs}, GBS={gbs})',
            flush=True,
        )
        ref_loss, ref_grads = launch_case(
            pg,
            bundle_indices,
            checkpoint,
            input_ids_ref,
            labels_ref,
            mbs,
            world_size,
            fsdp_size,
            ep_size,
            case_cp_size,
            master_port,
        )
        print(f'{setup} baseline loss={ref_loss.item():.6f}', flush=True)

        for idx, (setup, world_size, fsdp_size, ep_size, case_cp_size) in enumerate(
            target_cases, start=1
        ):
            backend = 'BF16 SDPA' if case_cp_size == 1 else 'BF16 FA4'
            print(
                f'Checking {setup} ({backend}, GPUs={world_size}, DP={dp_size}, '
                f'FSDP={fsdp_size}, EP={ep_size}, CP={case_cp_size}, MBS={mbs}, GBS={gbs})',
                flush=True,
            )
            loss, grads = launch_case(
                pg,
                bundle_indices,
                checkpoint,
                input_ids_ref,
                labels_ref,
                mbs,
                world_size,
                fsdp_size,
                ep_size,
                case_cp_size,
                master_port + idx,
            )
            compare_gradients(setup, ep_size, case_cp_size, ref_loss, ref_grads, loss, grads)
            del grads
            print(
                f'{setup} matches FSDP loss and gradients (DP={dp_size}, MBS={mbs}, GBS={gbs})',
                flush=True,
            )
    finally:
        if pg is not None:
            remove_placement_group(pg)
        if ray.is_initialized():
            ray.shutdown()
