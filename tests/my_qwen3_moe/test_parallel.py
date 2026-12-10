"""用 Ray + pytest 对照 30B Qwen3 MoE 的 BSHD 并行布局（FSDP / EP / CP / HSDP）。

cp_size=1 直接走原版 HF FA4，cp_size>1 走 zigzag Llama 3 FA4 CP，端到端校验 loss 和逐参数梯度。
两节点 16 卡用 test_parallel.sh 拉起 Ray 集群后运行：
    ./tests/my_qwen3_moe/test_parallel.sh /path/to/Qwen3-30B-A3B
"""

import gc
import math
import os
from contextlib import nullcontext
from typing import Any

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

from my_qwen3_moe.cp import chunk_data_for_cp
from my_qwen3_moe.para import ParaMeshes, load_model_distributed, make_meshes
from my_qwen3_moe.router_replay import router_capture_ctx, router_replay_ctx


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
    position_ids: torch.Tensor | None,
    meshes: ParaMeshes,
    *,
    capture_routing: bool = False,
    replay_routing: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """按 gcore 的 SFT loss 对整个 global batch 的有效 target 归一化。"""
    assert not (capture_routing and replay_routing is not None)
    global_n = labels.ne(-100).sum()
    dist.all_reduce(global_n)
    global_n.clamp_min_(1)

    mbs, local_seq = input_ids.shape[1], input_ids.shape[2]
    captured_mbs: list[torch.Tensor] = []
    batch_loss = torch.zeros((), device=input_ids.device)
    for mb, (tokens, targets) in enumerate(zip(input_ids, labels, strict=True)):
        if replay_routing is None:
            replay_ctx = nullcontext()
        else:
            top_k = replay_routing.size(-1)
            mb_indices = [
                replay_routing[mb, layer_idx].reshape(-1, top_k)
                for layer_idx in range(replay_routing.size(1))
            ]
            replay_ctx = router_replay_ctx(model, mb_indices)

        # backward 的 activation checkpoint recompute 也需要保持同一份 replay indices。
        with replay_ctx:
            if capture_routing:
                with capture_routing(model) as recorded:
                    logits = model(
                        input_ids=tokens,
                        position_ids=position_ids,
                        use_cache=False,
                        output_router_logits=False,
                    ).logits
                assert all(r is not None for r in recorded)
                captured_mbs.append(
                    torch.stack(
                        [r.to(device='cpu', dtype=torch.int16) for r in recorded if r is not None]
                    ).view(len(recorded), mbs, local_seq, -1)
                )
            else:
                logits = model(
                    input_ids=tokens,
                    position_ids=position_ids,
                    use_cache=False,
                    output_router_logits=False,
                ).logits

            # gcore SFT 在 fp32 logits 上计算 CE
            assert logits.dtype == torch.bfloat16
            loss = F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten(), reduction='sum')
            loss = loss / global_n
            del logits
            scaled_loss = loss * meshes.dp_size * meshes.cp_size
            scaled_loss.backward()
            batch_loss += loss.detach()

    dist.all_reduce(batch_loss)
    recorded_routing = torch.stack(captured_mbs) if capture_routing else None
    return batch_loss, recorded_routing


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
    capture_routing: bool,
    ref_routing: torch.Tensor | None,
) -> dict[str, Any]:
    """在单卡 Ray worker 上跑一次 forward/backward，校验 HSDP replica 一致性并回传诊断信息。"""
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
        tokens, targets, position_ids = chunk_data_for_cp(
            input_ids,
            labels,
            mbs,
            meshes,
            rank,
            device,
        )
        replay_routing = None
        if ref_routing is not None:
            assert meshes.cp_size == 1, 'Router replay does not support cp_size > 1 yet'
            replay_routing = ref_routing[rank]

        model.zero_grad(set_to_none=True)
        loss_value, recorded_routing = train_gbs(
            model,
            tokens,
            targets,
            position_ids,
            meshes,
            capture_routing=capture_routing,
            replay_routing=replay_routing,
        )
        loss_value = loss_value.cpu()

        per_param_grad_norm: dict[str, float] = {}
        total_norm_sq = 0.0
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
            norm_sq = full_grad.float().square().sum().item()
            total_norm_sq += norm_sq
            per_param_grad_norm[name] = math.sqrt(norm_sq)
            del full_grad

        return {
            'loss': loss_value.item(),
            'total_grad_norm': math.sqrt(total_norm_sq),
            'per_param_grad_norm': per_param_grad_norm,
            'recorded_routing': recorded_routing,
        }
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
    *,
    capture_routing: bool = False,
    ref_routing_ref: ray.ObjectRef | None = None,
) -> tuple[dict[str, Any], torch.Tensor | None]:
    """使用前 world_size 个 bundle 启动一组 Ray workers，返回 rank 0 诊断信息和可选路由记录。"""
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
            capture_routing,
            ref_routing_ref,
        )
        for rank in range(world_size)
    ]
    results = ray.get(futures)
    result = results[0]
    recorded_routing = None
    if capture_routing:
        recorded_routing = torch.stack([r['recorded_routing'] for r in results])
    return result, recorded_routing


def compare_results(
    setup: str,
    ep_size: int,
    cp_size: int,
    ref: dict[str, Any],
    actual: dict[str, Any],
    *,
    rtol_loss: float = 0.005,
    rtol_grad_norm: float = 0.01,
    per_param_rel: float = 0.05,
    atol_per_param: float = 1e-3,
) -> None:
    """仿 gcore-dev 对照 loss、total_grad_norm 和 per_param_grad_norm。"""
    assert math.isfinite(ref['loss']) and math.isfinite(actual['loss'])
    assert math.isfinite(ref['total_grad_norm']) and math.isfinite(actual['total_grad_norm'])

    loss_rel = abs(actual['loss'] - ref['loss']) / max(abs(ref['loss']), 1e-12)
    assert loss_rel < rtol_loss, (
        f'{setup} loss rel_diff={loss_rel:.6f} >= rtol={rtol_loss} '
        f'(actual={actual["loss"]:.6f}, ref={ref["loss"]:.6f})'
    )

    gnorm_rel = abs(actual['total_grad_norm'] - ref['total_grad_norm']) / max(
        ref['total_grad_norm'], 1e-12
    )
    assert gnorm_rel < rtol_grad_norm, (
        f'{setup} total_grad_norm rel_diff={gnorm_rel:.6f} >= rtol={rtol_grad_norm} '
        f'(actual={actual["total_grad_norm"]:.6f}, ref={ref["total_grad_norm"]:.6f})'
    )

    ref_norms: dict[str, float] = ref['per_param_grad_norm']
    actual_norms: dict[str, float] = actual['per_param_grad_norm']
    ref_only = sorted(set(ref_norms) - set(actual_norms))
    actual_only = sorted(set(actual_norms) - set(ref_norms))
    assert (ref_only, actual_only) == ([], []), (
        f'{setup} per_param_grad_norm key mismatch: ref_only={ref_only}, actual_only={actual_only}'
    )

    worst_param = ''
    worst_rel = 0.0
    worst_ratio = 1.0
    for name in sorted(ref_norms):
        ref_n = ref_norms[name]
        actual_n = actual_norms[name]
        ratio = actual_n / ref_n if ref_n > 1e-12 else float('nan')
        if ref_n > 1e-10:
            rel_diff = abs(ratio - 1.0)
            if rel_diff > worst_rel:
                worst_rel = rel_diff
                worst_param = name
                worst_ratio = ratio
            rel_ok = rel_diff < per_param_rel
            abs_ok = abs(actual_n - ref_n) < atol_per_param
            assert rel_ok or abs_ok, (
                f'{setup} grad norm mismatch on {name}: '
                f'ref={ref_n:.6f}, actual={actual_n:.6f}, '
                f'ratio={ratio:.4f}, abs_diff={abs(actual_n - ref_n):.2e}'
            )
        else:
            assert actual_n < atol_per_param, (
                f'{setup} unexpected non-zero grad norm on {name}: '
                f'ref={ref_n:.6f}, actual={actual_n:.6f}'
            )

    print(
        f'{setup} (ep_size={ep_size} cp_size={cp_size}) '
        f'loss={actual["loss"]:.6f} vs {ref["loss"]:.6f} (rel={loss_rel:.6f}), '
        f'total_grad_norm={actual["total_grad_norm"]:.6f} vs {ref["total_grad_norm"]:.6f} '
        f'(rel={gnorm_rel:.6f}), '
        f'worst_param={worst_param} (ratio={worst_ratio:.4f})',
        flush=True,
    )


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
    assert mbs > 0, 'mbs must be positive'

    global_microbatch = mbs * dp_size
    gbs = 2 * global_microbatch if gbs_opt is None else int(gbs_opt)
    assert gbs > 0 and gbs % global_microbatch == 0, (
        'gbs must be a positive multiple of mbs * dp_size'
    )

    # (setup, world_size, fsdp_size, ep_size, cp_size)
    ref_case = ('FSDP', dp_size, dp_size, 1, 1)
    target_cases = (('HSDP+EP', dp_size, dp_size // 2, 2, 1),)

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
            f'Running baseline {setup} (BF16 FA4, GPUs={world_size}, DP={dp_size}, '
            f'FSDP={fsdp_size}, EP={ep_size}, CP={case_cp_size}, MBS={mbs}, GBS={gbs})',
            flush=True,
        )
        ref, ref_routing = launch_case(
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
            capture_routing=True,
        )
        assert ref_routing is not None
        ref_routing_ref = ray.put(ref_routing)
        print(
            f'{setup} baseline loss={ref["loss"]:.6f}, '
            f'total_grad_norm={ref["total_grad_norm"]:.6f}, '
            f'routing={tuple(ref_routing.shape)}',
            flush=True,
        )

        for idx, (setup, world_size, fsdp_size, ep_size, case_cp_size) in enumerate(
            target_cases, start=1
        ):
            print(
                f'Checking {setup} (BF16 FA4, GPUs={world_size}, DP={dp_size}, '
                f'FSDP={fsdp_size}, EP={ep_size}, CP={case_cp_size}, MBS={mbs}, GBS={gbs})',
                flush=True,
            )
            actual, _ = launch_case(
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
                ref_routing_ref=ref_routing_ref,
            )
            compare_results(setup, ep_size, case_cp_size, ref, actual)
            print(
                f'{setup} matches FSDP loss and grad norms (DP={dp_size}, MBS={mbs}, GBS={gbs})',
                flush=True,
            )
    finally:
        if pg is not None:
            remove_placement_group(pg)
        if ray.is_initialized():
            ray.shutdown()
