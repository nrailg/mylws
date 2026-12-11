"""用 Ray + pytest 对照 30B Qwen3 MoE 的 THD 并行布局（FSDP / HSDP / EP / CP）。

各布局均使用 transformers==5.5.4 的 FlashAttention 2 varlen，校验 logits、loss 和 grad norm。
用 test_para.sh 拉起两节点 16 卡 Ray 集群，每个 DP rank 对应一个 4096-token pack：
    bash tests/my_qwen3_moe/test_para.sh /path/to/Qwen3-30B-A3B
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

from my_qwen3_moe.cp import chunk_data_for_dp_cp
from my_qwen3_moe.para import ParaMeshes, load_model_distributed, make_meshes
from my_qwen3_moe.r3 import router_capture_ctx, router_replay_ctx

LOGITS_RTOL = 0.02
LOGITS_ATOL = 0.05


def _init_worker_dist(
    rank: int, world_size: int, master_addr: str, master_port: int
) -> torch.device:
    assert 'CUDA_VISIBLE_DEVICES' not in os.environ, 'Start the Ray cluster with test_para.sh'
    (gpu_id,) = ray.get_gpu_ids()
    local_rank = int(gpu_id)

    os.environ['MASTER_ADDR'] = master_addr
    os.environ['MASTER_PORT'] = str(master_port)
    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    os.environ['LOCAL_RANK'] = str(local_rank)

    device = torch.device('cuda', local_rank)
    torch.cuda.set_device(device)
    # FSDP 与 EP 的 expert batch shape 不同，使用相同的 BF16 GEMM reduction 精度。
    torch.backends.cuda.preferred_blas_library('cublaslt')
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, False)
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


def train_batch(
    model: Qwen3MoeForCausalLM,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    position_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    meshes: ParaMeshes,
    *,
    capture_routing: bool = False,
    replay_routing: torch.Tensor | None = None,
    ref_logits: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, list[str]]:
    """跑一次 forward/backward，按各 rank 的有效 target 总数归一化 SFT loss。"""
    assert not (capture_routing and replay_routing is not None)
    global_n = labels.ne(-100).sum()
    dist.all_reduce(global_n)
    global_n.clamp_min_(1)

    replay_ctx = (
        router_replay_ctx(model, replay_routing.unbind(), cp_mesh=meshes.cp_mesh)
        if replay_routing is not None
        else nullcontext()
    )
    capture_ctx = router_capture_ctx(model) if capture_routing else nullcontext()
    recorded_routing = None
    captured_logits = None
    logits_mismatches: list[str] = []

    # backward 的 activation checkpoint recompute 也需要保持同一份 replay indices。
    with replay_ctx:
        with capture_ctx as recorded:
            logits = model(
                input_ids=input_ids,
                position_ids=position_ids,
                cu_seq_lens_q=cu_seqlens,
                cu_seq_lens_k=cu_seqlens,
                max_length_q=max_seqlen,
                max_length_k=max_seqlen,
                use_cache=False,
                output_router_logits=False,
            ).logits
        if recorded is not None:
            assert all(indices is not None for indices in recorded)
            recorded_routing = torch.stack(
                [indices.to(device='cpu', dtype=torch.int16) for indices in recorded]
            )

        assert logits.dtype == torch.bfloat16
        if ref_logits is None:
            captured_logits = logits.detach().cpu()
        else:
            try:
                torch.testing.assert_close(
                    logits.detach().float(),
                    ref_logits.to(device=logits.device, dtype=torch.float32),
                    rtol=LOGITS_RTOL,
                    atol=LOGITS_ATOL,
                )
            except AssertionError as error:
                logits_mismatches.append(str(error))

        # gcore SFT 在 FP32 logits 上计算 CE。
        loss = F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(), reduction='sum')
        loss = loss / global_n
        del logits
        (loss * meshes.dp_size * meshes.cp_size).backward()

    batch_loss = loss.detach()
    dist.all_reduce(batch_loss)
    return batch_loss, recorded_routing, captured_logits, logits_mismatches


@ray.remote(num_gpus=1, max_calls=1, num_returns=2)
def _run_case_worker(
    checkpoint: str,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    packed_seq_lengths: list[tuple[int, ...]],
    rank: int,
    world_size: int,
    fsdp_size: int,
    ep_size: int,
    cp_size: int,
    master_addr: str,
    master_port: int,
    capture_routing: bool,
    ref_routing: torch.Tensor | None,
    ref_logits: torch.Tensor | None,
) -> tuple[dict[str, Any], torch.Tensor | None]:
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
        # CP 暂不支持 router aux loss。按 HF 的口径在 CP group 上汇总有效 token 数和
        # 各 top-k slot 的 expert 选中次数，对每个 expert 的概率和做可微 all-reduce。
        # 用完整 pack 的统计量计算 aux loss，每个 CP group 只计入一次。
        model.router_aux_loss_coef = 0.0
        tokens, targets, position_ids, cu_seqlens, max_seqlen = chunk_data_for_dp_cp(
            input_ids,
            labels,
            packed_seq_lengths,
            meshes,
            rank,
            device,
        )

        # baseline logits 对应完整 DP pack，沿 token 轴取出本地 CP shard。
        if ref_logits is not None:
            ref_logits = ref_logits.chunk(cp_size, dim=1)[rank % cp_size]

        loss_value, recorded_routing, captured_logits, logits_mismatches = train_batch(
            model,
            tokens,
            targets,
            position_ids,
            cu_seqlens,
            max_seqlen,
            meshes,
            capture_routing=capture_routing,
            replay_routing=ref_routing,
            ref_logits=ref_logits,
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
            'logits_mismatches': logits_mismatches,
        }, captured_logits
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
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    packed_seq_lengths: list[tuple[int, ...]],
    world_size: int,
    fsdp_size: int,
    ep_size: int,
    cp_size: int,
    master_port: int,
    *,
    capture_routing: bool = False,
    ref_routing: torch.Tensor | None = None,
    ref_logits: tuple[ray.ObjectRef, ...] | None = None,
) -> tuple[dict[str, Any], torch.Tensor | None, tuple[ray.ObjectRef, ...]]:
    """启动 Ray workers 并返回诊断信息、路由记录和各 rank 的 logits ObjectRef。"""
    master_addr = get_bundle_node_ip(pg, bundle_indices[0])
    futures = [
        _run_case_worker.options(
            scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=pg,
                placement_group_bundle_index=bundle_indices[rank],
            )
        ).remote(
            checkpoint,
            input_ids,
            labels,
            packed_seq_lengths,
            rank,
            world_size,
            fsdp_size,
            ep_size,
            cp_size,
            master_addr,
            master_port,
            capture_routing,
            ref_routing[rank // cp_size] if ref_routing is not None else None,
            ref_logits[rank // cp_size] if ref_logits is not None else None,
        )
        for rank in range(world_size)
    ]
    # reference logits 按 DP pack 直接交给对应 worker，driver 只取诊断信息。
    result_refs, logits_refs = zip(*futures, strict=True)
    results = ray.get(list(result_refs))
    result = results[0]
    result['logits_mismatches'] = [
        f'rank {rank} {error}'
        for rank, rank_result in enumerate(results)
        for error in rank_result['logits_mismatches']
    ]
    recorded_routing = None
    if capture_routing:
        recorded_routing = torch.stack([r['recorded_routing'] for r in results])
    return result, recorded_routing, logits_refs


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
    """校验 logits、loss 和各项 grad norm 是否在容差内。"""
    mismatches = list(actual['logits_mismatches'])

    loss_rel = abs(actual['loss'] - ref['loss']) / max(abs(ref['loss']), 1e-12)
    if not (math.isfinite(loss_rel) and loss_rel < rtol_loss):
        mismatches.append(f'loss rel_diff={loss_rel:.6f}, rtol={rtol_loss}')

    gnorm_rel = abs(actual['total_grad_norm'] - ref['total_grad_norm']) / max(
        ref['total_grad_norm'], 1e-12
    )
    if not (math.isfinite(gnorm_rel) and gnorm_rel < rtol_grad_norm):
        mismatches.append(f'total_grad_norm rel_diff={gnorm_rel:.6f}, rtol={rtol_grad_norm}')

    ref_norms: dict[str, float] = ref['per_param_grad_norm']
    actual_norms: dict[str, float] = actual['per_param_grad_norm']
    ref_only = sorted(set(ref_norms) - set(actual_norms))
    actual_only = sorted(set(actual_norms) - set(ref_norms))
    if ref_only or actual_only:
        mismatches.append(
            f'per_param_grad_norm key mismatch: ref_only={ref_only}, actual_only={actual_only}'
        )

    worst_param = ''
    worst_rel = 0.0
    worst_ratio = 1.0
    shared_params = ref_norms.keys() & actual_norms.keys()
    param_mismatches: list[str] = []
    for name in sorted(shared_params):
        ref_n = ref_norms[name]
        actual_n = actual_norms[name]
        if not (math.isfinite(ref_n) and math.isfinite(actual_n)):
            param_mismatches.append(
                f'non-finite grad norm on {name}: ref={ref_n}, actual={actual_n}'
            )
            continue
        if ref_n > 1e-10:
            ratio = actual_n / ref_n
            rel_diff = abs(ratio - 1.0)
            if rel_diff > worst_rel:
                worst_rel = rel_diff
                worst_param = name
                worst_ratio = ratio
            rel_ok = rel_diff < per_param_rel
            abs_ok = abs(actual_n - ref_n) < atol_per_param
            if not (rel_ok or abs_ok):
                param_mismatches.append(
                    f'grad norm mismatch on {name}: ref={ref_n:.6f}, actual={actual_n:.6f}, '
                    f'ratio={ratio:.4f}, abs_diff={abs(actual_n - ref_n):.2e}'
                )
        elif actual_n >= atol_per_param:
            param_mismatches.append(
                f'unexpected non-zero grad norm on {name}: ref={ref_n:.6f}, actual={actual_n:.6f}'
            )

    metrics = (
        f'{setup} (ep_size={ep_size} cp_size={cp_size}) '
        f'logits rank mismatches={len(actual["logits_mismatches"])}, '
        f'loss={actual["loss"]:.6f} vs {ref["loss"]:.6f} (rel={loss_rel:.6f}), '
        f'total_grad_norm={actual["total_grad_norm"]:.6f} vs {ref["total_grad_norm"]:.6f} '
        f'(rel={gnorm_rel:.6f}), '
        f'grad norm checks passed={len(shared_params) - len(param_mismatches)}/{len(shared_params)}, '
        f'worst_param={worst_param} (ratio={worst_ratio:.4f})'
    )
    mismatches.extend(param_mismatches)
    print(metrics, flush=True)
    assert not mismatches, '\n'.join((metrics, *mismatches))


@pytest.mark.parametrize(
    'case',
    [
        pytest.param(
            {
                'setup': 'FSDP+EP',
                'dp_size': 16,
                'dp_replicate': 1,
                'ep_size': 2,
                'cp_size': 1,
                'seq_len': 4096,
            },
            id='fsdp-ep2',
        ),
        pytest.param(
            {
                'setup': 'HSDP',
                'dp_size': 16,
                'dp_replicate': 2,
                'ep_size': 1,
                'cp_size': 1,
                'seq_len': 4096,
            },
            id='hsdp',
        ),
        pytest.param(
            {
                'setup': 'FSDP+EP',
                'dp_size': 16,
                'dp_replicate': 1,
                'ep_size': 4,
                'cp_size': 1,
                'seq_len': 4096,
            },
            id='fsdp-ep4',
        ),
        pytest.param(
            {
                'setup': 'HSDP+EP',
                'dp_size': 16,
                'dp_replicate': 2,
                'ep_size': 2,
                'cp_size': 1,
                'seq_len': 4096,
            },
            id='hsdp-ep2',
        ),
        pytest.param(
            {
                'setup': 'HSDP+EP',
                'dp_size': 16,
                'dp_replicate': 2,
                'ep_size': 4,
                'cp_size': 1,
                'seq_len': 4096,
            },
            id='hsdp-ep4',
        ),
        pytest.param(
            {
                'setup': 'HSDP+EP+CP',
                'dp_size': 8,
                'dp_replicate': 2,
                'ep_size': 2,
                'cp_size': 2,
                'seq_len': 4096,
            },
            id='hsdp-ep2-cp2',
        ),
    ],
)
def test_qwen3_moe_para(case: dict[str, Any], pytestconfig: pytest.Config) -> None:
    """用同一份 THD batch 对照 FSDP baseline，校验 logits、loss 和 grad norm。"""
    checkpoint = pytestconfig.getoption('--checkpoint')
    if checkpoint is None:
        pytest.skip('Pass --checkpoint to run the 30B Qwen3 MoE parallel parity test')

    setup = case['setup']
    dp_size = case['dp_size']
    dp_replicate = case['dp_replicate']
    ep_size = case['ep_size']
    seq_len = case['seq_len']
    cp_size = case['cp_size']
    master_port = pytestconfig.getoption('--master-port')

    assert dp_size > 0, 'dp_size must be positive'
    assert cp_size > 0 and seq_len % cp_size == 0, 'cp_size must divide seq_len'
    world_size = dp_size * cp_size
    assert dp_replicate > 0 and world_size % dp_replicate == 0, (
        'dp_replicate must divide world_size'
    )
    fsdp_size = world_size // dp_replicate
    assert ep_size > 0 and fsdp_size % ep_size == 0, 'ep_size must divide fsdp_size'
    assert fsdp_size % cp_size == 0, 'cp_size must divide fsdp_size'

    ray.init(
        address='auto',
        runtime_env={'env_vars': {'RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES': '1'}},
    )
    pg = None
    try:
        total_gpus = wait_for_gpus(world_size)
        assert total_gpus >= world_size, (
            f'Need at least {world_size} GPUs in Ray cluster, got {total_gpus}'
        )
        pg, bundle_indices = create_placement_group(world_size)
        input_ids, labels, packed_seq_lengths = fake_data(checkpoint, seq_len, num_packs=dp_size)
        launch_kwargs = {
            'pg': pg,
            'bundle_indices': bundle_indices,
            'checkpoint': checkpoint,
            'input_ids': input_ids,
            'labels': labels,
            'packed_seq_lengths': packed_seq_lengths,
        }

        print(
            f'Running FSDP baseline (BF16 FlashAttention 2 THD, DP={dp_size}, CP=1, '
            f'packed sequence lengths={packed_seq_lengths})',
            flush=True,
        )
        ref, ref_routing, ref_logits = launch_case(
            **launch_kwargs,
            world_size=dp_size,
            fsdp_size=dp_size,
            ep_size=1,
            cp_size=1,
            master_port=master_port,
            capture_routing=True,
        )
        assert ref_routing is not None
        print(
            f'FSDP baseline loss={ref["loss"]:.6f}, '
            f'total_grad_norm={ref["total_grad_norm"]:.6f}, '
            f'routing={tuple(ref_routing.shape)}',
            flush=True,
        )

        print(f'Checking {setup} (FSDP={fsdp_size}, EP={ep_size}, CP={cp_size})', flush=True)
        actual, _, _ = launch_case(
            **launch_kwargs,
            world_size=world_size,
            fsdp_size=fsdp_size,
            ep_size=ep_size,
            cp_size=cp_size,
            master_port=master_port + 1,
            ref_routing=ref_routing,
            ref_logits=ref_logits,
        )
        compare_results(setup, ep_size, cp_size, ref, actual)
    finally:
        if pg is not None:
            remove_placement_group(pg)
        ray.shutdown()
