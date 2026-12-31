"""一个独立的 FSDP2 replica。TorchFT 协调 replica 之间的梯度和恢复。"""

import argparse
import os
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torchft
from data import encode, load_rows
from elastic import replica_manager, start_step
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(path: Path, mesh=None):
    """各组独立加载同一份 checkpoint，只在本组内分片。"""
    model = AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation='sdpa',
    )
    model.config.use_cache = False
    assert model.config.attention_dropout == 0
    precision = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for layer in model.model.layers:
        fully_shard(layer, mp_policy=precision, mesh=mesh)
    fully_shard(model, mp_policy=precision, mesh=mesh)
    return model.train()


def set_replica_hook(model, manager: torchft.Manager | None) -> None:
    """仅 TorchFT 路径安装 hook，重算参考梯度时关闭跨组同步。"""
    replicas = manager.num_participants() if manager else 1

    def reduce_shard(grad):
        # PyTorch 2.13 的 hook 和后续梯度累加跑在 AllReduce stream。
        # RS stream 分配的 buffer 在累加读完之前不能被下一层复用。
        grad.record_stream(torch.cuda.current_stream())
        if replicas > 1:
            manager.allreduce(grad, reduce_op=dist.ReduceOp.SUM).wait()

    for module in model.modules():
        if isinstance(module, FSDPModule):
            module.set_all_reduce_hook(reduce_shard)


def backward_batch(
    model, batch, n: int, manager: torchft.Manager | None, trace: str = ''
) -> torch.Tensor:
    """按全局有效 token 数归一化。原生 FSDP2/HSDP 已在整个 world 内平均。"""
    replicas = manager.num_participants() if manager else 1
    replica_rank = manager.participating_rank() if manager else 0
    world_size = dist.get_world_size()
    dp_size = replicas * world_size
    dp_rank = replica_rank * world_size + dist.get_rank()

    stats = torch.zeros(2, device='cuda', dtype=torch.float64)
    for base in range(0, len(batch), dp_size):
        index = base + dp_rank
        if index < len(batch):
            x, y = batch[index]
        else:
            # 不满一轮也要对齐 FSDP2 和跨组 collective 的调用次数。
            x, y = torch.tensor([0]), torch.tensor([-100])
        logits = model(input_ids=x[None].cuda()).logits[0]
        loss = F.cross_entropy(logits.float(), y.cuda(), reduction='sum')
        # 抵消组内平均。TorchFT 的外层 AllReduce 用 SUM。
        (loss * (world_size / n)).backward()
        if trace and base == 0:
            torch.cuda.synchronize()
            print(f'MICRO {trace} completed=1', flush=True)
        stats[0] += loss.detach()
        stats[1] += (y != -100).sum().item()
        del logits, loss

    dist.all_reduce(stats)
    if replicas > 1:
        manager.allreduce(stats, reduce_op=dist.ReduceOp.SUM).wait()
    return stats


def check_gradients(model, batch, loss: float, n: int) -> str:
    """相同权重上关闭跨组通信，单个 replica 重算整个 batch，对比全部梯度 shard。"""
    grads = [p.grad for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    set_replica_hook(model, None)
    ref_sum, ref_count = backward_batch(model, batch, n, None).tolist()
    ref_loss = ref_sum / n
    assert ref_count == n
    diff_sq, ref_sq, max_diff = torch.zeros(3, device='cuda', dtype=torch.float64)
    for p, grad in zip(model.parameters(), grads, strict=True):
        ref = p.grad.to_local()
        diff = grad.to_local() - ref
        ref_sq += ref.square().sum()
        diff_sq += diff.square().sum()
        max_diff = torch.maximum(max_diff, diff.abs().max())
        p.grad = grad
    dist.all_reduce(diff_sq)
    dist.all_reduce(ref_sq)
    dist.all_reduce(max_diff, op=dist.ReduceOp.MAX)
    rel_l2 = (diff_sq / ref_sq).sqrt().item()
    err = abs(loss - ref_loss)
    metrics = (
        f'ref_loss={ref_loss:.9f} loss_abs={err:.3e} '
        f'grad_rel_l2={rel_l2:.3e} grad_max_abs={max_diff.item():.3e}'
    )
    assert err < 1e-5 and rel_l2 < 1e-5, metrics
    return metrics


def train(args) -> None:
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.eos_token = '<|im_end|>'
    rows = load_rows(args.data, args.steps * args.gbs)
    mesh = None
    if args.native:
        # 静态对照使用同样的单机分片规模，多机由原生 HSDP 同步梯度。
        local_size = int(os.environ['LOCAL_WORLD_SIZE'])
        nodes, remainder = divmod(dist.get_world_size(), local_size)
        assert remainder == 0
        if nodes > 1:
            mesh = init_device_mesh(
                'cuda', (nodes, local_size), mesh_dim_names=('replicate', 'shard')
            )
    model = load_model(args.model, mesh)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.0)
    prefix = f'replica={args.replica if not args.native else "native"} pid={os.getpid()}'
    context = nullcontext() if args.native else replica_manager(model, optimizer, args.replica)
    with context as manager:
        step = 0
        if args.perf:
            torch.cuda.synchronize()
            clock = perf_counter()
            window_start = clock if args.warmup == 0 else None
            measured = inputs_seen = targets_seen = 0
        while step < args.steps:
            begin = perf_counter()
            if manager is not None:
                step = start_step(manager)
                if step >= args.steps:
                    break
                set_replica_hook(model, manager)
            ready = perf_counter()
            start = step * args.gbs
            batch = [encode(tokenizer, row, args.seq_len) for row in rows[start : start + args.gbs]]
            n = sum((labels != -100).sum().item() for _, labels in batch)
            assert n > 0
            dp = dist.get_world_size() * (manager.num_participants() if manager else 1)
            tag = f'{prefix} step={step + 1} dp={dp} samples=[{start},{start + args.gbs})'
            encoded = perf_counter()
            if dist.get_rank() == 0:
                print(f'BEGIN {tag}', flush=True)
            trace = tag if args.trace and dist.get_rank() == 0 else ''
            optimizer.zero_grad(set_to_none=True)
            stats = backward_batch(model, batch, n, manager, trace)
            if manager is not None and not manager.should_commit():
                if dist.get_rank() == 0:
                    print(f'RETRY {tag} attempt_s={perf_counter() - begin:.6f}', flush=True)
                continue

            # 失败的 collective 可能留下损坏的 buffer，投票通过后才能使用结果。
            loss_sum, count = stats.tolist()
            if trace and manager is not None:
                print(f'VOTED {trace}', flush=True)
            reduced = perf_counter()
            assert count == n, (count, n)
            loss = loss_sum / n
            details = ''
            if args.check or step + 1 in args.check_steps:
                details = check_gradients(model, batch, loss, n)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            grad_norm = norm.full_tensor().item()
            # 原任务的 200 步均处于 warmup，按成功提交的步数计算 LR。
            lr = 2e-5 * (step + 1) / 200
            optimizer.param_groups[0]['lr'] = lr
            optimizer.step()
            step += 1
            if args.perf:
                # GPU 确认完成后再记录提交时间。相邻提交的间隔也包括失败重试。
                torch.cuda.synchronize()
                end = perf_counter()
                inputs = sum(x.numel() for x, _ in batch)
                if step == args.warmup:
                    window_start = end
                if step > args.warmup:
                    measured += 1
                    inputs_seen += inputs
                    targets_seen += n
                details = (
                    f'inputs={inputs} elapsed_s={end - clock:.6f} '
                    f'step_ms={(end - begin) * 1000:.3f} quorum_ms={(ready - begin) * 1000:.3f} '
                    f'data_ms={(encoded - ready) * 1000:.3f} fb_ms={(reduced - encoded) * 1000:.3f} '
                    f'update_ms={(end - reduced) * 1000:.3f}'
                )
            if dist.get_rank() == 0:
                print(
                    f'COMMIT {tag} tokens={n} loss={loss:.9f} grad_norm={grad_norm:.9f} '
                    f'lr={lr:.2e} {details}',
                    flush=True,
                )
        if args.perf:
            # 后加入或重启的 replica 可能只参与了部分 step，不能用它估算全程吞吐。
            if window_start is None or measured != args.steps - args.warmup:
                if dist.get_rank() == 0:
                    print(f'PERF_SKIP {prefix} partial_window_steps={measured}', flush=True)
                return
            # 计时区间结束后取最慢 rank。独立的 TorchFT 组之间再取最大值。
            seconds = torch.tensor(end - window_start, device='cuda', dtype=torch.float64)
            dist.all_reduce(seconds, op=dist.ReduceOp.MAX)
            if dist.get_rank() == 0:
                duration = seconds.item()
                print(
                    f'PERF {prefix} steps={measured} seconds={duration:.6f} '
                    f'ms_per_step={duration * 1000 / measured:.3f} '
                    f'input_tok_s={inputs_seen / duration:.2f} target_tok_s={targets_seen / duration:.2f}',
                    flush=True,
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--replica', type=int)
    group.add_argument('--native', action='store_true', help='原生 FSDP2/HSDP 固定规模对照')
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=32)
    parser.add_argument('--gbs', type=int, default=32)
    parser.add_argument('--seq-len', type=int, default=4096)
    parser.add_argument(
        '--trace', action='store_true', help='记录首轮 backward 完成和投票通过的时间点'
    )
    parser.add_argument('--warmup', type=int, default=10, help='--perf 统计时跳过的步数')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--check', action='store_true', help='每步同权重重算完整梯度')
    group.add_argument(
        '--check-steps',
        type=int,
        nargs='+',
        default=(),
        metavar='STEP',
        help='只在指定步数检查梯度，从 1 开始',
    )
    group.add_argument('--perf', action='store_true', help='每步同步 CUDA 并记录 wall time')
    args = parser.parse_args()
    if args.native and (args.check or args.check_steps):
        parser.error('gradient checks need a TorchFT replica')
    if any(not 1 <= step <= args.steps for step in args.check_steps):
        parser.error('--check-steps must be in [1, steps]')
    if args.perf and not 0 <= args.warmup < args.steps:
        parser.error('--perf requires 0 <= warmup < steps')
    assert 1 <= args.steps <= 200 and args.gbs > 0 and args.seq_len > 0
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    dist.init_process_group('nccl', device_id=device, timeout=timedelta(minutes=5))
    try:
        train(args)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
