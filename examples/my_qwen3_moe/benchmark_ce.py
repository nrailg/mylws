"""在同一 CP group 内比较 NCCL、CE 多 stream 和 TileLang 单 kernel 的 attention。"""

import argparse
import os
import time
from collections.abc import Callable
from contextlib import ExitStack
from functools import partial
from itertools import accumulate
from pathlib import Path

import torch
import torch.distributed as dist
from benchmark_cp import REPEATS, active_us, heads_to_tokens, tokens_to_heads
from flash_attn_interface import flash_attn_varlen_func
from torch.distributed._functional_collectives import wait_tensor
from torch.profiler import ProfilerActivity, profile

WARMUP = 10
TRACE_ITERS = 5
Step = Callable[[], torch.Tensor | tuple[torch.Tensor, ...]]


def measure(cases: dict[str, Step], iters: int, tokens: int) -> None:
    """轮换各路径的执行顺序，每轮按最慢 rank 统计稳态 wall time。"""
    names = list(cases)
    for run in cases.values():
        for _ in range(WARMUP):
            run()
    torch.cuda.synchronize()
    for name in names:
        torch.cuda.reset_peak_memory_stats()
        allocated = torch.cuda.memory_allocated()
        cases[name]()
        torch.cuda.synchronize()
        peak = torch.tensor(torch.cuda.max_memory_allocated() - allocated, device='cuda')
        dist.reduce(peak, dst=0, op=dist.ReduceOp.MAX)
        if dist.get_rank() == 0:
            print(f'{name} transient peak {peak.item() / 2**20:.2f} MiB')

    samples = {name: [] for name in names}
    for i in range(REPEATS):
        start = i % len(names)
        for name in names[start:] + names[:start]:
            run = cases[name]
            dist.barrier()
            begin = time.perf_counter()
            for _ in range(iters):
                run()
            torch.cuda.synchronize()
            samples[name].append((time.perf_counter() - begin) * 1000 / iters)
    times = torch.tensor(list(samples.values()), device='cuda', dtype=torch.float64)
    dist.reduce(times, dst=0, op=dist.ReduceOp.MAX)
    if dist.get_rank() == 0:
        medians = times.median(dim=1).values.tolist()
        for name, ms, values in zip(names, medians, times.tolist()):
            print(
                f'{name} {ms:.4f} ms vs NCCL {medians[0] / ms:.3f}x '
                f'{tokens * 1000 / ms:.0f} tokens/s samples={values}'
            )


def timeline(name: str, run: Step, directory: Path, groups: int) -> None:
    """单独记录 CUDA timeline，求同卡上 peer copy 与 attention 的交集。"""
    rank = dist.get_rank()
    directory.mkdir(parents=True, exist_ok=True)
    align = torch.zeros(1, device='cuda')
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        for _ in range(TRACE_ITERS):
            # 预先提交工作以观察 GPU 上的重叠机会，不用这段 trace 算吞吐。
            torch.cuda._sleep(30_000_000)
            dist.all_reduce(align, async_op=True).wait()
            run()
            torch.cuda.synchronize()
    trace.export_chrome_trace(str(directory / f'{name}-{rank}.json.gz'))
    peer, attention = [], []
    for event in trace.events():
        if event.device_type != torch.autograd.DeviceType.CUDA:
            continue
        label = event.name.lower()
        interval = (event.time_range.start, event.time_range.end)
        if 'ptop' in label:
            peer.append(interval)
        if (
            'flash' in label
            or 'fmha' in label
            or 'attention_kernel' in label
            or 'kernel_kernel' in label
        ):
            attention.append(interval)
    assert attention and (name in ('nccl', 'nccl_tl') or peer), f'Check profiler labels for {name}'
    if name in ('tl', 'tl_wait'):
        copies = 3 * groups * (dist.get_world_size() - 1)
        assert len(attention) == TRACE_ITERS and len(peer) == copies * TRACE_ITERS
    common = active_us(peer) + active_us(attention) - active_us(peer + attention)
    print(
        f'{name} rank={rank} P2P={len(peer) / TRACE_ITERS:g} copies '
        f'{active_us(peer) / TRACE_ITERS:.1f} us, attention={len(attention) / TRACE_ITERS:g} '
        f'kernels {active_us(attention) / TRACE_ITERS:.1f} us, '
        f'intersection={common / TRACE_ITERS:.1f} us'
    )


def benchmark(args: argparse.Namespace, stack: ExitStack) -> None:
    """在同一组输入上分别对照完整 pack，再测各路径。"""
    group = dist.group.WORLD
    rank = dist.get_rank()
    world = group.size()
    assert world > 1 and 4 % world == 0, 'CP size must divide 4 KV heads'
    group_counts = range(1, 4 // world + 1)
    tokens = sum(args.seq_lengths)
    assert tokens % world == 0
    local_tokens = tokens // world
    cu = torch.tensor([0, *accumulate(args.seq_lengths)], dtype=torch.int32, device='cuda')
    longest = max(args.seq_lengths)
    window = (-1, -1) if args.window_size is None else (args.window_size - 1, 0)
    if rank == 0:
        print(
            f'CP{world} pack={args.seq_lengths} window={window} BF16 32Q/4KV D=128 iters={args.iters} fwd_bwd={args.backward}'
        )
    generator = torch.Generator(device='cuda').manual_seed(42)
    full = [
        torch.randn(tokens, h, 128, dtype=torch.bfloat16, device='cuda', generator=generator)
        for h in (32, 4, 4)
    ]
    shard = slice(rank * local_tokens, (rank + 1) * local_tokens)
    q, k, v = (x[shard].detach().requires_grad_(args.backward) for x in full)

    def attend(q, k, v):
        return flash_attn_varlen_func(
            q,
            k,
            v,
            cu,
            cu,
            longest,
            longest,
            causal=True,
            window_size=window,
            deterministic=args.backward,
        )

    nccl_attention = attend
    if args.impl == 'tl':
        from myfa.myfa_varlen_sw_sinks import myfa_varlen_sw_sinks_forward

        def nccl_attention(q, k, v):
            out, _ = myfa_varlen_sw_sinks_forward(
                q, k, v, cu, cu, longest, window_size=args.window_size
            )
            return out

    def nccl():
        received = [tokens_to_heads(x, group) for x in (q, k, v)]
        q_all, k_all, v_all = (wait_tensor(x) for x in received)
        return wait_tensor(heads_to_tokens(nccl_attention(q_all, k_all, v_all), group))

    # nccl 作为性能基线，通过 all_to_all_single 交换 Q/K/V 和 attention 输出。
    cases = {'nccl_tl' if args.impl == 'tl' else 'nccl': nccl}
    if args.impl == 'sglang':
        from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a_multi import (
            IpcA2AMultiState,
        )

        state = IpcA2AMultiState()
        state.init(group)
        for groups in group_counts:
            cases[f'sg{groups}'] = partial(
                state.pipelined_attention, q, k, v, attend, groups=groups
            )
    else:
        from my_qwen3_moe_cp_ceo.ce_exchange import CEExchange
        from my_qwen3_moe_cp_ceo.cp_ceo import attn_cp_ceo_ulysses

        if args.impl == 'tl':
            group_counts = [max(group_counts)]
        # ce1 用一个 head group，测量单组 CE 的表现。
        # ce2_wait 等全部输入传输完成，再依次执行两个 head group 的 attention。
        # ce2 中每个 head group 的输入就绪后，即可在各自的 CUDA stream 上执行 attention。
        for groups in group_counts:
            exchange = stack.enter_context(
                CEExchange(
                    group,
                    local_tokens=local_tokens,
                    q_heads=32,
                    kv_heads=4,
                    head_dim=128,
                    num_groups=groups,
                )
            )
            if args.impl == 'tl':
                continue
            run = partial(
                attn_cp_ceo_ulysses,
                exchange,
                q,
                k,
                v,
                cu,
                longest,
                window_size=args.window_size,
                deterministic=args.backward,
            )
            if groups == 2 and args.impl == 'ce':
                cases['ce2_wait'] = partial(run, overlap=False)
            cases[f'ce{groups}'] = run
        if rank == 0:
            print(f'CE workspace per exchange {exchange.workspace_bytes / 2**20:.2f} MiB')

        if args.impl == 'tl':
            from my_qwen3_moe_cp_ceo.cp_ceo_tl import attn_cp_ceo_ulysses_tl

            # 复用最大合法组数的 workspace，CP2 用两组，CP4 用一组。
            tl = partial(
                attn_cp_ceo_ulysses_tl, exchange, q, k, v, cu, longest, window_size=args.window_size
            )
            cases['tl_wait'] = partial(tl, overlap=False)
            cases['tl'] = tl

    # 使用完整 pack 的上游梯度，分别核对每个 rank 的 token shard。
    if args.backward:
        for x in full:
            x.requires_grad_()
        grad = torch.randn(full[0].shape, dtype=q.dtype, device=q.device, generator=generator)

        def with_backward(run):
            def step():
                out = run()
                return (out, *torch.autograd.grad(out, (q, k, v), grad[shard]))

            return step

        cases = {name: with_backward(run) for name, run in cases.items()}

    def check() -> None:
        ref = attend(*full)
        expected = (ref, *torch.autograd.grad(ref, full, grad)) if args.backward else (ref,)
        for name, run in cases.items():
            actual = run()
            assert actual is not None, name
            if name in ('tl', 'tl_wait', 'nccl_tl'):
                torch.testing.assert_close(actual, ref[shard], rtol=0.02, atol=0.005)
                if name == 'tl_wait':
                    serial = actual
                elif name == 'tl':
                    torch.testing.assert_close(actual, serial, rtol=0, atol=0)
            else:
                results = actual if args.backward else (actual,)
                for x, y in zip(results, expected, strict=True):
                    torch.testing.assert_close(x, y[shard], rtol=0, atol=0)

    check()
    if args.impl == 'sglang':
        state.check_timeout()
        pool = state.pools[q.dtype]
        assert len(state.pipe_group_streams) == max(group_counts)
        if rank == 0:
            print(f'IPC pool {pool.nbytes(q.element_size()) / 2**20:.2f} MiB')
        calls, sent = pool.calls, pool.groups_sent
    if rank == 0:
        print('Parity OK')
    measure(cases, args.iters, tokens)
    if args.trace_dir:
        for name, run in cases.items():
            timeline(name, run, args.trace_dir, max(group_counts))
    if args.impl == 'sglang':
        state.check_timeout()
        runs = WARMUP + 1 + REPEATS * args.iters + (TRACE_ITERS if args.trace_dir else 0)
        assert pool.calls - calls == len(group_counts) * runs
        assert pool.groups_sent - sent == sum(group_counts) * runs
        del pool
        torch.cuda.synchronize()
        dist.barrier()
        state.reset()
        dist.barrier()
        torch.cuda.ipc_collect()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--impl', choices=('sglang', 'ce', 'tl'), default='ce')
    parser.add_argument(
        '--backward', action='store_true', help='Measure forward and backward together'
    )
    parser.add_argument('--seq-lengths', type=int, nargs='+', default=[1023, 3073])
    parser.add_argument('--window-size', type=int)
    parser.add_argument('--iters', type=int, default=50)
    parser.add_argument('--trace-dir', type=Path)
    args = parser.parse_args()
    assert not args.backward or args.impl == 'ce'
    assert args.iters > 0 and all(s > 0 for s in args.seq_lengths)
    assert args.window_size is None or args.window_size > 0
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', device_id=device)
    try:
        with ExitStack() as stack, torch.set_grad_enabled(args.backward):
            benchmark(args, stack)
    finally:
        dist.destroy_process_group()
