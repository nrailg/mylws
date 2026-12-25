"""测量 Qwen3-30B-A3B 形状的 Ulysses forward，默认使用 FlashAttention 3。"""

import argparse
import os
import time
from itertools import accumulate

import torch
import torch.distributed as dist
from torch.distributed._functional_collectives import all_to_all_single, wait_tensor
from torch.profiler import ProfilerActivity, profile

REPEATS = 7


def tokens_to_heads(x: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    local_tokens, heads, head_dim = x.shape
    cp_size = group.size()
    # [T/P, H, D] -> [P, T/P, H/P, D]
    send = x.view(local_tokens, cp_size, heads // cp_size, head_dim).transpose(0, 1).contiguous()
    return all_to_all_single(send, None, None, group).flatten(0, 1)


def heads_to_tokens(x: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    tokens, local_heads, head_dim = x.shape
    cp_size = group.size()
    # [T, H/P, D] -> [P, T/P, H/P, D] -> [T/P, H, D]
    send = x.view(cp_size, tokens // cp_size, local_heads, head_dim).contiguous()
    return all_to_all_single(send, None, None, group).transpose(0, 1).flatten(1, 2)


def kernel_stage(name: str) -> str | None:
    name = name.lower()
    # 排除 NCCL 的重复标记和用于对齐 rank 的 kernel。
    if name.startswith('nccl:') or 'spin_kernel' in name or 'nccldevkernel_allreduce' in name:
        return None
    if 'nccldevkernel_sendrecv' in name:
        return 'nccl'
    if 'flash' in name or 'fmha' in name:
        return 'attention'
    assert 'copy' in name or 'transpose' in name, f'Unclassified CUDA kernel: {name}'
    return 'layout'


def active_us(intervals: list[tuple[float, float]]) -> float:
    covered = 0.0
    previous_end = 0.0
    for start, end in sorted(intervals):
        covered += max(0.0, end - max(start, previous_end))
        previous_end = max(previous_end, end)
    return covered


@torch.no_grad()
def benchmark(args: argparse.Namespace, device: torch.device) -> None:
    group = dist.group.WORLD
    cp_size = group.size()
    q_heads, kv_heads, head_dim = 32, 4, 128
    tokens = sum(args.seq_lengths)
    assert cp_size > 1 and kv_heads % cp_size == 0, 'CP size must be 2 or 4 for 4 KV heads'
    assert tokens % cp_size == 0, 'Total pack length must be divisible by CP size'

    if args.fa == 3:
        from flash_attn_interface import flash_attn_varlen_func
    else:
        from flash_attn import flash_attn_varlen_func

    cu_seqlens = torch.tensor([0, *accumulate(args.seq_lengths)], dtype=torch.int32, device=device)
    max_seqlen = max(args.seq_lengths)
    # FlashAttention 的左右边界均包含在窗口内，当前 token 占一个位置。
    window = (-1, -1) if args.window_size is None else (args.window_size - 1, 0)
    generator = torch.Generator(device=device).manual_seed(dist.get_rank())
    qkv = tuple(
        torch.randn(
            tokens // cp_size,
            heads,
            head_dim,
            device=device,
            dtype=torch.bfloat16,
            generator=generator,
        )
        for heads in (q_heads, kv_heads, kv_heads)
    )

    def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return flash_attn_varlen_func(
            q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, causal=True, window_size=window
        )

    def forward() -> torch.Tensor:
        exchanged = [tokens_to_heads(x, group) for x in qkv]
        q, k, v = (wait_tensor(x) for x in exchanged)
        output = attention(q, k, v)
        return wait_tensor(heads_to_tokens(output, group))

    def check_output() -> None:
        # 计时前用同一 backend 的完整 pack 校验每个 rank 的输出。
        full_qkv = []
        for x in qkv:
            full = x.new_empty((tokens, *x.shape[1:]))
            dist.all_gather_single(full, x)
            full_qkv.append(full)
        expected = attention(*full_qkv).chunk(cp_size)[dist.get_rank()]
        torch.testing.assert_close(forward(), expected, rtol=0, atol=0)

    check_output()

    for _ in range(args.warmup):
        forward()
    torch.cuda.synchronize(device)

    # 每轮连续执行多次 forward，仅在末尾同步。整个 CP group 每次处理一个 pack。
    samples = []
    for _ in range(REPEATS):
        dist.barrier()
        start = time.perf_counter()
        for _ in range(args.iters):
            forward()
        torch.cuda.synchronize(device)
        samples.append((time.perf_counter() - start) / args.iters)
    # 先对每轮取最慢 rank，再对各轮取中位数。
    seconds = torch.tensor(samples, device=device, dtype=torch.float64)
    dist.reduce(seconds, dst=0, op=dist.ReduceOp.MAX)

    ready = torch.zeros(1, device=device)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        for _ in range(args.iters):
            # GPU 忙时预先提交 forward，用 all-reduce 对齐各 rank 的起点。
            torch.cuda._sleep(30_000_000)
            dist.all_reduce(ready, async_op=True).wait()
            forward()
            torch.cuda.synchronize(device)

    intervals = {'nccl': [], 'attention': [], 'layout': []}
    for event in trace.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            stage = kernel_stage(event.name)
            if stage is not None:
                intervals[stage].append((event.time_range.start, event.time_range.end))
    nccl, attention, layout = (intervals[stage] for stage in ('nccl', 'attention', 'layout'))
    assert len(nccl) == 4 * args.iters, 'Expected four NCCL all-to-all kernels per forward'
    assert len(attention) >= args.iters, 'Expected at least one FlashAttention kernel per forward'
    times = torch.tensor(
        [
            active_us(nccl),
            active_us(attention),
            active_us(layout),
            active_us(nccl + attention + layout),
        ],
        dtype=torch.float64,
        device=device,
    )
    dist.reduce(times, dst=0)
    if dist.get_rank() == 0:
        latency = seconds.median().item()
        nccl_ms, attn_ms, layout_ms, total_ms = (times / (1000 * cp_size * args.iters)).tolist()
        mode = 'full causal' if args.window_size is None else f'causal window={args.window_size}'
        print(
            f'CP={cp_size} BF16 pack={args.seq_lengths} Q/KV heads={q_heads}/{kv_heads} D={head_dim}, {mode}'
        )
        print(f'CP output matches unsharded FA{args.fa} on every rank')
        print(
            f'Forward wall time {latency * 1000:.3f} ms '
            f'(median of {REPEATS} rounds of {args.iters}, slowest rank)'
        )
        print(f'CP group throughput {tokens / latency:,.0f} tokens/s')
        print(f'Attention forward, mean of {args.iters} profiled iterations and {cp_size} ranks')
        print(f'NCCL all-to-all  {nccl_ms:8.3f} ms')
        print(f'FlashAttention {args.fa} {attn_ms:8.3f} ms')
        print(f'Layout copies    {layout_ms:8.3f} ms')
        print(f'GPU active time  {total_ms:8.3f} ms (overlapping kernels counted once)')
        print(f'NCCL / GPU active time   {nccl_ms / total_ms:6.1%}')
        print(f'NCCL / (NCCL + attention) {nccl_ms / (nccl_ms + attn_ms):6.1%}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        '--fa', type=int, choices=(2, 3), default=3, help='FlashAttention version (default: 3)'
    )
    parser.add_argument(
        '--window-size', type=int, help='causal window in tokens, including the current token'
    )
    parser.add_argument(
        '--seq-lengths',
        type=int,
        nargs='+',
        default=[4096],
        help='document lengths in the full pack',
    )
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--iters', type=int, default=50)
    args = parser.parse_args()
    assert all(length > 0 for length in args.seq_lengths), 'Document lengths must be positive'
    assert args.window_size is None or args.window_size > 0, 'Window size must be positive'
    assert args.warmup > 0 and args.iters > 0, 'Need at least one warmup and one timed iteration'

    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', device_id=device)
    try:
        benchmark(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
