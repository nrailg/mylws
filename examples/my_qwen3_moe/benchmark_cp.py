"""Time a Qwen3-30B-A3B-shaped Ulysses forward with PyTorch and FlashAttention.

Run on one node:
    torchrun --standalone --nproc-per-node=2 examples/my_qwen3_moe/benchmark_cp.py
    torchrun --standalone --nproc-per-node=2 examples/my_qwen3_moe/benchmark_cp.py --fa 3 --seq-lengths 1023 3073
    torchrun --standalone --nproc-per-node=8 examples/my_qwen3_moe/benchmark_cp.py --fa 3 --seq-lengths 32768 --window-size 512

Input Q/K/V represent the tensors after projection and RoPE. Report NCCL,
FlashAttention and layout copy times from the CUDA profiler. GPU active time
counts overlapping kernels once and excludes the work used to align ranks.
"""

# 2026-12-11 单机 8×H20，CP8，单条 32768-token 序列，BF16 attention forward。
# 每个 KV head 发给两个 CP ranks。预热 10 次，计时 50 次，按 8 个 rank 平均。
# Window 512 包含当前 token。通信占比为 NCCL / GPU 活动时间，重叠区间只算一次。
#
# Backend | Attention   | NCCL (ms) | FA (ms) | GPU 活动 (ms) | 通信占比
# FA2     | Full causal |     0.480 |  13.810 |       14.449 |     3.3%
# FA2     | Window 512  |     0.348 |   0.537 |        1.045 |    33.3%
# FA3     | Full causal |     0.369 |   7.795 |        8.326 |     4.4%
# FA3     | Window 512  |     0.346 |   0.363 |        0.870 |    39.8%
#
# 同日单机 2×H20，CP2，pack 共 4096 tokens，BF16 full causal attention forward。
# 同样预热 10 次，计时 50 次，按 2 个 rank 平均。
#
# Backend | Pack          | NCCL (ms) | FA (ms) | GPU 活动 (ms) | 通信占比
# FA2     | 4096          |     0.141 |   1.010 |        1.226 |    11.5%
# FA2     | 1023 + 3073   |     0.138 |   0.727 |        0.940 |    14.7%
# FA3     | 4096          |     0.130 |   0.529 |        0.735 |    17.7%
# FA3     | 1023 + 3073   |     0.130 |   0.351 |        0.557 |    23.3%

import argparse
import os
from itertools import accumulate

import torch
import torch.distributed as dist
from torch.distributed._functional_collectives import all_to_all_single, wait_tensor
from torch.profiler import ProfilerActivity, profile


def tokens_to_heads(x: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    local_tokens, heads, head_dim = x.shape
    cp_size = group.size()
    if heads < cp_size:
        # Pack one copy of each KV head for every rank that owns Q heads in its GQA group.
        per_head = cp_size // heads
        replicated = x.transpose(0, 1).unsqueeze(1).expand(heads, per_head, local_tokens, head_dim)
        send = replicated.contiguous().view(cp_size, local_tokens, 1, head_dim)
    else:
        # [T/P, H, D] -> [P, T/P, H/P, D]
        send = (
            x.view(local_tokens, cp_size, heads // cp_size, head_dim).transpose(0, 1).contiguous()
        )
    return all_to_all_single(send, None, None, group).flatten(0, 1)


def heads_to_tokens(x: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    tokens, local_heads, head_dim = x.shape
    cp_size = group.size()
    # [T, H/P, D] -> [P, T/P, H/P, D] -> [T/P, H, D]
    send = x.view(cp_size, tokens // cp_size, local_heads, head_dim).contiguous()
    return all_to_all_single(send, None, None, group).transpose(0, 1).flatten(1, 2)


def kernel_stage(name: str) -> str | None:
    name = name.lower()
    # Skip NCCL's duplicate profiler annotations and the kernels that align rank starts.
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
    if args.fa == 3:
        from flash_attn_interface import flash_attn_varlen_func
    else:
        from flash_attn import flash_attn_varlen_func

    group = dist.group.WORLD
    cp_size = group.size()
    q_heads, kv_heads, head_dim = 32, 4, 128
    tokens = sum(args.seq_lengths)
    assert cp_size in (2, 4, 8), 'CP size must be 2, 4, or 8'
    assert tokens % cp_size == 0, 'Total pack length must be divisible by CP size'
    cu_seqlens = torch.tensor([0, *accumulate(args.seq_lengths)], dtype=torch.int32, device=device)
    max_seqlen = max(args.seq_lengths)
    # FlashAttention's window bounds are inclusive, so count the current token in the window.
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

    def forward() -> torch.Tensor:
        exchanged = [tokens_to_heads(x, group) for x in qkv]
        q, k, v = (wait_tensor(x) for x in exchanged)
        output = flash_attn_varlen_func(
            q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, causal=True, window_size=window
        )
        return wait_tensor(heads_to_tokens(output, group))

    for _ in range(args.warmup):
        output = forward()
    torch.cuda.synchronize(device)
    assert output.shape == qkv[0].shape
    dist.barrier()

    ready = torch.zeros(1, device=device)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        for _ in range(args.iters):
            # Queue the forward while the GPU is busy, then align rank starts on device.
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
        nccl_ms, attn_ms, layout_ms, total_ms = (times / (1000 * cp_size * args.iters)).tolist()
        mode = 'full causal' if args.window_size is None else f'causal window={args.window_size}'
        print(
            f'CP={cp_size} BF16 pack={args.seq_lengths} Q/KV heads={q_heads}/{kv_heads} D={head_dim}, {mode}'
        )
        if cp_size > kv_heads:
            print(f'Each KV head is sent to {cp_size // kv_heads} CP ranks')
        print(f'Attention forward, mean of {args.iters} profiled iterations and {cp_size} ranks')
        print(f'NCCL all-to-all  {nccl_ms:8.3f} ms')
        print(f'FlashAttention {args.fa} {attn_ms:8.3f} ms')
        print(f'Layout copies    {layout_ms:8.3f} ms')
        print(f'GPU active time  {total_ms:8.3f} ms (overlapping kernels counted once)')
        print(f'NCCL / GPU active time   {nccl_ms / total_ms:6.1%}')
        print(f'NCCL / (NCCL + attention) {nccl_ms / (nccl_ms + attn_ms):6.1%}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--fa', type=int, choices=(2, 3), default=2, help='FlashAttention version')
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
