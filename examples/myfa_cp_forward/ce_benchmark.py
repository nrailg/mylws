"""Benchmark CUDA copy-engine transfer with causal zigzag attention on two H20s."""

import argparse
import json
import os
import random
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist

from allgather import allgather_forward
from myfa import MyfaZigzagCPForward
from myfa.myfa_varlen_sw_sinks import myfa_varlen_sw_sinks_forward
from myfa.zigzag_tile import tile_forward
from nccl_serial import NcclKV


@torch.no_grad()
def benchmark(trace_dir, split_at):
    group = dist.group.WORLD
    rank = dist.get_rank(group)
    device = torch.device('cuda', torch.cuda.current_device())
    cu = torch.tensor([0, 8192], dtype=torch.int32, device=device)
    sinks = torch.linspace(-2, 2, 32, device=device, dtype=torch.bfloat16)
    stream = torch.cuda.current_stream()
    inputs, expected = [], []
    for sample in range(2):
        rng = torch.Generator(device=device).manual_seed(122 + sample)
        qkv = [
            torch.randn(8192, 32, 128, device=device, dtype=torch.bfloat16, generator=rng)
            for _ in range(3)
        ]
        gold, _ = myfa_varlen_sw_sinks_forward(*qkv, cu, cu, 8192, sinks=sinks)

        def zigzag(x):
            blocks = x.chunk(4)
            return torch.cat((blocks[rank], blocks[3 - rank]))

        inputs.append(tuple(map(zigzag, qkv)))
        expected.append(zigzag(gold))
    del qkv, gold
    xchg = MyfaZigzagCPForward(inputs[0][1], group, split_at=split_at)
    layout = {'split_at': split_at} if split_at else {}
    baseline = NcclKV(inputs[0][1], group)

    def run(mode, sample):
        q, k, v = inputs[sample]
        if mode == 'allgather_full':
            return allgather_forward(
                q, k, v, sinks, cu, group, groups=1, overlap=False, comm_stream=stream
            )
        if mode == 'nccl_serial':
            return baseline.forward(q, k, v, sinks)
        return xchg.forward(q, k, v, sinks, overlap=(mode == 'ce_overlap'))

    # Compile both layouts before launching asynchronous inter-rank operations.
    q, k, v = inputs[0]
    scratch = torch.empty_like(q)
    for flag in (None, xchg.ready):
        tile_forward(
            q,
            k,
            v,
            k,
            v,
            sinks,
            scratch,
            rank,
            ready=flag,
            epoch=0,
            **(layout if flag is not None else {}),
        )
    torch.cuda.synchronize()
    dist.barrier(group=group)

    modes = ['allgather_full', 'nccl_serial', 'ce_serial', 'ce_overlap']
    for mode in modes:
        # Queue consecutive forwards on different inputs before checking the returned data.
        outs = [run(mode, i % 2) for i in range(6)]
        errors = []
        for i, out in enumerate(outs):
            try:
                torch.testing.assert_close(out, expected[i % 2], atol=2e-3, rtol=1.6e-2)
            except AssertionError as error:
                errors.append(f'rank={rank} {mode} input={i} {error}')
        failed = torch.tensor(bool(errors), device=device)
        dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=group)
        if failed.item():
            raise RuntimeError(errors[0] if errors else f'{mode}: peer mismatch')
        if rank == 0:
            print('passed', mode, flush=True)
    for mode in modes:
        for i in range(5):
            run(mode, i % 2)
    torch.cuda.synchronize()
    if trace_dir:
        trace_dir.mkdir(parents=True, exist_ok=True)
        for mode in modes:
            dist.barrier(group=group)
            torch.cuda.synchronize()
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as prof:
                for i in range(4):
                    run(mode, i % 2)
                torch.cuda.synchronize()
            prof.export_chrome_trace(str(trace_dir / f'{mode}-rank{rank}.json.gz'))
    else:
        times = {mode: [] for mode in modes}
        wall_times = {mode: [] for mode in modes}
        order_rng = random.Random(1847)
        for sample in range(12):
            order = modes.copy()
            order_rng.shuffle(order)
            for mode in order:
                dist.barrier(group=group)
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                host_start = time.perf_counter()
                start.record()
                for i in range(12):
                    run(mode, (i + sample) % 2)
                end.record()
                end.synchronize()
                host_ms = (time.perf_counter() - host_start) * 1000 / 12
                sample_time = torch.tensor([start.elapsed_time(end) / 12, host_ms], device=device)
                dist.all_reduce(sample_time, op=dist.ReduceOp.MAX, group=group)
                device_time, host_time = sample_time.tolist()
                times[mode].append(round(device_time, 5))
                wall_times[mode].append(round(host_time, 5))
        if rank == 0:
            print('samples_ms', json.dumps(times), flush=True)
            print('median_ms', {k: statistics.median(v) for k, v in times.items()}, flush=True)
            print(
                'median_wall_ms',
                {k: statistics.median(v) for k, v in wall_times.items()},
                flush=True,
            )
    xchg.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--trace-dir', type=Path)
    parser.add_argument(
        '--split-at', type=int, default=2048, help='number of remote KV rows in the first copy'
    )
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl', device_id=torch.device('cuda', torch.cuda.current_device()))
    try:
        benchmark(args.trace_dir, args.split_at)
    finally:
        dist.destroy_process_group()
