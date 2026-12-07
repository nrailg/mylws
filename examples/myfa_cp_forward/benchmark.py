"""Run from mylws: PYTHONPATH=src torchrun --standalone --nproc-per-node=2 examples/myfa_cp_forward/benchmark.py"""

import argparse
import os
import statistics
from pathlib import Path

import torch
import torch.distributed as dist

from allgather import allgather_forward
from myfa.myfa_varlen_sw_sinks import myfa_varlen_sw_sinks_forward
from ulysses import ulysses_forward


def measure(run, group):
    for _ in range(5):
        run()
    torch.cuda.synchronize()
    times = []
    for _ in range(9):
        dist.barrier(group=group)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(5):
            run()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / 5)
    # Compare the slowest rank of each sample before taking its median.
    times = torch.tensor(times, device="cuda")
    dist.all_reduce(times, op=dist.ReduceOp.MAX, group=group)
    return times.median().item()


def report_stages(name, run, group):
    # Separate collection keeps per-stage event overhead out of end-to-end timings.
    samples = []
    for _ in range(7):
        events = {}
        run(stage_events=events)
        torch.cuda.synchronize()
        times = {key: start.elapsed_time(end) for key, (start, end) in events.items()}
        hidden = min(times["attn0"], times["in1"])
        if name == "ulysses":
            hidden += min(times["attn1"], times["out0"])
        comm = sum(t for stage, t in times.items() if stage.startswith(("in", "out")))
        times["comm_hideable_pct"] = 100 * hidden / comm
        times["ideal_overlap"] = hidden
        samples.append(times)
    local = {key: round(statistics.median(s[key] for s in samples), 4) for key in samples[0]}
    reports = [None] * dist.get_world_size(group)
    dist.all_gather_object(reports, local, group=group)
    if dist.get_rank(group) == 0:
        for rank, report in enumerate(reports):
            print(f"{name} split_serial rank={rank} (times in ms) {report}", flush=True)


@torch.no_grad()
def benchmark(trace_dir=None):
    group = dist.group.WORLD
    if dist.get_world_size(group) != 2:
        raise ValueError("This benchmark uses CP=2")
    rank = dist.get_rank(group)
    if trace_dir is not None:
        trace_dir.mkdir(parents=True, exist_ok=True)
    seq, heads, dim = 8192, 32, 128
    device = torch.device("cuda", torch.cuda.current_device())
    rng = torch.Generator(device=device).manual_seed(100)
    q, k, v = [
        torch.randn(seq, heads, dim, generator=rng, device=device, dtype=torch.bfloat16)
        for _ in range(3)
    ]
    sinks = torch.linspace(-2, 2, heads, dtype=q.dtype, device=device)
    cu = torch.tensor([0, seq], device=device, dtype=torch.int32)
    reference, _ = myfa_varlen_sw_sinks_forward(q, k, v, cu, cu, seq, sinks=sinks, is_causal=True)
    comm_stream = torch.cuda.Stream(device=device)
    if rank == 0:
        print(f"{torch.cuda.get_device_name(device)}  CP=2 S={seq} Hq=Hkv={heads} D={dim} "
              "BF16 B=1 causal sinks", flush=True)

    for name, forward in (("ulysses", ulysses_forward), ("allgather", allgather_forward)):
        if name == "ulysses":
            local = [t.chunk(2)[rank] for t in (q, k, v, reference)]
        else:
            local = []
            for tensor in (q, k, v, reference):
                chunks = tensor.chunk(4)
                local.append(torch.cat((chunks[rank], chunks[3 - rank])))
        q_local, k_local, v_local, expected = local
        latencies = {}
        for label, groups, overlap in (("full", 1, False), ("split_serial", 2, False),
                                       ("split_overlap", 2, True)):
            def run(**kwargs):
                return forward(q_local, k_local, v_local, sinks, cu, group, groups=groups,
                               overlap=overlap, comm_stream=comm_stream, **kwargs)

            torch.testing.assert_close(run(), expected, atol=2e-3, rtol=1.6e-2)
            if trace_dir is not None:
                if groups == 2:
                    for _ in range(5):
                        run()
                    dist.barrier(group=group)
                    torch.cuda.synchronize()
                    with torch.profiler.profile(activities=[
                        torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA,
                    ]) as prof:
                        for _ in range(5):
                            run()
                        torch.cuda.synchronize()
                    prof.export_chrome_trace(str(trace_dir / f"{name}-{label}-rank{rank}.json.gz"))
                continue
            elapsed = measure(run, group)
            latencies[label] = elapsed
            if rank == 0:
                print(f"{name} {label} {elapsed:.4f} ms", flush=True)
            if label == "split_serial":
                report_stages(name, run, group)
        if rank == 0 and trace_dir is None:
            overlap_ms = latencies["split_overlap"]
            print(f"{name} overlap speedup vs full={latencies['full'] / overlap_ms:.3f}x "
                  f"vs split_serial={latencies['split_serial'] / overlap_ms:.3f}x", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-dir", type=Path, help="capture five grouped forwards per trace")
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        benchmark(args.trace_dir)
    finally:
        dist.destroy_process_group()
