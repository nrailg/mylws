"""Run with torchrun --standalone --nproc-per-node=2 in the same environment as benchmark.py."""
import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist

from allgather import allgather_forward
from alt_partial import PartialAttention
from benchmark import measure
from myfa.myfa_varlen_sw_sinks import myfa_varlen_sw_sinks_forward


def check_native(out, expected, full, sinks, rank):
    # cuDNN and TileLang round the intermediate probabilities differently.
    # Re-evaluate any element outside the BF16-to-BF16 comparison in FP64.
    failures = (~torch.isclose(out, expected, atol=2e-3, rtol=1.6e-2)).nonzero()
    block = len(out) // 2
    dim = out.size(-1)
    for token, head, feature in failures.tolist():
        pos = token + (rank if token < block else 2 - rank) * block
        logits = torch.mv(full[1][:pos + 1, head].double(), full[0][pos, head].double()) * dim ** -0.5
        weights = torch.cat([logits, sinks[head:head + 1].double()]).softmax(0)[:-1]
        reference = torch.dot(weights, full[2][:pos + 1, head, feature].double())
        torch.testing.assert_close(out[token, head, feature].double(), reference, atol=2e-3, rtol=1.6e-2)
    if len(failures):
        print(f"native rank={rank}: {len(failures)} BF16-reference differences passed FP64 comparison",
              flush=True)


@torch.no_grad()
def main(native, ce, trace_dir):
    rank = dist.get_rank()
    group = dist.group.WORLD
    seq, heads, dim = 8192, 32, 128
    device = torch.device("cuda", torch.cuda.current_device())
    rng = torch.Generator(device=device).manual_seed(100)
    full = [torch.randn(seq, heads, dim, generator=rng, device=device, dtype=torch.bfloat16)
            for _ in range(3)]
    sinks = torch.linspace(-2, 2, heads, dtype=full[0].dtype, device=device)
    cu = torch.tensor([0, seq], device=device, dtype=torch.int32)
    ref, _ = myfa_varlen_sw_sinks_forward(*full, cu, cu, seq, sinks=sinks)

    def shard(t):
        chunks = t.chunk(4)
        return torch.cat((chunks[rank], chunks[3 - rank]))

    local = [shard(tensor) for tensor in full]
    expected = shard(ref)
    partial = PartialAttention(group, seq // 2, heads, dim, device, full[0].dtype)
    comm_stream = torch.cuda.Stream(device=device)
    cases = [
        ("tilelang_allgather", lambda: allgather_forward(*local, sinks, cu, group,
              groups=1, overlap=False, comm_stream=comm_stream)),
        ("serial", lambda: partial.forward(*local, sinks, overlap=False)),
        ("overlap", lambda: partial.forward(*local, sinks, overlap=True)),
        ("compute_first", lambda: partial.forward(*local, sinks, overlap=True, compute_first=True)),
    ]
    if ce:
        from myfa import MyfaZigzagCPForward
        exchange = MyfaZigzagCPForward(local[1], group, split_at=0)
        fresh = [torch.randn(t.shape, device=device, dtype=t.dtype, generator=rng) for t in full]
        fresh_ref, _ = myfa_varlen_sw_sinks_forward(*fresh, cu, cu, seq, sinks=sinks)
        inputs = [local, [shard(t) for t in fresh]]
        references = [expected, shard(fresh_ref)]
        # Keep every output live. There is no host wait between slot generations.
        outputs = [partial.ce_forward(*inputs[i % 2], sinks, exchange, overlap=True)
                   for i in range(6)]
        for i, result in enumerate(outputs):
            torch.testing.assert_close(result, references[i % 2], atol=2e-3, rtol=1.6e-2)
        dist.barrier(group=group)
        if rank == 0:
            print("CE slot reuse: six consecutive alternating forwards passed on both ranks", flush=True)
        del fresh, fresh_ref, inputs, references, outputs
        cases.extend([
            ("ce_serial", lambda: partial.ce_forward(*local, sinks, exchange, overlap=False)),
            ("ce_overlap", lambda: partial.ce_forward(*local, sinks, exchange, overlap=True)),
        ])
    if native:
        from alt_native import NativeFirst
        control = NativeFirst(group, seq // 2, heads, dim, device)
        cases.insert(0, ("native_first", lambda: control.forward(*local, sinks)))
    for name, run in cases:
        out = run()
        if name == "native_first":
            check_native(out, expected, full, sinks, rank)
        else:
            torch.testing.assert_close(out, expected, atol=2e-3, rtol=1.6e-2)
    if trace_dir is not None:
        trace_dir.mkdir(parents=True, exist_ok=True)
        for name, run in cases:
            if name not in ("serial", "compute_first", "ce_serial", "ce_overlap"):
                continue
            for _ in range(5):
                run()
            dist.barrier()
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[
                torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA
            ]) as prof:
                for _ in range(5):
                    run()
                torch.cuda.synchronize()
            prof.export_chrome_trace(str(trace_dir / f"partial-{name}-rank{rank}.json.gz"))
        if ce:
            exchange.close()
        return
    for order in (cases, list(reversed(cases))):
        for name, run in order:
            elapsed = measure(run, group)
            if rank == 0:
                print(f"{name}: {elapsed:.4f} ms", flush=True)

    if ce:
        exchange.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ce", action="store_true", help="include NVLink copy-engine exchange")
    parser.add_argument("--native", action="store_true", help="include native sink control (nvidia-cudnn-frontend)")
    parser.add_argument("--trace-dir", type=Path)
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    main(args.native, args.ce, args.trace_dir)
    dist.destroy_process_group()
