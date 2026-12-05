import argparse
import os
import statistics
from collections.abc import Callable

import torch
import torch.distributed as dist


class AllGatherGemm:
    """沿 A 的行分块，用 NCCL Gather 和本地 GEMM 计算各 rank 的输出。"""

    def __init__(self, a: torch.Tensor, b: torch.Tensor, chunks: int):
        world_size = dist.get_world_size()
        self.a = a
        self.b = b
        self.shards = a.chunk(chunks, dim=0)
        chunk_rows = a.size(0) // chunks
        self.full_a = a.new_empty((world_size * a.size(0), a.size(1)))
        self.full_c = a.new_empty((self.full_a.size(0), b.size(1)))
        self.buffers = [a.new_empty((world_size * chunk_rows, a.size(1))) for _ in range(2)]
        self.chunk_c = a.new_empty((chunks, world_size, chunk_rows, b.size(1)))

    def full_gather(self) -> torch.Tensor:
        """Gather 完整 A 后执行一次 GEMM。"""
        dist.all_gather_into_tensor(self.full_a, self.a)
        torch.mm(self.full_a, self.b, out=self.full_c)
        chunks, ranks, rows, cols = self.chunk_c.shape
        return self.full_c.view(ranks, chunks, rows, cols).transpose(0, 1)

    def chunked(self, overlap: bool) -> torch.Tensor:
        """每个 chunk 完成一次 Gather 和一次 GEMM，轮流使用两个接收 buffer。"""

        def gather(index: int) -> dist.Work:
            return dist.all_gather_into_tensor(
                self.buffers[index % 2], self.shards[index], async_op=True
            )

        work = gather(0)
        for index, output in enumerate(self.chunk_c):
            has_next = index + 1 < len(self.shards)
            if overlap and has_next:
                # NCCL stream 继承本次发起前的计算 stream 依赖，复用的 buffer 已被上一个消费者读完。
                next_work = gather(index + 1)
            # wait() 把当前 Gather 的完成依赖接到计算 stream。
            work.wait()
            torch.mm(self.buffers[index % 2], self.b, out=output.flatten(0, 1))
            if has_next:
                work = next_work if overlap else gather(index + 1)
        return self.chunk_c


def benchmark(run: Callable, label: str, warmup: int, iterations: int) -> float:
    """用 CUDA event 计时并返回最慢 rank 的每轮平均耗时。"""
    for _ in range(warmup):
        run()
    torch.cuda.synchronize()
    dist.barrier()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    with torch.cuda.nvtx.range(label):
        start.record()
        for _ in range(iterations):
            run()
        end.record()
        end.synchronize()
    elapsed = torch.tensor(start.elapsed_time(end) / iterations, device="cuda")
    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
    return elapsed.item()


def main() -> None:
    """检查输出并比较 full Gather、分块串行和分块重叠。"""
    parser = argparse.ArgumentParser(description="NCCL AllGather + GEMM overlap")
    parser.add_argument("--local-rows", type=int, default=4096)
    parser.add_argument("--k", type=int, default=4096)
    parser.add_argument("--n", type=int, default=4096, help="output columns per rank")
    parser.add_argument("--chunks", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    assert args.chunks >= 2 and args.local_rows > 0 and args.local_rows % args.chunks == 0
    assert min(args.k, args.n, args.warmup, args.iters, args.repeats) > 0

    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    assert 2 <= world_size == int(os.environ["LOCAL_WORLD_SIZE"]) <= torch.cuda.device_count()
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    rank = dist.get_rank()

    torch.manual_seed(123 + rank)
    options = {"device": device, "dtype": torch.float16}
    a = torch.randn((args.local_rows, args.k), **options) / args.k**0.5
    b = torch.randn((args.k, args.n), **options)
    example = AllGatherGemm(a, b, args.chunks)
    expected = example.full_gather()
    for overlap in (False, True):
        torch.testing.assert_close(example.chunked(overlap), expected, atol=0.003, rtol=0.01)
    if rank == 0:
        sm_count = torch.cuda.get_device_properties(device).multi_processor_count
        print(
            f"{torch.cuda.get_device_name()} ({sm_count} SMs), "
            f"PyTorch {torch.__version__}, NCCL {torch.cuda.nccl.version()}"
        )
        print(
            f"ranks={world_size}, local_rows={args.local_rows}, K={args.k}, N/rank={args.n}, "
            f"chunks={args.chunks}, NCCL_MIN_CTAS={os.getenv('NCCL_MIN_CTAS', 'default')}, "
            f"NCCL_MAX_CTAS={os.getenv('NCCL_MAX_CTAS', 'default')}, "
            f"NCCL_CGA_CLUSTER_SIZE={os.getenv('NCCL_CGA_CLUSTER_SIZE', 'default')}"
        )
        print("PASS: chunked serial and overlap match full gather")

    if not args.check_only:
        runs = {
            "full_gather": example.full_gather,
            "serial": lambda: example.chunked(False),
            "overlap": lambda: example.chunked(True),
        }
        samples = {label: [] for label in runs}
        for _ in range(args.repeats):
            for label, run in runs.items():
                samples[label].append(benchmark(run, label, args.warmup, args.iters))
        if rank == 0:
            medians = {label: statistics.median(times) for label, times in samples.items()}
            for label, elapsed in medians.items():
                print(f"{label:>11} {elapsed:.3f} ms")
            print(f"serial / overlap: {medians['serial'] / medians['overlap']:.2f}x")
            print(f"full_gather / overlap: {medians['full_gather'] / medians['overlap']:.2f}x")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
