import argparse
import os
import statistics

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from torch.distributed import _symmetric_memory as symm_mem
from triton.tools.tensor_descriptor import TensorDescriptor

from main import AllGatherGemm, benchmark


@triton.jit
def _wait_for_shard(ready_ptr, row):
    # 一个线程轮询，整个 CTA 等到对应的 copy 和 signal 完成。返回值约束后续的 A load。
    return tl.inline_asm_elementwise(
        """{
            .reg .u32 tid, ready;
            .reg .pred leader, pending;
            mov.u32 tid, %tid.x;
            setp.eq.u32 leader, tid, 0;
            @!leader bra DONE;
        POLL:
            ld.acquire.gpu.global.u32 ready, [$1];
            setp.eq.u32 pending, ready, 0;
            @pending bra POLL;
        DONE:
            bar.sync 0;
            mov.u32 $0, $2;
        }""",
        constraints='=r,l,r',
        args=[ready_ptr, row],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _persistent_gemm(
    a,
    b,
    c,
    ready,
    RANK: tl.constexpr,
    RANKS: tl.constexpr,
    GRID: tl.constexpr,
    ROW_TILES_PER_RANK: tl.constexpr,
    COL_TILES: tl.constexpr,
    K_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # GEMM 按 local rank、后续 peer rank 的顺序消费 tile，与 copy stream 的顺序一致。
    tiles_per_rank = ROW_TILES_PER_RANK * COL_TILES
    for tile in range(tl.program_id(0), RANKS * tiles_per_rank, GRID):
        rank_offset = tile // tiles_per_rank
        source_rank = (RANK + rank_offset) % RANKS
        tile_in_rank = tile % tiles_per_rank
        row = (source_rank * ROW_TILES_PER_RANK + tile_in_rank // COL_TILES) * BLOCK_M
        col = tile_in_rank % COL_TILES * BLOCK_N
        if rank_offset != 0:
            row = _wait_for_shard(ready + source_rank, row)

        acc = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
        for kk in tl.range(K_TILES, num_stages=2):
            a_tile = a.load([row, kk * BLOCK_K])
            b_tile = b.load([col, kk * BLOCK_K])
            acc = tl.dot(a_tile, tl.trans(b_tile), acc)
        c.store([row, col], acc.to(tl.float16))


class SymmetricGatherGemm:
    """从固定的 symmetric A shards 做 P2P copy，并用一个 persistent GEMM 消费。"""

    def __init__(self, a: torch.Tensor, b: torch.Tensor):
        self.rank = dist.get_rank()
        self.ranks = dist.get_world_size()
        self.block_m, self.block_n, self.block_k = 128, 128, 64
        rows, k = a.shape
        n = b.size(1)
        assert rows % self.block_m == n % self.block_n == k % self.block_k == 0
        self.tile_counts = (rows // self.block_m, n // self.block_n, k // self.block_k)
        tiles = self.ranks * self.tile_counts[0] * self.tile_counts[1]
        self.grid = min(tiles, torch.cuda.get_device_properties(a.device).multi_processor_count)

        self.local_a = symm_mem.empty(*a.shape, dtype=a.dtype, device=a.device)
        self.local_a.copy_(a)
        self.handle = symm_mem.rendezvous(self.local_a, group=dist.group.WORLD)
        dist.barrier()
        torch.cuda.synchronize(a.device)

        self.gathered = a.new_empty((self.ranks * rows, k))
        self.shards = self.gathered.chunk(self.ranks)
        self.peers = [(self.rank + offset) % self.ranks for offset in range(1, self.ranks)]
        self.peer_buffers = [self.handle.get_buffer(peer, a.shape, a.dtype) for peer in self.peers]
        self.ready = torch.zeros(self.ranks, dtype=torch.uint32, device=a.device)
        self.copy_stream = torch.cuda.Stream(device=a.device)
        self.output = a.new_empty((self.ranks * rows, n))
        self.a_desc = TensorDescriptor.from_tensor(self.gathered, [self.block_m, self.block_k])
        self.b_desc = TensorDescriptor.from_tensor(b.T, [self.block_n, self.block_k])
        self.c_desc = TensorDescriptor.from_tensor(self.output, [self.block_m, self.block_n])

    def run(self, overlap: bool) -> torch.Tensor:
        """将同一组 P2P copy 与 persistent GEMM 串行执行或重叠执行。"""
        compute_stream = torch.cuda.current_stream()
        self.ready.zero_()
        self.shards[self.rank].copy_(self.local_a)
        self.copy_stream.wait_stream(compute_stream)
        with torch.cuda.stream(self.copy_stream):
            for peer, peer_buffer in zip(self.peers, self.peer_buffers):
                self.shards[peer].copy_(peer_buffer, non_blocking=True)
                torch.ops.symm_mem.stream_write_value32_(self.ready, peer, 1)

        if not overlap:
            compute_stream.wait_stream(self.copy_stream)
        _persistent_gemm[(self.grid,)](
            self.a_desc,
            self.b_desc,
            self.c_desc,
            self.ready,
            self.rank,
            self.ranks,
            self.grid,
            *self.tile_counts,
            self.block_m,
            self.block_n,
            self.block_k,
            num_warps=4,
        )
        # 下一次调用可在 compute stream 上安全复用接收 buffer 和 ready flags。
        compute_stream.wait_stream(self.copy_stream)
        return self.output


def main() -> None:
    """在固定 FP16 shape 上对比 NCCL 和 Symmetric Memory 路径。"""
    parser = argparse.ArgumentParser(description='Symmetric Memory + Triton AllGather GEMM')
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--iters', type=int, default=30)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    assert min(args.warmup, args.iters, args.repeats) > 0

    m, n, k = 8192, 14336, 4096
    ranks = int(os.environ['WORLD_SIZE'])
    assert ranks in (2, 8) and ranks == int(os.environ['LOCAL_WORLD_SIZE'])
    assert ranks <= torch.cuda.device_count()
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', device_id=device)
    rank = dist.get_rank()
    assert symm_mem.get_backend(device) == 'CUDA'

    torch.manual_seed(123 + rank)
    a = torch.randn((m // ranks, k), dtype=torch.float16, device=device) / k**0.5
    b = torch.randn((n // ranks, k), dtype=torch.float16, device=device).T
    nccl = AllGatherGemm(a, b, chunks=4)
    symmetric = SymmetricGatherGemm(a, b)
    expected = nccl.full_gather()
    for overlap in (False, True, True):
        result = symmetric.run(overlap).view(ranks, 4, m // ranks // 4, n // ranks).transpose(0, 1)
        torch.testing.assert_close(result, expected, atol=0.003, rtol=0.01)
    torch.testing.assert_close(nccl.chunked(True), expected, atol=0.003, rtol=0.01)
    if rank == 0:
        print(
            f'PASS: {ranks} ranks, FP16 M={m} N={n} K={k}, PyTorch {torch.__version__}, '
            f'Triton {triton.__version__}, {torch.cuda.get_device_name(device)}'
        )

    if not args.check_only:
        runs = {
            'nccl_full': nccl.full_gather,
            'nccl_chunked_overlap': lambda: nccl.chunked(True),
            'ce_serial': lambda: symmetric.run(False),
            'ce_overlap': lambda: symmetric.run(True),
        }
        samples = {label: [] for label in runs}
        for _ in range(args.repeats):
            for label, run in runs.items():
                samples[label].append(benchmark(run, label, args.warmup, args.iters))
        if rank == 0:
            for label, times in samples.items():
                print(f'{label:>20} {statistics.median(times):.3f} ms')
    torch.cuda.synchronize()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
