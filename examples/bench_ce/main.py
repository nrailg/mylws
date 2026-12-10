"""比较单机 2、4、8 卡上 BF16 all-to-all 的 Copy Engine 和 NCCL 路径。"""

import argparse
import ctypes
import json
import os
import statistics

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

WIDTH = 4096
SIZES = (1024, 4096, 8192, 32768, 65536, 524288)
WINDOWS = 7
TABLE_ROW = '{:>9}  {:>9}  {:>11}  {:>11}  {:>9}  {:>6}  {:>5}'


def driver_memcpy():
    """绑定 CUDA Driver 的异步 device-to-device copy。"""
    copy = ctypes.CDLL('libcuda.so.1').cuMemcpyDtoDAsync_v2
    copy.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    copy.restype = ctypes.c_int
    return copy


def benchmark(rows, rank, world_size, device, copy):
    """核对一次 all-to-all 输出，再计时同一 shape 的两条路径。"""
    send = torch.empty((world_size, rows // world_size, WIDTH), dtype=torch.bfloat16, device=device)
    generator = torch.Generator(device=device).manual_seed(4096 + rank)
    for slab in send:
        slab.normal_(generator=generator)
    nccl_recv = torch.empty_like(send)
    ce_recv = symm_mem._SymmetricMemory.empty_strided_p2p(
        send.shape, send.stride(), send.dtype, device
    )
    world = dist.group.WORLD
    mem = symm_mem.rendezvous(ce_recv, world.group_name)
    if mem is None or int(mem.buffer_ptrs[rank]) != ce_recv.data_ptr():
        raise RuntimeError('expected a base CUDA symmetric-memory allocation')
    stream = torch.cuda.current_stream(device)
    nbytes = send.numel() * send.element_size()
    slab_bytes = nbytes // world_size
    send_base = send.data_ptr()
    recv_bases = tuple(map(int, mem.buffer_ptrs))
    peers = ((rank + step) % world_size for step in range(1, world_size))
    # send[peer] 写入对端 recv[rank]，recv buffer 按源 rank 排列。
    copies = [
        (recv_bases[peer] + rank * slab_bytes, send_base + peer * slab_bytes) for peer in peers
    ]
    stream_ptr = stream.cuda_stream
    self_src, self_dst = send[rank], ce_recv[rank]

    def ce():
        # 两次 barrier 分别保护 recv buffer 的复用和读取。
        mem.barrier()
        for dst, src in copies:
            status = copy(dst, src, slab_bytes, stream_ptr)
            if status:
                raise RuntimeError(f'cuMemcpyDtoDAsync_v2 failed with CUDA error {status}')
        self_dst.copy_(self_src)
        mem.barrier()

    def nccl():
        dist.all_to_all_single(nccl_recv, send, group=world)

    def sync_ranks():
        dist.barrier(group=world, device_ids=[device.index])

    sync_ranks()
    ce()
    nccl()
    exact = all(torch.equal(actual, expected) for actual, expected in zip(ce_recv, nccl_recv))
    ok = torch.tensor(int(exact), device=device)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    if not ok.item():
        raise AssertionError(f'output mismatch for S={rows}')

    iterations = min(100, max(3, 262144 // rows))
    warmup = min(12, iterations)
    for exchange in (nccl, ce):
        sync_ranks()
        for _ in range(warmup):
            exchange()
        stream.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record(stream)
    end.record(stream)
    end.synchronize()
    times = torch.empty((), dtype=torch.float64, device=device)
    samples = {'ce': [], 'nccl': []}
    for window in range(WINDOWS):
        order = ('nccl', 'ce') if window % 2 == 0 else ('ce', 'nccl')
        for name in order:
            exchange = ce if name == 'ce' else nccl
            sync_ranks()
            start.record(stream)
            for _ in range(iterations):
                exchange()
            end.record(stream)
            end.synchronize()
            times.fill_(start.elapsed_time(end) * 1000 / iterations)
            dist.all_reduce(times, op=dist.ReduceOp.MAX)
            samples[name].append(times.item())

    sync_ranks()
    if rank == 0:
        return {
            'world_size': world_size,
            'S_per_rank': rows,
            'local_shape': [1, rows, WIDTH],
            'dtype': str(send.dtype),
            'bytes_per_rank': nbytes,
            'bytes_per_peer': slab_bytes,
            'iterations_per_window': iterations,
            'warmup_iterations': warmup,
            'first_window_order': ['nccl', 'ce'],
            'nccl_us_samples': samples['nccl'],
            'ce_us_samples': samples['ce'],
            'nccl_median_us': statistics.median(samples['nccl']),
            'ce_median_us': statistics.median(samples['ce']),
            'exact': True,
            'device': torch.cuda.get_device_name(device),
            'torch': torch.__version__,
            'cuda': torch.version.cuda,
            'nccl': torch.cuda.nccl.version(),
        }
    return None


def format_result(result):
    """格式化单个序列长度的时延、加速比和校验结果。"""
    nccl_us = result['nccl_median_us']
    ce_us = result['ce_median_us']
    speedup = nccl_us / ce_us
    faster = 'Tie'
    if ce_us < nccl_us:
        faster = 'CE'
    elif nccl_us < ce_us:
        faster = 'NCCL'

    return TABLE_ROW.format(
        f'{result["S_per_rank"]:,}',
        f'{result["bytes_per_rank"] / (1024 * 1024):,.2f}',
        f'{nccl_us:,.2f}',
        f'{ce_us:,.2f}',
        f'{speedup:.3f}x',
        faster,
        'PASS',
    )


def main():
    """启动单机 benchmark 并逐档测试每个 rank 的输入长度。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sizes', nargs='+', type=int, default=SIZES)
    parser.add_argument(
        '--json', action='store_true', help='以 JSON Lines 输出原始计时样本和环境信息'
    )
    args = parser.parse_args()
    world_size = int(os.environ['WORLD_SIZE'])
    if world_size not in (2, 4, 8) or int(os.environ['LOCAL_WORLD_SIZE']) != world_size:
        parser.error('launch on one node with torchrun --standalone and 2, 4, or 8 ranks')
    if any(s <= 0 or s % world_size for s in args.sizes):
        parser.error('--sizes must be positive multiples of WORLD_SIZE')
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    if not all(
        torch.cuda.can_device_access_peer(local_rank, peer)
        for peer in range(world_size)
        if peer != local_rank
    ):
        raise RuntimeError('the selected devices must have CUDA peer access to each other')
    assert symm_mem.get_backend(device) == 'CUDA'
    copy = driver_memcpy()
    dist.init_process_group('nccl', device_id=device)
    try:
        rank = dist.get_rank()
        if rank == 0 and not args.json:
            device_name = torch.cuda.get_device_name(device)
            print(
                f'\nAll-to-all  |  {world_size} × {device_name}  |  BF16 [1, S, {WIDTH}] per rank\n'
            )
            header = TABLE_ROW.format(
                'S/rank', 'MiB/rank', 'NCCL (µs)', 'CE (µs)', 'NCCL / CE', 'Faster', 'Check'
            )
            print(header)
            print('-' * len(header), flush=True)

        for rows in args.sizes:
            result = benchmark(rows, rank, world_size, device, copy)
            if result is not None:
                line = json.dumps(result) if args.json else format_result(result)
                print(line, flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
