"""比较单机 2、4、8 卡上 BF16 all-to-all 的默认 NCCL、手写 CE 和 Zero-CTA。"""

import argparse
import ctypes
import json
import os
import statistics
import traceback

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

WIDTH = 4096
SIZES = (1024, 4096, 8192, 32768, 65536, 524288)
WINDOWS = 7
TABLE_ROW = '{:>9}  {:>9}  {:>11}  {:>13}  {:>9}  {:>8}  {:>5}'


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


def prepare_manual_ce(send, rank, copy):
    """映射对端 recv buffer，准备手写 CE 的直接 copy。"""
    world_size = send.size(0)
    device = send.device
    ce_recv = symm_mem._SymmetricMemory.empty_strided_p2p(
        send.shape, send.stride(), send.dtype, device
    )
    world = dist.group.WORLD
    mem = symm_mem.rendezvous(ce_recv, world.group_name)
    if mem is None or int(mem.buffer_ptrs[rank]) != ce_recv.data_ptr():
        raise RuntimeError('expected a base CUDA symmetric-memory allocation')
    stream = torch.cuda.current_stream(device)
    slab_bytes = send.numel() * send.element_size() // world_size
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

    return ce_recv, ce


def benchmark(rows, device, copy, zero_group, check_only):
    """逐元素比较 CE 和默认 NCCL 的输出，再交替计时。"""
    world = dist.group.WORLD
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    send = torch.empty((world_size, rows // world_size, WIDTH), dtype=torch.bfloat16, device=device)
    generator = torch.Generator(device=device).manual_seed(4096 + rank)
    for slab in send:
        slab.normal_(generator=generator)
    nccl_recv = torch.empty_like(send)

    if zero_group is None:
        path = 'ce'
        ce_recv, ce = prepare_manual_ce(send, rank, copy)
    else:
        path = 'zero_cta'
        zero_send = symm_mem.empty(send.shape, dtype=send.dtype, device=device)
        ce_recv = symm_mem.empty(send.shape, dtype=send.dtype, device=device)
        send_window = symm_mem.rendezvous(zero_send, group=zero_group)
        recv_window = symm_mem.rendezvous(ce_recv, group=zero_group)
        assert send_window is not None and recv_window is not None
        zero_send.copy_(send)

        def ce():
            dist.all_to_all_single(ce_recv, zero_send, group=zero_group, async_op=True).wait()

    def nccl():
        if zero_group is None:
            dist.all_to_all_single(nccl_recv, send, group=world)
        else:
            dist.all_to_all_single(nccl_recv, send, group=world, async_op=True).wait()

    def sync_ranks():
        dist.barrier(group=world, device_ids=[device.index])

    exchanges = {'nccl': nccl, path: ce}
    sync_ranks()
    for exchange in exchanges.values():
        exchange()
    exact = all(torch.equal(actual, expected) for actual, expected in zip(ce_recv, nccl_recv))
    ok = torch.tensor(int(exact), device=device)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    if not ok.item():
        raise AssertionError(f'output mismatch for S={rows}')
    if check_only:
        return {'S_per_rank': rows, 'exact': True} if rank == 0 else None

    stream = torch.cuda.current_stream(device)
    iterations = min(100, max(3, 262144 // rows))
    warmup = min(12, iterations)
    for exchange in exchanges.values():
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
    samples = {name: [] for name in exchanges}
    for window in range(WINDOWS):
        order = exchanges if window % 2 == 0 else reversed(exchanges)
        for name in order:
            exchange = exchanges[name]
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
        nbytes = send.numel() * send.element_size()
        return {
            'world_size': world_size,
            'S_per_rank': rows,
            'local_shape': [1, rows, WIDTH],
            'dtype': str(send.dtype),
            'bytes_per_rank': nbytes,
            'bytes_per_peer': nbytes // world_size,
            'iterations_per_window': iterations,
            'warmup_iterations': warmup,
            'first_window_order': list(exchanges),
            'nccl_us_samples': samples['nccl'],
            f'{path}_us_samples': samples[path],
            'nccl_median_us': statistics.median(samples['nccl']),
            f'{path}_median_us': statistics.median(samples[path]),
            'exact': True,
            'device': torch.cuda.get_device_name(device),
            'torch': torch.__version__,
            'cuda': torch.version.cuda,
            'nccl': torch.cuda.nccl.version(),
        }
    return None


def format_result(result, path, label):
    """格式化单个序列长度的时延、加速比和校验结果。"""
    nccl_us = result['nccl_median_us']
    ce_us = result[f'{path}_median_us']
    speedup = nccl_us / ce_us
    faster = 'Tie'
    if ce_us < nccl_us:
        faster = label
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
    parser.add_argument('--zero-cta', action='store_true', help='用 NCCL Zero-CTA 作为 CE 对照')
    parser.add_argument('--check-only', action='store_true', help='校验一次 all-to-all 输出并退出')
    parser.add_argument(
        '--json', action='store_true', help='以 JSON Lines 输出原始计时样本和环境信息'
    )
    args = parser.parse_args()
    world_size = int(os.environ['WORLD_SIZE'])
    if world_size not in (2, 4, 8) or int(os.environ['LOCAL_WORLD_SIZE']) != world_size:
        parser.error('launch on one node with torchrun --standalone and 2, 4, or 8 ranks')
    if any(s <= 0 or s % world_size for s in args.sizes):
        parser.error('--sizes must be positive multiples of WORLD_SIZE')
    if args.zero_cta and 'NCCL_CTA_POLICY' in os.environ:
        parser.error('unset NCCL_CTA_POLICY so the two communicators can use different policies')
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    if not all(
        torch.cuda.can_device_access_peer(local_rank, peer)
        for peer in range(world_size)
        if peer != local_rank
    ):
        raise RuntimeError('the selected devices must have CUDA peer access to each other')
    if args.zero_cta:
        nccl = dist.ProcessGroupNCCL
        assert nccl.get_build_nccl_version() >= (2, 28, 0), (
            'Zero-CTA requires NCCL 2.28+ at build time'
        )
        assert nccl.get_runtime_nccl_version() >= (2, 28, 0), (
            'Zero-CTA requires NCCL 2.28+ at runtime'
        )
        symm_mem.set_backend('NCCL')
        copy = None
        path, label = 'zero_cta', 'Zero-CTA'
    else:
        assert symm_mem.get_backend(device) == 'CUDA'
        copy = driver_memcpy()
        path, label = 'ce', 'CE'

    dist.init_process_group('nccl', device_id=device)
    zero_group = None
    try:
        if args.zero_cta:
            # 单独配置 Zero-CTA，保留 WORLD 的默认 NCCL 路径作为对照。
            options = nccl.Options()
            options.config.cta_policy = nccl.NCCL_CTA_POLICY_ZERO
            zero_group = dist.new_group(backend='nccl', device_id=device, pg_options=options)

        rank = dist.get_rank()
        if rank == 0 and not args.json and not args.check_only:
            device_name = torch.cuda.get_device_name(device)
            print(
                f'\nAll-to-all  |  {world_size} × {device_name}  |  BF16 [1, S, {WIDTH}] per rank\n'
            )
            header = TABLE_ROW.format(
                'S/rank', 'MiB/rank', 'NCCL (µs)', f'{label} (µs)', 'NCCL / CE', 'Faster', 'Check'
            )
            print(header)
            print('-' * len(header), flush=True)

        for rows in args.sizes:
            result = benchmark(rows, device, copy, zero_group, args.check_only)
            if result is None:
                continue
            if args.json:
                line = json.dumps(result)
            elif args.check_only:
                line = f'{label}  S/rank={rows:,}  PASS'
            else:
                line = format_result(result, path, label)
            print(line, flush=True)
    except Exception as error:
        if zero_group is not None:
            # traceback 可能持有 NCCL window，在 communicator 销毁前释放这些引用。
            traceback.clear_frames(error.__traceback__)
        raise
    finally:
        if zero_group is not None:
            dist.destroy_process_group(zero_group)
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
