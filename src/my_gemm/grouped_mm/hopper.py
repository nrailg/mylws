# pyright: reportInvalidTypeForm=false

"""Hopper (SM90) 的 grouped GEMM 分块配置和调度。"""

import tilelang
import tilelang.language as T
import torch

from .tile_ops import BlockConfig, compute_tile, copy_rows, store_tile

# H20 离线 autotune 选出的配置，见 tests/my_gemm/autotune_grouped_mm.py。
_TILE_M64_CFG = BlockConfig(bm=64, bn=256, bk=32, num_stages=4, use_tma=True)
_TILE_M128_CFG = BlockConfig(bm=128, bn=256, bk=32, num_stages=4, use_tma=True)
_TILE_K64_CFG = BlockConfig(bm=32, bn=256, bk=64, num_stages=4, use_tma=True)
_TILE_K128_CFG = BlockConfig(bm=32, bn=256, bk=128, num_stages=4, use_tma=True)


def grouped_m_config(a: torch.Tensor, b: torch.Tensor, n: int) -> BlockConfig | None:
    """为 C 或 dA 选择 tile。n 是输出列数，不满足 Hopper 条件时返回 None。"""
    m, k = a.shape
    experts = b.size(0)
    config = _TILE_M128_CFG if n >= 4096 and m <= 512 * experts else _TILE_M64_CFG
    # 每个 CTA 都要扫描 offs，expert 多时沿用按 expert 分配的 grid。
    grid_y = (m + config.bm - 1) // config.bm + experts - 1
    if experts > 64 or grid_y > 65_535:
        return None
    full_tiles = n >= 2048 and n % config.bn == 0 and k % config.bk == 0
    return config if full_tiles and torch.cuda.get_device_capability(a.device) == (9, 0) else None


def grouped_k_config(
    a: torch.Tensor, dc: torch.Tensor, experts: int, *, persistent: bool = False
) -> BlockConfig | None:
    """按平均归约长度为 dB 选择 tile，无须从 GPU 读回各组的行数。"""
    k, n = a.size(1), dc.size(1)
    config = _TILE_K128_CFG if a.size(0) <= 512 * experts else _TILE_K64_CFG
    if persistent and config.bk == 64 and k == n == 2048:
        # 长归约下每个 expert 从 256 个 tile 增至 512 个，减轻静态调度的拖尾。
        config = config._replace(bn=128)
    full_tiles = min(k, n) >= 2048 and k % config.bk == 0 and n % config.bn == 0
    return config if full_tiles and torch.cuda.get_device_capability(a.device) == (9, 0) else None


@T.macro
def grouped_m(a, b, offs, c, transpose_b, config):
    M, N = c.shape
    E = offs.shape[0]
    BM, BN = config.bm, config.bn

    # 每个 expert 边界最多多出一个 M tile。每个 CTA 只算一个 tile，
    # 让 TileLang 对最内层的 K 循环做 warp specialization。
    grid_y = T.ceildiv(M, BM) + E - 1
    with T.Kernel(N // BN, grid_y, threads=config.threads) as (bx, by):
        expert = T.alloc_var(T.int32, init=0)
        row = T.alloc_var(T.int32, init=by * BM)

        # by * BM 按每个 tile 占满 BM 行计算起点，包含各 expert 尾块的虚拟 padding。
        # 每跨过一个 expert 边界 offs[i]，就减去该 expert 的 padding 行数，
        # 即 (row - offs[i]) % BM，让后续 tile 从 offs[i] 开始每 BM 行分一块。
        # 例如 BM=64、offs[0]=65 时，首个 expert 的尾块只用 1 行，
        # 后续 tile 的起点都要减去 63 行，128、192 分别变为 65、129。
        for i in T.serial(E - 1):
            if row >= offs[i]:
                row -= (row - offs[i]) % BM
                expert += 1

        end = offs[expert]
        if row < end:
            compute_tile(a, b, c, expert, row, end, bx * BN, config, transpose_b)


@T.macro
def grouped_k_tail(a, dc, acc, start, end, row, col, BM):
    # 尾块单独补零，避免主循环里的 TMA 读入下一个 expert。
    BK, BN = acc.shape
    a_tail = T.alloc_shared((BM, BK), T.bfloat16)
    dc_tail = T.alloc_shared((BM, BN), T.bfloat16)
    copy_rows(a, a_tail, start, end, row)
    copy_rows(dc, dc_tail, start, end, col)
    T.gemm(a_tail, dc_tail, acc, transpose_A=True)


@T.macro
def _grouped_k_tile(offs, tile_id, tiles_per_expert, num_k_tiles, config):
    # 每个 expert 的 K × N 输出等大，只有沿 M 的归约长度不同。
    BM, BN, BK = config.bm, config.bn, config.bk
    expert = tile_id // tiles_per_expert
    local_id = tile_id % tiles_per_expert
    row = local_id % num_k_tiles * BK
    col = local_id // num_k_tiles * BN
    start = T.if_then_else(expert > 0, offs[expert - 1], 0)
    end = offs[expert]
    num_m_tiles = (end - start) // BM
    return expert, row, col, start, end, num_m_tiles


# producer 会提前写下一块输入，不能与 consumer 的尾块或输出共用 shared memory。
@tilelang.jit(
    pass_configs={'tl.disable_warp_specialized': True, 'tl.disable_shared_memory_reuse': True}
)
def persistent_grouped_k(a, dc, offs, config: BlockConfig, num_sms: int):
    """按 SM 数启动 CTA，每个 CTA 轮流处理多个完整的 dB 输出 tile。"""
    M = T.dynamic('M', T.int32)
    E, K, N = T.const('E, K, N')
    BM, BN, BK, stages, _ = config
    a: T.Tensor((M, K), T.bfloat16)
    dc: T.Tensor((M, N), T.bfloat16)
    offs: T.Tensor((E,), T.int32)
    db = T.empty((E, K, N), T.bfloat16)

    num_k_tiles = K // BK
    tiles_per_expert = num_k_tiles * (N // BN)
    total_tiles = E * tiles_per_expert
    consumers = config.grouped_k_threads

    with T.Kernel(num_sms, threads=consumers + 128) as pid:
        a_sh = T.alloc_shared((stages, BM, BK), T.bfloat16)
        dc_sh = T.alloc_shared((stages, BM, BN), T.bfloat16)
        # ready 等待两次 TMA load 完成。free 等待所有 consumer 用完该 stage。
        ready = T.alloc_barrier([128] * stages)
        free = T.alloc_barrier([consumers] * stages)
        # 跨 tile 累计完整的 BM 块数，尾块不占 stage。每绕一圈翻转 barrier 的 phase。
        step = T.alloc_var(T.int32, init=0)

        # producer 和 consumer 独立遍历同一串 tile，写回时就能预取下一块。
        if T.get_thread_binding() >= consumers:
            T.dec_max_nreg(24)
            for tile_id in T.serial(pid, total_tiles, num_sms):
                _, row, col, start, _, num_m_tiles = _grouped_k_tile(
                    offs, tile_id, tiles_per_expert, num_k_tiles, config
                )
                for m_tile in T.serial(num_m_tiles):
                    stage = step % stages
                    phase = step // stages % 2
                    # 等上一轮读完。第一轮时槽位初始为空，可直接写入。
                    T.barrier_wait(free[stage], phase ^ 1)
                    offset = start + m_tile * BM
                    T.tma_copy(
                        a[offset : offset + BM, row : row + BK],
                        a_sh[stage, :, :],
                        barrier=ready[stage],
                    )
                    T.tma_copy(
                        dc[offset : offset + BM, col : col + BN],
                        dc_sh[stage, :, :],
                        barrier=ready[stage],
                    )
                    T.barrier_arrive(ready[stage])
                    step += 1
        else:
            T.inc_max_nreg(240)
            for tile_id in T.serial(pid, total_tiles, num_sms):
                expert, row, col, start, end, num_m_tiles = _grouped_k_tile(
                    offs, tile_id, tiles_per_expert, num_k_tiles, config
                )
                acc_frag = T.alloc_fragment((BK, BN), T.float32)
                T.clear(acc_frag)
                for _ in T.serial(num_m_tiles):
                    stage = step % stages
                    phase = step // stages % 2
                    T.barrier_wait(ready[stage], phase)
                    T.gemm(a_sh[stage, :, :], dc_sh[stage, :, :], acc_frag, transpose_A=True)
                    T.barrier_arrive(free[stage])
                    step += 1

                tail = start + num_m_tiles * BM
                if tail < end:
                    grouped_k_tail(a, dc, acc_frag, tail, end, row, col, BM)
                store_tile(acc_frag, db, (expert, row, col), True)
    return db
