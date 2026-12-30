"""Hopper (SM90) 的分块配置、group M 调度和 group K 尾块处理。"""

import tilelang.language as T
import torch

from .tile_ops import BlockConfig, compute_tile, copy_rows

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


def grouped_k_config(a: torch.Tensor, dc: torch.Tensor, experts: int) -> BlockConfig | None:
    """按平均归约长度为 dB 选择 tile，无须从 GPU 读回各组的行数。"""
    k, n = a.size(1), dc.size(1)
    config = _TILE_K128_CFG if a.size(0) <= 512 * experts else _TILE_K64_CFG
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
