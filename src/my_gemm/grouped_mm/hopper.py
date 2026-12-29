# pyright: reportInvalidTypeForm=false

"""Hopper (SM90) 的 grouped GEMM 配置和 TileLang kernel。"""

import tilelang
import tilelang.language as T
import torch

from .tiles import BlockConfig, compute_tile, copy_rows

# H20 离线 autotune 选出的配置，见 tests/my_gemm/autotune_grouped_mm.py。
# TileLang 0.1.12 在传入候选配置前先生成 TIR，因此两个 Hopper kernel 都需要 config 默认值。
_TILE_M64 = BlockConfig(bm=64, bn=256, bk=32, num_stages=4)
_TILE_M128 = BlockConfig(bm=128, bn=256, bk=32, num_stages=4)


def _can_use_tma(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        torch.cuda.get_device_capability(a.device) == (9, 0)
        and a.data_ptr() % 16 == 0
        and b.data_ptr() % 16 == 0
    )


def grouped_m_config(a: torch.Tensor, b: torch.Tensor, n: int) -> BlockConfig | None:
    """为 C 或 dA 选择 tile。n 是输出列数，不满足 Hopper 条件时返回 None。"""
    experts = b.size(0)
    config = _TILE_M128 if n >= 4096 and a.size(0) <= 512 * experts else _TILE_M64
    # 每个 CTA 都要扫描 offs，expert 多时沿用按 expert 分配的 grid。
    max_tiles = (a.size(0) + config.bm - 1) // config.bm + experts - 1
    full_tiles = n >= 2048 and n % config.bn == 0 and a.size(1) % config.bk == 0
    if full_tiles and experts <= 64 and max_tiles <= 65_535 and _can_use_tma(a, b):
        return config
    return None


def grouped_k_config(a: torch.Tensor, dc: torch.Tensor, experts: int) -> BlockConfig | None:
    """按平均归约长度为 dB 选择 tile，无须从 GPU 读回各组的行数。"""
    k, n = a.size(1), dc.size(1)
    config = _TILE_M128 if a.size(0) <= 512 * experts else _TILE_M64
    full_tiles = min(k, n) >= 2048 and k % config.bm == 0 and n % config.bn == 0
    if full_tiles and _can_use_tma(a, dc):
        return config
    return None


@tilelang.jit
def grouped_m_kernel(a, b, offs, transpose_b: bool, config: BlockConfig = _TILE_M64):
    M = T.dynamic('M', T.int32)
    E, K, N = T.const('E, K, N')
    BM, BN = config.bm, config.bn
    a: T.Tensor((M, K), T.bfloat16)
    b: T.Tensor((E, N, K) if transpose_b else (E, K, N), T.bfloat16)
    offs: T.Tensor((E,), T.int32)
    c = T.empty((M, N), T.bfloat16)

    # 每个 expert 边界最多多出一个 M tile。每个 CTA 只算一个 tile，
    # 让 TileLang 对最内层的 K 循环做 warp specialization。
    grid_y = T.ceildiv(M, BM) + E - 1
    with T.Kernel(N // BN, grid_y, threads=config.threads) as (bx, by):
        expert = T.alloc_var(T.int32, init=0)
        row = T.alloc_var(T.int32, init=by * BM)
        # 逐个去掉前面 expert 的尾块 padding，得到实际起始行。
        # 例如 BM=64 且首组有 65 行，第二组的首个 tile 从虚拟行 128 回退到 65。
        for i in T.serial(E - 1):
            if row >= offs[i]:
                row -= (row - offs[i]) % BM
                expert += 1

        end = offs[expert]
        if row < end:
            compute_tile(a, b, c, expert, row, end, bx * BN, config, transpose_b, True)

    return c


@tilelang.jit
def grouped_k_kernel(a, dc, offs, config: BlockConfig = _TILE_M64):
    M = T.dynamic('M', T.int32)
    E, K, N = T.const('E, K, N')
    BM, BN, BK, num_stages = config
    a: T.Tensor((M, K), T.bfloat16)
    dc: T.Tensor((M, N), T.bfloat16)
    offs: T.Tensor((E,), T.int32)
    db = T.empty((E, K, N), T.bfloat16)

    grid_x, grid_y = T.ceildiv(K, BM), T.ceildiv(N, BN)
    with T.Kernel(grid_x, grid_y, E, threads=config.threads) as (bx, by, expert):
        a_shared = T.alloc_shared((BK, BM), T.bfloat16)
        dc_shared = T.alloc_shared((BK, BN), T.bfloat16)
        acc = T.alloc_fragment((BM, BN), T.float32)

        start = T.if_then_else(expert > 0, offs[expert - 1], 0)
        end = offs[expert]
        size = end - start
        row, col = bx * BM, by * BN
        T.clear(acc)
        for k in T.Pipelined(size // BK, num_stages=num_stages):
            T.copy(a[start + k * BK, row], a_shared)
            T.copy(dc[start + k * BK, col], dc_shared)
            T.gemm(a_shared, dc_shared, acc, transpose_A=True)

        if size % BK != 0:
            a_tail = T.alloc_shared((BK, BM), T.bfloat16)
            dc_tail = T.alloc_shared((BK, BN), T.bfloat16)
            tail = start + size // BK * BK
            copy_rows(a, a_tail, tail, end, row)
            copy_rows(dc, dc_tail, tail, end, col)
            T.gemm(a_tail, dc_tail, acc, transpose_A=True)

        db_shared = T.alloc_shared((BM, BN), T.bfloat16)
        T.copy(acc, db_shared)
        T.copy(db_shared, db[expert, row, col])

    return db
