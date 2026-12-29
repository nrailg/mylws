# pyright: reportInvalidTypeForm=false

from typing import override

import tilelang
import tilelang.language as T
import torch
from torch.autograd.function import FunctionCtx, once_differentiable

# TileLang grouped GEMM 示例，版权及 MIT 许可见 LICENSE.tilelang。
# https://github.com/tile-ai/tilelang/blob/3f01780f093cc5f6691d106da287a0eeb8e51ad3/examples/grouped_gemm/example_grouped_gemm_bwd.py


# H20 离线 autotune 选出的 (BM, BN, BK, stages)，见 tests/my_gemm/autotune_grouped_mm.py。
# TileLang 0.1.12 在传入候选配置前先生成 TIR，因此两个 Hopper kernel 都需要 config 默认值。
_TILE_M64 = (64, 256, 32, 4)
_TILE_M128 = (128, 256, 32, 4)


@T.macro
def _compute_tile(a, b, c, expert, row, end, col, config, transpose_b, hopper):
    BM, BN, BK, stages = config
    K = a.shape[1]
    a_shared = T.alloc_shared((BM, BK), T.bfloat16)
    b_shared = T.alloc_shared((BN, BK) if transpose_b else (BK, BN), T.bfloat16)
    acc = T.alloc_fragment((BM, BN), T.float32)
    T.clear(acc)
    for k in T.Pipelined(T.ceildiv(K, BK), num_stages=stages):
        T.copy(a[row, k * BK], a_shared)
        if transpose_b:
            T.copy(b[expert, col, k * BK], b_shared)
        else:
            T.copy(b[expert, k * BK, col], b_shared)
        T.gemm(a_shared, b_shared, acc, transpose_B=transpose_b)

    if end - row >= BM:
        if hopper:
            # 通过 shared memory 用 TMA 写回完整 tile。
            c_shared = T.alloc_shared((BM, BN), T.bfloat16)
            T.copy(acc, c_shared)
            T.copy(c_shared, c[row, col])
        else:
            T.copy(acc, c[row, col])
    else:
        for i, j in T.Parallel(BM, BN):
            if row + i < end and col + j < c.shape[1]:
                c[row + i, col + j] = acc[i, j]


@tilelang.jit
def _grouped_m_hopper(a, b, offs, transpose_b: bool, config: tuple = _TILE_M64):
    M = T.dynamic('M', T.int32)
    E, K, N = T.const('E, K, N')
    BM, BN, BK, stages = config
    threads = 128 if BM * BN <= 128 * 128 else 256
    a: T.Tensor((M, K), T.bfloat16)
    b: T.Tensor((E, N, K) if transpose_b else (E, K, N), T.bfloat16)
    offs: T.Tensor((E,), T.int32)
    c = T.empty((M, N), T.bfloat16)

    # 每个 expert 边界最多多出一个 M tile。每个 CTA 只算一个 tile，
    # 让 TileLang 对最内层的 K 循环做 warp specialization。
    grid_y = T.ceildiv(M, BM) + E - 1
    with T.Kernel(N // BN, grid_y, threads=threads) as (bx, by):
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
            _compute_tile(a, b, c, expert, row, end, bx * BN, config, transpose_b, True)

    return c


@tilelang.jit(pass_configs={'tl.disable_tma_lower': True, 'tl.disable_warp_specialized': True})
def _grouped_m_kernel(a, b, offs, block_n: int, transpose_b: bool):
    M = T.dynamic('M', T.int32)
    E, K, N = T.const('E, K, N')
    BM, BN = 128, block_n
    a: T.Tensor((M, K), T.bfloat16)
    b: T.Tensor((E, N, K) if transpose_b else (E, K, N), T.bfloat16)
    offs: T.Tensor((E,), T.int32)
    c = T.empty((M, N), T.bfloat16)

    grid_x = T.ceildiv(N, BN)
    grid_y = T.ceildiv(M, BM * E)
    # 用 int64 检查 grid.y，避免上限乘上 expert 数时溢出。
    assert T.ceildiv(T.cast(M, T.int64), BM * E) <= 65_535, 'grid.y must be <= 65535'
    with T.Kernel(grid_x, grid_y, E, threads=BN) as (b_x, b_y, expert):
        # 同一 expert 内，相邻 CTA 先沿 M 处理同一列的 tile，在 L2 复用权重。
        T.use_swizzle(panel_size=4)
        start = T.if_then_else(expert > 0, offs[expert - 1], 0)
        end = offs[expert]
        col = b_x * BN
        # 每个 expert 按平均 token 数分 CTA，再沿 M 处理分给该 CTA 的其余 tile。
        tiles = T.max(0, T.ceildiv(end - start - b_y * BM, grid_y * BM))
        for tile in T.serial(tiles):
            row = start + (b_y + tile * grid_y) * BM
            _compute_tile(a, b, c, expert, row, end, col, (BM, BN, 64, 2), transpose_b, False)

    return c


@T.macro
def _copy_rows(src, tile, start, end, col):
    # 归约时不能读入下一个 expert 的行，尾块超出的部分补零。
    for i, j in T.Parallel(tile.shape[0], tile.shape[1]):
        tile[i, j] = T.if_then_else(start + i < end, src[start + i, col + j], 0)


@tilelang.jit
def _grouped_k_hopper(a, dc, offs, config: tuple = _TILE_M64):
    M = T.dynamic('M', T.int32)
    E, K, N = T.const('E, K, N')
    BM, BN, BK, stages = config
    threads = 128 if BM * BN <= 128 * 128 else 256
    a: T.Tensor((M, K), T.bfloat16)
    dc: T.Tensor((M, N), T.bfloat16)
    offs: T.Tensor((E,), T.int32)
    db = T.empty((E, K, N), T.bfloat16)

    with T.Kernel(T.ceildiv(K, BM), T.ceildiv(N, BN), E, threads=threads) as (bx, by, expert):
        a_shared = T.alloc_shared((BK, BM), T.bfloat16)
        dc_shared = T.alloc_shared((BK, BN), T.bfloat16)
        acc = T.alloc_fragment((BM, BN), T.float32)

        start = T.if_then_else(expert > 0, offs[expert - 1], 0)
        end = offs[expert]
        size = end - start
        row, col = bx * BM, by * BN
        T.clear(acc)
        for k in T.Pipelined(size // BK, num_stages=stages):
            T.copy(a[start + k * BK, row], a_shared)
            T.copy(dc[start + k * BK, col], dc_shared)
            T.gemm(a_shared, dc_shared, acc, transpose_A=True)

        if size % BK != 0:
            a_tail = T.alloc_shared((BK, BM), T.bfloat16)
            dc_tail = T.alloc_shared((BK, BN), T.bfloat16)
            tail = start + size // BK * BK
            _copy_rows(a, a_tail, tail, end, row)
            _copy_rows(dc, dc_tail, tail, end, col)
            T.gemm(a_tail, dc_tail, acc, transpose_A=True)

        db_shared = T.alloc_shared((BM, BN), T.bfloat16)
        T.copy(acc, db_shared)
        T.copy(db_shared, db[expert, row, col])

    return db


@tilelang.jit(pass_configs={'tl.disable_tma_lower': True, 'tl.disable_warp_specialized': True})
def _grouped_k_kernel(a, dc, offs):
    M = T.dynamic('M', T.int32)
    E, K, N = T.const('E, K, N')
    BM, BN, BK = 128, 128, 32
    a: T.Tensor((M, K), T.bfloat16)
    dc: T.Tensor((M, N), T.bfloat16)
    offs: T.Tensor((E,), T.int32)
    db = T.empty((E, K, N), T.bfloat16)

    with T.Kernel(T.ceildiv(K, BM), T.ceildiv(N, BN), E, threads=128) as (bx, by, expert):
        a_shared = T.alloc_shared((BK, BM), T.bfloat16)
        dc_shared = T.alloc_shared((BK, BN), T.bfloat16)
        acc = T.alloc_fragment((BM, BN), T.float32)

        start = T.if_then_else(expert > 0, offs[expert - 1], 0)
        size = offs[expert] - start
        row, col = bx * BM, by * BN
        T.clear(acc)
        for k in T.Pipelined(T.ceildiv(size, BK), num_stages=2):
            offset = start + k * BK
            _copy_rows(a, a_shared, offset, offs[expert], row)
            _copy_rows(dc, dc_shared, offset, offs[expert], col)
            T.gemm(a_shared, dc_shared, acc, transpose_A=True)

        T.copy(acc, db[expert, row, col])

    return db


def _can_use_tma(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        torch.cuda.get_device_capability(a.device) == (9, 0)
        and a.data_ptr() % 16 == 0
        and b.data_ptr() % 16 == 0
    )


def _grouped_m(
    a: torch.Tensor,
    b: torch.Tensor,
    offs: torch.Tensor,
    *,
    transpose_b: bool = False,
) -> torch.Tensor:
    n = b.size(1 if transpose_b else 2)
    if a.size(0) == 0:
        return a.new_empty((0, n))
    # Hopper 每个 CTA 都要扫描 offs，expert 多时沿用按 expert 分配的 grid。
    experts = offs.numel()
    # 每组行数较少且输出较宽时，用更大的输出 tile。
    config = _TILE_M128 if n >= 4096 and a.size(0) <= 512 * experts else _TILE_M64
    bm, bn, bk, _ = config
    max_tiles = (a.size(0) + bm - 1) // bm + experts - 1
    full_tiles = n >= 2048 and n % bn == 0 and a.size(1) % bk == 0
    with torch.cuda.device(a.device):
        if full_tiles and experts <= 64 and max_tiles <= 65_535 and _can_use_tma(a, b):
            return _grouped_m_hopper(a, b, offs, transpose_b, config)

        block_n = 256 if n >= 2048 else 128
        return _grouped_m_kernel(a, b, offs, block_n, transpose_b)


def _grouped_k(a: torch.Tensor, dc: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    if a.size(0) == 0:
        return a.new_zeros((offs.numel(), a.size(1), dc.size(1)))
    with torch.cuda.device(a.device):
        k, n = a.size(1), dc.size(1)
        # 按平均归约长度选 tile，无须从 GPU 读回各组的行数。
        config = _TILE_M128 if a.size(0) <= 512 * offs.numel() else _TILE_M64
        bm, bn, _, _ = config
        if min(k, n) >= 2048 and k % bm == 0 and n % bn == 0 and _can_use_tma(a, dc):
            return _grouped_k_hopper(a, dc, offs, config)
        return _grouped_k_kernel(a, dc, offs)


class _GroupedMM(torch.autograd.Function):
    @staticmethod
    @override
    def forward(
        ctx: FunctionCtx, a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor
    ) -> torch.Tensor:
        needs_a, needs_b, _ = ctx.needs_input_grad
        ctx.save_for_backward(
            a if needs_b else None,
            b if needs_a else None,
            offs,
        )
        return _grouped_m(a, b, offs)

    @staticmethod
    @override
    @once_differentiable
    def backward(
        ctx: FunctionCtx, dc: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        # md $$C_e = A_e B_e$$
        # md $$\nabla_{A_e} = \nabla_{C_e} B_e^\top$$
        # md $$\nabla_{B_e} = A_e^\top \nabla_{C_e}$$
        a, b, offs = ctx.saved_tensors
        dc = dc.contiguous()
        da = None
        if ctx.needs_input_grad[0]:
            da = _grouped_m(dc, b, offs, transpose_b=True)
        db = _grouped_k(a, dc, offs) if ctx.needs_input_grad[1] else None
        return da, db, None


def my_grouped_mm(mat_a: torch.Tensor, mat_b: torch.Tensor, *, offs: torch.Tensor) -> torch.Tensor:
    """按 offs 的单调累计结束位置分组相乘，最后一项须等于 mat_a 的行数。"""
    assert mat_a.is_cuda and mat_a.device == mat_b.device == offs.device
    assert mat_a.dtype == mat_b.dtype == torch.bfloat16
    assert mat_a.ndim == 2 and mat_b.ndim == 3
    assert mat_b.is_contiguous(), 'mat_b must be contiguous'
    assert offs.dtype == torch.int32 and offs.ndim == 1 and offs.is_contiguous()
    k = mat_a.size(1)
    experts, weight_k, n = mat_b.shape
    assert experts == offs.numel() and experts > 0
    assert k == weight_k and min(k, n) > 0
    return _GroupedMM.apply(mat_a.contiguous(), mat_b, offs)
