# pyright: reportInvalidTypeForm=false

from typing import override

import tilelang
import tilelang.language as T
import torch
from torch.autograd.function import FunctionCtx, once_differentiable


# TileLang grouped GEMM 示例，版权及 MIT 许可见 LICENSE.tilelang。
# https://github.com/tile-ai/tilelang/blob/3f01780f093cc5f6691d106da287a0eeb8e51ad3/examples/grouped_gemm/example_grouped_gemm_bwd.py

@tilelang.jit(pass_configs={"tl.disable_tma_lower": True, "tl.disable_warp_specialized": True})
def _grouped_m_kernel(a, b, offs, block_n: int, transpose_b: bool):
    M = T.dynamic("M", T.int32)
    E, K, N = T.const("E, K, N")
    BM, BN, BK = 128, block_n, 64
    a: T.Tensor((M, K), T.bfloat16)
    b: T.Tensor((E, N, K) if transpose_b else (E, K, N), T.bfloat16)
    offs: T.Tensor((E,), T.int32)
    c = T.empty((M, N), T.bfloat16)

    grid_x = T.ceildiv(N, BN)
    grid_y = T.ceildiv(M, BM * E)
    # 用 int64 检查 grid.y，避免上限乘上 expert 数时溢出。
    assert T.ceildiv(T.cast(M, T.int64), BM * E) <= 65_535, "grid.y must be <= 65535"
    with T.Kernel(grid_x, grid_y, E, threads=BN) as (b_x, b_y, expert):
        # 同一 expert 内，相邻 CTA 先沿 M 处理同一列的 tile，在 L2 复用权重。
        T.use_swizzle(panel_size=4)
        a_shared = T.alloc_shared((BM, BK), T.bfloat16)
        b_shared = T.alloc_shared((BN, BK) if transpose_b else (BK, BN), T.bfloat16)
        acc = T.alloc_fragment((BM, BN), T.float32)

        start = T.if_then_else(expert > 0, offs[expert - 1], 0)
        end = offs[expert]
        col = b_x * BN
        # 每个 expert 按平均 token 数分 CTA，再沿 M 处理分给该 CTA 的其余 tile。
        tiles = T.max(0, T.ceildiv(end - start - b_y * BM, grid_y * BM))
        for tile in T.serial(tiles):
            row = start + (b_y + tile * grid_y) * BM
            T.clear(acc)
            for k in T.Pipelined(T.ceildiv(K, BK), num_stages=2):
                T.copy(a[row, k * BK], a_shared)
                if transpose_b:
                    T.copy(b[expert, col, k * BK], b_shared)
                else:
                    T.copy(b[expert, k * BK, col], b_shared)
                T.gemm(a_shared, b_shared, acc, transpose_B=transpose_b)

            if end - row >= BM:
                T.copy(acc, c[row, col])
            else:
                for i, j in T.Parallel(BM, BN):
                    if row + i < end:
                        c[row + i, col + j] = acc[i, j]

    return c


@tilelang.jit(pass_configs={"tl.disable_tma_lower": True, "tl.disable_warp_specialized": True})
def _grouped_k_kernel(a, dc, offs):
    M = T.dynamic("M", T.int32)
    E, K, N = T.const("E, K, N")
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
            offset = k * BK
            # 归约尾块在 expert 边界补零。
            for i, j in T.Parallel(BK, BM):
                a_shared[i, j] = T.if_then_else(
                    offset + i < size, a[start + offset + i, row + j], 0
                )
            for i, j in T.Parallel(BK, BN):
                dc_shared[i, j] = T.if_then_else(
                    offset + i < size, dc[start + offset + i, col + j], 0
                )
            T.gemm(a_shared, dc_shared, acc, transpose_A=True)

        T.copy(acc, db[expert, row, col])

    return db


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
    # 小 N 用 128 列 tile，保留更多 CTA。
    block_n = 256 if n >= 2048 else 128
    with torch.cuda.device(a.device):
        return _grouped_m_kernel(a, b, offs, block_n, transpose_b)


def _grouped_k(a: torch.Tensor, dc: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    if a.size(0) == 0:
        return a.new_zeros((offs.numel(), a.size(1), dc.size(1)))
    with torch.cuda.device(a.device):
        return _grouped_k_kernel(a, dc, offs)


class _GroupedMM(torch.autograd.Function):
    @staticmethod
    @override
    def forward(
        ctx: FunctionCtx, a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor
    ) -> torch.Tensor:
        needs_a, needs_b, _ = ctx.needs_input_grad
        # 保留 forward 时的 offs，供 backward 复用同一组 expert 边界。
        ctx.save_for_backward(
            a if needs_b else None,
            b if needs_a else None,
            offs.clone() if needs_a or needs_b else None,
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
    assert mat_b.is_contiguous(), "mat_b must be contiguous"
    assert offs.dtype == torch.int32 and offs.ndim == 1 and offs.is_contiguous()
    k = mat_a.size(1)
    experts, weight_k, n = mat_b.shape
    assert experts == offs.numel() and experts > 0
    assert k == weight_k and min(k, n) > 0
    return _GroupedMM.apply(mat_a.contiguous(), mat_b, offs)
