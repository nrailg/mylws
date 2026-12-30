# pyright: reportInvalidTypeForm=false

from typing import override

import tilelang
import tilelang.language as T
import torch
from torch.autograd.function import FunctionCtx, once_differentiable

from . import hopper
from .tile_ops import BlockConfig, compute_tile, copy_rows, store_tile

_GENERIC_PASSES = {'tl.disable_warp_specialized': True}
# TileLang 0.1.12 在传入 autotune 候选前先生成 TIR，两个 kernel 都用通用配置作为默认值。
_GROUPED_M_N128_CFG = BlockConfig(bm=128, bn=128, bk=64, num_stages=2)
_GROUPED_M_N256_CFG = BlockConfig(bm=128, bn=256, bk=64, num_stages=2)
_GROUPED_K_CFG = BlockConfig(bm=32, bn=128, bk=128, num_stages=2)


@tilelang.jit
def _grouped_m_kernel(a, b, offs, transpose_b: bool, config: BlockConfig = _GROUPED_M_N128_CFG):
    M = T.dynamic('M', T.int32)
    E, K, N = T.const('E, K, N')
    BM, BN = config.bm, config.bn
    a: T.Tensor((M, K), T.bfloat16)
    b: T.Tensor((E, N, K) if transpose_b else (E, K, N), T.bfloat16)
    offs: T.Tensor((E,), T.int32)
    c = T.empty((M, N), T.bfloat16)

    if config.use_tma:
        hopper.grouped_m(a, b, offs, c, transpose_b, config)
        return c

    T.annotate_pass_configs(_GENERIC_PASSES)
    grid_x = T.ceildiv(N, BN)
    grid_y = T.ceildiv(M, BM * E)
    # 用 int64 检查 grid.y，避免上限乘上 expert 数时溢出。
    assert T.ceildiv(T.cast(M, T.int64), BM * E) <= 65_535, 'grid.y must be <= 65535'
    with T.Kernel(grid_x, grid_y, E, threads=config.threads) as (b_x, b_y, expert):
        # 同一 expert 内，相邻 CTA 先沿 M 处理同一列的 tile，在 L2 复用权重。
        T.use_swizzle(panel_size=4)
        start = T.if_then_else(expert > 0, offs[expert - 1], 0)
        end = offs[expert]
        col = b_x * BN
        # 每个 expert 按平均 token 数分 CTA，再沿 M 处理分给该 CTA 的其余 tile。
        num_m_tiles = T.max(0, T.ceildiv(end - start - b_y * BM, grid_y * BM))
        for m_tile_i in T.serial(num_m_tiles):
            row = start + (b_y + m_tile_i * grid_y) * BM
            compute_tile(a, b, c, expert, row, end, col, config, transpose_b)
    return c


@tilelang.jit
def _grouped_k_kernel(a, dc, offs, config: BlockConfig = _GROUPED_K_CFG):
    M = T.dynamic('M', T.int32)
    E, K, N = T.const('E, K, N')
    BM, BN, BK, num_stages, use_tma = config
    a: T.Tensor((M, K), T.bfloat16)
    dc: T.Tensor((M, N), T.bfloat16)
    offs: T.Tensor((E,), T.int32)
    db = T.empty((E, K, N), T.bfloat16)

    if not use_tma:
        T.annotate_pass_configs(_GENERIC_PASSES)
    grid_x, grid_y = T.ceildiv(K, BK), T.ceildiv(N, BN)
    with T.Kernel(grid_x, grid_y, E, threads=config.grouped_k_threads) as (bx, by, expert):
        a_shared = T.alloc_shared((BM, BK), T.bfloat16)
        dc_shared = T.alloc_shared((BM, BN), T.bfloat16)
        acc = T.alloc_fragment((BK, BN), T.float32)

        start = T.if_then_else(expert > 0, offs[expert - 1], 0)
        end = offs[expert]
        size = end - start
        row, col = bx * BK, by * BN
        T.clear(acc)

        # TMA 只搬完整的归约块，通用路径逐块检查 expert 边界。
        num_m_tiles = size // BM if use_tma else T.ceildiv(size, BM)
        for m_tile_i in T.Pipelined(num_m_tiles, num_stages=num_stages):
            offset = start + m_tile_i * BM
            if use_tma:
                T.copy(a[offset, row], a_shared)
                T.copy(dc[offset, col], dc_shared)
            else:
                copy_rows(a, a_shared, offset, end, row)
                copy_rows(dc, dc_shared, offset, end, col)
            T.gemm(a_shared, dc_shared, acc, transpose_A=True)

        if use_tma and size % BM != 0:
            tail = start + num_m_tiles * BM
            hopper.grouped_k_tail(a, dc, acc, tail, end, row, col, BM)
        store_tile(acc, db, (expert, row, col), use_tma)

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
    with torch.cuda.device(a.device):
        generic_config = _GROUPED_M_N256_CFG if n >= 2048 else _GROUPED_M_N128_CFG
        config = hopper.grouped_m_config(a, b, n) or generic_config
        return _grouped_m_kernel(a, b, offs, transpose_b, config)


def _grouped_k(
    a: torch.Tensor, dc: torch.Tensor, offs: torch.Tensor, *, persistent: bool = False
) -> torch.Tensor:
    if a.size(0) == 0:
        return a.new_zeros((offs.numel(), a.size(1), dc.size(1)))
    with torch.cuda.device(a.device):
        config = hopper.grouped_k_config(a, dc, offs.numel(), persistent=persistent)
        if persistent:
            assert config is not None, 'persistent group K requires a supported Hopper shape'
            num_sms = torch.cuda.get_device_properties(a.device).multi_processor_count
            return hopper.persistent_grouped_k(a, dc, offs, config, num_sms)
        return _grouped_k_kernel(a, dc, offs, config or _GROUPED_K_CFG)


def _aligned_contiguous(x: torch.Tensor) -> torch.Tensor:
    # 连续切片也可能有 storage offset。通用 kernel 的向量访存和 TMA 都要求地址对齐。
    assert x.data_ptr() % 16 == 0, 'expected a 16-byte aligned tensor'
    return x.contiguous()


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
        dc = _aligned_contiguous(dc)
        da = None
        if ctx.needs_input_grad[0]:
            da = _grouped_m(dc, b, offs, transpose_b=True)
        db = None
        if ctx.needs_input_grad[1]:
            db = _grouped_k(a, dc, offs)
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
    if mat_a.size(0) > 0:
        mat_a = _aligned_contiguous(mat_a)
        mat_b = _aligned_contiguous(mat_b)
    return _GroupedMM.apply(mat_a, mat_b, offs)
