"""各架构共用的 grouped GEMM 分块配置和 TileLang macro。"""

from typing import NamedTuple

import tilelang.language as T


class BlockConfig(NamedTuple):
    """沿用 C = A @ B 的 M、K、N。group M 沿 K 归约，group K 沿 M 归约。"""

    bm: int
    bn: int
    bk: int
    num_stages: int
    use_tma: bool = False

    @property
    def threads(self) -> int:
        return 128 if self.bm * self.bn <= 128 * 128 else 256

    @property
    def grouped_k_threads(self) -> int:
        """dB 的输出 tile 为 BK × BN，只计计算线程。"""
        return 128 if self.bk * self.bn <= 128 * 128 else 256


@T.macro
def store_tile(acc, dst, indices, use_tma):
    # 分开传 buffer 和坐标，直接传 dst[indices] 会让 TileLang 额外读取输出。
    if use_tma:
        # TMA 从 shared memory 写回完整 tile。
        out_sh = T.alloc_shared(acc.shape, T.bfloat16)
        T.copy(acc, out_sh)
        T.copy(out_sh, dst[indices])
    else:
        T.copy(acc, dst[indices])


@T.macro
def compute_tile(a, b, c, expert, row, end, col, config, transpose_b):
    BM, BN, BK, num_stages, use_tma = config
    K = a.shape[1]
    a_shared = T.alloc_shared((BM, BK), T.bfloat16)
    b_shared = T.alloc_shared((BN, BK) if transpose_b else (BK, BN), T.bfloat16)
    acc = T.alloc_fragment((BM, BN), T.float32)
    T.clear(acc)
    for k_tile_i in T.Pipelined(T.ceildiv(K, BK), num_stages=num_stages):
        offset = k_tile_i * BK
        b_index = (expert, col, offset) if transpose_b else (expert, offset, col)
        T.copy(a[row, offset], a_shared, disable_tma=not use_tma)
        T.copy(b[b_index], b_shared, disable_tma=not use_tma)
        T.gemm(a_shared, b_shared, acc, transpose_B=transpose_b)

    if end - row >= BM:
        store_tile(acc, c, (row, col), use_tma)
    else:
        for i, j in T.Parallel(BM, BN):
            if row + i < end and col + j < c.shape[1]:
                c[row + i, col + j] = acc[i, j]


@T.macro
def copy_rows(src, tile, start, end, col):
    # 归约时不能读入下一个 expert 的行，尾块超出的部分补零。
    for i, j in T.Parallel(tile.shape[0], tile.shape[1]):
        tile[i, j] = T.if_then_else(start + i < end, src[start + i, col + j], 0)
