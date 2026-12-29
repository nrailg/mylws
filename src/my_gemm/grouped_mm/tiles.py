"""各架构共用的 grouped GEMM 分块配置和 TileLang macro。"""

from typing import NamedTuple

import tilelang.language as T


class BlockConfig(NamedTuple):
    """bm 和 bn 是输出 tile 的尺寸，bk 是每轮归约的长度。"""

    bm: int
    bn: int
    bk: int
    num_stages: int

    @property
    def threads(self) -> int:
        return 128 if self.bm * self.bn <= 128 * 128 else 256


@T.macro
def compute_tile(a, b, c, expert, row, end, col, config, transpose_b, use_tma_store):
    BM, BN, BK, num_stages = config
    K = a.shape[1]
    a_shared = T.alloc_shared((BM, BK), T.bfloat16)
    b_shared = T.alloc_shared((BN, BK) if transpose_b else (BK, BN), T.bfloat16)
    acc = T.alloc_fragment((BM, BN), T.float32)
    T.clear(acc)
    for k in T.Pipelined(T.ceildiv(K, BK), num_stages=num_stages):
        T.copy(a[row, k * BK], a_shared)
        if transpose_b:
            T.copy(b[expert, col, k * BK], b_shared)
        else:
            T.copy(b[expert, k * BK, col], b_shared)
        T.gemm(a_shared, b_shared, acc, transpose_B=transpose_b)

    if end - row >= BM:
        if use_tma_store:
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


@T.macro
def copy_rows(src, tile, start, end, col):
    # 归约时不能读入下一个 expert 的行，尾块超出的部分补零。
    for i, j in T.Parallel(tile.shape[0], tile.shape[1]):
        tile[i, j] = T.if_then_else(start + i < end, src[start + i, col + j], 0)
