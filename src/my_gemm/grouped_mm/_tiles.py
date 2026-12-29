"""Group M 和 Group K 的 Hopper 与通用 kernel 共用的 TileLang macro。"""

import tilelang.language as T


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


@T.macro
def _copy_rows(src, tile, start, end, col):
    # 归约时不能读入下一个 expert 的行，尾块超出的部分补零。
    for i, j in T.Parallel(tile.shape[0], tile.shape[1]):
        tile[i, j] = T.if_then_else(start + i < end, src[start + i, col + j], 0)
