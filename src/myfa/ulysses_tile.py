# pyright: reportInvalidTypeForm=false
"""CP2 的单 kernel Ulysses forward，在 CTA 内等待 CE，按 token owner 写回输出。"""

import math
from functools import lru_cache

import tilelang
import tilelang.language as T

_WAIT = """
__device__ __forceinline__ void wait_for_kv(const int* ready, int epoch) {
  // TileLang may assign this loop to a subset of the CTA's warps.
  int observed;
  do {
    asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(observed) : "l"(ready) : "memory");
  } while (observed < epoch);
  asm volatile("fence.proxy.async.global;" ::: "memory");
}
"""


@lru_cache(maxsize=None)
def make_ulysses_kernel(
    tokens: int,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    rank: int,
    groups: int,
    window_size: int | None,
    *,
    single_sequence: bool,
) -> tilelang.JITKernel:
    """编译 BF16 packed causal GQA。每个 ready slot 对应 peer 的一组 Q/K/V heads。"""
    assert rank in (0, 1) and tokens > 0 and tokens % 2 == 0
    assert groups > 0 and kv_heads > 0 and kv_heads % (2 * groups) == 0
    assert q_heads > 0 and q_heads % kv_heads == 0 and head_dim == 128
    assert window_size is None or window_size > 0

    N = T.dynamic('N', T.int32)
    L, S, D = tokens, tokens // 2, head_dim
    HQ, HK = q_heads // 2, kv_heads // 2
    RANK, GROUPS, HEADS = rank, groups, q_heads
    HC = HQ // GROUPS
    BLOCK = 128
    CHECK_V_TAIL = not single_sequence or L % BLOCK != 0
    WINDOW = tokens if window_size is None else window_size
    SCALE = math.log2(math.e) / math.sqrt(D)

    @T.prim_func
    def attention(
        q: T.Tensor((L, HQ, D), 'bfloat16'),
        k: T.Tensor((L, HK, D), 'bfloat16'),
        v: T.Tensor((L, HK, D), 'bfloat16'),
        cu_seqlens: T.Tensor((N,), 'int32'),
        max_seqlen: T.int32,
        ready: T.Tensor((GROUPS,), 'int32'),
        epoch: T.int32,
        local_out: T.Tensor((S, HEADS, D), 'bfloat16'),
        peer_out: T.Tensor((S, HEADS, D), 'bfloat16'),
    ):
        # 同组的相邻 CTA 共用 KV，先计算较长的 causal prefix。
        with T.Kernel(
            T.ceildiv(max_seqlen, BLOCK) * HC, N - 1, GROUPS, threads=256, prelude=_WAIT
        ) as (bx, batch, group):
            q_sh = T.alloc_shared((BLOCK, D), 'bfloat16')
            k_sh = T.alloc_shared((BLOCK, D), 'bfloat16')
            v_sh = T.alloc_shared((BLOCK, D), 'bfloat16')
            score_frag = T.alloc_fragment((BLOCK, BLOCK), 'float32')
            p_frag = T.alloc_fragment((BLOCK, BLOCK), 'bfloat16')
            acc_o_frag = T.alloc_fragment((BLOCK, D), 'float32')
            row_max_frag = T.alloc_fragment((BLOCK,), 'float32')
            prev_max_frag = T.alloc_fragment((BLOCK,), 'float32')
            alpha_frag = T.alloc_fragment((BLOCK,), 'float32')
            row_sum_frag = T.alloc_fragment((BLOCK,), 'float32')
            part_sum_frag = T.alloc_fragment((BLOCK,), 'float32')

            begin = cu_seqlens[batch]
            end = cu_seqlens[batch + 1]
            q_block = T.ceildiv(max_seqlen, BLOCK) - 1 - bx // HC
            q_start = begin + q_block * BLOCK
            head = group * HC + bx % HC
            kv_head = head // (HQ // HK)
            if q_start < end:
                first = T.max(0, (q_block * BLOCK - WINDOW + 1) // BLOCK)
                # Q 和最后一个 KV tile 的物理右边界相同。即使越界行会被 mask，
                # tile load 仍可能跨过本 rank 的边界，须先 acquire 再发起 TMA。
                needs_peer = q_start + BLOCK > S if RANK == 0 else begin + first * BLOCK < S
                if needs_peer:
                    T.evaluate(
                        T.call_extern('void', 'wait_for_kv', T.address_of(ready[group]), epoch)
                    )

                T.copy(q[q_start : q_start + BLOCK, head, :], q_sh)
                T.clear(acc_o_frag)
                T.clear(row_sum_frag)
                T.fill(row_max_frag, -T.infinity('float32'))
                # SWA 左端 tile 的某些行可能全部被 mask。先算对角 tile，
                # 确保每个有效行的 online softmax 从有限的 row_max_frag 开始。
                for step in T.Pipelined(q_block - first + 1, num_stages=2):
                    block = q_block - step
                    k_start = begin + block * BLOCK
                    T.copy(k[k_start : k_start + BLOCK, kv_head, :], k_sh)
                    T.copy(v[k_start : k_start + BLOCK, kv_head, :], v_sh)
                    # 单条、对齐的序列没有尾块。其余情况用显式读写依赖保证先完成
                    # V 的 TMA load，再清零下一条序列的行，避免 0 * NaN 污染 P @ V。
                    if CHECK_V_TAIL and k_start + BLOCK > end:
                        for i, j in T.Parallel(BLOCK, D):
                            v_sh[i, j] = T.if_then_else(k_start + i < end, v_sh[i, j], 0)
                    T.gemm(
                        q_sh,
                        k_sh,
                        score_frag,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )

                    # 对有效 Q 行，causal mask 同时排除了当前序列末尾的无效 K 列。
                    if block == q_block or k_start < q_start + BLOCK - WINDOW:
                        for i, j in T.Parallel(BLOCK, BLOCK):
                            distance = q_start + i - k_start - j
                            score_frag[i, j] = T.if_then_else(
                                (distance >= 0) and (distance < WINDOW),
                                score_frag[i, j],
                                -T.infinity('float32'),
                            )

                    T.copy(row_max_frag, prev_max_frag)
                    T.reduce_max(score_frag, row_max_frag, dim=1, clear=False)
                    for i in T.Parallel(BLOCK):
                        alpha_frag[i] = T.exp2((prev_max_frag[i] - row_max_frag[i]) * SCALE)
                    for i, j in T.Parallel(BLOCK, BLOCK):
                        score_frag[i, j] = T.exp2((score_frag[i, j] - row_max_frag[i]) * SCALE)
                    T.reduce_sum(score_frag, part_sum_frag, dim=1)
                    T.copy(score_frag, p_frag)
                    for i in T.Parallel(BLOCK):
                        row_sum_frag[i] = row_sum_frag[i] * alpha_frag[i] + part_sum_frag[i]
                    for i, j in T.Parallel(BLOCK, D):
                        acc_o_frag[i, j] *= alpha_frag[i]
                    T.gemm(p_frag, v_sh, acc_o_frag, policy=T.GemmWarpPolicy.FullRow)

                # 文档边界不要求 tile 对齐，跨 shard 的同一个 tile 也要分行写回。
                for i, j in T.Parallel(BLOCK, D):
                    if q_start + i < end:
                        if (q_start + i) // S == RANK:
                            local_out[q_start + i - RANK * S, RANK * HQ + head, j] = (
                                acc_o_frag[i, j] / row_sum_frag[i]
                            )
                        else:
                            peer_out[q_start + i - (1 - RANK) * S, RANK * HQ + head, j] = (
                                acc_o_frag[i, j] / row_sum_frag[i]
                            )

    return tilelang.compile(
        attention, pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}
    )
