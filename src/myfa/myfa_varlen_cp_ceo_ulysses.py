# pyright: reportInvalidTypeForm=false
"""多卡 CP 的单 kernel Ulysses forward，在 CTA 内等待 CE，按 token owner 写回输出。"""

import math

import tilelang as tl
import tilelang.language as T
import torch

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


@tl.jit(
    pass_configs={
        tl.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    },
)
def make_ulysses_kernel(
    tokens: int,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    rank: int,
    world: int,
    groups: int,
    window_size: int | None,
    *,
    single_sequence: bool,
):
    """编译 BF16 packed causal GQA。每个 ready slot 对应 peer 的一组 Q/K/V heads。"""
    assert world > 1 and 0 <= rank < world and tokens > 0 and tokens % world == 0
    assert groups > 0 and kv_heads > 0 and kv_heads % (world * groups) == 0
    assert q_heads > 0 and q_heads % kv_heads == 0 and head_dim == 128
    assert window_size is None or window_size > 0

    dtype = torch.bfloat16
    acc_dtype = torch.float32
    threads = 256
    num_stages = 2
    BLOCK_Q = 128
    BLOCK_K = 128
    scaling = 1.0 / math.sqrt(head_dim)

    N = T.dynamic('N', torch.int32)
    L, S, D = tokens, tokens // world, head_dim
    HQ, HK = q_heads // world, kv_heads // world
    RANK, WORLD, GROUPS, HEADS = rank, world, groups, q_heads
    HC = HQ // GROUPS
    CHECK_V_TAIL = not single_sequence or L % BLOCK_K != 0

    @T.prim_func
    def attention(
        q: T.Tensor((L, HQ, D), dtype),
        k: T.Tensor((L, HK, D), dtype),
        v: T.Tensor((L, HK, D), dtype),
        cu_seqlens: T.Tensor((N,), torch.int32),
        max_seqlen: T.int32,
        flags: T.Tensor((WORLD, 1 + 2 * GROUPS), torch.int32),
        epoch: T.int32,
        out_ptrs: T.Tensor((WORLD,), torch.int64),
    ):
        # 同组的相邻 CTA 共用 KV，先计算较长的 causal prefix。
        with T.Kernel(
            T.ceildiv(max_seqlen, BLOCK_Q) * HC, N - 1, GROUPS, threads=threads, prelude=_WAIT
        ) as (bx, b_i, group):
            q_sh = T.alloc_shared((BLOCK_Q, D), dtype)
            k_sh = T.alloc_shared((BLOCK_K, D), dtype)
            v_sh = T.alloc_shared((BLOCK_K, D), dtype)
            se_frag = T.alloc_fragment((BLOCK_Q,), acc_dtype)

            acc_s_frag = T.alloc_fragment((BLOCK_Q, BLOCK_K), acc_dtype)
            acc_s_cast_frag = T.alloc_fragment((BLOCK_Q, BLOCK_K), dtype)
            m_frag = T.alloc_fragment((BLOCK_Q,), acc_dtype)
            m_prev_frag = T.alloc_fragment((BLOCK_Q,), acc_dtype)
            alpha_frag = T.alloc_fragment((BLOCK_Q,), acc_dtype)
            tmp_sum_frag = T.alloc_fragment((BLOCK_Q,), acc_dtype)
            acc_o_frag = T.alloc_fragment((BLOCK_Q, D), acc_dtype)

            T.fill(m_frag, float('-inf'))
            T.fill(se_frag, 0)
            T.fill(acc_o_frag, 0)

            h_i = group * HC + bx % HC
            kv_h_i = h_i // (HQ // HK)
            q_idx = T.ceildiv(max_seqlen, BLOCK_Q) - 1 - bx // HC
            begin = cu_seqlens[b_i]
            end = cu_seqlens[b_i + 1]
            q_beg = q_idx * BLOCK_Q
            q_end = q_beg + BLOCK_Q
            if begin + q_beg < end:
                if window_size is not None:
                    k_loop_start = T.max(0, (q_beg - window_size + 1) // BLOCK_K)
                else:
                    k_loop_start = 0
                k_loop_end = T.ceildiv(q_end, BLOCK_K)
                loop_range = k_loop_end - k_loop_start

                # 即使越界行会被 mask，物理 tile 仍可能跨 rank。必须在 TMA 前等待。
                for peer in T.unroll(WORLD):
                    if peer != RANK:
                        if (
                            begin + k_loop_start * BLOCK_K < (peer + 1) * S
                            and begin + q_end > peer * S
                        ):
                            T.evaluate(
                                T.call_extern(
                                    'void',
                                    'wait_for_kv',
                                    T.address_of(flags[peer, 1 + group]),
                                    epoch,
                                )
                            )
                T.copy(q[begin + q_beg : begin + q_end, h_i, :], q_sh)

                # 先算对角 tile，避免 SWA 左端 tile 中部分行全部被 mask。
                for k_local in T.Pipelined(loop_range, num_stages=num_stages):
                    k_actual = k_loop_end - 1 - k_local
                    k_beg = k_actual * BLOCK_K
                    k_end = k_beg + BLOCK_K
                    T.copy(k[begin + k_beg : begin + k_end, kv_h_i, :], k_sh)

                    # 在 QK 之后 mask，避免下一条文档的 K 中的 NaN 传入 softmax。
                    T.gemm(
                        q_sh,
                        k_sh,
                        acc_s_frag,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    if window_size is not None:
                        if k_end > q_beg or k_beg < q_end - window_size:
                            for i, j in T.Parallel(BLOCK_Q, BLOCK_K):
                                acc_s_frag[i, j] = T.if_then_else(
                                    (q_beg + i >= k_beg + j)
                                    and (k_beg + j >= q_beg + i - window_size + 1),
                                    acc_s_frag[i, j],
                                    -T.infinity(acc_s_frag.dtype),
                                )
                    elif k_end > q_beg:
                        for i, j in T.Parallel(BLOCK_Q, BLOCK_K):
                            acc_s_frag[i, j] = T.if_then_else(
                                q_beg + i >= k_beg + j,
                                acc_s_frag[i, j],
                                -T.infinity(acc_s_frag.dtype),
                            )

                    # scaling
                    for i, j in T.Parallel(BLOCK_Q, BLOCK_K):
                        acc_s_frag[i, j] = acc_s_frag[i, j] * scaling

                    # fix m
                    T.copy(m_frag, m_prev_frag)
                    T.reduce_max(acc_s_frag, m_frag, dim=1, clear=True)
                    for i in T.Parallel(BLOCK_Q):
                        m_frag[i] = T.max(m_frag[i], m_prev_frag[i])
                    for i in T.Parallel(BLOCK_Q):
                        m_frag[i] = T.if_then_else(
                            m_frag[i] == -T.infinity(acc_dtype),
                            0,
                            m_frag[i],
                        )

                    # alpha
                    for i in T.Parallel(BLOCK_Q):
                        alpha_frag[i] = T.exp(m_prev_frag[i] - m_frag[i])

                    # exp(s)
                    for i, j in T.Parallel(BLOCK_Q, BLOCK_K):
                        acc_s_frag[i, j] = T.exp(acc_s_frag[i, j] - m_frag[i])
                    T.copy(acc_s_frag, acc_s_cast_frag)

                    # l(SE) and fix l
                    T.reduce_sum(acc_s_frag, tmp_sum_frag, dim=1, clear=True)
                    for i in T.Parallel(BLOCK_Q):
                        se_frag[i] = se_frag[i] * alpha_frag[i] + tmp_sum_frag[i]

                    # a = pv
                    for i, j in T.Parallel(BLOCK_Q, D):
                        acc_o_frag[i, j] = alpha_frag[i] * acc_o_frag[i, j]
                    T.copy(v[begin + k_beg : begin + k_end, kv_h_i, :], v_sh)
                    # 显式读写依赖保证先完成 V 的 TMA load，避免跨文档的 0 * NaN。
                    if CHECK_V_TAIL and begin + k_end > end:
                        for i, j in T.Parallel(BLOCK_K, D):
                            v_sh[i, j] = T.if_then_else(begin + k_beg + i < end, v_sh[i, j], 0)
                    T.gemm(acc_s_cast_frag, v_sh, acc_o_frag, policy=T.GemmWarpPolicy.FullRow)

                # o = a / l
                for i, j in T.Parallel(BLOCK_Q, D):
                    acc_o_frag[i, j] = acc_o_frag[i, j] / se_frag[i]

                # 一个 Q tile 可以跨多个 shard，只写入各 owner 对应的有效行。
                for owner in T.serial(
                    (begin + q_beg) // S, T.ceildiv(T.min(begin + q_end, end), S)
                ):
                    out = T.make_tensor_from_addr(out_ptrs[owner], (S, HEADS, D), dtype)
                    for i, j in T.Parallel(BLOCK_Q, D):
                        if begin + q_beg + i < end and (begin + q_beg + i) // S == owner:
                            out[begin + q_beg + i - owner * S, RANK * HQ + h_i, j] = acc_o_frag[
                                i, j
                            ]

    return attention
