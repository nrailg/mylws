# pyright: reportInvalidTypeForm=false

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
    RANK,
    WORLD,
    GROUPS,
    S,
    HQ,
    HK,
    D,
    scaling=1.0,
    window_size=None,
    dtype=torch.bfloat16,
    acc_dtype=torch.float32,
    threads=128,
    num_stages=3,
    BLOCK_Q=64,
    BLOCK_K=64,
):
    assert D == tl.math.next_power_of_2(D)
    assert BLOCK_Q == BLOCK_K  # Q tile 的末端同时覆盖物理 KV 读区间。
    is_causal = True
    groups = HQ // HK
    B = T.dynamic('B', torch.int32)
    LQ = T.dynamic('LQ', torch.int32)
    LK = T.dynamic('LK', torch.int32)

    @T.prim_func
    def attention(
        q: T.Tensor((LQ, HQ, D), dtype),
        k: T.Tensor((LK, HK, D), dtype),
        v: T.Tensor((LK, HK, D), dtype),
        cu_seqlens_q: T.Tensor((B + 1,), torch.int32),
        cu_seqlens_k: T.Tensor((B + 1,), torch.int32),
        max_seqlen: T.int32,
        flags: T.Tensor((WORLD, 1 + 2 * GROUPS), torch.int32),
        epoch: T.int32,
        out_ptrs: T.Tensor((WORLD,), torch.int64),
    ):
        with T.Kernel(B, HQ, T.ceildiv(max_seqlen, BLOCK_Q), threads=threads, prelude=_WAIT) as (
            b_i,
            h_i,
            q_idx,
        ):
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

            kv_h_i = h_i // groups

            q_beg = q_idx * BLOCK_Q
            q_beg_abs = cu_seqlens_q[b_i] + q_idx * BLOCK_Q
            q_end_abs = q_beg_abs + BLOCK_Q

            lq = cu_seqlens_q[b_i + 1] - cu_seqlens_q[b_i]
            lk = cu_seqlens_k[b_i + 1] - cu_seqlens_k[b_i]
            q_offset = lk - lq

            if is_causal:
                if window_size is not None:
                    k_loop_start = T.max(0, (q_offset + q_beg - window_size + 1) // BLOCK_K)
                else:
                    k_loop_start = 0
                k_loop_end = T.min(
                    T.ceildiv(q_offset + q_beg + BLOCK_Q, BLOCK_K),
                    T.ceildiv(lk, BLOCK_K),
                )
            else:
                k_loop_start = 0
                k_loop_end = T.ceildiv(lk, BLOCK_K)
            loop_range = T.max(0, k_loop_end - k_loop_start)

            # Self-attention 的 Q 和 KV 共用文档边界。等待物理 tile 覆盖的 peer，包括尾块。
            group = h_i // (HQ // GROUPS)
            read_begin = cu_seqlens_k[b_i] + k_loop_start * BLOCK_K
            for peer in T.unroll(WORLD):
                if peer != RANK:
                    if read_begin < (peer + 1) * S and q_end_abs > peer * S:
                        T.evaluate(
                            T.call_extern(
                                'void',
                                'wait_for_kv',
                                T.address_of(flags[peer, 1 + group]),
                                epoch,
                            )
                        )
            T.copy(q[q_beg_abs:q_end_abs, h_i, :], q_sh)

            for k_local in T.Pipelined(loop_range, num_stages=num_stages):
                k_actual = k_local + k_loop_start
                k_beg = k_actual * BLOCK_K
                k_beg_abs = cu_seqlens_k[b_i] + k_beg
                k_end_abs = k_beg_abs + BLOCK_K
                T.copy(k[k_beg_abs:k_end_abs, kv_h_i, :], k_sh)

                # 尾块可能读到下一篇文档，mask 无法隔离 NaN。
                if k_beg + BLOCK_K > lk:
                    for i, j in T.Parallel(BLOCK_K, D):
                        k_sh[i, j] = T.if_then_else(k_beg + i < lk, k_sh[i, j], 0)

                # mask
                if is_causal:
                    if window_size is not None:
                        for i, j in T.Parallel(BLOCK_Q, BLOCK_K):
                            acc_s_frag[i, j] = T.if_then_else(
                                (k_beg + j < lk)
                                and (q_beg + i < lq)
                                and (q_beg + i + q_offset >= k_beg + j)
                                and (k_beg + j >= q_beg + i + q_offset - window_size + 1),
                                0.0,
                                -T.infinity(acc_s_frag.dtype),
                            )
                    else:
                        for i, j in T.Parallel(BLOCK_Q, BLOCK_K):
                            acc_s_frag[i, j] = T.if_then_else(
                                (k_beg + j < lk)
                                and (q_beg + i < lq)
                                and (q_beg + i + q_offset >= k_beg + j),
                                0.0,
                                -T.infinity(acc_s_frag.dtype),
                            )
                else:
                    for i, j in T.Parallel(BLOCK_Q, BLOCK_K):
                        acc_s_frag[i, j] = T.if_then_else(
                            (k_beg + j < lk) and (q_beg + i < lq),
                            0.0,
                            -T.infinity(acc_s_frag.dtype),
                        )

                # s = qk^T
                T.gemm(q_sh, k_sh, acc_s_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                T.copy(v[k_beg_abs:k_end_abs, kv_h_i, :], v_sh)

                if k_beg + BLOCK_K > lk:
                    for i, j in T.Parallel(BLOCK_K, D):
                        v_sh[i, j] = T.if_then_else(k_beg + i < lk, v_sh[i, j], 0)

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
                        -3.4e38,  # SWA 首块全被 mask 时，不能用 0 压低后续负 logits。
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
                T.gemm(acc_s_cast_frag, v_sh, acc_o_frag, policy=T.GemmWarpPolicy.FullRow)

            # o = a / l
            for i, j in T.Parallel(BLOCK_Q, D):
                acc_o_frag[i, j] = acc_o_frag[i, j] / se_frag[i]

            # 一个 Q tile 可能跨多个 owner，直接写各 rank 的局部行。
            end = T.min(q_end_abs, cu_seqlens_q[b_i + 1])
            for owner in T.serial(q_beg_abs // S, T.ceildiv(end, S)):
                o = T.make_tensor_from_addr(out_ptrs[owner], (S, WORLD * HQ, D), dtype)
                for i, j in T.Parallel(BLOCK_Q, D):
                    if q_beg + i < lq and (q_beg_abs + i) // S == owner:
                        o[q_beg_abs + i - owner * S, RANK * HQ + h_i, j] = acc_o_frag[i, j]

    return attention
