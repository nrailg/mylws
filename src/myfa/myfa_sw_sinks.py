# pyright: reportInvalidTypeForm=false

import math

import tilelang as tl
import tilelang.language as T
import torch

# ---------------------------------------------------------------------------
# TileLang kernels  (BSHD layout: Q/K/V/O are [B, S, H, D])
# ---------------------------------------------------------------------------


@tl.jit(
    out_idx=[-2, -1],
    pass_configs={
        tl.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    },
)
def myfa_sw_sinks_fwd(
    HQ,
    HK,
    D,
    scaling=1.0,
    is_causal=True,
    window_size=None,
    has_sinks=True,
    has_q_offsets=False,
    dtype=torch.bfloat16,
    acc_dtype=torch.float32,
    threads=128,
    num_stages=2,
    BLOCK_Q=64,
    BLOCK_K=64,
):
    assert D == tl.math.next_power_of_2(D)
    if window_size is not None:
        assert is_causal, 'non-causal + sliding window is not supported'
        assert window_size % BLOCK_K == 0
    groups = HQ // HK
    B = T.dynamic('B', torch.int32)
    LQ = T.dynamic('LQ', torch.int32)
    LK = T.dynamic('LK', torch.int32)

    @T.prim_func
    def kernel(
        q: T.Tensor((B, LQ, HQ, D), dtype),
        k: T.Tensor((B, LK, HK, D), dtype),
        v: T.Tensor((B, LK, HK, D), dtype),
        sinks: T.Tensor((HQ,), dtype),
        q_offsets: T.Tensor((B,), torch.int32),
        o: T.Tensor((B, LQ, HQ, D), dtype),
        lse: T.Tensor((B, HQ, LQ), acc_dtype),
    ):
        with T.Kernel(B, HQ, T.ceildiv(LQ, BLOCK_Q), threads=threads) as (b_i, h_i, q_idx):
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
            if has_sinks:
                sinks_frag = T.alloc_fragment((BLOCK_Q,), dtype)
                for i in T.Parallel(BLOCK_Q):
                    sinks_frag[i] = sinks[h_i]
            kv_h_i = h_i // groups

            q_beg = q_idx * BLOCK_Q
            q_end = q_beg + BLOCK_Q
            T.copy(q[b_i, q_beg:q_end, h_i, :], q_sh)
            if has_q_offsets:
                q_offset = q_offsets[b_i]
            else:
                q_offset = LK - LQ

            if is_causal:
                if window_size is not None:
                    k_loop_start = T.max(0, (q_offset + q_beg - window_size + 1) // BLOCK_K)
                else:
                    k_loop_start = 0
                k_loop_end = T.min(T.ceildiv(q_offset + q_end, BLOCK_K), T.ceildiv(LK, BLOCK_K))
            else:
                k_loop_start = 0
                k_loop_end = T.ceildiv(LK, BLOCK_K)
            loop_range = k_loop_end - k_loop_start

            for k_local in T.Pipelined(loop_range, num_stages=num_stages):
                k_actual = k_local + k_loop_start
                k_beg = k_actual * BLOCK_K
                k_end = k_beg + BLOCK_K
                T.copy(k[b_i, k_beg:k_end, kv_h_i, :], k_sh)

                # mask
                if is_causal:
                    if window_size is not None:
                        for i, j in T.Parallel(BLOCK_Q, BLOCK_K):
                            acc_s_frag[i, j] = T.if_then_else(
                                (k_beg + j < LK)
                                and (q_beg + i < LQ)
                                and (q_beg + i + q_offset >= k_beg + j)
                                and (k_beg + j >= q_beg + i + q_offset - window_size + 1),
                                0.0,
                                -T.infinity(acc_s_frag.dtype),
                            )
                    else:
                        for i, j in T.Parallel(BLOCK_Q, BLOCK_K):
                            acc_s_frag[i, j] = T.if_then_else(
                                (k_beg + j < LK)
                                and (q_beg + i < LQ)
                                and (q_beg + i + q_offset >= k_beg + j),
                                0.0,
                                -T.infinity(acc_s_frag.dtype),
                            )
                else:
                    for i, j in T.Parallel(BLOCK_Q, BLOCK_K):
                        acc_s_frag[i, j] = T.if_then_else(
                            (k_beg + j < LK) and (q_beg + i < LQ),
                            0.0,
                            -T.infinity(acc_s_frag.dtype),
                        )

                # s = qk^T
                T.gemm(q_sh, k_sh, acc_s_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)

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
                T.copy(v[b_i, k_beg:k_end, kv_h_i, :], v_sh)
                T.gemm(acc_s_cast_frag, v_sh, acc_o_frag, policy=T.GemmWarpPolicy.FullRow)

            if has_sinks:
                for i in T.Parallel(BLOCK_Q):
                    se_frag[i] += T.exp(sinks_frag[i] - m_frag[i])

            # o = a / l
            for i, j in T.Parallel(BLOCK_Q, D):
                acc_o_frag[i, j] = acc_o_frag[i, j] / se_frag[i]
            T.copy(acc_o_frag, o[b_i, q_beg:q_end, h_i, :])

            # lse
            for i in T.Parallel(BLOCK_Q):
                se_frag[i] = m_frag[i] + T.log(se_frag[i])
            T.copy(se_frag, lse[b_i, h_i, q_beg:q_end])

    return kernel


@tl.jit(
    out_idx=[-1],
    pass_configs={
        tl.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    },
)
def myfa_sw_sinks_bwd_pre(
    HQ,
    D,
    dtype=torch.bfloat16,
    acc_dtype=torch.float32,
    threads=128,
    BLOCK_Q=64,
):
    assert D == tl.math.next_power_of_2(D)
    B = T.dynamic('B', torch.int32)
    LQ = T.dynamic('LQ', torch.int32)

    @T.prim_func
    def kernel(
        o: T.Tensor((B, LQ, HQ, D), dtype),
        d_o: T.Tensor((B, LQ, HQ, D), dtype),
        delta: T.Tensor((B, HQ, LQ), acc_dtype),
    ):
        with T.Kernel(B, HQ, T.ceildiv(LQ, BLOCK_Q), threads=threads) as (b_i, h_i, q_idx):
            o_frag = T.alloc_fragment((BLOCK_Q, D), dtype)
            d_o_frag = T.alloc_fragment((BLOCK_Q, D), dtype)
            acc_frag = T.alloc_fragment((BLOCK_Q, D), acc_dtype)
            delta_frag = T.alloc_fragment((BLOCK_Q,), acc_dtype)

            # delta = sum_d(o * dO)
            q_beg = q_idx * BLOCK_Q
            q_end = q_beg + BLOCK_Q
            T.copy(o[b_i, q_beg:q_end, h_i, :], o_frag)
            T.copy(d_o[b_i, q_beg:q_end, h_i, :], d_o_frag)
            for i, j in T.Parallel(BLOCK_Q, D):
                acc_frag[i, j] = o_frag[i, j] * d_o_frag[i, j]
            T.reduce_sum(acc_frag, delta_frag, dim=1, clear=True)
            T.copy(delta_frag, delta[b_i, h_i, q_beg:q_end])

    return kernel


@tl.jit(
    out_idx=[-1],
    pass_configs={
        tl.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    },
)
def myfa_sw_sinks_bwd_dsink(
    HQ,
    dtype=torch.bfloat16,
    acc_dtype=torch.float32,
    threads=256,
    BLOCK_Q=256,
):
    B = T.dynamic('B', torch.int32)
    LQ = T.dynamic('LQ', torch.int32)

    @T.prim_func
    def kernel(
        sinks: T.Tensor((HQ,), dtype),
        delta: T.Tensor((B, HQ, LQ), acc_dtype),
        lse: T.Tensor((B, HQ, LQ), acc_dtype),
        d_sinks: T.Tensor((B, HQ, LQ), acc_dtype),
    ):
        with T.Kernel(B, HQ, T.ceildiv(LQ, BLOCK_Q), threads=threads) as (b_i, h_i, q_idx):
            lse_frag = T.alloc_fragment((BLOCK_Q,), acc_dtype)
            delta_frag = T.alloc_fragment((BLOCK_Q,), acc_dtype)
            sinks_frag = T.alloc_fragment((BLOCK_Q,), dtype)
            d_sinks_frag = T.alloc_fragment((BLOCK_Q,), acc_dtype)

            q_beg = q_idx * BLOCK_Q
            q_end = q_beg + BLOCK_Q
            T.copy(lse[b_i, h_i, q_beg:q_end], lse_frag)
            T.copy(delta[b_i, h_i, q_beg:q_end], delta_frag)
            for i in T.Parallel(BLOCK_Q):
                sinks_frag[i] = sinks[h_i]
            for i in T.Parallel(BLOCK_Q):
                d_sinks_frag[i] = T.if_then_else(
                    q_beg + i < LQ,
                    -T.exp(sinks_frag[i] - lse_frag[i]) * delta_frag[i],
                    0,
                )
            T.copy(d_sinks_frag, d_sinks[b_i, h_i, q_beg:q_end])

    return kernel


@tl.jit(
    pass_configs={
        tl.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    }
)
def myfa_sw_sinks_bwd(
    HQ,
    HK,
    D,
    scaling=1.0,
    is_causal=True,
    window_size=None,
    has_q_offsets=False,
    dtype=torch.bfloat16,
    acc_dtype=torch.float32,
    threads=128,
    num_stages=2,
    BLOCK_Q=64,
    BLOCK_K=64,
):
    assert D == tl.math.next_power_of_2(D)
    if window_size is not None:
        assert is_causal, 'non-causal + sliding window is not supported'
        assert window_size % BLOCK_K == 0
    groups = HQ // HK
    B = T.dynamic('B', torch.int32)
    LQ = T.dynamic('LQ', torch.int32)
    LK = T.dynamic('LK', torch.int32)

    @T.prim_func
    def kernel(
        q: T.Tensor((B, LQ, HQ, D), dtype),
        k: T.Tensor((B, LK, HK, D), dtype),
        v: T.Tensor((B, LK, HK, D), dtype),
        q_offsets: T.Tensor((B,), torch.int32),
        lse: T.Tensor((B, HQ, LQ), acc_dtype),
        d_o: T.Tensor((B, LQ, HQ, D), dtype),
        delta: T.Tensor((B, HQ, LQ), acc_dtype),
        d_q: T.Tensor((B, LQ, HQ, D), acc_dtype),
        d_k: T.Tensor((B, LK, HK, D), acc_dtype),
        d_v: T.Tensor((B, LK, HK, D), acc_dtype),
    ):
        with T.Kernel(B, HQ, T.ceildiv(LK, BLOCK_K), threads=threads) as (b_i, h_i, k_idx):
            q_sh = T.alloc_shared((BLOCK_Q, D), dtype)
            k_sh = T.alloc_shared((BLOCK_K, D), dtype)
            v_sh = T.alloc_shared((BLOCK_K, D), dtype)
            lse_sh = T.alloc_shared((BLOCK_Q,), acc_dtype)
            d_o_sh = T.alloc_shared((BLOCK_Q, D), dtype)
            delta_sh = T.alloc_shared((BLOCK_Q,), acc_dtype)

            p_frag = T.alloc_fragment((BLOCK_Q, BLOCK_K), acc_dtype)
            p_cast_sh = T.alloc_shared((BLOCK_Q, BLOCK_K), dtype)
            d_p_frag = T.alloc_fragment((BLOCK_Q, BLOCK_K), acc_dtype)
            d_s_cast_sh = T.alloc_shared((BLOCK_Q, BLOCK_K), dtype)
            d_q_frag = T.alloc_fragment((BLOCK_Q, D), acc_dtype)
            d_k_frag = T.alloc_fragment((BLOCK_K, D), acc_dtype)
            d_v_frag = T.alloc_fragment((BLOCK_K, D), acc_dtype)

            k_beg = k_idx * BLOCK_K
            k_end = k_beg + BLOCK_K
            kv_h_i = h_i // groups
            T.copy(k[b_i, k_beg:k_end, kv_h_i, :], k_sh)
            T.copy(v[b_i, k_beg:k_end, kv_h_i, :], v_sh)
            T.clear(d_k_frag)
            T.clear(d_v_frag)
            if has_q_offsets:
                q_offset = q_offsets[b_i]
            else:
                q_offset = LK - LQ

            if is_causal:
                q_loop_start = T.max(0, (k_beg - q_offset) // BLOCK_Q)
            else:
                q_loop_start = 0
            if window_size is not None:
                q_loop_end = T.min(
                    T.ceildiv(k_end - q_offset + window_size, BLOCK_Q),
                    T.ceildiv(LQ, BLOCK_Q),
                )
            else:
                q_loop_end = T.ceildiv(LQ, BLOCK_Q)
            loop_range = q_loop_end - q_loop_start

            for q_local in T.Pipelined(loop_range, num_stages=num_stages):
                q_actual = q_local + q_loop_start
                q_beg = q_actual * BLOCK_Q
                q_end = q_beg + BLOCK_Q
                T.copy(q[b_i, q_beg:q_end, h_i, :], q_sh)

                # S = QK^T * scaling
                T.clear(p_frag)
                T.gemm(q_sh, k_sh, p_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for i, j in T.Parallel(BLOCK_Q, BLOCK_K):
                    p_frag[i, j] = p_frag[i, j] * scaling

                # P = softmax(S)
                T.copy(lse[b_i, h_i, q_beg:q_end], lse_sh)
                for i, j in T.Parallel(BLOCK_Q, BLOCK_K):
                    p_frag[i, j] = T.exp(p_frag[i, j] - lse_sh[i])

                # mask
                if is_causal:
                    if window_size is not None:
                        for i, j in T.Parallel(BLOCK_Q, BLOCK_K):
                            p_frag[i, j] = T.if_then_else(
                                (k_beg + j < LK)
                                and (q_beg + i < LQ)
                                and (q_beg + i + q_offset >= k_beg + j)
                                and (k_beg + j >= q_beg + i + q_offset - window_size + 1),
                                p_frag[i, j],
                                0.0,
                            )
                    else:
                        for i, j in T.Parallel(BLOCK_Q, BLOCK_K):
                            p_frag[i, j] = T.if_then_else(
                                (k_beg + j < LK)
                                and (q_beg + i < LQ)
                                and (q_beg + i + q_offset >= k_beg + j),
                                p_frag[i, j],
                                0.0,
                            )
                else:
                    for i, j in T.Parallel(BLOCK_Q, BLOCK_K):
                        p_frag[i, j] = T.if_then_else(
                            (k_beg + j < LK) and (q_beg + i < LQ),
                            p_frag[i, j],
                            0.0,
                        )

                # dP = dO @ V^T
                T.copy(d_o[b_i, q_beg:q_end, h_i, :], d_o_sh)
                T.clear(d_p_frag)
                T.gemm(d_o_sh, v_sh, d_p_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)

                # dV = P^T @ dO
                T.copy(p_frag, p_cast_sh)
                T.gemm(
                    p_cast_sh,
                    d_o_sh,
                    d_v_frag,
                    transpose_A=True,
                    policy=T.GemmWarpPolicy.FullRow,
                )

                # dS = P * (dP - delta), shape [LQ, LK]
                # delta = sum_d(dO * O)
                T.copy(delta[b_i, h_i, q_beg:q_end], delta_sh)
                for i, j in T.Parallel(BLOCK_Q, BLOCK_K):
                    d_s_cast_sh[i, j] = p_frag[i, j] * (d_p_frag[i, j] - delta_sh[i])
                    d_s_cast_sh[i, j] *= scaling

                # dK = (scaling * dS)^T @ Q
                T.gemm(
                    d_s_cast_sh,
                    q_sh,
                    d_k_frag,
                    transpose_A=True,
                    policy=T.GemmWarpPolicy.FullRow,
                )

                # dQ = (scaling * dS) @ K^T)
                T.clear(d_q_frag)
                T.gemm(d_s_cast_sh, k_sh, d_q_frag, policy=T.GemmWarpPolicy.FullRow)
                for i, j in T.Parallel(BLOCK_Q, D):
                    T.atomic_add(d_q[b_i, q_actual * BLOCK_Q + i, h_i, j], d_q_frag[i, j])

            T.atomic_add(d_k[b_i, k_beg:k_end, kv_h_i, :], d_k_frag)
            T.atomic_add(d_v[b_i, k_beg:k_end, kv_h_i, :], d_v_frag)

    return kernel


# ---------------------------------------------------------------------------
# autograd wrapper
# ---------------------------------------------------------------------------


class MyfaSwSinks(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, sinks, q_offsets, is_causal, window_size):
        b, sq, hq, d = q.shape
        _, sk, hk, _ = k.shape
        assert is_causal or window_size is None, 'non-causal + sliding window is not supported'
        # TODO @astrachang 我晚点会去掉这个限制
        assert sq % 64 == 0, f'seq_len_q={sq} must be divisible by BLOCK_Q (64)'
        assert sk % 64 == 0, f'seq_len_k={sk} must be divisible by BLOCK_K (64)'
        scaling = 1.0 / math.sqrt(d)
        has_sinks = sinks is not None
        has_q_offsets = q_offsets is not None
        if not has_sinks:
            sinks = torch.empty(hq, dtype=q.dtype, device=q.device)
        if not has_q_offsets:
            q_offsets = torch.empty(b, dtype=torch.int32, device=q.device)
        fwd_kernel = myfa_sw_sinks_fwd.compile(
            HQ=hq,
            HK=hk,
            D=d,
            scaling=scaling,
            is_causal=is_causal,
            window_size=window_size,
            has_sinks=has_sinks,
            has_q_offsets=has_q_offsets,
        )
        o, lse = fwd_kernel(q, k, v, sinks, q_offsets)
        ctx.save_for_backward(q, k, v, sinks, q_offsets, o, lse)
        ctx.scaling = scaling
        ctx.is_causal = is_causal
        ctx.window_size = window_size
        ctx.has_sinks = has_sinks
        ctx.has_q_offsets = has_q_offsets
        return o

    @staticmethod
    def backward(ctx, d_o):
        q, k, v, sinks, q_offsets, o, lse = ctx.saved_tensors
        _, _, hq, d = q.shape
        hk = k.shape[2]
        scaling = ctx.scaling
        is_causal = ctx.is_causal
        window_size = ctx.window_size
        has_q_offsets = ctx.has_q_offsets
        dt = q.dtype

        bwd_pre_kernel = myfa_sw_sinks_bwd_pre.compile(HQ=hq, D=d, dtype=dt)
        delta = bwd_pre_kernel(o, d_o)

        bwd_kernel = myfa_sw_sinks_bwd.compile(
            HQ=hq,
            HK=hk,
            D=d,
            scaling=scaling,
            is_causal=is_causal,
            window_size=window_size,
            has_q_offsets=has_q_offsets,
            dtype=dt,
        )
        d_q = torch.zeros_like(q, dtype=torch.float32)
        d_k = torch.zeros(
            q.shape[0],
            k.shape[1],
            hk,
            d,
            dtype=torch.float32,
            device=q.device,
        )
        d_v = torch.zeros(
            q.shape[0],
            v.shape[1],
            hk,
            d,
            dtype=torch.float32,
            device=q.device,
        )
        bwd_kernel(q, k, v, q_offsets, lse, d_o, delta, d_q, d_k, d_v)
        d_q = d_q.to(q.dtype)
        d_k = d_k.to(k.dtype)
        d_v = d_v.to(v.dtype)

        d_sinks = None
        if ctx.has_sinks:
            dsink_kernel = myfa_sw_sinks_bwd_dsink.compile(HQ=hq, dtype=dt)
            d_sinks = dsink_kernel(sinks, delta, lse).sum(0).sum(1)

        return d_q, d_k, d_v, d_sinks, None, None, None


def myfa_sw_sinks(q, k, v, sinks=None, q_offsets=None, is_causal=True, window_size=None):
    return MyfaSwSinks.apply(q, k, v, sinks, q_offsets, is_causal, window_size)
