# pyright: reportInvalidTypeForm=false

import math

import tilelang as tl
import tilelang.language as T
import torch


@tl.jit(
    pass_configs={
        tl.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    },
)
def myfa_varlen_sw_sinks_fwd(
    HQ,
    HK,
    D,
    scaling=1.0,
    is_causal=True,
    window_size=None,
    has_sinks=True,
    dtype=torch.bfloat16,
    acc_dtype=torch.float32,
    threads=128,
    num_stages=2,
    BLOCK_Q=64,
    BLOCK_K=64,
    SHORT_PACK=False,
):
    assert D == tl.math.next_power_of_2(D)
    if window_size is not None:
        assert is_causal, 'non-causal + sliding window is not supported'
        assert window_size % BLOCK_K == 0
    groups = HQ // HK
    B = T.dynamic('B', torch.int32)
    LQ = T.dynamic('LQ', torch.int32)
    LK = T.dynamic('LK', torch.int32)
    MAX_OUT_L = T.dynamic('MAX_OUT_L', torch.int32)

    @T.macro
    def compute_tile(q, k, v, sinks, cu_seqlens_q, cu_seqlens_k, lse, o, b_i, h_i, q_idx, lq):
        q_beg = q_idx * BLOCK_Q
        if q_beg < lq:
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

            q_beg_abs = cu_seqlens_q[b_i] + q_beg
            q_end_abs = q_beg_abs + BLOCK_Q
            T.copy(q[q_beg_abs:q_end_abs, h_i, :], q_sh)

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
            loop_range = k_loop_end - k_loop_start

            for k_local in T.Pipelined(loop_range, num_stages=num_stages):
                k_actual = k_local + k_loop_start
                k_beg = k_actual * BLOCK_K
                k_beg_abs = cu_seqlens_k[b_i] + k_beg
                k_end_abs = k_beg_abs + BLOCK_K
                T.copy(k[k_beg_abs:k_end_abs, kv_h_i, :], k_sh)

                # 只写回有效 Q 行，右对齐的 causal 上界保证这些行的 k < lk。
                if is_causal:
                    if window_size is not None:
                        for i, j in T.Parallel(BLOCK_Q, BLOCK_K):
                            acc_s_frag[i, j] = T.if_then_else(
                                (q_beg + i + q_offset >= k_beg + j)
                                and (k_beg + j >= q_beg + i + q_offset - window_size + 1),
                                0.0,
                                -T.infinity(acc_s_frag.dtype),
                            )
                    else:
                        for i, j in T.Parallel(BLOCK_Q, BLOCK_K):
                            acc_s_frag[i, j] = T.if_then_else(
                                q_beg + i + q_offset >= k_beg + j,
                                0.0,
                                -T.infinity(acc_s_frag.dtype),
                            )
                else:
                    for i, j in T.Parallel(BLOCK_Q, BLOCK_K):
                        acc_s_frag[i, j] = T.if_then_else(
                            k_beg + j < lk,
                            0.0,
                            -T.infinity(acc_s_frag.dtype),
                        )

                # s = qk^T
                T.gemm(q_sh, k_sh, acc_s_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                T.copy(v[k_beg_abs:k_end_abs, kv_h_i, :], v_sh)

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
                T.gemm(acc_s_cast_frag, v_sh, acc_o_frag, policy=T.GemmWarpPolicy.FullRow)

            if has_sinks:
                for i in T.Parallel(BLOCK_Q):
                    se_frag[i] += T.exp(sinks_frag[i] - m_frag[i])

            # o = a / l
            for i, j in T.Parallel(BLOCK_Q, D):
                acc_o_frag[i, j] = acc_o_frag[i, j] / se_frag[i]
                if q_beg + i < lq:
                    o[q_beg_abs + i, h_i, j] = acc_o_frag[i, j]

            # lse
            for i in T.Parallel(BLOCK_Q):
                se_frag[i] = m_frag[i] + T.log(se_frag[i])
                if q_beg + i < lq:
                    lse[b_i, h_i, q_beg + i] = se_frag[i]

    @T.prim_func
    def kernel(
        q: T.Tensor((LQ, HQ, D), dtype),
        k: T.Tensor((LK, HK, D), dtype),
        v: T.Tensor((LK, HK, D), dtype),
        sinks: T.Tensor((HQ,), dtype),
        cu_seqlens_q: T.Tensor((B + 1,), torch.int32),
        cu_seqlens_k: T.Tensor((B + 1,), torch.int32),
        max_seqlen_q: T.int32,
        lse: T.Tensor((B, HQ, MAX_OUT_L), acc_dtype),
        o: T.Tensor((LQ, HQ, D), dtype),
    ):
        # 短 pack 按平均长度分配 CTA。TileLang 0.1.12 无法对这里的嵌套循环做
        # warp specialization，长序列仍让每个 CTA 只算一个 Q tile。
        if SHORT_PACK:
            # LQ / (B * BLOCK_Q) = LQ / B / BLOCK_Q = AvgLen / BLOCK_Q，减少 CTA 数量，避免短序列的空 CTA。
            # TODO 在 SM 比较多的情况下，当前的实现的并发度不足，需要通过 task 领取来提高并发度。
            T.annotate_pass_configs({tl.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
            num_q_blocks = T.ceildiv(LQ, B * BLOCK_Q)
        else:
            num_q_blocks = T.ceildiv(max_seqlen_q, BLOCK_Q)

        with T.Kernel(B, HQ, num_q_blocks, threads=threads) as (b_i, h_i, q_block):
            lq = cu_seqlens_q[b_i + 1] - cu_seqlens_q[b_i]
            # causal 尾部的 Q tile 遍历更多 K，优先调度。短序列不处理空 tile。
            if SHORT_PACK:
                count = T.ceildiv(lq, BLOCK_Q)
                # 超过平均长度时，每个 CTA 以 q_blocks 为步长继续处理之前的 Q tile。
                steps = T.ceildiv(T.max(0, count - q_block), num_q_blocks)
                for step in T.serial(steps):
                    q_idx = count - 1 - q_block - step * num_q_blocks
                    compute_tile(
                        q, k, v, sinks, cu_seqlens_q, cu_seqlens_k, lse, o, b_i, h_i, q_idx, lq
                    )
            else:
                # 让计算量大的 Q tile 优先执行，减少最后阶段 SM 的空闲时间；排队 Longest First。
                q_idx = num_q_blocks - 1 - q_block
                compute_tile(
                    q, k, v, sinks, cu_seqlens_q, cu_seqlens_k, lse, o, b_i, h_i, q_idx, lq
                )

    return kernel


@tl.jit(
    pass_configs={
        tl.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    },
)
def myfa_varlen_sw_sinks_bwd_pre(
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
    MAX_OUT_L = T.dynamic('MAX_OUT_L', torch.int32)

    @T.prim_func
    def kernel(
        o: T.Tensor((LQ, HQ, D), dtype),
        d_o: T.Tensor((LQ, HQ, D), dtype),
        cu_seqlens_q: T.Tensor((B + 1,), torch.int32),
        max_seqlen_q: T.int32,
        delta: T.Tensor((B, HQ, MAX_OUT_L), acc_dtype),
    ):
        with T.Kernel(B, HQ, T.ceildiv(max_seqlen_q, BLOCK_Q), threads=threads) as (
            b_i,
            h_i,
            q_idx,
        ):
            o_frag = T.alloc_fragment((BLOCK_Q, D), dtype)
            d_o_frag = T.alloc_fragment((BLOCK_Q, D), dtype)
            acc_frag = T.alloc_fragment((BLOCK_Q, D), acc_dtype)
            delta_frag = T.alloc_fragment((BLOCK_Q,), acc_dtype)

            # delta = sum_d(O * dO)。跳过空 tile，先转为 FP32 再做乘法。
            q_beg = cu_seqlens_q[b_i] + q_idx * BLOCK_Q
            if q_beg < cu_seqlens_q[b_i + 1]:
                q_end = q_beg + BLOCK_Q
                T.copy(o[q_beg:q_end, h_i, :], o_frag)
                T.copy(d_o[q_beg:q_end, h_i, :], d_o_frag)
                for i, j in T.Parallel(BLOCK_Q, D):
                    acc_frag[i, j] = T.cast(o_frag[i, j], acc_dtype) * T.cast(
                        d_o_frag[i, j], acc_dtype
                    )
                T.reduce_sum(acc_frag, delta_frag, dim=1, clear=True)

                for i in T.Parallel(BLOCK_Q):
                    if q_beg + i < cu_seqlens_q[b_i + 1]:
                        delta[b_i, h_i, q_idx * BLOCK_Q + i] = delta_frag[i]

    return kernel


@tl.jit(
    out_idx=[-1],
    pass_configs={
        tl.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    },
)
def myfa_varlen_sw_sinks_bwd_dsink(
    HQ,
    dtype=torch.bfloat16,
    acc_dtype=torch.float32,
    threads=256,
    BLOCK_Q=256,
):
    B = T.dynamic('B', torch.int32)
    MAX_OUT_L = T.dynamic('MAX_OUT_L', torch.int32)

    @T.prim_func
    def kernel(
        sinks: T.Tensor((HQ,), dtype),
        delta: T.Tensor((B, HQ, MAX_OUT_L), acc_dtype),
        lse: T.Tensor((B, HQ, MAX_OUT_L), acc_dtype),
        cu_seqlens_q: T.Tensor((B + 1,), torch.int32),
        max_seqlen_q: T.int32,
        d_sinks: T.Tensor((B, HQ, MAX_OUT_L), acc_dtype),
    ):
        with T.Kernel(B, HQ, T.ceildiv(max_seqlen_q, BLOCK_Q), threads=threads) as (
            b_i,
            h_i,
            q_idx,
        ):
            lse_frag = T.alloc_fragment((BLOCK_Q,), acc_dtype)
            delta_frag = T.alloc_fragment((BLOCK_Q,), acc_dtype)
            sinks_frag = T.alloc_fragment((BLOCK_Q,), dtype)
            d_sinks_frag = T.alloc_fragment((BLOCK_Q,), acc_dtype)

            lq = cu_seqlens_q[b_i + 1] - cu_seqlens_q[b_i]

            q_beg = q_idx * BLOCK_Q
            T.copy(lse[b_i, h_i, q_beg : q_beg + BLOCK_Q], lse_frag)
            T.copy(delta[b_i, h_i, q_beg : q_beg + BLOCK_Q], delta_frag)
            for i in T.Parallel(BLOCK_Q):
                sinks_frag[i] = sinks[h_i]
            for i in T.Parallel(BLOCK_Q):
                d_sinks_frag[i] = T.if_then_else(
                    q_beg + i < lq,
                    -T.exp(sinks_frag[i] - lse_frag[i]) * delta_frag[i],
                    0,
                )
            T.copy(d_sinks_frag, d_sinks[b_i, h_i, q_beg : q_beg + BLOCK_Q])

    return kernel


@tl.jit(
    pass_configs={
        tl.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    }
)
def myfa_varlen_sw_sinks_bwd(
    HQ,
    HK,
    D,
    scaling=1.0,
    is_causal=True,
    window_size=None,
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
    # 这个 tile 的 P 和 dS 可直接作为 WGMMA 的寄存器输入，dQ 可用 TMA reduce。
    use_wgmma_rs_and_tma_reduce = D == 128 and BLOCK_Q == 64 and BLOCK_K == 128
    alloc_scores = T.alloc_fragment if use_wgmma_rs_and_tma_reduce else T.alloc_shared
    B = T.dynamic('B', torch.int32)
    LQ = T.dynamic('LQ', torch.int32)
    LK = T.dynamic('LK', torch.int32)
    MAX_OUT_L = T.dynamic('MAX_OUT_L', torch.int32)

    @T.prim_func
    def kernel(
        q: T.Tensor((LQ, HQ, D), dtype),
        k: T.Tensor((LK, HK, D), dtype),
        v: T.Tensor((LK, HK, D), dtype),
        cu_seqlens_q: T.Tensor((B + 1,), torch.int32),
        cu_seqlens_k: T.Tensor((B + 1,), torch.int32),
        max_seqlen_k: T.int32,
        lse: T.Tensor((B, HQ, MAX_OUT_L), acc_dtype),
        d_o: T.Tensor((LQ, HQ, D), dtype),
        delta: T.Tensor((B, HQ, MAX_OUT_L), acc_dtype),
        d_q: T.Tensor((LQ, HQ, D), acc_dtype),
        d_k: T.Tensor((LK, HK, D), acc_dtype),
        d_v: T.Tensor((LK, HK, D), acc_dtype),
    ):
        with T.Kernel(B, HQ, T.ceildiv(max_seqlen_k, BLOCK_K), threads=threads) as (
            b_i,
            h_i,
            k_idx,
        ):
            q_sh = T.alloc_shared((BLOCK_Q, D), dtype)
            k_sh = T.alloc_shared((BLOCK_K, D), dtype)
            v_sh = T.alloc_shared((BLOCK_K, D), dtype)
            lse_sh = T.alloc_shared((BLOCK_Q,), acc_dtype)
            d_o_sh = T.alloc_shared((BLOCK_Q, D), dtype)
            delta_sh = T.alloc_shared((BLOCK_Q,), acc_dtype)

            p_t_frag = T.alloc_fragment((BLOCK_K, BLOCK_Q), acc_dtype)
            p_t_cast_sh = alloc_scores((BLOCK_K, BLOCK_Q), dtype)
            d_p_t_frag = T.alloc_fragment((BLOCK_K, BLOCK_Q), acc_dtype)
            d_s_t_cast_sh = alloc_scores((BLOCK_K, BLOCK_Q), dtype)
            d_q_frag = T.alloc_fragment((BLOCK_Q, D), acc_dtype)
            d_k_frag = T.alloc_fragment((BLOCK_K, D), acc_dtype)
            d_v_frag = T.alloc_fragment((BLOCK_K, D), acc_dtype)

            # grid 按最长的 K 分配，短序列的空 tile 跳过 K/V 读取和全部计算。
            if k_idx * BLOCK_K < cu_seqlens_k[b_i + 1] - cu_seqlens_k[b_i]:
                k_beg = k_idx * BLOCK_K
                k_beg_abs = cu_seqlens_k[b_i] + k_beg
                k_end_abs = k_beg_abs + BLOCK_K
                kv_h_i = h_i // groups
                T.copy(k[k_beg_abs:k_end_abs, kv_h_i, :], k_sh)
                T.copy(v[k_beg_abs:k_end_abs, kv_h_i, :], v_sh)
                T.clear(d_k_frag)
                T.clear(d_v_frag)

                lq = cu_seqlens_q[b_i + 1] - cu_seqlens_q[b_i]
                lk = cu_seqlens_k[b_i + 1] - cu_seqlens_k[b_i]
                q_offset = lk - lq

                if is_causal:
                    q_loop_start = T.max(0, (k_beg - q_offset) // BLOCK_Q)
                else:
                    q_loop_start = 0
                if window_size is not None:
                    q_loop_end = T.min(
                        T.ceildiv((k_idx + 1) * BLOCK_K - q_offset + window_size, BLOCK_Q),
                        T.ceildiv(lq, BLOCK_Q),
                    )
                else:
                    q_loop_end = T.ceildiv(lq, BLOCK_Q)
                loop_range = q_loop_end - q_loop_start

                for q_local in T.Pipelined(loop_range, num_stages=num_stages):
                    q_actual = q_local + q_loop_start
                    q_beg = q_actual * BLOCK_Q
                    q_beg_abs = cu_seqlens_q[b_i] + q_beg
                    q_end_abs = q_beg_abs + BLOCK_Q
                    T.copy(q[q_beg_abs:q_end_abs, h_i, :], q_sh)

                    # S = QK^T * scaling
                    # S^T = K @ Q^T * scaling
                    T.clear(p_t_frag)
                    T.gemm(k_sh, q_sh, p_t_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)

                    for i, j in T.Parallel(BLOCK_K, BLOCK_Q):
                        p_t_frag[i, j] = p_t_frag[i, j] * scaling

                    # P = softmax(S)
                    T.copy(lse[b_i, h_i, q_beg : q_beg + BLOCK_Q], lse_sh)

                    for i, j in T.Parallel(BLOCK_K, BLOCK_Q):
                        p_t_frag[i, j] = T.exp(p_t_frag[i, j] - lse_sh[j])

                    # dK 和 dV 沿 Q 累加，必须屏蔽 Q 尾块的无效行。
                    if is_causal:
                        if window_size is not None:
                            for i, j in T.Parallel(BLOCK_K, BLOCK_Q):
                                p_t_frag[i, j] = T.if_then_else(
                                    (q_beg + j < lq)
                                    and (q_beg + j + q_offset >= k_beg + i)
                                    and (k_beg + i >= q_beg + j + q_offset - window_size + 1),
                                    p_t_frag[i, j],
                                    0.0,
                                )
                        else:
                            for i, j in T.Parallel(BLOCK_K, BLOCK_Q):
                                p_t_frag[i, j] = T.if_then_else(
                                    (k_beg + i < lk)
                                    and (q_beg + j < lq)
                                    and (q_beg + j + q_offset >= k_beg + i),
                                    p_t_frag[i, j],
                                    0.0,
                                )
                    else:
                        for i, j in T.Parallel(BLOCK_K, BLOCK_Q):
                            p_t_frag[i, j] = T.if_then_else(
                                (k_beg + i < lk) and (q_beg + j < lq),
                                p_t_frag[i, j],
                                0.0,
                            )

                    # dP = dO @ V^T
                    # dP^T = V @ dO^T
                    T.copy(d_o[q_beg_abs:q_end_abs, h_i, :], d_o_sh)
                    T.clear(d_p_t_frag)
                    T.gemm(
                        v_sh, d_o_sh, d_p_t_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow
                    )

                    # dV = P^T @ dO
                    T.copy(p_t_frag, p_t_cast_sh)
                    T.gemm(p_t_cast_sh, d_o_sh, d_v_frag, policy=T.GemmWarpPolicy.FullRow)

                    # dS = P * (dP - delta), shape [LQ, LK]
                    # dS^T = P^T * (dP^T - delta)
                    # delta = sum_d(dO * O)
                    T.copy(delta[b_i, h_i, q_beg : q_beg + BLOCK_Q], delta_sh)
                    for i, j in T.Parallel(BLOCK_K, BLOCK_Q):
                        ds = p_t_frag[i, j] * (d_p_t_frag[i, j] - delta_sh[j])
                        d_s_t_cast_sh[i, j] = ds * scaling

                    # dK = (scaling * dS)^T @ Q
                    T.gemm(d_s_t_cast_sh, q_sh, d_k_frag, policy=T.GemmWarpPolicy.FullRow)

                    # dQ = (scaling * dS) @ K，转置 dS 时需要 shared memory。
                    if use_wgmma_rs_and_tma_reduce:
                        d_s_t_for_dq_sh = T.alloc_shared((BLOCK_K, BLOCK_Q), dtype)
                        T.copy(d_s_t_cast_sh, d_s_t_for_dq_sh)
                    else:
                        d_s_t_for_dq_sh = d_s_t_cast_sh
                    T.clear(d_q_frag)
                    T.gemm(
                        d_s_t_for_dq_sh,
                        k_sh,
                        d_q_frag,
                        transpose_A=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )

                    # 不同 K tile 对同一 dQ 有贡献，Hopper 用 TMA 从 shared memory 累加。
                    if use_wgmma_rs_and_tma_reduce:
                        d_q_sh = T.alloc_shared((BLOCK_Q, D), acc_dtype)
                        T.copy(d_q_frag, d_q_sh)
                        T.atomic_add(d_q[q_beg_abs:q_end_abs, h_i, :], d_q_sh, use_tma=True)
                    else:
                        T.atomic_add(d_q[q_beg_abs:q_end_abs, h_i, :], d_q_frag)

                T.atomic_add(d_k[k_beg_abs:k_end_abs, kv_h_i, :], d_k_frag)
                T.atomic_add(d_v[k_beg_abs:k_end_abs, kv_h_i, :], d_v_frag)

    return kernel


def _use_short_pack(d: int, tokens: int, batch_size: int) -> bool:
    # 从 host 已有的 shape 判断平均长度，无须读取 CUDA 上的 cu_seqlens。
    return d == 128 and batch_size > 1 and tokens <= batch_size * 1024


def _get_fwd_block_config(d: int, short_pack: bool) -> tuple[int, int, int, int]:
    # BLOCK_Q, BLOCK_K, num_stages, threads。D128 的配置由 examples/myfa 离线选取。
    if d == 128:
        return (64, 64, 1, 128) if short_pack else (128, 64, 1, 256)
    if d < 128:
        return 64, 64, 3, 128
    elif d <= 256:
        return 64, 64, 2, 128
    elif d <= 512:
        return 64, 64, 1, 128
    else:
        raise NotImplementedError(f'Unsupported dimension: {d}')


def _get_bwd_block_config(d: int, hopper: bool) -> tuple[int, int, int, int]:
    if hopper and d == 128:
        return 64, 128, 1, 256
    if d <= 128:
        return 32, 128, 2, 256
    elif d <= 256:
        return 64, 64, 2, 256
    elif d <= 512:
        return 64, 32, 1, 128
    else:
        raise NotImplementedError(f'Unsupported dimension: {d}')


def _round_up(x, m):
    return ((x + m - 1) // m) * m


def myfa_varlen_sw_sinks_forward(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    sinks=None,
    is_causal=True,
    window_size=None,
    scaling=None,
    *,
    block_config: tuple[int, int, int, int] | None = None,
):
    """返回 packed O 和按每条序列存储的 FP32 LSE，LSE 长度向上对齐到 64。"""
    assert is_causal or window_size is None, 'non-causal + sliding window is not supported'
    _, hq, d = q.shape
    hk = k.shape[1]
    if scaling is None:
        scaling = 1.0 / math.sqrt(d)
    has_sinks = sinks is not None
    if not has_sinks:
        sinks = torch.empty(hq, dtype=q.dtype, device=q.device)

    batch_size = cu_seqlens_q.numel() - 1
    short_pack = _use_short_pack(d, q.shape[0], batch_size)
    if block_config is None:
        block_config = _get_fwd_block_config(d, short_pack)
    block_q, block_k, num_stages, threads = block_config
    if window_size is not None:
        block_k = min(block_k, window_size)
    dt = q.dtype
    # 通过 lazy JIT 的进程内 cache 复用已编译的 kernel。
    fwd_kernel = myfa_varlen_sw_sinks_fwd(
        HQ=hq,
        HK=hk,
        D=d,
        scaling=scaling,
        is_causal=is_causal,
        window_size=window_size,
        has_sinks=has_sinks,
        dtype=dt,
        BLOCK_Q=block_q,
        BLOCK_K=block_k,
        num_stages=num_stages,
        threads=threads,
        SHORT_PACK=short_pack,
    )
    # LSE 的 padding 沿用 bwd_pre 的 64 行 tile，与 forward 的分块无关。
    max_out_len = _round_up(max_seqlen_q, 64)
    lse = torch.zeros((batch_size, hq, max_out_len), device=q.device, dtype=torch.float32)
    # 显式传入 O，避免 TileLang 每次调用都推导动态输出 shape。
    o = torch.empty_like(q)
    fwd_kernel(q, k, v, sinks, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, lse, o)
    return o, lse


def myfa_varlen_sw_sinks_backward(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    output,
    lse,
    doutput,
    sinks=None,
    is_causal=True,
    window_size=None,
    scaling=None,
    *,
    max_seqlen_k,
    block_config: tuple[int, int, int, int] | None = None,
):
    """返回 dQ、dK、dV 和可选的 dSinks。max_seqlen_k 是 host 上的最大 K 长度。"""
    has_sinks = sinks is not None

    _, hq, d = q.shape
    hk = k.shape[1]
    if scaling is None:
        scaling = 1.0 / math.sqrt(d)
    dt = q.dtype

    bwd_pre_kernel = myfa_varlen_sw_sinks_bwd_pre(HQ=hq, D=d, dtype=dt)
    delta = torch.zeros_like(lse)
    bwd_pre_kernel(output, doutput, cu_seqlens_q, max_seqlen_q, delta)

    hopper = torch.cuda.get_device_capability(q.device) == (9, 0)
    if block_config is None:
        block_config = _get_bwd_block_config(d, hopper)
    else:
        assert hopper, 'backward block_config overrides are for SM90 tuning only'
    block_q, block_k, num_stages, threads = block_config
    if window_size is not None:
        block_k = min(block_k, window_size)
    bwd_kernel = myfa_varlen_sw_sinks_bwd(
        HQ=hq,
        HK=hk,
        D=d,
        scaling=scaling,
        is_causal=is_causal,
        window_size=window_size,
        dtype=dt,
        BLOCK_Q=block_q,
        BLOCK_K=block_k,
        num_stages=num_stages,
        threads=threads,
    )
    d_q = torch.zeros_like(q, dtype=torch.float32)
    # bwd kernel is tiled over K. With packed CP / prefix-K, K can be much
    # longer than Q. SWA attends only the tail of K, so a Q-sized K grid zeros d_q.
    # max_seqlen_k must be a host int (caller: max(k_lens)); do not .item().
    assert max_seqlen_k is not None, 'max_seqlen_k is required; pass a host int from max(k_lens)'
    assert not torch.is_tensor(max_seqlen_k), (
        'max_seqlen_k must be a host int, not a Tensor (no .item() fallback)'
    )
    max_seqlen_k = int(max_seqlen_k)
    d_k = torch.zeros_like(k, dtype=torch.float32)
    d_v = torch.zeros_like(v, dtype=torch.float32)
    bwd_kernel(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_k,
        lse,
        doutput,
        delta,
        d_q,
        d_k,
        d_v,
    )
    d_q = d_q.to(q.dtype)
    d_k = d_k.to(k.dtype)
    d_v = d_v.to(v.dtype)

    d_sinks = None
    if has_sinks:
        dsink_kernel = myfa_varlen_sw_sinks_bwd_dsink(HQ=hq, dtype=dt)
        d_sinks = dsink_kernel(sinks, delta, lse, cu_seqlens_q, max_seqlen_q).sum(0).sum(1)

    return d_q, d_k, d_v, d_sinks


class MyfaVarlenSwSinks(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        sinks,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        is_causal,
        window_size,
        scaling=None,
    ):
        _, hq, d = q.shape
        if scaling is None:
            scaling = 1.0 / math.sqrt(d)
        has_sinks = sinks is not None
        sinks_for_backward = sinks if has_sinks else torch.empty(hq, dtype=q.dtype, device=q.device)
        o, lse = myfa_varlen_sw_sinks_forward(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            sinks=sinks,
            is_causal=is_causal,
            window_size=window_size,
            scaling=scaling,
        )
        ctx.save_for_backward(q, k, v, sinks_for_backward, cu_seqlens_q, cu_seqlens_k, o, lse)
        ctx.scaling = scaling
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_k = max_seqlen_k
        ctx.is_causal = is_causal
        ctx.window_size = window_size
        ctx.has_sinks = has_sinks
        return o

    @staticmethod
    def backward(ctx, d_o, _d_lse=None):
        q, k, v, sinks, cu_seqlens_q, cu_seqlens_k, o, lse = ctx.saved_tensors
        max_seqlen_q = ctx.max_seqlen_q
        is_causal = ctx.is_causal
        window_size = ctx.window_size
        d_q, d_k, d_v, d_sinks = myfa_varlen_sw_sinks_backward(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            o,
            lse,
            d_o,
            sinks=sinks if ctx.has_sinks else None,
            is_causal=is_causal,
            window_size=window_size,
            scaling=ctx.scaling,
            max_seqlen_k=ctx.max_seqlen_k,
        )

        return d_q, d_k, d_v, d_sinks, None, None, None, None, None, None, None


def myfa_varlen_sw_sinks(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    sinks=None,
    is_causal=True,
    window_size=None,
    scaling=None,
):
    """Autograd-aware entry used by tests / callers."""
    assert max_seqlen_k is not None, 'max_seqlen_k is required; pass a host int from max(k_lens)'
    assert not torch.is_tensor(max_seqlen_k), (
        'max_seqlen_k must be a host int, not a Tensor (no .item() fallback)'
    )
    return MyfaVarlenSwSinks.apply(
        q,
        k,
        v,
        sinks,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        is_causal,
        window_size,
        scaling,
    )
