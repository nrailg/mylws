"""TileLang forward for one causal sequence on two mirror-zigzag CP ranks."""

from functools import lru_cache
import math

import tilelang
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


def _make_update(block_q, block_k, dim, scale):
    @T.macro
    def update(
        q,
        k,
        v,
        score,
        p,
        out,
        row_max,
        prev_max,
        alpha,
        row_sum,
        part_sum,
        q_start,
        k_start,
        causal,
    ):
        T.gemm(q, k, score, transpose_B=True, clear_accum=True, policy=T.GemmWarpPolicy.FullRow)
        if causal:
            for i, j in T.Parallel(block_q, block_k):
                score[i, j] = T.if_then_else(
                    q_start + i >= k_start + j,
                    score[i, j],
                    -T.infinity('float32'),
                )
        T.copy(row_max, prev_max)
        T.reduce_max(score, row_max, dim=1, clear=False)
        for i in T.Parallel(block_q):
            alpha[i] = T.exp2((prev_max[i] - row_max[i]) * scale)
        for i, j in T.Parallel(block_q, block_k):
            score[i, j] = T.exp2(score[i, j] * scale - row_max[i] * scale)
        T.reduce_sum(score, part_sum, dim=1)
        T.copy(score, p)
        for i in T.Parallel(block_q):
            row_sum[i] = row_sum[i] * alpha[i] + part_sum[i]
        for i, j in T.Parallel(block_q, dim):
            out[i, j] *= alpha[i]
        T.gemm(p, v, out, policy=T.GemmWarpPolicy.FullRow)

    return update


@lru_cache(maxsize=None)
def _kernel(
    length,
    heads,
    dim,
    remote_heads,
    group_heads,
    rank,
    block_q,
    block_k,
    stages,
    threads,
    wait=False,
    split_at=0,
):
    scale = math.log2(math.e) / math.sqrt(dim)
    sink_scale = math.sqrt(dim)
    half = length // 2
    parts = 2 if split_at else 1
    head_cluster = math.gcd(group_heads, 4)
    query_tiles = length // block_q

    update = _make_update(block_q, block_k, dim, scale)

    @T.prim_func
    def attention(
        Q: T.Tensor((length, heads, dim), 'bfloat16'),
        K: T.Tensor((length, heads, dim), 'bfloat16'),
        V: T.Tensor((length, heads, dim), 'bfloat16'),
        RK: T.Tensor((length, remote_heads, dim), 'bfloat16'),
        RV: T.Tensor((length, remote_heads, dim), 'bfloat16'),
        sinks: T.Tensor((heads,), 'bfloat16'),
        O: T.Tensor((length, heads, dim), 'bfloat16'),
        head_start: T.int32,
        remote_head_start: T.int32,
        ready: T.Tensor((parts,), 'int32'),
        epoch: T.int32,
    ):
        with T.Kernel(
            query_tiles * group_heads, threads=threads, prelude=_WAIT if wait else None
        ) as cta:
            # Start with long local prefixes while nearby CTAs share KV in L2.
            tile = cta // head_cluster % query_tiles
            head = cta // (query_tiles * head_cluster) * head_cluster + cta % head_cluster
            q = T.alloc_shared((block_q, dim), 'bfloat16')
            k = T.alloc_shared((block_k, dim), 'bfloat16')
            v = T.alloc_shared((block_k, dim), 'bfloat16')
            score = T.alloc_fragment((block_q, block_k), 'float32')
            p = T.alloc_fragment((block_q, block_k), 'bfloat16')
            out = T.alloc_fragment((block_q, dim), 'float32')
            row_max = T.alloc_fragment((block_q,), 'float32')
            prev_max = T.alloc_fragment((block_q,), 'float32')
            alpha = T.alloc_fragment((block_q,), 'float32')
            row_sum = T.alloc_fragment((block_q,), 'float32')
            part_sum = T.alloc_fragment((block_q,), 'float32')
            q_start = (length // block_q - 1 - tile) * block_q
            q_head = head_start + head
            remote_head = remote_head_start + head
            T.copy(Q[q_start : q_start + block_q, q_head, :], q)
            T.clear(row_sum)
            T.fill(row_max, -T.infinity('float32'))
            T.clear(out)

            for block in T.Pipelined(T.ceildiv(q_start + block_q, block_k), num_stages=stages):
                start = block * block_k
                T.copy(K[start : start + block_k, q_head, :], k)
                T.copy(V[start : start + block_k, q_head, :], v)
                update(
                    q,
                    k,
                    v,
                    score,
                    p,
                    out,
                    row_max,
                    prev_max,
                    alpha,
                    row_sum,
                    part_sum,
                    q_start,
                    start,
                    True,
                )

            # With [0,3] / [1,2] ownership, the remote dependency is either
            # empty, the first remote block, or the entire remote shard.
            remote_length = T.if_then_else(q_start < half, 0, length) if rank == 0 else half
            for part in T.unroll(parts):
                begin = part * split_at
                end = (
                    T.if_then_else(part == 0, T.min(remote_length, split_at), remote_length)
                    if split_at
                    else remote_length
                )
                if wait:
                    if end > begin:
                        T.evaluate(
                            T.call_extern('void', 'wait_for_kv', T.address_of(ready[part]), epoch)
                        )
                for block in T.Pipelined(T.max(end - begin, 0) // block_k, num_stages=stages):
                    start = begin + block * block_k
                    T.copy(RK[start : start + block_k, remote_head, :], k)
                    T.copy(RV[start : start + block_k, remote_head, :], v)
                    update(
                        q,
                        k,
                        v,
                        score,
                        p,
                        out,
                        row_max,
                        prev_max,
                        alpha,
                        row_sum,
                        part_sum,
                        q_start,
                        start,
                        False,
                    )

            for i in T.Parallel(block_q):
                row_sum[i] += T.exp2(
                    (T.cast(sinks[q_head], 'float32') * sink_scale - row_max[i]) * scale
                )
            for i, j in T.Parallel(block_q, dim):
                out[i, j] /= row_sum[i]
            T.copy(out, O[q_start : q_start + block_q, q_head, :])

    return tilelang.compile(
        attention, pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}
    )


@lru_cache(maxsize=None)
def _unused_flag(device, count):
    return torch.empty(count, dtype=torch.int32, device=device)


def tile_forward(
    q,
    k,
    v,
    remote_k,
    remote_v,
    sinks,
    out,
    rank,
    *,
    head_start=0,
    num_heads=None,
    remote_head_start=None,
    ready=None,
    epoch=1,
    split_at=0,
):
    """Write the selected heads of local zigzag Q into the corresponding heads of out."""
    length, heads, dim = q.shape
    num_heads = heads if num_heads is None else num_heads
    remote_heads = remote_k.shape[1]
    if remote_head_start is None:
        remote_head_start = head_start if remote_heads == heads else 0
    assert rank in (0, 1) and length % 256 == 0 and dim == 128
    assert (
        0 <= head_start <= heads - num_heads and 0 <= remote_head_start <= remote_heads - num_heads
    )
    assert 0 <= split_at <= length // 2 and split_at % 128 == 0
    count = 2 if split_at else 1
    fn = _kernel(
        length,
        heads,
        dim,
        remote_heads,
        num_heads,
        rank,
        128,
        128,
        1,
        256,
        ready is not None,
        split_at,
    )
    flag = _unused_flag(q.device, count) if ready is None else ready[:count]
    fn(q, k, v, remote_k, remote_v, sinks, out, head_start, remote_head_start, flag, epoch)
    return out
