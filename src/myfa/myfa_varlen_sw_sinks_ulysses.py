import torch
import torch.distributed as dist

from .myfa_varlen_sw_sinks import myfa_varlen_sw_sinks_forward


def _exchange_qkv(q, k, v, q_sizes, kv_sizes, group):
    """Send each destination its Q/K/V heads in a single all-to-all."""
    size = len(q_sizes)
    head_dim = q.size(2)
    q_heads = q.size(1) // size
    kv_heads = k.size(1) // size

    # Each row is one head vector. Pack [destination, Q rows | K rows | V rows, D].
    local_rows = (q.size(0) * q_heads, k.size(0) * kv_heads, v.size(0) * kv_heads)
    send = q.new_empty((size, sum(local_rows), head_dim))
    for tensor, part in zip((q, k, v), send.split(local_rows, dim=1)):
        heads = tensor.size(1) // size
        part.view(size, tensor.size(0), heads, head_dim).copy_(
            tensor.unflatten(1, (size, heads)).transpose(0, 1)
        )

    rows_by_source = [
        (nq * q_heads, nk * kv_heads, nk * kv_heads) for nq, nk in zip(q_sizes, kv_sizes)
    ]
    recv_sizes = [sum(rows) for rows in rows_by_source]
    recv = q.new_empty((sum(recv_sizes), head_dim))
    dist.all_to_all_single(
        recv, send.flatten(0, 1),
        output_split_sizes=None if len(set(recv_sizes)) == 1 else recv_sizes,
        group=group,
    )

    # Concatenating the source shards restores global packed-token order.
    parts = [shard.split(rows) for shard, rows in zip(recv.split(recv_sizes), rows_by_source)]
    q_parts, k_parts, v_parts = zip(*parts)
    return (
        torch.cat(q_parts).view(-1, q_heads, head_dim),
        torch.cat(k_parts).view(-1, kv_heads, head_dim),
        torch.cat(v_parts).view(-1, kv_heads, head_dim),
    )


@torch.no_grad()
def myfa_varlen_sw_sinks_ulysses_forward(
    q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen, *, group,
    sinks=None, is_causal=True, window_size=None, scaling=None,
    q_shard_sizes=None, kv_shard_sizes=None,
):
    """Forward-only Ulysses attention returning O on the input Q token shard.

    Each group rank holds a consecutive slice of the global packed Q (and KV)
    in group rank order, with all heads. cu_seqlens_q/k, max_seqlen (max Q
    length per sequence), and per-Q-head sinks are global and replicated.
    For uneven shards pass the same host list of token counts on every rank,
    separately for Q and KV. Each defaults to equal counts across the group.
    """
    size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    local_q, q_heads, head_dim = q.shape
    kv_heads = k.size(1)
    if k.shape != v.shape or k.size(2) != head_dim:
        raise ValueError("K/V must have the same shape and share Q's head dimension")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("Q, K and V must have the same dtype")
    if q_heads % kv_heads or kv_heads % size:
        raise ValueError("Q heads must be divisible by KV heads, and KV heads by the CP size")
    if sinks is not None and sinks.shape != (q_heads,):
        raise ValueError("sinks must contain one logit per global Q head")

    q_sizes = [local_q] * size if q_shard_sizes is None else list(q_shard_sizes)
    kv_sizes = [k.size(0)] * size if kv_shard_sizes is None else list(kv_shard_sizes)
    if len(q_sizes) != size or len(kv_sizes) != size:
        raise ValueError("shard sizes must contain one token count per CP rank")
    if q_sizes[rank] != local_q or kv_sizes[rank] != k.size(0):
        raise ValueError("shard sizes must match the local Q and KV token counts")

    if size > 1:
        q, k, v = _exchange_qkv(q, k, v, q_sizes, kv_sizes, group)
        if sinks is not None:
            sinks = sinks.narrow(0, rank * q.size(1), q.size(1)).contiguous()
    out, _ = myfa_varlen_sw_sinks_forward(
        q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen,
        sinks=sinks, is_causal=is_causal, window_size=window_size, scaling=scaling,
    )
    if size == 1:
        return out

    # Send each Q shard back to its owner, then join the heads in source rank order.
    recv = out.new_empty((size * local_q, out.size(1), head_dim))
    dist.all_to_all_single(
        recv, out.contiguous(),
        input_split_sizes=None if len(set(q_sizes)) == 1 else q_sizes,
        group=group,
    )
    return recv.view(size, local_q, out.size(1), head_dim).transpose(0, 1).reshape(
        local_q, q_heads, head_dim
    )
