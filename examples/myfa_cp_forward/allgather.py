from functools import lru_cache

import torch
import torch.distributed as dist

from myfa.myfa_varlen_sw_sinks import myfa_varlen_sw_sinks_forward


@lru_cache
def _zigzag_layout(size, rank, block, device):
    # Each rank sends its early block followed by its late block.
    early = [2 * r for r in range(size)]
    late = [2 * r + 1 for r in reversed(range(size))]
    order = early + late
    first_end = rank + 1
    second_end = 2 * size - rank
    prefix_blocks = order[:first_end] + order[:second_end]
    cu_q = torch.tensor([0, block, 2 * block], device=device, dtype=torch.int32)
    cu_k = torch.tensor(
        [0, first_end * block, (first_end + second_end) * block],
        device=device,
        dtype=torch.int32,
    )
    return prefix_blocks, cu_q, cu_k


@torch.no_grad()
def allgather_forward(
    q,
    k,
    v,
    sinks,
    cu,
    group,
    *,
    groups,
    overlap,
    comm_stream,
    window_size=None,
    stage_events=None,
):
    """Causal MHA on one sequence, with two mirrored token blocks on each rank.

    Optional inN timings cover the NCCL gather. attnN covers the fused forward
    over both Q blocks. Input packing, KV prefix assembly and output cat are
    included only in end-to-end time.
    """
    size, rank = dist.get_world_size(group), dist.get_rank(group)
    local_seq, num_heads, _ = q.shape
    assert q.shape == k.shape == v.shape and local_seq % 2 == 0 and cu.numel() == 2
    assert groups in (1, 2) and num_heads % groups == 0
    block = local_seq // 2
    prefix_blocks, cu_q, cu_k = _zigzag_layout(size, rank, block, q.device)
    compute_stream = torch.cuda.current_stream(q.device)
    if comm_stream is None:
        comm_stream = compute_stream

    queries = [part.contiguous() for part in q.chunk(groups, dim=1)]
    # [early/late, K/V, tokens, heads, D]; each group is a single NCCL payload.
    sends = [
        torch.stack((kg.unflatten(0, (2, block)), vg.unflatten(0, (2, block))), dim=1)
        for kg, vg in zip(k.chunk(groups, dim=1), v.chunk(groups, dim=1))
    ]
    sink_groups = [None] * groups if sinks is None else sinks.chunk(groups)
    comm_stream.wait_stream(compute_stream)

    def gather(i):
        send = sends[i]
        with torch.cuda.stream(comm_stream):
            recv = send.new_empty((2 * size, *send.shape[1:]))
            ready = torch.cuda.Event(enable_timing=stage_events is not None)
            if stage_events is not None:
                start = torch.cuda.Event(enable_timing=True)
                start.record()
                stage_events[f'in{i}'] = (start, ready)
            work = dist.all_gather_into_tensor(recv, send, group=group, async_op=True)
            work.wait()
            ready.record()
            send.record_stream(comm_stream)
        return recv, ready

    current = gather(0)
    outputs = []
    for i in range(groups):
        recv, ready = current
        compute_stream.wait_event(ready)
        if overlap and i + 1 < groups:
            current = gather(i + 1)

        # Each Q block is the suffix of its own KV prefix. Keep both Q blocks
        # in one launch so every head group gets the balanced zigzag workload.
        kv = torch.cat([recv[index] for index in prefix_blocks], dim=1)
        recv.record_stream(compute_stream)
        if stage_events is not None:
            start = torch.cuda.Event(enable_timing=True)
            start.record()
        out, _ = myfa_varlen_sw_sinks_forward(
            queries[i],
            kv[0],
            kv[1],
            cu_q,
            cu_k,
            block,
            sinks=sink_groups[i],
            window_size=window_size,
            is_causal=True,
        )
        if stage_events is not None:
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            stage_events[f'attn{i}'] = (start, end)
        outputs.append(out)
        if not overlap and i + 1 < groups:
            comm_stream.wait_stream(compute_stream)
            current = gather(i + 1)

    return outputs[0] if groups == 1 else torch.cat(outputs, dim=1)
