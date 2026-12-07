from contextlib import contextmanager

import torch
import torch.distributed as dist

from myfa.myfa_varlen_sw_sinks import myfa_varlen_sw_sinks_forward


@contextmanager
def _measure(events, name):
    if events is None:
        yield
        return
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    yield
    end.record()
    events[name] = (start, end)


@torch.no_grad()
def ulysses_forward(
    q, k, v, sinks, cu, group, *, groups, overlap, comm_stream, window_size=None, stage_events=None,
):
    """Causal MHA for one sequence split into equal, consecutive token shards."""
    size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    length, heads, dim = q.shape
    if groups not in (1, 2) or k.shape != q.shape or v.shape != q.shape or heads % (size * groups):
        raise ValueError("MHA requires matching Q/K/V shapes and evenly divided head groups")
    group_heads = heads // (size * groups)
    total_length = size * length
    compute = torch.cuda.current_stream(q.device)
    transfer = comm_stream if overlap else compute

    # [group, destination, Q/K/V, local tokens, group heads, D]
    packed = q.new_empty((groups, size, 3, length, group_heads, dim))
    for index, tensor in enumerate((q, k, v)):
        head_shards = tensor.unflatten(1, (size, groups, group_heads))
        packed[:, :, index].copy_(head_shards.permute(2, 1, 0, 3, 4))

    transfer.wait_stream(compute)
    inputs = []
    with torch.cuda.stream(transfer):
        for index, block in enumerate(packed.unbind(0)):
            received = torch.empty_like(block)
            with _measure(stage_events, f"in{index}"):
                dist.all_to_all_single(received, block, group=group, async_op=True).wait()
            # Work.wait joins NCCL to transfer before publishing readiness.
            inputs.append((received, transfer.record_event()))

    outputs = []
    for index, (received, ready) in enumerate(inputs):
        compute.wait_event(ready)
        received.record_stream(compute)
        # [source, Q/K/V, local tokens, group heads, D] -> three compact tensors.
        qkv = received.transpose(0, 1).contiguous().view(3, total_length, group_heads, dim)
        start = (rank * groups + index) * group_heads
        local_sinks = None if sinks is None else sinks.narrow(0, start, group_heads)
        with _measure(stage_events, f"attn{index}"):
            output, _ = myfa_varlen_sw_sinks_forward(
                *qkv.unbind(0), cu, cu, total_length, sinks=local_sinks, window_size=window_size,
            )
        transfer.wait_stream(compute)
        with torch.cuda.stream(transfer):
            tokens_by_owner = output.view(size, length, group_heads, dim)
            returned = torch.empty_like(tokens_by_owner)
            with _measure(stage_events, f"out{index}"):
                dist.all_to_all_single(
                    returned, tokens_by_owner, group=group, async_op=True
                ).wait()
            output.record_stream(transfer)
            outputs.append(returned)

    compute.wait_stream(transfer)
    packed.record_stream(transfer)
    result = torch.empty_like(q, memory_format=torch.contiguous_format)
    result_by_group = result.view(length, size, groups, group_heads, dim)
    for index, returned in enumerate(outputs):
        returned.record_stream(compute)
        result_by_group[:, :, index].copy_(returned.transpose(0, 1))
    return result
