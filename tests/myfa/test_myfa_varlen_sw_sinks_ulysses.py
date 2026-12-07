from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _check_forward(rank: int, init_method: str) -> None:
    torch.cuda.set_device(rank)
    from myfa import myfa_varlen_sw_sinks_ulysses_forward
    from myfa.myfa_varlen_sw_sinks import myfa_varlen_sw_sinks_forward

    dist.init_process_group("nccl", init_method=init_method, rank=rank, world_size=2)
    try:
        torch.manual_seed(123)
        q = torch.randn(192, 8, 128, dtype=torch.float16).cuda()
        k = torch.randn(320, 2, 128, dtype=torch.float16).cuda()
        v = torch.randn(k.shape, dtype=k.dtype).cuda()
        sinks = torch.linspace(-2, 6, 8, dtype=q.dtype, device=q.device)
        cu_q = torch.tensor([0, 73, 192], dtype=torch.int32, device=q.device)
        cu_k = torch.tensor([0, 135, 320], dtype=torch.int32, device=q.device)
        max_seqlen = 119
        expected, _ = myfa_varlen_sw_sinks_forward(
            q, k, v, cu_q, cu_k, max_seqlen, sinks=sinks, window_size=64
        )

        # The uneven Q and KV cuts fall in different packed sequences.
        for shard_args in ({}, dict(q_shard_sizes=[67, 125], kv_shard_sizes=[184, 136])):
            q_sizes = shard_args.get("q_shard_sizes", [96, 96])
            kv_sizes = shard_args.get("kv_shard_sizes", [160, 160])
            output = myfa_varlen_sw_sinks_ulysses_forward(
                q.split(q_sizes)[rank], k.split(kv_sizes)[rank], v.split(kv_sizes)[rank],
                cu_q, cu_k, max_seqlen, group=dist.group.WORLD, sinks=sinks, window_size=64,
                **shard_args,
            )
            torch.testing.assert_close(output, expected.split(q_sizes)[rank])
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.cuda.device_count() < 2 or not dist.is_nccl_available(),
    reason="requires two CUDA devices and NCCL",
)
def test_ulysses_forward(tmp_path: Path) -> None:
    mp.spawn(_check_forward, ((tmp_path / "store").as_uri(),), nprocs=2)
