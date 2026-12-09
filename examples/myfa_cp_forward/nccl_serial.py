"""One attention launch for local and remote KV on two mirror-zigzag ranks."""

import torch
import torch.distributed as dist

from myfa.zigzag_tile import tile_forward


class NcclKV:
    """NCCL then the same TileLang attention with compact zigzag K/V buffers."""

    def __init__(self, k, group):
        self.group = group
        self.rank = dist.get_rank(group)
        self.peer = dist.get_global_rank(group, 1 - self.rank)
        self.keys = torch.empty_like(k)
        self.values = torch.empty_like(k)

    def forward(self, q, k, v, sinks):
        # Rank 1 only needs rank 0's early sequence block.
        send_len = k.size(0) if self.rank == 1 else k.size(0) // 2
        recv_len = k.size(0) if self.rank == 0 else k.size(0) // 2
        ops = []
        for src, dst in ((k, self.keys), (v, self.values)):
            ops.extend(
                (
                    dist.P2POp(dist.isend, src[:send_len], self.peer, self.group),
                    dist.P2POp(dist.irecv, dst[:recv_len], self.peer, self.group),
                )
            )
        for work in dist.batch_isend_irecv(ops):
            work.wait()
        return tile_forward(q, k, v, self.keys, self.values, sinks, torch.empty_like(q), self.rank)
