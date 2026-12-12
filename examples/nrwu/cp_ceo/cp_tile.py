"""用单个 TileLang kernel 消费 CE 到达信号，直接向 token owner 写回 O。"""

import torch

from .ce_exchange import CEExchange
from .ulysses_tile import make_ulysses_kernel


class TileUlysses(CEExchange):
    """双卡 BF16 packed causal GQA forward。各 rank 传入相同的完整 pack metadata。"""

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        *,
        window_size: int | None = None,
        overlap: bool = True,
    ) -> torch.Tensor:
        """overlap=False 先等全组输入，使用同一 kernel 作串行对照。"""
        assert self.world == 2
        assert not (torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v))), (
            'Forward only'
        )
        self._check_pack(cu_seqlens, max_seqlen, window_size)
        kernel = make_ulysses_kernel(
            2 * self.local_tokens,
            self.q_heads,
            self.kv_heads,
            self.head_dim,
            self.rank,
            self.groups,
            window_size,
            single_sequence=cu_seqlens.numel() == 2,
        )
        received = self._begin((q, k, v))
        peer = 1 - self.rank
        mine = self.buffers[self.rank]
        if not overlap:
            self.main.wait_stream(self.transfer)
            # peer 在同一 transfer stream 上依次发布各组 IN。
            self._wait(self.main, peer, self.groups)
        ready = mine.flags[peer, 1 : 1 + self.groups]
        out, peer_out = mine.local[3], self.buffers[peer].local[3]
        kernel(*received, cu_seqlens, max_seqlen, ready, self.epoch, out, peer_out)
        # 远端行在 epilogue 已经写回，等 peer 发布完成后才能读整份 O。
        self._signal(self.main, peer, 1 + self.groups)
        return self._finish((out,), signals=1)[0]
