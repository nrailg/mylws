"""用单个 TileLang kernel 消费 CE 到达信号，直接向 token owner 写回 O。"""

import torch

from myfa.myfa_cp_ceo_ulysses import make_ulysses_kernel

from .ce_exchange import CEExchange


def attn_cp_ceo_ulysses_tl(
    exchange: CEExchange,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    *,
    window_size: int | None = None,
    overlap: bool = True,
) -> torch.Tensor:
    """CP2 packed causal GQA forward。overlap=False 时先等全组输入再启动同一 kernel。"""
    assert exchange.world == 2  # FIXME: Why?
    assert not (torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v))), 'Forward only'
    exchange.check_pack(cu_seqlens, max_seqlen, window_size)
    kernel = make_ulysses_kernel(
        2 * exchange.local_tokens,
        exchange.q_heads,
        exchange.kv_heads,
        exchange.head_dim,
        exchange.rank,
        exchange.num_groups,
        window_size,
        single_sequence=cu_seqlens.numel() == 2,
    )
    received = exchange.begin((q, k, v))
    peer = 1 - exchange.rank
    mine = exchange.buffers[exchange.rank]
    if not overlap:
        exchange.main.wait_stream(exchange.transfer)
        # peer 在同一 transfer stream 上依次发布各组 IN。
        exchange.wait_input(exchange.main, exchange.num_groups - 1)
    ready = mine.flags[peer, 1 : 1 + exchange.num_groups]
    out, peer_out = mine.local[3], exchange.buffers[peer].local[3]
    kernel(*received, cu_seqlens, max_seqlen, ready, exchange.epoch, out, peer_out)
    return exchange.finish_direct()
