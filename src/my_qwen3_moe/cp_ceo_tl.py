"""用单个 TileLang kernel 消费 CE 到达信号，直接向 token owner 写回 O。"""

import math

import torch

from myfa.myfa_varlen_cp_ceo_ulysses import make_ulysses_kernel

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
    """多卡 packed causal GQA forward。overlap=False 时先等全组输入再启动同一 kernel。"""
    assert not (torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v))), 'Forward only'
    exchange.check_pack(cu_seqlens, max_seqlen, window_size)
    kernel = make_ulysses_kernel(
        exchange.rank,
        exchange.world,
        exchange.num_groups,
        exchange.local_tokens,
        exchange.q_heads // exchange.world,
        exchange.kv_heads // exchange.world,
        exchange.head_dim,
        scaling=1.0 / math.sqrt(exchange.head_dim),
        window_size=window_size,
    )
    received = exchange.begin((q, k, v))
    mine = exchange.buffers[exchange.rank]
    if not overlap:
        exchange.main.wait_stream(exchange.transfer)
        # peer 在同一 transfer stream 上依次发布各组 IN。
        exchange.wait_input(exchange.main, exchange.num_groups - 1)
    kernel(
        *received, cu_seqlens, cu_seqlens, max_seqlen, mine.flags, exchange.epoch, exchange.out_ptrs
    )
    return exchange.finish_direct()
