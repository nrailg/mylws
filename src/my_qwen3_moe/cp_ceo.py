"""按完整 GQA group 交错执行 CE 交换和 FA3，支持一阶梯度。"""

from collections.abc import Callable
from typing import Any

import torch
from flash_attn_interface import _flash_attn_backward, flash_attn_varlen_func
from torch.autograd.function import once_differentiable

from .ce_exchange import CEExchange, Tensors


def ce_ulysses_attention(
    exchange: CEExchange,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    *,
    window_size: int | None = None,
    deterministic: bool = False,
    overlap: bool = True,
) -> torch.Tensor:
    """对本地 [T/P, H, D] 计算 packed causal attention。overlap=False 时逐组串行执行。"""
    exchange.check_pack(cu_seqlens, max_seqlen, window_size)
    window = (-1, -1) if window_size is None else (window_size - 1, 0)
    train = torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v))
    return _Attention.apply(
        exchange, q, k, v, cu_seqlens, max_seqlen, window, deterministic, overlap, train
    )


def _pipeline(
    exchange: CEExchange,
    inputs: Tensors,
    compute: Callable[..., Tensors],
    *,
    backward: bool,
    overlap: bool,
) -> Tensors:
    # forward 按 head 聚合 QKV、按 token 发回 O，backward 则聚合 dO、发回 dQKV。
    received = exchange.begin(inputs, backward=backward)
    streams = exchange.compute_streams
    if not overlap:
        exchange.main.wait_stream(exchange.transfer)
    for g, stream in enumerate(streams):
        # 串行对照等所有输入就绪，再依次执行每组计算和回传。
        stream.wait_stream(exchange.main if overlap or g == 0 else streams[g - 1])
        with torch.cuda.stream(stream):
            exchange.wait_input(stream, g if overlap else exchange.num_groups - 1)
            block = tuple(t.chunk(exchange.num_groups, dim=1)[g] for t in received)
            result = compute(g, *block)
            exchange.send_group(stream, g, result, backward=backward)
    for stream in streams:
        exchange.main.wait_stream(stream)
    return exchange.finish(backward=backward)


class _Attention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        exchange: CEExchange,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu: torch.Tensor,
        longest: int,
        window: tuple[int, int],
        deterministic: bool,
        overlap: bool,
        train: bool,
    ) -> torch.Tensor:
        saved = []

        def attend(g: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> Tensors:
            # 训练必须保留本次的激活，后续 forward 可能在 backward 前复用通信区。
            if train:
                q, k, v = q.clone(), k.clone(), v.clone()
            result = flash_attn_varlen_func(
                q,
                k,
                v,
                cu,
                cu,
                longest,
                longest,
                causal=True,
                window_size=window,
                deterministic=deterministic,
                return_attn_probs=train,
            )
            if train:
                out, lse = result
                saved.extend((q, k, v, out, lse))
                return (out,)
            return (result,)

        (output,) = _pipeline(exchange, (q, k, v), attend, backward=False, overlap=overlap)
        if train:
            ctx.save_for_backward(cu, *saved)
            ctx.exchange = exchange
            ctx.overlap = overlap
            ctx.longest = longest
            ctx.window = window
            ctx.deterministic = deterministic
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad: torch.Tensor) -> tuple:
        cu, *saved = ctx.saved_tensors

        def backward_group(g: int, do: torch.Tensor) -> Tensors:
            # 按 FA3 3.0.1 varlen 的调用约定，梯度写入传入的 dq、dk、dv。
            q, k, v, out, lse = saved[g * 5 : (g + 1) * 5]
            dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
            _flash_attn_backward(
                do,
                q,
                k,
                v,
                out,
                lse,
                cu_seqlens_q=cu,
                cu_seqlens_k=cu,
                max_seqlen_q=ctx.longest,
                max_seqlen_k=ctx.longest,
                dq=dq,
                dk=dk,
                dv=dv,
                softmax_scale=q.size(-1) ** -0.5,
                is_causal=True,
                window_size_left=ctx.window[0],
                window_size_right=ctx.window[1],
                deterministic=ctx.deterministic,
            )
            return dq, dk, dv

        grads = _pipeline(
            ctx.exchange, (grad.contiguous(),), backward_group, backward=True, overlap=ctx.overlap
        )
        return (None, *grads, None, None, None, None, None, None)
