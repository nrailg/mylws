"""按完整 GQA group 交错执行 CE 交换和 FA3，支持一阶梯度。"""

from collections.abc import Callable
from typing import Any

import torch
from flash_attn_interface import _flash_attn_backward, flash_attn_varlen_func
from torch.autograd.function import once_differentiable

from .ce_exchange import CEExchange, Tensors, _copy_rows


class CEUlysses(CEExchange):
    """单机 packed causal attention，输入和输出均为本地 [T/P, H, D]。"""

    def __init__(
        self,
        group: torch.distributed.ProcessGroup,
        *,
        local_tokens: int,
        q_heads: int,
        kv_heads: int,
        head_dim: int,
        groups: int = 2,
        overlap: bool = True,
    ) -> None:
        super().__init__(
            group,
            local_tokens=local_tokens,
            q_heads=q_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            groups=groups,
        )
        self.overlap = overlap
        self.streams = [torch.cuda.Stream() for _ in range(groups)]

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        *,
        window_size: int | None = None,
        deterministic: bool = False,
    ) -> torch.Tensor:
        """使用完整 pack 的 metadata。各 rank 的调用和反向顺序须一致，直至退出 with。"""
        self._check_pack(cu_seqlens, max_seqlen, window_size)
        window = (-1, -1) if window_size is None else (window_size - 1, 0)
        train = torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v))
        return _Attention.apply(self, q, k, v, cu_seqlens, max_seqlen, window, deterministic, train)

    def _pipeline(
        self, inputs: Tensors, compute: Callable[..., Tensors], *, backward: bool
    ) -> Tensors:
        # 反向交换方向对称：dO 按 head 聚合，FA3 backward 的 dQ/dK/dV 按 token 发回。
        received = self._begin(inputs, backward=backward)
        target = slice(0, 3) if backward else slice(3, 4)
        rows = self.local_tokens
        # 串行对照仍切相同的组，等待全部入站及出站 QKV/dO 后逐组计算并回传。
        if not self.overlap:
            self.main.wait_stream(self.transfer)
        for g, stream in enumerate(self.streams):
            dependency = self.main if self.overlap or g == 0 else self.streams[g - 1]
            stream.wait_stream(dependency)
            with torch.cuda.stream(stream):
                for p in self.peers:
                    self._wait(stream, p, 1 + g if self.overlap else self.groups)
                block = tuple(t.chunk(self.groups, dim=1)[g] for t in received)
                result = compute(g, *block)
                # 每个 peer 取回自己的 token 行，写到该组拥有的 head 列。
                for p in (*self.peers, self.rank):
                    for x, dst in zip(result, self.buffers[p].local[target], strict=True):
                        start = (self.rank * self.groups + g) * x.size(1)
                        columns = dst[:, start : start + x.size(1)]
                        source = x[p * rows : (p + 1) * rows]
                        if p == self.rank:
                            columns.copy_(source)
                        else:
                            _copy_rows(stream, columns, source)
                    if p != self.rank:
                        self._signal(stream, p, 1 + self.groups + g)
        for stream in self.streams:
            self.main.wait_stream(stream)
        return self._finish(self.buffers[self.rank].local[target], signals=self.groups)


class _Attention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        runner: CEUlysses,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu: torch.Tensor,
        longest: int,
        window: tuple[int, int],
        deterministic: bool,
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

        (output,) = runner._pipeline((q, k, v), attend, backward=False)
        if train:
            ctx.save_for_backward(cu, *saved)
            ctx.runner = runner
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

        grads = ctx.runner._pipeline((grad.contiguous(),), backward_group, backward=True)
        return None, *grads, None, None, None, None, None
