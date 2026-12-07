"""Two-rank zigzag forward using cuDNN partial attention and NCCL P2P."""
import torch
import torch.distributed as dist
import triton
import triton.language as tl


@triton.jit
def _finish(yl, ll, yr, lr, sinks, out, n: tl.constexpr, h: tl.constexpr,
            d: tl.constexpr, start: tl.constexpr, rows: tl.constexpr):
    row = tl.program_id(0) * rows + tl.arange(0, rows)
    token, head = row // h, row % h
    col = tl.arange(0, d)
    a = tl.load(ll + head * n + token, mask=token < n, other=0)
    remote_token = token - start
    valid = (remote_token >= 0) & (token < n)
    b = tl.load(lr + head * (n - start) + remote_token, mask=valid, other=-float("inf"))
    c = tl.load(sinks + head).to(tl.float32)
    m = tl.maximum(tl.maximum(a, b), c)
    x, y = tl.exp(a - m), tl.exp(b - m)
    inv = 1.0 / (x + y + tl.exp(c - m))
    lo = tl.load(yl + row[:, None] * d + col[None, :], mask=token[:, None] < n, other=0)
    ro = tl.load(yr + (remote_token * h + head)[:, None] * d + col[None, :],
                 mask=valid[:, None], other=0)
    value = lo * (x * inv)[:, None] + ro * (y * inv)[:, None]
    tl.store(out + row[:, None] * d + col[None, :], value, mask=token[:, None] < n)


def _attention(q, k, v, causal):
    q, k, v = [t.transpose(0, 1).unsqueeze(0) for t in (q, k, v)]
    o, lse, *_ = torch.ops.aten._scaled_dot_product_cudnn_attention(
        q, k, v, None, True, 0.0, causal,
    )
    return o.squeeze(0).transpose(0, 1), lse


class PartialAttention:
    def __init__(self, group, local_length, heads, dim, device, dtype):
        self.group = group
        self.rank = dist.get_rank(group)
        assert dist.get_world_size(group) == 2 and local_length % 2 == 0
        self.peer = dist.get_global_rank(group, 1 - self.rank)
        receive_length = local_length if self.rank == 0 else local_length // 2
        shape = (receive_length, heads, dim)
        self.k_recv = torch.empty(shape, device=device, dtype=dtype)
        self.v_recv = torch.empty_like(self.k_recv)
        self.last_read = None
        self.comm_stream = torch.cuda.Stream(device=device)

    @torch.no_grad()
    def forward(self, q, k, v, sinks, *, overlap=True, compute_first=False):
        m = len(q) // 2
        compute_first = overlap and compute_first
        # Rank 0 owns early A and late D; peer's queries B/C only need A.
        k_send, v_send = (k[:m], v[:m]) if self.rank == 0 else (k, v)
        stream = torch.cuda.current_stream(q.device)
        if self.last_read is not None:
            stream.wait_event(self.last_read)
        transfer = self.comm_stream if compute_first else stream
        if compute_first:
            transfer.wait_stream(stream)
            local_o, local_lse = _attention(q, k, v, True)
        with torch.cuda.stream(transfer):
            works = dist.batch_isend_irecv([
                dist.P2POp(dist.isend, k_send, self.peer, self.group),
                dist.P2POp(dist.irecv, self.k_recv, self.peer, self.group),
                dist.P2POp(dist.isend, v_send, self.peer, self.group),
                dist.P2POp(dist.irecv, self.v_recv, self.peer, self.group),
            ])
        if not overlap:
            for work in works:
                work.wait()
        if not compute_first:
            local_o, local_lse = _attention(q, k, v, True)
        if overlap:
            for work in works:
                work.wait()
        out = self._remote(q, self.k_recv, self.v_recv, sinks, local_o, local_lse)
        self.last_read = stream.record_event()
        return out

    def _remote(self, q, remote_k, remote_v, sinks, local_o, local_lse):
        n, h, d = q.shape
        start = n // 2 if self.rank == 0 else 0
        remote_o, remote_lse = _attention(q[start:], remote_k, remote_v, False)
        out = torch.empty_like(q)
        _finish[(triton.cdiv(n * h, 8),)](
            local_o, local_lse, remote_o, remote_lse, sinks, out, n, h, d, start, 8,
        )
        return out

    @torch.no_grad()
    def ce_forward(self, q, k, v, sinks, exchange, *, overlap):
        stream = torch.cuda.current_stream(q.device)
        generation = exchange.begin(k, v, stream)
        if not overlap:
            stream.wait_stream(exchange.transfer)
            exchange.wait_received(stream, generation)
        local_o, local_lse = _attention(q, k, v, True)
        if overlap:
            exchange.wait_received(stream, generation)
        remote_length = len(k) if self.rank == 0 else len(k) // 2
        out = self._remote(q, exchange.local_k[:remote_length], exchange.local_v[:remote_length],
                           sinks, local_o, local_lse)
        exchange.finish(stream, generation)
        return out
