"""Optional cuDNN frontend baseline with native sink and bottom-right causality."""
import cudnn
import torch
import torch.distributed as dist


class NativeSDPA:
    def __init__(self, q_len, k_len, heads, dim, device, handle):
        self.graph = cudnn.pygraph(
            io_data_type=cudnn.data_type.BFLOAT16,
            intermediate_data_type=cudnn.data_type.FLOAT,
            compute_data_type=cudnn.data_type.FLOAT,
            handle=handle,
        )

        def token_tensor(length):
            return self.graph.tensor(
                dim=[1, heads, length, dim],
                stride=[length * heads * dim, dim, heads * dim, 1],
            )

        q = token_tensor(q_len)
        k, v = token_tensor(k_len), token_tensor(k_len)
        sink = self.graph.tensor(dim=[1, heads, 1, 1], stride=[heads, 1, 1, 1],
                                 data_type=cudnn.data_type.FLOAT)
        out, _ = self.graph.sdpa(q, k, v, generate_stats=False, attn_scale=dim ** -0.5,
                                 use_causal_mask_bottom_right=True, sink_token=sink)
        out.set_output(True).set_dim(q.get_dim()).set_stride(q.get_stride())
        self.graph.build([cudnn.heur_mode.A])
        self.workspace = torch.empty(self.graph.get_workspace_size(), device=device, dtype=torch.uint8)
        self.args = (q, k, v, sink, out)

    def __call__(self, q, k, v, sink, out):
        self.graph.execute(dict(zip(self.args, (q, k, v, sink, out))), self.workspace)


class NativeFirst:
    def __init__(self, group, local_length, heads, dim, device):
        self.group = group
        self.rank = dist.get_rank(group)
        self.peer = dist.get_global_rank(group, 1 - self.rank)
        self.block = local_length // 2
        self.handle = cudnn.create_handle()
        cudnn.set_stream(self.handle, torch.cuda.current_stream(device).cuda_stream)
        self.first = None
        if self.rank == 0:
            self.first = NativeSDPA(self.block, self.block, heads, dim, device, self.handle)
        self.tail = NativeSDPA(
            self.block if self.rank == 0 else local_length,
            (4 - self.rank) * self.block, heads, dim, device, self.handle,
        )
        self.k = torch.empty((4 - self.rank) * self.block, heads, dim, device=device,
                             dtype=torch.bfloat16)
        self.v = torch.empty_like(self.k)

    def forward(self, q, k, v, sink):
        b = self.block
        send = slice(0, b) if self.rank == 0 else slice(None)
        recv = slice(b, 3 * b) if self.rank == 0 else slice(0, b)
        works = dist.batch_isend_irecv([
            dist.P2POp(dist.isend, k[send], self.peer, self.group),
            dist.P2POp(dist.irecv, self.k[recv], self.peer, self.group),
            dist.P2POp(dist.isend, v[send], self.peer, self.group),
            dist.P2POp(dist.irecv, self.v[recv], self.peer, self.group),
        ])
        # The NCCL receive writes directly into the final global-sequence slots.
        # Assemble disjoint local slots and convert the sink while NCCL is active.
        for full, local in ((self.k, k), (self.v, v)):
            if self.rank == 0:
                full[:b].copy_(local[:b])
                full[3 * b:].copy_(local[b:])
            else:
                full[b:].copy_(local)
        out = torch.empty_like(q)
        sink_float = sink.float()
        for work in works:
            work.wait()
        if self.rank == 0:
            self.first(q[:b], k[:b], v[:b], sink_float, out[:b])
            self.tail(q[b:], self.k, self.v, sink_float, out[b:])
        else:
            self.tail(q, self.k, self.v, sink_float, out)
        return out
