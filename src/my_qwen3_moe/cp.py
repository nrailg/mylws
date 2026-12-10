# AI 写的 CP 逻辑非常有问题，没有 THD，后续测试的时候先在 EP 测试做完优化，晚点再来改这里。
"""BSHD zigzag context parallelism for Qwen3 MoE using Llama 3 all-gather KV and FA4."""

from functools import partial
from types import MethodType
from typing import TYPE_CHECKING, Unpack

import torch
import torch.distributed as dist
from flash_attn.cute.interface import (
    _flash_attn_bwd,  # type: ignore
    _flash_attn_fwd,  # type: ignore
)
from torch.distributed.device_mesh import DeviceMesh
from transformers.models.qwen3_moe.modeling_qwen3_moe import (
    Cache,
    FlashAttentionKwargs,
    Qwen3MoeAttention,
    Qwen3MoeForCausalLM,
    apply_rotary_pos_emb,
)

if TYPE_CHECKING:
    from .para import ParaMeshes


def chunk_data_for_cp(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    mbs: int,
    meshes: 'ParaMeshes',
    rank: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """按固定 DP rank 和当前 CP group 做 BSHD zigzag 切分（支持 mbs >= 1）。"""
    seq_len = input_ids.size(1)
    dp_rank = rank // meshes.cp_size
    sample_slice = slice(dp_rank, None, meshes.dp_size)
    tokens = input_ids[sample_slice].reshape(-1, mbs, seq_len).to(device)
    targets = labels[sample_slice].reshape(-1, mbs, seq_len).to(device)
    if meshes.cp_size == 1:
        return (
            tokens,  # [num_mb, mbs, seq_len]
            targets,  # [num_mb, mbs, seq_len]
            None,
        )

    cp_size = meshes.cp_size
    cp_rank = meshes.cp_mesh.get_local_rank()
    num_chunks = 2 * cp_size
    assert seq_len % num_chunks == 0, 'seq_len must be divisible by 2 * cp_size'
    chunk_size = seq_len // num_chunks
    chunk_ids = [cp_rank, num_chunks - 1 - cp_rank]

    tokens = (
        tokens.view(-1, mbs, num_chunks, chunk_size)[:, :, chunk_ids, :].flatten(2).contiguous()
    )
    targets = (
        targets.view(-1, mbs, num_chunks, chunk_size)[:, :, chunk_ids, :].flatten(2).contiguous()
    )
    position_ids = (
        torch.arange(seq_len, device=device)
        .view(num_chunks, chunk_size)[chunk_ids]
        .reshape(1, -1)
        .contiguous()
    )
    return (
        tokens,  # [num_mb, mbs, seq_len // cp_size]
        targets,  # [num_mb, mbs, seq_len // cp_size]
        position_ids,  # [1, seq_len // cp_size]
    )


class Comm:
    """Async all-gather helper mirroring ring_flash_attn.utils.Comm."""

    def __init__(self, process_group: dist.ProcessGroup):
        self._process_group = process_group
        self._reqs: list[dist.Work] = []

    def all_gather(self, output_tensor: torch.Tensor, input_tensor: torch.Tensor) -> None:
        req = dist.all_gather_into_tensor(
            output_tensor, input_tensor, group=self._process_group, async_op=True
        )
        if req is not None:
            self._reqs.append(req)

    def wait(self) -> None:
        for req in self._reqs:
            req.wait()
        self._reqs.clear()


def _unzigzag_kv(buf: torch.Tensor) -> torch.Tensor:
    """将 all-gather 后的 zigzag buffer [cp, B, 2, chunk, Hk, D] 还原为时间序 [B, S, Hk, D]。"""
    first = buf[:, :, 0]  # 块 0 .. cp - 1
    second = buf[:, :, 1].flip(0)  # 块 cp .. 2*cp - 1
    return torch.cat((first, second), dim=0).transpose(0, 1).flatten(1, 2).contiguous()


def _zigzag_dkv(dst: torch.Tensor, src: torch.Tensor) -> None:
    """将时间序梯度 [B, S, Hk, D] 写回 zigzag buffer [cp, B, 2, chunk, Hk, D]。"""
    cp_size, batch_size, _, chunk, heads_k, head_dim = dst.shape
    chunks = src.view(batch_size, 2 * cp_size, chunk, heads_k, head_dim).transpose(0, 1)
    dst[:, :, 0].copy_(chunks[:cp_size])
    dst[:, :, 1].copy_(chunks[cp_size:].flip(0))


def llama3_flash_attn_forward(
    process_group: dist.ProcessGroup,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    heads_k_stride: int,
    softmax_scale: float,
    causal: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_list = []
    lse_list = []

    batch_size, local_seq, nheads, head_dim = q.shape
    assert local_seq % 2 == 0
    chunk = local_seq // 2
    nheads_k = k.shape[2]
    assert nheads_k % heads_k_stride == 0

    world_size = dist.get_world_size(process_group)
    cp_rank = dist.get_rank(process_group)
    num_chunks = 2 * world_size
    k_len_0 = (cp_rank + 1 if causal else num_chunks) * chunk
    k_len_1 = (num_chunks - cp_rank if causal else num_chunks) * chunk

    kv_buffer = torch.empty(
        (2, world_size, batch_size, 2, chunk, heads_k_stride, head_dim),
        dtype=k.dtype,
        device=k.device,
    )
    kv_buffer_copy = torch.empty_like(kv_buffer)

    k_0 = k[:, :, :heads_k_stride].contiguous()
    v_0 = v[:, :, :heads_k_stride].contiguous()
    comm = Comm(process_group)

    comm.all_gather(kv_buffer_copy[0], k_0)
    comm.all_gather(kv_buffer_copy[1], v_0)

    for i in range(0, nheads_k, heads_k_stride):
        comm.wait()
        kv_buffer, kv_buffer_copy = kv_buffer_copy, kv_buffer

        if i < nheads_k - heads_k_stride:
            # all_gather the next kv slice
            kv_slice_left = i + heads_k_stride
            kv_slice_right = kv_slice_left + heads_k_stride
            send_k = k[:, :, kv_slice_left:kv_slice_right].contiguous()
            send_v = v[:, :, kv_slice_left:kv_slice_right].contiguous()
            comm.all_gather(kv_buffer_copy[0], send_k)
            comm.all_gather(kv_buffer_copy[1], send_v)

        q_slice = slice(i * nheads // nheads_k, (i + heads_k_stride) * nheads // nheads_k)
        q_i = q[:, :, q_slice]
        k_full = _unzigzag_kv(kv_buffer[0])
        v_full = _unzigzag_kv(kv_buffer[1])

        out_0, lse_0, *_ = _flash_attn_fwd(
            q_i[:, :chunk],
            k_full[:, :k_len_0],
            v_full[:, :k_len_0],
            softmax_scale=softmax_scale,
            causal=causal,
            return_lse=True,
        )
        out_1, lse_1, *_ = _flash_attn_fwd(
            q_i[:, chunk:],
            k_full[:, :k_len_1],
            v_full[:, :k_len_1],
            softmax_scale=softmax_scale,
            causal=causal,
            return_lse=True,
        )
        out_list.append(torch.cat((out_0, out_1), dim=1))
        lse_list.append(torch.cat((lse_0, lse_1), dim=2))

    out = torch.cat(out_list, dim=2)
    lse = torch.cat(lse_list, dim=1)
    return out, lse


def llama3_flash_attn_backward(
    process_group: dist.ProcessGroup,
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    heads_k_stride: int,
    softmax_scale: float,
    causal: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size, local_seq, nheads, head_dim = q.shape
    assert local_seq % 2 == 0
    chunk = local_seq // 2
    nheads_k = k.shape[2]
    assert nheads_k % heads_k_stride == 0

    world_size = dist.get_world_size(process_group)
    cp_rank = dist.get_rank(process_group)
    num_chunks = 2 * world_size
    seq_len = num_chunks * chunk
    k_len_0 = (cp_rank + 1 if causal else num_chunks) * chunk
    k_len_1 = (num_chunks - cp_rank if causal else num_chunks) * chunk

    kv_buffer = torch.empty(
        (2, world_size, batch_size, 2, chunk, heads_k_stride, head_dim),
        dtype=k.dtype,
        device=k.device,
    )
    kv_buffer_copy = torch.empty_like(kv_buffer)
    dkv_buffer = torch.empty_like(kv_buffer)
    dkv_full = torch.empty(
        (2, batch_size, seq_len, heads_k_stride, head_dim),
        dtype=k.dtype,
        device=k.device,
    )

    if heads_k_stride != nheads_k:
        kv_contiguous_buffer = torch.empty(
            (2, batch_size, local_seq, heads_k_stride, head_dim),
            dtype=k.dtype,
            device=k.device,
        )

    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)

    comm = Comm(process_group)

    k_0 = k[:, :, :heads_k_stride].contiguous()
    v_0 = v[:, :, :heads_k_stride].contiguous()
    comm.all_gather(kv_buffer_copy[0], k_0)
    comm.all_gather(kv_buffer_copy[1], v_0)

    for i in range(0, nheads_k, heads_k_stride):
        q_slice = slice(i * nheads // nheads_k, (i + heads_k_stride) * nheads // nheads_k)
        q_i = q[:, :, q_slice]
        dout_i = dout[:, :, q_slice]
        out_i = out[:, :, q_slice]
        dq_i = dq[:, :, q_slice]
        lse_i = softmax_lse[:, q_slice]

        comm.wait()
        kv_buffer, kv_buffer_copy = kv_buffer_copy, kv_buffer

        if i < nheads_k - heads_k_stride:
            # all_gather the next kv slice
            kv_slice_left = i + heads_k_stride
            kv_slice_right = kv_slice_left + heads_k_stride
            send_k = k[:, :, kv_slice_left:kv_slice_right].contiguous()
            send_v = v[:, :, kv_slice_left:kv_slice_right].contiguous()
            comm.all_gather(kv_buffer_copy[0], send_k)
            comm.all_gather(kv_buffer_copy[1], send_v)

        k_full = _unzigzag_kv(kv_buffer[0])
        v_full = _unzigzag_kv(kv_buffer[1])

        dq_0, dk_0, dv_0 = _flash_attn_bwd(
            q_i[:, :chunk],
            k_full[:, :k_len_0],
            v_full[:, :k_len_0],
            out_i[:, :chunk],
            dout_i[:, :chunk],
            lse_i[:, :, :chunk].contiguous(),
            softmax_scale=softmax_scale,
            causal=causal,
        )
        dq_1, dk_1, dv_1 = _flash_attn_bwd(
            q_i[:, chunk:],
            k_full[:, :k_len_1],
            v_full[:, :k_len_1],
            out_i[:, chunk:],
            dout_i[:, chunk:],
            lse_i[:, :, chunk:].contiguous(),
            softmax_scale=softmax_scale,
            causal=causal,
        )
        dq_i[:, :chunk].copy_(dq_0)
        dq_i[:, chunk:].copy_(dq_1)

        dkv_full.zero_()
        dkv_full[0, :, :k_len_1] = dk_1
        dkv_full[0, :, :k_len_0] += dk_0
        dkv_full[1, :, :k_len_1] = dv_1
        dkv_full[1, :, :k_len_0] += dv_0
        _zigzag_dkv(dkv_buffer[0], dkv_full[0])
        _zigzag_dkv(dkv_buffer[1], dkv_full[1])

        if heads_k_stride != nheads_k:
            # reduce_scatter needs contiguous buffer
            dk_i = kv_contiguous_buffer[0]
            dv_i = kv_contiguous_buffer[1]
        else:
            dk_i = dk
            dv_i = dv

        dist.reduce_scatter_tensor(dk_i, dkv_buffer[0], group=process_group)
        dist.reduce_scatter_tensor(dv_i, dkv_buffer[1], group=process_group)

        if heads_k_stride != nheads_k:
            dk[:, :, i : i + heads_k_stride] = dk_i
            dv[:, :, i : i + heads_k_stride] = dv_i

    return dq, dk, dv


class Llama3FlashAttnFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        heads_k_stride: int,
        softmax_scale: float,
        causal: bool,
        group: dist.ProcessGroup,
    ) -> torch.Tensor:
        k = k.contiguous()
        v = v.contiguous()
        out, softmax_lse = llama3_flash_attn_forward(
            group,
            q,
            k,
            v,
            heads_k_stride=heads_k_stride,
            softmax_scale=softmax_scale,
            causal=causal,
        )
        ctx.save_for_backward(q, k, v, out, softmax_lse)
        ctx.heads_k_stride = heads_k_stride
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        ctx.group = group
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        q, k, v, out, softmax_lse = ctx.saved_tensors
        dq, dk, dv = llama3_flash_attn_backward(
            ctx.group,
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            heads_k_stride=ctx.heads_k_stride,
            softmax_scale=ctx.softmax_scale,
            causal=ctx.causal,
        )
        return dq, dk, dv, None, None, None, None


def cp_attention_forward(
    self: Qwen3MoeAttention,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    past_key_values: Cache | None = None,
    *,
    cp_group: dist.ProcessGroup,
    heads_k_stride: int = 1,
    **kwargs: Unpack[FlashAttentionKwargs],
) -> tuple[torch.Tensor, torch.Tensor | None]:
    assert past_key_values is None and not kwargs.get('use_cache')
    assert attention_mask is None
    assert self.sliding_window is None and (not self.training or self.attention_dropout == 0)

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    q = self.q_norm(self.q_proj(hidden_states).view(hidden_shape))  # [B, S_local, Hq, D]
    k = self.k_norm(self.k_proj(hidden_states).view(hidden_shape))  # [B, S_local, Hkv, D]
    v = self.v_proj(hidden_states).view(hidden_shape)  # [B, S_local, Hkv, D]

    cos, sin = position_embeddings
    q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=2)

    kernel_dtype = torch.float16 if q.dtype == torch.float32 else q.dtype
    attn_output = Llama3FlashAttnFunc.apply(
        q.to(kernel_dtype),
        k.to(kernel_dtype),
        v.to(kernel_dtype),
        heads_k_stride,
        self.scaling,
        True,
        cp_group,
    ).to(q.dtype)

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, None


def patch_attn(model: Qwen3MoeForCausalLM, cp_mesh: DeviceMesh) -> None:
    """cp_size == 1 保留原版 attention，cp_size > 1 替换为 Llama 3 CP attention。"""
    if cp_mesh.size() == 1:
        return
    cp_group = cp_mesh.get_group()
    for layer in model.model.layers:
        attention = layer.self_attn
        attention.forward = MethodType(partial(cp_attention_forward, cp_group=cp_group), attention)
