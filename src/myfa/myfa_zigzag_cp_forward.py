"""Interprocess NVLink copy-engine exchange for the two-rank forward benchmark."""

import ctypes as ct

import torch
import torch.distributed as dist

from .zigzag_tile import tile_forward


class _IpcHandle(ct.Structure):
    _fields_ = [('data', ct.c_ubyte * 64)]


def _call(fn, *args):
    error = fn(*args)
    if error:
        raise RuntimeError(f'{fn.__name__} returned CUDA error {error}')


class _DeviceBytes:
    def __init__(self, ptr, nbytes):
        self.__cuda_array_interface__ = {
            'shape': (nbytes,),
            'typestr': '|u1',
            'data': (ptr, False),
            'version': 3,
        }


class MyfaZigzagCPForward:
    """Forward-only BF16 causal MHA with per-head sinks on two CUDA P2P ranks.

    Construct collectively with an example local K tensor [local_tokens, heads, 128].
    Split the global sequence into four equal blocks. Rank 0 owns [0, 3] and
    rank 1 owns [1, 2]. Each forward accepts fresh contiguous Q/K/V in that order
    and returns local O. Call forward in matching order on both ranks, using
    the same compute stream per rank. Call close collectively after the last use.
    """

    def __init__(self, k, group, *, split_at=None):
        if dist.get_world_size(group) != 2:
            raise ValueError('zigzag CP requires two ranks')
        if (
            not k.is_cuda
            or k.dtype != torch.bfloat16
            or not k.is_contiguous()
            or k.ndim != 3
            or k.size(2) != 128
            or not k.size(0)
            or k.size(0) % 256
        ):
            raise ValueError('expected contiguous BF16 CUDA K [multiple of 256, heads, 128]')
        if k.device.index != torch.cuda.current_device():
            raise ValueError(
                "set the current CUDA device to this rank's device before construction"
            )
        if split_at is None:
            split_at = k.size(0) // 2
        self.rank = dist.get_rank(group)
        self.group = group
        self.driver = drv = ct.CDLL('libcuda.so.1')
        self.nbytes = k.nbytes
        self.send_bytes = self.nbytes if self.rank == 1 else self.nbytes // 2
        self.split_at = split_at
        if not 0 <= split_at <= k.size(0) // 2 or split_at % 128:
            raise ValueError(
                'KV split must be tile-aligned and within the first half of the local shard'
            )
        self.chunk_bytes = split_at * k.stride(0) * k.element_size()
        total = 2 * self.nbytes + 12
        ptr = ct.c_uint64()
        _call(drv.cuMemAlloc_v2, ct.byref(ptr), ct.c_size_t(total))
        self.local_ptr = ptr.value
        handle = _IpcHandle()
        _call(drv.cuIpcGetMemHandle, ct.byref(handle), ptr)
        handles = [None, None]
        dist.all_gather_object(handles, bytes(handle), group=group)
        peer_handle = _IpcHandle.from_buffer_copy(handles[1 - self.rank])
        peer_ptr = ct.c_uint64()
        _call(drv.cuIpcOpenMemHandle_v2, ct.byref(peer_ptr), peer_handle, 1)
        self.peer_ptr = peer_ptr.value
        raw = torch.as_tensor(_DeviceBytes(self.local_ptr, total), device=k.device)
        assert raw.data_ptr() == self.local_ptr
        self.local_k, self.local_v = raw[: 2 * self.nbytes].view(k.dtype).view(2, *k.shape).unbind()
        self.ready = raw[2 * self.nbytes :].view(torch.int32)
        self.ready.zero_()
        torch.cuda.synchronize(k.device)
        dist.barrier(group=group)

        self.copy = drv.cuMemcpyDtoDAsync_v2
        self.copy.argtypes = [ct.c_uint64, ct.c_uint64, ct.c_size_t, ct.c_void_p]
        self.write = drv.cuStreamWriteValue32_v2
        self.wait = drv.cuStreamWaitValue32_v2
        for fn in (self.write, self.wait):
            fn.argtypes = [ct.c_void_p, ct.c_uint64, ct.c_uint32, ct.c_uint32]
        self.transfer = torch.cuda.Stream(device=k.device)
        self.generation = 0

    def begin(self, k, v, compute):
        if not (k.is_contiguous() and v.is_contiguous() and k.nbytes == v.nbytes == self.nbytes):
            raise ValueError('PeerExchange requires two contiguous equal-size K/V tensors')
        self.generation += 1
        gen = self.generation
        self.transfer.wait_stream(compute)
        stream = self.transfer.cuda_stream
        peer_ready = self.peer_ptr + 2 * self.nbytes
        if gen > 1:
            # The destination owns its done flag and advances it after the last read.
            _call(self.wait, stream, peer_ready + 8, gen - 1, 0)
        first = min(self.chunk_bytes, self.send_bytes) if self.split_at else self.send_bytes
        _call(self.copy, self.peer_ptr, k.data_ptr(), first, stream)
        _call(self.copy, self.peer_ptr + self.nbytes, v.data_ptr(), first, stream)
        _call(self.write, stream, peer_ready, gen, 0)
        if self.split_at:
            rest = self.send_bytes - first
            if rest:
                _call(self.copy, self.peer_ptr + first, k.data_ptr() + first, rest, stream)
                _call(
                    self.copy,
                    self.peer_ptr + self.nbytes + first,
                    v.data_ptr() + first,
                    rest,
                    stream,
                )
            _call(self.write, stream, peer_ready + 4, gen, 0)
        return gen

    def wait_received(self, compute, generation):
        _call(
            self.wait,
            compute.cuda_stream,
            self.ready.data_ptr() + (4 if self.split_at else 0),
            generation,
            0,
        )

    def finish(self, compute, generation):
        _call(self.write, compute.cuda_stream, self.ready.data_ptr() + 8, generation, 0)
        compute.wait_stream(self.transfer)

    @torch.no_grad()
    def forward(self, q, k, v, sinks, *, overlap=True):
        """Use local KV first and acquire each published remote region before reading it."""
        compute = torch.cuda.current_stream(q.device)
        if any(
            t.shape != self.local_k.shape
            or t.dtype != torch.bfloat16
            or t.device != self.local_k.device
            or not t.is_contiguous()
            for t in (q, k, v)
        ):
            raise ValueError(
                'Q/K/V must match the device, BF16 dtype, shape and layout of the example K'
            )
        if (
            sinks.shape != (q.size(1),)
            or sinks.dtype != q.dtype
            or sinks.device != q.device
            or not sinks.is_contiguous()
        ):
            raise ValueError('expected a contiguous BF16 sink vector with one element per head')
        out = torch.empty_like(q)
        generation = self.begin(k, v, compute)
        if not overlap:
            compute.wait_stream(self.transfer)
            self.wait_received(compute, generation)
        tile_forward(
            q,
            k,
            v,
            self.local_k,
            self.local_v,
            sinks,
            out,
            self.rank,
            ready=self.ready,
            epoch=generation,
            split_at=self.split_at,
        )
        self.finish(compute, generation)
        return out

    def close(self):
        torch.cuda.synchronize(self.local_k.device)
        _call(self.driver.cuIpcCloseMemHandle, ct.c_uint64(self.peer_ptr))
        dist.barrier(group=self.group)
        _call(self.driver.cuMemFree_v2, ct.c_uint64(self.local_ptr))
