"""单机 Ulysses 的 CE 交换。各 rank 按相同顺序复用固定形状的 symmetric memory。"""

from types import TracebackType
from typing import Self

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from cuda.bindings import driver, runtime

Tensors = tuple[torch.Tensor, ...]


def _copy_rows(stream: torch.cuda.Stream, dst: torch.Tensor, src: torch.Tensor) -> None:
    # head slice 占每行连续的一段，两端 token stride 可不同。pitch 和 width 均为字节。
    es = src.element_size()
    (status,) = runtime.cudaMemcpy2DAsync(
        dst.data_ptr(),
        dst.stride(0) * es,
        src.data_ptr(),
        src.stride(0) * es,
        src.size(1) * src.size(2) * es,
        src.size(0),
        runtime.cudaMemcpyKind.cudaMemcpyDefault,
        stream.cuda_stream,
    )
    assert status == 0, status


class _Buffers:
    def __init__(
        self, storage: torch.Tensor, world: int, groups: int, heads: tuple[int, ...], s: int, d: int
    ) -> None:
        # 每个 writer 独占一行 READY、IN[G]、OUT[G]，数据从下一个 128-byte 边界开始。
        count = world * (1 + 2 * groups)
        self.flags = storage[: 2 * count].view(torch.int32).view(world, -1)
        # 只在初始化时取一次指针，避免每次 signal 和 wait 都创建标量 view。
        self.addresses = [[x.data_ptr() for x in row] for row in self.flags]
        sizes = [s * h * d for h in heads]
        data = storage[-sum(sizes) :].split(sizes)
        # 两个布局占用相同空间。forward 接收 QKV，发回 O；backward 接收 dO，发回 dQKV。
        self.gathered = tuple(x.view(s * world, h // world, d) for x, h in zip(data, heads))
        self.local = tuple(x.view(s, h, d) for x, h in zip(data, heads))


class CEExchange:
    """固定 CP group 和 THD 形状的 BF16 通信区。用 with 管理，两端在同一调用流上按序执行。"""

    def __init__(
        self,
        group: dist.ProcessGroup,
        *,
        local_tokens: int,
        q_heads: int,
        kv_heads: int,
        head_dim: int,
        num_groups: int | None = None,
    ) -> None:
        self.group = group
        self.rank, self.world = group.rank(), group.size()
        self.device = torch.device('cuda', torch.cuda.current_device())
        if num_groups is None:
            num_groups = 2 if kv_heads % (2 * self.world) == 0 else 1
        # 对齐后的 buffer 大小相同也可能使用不同的 flag 偏移。先在所有 rank 上核对布局。
        layout = torch.tensor(
            [local_tokens, q_heads, kv_heads, head_dim, num_groups], device=self.device
        )
        layouts = layout.new_empty((self.world, layout.numel()))
        dist.all_gather_single(layouts, layout, group=group)
        assert torch.equal(layouts, layout.expand_as(layouts)), 'CE layout differs across ranks'
        assert self.world > 1 and local_tokens > 0 and head_dim == 128
        assert q_heads > 0 and kv_heads > 0 and q_heads % kv_heads == 0
        assert num_groups > 0 and kv_heads % (self.world * num_groups) == 0, (
            'Each group needs whole KV heads'
        )
        self.num_groups = num_groups
        self.local_tokens, self.head_dim = local_tokens, head_dim
        self.q_heads, self.kv_heads = q_heads, kv_heads
        self.peers = [p for p in range(self.world) if p != self.rank]
        self.main = torch.cuda.current_stream()
        self.transfer = torch.cuda.Stream()
        self.compute_streams = [torch.cuda.Stream() for _ in range(num_groups)]
        self.epoch = 0
        self.closed = False

        heads = (q_heads, kv_heads, kv_heads, q_heads)
        flag_bytes = 4 * self.world * (1 + 2 * num_groups)
        elements = ((flag_bytes + 127) // 128) * 64 + local_tokens * sum(heads) * head_dim
        self.buffer = symm_mem.empty(elements, device=self.device, dtype=torch.bfloat16)
        self.buffer.zero_()
        self.handle = symm_mem.rendezvous(self.buffer, group)
        self.workspace_bytes = self.buffer.nbytes
        self.buffers = [
            _Buffers(
                self.handle.get_buffer(p, (elements,), torch.bfloat16),
                self.world,
                num_groups,
                heads,
                local_tokens,
                head_dim,
            )
            for p in range(self.world)
        ]
        # 按 CP group 内的 rank 缓存 O 的映射地址，避免在每次 forward 构造指针表。
        self.out_ptrs = torch.tensor(
            [buf.local[3].data_ptr() for buf in self.buffers], dtype=torch.int64, device=self.device
        )
        # 所有 rank 清零完成后，peer 才能发布第一轮信号。
        self.main.synchronize()
        dist.barrier(group=group)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        # 释放映射前等所有 peer 停止写入。异常由 launcher 处理，避免单 rank 进入 barrier。
        self.closed = True
        if exc_type is not None:
            return

        # TODO: Device Bubble，然而实际上只在退出的时候需要清理。晚点重写代码就好。
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)

        self.buffers.clear()
        self.handle = None
        self.buffer = None

    def _signal(self, stream: torch.cuda.Stream, peer: int, slot: int) -> None:
        address = self.buffers[peer].addresses[self.rank][slot]
        (status,) = driver.cuStreamWriteValue32(stream.cuda_stream, address, self.epoch, 0)
        assert status == 0, status

    def _wait(self, stream: torch.cuda.Stream, peer: int, slot: int) -> None:
        address = self.buffers[self.rank].addresses[peer][slot]
        (status,) = driver.cuStreamWaitValue32(stream.cuda_stream, address, self.epoch, 0)
        assert status == 0, status

    def check_pack(
        self, cu_seqlens: torch.Tensor, max_seqlen: int, window_size: int | None
    ) -> None:
        """检查 metadata 的布局，前缀和值由 pack 生成端保证。"""
        assert cu_seqlens.device == self.device and cu_seqlens.dtype == torch.int32
        assert cu_seqlens.ndim == 1 and cu_seqlens.is_contiguous()
        assert cu_seqlens.numel() >= 2 and 0 < max_seqlen <= self.world * self.local_tokens
        assert window_size is None or window_size > 0

    def begin(self, inputs: Tensors, *, backward: bool = False) -> Tensors:
        """提交本轮输入交换。消费各组数据前需在对应 stream 上等待输入就绪。"""
        assert not self.closed and torch.cuda.current_stream() == self.main
        assert not torch.cuda.is_current_stream_capturing(), 'CE epochs require eager execution'
        parts = slice(3, 4) if backward else slice(0, 3)
        mine = self.buffers[self.rank]
        for x, target in zip(inputs, mine.local[parts], strict=True):
            assert x.shape == target.shape and x.device == self.device and x.dtype == torch.bfloat16
            assert (
                x.stride(2) == 1
                and x.stride(1) == self.head_dim
                and x.stride(0) >= x.size(1) * self.head_dim
            )
        self.epoch += 1
        assert self.epoch < 2**31
        for p in self.peers:
            self._signal(self.main, p, 0)
        self.transfer.wait_stream(self.main)

        # 本 rank 的 token 行按来源 rank 写入 peer，按组发出 IN。
        rows = slice(self.rank * self.local_tokens, (self.rank + 1) * self.local_tokens)
        for g in range(self.num_groups):
            for p in self.peers:
                if g == 0:
                    self._wait(self.transfer, p, 0)
                for x, dst in zip(inputs, self.buffers[p].gathered[parts]):
                    width = dst.size(1) // self.num_groups
                    src_head = p * dst.size(1) + g * width
                    _copy_rows(
                        self.transfer,
                        dst[rows, g * width : (g + 1) * width],
                        x[:, src_head : src_head + width],
                    )
                self._signal(self.transfer, p, 1 + g)

        # 本地行一次填完，与 peer copy 并行。
        received = mine.gathered[parts]
        for x, dst in zip(inputs, received):
            start = self.rank * dst.size(1)
            dst[rows].copy_(x[:, start : start + dst.size(1)])
        return received

    def wait_input(self, stream: torch.cuda.Stream, g: int) -> None:
        """各 peer 按组顺序发布 IN，等待最后一组即可覆盖全部输入。"""
        for p in self.peers:
            self._wait(stream, p, 1 + g)

    def send_group(
        self, stream: torch.cuda.Stream, g: int, result: Tensors, *, backward: bool
    ) -> None:
        """在计算 stream 上回传一组结果，并通知各 peer。"""
        target = slice(0, 3) if backward else slice(3, 4)
        rows = self.local_tokens
        # 每个 peer 取回自己的 token 行，写到该组拥有的 head 列。
        for p in (*self.peers, self.rank):
            for x, dst in zip(result, self.buffers[p].local[target], strict=True):
                start = (self.rank * self.num_groups + g) * x.size(1)
                columns = dst[:, start : start + x.size(1)]
                source = x[p * rows : (p + 1) * rows]
                if p == self.rank:
                    columns.copy_(source)
                else:
                    _copy_rows(stream, columns, source)
            if p != self.rank:
                self._signal(stream, p, 1 + self.num_groups + g)

    def finish(self, *, backward: bool) -> Tensors:
        """在主 stream 上等待发送和接收完成，返回不与下轮共用 storage 的结果。"""
        self.main.wait_stream(self.transfer)
        for p in self.peers:
            for g in range(self.num_groups):
                self._wait(self.main, p, 1 + self.num_groups + g)
        target = slice(0, 3) if backward else slice(3, 4)
        return tuple(t.clone() for t in self.buffers[self.rank].local[target])

    def finish_direct(self) -> torch.Tensor:
        """单 kernel 在 epilogue 直接写回全部组，每个 peer 只需一次完成通知。"""
        slot = 1 + self.num_groups
        for p in self.peers:
            self._signal(self.main, p, slot)
        self.main.wait_stream(self.transfer)
        for p in self.peers:
            self._wait(self.main, p, slot)
        return self.buffers[self.rank].local[3].clone()
