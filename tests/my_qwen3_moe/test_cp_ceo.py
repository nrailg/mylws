"""两张 GPU 上用未分片 FA3 验证 CE Ulysses 的输出、梯度和 buffer 复用。"""

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from flash_attn_interface import flash_attn_varlen_func

from my_qwen3_moe.cp_ceo import CEUlysses


def _check_groups(rank: int, groups: int, device: torch.device) -> None:
    # 两个 rank 使用相同的完整 pack，第二条序列跨过 token shard 边界。
    cu = torch.tensor([0, 1023, 4096], dtype=torch.int32, device=device)
    shard = slice(rank * 2048, (rank + 1) * 2048)
    generator = torch.Generator(device=device).manual_seed(42)
    with CEUlysses(
        dist.group.WORLD, local_tokens=2048, q_heads=32, kv_heads=4, head_dim=128, groups=groups
    ) as runner:
        # 两次 forward 用不同的输入，先保留两份计算图，再按原顺序 backward。
        pending = []
        for window in (None, 512):
            full = [
                torch.randn(
                    4096, heads, 128, device=device, dtype=torch.bfloat16, generator=generator
                ).requires_grad_()
                for heads in (32, 4, 4)
            ]
            local = [t[shard].detach().clone().requires_grad_() for t in full]
            with torch.no_grad():
                inference = runner(*local, cu, 3073, window_size=window)
            out = runner(*local, cu, 3073, window_size=window, deterministic=True)
            pending.append((window, full, local, out, inference))

        checks = []
        for window, full, local, out, inference in pending:
            ref = flash_attn_varlen_func(
                *full,
                cu,
                cu,
                3073,
                3073,
                causal=True,
                window_size=(-1, -1) if window is None else (511, 0),
                deterministic=True,
            )
            grad = torch.randn(ref.shape, device=device, dtype=ref.dtype, generator=generator)
            if window is not None:
                # 给 CE 传入最后一维 stride 为 0 的 dO。
                grad = grad[..., :1].expand_as(ref)
            ref_grads = torch.autograd.grad(ref, full, grad.contiguous())
            grads = torch.autograd.grad(out, local, grad[shard])
            checks.append((window, (inference, out, *grads), (ref, ref, *ref_grads)))

        # 后一次 backward 也不能覆盖前一次返回的梯度。
        for window, actual, expected in checks:
            for name, value, target in zip(('inference', 'O', 'dQ', 'dK', 'dV'), actual, expected):
                torch.testing.assert_close(
                    value,
                    target[shard],
                    rtol=0,
                    atol=0,
                    msg=lambda detail: (
                        f'rank={rank} groups={groups} window={window} {name} {detail}'
                    ),
                )


def _worker(rank: int, init_method: str) -> None:
    device = torch.device('cuda', rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        'nccl', init_method=init_method, rank=rank, world_size=2, device_id=device
    )
    try:
        # 两个测试场景共用同一个 NCCL process group，避免重复启动双 GPU 进程。
        # 初始化失败路径：两个 rank 分别用 groups=1 和 groups=2。
        # 即使通信区大小相同，flag 布局也不同，双方都应在发布信号前报错。
        with pytest.raises(AssertionError, match='layout differs'):
            CEUlysses(
                dist.group.WORLD,
                local_tokens=2048,
                q_heads=32,
                kv_heads=4,
                head_dim=128,
                groups=rank + 1,
            )

        # 正常路径：两个 rank 使用相同的 groups，分别验证单组和双组的输出、梯度及 buffer 复用。
        for groups in (1, 2):
            _check_groups(rank, groups, device)
    finally:
        dist.destroy_process_group()


def test_ce_ulysses(tmp_path: Path) -> None:
    """检查单组和双组 CE 的 full causal、SWA 512 计算及跨调用的数据完整性。"""
    assert torch.cuda.device_count() >= 2
    mp.spawn(_worker, args=((tmp_path / 'init').as_uri(),), nprocs=2)
