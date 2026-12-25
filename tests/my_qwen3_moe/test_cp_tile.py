"""双卡上验证 TileLang 的 CTA 等待和直接写回。"""

from itertools import accumulate
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from flash_attn_interface import flash_attn_varlen_func

from my_qwen3_moe.ce_exchange import CEExchange
from my_qwen3_moe.cp_ceo import ce_ulysses_attention
from my_qwen3_moe.cp_tile import tile_ulysses_attention


@torch.no_grad()
def _worker(rank: int, init_method: str) -> None:
    device = torch.device('cuda', rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        'nccl', init_method=init_method, rank=rank, world_size=2, device_id=device
    )
    try:
        rng = torch.Generator(device=device).manual_seed(42)
        checks = []
        with CEExchange(
            dist.group.WORLD, local_tokens=2048, q_heads=32, kv_heads=4, head_dim=128, num_groups=2
        ) as exchange:
            # 包含跨 rank 的 tile、单 token 文档、非对齐的 SWA 和 shard 边界。
            for lengths, window in [
                ([4096], None),
                ([1023, 3073], None),
                ([1023, 3073], 512),
                ([1, 2047, 1, 2047], 127),
            ]:
                cu = torch.tensor([0, *accumulate(lengths)], device=device, dtype=torch.int32)
                full = [
                    torch.randn(4096, h, 128, dtype=torch.bfloat16, device=device, generator=rng)
                    for h in (32, 4, 4)
                ]
                ref = flash_attn_varlen_func(
                    *full,
                    cu,
                    cu,
                    max(lengths),
                    max(lengths),
                    causal=True,
                    window_size=(-1, -1) if window is None else (window - 1, 0),
                )
                inputs = [x.chunk(2)[rank] for x in full]
                # 连续提交不同输入，防止旧的 flag 或 O 恰好掩盖一次漏写。
                first = tile_ulysses_attention(
                    exchange, *inputs, cu, max(lengths), window_size=window
                )
                # 在两次单 kernel 调用之间切换到按组回传的 FA3，验证信号复用。
                fa3 = ce_ulysses_attention(exchange, *inputs, cu, max(lengths), window_size=window)
                inputs[2] = -inputs[2]
                result = tile_ulysses_attention(
                    exchange, *inputs, cu, max(lengths), window_size=window
                )
                serial = tile_ulysses_attention(
                    exchange, *inputs, cu, max(lengths), window_size=window, overlap=False
                )
                # 第一条序列的尾块可能读到下一条序列的 V。仅把 P mask 成零挡不住 NaN。
                if rank == 0 and len(lengths) > 1:
                    inputs[2][lengths[0]] = torch.nan
                poisoned = tile_ulysses_attention(
                    exchange, *inputs, cu, max(lengths), window_size=window
                )
                checks.append(
                    (lengths, window, first, result, serial, poisoned, fa3, ref.chunk(2)[rank])
                )

        # 所有通信均完成后再断言，避免另一侧继续等待已经失败的 rank。
        for lengths, window, first, result, serial, poisoned, fa3, expected in checks:
            torch.testing.assert_close(fa3, expected, rtol=0, atol=0)
            torch.testing.assert_close(result, serial, rtol=0, atol=0)
            torch.testing.assert_close(result, -first, rtol=0, atol=0)
            diff = first.float() - expected.float()
            print(
                f'rank={rank} pack={lengths} window={window} max_abs={diff.abs().max().item():.5g} '
                f'rel_l2={(diff.norm() / expected.float().norm()).item():.5g}',
                flush=True,
            )
            torch.testing.assert_close(first, expected, rtol=0.02, atol=0.005)
            if rank == 0 and len(lengths) > 1:
                rows = slice(0, lengths[0])
                torch.testing.assert_close(poisoned[rows], serial[rows], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_tile_ulysses(tmp_path: Path) -> None:
    """对照 FA3 和同一 TileLang kernel 的串行路径，检查完整 pack 和 SWA。"""
    assert torch.cuda.device_count() >= 2
    mp.spawn(_worker, args=((tmp_path / 'init').as_uri(),), nprocs=2)
