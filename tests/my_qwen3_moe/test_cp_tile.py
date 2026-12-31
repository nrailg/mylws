"""多卡上验证 TileLang 的 CTA 等待和直接写回。"""

from itertools import accumulate
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from flash_attn_interface import flash_attn_varlen_func

from my_qwen3_moe_cp_ceo.ce_exchange import CEExchange
from my_qwen3_moe_cp_ceo.cp_ceo import attn_cp_ceo_ulysses
from my_qwen3_moe_cp_ceo.cp_ceo_tl import attn_cp_ceo_ulysses_tl


@torch.no_grad()
def _worker(rank: int, world: int, init_method: str) -> None:
    device = torch.device('cuda', rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        'nccl', init_method=init_method, rank=rank, world_size=world, device_id=device
    )
    try:
        rng = torch.Generator(device=device).manual_seed(42)
        checks = []
        # Qwen3 的 4 个 KV heads 只能分给 CP2 或 CP4。另用 6 个 KV heads
        # 验证 CP3 的双组路径，每卡 32 行，第二条文档首个 tile 覆盖三个 rank。
        if world == 3:
            tokens, q_heads, kv_heads = 96, 48, 6
            cases = [([1, 95], 127)]
        else:
            tokens, q_heads, kv_heads = 4096, 32, 4
            cases = [
                ([4096], None),
                ([1023, 3073], None),
                ([1023, 3073], 512),
                ([1, 2047, 1, 2047], 127),
            ]
        with CEExchange(
            dist.group.WORLD,
            local_tokens=tokens // world,
            q_heads=q_heads,
            kv_heads=kv_heads,
            head_dim=128,
        ) as exchange:
            assert exchange.num_groups == kv_heads // world
            for lengths, window in cases:
                cu = torch.tensor([0, *accumulate(lengths)], device=device, dtype=torch.int32)
                full = [
                    torch.randn(tokens, h, 128, dtype=torch.bfloat16, device=device, generator=rng)
                    for h in (q_heads, kv_heads, kv_heads)
                ]
                if window == 512:
                    # SWA 左端 tile 对部分行完全不可见，后续有效 logits 仍应正常归一化。
                    full[0][:, 0].fill_(4)
                    full[1][:, 0].fill_(-4)
                ref = flash_attn_varlen_func(
                    *full,
                    cu,
                    cu,
                    max(lengths),
                    max(lengths),
                    causal=True,
                    window_size=(-1, -1) if window is None else (window - 1, 0),
                )
                inputs = [x.chunk(world)[rank] for x in full]
                # 连续提交不同输入，防止旧的 flag 或 O 恰好掩盖一次漏写。
                first = attn_cp_ceo_ulysses_tl(
                    exchange, *inputs, cu, max(lengths), window_size=window
                )
                # 在两次单 kernel 调用之间切换到按组回传的 FA3，验证信号复用。
                fa3 = attn_cp_ceo_ulysses(exchange, *inputs, cu, max(lengths), window_size=window)
                inputs[2] = -inputs[2]
                result = attn_cp_ceo_ulysses_tl(
                    exchange, *inputs, cu, max(lengths), window_size=window
                )
                serial = attn_cp_ceo_ulysses_tl(
                    exchange, *inputs, cu, max(lengths), window_size=window, overlap=False
                )
                # 第一条序列的尾块可能读到下一条序列的 K/V。仅把 P mask 成零挡不住 NaN。
                if rank == 0 and len(lengths) > 1:
                    inputs[1][lengths[0]] = torch.nan
                    inputs[2][lengths[0]] = torch.nan
                poisoned = attn_cp_ceo_ulysses_tl(
                    exchange, *inputs, cu, max(lengths), window_size=window
                )
                checks.append(
                    (lengths, window, first, result, serial, poisoned, fa3, ref.chunk(world)[rank])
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


@pytest.mark.parametrize('world', [2, 3, 4])
def test_tile_ulysses(tmp_path: Path, world: int) -> None:
    """对照 FA3 和同一 TileLang kernel 的串行路径，检查完整 pack 和 SWA。"""
    assert torch.cuda.device_count() >= world
    init_method = (tmp_path / 'init').as_uri()
    mp.spawn(_worker, args=(world, init_method), nprocs=world)
