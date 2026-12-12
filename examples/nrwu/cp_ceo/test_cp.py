"""两张 GPU 上对照完整 pack 和 CP2 的 FlashAttention 3 varlen。"""

from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from flash_attn_interface import flash_attn_varlen_func
from torch.distributed.device_mesh import init_device_mesh
from transformers import AttentionInterface, Qwen3MoeConfig, Qwen3MoeForCausalLM

from .cp import FLASH_ATTN_IMPLEMENTATION, patch_attn


def _check_cp(rank: int, init_method: str) -> None:
    device = torch.device('cuda', rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        'nccl', init_method=init_method, rank=rank, world_size=2, device_id=device
    )
    try:
        # 只在 meta 上建立 attention 注册所需的模型结构，不加载权重。
        config = Qwen3MoeConfig(
            num_hidden_layers=1,
            num_attention_heads=32,
            num_key_value_heads=4,
            head_dim=128,
            dtype=torch.bfloat16,
            attn_implementation=FLASH_ATTN_IMPLEMENTATION,
        )
        with torch.device('meta'):
            model = Qwen3MoeForCausalLM(config)
        assert model.config._attn_implementation == 'flash_attention_3'
        patch_attn(model, init_device_mesh('cuda', (2,)))
        attn = model.model.layers[0].self_attn
        assert attn.config._attn_implementation == 'qwen3_moe_ulysses'
        forward = AttentionInterface()[attn.config._attn_implementation]

        # 第二条序列跨过 rank 边界。两张卡生成同一份完整 pack 和上游梯度。
        cu = torch.tensor([0, 1023, 4096], dtype=torch.int32, device=device)
        generator = torch.Generator(device=device).manual_seed(42)
        q, k, v, grad = [
            torch.randn(4096, heads, 128, device=device, dtype=torch.bfloat16, generator=generator)
            for heads in (32, 4, 4, 32)
        ]
        full = [t.requires_grad_() for t in (q, k, v)]
        shard = slice(rank * 2048, (rank + 1) * 2048)
        local = [t[shard].detach().requires_grad_() for t in full]

        # HF attention 接收 [1, H, T/P, D]，返回 [1, T/P, H, D]。
        local_qkv = [t.transpose(0, 1).unsqueeze(0) for t in local]
        for window in (None, 512):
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
            ref_grads = torch.autograd.grad(ref, full, grad)

            out, _ = forward(
                attn,
                *local_qkv,
                attention_mask=None,
                dropout=0.0,
                scaling=attn.scaling,
                sliding_window=window,
                cu_seq_lens_q=cu,
                cu_seq_lens_k=cu,
                max_length_q=3073,
                max_length_k=3073,
                deterministic=True,
            )
            grads = torch.autograd.grad(out[0], local, grad[shard])
            for name, actual, expected in zip(
                ('O', 'dQ', 'dK', 'dV'), (out[0], *grads), (ref, *ref_grads)
            ):
                torch.testing.assert_close(
                    actual,
                    expected[shard],
                    rtol=0,
                    atol=0,
                    msg=lambda detail: f'rank={rank} window={window} {name} {detail}',
                )
    finally:
        dist.destroy_process_group()


def test_ulysses_fa3(tmp_path: Path) -> None:
    """检查 CP2 的 full causal 和 SWA 输出及 Q/K/V 梯度与未分片 FA3 一致。"""
    assert torch.cuda.device_count() >= 2
    mp.spawn(_check_cp, args=((tmp_path / 'init').as_uri(),), nprocs=2)
