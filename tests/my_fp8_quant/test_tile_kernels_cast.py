import torch
from tile_kernels.quant import cast_back, per_block_cast, per_token_cast, per_token_cast_back


def test_tile_kernels_block_cast() -> None:
    """演示每个 128×128 block 一个 scale 的 FP8 cast 和 cast back。"""
    x = torch.randn((256, 384), device="cuda", dtype=torch.float32)
    block_size = (128, 128)

    fp8, scales = per_block_cast(x, "e4m3", block_size)
    restored = cast_back((fp8, scales), "fp32", block_size)

    assert fp8.dtype == torch.float8_e4m3fn and scales.shape == (2, 3)
    assert restored.shape == x.shape and restored.dtype == x.dtype
    assert torch.isfinite(restored).all()


def test_tile_kernels_row_cast() -> None:
    """演示每行一个 scale 的 FP8 cast 和 cast back。"""
    x = torch.randn((256, 384), device="cuda", dtype=torch.float32)
    num_channels = x.size(1)

    fp8, scales = per_token_cast(x, "e4m3", num_channels)
    restored = per_token_cast_back((fp8, scales), "fp32", num_channels)

    assert fp8.dtype == torch.float8_e4m3fn and scales.shape == (x.size(0), 1)
    assert restored.shape == x.shape and restored.dtype == x.dtype
    assert torch.isfinite(restored).all()
