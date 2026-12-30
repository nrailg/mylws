import pytest
import torch
import torch.nn.functional as F

from my_gemm import my_grouped_mm
from my_gemm.grouped_mm import _grouped_k


def _assert_close(actual: torch.Tensor, reference: torch.Tensor) -> None:
    torch.testing.assert_close(
        actual.detach().cpu(), reference.detach().bfloat16(), rtol=1 / 128, atol=5e-4
    )


@pytest.mark.parametrize(
    ('tokens', 'in_features', 'out_features', 'ends'),
    [
        (147, 64, 128, [5, 5, 136, 147]),
        (1024, 64, 192, [0, 131, 131, 1024]),
        (448, 64, 256, [0, 128, 128, 128, 448, 448]),
        (256, 64, 128, [i // 2 for i in range(1, 513)]),
        (8, 2048, 1024, [2, 2, 6, 8]),
        (8, 512, 2048, [2, 2, 6, 8]),
        (0, 32, 64, [0, 0, 0, 0]),
    ],
    ids=[
        'ragged-tiles',
        'partial-n-tile',
        'aligned-tiles-with-empty-experts',
        '512-experts-with-empty-groups',
        'narrow-projection',
        'wide-projection',
        'empty-input',
    ],
)
def test_grouped_linear(tokens: int, in_features: int, out_features: int, ends: list[int]) -> None:
    """用逐 expert 的 FP32 Linear 核对 2D 输入、3D 权重的输出及两侧梯度。"""
    torch.manual_seed(123)
    x = torch.randn(tokens, in_features, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(
        (len(ends), out_features, in_features),
        device='cuda',
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    offs = torch.tensor(ends, device='cuda', dtype=torch.int32)
    y = my_grouped_mm(x, w.mT.contiguous(), offs=offs)
    dy = torch.randn_like(y)
    y.backward(dy)

    x_ref = x.detach().cpu().float().requires_grad_()
    w_ref = w.detach().cpu().float().requires_grad_()
    parts = []
    start = 0
    for expert, end in enumerate(ends):
        parts.append(F.linear(x_ref[start:end], w_ref[expert]))
        if start == end:
            assert torch.count_nonzero(w.grad[expert]) == 0
        start = end
    y_ref = torch.cat(parts)
    y_ref.backward(dy.cpu().float())
    _assert_close(y, y_ref)
    _assert_close(x.grad, x_ref.grad)
    _assert_close(w.grad, w_ref.grad)


def test_noncontiguous_weight() -> None:
    x = torch.empty(9, 48, device='cuda', dtype=torch.bfloat16)
    w = torch.empty(2, 72, 48, device='cuda', dtype=x.dtype)
    offs = torch.tensor([3, 9], device='cuda', dtype=torch.int32)
    with pytest.raises(AssertionError, match='mat_b must be contiguous'):
        my_grouped_mm(x, w.mT, offs=offs)


@pytest.mark.parametrize('a_offset, b_offset', [(1, 0), (0, 1)])
def test_misaligned_views(a_offset: int, b_offset: int) -> None:
    """A 或 B 偏移一个 BF16 时，连续切片也必须触发对齐断言。"""
    a = torch.empty(128 + a_offset, device='cuda', dtype=torch.bfloat16)[a_offset:].view(1, 128)
    b = torch.empty(128 + b_offset, device='cuda', dtype=torch.bfloat16)[b_offset:].view(1, 128, 1)
    offs = torch.tensor([1], device='cuda', dtype=torch.int32)
    with pytest.raises(AssertionError, match='16-byte aligned'):
        my_grouped_mm(a, b, offs=offs)


def test_grid_y_limit() -> None:
    """单个 expert 的 M tile 数决定 grid.y。"""
    tokens = 65_535 * 128
    x = torch.ones((tokens + 1, 8), device='cuda', dtype=torch.bfloat16)
    b = torch.ones((1, 8, 8), device='cuda', dtype=x.dtype)
    offs = torch.tensor([tokens], device='cuda', dtype=torch.int32)
    assert (my_grouped_mm(x[:tokens], b, offs=offs) == 8).all()
    with pytest.raises(RuntimeError, match=r'grid\.y must be <= 65535'):
        my_grouped_mm(x, b, offs=offs + 1)


@pytest.mark.parametrize('large_group', [384, 4096])
def test_grouped_mm_ragged_large_features(large_group: int) -> None:
    """同时核对 group M 和 group K 的空组、完整 tile 和不对齐的尾块。"""
    torch.manual_seed(123)
    sizes = [0, 129, 0, 7, large_group, 63, 64, 0]
    offs = torch.tensor(sizes, device='cuda').cumsum(0, dtype=torch.int32)
    a = torch.randn(sum(sizes), 2048, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn(len(sizes), 2048, 4096, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    c = my_grouped_mm(a, b, offs=offs)
    dc = torch.randn_like(c)
    da, db = torch.autograd.grad(c, (a, b), dc)
    if torch.cuda.get_device_capability(a.device) == (9, 0):
        # 同一个 CTA 会跨过空组和不满 BM 的组，完整块的 barrier 仍需配对。
        persistent_db = _grouped_k(a.detach(), dc, offs, persistent=True)
        assert torch.equal(persistent_db.view(torch.int16), db.view(torch.int16))

    start = 0
    for i, size in enumerate(sizes):
        rows = slice(start, start + size)
        a_i, b_i, dc_i = a.detach()[rows], b.detach()[i], dc[rows]
        torch.testing.assert_close(c[rows], a_i @ b_i, rtol=1 / 128, atol=5e-4)
        torch.testing.assert_close(da[rows], dc_i @ b_i.T, rtol=1 / 128, atol=5e-4)
        torch.testing.assert_close(db[i], a_i.T @ dc_i, rtol=1 / 128, atol=5e-4)
        start += size
