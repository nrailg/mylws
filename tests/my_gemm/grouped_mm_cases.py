"""构造 grouped GEMM 输入，并为等长分组的 autotune 提供参考结果。"""

from itertools import product

import torch

EXPERTS = 8
SHAPES = list(product((4096, 16384, 32768), (2048, 4096), (2048, 4096)))


def make_inputs(
    m: int, k: int, n: int, *, sizes: list[int] | None = None
) -> tuple[torch.Tensor, ...]:
    if sizes is None:
        assert m % EXPERTS == 0
        sizes = [m // EXPERTS] * EXPERTS
    assert len(sizes) == EXPERTS and sum(sizes) == m and min(sizes) >= 0
    offs = torch.tensor(sizes, device='cuda', dtype=torch.int32).cumsum(0, dtype=torch.int32)
    a = torch.randn(m, k, device='cuda', dtype=torch.bfloat16)
    b = torch.randn(EXPERTS, k, n, device='cuda', dtype=torch.bfloat16)
    dc = torch.randn(m, n, device='cuda', dtype=torch.bfloat16)
    return a, b, dc, offs


def ref_c(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    return torch.bmm(a.view(offs.numel(), -1, a.size(1)), b).flatten(0, 1)


def ref_da(dc: torch.Tensor, b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    return torch.bmm(dc.view(offs.numel(), -1, dc.size(1)), b.mT).flatten(0, 1)


def ref_db(a: torch.Tensor, dc: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    groups = offs.numel()
    return torch.bmm(a.view(groups, -1, a.size(1)).mT, dc.view(groups, -1, dc.size(1)))


def check(actual: torch.Tensor, reference: torch.Tensor) -> None:
    error = torch.linalg.vector_norm(actual.float() - reference.float())
    relative_l2 = (error / torch.linalg.vector_norm(reference.float())).item()
    assert relative_l2 < 0.005, relative_l2
