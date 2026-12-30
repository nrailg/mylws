"""在 H20 上测量 C = A @ B、两个梯度以及完整 backward。"""

from argparse import ArgumentParser
from collections.abc import Callable
from statistics import median

import deep_gemm
import torch
from grouped_mm_cases import EXPERTS, SHAPES, check, make_inputs

from my_gemm.grouped_mm import _grouped_k, _grouped_m, my_grouped_mm


def _median_ms(run: Callable[[], object], reset: Callable[[], object] | None = None) -> float:
    for _ in range(5):
        if reset is not None:
            reset()
        run()

    # 每次调用单独记录 Event，便于把 group K 累加器的清零移到计时区间外。
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(10)
    ]
    samples = []
    for _ in range(7):
        for start, end in events:
            if reset is not None:
                reset()
            start.record()
            run()
            end.record()
        events[-1][1].synchronize()
        samples.append(sum(start.elapsed_time(end) for start, end in events) / len(events))
    return median(samples)


# 每行合计 32 份，最小的 M=4096 时每份刚好满足 DeepGEMM 的 128 行对齐。
DISTRIBUTIONS = {
    'uniform': [4, 4, 4, 4, 4, 4, 4, 4],
    'skewed': [8, 2, 5, 3, 4, 1, 6, 3],
    'heavy': [16, 4, 3, 3, 2, 2, 1, 1],
    'heavy_last': [1, 1, 2, 2, 3, 3, 4, 16],
    'empty': [16, 0, 4, 3, 3, 3, 3, 0],
    'ragged': [8, 2, 5, 3, 4, 1, 6, 3],
}


def _pad_rows(x: torch.Tensor, sizes: list[int], aligned: list[int]) -> torch.Tensor:
    if sizes == aligned:
        return x
    padded = x.new_zeros(sum(aligned), x.size(1))
    for src, dst in zip(x.split(sizes), padded.split(aligned), strict=True):
        dst[: src.size(0)].copy_(src)
    return padded


def expert_sizes(m: int, distribution: str) -> list[int]:
    """两个 benchmark 共用相同的分组边界。"""
    sizes = [weight * (m // 32) for weight in DISTRIBUTIONS[distribution]]
    if distribution == 'ragged':
        # 相邻 expert 之间移动少量行，保持总 M 不变。
        shifts = [-17, 17, -11, 11, -29, 29, -5, 5]
        sizes = [s + d for s, d in zip(sizes, shifts, strict=True)]
    return sizes


def _benchmark(m: int, k: int, n: int, distribution: str) -> None:
    sizes = expert_sizes(m, distribution)
    a, b, dc, offs = make_inputs(m, k, n, sizes=sizes)
    a_parts = a.split(sizes)
    dc_parts = dc.split(sizes)

    # DeepGEMM 要求 SM90 上的分组边界对齐，计时前准备好其输入。
    alignment = deep_gemm.get_mk_alignment_for_contiguous_layout()
    aligned = [(s + alignment - 1) // alignment * alignment for s in sizes]
    lengths = torch.tensor(aligned, device='cuda', dtype=torch.int32)
    ids = torch.arange(EXPERTS, device='cuda', dtype=torch.int32).repeat_interleave(lengths)
    deep_a = _pad_rows(a, sizes, aligned)
    deep_dc = _pad_rows(dc, sizes, aligned)
    out_c = torch.empty_like(deep_dc)
    out_da = torch.empty_like(deep_a)
    out_db = torch.empty_like(b)
    print(f'# {distribution} M={m} K={k} N={n} sizes={sizes} DeepGEMM_M={sum(aligned)}')

    def my_c() -> torch.Tensor:
        return _grouped_m(a, b, offs)

    def my_da() -> torch.Tensor:
        return _grouped_m(dc, b, offs, transpose_b=True)

    def my_db() -> torch.Tensor:
        return _grouped_k(a, dc, offs)

    def deep_c() -> torch.Tensor:
        deep_gemm.m_grouped_bf16_gemm_nn_contiguous(deep_a, b, out_c, ids)
        return out_c

    def deep_da() -> torch.Tensor:
        deep_gemm.m_grouped_bf16_gemm_nt_contiguous(deep_dc, b, out_da, ids)
        return out_da

    def deep_db_accumulate() -> torch.Tensor:
        deep_gemm.k_grouped_bf16_gemm_tn_contiguous(
            deep_a, deep_dc, out_db, aligned, lengths, out_db
        )
        return out_db

    def deep_db() -> torch.Tensor:
        # SM90 的 group K 接口要求累加到已有结果。
        out_db.zero_()
        return deep_db_accumulate()

    # 复用 forward 的计算图，单独测一次求出 dA 和 dB 的时间。
    a_grad = a.detach().requires_grad_()
    b_grad = b.detach().requires_grad_()
    c = my_grouped_mm(a_grad, b_grad, offs=offs)

    def backward() -> tuple[torch.Tensor, ...]:
        return torch.autograd.grad(c, (a_grad, b_grad), dc, retain_graph=True)

    def deep_backward() -> tuple[torch.Tensor, torch.Tensor]:
        return deep_da(), deep_db()

    da, db = backward()
    deep_c_parts = deep_c().split(aligned)
    deep_da_parts = deep_da().split(aligned)
    deep_db_result = deep_db()
    c_parts = c.detach().split(sizes)
    da_parts = da.split(sizes)
    for i, size in enumerate(sizes):
        if size == 0:
            assert db[i].count_nonzero() == 0 and deep_db_result[i].count_nonzero() == 0
            continue
        for actual, deep, reference in (
            (c_parts[i], deep_c_parts[i][:size], a_parts[i] @ b[i]),
            (da_parts[i], deep_da_parts[i][:size], dc_parts[i] @ b[i].T),
            (db[i], deep_db_result[i], a_parts[i].T @ dc_parts[i]),
        ):
            check(actual, reference)
            check(deep, reference)

    for op, my, deep, reset in (
        ('C', my_c, deep_c, None),
        ('dA', my_da, deep_da, None),
        ('dB', my_db, deep_db, None),
        ('dB_core', my_db, deep_db_accumulate, out_db.zero_),
        ('backward', backward, deep_backward, None),
    ):
        my_ms = _median_ms(my)
        deep_ms = _median_ms(deep, reset)
        print(f'{op:8} {m:5} {k:5} {n:5} {my_ms:10.4f} {deep_ms:11.4f} {deep_ms / my_ms:10.1%}')


if __name__ == '__main__':
    assert torch.cuda.get_device_capability() == (9, 0)
    parser = ArgumentParser()
    parser.add_argument('--distribution', choices=DISTRIBUTIONS, nargs='+', default=['uniform'])
    args = parser.parse_args()
    print('op           M     K     N my_gemm_ms DeepGEMM_ms deep_ms/my_ms')
    for distribution in args.distribution:
        torch.manual_seed(123)
        for m, k, n in SHAPES:
            _benchmark(m, k, n, distribution)
