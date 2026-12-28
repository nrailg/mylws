"""在 H20 上测量 C = A @ B、两个梯度以及完整 backward。"""

from collections.abc import Callable
from statistics import median

import deep_gemm
import torch
from grouped_mm_cases import EXPERTS, SHAPES, check, make_inputs, ref_c, ref_da, ref_db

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


def _benchmark(m: int, k: int, n: int) -> None:
    a, b, dc, offs = make_inputs(m, k, n)
    rows = m // EXPERTS
    sizes = [rows] * EXPERTS
    lengths = torch.tensor(sizes, device='cuda', dtype=torch.int32)
    ids = torch.arange(EXPERTS, device='cuda', dtype=torch.int32).repeat_interleave(rows)
    out_c = torch.empty_like(dc)
    out_da = torch.empty_like(a)
    out_db = torch.empty_like(b)

    def my_c() -> torch.Tensor:
        return _grouped_m(a, b, offs)

    def my_da() -> torch.Tensor:
        return _grouped_m(dc, b, offs, transpose_b=True)

    def my_db() -> torch.Tensor:
        return _grouped_k(a, dc, offs)

    def deep_c() -> torch.Tensor:
        deep_gemm.m_grouped_bf16_gemm_nn_contiguous(a, b, out_c, ids)
        return out_c

    def deep_da() -> torch.Tensor:
        deep_gemm.m_grouped_bf16_gemm_nt_contiguous(dc, b, out_da, ids)
        return out_da

    def deep_db_accumulate() -> torch.Tensor:
        deep_gemm.k_grouped_bf16_gemm_tn_contiguous(a, dc, out_db, sizes, lengths, out_db)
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
    for actual, deep, reference in (
        (c.detach(), deep_c, ref_c(a, b, offs)),
        (da, deep_da, ref_da(dc, b, offs)),
        (db, deep_db, ref_db(a, dc, offs)),
    ):
        check(actual, reference)
        check(deep(), reference)

    for op, my, deep, reset in (
        ('C', my_c, deep_c, None),
        ('dA', my_da, deep_da, None),
        ('dB', my_db, deep_db, None),
        ('dB_core', my_db, deep_db_accumulate, out_db.zero_),
        ('backward', backward, deep_backward, None),
    ):
        my_ms = _median_ms(my, reset)
        deep_ms = _median_ms(deep, reset)
        print(f'{op:8} {m:5} {k:5} {n:5} {my_ms:10.4f} {deep_ms:11.4f} {deep_ms / my_ms:10.1%}')


if __name__ == '__main__':
    assert torch.cuda.get_device_capability() == (9, 0)
    torch.manual_seed(123)
    print('op           M     K     N my_gemm_ms DeepGEMM_ms throughput_my/deep')
    for m, k, n in SHAPES:
        _benchmark(m, k, n)
