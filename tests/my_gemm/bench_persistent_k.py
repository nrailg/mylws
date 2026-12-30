"""在相同的输入上交替测量当前 group K、persistent group K 和 DeepGEMM。"""

from argparse import ArgumentParser
from collections.abc import Callable
from statistics import median

import deep_gemm
import torch
from bench_grouped_mm import DISTRIBUTIONS, _pad_rows
from grouped_mm_cases import SHAPES, check, make_inputs

from my_gemm.grouped_mm import _grouped_k


def _measure(runs: dict[str, Callable[[], torch.Tensor]], out_db: torch.Tensor) -> dict[str, float]:
    # DeepGEMM 的两个计时口径只差清零操作在 Event 内还是外。
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(10)
    ]
    samples: dict[str, list[float]] = {name: [] for name in runs}
    for name, run in runs.items():
        for _ in range(5):
            if name == 'deep_core':
                out_db.zero_()
            run()

    for i in range(7):
        order = list(runs) if i % 2 == 0 else list(reversed(runs))
        for name in order:
            run = runs[name]
            for start, end in events:
                if name == 'deep_core':
                    out_db.zero_()
                start.record()
                run()
                end.record()
            events[-1][1].synchronize()
            samples[name].append(
                sum(start.elapsed_time(end) for start, end in events) / len(events)
            )
    return {name: median(times) for name, times in samples.items()}


def _benchmark(m: int, k: int, n: int, distribution: str) -> None:
    sizes = [weight * (m // 32) for weight in DISTRIBUTIONS[distribution]]
    if distribution == 'ragged':
        shifts = [-17, 17, -11, 11, -29, 29, -5, 5]
        sizes = [s + d for s, d in zip(sizes, shifts, strict=True)]
    a, out_db, dc, offs = make_inputs(m, k, n, sizes=sizes)

    # dB 不依赖 B，复用它的存储作为 DeepGEMM 的累加器。对齐开销不计时。
    alignment = deep_gemm.get_mk_alignment_for_contiguous_layout()
    aligned = [(s + alignment - 1) // alignment * alignment for s in sizes]
    lengths = torch.tensor(aligned, device='cuda', dtype=torch.int32)
    deep_a = _pad_rows(a, sizes, aligned)
    deep_dc = _pad_rows(dc, sizes, aligned)

    def current() -> torch.Tensor:
        return _grouped_k(a, dc, offs)

    def persistent() -> torch.Tensor:
        return _grouped_k(a, dc, offs, persistent=True)

    def deep_core() -> torch.Tensor:
        deep_gemm.k_grouped_bf16_gemm_tn_contiguous(
            deep_a, deep_dc, out_db, aligned, lengths, out_db
        )
        return out_db

    def deep() -> torch.Tensor:
        out_db.zero_()
        return deep_core()

    db = current()
    db_persistent = persistent()
    db_deep = deep()
    assert torch.equal(db.view(torch.int16), db_persistent.view(torch.int16)), (
        distribution,
        m,
        k,
        n,
    )
    for i, (aa, cc) in enumerate(zip(a.split(sizes), dc.split(sizes), strict=True)):
        if sizes[i] == 0:
            assert db[i].count_nonzero() == 0 and db_deep[i].count_nonzero() == 0
            continue
        reference = aa.T @ cc
        check(db[i], reference)
        check(db_deep[i], reference)

    runs = {'current': current, 'persistent': persistent, 'deep': deep, 'deep_core': deep_core}
    times = _measure(runs, out_db)
    print('RESULT', distribution, m, k, n, *(f'{times[name]:.6f}' for name in runs), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument(
        '--distribution', choices=DISTRIBUTIONS, nargs='+', default=list(DISTRIBUTIONS)
    )
    args = parser.parse_args()
    assert torch.cuda.get_device_capability() == (9, 0)
    for distribution in args.distribution:
        torch.manual_seed(123)
        for m, k, n in SHAPES:
            _benchmark(m, k, n, distribution)
