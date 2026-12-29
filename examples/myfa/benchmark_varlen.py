"""比较单卡 BF16 GQA 下 myfa 与 FA3 的 varlen forward、backward 及两者合计耗时。"""

import argparse
import random
from functools import partial
from statistics import median

import torch
from flash_attn_interface import flash_attn_varlen_func

from myfa.myfa_varlen_sw_sinks import myfa_varlen_sw_sinks, myfa_varlen_sw_sinks_forward


def packed_lengths(count: int) -> list[int]:
    """按固定的随机权重分配 32K tokens，保留非对齐的序列边界。"""
    rng = random.Random(42)
    weights = [rng.lognormvariate(0, 0.6) for _ in range(count)]
    scale = 32768 / sum(weights)
    lengths = [round(w * scale) for w in weights]
    lengths[-1] += 32768 - sum(lengths)
    return lengths


CASES = {
    '4k': [4096],
    '8k': [8192],
    '32k': [32768],
    'pack2': [1023, 3073],
    'pack8': packed_lengths(8),
    'pack32': packed_lengths(32),
    'pack128': packed_lengths(128),
    'equal32': [1024] * 32,
}


def measure(calls: dict, rounds: int, iters: int, warmup: int) -> dict:
    """轮换调用顺序，返回每种实现的单次耗时中位数，单位 ms。"""
    for _ in range(warmup):
        for fn in calls.values():
            fn()
    torch.cuda.synchronize()
    samples = {key: [] for key in calls}
    order = list(calls)
    for _ in range(rounds):
        for key in order:
            fn = calls[key]
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iters):
                fn()
            end.record()
            end.synchronize()
            samples[key].append(start.elapsed_time(end) / iters)
        order = order[1:] + order[:1]
    for key, values in samples.items():
        print(key, [round(x, 5) for x in values])
    return {key: median(values) for key, values in samples.items()}


def make_inputs(lengths: list[int]):
    """固定 32 个 Q heads、4 个 KV heads，head_dim 为 128。"""
    cu = torch.tensor([0, *lengths], device='cuda').cumsum(0, dtype=torch.int32)
    generator = torch.Generator(device='cuda').manual_seed(42)
    q, k, v = [
        torch.randn(
            sum(lengths), heads, 128, device='cuda', dtype=torch.bfloat16, generator=generator
        )
        for heads in (32, 4, 4)
    ]
    do = torch.randn_like(q, generator=generator)
    return q, k, v, cu, do


def make_case(lengths: list[int], window: int | None):
    """共用一组输入。myfa 的窗口包含当前 token，FA3 分开指定左右范围。"""
    q, k, v, cu, do = make_inputs(lengths)
    longest = max(lengths)
    args = (q, k, v, cu, cu, longest)
    fa_window = (-1, -1) if window is None else (window - 1, 0)
    fa3 = partial(flash_attn_varlen_func, *args, longest, causal=True, window_size=fa_window)
    return args, do, fa3


def check_gradients(grads, refs) -> list[float]:
    errors = []
    for name, grad, ref in zip(('dQ', 'dK', 'dV'), grads, refs, strict=True):
        err = (grad.float() - ref.float()).norm() / ref.float().norm()
        errors.append(err.item())
        assert errors[-1] < 0.012, (name, errors[-1])
    return errors


def check_forward(out, lse, ref, ref_lse, lengths: list[int]) -> None:
    error = (out.float() - ref.float()).abs()
    mean_err, max_err = error.mean().item(), error.max().item()
    assert mean_err < 0.01 and max_err < 0.05, (mean_err, max_err)
    valid_lse = torch.cat([lse[i, :, :n] for i, n in enumerate(lengths)], dim=1)
    torch.testing.assert_close(valid_lse, ref_lse, atol=1e-4, rtol=1e-5)
    print(f'O mean_err={mean_err:.2e} max_err={max_err:.2e}')


def benchmark(lengths: list[int], window: int | None, rounds: int, iters: int) -> None:
    print(f'window={window}')
    args, do, fa3 = make_case(lengths, window)
    out, lse = myfa_varlen_sw_sinks_forward(*args, window_size=window)
    check_forward(out, lse, *fa3(return_attn_probs=True), lengths)
    del out, lse

    inputs = tuple(x.requires_grad_() for x in args[:3])
    myfa = partial(myfa_varlen_sw_sinks, *args, max(lengths), window_size=window)
    # 单测 backward 时保留同一个 forward 的计算图，不累计 .grad。
    my_bwd = partial(torch.autograd.grad, myfa(), inputs, do, retain_graph=True)
    fa_bwd = partial(torch.autograd.grad, fa3(), inputs, do, retain_graph=True)
    print('dQ/dK/dV relative L2', check_gradients(my_bwd(), fa_bwd()))

    def step(fn):
        return torch.autograd.grad(fn(), inputs, do)

    for phase, left, right in [
        ('fwd', myfa, fa3),
        ('bwd', my_bwd, fa_bwd),
        ('fwd+bwd', partial(step, myfa), partial(step, fa3)),
    ]:
        ms = measure({'myfa': left, 'FA3': right}, rounds, iters, warmup=10)
        my_ms, fa_ms = ms['myfa'], ms['FA3']
        print(f'{phase} myfa={my_ms:.4f} ms FA3={fa_ms:.4f} ms throughput={fa_ms / my_ms:.1%}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', choices=CASES, default=list(CASES))
    parser.add_argument('--rounds', type=int, default=7)
    parser.add_argument('--iters', type=int, default=10)
    args = parser.parse_args()
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    assert args.rounds > 0 and args.iters > 0
    print(torch.cuda.get_device_name(), torch.__version__, args)
    for case in args.cases:
        lengths = CASES[case]
        print(f'{case} total={sum(lengths)} min={min(lengths)} max={max(lengths)}')
        for window in (None, 512):
            benchmark(lengths, window, args.rounds, args.iters)
