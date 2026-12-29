"""在 H20 上用不同长度分布的 pack 离线搜索 varlen forward 和 backward 的分块。"""

import argparse
from functools import partial
from itertools import product
from statistics import geometric_mean

import tilelang as tl
import torch
from benchmark_varlen import CASES, check_forward, check_gradients, make_case, measure

from myfa.myfa_varlen_sw_sinks import (
    _use_short_pack,
    myfa_varlen_sw_sinks_backward,
    myfa_varlen_sw_sinks_forward,
)

# (BLOCK_Q, BLOCK_K, num_stages, threads)。从每 64 行 GEMM 输出一个 warpgroup 开始。
FWD_CONFIGS = [(q, k, s, 2 * q) for q, k, s in product((64, 128), (64, 128), (1, 2))]
FWD_CONFIGS.append((64, 64, 3, 128))
BWD_CONFIGS = [(q, k, s, 2 * k) for q, k, s in product((32, 64), (64, 128), (1, 2))]
BWD_CONFIGS.extend((q, 64, s, 256) for q, s in product((32, 64), (1, 2)))


def tune_case(group, lengths, window, configs, rounds, iters):
    args, do, fa3 = make_case(lengths, window)
    inputs = tuple(x.requires_grad_() for x in args[:3])
    ref, ref_lse = fa3(return_attn_probs=True)
    run = partial(myfa_varlen_sw_sinks_forward, *args, window_size=window)
    if group == 'bwd':
        out, lse = run()
        check_forward(out, lse, ref, ref_lse, lengths)
        ref_grads = torch.autograd.grad(ref, inputs, do)
        # 计时包含 wrapper 每次为 atomic 累加清零 FP32 buffer 的时间。
        run = partial(
            myfa_varlen_sw_sinks_backward,
            *args,
            out,
            lse,
            do,
            window_size=window,
            max_seqlen_k=max(lengths),
        )

    calls = {}
    for config in configs:
        print('check', config, flush=True)
        fn = partial(run, block_config=config)
        try:
            result = fn()
            if group == 'bwd':
                check_gradients(result[:3], ref_grads)
            else:
                check_forward(*result, ref, ref_lse, lengths)
        except (AssertionError, tl.tvm.error.InternalError) as exc:
            print('reject', config, exc)
            continue
        calls[config] = fn

    assert calls, 'no valid configuration'
    times = measure(calls, rounds, iters, warmup=3)
    fastest = min(times.values())
    return {cfg: t / fastest for cfg, t in times.items()}


def tune(group: str, rounds: int, iters: int) -> None:
    """以每个 case 的最优耗时为分母，等权比较所有 case 的几何平均耗时比。"""
    configs = BWD_CONFIGS if group == 'bwd' else FWD_CONFIGS
    scores = {cfg: [] for cfg in configs}
    for case, lengths in CASES.items():
        short = _use_short_pack(128, sum(lengths), len(lengths))
        if group != 'bwd' and short != (group == 'short'):
            continue
        for window in (None, 512):
            print(group, case, window)
            ratios = tune_case(group, lengths, window, list(scores), rounds, iters)
            # 一个配置必须通过组内所有 case。
            scores = {cfg: scores[cfg] + [ratio] for cfg, ratio in ratios.items()}

    ranking = sorted((geometric_mean(values), cfg) for cfg, values in scores.items())
    for score, cfg in ranking:
        print('score', group, cfg, f'{score:.4f}')
    print('winner', group, ranking[0][1])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    groups = ('short', 'long', 'bwd')
    parser.add_argument('--groups', nargs='+', choices=groups, default=groups)
    parser.add_argument('--rounds', type=int, default=5)
    parser.add_argument('--iters', type=int, default=3)
    args = parser.parse_args()
    assert torch.cuda.device_count() == 1
    assert torch.cuda.get_device_capability() == (9, 0)
    assert args.rounds > 0 and args.iters > 0
    print(torch.cuda.get_device_name(), torch.__version__, args)
    for group in args.groups:
        tune(group, args.rounds, args.iters)
