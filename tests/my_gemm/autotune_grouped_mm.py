"""离线测量 Hopper grouped GEMM 的 tile 配置，正常调用时不做 autotune。"""

from itertools import product

import tilelang
import torch
from grouped_mm_cases import SHAPES, check, make_inputs, ref_c, ref_da, ref_db

from my_gemm.grouped_mm import _grouped_k_kernel, _grouped_m_kernel
from my_gemm.grouped_mm.tile_ops import BlockConfig

# dB 的输出为 K × N，归约维度是 M。
CONFIGS_M = []
CONFIGS_K = []
for rows, bn, reduction, stages in product((64, 128), (128, 256), (32, 64), (3, 4)):
    if 2 * ((rows + bn) * reduction * stages + rows * bn) <= 224 * 1024:
        CONFIGS_M.append({'config': BlockConfig(rows, bn, reduction, stages, use_tma=True)})
        CONFIGS_K.append({'config': BlockConfig(reduction, bn, rows, stages, use_tma=True)})


def _tune(m: int, k: int, n: int) -> None:
    a, b, dc, offs = make_inputs(m, k, n)

    for op, kernel, inputs, args, ref in (
        ('C', _grouped_m_kernel, (a, b, offs), (False,), ref_c),
        ('dA', _grouped_m_kernel, (dc, b, offs), (True,), ref_da),
        ('dB', _grouped_k_kernel, (a, dc, offs), (), ref_db),
    ):
        # 随机生成的 offs 不能表示有效分组，显式传入本轮的输入。
        tuner = tilelang.autotune(
            configs=CONFIGS_K if op == 'dB' else CONFIGS_M,
            supply_prog=lambda params, inputs=inputs: inputs,
            ref_prog=ref,
            rtol=1 / 128,
            atol=5e-4,
            max_mismatched_ratio=0,
            warmup=5,
            rep=30,
        )(kernel)
        best = tuner.compile(*inputs, *args)
        check(best(*inputs), ref(*inputs))
        # TileLang 从 JSON cache 读回的配置是列表。
        config = BlockConfig(*best.config['config'])
        print(f'Best {op:2} {m:5} {k:4} {n:4} {config} {best.latency:.4f} ms')


if __name__ == '__main__':
    assert torch.cuda.get_device_capability() == (9, 0)
    torch.manual_seed(123)
    for m, k, n in SHAPES:
        _tune(m, k, n)
