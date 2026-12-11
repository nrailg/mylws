"""Synthetic token data for Qwen3 MoE parallel parity tests."""

from itertools import pairwise
from random import Random

import torch
import torch.nn.functional as F
from transformers import Qwen3MoeConfig


def fake_data(
    checkpoint: str,
    seq_len: int,
    num_packs: int,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, ...]]]:
    """生成等长的 THD packs，各 pack 随机切成 1 到 3 条序列。"""
    assert seq_len >= 3 and num_packs > 0
    vocab_size = Qwen3MoeConfig.from_pretrained(checkpoint, local_files_only=True).vocab_size
    generator = torch.Generator().manual_seed(0)
    input_ids = torch.randint(vocab_size, (num_packs, seq_len), generator=generator)
    labels = F.pad(input_ids[:, 1:], (0, 1), value=-100)

    rng = Random(0)
    packed_seq_lengths = []
    for pack in range(num_packs):
        num_docs = rng.randint(1, 3)
        cuts = sorted(rng.sample(range(1, seq_len), num_docs - 1))
        boundaries = [0, *cuts, seq_len]
        packed_seq_lengths.append(tuple(end - start for start, end in pairwise(boundaries)))
        # CE 使用已 shift 的 targets，屏蔽跨序列边界的 target。
        labels[pack, [cut - 1 for cut in cuts]] = -100

    return input_ids, labels, packed_seq_lengths
