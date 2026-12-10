"""Synthetic packed token data for Qwen3 MoE parallel parity tests."""

import random
from itertools import accumulate

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, PreTrainedTokenizerBase

TEXT = 'Purple staplers orbit a soggy pancake. Beep wobble 47, socks go sideways.\n'


def make_input_ids(tokenizer: PreTrainedTokenizerBase, seq_len: int) -> torch.Tensor:
    token_ids = torch.tensor(tokenizer.encode(TEXT, add_special_tokens=False), dtype=torch.long)
    repeats = (seq_len + token_ids.numel() - 1) // token_ids.numel()
    return token_ids.repeat(repeats)[:seq_len].unsqueeze(0)


def fake_data(
    checkpoint: str,
    seq_len: int,
    gbs: int,
    cp_size: int,
) -> tuple[torch.Tensor, torch.Tensor, list[list[int]]]:
    """构造全局 packed fake data，每条样本随机切成 1~8 条对齐到 2 * cp_size 的 document。"""
    chunk_alignment = 2 * cp_size
    assert seq_len > 0 and seq_len % chunk_alignment == 0, (
        'seq_len must be a positive multiple of 2 * cp_size'
    )
    num_units = seq_len // chunk_alignment
    max_docs = min(8, num_units)
    rng = random.Random(0)
    seg_lens: list[list[int]] = []
    for _ in range(gbs):
        num_docs = rng.randint(1, max_docs)
        cuts = sorted(rng.sample(range(1, num_units), num_docs - 1))
        sample_lengths = [
            (end - start) * chunk_alignment
            for start, end in zip((0, *cuts), (*cuts, num_units), strict=True)
        ]
        seg_lens.append(sample_lengths)

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    sequence = make_input_ids(tokenizer, seq_len)
    sample_ids = torch.arange(gbs)
    input_ids = torch.cat([sequence.roll(sample, dims=-1) for sample in range(gbs)])
    input_ids[:, 0] = sample_ids % tokenizer.vocab_size
    labels = F.pad(input_ids[:, 1:], (0, 1), value=-100)
    labels[sample_ids % 3 == 0, -2] = -100
    for sample_id, sample_lengths in enumerate(seg_lens):
        for end in accumulate(sample_lengths):
            labels[sample_id, end - 1] = -100
    return (
        input_ids,
        labels,
        seg_lens,
    )
