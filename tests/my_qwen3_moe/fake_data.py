"""Synthetic token data for Qwen3 MoE parallel parity tests."""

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
    num_samples: int,
    cp_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """构造全局 BSHD fake data（每条样本单条序列，长度对齐到 2 * cp_size）。"""
    chunk_alignment = 2 * cp_size
    assert seq_len > 0 and seq_len % chunk_alignment == 0, (
        'seq_len must be a positive multiple of 2 * cp_size'
    )
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    sequence = make_input_ids(tokenizer, seq_len)
    sample_ids = torch.arange(num_samples)
    input_ids = torch.cat([sequence.roll(sample, dims=-1) for sample in range(num_samples)])
    input_ids[:, 0] = sample_ids % tokenizer.vocab_size
    labels = F.pad(input_ids[:, 1:], (0, 1), value=-100)
    labels[sample_ids % 3 == 0, -2] = -100
    return (
        input_ids,  # [num_samples, seq_len]
        labels,  # [num_samples, seq_len]
    )
