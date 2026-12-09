"""Repeated synthetic tokens for the training smoke test."""

import torch
from transformers import PreTrainedTokenizerBase

TEXT = 'Purple staplers orbit a soggy pancake. Beep wobble 47, socks go sideways.\n'


def make_input_ids(tokenizer: PreTrainedTokenizerBase, seq_len: int) -> torch.Tensor:
    token_ids = torch.tensor(tokenizer.encode(TEXT, add_special_tokens=False), dtype=torch.long)
    repeats = (seq_len + token_ids.numel() - 1) // token_ids.numel()
    return token_ids.repeat(repeats)[:seq_len].unsqueeze(0)
