"""NuminaMath-CoT 的问题和答案，按固定 global batch 重放。"""

import json
from itertools import islice
from pathlib import Path

import torch

SYSTEM = (
    'Please reason step by step, keep your reasoning as short as possible, '
    r'and put your final answer within \boxed{}.'
)


def load_rows(directory: Path, count: int) -> list[dict]:
    """只取 demo 需要的前 count 行，文件顺序与当前 replica 数无关。"""
    rows = []
    for path in sorted(directory.glob('*.jsonl')):
        with path.open() as f:
            rows.extend(json.loads(line) for line in islice(f, count - len(rows)))
        if len(rows) == count:
            return rows
    raise ValueError(f'Need {count} rows, found {len(rows)} in {directory}')


def encode(tokenizer, row: dict, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """只监督 assistant 和 <|im_end|>，在这里完成唯一一次 causal shift。"""
    messages = [
        {'role': 'system', 'content': SYSTEM},
        {'role': 'user', 'content': row['problem']},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    messages.append({'role': 'assistant', 'content': row['solution']})
    full = tokenizer.apply_chat_template(messages, tokenize=False).rstrip('\n')
    assert full.startswith(prompt)
    prompt_ids, ids = tokenizer([prompt, full], add_special_tokens=False).input_ids
    assert ids[-1] == tokenizer.eos_token_id
    # 答案开头的换行可能与 prompt 末尾合并为一个 token，沿用原任务的长度规则。
    labels = [-100] * len(prompt_ids) + ids[len(prompt_ids) :]
    return torch.tensor(ids[:-1][-seq_len:]), torch.tensor(labels[1:][-seq_len:])
