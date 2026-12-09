# Copyright 2025 The Wan Team and The HuggingFace Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from the text cross-attention path in Diffusers v0.37.0 WanAttnProcessor.

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal, override

import torch
from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.transformers.transformer_wan import (
    WanAttention,
    WanAttnProcessor,
    WanTransformer3DModel,
)

_Condition = Literal['cond', 'uncond']


class TextKVCache:
    """控制当前 DiT expert 的 CFG text K/V 分支。"""

    def __init__(self) -> None:
        self._condition: _Condition | None = None

    def select(self, condition: _Condition) -> None:
        """为下一次 DiT forward 选择 CFG 分支。"""
        self._condition = condition


class _TextKVProcessor(WanAttnProcessor):
    def __init__(self, original: WanAttnProcessor, cache: TextKVCache) -> None:
        # 每层独立保存两路 K/V，避免其它层的写入影响当前层。
        super().__init__()
        self._attention_backend = original._attention_backend
        self._cache = cache
        self._values: dict[_Condition, tuple[torch.Tensor, torch.Tensor]] = {}

    @override
    def __call__(
        self,
        attn: WanAttention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        assert encoder_hidden_states is not None and rotary_emb is None
        condition = self._cache._condition
        assert condition is not None
        query = attn.norm_q(attn.to_q(hidden_states)).unflatten(2, (attn.heads, -1))

        # 在 block forward 内生成 K/V，保证 group offload 已经 onload 权重。
        kv = self._values.get(condition)
        if kv is None:
            if attn.fused_projections:
                key, value = attn.to_kv(encoder_hidden_states).chunk(2, dim=-1)
            else:
                key = attn.to_k(encoder_hidden_states)
                value = attn.to_v(encoder_hidden_states)
            key = attn.norm_k(key).unflatten(2, (attn.heads, -1))
            value = value.unflatten(2, (attn.heads, -1))
            kv = self._values[condition] = (key, value)
        key, value = kv

        output = dispatch_attention_fn(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            backend=self._attention_backend,
            parallel_config=None,
        )
        output = output.flatten(2, 3).type_as(query)
        return attn.to_out[1](attn.to_out[0](output))


@contextmanager
def cache_text_kv(model: WanTransformer3DModel) -> Iterator[TextKVCache]:
    """在固定两路 CFG prompt 的 T2V expert 推理区间复用 text K/V。

    退出时释放缓存并恢复 processor。
    """
    cache = TextKVCache()
    processors: list[tuple[WanAttention, WanAttnProcessor, _TextKVProcessor]] = []
    try:
        for block in model.blocks:
            attn = block.attn2
            original = attn.get_processor()
            assert attn.add_k_proj is None and type(original) is WanAttnProcessor
            processor = _TextKVProcessor(original, cache)
            processors.append((attn, original, processor))
            attn.set_processor(processor)
        yield cache
    finally:
        for attn, original, processor in processors:
            processor._values.clear()
            attn.set_processor(original)
