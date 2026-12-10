"""Router replay (R3) utilities for Qwen3 MoE parity testing."""

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from functools import partial
from types import MethodType
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeTopKRouter


def _iter_routers(model: nn.Module) -> list[Qwen3MoeTopKRouter]:
    """按层顺序返回模型中的所有 Qwen3MoeTopKRouter。"""
    return [module for module in model.modules() if isinstance(module, Qwen3MoeTopKRouter)]


def _replay_router_forward(
    self: Qwen3MoeTopKRouter,
    hidden_states: torch.Tensor,
    *,
    orig_forward: Any,
    target_topk_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """沿用原 router 的 logits 和 score dtype，将 top-k 专家固定为 target_topk_idx。"""
    router_logits, orig_scores, _ = orig_forward(hidden_states)
    indices = target_topk_idx.to(device=router_logits.device, dtype=torch.long)
    assert indices.shape == (router_logits.size(0), self.top_k), (
        f'Expected replay indices shape {(router_logits.size(0), self.top_k)}, '
        f'got {tuple(indices.shape)}'
    )
    router_probs = F.softmax(router_logits, dtype=torch.float32, dim=-1)
    router_top_value = router_probs.gather(1, indices)
    if self.norm_topk_prob:
        router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True)
    router_scores = router_top_value.to(orig_scores.dtype)
    return router_logits, router_scores, indices


@contextmanager
def router_capture_ctx(
    model: nn.Module,
) -> Generator[list[torch.Tensor | None], None, None]:
    """通过 forward hook 记录各 MoE 层的 router_indices（shape: [tokens, top_k]）。"""
    routers = _iter_routers(model)
    assert routers, 'No Qwen3MoeTopKRouter found in model'

    recorded: list[torch.Tensor | None] = [None] * len(routers)
    handles: list[torch.utils.hooks.RemovableHandle] = []
    for slot, router in enumerate(routers):

        def _make_hook(idx: int):
            def _hook(_mod: nn.Module, _inp: Any, out: tuple[torch.Tensor, ...]) -> None:
                # out = (router_logits, router_scores, router_indices)
                recorded[idx] = out[2].detach().clone()

            return _hook

        handles.append(router.register_forward_hook(_make_hook(slot)))

    try:
        yield recorded
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def router_replay_ctx(
    model: nn.Module,
    per_layer_indices: Sequence[torch.Tensor],
) -> Generator[None, None, None]:
    """作用域内启用 Router Replay：进入时 patch 各层 gate.forward，退出时恢复。"""
    routers = _iter_routers(model)
    assert routers, 'No Qwen3MoeTopKRouter found in model'
    assert len(routers) == len(per_layer_indices), (
        f'Expected {len(routers)} index tensors (one per MoE layer), got {len(per_layer_indices)}'
    )

    saved: list[tuple[Qwen3MoeTopKRouter, bool, Any]] = []
    try:
        for router, idx in zip(routers, per_layer_indices, strict=True):
            had_custom = 'forward' in router.__dict__
            prev_forward = router.__dict__.get('forward')
            orig_forward = router.forward
            saved.append((router, had_custom, prev_forward))
            router.forward = MethodType(
                partial(
                    _replay_router_forward,
                    orig_forward=orig_forward,
                    target_topk_idx=idx,
                ),
                router,
            )
        yield
    finally:
        for router, had_custom, prev_forward in saved:
            if had_custom:
                router.forward = prev_forward
            else:
                router.__dict__.pop('forward', None)
