"""Router replay (R3) utilities for Qwen3 MoE."""

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from functools import partial
from types import MethodType
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeTopKRouter

if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh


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
    """沿用原 router 的 softmax probabilities，将 top-k 专家固定为 target_topk_idx。"""
    router_probs, orig_scores, _ = orig_forward(hidden_states)
    indices = target_topk_idx.to(device=router_probs.device, dtype=torch.long)
    assert indices.shape == (router_probs.size(0), self.top_k), (
        f'Expected replay indices shape {(router_probs.size(0), self.top_k)}, '
        f'got {tuple(indices.shape)}'
    )
    router_top_value = router_probs.gather(1, indices)
    if self.norm_topk_prob:
        router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True)
    router_scores = router_top_value.to(orig_scores.dtype)
    return router_probs, router_scores, indices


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
                # out = (router_probs, router_scores, router_indices)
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
    *,
    cp_mesh: 'DeviceMesh | None' = None,
) -> Generator[None, None, None]:
    """作用域内启用 Router Replay。

    传入 cp_mesh 时，从每层的完整 pack indices 取本地连续 token shard。
    """
    routers = _iter_routers(model)
    assert routers, 'No Qwen3MoeTopKRouter found in model'
    assert len(routers) == len(per_layer_indices), (
        f'Expected {len(routers)} index tensors (one per MoE layer), got {len(per_layer_indices)}'
    )
    cp_size = cp_mesh.size() if cp_mesh is not None else 1
    cp_rank = cp_mesh.get_local_rank() if cp_mesh is not None else 0

    saved: list[tuple[Qwen3MoeTopKRouter, bool, Any]] = []
    try:
        for router, idx in zip(routers, per_layer_indices, strict=True):
            if cp_size > 1:
                assert idx.ndim == 2, 'Expected [tokens, top_k] router indices per layer'
                assert idx.size(0) % cp_size == 0, 'Token count must be divisible by CP size'
                idx = idx.chunk(cp_size, dim=0)[cp_rank]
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
