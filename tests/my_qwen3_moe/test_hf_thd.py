"""使用官方 Qwen3 MoE checkpoint 对照 BSHD 和 FlashAttention 2 THD 训练。

BF16 数值对照额外使用 Thinking Machines 的 batch-invariant-ops，安装已验证版本：
    pip install git+https://github.com/thinking-machines-lab/batch_invariant_ops.git@f22b1fbe534b1fe045080f44a970a441caaf3c4f
"""

from itertools import accumulate
from typing import Any, override

import pytest
import torch
from batch_invariant_ops import matmul_persistent, mean_dim
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import AutoTokenizer, Qwen3MoeForCausalLM


class _ParityMath(TorchDispatchMode):
    """为两次 forward/backward 固定 BF16 GEMM 和 RMSNorm 的归约顺序。"""

    @override
    def __torch_dispatch__(
        self, func: Any, types: tuple[type, ...], args: tuple = (), kwargs: dict | None = None
    ) -> Any:
        kwargs = kwargs or {}
        # balanced device_map 跨 GPU；Triton kernel 必须在输入所在 GPU 的 stream 上执行。
        if (
            func is torch.ops.aten.mm.default
            and args[0].is_cuda
            and args[0].dtype == torch.bfloat16
        ):
            with torch.cuda.device(args[0].device):
                return matmul_persistent(*args)
        if func is torch.ops.aten.mean.dim:
            x, dims, *rest = args
            if (
                x.is_cuda
                and x.dtype == torch.float32
                and dims
                and len(dims) == 1
                and dims[0] in (-1, x.ndim - 1)
            ):
                with torch.cuda.device(x.device):
                    return mean_dim(x, dims[0], *rest, **kwargs)
        return func(*args, **kwargs)


def test_qwen3_moe_thd(pytestconfig: pytest.Config) -> None:
    """用右侧 padding 的 BSHD batch 对照 THD 的 logits、causal LM loss 和所有参数梯度。"""
    checkpoint = pytestconfig.getoption('--checkpoint') or '/root/checkpoints/Qwen3-30B-A3B'
    model = Qwen3MoeForCausalLM.from_pretrained(
        checkpoint,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map='balanced',
        attn_implementation='flash_attention_2',
        experts_implementation='eager',  # 让各 expert 的 linear 也使用相同的 GEMM。
    ).train()

    device = model.get_input_embeddings().weight.device
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, local_files_only=True, padding_side='right'
    )
    batch = tokenizer(
        ['The sky is', 'Water flows down hills'],
        padding=True,
        add_special_tokens=False,
        return_tensors='pt',
    ).to(device)
    padded_ids, valid = batch.input_ids, batch.attention_mask.bool()
    # pack BSHD to THD
    input_ids = padded_ids[valid].unsqueeze(0)
    lengths = valid.sum(dim=1).tolist()
    position_ids = (valid.cumsum(dim=1) - 1)[valid].unsqueeze(0)
    assert lengths == [3, 4]
    cu = torch.tensor([0, *accumulate(lengths)], dtype=torch.int32, device=input_ids.device)
    max_len = max(lengths)
    labels = input_ids.clone()
    labels[:, cu[:-1].long()] = -100  # HF 内部 shift 后与 BSHD 一样，分别监督 2 和 3 个 targets。

    with _ParityMath():
        ref = model(
            input_ids=padded_ids,
            labels=padded_ids.masked_fill(~valid, -100),
            attention_mask=valid,
            use_cache=False,
            output_router_logits=False,
        )
        packed = model(
            input_ids=input_ids,
            labels=labels,
            position_ids=position_ids,
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            max_length_q=max_len,
            max_length_k=max_len,
            use_cache=False,
            output_router_logits=False,
        )

        # logits 对应当前输入位置，按 pack 顺序取出有效行后对照整个词表。
        ref_logits = ref.logits.detach()[valid].float()
        packed_logits = packed.logits.detach()[0].float()
        max_diff = (packed_logits - ref_logits).abs().amax(dim=-1)
        print(f'max |Δlogit| per token: {max_diff.tolist()}')
        print(
            f'top-1 BSHD={ref_logits.argmax(dim=-1).tolist()}, '
            f'THD={packed_logits.argmax(dim=-1).tolist()}'
        )
        torch.testing.assert_close(packed_logits, ref_logits, rtol=0.02, atol=0.005)
        torch.testing.assert_close(packed.loss, ref.loss, rtol=0.001, atol=0.0001)

        ref.loss.backward()
        ref_grads = {name: param.grad.detach() for name, param in model.named_parameters()}
        model.zero_grad(set_to_none=True)
        packed.loss.backward()

    # 对每个参数分别计算相对 L2 误差，避免大矩阵掩盖 router 等小参数的梯度偏差。
    grad_errors = {}
    for name, param in model.named_parameters():
        expected = ref_grads[name].float()
        diff = (param.grad.float() - expected).norm()
        grad_errors[name] = (diff / expected.norm().clamp_min(1e-12)).item()
    worst = max(grad_errors, key=grad_errors.get)
    print(
        f'loss BSHD={ref.loss.item():.7f}, THD={packed.loss.item():.7f}, '
        f'max relative gradient L2 error={grad_errors[worst]:.4g} ({worst})'
    )
    assert all(error < 0.02 for error in grad_errors.values()), worst
