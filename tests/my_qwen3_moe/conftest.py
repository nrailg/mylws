"""Pytest CLI options for Qwen3 MoE parallel parity tests."""

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        '--checkpoint',
        default=None,
        help='Local Qwen3-30B-A3B checkpoint for the 30B parallel parity test',
    )
    parser.addoption('--dp-size', type=int, default=8, help='DP size for both 30B layouts')
    parser.addoption('--seq-len', type=int, default=512, help='Sequence length per sample')
    parser.addoption('--mbs', type=int, default=1, help='Sequences per DP rank per microbatch')
    parser.addoption(
        '--gbs',
        type=int,
        default=16,
        help='Sequences per global batch (default: two microbatches per DP rank)',
    )
    parser.addoption('--master-port', type=int, default=29500, help='Base port for NCCL groups')
