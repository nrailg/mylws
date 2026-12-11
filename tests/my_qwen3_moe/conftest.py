"""Pytest CLI options for Qwen3 MoE parallel parity tests."""

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        '--checkpoint',
        default=None,
        help='Local Qwen3-30B-A3B checkpoint for the 30B parallel parity test',
    )
    parser.addoption('--master-port', type=int, default=29500, help='Base port for NCCL groups')
