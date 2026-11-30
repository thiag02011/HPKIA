"""Reusable mocks and synthetic artifact generators for HPKIA v2.0 TDD tests."""

from .mock_cuda import MockVRAMBudget, mock_cuda_mem_info
from .mock_gguf import (
    build_byte_level_vocab,
    encode_q8_0,
    write_synthetic_dense_gguf,
    write_synthetic_moe_gguf,
)
from .mock_runtime import MockCartridgeRuntime

__all__ = [
    "MockVRAMBudget",
    "mock_cuda_mem_info",
    "build_byte_level_vocab",
    "encode_q8_0",
    "write_synthetic_dense_gguf",
    "write_synthetic_moe_gguf",
    "MockCartridgeRuntime",
]
