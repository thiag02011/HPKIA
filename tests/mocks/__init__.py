# Copyright 2026 HPKIA Authors
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Original repository: https://github.com/thiag02011/HPKIA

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
