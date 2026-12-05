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

"""CUDA / VRAM mocking helpers for testing hardware-aware policies deterministically."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator
from unittest.mock import patch

import torch


@dataclass
class MockVRAMBudget:
    free_mb: float
    total_mb: float = 8151.0
    allocated_mb: float = 5839.4
    gpu_name: str = "Mock RTX 5060 (8GB WDDM)"

    @property
    def free_bytes(self) -> int:
        return int(self.free_mb * 1024 * 1024)

    @property
    def total_bytes(self) -> int:
        return int(self.total_mb * 1024 * 1024)

    @property
    def allocated_bytes(self) -> int:
        return int(self.allocated_mb * 1024 * 1024)


@contextmanager
def mock_cuda_mem_info(
    free_mb: float,
    total_mb: float = 8151.0,
    allocated_mb: float = 5839.4,
    gpu_name: str = "Mock RTX 5060 (8GB WDDM)",
) -> Iterator[MockVRAMBudget]:
    """Patches torch.cuda VRAM query functions to simulate WDDM 8GB or 16-24GB environments."""
    budget = MockVRAMBudget(
        free_mb=free_mb,
        total_mb=total_mb,
        allocated_mb=allocated_mb,
        gpu_name=gpu_name,
    )
    with (
        patch.object(torch.cuda, "mem_get_info", return_value=(budget.free_bytes, budget.total_bytes)),
        patch.object(torch.cuda, "memory_allocated", return_value=budget.allocated_bytes),
        patch.object(torch.cuda, "get_device_name", return_value=budget.gpu_name),
    ):
        yield budget
