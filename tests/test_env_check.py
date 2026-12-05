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

"""TDD Tests for Hardware Probe, Dependency Checks, Platform Blocking & `doctor` CLI."""

from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from engine.v2_triton.__main__ import main as cli_main
from engine.v2_triton.env_check import (
    DependencyStatus,
    SystemEnvironment,
    ensure_supported_platform,
    evaluate_platform_support,
    inspect_environment,
)


class TestEnvCheckAndDoctor(unittest.TestCase):
    def test_platform_support_policy_matrix(self):
        # 1. Windows + NVIDIA CUDA -> supported
        ok, status, warns, reason = evaluate_platform_support("Windows", "x86_64", "nvidia", "cuda")
        self.assertTrue(ok)
        self.assertEqual(status, "cuda_supported")
        self.assertEqual(reason, "")

        # 2. Linux + AMD ROCm -> experimental supported with warning
        ok, status, warns, reason = evaluate_platform_support("Linux", "x86_64", "amd", "rocm")
        self.assertTrue(ok)
        self.assertEqual(status, "rocm_linux_experimental")
        self.assertTrue(any("bf16" in w.lower() for w in warns))

        # 3. Windows + AMD -> blocked
        ok, status, warns, reason = evaluate_platform_support("Windows", "x86_64", "amd", "rocm")
        self.assertFalse(ok)
        self.assertEqual(status, "blocked_windows_amd")
        self.assertIn("Windows", reason)

        # 4. ARM -> blocked
        ok, status, warns, reason = evaluate_platform_support("Linux", "arm64", "nvidia", "cuda")
        self.assertFalse(ok)
        self.assertEqual(status, "blocked_arm")
        self.assertIn("arm64", reason)

    def test_ensure_supported_platform_blocks_and_allows_override(self):
        blocked_env = SystemEnvironment(
            os_name="Windows",
            platform_str="Windows-11",
            cpu_arch="x86_64",
            cpu_name="TestCPU",
            cpu_cores=16,
            ram_total_mb=32768.0,
            ram_avail_mb=16384.0,
            python_version="3.12.0",
            gpu_vendor="amd",
            backend="rocm",
            gpu_name="AMD Radeon RX 7800 XT",
            vram_total_mb=16384.0,
            vram_free_mb=15000.0,
            support_status="blocked_windows_amd",
            supported=False,
            block_reason="AMD GPU detected on Windows: blocked",
            dependencies=[DependencyStatus("torch", True, "2.5", True)],
        )
        with patch("engine.v2_triton.env_check.inspect_environment", return_value=blocked_env):
            with self.assertRaises(RuntimeError):
                ensure_supported_platform(allow_unsupported=False)
            res = ensure_supported_platform(allow_unsupported=True)
            self.assertEqual(res.support_status, "blocked_windows_amd")

    def test_doctor_cli_json_real_host(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["doctor", "--json", "--allow-unsupported"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertIn(data["cpu_arch"], ("x86_64", "arm64", "unknown"))
        self.assertGreater(data["cpu_cores"], 0)
        dep_names = {d["name"] for d in data["dependencies"]}
        self.assertEqual(dep_names, {"numpy", "torch", "triton", "huggingface_hub", "datasets"})

        env = inspect_environment()
        self.assertTrue(len(env.cpu_name) > 0)


if __name__ == "__main__":
    unittest.main()
