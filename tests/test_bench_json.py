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

"""Phase 4 TDD Tests: Standardized BenchmarkSuite & JSON Schema Validation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from engine.v2_triton.bench_json import BenchmarkRunner, extract_num, run_humaneval_code
from engine.v2_triton.contracts import BenchmarkSuite
from tests.mocks.mock_runtime import MockCartridgeRuntime


class TestBenchmarkJSON(unittest.TestCase):
    def test_helpers_extract_num_and_humaneval_runner(self):
        self.assertEqual(extract_num("Step 1: 2+2=4.\n#### 1,234"), "1234")
        self.assertEqual(extract_num("The answer is 42."), "42")
        self.assertTrue(run_humaneval_code("def add(a,b):\n return a+b\nassert add(2,3)==5"))
        self.assertFalse(run_humaneval_code("def add(a,b):\n return a-b\nassert add(2,3)==5"))

    def test_full_benchmark_suite_with_mock_runtime_and_schema(self):
        he_items = [
            {
                "prompt": "def always_true() -> bool:\n",
                "test": "def check(fn):\n    assert fn() is True\n",
                "entry_point": "always_true",
            },
            {
                "prompt": "def is_positive() -> bool:\n",
                "test": "def check(fn):\n    assert fn() is True\n",
                "entry_point": "is_positive",
            },
        ]
        gsm_items = [
            {"question": "What is 40 + 2?", "answer": "40 + 2 = 42.\n#### 42"},
            {"question": "What is 6 * 7?", "answer": "6 * 7 = 42.\n#### 42"},
        ]

        rt = MockCartridgeRuntime(
            arch="qwen3",
            profile="p3c",
            cuda_free_mb=483.0,
            decode_tps=17.28,
            prefill_tps=623.0,
            chunk512_cossim=0.99989,
        ).load("qwen3_14b_p3c.hpkia", max_seq=2048)

        runner = BenchmarkRunner(
            he_limit=2,
            gsm_limit=2,
            ruler_target_tokens=300,
            ruler_samples_per_task=2,
            humaneval_items=he_items,
            gsm8k_items=gsm_items,
            verbose=False,
        )
        self.assertIsInstance(runner, BenchmarkSuite)

        report = runner.run(rt, tests=["all"])
        self.assertEqual(report.validate(), [])
        self.assertEqual(report.prefill.mode, "Full")
        self.assertEqual(report.prefill.tps, 623.0)
        self.assertGreaterEqual(report.prefill.chunk512_cossim, 0.9998)
        self.assertEqual(report.decode.tps, 17.28)
        self.assertEqual(report.quality.humaneval_pass1, 100.0)
        self.assertEqual(report.quality.gsm8k_em, 100.0)
        self.assertEqual(report.quality.ruler8k_score, 100.0)

        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "qwen3_report.json"
            report.save(out_json)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["schema_version"], "2.0")
            self.assertEqual(data["cartridge"]["profile"], "p3c")
            self.assertEqual(data["quality"]["ruler8k_score"], 100.0)


if __name__ == "__main__":
    unittest.main()
