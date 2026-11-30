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

"""Phase 4 TDD Tests: Unified CLI End-to-End Integration (pack -> inspect -> distill -> bench -> chat)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

from engine.v2_triton.__main__ import main as cli_main
from tests.mocks.mock_gguf import write_synthetic_dense_gguf
from tests.mocks.mock_runtime import MockCartridgeRuntime


class TestCLIIntegration(unittest.TestCase):
    def test_cli_pack_inspect_distill_bench_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            gguf = write_synthetic_dense_gguf(
                td_p / "qwen3_e2e.gguf",
                arch="qwen3",
                n_layers=2,
                dim=256,
                ffn_dim=512,
                n_heads=4,
                n_kv=2,
                vocab_size=256,
                qk_norm=True,
                with_attn_bias=False,
            )
            cart = td_p / "qwen3_p3c.hpkia"
            cart_kd = td_p / "qwen3_p3c_kd.hpkia"
            bench_out = td_p / "report.json"

            # 1. pack
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["pack", str(gguf), "--out", str(cart), "--profile", "p3c", "--no-calibrate", "--kmeans-iters", "3"])
            self.assertEqual(rc, 0)
            self.assertTrue(cart.exists())

            # 2. inspect (CPU-only schema validation)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["inspect", str(cart)])
            self.assertEqual(rc, 0)
            info = json.loads(buf.getvalue())
            self.assertTrue(info["valid_schema"])
            self.assertEqual(info["meta"]["arch"], "qwen3")
            self.assertEqual(info["meta"]["profile"], "p3c")

            # 3. distill (2 quick steps)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main([
                    "distill", str(cart), "--teacher", str(gguf), "--out", str(cart_kd),
                    "--steps", "2", "--train-from", "0", "--seq-len", "16", "--max-seqs", "2",
                ])
            self.assertEqual(rc, 0)
            self.assertTrue(cart_kd.exists())

            # 4. bench JSON (real GPU if available, else mocked load_runtime)
            if torch.cuda.is_available():
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli_main([
                        "bench", str(cart_kd), "--tests", "speed,prefill",
                        "--out", str(bench_out), "--max-seq", "128",
                        "--prefill-seq-len", "32", "--decode-tokens", "8",
                    ])
                self.assertEqual(rc, 0)
            else:
                mock_rt = MockCartridgeRuntime(arch="qwen3", profile="p3c", kd_steps=2).load(str(cart_kd))
                with patch("engine.v2_triton.__main__.load_runtime", return_value=mock_rt):
                    rc = cli_main(["bench", str(cart_kd), "--tests", "speed,prefill", "--out", str(bench_out)])
                self.assertEqual(rc, 0)

            report_data = json.loads(bench_out.read_text(encoding="utf-8"))
            self.assertEqual(report_data["schema_version"], "2.0")
            self.assertEqual(report_data["cartridge"]["kd_steps"], 2)
            self.assertGreater(report_data["decode"]["tps"], 0.0)
            self.assertGreater(report_data["prefill"]["tps"], 0.0)

    def test_cli_chat_dispatch_mocked(self):
        mock_rt = MockCartridgeRuntime(arch="qwen3", profile="p3c").load("demo.hpkia")
        with (
            patch("engine.v2_triton.chat_cli.load_runtime", return_value=mock_rt),
            patch("builtins.input", side_effect=["Hi!", "/stats", "/exit"]),
        ):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["chat", "demo.hpkia", "--max-seq", "2048", "--temperature", "0.0"])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("Assistant: Hello from HPKIA v2 mock runtime!", out)
            self.assertIn("Bye.", out)


if __name__ == "__main__":
    unittest.main()
