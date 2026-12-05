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

"""QA Hardening TDD Regression Suite: Memory/VRAM, Edge Cases, Binary Integrity & Streaming."""

from __future__ import annotations

import io
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from engine.v2_triton.bench_json import run_humaneval_code
from engine.v2_triton.chat_cli import ChatSession
from engine.v2_triton.contracts import HPKIAMeta
from engine.v2_triton.converter import convert_to_hpkia
from engine.v2_triton.dense_runtime import DenseRuntime, sample_next_token
from engine.v2_triton.distiller import distill_hpkia
from engine.v2_triton.format import GGUFBPE, HPKIA_MAGIC, HPKIAReader, HPKIAWriter, read_hpkia_header
from engine.v2_triton.moe_runtime import MoERuntime
from tests.mocks.mock_cuda import mock_cuda_mem_info
from tests.mocks.mock_gguf import (
    build_byte_level_vocab,
    write_synthetic_dense_gguf,
    write_synthetic_moe_gguf,
)
from tests.mocks.mock_runtime import MockCartridgeRuntime


class TestQABinaryAndBPEEdgeCases(unittest.TestCase):
    def test_truncated_hpkia_header_and_payload_raise_value_error(self):
        tokens, merges = build_byte_level_vocab(256)
        meta = HPKIAMeta(
            arch="qwen2", profile="p3c", block_count=1, dim=256, ffn_dim=256,
            n_heads=4, n_kv=2, eps=1e-6, rope_base=1000000.0, kd_steps=0,
            tokens=tokens, merges=merges,
        )
        with tempfile.TemporaryDirectory() as td:
            good = Path(td) / "good.hpkia"
            with HPKIAWriter(good, meta) as w:
                w.write_blob("blk.0.attn_norm.weight", "f32", 256, 1, np.zeros(256, dtype=np.float32).tobytes())

            # 1. Truncated payload (cut off last 100 bytes)
            trunc_payload = Path(td) / "trunc_payload.hpkia"
            raw = good.read_bytes()
            trunc_payload.write_bytes(raw[:-100])
            with self.assertRaises(ValueError):
                with HPKIAReader(trunc_payload) as _:
                    pass

            # 2. Truncated header (hlen claims 999999 bytes)
            trunc_hdr = Path(td) / "trunc_hdr.hpkia"
            trunc_hdr.write_bytes(HPKIA_MAGIC + struct.pack("<Q", 999999) + b"{}")
            with self.assertRaises(ValueError):
                read_hpkia_header(trunc_hdr)

    def test_bpe_cache_is_bounded(self):
        tokens, merges = build_byte_level_vocab(256)
        tok = GGUFBPE(tokens, merges, max_cache_size=32)
        for i in range(100):
            tok.encode(f"unique_token_{i}_xyz")
        self.assertLessEqual(len(tok.cache), 32)


class TestQANumericalAndAlignmentEdgeCases(unittest.TestCase):
    def test_sample_next_token_handles_nan_and_all_neginf(self):
        logits_nan = torch.tensor([float("nan"), float("inf"), float("-inf"), 1.0])
        tok = sample_next_token(logits_nan, temp=0.8, top_p=0.9, top_k=2)
        self.assertTrue(0 <= tok < 4)

        logits_all_neginf = torch.tensor([float("-inf"), float("-inf"), float("-inf"), float("-inf")])
        tok2 = sample_next_token(logits_all_neginf, temp=0.8, top_p=0.95)
        self.assertTrue(0 <= tok2 < 4)

    def test_converter_rejects_non_128_aligned_dims(self):
        with tempfile.TemporaryDirectory() as td:
            bad_gguf = write_synthetic_dense_gguf(
                Path(td) / "bad_dim.gguf",
                arch="qwen2", n_layers=1, dim=192, ffn_dim=256, n_heads=4, n_kv=2, vocab_size=256,
            )
            with self.assertRaises(ValueError):
                convert_to_hpkia(str(bad_gguf), str(Path(td) / "out.hpkia"), profile="p3c", calibrate=False, verbose=False)

    def test_distiller_supports_in_place_src_equals_out(self):
        with tempfile.TemporaryDirectory() as td:
            gguf = write_synthetic_dense_gguf(
                Path(td) / "q3_inplace.gguf",
                arch="qwen3", n_layers=1, dim=256, ffn_dim=256, n_heads=4, n_kv=2,
                vocab_size=256, qk_norm=True, with_attn_bias=False,
            )
            cart = Path(td) / "q3_p3c.hpkia"
            convert_to_hpkia(str(gguf), str(cart), profile="p3c", calibrate=False, kmeans_iters=2, verbose=False)

            # In-place distillation: src_hpkia == out_hpkia (must not raise PermissionError on Windows!)
            res = distill_hpkia(
                src_hpkia=str(cart),
                out_hpkia=str(cart),
                teacher_gguf=str(gguf),
                method="v12_kd",
                steps=2,
                train_from=0,
                seq_len=16,
                max_seqs=2,
                verbose=False,
            )
            self.assertEqual(res["steps"], 2)
            hdr, _ = read_hpkia_header(cart)
            self.assertEqual(hdr.meta.kd_steps, 2)


class TestQAChatSlidingWindowAndBenchSandbox(unittest.TestCase):
    def test_chat_session_sliding_window_preserves_system_prompt(self):
        rt = MockCartridgeRuntime(arch="qwen2", profile="p3c").load("demo.hpkia", max_seq=128)
        buf = io.StringIO()
        sess = ChatSession(rt, system_prompt="SYSTEM_ANCHOR", max_tokens=32, out_stream=buf)

        # Send many turns so history would easily exceed max_seq=128
        for i in range(10):
            sess.send_message(f"Turn {i}: " + ("hello world " * 8))

        # System prompt must ALWAYS be preserved in the last prompt sent to runtime
        last_prompt = rt.prompts_seen[-1]
        self.assertIn("SYSTEM_ANCHOR", last_prompt)
        # History should have been trimmed below all 20 messages
        self.assertLess(len(sess.history), 20)

    def test_humaneval_runs_in_tempdir_not_workspace(self):
        # Verify run_humaneval_code executes in temp directory, not workspace CWD
        code = (
            "import os, tempfile\n"
            "assert os.path.samefile(os.getcwd(), tempfile.gettempdir())\n"
        )
        self.assertTrue(run_humaneval_code(code))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for GPU QA tests")
class TestQAGPURuntimeHardening(unittest.TestCase):
    def test_dense_runtime_prompt_budget_oom_guard_and_close(self):
        with tempfile.TemporaryDirectory() as td:
            gguf = write_synthetic_dense_gguf(
                Path(td) / "q3_qa.gguf",
                arch="qwen3", n_layers=1, dim=256, ffn_dim=512, n_heads=4, n_kv=2,
                vocab_size=256, qk_norm=True, with_attn_bias=False,
            )
            cart = Path(td) / "q3_qa.hpkia"
            convert_to_hpkia(str(gguf), str(cart), profile="p3c", calibrate=False, kmeans_iters=2, verbose=False)

            with DenseRuntime(verbose=False).load(str(cart), max_seq=64, prefill_mode="chunk512") as rt:
                # 1. max_tokens > max_seq must NOT crash or truncate prompt to 1 token
                out = "".join(rt.generate_stream("Hello world from QA test!", max_tokens=256, temp=0.0))
                self.assertIsInstance(out, str)

                # 2. verify_chunk512_equivalence under simulated tiny free VRAM (10 MB) returns None safely (no OOM!)
                rt.max_elems = rt.w_scratch.numel() * 4  # Simulate 14B where Full scratch > Chunk512 scratch
                with mock_cuda_mem_info(free_mb=10.0, total_mb=8151.0):
                    cossim = rt.verify_chunk512_equivalence(seq_len=16)
                    self.assertIsNone(cossim)

            # After context manager exit, runtime is cleanly closed
            self.assertFalse(rt._loaded)

    def test_moe_runtime_lazy_m4_graph_saves_vram_and_closes_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            gguf = write_synthetic_moe_gguf(
                Path(td) / "moe_qa.gguf",
                n_layers=1, dim=256, shexp_dim=256, moe_dim=256,
                n_heads=2, n_experts=8, top_k=4, vocab_size=256,
            )
            cart = Path(td) / "moe_qa.hpkia"
            convert_to_hpkia(str(gguf), str(cart), profile="moe_asym", n_hot=4, kmeans_iters=2, verbose=False)

            with MoERuntime(verbose=False).load(str(cart), max_seq=64) as rt:
                # Standard M=1 streaming must ONLY capture graph_solo (NOT graph_draft / graph_m4!)
                _ = "".join(rt.generate_stream("Hello", max_tokens=4, temp=0.0))
                self.assertIsNotNone(rt.graph_solo)
                self.assertIsNone(rt.graph_draft)
                self.assertIsNone(rt.graph_m4)

            self.assertFalse(rt._loaded)


if __name__ == "__main__":
    unittest.main()
