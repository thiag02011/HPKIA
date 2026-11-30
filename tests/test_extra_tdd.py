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

"""Extra TDD Test Suite: Dequantizers, Repetition Penalty, Caching, Error Paths & CLI Edge Cases."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

from engine.v2_triton.__main__ import main as cli_main
from engine.v2_triton.bench_json import BenchmarkRunner
from engine.v2_triton.chat_cli import ChatSession
from engine.v2_triton.contracts import (
    BenchmarkReportJSON,
    CartridgeReport,
    DecodeReport,
    HardwareReport,
    HPKIAMeta,
    PrefillReport,
    QualityReport,
)
from engine.v2_triton.converter import convert_dense_to_hpkia, convert_to_hpkia
from engine.v2_triton.dense_runtime import (
    apply_repetition_penalty,
    negotiate_max_seq,
    negotiate_prefill_mode,
)
from engine.v2_triton.distiller import DistillerStage, distill_hpkia
from engine.v2_triton.format import (
    HPKIAReader,
    HPKIAWriter,
    dequant_q4k_to_bf16_torch,
    dequant_q5_0_to_bf16_torch,
    dequant_q6k_to_bf16_torch,
    make_hadamard_matrix,
    read_hpkia_header,
)
from tests.mocks.mock_gguf import build_byte_level_vocab, write_synthetic_dense_gguf
from tests.mocks.mock_runtime import MockCartridgeRuntime


class TestExtraDequantAndFormat(unittest.TestCase):
    def test_dequant_q4k_q6k_q5_0_shapes_and_finiteness(self):
        rows, cols = 4, 256
        n_blk_256 = (rows * cols) // 256
        n_blk_32 = (rows * cols) // 32

        raw_q4k = np.zeros(n_blk_256 * 144, dtype=np.uint8)
        t_q4k = dequant_q4k_to_bf16_torch(raw_q4k, rows, cols, device="cpu")
        self.assertEqual(tuple(t_q4k.shape), (rows, cols))
        self.assertEqual(t_q4k.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(t_q4k).all())

        raw_q6k = np.zeros(n_blk_256 * 210, dtype=np.uint8)
        t_q6k = dequant_q6k_to_bf16_torch(raw_q6k, rows, cols, device="cpu")
        self.assertEqual(tuple(t_q6k.shape), (rows, cols))
        self.assertEqual(t_q6k.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(t_q6k).all())

        raw_q5_0 = np.zeros(n_blk_32 * 22, dtype=np.uint8)
        t_q5_0 = dequant_q5_0_to_bf16_torch(raw_q5_0, rows, cols, device="cpu")
        self.assertEqual(tuple(t_q5_0.shape), (rows, cols))
        self.assertEqual(t_q5_0.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(t_q5_0).all())

    def test_hadamard_rejects_non_power_of_two(self):
        with self.assertRaises(ValueError):
            make_hadamard_matrix(100, device="cpu")
        with self.assertRaises(ValueError):
            make_hadamard_matrix(0, device="cpu")

    def test_reader_mmap_vs_non_mmap_identical_and_bad_magic(self):
        tokens, merges = build_byte_level_vocab(256)
        meta = HPKIAMeta(
            arch="qwen2", profile="p3c", block_count=1, dim=256, ffn_dim=256,
            n_heads=4, n_kv=2, eps=1e-6, rope_base=1000000.0, kd_steps=0,
            tokens=tokens, merges=merges,
        )
        payload = np.arange(256, dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            fpath = Path(td) / "cmp.hpkia"
            with HPKIAWriter(fpath, meta) as w:
                w.write_blob("blk.0.attn_norm.weight", "f32", 256, 1, payload.tobytes())

            with HPKIAReader(fpath, use_mmap=True) as r_mm, HPKIAReader(fpath, use_mmap=False) as r_io:
                self.assertEqual(r_mm.read_bytes("blk.0.attn_norm.weight"), r_io.read_bytes("blk.0.attn_norm.weight"))

            bad = Path(td) / "bad_magic.hpkia"
            bad.write_bytes(b"NOPE!" + b"\x00" * 32)
            with self.assertRaises(ValueError):
                read_hpkia_header(bad)


class TestExtraSamplingAndPolicies(unittest.TestCase):
    def test_repetition_penalty_positive_negative_and_oob(self):
        logits = torch.tensor([2.0, -2.0, 4.0, 0.0])
        # penalty=1.0 is a no-op
        same = apply_repetition_penalty(logits, seen_tokens=[0, 1], penalty=1.0)
        self.assertTrue(torch.equal(same, logits))

        # penalty=2.0 divides positive logits, multiplies negative logits, ignores OOB index 99
        pen = apply_repetition_penalty(logits, seen_tokens=[0, 1, 99, -5], penalty=2.0)
        self.assertAlmostEqual(float(pen[0].item()), 1.0, places=5)
        self.assertAlmostEqual(float(pen[1].item()), -4.0, places=5)
        self.assertAlmostEqual(float(pen[2].item()), 4.0, places=5)

    def test_invalid_prefill_mode_and_max_seq_raise(self):
        with self.assertRaises(ValueError):
            negotiate_prefill_mode(500.0, requested="invalid_mode")

        meta = HPKIAMeta(
            arch="qwen2", profile="p3c", block_count=1, dim=256, ffn_dim=256,
            n_heads=4, n_kv=2, eps=1e-6, rope_base=1000000.0,
        )
        with self.assertRaises(ValueError):
            negotiate_max_seq(meta, free_vram_mb=1000.0, requested=16)


class TestExtraConverterDistillerAndBenchErrors(unittest.TestCase):
    def test_invalid_profile_and_missing_src_hpkia_raise(self):
        with self.assertRaises(ValueError):
            convert_dense_to_hpkia("dummy.gguf", "out.hpkia", profile="nonexistent_profile")

        with self.assertRaises(ValueError):
            DistillerStage(src_hpkia=None, method="v12_kd").run("teacher.gguf", "out.hpkia", steps=2)

    def test_distiller_teacher_ref_cache_write_and_reuse(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            gguf = write_synthetic_dense_gguf(
                td_p / "q2_cache.gguf",
                arch="qwen2", n_layers=1, dim=256, ffn_dim=256, n_heads=4, n_kv=2, vocab_size=256,
            )
            cart = td_p / "q2.hpkia"
            out1 = td_p / "q2_kd1.hpkia"
            out2 = td_p / "q2_kd2.hpkia"
            ref_cache = td_p / "teacher_ref.pt"
            convert_to_hpkia(str(gguf), str(cart), profile="p3c", calibrate=False, kmeans_iters=2, verbose=False)

            # First run creates cache
            distill_hpkia(
                src_hpkia=str(cart), out_hpkia=str(out1), teacher_gguf=str(gguf),
                steps=1, train_from=0, seq_len=16, max_seqs=2, ref_cache_path=str(ref_cache), verbose=False,
            )
            self.assertTrue(ref_cache.exists())

            # Second run reuses cache cleanly
            res2 = distill_hpkia(
                src_hpkia=str(cart), out_hpkia=str(out2), teacher_gguf=str(gguf),
                steps=2, train_from=0, seq_len=16, max_seqs=2, ref_cache_path=str(ref_cache), verbose=False,
            )
            self.assertEqual(res2["steps"], 2)

    def test_chat_unknown_command_and_bench_invalid_test_and_schema_guard(self):
        rt = MockCartridgeRuntime(arch="qwen2", profile="p3c").load("m.hpkia")
        buf = io.StringIO()
        sess = ChatSession(rt, out_stream=buf)
        sess.run_repl(lines=["   ", "/unknown_cmd", "/exit"])
        out = buf.getvalue()
        self.assertIn("Unknown command: /unknown_cmd", out)
        self.assertIn("Bye.", out)

        with self.assertRaises(ValueError):
            BenchmarkRunner(verbose=False).run(rt, tests=["nonexistent_bench"])

        bad_report = BenchmarkReportJSON(
            hardware=HardwareReport(gpu_name="GPU", vram_total_mb=8151.0, cuda_free_mb=400.0),
            cartridge=CartridgeReport(file="x.hpkia", size_mb=100.0, profile="p3c"),
            prefill=PrefillReport(mode="Full"),
            decode=DecodeReport(max_seq=1024),
            quality=QualityReport(),
            schema_version="9.9",  # Violates const "2.0"
        )
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                bad_report.save(Path(td) / "bad.json")

    def test_cli_repack_moe_and_inspect(self):
        tokens, merges = build_byte_level_vocab(256)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            legacy_pt = td_p / "legacy.hpkia"
            out_bin = td_p / "binary.hpkia"
            torch.save(
                {
                    "meta": {
                        "qwen2moe.block_count": 1,
                        "qwen2moe.embedding_length": 256,
                        "qwen2moe.feed_forward_length": 256,
                        "qwen2moe.attention.head_count": 2,
                        "qwen2moe.expert_count": 4,
                        "qwen2moe.expert_used_count": 2,
                        "qwen2moe.attention.layer_norm_rms_epsilon": 1e-6,
                        "qwen2moe.rope.freq_base": 1000000.0,
                        "tokenizer.ggml.tokens": tokens,
                        "tokenizer.ggml.merges": merges,
                    },
                    "token_embd": torch.zeros(256, 256, dtype=torch.bfloat16),
                    "output_norm": torch.ones(256, dtype=torch.float32),
                    "lm_head_fp8": torch.zeros(256, 256, dtype=torch.float8_e4m3fn),
                    "lm_head_sc": torch.ones(256, dtype=torch.float32),
                    "layers": [
                        {
                            "attn_norm": torch.ones(256),
                            "ffn_norm": torch.ones(256),
                            "ffn_gate_inp_shexp": torch.zeros(256),
                            "router": torch.zeros(4, 256, dtype=torch.bfloat16),
                            "hot_map": torch.tensor([0, 1, -1, -1], dtype=torch.int32),
                            **{f"{p}_fp8": torch.zeros(256, 256, dtype=torch.float8_e4m3fn) for p in ("attn_q", "attn_k", "attn_v", "attn_output")},
                            **{f"{p}_sc": torch.ones(256) for p in ("attn_q", "attn_k", "attn_v", "attn_output")},
                            **{f"{s}_fp8": torch.zeros(256, 256, dtype=torch.float8_e4m3fn) for s in ("ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp")},
                            **{f"{s}_sc": torch.ones(256) for s in ("ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp")},
                            **{
                                ex: {
                                    "pk12": torch.zeros(4, 256, 32, dtype=torch.uint16),
                                    "pk3": torch.zeros(2, 256, 32, dtype=torch.uint8),
                                    "cb": torch.zeros(3, 256, 8, dtype=torch.bfloat16),
                                    "rblk": torch.ones(4, 256, 2, dtype=torch.bfloat16),
                                }
                                for ex in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")
                            },
                        }
                    ],
                },
                legacy_pt,
            )

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["repack-moe", str(legacy_pt), "--out", str(out_bin), "--kd-steps", "10"])
            self.assertEqual(rc, 0)

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(["inspect", str(out_bin)])
            self.assertEqual(rc2, 0)
            info = json.loads(buf2.getvalue())
            self.assertTrue(info["valid_schema"])
            self.assertEqual(info["meta"]["kd_steps"], 10)


if __name__ == "__main__":
    unittest.main()
