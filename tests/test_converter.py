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

"""Phase 2 TDD Tests: Converter (Local/HF/Ollama, Dense Qwen2/Qwen3, Pure Binary MoE)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from engine.v2_triton.converter import (
    ConverterStage,
    convert_to_hpkia,
    repack_legacy_moe_pickle_to_binary,
    resolve_model_source,
)
from engine.v2_triton.format import HPKIA_MAGIC, HPKIAReader, read_hpkia_header
from tests.mocks.mock_gguf import (
    build_byte_level_vocab,
    write_synthetic_dense_gguf,
    write_synthetic_moe_gguf,
)


class TestConverter(unittest.TestCase):
    def test_resolve_model_source_uri_schemes(self):
        with tempfile.TemporaryDirectory() as td:
            local = Path(td) / "model.gguf"
            local.write_bytes(b"GGUF")
            self.assertEqual(resolve_model_source(str(local)), str(local))

            with patch("huggingface_hub.hf_hub_download", return_value=str(local)) as mock_dl:
                res = resolve_model_source("hf://Qwen/Qwen3-14B-GGUF/qwen3-14b-q4_k_m.gguf")
                self.assertEqual(res, str(local))
                mock_dl.assert_called_once_with(
                    repo_id="Qwen/Qwen3-14B-GGUF",
                    filename="qwen3-14b-q4_k_m.gguf",
                    cache_dir=None,
                )

            with patch("subprocess.check_output", return_value=f"FROM {local}\nPARAMETER temp 0.7\n"):
                self.assertEqual(resolve_model_source("ollama://qwen3:14b"), str(local))

            with self.assertRaises(ValueError):
                resolve_model_source("hf://invalid_only_two_parts/file.gguf")

    def test_dense_qwen2_p3c_and_p2_asymmetric_bit_allocation(self):
        with tempfile.TemporaryDirectory() as td:
            gguf = write_synthetic_dense_gguf(
                Path(td) / "qwen2_tiny.gguf",
                arch="qwen2",
                n_layers=2,
                dim=256,
                ffn_dim=512,
                n_heads=4,
                n_kv=2,
                vocab_size=256,
            )
            out_p3c = Path(td) / "qwen2_p3c.hpkia"
            summary = ConverterStage(calibrate=True, kmeans_iters=3, verbose=False).run(str(gguf), str(out_p3c), profile="p3c")
            self.assertEqual(summary["arch"], "qwen2")
            self.assertEqual(summary["profile"], "p3c")
            self.assertGreater(summary["calibrated_tensors"], 0)

            hdr, _ = read_hpkia_header(out_p3c)
            self.assertEqual(hdr.validate(), [])
            kinds = {e.name: e.kind for e in hdr.index}
            # Verify exact p3c asymmetric allocation:
            self.assertEqual(kinds["blk.0.attn_q.weight.t0"], "rvq_g4_l3")
            self.assertEqual(kinds["blk.0.ffn_gate.weight.tl0"], "rvq_g8_l4")  # blk.0 protected L4
            self.assertEqual(kinds["output.weight.tl0"], "rvq_g8_l4")          # lm_head protected L4
            self.assertEqual(kinds["blk.1.ffn_gate.weight.tl0"], "rvq_g8_l2")  # blk.1+ gate L2*
            self.assertEqual(kinds["blk.1.ffn_down.weight.tl0"], "rvq_g8_l3")  # blk.1+ down L3!

            # Also check p2 profile (FP8 attention + G=4 MLP)
            out_p2 = Path(td) / "qwen2_p2.hpkia"
            convert_to_hpkia(str(gguf), str(out_p2), profile="p2", calibrate=False, kmeans_iters=3, verbose=False)
            hdr2, _ = read_hpkia_header(out_p2)
            self.assertEqual(hdr2.validate(), [])
            kinds2 = {e.name: e.kind for e in hdr2.index}
            self.assertEqual(kinds2["blk.0.attn_q.weight.w"], "fp8")
            self.assertEqual(kinds2["blk.0.ffn_gate.weight.t0"], "rvq_g4_l3")
            self.assertEqual(kinds2["blk.1.ffn_gate.weight.t0"], "rvq_g4_l2")

    def test_dense_qwen3_qk_norm_without_bias(self):
        with tempfile.TemporaryDirectory() as td:
            gguf = write_synthetic_dense_gguf(
                Path(td) / "qwen3_tiny.gguf",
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
            out = Path(td) / "qwen3_p3c.hpkia"
            res = convert_to_hpkia(str(gguf), str(out), profile="p3c", calibrate=True, kmeans_iters=3, verbose=False)
            self.assertTrue(res["has_qk_norm"])

            hdr, _ = read_hpkia_header(out)
            self.assertEqual(hdr.validate(), [])
            self.assertEqual(hdr.meta.arch, "qwen3")
            self.assertTrue(hdr.meta.has_qk_norm)
            names = {e.name for e in hdr.index}
            self.assertIn("blk.0.attn_q_norm.weight", names)
            self.assertIn("blk.0.attn_k_norm.weight", names)
            self.assertNotIn("blk.0.attn_q.bias", names)

    def test_moe_pure_binary_conversion_zero_pickle_and_legacy_repack(self):
        with tempfile.TemporaryDirectory() as td:
            gguf = write_synthetic_moe_gguf(
                Path(td) / "moe_tiny.gguf",
                n_layers=2,
                dim=256,
                shexp_dim=256,
                moe_dim=256,
                n_heads=2,
                n_experts=8,
                top_k=4,
                vocab_size=256,
            )
            out = Path(td) / "moe_asym.hpkia"
            res = convert_to_hpkia(str(gguf), str(out), profile="moe_asym", n_hot=4, kmeans_iters=3, verbose=False)
            self.assertEqual(res["arch"], "qwen2moe")
            self.assertEqual(res["hot_expert_count"], 4)
            self.assertEqual(out.read_bytes()[:5], HPKIA_MAGIC)  # Pure binary, NEVER pickle/ZIP!

            hdr, _ = read_hpkia_header(out)
            self.assertEqual(hdr.validate(), [])
            self.assertEqual(hdr.meta.expert_count, 8)
            self.assertEqual(hdr.meta.hot_expert_count, 4)
            self.assertTrue(len(hdr.meta.tokens) == 256)

            with HPKIAReader(out) as r:
                pk12 = r.read_tensor("blk.0.ffn_gate_exps.pk12", dtype := __import__("numpy").uint16, device="cpu")
                pk3 = r.read_tensor("blk.0.ffn_gate_exps.pk3", __import__("numpy").uint8, device="cpu")
                hm = r.read_tensor("blk.0.hot_map", __import__("numpy").int32, device="cpu")
                self.assertEqual(tuple(pk12.shape), (8, 256, 32))
                self.assertEqual(tuple(pk3.shape), (4, 256, 32))
                self.assertEqual(int((hm >= 0).sum().item()), 4)

            # Test legacy torch.save MoE repacker -> pure binary HPKIA v2.0
            tokens, merges = build_byte_level_vocab(256)
            legacy_pt = Path(td) / "legacy_moe.hpkia"
            legacy_payload = {
                "meta": {
                    "qwen2moe.block_count": 1,
                    "qwen2moe.embedding_length": 256,
                    "qwen2moe.feed_forward_length": 256,
                    "qwen2moe.attention.head_count": 2,
                    "qwen2moe.expert_count": 8,
                    "qwen2moe.expert_used_count": 4,
                    "qwen2moe.attention.layer_norm_rms_epsilon": 1e-6,
                    "qwen2moe.rope.freq_base": 1000000.0,
                    "tokenizer.ggml.tokens": tokens,
                    "tokenizer.ggml.merges": merges,
                },
                "token_embd": torch.randn(256, 256, dtype=torch.bfloat16),
                "output_norm": torch.ones(256, dtype=torch.float32),
                "lm_head_fp8": torch.zeros(256, 256, dtype=torch.float8_e4m3fn),
                "lm_head_sc": torch.ones(256, dtype=torch.float32),
                "layers": [
                    {
                        "attn_norm": torch.ones(256),
                        "ffn_norm": torch.ones(256),
                        "ffn_gate_inp_shexp": torch.zeros(256),
                        "router": torch.randn(8, 256, dtype=torch.bfloat16),
                        "hot_map": torch.tensor([0, 1, 2, 3, -1, -1, -1, -1], dtype=torch.int32),
                        **{f"{p}_fp8": torch.zeros(256, 256, dtype=torch.float8_e4m3fn) for p in ("attn_q", "attn_k", "attn_v", "attn_output")},
                        **{f"{p}_sc": torch.ones(256) for p in ("attn_q", "attn_k", "attn_v", "attn_output")},
                        **{f"{s}_fp8": torch.zeros(256, 256, dtype=torch.float8_e4m3fn) for s in ("ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp")},
                        **{f"{s}_sc": torch.ones(256) for s in ("ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp")},
                        **{
                            ex: {
                                "pk12": torch.zeros(8, 256, 32, dtype=torch.uint16),
                                "pk3": torch.zeros(4, 256, 32, dtype=torch.uint8),
                                "cb": torch.zeros(3, 256, 8, dtype=torch.bfloat16),
                                "rblk": torch.ones(8, 256, 2, dtype=torch.bfloat16),
                            }
                            for ex in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")
                        },
                    }
                ],
            }
            torch.save(legacy_payload, legacy_pt)
            repacked = Path(td) / "repacked_moe.hpkia"
            repack_legacy_moe_pickle_to_binary(str(legacy_pt), str(repacked), kd_steps=50)
            self.assertEqual(repacked.read_bytes()[:5], HPKIA_MAGIC)
            hdr_r, _ = read_hpkia_header(repacked)
            self.assertEqual(hdr_r.validate(), [])
            self.assertEqual(hdr_r.meta.kd_steps, 50)

    def test_check_gguf_support_and_llama_conversion(self):
        from engine.v2_triton.converter import check_gguf_support, check_model_support

        # Unsupported architecture & invalid dimensions
        bad_meta = {
            "general.architecture": "gemma2",
            "gemma2.block_count": 2,
            "gemma2.embedding_length": 200,
            "gemma2.feed_forward_length": 300,
            "gemma2.attention.head_count": 4,
            "gemma2.attention.head_count_kv": 3,
            "gemma2.attention.layer_norm_rms_epsilon": 1e-6,
            "gemma2.rope.freq_base": 10000.0,
        }
        rep_bad = check_gguf_support(bad_meta, {})
        self.assertFalse(rep_bad["supported"])
        self.assertGreaterEqual(len(rep_bad["reasons"]), 4)

        # Explicit head_dim != dim // n_heads (e.g. Qwen3-0.6B / 1.7B / 4B)
        q3_meta = {
            "general.architecture": "qwen3",
            "qwen3.block_count": 2,
            "qwen3.embedding_length": 256,
            "qwen3.feed_forward_length": 512,
            "qwen3.attention.head_count": 4,
            "qwen3.attention.head_count_kv": 2,
            "qwen3.attention.key_length": 128,
            "qwen3.attention.layer_norm_rms_epsilon": 1e-6,
            "qwen3.rope.freq_base": 1000000.0,
            "tokenizer.ggml.tokens": ["a", "b"],
        }
        q3_tensors = {
            k: ([256, 256], 0, 0)
            for k in (
                "token_embd.weight",
                "output_norm.weight",
                "blk.0.attn_norm.weight",
                "blk.0.attn_q.weight",
                "blk.0.attn_k.weight",
                "blk.0.attn_v.weight",
                "blk.0.attn_output.weight",
                "blk.0.ffn_norm.weight",
                "blk.0.ffn_gate.weight",
                "blk.0.ffn_up.weight",
                "blk.0.ffn_down.weight",
            )
        }
        rep_q3 = check_gguf_support(q3_meta, q3_tensors)
        self.assertTrue(rep_q3["supported"])
        self.assertEqual(rep_q3["head_dim"], 128)

        # Synthetic Llama GGUF end-to-end check + conversion
        with tempfile.TemporaryDirectory() as td:
            gguf = write_synthetic_dense_gguf(
                Path(td) / "llama_tiny.gguf",
                arch="llama",
                n_layers=2,
                dim=256,
                ffn_dim=512,
                n_heads=4,
                n_kv=2,
                vocab_size=256,
                qk_norm=False,
                with_attn_bias=False,
            )
            rep = check_model_support(str(gguf))
            self.assertTrue(rep["supported"])
            self.assertEqual(rep["arch"], "llama")
            self.assertEqual(rep["head_dim"], 64)

            out = Path(td) / "llama_p3c.hpkia"
            res = convert_to_hpkia(str(gguf), str(out), profile="p3c", calibrate=True, kmeans_iters=3, verbose=False)
            self.assertEqual(res["arch"], "llama")
            hdr, _ = read_hpkia_header(out)
            self.assertEqual(hdr.validate(), [])
            self.assertEqual(hdr.meta.arch, "llama")
            self.assertEqual(hdr.meta.head_dim, 64)


if __name__ == "__main__":
    unittest.main()
