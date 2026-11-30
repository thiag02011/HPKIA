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

"""Phase 3 TDD Tests: Hardware-Aware DenseRuntime (Qwen2/Qwen3, Full vs Chunk512, CUDAGraph, Streaming)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from engine.v2_triton.contracts import BaseCartridgeRuntime, HPKIAMeta
from engine.v2_triton.converter import convert_to_hpkia
from engine.v2_triton.dense_runtime import (
    DenseRuntime,
    negotiate_kv_dtype,
    negotiate_max_seq,
    negotiate_prefill_mode,
    sample_next_token,
)
from tests.mocks.mock_cuda import mock_cuda_mem_info
from tests.mocks.mock_gguf import write_synthetic_dense_gguf


class TestDenseRuntimePolicies(unittest.TestCase):
    def test_prefill_mode_threshold_400mb(self):
        self.assertEqual(negotiate_prefill_mode(400.0, "auto"), ("Full", 0))
        self.assertEqual(negotiate_prefill_mode(609.0, "auto"), ("Full", 0))
        self.assertEqual(negotiate_prefill_mode(399.9, "auto"), ("Chunk512", 512))
        self.assertEqual(negotiate_prefill_mode(201.0, "auto"), ("Chunk512", 512))
        # Explicit overrides
        self.assertEqual(negotiate_prefill_mode(150.0, "full"), ("Full", 0))
        self.assertEqual(negotiate_prefill_mode(2000.0, "chunk512"), ("Chunk512", 512))

    def test_negotiate_max_seq_qwen3_14b_8gb_wddm(self):
        meta_14b = HPKIAMeta(
            arch="qwen3",
            profile="p3c",
            block_count=40,
            dim=5120,
            ffn_dim=17408,
            n_heads=40,
            n_kv=8,
            eps=1e-6,
            rope_base=1000000.0,
        )
        # With ~950 MB free after 5.84 GB weights on 8 GB WDDM, 2K KV FP8 (~160 MB) fits with >450 MB reserve
        self.assertEqual(negotiate_max_seq(meta_14b, free_vram_mb=950.0, kv_fp8=True, requested="auto"), 4096)
        self.assertEqual(negotiate_max_seq(meta_14b, free_vram_mb=650.0, kv_fp8=True, requested="auto"), 2048)
        self.assertEqual(negotiate_max_seq(meta_14b, free_vram_mb=2000.0, kv_fp8=True, requested=1024), 1024)

    def test_negotiate_kv_dtype_auto_3b_bf16_vs_14b_fp8(self):
        meta_3b = HPKIAMeta(arch="qwen2", profile="v11_gptq_g8_l3", block_count=36, dim=2048, ffn_dim=11008, n_heads=16, n_kv=2, eps=1e-6, rope_base=1e6)
        meta_14b = HPKIAMeta(arch="qwen3", profile="p3c", block_count=40, dim=5120, ffn_dim=17408, n_heads=40, n_kv=8, eps=1e-6, rope_base=1e6)
        # 3B with ~4.9 GB free -> BF16 (kv_fp8=False)
        self.assertFalse(negotiate_kv_dtype(meta_3b, free_vram_mb=4900.0, requested="auto"))
        # 14B on 8 GB with ~950 MB free -> FP8 (kv_fp8=True)
        self.assertTrue(negotiate_kv_dtype(meta_14b, free_vram_mb=950.0, requested="auto"))
        # 14B on 16 GB GPU with ~8 GB free -> BF16 (kv_fp8=False)
        self.assertFalse(negotiate_kv_dtype(meta_14b, free_vram_mb=8000.0, requested="auto"))
        # Linux AMD ROCm -> BF16 (kv_fp8=False)
        self.assertFalse(negotiate_kv_dtype(meta_14b, free_vram_mb=950.0, requested="auto", support_status="rocm_linux_experimental"))
        # Explicit overrides
        self.assertTrue(negotiate_kv_dtype(meta_3b, free_vram_mb=4900.0, requested="fp8"))
        self.assertFalse(negotiate_kv_dtype(meta_14b, free_vram_mb=950.0, requested="bf16"))

    def test_sampling_greedy_and_stochastic(self):
        logits = torch.tensor([0.1, 5.0, -1.0, 2.0])
        self.assertEqual(sample_next_token(logits, temp=0.0), 1)
        torch.manual_seed(42)
        tok = sample_next_token(logits, temp=0.8, top_p=0.9, top_k=2)
        self.assertIn(tok, (1, 3))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for DenseRuntime GPU tests")
class TestDenseRuntimeGPU(unittest.TestCase):
    def test_qwen3_p3c_full_vs_chunk512_cossim_and_streaming(self):
        with tempfile.TemporaryDirectory() as td:
            gguf = write_synthetic_dense_gguf(
                Path(td) / "qwen3_rt.gguf",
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
            cart = Path(td) / "qwen3_p3c.hpkia"
            convert_to_hpkia(str(gguf), str(cart), profile="p3c", calibrate=False, kmeans_iters=3, verbose=False)

            # 1. Verify automatic Full selection when VRAM >= 400 MB
            with mock_cuda_mem_info(free_mb=550.0, total_mb=8151.0):
                rt = DenseRuntime(verbose=False).load(str(cart), max_seq=128, kv_fp8=True, prefill_mode="auto")
            self.assertIsInstance(rt, BaseCartridgeRuntime)
            self.assertEqual(rt.prefill_mode, "Full")
            self.assertEqual(rt.dequant_chunk_n, 0)

            # 2. Verify RNF-03: Chunked vs Full Cosine Similarity >= 0.9998 on real GPU!
            cossim = rt.verify_chunk512_equivalence(seq_len=24, chunk_n=128)
            self.assertGreaterEqual(cossim, 0.9998)

            # 3. Streaming generation (greedy + stochastic)
            chunks = list(rt.generate_stream("<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n", max_tokens=8, temp=0.0))
            self.assertTrue(len(chunks) >= 1)
            chunks_sample = list(rt.generate_stream("Hello", max_tokens=6, temp=0.8, top_p=0.9, top_k=16))
            self.assertTrue(len(chunks_sample) >= 1)

            pf = rt.benchmark_prefill(seq_len=32, compare_chunk512=True)
            dc = rt.benchmark_decode(prompt_len=16, gen_tokens=8)
            st = rt.stats()
            self.assertGreater(pf["tps"], 0.0)
            self.assertGreaterEqual(pf["chunk512_cossim"], 0.9998)
            self.assertGreater(dc["tps"], 0.0)
            self.assertEqual(st["arch"], "qwen3")
            self.assertEqual(st["profile"], "p3c")

            del rt
            torch.cuda.empty_cache()

            # 4. Verify automatic Chunk512 selection when VRAM < 400 MB
            with mock_cuda_mem_info(free_mb=280.0, total_mb=8151.0):
                rt_low = DenseRuntime(verbose=False).load(str(cart), max_seq=128, kv_fp8=True, prefill_mode="auto")
            self.assertEqual(rt_low.prefill_mode, "Chunk512")
            self.assertEqual(rt_low.dequant_chunk_n, 512)
            out_txt, tps = rt_low.generate_greedy("Hello", max_new_tokens=6)
            self.assertIsInstance(out_txt, str)
            self.assertGreater(tps, 0.0)


if __name__ == "__main__":
    unittest.main()
