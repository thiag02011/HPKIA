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

"""Phase 3 TDD Tests: Hardware-Aware Pure-Binary MoERuntime (Zero Pickle, Auto dyn0 Post-KD)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from engine.v2_triton.contracts import BaseCartridgeRuntime
from engine.v2_triton.converter import convert_to_hpkia
from engine.v2_triton.distiller import distill_hpkia
from engine.v2_triton.moe_runtime import MoERuntime, resolve_moe_dyn_thresh
from tests.mocks.mock_gguf import write_synthetic_moe_gguf


class TestMoERuntimePolicies(unittest.TestCase):
    def test_auto_dyn0_post_kd_policy(self):
        self.assertEqual(resolve_moe_dyn_thresh(kd_steps=0, requested="auto"), 0.04)
        self.assertEqual(resolve_moe_dyn_thresh(kd_steps=50, requested="auto"), -1.0)
        self.assertEqual(resolve_moe_dyn_thresh(kd_steps=0, requested="dyn0"), -1.0)
        self.assertEqual(resolve_moe_dyn_thresh(kd_steps=50, requested="dyn04"), 0.04)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for MoERuntime GPU tests")
class TestMoERuntimeGPU(unittest.TestCase):
    def test_binary_moe_runtime_cudagraph_streaming_and_post_kd_dyn0(self):
        with tempfile.TemporaryDirectory() as td:
            gguf = write_synthetic_moe_gguf(
                Path(td) / "moe_rt.gguf",
                n_layers=2,
                dim=256,
                shexp_dim=256,
                moe_dim=256,
                n_heads=2,
                n_experts=8,
                top_k=4,
                vocab_size=256,
            )
            base_cart = Path(td) / "moe_asym.hpkia"
            kd_cart = Path(td) / "moe_asym_kd.hpkia"
            convert_to_hpkia(str(gguf), str(base_cart), profile="moe_asym", n_hot=4, kmeans_iters=3, verbose=False)

            # Pre-KD cartridge defaults to dyn04 (0.04)
            rt_base = MoERuntime(verbose=False).load(str(base_cart), max_seq=128)
            self.assertIsInstance(rt_base, BaseCartridgeRuntime)
            self.assertEqual(rt_base.dyn_thresh, 0.04)

            chunks = list(rt_base.generate_stream("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n", max_tokens=6, temp=0.0))
            self.assertTrue(len(chunks) >= 1)

            pf = rt_base.benchmark_prefill(seq_len=32)
            dc = rt_base.benchmark_decode(prompt_len=16, gen_tokens=8)
            self.assertGreater(pf["tps"], 0.0)
            self.assertGreater(dc["tps"], 0.0)
            self.assertEqual(rt_base.stats()["arch"], "qwen2moe")
            del rt_base
            torch.cuda.empty_cache()

            # Post-KD cartridge automatically activates dyn0 (-1.0) per RF-03!
            distill_hpkia(
                src_hpkia=str(base_cart),
                out_hpkia=str(kd_cart),
                teacher_gguf=str(gguf),
                method="v12_kd",
                steps=2,
                seq_len=16,
                max_seqs=2,
                verbose=False,
            )
            rt_kd = MoERuntime(verbose=False).load(str(kd_cart), max_seq=128)
            self.assertEqual(rt_kd.dyn_thresh, -1.0)
            self.assertEqual(rt_kd.stats()["kd_steps"], 2)
            out_txt, tps = rt_kd.generate_greedy("Hello", max_new_tokens=6)
            self.assertIsInstance(out_txt, str)
            self.assertGreater(tps, 0.0)


if __name__ == "__main__":
    unittest.main()
