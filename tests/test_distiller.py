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

"""Phase 2 TDD Tests: Distiller (Auto --train-from, V11 GPTQ-RVQ, V12 KD Dense Qwen3 & MoE)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from engine.v2_triton.converter import convert_to_hpkia
from engine.v2_triton.distiller import (
    DistillerStage,
    distill_hpkia,
    select_auto_train_from,
)
from engine.v2_triton.format import HPKIA_MAGIC, read_hpkia_header
from tests.mocks.mock_cuda import mock_cuda_mem_info
from tests.mocks.mock_gguf import write_synthetic_dense_gguf, write_synthetic_moe_gguf


class TestDistiller(unittest.TestCase):
    def test_auto_train_from_policy_by_vram(self):
        # 8 GB WDDM with 48-layer Qwen2.5-14B -> blk.32..47
        with mock_cuda_mem_info(free_mb=6800.0, total_mb=8151.0):
            self.assertEqual(select_auto_train_from(48), 32)
            # 40-layer Qwen3-14B -> blk.24..39
            self.assertEqual(select_auto_train_from(40), 24)
            # 24-layer small model -> full network (0)
            self.assertEqual(select_auto_train_from(24), 0)

        # 24 GB GPU -> full network (0) even on 48-layer 14B
        with mock_cuda_mem_info(free_mb=18000.0, total_mb=24576.0):
            self.assertEqual(select_auto_train_from(48), 0)

    def test_v11_gptq_rvq_cholesky_pack(self):
        with tempfile.TemporaryDirectory() as td:
            gguf = write_synthetic_dense_gguf(
                Path(td) / "qwen2_v11.gguf",
                arch="qwen2",
                n_layers=2,
                dim=256,
                ffn_dim=256,
                n_heads=4,
                n_kv=2,
                vocab_size=256,
            )
            out = Path(td) / "qwen2_v11_gptq.hpkia"
            res = DistillerStage(method="v11_gptq", verbose=False).run(str(gguf), str(out), profile="v11_gptq")
            self.assertEqual(res["stage"], "v11_gptq")
            hdr, _ = read_hpkia_header(out)
            self.assertEqual(hdr.validate(), [])
            self.assertEqual(hdr.meta.profile, "v11_gptq")
            kinds = {e.name: e.kind for e in hdr.index}
            self.assertEqual(kinds["blk.0.attn_q.weight.w"], "fp8")
            self.assertEqual(kinds["blk.0.ffn_gate.weight.tl0"], "rvq_g8_l3")

    def test_v12_codebook_kd_dense_qwen3_reduces_kl_and_updates_kd_steps(self):
        with tempfile.TemporaryDirectory() as td:
            gguf = write_synthetic_dense_gguf(
                Path(td) / "qwen3_kd.gguf",
                arch="qwen3",
                n_layers=2,
                dim=256,
                ffn_dim=256,
                n_heads=4,
                n_kv=2,
                vocab_size=256,
                qk_norm=True,
                with_attn_bias=False,
            )
            base_hpkia = Path(td) / "qwen3_p3c.hpkia"
            kd_hpkia = Path(td) / "qwen3_p3c_kd.hpkia"
            convert_to_hpkia(str(gguf), str(base_hpkia), profile="p3c", calibrate=False, kmeans_iters=3, verbose=False)

            res = distill_hpkia(
                src_hpkia=str(base_hpkia),
                out_hpkia=str(kd_hpkia),
                teacher_gguf=str(gguf),
                method="v12_kd",
                steps=8,
                lr=5e-3,
                train_from=0,
                seq_len=16,
                max_seqs=4,
                verbose=False,
            )
            self.assertEqual(res["stage"], "v12_kd_dense")
            self.assertLess(res["kl_after"], res["kl_before"])
            self.assertEqual(kd_hpkia.read_bytes()[:5], HPKIA_MAGIC)

            hdr, _ = read_hpkia_header(kd_hpkia)
            self.assertEqual(hdr.validate(), [])
            self.assertEqual(hdr.meta.kd_steps, 8)

    def test_v12_codebook_kd_moe_binary_reduces_kl_and_updates_kd_steps(self):
        with tempfile.TemporaryDirectory() as td:
            gguf = write_synthetic_moe_gguf(
                Path(td) / "moe_kd.gguf",
                n_layers=2,
                dim=256,
                shexp_dim=256,
                moe_dim=256,
                n_heads=2,
                n_experts=8,
                top_k=4,
                vocab_size=256,
            )
            base_hpkia = Path(td) / "moe_asym.hpkia"
            kd_hpkia = Path(td) / "moe_asym_kd.hpkia"
            convert_to_hpkia(str(gguf), str(base_hpkia), profile="moe_asym", n_hot=4, kmeans_iters=3, verbose=False)

            res = distill_hpkia(
                src_hpkia=str(base_hpkia),
                out_hpkia=str(kd_hpkia),
                teacher_gguf=str(gguf),
                method="v12_kd",
                steps=8,
                lr=1e-2,
                seq_len=16,
                max_seqs=4,
                verbose=False,
            )
            self.assertEqual(res["stage"], "v12_kd_moe")
            self.assertLess(res["kl_after"], res["kl_before"])
            self.assertEqual(kd_hpkia.read_bytes()[:5], HPKIA_MAGIC)

            hdr, _ = read_hpkia_header(kd_hpkia)
            self.assertEqual(hdr.validate(), [])
            self.assertEqual(hdr.meta.kd_steps, 8)


if __name__ == "__main__":
    unittest.main()
