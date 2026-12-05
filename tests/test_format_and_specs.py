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

"""Phase 1 TDD Tests: Schemas, Contracts, Pure Binary HPKIA Container, GGUF Parser & Mocks."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from engine.v2_triton.contracts import (
    BaseCartridgeRuntime,
    BenchmarkReportJSON,
    CartridgeReport,
    DecodeReport,
    HardwareReport,
    HPKIAHeader,
    HPKIAMeta,
    PrefillReport,
    QualityReport,
    TensorIndexEntry,
    load_schema,
    validate_against_schema,
)
from engine.v2_triton.format import (
    GGUFBPE,
    HPKIA_MAGIC,
    HPKIAReader,
    HPKIAWriter,
    apply_fwht_blocks,
    apply_rope,
    dequant_q8_0_to_bf16_torch,
    load_3d_experts_bf16,
    load_tensor_any,
    make_hadamard_matrix,
    parse_gguf_header_only,
    read_hpkia_header,
    rms_norm,
)
from tests.mocks.mock_cuda import mock_cuda_mem_info
from tests.mocks.mock_gguf import (
    build_byte_level_vocab,
    encode_q8_0,
    write_synthetic_dense_gguf,
    write_synthetic_moe_gguf,
)
from tests.mocks.mock_runtime import MockCartridgeRuntime


class TestSchemasAndContracts(unittest.TestCase):
    def test_format_schema_valid_and_invalid(self):
        schema = load_schema("hpkia_v2_format.schema.json")
        tokens, merges = build_byte_level_vocab(256)
        meta = HPKIAMeta(
            arch="qwen3",
            profile="p3c",
            block_count=40,
            dim=5120,
            ffn_dim=17408,
            n_heads=40,
            n_kv=8,
            eps=1e-6,
            rope_base=1000000.0,
            kd_steps=0,
            tokens=tokens,
            merges=merges,
            has_qk_norm=True,
        )
        header = HPKIAHeader(
            meta=meta,
            index=[TensorIndexEntry(name="token_embd.weight", kind="gguf_8", rows=256, cols=5120, off=0, len=1024)],
        )
        self.assertEqual(header.validate(), [])
        self.assertEqual(validate_against_schema(header.to_dict(), schema), [])

        bad = header.to_dict()
        bad["meta"]["arch"] = "unsupported_arch"
        errs = validate_against_schema(bad, schema)
        self.assertTrue(len(errs) > 0)

    def test_bench_schema_valid_and_save(self):
        report = BenchmarkReportJSON(
            hardware=HardwareReport(gpu_name="RTX 5060", vram_total_mb=8151.0, cuda_free_mb=483.0),
            cartridge=CartridgeReport(file="qwen3_14b_p3c.hpkia", size_mb=5839.4, profile="p3c", arch="qwen3"),
            prefill=PrefillReport(mode="Full", ttft_512_s=0.8218, tps=623.0, chunk512_cossim=0.99989),
            decode=DecodeReport(max_seq=2048, tps=17.28, kv_fp8=True),
            quality=QualityReport(humaneval_pass1=87.5, gsm8k_em=76.67, ruler8k_score=None),
        )
        self.assertEqual(report.validate(), [])

        with tempfile.TemporaryDirectory() as td:
            out = report.save(Path(td) / "report.json")
            loaded = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(loaded["cartridge"]["profile"], "p3c")
            self.assertEqual(loaded["quality"]["humaneval_pass1"], 87.5)


class TestBinaryHPKIAFormat(unittest.TestCase):
    def test_writer_and_mmap_reader_roundtrip_zero_pickle(self):
        tokens, merges = build_byte_level_vocab(256)
        meta = HPKIAMeta(
            arch="qwen2",
            profile="p3c",
            block_count=2,
            dim=256,
            ffn_dim=512,
            n_heads=4,
            n_kv=2,
            eps=1e-6,
            rope_base=1000000.0,
            kd_steps=50,
            tokens=tokens,
            merges=merges,
        )
        arr_f32 = np.linspace(-1.0, 1.0, 256, dtype=np.float32)
        arr_u16 = np.arange(1024, dtype=np.uint16)

        with tempfile.TemporaryDirectory() as td:
            fpath = Path(td) / "cartridge.hpkia"
            with HPKIAWriter(fpath, meta) as w:
                w.write_blob("blk.0.attn_norm.weight", "f32", 256, 1, arr_f32.tobytes())
                w.write_blob("blk.0.ffn_gate.weight.pk12", "moe_rvq_g8_asym", 32, 32, arr_u16.tobytes(), shape=[4, 8, 32], dtype="uint16")

            # Verify magic bytes are pure HPKIA (never PK\x03\x04 ZIP / pickle!)
            raw_head = fpath.read_bytes()[:5]
            self.assertEqual(raw_head, HPKIA_MAGIC)

            hdr, data_off = read_hpkia_header(fpath)
            self.assertEqual(hdr.validate(), [])
            self.assertEqual(hdr.meta.kd_steps, 50)
            self.assertGreater(data_off, 13)

            with HPKIAReader(fpath, use_mmap=True) as r:
                t_f32 = r.read_tensor("blk.0.attn_norm.weight", np.float32, device="cpu")
                t_u16 = r.read_tensor("blk.0.ffn_gate.weight.pk12", np.uint16, device="cpu")
                self.assertTrue(np.allclose(t_f32.numpy(), arr_f32))
                self.assertEqual(tuple(t_u16.shape), (4, 8, 32))
                self.assertTrue(np.array_equal(t_u16.numpy().reshape(-1), arr_u16))


class TestGGUFAndMathHelpers(unittest.TestCase):
    def test_synthetic_dense_qwen3_gguf_parse_and_dequant(self):
        with tempfile.TemporaryDirectory() as td:
            gguf_path = write_synthetic_dense_gguf(
                Path(td) / "qwen3_tiny.gguf",
                arch="qwen3",
                n_layers=2,
                dim=256,
                ffn_dim=512,
                n_heads=4,
                n_kv=2,
                vocab_size=512,
                qk_norm=True,
                with_attn_bias=False,
            )
            meta, t_infos, data_off = parse_gguf_header_only(gguf_path)
            self.assertEqual(meta["general.architecture"], "qwen3")
            self.assertEqual(meta["qwen3.block_count"], 2)
            self.assertIn("blk.0.attn_q_norm.weight", t_infos)
            self.assertNotIn("blk.0.attn_q.bias", t_infos)

            with open(gguf_path, "rb") as f:
                wq = load_tensor_any(f, data_off, t_infos["blk.0.attn_q.weight"], to_cuda=False)
                qn = load_tensor_any(f, data_off, t_infos["blk.0.attn_q_norm.weight"], to_cuda=False)
            self.assertEqual(tuple(wq.shape), (256, 256))
            self.assertEqual(tuple(qn.shape), (64,))

    def test_synthetic_moe_gguf_parse_and_3d_experts(self):
        with tempfile.TemporaryDirectory() as td:
            gguf_path = write_synthetic_moe_gguf(
                Path(td) / "moe_tiny.gguf",
                n_layers=2,
                dim=256,
                shexp_dim=256,
                moe_dim=256,
                n_heads=2,
                n_experts=8,
                top_k=4,
                vocab_size=512,
            )
            meta, t_infos, data_off = parse_gguf_header_only(gguf_path)
            self.assertEqual(meta["general.architecture"], "qwen2moe")
            self.assertEqual(meta["qwen2moe.expert_count"], 8)

            with open(gguf_path, "rb") as f:
                ge = load_3d_experts_bf16(f, data_off, t_infos["blk.0.ffn_gate_exps.weight"], device="cpu")
            self.assertEqual(tuple(ge.shape), (8, 256, 256))

    def test_q8_0_roundtrip_accuracy(self):
        rng = np.random.RandomState(7)
        w = (rng.randn(64, 128) * 0.25).astype(np.float32)
        raw = np.frombuffer(encode_q8_0(w), dtype=np.uint8)
        rec = dequant_q8_0_to_bf16_torch(raw, 64, 128, device="cpu").float().numpy()
        cos = float(np.dot(w.ravel(), rec.ravel()) / (np.linalg.norm(w) * np.linalg.norm(rec)))
        self.assertGreater(cos, 0.9995)

    def test_hadamard_orthogonality_and_bpe_roundtrip(self):
        h128 = make_hadamard_matrix(128, device="cpu")
        eye = h128 @ h128.t()
        self.assertTrue(torch.allclose(eye, torch.eye(128), atol=1e-5))

        x = torch.randn(4, 256)
        xr = apply_fwht_blocks(x, h128)
        x_back = apply_fwht_blocks(xr, h128)
        self.assertTrue(torch.allclose(x, x_back, atol=1e-4))

        tokens, merges = build_byte_level_vocab(512)
        tok = GGUFBPE(tokens, merges)
        text = "<|im_start|>user\nHello world! def return 42<|im_end|>"
        ids = tok.encode(text)
        self.assertTrue(len(ids) > 5)
        self.assertEqual(tok.decode(ids), text)

    def test_mock_runtime_and_mock_cuda_policies(self):
        rt_full = MockCartridgeRuntime(cuda_free_mb=500.0).load("a.hpkia")
        rt_chunk = MockCartridgeRuntime(cuda_free_mb=250.0).load("b.hpkia")
        self.assertIsInstance(rt_full, BaseCartridgeRuntime)
        self.assertEqual(rt_full.stats()["prefill_mode"], "Full")
        self.assertEqual(rt_chunk.stats()["prefill_mode"], "Chunk512")

        streamed = "".join(rt_full.generate_stream("Hello", max_tokens=32))
        self.assertIn("HPKIA v2", streamed)

        with mock_cuda_mem_info(free_mb=310.0, total_mb=8151.0):
            free_b, total_b = torch.cuda.mem_get_info()
            self.assertAlmostEqual(free_b / (1024 ** 2), 310.0, places=1)
            self.assertAlmostEqual(total_b / (1024 ** 2), 8151.0, places=1)


if __name__ == "__main__":
    unittest.main()
