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

"""Phase 2 TDD Tests: Production Triton Kernels (FWHT128, Fused RMSNorm, RVQ G=8, FP8)."""

from __future__ import annotations

import unittest

import numpy as np
import torch
import torch.nn.functional as F
import triton

from engine.v2_triton.converter import compress_rvq_g8_any, quantize_attn_fp8
from engine.v2_triton.format import apply_fwht_blocks, make_hadamard_matrix, rms_norm
from engine.v2_triton.kernels import (
    fp8_attn_matvec_kernel,
    fused_rmsnorm_fwht128_kernel,
    fwht128_bf16_kernel,
    rvq_g8_dequant_bf16_any_kernel,
    rvq_g8_multirow_kernel,
)


def _cossim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton kernel tests")
class TestTritonKernels(unittest.TestCase):
    def test_fwht128_and_fused_rmsnorm_kernel(self):
        torch.manual_seed(0)
        dim = 512
        x = torch.randn(dim, device="cuda", dtype=torch.bfloat16)
        w = torch.ones(dim, device="cuda", dtype=torch.bfloat16) * 1.15
        h128 = make_hadamard_matrix(128, device="cuda")

        out_fwht = torch.empty_like(x)
        fwht128_bf16_kernel[(dim // 128,)](x, out_fwht)
        ref_fwht = apply_fwht_blocks(x.float(), h128).to(torch.bfloat16)
        self.assertGreater(_cossim(out_fwht, ref_fwht), 0.9999)

        out_fused = torch.empty_like(x)
        bdim = triton.next_power_of_2(dim)
        fused_rmsnorm_fwht128_kernel[(1,)](x, w, out_fused, 1e-6, dim, bdim)
        ref_fused = apply_fwht_blocks(rms_norm(x, w, 1e-6).float(), h128).to(torch.bfloat16)
        self.assertGreater(_cossim(out_fused, ref_fused), 0.9999)

    def test_rvq_g8_multirow_matches_dequant_across_stages(self):
        torch.manual_seed(1)
        rows, cols = 256, 256
        h128 = make_hadamard_matrix(128, device="cuda")
        w = (torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16) * 0.1)
        x = torch.randn(cols, device="cuda", dtype=torch.bfloat16)
        xr = apply_fwht_blocks(x.float(), h128).to(torch.bfloat16).contiguous()

        for stages in (2, 3, 4):
            kind, blobs = compress_rvq_g8_any(w, h128, stages=stages, kmeans_iters=5)
            self.assertEqual(kind, f"rvq_g8_l{stages}")

            idxs = [torch.from_numpy(np.frombuffer(blobs[f"i{s}"], dtype=np.uint8).copy()).cuda() for s in range(stages)]
            pk = idxs[0].to(torch.int32)
            for s in range(1, stages):
                pk = pk | (idxs[s].to(torch.int32) << (8 * s))
            if stages <= 2:
                pk = pk.to(torch.uint16)

            tl_l = [torch.from_numpy(np.frombuffer(blobs[f"tl{s}"], dtype=np.int64).copy()).cuda() for s in range(stages)]
            th_l = [torch.from_numpy(np.frombuffer(blobs[f"th{s}"], dtype=np.int64).copy()).cuda() for s in range(stages)]
            while len(tl_l) < 4:
                tl_l.append(tl_l[0])
                th_l.append(th_l[0])
            rblk = torch.from_numpy(np.frombuffer(blobs["rblk"], dtype=np.uint16).copy()).cuda().view(torch.bfloat16)
            sk = torch.from_numpy(np.frombuffer(blobs["sk"], dtype=np.uint16).copy()).cuda().view(torch.bfloat16).view(torch.int64)

            y_mv = torch.empty(rows, device="cuda", dtype=torch.float32)
            bn = 16 if stages <= 2 else 8
            rvq_g8_multirow_kernel[(triton.cdiv(rows, bn),)](
                pk, tl_l[0], th_l[0], tl_l[1], th_l[1], tl_l[2], th_l[2], tl_l[3], th_l[3],
                rblk, xr.view(torch.int64), sk, y_mv, rows, cols, STAGES=stages, BLOCK_N=bn, BLOCK_V8=64,
            )

            w_dq = torch.empty((rows, cols), device="cuda", dtype=torch.bfloat16)
            rvq_g8_dequant_bf16_any_kernel[(rows, triton.cdiv(cols // 8, 64))](
                pk, tl_l[0], th_l[0], tl_l[1], th_l[1], tl_l[2], th_l[2], tl_l[3], th_l[3],
                rblk, sk, w_dq, rows, cols, STAGES=stages, BLOCK_V8=64,
            )
            y_dq = F.linear(xr.unsqueeze(0), w_dq).squeeze(0).float()

            self.assertGreater(_cossim(y_mv, y_dq), 0.9999)

    def test_fp8_attn_matvec_kernel_accuracy(self):
        torch.manual_seed(2)
        rows, cols = 256, 256
        w = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16) * 0.2
        x = torch.randn(cols, device="cuda", dtype=torch.bfloat16)
        w_fp8, sc = quantize_attn_fp8(w)
        y = torch.empty(rows, device="cuda", dtype=torch.float32)
        fp8_attn_matvec_kernel[(rows,)](w_fp8, sc, x, y, rows, cols, BLOCK_K=256)
        y_ref = F.linear(x.float(), (w_fp8.float() * sc.unsqueeze(1)))
        self.assertGreater(_cossim(y, y_ref), 0.9999)


if __name__ == "__main__":
    unittest.main()
