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

"""Self-contained Triton GPU kernels for HPKIA v2.0 (Dense Qwen2/Qwen3 & Asymmetric MoE).

Consolidates all production kernels from the benchmark & roofline sweeps:
  - FWHT128 register butterfly & fused RMSNorm + FWHT128
  - FP8 (e4m3fn) Attention / Shared-Expert MatVec (M=1 and M=4)
  - RVQ G=4 (L2, L3) & Fused Gate+Up+SiLU (L2, L3)
  - RVQ G=8 Multi-row Champion (BN=16/8, BV8=64, Line-Sharing, uint16->bf16 bitcast)
  - RVQ G=8 Fast BF16 Dequant (Full & Chunk512 Tensor Core Prefill)
  - MoE Unified Split Asymmetric Kernels (pk12 uint16 + pk3 uint8 + hot_map)
  - MoE RoPE, FP8 KV-Cache Write & Online Softmax SDPA
"""

from __future__ import annotations

import os

_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".triton_cache")
os.makedirs(_CACHE_DIR, exist_ok=True)
os.environ.setdefault("TRITON_CACHE_DIR", _CACHE_DIR)
os.environ.setdefault("TRITON_HOME", _CACHE_DIR)
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 1. FWHT128 & Fused RMSNorm + FWHT128
# ---------------------------------------------------------------------------
@triton.jit
def _fwht_stage_1d(x, outer: tl.constexpr, h: tl.constexpr):
    t = tl.reshape(x, (outer, 2, h))
    tp = tl.permute(t, (0, 2, 1))
    a, b = tl.split(tp)
    ab = tl.join(a + b, a - b)
    return tl.reshape(tl.permute(ab, (0, 2, 1)), (128,))


@triton.jit
def fwht128_bf16_kernel(x_ptr, out_ptr):
    """Fused 128-element FWHT in registers (7 butterfly stages) -> BF16."""
    blk = tl.program_id(0)
    offs = blk * 128 + tl.arange(0, 128)
    x = tl.load(x_ptr + offs).to(tl.float32)

    x = _fwht_stage_1d(x, 64, 1)
    x = _fwht_stage_1d(x, 32, 2)
    x = _fwht_stage_1d(x, 16, 4)
    x = _fwht_stage_1d(x, 8, 8)
    x = _fwht_stage_1d(x, 4, 16)
    x = _fwht_stage_1d(x, 2, 32)
    x = _fwht_stage_1d(x, 1, 64)

    x = x * 0.08838834764831845  # 1 / sqrt(128)
    tl.store(out_ptr + offs, x.to(tl.bfloat16))


@triton.jit
def _fwht_stage_2d(xb, nb: tl.constexpr, half_s: tl.constexpr, stride: tl.constexpr):
    pair = tl.reshape(xb, (nb, half_s, 2, stride))
    a, b = tl.split(pair.permute(0, 1, 3, 2))
    return tl.reshape(tl.join(a + b, a - b).permute(0, 1, 3, 2), (nb, 128))


@triton.jit
def fused_rmsnorm_fwht128_kernel(
    x_ptr,
    w_ptr,
    xr_out_ptr,
    eps: tl.constexpr,
    DIM: tl.constexpr,
    BDIM: tl.constexpr,
):
    """Fused RMSNorm + FWHT128 in registers (zero intermediate VRAM roundtrip)."""
    offs = tl.arange(0, BDIM)
    m = offs < DIM
    x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / DIM + eps)
    xn = (x * inv_rms) * w

    nb: tl.constexpr = BDIM // 128
    xb = tl.reshape(xn, (nb, 128))
    xb = _fwht_stage_2d(xb, nb, 64, 1)
    xb = _fwht_stage_2d(xb, nb, 32, 2)
    xb = _fwht_stage_2d(xb, nb, 16, 4)
    xb = _fwht_stage_2d(xb, nb, 8, 8)
    xb = _fwht_stage_2d(xb, nb, 4, 16)
    xb = _fwht_stage_2d(xb, nb, 2, 32)
    xb = _fwht_stage_2d(xb, nb, 1, 64)
    xb = xb * 0.08838834764831845
    tl.store(xr_out_ptr + offs, tl.reshape(xb, (BDIM,)).to(tl.bfloat16), mask=m)


# ---------------------------------------------------------------------------
# 2. FP8 (e4m3fn) Attention & Shared-Expert MatVec Kernels
# ---------------------------------------------------------------------------
@triton.jit
def fp8_attn_matvec_kernel(
    W_fp8_ptr,
    RowScale_ptr,
    x_ptr,
    y_ptr,
    rows,
    cols,
    BLOCK_K: tl.constexpr,
):
    """Coalesced FP8 (float8_e4m3fn) MatVec with per-row scale."""
    row = tl.program_id(0)
    if row >= rows:
        return
    acc = 0.0
    row_off = row * cols
    offs = tl.arange(0, BLOCK_K)
    for k in range(0, cols, BLOCK_K):
        mask = (k + offs) < cols
        w = tl.load(W_fp8_ptr + row_off + k + offs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + k + offs, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum(w * x, axis=0)
    r_sc = tl.load(RowScale_ptr + row).to(tl.float32)
    tl.store(y_ptr + row, acc * r_sc)


@triton.jit
def fp8_attn_m4_kernel(
    W_fp8_ptr,
    RowScale_ptr,
    x_m4_ptr,
    y_m4_ptr,
    rows,
    cols,
    BLOCK_K: tl.constexpr,
):
    """Reads each row of W_fp8 once and dots against M=4 tokens [4, cols] -> [4, rows]."""
    row = tl.program_id(0)
    if row >= rows:
        return
    a0 = 0.0
    a1 = 0.0
    a2 = 0.0
    a3 = 0.0
    row_off = row * cols
    offs = tl.arange(0, BLOCK_K)
    for k in range(0, cols, BLOCK_K):
        mask = (k + offs) < cols
        w = tl.load(W_fp8_ptr + row_off + k + offs, mask=mask, other=0.0).to(tl.float32)
        x0 = tl.load(x_m4_ptr + 0 * cols + k + offs, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(x_m4_ptr + 1 * cols + k + offs, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_m4_ptr + 2 * cols + k + offs, mask=mask, other=0.0).to(tl.float32)
        x3 = tl.load(x_m4_ptr + 3 * cols + k + offs, mask=mask, other=0.0).to(tl.float32)
        a0 += tl.sum(w * x0, axis=0)
        a1 += tl.sum(w * x1, axis=0)
        a2 += tl.sum(w * x2, axis=0)
        a3 += tl.sum(w * x3, axis=0)
    r_sc = tl.load(RowScale_ptr + row).to(tl.float32)
    tl.store(y_m4_ptr + 0 * rows + row, (a0 * r_sc).to(tl.bfloat16))
    tl.store(y_m4_ptr + 1 * rows + row, (a1 * r_sc).to(tl.bfloat16))
    tl.store(y_m4_ptr + 2 * rows + row, (a2 * r_sc).to(tl.bfloat16))
    tl.store(y_m4_ptr + 3 * rows + row, (a3 * r_sc).to(tl.bfloat16))


# ---------------------------------------------------------------------------
# 3. RVQ G=4 Kernels (L2, L3, Fused Gate+Up+SiLU L2/L3)
# ---------------------------------------------------------------------------
@triton.jit
def rvq_u64_sk_local128_bv128_evict_kernel(
    Idx1_ptr,
    T1_u64_ptr,
    Idx2_ptr,
    T2_u64_ptr,
    Rblk_ptr,
    x_rot_u64_ptr,
    sk_u64_ptr,
    y_ptr,
    rows,
    cols,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= rows:
        return
    acc = 0.0
    n_vecs_per_row = cols // 4
    blks_per_row = cols // 128
    row_vec_base = row * n_vecs_per_row
    row_blk_base = row * blks_per_row
    v_offs = tl.arange(0, BLOCK_V)
    q_idx = v_offs >> 5

    for v in range(0, n_vecs_per_row, BLOCK_V):
        gv = row_vec_base + v + v_offs
        mask = (v + v_offs) < n_vecs_per_row

        px = tl.load(x_rot_u64_ptr + v + v_offs, mask=mask, other=0).to(tl.uint64)
        ps = tl.load(sk_u64_ptr + v + v_offs, mask=mask, other=0).to(tl.uint64)

        x0 = (px & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * (ps & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x1 = ((px >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((ps >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x2 = ((px >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((ps >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x3 = ((px >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((ps >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        i1 = tl.load(Idx1_ptr + gv, mask=mask, other=0).to(tl.int32)
        i2 = tl.load(Idx2_ptr + gv, mask=mask, other=0).to(tl.int32)
        p1 = tl.load(T1_u64_ptr + i1, eviction_policy="evict_last").to(tl.uint64)
        p2 = tl.load(T2_u64_ptr + i2, eviction_policy="evict_last").to(tl.uint64)

        w0 = (p1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + (p2 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w1 = ((p1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((p2 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w2 = ((p1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((p2 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w3 = ((p1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((p2 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        b_base = row_blk_base + (v // 32)
        b_mask = (v // 32 + q_idx) < blks_per_row
        r_scale = tl.load(Rblk_ptr + b_base + q_idx, mask=b_mask, other=0.0).to(tl.float32)

        acc += tl.sum((w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3) * r_scale)

    tl.store(y_ptr + row, acc)


@triton.jit
def rvq_u64_sk_local128_l3_bv128_kernel(
    Idx1_ptr,
    T1_u64_ptr,
    Idx2_ptr,
    T2_u64_ptr,
    Idx3_ptr,
    T3_u64_ptr,
    Rblk_ptr,
    x_rot_u64_ptr,
    sk_u64_ptr,
    y_ptr,
    rows,
    cols,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= rows:
        return
    acc = 0.0
    n_vecs_per_row = cols // 4
    blks_per_row = cols // 128
    row_vec_base = row * n_vecs_per_row
    row_blk_base = row * blks_per_row
    v_offs = tl.arange(0, BLOCK_V)
    q_idx = v_offs >> 5

    for v in range(0, n_vecs_per_row, BLOCK_V):
        gv = row_vec_base + v + v_offs
        mask = (v + v_offs) < n_vecs_per_row

        px = tl.load(x_rot_u64_ptr + v + v_offs, mask=mask, other=0).to(tl.uint64)
        ps = tl.load(sk_u64_ptr + v + v_offs, mask=mask, other=0).to(tl.uint64)

        x0 = (px & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * (ps & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x1 = ((px >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((ps >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x2 = ((px >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((ps >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x3 = ((px >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((ps >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        i1 = tl.load(Idx1_ptr + gv, mask=mask, other=0).to(tl.int32)
        i2 = tl.load(Idx2_ptr + gv, mask=mask, other=0).to(tl.int32)
        i3 = tl.load(Idx3_ptr + gv, mask=mask, other=0).to(tl.int32)
        p1 = tl.load(T1_u64_ptr + i1, eviction_policy="evict_last").to(tl.uint64)
        p2 = tl.load(T2_u64_ptr + i2, eviction_policy="evict_last").to(tl.uint64)
        p3 = tl.load(T3_u64_ptr + i3, eviction_policy="evict_last").to(tl.uint64)

        w0 = (p1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + (p2 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + (p3 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w1 = ((p1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((p2 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((p3 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w2 = ((p1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((p2 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((p3 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w3 = ((p1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((p2 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((p3 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        b_base = row_blk_base + (v // 32)
        b_mask = (v // 32 + q_idx) < blks_per_row
        r_scale = tl.load(Rblk_ptr + b_base + q_idx, mask=b_mask, other=0.0).to(tl.float32)

        acc += tl.sum((w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3) * r_scale)

    tl.store(y_ptr + row, acc)


@triton.jit
def rvq_fused_gate_up_silu_l2_kernel(
    G_Idx1, G_T1, G_Idx2, G_T2, G_Rblk, G_sk,
    U_Idx1, U_T1, U_Idx2, U_T2, U_Rblk, U_sk,
    x_rot_u64_ptr, out_bf16_ptr,
    rows, cols,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= rows:
        return
    acc_g = 0.0
    acc_u = 0.0
    n_vecs_per_row = cols // 4
    blks_per_row = cols // 128
    row_vec_base = row * n_vecs_per_row
    row_blk_base = row * blks_per_row
    v_offs = tl.arange(0, BLOCK_V)
    q_idx = v_offs >> 5

    for v in range(0, n_vecs_per_row, BLOCK_V):
        gv = row_vec_base + v + v_offs
        mask = (v + v_offs) < n_vecs_per_row
        b_base = row_blk_base + (v // 32)
        b_mask = (v // 32 + q_idx) < blks_per_row

        px = tl.load(x_rot_u64_ptr + v + v_offs, mask=mask, other=0).to(tl.uint64)
        rx0 = (px & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        rx1 = ((px >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        rx2 = ((px >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        rx3 = ((px >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        ps_g = tl.load(G_sk + v + v_offs, mask=mask, other=0).to(tl.uint64)
        gx0 = rx0 * (ps_g & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        gx1 = rx1 * ((ps_g >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        gx2 = rx2 * ((ps_g >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        gx3 = rx3 * ((ps_g >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        gi1 = tl.load(G_Idx1 + gv, mask=mask, other=0).to(tl.int32)
        gi2 = tl.load(G_Idx2 + gv, mask=mask, other=0).to(tl.int32)
        gp1 = tl.load(G_T1 + gi1, eviction_policy="evict_last").to(tl.uint64)
        gp2 = tl.load(G_T2 + gi2, eviction_policy="evict_last").to(tl.uint64)
        gw0 = (gp1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + (gp2 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        gw1 = ((gp1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((gp2 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        gw2 = ((gp1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((gp2 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        gw3 = ((gp1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((gp2 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        gr = tl.load(G_Rblk + b_base + q_idx, mask=b_mask, other=0.0).to(tl.float32)
        acc_g += tl.sum((gw0 * gx0 + gw1 * gx1 + gw2 * gx2 + gw3 * gx3) * gr)

        ps_u = tl.load(U_sk + v + v_offs, mask=mask, other=0).to(tl.uint64)
        ux0 = rx0 * (ps_u & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        ux1 = rx1 * ((ps_u >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        ux2 = rx2 * ((ps_u >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        ux3 = rx3 * ((ps_u >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        ui1 = tl.load(U_Idx1 + gv, mask=mask, other=0).to(tl.int32)
        ui2 = tl.load(U_Idx2 + gv, mask=mask, other=0).to(tl.int32)
        up1 = tl.load(U_T1 + ui1, eviction_policy="evict_last").to(tl.uint64)
        up2 = tl.load(U_T2 + ui2, eviction_policy="evict_last").to(tl.uint64)
        uw0 = (up1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + (up2 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        uw1 = ((up1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((up2 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        uw2 = ((up1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((up2 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        uw3 = ((up1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((up2 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        ur = tl.load(U_Rblk + b_base + q_idx, mask=b_mask, other=0.0).to(tl.float32)
        acc_u += tl.sum((uw0 * ux0 + uw1 * ux1 + uw2 * ux2 + uw3 * ux3) * ur)

    silu_g = acc_g * tl.sigmoid(acc_g)
    tl.store(out_bf16_ptr + row, (silu_g * acc_u).to(tl.bfloat16))


@triton.jit
def rvq_fused_gate_up_silu_l3_kernel(
    G_Idx1, G_T1, G_Idx2, G_T2, G_Idx3, G_T3, G_Rblk, G_sk,
    U_Idx1, U_T1, U_Idx2, U_T2, U_Idx3, U_T3, U_Rblk, U_sk,
    x_rot_u64_ptr, out_bf16_ptr,
    rows, cols,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= rows:
        return
    acc_g = 0.0
    acc_u = 0.0
    n_vecs_per_row = cols // 4
    blks_per_row = cols // 128
    row_vec_base = row * n_vecs_per_row
    row_blk_base = row * blks_per_row
    v_offs = tl.arange(0, BLOCK_V)
    q_idx = v_offs >> 5

    for v in range(0, n_vecs_per_row, BLOCK_V):
        gv = row_vec_base + v + v_offs
        mask = (v + v_offs) < n_vecs_per_row
        b_base = row_blk_base + (v // 32)
        b_mask = (v // 32 + q_idx) < blks_per_row

        px = tl.load(x_rot_u64_ptr + v + v_offs, mask=mask, other=0).to(tl.uint64)
        rx0 = (px & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        rx1 = ((px >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        rx2 = ((px >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        rx3 = ((px >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        ps_g = tl.load(G_sk + v + v_offs, mask=mask, other=0).to(tl.uint64)
        gx0 = rx0 * (ps_g & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        gx1 = rx1 * ((ps_g >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        gx2 = rx2 * ((ps_g >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        gx3 = rx3 * ((ps_g >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        gi1 = tl.load(G_Idx1 + gv, mask=mask, other=0).to(tl.int32)
        gi2 = tl.load(G_Idx2 + gv, mask=mask, other=0).to(tl.int32)
        gi3 = tl.load(G_Idx3 + gv, mask=mask, other=0).to(tl.int32)
        gp1 = tl.load(G_T1 + gi1, eviction_policy="evict_last").to(tl.uint64)
        gp2 = tl.load(G_T2 + gi2, eviction_policy="evict_last").to(tl.uint64)
        gp3 = tl.load(G_T3 + gi3, eviction_policy="evict_last").to(tl.uint64)
        gw0 = (gp1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + (gp2 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + (gp3 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        gw1 = ((gp1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((gp2 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((gp3 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        gw2 = ((gp1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((gp2 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((gp3 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        gw3 = ((gp1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((gp2 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((gp3 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        gr = tl.load(G_Rblk + b_base + q_idx, mask=b_mask, other=0.0).to(tl.float32)
        acc_g += tl.sum((gw0 * gx0 + gw1 * gx1 + gw2 * gx2 + gw3 * gx3) * gr)

        ps_u = tl.load(U_sk + v + v_offs, mask=mask, other=0).to(tl.uint64)
        ux0 = rx0 * (ps_u & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        ux1 = rx1 * ((ps_u >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        ux2 = rx2 * ((ps_u >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        ux3 = rx3 * ((ps_u >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        ui1 = tl.load(U_Idx1 + gv, mask=mask, other=0).to(tl.int32)
        ui2 = tl.load(U_Idx2 + gv, mask=mask, other=0).to(tl.int32)
        ui3 = tl.load(U_Idx3 + gv, mask=mask, other=0).to(tl.int32)
        up1 = tl.load(U_T1 + ui1, eviction_policy="evict_last").to(tl.uint64)
        up2 = tl.load(U_T2 + ui2, eviction_policy="evict_last").to(tl.uint64)
        up3 = tl.load(U_T3 + ui3, eviction_policy="evict_last").to(tl.uint64)
        uw0 = (up1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + (up2 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + (up3 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        uw1 = ((up1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((up2 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((up3 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        uw2 = ((up1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((up2 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((up3 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        uw3 = ((up1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((up2 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((up3 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        ur = tl.load(U_Rblk + b_base + q_idx, mask=b_mask, other=0.0).to(tl.float32)
        acc_u += tl.sum((uw0 * ux0 + uw1 * ux1 + uw2 * ux2 + uw3 * ux3) * ur)

    silu_g = acc_g * tl.sigmoid(acc_g)
    tl.store(out_bf16_ptr + row, (silu_g * acc_u).to(tl.bfloat16))


# ---------------------------------------------------------------------------
# 4. RVQ G=8 Champion Multi-row, Single-row & Fast BF16 Dequant Kernels
# ---------------------------------------------------------------------------
@triton.jit
def rvq_g8_multirow_kernel(
    pk_ptr,
    tl0_ptr, th0_ptr, tl1_ptr, th1_ptr, tl2_ptr, th2_ptr, tl3_ptr, th3_ptr,
    rblk_ptr, xr_ptr, sk_ptr, out_ptr,
    N, K,
    STAGES: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_V8: tl.constexpr,
):
    """Champion G=8 Multi-row MatVec (BN=16 for L2*, BN=8 for L3/L4, BV8=64)."""
    pid_n = tl.program_id(0)
    rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = rows < N
    num_v8 = K // 8
    v8_offs = tl.arange(0, BLOCK_V8)
    acc = tl.zeros((BLOCK_N, BLOCK_V8), dtype=tl.float32)

    for start in range(0, num_v8, BLOCK_V8):
        vo = start + v8_offs
        mask_k = vo < num_v8
        mask_2d = mask_n[:, None] & mask_k[None, :]
        pk = tl.load(pk_ptr + rows[:, None] * num_v8 + vo[None, :], mask=mask_2d, other=0, eviction_policy="evict_first").to(tl.uint32)
        i0 = pk & 0xFF
        wl0 = tl.load(tl0_ptr + i0, mask=mask_2d, other=0, eviction_policy="evict_last").to(tl.uint64)
        wh0 = tl.load(th0_ptr + i0, mask=mask_2d, other=0, eviction_policy="evict_last").to(tl.uint64)
        w0 = (wl0 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w1 = ((wl0 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w2 = ((wl0 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w3 = ((wl0 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w4 = (wh0 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w5 = ((wh0 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w6 = ((wh0 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w7 = ((wh0 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        if STAGES >= 2:
            i1 = (pk >> 8) & 0xFF
            wl1 = tl.load(tl1_ptr + i1, mask=mask_2d, other=0, eviction_policy="evict_last").to(tl.uint64)
            wh1 = tl.load(th1_ptr + i1, mask=mask_2d, other=0, eviction_policy="evict_last").to(tl.uint64)
            w0 += (wl1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w1 += ((wl1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w2 += ((wl1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w3 += ((wl1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w4 += (wh1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w5 += ((wh1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w6 += ((wh1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w7 += ((wh1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        if STAGES >= 3:
            i2 = (pk >> 16) & 0xFF
            wl2 = tl.load(tl2_ptr + i2, mask=mask_2d, other=0, eviction_policy="evict_last").to(tl.uint64)
            wh2 = tl.load(th2_ptr + i2, mask=mask_2d, other=0, eviction_policy="evict_last").to(tl.uint64)
            w0 += (wl2 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w1 += ((wl2 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w2 += ((wl2 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w3 += ((wl2 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w4 += (wh2 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w5 += ((wh2 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w6 += ((wh2 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w7 += ((wh2 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        if STAGES >= 4:
            i3 = (pk >> 24) & 0xFF
            wl3 = tl.load(tl3_ptr + i3, mask=mask_2d, other=0, eviction_policy="evict_last").to(tl.uint64)
            wh3 = tl.load(th3_ptr + i3, mask=mask_2d, other=0, eviction_policy="evict_last").to(tl.uint64)
            w0 += (wl3 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w1 += ((wl3 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w2 += ((wl3 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w3 += ((wl3 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w4 += (wh3 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w5 += ((wh3 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w6 += ((wh3 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w7 += ((wh3 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        rb = tl.load(rblk_ptr + rows[:, None] * (K // 128) + (vo[None, :] // 16), mask=mask_2d, other=0.0).to(tl.float32)

        vo_lo = vo * 2
        vo_hi = vo * 2 + 1
        x_lo = tl.load(xr_ptr + vo_lo, mask=mask_k, other=0).to(tl.uint64)[None, :]
        x_hi = tl.load(xr_ptr + vo_hi, mask=mask_k, other=0).to(tl.uint64)[None, :]
        s_lo = tl.load(sk_ptr + vo_lo, mask=mask_k, other=0).to(tl.uint64)[None, :]
        s_hi = tl.load(sk_ptr + vo_hi, mask=mask_k, other=0).to(tl.uint64)[None, :]

        x0 = (x_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * (s_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x1 = ((x_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((s_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x2 = ((x_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((s_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x3 = ((x_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((s_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x4 = (x_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * (s_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x5 = ((x_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((s_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x6 = ((x_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((s_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x7 = ((x_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((s_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        acc += (w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4 + w5 * x5 + w6 * x6 + w7 * x7) * rb

    tl.store(out_ptr + rows, tl.sum(acc, axis=1), mask=mask_n)


@triton.jit
def rvq_g8_dequant_bf16_any_kernel(
    packed_ptr,
    tl0_ptr, th0_ptr, tl1_ptr, th1_ptr, tl2_ptr, th2_ptr, tl3_ptr, th3_ptr,
    rblk_ptr, sk_ptr, out_bf16_ptr,
    N, K,
    STAGES: tl.constexpr,
    BLOCK_V8: tl.constexpr,
):
    """Dequantizes RVQ G=8 (2..4 stages) to BF16 buffer for Tensor Core Prefill (Full / Chunk512)."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    num_v8 = K // 8
    vo = pid_k * BLOCK_V8 + tl.arange(0, BLOCK_V8)
    mask = vo < num_v8

    pk = tl.load(packed_ptr + pid_n * num_v8 + vo, mask=mask, other=0, eviction_policy="evict_first").to(tl.uint32)
    idx0 = pk & 0xFF
    w_lo = tl.load(tl0_ptr + idx0, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
    w_hi = tl.load(th0_ptr + idx0, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
    w0 = (w_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    w1 = ((w_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    w2 = ((w_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    w3 = ((w_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    w4 = (w_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    w5 = ((w_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    w6 = ((w_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    w7 = ((w_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

    if STAGES >= 2:
        idx1 = (pk >> 8) & 0xFF
        w_lo = tl.load(tl1_ptr + idx1, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        w_hi = tl.load(th1_ptr + idx1, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        w0 += (w_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w1 += ((w_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w2 += ((w_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w3 += ((w_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w4 += (w_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w5 += ((w_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w6 += ((w_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w7 += ((w_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

    if STAGES >= 3:
        idx2 = (pk >> 16) & 0xFF
        w_lo = tl.load(tl2_ptr + idx2, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        w_hi = tl.load(th2_ptr + idx2, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        w0 += (w_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w1 += ((w_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w2 += ((w_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w3 += ((w_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w4 += (w_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w5 += ((w_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w6 += ((w_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w7 += ((w_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

    if STAGES >= 4:
        idx3 = (pk >> 24) & 0xFF
        w_lo = tl.load(tl3_ptr + idx3, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        w_hi = tl.load(th3_ptr + idx3, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        w0 += (w_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w1 += ((w_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w2 += ((w_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w3 += ((w_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w4 += (w_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w5 += ((w_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w6 += ((w_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w7 += ((w_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

    rb = tl.load(rblk_ptr + pid_n * (K // 128) + (vo // 16), mask=mask, other=0.0).to(tl.float32)
    vo_lo = vo * 2
    vo_hi = vo * 2 + 1
    s_lo = tl.load(sk_ptr + vo_lo, mask=mask, other=0).to(tl.uint64)
    s_hi = tl.load(sk_ptr + vo_hi, mask=mask, other=0).to(tl.uint64)

    o0 = (w0 * rb * (s_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64)
    o1 = (w1 * rb * ((s_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64)
    o2 = (w2 * rb * ((s_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64)
    o3 = (w3 * rb * ((s_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64)
    o4 = (w4 * rb * (s_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64)
    o5 = (w5 * rb * ((s_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64)
    o6 = (w6 * rb * ((s_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64)
    o7 = (w7 * rb * ((s_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64)

    out_i64 = out_bf16_ptr.to(tl.pointer_type(tl.int64))
    base_i64 = pid_n * (K // 4)
    tl.store(out_i64 + base_i64 + vo_lo, (o0 | (o1 << 16) | (o2 << 32) | (o3 << 48)).to(tl.int64), mask=mask)
    tl.store(out_i64 + base_i64 + vo_hi, (o4 | (o5 << 16) | (o6 << 32) | (o7 << 48)).to(tl.int64), mask=mask)


@triton.jit
def rvq_g8_packed_v2_kernel(
    packed_ptr,
    tl0_ptr, th0_ptr, tl1_ptr, th1_ptr, tl2_ptr, th2_ptr, tl3_ptr, th3_ptr,
    rblk_ptr, xr_ptr, sk_ptr, out_ptr,
    N, K,
    STAGES: tl.constexpr,
    BLOCK_V8: tl.constexpr,
):
    row = tl.program_id(0)
    num_v8 = K // 8
    v8_offs = tl.arange(0, BLOCK_V8)
    row_base = row * num_v8
    rb_base = row * (K // 128)
    acc = tl.zeros((BLOCK_V8,), dtype=tl.float32)

    for start in range(0, num_v8, BLOCK_V8):
        vo = start + v8_offs
        mask = vo < num_v8
        pk = tl.load(packed_ptr + row_base + vo, mask=mask, other=0, eviction_policy="evict_first").to(tl.uint32)

        idx0 = pk & 0xFF
        w_lo = tl.load(tl0_ptr + idx0, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        w_hi = tl.load(th0_ptr + idx0, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        w0 = (w_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w1 = ((w_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w2 = ((w_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w3 = ((w_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w4 = (w_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w5 = ((w_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w6 = ((w_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w7 = ((w_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        if STAGES >= 2:
            idx1 = (pk >> 8) & 0xFF
            w_lo = tl.load(tl1_ptr + idx1, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
            w_hi = tl.load(th1_ptr + idx1, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
            w0 += (w_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w1 += ((w_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w2 += ((w_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w3 += ((w_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w4 += (w_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w5 += ((w_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w6 += ((w_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w7 += ((w_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        if STAGES >= 3:
            idx2 = (pk >> 16) & 0xFF
            w_lo = tl.load(tl2_ptr + idx2, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
            w_hi = tl.load(th2_ptr + idx2, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
            w0 += (w_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w1 += ((w_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w2 += ((w_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w3 += ((w_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w4 += (w_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w5 += ((w_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w6 += ((w_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w7 += ((w_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        if STAGES >= 4:
            idx3 = (pk >> 24) & 0xFF
            w_lo = tl.load(tl3_ptr + idx3, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
            w_hi = tl.load(th3_ptr + idx3, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
            w0 += (w_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w1 += ((w_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w2 += ((w_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w3 += ((w_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w4 += (w_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w5 += ((w_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w6 += ((w_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w7 += ((w_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        rb = tl.load(rblk_ptr + rb_base + (vo // 16), mask=mask, other=0.0).to(tl.float32)
        vo_lo = vo * 2
        vo_hi = vo * 2 + 1
        x_lo = tl.load(xr_ptr + vo_lo, mask=mask, other=0).to(tl.uint64)
        x_hi = tl.load(xr_ptr + vo_hi, mask=mask, other=0).to(tl.uint64)
        s_lo = tl.load(sk_ptr + vo_lo, mask=mask, other=0).to(tl.uint64)
        s_hi = tl.load(sk_ptr + vo_hi, mask=mask, other=0).to(tl.uint64)

        x0 = (x_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * (s_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x1 = ((x_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((s_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x2 = ((x_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((s_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x3 = ((x_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((s_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x4 = (x_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * (s_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x5 = ((x_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((s_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x6 = ((x_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((s_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x7 = ((x_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((s_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        acc += (w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4 + w5 * x5 + w6 * x6 + w7 * x7) * rb

    tl.store(out_ptr + row, tl.sum(acc, axis=0))


# ---------------------------------------------------------------------------
# 5. MoE Asymmetric Split Kernels (pk12 uint16 + pk3 uint8 + hot_map) & Attention
# ---------------------------------------------------------------------------
@triton.jit
def rvq_g8_moe_gate_up_silu_split_kernel(
    topk_idx_ptr, topk_w_ptr, hot_map_ptr,
    g_pk12_ptr, g_pk3_ptr, g_tl0, g_th0, g_tl1, g_th1, g_tl2, g_th2, g_rblk_ptr,
    u_pk12_ptr, u_pk3_ptr, u_tl0, u_th0, u_tl1, u_th1, u_tl2, u_th2, u_rblk_ptr,
    xr_ptr, out_inter_ptr,
    E_stride_pk, E_stride_rb, N, K, M_STRIDE: tl.constexpr,
    W_THRESH: tl.constexpr,
    BLOCK_V8: tl.constexpr,
):
    row = tl.program_id(0)
    ms = tl.program_id(1)
    m = ms // M_STRIDE
    exp_w = tl.load(topk_w_ptr + ms).to(tl.float32)
    if exp_w < W_THRESH:
        tl.store(out_inter_ptr + ms * N + row, tl.full((), 0.0, dtype=tl.bfloat16))
        return
    exp_id = tl.load(topk_idx_ptr + ms).to(tl.int32)
    hot_slot = tl.load(hot_map_ptr + exp_id).to(tl.int32)

    num_v8 = K // 8
    num_rb = K // 128
    v8_offs = tl.arange(0, BLOCK_V8)

    row_base = exp_id * E_stride_pk + row * num_v8
    hot_base = hot_slot * E_stride_pk + row * num_v8
    rb_base = exp_id * E_stride_rb + row * num_rb
    x_base = m * K

    acc_g = tl.zeros((BLOCK_V8,), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_V8,), dtype=tl.float32)

    for start in range(0, num_v8, BLOCK_V8):
        vo = start + v8_offs
        mask = vo < num_v8
        ko = x_base + vo * 8
        x0 = tl.load(xr_ptr + ko + 0, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(xr_ptr + ko + 1, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(xr_ptr + ko + 2, mask=mask, other=0.0).to(tl.float32)
        x3 = tl.load(xr_ptr + ko + 3, mask=mask, other=0.0).to(tl.float32)
        x4 = tl.load(xr_ptr + ko + 4, mask=mask, other=0.0).to(tl.float32)
        x5 = tl.load(xr_ptr + ko + 5, mask=mask, other=0.0).to(tl.float32)
        x6 = tl.load(xr_ptr + ko + 6, mask=mask, other=0.0).to(tl.float32)
        x7 = tl.load(xr_ptr + ko + 7, mask=mask, other=0.0).to(tl.float32)

        rb_idx = vo // 16
        rb_mask = mask & (rb_idx < num_rb)

        pk_g = tl.load(g_pk12_ptr + row_base + vo, mask=mask, other=0, eviction_policy="evict_first").to(tl.uint32)
        gi0 = pk_g & 0xFF
        gi1 = (pk_g >> 8) & 0xFF
        wl0 = tl.load(g_tl0 + gi0, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        wh0 = tl.load(g_th0 + gi0, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        wl1 = tl.load(g_tl1 + gi1, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        wh1 = tl.load(g_th1 + gi1, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)

        gw0 = (wl0 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + (wl1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        gw1 = ((wl0 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((wl1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        gw2 = ((wl0 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((wl1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        gw3 = ((wl0 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((wl1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        gw4 = (wh0 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + (wh1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        gw5 = ((wh0 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((wh1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        gw6 = ((wh0 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((wh1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        gw7 = ((wh0 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((wh1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        pk_u = tl.load(u_pk12_ptr + row_base + vo, mask=mask, other=0, eviction_policy="evict_first").to(tl.uint32)
        ui0 = pk_u & 0xFF
        ui1 = (pk_u >> 8) & 0xFF
        ul0 = tl.load(u_tl0 + ui0, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        uh0 = tl.load(u_th0 + ui0, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        ul1 = tl.load(u_tl1 + ui1, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        uh1 = tl.load(u_th1 + ui1, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)

        uw0 = (ul0 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + (ul1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        uw1 = ((ul0 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((ul1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        uw2 = ((ul0 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((ul1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        uw3 = ((ul0 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((ul1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        uw4 = (uh0 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + (uh1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        uw5 = ((uh0 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((uh1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        uw6 = ((uh0 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((uh1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        uw7 = ((uh0 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((uh1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        if hot_slot >= 0:
            gi2 = tl.load(g_pk3_ptr + hot_base + vo, mask=mask, other=0, eviction_policy="evict_first").to(tl.int32)
            wl2 = tl.load(g_tl2 + gi2, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
            wh2 = tl.load(g_th2 + gi2, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
            gw0 += (wl2 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            gw1 += ((wl2 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            gw2 += ((wl2 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            gw3 += ((wl2 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            gw4 += (wh2 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            gw5 += ((wh2 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            gw6 += ((wh2 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            gw7 += ((wh2 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

            ui2 = tl.load(u_pk3_ptr + hot_base + vo, mask=mask, other=0, eviction_policy="evict_first").to(tl.int32)
            ul2 = tl.load(u_tl2 + ui2, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
            uh2 = tl.load(u_th2 + ui2, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
            uw0 += (ul2 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            uw1 += ((ul2 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            uw2 += ((ul2 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            uw3 += ((ul2 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            uw4 += (uh2 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            uw5 += ((uh2 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            uw6 += ((uh2 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            uw7 += ((uh2 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        rb_g = tl.load(g_rblk_ptr + rb_base + rb_idx, mask=rb_mask, other=0.0).to(tl.float32)
        rb_u = tl.load(u_rblk_ptr + rb_base + rb_idx, mask=rb_mask, other=0.0).to(tl.float32)
        acc_g += (gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4 + gw5 * x5 + gw6 * x6 + gw7 * x7) * rb_g
        acc_u += (uw0 * x0 + uw1 * x1 + uw2 * x2 + uw3 * x3 + uw4 * x4 + uw5 * x5 + uw6 * x6 + uw7 * x7) * rb_u

    g_sum = tl.sum(acc_g, axis=0)
    u_sum = tl.sum(acc_u, axis=0)
    silu_g = g_sum * tl.sigmoid(g_sum)
    tl.store(out_inter_ptr + ms * N + row, (silu_g * u_sum).to(tl.bfloat16))


@triton.jit
def rvq_g8_moe_down_weighted_split_kernel(
    topk_idx_ptr, topk_w_ptr, hot_map_ptr,
    d_pk12_ptr, d_pk3_ptr, d_tl0, d_th0, d_tl1, d_th1, d_tl2, d_th2, d_rblk_ptr,
    inter_rot_ptr, out_ptr,
    E_stride_pk, E_stride_rb, N, K,
    TOP_K: tl.constexpr,
    W_THRESH: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_V8: tl.constexpr,
):
    pid_n = tl.program_id(0)
    m = tl.program_id(1)
    rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = rows < N
    num_v8 = K // 8
    num_rb = K // 128
    v8_offs = tl.arange(0, BLOCK_V8)

    total_out = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for slot in tl.static_range(TOP_K):
        ms = m * TOP_K + slot
        exp_w = tl.load(topk_w_ptr + ms).to(tl.float32)
        if exp_w >= W_THRESH:
            exp_id = tl.load(topk_idx_ptr + ms).to(tl.int32)
            hot_slot = tl.load(hot_map_ptr + exp_id).to(tl.int32)
            acc_slot = tl.zeros((BLOCK_N, BLOCK_V8), dtype=tl.float32)
            in_base = ms * K

            for start in range(0, num_v8, BLOCK_V8):
                vo = start + v8_offs
                mask_k = vo < num_v8
                mask_2d = mask_n[:, None] & mask_k[None, :]
                ko = in_base + vo * 8

                x0 = tl.load(inter_rot_ptr + ko + 0, mask=mask_k, other=0.0).to(tl.float32)[None, :]
                x1 = tl.load(inter_rot_ptr + ko + 1, mask=mask_k, other=0.0).to(tl.float32)[None, :]
                x2 = tl.load(inter_rot_ptr + ko + 2, mask=mask_k, other=0.0).to(tl.float32)[None, :]
                x3 = tl.load(inter_rot_ptr + ko + 3, mask=mask_k, other=0.0).to(tl.float32)[None, :]
                x4 = tl.load(inter_rot_ptr + ko + 4, mask=mask_k, other=0.0).to(tl.float32)[None, :]
                x5 = tl.load(inter_rot_ptr + ko + 5, mask=mask_k, other=0.0).to(tl.float32)[None, :]
                x6 = tl.load(inter_rot_ptr + ko + 6, mask=mask_k, other=0.0).to(tl.float32)[None, :]
                x7 = tl.load(inter_rot_ptr + ko + 7, mask=mask_k, other=0.0).to(tl.float32)[None, :]

                pk_ptrs = d_pk12_ptr + exp_id * E_stride_pk + rows[:, None] * num_v8 + vo[None, :]
                pk12 = tl.load(pk_ptrs, mask=mask_2d, other=0, eviction_policy="evict_first").to(tl.uint32)
                i0 = pk12 & 0xFF
                i1 = (pk12 >> 8) & 0xFF

                wl0 = tl.load(d_tl0 + i0, mask=mask_2d, other=0, eviction_policy="evict_last").to(tl.uint64)
                wh0 = tl.load(d_th0 + i0, mask=mask_2d, other=0, eviction_policy="evict_last").to(tl.uint64)
                wl1 = tl.load(d_tl1 + i1, mask=mask_2d, other=0, eviction_policy="evict_last").to(tl.uint64)
                wh1 = tl.load(d_th1 + i1, mask=mask_2d, other=0, eviction_policy="evict_last").to(tl.uint64)

                w0 = (wl0 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + (wl1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                w1 = ((wl0 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((wl1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                w2 = ((wl0 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((wl1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                w3 = ((wl0 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((wl1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                w4 = (wh0 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + (wh1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                w5 = ((wh0 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((wh1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                w6 = ((wh0 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((wh1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                w7 = ((wh0 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((wh1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

                if hot_slot >= 0:
                    i2 = tl.load(d_pk3_ptr + hot_slot * E_stride_pk + rows[:, None] * num_v8 + vo[None, :], mask=mask_2d, other=0, eviction_policy="evict_first").to(tl.int32)
                    wl2 = tl.load(d_tl2 + i2, mask=mask_2d, other=0, eviction_policy="evict_last").to(tl.uint64)
                    wh2 = tl.load(d_th2 + i2, mask=mask_2d, other=0, eviction_policy="evict_last").to(tl.uint64)
                    w0 += (wl2 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                    w1 += ((wl2 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                    w2 += ((wl2 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                    w3 += ((wl2 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                    w4 += (wh2 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                    w5 += ((wh2 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                    w6 += ((wh2 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                    w7 += ((wh2 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

                rb_idx = vo // 16
                rb_mask = mask_n[:, None] & (rb_idx[None, :] < num_rb)
                rb = tl.load(d_rblk_ptr + exp_id * E_stride_rb + rows[:, None] * num_rb + rb_idx[None, :], mask=rb_mask, other=0.0).to(tl.float32)
                acc_slot += (w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4 + w5 * x5 + w6 * x6 + w7 * x7) * rb

            total_out += exp_w * tl.sum(acc_slot, axis=1)

    tl.store(out_ptr + m * N + rows, total_out.to(tl.bfloat16), mask=mask_n)


@triton.jit
def rvq_g8_m4_kernel(
    packed_ptr, tl0_ptr, th0_ptr, tl1_ptr, th1_ptr, tl2_ptr, th2_ptr, tl3_ptr, th3_ptr,
    rblk_ptr, xr_m4_ptr, out_m4_ptr,
    N, K, STAGES: tl.constexpr, BLOCK_V8: tl.constexpr,
):
    row = tl.program_id(0)
    num_v8 = K // 8
    num_rb = K // 128
    v8_offs = tl.arange(0, BLOCK_V8)
    row_base = row * num_v8
    rb_base = row * num_rb

    a0 = tl.zeros((BLOCK_V8,), dtype=tl.float32)
    a1 = tl.zeros((BLOCK_V8,), dtype=tl.float32)
    a2 = tl.zeros((BLOCK_V8,), dtype=tl.float32)
    a3 = tl.zeros((BLOCK_V8,), dtype=tl.float32)

    for start in range(0, num_v8, BLOCK_V8):
        vo = start + v8_offs
        mask = vo < num_v8
        pk = tl.load(packed_ptr + row_base + vo, mask=mask, other=0, eviction_policy="evict_first").to(tl.uint32)

        idx0 = pk & 0xFF
        wl0 = tl.load(tl0_ptr + idx0, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        wh0 = tl.load(th0_ptr + idx0, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        w0 = (wl0 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w1 = ((wl0 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w2 = ((wl0 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w3 = ((wl0 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w4 = (wh0 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w5 = ((wh0 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w6 = ((wh0 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w7 = ((wh0 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        if STAGES >= 2:
            idx1 = (pk >> 8) & 0xFF
            wl1 = tl.load(tl1_ptr + idx1, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
            wh1 = tl.load(th1_ptr + idx1, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
            w0 += (wl1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w1 += ((wl1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w2 += ((wl1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w3 += ((wl1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w4 += (wh1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w5 += ((wh1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w6 += ((wh1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w7 += ((wh1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        if STAGES >= 3:
            idx2 = (pk >> 16) & 0xFF
            wl2 = tl.load(tl2_ptr + idx2, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
            wh2 = tl.load(th2_ptr + idx2, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
            w0 += (wl2 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w1 += ((wl2 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w2 += ((wl2 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w3 += ((wl2 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w4 += (wh2 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w5 += ((wh2 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w6 += ((wh2 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w7 += ((wh2 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        if STAGES >= 4:
            idx3 = (pk >> 24) & 0xFF
            wl3 = tl.load(tl3_ptr + idx3, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
            wh3 = tl.load(th3_ptr + idx3, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
            w0 += (wl3 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w1 += ((wl3 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w2 += ((wl3 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w3 += ((wl3 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w4 += (wh3 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w5 += ((wh3 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w6 += ((wh3 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w7 += ((wh3 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        rb_idx = vo // 16
        rb_mask = mask & (rb_idx < num_rb)
        rb = tl.load(rblk_ptr + rb_base + rb_idx, mask=rb_mask, other=0.0).to(tl.float32)
        w0 *= rb; w1 *= rb; w2 *= rb; w3 *= rb
        w4 *= rb; w5 *= rb; w6 *= rb; w7 *= rb

        ko = vo * 8
        for m in tl.static_range(4):
            xb = m * K + ko
            x0 = tl.load(xr_m4_ptr + xb + 0, mask=mask, other=0.0).to(tl.float32)
            x1 = tl.load(xr_m4_ptr + xb + 1, mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(xr_m4_ptr + xb + 2, mask=mask, other=0.0).to(tl.float32)
            x3 = tl.load(xr_m4_ptr + xb + 3, mask=mask, other=0.0).to(tl.float32)
            x4 = tl.load(xr_m4_ptr + xb + 4, mask=mask, other=0.0).to(tl.float32)
            x5 = tl.load(xr_m4_ptr + xb + 5, mask=mask, other=0.0).to(tl.float32)
            x6 = tl.load(xr_m4_ptr + xb + 6, mask=mask, other=0.0).to(tl.float32)
            x7 = tl.load(xr_m4_ptr + xb + 7, mask=mask, other=0.0).to(tl.float32)
            dp = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4 + w5 * x5 + w6 * x6 + w7 * x7
            if m == 0:
                a0 += dp
            elif m == 1:
                a1 += dp
            elif m == 2:
                a2 += dp
            else:
                a3 += dp

    tl.store(out_m4_ptr + 0 * N + row, tl.sum(a0, axis=0).to(tl.bfloat16))
    tl.store(out_m4_ptr + 1 * N + row, tl.sum(a1, axis=0).to(tl.bfloat16))
    tl.store(out_m4_ptr + 2 * N + row, tl.sum(a2, axis=0).to(tl.bfloat16))
    tl.store(out_m4_ptr + 3 * N + row, tl.sum(a3, axis=0).to(tl.bfloat16))


@triton.jit
def apply_rope_mha_kernel(
    q_ptr, k_ptr, pos_ptr, cos_ptr, sin_ptr,
    n_heads: tl.constexpr, head_dim: tl.constexpr, HALF: tl.constexpr,
):
    h = tl.program_id(0)
    m = tl.program_id(1)
    pos = tl.load(pos_ptr) + m
    offs = tl.arange(0, HALF)
    c = tl.load(cos_ptr + pos * HALF + offs).to(tl.float32)
    s = tl.load(sin_ptr + pos * HALF + offs).to(tl.float32)

    base = m * (n_heads * head_dim) + h * head_dim
    q0 = tl.load(q_ptr + base + offs).to(tl.float32)
    q1 = tl.load(q_ptr + base + HALF + offs).to(tl.float32)
    tl.store(q_ptr + base + offs, (q0 * c - q1 * s).to(tl.bfloat16))
    tl.store(q_ptr + base + HALF + offs, (q0 * s + q1 * c).to(tl.bfloat16))

    k0 = tl.load(k_ptr + base + offs).to(tl.float32)
    k1 = tl.load(k_ptr + base + HALF + offs).to(tl.float32)
    tl.store(k_ptr + base + offs, (k0 * c - k1 * s).to(tl.bfloat16))
    tl.store(k_ptr + base + HALF + offs, (k0 * s + k1 * c).to(tl.bfloat16))


@triton.jit
def kv_write_mha_fp8_kernel(
    k_ptr, v_ptr, k_cache_ptr, v_cache_ptr, pos_ptr,
    kv_stride_pos: tl.constexpr, dim: tl.constexpr,
):
    m = tl.program_id(0)
    pos = tl.load(pos_ptr) + m
    offs = tl.arange(0, 256)
    src_base = m * dim
    dst_base = pos * kv_stride_pos
    for base in range(0, dim, 256):
        mask = (base + offs) < dim
        k_val = tl.load(k_ptr + src_base + base + offs, mask=mask, other=0.0).to(tl.float32)
        v_val = tl.load(v_ptr + src_base + base + offs, mask=mask, other=0.0).to(tl.float32)
        k_val = tl.minimum(tl.maximum(k_val, -448.0), 448.0).to(tl.float8e4nv)
        v_val = tl.minimum(tl.maximum(v_val, -448.0), 448.0).to(tl.float8e4nv)
        tl.store(k_cache_ptr + dst_base + base + offs, k_val, mask=mask)
        tl.store(v_cache_ptr + dst_base + base + offs, v_val, mask=mask)


@triton.jit
def mha_sdpa_fp8_kernel(
    q_ptr, k_cache_ptr, v_cache_ptr, out_ptr, pos_ptr,
    n_heads: tl.constexpr, head_dim: tl.constexpr, max_seq: tl.constexpr,
    SCALE: tl.constexpr, BLOCK_T: tl.constexpr,
):
    h = tl.program_id(0)
    m = tl.program_id(1)
    pos = tl.load(pos_ptr) + m
    kv_len = pos + 1
    d_offs = tl.arange(0, head_dim)
    q = tl.load(q_ptr + m * (n_heads * head_dim) + h * head_dim + d_offs).to(tl.float32) * SCALE

    m_i = -1e9
    l_i = 0.0
    acc = tl.zeros((head_dim,), dtype=tl.float32)
    t_offs = tl.arange(0, BLOCK_T)

    for start_t in range(0, max_seq, BLOCK_T):
        if start_t < kv_len:
            ts = start_t + t_offs
            t_mask = ts < kv_len
            k_ptrs = k_cache_ptr + ts[:, None] * (n_heads * head_dim) + h * head_dim + d_offs[None, :]
            v_ptrs = v_cache_ptr + ts[:, None] * (n_heads * head_dim) + h * head_dim + d_offs[None, :]
            k_tile = tl.load(k_ptrs, mask=t_mask[:, None], other=0.0).to(tl.float32)
            v_tile = tl.load(v_ptrs, mask=t_mask[:, None], other=0.0).to(tl.float32)

            scores = tl.sum(k_tile * q[None, :], axis=1)
            scores = tl.where(t_mask, scores, -1e9)
            m_ij = tl.maximum(m_i, tl.max(scores, axis=0))
            p = tl.exp(scores - m_ij)
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
            m_i = m_ij

    tl.store(out_ptr + m * (n_heads * head_dim) + h * head_dim + d_offs, (acc / l_i).to(tl.bfloat16))


@triton.jit
def gqa_sdpa_decode_kernel(
    q_ptr, k_cache_ptr, v_cache_ptr, out_ptr, pos_ptr,
    gqa_group: tl.constexpr, head_dim: tl.constexpr, max_seq: tl.constexpr,
    SCALE: tl.constexpr, BLOCK_T: tl.constexpr,
):
    h = tl.program_id(0)
    kv_h = h // gqa_group
    pos = tl.load(pos_ptr)
    kv_len = pos + 1
    d_offs = tl.arange(0, head_dim)
    q = tl.load(q_ptr + h * head_dim + d_offs).to(tl.float32) * SCALE

    m_i = -1e9
    l_i = 0.0
    acc = tl.zeros((head_dim,), dtype=tl.float32)
    t_offs = tl.arange(0, BLOCK_T)
    kv_base = kv_h * max_seq * head_dim

    start_t = 0
    while start_t < kv_len:
        ts = start_t + t_offs
        t_mask = ts < kv_len
        ptrs = kv_base + ts[:, None] * head_dim + d_offs[None, :]
        k_tile = tl.load(k_cache_ptr + ptrs, mask=t_mask[:, None], other=0.0).to(tl.float32)
        v_tile = tl.load(v_cache_ptr + ptrs, mask=t_mask[:, None], other=0.0).to(tl.float32)

        scores = tl.sum(k_tile * q[None, :], axis=1)
        scores = tl.where(t_mask, scores, -1e9)
        m_ij = tl.maximum(m_i, tl.max(scores, axis=0))
        p = tl.exp(scores - m_ij)
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
        m_i = m_ij
        start_t += BLOCK_T

    tl.store(out_ptr + h * head_dim + d_offs, (acc / l_i).to(tl.bfloat16))
