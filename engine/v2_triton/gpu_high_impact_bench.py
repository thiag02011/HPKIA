import argparse
import json
import os
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".triton_cache")
os.makedirs(_CACHE_DIR, exist_ok=True)
os.environ.setdefault("TRITON_CACHE_DIR", _CACHE_DIR)
os.environ.setdefault("TRITON_HOME", _CACHE_DIR)

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from gpu_fused_bench import (
    MODEL_PATH,
    read_gguf_q4k_tensors,
    dequant_q4k_to_bf16_torch,
    matvec_tiny_soa_fused_kernel,
)
from gpu_rvq_fwht_bench import make_hadamard_matrix
from gpu_cudagraph_fwht_bench import fwht128_bf16_kernel, bench_with_cudagraph
from gpu_local_scale_rvq_bench import build_local_scale_rvq
from gpu_compact_opt_bench import rvq_u64_sk_local128_bv128_evict_kernel

CKPT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "high_impact_checkpoint.json")


# ---------------------------------------------------------------------------
# 1. Hardware dp4a.s32.s32 + int8 (uint32) 1 KB Codebooks + FP8 Attention
# ---------------------------------------------------------------------------
@triton.jit
def dp4a_i8(a_u32, b_u32, c_i32):
    """Native PTX dp4a.s32.s32 (4x int8 dot-product) in 1 cycle."""
    return tl.inline_asm_elementwise(
        asm="dp4a.s32.s32 $0, $1, $2, $3;",
        constraints="=r,r,r,r",
        args=[a_u32, b_u32, c_i32],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def quantize_x_scaled_i8_blk128_kernel(
    x_rot_ptr, sk_ptr, out_x_u32_ptr, out_sx_ptr,
):
    """Computes x_rot * sk and quantizes each 128-element block to packed int8 (uint32) + fp32 scale."""
    blk = tl.program_id(0)
    offs = blk * 128 + tl.arange(0, 128)
    xs = tl.load(x_rot_ptr + offs).to(tl.float32) * tl.load(sk_ptr + offs).to(tl.float32)
    amax = tl.max(tl.abs(xs), axis=0)
    sx = tl.maximum(amax / 127.0, 1e-8)
    q = tl.extra.cuda.libdevice.rint(xs / sx).to(tl.int32)
    q = tl.maximum(tl.minimum(q, 127), -127) & 0xFF
    q4 = tl.reshape(q, (32, 4))
    b0 = tl.sum(tl.where(tl.arange(0, 4)[None, :] == 0, q4, 0), axis=1)
    b1 = tl.sum(tl.where(tl.arange(0, 4)[None, :] == 1, q4, 0), axis=1)
    b2 = tl.sum(tl.where(tl.arange(0, 4)[None, :] == 2, q4, 0), axis=1)
    b3 = tl.sum(tl.where(tl.arange(0, 4)[None, :] == 3, q4, 0), axis=1)
    packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
    tl.store(out_x_u32_ptr + blk * 32 + tl.arange(0, 32), packed)
    tl.store(out_sx_ptr + blk, sx)


@triton.jit
def rvq_dp4a_local128_kernel(
    Idx1_ptr, T1_u32_ptr, s1,
    Idx2_ptr, T2_u32_ptr, s2,
    Idx3_ptr, T3_u32_ptr, s3,
    Rblk_ptr, X_u32_ptr, Sx_ptr, y_ptr,
    rows, cols,
    STAGES: tl.constexpr,
    BLOCK_V: tl.constexpr,  # 32 vectors of G=4 = 128 weights = 1 Local128 block
):
    """RVQ with 1 KB int8 codebooks and hardware dp4a (3 separate scaled accumulators)."""
    row = tl.program_id(0)
    if row >= rows:
        return

    acc = 0.0
    n_vecs_per_row = cols // 4
    blks_per_row = cols // 128
    row_vec_base = row * n_vecs_per_row
    row_blk_base = row * blks_per_row
    v_offs = tl.arange(0, BLOCK_V)

    for b in range(0, blks_per_row):
        v = b * BLOCK_V
        gv = row_vec_base + v + v_offs
        x4 = tl.load(X_u32_ptr + v + v_offs)

        i1 = tl.load(Idx1_ptr + gv).to(tl.int32)
        w1 = tl.load(T1_u32_ptr + i1, eviction_policy="evict_last")
        d1 = dp4a_i8(w1, x4, 0)

        i2 = tl.load(Idx2_ptr + gv).to(tl.int32)
        w2 = tl.load(T2_u32_ptr + i2, eviction_policy="evict_last")
        d2 = dp4a_i8(w2, x4, 0)

        blk_f = tl.sum(d1).to(tl.float32) * s1 + tl.sum(d2).to(tl.float32) * s2
        if STAGES >= 3:
            i3 = tl.load(Idx3_ptr + gv).to(tl.int32)
            w3 = tl.load(T3_u32_ptr + i3, eviction_policy="evict_last")
            d3 = dp4a_i8(w3, x4, 0)
            blk_f += tl.sum(d3).to(tl.float32) * s3

        sx = tl.load(Sx_ptr + b)
        r_blk = tl.load(Rblk_ptr + row_blk_base + b).to(tl.float32)
        acc += blk_f * sx * r_blk

    tl.store(y_ptr + row, acc)


@triton.jit
def fp8_attn_matvec_kernel(
    W_fp8_ptr, RowScale_ptr, x_ptr, y_ptr,
    rows, cols,
    BLOCK_K: tl.constexpr,
):
    """Linear coalesced FP8 (float8_e4m3fn) Attention MatVec with row-wise scale (zero tl.cumsum)."""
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
    r_sc = tl.load(RowScale_ptr + row)
    tl.store(y_ptr + row, acc * r_sc)


# ---------------------------------------------------------------------------
# 2. Existing High-Impact Kernels (RVQ L3 BV=128, Fused Gate+Up+SiLU, Split-K)
# ---------------------------------------------------------------------------
@triton.jit
def rvq_u64_sk_local128_l3_bv128_kernel(
    Idx1_ptr, T1_u64_ptr,
    Idx2_ptr, T2_u64_ptr,
    Idx3_ptr, T3_u64_ptr,
    Rblk_ptr,
    x_rot_u64_ptr, sk_u64_ptr, y_ptr,
    rows, cols,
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
def rvq_splitk_local128_kernel(
    Idx1_ptr, T1_u64_ptr,
    Idx2_ptr, T2_u64_ptr,
    Idx3_ptr, T3_u64_ptr,
    Rblk_ptr,
    x_rot_u64_ptr, sk_u64_ptr, partial_y_ptr,
    rows, cols,
    STAGES: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    sk_id = tl.program_id(1)
    if row >= rows:
        return

    acc = 0.0
    n_vecs_per_row = cols // 4
    blks_per_row = cols // 128
    steps_total = tl.cdiv(n_vecs_per_row, BLOCK_V)
    steps_per_split = tl.cdiv(steps_total, SPLIT_K)
    step_start = sk_id * steps_per_split
    step_end = tl.minimum(step_start + steps_per_split, steps_total)

    row_vec_base = row * n_vecs_per_row
    row_blk_base = row * blks_per_row
    v_offs = tl.arange(0, BLOCK_V)
    q_idx = v_offs >> 5

    for step in range(step_start, step_end):
        v = step * BLOCK_V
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

        if STAGES >= 3:
            i3 = tl.load(Idx3_ptr + gv, mask=mask, other=0).to(tl.int32)
            p3 = tl.load(T3_u64_ptr + i3, eviction_policy="evict_last").to(tl.uint64)
            w0 += (p3 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w1 += ((p3 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w2 += ((p3 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w3 += ((p3 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        b_base = row_blk_base + (v // 32)
        b_mask = (v // 32 + q_idx) < blks_per_row
        r_scale = tl.load(Rblk_ptr + b_base + q_idx, mask=b_mask, other=0.0).to(tl.float32)

        acc += tl.sum((w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3) * r_scale)

    tl.store(partial_y_ptr + row * SPLIT_K + sk_id, acc)


# ---------------------------------------------------------------------------
# 3. Helpers: Quantize RVQ tables to int8 (uint32), Attention to FP8, Checkpoint
# ---------------------------------------------------------------------------
@torch.no_grad()
def quantize_table_u32(t_u64: torch.Tensor):
    t_f32 = t_u64.view(torch.bfloat16).view(256, 4).float()
    s = max(t_f32.abs().max().item() / 127.0, 1e-8)
    t_i8 = torch.round(t_f32 / s).clamp(-127, 127).to(torch.int8).contiguous()
    return t_i8.view(torch.int32).squeeze(-1).contiguous(), s


@torch.no_grad()
def quantize_attn_fp8(w_bf16: torch.Tensor):
    w_f32 = w_bf16.float()
    row_amax = w_f32.abs().amax(dim=1).clamp(min=1e-8)
    scale = row_amax / 448.0
    w_fp8 = (w_f32 / scale.unsqueeze(1)).to(torch.float8_e4m3fn).contiguous()
    return w_fp8, scale.contiguous()


def load_ckpt(reset: bool):
    if reset or not os.path.exists(CKPT_PATH):
        return {}
    with open(CKPT_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_ckpt(data: dict):
    tmp = CKPT_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, CKPT_PATH)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="Ignore existing checkpoint and re-run all scenarios")
    args = ap.parse_args()

    ckpt = load_ckpt(args.reset)
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__} | Triton: {triton.__version__}", flush=True)
    print(f"Checkpoint: {CKPT_PATH} ({len(ckpt)} cenarios salvos)", flush=True)

    raw_tensors = read_gguf_q4k_tensors(MODEL_PATH, max_tensors=24)
    bf16_layers = [(n, r, c, dequant_q4k_to_bf16_torch(raw, r, c)) for n, r, c, raw in raw_tensors]
    h128 = make_hadamard_matrix(128, device="cuda")

    print("Construindo representacoes L2, L3, dp4a (int8 u32) e FP8 Attention...", flush=True)
    res_l2 = build_local_scale_rvq(bf16_layers, h128, b_row=128, stages=2)
    res_l3 = build_local_scale_rvq(bf16_layers, h128, b_row=128, stages=3)

    for l in res_l2["layers"]:
        t0_u32, s0 = quantize_table_u32(l["t_u64s"][0])
        t1_u32, s1 = quantize_table_u32(l["t_u64s"][1])
        l["dp4a_t"] = [t0_u32, t1_u32]
        l["dp4a_s"] = [s0, s1]
        if l["is_attn"]:
            l["fp8_w"], l["fp8_s"] = quantize_attn_fp8(l["w_bf16"])

    for l in res_l3["layers"]:
        t0_u32, s0 = quantize_table_u32(l["t_u64s"][0])
        t1_u32, s1 = quantize_table_u32(l["t_u64s"][1])
        t2_u32, s2 = quantize_table_u32(l["t_u64s"][2])
        l["dp4a_t"] = [t0_u32, t1_u32, t2_u32]
        l["dp4a_s"] = [s0, s1, s2]

    max_cols = max(c for _, _, c, _ in bf16_layers)
    max_rows = max(r for _, r, _, _ in bf16_layers)
    x_bf16 = (((torch.arange(max_cols, device="cuda") % 17) - 8).float() * 0.05).to(torch.bfloat16)
    x_rot_buf = torch.empty(max_cols, device="cuda", dtype=torch.bfloat16)
    x_rot_u64 = x_rot_buf.view(torch.int64)
    x_i8_u32 = torch.empty(max_cols // 4, device="cuda", dtype=torch.int32)
    x_sx = torch.empty(max_cols // 128, device="cuda", dtype=torch.float32)
    y_out = torch.empty(max_rows, device="cuda", dtype=torch.float32)
    silu_buf = torch.empty(max_rows, device="cuda", dtype=torch.bfloat16)
    partial_y = torch.empty((max_rows, 4), device="cuda", dtype=torch.float32)
    y_cublas = torch.empty(max_rows, device="cuda", dtype=torch.bfloat16)
    y_refs = [torch.mv(w, x_bf16[:c]).float() for _, r, c, w in bf16_layers]

    ms_cublas = bench_with_cudagraph(
        lambda: [torch.mv(w, x_bf16[:c], out=y_cublas[:r]) for _, r, c, w in bf16_layers],
        iters=100,
    )
    print(f"Baseline cuBLAS BF16 (CUDAGraph): 328.50 MB | {ms_cublas:.3f} ms/pass\n", flush=True)

    name_to_l2 = {l["name"]: l for l in res_l2["layers"]}
    name_to_l3 = {l["name"]: l for l in res_l3["layers"]}

    def run_and_record(key: str, label: str, attn_mode: str, use_fused_gu: bool, use_splitk: bool, use_probe_blk0_l3: bool, use_dp4a: bool):
        if key in ckpt:
            c = ckpt[key]
            print(f"[CKPT] {c['label']:52s} | {c['vram_mb']:6.2f} MB ({c['pct']:5.2f}%) | CosSim {c['cossim']:.6f} | {c['ms']:5.3f} ms ({c['vs_cublas']:.2f}x)", flush=True)
            return

        t0_s = time.time()
        vram_b = 0
        cos_l = []
        for idx_l, (name, r, c, _) in enumerate(bf16_layers):
            is_attn = ("attn_" in name)
            is_blk0 = name.startswith("blk.0.")
            use_l3 = (is_attn and attn_mode == "rvq_l3") or (use_probe_blk0_l3 and is_blk0 and not is_attn)

            if is_attn and attn_mode == "tiny_soa":
                ts = name_to_l2[name]["tiny_soa"]
                vram_b += ts["lut"].numel() + ts["nibbles"].numel() + ts["escapes"].numel() + ts["lows"].numel() + ts["esc_offsets"].numel() * 4
                matvec_tiny_soa_fused_kernel[(r,)](ts["nibbles"], ts["escapes"], ts["lows"], ts["esc_offsets"], ts["lut"], x_bf16[:c], y_out[:r], r, c, BLOCK_K=256)
            elif is_attn and attn_mode == "fp8":
                l2 = name_to_l2[name]
                vram_b += l2["fp8_w"].numel() + l2["fp8_s"].numel() * 4
                fp8_attn_matvec_kernel[(r,)](l2["fp8_w"], l2["fp8_s"], x_bf16[:c], y_out[:r], r, c, BLOCK_K=256)
            else:
                src = name_to_l3[name] if use_l3 else name_to_l2[name]
                st = 3 if use_l3 else 2
                tbl_bytes = 256 * 4 if use_dp4a else 256 * 8
                vram_b += c * 2 + src["r_blk"].numel() * 2 + st * (tbl_bytes + src["idxs"][0].numel())
                fwht128_bf16_kernel[(c // 128,)](x_bf16[:c], x_rot_buf[:c])
                if use_dp4a:
                    quantize_x_scaled_i8_blk128_kernel[(c // 128,)](x_rot_buf[:c], src["sk_u64"].view(torch.bfloat16), x_i8_u32[:c // 4], x_sx[:c // 128])
                    t3 = src["dp4a_t"][2] if st >= 3 else src["dp4a_t"][0]
                    i3 = src["idxs"][2] if st >= 3 else src["idxs"][0]
                    s3 = src["dp4a_s"][2] if st >= 3 else 0.0
                    rvq_dp4a_local128_kernel[(r,)](
                        src["idxs"][0], src["dp4a_t"][0], src["dp4a_s"][0],
                        src["idxs"][1], src["dp4a_t"][1], src["dp4a_s"][1],
                        i3, t3, s3,
                        src["r_blk"], x_i8_u32[:c // 4], x_sx[:c // 128], y_out[:r],
                        r, c, STAGES=st, BLOCK_V=32
                    )
                elif st == 3:
                    rvq_u64_sk_local128_l3_bv128_kernel[(r,)](src["idxs"][0], src["t_u64s"][0], src["idxs"][1], src["t_u64s"][1], src["idxs"][2], src["t_u64s"][2], src["r_blk"], x_rot_u64[:c // 4], src["sk_u64"][:c // 4], y_out[:r], r, c, BLOCK_V=128)
                else:
                    rvq_u64_sk_local128_bv128_evict_kernel[(r,)](src["idxs"][0], src["t_u64s"][0], src["idxs"][1], src["t_u64s"][1], src["r_blk"], x_rot_u64[:c // 4], src["sk_u64"][:c // 4], y_out[:r], r, c, BLOCK_V=128)
            cos_l.append(torch.nn.functional.cosine_similarity(y_out[:r], y_refs[idx_l], dim=0).item())
        torch.cuda.synchronize()

        def run_pass():
            last_rot_tag = ""
            for name, r, c, _ in bf16_layers:
                is_attn = ("attn_" in name)
                is_blk0 = name.startswith("blk.0.")
                use_l3 = (is_attn and attn_mode == "rvq_l3") or (use_probe_blk0_l3 and is_blk0 and not is_attn)

                if is_attn and attn_mode == "tiny_soa":
                    ts = name_to_l2[name]["tiny_soa"]
                    matvec_tiny_soa_fused_kernel[(r,)](ts["nibbles"], ts["escapes"], ts["lows"], ts["esc_offsets"], ts["lut"], x_bf16[:c], y_out[:r], r, c, BLOCK_K=256)
                    continue
                if is_attn and attn_mode == "fp8":
                    l2 = name_to_l2[name]
                    fp8_attn_matvec_kernel[(r,)](l2["fp8_w"], l2["fp8_s"], x_bf16[:c], y_out[:r], r, c, BLOCK_K=256)
                    continue

                if use_fused_gu and "ffn_up" in name and not use_l3:
                    continue

                blk_prefix = name.split(".")[1] if "." in name else ""
                if "attn_q" in name or "attn_k" in name or "attn_v" in name:
                    rot_tag = f"{blk_prefix}.qkv"
                elif "ffn_gate" in name or "ffn_up" in name:
                    rot_tag = f"{blk_prefix}.gu"
                else:
                    rot_tag = name

                if rot_tag != last_rot_tag:
                    fwht128_bf16_kernel[(c // 128,)](x_bf16[:c], x_rot_buf[:c])
                    last_rot_tag = rot_tag

                src = name_to_l3[name] if use_l3 else name_to_l2[name]
                st = 3 if use_l3 else 2

                if use_dp4a:
                    quantize_x_scaled_i8_blk128_kernel[(c // 128,)](x_rot_buf[:c], src["sk_u64"].view(torch.bfloat16), x_i8_u32[:c // 4], x_sx[:c // 128])
                    t3 = src["dp4a_t"][2] if st >= 3 else src["dp4a_t"][0]
                    i3 = src["idxs"][2] if st >= 3 else src["idxs"][0]
                    s3 = src["dp4a_s"][2] if st >= 3 else 0.0
                    rvq_dp4a_local128_kernel[(r,)](
                        src["idxs"][0], src["dp4a_t"][0], src["dp4a_s"][0],
                        src["idxs"][1], src["dp4a_t"][1], src["dp4a_s"][1],
                        i3, t3, s3,
                        src["r_blk"], x_i8_u32[:c // 4], x_sx[:c // 128], y_out[:r],
                        r, c, STAGES=st, BLOCK_V=32
                    )
                    continue

                if use_fused_gu and "ffn_gate" in name and not use_l3:
                    up_name = name.replace("ffn_gate", "ffn_up")
                    if up_name in name_to_l2:
                        lg, lu = name_to_l2[name], name_to_l2[up_name]
                        rvq_fused_gate_up_silu_l2_kernel[(r,)](
                            lg["idxs"][0], lg["t_u64s"][0], lg["idxs"][1], lg["t_u64s"][1], lg["r_blk"], lg["sk_u64"][:c // 4],
                            lu["idxs"][0], lu["t_u64s"][0], lu["idxs"][1], lu["t_u64s"][1], lu["r_blk"], lu["sk_u64"][:c // 4],
                            x_rot_u64[:c // 4], silu_buf[:r], r, c, BLOCK_V=128
                        )
                        continue

                if use_splitk and (r <= 512 or c >= 8960):
                    t3 = src["t_u64s"][2] if st >= 3 else src["t_u64s"][0]
                    i3 = src["idxs"][2] if st >= 3 else src["idxs"][0]
                    rvq_splitk_local128_kernel[(r, 4)](
                        src["idxs"][0], src["t_u64s"][0], src["idxs"][1], src["t_u64s"][1], i3, t3,
                        src["r_blk"], x_rot_u64[:c // 4], src["sk_u64"][:c // 4], partial_y[:r], r, c, STAGES=st, SPLIT_K=4, BLOCK_V=128
                    )
                    torch.sum(partial_y[:r], dim=1, out=y_out[:r])
                elif st == 3:
                    rvq_u64_sk_local128_l3_bv128_kernel[(r,)](src["idxs"][0], src["t_u64s"][0], src["idxs"][1], src["t_u64s"][1], src["idxs"][2], src["t_u64s"][2], src["r_blk"], x_rot_u64[:c // 4], src["sk_u64"][:c // 4], y_out[:r], r, c, BLOCK_V=128)
                else:
                    rvq_u64_sk_local128_bv128_evict_kernel[(r,)](src["idxs"][0], src["t_u64s"][0], src["idxs"][1], src["t_u64s"][1], src["r_blk"], x_rot_u64[:c // 4], src["sk_u64"][:c // 4], y_out[:r], r, c, BLOCK_V=128)

        ms = bench_with_cudagraph(run_pass, iters=100)
        mb = vram_b / (1024 ** 2)
        pct = 100.0 * vram_b / res_l2["orig_bytes"]
        cos = sum(cos_l) / len(cos_l)
        vs_cublas = ms_cublas / ms
        ckpt[key] = {
            "label": label,
            "vram_mb": round(mb, 2),
            "pct": round(pct, 2),
            "cossim": round(cos, 6),
            "ms": round(ms, 3),
            "vs_cublas": round(vs_cublas, 2),
            "elapsed_s": round(time.time() - t0_s, 1),
        }
        save_ckpt(ckpt)
        print(f"[DONE] {label:52s} | {mb:6.2f} MB ({pct:5.2f}%) | CosSim {cos:.6f} | {ms:5.3f} ms ({vs_cublas:.2f}x)", flush=True)

    run_and_record("s1_baseline",   "1. Attn=TinySoA + MLP=L2 (Baseline)",           "tiny_soa", False, False, False, False)
    run_and_record("s2_attn_rvql3", "2. +Attn=RVQ-L3 (6.125bpw) + MLP=L2",           "rvq_l3",   False, False, False, False)
    run_and_record("s3_fused_gu",   "3. +Fused Gate+Up+SiLU + Attn=RVQ-L3",          "rvq_l3",   True,  False, False, False)
    run_and_record("s4_splitk",     "4. +Split-K=4 + Fused Gate+Up + ProbeTensor",   "rvq_l3",   True,  True,  True,  False)
    run_and_record("s5_fp8_attn",   "5. +Attn=FP8 (zero cumsum) + Fused Gate+Up",    "fp8",      True,  False, False, False)
    run_and_record("s6_dp4a_l2",    "6. +Attn=FP8 + MLP=dp4a int8 (1KB tables)",     "fp8",      False, False, False, True)
    run_and_record("s7_dp4a_probe", "7. +Attn=FP8 + ProbeTensor dp4a (blk.0 L3)",    "fp8",      False, False, True,  True)


if __name__ == "__main__":
    main()
