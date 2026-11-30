import os
import time

_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".triton_cache")
os.makedirs(_CACHE_DIR, exist_ok=True)
os.environ.setdefault("TRITON_CACHE_DIR", _CACHE_DIR)
os.environ.setdefault("TRITON_HOME", _CACHE_DIR)

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from gpu_rvq_fwht_bench import make_hadamard_matrix
from gpu_cudagraph_fwht_bench import fwht128_bf16_kernel
from gpu_3profiles_bench import rvq_g8_sk_local128_kernel
from qwen25_e2e_bench import rms_norm


# ============================================================================
# OPT 1: Packed uint32/uint16 RVQ G=8 + eviction_policy (evict_first / evict_last)
# ============================================================================
@triton.jit
def rvq_g8_packed_kernel(
    packed_ptr,   # [N, K//8] int32 (L4: 4 bytes) or uint16 (L2: 2 bytes)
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
    acc = tl.zeros((BLOCK_V8 * 4,), dtype=tl.float32)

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

        # Load xr & sk as int64 (2 per v8 -> 4 bf16 each)
        vo_lo = vo * 2
        vo_hi = vo * 2 + 1
        x_lo = tl.load(xr_ptr + vo_lo, mask=mask, other=0).to(tl.uint64)
        x_hi = tl.load(xr_ptr + vo_hi, mask=mask, other=0).to(tl.uint64)
        s_lo = tl.load(sk_ptr + vo_lo, mask=mask, other=0).to(tl.uint64)
        s_hi = tl.load(sk_ptr + vo_hi, mask=mask, other=0).to(tl.uint64)

        x0 = (x_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x1 = ((x_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x2 = ((x_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x3 = ((x_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x4 = (x_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x5 = ((x_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x6 = ((x_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x7 = ((x_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        s0 = (s_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        s1 = ((s_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        s2 = ((s_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        s3 = ((s_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        s4 = (s_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        s5 = ((s_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        s6 = ((s_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        s7 = ((s_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        # Accumulate into BLOCK_V8*4 dummy? No, scalar sum per v8!
        dot = (
            w0 * x0 * s0 + w1 * x1 * s1 + w2 * x2 * s2 + w3 * x3 * s3 +
            w4 * x4 * s4 + w5 * x5 * s5 + w6 * x6 * s6 + w7 * x7 * s7
        ) * rb
        # Use acc[0:BLOCK_V8] via simple sum; reshape not needed if acc is BLOCK_V8
        # (keeping acc as BLOCK_V8)
        tl.static_assert(BLOCK_V8 > 0)
    # Placeholder: see clean BLOCK_V8 version below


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

        x0 = (x_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x1 = ((x_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x2 = ((x_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x3 = ((x_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x4 = (x_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x5 = ((x_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x6 = ((x_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x7 = ((x_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        s0 = (s_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        s1 = ((s_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        s2 = ((s_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        s3 = ((s_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        s4 = (s_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        s5 = ((s_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        s6 = ((s_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        s7 = ((s_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        acc += (
            w0 * x0 * s0 + w1 * x1 * s1 + w2 * x2 * s2 + w3 * x3 * s3 +
            w4 * x4 * s4 + w5 * x5 * s5 + w6 * x6 * s6 + w7 * x7 * s7
        ) * rb

    tl.store(out_ptr + row, tl.sum(acc, axis=0))


# ============================================================================
# OPT 2: Fused Gate + Up + SwiGLU for G=8 (packed uint16/uint32 + eviction hints)
# ============================================================================
@triton.jit
def rvq_g8_fused_gate_up_silu_kernel(
    pk_g_ptr, tl0_g, th0_g, tl1_g, th1_g, rblk_g, sk_g,
    pk_u_ptr, tl0_u, th0_u, tl1_u, th1_u, rblk_u, sk_u,
    xr_ptr, out_bf16_ptr,
    N, K,
    BLOCK_V8: tl.constexpr,
):
    row = tl.program_id(0)
    num_v8 = K // 8
    v8_offs = tl.arange(0, BLOCK_V8)
    row_base = row * num_v8
    rb_base = row * (K // 128)
    acc_g = tl.zeros((BLOCK_V8,), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_V8,), dtype=tl.float32)

    for start in range(0, num_v8, BLOCK_V8):
        vo = start + v8_offs
        mask = vo < num_v8

        vo_lo = vo * 2
        vo_hi = vo * 2 + 1
        x_lo = tl.load(xr_ptr + vo_lo, mask=mask, other=0).to(tl.uint64)
        x_hi = tl.load(xr_ptr + vo_hi, mask=mask, other=0).to(tl.uint64)
        x0 = (x_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x1 = ((x_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x2 = ((x_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x3 = ((x_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x4 = (x_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x5 = ((x_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x6 = ((x_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x7 = ((x_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        # Gate (L2)
        pkg = tl.load(pk_g_ptr + row_base + vo, mask=mask, other=0, eviction_policy="evict_first").to(tl.uint32)
        ig0 = pkg & 0xFF
        ig1 = (pkg >> 8) & 0xFF
        wl0 = tl.load(tl0_g + ig0, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        wh0 = tl.load(th0_g + ig0, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        wl1 = tl.load(tl1_g + ig1, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        wh1 = tl.load(th1_g + ig1, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        rbg = tl.load(rblk_g + rb_base + (vo // 16), mask=mask, other=0.0).to(tl.float32)
        sg_lo = tl.load(sk_g + vo_lo, mask=mask, other=0).to(tl.uint64)
        sg_hi = tl.load(sk_g + vo_hi, mask=mask, other=0).to(tl.uint64)

        gdot = (
            ((wl0 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + (wl1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * x0 * (sg_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) +
            (((wl0 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((wl1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * x1 * ((sg_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) +
            (((wl0 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((wl1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * x2 * ((sg_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) +
            (((wl0 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((wl1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * x3 * ((sg_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) +
            ((wh0 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + (wh1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * x4 * (sg_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) +
            (((wh0 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((wh1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * x5 * ((sg_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) +
            (((wh0 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((wh1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * x6 * ((sg_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) +
            (((wh0 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((wh1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * x7 * ((sg_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        ) * rbg
        acc_g += gdot

        # Up (L2)
        pku = tl.load(pk_u_ptr + row_base + vo, mask=mask, other=0, eviction_policy="evict_first").to(tl.uint32)
        iu0 = pku & 0xFF
        iu1 = (pku >> 8) & 0xFF
        ul0 = tl.load(tl0_u + iu0, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        uh0 = tl.load(th0_u + iu0, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        ul1 = tl.load(tl1_u + iu1, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        uh1 = tl.load(th1_u + iu1, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        rbu = tl.load(rblk_u + rb_base + (vo // 16), mask=mask, other=0.0).to(tl.float32)
        su_lo = tl.load(sk_u + vo_lo, mask=mask, other=0).to(tl.uint64)
        su_hi = tl.load(sk_u + vo_hi, mask=mask, other=0).to(tl.uint64)

        udot = (
            ((ul0 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + (ul1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * x0 * (su_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) +
            (((ul0 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((ul1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * x1 * ((su_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) +
            (((ul0 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((ul1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * x2 * ((su_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) +
            (((ul0 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((ul1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * x3 * ((su_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) +
            ((uh0 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + (uh1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * x4 * (su_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) +
            (((uh0 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((uh1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * x5 * ((su_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) +
            (((uh0 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((uh1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * x6 * ((su_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) +
            (((uh0 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((uh1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * x7 * ((su_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        ) * rbu
        acc_u += udot

    g_val = tl.sum(acc_g, axis=0)
    u_val = tl.sum(acc_u, axis=0)
    res = g_val * tl.sigmoid(g_val) * u_val
    tl.store(out_bf16_ptr + row, res.to(tl.bfloat16))


# ============================================================================
# OPT 3: Fused RMSNorm + FWHT128 (Zero intermediate VRAM write)
# ============================================================================
@triton.jit
def _fwht_stage(xb, nb: tl.constexpr, half_s: tl.constexpr, stride: tl.constexpr):
    pair = tl.reshape(xb, (nb, half_s, 2, stride))
    a, b = tl.split(pair.permute(0, 1, 3, 2))
    return tl.reshape(tl.join(a + b, a - b).permute(0, 1, 3, 2), (nb, 128))


@triton.jit
def fused_rmsnorm_fwht128_kernel(
    x_ptr, w_ptr, xr_out_ptr,
    eps: tl.constexpr,
    DIM: tl.constexpr,
    BDIM: tl.constexpr,
):
    offs = tl.arange(0, BDIM)
    m = offs < DIM
    x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / DIM + eps)
    xn = (x * inv_rms) * w

    nb: tl.constexpr = BDIM // 128
    xb = tl.reshape(xn, (nb, 128))
    xb = _fwht_stage(xb, nb, 64, 1)
    xb = _fwht_stage(xb, nb, 32, 2)
    xb = _fwht_stage(xb, nb, 16, 4)
    xb = _fwht_stage(xb, nb, 8, 8)
    xb = _fwht_stage(xb, nb, 4, 16)
    xb = _fwht_stage(xb, nb, 2, 32)
    xb = _fwht_stage(xb, nb, 1, 64)
    xb = xb * (1.0 / 11.313708498984761)
    tl.store(xr_out_ptr + offs, tl.reshape(xb, (BDIM,)).to(tl.bfloat16), mask=m)


# ============================================================================
# OPT 4: Split-K RVQ G=8 kernel (for lm_head / large ffn_down)
# ============================================================================
@triton.jit
def rvq_g8_splitk_kernel(
    packed_ptr, tl0_ptr, th0_ptr, tl1_ptr, th1_ptr, rblk_ptr, xr_ptr, sk_ptr, out_ptr,
    N, K,
    SPLIT_K: tl.constexpr,
    BLOCK_V8: tl.constexpr,
):
    row = tl.program_id(0)
    sk_id = tl.program_id(1)
    num_v8 = K // 8
    v8_per_split = tl.cdiv(num_v8, SPLIT_K)
    s_start = sk_id * v8_per_split
    s_end = tl.minimum(s_start + v8_per_split, num_v8)

    v8_offs = tl.arange(0, BLOCK_V8)
    row_base = row * num_v8
    rb_base = row * (K // 128)
    acc = tl.zeros((BLOCK_V8,), dtype=tl.float32)

    for start in range(s_start, s_end, BLOCK_V8):
        vo = start + v8_offs
        mask = vo < s_end
        pk = tl.load(packed_ptr + row_base + vo, mask=mask, other=0, eviction_policy="evict_first").to(tl.uint32)
        idx0 = pk & 0xFF
        idx1 = (pk >> 8) & 0xFF
        wl0 = tl.load(tl0_ptr + idx0, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        wh0 = tl.load(th0_ptr + idx0, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        wl1 = tl.load(tl1_ptr + idx1, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        wh1 = tl.load(th1_ptr + idx1, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        rb = tl.load(rblk_ptr + rb_base + (vo // 16), mask=mask, other=0.0).to(tl.float32)
        vo_lo = vo * 2
        vo_hi = vo * 2 + 1
        x_lo = tl.load(xr_ptr + vo_lo, mask=mask, other=0).to(tl.uint64)
        x_hi = tl.load(xr_ptr + vo_hi, mask=mask, other=0).to(tl.uint64)
        s_lo = tl.load(sk_ptr + vo_lo, mask=mask, other=0).to(tl.uint64)
        s_hi = tl.load(sk_ptr + vo_hi, mask=mask, other=0).to(tl.uint64)

        acc += (
            ((wl0 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + (wl1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * (x_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * (s_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) +
            (((wl0 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((wl1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * ((x_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((s_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) +
            (((wl0 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((wl1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * ((x_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((s_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) +
            (((wl0 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((wl1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * ((x_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((s_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) +
            ((wh0 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + (wh1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * (x_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * (s_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) +
            (((wh0 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((wh1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * ((x_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((s_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) +
            (((wh0 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((wh1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * ((x_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((s_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) +
            (((wh0 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((wh1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * ((x_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((s_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        ) * rb

    tl.atomic_add(out_ptr + row, tl.sum(acc, axis=0))


# ============================================================================
# OPT 5: Triton Dequant-to-BF16 + F.linear (and CUDAGraph M=128) for Prefill
# ============================================================================
@triton.jit
def rvq_g8_dequant_bf16_kernel(
    packed_ptr, tl0_ptr, th0_ptr, tl1_ptr, th1_ptr, rblk_ptr, sk_ptr, out_bf16_ptr,
    N, K,
    BLOCK_V8: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    num_v8 = K // 8
    vo = pid_k * BLOCK_V8 + tl.arange(0, BLOCK_V8)
    mask = vo < num_v8

    pk = tl.load(packed_ptr + pid_n * num_v8 + vo, mask=mask, other=0, eviction_policy="evict_first").to(tl.uint32)
    idx0 = pk & 0xFF
    idx1 = (pk >> 8) & 0xFF
    wl0 = tl.load(tl0_ptr + idx0, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
    wh0 = tl.load(th0_ptr + idx0, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
    wl1 = tl.load(tl1_ptr + idx1, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
    wh1 = tl.load(th1_ptr + idx1, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
    rb = tl.load(rblk_ptr + pid_n * (K // 128) + (vo // 16), mask=mask, other=0.0).to(tl.float32)
    vo_lo = vo * 2
    vo_hi = vo * 2 + 1
    s_lo = tl.load(sk_ptr + vo_lo, mask=mask, other=0).to(tl.uint64)
    s_hi = tl.load(sk_ptr + vo_hi, mask=mask, other=0).to(tl.uint64)

    w0 = (((wl0 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + (wl1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * rb * (s_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64)
    w1 = ((((wl0 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((wl1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * rb * ((s_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64)
    w2 = ((((wl0 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((wl1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * rb * ((s_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64)
    w3 = ((((wl0 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((wl1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * rb * ((s_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64)

    w4 = (((wh0 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + (wh1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * rb * (s_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64)
    w5 = ((((wh0 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((wh1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * rb * ((s_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64)
    w6 = ((((wh0 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((wh1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * rb * ((s_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64)
    w7 = ((((wh0 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((wh1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)) * rb * ((s_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64)

    out_lo = w0 | (w1 << 16) | (w2 << 32) | (w3 << 48)
    out_hi = w4 | (w5 << 16) | (w6 << 32) | (w7 << 48)
    out_i64 = out_bf16_ptr.to(tl.pointer_type(tl.int64))
    base_i64 = pid_n * (K // 4)
    tl.store(out_i64 + base_i64 + vo_lo, out_lo.to(tl.int64), mask=mask)
    tl.store(out_i64 + base_i64 + vo_hi, out_hi.to(tl.int64), mask=mask)


def bench_ms(fn, warmup=10, iters=60):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def make_g8_data(N, K, stages):
    num_v8 = K // 8
    idxs = [torch.randint(0, 256, (N * num_v8,), device="cuda", dtype=torch.uint8) for _ in range(stages)]
    pk = idxs[0].to(torch.int32)
    for s in range(1, stages):
        pk = pk | (idxs[s].to(torch.int32) << (8 * s))
    tls = [torch.randn((256, 4), device="cuda", dtype=torch.bfloat16).view(torch.int64).squeeze(-1) for _ in range(stages)]
    ths = [torch.randn((256, 4), device="cuda", dtype=torch.bfloat16).view(torch.int64).squeeze(-1) for _ in range(stages)]
    rblk = torch.rand((N * (K // 128),), device="cuda", dtype=torch.bfloat16) + 0.1
    sk = (torch.rand((K,), device="cuda", dtype=torch.bfloat16) + 0.1).view(torch.int64)
    return idxs, pk, tls, ths, rblk, sk


def main():
    torch.manual_seed(42)
    print("=== RTX 5060 Quick Benchmark: 5 Optimizations ===\n", flush=True)

    # 1. Opt 1: Packed uint32 + eviction_policy (14B MLP shape: 13824 x 5120, L3 & L4)
    N, K = 13824, 5120
    xr = torch.randn(K, device="cuda", dtype=torch.bfloat16).view(torch.int64)
    out_ref = torch.empty(N, device="cuda", dtype=torch.float32)
    out_opt = torch.empty(N, device="cuda", dtype=torch.float32)

    idxs, pk, tls, ths, rblk, sk = make_g8_data(N, K, 3)
    t_base_l3 = bench_ms(lambda: rvq_g8_sk_local128_kernel[(N,)](idxs[0], tls[0], ths[0], idxs[1], tls[1], ths[1], idxs[2], tls[2], ths[2], rblk, xr, sk, out_ref, N, K, STAGES=3, BLOCK_V8=64))
    t_opt_l3 = bench_ms(lambda: rvq_g8_packed_v2_kernel[(N,)](pk, tls[0], ths[0], tls[1], ths[1], tls[2], ths[2], tls[0], ths[0], rblk, xr, sk, out_opt, N, K, STAGES=3, BLOCK_V8=64))
    diff_l3 = (out_ref - out_opt).abs().max().item()

    idxs4, pk4, tls4, ths4, rblk4, sk4 = make_g8_data(N, K, 4)
    t_opt_l4 = bench_ms(lambda: rvq_g8_packed_v2_kernel[(N,)](pk4, tls4[0], ths4[0], tls4[1], ths4[1], tls4[2], ths4[2], tls4[3], ths4[3], rblk4, xr, sk4, out_opt, N, K, STAGES=4, BLOCK_V8=64))
    print(f"[Opt 1] Packed uint32 + evict_first/last (13824x5120):", flush=True)
    print(f"  L3 baseline: {t_base_l3:.4f} ms -> packed+hints: {t_opt_l3:.4f} ms ({t_base_l3/t_opt_l3:.2f}x) | max_diff={diff_l3:.2e}", flush=True)
    print(f"  L4 packed+hints: {t_opt_l4:.4f} ms\n", flush=True)

    # 2. Opt 2: Fused Gate+Up+SwiGLU for G=8 L2 (13824 x 5120)
    _, pkg, tlg, thg, rbg, skg = make_g8_data(N, K, 2)
    _, pku, tlu, thu, rbu, sku = make_g8_data(N, K, 2)
    gb = torch.empty(N, device="cuda", dtype=torch.float32)
    ub = torch.empty(N, device="cuda", dtype=torch.float32)
    mid_ref = torch.empty(N, device="cuda", dtype=torch.bfloat16)
    mid_opt = torch.empty(N, device="cuda", dtype=torch.bfloat16)

    def run_unfused():
        rvq_g8_packed_v2_kernel[(N,)](pkg, tlg[0], thg[0], tlg[1], thg[1], tlg[0], thg[0], tlg[0], thg[0], rbg, xr, skg, gb, N, K, STAGES=2, BLOCK_V8=64)
        rvq_g8_packed_v2_kernel[(N,)](pku, tlu[0], thu[0], tlu[1], thu[1], tlu[0], thu[0], tlu[0], thu[0], rbu, xr, sku, ub, N, K, STAGES=2, BLOCK_V8=64)
        mid_ref.copy_((F.silu(gb) * ub).to(torch.bfloat16))

    t_unfused = bench_ms(run_unfused)
    t_fused = bench_ms(lambda: rvq_g8_fused_gate_up_silu_kernel[(N,)](pkg, tlg[0], thg[0], tlg[1], thg[1], rbg, skg, pku, tlu[0], thu[0], tlu[1], thu[1], rbu, sku, xr, mid_opt, N, K, BLOCK_V8=64))
    diff_g8 = (mid_ref.float() - mid_opt.float()).abs().max().item()
    print(f"[Opt 2] Fused Gate+Up+SwiGLU G=8 L2 (13824x5120):", flush=True)
    print(f"  2x GEMV + SiLU: {t_unfused:.4f} ms -> Fused 1-kernel: {t_fused:.4f} ms ({t_unfused/t_fused:.2f}x) | max_diff={diff_g8:.2e}\n", flush=True)

    # 3. Opt 3: Fused RMSNorm + FWHT128 (DIM=2048 and DIM=5120)
    for DIM in (2048, 5120):
        x = torch.randn(DIM, device="cuda", dtype=torch.bfloat16)
        w = torch.ones(DIM, device="cuda", dtype=torch.float32)
        xr_ref = torch.empty(DIM, device="cuda", dtype=torch.bfloat16)
        xr_opt = torch.empty(DIM, device="cuda", dtype=torch.bfloat16)

        def run_norm_fwht_sep():
            xn = rms_norm(x, w, 1e-6)
            fwht128_bf16_kernel[(DIM // 128,)](xn, xr_ref)

        t_sep = bench_ms(run_norm_fwht_sep, warmup=20, iters=200)
        BDIM = triton.next_power_of_2(DIM)
        t_fus = bench_ms(lambda: fused_rmsnorm_fwht128_kernel[(1,)](x, w, xr_opt, 1e-6, DIM, BDIM), warmup=20, iters=200)
        diff_n = (xr_ref.float() - xr_opt.float()).abs().max().item()
        print(f"[Opt 3] Fused RMSNorm+FWHT128 (DIM={DIM}): sep={t_sep:.4f} ms -> fused={t_fus:.4f} ms ({t_sep/t_fus:.2f}x) | max_diff={diff_n:.2e}", flush=True)
    print("", flush=True)

    # 4. Opt 4: Split-K on lm_head (152064 x 2048) and ffn_down (5120 x 13824)
    for (RN, RK, label) in [(152064, 2048, "3B lm_head"), (5120, 13824, "14B ffn_down")]:
        _, pks, tlss, thss, rbs, sks = make_g8_data(RN, RK, 2)
        xrs = torch.randn(RK, device="cuda", dtype=torch.bfloat16).view(torch.int64)
        o1 = torch.empty(RN, device="cuda", dtype=torch.float32)
        o4 = torch.empty(RN, device="cuda", dtype=torch.float32)
        t_k1 = bench_ms(lambda: rvq_g8_packed_v2_kernel[(RN,)](pks, tlss[0], thss[0], tlss[1], thss[1], tlss[0], thss[0], tlss[0], thss[0], rbs, xrs, sks, o1, RN, RK, STAGES=2, BLOCK_V8=64))
        def run_sk4():
            o4.zero_()
            rvq_g8_splitk_kernel[(RN, 4)](pks, tlss[0], thss[0], tlss[1], thss[1], rbs, xrs, sks, o4, RN, RK, SPLIT_K=4, BLOCK_V8=64)
        t_k4 = bench_ms(run_sk4)
        diff_sk = (o1 - o4).abs().max().item()
        print(f"[Opt 4] Split-K ({label} {RN}x{RK}): K1={t_k1:.4f} ms -> SK4={t_k4:.4f} ms ({t_k1/t_k4:.2f}x) | max_diff={diff_sk:.2e}", flush=True)
    print("", flush=True)

    # 5. Opt 5: Prefill M=128 / M=512 (13824 x 5120) — PyTorch eager vs Triton Dequant + F.linear (+ CUDAGraph)
    w_buf = torch.empty((N, K), device="cuda", dtype=torch.bfloat16)
    x_pre = torch.randn((512, K), device="cuda", dtype=torch.bfloat16)
    out_pre_ref = torch.empty((512, N), device="cuda", dtype=torch.bfloat16)
    out_pre_opt = torch.empty((512, N), device="cuda", dtype=torch.bfloat16)

    def prefill_eager():
        cb0 = torch.cat([tlg[0].view(torch.bfloat16).view(256, 4), thg[0].view(torch.bfloat16).view(256, 4)], dim=1)
        cb1 = torch.cat([tlg[1].view(torch.bfloat16).view(256, 4), thg[1].view(torch.bfloat16).view(256, 4)], dim=1)
        i0 = (pkg & 0xFF).long()
        i1 = ((pkg >> 8) & 0xFF).long()
        wu = cb0[i0] + cb1[i1]
        w_rot = (wu.view(N, K // 128, 128) * rbg.view(N, K // 128, 1)).view(N, K) * skg.view(torch.bfloat16).unsqueeze(0)
        return F.linear(x_pre, w_rot)

    def prefill_triton_dequant():
        rvq_g8_dequant_bf16_kernel[(N, triton.cdiv(K // 8, 64))](pkg, tlg[0], thg[0], tlg[1], thg[1], rbg, skg, w_buf, N, K, BLOCK_V8=64)
        return F.linear(x_pre, w_buf)

    t_pe = bench_ms(prefill_eager, warmup=5, iters=20)
    t_pt = bench_ms(prefill_triton_dequant, warmup=5, iters=20)
    y_e = prefill_eager()
    y_t = prefill_triton_dequant()
    cos_p = F.cosine_similarity(y_e.float().flatten(), y_t.float().flatten(), dim=0).item()
    print(f"[Opt 5] Prefill M=512 (13824x5120): PyTorch eager={t_pe:.4f} ms -> Triton dequant+cuBLAS={t_pt:.4f} ms ({t_pe/t_pt:.2f}x) | CosSim={cos_p:.6f}", flush=True)
    print(f"  Projected 48-layer 14B prefill (512 tok): ~{t_pe*336/1000:.2f}s -> ~{t_pt*336/1000:.2f}s (for MLP-equiv ops)", flush=True)


if __name__ == "__main__":
    main()
