// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

// Batched Prefill Kernels for HPKIA v3.0 + cuBLAS (cublas64_12.dll Tensor Core BF16 GEMM):
// 1. High-throughput BF16 dequantization kernels (RVQ G=8 L2/L3/L4, RVQ G=4 L2/L3, FP8 E4M3FN)
//    supporting both Full and Chunk512 row slicing (row_start, chunk_rows).
// 2. Batched Fused RMSNorm+FWHT128 & standalone RMSNorm (gridDim.x = S).
// 3. Batched Q/K/V bias + QK-Norm + RoPE + KV-Cache write (gridDim.y = S).
// 4. Batched Causal GQA Flash-Prefill attention (gridDim.x = n_heads, gridDim.y = S).
// Note: FWHT128-only, AddResidual, and SiLU*Mul from transformer_ops.cu already work on S*dim directly.

#include "hpkia/compat_gpu.cuh"

HPKIA_DEVICE uint64_t ldg_u64_pf(const uint64_t* ptr) {
#if defined(__CUDA_ARCH__)
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

// ---------------------------------------------------------------------------
// 1. Dequantize RVQ G=8 (stages = 2, 3, or 4) rows [row_start .. row_start + chunk_rows)
//    with rblk & sk fused into W_eff[chunk_rows, K] (row-major BF16) for cuBLAS GEMM:
//    Y[S, chunk_rows] = X_rot[S, K] @ W_eff[chunk_rows, K]^T
// Launch: blockDim.x = 256, gridDim.x = ceil((chunk_rows * (K / 8)) / 256).
// ---------------------------------------------------------------------------
extern "C" __global__ void hpkia_v3_dequant_rvq_g8_bf16(
    const uint8_t* __restrict__ i0_ptr,
    const uint8_t* __restrict__ i1_ptr,
    const uint8_t* __restrict__ i2_ptr,
    const uint8_t* __restrict__ i3_ptr,
    const uint64_t* __restrict__ tl0_ptr, const uint64_t* __restrict__ th0_ptr,
    const uint64_t* __restrict__ tl1_ptr, const uint64_t* __restrict__ th1_ptr,
    const uint64_t* __restrict__ tl2_ptr, const uint64_t* __restrict__ th2_ptr,
    const uint64_t* __restrict__ tl3_ptr, const uint64_t* __restrict__ th3_ptr,
    const uint16_t* __restrict__ rblk_ptr,
    const uint16_t* __restrict__ sk_ptr,
    uint16_t* __restrict__ out_bf16,
    int row_start,
    int chunk_rows,
    int K,
    int stages
) {
    const int num_v8 = K >> 3;
    const size_t total = (size_t)chunk_rows * (size_t)num_v8;
    const size_t gid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (gid >= total) return;

    const int row_local = (int)(gid / (size_t)num_v8);
    const int v8 = (int)(gid - (size_t)row_local * (size_t)num_v8);
    const int row = row_start + row_local;
    const size_t src_idx = (size_t)row * (size_t)num_v8 + (size_t)v8;

    const uint32_t a = i0_ptr[src_idx];
    const uint32_t b = i1_ptr[src_idx];
    const uint64_t wl0 = ldg_u64_pf(tl0_ptr + a), wh0 = ldg_u64_pf(th0_ptr + a);
    const uint64_t wl1 = ldg_u64_pf(tl1_ptr + b), wh1 = ldg_u64_pf(th1_ptr + b);

    float w0 = bf16_bits_to_f32((uint16_t)(wl0 & 0xFFFFu))        + bf16_bits_to_f32((uint16_t)(wl1 & 0xFFFFu));
    float w1 = bf16_bits_to_f32((uint16_t)((wl0 >> 16) & 0xFFFFu)) + bf16_bits_to_f32((uint16_t)((wl1 >> 16) & 0xFFFFu));
    float w2 = bf16_bits_to_f32((uint16_t)((wl0 >> 32) & 0xFFFFu)) + bf16_bits_to_f32((uint16_t)((wl1 >> 32) & 0xFFFFu));
    float w3 = bf16_bits_to_f32((uint16_t)((wl0 >> 48) & 0xFFFFu)) + bf16_bits_to_f32((uint16_t)((wl1 >> 48) & 0xFFFFu));
    float w4 = bf16_bits_to_f32((uint16_t)(wh0 & 0xFFFFu))        + bf16_bits_to_f32((uint16_t)(wh1 & 0xFFFFu));
    float w5 = bf16_bits_to_f32((uint16_t)((wh0 >> 16) & 0xFFFFu)) + bf16_bits_to_f32((uint16_t)((wh1 >> 16) & 0xFFFFu));
    float w6 = bf16_bits_to_f32((uint16_t)((wh0 >> 32) & 0xFFFFu)) + bf16_bits_to_f32((uint16_t)((wh1 >> 32) & 0xFFFFu));
    float w7 = bf16_bits_to_f32((uint16_t)((wh0 >> 48) & 0xFFFFu)) + bf16_bits_to_f32((uint16_t)((wh1 >> 48) & 0xFFFFu));

    if (stages >= 3) {
        const uint32_t c = i2_ptr[src_idx];
        const uint64_t wl2 = ldg_u64_pf(tl2_ptr + c), wh2 = ldg_u64_pf(th2_ptr + c);
        w0 += bf16_bits_to_f32((uint16_t)(wl2 & 0xFFFFu));
        w1 += bf16_bits_to_f32((uint16_t)((wl2 >> 16) & 0xFFFFu));
        w2 += bf16_bits_to_f32((uint16_t)((wl2 >> 32) & 0xFFFFu));
        w3 += bf16_bits_to_f32((uint16_t)((wl2 >> 48) & 0xFFFFu));
        w4 += bf16_bits_to_f32((uint16_t)(wh2 & 0xFFFFu));
        w5 += bf16_bits_to_f32((uint16_t)((wh2 >> 16) & 0xFFFFu));
        w6 += bf16_bits_to_f32((uint16_t)((wh2 >> 32) & 0xFFFFu));
        w7 += bf16_bits_to_f32((uint16_t)((wh2 >> 48) & 0xFFFFu));
    }
    if (stages >= 4) {
        const uint32_t d = i3_ptr[src_idx];
        const uint64_t wl3 = ldg_u64_pf(tl3_ptr + d), wh3 = ldg_u64_pf(th3_ptr + d);
        w0 += bf16_bits_to_f32((uint16_t)(wl3 & 0xFFFFu));
        w1 += bf16_bits_to_f32((uint16_t)((wl3 >> 16) & 0xFFFFu));
        w2 += bf16_bits_to_f32((uint16_t)((wl3 >> 32) & 0xFFFFu));
        w3 += bf16_bits_to_f32((uint16_t)((wl3 >> 48) & 0xFFFFu));
        w4 += bf16_bits_to_f32((uint16_t)(wh3 & 0xFFFFu));
        w5 += bf16_bits_to_f32((uint16_t)((wh3 >> 16) & 0xFFFFu));
        w6 += bf16_bits_to_f32((uint16_t)((wh3 >> 32) & 0xFFFFu));
        w7 += bf16_bits_to_f32((uint16_t)((wh3 >> 48) & 0xFFFFu));
    }

    const int num_rblk = K >> 7;
    const float rb = bf16_bits_to_f32(rblk_ptr[(size_t)row * (size_t)num_rblk + (size_t)(v8 >> 4)]);
    const uint4 sv = reinterpret_cast<const uint4*>(sk_ptr)[v8];

    uint4 out_v;
    out_v.x = (uint32_t)f32_to_bf16_bits(w0 * rb * bf16_bits_to_f32((uint16_t)(sv.x & 0xFFFFu)))
            | ((uint32_t)f32_to_bf16_bits(w1 * rb * bf16_bits_to_f32((uint16_t)(sv.x >> 16))) << 16);
    out_v.y = (uint32_t)f32_to_bf16_bits(w2 * rb * bf16_bits_to_f32((uint16_t)(sv.y & 0xFFFFu)))
            | ((uint32_t)f32_to_bf16_bits(w3 * rb * bf16_bits_to_f32((uint16_t)(sv.y >> 16))) << 16);
    out_v.z = (uint32_t)f32_to_bf16_bits(w4 * rb * bf16_bits_to_f32((uint16_t)(sv.z & 0xFFFFu)))
            | ((uint32_t)f32_to_bf16_bits(w5 * rb * bf16_bits_to_f32((uint16_t)(sv.z >> 16))) << 16);
    out_v.w = (uint32_t)f32_to_bf16_bits(w6 * rb * bf16_bits_to_f32((uint16_t)(sv.w & 0xFFFFu)))
            | ((uint32_t)f32_to_bf16_bits(w7 * rb * bf16_bits_to_f32((uint16_t)(sv.w >> 16))) << 16);

    reinterpret_cast<uint4*>(out_bf16)[gid] = out_v;
}

// ---------------------------------------------------------------------------
// 2. Dequantize RVQ G=4 (stages = 2 or 3) rows [row_start .. row_start + chunk_rows)
//    Launch: blockDim.x = 256, gridDim.x = ceil((chunk_rows * (K / 4)) / 256).
// ---------------------------------------------------------------------------
extern "C" __global__ void hpkia_v3_dequant_rvq_g4_bf16(
    const uint8_t* __restrict__ i0_ptr,
    const uint8_t* __restrict__ i1_ptr,
    const uint8_t* __restrict__ i2_ptr,
    const uint64_t* __restrict__ t0_ptr,
    const uint64_t* __restrict__ t1_ptr,
    const uint64_t* __restrict__ t2_ptr,
    const uint16_t* __restrict__ rblk_ptr,
    const uint16_t* __restrict__ sk_ptr,
    uint16_t* __restrict__ out_bf16,
    int row_start,
    int chunk_rows,
    int K,
    int stages
) {
    const int num_v4 = K >> 2;
    const size_t total = (size_t)chunk_rows * (size_t)num_v4;
    const size_t gid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (gid >= total) return;

    const int row_local = (int)(gid / (size_t)num_v4);
    const int v4 = (int)(gid - (size_t)row_local * (size_t)num_v4);
    const int row = row_start + row_local;
    const size_t src_idx = (size_t)row * (size_t)num_v4 + (size_t)v4;

    const uint64_t p0 = ldg_u64_pf(t0_ptr + i0_ptr[src_idx]);
    const uint64_t p1 = ldg_u64_pf(t1_ptr + i1_ptr[src_idx]);
    float w0 = bf16_bits_to_f32((uint16_t)(p0 & 0xFFFFu))        + bf16_bits_to_f32((uint16_t)(p1 & 0xFFFFu));
    float w1 = bf16_bits_to_f32((uint16_t)((p0 >> 16) & 0xFFFFu)) + bf16_bits_to_f32((uint16_t)((p1 >> 16) & 0xFFFFu));
    float w2 = bf16_bits_to_f32((uint16_t)((p0 >> 32) & 0xFFFFu)) + bf16_bits_to_f32((uint16_t)((p1 >> 32) & 0xFFFFu));
    float w3 = bf16_bits_to_f32((uint16_t)((p0 >> 48) & 0xFFFFu)) + bf16_bits_to_f32((uint16_t)((p1 >> 48) & 0xFFFFu));

    if (stages >= 3) {
        const uint64_t p2 = ldg_u64_pf(t2_ptr + i2_ptr[src_idx]);
        w0 += bf16_bits_to_f32((uint16_t)(p2 & 0xFFFFu));
        w1 += bf16_bits_to_f32((uint16_t)((p2 >> 16) & 0xFFFFu));
        w2 += bf16_bits_to_f32((uint16_t)((p2 >> 32) & 0xFFFFu));
        w3 += bf16_bits_to_f32((uint16_t)((p2 >> 48) & 0xFFFFu));
    }

    const int num_rblk = K >> 7;
    const float rb = bf16_bits_to_f32(rblk_ptr[(size_t)row * (size_t)num_rblk + (size_t)(v4 >> 5)]);
    const uint2 sv = reinterpret_cast<const uint2*>(sk_ptr)[v4];

    uint2 out_v;
    out_v.x = (uint32_t)f32_to_bf16_bits(w0 * rb * bf16_bits_to_f32((uint16_t)(sv.x & 0xFFFFu)))
            | ((uint32_t)f32_to_bf16_bits(w1 * rb * bf16_bits_to_f32((uint16_t)(sv.x >> 16))) << 16);
    out_v.y = (uint32_t)f32_to_bf16_bits(w2 * rb * bf16_bits_to_f32((uint16_t)(sv.y & 0xFFFFu)))
            | ((uint32_t)f32_to_bf16_bits(w3 * rb * bf16_bits_to_f32((uint16_t)(sv.y >> 16))) << 16);

    reinterpret_cast<uint2*>(out_bf16)[gid] = out_v;
}

// ---------------------------------------------------------------------------
// 3. Dequantize FP8 E4M3FN rows [row_start .. row_start + chunk_rows) -> BF16
//    Launch: blockDim.x = 256, gridDim.x = ceil((chunk_rows * (K / 4)) / 256).
// ---------------------------------------------------------------------------
extern "C" __global__ void hpkia_v3_dequant_fp8_bf16(
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ s_ptr,
    uint16_t* __restrict__ out_bf16,
    int row_start,
    int chunk_rows,
    int K,
    int row_scale_is_scalar
) {
    const int num_v4 = K >> 2;
    const size_t total = (size_t)chunk_rows * (size_t)num_v4;
    const size_t gid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (gid >= total) return;

    const int row_local = (int)(gid / (size_t)num_v4);
    const int v4 = (int)(gid - (size_t)row_local * (size_t)num_v4);
    const int row = row_start + row_local;

    const uint32_t wp = reinterpret_cast<const uint32_t*>(w_fp8)[(size_t)row * (size_t)num_v4 + (size_t)v4];
    const float sc = row_scale_is_scalar ? s_ptr[0] : s_ptr[row];

    uint2 out_v;
    out_v.x = (uint32_t)f32_to_bf16_bits(fp8_e4m3_to_f32((uint8_t)(wp & 0xFFu)) * sc)
            | ((uint32_t)f32_to_bf16_bits(fp8_e4m3_to_f32((uint8_t)((wp >> 8) & 0xFFu)) * sc) << 16);
    out_v.y = (uint32_t)f32_to_bf16_bits(fp8_e4m3_to_f32((uint8_t)((wp >> 16) & 0xFFu)) * sc)
            | ((uint32_t)f32_to_bf16_bits(fp8_e4m3_to_f32((uint8_t)((wp >> 24) & 0xFFu)) * sc) << 16);

    reinterpret_cast<uint2*>(out_bf16)[gid] = out_v;
}

// ---------------------------------------------------------------------------
// 4. Batched Fused RMSNorm + Warp-Butterfly FWHT128 (gridDim.x = S, blockDim.x = 512)
// ---------------------------------------------------------------------------
extern "C" __global__ void hpkia_v3_fused_rmsnorm_fwht128_batch(
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ w_f32,
    uint16_t* __restrict__ xr_out_bf16,
    int dim,
    float eps
) {
    const int tok = blockIdx.x;
    const uint16_t* x_row = x_bf16 + (size_t)tok * (size_t)dim;
    uint16_t* out_row = xr_out_bf16 + (size_t)tok * (size_t)dim;

    __shared__ float warp_sq[32];
    __shared__ float inv_rms_shared;

    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = nthreads >> 5;

    float local_sq = 0.0f;
    for (int i = tid; i < dim; i += nthreads) {
        float v = bf16_bits_to_f32(x_row[i]);
        local_sq += v * v;
    }
    for (int offset = 16; offset > 0; offset >>= 1) local_sq += HPKIA_SHFL_XOR(0xffffffffu, local_sq, offset);
    if (lane == 0) warp_sq[warp_id] = local_sq;
    __syncthreads();

    if (warp_id == 0) {
        float total = (lane < num_warps) ? warp_sq[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) total += HPKIA_SHFL_XOR(0xffffffffu, total, offset);
        if (lane == 0) inv_rms_shared = rsqrtf(total / (float)dim + eps);
    }
    __syncthreads();

    const float inv_rms = inv_rms_shared;
    const float scale = 0.08838834764831845f;
    const int num_blocks_128 = dim >> 7;

    for (int b = warp_id; b < num_blocks_128; b += num_warps) {
        const int base = (b << 7) + (lane << 2);
        float v0 = bf16_bits_to_f32(x_row[base + 0]) * inv_rms * w_f32[base + 0];
        float v1 = bf16_bits_to_f32(x_row[base + 1]) * inv_rms * w_f32[base + 1];
        float v2 = bf16_bits_to_f32(x_row[base + 2]) * inv_rms * w_f32[base + 2];
        float v3 = bf16_bits_to_f32(x_row[base + 3]) * inv_rms * w_f32[base + 3];

        { float a0 = v0 + v1, b0 = v0 - v1, a1 = v2 + v3, b1 = v2 - v3; v0 = a0; v1 = b0; v2 = a1; v3 = b1; }
        { float a0 = v0 + v2, b0 = v0 - v2, a1 = v1 + v3, b1 = v1 - v3; v0 = a0; v2 = b0; v1 = a1; v3 = b1; }

        #pragma unroll
        for (int mask = 1; mask <= 16; mask <<= 1) {
            const bool upper = (lane & mask) != 0;
            float p0 = HPKIA_SHFL_XOR(0xffffffffu, v0, mask);
            float p1 = HPKIA_SHFL_XOR(0xffffffffu, v1, mask);
            float p2 = HPKIA_SHFL_XOR(0xffffffffu, v2, mask);
            float p3 = HPKIA_SHFL_XOR(0xffffffffu, v3, mask);
            v0 = upper ? (p0 - v0) : (v0 + p0);
            v1 = upper ? (p1 - v1) : (v1 + p1);
            v2 = upper ? (p2 - v2) : (v2 + p2);
            v3 = upper ? (p3 - v3) : (v3 + p3);
        }

        out_row[base + 0] = f32_to_bf16_bits(v0 * scale);
        out_row[base + 1] = f32_to_bf16_bits(v1 * scale);
        out_row[base + 2] = f32_to_bf16_bits(v2 * scale);
        out_row[base + 3] = f32_to_bf16_bits(v3 * scale);
    }
}

// ---------------------------------------------------------------------------
// 5. Batched Standalone RMSNorm (gridDim.x = S, blockDim.x = 512)
// ---------------------------------------------------------------------------
extern "C" __global__ void hpkia_v3_rmsnorm_batch(
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ w_f32,
    uint16_t* __restrict__ out_bf16,
    int dim,
    float eps
) {
    const int tok = blockIdx.x;
    const uint16_t* x_row = x_bf16 + (size_t)tok * (size_t)dim;
    uint16_t* out_row = out_bf16 + (size_t)tok * (size_t)dim;

    __shared__ float warp_sq[32];
    __shared__ float inv_rms_s;

    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = nthreads >> 5;

    float sq = 0.0f;
    for (int i = tid; i < dim; i += nthreads) {
        float v = bf16_bits_to_f32(x_row[i]);
        sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sq += HPKIA_SHFL_XOR(0xffffffffu, sq, off);
    if (lane == 0) warp_sq[wid] = sq;
    __syncthreads();

    if (wid == 0) {
        float tot = (lane < nwarps) ? warp_sq[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) tot += HPKIA_SHFL_XOR(0xffffffffu, tot, off);
        if (lane == 0) inv_rms_s = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();

    const float inv_rms = inv_rms_s;
    for (int i = tid; i < dim; i += nthreads) {
        out_row[i] = f32_to_bf16_bits(bf16_bits_to_f32(x_row[i]) * inv_rms * w_f32[i]);
    }
}

// ---------------------------------------------------------------------------
// 6. Batched Q/K/V post-op: bias + optional QK-Norm + RoPE + KV-Cache write.
//    Launch: gridDim.x = n_heads + 2*n_kv, gridDim.y = S, blockDim.x = head_dim.
// ---------------------------------------------------------------------------
extern "C" __global__ void hpkia_v3_qkv_rope_kv_write_batch(
    const float* __restrict__ qb_f32,       // [S, n_heads * head_dim]
    const float* __restrict__ kb_f32,       // [S, n_kv * head_dim]
    const float* __restrict__ vb_f32,       // [S, n_kv * head_dim]
    const float* __restrict__ bq_f32,       // nullable
    const float* __restrict__ bk_f32,       // nullable
    const float* __restrict__ bv_f32,       // nullable
    const float* __restrict__ q_norm_w,     // nullable
    const float* __restrict__ k_norm_w,     // nullable
    uint16_t* __restrict__ q_out_bf16,      // [S, n_heads * head_dim]
    uint8_t* __restrict__ k_cache_layer,    // [n_kv, max_seq, head_dim]
    uint8_t* __restrict__ v_cache_layer,    // [n_kv, max_seq, head_dim]
    float* __restrict__ k_scale_layer,      // [n_kv, max_seq] FP32 scales for kv_mode==2 (nullable)
    float* __restrict__ v_scale_layer,      // [n_kv, max_seq] FP32 scales for kv_mode==2 (nullable)
    int start_pos,
    int max_seq,
    int n_heads,
    int n_kv,
    int head_dim,
    float eps,
    const float* __restrict__ rope_cos,     // [max_seq, head_dim/2]
    const float* __restrict__ rope_sin,     // [max_seq, head_dim/2]
    int rope_interleaved,
    int kv_mode,                            // 0=bf16, 1=fp8, 2=q8_0
    const int32_t* __restrict__ d_start_pos // optional GPU start_pos for CUDA Graph capture
) {
    const int bid = blockIdx.x;
    const int tok = blockIdx.y;
    const int sp = (d_start_pos != nullptr) ? *d_start_pos : start_pos;
    const int pos = sp + tok;
    const int d = threadIdx.x;
    if (d >= head_dim) return;

    __shared__ float s_buf[256];
    __shared__ float s_inv_rms;
    __shared__ float s_scale;

    const int q_dim = n_heads * head_dim;
    const int kv_dim = n_kv * head_dim;
    const int half = head_dim >> 1;

    if (bid >= n_heads + n_kv) {
        const int kv_h = bid - n_heads - n_kv;
        if (kv_h >= n_kv) return;
        const int h_off = kv_h * head_dim + d;
        float v = vb_f32[(size_t)tok * (size_t)kv_dim + (size_t)h_off];
        if (bv_f32 != 0) v += bv_f32[h_off];
        const size_t dst_idx = ((size_t)kv_h * (size_t)max_seq + (size_t)pos) * (size_t)head_dim + (size_t)d;
        if (kv_mode == 2) {
            s_buf[d] = fabsf(v);
            __syncthreads();
            if (d == 0) {
                float amax = 0.0f;
                for (int i = 0; i < head_dim; ++i) {
                    if (s_buf[i] > amax) amax = s_buf[i];
                }
                float sc = (amax > 1e-30f) ? (amax / 127.0f) : 1.0f;
                s_scale = sc;
                v_scale_layer[(size_t)kv_h * (size_t)max_seq + (size_t)pos] = sc;
            }
            __syncthreads();
            int qv = (int)rintf(v / s_scale);
            if (qv > 127) qv = 127;
            if (qv < -127) qv = -127;
            reinterpret_cast<int8_t*>(v_cache_layer)[dst_idx] = (int8_t)qv;
        } else if (kv_mode == 1) {
            v_cache_layer[dst_idx] = f32_to_fp8_e4m3(v);
        } else {
            reinterpret_cast<uint16_t*>(v_cache_layer)[dst_idx] = f32_to_bf16_bits(v);
        }
        return;
    }

    const bool is_q = (bid < n_heads);
    const int h = is_q ? bid : (bid - n_heads);
    const int h_off = h * head_dim + d;
    float val = is_q
        ? qb_f32[(size_t)tok * (size_t)q_dim + (size_t)h_off]
        : kb_f32[(size_t)tok * (size_t)kv_dim + (size_t)h_off];
    const float* bias_ptr = is_q ? bq_f32 : bk_f32;
    if (bias_ptr != 0) val += bias_ptr[h_off];

    val = bf16_bits_to_f32(f32_to_bf16_bits(val));
    s_buf[d] = val;
    __syncthreads();

    const float* norm_w = is_q ? q_norm_w : k_norm_w;
    if (norm_w != 0) {
        if (d == 0) {
            float sq = 0.0f;
            for (int i = 0; i < head_dim; ++i) sq += s_buf[i] * s_buf[i];
            s_inv_rms = rsqrtf(sq / (float)head_dim + eps);
        }
        __syncthreads();
        val = bf16_bits_to_f32(f32_to_bf16_bits(s_buf[d] * s_inv_rms * norm_w[d]));
        s_buf[d] = val;
        __syncthreads();
    }

    const size_t cs_row = (size_t)pos * (size_t)half;
    float out_v;
    if (rope_interleaved) {
        const int pair = d & ~1;
        const int k = d >> 1;
        const float c = rope_cos[cs_row + (size_t)k];
        const float s = rope_sin[cs_row + (size_t)k];
        const float a = s_buf[pair];
        const float b = s_buf[pair + 1];
        out_v = ((d & 1) == 0) ? (a * c - b * s) : (a * s + b * c);
    } else {
        const int k = (d < half) ? d : (d - half);
        const float c = rope_cos[cs_row + (size_t)k];
        const float s = rope_sin[cs_row + (size_t)k];
        const float x0 = s_buf[k];
        const float x1 = s_buf[k + half];
        out_v = (d < half) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }

    if (is_q) {
        q_out_bf16[(size_t)tok * (size_t)q_dim + (size_t)h_off] = f32_to_bf16_bits(out_v);
    } else {
        const size_t dst_idx = ((size_t)h * (size_t)max_seq + (size_t)pos) * (size_t)head_dim + (size_t)d;
        if (kv_mode == 2) {
            __syncthreads(); // ensure all threads finished reading s_buf for RoPE
            s_buf[d] = fabsf(out_v);
            __syncthreads();
            if (d == 0) {
                float amax = 0.0f;
                for (int i = 0; i < head_dim; ++i) {
                    if (s_buf[i] > amax) amax = s_buf[i];
                }
                float sc = (amax > 1e-30f) ? (amax / 127.0f) : 1.0f;
                s_scale = sc;
                k_scale_layer[(size_t)h * (size_t)max_seq + (size_t)pos] = sc;
            }
            __syncthreads();
            int qk = (int)rintf(out_v / s_scale);
            if (qk > 127) qk = 127;
            if (qk < -127) qk = -127;
            reinterpret_cast<int8_t*>(k_cache_layer)[dst_idx] = (int8_t)qk;
        } else if (kv_mode == 1) {
            k_cache_layer[dst_idx] = f32_to_fp8_e4m3(out_v);
        } else {
            reinterpret_cast<uint16_t*>(k_cache_layer)[dst_idx] = f32_to_bf16_bits(out_v);
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Batched Causal GQA Attention for Prefill.
//    Launch: gridDim.x = n_heads, gridDim.y = S, blockDim.x = 256 (8 warps).
// ---------------------------------------------------------------------------
extern "C" __global__ void hpkia_v3_causal_gqa_prefill(
    const uint16_t* __restrict__ q_bf16,        // [S, n_heads * head_dim]
    const uint8_t* __restrict__ k_cache_layer,  // [n_kv, max_seq, head_dim]
    const uint8_t* __restrict__ v_cache_layer,  // [n_kv, max_seq, head_dim]
    const float* __restrict__ k_scale_layer,    // [n_kv, max_seq] FP32 scales for kv_mode==2 (nullable)
    const float* __restrict__ v_scale_layer,    // [n_kv, max_seq] FP32 scales for kv_mode==2 (nullable)
    uint16_t* __restrict__ out_bf16,            // [S, n_heads * head_dim]
    int start_pos,
    int max_seq,
    int n_heads,
    int n_kv,
    int head_dim,
    int kv_mode,                                // 0=bf16, 1=fp8, 2=q8_0
    float sm_scale,
    const int32_t* __restrict__ d_start_pos     // optional GPU start_pos for CUDA Graph capture
) {
    const int h = blockIdx.x;
    const int tok = blockIdx.y;
    if (h >= n_heads) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    const int q_dim = n_heads * head_dim;
    const int kv_h = h / (n_heads / n_kv);
    const int elems_per_lane = head_dim >> 5;
    const int d0 = lane * elems_per_lane;

    const size_t q_base = (size_t)tok * (size_t)q_dim + (size_t)h * (size_t)head_dim;
    float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int e = 0; e < elems_per_lane; ++e) {
        qv[e] = bf16_bits_to_f32(q_bf16[q_base + (size_t)(d0 + e)]);
    }

    const size_t kv_head_off = (size_t)kv_h * (size_t)max_seq * (size_t)head_dim;
    const size_t sc_head_off = (size_t)kv_h * (size_t)max_seq;
    const uint16_t* k16 = reinterpret_cast<const uint16_t*>(k_cache_layer);
    const uint16_t* v16 = reinterpret_cast<const uint16_t*>(v_cache_layer);
    const int8_t* k8 = reinterpret_cast<const int8_t*>(k_cache_layer);
    const int8_t* v8 = reinterpret_cast<const int8_t*>(v_cache_layer);

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int sp = (d_start_pos != nullptr) ? *d_start_pos : start_pos;
    const int seq_len = sp + tok + 1;
    for (int t = wid; t < seq_len; t += nwarps) {
        const size_t tok_off = kv_head_off + (size_t)t * (size_t)head_dim + (size_t)d0;
        float dot = 0.0f;
        float vv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float k_sc = 1.0f;
        float v_sc = 1.0f;
        if (kv_mode == 2) {
            k_sc = k_scale_layer[sc_head_off + (size_t)t];
            v_sc = v_scale_layer[sc_head_off + (size_t)t];
        }
        if (elems_per_lane == 4) {
            if (kv_mode == 2) {
                uint32_t k4 = *reinterpret_cast<const uint32_t*>(k_cache_layer + tok_off);
                uint32_t v4 = *reinterpret_cast<const uint32_t*>(v_cache_layer + tok_off);
                dot = fmaf(qv[0], (float)(int8_t)(k4 & 0xFFu), dot);
                dot = fmaf(qv[1], (float)(int8_t)((k4 >> 8) & 0xFFu), dot);
                dot = fmaf(qv[2], (float)(int8_t)((k4 >> 16) & 0xFFu), dot);
                dot = fmaf(qv[3], (float)(int8_t)(k4 >> 24), dot);
                vv[0] = (float)(int8_t)(v4 & 0xFFu);
                vv[1] = (float)(int8_t)((v4 >> 8) & 0xFFu);
                vv[2] = (float)(int8_t)((v4 >> 16) & 0xFFu);
                vv[3] = (float)(int8_t)(v4 >> 24);
            } else if (kv_mode == 1) {
                uint32_t k4 = *reinterpret_cast<const uint32_t*>(k_cache_layer + tok_off);
                uint32_t v4 = *reinterpret_cast<const uint32_t*>(v_cache_layer + tok_off);
                dot = fmaf(qv[0], fp8_e4m3_to_f32((uint8_t)(k4 & 0xFFu)), dot);
                dot = fmaf(qv[1], fp8_e4m3_to_f32((uint8_t)((k4 >> 8) & 0xFFu)), dot);
                dot = fmaf(qv[2], fp8_e4m3_to_f32((uint8_t)((k4 >> 16) & 0xFFu)), dot);
                dot = fmaf(qv[3], fp8_e4m3_to_f32((uint8_t)(k4 >> 24)), dot);
                vv[0] = fp8_e4m3_to_f32((uint8_t)(v4 & 0xFFu));
                vv[1] = fp8_e4m3_to_f32((uint8_t)((v4 >> 8) & 0xFFu));
                vv[2] = fp8_e4m3_to_f32((uint8_t)((v4 >> 16) & 0xFFu));
                vv[3] = fp8_e4m3_to_f32((uint8_t)(v4 >> 24));
            } else {
                uint2 k4 = *reinterpret_cast<const uint2*>(k16 + tok_off);
                uint2 v4 = *reinterpret_cast<const uint2*>(v16 + tok_off);
                dot = fmaf(qv[0], bf16_bits_to_f32((uint16_t)(k4.x & 0xFFFFu)), dot);
                dot = fmaf(qv[1], bf16_bits_to_f32((uint16_t)(k4.x >> 16)), dot);
                dot = fmaf(qv[2], bf16_bits_to_f32((uint16_t)(k4.y & 0xFFFFu)), dot);
                dot = fmaf(qv[3], bf16_bits_to_f32((uint16_t)(k4.y >> 16)), dot);
                vv[0] = bf16_bits_to_f32((uint16_t)(v4.x & 0xFFFFu));
                vv[1] = bf16_bits_to_f32((uint16_t)(v4.x >> 16));
                vv[2] = bf16_bits_to_f32((uint16_t)(v4.y & 0xFFFFu));
                vv[3] = bf16_bits_to_f32((uint16_t)(v4.y >> 16));
            }
        } else {
            if (kv_mode == 2) {
                for (int e = 0; e < elems_per_lane; ++e) {
                    dot = fmaf(qv[e], (float)k8[tok_off + e], dot);
                    vv[e] = (float)v8[tok_off + e];
                }
            } else if (kv_mode == 1) {
                for (int e = 0; e < elems_per_lane; ++e) {
                    dot = fmaf(qv[e], fp8_e4m3_to_f32(k_cache_layer[tok_off + e]), dot);
                    vv[e] = fp8_e4m3_to_f32(v_cache_layer[tok_off + e]);
                }
            } else {
                for (int e = 0; e < elems_per_lane; ++e) {
                    dot = fmaf(qv[e], bf16_bits_to_f32(k16[tok_off + e]), dot);
                    vv[e] = bf16_bits_to_f32(v16[tok_off + e]);
                }
            }
        }
        for (int off = 16; off > 0; off >>= 1) dot += HPKIA_SHFL_XOR(0xffffffffu, dot, off);
        const float s = dot * (sm_scale * k_sc);
        const float m_new = (s > m_i) ? s : m_i;
        const float alpha = expf(m_i - m_new);
        const float p = expf(s - m_new);
        l_i = l_i * alpha + p;
        const float pv = p * v_sc;
        for (int e = 0; e < elems_per_lane; ++e) {
            acc[e] = acc[e] * alpha + pv * vv[e];
        }
        m_i = m_new;
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][128];

    if (lane == 0) {
        s_m[wid] = m_i;
        s_l[wid] = l_i;
    }
    for (int e = 0; e < elems_per_lane; ++e) {
        s_acc[wid][d0 + e] = acc[e];
    }
    __syncthreads();

    if (tid < head_dim) {
        float m_global = -1e30f;
        for (int w = 0; w < nwarps; ++w) {
            if (s_l[w] > 0.0f && s_m[w] > m_global) m_global = s_m[w];
        }
        float l_tot = 0.0f;
        float val_tot = 0.0f;
        for (int w = 0; w < nwarps; ++w) {
            if (s_l[w] > 0.0f) {
                float sc = expf(s_m[w] - m_global);
                l_tot += s_l[w] * sc;
                val_tot += s_acc[w][tid] * sc;
            }
        }
        float out_v = (l_tot > 0.0f) ? (val_tot / l_tot) : 0.0f;
        out_bf16[q_base + (size_t)tid] = f32_to_bf16_bits(out_v);
    }
}
