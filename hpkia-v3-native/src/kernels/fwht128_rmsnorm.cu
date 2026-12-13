// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

// Fused RMSNorm + Warp-Butterfly FWHT128 (zero shared-memory bank conflicts).
// Compiles cleanly under NVRTC 12.x, nvcc, and AMD hipcc.

#include "hpkia/compat_gpu.cuh"

// Launches 1 block of up to 1024 threads (multiple of 32).
// Each warp (32 lanes) processes one or more 128-element FWHT blocks (4 elements/lane).
// dim must be a multiple of 128 (e.g., 896, 2048, 3584, 5120).
extern "C" __global__ void hpkia_v3_fused_rmsnorm_fwht128(
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ w_f32,
    uint16_t* __restrict__ xr_out_bf16,
    int dim,
    float eps
) {
    __shared__ float warp_sq[32];
    __shared__ float inv_rms_shared;

    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = nthreads >> 5;

    // 1. Parallel sum of squares across dim
    float local_sq = 0.0f;
    for (int i = tid; i < dim; i += nthreads) {
        float v = bf16_bits_to_f32(x_bf16[i]);
        local_sq += v * v;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sq += HPKIA_SHFL_XOR(0xffffffffu, local_sq, offset);
    }
    if (lane == 0) {
        warp_sq[warp_id] = local_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        float total = (lane < num_warps) ? warp_sq[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += HPKIA_SHFL_XOR(0xffffffffu, total, offset);
        }
        if (lane == 0) {
            inv_rms_shared = rsqrtf(total / (float)dim + eps);
        }
    }
    __syncthreads();

    const float inv_rms = inv_rms_shared;
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)
    const int num_blocks_128 = dim >> 7;

    // 2. Warp-Butterfly FWHT128 directly in registers (zero smem traffic!)
    for (int b = warp_id; b < num_blocks_128; b += num_warps) {
        const int base = (b << 7) + (lane << 2);
        float v0 = bf16_bits_to_f32(x_bf16[base + 0]) * inv_rms * w_f32[base + 0];
        float v1 = bf16_bits_to_f32(x_bf16[base + 1]) * inv_rms * w_f32[base + 1];
        float v2 = bf16_bits_to_f32(x_bf16[base + 2]) * inv_rms * w_f32[base + 2];
        float v3 = bf16_bits_to_f32(x_bf16[base + 3]) * inv_rms * w_f32[base + 3];

        // Stage stride=1 (bit 0) in registers
        {
            float a0 = v0 + v1, b0 = v0 - v1;
            float a1 = v2 + v3, b1 = v2 - v3;
            v0 = a0; v1 = b0; v2 = a1; v3 = b1;
        }
        // Stage stride=2 (bit 1) in registers
        {
            float a0 = v0 + v2, b0 = v0 - v2;
            float a1 = v1 + v3, b1 = v1 - v3;
            v0 = a0; v2 = b0; v1 = a1; v3 = b1;
        }

        // Stages stride=4, 8, 16, 32, 64 via warp-shuffle butterfly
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

        xr_out_bf16[base + 0] = f32_to_bf16_bits(v0 * scale);
        xr_out_bf16[base + 1] = f32_to_bf16_bits(v1 * scale);
        xr_out_bf16[base + 2] = f32_to_bf16_bits(v2 * scale);
        xr_out_bf16[base + 3] = f32_to_bf16_bits(v3 * scale);
    }
}

// Fused AddResidual (in-place x_bf16 += bf16(delta_f32)) + RMSNorm + Warp-Butterfly FWHT128.
// Eliminates separate AddRes launch + extra VRAM round-trip on every layer!
extern "C" __global__ void hpkia_v3_fused_add_rmsnorm_fwht128(
    uint16_t* __restrict__ x_bf16,
    const float* __restrict__ delta_f32,
    const float* __restrict__ w_f32,
    uint16_t* __restrict__ xr_out_bf16,
    int dim,
    float eps
) {
    __shared__ float warp_sq[32];
    __shared__ float inv_rms_shared;

    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = nthreads >> 5;

    float local_sq = 0.0f;
    for (int i = tid; i < dim; i += nthreads) {
        float v = bf16_bits_to_f32(x_bf16[i]) + bf16_bits_to_f32(f32_to_bf16_bits(delta_f32[i]));
        uint16_t b = f32_to_bf16_bits(v);
        x_bf16[i] = b;
        float vr = bf16_bits_to_f32(b);
        local_sq += vr * vr;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sq += HPKIA_SHFL_XOR(0xffffffffu, local_sq, offset);
    }
    if (lane == 0) warp_sq[warp_id] = local_sq;
    __syncthreads();

    if (warp_id == 0) {
        float total = (lane < num_warps) ? warp_sq[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += HPKIA_SHFL_XOR(0xffffffffu, total, offset);
        }
        if (lane == 0) inv_rms_shared = rsqrtf(total / (float)dim + eps);
    }
    __syncthreads();

    const float inv_rms = inv_rms_shared;
    const float scale = 0.08838834764831845f;
    const int num_blocks_128 = dim >> 7;

    for (int b = warp_id; b < num_blocks_128; b += num_warps) {
        const int base = (b << 7) + (lane << 2);
        float v0 = bf16_bits_to_f32(x_bf16[base + 0]) * inv_rms * w_f32[base + 0];
        float v1 = bf16_bits_to_f32(x_bf16[base + 1]) * inv_rms * w_f32[base + 1];
        float v2 = bf16_bits_to_f32(x_bf16[base + 2]) * inv_rms * w_f32[base + 2];
        float v3 = bf16_bits_to_f32(x_bf16[base + 3]) * inv_rms * w_f32[base + 3];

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

        xr_out_bf16[base + 0] = f32_to_bf16_bits(v0 * scale);
        xr_out_bf16[base + 1] = f32_to_bf16_bits(v1 * scale);
        xr_out_bf16[base + 2] = f32_to_bf16_bits(v2 * scale);
        xr_out_bf16[base + 3] = f32_to_bf16_bits(v3 * scale);
    }
}

// Fused AddResidual (in-place x_bf16 += bf16(delta_f32)) + RMSNorm (for FP8 attn / lm_head).
extern "C" __global__ void hpkia_v3_fused_add_rmsnorm(
    uint16_t* __restrict__ x_bf16,
    const float* __restrict__ delta_f32,
    const float* __restrict__ w_f32,
    uint16_t* __restrict__ out_bf16,
    int dim,
    float eps
) {
    __shared__ float warp_sq[32];
    __shared__ float inv_rms_s;

    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = nthreads >> 5;

    float sq = 0.0f;
    for (int i = tid; i < dim; i += nthreads) {
        float v = bf16_bits_to_f32(x_bf16[i]) + bf16_bits_to_f32(f32_to_bf16_bits(delta_f32[i]));
        uint16_t b = f32_to_bf16_bits(v);
        x_bf16[i] = b;
        float vr = bf16_bits_to_f32(b);
        sq += vr * vr;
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
        out_bf16[i] = f32_to_bf16_bits(bf16_bits_to_f32(x_bf16[i]) * inv_rms * w_f32[i]);
    }
}

// Fused SiLU(gate) * up -> Warp-Butterfly FWHT128 -> BF16 (works for M=1 AND batched S*ffn_dim!).
// Eliminates intermediate dFFNMid write + read on every transformer layer.
// Launch: gridDim.x = ceil((n/128) / 8), blockDim.x = 256 (8 warps).
extern "C" __global__ void hpkia_v3_fused_silu_mul_fwht128(
    const float* __restrict__ gate_f32,
    const float* __restrict__ up_f32,
    uint16_t* __restrict__ xr_out_bf16,
    int n
) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int b = blockIdx.x * warps_per_blk + wid;
    const int num_blocks = n >> 7;
    if (b >= num_blocks) return;

    const int base = (b << 7) + (lane << 2);
    const float4 gv = *reinterpret_cast<const float4*>(gate_f32 + base);
    const float4 uv = *reinterpret_cast<const float4*>(up_f32 + base);

    // Match BF16 rounding between SiLU*up and FWHT128 for bit-level parity
    float v0 = bf16_bits_to_f32(f32_to_bf16_bits((gv.x / (1.0f + expf(-gv.x))) * uv.x));
    float v1 = bf16_bits_to_f32(f32_to_bf16_bits((gv.y / (1.0f + expf(-gv.y))) * uv.y));
    float v2 = bf16_bits_to_f32(f32_to_bf16_bits((gv.z / (1.0f + expf(-gv.z))) * uv.z));
    float v3 = bf16_bits_to_f32(f32_to_bf16_bits((gv.w / (1.0f + expf(-gv.w))) * uv.w));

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

    const float scale = 0.08838834764831845f;
    uint2 out_p;
    out_p.x = (uint32_t)f32_to_bf16_bits(v0 * scale) | ((uint32_t)f32_to_bf16_bits(v1 * scale) << 16);
    out_p.y = (uint32_t)f32_to_bf16_bits(v2 * scale) | ((uint32_t)f32_to_bf16_bits(v3 * scale) << 16);
    *reinterpret_cast<uint2*>(xr_out_bf16 + base) = out_p;
}
