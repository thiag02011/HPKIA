// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

// High-MLP Multi-Row Additional GEMV kernels (all 4 rows/warp = 16 rows/block, ZERO __syncthreads):
// - FP8 E4M3FN MatVec: 4 rows/warp + 128-bit uint4 loads + hardware PTX cvt.rn.f16x2.e4m3x2!
// - RVQ G=4 L=2/L=3 GEMV (0.5B/3B/7B p2): 4 rows/warp + parallel uint32 __ldcs + register xr*sk reuse!
// - RVQ G=8 L=4 GEMV (p3c): 4 rows/warp + parallel uint32 __ldcs + register xr*sk reuse!

#include "hpkia/compat_gpu.cuh"

HPKIA_DEVICE uint64_t ldg_u64_ex(const uint64_t* ptr) {
#if defined(__CUDA_ARCH__)
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

HPKIA_DEVICE uint4 ldcs_u4_ex(const uint4* ptr) {
#if defined(__CUDA_ARCH__)
    return __ldcs(ptr);
#else
    return *ptr;
#endif
}

HPKIA_DEVICE uint32_t ldcs_u32_ex(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__)
    return __ldcs(ptr);
#else
    return *ptr;
#endif
}

HPKIA_DEVICE float dot4_fp8_u32(uint32_t w4, float x0, float x1, float x2, float x3) {
    float f0, f1, f2, f3;
    fp8x2_e4m3_to_f32x2((uint16_t)(w4 & 0xFFFFu), f0, f1);
    fp8x2_e4m3_to_f32x2((uint16_t)(w4 >> 16),     f2, f3);
    float s = f0 * x0;
    s = fmaf(f1, x1, s);
    s = fmaf(f2, x2, s);
    s = fmaf(f3, x3, s);
    return s;
}

// 1. High-MLP Multi-Row FP8 (E4M3FN) MatVec: 4 rows/warp, 16 rows/block (blockDim.x=128).
// Issues 4 x 128-bit uint4 loads in parallel (64 bytes/lane) + hardware PTX FP8x2 decode!
extern "C" __global__ __launch_bounds__(128, 8) void hpkia_v3_fp8_gemv(
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ s_ptr,
    const uint16_t* __restrict__ x_bf16,
    float* __restrict__ out_f32,
    int N,
    int K,
    int row_scale_is_scalar
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int row0 = (blockIdx.x * 4 + warp_id) * 4;
    if (row0 >= N) return;

    const int r1 = (row0 + 1 < N) ? (row0 + 1) : row0;
    const int r2 = (row0 + 2 < N) ? (row0 + 2) : row0;
    const int r3 = (row0 + 3 < N) ? (row0 + 3) : row0;

    const int K16 = K >> 4; // 16 FP8 weights per uint4 load
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_fp8);
    const uint2* x_u2 = reinterpret_cast<const uint2*>(x_bf16);

    const size_t off0 = (size_t)row0 * (size_t)K16;
    const size_t off1 = (size_t)r1   * (size_t)K16;
    const size_t off2 = (size_t)r2   * (size_t)K16;
    const size_t off3 = (size_t)r3   * (size_t)K16;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int k16 = lane; k16 < K16; k16 += 32) {
        // Issue 4 x 128-bit weight loads upfront -> max VRAM MLP!
        uint4 w0 = ldcs_u4_ex(&w_u4[off0 + k16]);
        uint4 w1 = ldcs_u4_ex(&w_u4[off1 + k16]);
        uint4 w2 = ldcs_u4_ex(&w_u4[off2 + k16]);
        uint4 w3 = ldcs_u4_ex(&w_u4[off3 + k16]);

        const int xbase = k16 << 2; // 4 x uint2 = 16 BF16s
        {
            uint2 xp = x_u2[xbase + 0];
            float x0 = bf16_bits_to_f32((uint16_t)(xp.x & 0xFFFFu));
            float x1 = bf16_bits_to_f32((uint16_t)(xp.x >> 16));
            float x2 = bf16_bits_to_f32((uint16_t)(xp.y & 0xFFFFu));
            float x3 = bf16_bits_to_f32((uint16_t)(xp.y >> 16));
            acc0 += dot4_fp8_u32(w0.x, x0, x1, x2, x3);
            acc1 += dot4_fp8_u32(w1.x, x0, x1, x2, x3);
            acc2 += dot4_fp8_u32(w2.x, x0, x1, x2, x3);
            acc3 += dot4_fp8_u32(w3.x, x0, x1, x2, x3);
        }
        {
            uint2 xp = x_u2[xbase + 1];
            float x0 = bf16_bits_to_f32((uint16_t)(xp.x & 0xFFFFu));
            float x1 = bf16_bits_to_f32((uint16_t)(xp.x >> 16));
            float x2 = bf16_bits_to_f32((uint16_t)(xp.y & 0xFFFFu));
            float x3 = bf16_bits_to_f32((uint16_t)(xp.y >> 16));
            acc0 += dot4_fp8_u32(w0.y, x0, x1, x2, x3);
            acc1 += dot4_fp8_u32(w1.y, x0, x1, x2, x3);
            acc2 += dot4_fp8_u32(w2.y, x0, x1, x2, x3);
            acc3 += dot4_fp8_u32(w3.y, x0, x1, x2, x3);
        }
        {
            uint2 xp = x_u2[xbase + 2];
            float x0 = bf16_bits_to_f32((uint16_t)(xp.x & 0xFFFFu));
            float x1 = bf16_bits_to_f32((uint16_t)(xp.x >> 16));
            float x2 = bf16_bits_to_f32((uint16_t)(xp.y & 0xFFFFu));
            float x3 = bf16_bits_to_f32((uint16_t)(xp.y >> 16));
            acc0 += dot4_fp8_u32(w0.z, x0, x1, x2, x3);
            acc1 += dot4_fp8_u32(w1.z, x0, x1, x2, x3);
            acc2 += dot4_fp8_u32(w2.z, x0, x1, x2, x3);
            acc3 += dot4_fp8_u32(w3.z, x0, x1, x2, x3);
        }
        {
            uint2 xp = x_u2[xbase + 3];
            float x0 = bf16_bits_to_f32((uint16_t)(xp.x & 0xFFFFu));
            float x1 = bf16_bits_to_f32((uint16_t)(xp.x >> 16));
            float x2 = bf16_bits_to_f32((uint16_t)(xp.y & 0xFFFFu));
            float x3 = bf16_bits_to_f32((uint16_t)(xp.y >> 16));
            acc0 += dot4_fp8_u32(w0.w, x0, x1, x2, x3);
            acc1 += dot4_fp8_u32(w1.w, x0, x1, x2, x3);
            acc2 += dot4_fp8_u32(w2.w, x0, x1, x2, x3);
            acc3 += dot4_fp8_u32(w3.w, x0, x1, x2, x3);
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        acc0 += HPKIA_SHFL_XOR(0xffffffffu, acc0, offset);
        acc1 += HPKIA_SHFL_XOR(0xffffffffu, acc1, offset);
        acc2 += HPKIA_SHFL_XOR(0xffffffffu, acc2, offset);
        acc3 += HPKIA_SHFL_XOR(0xffffffffu, acc3, offset);
    }
    if (lane == 0) {
        if (row_scale_is_scalar) {
            float sc = s_ptr[0];
            out_f32[row0] = acc0 * sc;
            if (row0 + 1 < N) out_f32[row0 + 1] = acc1 * sc;
            if (row0 + 2 < N) out_f32[row0 + 2] = acc2 * sc;
            if (row0 + 3 < N) out_f32[row0 + 3] = acc3 * sc;
        } else {
            out_f32[row0] = acc0 * s_ptr[row0];
            if (row0 + 1 < N) out_f32[row0 + 1] = acc1 * s_ptr[r1];
            if (row0 + 2 < N) out_f32[row0 + 2] = acc2 * s_ptr[r2];
            if (row0 + 3 < N) out_f32[row0 + 3] = acc3 * s_ptr[r3];
        }
    }
}

HPKIA_DEVICE float dot4_reg_ex(uint64_t p, float x0, float x1, float x2, float x3) {
    float s = bf16_bits_to_f32((uint16_t)(p & 0xFFFFu)) * x0;
    s = fmaf(bf16_bits_to_f32((uint16_t)((p >> 16) & 0xFFFFu)), x1, s);
    s = fmaf(bf16_bits_to_f32((uint16_t)((p >> 32) & 0xFFFFu)), x2, s);
    s = fmaf(bf16_bits_to_f32((uint16_t)((p >> 48) & 0xFFFFu)), x3, s);
    return s;
}

// 2. High-MLP Multi-Row RVQ G=4 L=2/L=3 GEMV (0.5B/3B/7B p1/p2): 4 rows/warp, 16 rows/block, 0 spill!
// Loads 4 rows x uint32 (16 weights/row) in parallel via __ldcs, reuses xr*sk in registers!
extern "C" __global__ __launch_bounds__(128, 6) void hpkia_v3_rvq_g4_gemv(
    const uint8_t* __restrict__ i0_ptr,
    const uint8_t* __restrict__ i1_ptr,
    const uint8_t* __restrict__ i2_ptr,
    const uint64_t* __restrict__ t0_ptr,
    const uint64_t* __restrict__ t1_ptr,
    const uint64_t* __restrict__ t2_ptr,
    const uint16_t* __restrict__ rblk_ptr,
    const uint16_t* __restrict__ xr_ptr,
    const uint16_t* __restrict__ sk_ptr,
    float* __restrict__ out_ptr,
    int N,
    int K,
    int stages
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int row0 = (blockIdx.x * 4 + warp_id) * 4;
    if (row0 >= N) return;

    const int r1 = (row0 + 1 < N) ? (row0 + 1) : row0;
    const int r2 = (row0 + 2 < N) ? (row0 + 2) : row0;
    const int r3 = (row0 + 3 < N) ? (row0 + 3) : row0;

    const int num_v16 = K >> 4; // 1 uint32 = 4 bytes = 4 v4-groups = 16 weights
    const int num_rblk = K >> 7;
    const uint32_t* i0_u32 = reinterpret_cast<const uint32_t*>(i0_ptr);
    const uint32_t* i1_u32 = reinterpret_cast<const uint32_t*>(i1_ptr);
    const uint32_t* i2_u32 = reinterpret_cast<const uint32_t*>(i2_ptr);
    const uint2* xr_u2 = reinterpret_cast<const uint2*>(xr_ptr);
    const uint2* sk_u2 = reinterpret_cast<const uint2*>(sk_ptr);

    const size_t off0 = (size_t)row0 * (size_t)num_v16;
    const size_t off1 = (size_t)r1   * (size_t)num_v16;
    const size_t off2 = (size_t)r2   * (size_t)num_v16;
    const size_t off3 = (size_t)r3   * (size_t)num_v16;

    const uint16_t* rb_ptr0 = rblk_ptr + (size_t)row0 * (size_t)num_rblk;
    const uint16_t* rb_ptr1 = rblk_ptr + (size_t)r1   * (size_t)num_rblk;
    const uint16_t* rb_ptr2 = rblk_ptr + (size_t)r2   * (size_t)num_rblk;
    const uint16_t* rb_ptr3 = rblk_ptr + (size_t)r3   * (size_t)num_rblk;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int v16 = lane; v16 < num_v16; v16 += 32) {
        const int v4_base = v16 << 2;
        const int rb_idx = v16 >> 3; // 8 * 16 = 128

        uint32_t p0_r0 = ldcs_u32_ex(&i0_u32[off0 + v16]), p1_r0 = ldcs_u32_ex(&i1_u32[off0 + v16]);
        uint32_t p0_r1 = ldcs_u32_ex(&i0_u32[off1 + v16]), p1_r1 = ldcs_u32_ex(&i1_u32[off1 + v16]);
        uint32_t p0_r2 = ldcs_u32_ex(&i0_u32[off2 + v16]), p1_r2 = ldcs_u32_ex(&i1_u32[off2 + v16]);
        uint32_t p0_r3 = ldcs_u32_ex(&i0_u32[off3 + v16]), p1_r3 = ldcs_u32_ex(&i1_u32[off3 + v16]);

        uint32_t p2_r0 = 0, p2_r1 = 0, p2_r2 = 0, p2_r3 = 0;
        if (stages >= 3) {
            p2_r0 = ldcs_u32_ex(&i2_u32[off0 + v16]);
            p2_r1 = ldcs_u32_ex(&i2_u32[off1 + v16]);
            p2_r2 = ldcs_u32_ex(&i2_u32[off2 + v16]);
            p2_r3 = ldcs_u32_ex(&i2_u32[off3 + v16]);
        }

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t sh = g << 3;
            uint2 xv = xr_u2[v4_base + g];
            uint2 sv = sk_u2[v4_base + g];
            float x0 = bf16_bits_to_f32((uint16_t)(xv.x & 0xFFFFu)) * bf16_bits_to_f32((uint16_t)(sv.x & 0xFFFFu));
            float x1 = bf16_bits_to_f32((uint16_t)(xv.x >> 16))     * bf16_bits_to_f32((uint16_t)(sv.x >> 16));
            float x2 = bf16_bits_to_f32((uint16_t)(xv.y & 0xFFFFu)) * bf16_bits_to_f32((uint16_t)(sv.y & 0xFFFFu));
            float x3 = bf16_bits_to_f32((uint16_t)(xv.y >> 16))     * bf16_bits_to_f32((uint16_t)(sv.y >> 16));

            s0 += dot4_reg_ex(ldg_u64_ex(t0_ptr + ((p0_r0 >> sh) & 0xFFu)), x0, x1, x2, x3)
                + dot4_reg_ex(ldg_u64_ex(t1_ptr + ((p1_r0 >> sh) & 0xFFu)), x0, x1, x2, x3);
            s1 += dot4_reg_ex(ldg_u64_ex(t0_ptr + ((p0_r1 >> sh) & 0xFFu)), x0, x1, x2, x3)
                + dot4_reg_ex(ldg_u64_ex(t1_ptr + ((p1_r1 >> sh) & 0xFFu)), x0, x1, x2, x3);
            s2 += dot4_reg_ex(ldg_u64_ex(t0_ptr + ((p0_r2 >> sh) & 0xFFu)), x0, x1, x2, x3)
                + dot4_reg_ex(ldg_u64_ex(t1_ptr + ((p1_r2 >> sh) & 0xFFu)), x0, x1, x2, x3);
            s3 += dot4_reg_ex(ldg_u64_ex(t0_ptr + ((p0_r3 >> sh) & 0xFFu)), x0, x1, x2, x3)
                + dot4_reg_ex(ldg_u64_ex(t1_ptr + ((p1_r3 >> sh) & 0xFFu)), x0, x1, x2, x3);

            if (stages >= 3) {
                s0 += dot4_reg_ex(ldg_u64_ex(t2_ptr + ((p2_r0 >> sh) & 0xFFu)), x0, x1, x2, x3);
                s1 += dot4_reg_ex(ldg_u64_ex(t2_ptr + ((p2_r1 >> sh) & 0xFFu)), x0, x1, x2, x3);
                s2 += dot4_reg_ex(ldg_u64_ex(t2_ptr + ((p2_r2 >> sh) & 0xFFu)), x0, x1, x2, x3);
                s3 += dot4_reg_ex(ldg_u64_ex(t2_ptr + ((p2_r3 >> sh) & 0xFFu)), x0, x1, x2, x3);
            }
        }

        acc0 = fmaf(s0, bf16_bits_to_f32(rb_ptr0[rb_idx]), acc0);
        acc1 = fmaf(s1, bf16_bits_to_f32(rb_ptr1[rb_idx]), acc1);
        acc2 = fmaf(s2, bf16_bits_to_f32(rb_ptr2[rb_idx]), acc2);
        acc3 = fmaf(s3, bf16_bits_to_f32(rb_ptr3[rb_idx]), acc3);
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        acc0 += HPKIA_SHFL_XOR(0xffffffffu, acc0, offset);
        acc1 += HPKIA_SHFL_XOR(0xffffffffu, acc1, offset);
        acc2 += HPKIA_SHFL_XOR(0xffffffffu, acc2, offset);
        acc3 += HPKIA_SHFL_XOR(0xffffffffu, acc3, offset);
    }
    if (lane == 0) {
        out_ptr[row0] = acc0;
        if (row0 + 1 < N) out_ptr[row0 + 1] = acc1;
        if (row0 + 2 < N) out_ptr[row0 + 2] = acc2;
        if (row0 + 3 < N) out_ptr[row0 + 3] = acc3;
    }
}

HPKIA_DEVICE float dot8_reg_ex(
    uint64_t wl, uint64_t wh,
    float x0, float x1, float x2, float x3,
    float x4, float x5, float x6, float x7
) {
    float s = bf16_bits_to_f32((uint16_t)(wl & 0xFFFFu)) * x0;
    s = fmaf(bf16_bits_to_f32((uint16_t)((wl >> 16) & 0xFFFFu)), x1, s);
    s = fmaf(bf16_bits_to_f32((uint16_t)((wl >> 32) & 0xFFFFu)), x2, s);
    s = fmaf(bf16_bits_to_f32((uint16_t)((wl >> 48) & 0xFFFFu)), x3, s);
    s = fmaf(bf16_bits_to_f32((uint16_t)(wh & 0xFFFFu)),         x4, s);
    s = fmaf(bf16_bits_to_f32((uint16_t)((wh >> 16) & 0xFFFFu)), x5, s);
    s = fmaf(bf16_bits_to_f32((uint16_t)((wh >> 32) & 0xFFFFu)), x6, s);
    s = fmaf(bf16_bits_to_f32((uint16_t)((wh >> 48) & 0xFFFFu)), x7, s);
    return s;
}

// 3. High-MLP Multi-Row RVQ G=8 L=4 GEMV (p3c): 4 rows/warp, 16 rows/block (ZERO __syncthreads, 0 spill).
extern "C" __global__ void hpkia_v3_rvq_g8_l4_gemv(
    const uint8_t* __restrict__ i0_ptr,
    const uint8_t* __restrict__ i1_ptr,
    const uint8_t* __restrict__ i2_ptr,
    const uint8_t* __restrict__ i3_ptr,
    const uint64_t* __restrict__ tl0_ptr, const uint64_t* __restrict__ th0_ptr,
    const uint64_t* __restrict__ tl1_ptr, const uint64_t* __restrict__ th1_ptr,
    const uint64_t* __restrict__ tl2_ptr, const uint64_t* __restrict__ th2_ptr,
    const uint64_t* __restrict__ tl3_ptr, const uint64_t* __restrict__ th3_ptr,
    const uint16_t* __restrict__ rblk_ptr,
    const uint16_t* __restrict__ xr_ptr,
    const uint16_t* __restrict__ sk_ptr,
    float* __restrict__ out_ptr,
    int N,
    int K
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int row0 = (blockIdx.x * 4 + warp_id) * 4;
    if (row0 >= N) return;

    const int r1 = (row0 + 1 < N) ? (row0 + 1) : row0;
    const int r2 = (row0 + 2 < N) ? (row0 + 2) : row0;
    const int r3 = (row0 + 3 < N) ? (row0 + 3) : row0;

    const int num_v32 = K >> 5;
    const int num_rblk = K >> 7;
    const uint32_t* i0_u32 = reinterpret_cast<const uint32_t*>(i0_ptr);
    const uint32_t* i1_u32 = reinterpret_cast<const uint32_t*>(i1_ptr);
    const uint32_t* i2_u32 = reinterpret_cast<const uint32_t*>(i2_ptr);
    const uint32_t* i3_u32 = reinterpret_cast<const uint32_t*>(i3_ptr);
    const uint4* xr_u4 = reinterpret_cast<const uint4*>(xr_ptr);
    const uint4* sk_u4 = reinterpret_cast<const uint4*>(sk_ptr);

    const size_t off0 = (size_t)row0 * (size_t)num_v32;
    const size_t off1 = (size_t)r1   * (size_t)num_v32;
    const size_t off2 = (size_t)r2   * (size_t)num_v32;
    const size_t off3 = (size_t)r3   * (size_t)num_v32;

    const uint16_t* rb_ptr0 = rblk_ptr + (size_t)row0 * (size_t)num_rblk;
    const uint16_t* rb_ptr1 = rblk_ptr + (size_t)r1   * (size_t)num_rblk;
    const uint16_t* rb_ptr2 = rblk_ptr + (size_t)r2   * (size_t)num_rblk;
    const uint16_t* rb_ptr3 = rblk_ptr + (size_t)r3   * (size_t)num_rblk;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int v4 = lane; v4 < num_v32; v4 += 32) {
        const int vo_base = v4 << 2;
        const int rb_idx = vo_base >> 4;

        uint32_t p0_r0 = ldcs_u32_ex(&i0_u32[off0 + v4]), p1_r0 = ldcs_u32_ex(&i1_u32[off0 + v4]), p2_r0 = ldcs_u32_ex(&i2_u32[off0 + v4]), p3_r0 = ldcs_u32_ex(&i3_u32[off0 + v4]);
        uint32_t p0_r1 = ldcs_u32_ex(&i0_u32[off1 + v4]), p1_r1 = ldcs_u32_ex(&i1_u32[off1 + v4]), p2_r1 = ldcs_u32_ex(&i2_u32[off1 + v4]), p3_r1 = ldcs_u32_ex(&i3_u32[off1 + v4]);
        uint32_t p0_r2 = ldcs_u32_ex(&i0_u32[off2 + v4]), p1_r2 = ldcs_u32_ex(&i1_u32[off2 + v4]), p2_r2 = ldcs_u32_ex(&i2_u32[off2 + v4]), p3_r2 = ldcs_u32_ex(&i3_u32[off2 + v4]);
        uint32_t p0_r3 = ldcs_u32_ex(&i0_u32[off3 + v4]), p1_r3 = ldcs_u32_ex(&i1_u32[off3 + v4]), p2_r3 = ldcs_u32_ex(&i2_u32[off3 + v4]), p3_r3 = ldcs_u32_ex(&i3_u32[off3 + v4]);

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t sh = g << 3;
            uint4 xv = xr_u4[vo_base + g];
            uint4 sv = sk_u4[vo_base + g];
            float x0 = bf16_bits_to_f32((uint16_t)(xv.x & 0xFFFFu)) * bf16_bits_to_f32((uint16_t)(sv.x & 0xFFFFu));
            float x1 = bf16_bits_to_f32((uint16_t)(xv.x >> 16))     * bf16_bits_to_f32((uint16_t)(sv.x >> 16));
            float x2 = bf16_bits_to_f32((uint16_t)(xv.y & 0xFFFFu)) * bf16_bits_to_f32((uint16_t)(sv.y & 0xFFFFu));
            float x3 = bf16_bits_to_f32((uint16_t)(xv.y >> 16))     * bf16_bits_to_f32((uint16_t)(sv.y >> 16));
            float x4 = bf16_bits_to_f32((uint16_t)(xv.z & 0xFFFFu)) * bf16_bits_to_f32((uint16_t)(sv.z & 0xFFFFu));
            float x5 = bf16_bits_to_f32((uint16_t)(xv.z >> 16))     * bf16_bits_to_f32((uint16_t)(sv.z >> 16));
            float x6 = bf16_bits_to_f32((uint16_t)(xv.w & 0xFFFFu)) * bf16_bits_to_f32((uint16_t)(sv.w & 0xFFFFu));
            float x7 = bf16_bits_to_f32((uint16_t)(xv.w >> 16))     * bf16_bits_to_f32((uint16_t)(sv.w >> 16));

            {
                uint32_t a = (p0_r0 >> sh) & 0xFFu, b = (p1_r0 >> sh) & 0xFFu, c = (p2_r0 >> sh) & 0xFFu, d = (p3_r0 >> sh) & 0xFFu;
                s0 += dot8_reg_ex(ldg_u64_ex(tl0_ptr + a), ldg_u64_ex(th0_ptr + a), x0, x1, x2, x3, x4, x5, x6, x7)
                    + dot8_reg_ex(ldg_u64_ex(tl1_ptr + b), ldg_u64_ex(th1_ptr + b), x0, x1, x2, x3, x4, x5, x6, x7)
                    + dot8_reg_ex(ldg_u64_ex(tl2_ptr + c), ldg_u64_ex(th2_ptr + c), x0, x1, x2, x3, x4, x5, x6, x7)
                    + dot8_reg_ex(ldg_u64_ex(tl3_ptr + d), ldg_u64_ex(th3_ptr + d), x0, x1, x2, x3, x4, x5, x6, x7);
            }
            {
                uint32_t a = (p0_r1 >> sh) & 0xFFu, b = (p1_r1 >> sh) & 0xFFu, c = (p2_r1 >> sh) & 0xFFu, d = (p3_r1 >> sh) & 0xFFu;
                s1 += dot8_reg_ex(ldg_u64_ex(tl0_ptr + a), ldg_u64_ex(th0_ptr + a), x0, x1, x2, x3, x4, x5, x6, x7)
                    + dot8_reg_ex(ldg_u64_ex(tl1_ptr + b), ldg_u64_ex(th1_ptr + b), x0, x1, x2, x3, x4, x5, x6, x7)
                    + dot8_reg_ex(ldg_u64_ex(tl2_ptr + c), ldg_u64_ex(th2_ptr + c), x0, x1, x2, x3, x4, x5, x6, x7)
                    + dot8_reg_ex(ldg_u64_ex(tl3_ptr + d), ldg_u64_ex(th3_ptr + d), x0, x1, x2, x3, x4, x5, x6, x7);
            }
            {
                uint32_t a = (p0_r2 >> sh) & 0xFFu, b = (p1_r2 >> sh) & 0xFFu, c = (p2_r2 >> sh) & 0xFFu, d = (p3_r2 >> sh) & 0xFFu;
                s2 += dot8_reg_ex(ldg_u64_ex(tl0_ptr + a), ldg_u64_ex(th0_ptr + a), x0, x1, x2, x3, x4, x5, x6, x7)
                    + dot8_reg_ex(ldg_u64_ex(tl1_ptr + b), ldg_u64_ex(th1_ptr + b), x0, x1, x2, x3, x4, x5, x6, x7)
                    + dot8_reg_ex(ldg_u64_ex(tl2_ptr + c), ldg_u64_ex(th2_ptr + c), x0, x1, x2, x3, x4, x5, x6, x7)
                    + dot8_reg_ex(ldg_u64_ex(tl3_ptr + d), ldg_u64_ex(th3_ptr + d), x0, x1, x2, x3, x4, x5, x6, x7);
            }
            {
                uint32_t a = (p0_r3 >> sh) & 0xFFu, b = (p1_r3 >> sh) & 0xFFu, c = (p2_r3 >> sh) & 0xFFu, d = (p3_r3 >> sh) & 0xFFu;
                s3 += dot8_reg_ex(ldg_u64_ex(tl0_ptr + a), ldg_u64_ex(th0_ptr + a), x0, x1, x2, x3, x4, x5, x6, x7)
                    + dot8_reg_ex(ldg_u64_ex(tl1_ptr + b), ldg_u64_ex(th1_ptr + b), x0, x1, x2, x3, x4, x5, x6, x7)
                    + dot8_reg_ex(ldg_u64_ex(tl2_ptr + c), ldg_u64_ex(th2_ptr + c), x0, x1, x2, x3, x4, x5, x6, x7)
                    + dot8_reg_ex(ldg_u64_ex(tl3_ptr + d), ldg_u64_ex(th3_ptr + d), x0, x1, x2, x3, x4, x5, x6, x7);
            }
        }

        acc0 = fmaf(s0, bf16_bits_to_f32(rb_ptr0[rb_idx]), acc0);
        acc1 = fmaf(s1, bf16_bits_to_f32(rb_ptr1[rb_idx]), acc1);
        acc2 = fmaf(s2, bf16_bits_to_f32(rb_ptr2[rb_idx]), acc2);
        acc3 = fmaf(s3, bf16_bits_to_f32(rb_ptr3[rb_idx]), acc3);
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        acc0 += HPKIA_SHFL_XOR(0xffffffffu, acc0, offset);
        acc1 += HPKIA_SHFL_XOR(0xffffffffu, acc1, offset);
        acc2 += HPKIA_SHFL_XOR(0xffffffffu, acc2, offset);
        acc3 += HPKIA_SHFL_XOR(0xffffffffu, acc3, offset);
    }
    if (lane == 0) {
        out_ptr[row0] = acc0;
        if (row0 + 1 < N) out_ptr[row0 + 1] = acc1;
        if (row0 + 2 < N) out_ptr[row0 + 2] = acc2;
        if (row0 + 3 < N) out_ptr[row0 + 3] = acc3;
    }
}


// ============================================================================
// v3.2 Fused Small-Batch (S = 2..8) GEMM Kernels (ZERO BF16 VRAM materialization)
// 1 row/warp, 4 warps/block = 4 rows/block (blockDim.x=128).
// ============================================================================

extern "C" __global__ __launch_bounds__(128, 6) void hpkia_v3_fp8_gemm_small(
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ s_ptr,
    const uint16_t* __restrict__ x_bf16,
    float* __restrict__ out_f32,
    int N,
    int K,
    int S,
    int row_scale_is_scalar
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const int K16 = K >> 4;
    const int K4 = K >> 2;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_fp8);
    const uint2* x_u2 = reinterpret_cast<const uint2*>(x_bf16);
    const size_t w_off = (size_t)row * (size_t)K16;

    float acc[8];
    #pragma unroll
    for (int s = 0; s < 8; ++s) acc[s] = 0.0f;

    for (int k16 = lane; k16 < K16; k16 += 32) {
        uint4 wv = ldcs_u4_ex(&w_u4[w_off + k16]);
        uint32_t parts[4] = { wv.x, wv.y, wv.z, wv.w };
        const int xbase = k16 << 2;

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float f0, f1, f2, f3;
            fp8x2_e4m3_to_f32x2((uint16_t)(parts[p] & 0xFFFFu), f0, f1);
            fp8x2_e4m3_to_f32x2((uint16_t)(parts[p] >> 16),     f2, f3);
            for (int s = 0; s < S; ++s) {
                uint2 xp = x_u2[(size_t)s * (size_t)K4 + xbase + p];
                float a = acc[s];
                a = fmaf(f0, bf16_bits_to_f32((uint16_t)(xp.x & 0xFFFFu)), a);
                a = fmaf(f1, bf16_bits_to_f32((uint16_t)(xp.x >> 16)),     a);
                a = fmaf(f2, bf16_bits_to_f32((uint16_t)(xp.y & 0xFFFFu)), a);
                a = fmaf(f3, bf16_bits_to_f32((uint16_t)(xp.y >> 16)),     a);
                acc[s] = a;
            }
        }
    }

    const float sc = row_scale_is_scalar ? s_ptr[0] : s_ptr[row];
    for (int s = 0; s < S; ++s) {
        float v = acc[s];
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += HPKIA_SHFL_XOR(0xffffffffu, v, offset);
        }
        if (lane == 0) {
            out_f32[(size_t)s * (size_t)N + row] = v * sc;
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void hpkia_v3_rvq_g4_gemm_small(
    const uint8_t* __restrict__ i0_ptr,
    const uint8_t* __restrict__ i1_ptr,
    const uint8_t* __restrict__ i2_ptr,
    const uint64_t* __restrict__ t0_ptr,
    const uint64_t* __restrict__ t1_ptr,
    const uint64_t* __restrict__ t2_ptr,
    const uint16_t* __restrict__ rblk_ptr,
    const uint16_t* __restrict__ xr_ptr,
    const uint16_t* __restrict__ sk_ptr,
    float* __restrict__ out_ptr,
    int N,
    int K,
    int S,
    int stages
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const int num_v16 = K >> 4;
    const int num_v4 = K >> 2;
    const int num_rblk = K >> 7;
    const uint32_t* i0_u32 = reinterpret_cast<const uint32_t*>(i0_ptr);
    const uint32_t* i1_u32 = reinterpret_cast<const uint32_t*>(i1_ptr);
    const uint32_t* i2_u32 = reinterpret_cast<const uint32_t*>(i2_ptr);
    const uint2* xr_u2 = reinterpret_cast<const uint2*>(xr_ptr);
    const uint2* sk_u2 = reinterpret_cast<const uint2*>(sk_ptr);

    const size_t off = (size_t)row * (size_t)num_v16;
    const uint16_t* rb_ptr = rblk_ptr + (size_t)row * (size_t)num_rblk;

    float acc[8];
    #pragma unroll
    for (int s = 0; s < 8; ++s) acc[s] = 0.0f;

    for (int v16 = lane; v16 < num_v16; v16 += 32) {
        const int v4_base = v16 << 2;
        const int rb_idx = v16 >> 3;
        const float rb = bf16_bits_to_f32(rb_ptr[rb_idx]);

        uint32_t p0 = ldcs_u32_ex(&i0_u32[off + v16]);
        uint32_t p1 = ldcs_u32_ex(&i1_u32[off + v16]);
        uint32_t p2 = (stages >= 3) ? ldcs_u32_ex(&i2_u32[off + v16]) : 0u;

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t sh = g << 3;
            uint64_t q0 = ldg_u64_ex(t0_ptr + ((p0 >> sh) & 0xFFu));
            uint64_t q1 = ldg_u64_ex(t1_ptr + ((p1 >> sh) & 0xFFu));
            float w0 = bf16_bits_to_f32((uint16_t)(q0 & 0xFFFFu))         + bf16_bits_to_f32((uint16_t)(q1 & 0xFFFFu));
            float w1 = bf16_bits_to_f32((uint16_t)((q0 >> 16) & 0xFFFFu)) + bf16_bits_to_f32((uint16_t)((q1 >> 16) & 0xFFFFu));
            float w2 = bf16_bits_to_f32((uint16_t)((q0 >> 32) & 0xFFFFu)) + bf16_bits_to_f32((uint16_t)((q1 >> 32) & 0xFFFFu));
            float w3 = bf16_bits_to_f32((uint16_t)((q0 >> 48) & 0xFFFFu)) + bf16_bits_to_f32((uint16_t)((q1 >> 48) & 0xFFFFu));
            if (stages >= 3) {
                uint64_t q2 = ldg_u64_ex(t2_ptr + ((p2 >> sh) & 0xFFu));
                w0 += bf16_bits_to_f32((uint16_t)(q2 & 0xFFFFu));
                w1 += bf16_bits_to_f32((uint16_t)((q2 >> 16) & 0xFFFFu));
                w2 += bf16_bits_to_f32((uint16_t)((q2 >> 32) & 0xFFFFu));
                w3 += bf16_bits_to_f32((uint16_t)((q2 >> 48) & 0xFFFFu));
            }
            uint2 sv = sk_u2[v4_base + g];
            w0 *= bf16_bits_to_f32((uint16_t)(sv.x & 0xFFFFu)) * rb;
            w1 *= bf16_bits_to_f32((uint16_t)(sv.x >> 16))     * rb;
            w2 *= bf16_bits_to_f32((uint16_t)(sv.y & 0xFFFFu)) * rb;
            w3 *= bf16_bits_to_f32((uint16_t)(sv.y >> 16))     * rb;

            for (int s = 0; s < S; ++s) {
                uint2 xv = xr_u2[(size_t)s * (size_t)num_v4 + v4_base + g];
                float a = acc[s];
                a = fmaf(w0, bf16_bits_to_f32((uint16_t)(xv.x & 0xFFFFu)), a);
                a = fmaf(w1, bf16_bits_to_f32((uint16_t)(xv.x >> 16)),     a);
                a = fmaf(w2, bf16_bits_to_f32((uint16_t)(xv.y & 0xFFFFu)), a);
                a = fmaf(w3, bf16_bits_to_f32((uint16_t)(xv.y >> 16)),     a);
                acc[s] = a;
            }
        }
    }

    for (int s = 0; s < S; ++s) {
        float v = acc[s];
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += HPKIA_SHFL_XOR(0xffffffffu, v, offset);
        }
        if (lane == 0) {
            out_ptr[(size_t)s * (size_t)N + row] = v;
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void hpkia_v3_rvq_g8_gemm_small(
    const uint8_t* __restrict__ i0_ptr,
    const uint8_t* __restrict__ i1_ptr,
    const uint8_t* __restrict__ i2_ptr,
    const uint8_t* __restrict__ i3_ptr,
    const uint64_t* __restrict__ tl0_ptr, const uint64_t* __restrict__ th0_ptr,
    const uint64_t* __restrict__ tl1_ptr, const uint64_t* __restrict__ th1_ptr,
    const uint64_t* __restrict__ tl2_ptr, const uint64_t* __restrict__ th2_ptr,
    const uint64_t* __restrict__ tl3_ptr, const uint64_t* __restrict__ th3_ptr,
    const uint16_t* __restrict__ rblk_ptr,
    const uint16_t* __restrict__ xr_ptr,
    const uint16_t* __restrict__ sk_ptr,
    float* __restrict__ out_ptr,
    int N,
    int K,
    int S,
    int stages
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const int num_v8 = K >> 3;
    const int num_v32 = num_v8 >> 2;
    const int num_rblk = K >> 7;
    const uint32_t* i0_u32 = reinterpret_cast<const uint32_t*>(i0_ptr);
    const uint32_t* i1_u32 = reinterpret_cast<const uint32_t*>(i1_ptr);
    const uint32_t* i2_u32 = reinterpret_cast<const uint32_t*>(i2_ptr);
    const uint32_t* i3_u32 = reinterpret_cast<const uint32_t*>(i3_ptr);
    const uint4* xr_u4 = reinterpret_cast<const uint4*>(xr_ptr);
    const uint4* sk_u4 = reinterpret_cast<const uint4*>(sk_ptr);

    const size_t off = (size_t)row * (size_t)num_v32;
    const uint16_t* rb_ptr = rblk_ptr + (size_t)row * (size_t)num_rblk;

    float acc[8];
    #pragma unroll
    for (int s = 0; s < 8; ++s) acc[s] = 0.0f;

    for (int v32 = lane; v32 < num_v32; v32 += 32) {
        const int v8_base = v32 << 2;
        const int rb_idx = v32 >> 2;
        const float rb = bf16_bits_to_f32(rb_ptr[rb_idx]);

        uint32_t p0 = ldcs_u32_ex(&i0_u32[off + v32]);
        uint32_t p1 = ldcs_u32_ex(&i1_u32[off + v32]);
        uint32_t p2 = (stages >= 3) ? ldcs_u32_ex(&i2_u32[off + v32]) : 0u;
        uint32_t p3 = (stages >= 4) ? ldcs_u32_ex(&i3_u32[off + v32]) : 0u;

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t sh = g << 3;
            uint32_t c0 = (p0 >> sh) & 0xFFu;
            uint32_t c1 = (p1 >> sh) & 0xFFu;
            uint64_t l0 = ldg_u64_ex(tl0_ptr + c0), h0 = ldg_u64_ex(th0_ptr + c0);
            uint64_t l1 = ldg_u64_ex(tl1_ptr + c1), h1 = ldg_u64_ex(th1_ptr + c1);

            float w0 = bf16_bits_to_f32((uint16_t)(l0 & 0xFFFFu))         + bf16_bits_to_f32((uint16_t)(l1 & 0xFFFFu));
            float w1 = bf16_bits_to_f32((uint16_t)((l0 >> 16) & 0xFFFFu)) + bf16_bits_to_f32((uint16_t)((l1 >> 16) & 0xFFFFu));
            float w2 = bf16_bits_to_f32((uint16_t)((l0 >> 32) & 0xFFFFu)) + bf16_bits_to_f32((uint16_t)((l1 >> 32) & 0xFFFFu));
            float w3 = bf16_bits_to_f32((uint16_t)((l0 >> 48) & 0xFFFFu)) + bf16_bits_to_f32((uint16_t)((l1 >> 48) & 0xFFFFu));
            float w4 = bf16_bits_to_f32((uint16_t)(h0 & 0xFFFFu))         + bf16_bits_to_f32((uint16_t)(h1 & 0xFFFFu));
            float w5 = bf16_bits_to_f32((uint16_t)((h0 >> 16) & 0xFFFFu)) + bf16_bits_to_f32((uint16_t)((h1 >> 16) & 0xFFFFu));
            float w6 = bf16_bits_to_f32((uint16_t)((h0 >> 32) & 0xFFFFu)) + bf16_bits_to_f32((uint16_t)((h1 >> 32) & 0xFFFFu));
            float w7 = bf16_bits_to_f32((uint16_t)((h0 >> 48) & 0xFFFFu)) + bf16_bits_to_f32((uint16_t)((h1 >> 48) & 0xFFFFu));

            if (stages >= 3) {
                uint32_t c2 = (p2 >> sh) & 0xFFu;
                uint64_t l2 = ldg_u64_ex(tl2_ptr + c2), h2 = ldg_u64_ex(th2_ptr + c2);
                w0 += bf16_bits_to_f32((uint16_t)(l2 & 0xFFFFu));
                w1 += bf16_bits_to_f32((uint16_t)((l2 >> 16) & 0xFFFFu));
                w2 += bf16_bits_to_f32((uint16_t)((l2 >> 32) & 0xFFFFu));
                w3 += bf16_bits_to_f32((uint16_t)((l2 >> 48) & 0xFFFFu));
                w4 += bf16_bits_to_f32((uint16_t)(h2 & 0xFFFFu));
                w5 += bf16_bits_to_f32((uint16_t)((h2 >> 16) & 0xFFFFu));
                w6 += bf16_bits_to_f32((uint16_t)((h2 >> 32) & 0xFFFFu));
                w7 += bf16_bits_to_f32((uint16_t)((h2 >> 48) & 0xFFFFu));
            }
            if (stages >= 4) {
                uint32_t c3 = (p3 >> sh) & 0xFFu;
                uint64_t l3 = ldg_u64_ex(tl3_ptr + c3), h3 = ldg_u64_ex(th3_ptr + c3);
                w0 += bf16_bits_to_f32((uint16_t)(l3 & 0xFFFFu));
                w1 += bf16_bits_to_f32((uint16_t)((l3 >> 16) & 0xFFFFu));
                w2 += bf16_bits_to_f32((uint16_t)((l3 >> 32) & 0xFFFFu));
                w3 += bf16_bits_to_f32((uint16_t)((l3 >> 48) & 0xFFFFu));
                w4 += bf16_bits_to_f32((uint16_t)(h3 & 0xFFFFu));
                w5 += bf16_bits_to_f32((uint16_t)((h3 >> 16) & 0xFFFFu));
                w6 += bf16_bits_to_f32((uint16_t)((h3 >> 32) & 0xFFFFu));
                w7 += bf16_bits_to_f32((uint16_t)((h3 >> 48) & 0xFFFFu));
            }

            uint4 sv = sk_u4[v8_base + g];
            w0 *= bf16_bits_to_f32((uint16_t)(sv.x & 0xFFFFu)) * rb;
            w1 *= bf16_bits_to_f32((uint16_t)(sv.x >> 16))     * rb;
            w2 *= bf16_bits_to_f32((uint16_t)(sv.y & 0xFFFFu)) * rb;
            w3 *= bf16_bits_to_f32((uint16_t)(sv.y >> 16))     * rb;
            w4 *= bf16_bits_to_f32((uint16_t)(sv.z & 0xFFFFu)) * rb;
            w5 *= bf16_bits_to_f32((uint16_t)(sv.z >> 16))     * rb;
            w6 *= bf16_bits_to_f32((uint16_t)(sv.w & 0xFFFFu)) * rb;
            w7 *= bf16_bits_to_f32((uint16_t)(sv.w >> 16))     * rb;

            for (int s = 0; s < S; ++s) {
                uint4 xv = xr_u4[(size_t)s * (size_t)num_v8 + v8_base + g];
                float a = acc[s];
                a = fmaf(w0, bf16_bits_to_f32((uint16_t)(xv.x & 0xFFFFu)), a);
                a = fmaf(w1, bf16_bits_to_f32((uint16_t)(xv.x >> 16)),     a);
                a = fmaf(w2, bf16_bits_to_f32((uint16_t)(xv.y & 0xFFFFu)), a);
                a = fmaf(w3, bf16_bits_to_f32((uint16_t)(xv.y >> 16)),     a);
                a = fmaf(w4, bf16_bits_to_f32((uint16_t)(xv.z & 0xFFFFu)), a);
                a = fmaf(w5, bf16_bits_to_f32((uint16_t)(xv.z >> 16)),     a);
                a = fmaf(w6, bf16_bits_to_f32((uint16_t)(xv.w & 0xFFFFu)), a);
                a = fmaf(w7, bf16_bits_to_f32((uint16_t)(xv.w >> 16)),     a);
                acc[s] = a;
            }
        }
    }

    for (int s = 0; s < S; ++s) {
        float v = acc[s];
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += HPKIA_SHFL_XOR(0xffffffffu, v, offset);
        }
        if (lane == 0) {
            out_ptr[(size_t)s * (size_t)N + row] = v;
        }
    }
}

// ============================================================================
// v3.2 Dynamic Indexed FP8 LM-Head GEMV (computes only M active vocabulary IDs)
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 8) void hpkia_v3_fp8_lmhead_indexed(
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ s_ptr,
    const uint16_t* __restrict__ x_bf16,
    const int32_t* __restrict__ active_ids,
    float* __restrict__ out_f32,
    int M,
    int K,
    int row_scale_is_scalar
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int idx0 = (blockIdx.x * 4 + warp_id) * 4;
    if (idx0 >= M) return;

    const int i1 = (idx0 + 1 < M) ? (idx0 + 1) : idx0;
    const int i2 = (idx0 + 2 < M) ? (idx0 + 2) : idx0;
    const int i3 = (idx0 + 3 < M) ? (idx0 + 3) : idx0;

    const int row0 = active_ids[idx0];
    const int r1   = active_ids[i1];
    const int r2   = active_ids[i2];
    const int r3   = active_ids[i3];

    const int K16 = K >> 4;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_fp8);
    const uint2* x_u2 = reinterpret_cast<const uint2*>(x_bf16);

    const size_t off0 = (size_t)row0 * (size_t)K16;
    const size_t off1 = (size_t)r1   * (size_t)K16;
    const size_t off2 = (size_t)r2   * (size_t)K16;
    const size_t off3 = (size_t)r3   * (size_t)K16;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int k16 = lane; k16 < K16; k16 += 32) {
        uint4 w0 = ldcs_u4_ex(&w_u4[off0 + k16]);
        uint4 w1 = ldcs_u4_ex(&w_u4[off1 + k16]);
        uint4 w2 = ldcs_u4_ex(&w_u4[off2 + k16]);
        uint4 w3 = ldcs_u4_ex(&w_u4[off3 + k16]);

        const int xbase = k16 << 2;
        uint32_t w0p[4] = { w0.x, w0.y, w0.z, w0.w };
        uint32_t w1p[4] = { w1.x, w1.y, w1.z, w1.w };
        uint32_t w2p[4] = { w2.x, w2.y, w2.z, w2.w };
        uint32_t w3p[4] = { w3.x, w3.y, w3.z, w3.w };

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint2 xp = x_u2[xbase + p];
            float x0 = bf16_bits_to_f32((uint16_t)(xp.x & 0xFFFFu));
            float x1 = bf16_bits_to_f32((uint16_t)(xp.x >> 16));
            float x2 = bf16_bits_to_f32((uint16_t)(xp.y & 0xFFFFu));
            float x3 = bf16_bits_to_f32((uint16_t)(xp.y >> 16));
            acc0 += dot4_fp8_u32(w0p[p], x0, x1, x2, x3);
            acc1 += dot4_fp8_u32(w1p[p], x0, x1, x2, x3);
            acc2 += dot4_fp8_u32(w2p[p], x0, x1, x2, x3);
            acc3 += dot4_fp8_u32(w3p[p], x0, x1, x2, x3);
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        acc0 += HPKIA_SHFL_XOR(0xffffffffu, acc0, offset);
        acc1 += HPKIA_SHFL_XOR(0xffffffffu, acc1, offset);
        acc2 += HPKIA_SHFL_XOR(0xffffffffu, acc2, offset);
        acc3 += HPKIA_SHFL_XOR(0xffffffffu, acc3, offset);
    }
    if (lane == 0) {
        if (row_scale_is_scalar) {
            float sc = s_ptr[0];
            out_f32[idx0] = acc0 * sc;
            if (idx0 + 1 < M) out_f32[idx0 + 1] = acc1 * sc;
            if (idx0 + 2 < M) out_f32[idx0 + 2] = acc2 * sc;
            if (idx0 + 3 < M) out_f32[idx0 + 3] = acc3 * sc;
        } else {
            out_f32[idx0] = acc0 * s_ptr[row0];
            if (idx0 + 1 < M) out_f32[idx0 + 1] = acc1 * s_ptr[r1];
            if (idx0 + 2 < M) out_f32[idx0 + 2] = acc2 * s_ptr[r2];
            if (idx0 + 3 < M) out_f32[idx0 + 3] = acc3 * s_ptr[r3];
        }
    }
}
