// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

// HPKIA v3.0 High-MLP Multi-Row Native 24-bit (L3) & 16-bit (L2) RVQ G=8 GEMV Kernels:
// - Maximum Memory-Level Parallelism: issues all 12 (L3) / 8 (L2) coalesced __ldcs uint32 index loads
//   upfront per iteration, hiding VRAM latency completely (zero __syncthreads() barriers!).
// - Multi-row activation reuse: each warp computes 4 rows simultaneously, loading & scaling xr*sk ONCE
//   via 128-bit uint4 into registers (x0..x7) and reusing across all 4 rows x 3 stages.
// - __ldg read-only cache for 4 KB codebooks (zero smem bank conflicts, max SM occupancy).

#include "hpkia/compat_gpu.cuh"

HPKIA_DEVICE void unpack_bf16_u4_scaled(
    uint4 xv,
    uint4 sv,
    float& x0, float& x1, float& x2, float& x3,
    float& x4, float& x5, float& x6, float& x7
) {
    x0 = bf16_bits_to_f32((uint16_t)(xv.x & 0xFFFFu)) * bf16_bits_to_f32((uint16_t)(sv.x & 0xFFFFu));
    x1 = bf16_bits_to_f32((uint16_t)(xv.x >> 16))     * bf16_bits_to_f32((uint16_t)(sv.x >> 16));
    x2 = bf16_bits_to_f32((uint16_t)(xv.y & 0xFFFFu)) * bf16_bits_to_f32((uint16_t)(sv.y & 0xFFFFu));
    x3 = bf16_bits_to_f32((uint16_t)(xv.y >> 16))     * bf16_bits_to_f32((uint16_t)(sv.y >> 16));
    x4 = bf16_bits_to_f32((uint16_t)(xv.z & 0xFFFFu)) * bf16_bits_to_f32((uint16_t)(sv.z & 0xFFFFu));
    x5 = bf16_bits_to_f32((uint16_t)(xv.z >> 16))     * bf16_bits_to_f32((uint16_t)(sv.z >> 16));
    x6 = bf16_bits_to_f32((uint16_t)(xv.w & 0xFFFFu)) * bf16_bits_to_f32((uint16_t)(sv.w & 0xFFFFu));
    x7 = bf16_bits_to_f32((uint16_t)(xv.w >> 16))     * bf16_bits_to_f32((uint16_t)(sv.w >> 16));
}

HPKIA_DEVICE float dot8_packed_bf16(
    uint64_t wl,
    uint64_t wh,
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

HPKIA_DEVICE uint64_t ldg_u64(const uint64_t* ptr) {
#if defined(__CUDA_ARCH__)
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

// Native 24-bit RVQ G=8 L=3 Multi-Row GEMV (4 rows per warp, 16 rows/block, 0 spill).
extern "C" __global__ void hpkia_v3_rvq_g8_l3_24bit_gemv(
    const uint8_t* __restrict__ i0_ptr,
    const uint8_t* __restrict__ i1_ptr,
    const uint8_t* __restrict__ i2_ptr,
    const uint64_t* __restrict__ tl0_ptr, const uint64_t* __restrict__ th0_ptr,
    const uint64_t* __restrict__ tl1_ptr, const uint64_t* __restrict__ th1_ptr,
    const uint64_t* __restrict__ tl2_ptr, const uint64_t* __restrict__ th2_ptr,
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

    const int num_v8 = K >> 3;
    const int num_v32 = num_v8 >> 2;
    const int num_rblk = K >> 7;

    const uint32_t* i0_base = reinterpret_cast<const uint32_t*>(i0_ptr);
    const uint32_t* i1_base = reinterpret_cast<const uint32_t*>(i1_ptr);
    const uint32_t* i2_base = reinterpret_cast<const uint32_t*>(i2_ptr);
    const uint4* xr_u4 = reinterpret_cast<const uint4*>(xr_ptr);
    const uint4* sk_u4 = reinterpret_cast<const uint4*>(sk_ptr);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const int r1 = (row0 + 1 < N) ? (row0 + 1) : row0;
    const int r2 = (row0 + 2 < N) ? (row0 + 2) : row0;
    const int r3 = (row0 + 3 < N) ? (row0 + 3) : row0;

    const size_t off0 = (size_t)row0 * (size_t)num_v32;
    const size_t off1 = (size_t)r1   * (size_t)num_v32;
    const size_t off2 = (size_t)r2   * (size_t)num_v32;
    const size_t off3 = (size_t)r3   * (size_t)num_v32;

    const uint16_t* rb_ptr0 = rblk_ptr + (size_t)row0 * (size_t)num_rblk;
    const uint16_t* rb_ptr1 = rblk_ptr + (size_t)r1   * (size_t)num_rblk;
    const uint16_t* rb_ptr2 = rblk_ptr + (size_t)r2   * (size_t)num_rblk;
    const uint16_t* rb_ptr3 = rblk_ptr + (size_t)r3   * (size_t)num_rblk;

    for (int v4 = lane; v4 < num_v32; v4 += 32) {
        const int vo_base = v4 << 2;
        const int rb_idx = vo_base >> 4;

#if defined(__CUDA_ARCH__)
        uint32_t p0_r0 = __ldcs(&i0_base[off0 + v4]), p1_r0 = __ldcs(&i1_base[off0 + v4]), p2_r0 = __ldcs(&i2_base[off0 + v4]);
        uint32_t p0_r1 = __ldcs(&i0_base[off1 + v4]), p1_r1 = __ldcs(&i1_base[off1 + v4]), p2_r1 = __ldcs(&i2_base[off1 + v4]);
        uint32_t p0_r2 = __ldcs(&i0_base[off2 + v4]), p1_r2 = __ldcs(&i1_base[off2 + v4]), p2_r2 = __ldcs(&i2_base[off2 + v4]);
        uint32_t p0_r3 = __ldcs(&i0_base[off3 + v4]), p1_r3 = __ldcs(&i1_base[off3 + v4]), p2_r3 = __ldcs(&i2_base[off3 + v4]);
#else
        uint32_t p0_r0 = i0_base[off0 + v4], p1_r0 = i1_base[off0 + v4], p2_r0 = i2_base[off0 + v4];
        uint32_t p0_r1 = i0_base[off1 + v4], p1_r1 = i1_base[off1 + v4], p2_r1 = i2_base[off1 + v4];
        uint32_t p0_r2 = i0_base[off2 + v4], p1_r2 = i1_base[off2 + v4], p2_r2 = i2_base[off2 + v4];
        uint32_t p0_r3 = i0_base[off3 + v4], p1_r3 = i1_base[off3 + v4], p2_r3 = i2_base[off3 + v4];
#endif
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t sh = g << 3;
            float x0, x1, x2, x3, x4, x5, x6, x7;
            unpack_bf16_u4_scaled(xr_u4[vo_base + g], sk_u4[vo_base + g], x0, x1, x2, x3, x4, x5, x6, x7);

            {
                uint32_t a = (p0_r0 >> sh) & 0xFFu, b = (p1_r0 >> sh) & 0xFFu, c = (p2_r0 >> sh) & 0xFFu;
                s0 += dot8_packed_bf16(ldg_u64(tl0_ptr + a), ldg_u64(th0_ptr + a), x0, x1, x2, x3, x4, x5, x6, x7)
                    + dot8_packed_bf16(ldg_u64(tl1_ptr + b), ldg_u64(th1_ptr + b), x0, x1, x2, x3, x4, x5, x6, x7)
                    + dot8_packed_bf16(ldg_u64(tl2_ptr + c), ldg_u64(th2_ptr + c), x0, x1, x2, x3, x4, x5, x6, x7);
            }
            {
                uint32_t a = (p0_r1 >> sh) & 0xFFu, b = (p1_r1 >> sh) & 0xFFu, c = (p2_r1 >> sh) & 0xFFu;
                s1 += dot8_packed_bf16(ldg_u64(tl0_ptr + a), ldg_u64(th0_ptr + a), x0, x1, x2, x3, x4, x5, x6, x7)
                    + dot8_packed_bf16(ldg_u64(tl1_ptr + b), ldg_u64(th1_ptr + b), x0, x1, x2, x3, x4, x5, x6, x7)
                    + dot8_packed_bf16(ldg_u64(tl2_ptr + c), ldg_u64(th2_ptr + c), x0, x1, x2, x3, x4, x5, x6, x7);
            }
            {
                uint32_t a = (p0_r2 >> sh) & 0xFFu, b = (p1_r2 >> sh) & 0xFFu, c = (p2_r2 >> sh) & 0xFFu;
                s2 += dot8_packed_bf16(ldg_u64(tl0_ptr + a), ldg_u64(th0_ptr + a), x0, x1, x2, x3, x4, x5, x6, x7)
                    + dot8_packed_bf16(ldg_u64(tl1_ptr + b), ldg_u64(th1_ptr + b), x0, x1, x2, x3, x4, x5, x6, x7)
                    + dot8_packed_bf16(ldg_u64(tl2_ptr + c), ldg_u64(th2_ptr + c), x0, x1, x2, x3, x4, x5, x6, x7);
            }
            {
                uint32_t a = (p0_r3 >> sh) & 0xFFu, b = (p1_r3 >> sh) & 0xFFu, c = (p2_r3 >> sh) & 0xFFu;
                s3 += dot8_packed_bf16(ldg_u64(tl0_ptr + a), ldg_u64(th0_ptr + a), x0, x1, x2, x3, x4, x5, x6, x7)
                    + dot8_packed_bf16(ldg_u64(tl1_ptr + b), ldg_u64(th1_ptr + b), x0, x1, x2, x3, x4, x5, x6, x7)
                    + dot8_packed_bf16(ldg_u64(tl2_ptr + c), ldg_u64(th2_ptr + c), x0, x1, x2, x3, x4, x5, x6, x7);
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

// Native 16-bit RVQ G=8 L=2 Multi-Row GEMV (4 rows per warp, 16 rows/block).
extern "C" __global__ __launch_bounds__(128, 8) void hpkia_v3_rvq_g8_l2_16bit_gemv(
    const uint8_t* __restrict__ i0_ptr,
    const uint8_t* __restrict__ i1_ptr,
    const uint64_t* __restrict__ tl0_ptr, const uint64_t* __restrict__ th0_ptr,
    const uint64_t* __restrict__ tl1_ptr, const uint64_t* __restrict__ th1_ptr,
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

    const int num_v8 = K >> 3;
    const int num_v32 = num_v8 >> 2;
    const int num_rblk = K >> 7;

    const uint32_t* i0_base = reinterpret_cast<const uint32_t*>(i0_ptr);
    const uint32_t* i1_base = reinterpret_cast<const uint32_t*>(i1_ptr);
    const uint4* xr_u4 = reinterpret_cast<const uint4*>(xr_ptr);
    const uint4* sk_u4 = reinterpret_cast<const uint4*>(sk_ptr);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const int r1 = (row0 + 1 < N) ? (row0 + 1) : row0;
    const int r2 = (row0 + 2 < N) ? (row0 + 2) : row0;
    const int r3 = (row0 + 3 < N) ? (row0 + 3) : row0;

    const size_t off0 = (size_t)row0 * (size_t)num_v32;
    const size_t off1 = (size_t)r1   * (size_t)num_v32;
    const size_t off2 = (size_t)r2   * (size_t)num_v32;
    const size_t off3 = (size_t)r3   * (size_t)num_v32;

    const uint16_t* rb_ptr0 = rblk_ptr + (size_t)row0 * (size_t)num_rblk;
    const uint16_t* rb_ptr1 = rblk_ptr + (size_t)r1   * (size_t)num_rblk;
    const uint16_t* rb_ptr2 = rblk_ptr + (size_t)r2   * (size_t)num_rblk;
    const uint16_t* rb_ptr3 = rblk_ptr + (size_t)r3   * (size_t)num_rblk;

    for (int v4 = lane; v4 < num_v32; v4 += 32) {
        const int vo_base = v4 << 2;
        const int rb_idx = vo_base >> 4;
#if defined(__CUDA_ARCH__)
        uint32_t p0_r0 = __ldcs(&i0_base[off0 + v4]), p1_r0 = __ldcs(&i1_base[off0 + v4]);
        uint32_t p0_r1 = __ldcs(&i0_base[off1 + v4]), p1_r1 = __ldcs(&i1_base[off1 + v4]);
        uint32_t p0_r2 = __ldcs(&i0_base[off2 + v4]), p1_r2 = __ldcs(&i1_base[off2 + v4]);
        uint32_t p0_r3 = __ldcs(&i0_base[off3 + v4]), p1_r3 = __ldcs(&i1_base[off3 + v4]);
#else
        uint32_t p0_r0 = i0_base[off0 + v4], p1_r0 = i1_base[off0 + v4];
        uint32_t p0_r1 = i0_base[off1 + v4], p1_r1 = i1_base[off1 + v4];
        uint32_t p0_r2 = i0_base[off2 + v4], p1_r2 = i1_base[off2 + v4];
        uint32_t p0_r3 = i0_base[off3 + v4], p1_r3 = i1_base[off3 + v4];
#endif
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t sh = g << 3;
            float x0, x1, x2, x3, x4, x5, x6, x7;
            unpack_bf16_u4_scaled(xr_u4[vo_base + g], sk_u4[vo_base + g], x0, x1, x2, x3, x4, x5, x6, x7);

            {
                uint32_t a = (p0_r0 >> sh) & 0xFFu, b = (p1_r0 >> sh) & 0xFFu;
                s0 += dot8_packed_bf16(ldg_u64(tl0_ptr + a), ldg_u64(th0_ptr + a), x0, x1, x2, x3, x4, x5, x6, x7)
                    + dot8_packed_bf16(ldg_u64(tl1_ptr + b), ldg_u64(th1_ptr + b), x0, x1, x2, x3, x4, x5, x6, x7);
            }
            {
                uint32_t a = (p0_r1 >> sh) & 0xFFu, b = (p1_r1 >> sh) & 0xFFu;
                s1 += dot8_packed_bf16(ldg_u64(tl0_ptr + a), ldg_u64(th0_ptr + a), x0, x1, x2, x3, x4, x5, x6, x7)
                    + dot8_packed_bf16(ldg_u64(tl1_ptr + b), ldg_u64(th1_ptr + b), x0, x1, x2, x3, x4, x5, x6, x7);
            }
            {
                uint32_t a = (p0_r2 >> sh) & 0xFFu, b = (p1_r2 >> sh) & 0xFFu;
                s2 += dot8_packed_bf16(ldg_u64(tl0_ptr + a), ldg_u64(th0_ptr + a), x0, x1, x2, x3, x4, x5, x6, x7)
                    + dot8_packed_bf16(ldg_u64(tl1_ptr + b), ldg_u64(th1_ptr + b), x0, x1, x2, x3, x4, x5, x6, x7);
            }
            {
                uint32_t a = (p0_r3 >> sh) & 0xFFu, b = (p1_r3 >> sh) & 0xFFu;
                s3 += dot8_packed_bf16(ldg_u64(tl0_ptr + a), ldg_u64(th0_ptr + a), x0, x1, x2, x3, x4, x5, x6, x7)
                    + dot8_packed_bf16(ldg_u64(tl1_ptr + b), ldg_u64(th1_ptr + b), x0, x1, x2, x3, x4, x5, x6, x7);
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
