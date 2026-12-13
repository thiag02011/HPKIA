// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>

#if defined(__HIP_PLATFORM_AMD__) || defined(HPKIA_BACKEND_HIP)
#include <hip/hip_runtime.h>
#define HPKIA_DEVICE __device__ __forceinline__
#define HPKIA_WARP_SIZE 64
#define HPKIA_SHFL_XOR(mask, val, lane_mask) __shfl_xor((val), (lane_mask))
// RDNA3 (gfx11xx) lacks native FP8 instructions; force BF16/FP16 KV fallback.
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
#define HPKIA_NATIVE_FP8 0
#else
#define HPKIA_NATIVE_FP8 1
#endif
#else
#define HPKIA_DEVICE __device__ __forceinline__
#define HPKIA_WARP_SIZE 32
#define HPKIA_SHFL_XOR(mask, val, lane_mask) __shfl_xor_sync((mask), (val), (lane_mask))
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
#define HPKIA_NATIVE_FP8 1
#else
#define HPKIA_NATIVE_FP8 0
#endif
#endif

// Portable bit-exact BF16 <-> FP32 conversion (zero external header dependency for NVRTC).
HPKIA_DEVICE float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    return __uint_as_float(u);
}

HPKIA_DEVICE uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = __float_as_uint(f);
    // Round-to-nearest-even
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t bias = 0x7FFFu + lsb;
    return (uint16_t)((u + bias) >> 16);
}

// Hardware-native FP8 E4M3FN -> FP32 decode on Ada/Hopper/Blackwell (SM >= 8.9) via PTX cvt.rn.f16x2.e4m3x2.
// Zero branches, zero __constant__ bank serialization! Portable software fallback on older GPUs / RDNA3.
HPKIA_DEVICE void fp8x2_e4m3_to_f32x2(uint16_t pair_u16, float& f0, float& f1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair_u16));
    uint16_t h0 = (uint16_t)(h2 & 0xFFFFu);
    uint16_t h1 = (uint16_t)(h2 >> 16);
    asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(h0));
    asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(h1));
#else
    auto dec = [](uint8_t v) -> float {
        uint32_t sign = (uint32_t)(v >> 7) << 31;
        uint32_t exp = (v >> 3) & 0xFu;
        uint32_t man = v & 0x7u;
        if (exp == 0) {
            if (man == 0) return __uint_as_float(sign);
            float val = (float)man * (1.0f / 512.0f);
            return sign ? -val : val;
        }
        if (exp == 15 && man == 7) return __uint_as_float(sign | 0x7FC00000u);
        return __uint_as_float(sign | ((exp + 120u) << 23) | (man << 20));
    };
    f0 = dec((uint8_t)(pair_u16 & 0xFFu));
    f1 = dec((uint8_t)(pair_u16 >> 8));
#endif
}

HPKIA_DEVICE float fp8_e4m3_to_f32(uint8_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2;
    uint16_t pair = (uint16_t)v;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
    uint16_t h0 = (uint16_t)(h2 & 0xFFFFu);
    float f0;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(h0));
    return f0;
#else
    uint32_t sign = (uint32_t)(v >> 7) << 31;
    uint32_t exp = (v >> 3) & 0xFu;
    uint32_t man = v & 0x7u;
    if (exp == 0) {
        if (man == 0) return __uint_as_float(sign);
        float val = (float)man * (1.0f / 512.0f);
        return sign ? -val : val;
    }
    if (exp == 15 && man == 7) return __uint_as_float(sign | 0x7FC00000u);
    return __uint_as_float(sign | ((exp + 120u) << 23) | (man << 20));
#endif
}

// Portable FP32 -> FP8 E4M3FN encode (clamped to [-448, 448], round-to-nearest-even).
HPKIA_DEVICE uint8_t f32_to_fp8_e4m3(float f) {
    if (f > 448.0f) f = 448.0f;
    if (f < -448.0f) f = -448.0f;
    uint32_t u = __float_as_uint(f);
    uint8_t sign = (uint8_t)((u >> 24) & 0x80u);
    float af = fabsf(f);
    if (af < (1.0f / 1024.0f)) {
        return sign;
    }
    if (af < (1.0f / 64.0f)) {
        // Subnormal: step = 2^-9 = 1/512
        int m = (int)rintf(af * 512.0f);
        if (m <= 0) return sign;
        if (m >= 8) return (uint8_t)(sign | (1u << 3));
        return (uint8_t)(sign | (uint8_t)m);
    }
    uint32_t exp32 = (u >> 23) & 0xFFu;
    uint32_t man32 = u & 0x7FFFFFu;
    int exp8 = (int)exp32 - 127 + 7;
    // Round mantissa 23 bits -> 3 bits (round-to-nearest-even)
    uint32_t shift = 20;
    uint32_t man_r = man32 >> shift;
    uint32_t rem = man32 & ((1u << shift) - 1u);
    uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (man_r & 1u))) {
        man_r++;
        if (man_r >= 8u) {
            man_r = 0;
            exp8++;
        }
    }
    if (exp8 <= 0) return sign;
    if (exp8 >= 15) {
        if (exp8 > 15 || man_r > 6u) {
            exp8 = 15;
            man_r = 6u; // max finite E4M3FN = 448.0
        }
    }
    return (uint8_t)(sign | ((uint8_t)exp8 << 3) | (uint8_t)man_r);
}
