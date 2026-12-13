// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

// HPKIA v3.0 PagedAttention GQA Decode Kernel (16-token physical blocks).
// Supports BF16 and FP8 E4M3FN KV pools (with portable register dequantization).
// Launch config: gridDim.x = n_heads, blockDim.x = 128 (head_dim == 128).

#include "hpkia/compat_gpu.cuh"

extern "C" __global__ void hpkia_v3_paged_gqa_decode(
    const uint16_t* __restrict__ q_bf16,        // [n_heads, 128]
    const uint8_t* __restrict__ k_pool_bytes,   // [num_blocks, n_kv, 16, 128] (1B if fp8, 2B if bf16)
    const uint8_t* __restrict__ v_pool_bytes,   // [num_blocks, n_kv, 16, 128]
    const int32_t* __restrict__ page_table,     // [num_logical_blocks]
    uint16_t* __restrict__ out_bf16,            // [n_heads, 128]
    int seq_len,
    int n_heads,
    int n_kv,
    int kv_is_fp8,
    float sm_scale
) {
    const int h = blockIdx.x;
    const int d = threadIdx.x; // 0..127
    if (h >= n_heads || d >= 128) return;

    const int gqa_group = n_heads / n_kv;
    const int kv_h = h / gqa_group;
    const float q_val = bf16_bits_to_f32(q_bf16[h * 128 + d]);

    __shared__ float warp_dot[4];
    __shared__ float score_shared;

    const int lane = d & 31;
    const int warp_id = d >> 5;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc_d = 0.0f;

    const size_t block_stride_elems = (size_t)n_kv * 16u * 128u;
    const size_t head_stride_elems = 16u * 128u;

    for (int t = 0; t < seq_len; ++t) {
        const int phys_blk = page_table[t >> 4];
        const int slot = t & 15;
        const size_t elem_off = (size_t)phys_blk * block_stride_elems +
                                (size_t)kv_h * head_stride_elems +
                                (size_t)slot * 128u + (size_t)d;

        float k_val, v_val;
        if (kv_is_fp8) {
            k_val = fp8_e4m3_to_f32(k_pool_bytes[elem_off]);
            v_val = fp8_e4m3_to_f32(v_pool_bytes[elem_off]);
        } else {
            const uint16_t* k16 = reinterpret_cast<const uint16_t*>(k_pool_bytes);
            const uint16_t* v16 = reinterpret_cast<const uint16_t*>(v_pool_bytes);
            k_val = bf16_bits_to_f32(k16[elem_off]);
            v_val = bf16_bits_to_f32(v16[elem_off]);
        }

        // Dot product across 128 dims (4 warps)
        float partial = q_val * k_val;
        for (int offset = 16; offset > 0; offset >>= 1) {
            partial += HPKIA_SHFL_XOR(0xffffffffu, partial, offset);
        }
        if (lane == 0) warp_dot[warp_id] = partial;
        __syncthreads();

        if (warp_id == 0 && lane == 0) {
            score_shared = (warp_dot[0] + warp_dot[1] + warp_dot[2] + warp_dot[3]) * sm_scale;
        }
        __syncthreads();

        // Online softmax update
        const float s = score_shared;
        const float m_new = (s > m_i) ? s : m_i;
        const float alpha = expf(m_i - m_new);
        const float p = expf(s - m_new);
        l_i = l_i * alpha + p;
        acc_d = acc_d * alpha + p * v_val;
        m_i = m_new;
    }

    const float out_val = (l_i > 0.0f) ? (acc_d / l_i) : 0.0f;
    out_bf16[h * 128 + d] = f32_to_bf16_bits(out_val);
}
