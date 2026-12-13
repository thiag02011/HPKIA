// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

// Full Dense Transformer Elementwise, RoPE/QK-Norm, Fast GQA Flash-Decode & Argmax CUDA Kernels.
// Enables 100% Zero-Python / Zero-Triton M=1 autoregressive inference on NVIDIA GPUs.

#include "hpkia/compat_gpu.cuh"

// 1. Standalone RMSNorm (BF16 in -> BF16 out)
extern "C" __global__ void hpkia_v3_rmsnorm(
    const uint16_t* __restrict__ x_bf16,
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
        float v = bf16_bits_to_f32(x_bf16[i]);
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
        float v = bf16_bits_to_f32(x_bf16[i]) * inv_rms * w_f32[i];
        out_bf16[i] = f32_to_bf16_bits(v);
    }
}

// 2. Standalone FWHT128 (BF16 in -> BF16 out), 1 warp per 128-element block.
// Launch: gridDim.x = ceil((dim/128) / warps_per_block), blockDim.x = 256 (8 warps).
extern "C" __global__ void hpkia_v3_fwht128_only(
    const uint16_t* __restrict__ x_bf16,
    uint16_t* __restrict__ out_bf16,
    int dim
) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int b = blockIdx.x * warps_per_blk + wid;
    const int num_blocks = dim >> 7;
    if (b >= num_blocks) return;

    const int base = (b << 7) + (lane << 2);
    float v0 = bf16_bits_to_f32(x_bf16[base + 0]);
    float v1 = bf16_bits_to_f32(x_bf16[base + 1]);
    float v2 = bf16_bits_to_f32(x_bf16[base + 2]);
    float v3 = bf16_bits_to_f32(x_bf16[base + 3]);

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
    out_bf16[base + 0] = f32_to_bf16_bits(v0 * scale);
    out_bf16[base + 1] = f32_to_bf16_bits(v1 * scale);
    out_bf16[base + 2] = f32_to_bf16_bits(v2 * scale);
    out_bf16[base + 3] = f32_to_bf16_bits(v3 * scale);
}

// 3. Fused Q/K/V post-op: optional bias add + optional QK-Norm + RoPE (split-half or interleaved) + KV-Cache write.
// Launch: gridDim.x = n_heads + 2 * n_kv, blockDim.x = head_dim (128).
// blockIdx.x in [0, n_heads): Q head -> writes q_out_bf16[h, d]
// blockIdx.x in [n_heads, n_heads + n_kv): K head -> writes k_cache[kv_h, pos, d]
// blockIdx.x in [n_heads + n_kv, n_heads + 2*n_kv): V head -> writes v_cache[kv_h, pos, d]
extern "C" __global__ void hpkia_v3_qkv_rope_kv_write(
    const float* __restrict__ qb_f32,
    const float* __restrict__ kb_f32,
    const float* __restrict__ vb_f32,
    const float* __restrict__ bq_f32,       // nullable (0 if no bias)
    const float* __restrict__ bk_f32,       // nullable
    const float* __restrict__ bv_f32,       // nullable
    const float* __restrict__ q_norm_w,     // nullable (Qwen3 QK-Norm)
    const float* __restrict__ k_norm_w,     // nullable (Qwen3 QK-Norm)
    uint16_t* __restrict__ q_out_bf16,      // [n_heads, head_dim]
    uint8_t* __restrict__ k_cache_layer,    // [n_kv, max_seq, head_dim] (bf16, fp8, or q8_0 int8)
    uint8_t* __restrict__ v_cache_layer,    // [n_kv, max_seq, head_dim] (bf16, fp8, or q8_0 int8)
    float* __restrict__ k_scale_layer,      // [n_kv, max_seq] FP32 scales for kv_mode==2 (nullable)
    float* __restrict__ v_scale_layer,      // [n_kv, max_seq] FP32 scales for kv_mode==2 (nullable)
    const int32_t* __restrict__ pos_ptr,    // device pointer to current pos (CUDAGraph-safe)
    int max_seq,
    int n_heads,
    int n_kv,
    int head_dim,
    float eps,
    const float* __restrict__ rope_cos,     // [max_seq, head_dim/2] precomputed cos
    const float* __restrict__ rope_sin,     // [max_seq, head_dim/2] precomputed sin
    int rope_interleaved,
    int kv_mode                             // 0=bf16, 1=fp8, 2=q8_0
) {
    const int pos = pos_ptr[0];
    const int bid = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= head_dim) return;

    __shared__ float s_buf[256];
    __shared__ float s_inv_rms;
    __shared__ float s_scale;

    const int half = head_dim >> 1;

    // V head: bias add + direct KV cache store
    if (bid >= n_heads + n_kv) {
        const int kv_h = bid - n_heads - n_kv;
        if (kv_h >= n_kv) return;
        const int off = kv_h * head_dim + d;
        float v = vb_f32[off];
        if (bv_f32 != 0) v += bv_f32[off];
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
    const int off = h * head_dim + d;
    float val = is_q ? qb_f32[off] : kb_f32[off];
    const float* bias_ptr = is_q ? bq_f32 : bk_f32;
    if (bias_ptr != 0) val += bias_ptr[off];

    // Match BF16 rounding before optional QK-Norm
    val = bf16_bits_to_f32(f32_to_bf16_bits(val));
    s_buf[d] = val;
    __syncthreads();

    // Optional QK-Norm (Qwen3)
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

    // RoPE via precomputed [max_seq, head_dim/2] cos/sin LUT (zero powf/cosf/sinf!)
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
        q_out_bf16[off] = f32_to_bf16_bits(out_v);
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

// 4. Fast Parallel GQA Flash-Decode (contiguous [n_kv, max_seq, head_dim] KV cache).
// Launch: gridDim.x = n_heads, blockDim.x = 256 (8 warps cooperatively stride over tokens 0..pos).
// Works for head_dim == 128 or 64 (each lane handles 4 dims when head_dim==128, 2 dims when 64).
extern "C" __global__ void hpkia_v3_gqa_decode_fast(
    const uint16_t* __restrict__ q_bf16,        // [n_heads, head_dim]
    const uint8_t* __restrict__ k_cache_layer,  // [n_kv, max_seq, head_dim]
    const uint8_t* __restrict__ v_cache_layer,  // [n_kv, max_seq, head_dim]
    const float* __restrict__ k_scale_layer,    // [n_kv, max_seq] FP32 scales for kv_mode==2 (nullable)
    const float* __restrict__ v_scale_layer,    // [n_kv, max_seq] FP32 scales for kv_mode==2 (nullable)
    uint16_t* __restrict__ out_bf16,            // [n_heads, head_dim]
    const int32_t* __restrict__ pos_ptr,        // device pointer to current pos (CUDAGraph-safe)
    int max_seq,
    int n_heads,
    int n_kv,
    int head_dim,
    int kv_mode,                                // 0=bf16, 1=fp8, 2=q8_0
    float sm_scale
) {
    const int pos = pos_ptr[0];
    const int h = blockIdx.x;
    if (h >= n_heads) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5; // 8 warps

    const int kv_h = h / (n_heads / n_kv);
    const int elems_per_lane = head_dim >> 5; // 4 for head_dim=128, 2 for head_dim=64
    const int d0 = lane * elems_per_lane;

    float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int e = 0; e < elems_per_lane; ++e) {
        qv[e] = bf16_bits_to_f32(q_bf16[h * head_dim + d0 + e]);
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

    const int seq_len = pos + 1;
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

    // Merge 8 warps via shared memory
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
        out_bf16[h * head_dim + tid] = f32_to_bf16_bits(out_v);
    }
}

// 5. Residual add: x_bf16[i] += delta_f32[i]
extern "C" __global__ void hpkia_v3_add_residual_bf16(
    uint16_t* __restrict__ x_bf16,
    const float* __restrict__ delta_f32,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = bf16_bits_to_f32(x_bf16[i]) + bf16_bits_to_f32(f32_to_bf16_bits(delta_f32[i]));
        x_bf16[i] = f32_to_bf16_bits(v);
    }
}

// 6. SiLU(gate) * up -> BF16
extern "C" __global__ void hpkia_v3_silu_mul_bf16(
    const float* __restrict__ gate_f32,
    const float* __restrict__ up_f32,
    uint16_t* __restrict__ out_bf16,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate_f32[i];
        float silu = g / (1.0f + expf(-g));
        out_bf16[i] = f32_to_bf16_bits(silu * up_f32[i]);
    }
}

// 7. Fast 1-block GPU Argmax over vocab logits -> single int32 token ID
extern "C" __global__ void hpkia_v3_argmax_f32(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_idx,
    int vocab_size
) {
    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];

    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = nthreads >> 5;

    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = tid; i < vocab_size; i += nthreads) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float pv = HPKIA_SHFL_XOR(0xffffffffu, best_v, off);
        int32_t pi = HPKIA_SHFL_XOR(0xffffffffu, best_i, off);
        if (pv > best_v || (pv == best_v && pi < best_i)) {
            best_v = pv;
            best_i = pi;
        }
    }
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();

    if (wid == 0) {
        float bv = (lane < nwarps) ? s_val[lane] : -1e38f;
        int32_t bi = (lane < nwarps) ? s_idx[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            float pv = HPKIA_SHFL_XOR(0xffffffffu, bv, off);
            int32_t pi = HPKIA_SHFL_XOR(0xffffffffu, bi, off);
            if (pv > bv || (pv == bv && pi < bi)) {
                bv = pv;
                bi = pi;
            }
        }
        if (lane == 0) out_idx[0] = bi;
    }
}
