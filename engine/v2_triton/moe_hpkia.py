import argparse
import os
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".triton_cache")
os.makedirs(_CACHE_DIR, exist_ok=True)
os.environ.setdefault("TRITON_CACHE_DIR", _CACHE_DIR)
os.environ.setdefault("TRITON_HOME", _CACHE_DIR)

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from hpllm_7b_bench import parse_gguf_header_only
from gpu_fused_bench import dequant_q4k_to_bf16_torch
from qwen25_e2e_bench import GGUFBPE, dequant_q6k_to_bf16_torch
from pack_compact_hpllm import dequant_q8_0_to_bf16_torch, load_tensor_any
from gpu_rvq_bench import gpu_kmeans, encode_vq_chunked
from gpu_rvq_fwht_bench import make_hadamard_matrix
from gpu_cudagraph_fwht_bench import fwht128_bf16_kernel
from gpu_high_impact_bench import fp8_attn_matvec_kernel, quantize_attn_fp8
from bench_5_opts import rvq_g8_packed_v2_kernel, fused_rmsnorm_fwht128_kernel

DEFAULT_MOE_GGUF = r"d:\Projects\Hiper compressor\main llm compressor\moe_models\qwen1.5-moe-a2.7b-chat-imat-Q4_K_M.gguf"
DEFAULT_MOE_HPKIA = r"d:\Projects\Hiper compressor\main llm compressor\qwen15_moe_a27b.hpkia"
DEFAULT_MOE_ASYM = r"d:\Projects\Hiper compressor\main llm compressor\qwen15_moe_a27b_asym.hpkia"


def dequant_q5_0_to_bf16_torch(raw_u8: np.ndarray, rows: int, cols: int) -> torch.Tensor:
    n_blk = (rows * cols) // 32
    blk = torch.from_numpy(raw_u8.copy()).cuda().view(n_blk, 22)
    d = blk[:, 0:2].contiguous().view(torch.float16).to(torch.float32)
    qh = blk[:, 2:6].contiguous().view(torch.int32)
    qs = blk[:, 6:22].to(torch.int32)
    j = torch.arange(16, device="cuda", dtype=torch.int32).unsqueeze(0)
    xh0 = ((qh >> j) & 1) << 4
    xh1 = ((qh >> (j + 16)) & 1) << 4
    x0 = ((qs & 0x0F) | xh0) - 16
    x1 = (((qs >> 4) & 0x0F) | xh1) - 16
    vals = torch.cat([x0, x1], dim=1).to(torch.float32) * d
    return vals.to(torch.bfloat16).view(rows, cols)


def load_tensor_2d_any(f, data_off: int, info, to_cuda: bool = True) -> torch.Tensor:
    dims, ttype, offset = info
    if ttype == 6:
        elems = 1
        for d in dims:
            elems *= int(d)
        rows, cols = (int(dims[1]), int(dims[0])) if len(dims) == 2 else (1, elems)
        f.seek(data_off + offset)
        raw = np.frombuffer(f.read((elems // 32) * 22), dtype=np.uint8)
        t = dequant_q5_0_to_bf16_torch(raw, rows, cols)
        return t if to_cuda else t.cpu()
    return load_tensor_any(f, data_off, info, to_cuda=to_cuda)


def load_3d_experts_bf16(f, data_off: int, info) -> torch.Tensor:
    dims, ttype, offset = info
    K, N, E = int(dims[0]), int(dims[1]), int(dims[2])
    elems_per_exp = N * K
    f.seek(data_off + offset)
    out = torch.empty((E, N, K), dtype=torch.bfloat16, device="cuda")
    if ttype == 12:
        bytes_per_exp = (elems_per_exp // 256) * 144
        raw_all = np.frombuffer(f.read(E * bytes_per_exp), dtype=np.uint8).reshape(E, bytes_per_exp)
        for e in range(E):
            out[e] = dequant_q4k_to_bf16_torch(raw_all[e], N, K)
    elif ttype == 8:
        bytes_per_exp = (elems_per_exp // 32) * 34
        raw_all = np.frombuffer(f.read(E * bytes_per_exp), dtype=np.uint8).reshape(E, bytes_per_exp)
        for e in range(E):
            out[e] = dequant_q8_0_to_bf16_torch(raw_all[e], N, K)
    elif ttype == 6:
        bytes_per_exp = (elems_per_exp // 32) * 22
        raw_all = np.frombuffer(f.read(E * bytes_per_exp), dtype=np.uint8).reshape(E, bytes_per_exp)
        for e in range(E):
            out[e] = dequant_q5_0_to_bf16_torch(raw_all[e], N, K)
    elif ttype == 14:
        bytes_per_exp = (elems_per_exp // 256) * 210
        raw_all = np.frombuffer(f.read(E * bytes_per_exp), dtype=np.uint8).reshape(E, bytes_per_exp)
        for e in range(E):
            out[e] = dequant_q6k_to_bf16_torch(raw_all[e], N, K)
    else:
        raise ValueError(f"Unsupported 3D expert ttype {ttype}")
    return out


@torch.no_grad()
def compress_3d_experts_g8(w_3d: torch.Tensor, h128: torch.Tensor, stages: int = 3):
    E, N, K = w_3d.shape
    w_rot = torch.matmul(w_3d.reshape(-1, 128).float(), h128.float()).reshape(E, N, K)
    w_blk = w_rot.view(E, N, K // 128, 128)
    r_blk = torch.sqrt(torch.mean(w_blk * w_blk, dim=-1, keepdim=True) + 1e-8)
    w_norm = (w_blk / r_blk).reshape(-1, 8)

    total_vecs = w_norm.shape[0]
    n_sample = min(524288, total_vecs)
    step = max(1, total_vecs // n_sample)
    sample = w_norm[::step][:n_sample].contiguous()

    residual_sample = sample.clone()
    cbs = []
    for _ in range(stages):
        cb = gpu_kmeans(residual_sample, k=256, iters=12)
        idx_s = encode_vq_chunked(residual_sample, cb, chunk=131072)
        residual_sample = residual_sample - cb[idx_s]
        cbs.append(cb)

    residual = w_norm.clone()
    packed = torch.zeros(total_vecs, dtype=torch.int32, device="cuda")
    for s in range(stages):
        idx = encode_vq_chunked(residual, cbs[s], chunk=262144)
        residual.sub_(cbs[s][idx])
        packed.bitwise_or_(idx.to(torch.int32) << (8 * s))

    cb_stack = torch.stack([cb.to(torch.bfloat16) for cb in cbs], dim=0).contiguous()
    return {
        "packed": packed.view(E, N, K // 8).contiguous(),
        "cb": cb_stack,
        "rblk": r_blk.squeeze(-1).to(torch.bfloat16).contiguous(),
    }


def unpack_cb_u64(cb_stage: torch.Tensor):
    u16 = cb_stage.contiguous().view(torch.uint16).to(torch.int64)
    tl_i64 = u16[:, 0] | (u16[:, 1] << 16) | (u16[:, 2] << 32) | (u16[:, 3] << 48)
    th_i64 = u16[:, 4] | (u16[:, 5] << 16) | (u16[:, 6] << 32) | (u16[:, 7] << 48)
    return tl_i64.contiguous(), th_i64.contiguous()


# ---------------------------------------------------------------------------
# Triton Kernels: Unified Split (pk12 uint16 + pk3 uint8 + hot_map) M=1 and M=4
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

        # Gate L1+L2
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

        # Up L1+L2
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
    for slot in tl.static_range(4):
        ms = m * 4 + slot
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
def fp8_attn_m4_kernel(
    W_fp8_ptr, RowScale_ptr, x_m4_ptr, y_m4_ptr,
    rows, cols, BLOCK_K: tl.constexpr,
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


@triton.jit
def rvq_g8_m4_kernel(
    packed_ptr, tl0_ptr, th0_ptr, tl1_ptr, th1_ptr, tl2_ptr, th2_ptr, tl3_ptr, th3_ptr,
    rblk_ptr, xr_m4_ptr, out_m4_ptr,
    N, K, STAGES: tl.constexpr, BLOCK_V8: tl.constexpr,
):
    """Computes M=4 rows [4, N] reading packed G=8 weights once."""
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
            if m == 0: a0 += dp
            elif m == 1: a1 += dp
            elif m == 2: a2 += dp
            else: a3 += dp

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
    BLOCK_T: tl.constexpr,
):
    h = tl.program_id(0)
    m = tl.program_id(1)
    pos = tl.load(pos_ptr) + m
    kv_len = pos + 1
    d_offs = tl.arange(0, head_dim)
    q = tl.load(q_ptr + m * (n_heads * head_dim) + h * head_dim + d_offs).to(tl.float32) * 0.08838834764831845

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


# ---------------------------------------------------------------------------
# Runtime
# ---------------------------------------------------------------------------
class QwenMoERuntime:
    def __init__(self, hpkia_path: str, max_seq: int = 1024, dyn_thresh: float = -1.0):
        t0 = time.time()
        print(f"Loading {hpkia_path} ...")
        data = torch.load(hpkia_path, map_location="cpu", weights_only=False)
        self.meta = data["meta"]
        self.dyn_thresh = dyn_thresh
        self.n_layers = int(self.meta["qwen2moe.block_count"])
        self.dim = int(self.meta["qwen2moe.embedding_length"])
        self.shexp_dim = int(self.meta["qwen2moe.feed_forward_length"])
        self.n_heads = int(self.meta["qwen2moe.attention.head_count"])
        self.head_dim = self.dim // self.n_heads
        self.n_experts = int(self.meta["qwen2moe.expert_count"])
        self.top_k = int(self.meta["qwen2moe.expert_used_count"])
        ex0 = data["layers"][0]["ffn_gate_exps"]
        self.moe_dim = int(ex0["pk12"].shape[1] if "pk12" in ex0 else ex0["packed"].shape[1])
        self.rms_eps = float(self.meta["qwen2moe.attention.layer_norm_rms_epsilon"])
        self.rope_theta = float(self.meta["qwen2moe.rope.freq_base"])
        self.max_seq = max_seq

        self.token_embd = data["token_embd"]
        self.output_norm = data["output_norm"].cuda()
        self.lm_head_fp8 = data["lm_head_fp8"].cuda()
        self.lm_head_sc = data["lm_head_sc"].cuda()
        self.h128 = make_hadamard_matrix(128).cuda().to(torch.bfloat16)
        self.ones_dim = torch.ones(self.dim, dtype=torch.bfloat16, device="cuda")
        self.ones_shexp = torch.ones(self.shexp_dim, dtype=torch.bfloat16, device="cuda")

        half = self.head_dim // 2
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, half, dtype=torch.float32, device="cuda") / half))
        positions = torch.arange(max_seq, dtype=torch.float32, device="cuda")
        freqs = torch.outer(positions, inv_freq)
        self.cos_tab = torch.cos(freqs).to(torch.bfloat16).contiguous()
        self.sin_tab = torch.sin(freqs).to(torch.bfloat16).contiguous()

        self.k_cache = torch.zeros((self.n_layers, max_seq, self.n_heads, self.head_dim), dtype=torch.float8_e4m3fn, device="cuda")
        self.v_cache = torch.zeros((self.n_layers, max_seq, self.n_heads, self.head_dim), dtype=torch.float8_e4m3fn, device="cuda")

        self.layers = []
        self.expert_counts = torch.zeros((self.n_layers, self.n_experts), dtype=torch.int64, device="cuda")
        for l_cpu in data["layers"]:
            ld = {
                "attn_norm": l_cpu["attn_norm"].cuda(),
                "ffn_norm": l_cpu["ffn_norm"].cuda(),
                "ffn_gate_inp_shexp": l_cpu["ffn_gate_inp_shexp"].cuda(),
                "router": l_cpu["router"].cuda().view(self.n_experts, self.dim),
            }
            if "hot_map" in l_cpu:
                ld["hot_map"] = l_cpu["hot_map"].cuda().to(torch.int32)
            else:
                ld["hot_map"] = torch.arange(self.n_experts, dtype=torch.int32, device="cuda")

            for proj in ("attn_q", "attn_k", "attn_v", "attn_output"):
                ld[f"{proj}_fp8"] = l_cpu[f"{proj}_fp8"].cuda()
                ld[f"{proj}_sc"] = l_cpu[f"{proj}_sc"].cuda()
                if f"{proj}_bias" in l_cpu:
                    ld[f"{proj}_bias"] = l_cpu[f"{proj}_bias"].cuda()

            ld["shexp_is_fp8"] = "ffn_gate_shexp_fp8" in l_cpu
            if ld["shexp_is_fp8"]:
                for sh in ("ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"):
                    ld[f"{sh}_fp8"] = l_cpu[f"{sh}_fp8"].cuda()
                    ld[f"{sh}_sc"] = l_cpu[f"{sh}_sc"].cuda()
            else:
                for sh in ("ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"):
                    c = l_cpu[sh]
                    cb = c["cb"].cuda()
                    tl_list, th_list = [], []
                    for s in range(4):
                        tl_s, th_s = unpack_cb_u64(cb[s])
                        tl_list.append(tl_s)
                        th_list.append(th_s)
                    ld[sh] = {
                        "packed": c["packed"].cuda(),
                        "rblk": c["rblk"].cuda(),
                        "tl": tl_list,
                        "th": th_list,
                    }

            for ex in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
                c = l_cpu[ex]
                cb = c["cb"].cuda()
                tl_list, th_list = [], []
                for s in range(3):
                    tl_s, th_s = unpack_cb_u64(cb[s])
                    tl_list.append(tl_s)
                    th_list.append(th_s)
                if "pk12" in c:
                    pk12 = c["pk12"].cuda()
                    pk3 = c["pk3"].cuda()
                else:
                    # Split legacy int32 into uint16 + uint8 on load (saves 1.56 GB VRAM!)
                    pk_cpu = c["packed"]
                    pk12 = (pk_cpu & 0xFFFF).to(torch.uint16).cuda()
                    pk3 = ((pk_cpu >> 16) & 0xFF).to(torch.uint8).cuda()
                ld[ex] = {
                    "pk12": pk12.contiguous(),
                    "pk3": pk3.contiguous(),
                    "rblk": c["rblk"].cuda(),
                    "tl": tl_list,
                    "th": th_list,
                }
            self.layers.append(ld)

        # Static M=1 buffers
        self.x = torch.empty(self.dim, dtype=torch.bfloat16, device="cuda")
        self.x_norm = torch.empty(self.dim, dtype=torch.bfloat16, device="cuda")
        self.x_rot = torch.empty(self.dim, dtype=torch.bfloat16, device="cuda")
        self.q = torch.empty(self.dim, dtype=torch.bfloat16, device="cuda")
        self.k = torch.empty(self.dim, dtype=torch.bfloat16, device="cuda")
        self.v = torch.empty(self.dim, dtype=torch.bfloat16, device="cuda")
        self.attn_out = torch.empty(self.dim, dtype=torch.bfloat16, device="cuda")
        self.o_out = torch.empty(self.dim, dtype=torch.bfloat16, device="cuda")
        self.router_logits = torch.empty(self.n_experts, dtype=torch.float32, device="cuda")
        self.topk_idx = torch.empty(self.top_k, dtype=torch.int32, device="cuda")
        self.topk_w = torch.empty(self.top_k, dtype=torch.float32, device="cuda")
        self.moe_inter = torch.empty((self.top_k, self.moe_dim), dtype=torch.bfloat16, device="cuda")
        self.moe_inter_rot = torch.empty((self.top_k, self.moe_dim), dtype=torch.bfloat16, device="cuda")
        self.moe_out = torch.empty(self.dim, dtype=torch.bfloat16, device="cuda")
        self.sh_gate = torch.empty(self.shexp_dim, dtype=torch.bfloat16, device="cuda")
        self.sh_up = torch.empty(self.shexp_dim, dtype=torch.bfloat16, device="cuda")
        self.sh_inter_rot = torch.empty(self.shexp_dim, dtype=torch.bfloat16, device="cuda")
        self.sh_out = torch.empty(self.dim, dtype=torch.bfloat16, device="cuda")
        self.logits = torch.empty(self.lm_head_fp8.shape[0], dtype=torch.bfloat16, device="cuda")
        self.pos_t = torch.zeros(1, dtype=torch.int32, device="cuda")

        # Static M=4 buffers (Self-Speculative Verification)
        self.x_m4 = torch.empty((4, self.dim), dtype=torch.bfloat16, device="cuda")
        self.x_norm_m4 = torch.empty((4, self.dim), dtype=torch.bfloat16, device="cuda")
        self.x_rot_m4 = torch.empty((4, self.dim), dtype=torch.bfloat16, device="cuda")
        self.q_m4 = torch.empty((4, self.dim), dtype=torch.bfloat16, device="cuda")
        self.k_m4 = torch.empty((4, self.dim), dtype=torch.bfloat16, device="cuda")
        self.v_m4 = torch.empty((4, self.dim), dtype=torch.bfloat16, device="cuda")
        self.attn_out_m4 = torch.empty((4, self.dim), dtype=torch.bfloat16, device="cuda")
        self.o_out_m4 = torch.empty((4, self.dim), dtype=torch.bfloat16, device="cuda")
        self.router_m4 = torch.empty((4, self.n_experts), dtype=torch.float32, device="cuda")
        self.topk_idx_m4 = torch.empty((4, self.top_k), dtype=torch.int32, device="cuda")
        self.topk_w_m4 = torch.empty((4, self.top_k), dtype=torch.float32, device="cuda")
        self.moe_inter_m4 = torch.empty((4, self.top_k, self.moe_dim), dtype=torch.bfloat16, device="cuda")
        self.moe_inter_rot_m4 = torch.empty((4, self.top_k, self.moe_dim), dtype=torch.bfloat16, device="cuda")
        self.moe_out_m4 = torch.empty((4, self.dim), dtype=torch.bfloat16, device="cuda")
        self.sh_gate_m4 = torch.empty((4, self.shexp_dim), dtype=torch.bfloat16, device="cuda")
        self.sh_up_m4 = torch.empty((4, self.shexp_dim), dtype=torch.bfloat16, device="cuda")
        self.sh_inter_m4 = torch.empty((4, self.shexp_dim), dtype=torch.bfloat16, device="cuda")
        self.sh_inter_rot_m4 = torch.empty((4, self.shexp_dim), dtype=torch.bfloat16, device="cuda")
        self.sh_out_m4 = torch.empty((4, self.dim), dtype=torch.bfloat16, device="cuda")
        self.logits_m4 = torch.empty((4, self.lm_head_fp8.shape[0]), dtype=torch.bfloat16, device="cuda")

        self.graph_solo = None
        self.graph_draft = None
        self.graph_m4 = None

        free_mb, total_mb = [x // (1024 * 1024) for x in torch.cuda.mem_get_info()]
        print(f"Loaded MoE runtime in {time.time() - t0:.2f}s | CUDA free: {free_mb}/{total_mb} MB")

    def _shexp_m1(self, ld):
        if ld["shexp_is_fp8"]:
            fp8_attn_matvec_kernel[(self.shexp_dim,)](ld["ffn_gate_shexp_fp8"], ld["ffn_gate_shexp_sc"], self.x_norm, self.sh_gate, self.shexp_dim, self.dim, BLOCK_K=256)
            fp8_attn_matvec_kernel[(self.shexp_dim,)](ld["ffn_up_shexp_fp8"], ld["ffn_up_shexp_sc"], self.x_norm, self.sh_up, self.shexp_dim, self.dim, BLOCK_K=256)
            sh_act = F.silu(self.sh_gate) * self.sh_up
            fp8_attn_matvec_kernel[(self.dim,)](ld["ffn_down_shexp_fp8"], ld["ffn_down_shexp_sc"], sh_act, self.sh_out, self.dim, self.shexp_dim, BLOCK_K=256)
        else:
            for sh_key, xr, ones, out in (
                ("ffn_gate_shexp", self.x_rot, self.ones_dim, self.sh_gate),
                ("ffn_up_shexp", self.x_rot, self.ones_dim, self.sh_up),
            ):
                c = ld[sh_key]
                rvq_g8_packed_v2_kernel[(self.shexp_dim,)](
                    c["packed"], c["tl"][0], c["th"][0], c["tl"][1], c["th"][1], c["tl"][2], c["th"][2], c["tl"][3], c["th"][3],
                    c["rblk"], xr.view(torch.int64), ones.view(torch.int64), out, self.shexp_dim, self.dim, STAGES=4, BLOCK_V8=256
                )
            sh_act = F.silu(self.sh_gate) * self.sh_up
            fwht128_bf16_kernel[(self.shexp_dim // 128,)](sh_act, self.sh_inter_rot)
            c = ld["ffn_down_shexp"]
            rvq_g8_packed_v2_kernel[(self.dim,)](
                c["packed"], c["tl"][0], c["th"][0], c["tl"][1], c["th"][1], c["tl"][2], c["th"][2], c["tl"][3], c["th"][3],
                c["rblk"], self.sh_inter_rot.view(torch.int64), self.ones_shexp.view(torch.int64), self.sh_out, self.dim, self.shexp_dim, STAGES=4, BLOCK_V8=256
            )

    def _shexp_m4(self, ld):
        if ld["shexp_is_fp8"]:
            fp8_attn_m4_kernel[(self.shexp_dim,)](ld["ffn_gate_shexp_fp8"], ld["ffn_gate_shexp_sc"], self.x_norm_m4, self.sh_gate_m4, self.shexp_dim, self.dim, BLOCK_K=256)
            fp8_attn_m4_kernel[(self.shexp_dim,)](ld["ffn_up_shexp_fp8"], ld["ffn_up_shexp_sc"], self.x_norm_m4, self.sh_up_m4, self.shexp_dim, self.dim, BLOCK_K=256)
            self.sh_inter_m4.copy_(F.silu(self.sh_gate_m4) * self.sh_up_m4)
            fp8_attn_m4_kernel[(self.dim,)](ld["ffn_down_shexp_fp8"], ld["ffn_down_shexp_sc"], self.sh_inter_m4, self.sh_out_m4, self.dim, self.shexp_dim, BLOCK_K=256)
        else:
            for sh_key, out in (("ffn_gate_shexp", self.sh_gate_m4), ("ffn_up_shexp", self.sh_up_m4)):
                c = ld[sh_key]
                rvq_g8_m4_kernel[(self.shexp_dim,)](
                    c["packed"], c["tl"][0], c["th"][0], c["tl"][1], c["th"][1], c["tl"][2], c["th"][2], c["tl"][3], c["th"][3],
                    c["rblk"], self.x_rot_m4, out, self.shexp_dim, self.dim, STAGES=4, BLOCK_V8=256
                )
            self.sh_inter_m4.copy_(F.silu(self.sh_gate_m4) * self.sh_up_m4)
            fwht128_bf16_kernel[(4 * (self.shexp_dim // 128),)](self.sh_inter_m4.view(-1), self.sh_inter_rot_m4.view(-1))
            c = ld["ffn_down_shexp"]
            rvq_g8_m4_kernel[(self.dim,)](
                c["packed"], c["tl"][0], c["th"][0], c["tl"][1], c["th"][1], c["tl"][2], c["th"][2], c["tl"][3], c["th"][3],
                c["rblk"], self.sh_inter_rot_m4, self.sh_out_m4, self.dim, self.shexp_dim, STAGES=4, BLOCK_V8=256
            )

    def _forward_m1(self, use_routed: bool = True):
        for l, ld in enumerate(self.layers):
            x_f = self.x.float()
            rms = torch.rsqrt(torch.mean(x_f * x_f) + self.rms_eps)
            self.x_norm.copy_((x_f * rms * ld["attn_norm"]).to(torch.bfloat16))

            fp8_attn_matvec_kernel[(self.dim,)](ld["attn_q_fp8"], ld["attn_q_sc"], self.x_norm, self.q, self.dim, self.dim, BLOCK_K=256)
            fp8_attn_matvec_kernel[(self.dim,)](ld["attn_k_fp8"], ld["attn_k_sc"], self.x_norm, self.k, self.dim, self.dim, BLOCK_K=256)
            fp8_attn_matvec_kernel[(self.dim,)](ld["attn_v_fp8"], ld["attn_v_sc"], self.x_norm, self.v, self.dim, self.dim, BLOCK_K=256)
            if "attn_q_bias" in ld: self.q.add_(ld["attn_q_bias"])
            if "attn_k_bias" in ld: self.k.add_(ld["attn_k_bias"])
            if "attn_v_bias" in ld: self.v.add_(ld["attn_v_bias"])

            apply_rope_mha_kernel[(self.n_heads, 1)](self.q, self.k, self.pos_t, self.cos_tab, self.sin_tab, n_heads=self.n_heads, head_dim=self.head_dim, HALF=self.head_dim // 2)
            kv_write_mha_fp8_kernel[(1,)](self.k, self.v, self.k_cache[l], self.v_cache[l], self.pos_t, kv_stride_pos=self.dim, dim=self.dim)
            mha_sdpa_fp8_kernel[(self.n_heads, 1)](self.q, self.k_cache[l], self.v_cache[l], self.attn_out, self.pos_t, n_heads=self.n_heads, head_dim=self.head_dim, max_seq=self.max_seq, BLOCK_T=64)

            fp8_attn_matvec_kernel[(self.dim,)](ld["attn_output_fp8"], ld["attn_output_sc"], self.attn_out, self.o_out, self.dim, self.dim, BLOCK_K=256)
            self.x.add_(self.o_out)

            xf2 = self.x.float()
            rms2 = torch.rsqrt(torch.mean(xf2 * xf2) + self.rms_eps)
            self.x_norm.copy_((xf2 * rms2 * ld["ffn_norm"]).to(torch.bfloat16))
            fwht128_bf16_kernel[(self.dim // 128,)](self.x_norm, self.x_rot)

            if use_routed:
                torch.mv(ld["router"].float(), self.x_norm.float(), out=self.router_logits)
                probs = F.softmax(self.router_logits, dim=-1)
                tw, ti = torch.topk(probs, self.top_k, dim=-1)
                self.topk_idx.copy_(ti.to(torch.int32))
                self.topk_w.copy_(tw)

                ge, ue, de = ld["ffn_gate_exps"], ld["ffn_up_exps"], ld["ffn_down_exps"]
                rvq_g8_moe_gate_up_silu_split_kernel[(self.moe_dim, self.top_k)](
                    self.topk_idx, self.topk_w, ld["hot_map"],
                    ge["pk12"], ge["pk3"], ge["tl"][0], ge["th"][0], ge["tl"][1], ge["th"][1], ge["tl"][2], ge["th"][2], ge["rblk"],
                    ue["pk12"], ue["pk3"], ue["tl"][0], ue["th"][0], ue["tl"][1], ue["th"][1], ue["tl"][2], ue["th"][2], ue["rblk"],
                    self.x_rot, self.moe_inter,
                    self.moe_dim * (self.dim // 8), self.moe_dim * (self.dim // 128), self.moe_dim, self.dim, M_STRIDE=4, W_THRESH=self.dyn_thresh, BLOCK_V8=256,
                )
                fwht128_bf16_kernel[(self.top_k * (self.moe_dim // 128),)](self.moe_inter.view(-1), self.moe_inter_rot.view(-1))
                rvq_g8_moe_down_weighted_split_kernel[(triton.cdiv(self.dim, 8), 1)](
                    self.topk_idx, self.topk_w, ld["hot_map"],
                    de["pk12"], de["pk3"], de["tl"][0], de["th"][0], de["tl"][1], de["th"][1], de["tl"][2], de["th"][2], de["rblk"],
                    self.moe_inter_rot, self.moe_out,
                    self.dim * (self.moe_dim // 8), self.dim * (self.moe_dim // 128), self.dim, self.moe_dim, W_THRESH=self.dyn_thresh, BLOCK_N=8, BLOCK_V8=64,
                )
                self.x.add_(self.moe_out)

            self._shexp_m1(ld)
            sh_sc = torch.sigmoid(torch.dot(ld["ffn_gate_inp_shexp"], self.x_norm.float())).to(torch.bfloat16)
            self.x.add_(self.sh_out * sh_sc)

        x_f = self.x.float()
        rms = torch.rsqrt(torch.mean(x_f * x_f) + self.rms_eps)
        self.x_norm.copy_((x_f * rms * self.output_norm).to(torch.bfloat16))
        fp8_attn_matvec_kernel[(self.lm_head_fp8.shape[0],)](self.lm_head_fp8, self.lm_head_sc, self.x_norm, self.logits, self.lm_head_fp8.shape[0], self.dim, BLOCK_K=256)

    def _forward_m4(self):
        for l, ld in enumerate(self.layers):
            xf = self.x_m4.float()
            rms = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + self.rms_eps)
            self.x_norm_m4.copy_((xf * rms * ld["attn_norm"].unsqueeze(0)).to(torch.bfloat16))

            fp8_attn_m4_kernel[(self.dim,)](ld["attn_q_fp8"], ld["attn_q_sc"], self.x_norm_m4, self.q_m4, self.dim, self.dim, BLOCK_K=256)
            fp8_attn_m4_kernel[(self.dim,)](ld["attn_k_fp8"], ld["attn_k_sc"], self.x_norm_m4, self.k_m4, self.dim, self.dim, BLOCK_K=256)
            fp8_attn_m4_kernel[(self.dim,)](ld["attn_v_fp8"], ld["attn_v_sc"], self.x_norm_m4, self.v_m4, self.dim, self.dim, BLOCK_K=256)
            if "attn_q_bias" in ld: self.q_m4.add_(ld["attn_q_bias"].unsqueeze(0))
            if "attn_k_bias" in ld: self.k_m4.add_(ld["attn_k_bias"].unsqueeze(0))
            if "attn_v_bias" in ld: self.v_m4.add_(ld["attn_v_bias"].unsqueeze(0))

            apply_rope_mha_kernel[(self.n_heads, 4)](self.q_m4, self.k_m4, self.pos_t, self.cos_tab, self.sin_tab, n_heads=self.n_heads, head_dim=self.head_dim, HALF=self.head_dim // 2)
            kv_write_mha_fp8_kernel[(4,)](self.k_m4, self.v_m4, self.k_cache[l], self.v_cache[l], self.pos_t, kv_stride_pos=self.dim, dim=self.dim)
            mha_sdpa_fp8_kernel[(self.n_heads, 4)](self.q_m4, self.k_cache[l], self.v_cache[l], self.attn_out_m4, self.pos_t, n_heads=self.n_heads, head_dim=self.head_dim, max_seq=self.max_seq, BLOCK_T=64)

            fp8_attn_m4_kernel[(self.dim,)](ld["attn_output_fp8"], ld["attn_output_sc"], self.attn_out_m4, self.o_out_m4, self.dim, self.dim, BLOCK_K=256)
            self.x_m4.add_(self.o_out_m4)

            xf2 = self.x_m4.float()
            rms2 = torch.rsqrt(torch.mean(xf2 * xf2, dim=-1, keepdim=True) + self.rms_eps)
            self.x_norm_m4.copy_((xf2 * rms2 * ld["ffn_norm"].unsqueeze(0)).to(torch.bfloat16))
            fwht128_bf16_kernel[(4 * (self.dim // 128),)](self.x_norm_m4.view(-1), self.x_rot_m4.view(-1))

            torch.mm(self.x_norm_m4.float(), ld["router"].float().t(), out=self.router_m4)
            probs = F.softmax(self.router_m4, dim=-1)
            tw, ti = torch.topk(probs, self.top_k, dim=-1)
            self.topk_idx_m4.copy_(ti.to(torch.int32))
            self.topk_w_m4.copy_(tw)

            ge, ue, de = ld["ffn_gate_exps"], ld["ffn_up_exps"], ld["ffn_down_exps"]
            rvq_g8_moe_gate_up_silu_split_kernel[(self.moe_dim, 4 * self.top_k)](
                self.topk_idx_m4, self.topk_w_m4, ld["hot_map"],
                ge["pk12"], ge["pk3"], ge["tl"][0], ge["th"][0], ge["tl"][1], ge["th"][1], ge["tl"][2], ge["th"][2], ge["rblk"],
                ue["pk12"], ue["pk3"], ue["tl"][0], ue["th"][0], ue["tl"][1], ue["th"][1], ue["tl"][2], ue["th"][2], ue["rblk"],
                self.x_rot_m4, self.moe_inter_m4,
                self.moe_dim * (self.dim // 8), self.moe_dim * (self.dim // 128), self.moe_dim, self.dim, M_STRIDE=4, W_THRESH=self.dyn_thresh, BLOCK_V8=256,
            )
            fwht128_bf16_kernel[(4 * self.top_k * (self.moe_dim // 128),)](self.moe_inter_m4.view(-1), self.moe_inter_rot_m4.view(-1))
            rvq_g8_moe_down_weighted_split_kernel[(triton.cdiv(self.dim, 8), 4)](
                self.topk_idx_m4, self.topk_w_m4, ld["hot_map"],
                de["pk12"], de["pk3"], de["tl"][0], de["th"][0], de["tl"][1], de["th"][1], de["tl"][2], de["th"][2], de["rblk"],
                self.moe_inter_rot_m4, self.moe_out_m4,
                self.dim * (self.moe_dim // 8), self.dim * (self.moe_dim // 128), self.dim, self.moe_dim, W_THRESH=self.dyn_thresh, BLOCK_N=8, BLOCK_V8=64,
            )

            self._shexp_m4(ld)
            sh_sc = torch.sigmoid(torch.mv(self.x_norm_m4.float(), ld["ffn_gate_inp_shexp"])).to(torch.bfloat16).unsqueeze(1)
            self.x_m4.add_(self.moe_out_m4)
            self.x_m4.add_(self.sh_out_m4 * sh_sc)

        xf = self.x_m4.float()
        rms = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + self.rms_eps)
        self.x_norm_m4.copy_((xf * rms * self.output_norm.unsqueeze(0)).to(torch.bfloat16))
        fp8_attn_m4_kernel[(self.lm_head_fp8.shape[0],)](self.lm_head_fp8, self.lm_head_sc, self.x_norm_m4, self.logits_m4, self.lm_head_fp8.shape[0], self.dim, BLOCK_K=256)

    def ensure_graphs(self):
        if self.graph_solo is not None:
            return
        self.pos_t.fill_(0)
        self.x.copy_(self.token_embd[151644].cuda())
        self.x_m4.copy_(self.token_embd[torch.tensor([151644] * 4)].cuda())
        for _ in range(2):
            self._forward_m1(use_routed=True)
            self._forward_m1(use_routed=False)
            self._forward_m4()
        torch.cuda.synchronize()

        self.graph_solo = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_solo):
            self._forward_m1(use_routed=True)

        self.graph_draft = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_draft):
            self._forward_m1(use_routed=False)

        self.graph_m4 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_m4):
            self._forward_m4()
        torch.cuda.synchronize()
        free_mb, total_mb = [x // (1024 * 1024) for x in torch.cuda.mem_get_info()]
        print(f"CUDAGraphs captured (solo, draft, m4) | CUDA free: {free_mb}/{total_mb} MB")

    def recapture_solo_graph(self, dyn_thresh: float):
        self.dyn_thresh = dyn_thresh
        self.pos_t.fill_(0)
        self.x.copy_(self.token_embd[151644].cuda())
        for _ in range(2):
            self._forward_m1(use_routed=True)
        torch.cuda.synchronize()
        self.graph_solo = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_solo):
            self._forward_m1(use_routed=True)
        torch.cuda.synchronize()

    def step_solo(self, token_id: int, pos: int, count_experts: bool = False) -> int:
        self.ensure_graphs()
        self.x.copy_(self.token_embd[token_id].cuda())
        self.pos_t.fill_(pos)
        self.graph_solo.replay()
        if count_experts:
            for l in range(self.n_layers):
                pass
        return int(torch.argmax(self.logits).item())

    def profile_experts_step(self, token_id: int, pos: int) -> int:
        self.x.copy_(self.token_embd[token_id].cuda())
        self.pos_t.fill_(pos)
        for l, ld in enumerate(self.layers):
            x_f = self.x.float()
            rms = torch.rsqrt(torch.mean(x_f * x_f) + self.rms_eps)
            self.x_norm.copy_((x_f * rms * ld["attn_norm"]).to(torch.bfloat16))
            fp8_attn_matvec_kernel[(self.dim,)](ld["attn_q_fp8"], ld["attn_q_sc"], self.x_norm, self.q, self.dim, self.dim, BLOCK_K=256)
            fp8_attn_matvec_kernel[(self.dim,)](ld["attn_k_fp8"], ld["attn_k_sc"], self.x_norm, self.k, self.dim, self.dim, BLOCK_K=256)
            fp8_attn_matvec_kernel[(self.dim,)](ld["attn_v_fp8"], ld["attn_v_sc"], self.x_norm, self.v, self.dim, self.dim, BLOCK_K=256)
            if "attn_q_bias" in ld: self.q.add_(ld["attn_q_bias"])
            if "attn_k_bias" in ld: self.k.add_(ld["attn_k_bias"])
            if "attn_v_bias" in ld: self.v.add_(ld["attn_v_bias"])
            apply_rope_mha_kernel[(self.n_heads, 1)](self.q, self.k, self.pos_t, self.cos_tab, self.sin_tab, n_heads=self.n_heads, head_dim=self.head_dim, HALF=self.head_dim // 2)
            kv_write_mha_fp8_kernel[(1,)](self.k, self.v, self.k_cache[l], self.v_cache[l], self.pos_t, kv_stride_pos=self.dim, dim=self.dim)
            mha_sdpa_fp8_kernel[(self.n_heads, 1)](self.q, self.k_cache[l], self.v_cache[l], self.attn_out, self.pos_t, n_heads=self.n_heads, head_dim=self.head_dim, max_seq=self.max_seq, BLOCK_T=64)
            fp8_attn_matvec_kernel[(self.dim,)](ld["attn_output_fp8"], ld["attn_output_sc"], self.attn_out, self.o_out, self.dim, self.dim, BLOCK_K=256)
            self.x.add_(self.o_out)
            xf2 = self.x.float()
            rms2 = torch.rsqrt(torch.mean(xf2 * xf2) + self.rms_eps)
            self.x_norm.copy_((xf2 * rms2 * ld["ffn_norm"]).to(torch.bfloat16))
            fwht128_bf16_kernel[(self.dim // 128,)](self.x_norm, self.x_rot)
            torch.mv(ld["router"].float(), self.x_norm.float(), out=self.router_logits)
            probs = F.softmax(self.router_logits, dim=-1)
            tw, ti = torch.topk(probs, self.top_k, dim=-1)
            self.expert_counts[l].index_add_(0, ti, torch.ones_like(ti, dtype=torch.int64))
            self.topk_idx.copy_(ti.to(torch.int32))
            self.topk_w.copy_(tw)
            ge, ue, de = ld["ffn_gate_exps"], ld["ffn_up_exps"], ld["ffn_down_exps"]
            rvq_g8_moe_gate_up_silu_split_kernel[(self.moe_dim, self.top_k)](
                self.topk_idx, self.topk_w, ld["hot_map"],
                ge["pk12"], ge["pk3"], ge["tl"][0], ge["th"][0], ge["tl"][1], ge["th"][1], ge["tl"][2], ge["th"][2], ge["rblk"],
                ue["pk12"], ue["pk3"], ue["tl"][0], ue["th"][0], ue["tl"][1], ue["th"][1], ue["tl"][2], ue["th"][2], ue["rblk"],
                self.x_rot, self.moe_inter,
                self.moe_dim * (self.dim // 8), self.moe_dim * (self.dim // 128), self.moe_dim, self.dim, M_STRIDE=4, W_THRESH=0.0, BLOCK_V8=256,
            )
            fwht128_bf16_kernel[(self.top_k * (self.moe_dim // 128),)](self.moe_inter.view(-1), self.moe_inter_rot.view(-1))
            rvq_g8_moe_down_weighted_split_kernel[(triton.cdiv(self.dim, 8), 1)](
                self.topk_idx, self.topk_w, ld["hot_map"],
                de["pk12"], de["pk3"], de["tl"][0], de["th"][0], de["tl"][1], de["th"][1], de["tl"][2], de["th"][2], de["rblk"],
                self.moe_inter_rot, self.moe_out,
                self.dim * (self.moe_dim // 8), self.dim * (self.moe_dim // 128), self.dim, self.moe_dim, W_THRESH=0.0, BLOCK_N=8, BLOCK_V8=64,
            )
            self.x.add_(self.moe_out)
            self._shexp_m1(ld)
            sh_sc = torch.sigmoid(torch.dot(ld["ffn_gate_inp_shexp"], self.x_norm.float())).to(torch.bfloat16)
            self.x.add_(self.sh_out * sh_sc)
        x_f = self.x.float()
        rms = torch.rsqrt(torch.mean(x_f * x_f) + self.rms_eps)
        self.x_norm.copy_((x_f * rms * self.output_norm).to(torch.bfloat16))
        fp8_attn_matvec_kernel[(self.lm_head_fp8.shape[0],)](self.lm_head_fp8, self.lm_head_sc, self.x_norm, self.logits, self.lm_head_fp8.shape[0], self.dim, BLOCK_K=256)
        return int(torch.argmax(self.logits).item())

    def generate_solo(self, tok: GGUFBPE, prompt: str, max_new: int = 80, use_routed: bool = True):
        self.ensure_graphs()
        full_prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        ids = tok.encode(full_prompt)
        graph = self.graph_solo if use_routed else self.graph_draft

        t_pf0 = time.perf_counter()
        for pos, tid in enumerate(ids):
            self.x.copy_(self.token_embd[tid].cuda())
            self.pos_t.fill_(pos)
            graph.replay()
        next_tok = int(torch.argmax(self.logits).item())
        torch.cuda.synchronize()
        pf_s = time.perf_counter() - t_pf0

        gen = [next_tok]
        cur_pos = len(ids)
        t_dec0 = time.perf_counter()
        for _ in range(max_new - 1):
            if next_tok in (151643, 151645) or cur_pos >= self.max_seq - 1:
                break
            self.x.copy_(self.token_embd[next_tok].cuda())
            self.pos_t.fill_(cur_pos)
            graph.replay()
            next_tok = int(torch.argmax(self.logits).item())
            cur_pos += 1
            gen.append(next_tok)
        torch.cuda.synchronize()
        dec_s = max(time.perf_counter() - t_dec0, 1e-6)
        tok_s = len(gen) / dec_s
        text = tok.decode([t for t in gen if t not in (151643, 151645)])
        return text, tok_s, pf_s, gen

    def generate_self_spec(self, tok: GGUFBPE, prompt: str, max_new: int = 80, K: int = 3, ee_thresh: float = 0.0):
        self.ensure_graphs()
        full_prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        ids = tok.encode(full_prompt)

        # Prefill using Top-4 Solo M=4 chunks where possible, then solo remainder
        cur_pos = 0
        while cur_pos + 4 <= len(ids) - 1:
            self.x_m4.copy_(self.token_embd[torch.tensor(ids[cur_pos:cur_pos + 4], dtype=torch.long)].cuda())
            self.pos_t.fill_(cur_pos)
            self.graph_m4.replay()
            cur_pos += 4
        while cur_pos < len(ids):
            self.x.copy_(self.token_embd[ids[cur_pos]].cuda())
            self.pos_t.fill_(cur_pos)
            self.graph_solo.replay()
            cur_pos += 1
        cur_tok = int(torch.argmax(self.logits).item())

        gen = [cur_tok]
        prop, acc, cycles = 0, 0, 0
        torch.cuda.synchronize()
        t_dec0 = time.perf_counter()

        while len(gen) < max_new and cur_pos + 4 < self.max_seq:
            if cur_tok in (151643, 151645):
                break
            draft_toks = []
            d_t, d_p = cur_tok, cur_pos
            for _ in range(K):
                self.x.copy_(self.token_embd[d_t].cuda())
                self.pos_t.fill_(d_p)
                self.graph_draft.replay()
                if ee_thresh > 0.0:
                    probs = F.softmax(self.logits.float(), dim=-1)
                    max_p, d_idx = torch.max(probs, dim=-1)
                    d_t = int(d_idx.item())
                    draft_toks.append(d_t)
                    d_p += 1
                    if float(max_p.item()) < ee_thresh:
                        break
                else:
                    d_t = int(torch.argmax(self.logits).item())
                    draft_toks.append(d_t)
                    d_p += 1

            k_act = len(draft_toks)
            seq_in = [cur_tok] + draft_toks + [0] * (3 - k_act)
            self.x_m4.copy_(self.token_embd[torch.tensor(seq_in, dtype=torch.long)].cuda())
            self.pos_t.fill_(cur_pos)
            self.graph_m4.replay()
            tp = torch.argmax(self.logits_m4, dim=-1).tolist()
            cycles += 1

            na = 0
            for j in range(k_act):
                if tp[j] == draft_toks[j]:
                    na += 1
                    gen.append(draft_toks[j])
                else:
                    gen.append(int(tp[j]))
                    break
            else:
                gen.append(int(tp[k_act]))

            prop += k_act
            acc += na
            cur_pos += na + 1
            cur_tok = gen[-1]

        torch.cuda.synchronize()
        dec_s = max(time.perf_counter() - t_dec0, 1e-6)
        tok_s = len(gen) / dec_s
        text = tok.decode([t for t in gen if t not in (151643, 151645)])
        alpha = 100.0 * acc / max(prop, 1)
        return text, tok_s, alpha, acc, prop, cycles


# ---------------------------------------------------------------------------
# Convert Uniform & Asymmetric (20 Hot L3 + 40 Cold L2* + Shared FP8)
# ---------------------------------------------------------------------------
def convert_moe_to_hpkia(gguf_path: str, out_path: str):
    t0 = time.time()
    print(f"Converting {gguf_path} -> {out_path}")
    meta, t_infos, data_off = parse_gguf_header_only(gguf_path)
    n_layers = int(meta["qwen2moe.block_count"])
    h128 = make_hadamard_matrix(128).cuda().float()

    payload = {
        "meta": {k: v for k, v in meta.items() if "tokenizer" not in k and "merges" not in k},
        "layers": [],
    }
    with open(gguf_path, "rb") as gf:
        payload["token_embd"] = load_tensor_2d_any(gf, data_off, t_infos["token_embd.weight"], to_cuda=True).cpu()
        payload["output_norm"] = load_tensor_2d_any(gf, data_off, t_infos["output_norm.weight"], to_cuda=True).float().cpu()
        lm_w = load_tensor_2d_any(gf, data_off, t_infos["output.weight"], to_cuda=True)
        lm_fp8, lm_sc = quantize_attn_fp8(lm_w)
        payload["lm_head_fp8"] = lm_fp8.cpu()
        payload["lm_head_sc"] = lm_sc.cpu()
        del lm_w, lm_fp8, lm_sc

        for l in range(n_layers):
            tl0 = time.time()
            ld = {}
            for k_norm in ("attn_norm.weight", "ffn_norm.weight", "ffn_gate_inp_shexp.weight"):
                ld[k_norm.replace(".weight", "")] = load_tensor_2d_any(gf, data_off, t_infos[f"blk.{l}.{k_norm}"], to_cuda=True).float().cpu()
            ld["router"] = load_tensor_2d_any(gf, data_off, t_infos[f"blk.{l}.ffn_gate_inp.weight"], to_cuda=True).to(torch.bfloat16).view(int(meta["qwen2moe.expert_count"]), int(meta["qwen2moe.embedding_length"])).cpu()
            for proj in ("attn_q", "attn_k", "attn_v", "attn_output"):
                w = load_tensor_2d_any(gf, data_off, t_infos[f"blk.{l}.{proj}.weight"], to_cuda=True)
                w_fp8, w_sc = quantize_attn_fp8(w)
                ld[f"{proj}_fp8"] = w_fp8.cpu()
                ld[f"{proj}_sc"] = w_sc.cpu()
                del w, w_fp8, w_sc
                if f"blk.{l}.{proj}.bias" in t_infos:
                    ld[f"{proj}_bias"] = load_tensor_2d_any(gf, data_off, t_infos[f"blk.{l}.{proj}.bias"], to_cuda=True).to(torch.bfloat16).cpu()
            for sh in ("ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"):
                w = load_tensor_2d_any(gf, data_off, t_infos[f"blk.{l}.{sh}.weight"], to_cuda=True)
                comp = compress_3d_experts_g8(w.unsqueeze(0), h128, stages=4)
                ld[sh] = {"packed": comp["packed"].squeeze(0).cpu(), "cb": comp["cb"].cpu(), "rblk": comp["rblk"].squeeze(0).cpu()}
                del w, comp
            for ex in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
                w3d = load_3d_experts_bf16(gf, data_off, t_infos[f"blk.{l}.{ex}.weight"])
                comp = compress_3d_experts_g8(w3d, h128, stages=3)
                ld[ex] = {k: v.cpu() for k, v in comp.items()}
                del w3d, comp
            payload["layers"].append(ld)
            torch.cuda.empty_cache()
            print(f"  Layer {l:2d}/{n_layers} packed in {time.time() - tl0:.2f}s")

    torch.save(payload, out_path)
    print(f"Saved {out_path} ({os.path.getsize(out_path)/(1024**3):.2f} GB) in {time.time()-t0:.1f}s")


def make_asymmetric_hpkia(src_hpkia: str, gguf_path: str, out_asym: str, n_hot: int = 20):
    t0 = time.time()
    print(f"\nBuilding Asymmetric MoE ({n_hot} Hot L3 + {60-n_hot} Cold L2* + Shared Expert FP8) ...")
    meta, t_infos, data_off = parse_gguf_header_only(gguf_path)
    tok = GGUFBPE(meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.merges"])

    # 1. Profile routing frequencies on diverse prompts
    rt = QwenMoERuntime(src_hpkia, max_seq=512)
    cal_prompts = [
        "Write a Python function using dynamic programming to solve the 0/1 knapsack problem.",
        "Explain how attention heads, key-value caching, and Mixture-of-Experts routing work together.",
        "Solve carefully: If a train travels at 85 km/h for 2.4 hours and then 60 km/h for 1.5 hours, what is the average speed?",
        "Implement a lock-free ring buffer in C++ with acquire-release memory ordering.",
    ]
    rt.expert_counts.zero_()
    for p in cal_prompts:
        ids = tok.encode(f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n")
        for pos, tid in enumerate(ids[:96]):
            _ = rt.profile_experts_step(tid, pos)
    counts = rt.expert_counts.cpu()  # [24, 60]
    hot_cov = []
    for l in range(rt.n_layers):
        vals, _ = torch.sort(counts[l], descending=True)
        hot_cov.append(float(vals[:n_hot].sum().item()) / max(float(vals.sum().item()), 1.0))
    print(f"  Calibration routing coverage in Top-{n_hot} experts: mean {100*np.mean(hot_cov):.1f}% (min {100*np.min(hot_cov):.1f}%, max {100*np.max(hot_cov):.1f}%)")
    del rt
    torch.cuda.empty_cache()

    # 2. Slice CPU payload + upgrade Shared Expert to FP8 directly from GGUF
    data = torch.load(src_hpkia, map_location="cpu", weights_only=False)
    with open(gguf_path, "rb") as gf:
        for l, ld in enumerate(data["layers"]):
            _, top_hot = torch.topk(counts[l], n_hot, largest=True)
            hot_list = top_hot.tolist()
            hot_map = torch.full((60,), -1, dtype=torch.int32)
            for slot, eid in enumerate(hot_list):
                hot_map[eid] = slot
            ld["hot_map"] = hot_map
            hot_idx_t = torch.tensor(hot_list, dtype=torch.long)

            for ex in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
                c = ld[ex]
                pk = c.pop("packed")  # [60, N, K//8] int32
                c["pk12"] = (pk & 0xFFFF).to(torch.uint16).contiguous()
                c["pk3"] = ((pk[hot_idx_t] >> 16) & 0xFF).to(torch.uint8).contiguous()

            for sh in ("ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"):
                ld.pop(sh, None)
                w = load_tensor_2d_any(gf, data_off, t_infos[f"blk.{l}.{sh}.weight"], to_cuda=True)
                w_fp8, w_sc = quantize_attn_fp8(w)
                ld[f"{sh}_fp8"] = w_fp8.cpu()
                ld[f"{sh}_sc"] = w_sc.cpu()
                del w, w_fp8, w_sc

    torch.save(data, out_asym)
    print(f"Saved {out_asym} ({os.path.getsize(out_asym)/(1024**3):.2f} GB) in {time.time()-t0:.1f}s")


def run_benchmark(hpkia_path: str, gguf_path: str, max_new: int = 100, run_spec: bool = False):
    meta, _, _ = parse_gguf_header_only(gguf_path)
    tok = GGUFBPE(meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.merges"])
    rt = QwenMoERuntime(hpkia_path, max_seq=1024)
    rt.ensure_graphs()
    alloc_mb = torch.cuda.memory_allocated() / (1024 ** 2)
    free_mb = torch.cuda.mem_get_info()[0] / (1024 ** 2)
    print(f"\n[MEM] {os.path.basename(hpkia_path)}: allocated={alloc_mb:.1f} MB | CUDA free={free_mb:.0f} MB")

    # Measure raw M=1 vs M=4 latency
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(30):
        rt.graph_solo.replay()
    torch.cuda.synchronize()
    m1_ms = (time.perf_counter() - t0) * 1000.0 / 30.0

    t0 = time.perf_counter()
    for _ in range(30):
        rt.graph_m4.replay()
    torch.cuda.synchronize()
    m4_ms = (time.perf_counter() - t0) * 1000.0 / 30.0
    print(f"[GRAPH LATENCY] M=1={m1_ms:.2f} ms ({1000.0/m1_ms:.2f} tok/s) | M=4={m4_ms:.2f} ms (c={m4_ms/m1_ms:.2f}x)")

    prompts = [
        ("Code", "Write a Python function to compute the factorial of n recursively."),
        ("Math", "If a train travels at 85 km/h for 2.4 hours and then 60 km/h for 1.5 hours, what is the total distance and average speed? Show steps concisely."),
        ("Logic", "What comes next in the sequence 2, 6, 12, 20, 30, 42, and why?"),
        ("Explain", "Explain in two sentences why the sky is blue."),
    ]
    speeds = []
    for label, p in prompts:
        txt_solo, tps_solo, pf_s, _ = rt.generate_solo(tok, p, max_new=max_new, use_routed=True)
        speeds.append(tps_solo)
        print(f"\n=== [{label}] {os.path.basename(hpkia_path)} ===")
        print(f"  [Solo Top-4 M=1] {tps_solo:.2f} tok/s (prefill {pf_s:.2f}s)")
        print(f"  [Output]: {txt_solo.strip()}")
        if run_spec:
            txt_sp0, tps_sp0, a0, ac0, pr0, cy0 = rt.generate_self_spec(tok, p, max_new=max_new, K=3, ee_thresh=0.0)
            print(f"  [SelfSpec K=3]   {tps_sp0:.2f} tok/s | alpha={a0:.1f}% ({ac0}/{pr0}, {cy0} cycles)")
    print(f"\n[SUMMARY] {os.path.basename(hpkia_path)}: mean={sum(speeds)/len(speeds):.2f} tok/s | VRAM alloc={alloc_mb:.1f} MB | free={free_mb:.0f} MB")


def run_bench_dyn(hpkia_path: str, gguf_path: str, max_new: int = 100, dyn_thresh: float = 0.04):
    meta, _, _ = parse_gguf_header_only(gguf_path)
    tok = GGUFBPE(meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.merges"])
    rt = QwenMoERuntime(hpkia_path, max_seq=1024, dyn_thresh=-1.0)
    rt.ensure_graphs()

    prompts = [
        ("Code", "Write a Python function to compute the factorial of n recursively."),
        ("Math", "If a train travels at 85 km/h for 2.4 hours and then 60 km/h for 1.5 hours, what is the total distance and average speed? Show steps concisely."),
        ("Logic", "What comes next in the sequence 2, 6, 12, 20, 30, 42, and why?"),
        ("Explain", "Explain in two sentences why the sky is blue."),
    ]
    base_res = {}
    for label, p in prompts:
        txt, tps, _, gen = rt.generate_solo(tok, p, max_new=max_new, use_routed=True)
        base_res[label] = (txt, tps, gen)

    rt.recapture_solo_graph(dyn_thresh)
    dyn_res = {}
    for label, p in prompts:
        txt, tps, _, gen = rt.generate_solo(tok, p, max_new=max_new, use_routed=True)
        dyn_res[label] = (txt, tps, gen)

    # Measure fraction of pruned slots across prompts using topk weights
    print(f"\n=== [Dynamic Top-K Benchmark w_e < {dyn_thresh}] ({os.path.basename(hpkia_path)}) ===")
    sp0, sp1, exact_tok = [], [], []
    for label, _ in prompts:
        _, tps0, g0 = base_res[label]
        txt1, tps1, g1 = dyn_res[label]
        n_match = sum(1 for a, b in zip(g0, g1) if a == b)
        pct = 100.0 * n_match / max(len(g0), 1)
        sp0.append(tps0); sp1.append(tps1); exact_tok.append(pct)
        print(f"  [{label:7s}] base={tps0:.2f} tok/s -> dyn={tps1:.2f} tok/s ({tps1/tps0:.2f}x) | tok_match={n_match}/{len(g0)} ({pct:.1f}%)")
        if label in ("Code", "Logic"):
            print(f"    out: {txt1.strip()[:140]}")
    print(f"  [OVERALL] base={sum(sp0)/len(sp0):.2f} tok/s -> dyn={sum(sp1)/len(sp1):.2f} tok/s ({sum(sp1)/sum(sp0):.2f}x) | mean_tok_match={sum(exact_tok)/len(exact_tok):.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--convert", action="store_true")
    ap.add_argument("--make-asym", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--bench-dyn", action="store_true")
    ap.add_argument("--dyn-thresh", type=float, default=0.04)
    ap.add_argument("--use-asym", action="store_true")
    ap.add_argument("--run-spec", action="store_true")
    ap.add_argument("--gguf", default=DEFAULT_MOE_GGUF)
    ap.add_argument("--hpkia", default=DEFAULT_MOE_HPKIA)
    ap.add_argument("--asym-hpkia", default=DEFAULT_MOE_ASYM)
    ap.add_argument("--max-new", type=int, default=100)
    args = ap.parse_args()

    if args.convert:
        convert_moe_to_hpkia(args.gguf, args.hpkia)
    if args.make_asym:
        make_asymmetric_hpkia(args.hpkia, args.gguf, args.asym_hpkia, n_hot=20)
    target = args.asym_hpkia if ((args.make_asym or args.use_asym) and os.path.exists(args.asym_hpkia)) else args.hpkia
    if args.bench:
        run_benchmark(target, args.gguf, max_new=args.max_new, run_spec=args.run_spec)
    if args.bench_dyn:
        run_bench_dyn(target, args.gguf, max_new=args.max_new, dyn_thresh=args.dyn_thresh)


if __name__ == "__main__":
    main()
