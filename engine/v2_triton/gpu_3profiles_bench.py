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
import triton
import triton.language as tl

from gpu_fused_bench import MODEL_PATH, read_gguf_q4k_tensors, dequant_q4k_to_bf16_torch
from gpu_rvq_bench import gpu_kmeans, encode_vq_chunked
from gpu_rvq_fwht_bench import make_hadamard_matrix, apply_fwht_blocks
from gpu_cudagraph_fwht_bench import fwht128_bf16_kernel, bench_with_cudagraph
from gpu_local_scale_rvq_bench import build_local_scale_rvq
from gpu_compact_opt_bench import rvq_u64_sk_local128_bv128_evict_kernel
from gpu_high_impact_bench import (
    fp8_attn_matvec_kernel,
    rvq_u64_sk_local128_l3_bv128_kernel,
    rvq_fused_gate_up_silu_l2_kernel,
    quantize_attn_fp8,
)

CKPT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "profiles3_checkpoint.json")


@triton.jit
def rvq_fused_gate_up_silu_l3_kernel(
    G_Idx1, G_T1, G_Idx2, G_T2, G_Idx3, G_T3, G_Rblk, G_sk,
    U_Idx1, U_T1, U_Idx2, U_T2, U_Idx3, U_T3, U_Rblk, U_sk,
    x_rot_u64_ptr, out_bf16_ptr,
    rows, cols,
    BLOCK_V: tl.constexpr,
):
    """Fused Gate + Up + SiLU(gate)*up for L3 (ProbeTensor blk.0)."""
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
        gi3 = tl.load(G_Idx3 + gv, mask=mask, other=0).to(tl.int32)
        gp1 = tl.load(G_T1 + gi1, eviction_policy="evict_last").to(tl.uint64)
        gp2 = tl.load(G_T2 + gi2, eviction_policy="evict_last").to(tl.uint64)
        gp3 = tl.load(G_T3 + gi3, eviction_policy="evict_last").to(tl.uint64)
        gw0 = (gp1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + (gp2 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + (gp3 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        gw1 = ((gp1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((gp2 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((gp3 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        gw2 = ((gp1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((gp2 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((gp3 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        gw3 = ((gp1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((gp2 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((gp3 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        gr = tl.load(G_Rblk + b_base + q_idx, mask=b_mask, other=0.0).to(tl.float32)
        acc_g += tl.sum((gw0 * gx0 + gw1 * gx1 + gw2 * gx2 + gw3 * gx3) * gr)

        ps_u = tl.load(U_sk + v + v_offs, mask=mask, other=0).to(tl.uint64)
        ux0 = rx0 * (ps_u & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        ux1 = rx1 * ((ps_u >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        ux2 = rx2 * ((ps_u >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        ux3 = rx3 * ((ps_u >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        ui1 = tl.load(U_Idx1 + gv, mask=mask, other=0).to(tl.int32)
        ui2 = tl.load(U_Idx2 + gv, mask=mask, other=0).to(tl.int32)
        ui3 = tl.load(U_Idx3 + gv, mask=mask, other=0).to(tl.int32)
        up1 = tl.load(U_T1 + ui1, eviction_policy="evict_last").to(tl.uint64)
        up2 = tl.load(U_T2 + ui2, eviction_policy="evict_last").to(tl.uint64)
        up3 = tl.load(U_T3 + ui3, eviction_policy="evict_last").to(tl.uint64)
        uw0 = (up1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + (up2 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + (up3 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        uw1 = ((up1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((up2 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((up3 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        uw2 = ((up1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((up2 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((up3 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        uw3 = ((up1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((up2 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((up3 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        ur = tl.load(U_Rblk + b_base + q_idx, mask=b_mask, other=0.0).to(tl.float32)
        acc_u += tl.sum((uw0 * ux0 + uw1 * ux1 + uw2 * ux2 + uw3 * ux3) * ur)

    silu_g = acc_g * tl.sigmoid(acc_g)
    tl.store(out_bf16_ptr + row, (silu_g * acc_u).to(tl.bfloat16))


@triton.jit
def rvq_g8_sk_local128_kernel(
    Idx1_ptr, T1_lo_ptr, T1_hi_ptr,
    Idx2_ptr, T2_lo_ptr, T2_hi_ptr,
    Idx3_ptr, T3_lo_ptr, T3_hi_ptr,
    Rblk_ptr,
    x_rot_u64_ptr, sk_u64_ptr, y_ptr,
    rows, cols,
    STAGES: tl.constexpr,
    BLOCK_V8: tl.constexpr,  # 64 vectors of G=8 = 512 weights = 4 Local128 blocks
):
    """Ultra-Compact G=8 (2.125 or 3.125 bpw) kernel using 2x uint64 loads per table."""
    row = tl.program_id(0)
    if row >= rows:
        return

    acc = 0.0
    n_v8_per_row = cols // 8
    blks_per_row = cols // 128
    row_v8_base = row * n_v8_per_row
    row_blk_base = row * blks_per_row
    v8_offs = tl.arange(0, BLOCK_V8)
    q_idx = v8_offs >> 4  # 16 G=8 vectors per 128-weight Local128 block

    for v in range(0, n_v8_per_row, BLOCK_V8):
        gv = row_v8_base + v + v8_offs
        mask = (v + v8_offs) < n_v8_per_row

        # Load x_rot & sk in pairs of uint64 (even/odd 4-weight halves)
        x_base = (v + v8_offs) * 2
        px0 = tl.load(x_rot_u64_ptr + x_base + 0, mask=mask, other=0).to(tl.uint64)
        px1 = tl.load(x_rot_u64_ptr + x_base + 1, mask=mask, other=0).to(tl.uint64)
        ps0 = tl.load(sk_u64_ptr + x_base + 0, mask=mask, other=0).to(tl.uint64)
        ps1 = tl.load(sk_u64_ptr + x_base + 1, mask=mask, other=0).to(tl.uint64)

        x0 = (px0 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * (ps0 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x1 = ((px0 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((ps0 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x2 = ((px0 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((ps0 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x3 = ((px0 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((ps0 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x4 = (px1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * (ps1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x5 = ((px1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((ps1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x6 = ((px1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((ps1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x7 = ((px1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((ps1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        i1 = tl.load(Idx1_ptr + gv, mask=mask, other=0).to(tl.int32)
        i2 = tl.load(Idx2_ptr + gv, mask=mask, other=0).to(tl.int32)
        p1_lo = tl.load(T1_lo_ptr + i1, eviction_policy="evict_last").to(tl.uint64)
        p1_hi = tl.load(T1_hi_ptr + i1, eviction_policy="evict_last").to(tl.uint64)
        p2_lo = tl.load(T2_lo_ptr + i2, eviction_policy="evict_last").to(tl.uint64)
        p2_hi = tl.load(T2_hi_ptr + i2, eviction_policy="evict_last").to(tl.uint64)

        w0 = (p1_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + (p2_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w1 = ((p1_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((p2_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w2 = ((p1_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((p2_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w3 = ((p1_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((p2_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w4 = (p1_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + (p2_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w5 = ((p1_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((p2_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w6 = ((p1_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((p2_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w7 = ((p1_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((p2_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        if STAGES >= 3:
            i3 = tl.load(Idx3_ptr + gv, mask=mask, other=0).to(tl.int32)
            p3_lo = tl.load(T3_lo_ptr + i3, eviction_policy="evict_last").to(tl.uint64)
            p3_hi = tl.load(T3_hi_ptr + i3, eviction_policy="evict_last").to(tl.uint64)
            w0 += (p3_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w1 += ((p3_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w2 += ((p3_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w3 += ((p3_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w4 += (p3_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w5 += ((p3_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w6 += ((p3_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w7 += ((p3_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        b_base = row_blk_base + (v // 16)
        b_mask = (v // 16 + q_idx) < blks_per_row
        r_scale = tl.load(Rblk_ptr + b_base + q_idx, mask=b_mask, other=0.0).to(tl.float32)

        dot = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4 + w5 * x5 + w6 * x6 + w7 * x7
        acc += tl.sum(dot * r_scale)

    tl.store(y_ptr + row, acc)


@torch.no_grad()
def build_g8_rvq(bf16_layers, h_mat: torch.Tensor, stages: int):
    out = {}
    for name, rows, cols, w_bf16 in bf16_layers:
        if "attn_" in name:
            continue
        w_f32 = w_bf16.float()
        w_rot = apply_fwht_blocks(w_f32, h_mat)
        s_k = torch.sqrt((w_rot * w_rot).mean(dim=0)) + 1e-6
        w_col = w_rot / s_k.unsqueeze(0)
        w_blks = w_col.view(rows, cols // 128, 128)
        r_blk = torch.sqrt((w_blks * w_blks).mean(dim=2, keepdim=True)) + 1e-6
        residual = (w_blks / r_blk).view(-1, 8).clone()

        t_lo, t_hi, idxs = [], [], []
        for _ in range(stages):
            c = gpu_kmeans(residual, k=256, iters=10)
            idx = encode_vq_chunked(residual, c, chunk=32768)
            residual -= c[idx]
            cb = c.to(torch.bfloat16).contiguous()
            t_lo.append(cb[:, 0:4].contiguous().view(torch.int64).squeeze(-1).contiguous())
            t_hi.append(cb[:, 4:8].contiguous().view(torch.int64).squeeze(-1).contiguous())
            idxs.append(idx.to(torch.uint8).contiguous())

        out[name] = {
            "rows": rows, "cols": cols,
            "sk_u64": s_k.to(torch.bfloat16).contiguous().view(torch.int64),
            "r_blk": r_blk.squeeze(-1).to(torch.bfloat16).contiguous().view(-1),
            "t_lo": t_lo, "t_hi": t_hi, "idxs": idxs,
        }
    return out


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__} | Triton: {triton.__version__}", flush=True)
    raw_tensors = read_gguf_q4k_tensors(MODEL_PATH, max_tensors=24)
    bf16_layers = [(n, r, c, dequant_q4k_to_bf16_torch(raw, r, c)) for n, r, c, raw in raw_tensors]
    h128 = make_hadamard_matrix(128, device="cuda")

    print("Construindo G=4 (L2/L3), FP8 Attention e G=8 (L2/L3)...", flush=True)
    res_l2 = build_local_scale_rvq(bf16_layers, h128, b_row=128, stages=2)
    res_l3 = build_local_scale_rvq(bf16_layers, h128, b_row=128, stages=3)
    for l in res_l2["layers"]:
        if l["is_attn"]:
            l["fp8_w"], l["fp8_s"] = quantize_attn_fp8(l["w_bf16"])
    g8_l2 = build_g8_rvq(bf16_layers, h128, stages=2)
    g8_l3 = build_g8_rvq(bf16_layers, h128, stages=3)

    name_to_l2 = {l["name"]: l for l in res_l2["layers"]}
    name_to_l3 = {l["name"]: l for l in res_l3["layers"]}

    max_cols = max(c for _, _, c, _ in bf16_layers)
    max_rows = max(r for _, r, _, _ in bf16_layers)
    x_bf16 = (((torch.arange(max_cols, device="cuda") % 17) - 8).float() * 0.05).to(torch.bfloat16)
    x_rot_buf = torch.empty(max_cols, device="cuda", dtype=torch.bfloat16)
    x_rot_u64 = x_rot_buf.view(torch.int64)
    y_out = torch.empty(max_rows, device="cuda", dtype=torch.float32)
    silu_buf = torch.empty(max_rows, device="cuda", dtype=torch.bfloat16)
    y_cublas = torch.empty(max_rows, device="cuda", dtype=torch.bfloat16)
    y_refs = [torch.mv(w, x_bf16[:c]).float() for _, r, c, w in bf16_layers]

    ms_cublas = bench_with_cudagraph(
        lambda: [torch.mv(w, x_bf16[:c], out=y_cublas[:r]) for _, r, c, w in bf16_layers],
        iters=100,
    )
    print(f"Baseline cuBLAS BF16 (CUDAGraph): 328.50 MB | {ms_cublas:.3f} ms/pass\n", flush=True)

    ckpt = {}

    def eval_profile(key: str, label: str, attn_mode: str, mlp_mode: str):
        # mlp_mode: 'combo_4' (blk.0 L3, rest L2), 'g8_l3', 'g8_l2'
        vram_b = 0
        cos_l = []
        for idx_l, (name, r, c, _) in enumerate(bf16_layers):
            is_attn = ("attn_" in name)
            is_blk0 = name.startswith("blk.0.")
            if is_attn:
                if attn_mode == "fp8":
                    l2 = name_to_l2[name]
                    vram_b += l2["fp8_w"].numel() + l2["fp8_s"].numel() * 4
                    fp8_attn_matvec_kernel[(r,)](l2["fp8_w"], l2["fp8_s"], x_bf16[:c], y_out[:r], r, c, BLOCK_K=256)
                else:
                    src = name_to_l3[name]
                    vram_b += c * 2 + src["r_blk"].numel() * 2 + 3 * (256 * 4 * 2 + src["idxs"][0].numel())
                    fwht128_bf16_kernel[(c // 128,)](x_bf16[:c], x_rot_buf[:c])
                    rvq_u64_sk_local128_l3_bv128_kernel[(r,)](src["idxs"][0], src["t_u64s"][0], src["idxs"][1], src["t_u64s"][1], src["idxs"][2], src["t_u64s"][2], src["r_blk"], x_rot_u64[:c // 4], src["sk_u64"][:c // 4], y_out[:r], r, c, BLOCK_V=128)
            else:
                fwht128_bf16_kernel[(c // 128,)](x_bf16[:c], x_rot_buf[:c])
                if mlp_mode in ("g8_l3", "g8_l2"):
                    st = 3 if mlp_mode == "g8_l3" else 2
                    src = g8_l3[name] if st == 3 else g8_l2[name]
                    vram_b += c * 2 + src["r_blk"].numel() * 2 + st * (256 * 8 * 2 + src["idxs"][0].numel())
                    t3l = src["t_lo"][2] if st == 3 else src["t_lo"][0]
                    t3h = src["t_hi"][2] if st == 3 else src["t_hi"][0]
                    i3 = src["idxs"][2] if st == 3 else src["idxs"][0]
                    rvq_g8_sk_local128_kernel[(r,)](src["idxs"][0], src["t_lo"][0], src["t_hi"][0], src["idxs"][1], src["t_lo"][1], src["t_hi"][1], i3, t3l, t3h, src["r_blk"], x_rot_u64[:c // 4], src["sk_u64"][:c // 4], y_out[:r], r, c, STAGES=st, BLOCK_V8=64)
                else:
                    st = 3 if is_blk0 else 2
                    src = name_to_l3[name] if st == 3 else name_to_l2[name]
                    vram_b += c * 2 + src["r_blk"].numel() * 2 + st * (256 * 4 * 2 + src["idxs"][0].numel())
                    if st == 3:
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
                if is_attn and attn_mode == "fp8":
                    l2 = name_to_l2[name]
                    fp8_attn_matvec_kernel[(r,)](l2["fp8_w"], l2["fp8_s"], x_bf16[:c], y_out[:r], r, c, BLOCK_K=256)
                    continue
                if not is_attn and mlp_mode == "combo_4" and "ffn_up" in name and name.replace("ffn_up", "ffn_gate") in name_to_l2:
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

                if is_attn:
                    src = name_to_l3[name]
                    rvq_u64_sk_local128_l3_bv128_kernel[(r,)](src["idxs"][0], src["t_u64s"][0], src["idxs"][1], src["t_u64s"][1], src["idxs"][2], src["t_u64s"][2], src["r_blk"], x_rot_u64[:c // 4], src["sk_u64"][:c // 4], y_out[:r], r, c, BLOCK_V=128)
                elif mlp_mode == "combo_4":
                    up_name = name.replace("ffn_gate", "ffn_up") if "ffn_gate" in name else ""
                    if "ffn_gate" in name and up_name in name_to_l2:
                        if is_blk0:
                            lg, lu = name_to_l3[name], name_to_l3[up_name]
                            rvq_fused_gate_up_silu_l3_kernel[(r,)](
                                lg["idxs"][0], lg["t_u64s"][0], lg["idxs"][1], lg["t_u64s"][1], lg["idxs"][2], lg["t_u64s"][2], lg["r_blk"], lg["sk_u64"][:c // 4],
                                lu["idxs"][0], lu["t_u64s"][0], lu["idxs"][1], lu["t_u64s"][1], lu["idxs"][2], lu["t_u64s"][2], lu["r_blk"], lu["sk_u64"][:c // 4],
                                x_rot_u64[:c // 4], silu_buf[:r], r, c, BLOCK_V=128
                            )
                        else:
                            lg, lu = name_to_l2[name], name_to_l2[up_name]
                            rvq_fused_gate_up_silu_l2_kernel[(r,)](
                                lg["idxs"][0], lg["t_u64s"][0], lg["idxs"][1], lg["t_u64s"][1], lg["r_blk"], lg["sk_u64"][:c // 4],
                                lu["idxs"][0], lu["t_u64s"][0], lu["idxs"][1], lu["t_u64s"][1], lu["r_blk"], lu["sk_u64"][:c // 4],
                                x_rot_u64[:c // 4], silu_buf[:r], r, c, BLOCK_V=128
                            )
                    else:
                        src = name_to_l3[name] if is_blk0 else name_to_l2[name]
                        if is_blk0:
                            rvq_u64_sk_local128_l3_bv128_kernel[(r,)](src["idxs"][0], src["t_u64s"][0], src["idxs"][1], src["t_u64s"][1], src["idxs"][2], src["t_u64s"][2], src["r_blk"], x_rot_u64[:c // 4], src["sk_u64"][:c // 4], y_out[:r], r, c, BLOCK_V=128)
                        else:
                            rvq_u64_sk_local128_bv128_evict_kernel[(r,)](src["idxs"][0], src["t_u64s"][0], src["idxs"][1], src["t_u64s"][1], src["r_blk"], x_rot_u64[:c // 4], src["sk_u64"][:c // 4], y_out[:r], r, c, BLOCK_V=128)
                else:
                    st = 3 if mlp_mode == "g8_l3" else 2
                    src = g8_l3[name] if st == 3 else g8_l2[name]
                    t3l = src["t_lo"][2] if st == 3 else src["t_lo"][0]
                    t3h = src["t_hi"][2] if st == 3 else src["t_hi"][0]
                    i3 = src["idxs"][2] if st == 3 else src["idxs"][0]
                    rvq_g8_sk_local128_kernel[(r,)](src["idxs"][0], src["t_lo"][0], src["t_hi"][0], src["idxs"][1], src["t_lo"][1], src["t_hi"][1], i3, t3l, t3h, src["r_blk"], x_rot_u64[:c // 4], src["sk_u64"][:c // 4], y_out[:r], r, c, STAGES=st, BLOCK_V8=64)

        ms = bench_with_cudagraph(run_pass, iters=100)
        mb = vram_b / (1024 ** 2)
        pct = 100.0 * vram_b / res_l2["orig_bytes"]
        cos = sum(cos_l) / len(cos_l)
        ckpt[key] = {"label": label, "vram_mb": round(mb, 2), "pct": round(pct, 2), "cossim": round(cos, 6), "ms": round(ms, 3), "vs_cublas": round(ms_cublas / ms, 2)}
        with open(CKPT_PATH, "w", encoding="utf-8") as f:
            json.dump(ckpt, f, indent=2)
        print(f"[DONE] {label:48s} | {mb:6.2f} MB ({pct:5.2f}%) | CosSim {cos:.6f} | {ms:5.3f} ms ({ms_cublas/ms:.2f}x)", flush=True)

    eval_profile("p1_vel",    "Perfil 1: Combo Velocidade (Attn=L3 + Fused+Probe)", "rvq_l3", "combo_4")
    eval_profile("p2_fid",    "Perfil 2: Combo Fidelidade (Attn=FP8 + Fused+Probe)", "fp8",    "combo_4")
    eval_profile("p3_g8_l3",  "Perfil 3a: Ultra-Compacto 14B (Attn=FP8 + G=8 L3)",   "fp8",    "g8_l3")
    eval_profile("p3_g8_l2",  "Perfil 3b: Ultra-Compacto 14B (Attn=FP8 + G=8 L2)",   "fp8",    "g8_l2")


if __name__ == "__main__":
    main()
