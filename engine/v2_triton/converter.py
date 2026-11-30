# Copyright 2026 HPKIA Authors
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Original repository: https://github.com/thiag02011/HPKIA

"""HPKIA v2.0 Converter: GGUF / HF / Ollama -> Pure Binary `.hpkia` (Dense & MoE).

Implements RF-01 and RNF-04:
  - Supports local `.gguf`, `hf://repo_id/filename.gguf`, and `ollama://<model>`
  - Supports architectures `qwen2`, `qwen3` (`QK-Norm` without bias), and `qwen2moe`
  - Supports profiles `p1`, `p2`, `p3a`, `p3b`, `p3b_plus`, `p3c`, and `moe_asym`
  - Pure binary `HPKIA` container (mmap-friendly, zero pickle) for BOTH Dense and MoE
  - Includes legacy MoE pickle -> binary `.hpkia v2.0` repacker
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .contracts import DENSE_SUPPORTED_ARCHS, HPKIAMeta, OptimizerStage, SUPPORTED_ARCHS
from .format import (
    GGUFBPE,
    HPKIAWriter,
    apply_fwht_blocks,
    apply_rope,
    gguf_tensor_nbytes,
    load_3d_experts_bf16,
    load_tensor_any,
    make_hadamard_matrix,
    parse_gguf_header_only,
    rope_split_half_single,
)

DEFAULT_CALIBRATION_PROMPTS: List[str] = [
    "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
    "import torch\nimport torch.nn as nn\nclass MLP(nn.Module):\n    def __init__(self, d):\n        super().__init__()\n        self.fc = nn.Linear(d, d * 4)\n",
    "SELECT u.id, u.name, COUNT(o.id) AS orders FROM users u LEFT JOIN orders o ON o.user_id = u.id GROUP BY u.id ORDER BY orders DESC LIMIT 20;",
    "Explain the difference between TCP and UDP in terms of reliability, congestion control, packet ordering, and latency overhead.",
    "A equacao de Navier-Stokes descreve o movimento de fluidos viscosos aplicando a segunda lei de Newton aos meios continuos.",
    "In linear algebra, the Singular Value Decomposition factorizes any real or complex matrix M into U * Sigma * V^T.",
    "__global__ void vec_add(const float* a, const float* b, float* c, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) c[i] = a[i] + b[i]; }",
    "JSON schema validation ensures API payloads conform to expected types, required fields, and numeric bounds before persistence.",
    "The transformer attention mechanism computes scaled dot-product attention softmax(Q K^T / sqrt(d_k)) V across multiple heads.",
    "Em sistemas operacionais modernos, a paginacao por demanda permite que processos enderecem memoria virtual maior que a RAM fisica.",
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    p = arr[len(arr) // 2]\n    return quicksort([x for x in arr if x < p]) + [x for x in arr if x == p] + quicksort([x for x in arr if x > p])",
    "Write a concise summary of how FlashAttention reduces HBM memory traffic using tiling and online softmax rescaling.",
    "O teorema central do limite afirma que a soma de variaveis aleatorias independentes converge para uma distribuicao normal.",
    "curl -s http://127.0.0.1:11434/api/chat -d '{\"model\":\"qwen2.5:14b\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}'",
    "Vector quantization compresses high-dimensional weight vectors by mapping them to nearest centroids in a learned codebook.",
    "A fotossintese converte energia luminosa em energia quimica armazenada em moleculas de glicose a partir de CO2 e H2O.",
] * 2

DEFAULT_MOE_ROUTING_PROMPTS: List[str] = [
    "Write a Python function using dynamic programming to solve the 0/1 knapsack problem.",
    "Explain how attention heads, key-value caching, and Mixture-of-Experts routing work together.",
    "Solve carefully: If a train travels at 85 km/h for 2.4 hours and then 60 km/h for 1.5 hours, what is the average speed?",
    "Implement a lock-free ring buffer in C++ with acquire-release memory ordering.",
]


# ---------------------------------------------------------------------------
# Source Resolution (Local GGUF / hf:// / ollama://)
# ---------------------------------------------------------------------------
def resolve_model_source(source: str, cache_dir: Optional[str] = None) -> str:
    """Resolves a local `.gguf`, `hf://org/repo/file.gguf`, or `ollama://model` into a local path."""
    if source.startswith("hf://"):
        spec = source[len("hf://") :].strip("/")
        parts = spec.split("/")
        if len(parts) < 3:
            raise ValueError(
                f"Invalid hf:// URI {source!r}. Expected 'hf://<org>/<repo>/<filename.gguf>'."
            )
        repo_id = "/".join(parts[:2])
        filename = "/".join(parts[2:])
        from huggingface_hub import hf_hub_download

        return hf_hub_download(repo_id=repo_id, filename=filename, cache_dir=cache_dir)

    if source.startswith("ollama://"):
        model_name = source[len("ollama://") :].strip()
        out = subprocess.check_output(["ollama", "show", model_name, "--modelfile"], text=True)
        for line in out.splitlines():
            if line.startswith("FROM "):
                return line[5:].strip()
        raise FileNotFoundError(f"Could not find Ollama GGUF blob for {model_name!r}")

    if not os.path.exists(source):
        raise FileNotFoundError(f"Model source not found: {source}")
    return source


# ---------------------------------------------------------------------------
# Quantization Primitives (FP8, K-Means, Weighted K-Means, RVQ G=4 / G=8 / 3D)
# ---------------------------------------------------------------------------
@torch.no_grad()
def quantize_attn_fp8(w_bf16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    w_f32 = w_bf16.float()
    row_amax = w_f32.abs().amax(dim=1).clamp(min=1e-8)
    scale = row_amax / 448.0
    w_fp8 = (w_f32 / scale.unsqueeze(1)).to(torch.float8_e4m3fn).contiguous()
    return w_fp8, scale.contiguous()


@torch.no_grad()
def gpu_kmeans(data: torch.Tensor, k: int = 256, iters: int = 10, sample_n: int = 65536) -> torch.Tensor:
    """Fast GPU/CPU K-Means on (N, G) float32 tensor, returning (k, G) centroids."""
    n = data.shape[0]
    if n > sample_n:
        idx = torch.randint(0, n, (sample_n,), device=data.device)
        pts = data[idx]
    else:
        pts = data

    n_pts = pts.shape[0]
    if n_pts >= k:
        perm = torch.randperm(n_pts, device=data.device)[:k]
        centroids = pts[perm].clone()
    else:
        # Handle tiny synthetic test matrices where n_pts < 256
        rep = (k + n_pts - 1) // n_pts
        centroids = pts.repeat(rep, 1)[:k].clone()

    pts_sq = (pts * pts).sum(dim=1, keepdim=True)
    for _ in range(iters):
        c_sq = (centroids * centroids).sum(dim=1).unsqueeze(0)
        dists = pts_sq + c_sq - 2.0 * (pts @ centroids.t())
        assign = dists.argmin(dim=1)

        new_c = torch.zeros_like(centroids)
        counts = torch.zeros(k, device=data.device, dtype=torch.float32)
        new_c.index_add_(0, assign, pts)
        counts.index_add_(0, assign, torch.ones(n_pts, device=data.device, dtype=torch.float32))
        mask = counts > 0
        centroids[mask] = new_c[mask] / counts[mask].unsqueeze(1)
    return centroids


@torch.no_grad()
def encode_vq_chunked(residual: torch.Tensor, centroids: torch.Tensor, chunk: int = 32768) -> torch.Tensor:
    n = residual.shape[0]
    out = torch.empty(n, device=residual.device, dtype=torch.int32)
    c_sq = (centroids * centroids).sum(dim=1).unsqueeze(0)
    c_t = centroids.t()
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        x = residual[start:end]
        x_sq = (x * x).sum(dim=1, keepdim=True)
        dists = x_sq + c_sq - 2.0 * (x @ c_t)
        out[start:end] = dists.argmin(dim=1).to(torch.int32)
    return out


@torch.no_grad()
def gpu_kmeans_weighted(
    data: torch.Tensor,
    r_blk: torch.Tensor,
    col_w: torch.Tensor,
    cols: int,
    k: int = 256,
    iters: int = 10,
    sample_n: int = 65536,
) -> torch.Tensor:
    n = data.shape[0]
    ng_row = cols // 8
    if n > sample_n:
        idx = torch.randint(0, n, (sample_n,), device=data.device)
        pts = data[idx]
    else:
        idx = torch.arange(n, device=data.device)
        pts = data

    r_idx = idx // ng_row
    g_idx = idx % ng_row
    b_idx = g_idx // 16
    rb = r_blk[r_idx, b_idx, 0]
    w_pts = (rb * rb).unsqueeze(1) * col_w[g_idx]

    n_pts = pts.shape[0]
    if n_pts >= k:
        perm = torch.randperm(n_pts, device=data.device)[:k]
        centroids = pts[perm].clone()
    else:
        rep = (k + n_pts - 1) // n_pts
        centroids = pts.repeat(rep, 1)[:k].clone()

    w_pts_u = w_pts * pts
    w_pts_sq = (w_pts_u * pts).sum(dim=1, keepdim=True)
    for _ in range(iters):
        c_sq = (centroids * centroids).t()
        dists = w_pts_sq + (w_pts @ c_sq) - 2.0 * (w_pts_u @ centroids.t())
        assign = dists.argmin(dim=1)
        new_c = torch.zeros_like(centroids)
        w_sum = torch.zeros_like(centroids)
        new_c.index_add_(0, assign, w_pts_u)
        w_sum.index_add_(0, assign, w_pts)
        mask = w_sum > 1e-12
        centroids[mask] = new_c[mask] / w_sum[mask]
    return centroids


@torch.no_grad()
def encode_vq_weighted_chunked(
    residual: torch.Tensor, centroids: torch.Tensor, col_w: torch.Tensor, chunk: int = 32768
) -> torch.Tensor:
    n = residual.shape[0]
    ng_row = col_w.shape[0]
    c_sq = (centroids * centroids).t()
    c_t = centroids.t()
    out = torch.empty(n, dtype=torch.uint8, device=residual.device)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        pts = residual[s:e]
        g_idx = torch.arange(s, e, device=residual.device) % ng_row
        w_p = col_w[g_idx]
        dists = (w_p @ c_sq) - 2.0 * ((w_p * pts) @ c_t)
        out[s:e] = dists.argmin(dim=1).to(torch.uint8)
    return out


@torch.no_grad()
def prepare_fwht_residual(
    w_bf16: torch.Tensor, h128: torch.Tensor, group_size: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, cols = w_bf16.shape
    w_rot = torch.empty((rows, cols), dtype=torch.float32, device=w_bf16.device)
    sum_sq = torch.zeros(cols, dtype=torch.float32, device=w_bf16.device)
    for s in range(0, rows, 16384):
        e = min(s + 16384, rows)
        blk = apply_fwht_blocks(w_bf16[s:e].float(), h128)
        w_rot[s:e] = blk
        sum_sq += (blk * blk).sum(dim=0)
    s_k = torch.sqrt(sum_sq / rows) + 1e-6
    w_rot /= s_k.unsqueeze(0)
    w_blks = w_rot.view(rows, cols // 128, 128)
    r_blk = torch.empty((rows, cols // 128, 1), dtype=torch.float32, device=w_bf16.device)
    for s in range(0, rows, 16384):
        e = min(s + 16384, rows)
        r_blk[s:e] = torch.sqrt((w_blks[s:e] * w_blks[s:e]).mean(dim=2, keepdim=True)) + 1e-6
    w_blks /= r_blk
    return w_rot.view(-1, group_size), s_k, r_blk


@torch.no_grad()
def compress_rvq_g4(
    w_bf16: torch.Tensor, h128: torch.Tensor, stages: int, kmeans_iters: int = 10
) -> Tuple[str, Dict[str, bytes]]:
    residual, s_k, r_blk = prepare_fwht_residual(w_bf16, h128, 4)
    blobs: Dict[str, bytes] = {
        "sk": s_k.to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy().tobytes(),
        "rblk": r_blk.squeeze(-1).to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy().tobytes(),
    }
    del s_k, r_blk
    n_vec = residual.shape[0]
    for st in range(stages):
        c = gpu_kmeans(residual, k=256, iters=kmeans_iters)
        idx = encode_vq_chunked(residual, c, chunk=32768)
        for s in range(0, n_vec, 1048576):
            e = min(s + 1048576, n_vec)
            residual[s:e] -= c[idx[s:e].long()]
        blobs[f"t{st}"] = c.to(torch.bfloat16).contiguous().view(torch.int64).squeeze(-1).cpu().numpy().tobytes()
        blobs[f"i{st}"] = idx.to(torch.uint8).contiguous().cpu().numpy().tobytes()
        del idx
    del residual
    return f"rvq_g4_l{stages}", blobs


@torch.no_grad()
def compress_rvq_g8_any(
    w_bf16: torch.Tensor,
    h128: torch.Tensor,
    stages: int = 3,
    act_rms_rot: Optional[torch.Tensor] = None,
    kmeans_iters: int = 10,
) -> Tuple[str, Dict[str, bytes]]:
    _rows, cols = w_bf16.shape
    residual, s_k, r_blk = prepare_fwht_residual(w_bf16, h128, 8)
    blobs: Dict[str, bytes] = {
        "sk": s_k.to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy().tobytes(),
        "rblk": r_blk.squeeze(-1).to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy().tobytes(),
    }
    col_w = None
    if act_rms_rot is not None:
        a = act_rms_rot.to(device=w_bf16.device, dtype=torch.float32).clamp(min=1e-6)
        col_scale = (s_k * a).view(cols // 8, 8)
        col_w = col_scale * col_scale
        col_w = col_w / col_w.mean().clamp(min=1e-12)
        del a, col_scale
    del s_k

    n_vec = residual.shape[0]
    for st in range(stages):
        if col_w is not None:
            c = gpu_kmeans_weighted(residual, r_blk, col_w, cols, k=256, iters=kmeans_iters)
            idx = encode_vq_weighted_chunked(residual, c, col_w, chunk=32768)
        else:
            c = gpu_kmeans(residual, k=256, iters=kmeans_iters)
            idx = encode_vq_chunked(residual, c, chunk=32768)
        for s in range(0, n_vec, 1048576):
            e = min(s + 1048576, n_vec)
            residual[s:e] -= c[idx[s:e].long()]
        cb = c.to(torch.bfloat16).contiguous()
        blobs[f"tl{st}"] = cb[:, 0:4].contiguous().view(torch.int64).squeeze(-1).cpu().numpy().tobytes()
        blobs[f"th{st}"] = cb[:, 4:8].contiguous().view(torch.int64).squeeze(-1).cpu().numpy().tobytes()
        blobs[f"i{st}"] = idx.to(torch.uint8).contiguous().cpu().numpy().tobytes()
        del idx
    del residual, r_blk, col_w
    return f"rvq_g8_l{stages}", blobs


@torch.no_grad()
def compress_3d_experts_g8(
    w_3d: torch.Tensor, h128: torch.Tensor, stages: int = 3, kmeans_iters: int = 12
) -> Dict[str, torch.Tensor]:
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
    cbs: List[torch.Tensor] = []
    for _ in range(stages):
        cb = gpu_kmeans(residual_sample, k=256, iters=kmeans_iters)
        idx_s = encode_vq_chunked(residual_sample, cb, chunk=131072)
        residual_sample = residual_sample - cb[idx_s.long()]
        cbs.append(cb)

    residual = w_norm.clone()
    packed = torch.zeros(total_vecs, dtype=torch.int32, device=w_3d.device)
    for s in range(stages):
        idx = encode_vq_chunked(residual, cbs[s], chunk=262144)
        residual.sub_(cbs[s][idx.long()])
        packed.bitwise_or_(idx.to(torch.int32) << (8 * s))

    cb_stack = torch.stack([cb.to(torch.bfloat16) for cb in cbs], dim=0).contiguous()
    return {
        "packed": packed.view(E, N, K // 8).contiguous(),
        "cb": cb_stack,
        "rblk": r_blk.squeeze(-1).to(torch.bfloat16).contiguous(),
    }


# ---------------------------------------------------------------------------
# Activation RMS Calibration (32 prompts streaming, Qwen2 & Qwen3 QK-Norm)
# ---------------------------------------------------------------------------
@torch.no_grad()
def calibrate_gguf_rms_rot(
    gguf_path: str,
    h128: torch.Tensor,
    prompts: Optional[Sequence[str]] = None,
    seq_len: int = 48,
    device: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, torch.Tensor]:
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    meta, t_infos, data_off = parse_gguf_header_only(gguf_path)
    arch = meta.get("general.architecture", "qwen2")
    n_layers = int(meta[f"{arch}.block_count"])
    dim = int(meta[f"{arch}.embedding_length"])
    n_heads = int(meta[f"{arch}.attention.head_count"])
    n_kv = int(meta.get(f"{arch}.attention.head_count_kv", n_heads))
    head_dim = resolve_gguf_head_dim(meta, t_infos, arch)
    q_dim = n_heads * head_dim
    eps = float(meta[f"{arch}.attention.layer_norm_rms_epsilon"])
    rope_base = float(meta.get(f"{arch}.rope.freq_base", 10000.0))

    tok = GGUFBPE(meta["tokenizer.ggml.tokens"], meta.get("tokenizer.ggml.merges", []))
    cal_prompts = list(prompts) if prompts is not None else DEFAULT_CALIBRATION_PROMPTS
    pad_ids = tok.encode(" ")
    pad_id = pad_ids[0] if pad_ids else 0
    batch_ids: List[List[int]] = []
    for pr in cal_prompts[:32]:
        ids = tok.encode(f"<|im_start|>user\n{pr}<|im_end|>\n<|im_start|>assistant\n")[:seq_len]
        if len(ids) < seq_len:
            ids = ids + [pad_id] * (seq_len - len(ids))
        batch_ids.append(ids)
    B = len(batch_ids)
    batch_t = torch.tensor(batch_ids, dtype=torch.long)

    use_cuda = dev == "cuda"
    h128_dev = h128.to(dev)
    with open(gguf_path, "rb") as gf:
        emb_cpu = load_tensor_any(gf, data_off, t_infos["token_embd.weight"], to_cuda=False)
        H = emb_cpu[batch_t].to(device=dev, dtype=torch.bfloat16)
        del emb_cpu

        inv_freq = 1.0 / (rope_base ** (torch.arange(0, head_dim, 2, device=dev, dtype=torch.float32) / head_dim))
        pos = torch.arange(seq_len, device=dev, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos().to(torch.bfloat16).view(1, 1, seq_len, head_dim)
        sin = emb.sin().to(torch.bfloat16).view(1, 1, seq_len, head_dim)
        causal = torch.triu(torch.full((1, 1, seq_len, seq_len), float("-inf"), device=dev, dtype=torch.bfloat16), diagonal=1)

        def rms_batch(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
            return (xf * inv).to(torch.bfloat16) * w.to(torch.bfloat16)

        def rms_rot(x: torch.Tensor) -> torch.Tensor:
            xr = apply_fwht_blocks(x.reshape(-1, x.shape[-1]).float(), h128_dev)
            return torch.sqrt(xr.pow(2).mean(dim=0)).cpu()

        act_rms: Dict[str, torch.Tensor] = {}
        for i in range(n_layers):
            p = f"blk.{i}"
            an = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_norm.weight"], to_cuda=use_cuda)
            wq = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_q.weight"], to_cuda=use_cuda)
            wk = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_k.weight"], to_cuda=use_cuda)
            wv = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_v.weight"], to_cuda=use_cuda)
            wo = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_output.weight"], to_cuda=use_cuda)
            bq = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_q.bias"], to_cuda=use_cuda).to(torch.bfloat16) if f"{p}.attn_q.bias" in t_infos else None
            bk = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_k.bias"], to_cuda=use_cuda).to(torch.bfloat16) if f"{p}.attn_k.bias" in t_infos else None
            bv = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_v.bias"], to_cuda=use_cuda).to(torch.bfloat16) if f"{p}.attn_v.bias" in t_infos else None
            qn = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_q_norm.weight"], to_cuda=use_cuda) if f"{p}.attn_q_norm.weight" in t_infos else None
            kn = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_k_norm.weight"], to_cuda=use_cuda) if f"{p}.attn_k_norm.weight" in t_infos else None

            ha = rms_batch(H, an)
            q = F.linear(ha, wq, bq).view(B, seq_len, n_heads, head_dim).transpose(1, 2)
            k = F.linear(ha, wk, bk).view(B, seq_len, n_kv, head_dim).transpose(1, 2)
            v = F.linear(ha, wv, bv).view(B, seq_len, n_kv, head_dim).transpose(1, 2)
            if qn is not None:
                q = rms_batch(q, qn)
            if kn is not None:
                k = rms_batch(k, kn)
            q, k = apply_rope(q, k, cos, sin, interleaved=(arch in ("llama", "mistral")))
            kr = k.repeat_interleave(n_heads // n_kv, dim=1)
            vr = v.repeat_interleave(n_heads // n_kv, dim=1)
            ao = F.scaled_dot_product_attention(q, kr, vr, attn_mask=causal).transpose(1, 2).contiguous().view(B, seq_len, q_dim)
            H = H + F.linear(ao, wo)
            del an, wq, wk, wv, wo, bq, bk, bv, qn, kn, ha, q, k, v, kr, vr, ao

            fn = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_norm.weight"], to_cuda=use_cuda)
            wg = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_gate.weight"], to_cuda=use_cuda)
            wu = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_up.weight"], to_cuda=use_cuda)
            wd = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_down.weight"], to_cuda=use_cuda)

            hf = rms_batch(H, fn)
            r_ffn = rms_rot(hf)
            act_rms[f"{p}.ffn_gate.weight"] = r_ffn
            act_rms[f"{p}.ffn_up.weight"] = r_ffn
            mid = F.silu(F.linear(hf, wg)) * F.linear(hf, wu)
            act_rms[f"{p}.ffn_down.weight"] = rms_rot(mid)
            H = H + F.linear(mid, wd)
            del fn, wg, wu, wd, hf, mid

        on = load_tensor_any(gf, data_off, t_infos["output_norm.weight"], to_cuda=use_cuda)
        ho = rms_batch(H, on)
        act_rms["output.weight"] = rms_rot(ho)
        del H, on, ho
        if use_cuda:
            torch.cuda.empty_cache()

    if verbose:
        print(f"Calibration complete ({len(act_rms)} tensors) in {time.time() - t0:.1f}s", flush=True)
    return act_rms


# ---------------------------------------------------------------------------
# Model Architecture & Structural Compatibility Validation
# ---------------------------------------------------------------------------
def resolve_gguf_head_dim(meta: Dict[str, Any], t_infos: Dict[str, Any], arch: str) -> int:
    """Resolves attention head_dim from GGUF metadata or Q projection shape."""
    if f"{arch}.attention.key_length" in meta:
        return int(meta[f"{arch}.attention.key_length"])
    n_heads = int(meta[f"{arch}.attention.head_count"])
    if "blk.0.attn_q.weight" in t_infos:
        dims = t_infos["blk.0.attn_q.weight"][0]
        if len(dims) >= 2 and n_heads > 0 and int(dims[1]) % n_heads == 0:
            return int(dims[1]) // n_heads
    return int(meta[f"{arch}.embedding_length"]) // max(n_heads, 1)


def check_gguf_support(meta: Dict[str, Any], t_infos: Dict[str, Any]) -> Dict[str, Any]:
    """Validates whether a GGUF model is structurally compatible with HPKIA v2 Triton kernels."""
    arch = str(meta.get("general.architecture", "")).strip()
    reasons: List[str] = []

    if arch not in SUPPORTED_ARCHS:
        reasons.append(
            f"Unsupported architecture {arch!r}. Supported: {', '.join(SUPPORTED_ARCHS)} "
            "(RMSNorm + RoPE + GQA + SwiGLU)."
        )

    dim = int(meta.get(f"{arch}.embedding_length", 0) or 0)
    ffn_dim = int(meta.get(f"{arch}.feed_forward_length", 0) or 0)
    n_layers = int(meta.get(f"{arch}.block_count", 0) or 0)
    n_heads = int(meta.get(f"{arch}.attention.head_count", 0) or 0)
    n_kv = int(meta.get(f"{arch}.attention.head_count_kv", n_heads) or 0)
    head_dim = resolve_gguf_head_dim(meta, t_infos, arch) if (dim > 0 and n_heads > 0) else 0

    if n_layers < 1:
        reasons.append(f"Missing or invalid {arch}.block_count ({n_layers}).")
    if dim <= 0 or dim % 128 != 0:
        reasons.append(f"embedding_length ({dim}) must be a positive multiple of 128 for FWHT128/RVQ kernels.")
    if arch in DENSE_SUPPORTED_ARCHS and (ffn_dim <= 0 or ffn_dim % 128 != 0):
        reasons.append(f"feed_forward_length ({ffn_dim}) must be a positive multiple of 128 for FWHT128/RVQ kernels.")
    if n_heads <= 0 or n_kv <= 0 or (n_heads % n_kv != 0):
        reasons.append(f"Invalid GQA head configuration: n_heads={n_heads}, n_kv={n_kv} (n_heads must be divisible by n_kv).")
    if head_dim not in (32, 64, 128, 256):
        reasons.append(f"Unsupported head_dim={head_dim}; Triton GQA decode requires head_dim in (32, 64, 128, 256).")
    if n_heads > 0 and head_dim > 0 and ((n_heads * head_dim) % 128 != 0):
        reasons.append(f"q_dim=n_heads*head_dim ({n_heads * head_dim}) must be a multiple of 128.")
    if "tokenizer.ggml.tokens" not in meta:
        reasons.append("Missing tokenizer.ggml.tokens in GGUF metadata.")

    req_tensors = [
        "token_embd.weight",
        "output_norm.weight",
        "blk.0.attn_norm.weight",
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_v.weight",
        "blk.0.attn_output.weight",
        "blk.0.ffn_norm.weight",
    ]
    if arch in DENSE_SUPPORTED_ARCHS:
        req_tensors.extend(["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight"])
    missing = [t for t in req_tensors if t not in t_infos]
    if missing:
        reasons.append(f"Missing required SwiGLU/GQA tensors: {', '.join(missing)}.")

    return {
        "supported": len(reasons) == 0,
        "arch": arch,
        "n_layers": n_layers,
        "dim": dim,
        "ffn_dim": ffn_dim,
        "n_heads": n_heads,
        "n_kv": n_kv,
        "head_dim": head_dim,
        "has_qk_norm": any(name.endswith(".attn_q_norm.weight") for name in t_infos),
        "reasons": reasons,
    }


def check_model_support(source: str) -> Dict[str, Any]:
    """Resolves a GGUF/HF/Ollama model source and checks structural compatibility with HPKIA v2."""
    local_gguf = resolve_model_source(source)
    meta, t_infos, _ = parse_gguf_header_only(local_gguf)
    report = check_gguf_support(meta, t_infos)
    report["source"] = str(local_gguf)
    return report


# ---------------------------------------------------------------------------
# Dense Converter (Qwen2 / Qwen3 / Llama / Mistral -> Pure Binary `.hpkia v2.0`)
# ---------------------------------------------------------------------------
def convert_dense_to_hpkia(
    gguf_path: str,
    out_path: str,
    profile: str = "p3c",
    calibrate: bool = True,
    kmeans_iters: int = 10,
    device: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    if profile not in ("p1", "p2", "p3a", "p3b", "p3b_plus", "p3c"):
        raise ValueError(f"Unsupported dense profile {profile!r}")

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev == "cuda"
    t0 = time.time()
    if verbose:
        print(f"Converting {gguf_path} -> {out_path} (profile={profile}, device={dev})...", flush=True)

    meta, t_infos, data_off = parse_gguf_header_only(gguf_path)
    support = check_gguf_support(meta, t_infos)
    if not support["supported"]:
        raise ValueError("Incompatible GGUF model: " + "; ".join(support["reasons"]))
    arch = support["arch"]
    if arch not in DENSE_SUPPORTED_ARCHS:
        raise ValueError(f"Expected dense arch in {DENSE_SUPPORTED_ARCHS}, got {arch!r}")

    h128 = make_hadamard_matrix(128, device=dev)
    has_qk_norm = bool(support["has_qk_norm"])
    n_layers = int(support["n_layers"])
    head_dim = int(support["head_dim"])
    eos_tok_id = int(meta["tokenizer.ggml.eos_token_id"]) if "tokenizer.ggml.eos_token_id" in meta else None

    keep_meta = HPKIAMeta(
        arch=arch,
        profile=profile,
        block_count=n_layers,
        dim=int(support["dim"]),
        ffn_dim=int(support["ffn_dim"]),
        n_heads=int(support["n_heads"]),
        n_kv=int(support["n_kv"]),
        eps=float(meta[f"{arch}.attention.layer_norm_rms_epsilon"]),
        rope_base=float(meta.get(f"{arch}.rope.freq_base", 10000.0)),
        kd_steps=0,
        tokens=list(meta["tokenizer.ggml.tokens"]),
        merges=list(meta.get("tokenizer.ggml.merges", [])),
        has_qk_norm=has_qk_norm,
        head_dim=head_dim,
        eos_token_id=eos_tok_id,
    )

    act_rms = (
        calibrate_gguf_rms_rot(gguf_path, h128, device=dev, verbose=verbose)
        if (calibrate and profile in ("p3b", "p3b_plus", "p3c"))
        else {}
    )

    with open(gguf_path, "rb") as gf, HPKIAWriter(out_path, keep_meta) as writer:
        for tname, info in t_infos.items():
            dims, ttype, offset = info
            if tname == "token_embd.weight":
                nbytes = gguf_tensor_nbytes(dims, ttype)
                gf.seek(data_off + offset)
                writer.write_blob(tname, f"gguf_{ttype}", int(dims[1]), int(dims[0]), gf.read(nbytes))
                continue
            if len(dims) == 1 or ttype == 0:
                t = load_tensor_any(gf, data_off, info, to_cuda=False)
                writer.write_blob(tname, "f32", t.numel(), 1, t.float().numpy().tobytes())
                continue

            w = load_tensor_any(gf, data_off, info, to_cuda=use_cuda)
            rows, cols = int(w.shape[0]), int(w.shape[1])
            is_attn = "attn_" in tname
            is_blk0 = tname.startswith("blk.0.")
            is_out = tname == "output.weight"
            is_down = tname.endswith(".ffn_down.weight")

            if is_out:
                if profile in ("p3b_plus", "p3c"):
                    kind, blobs = compress_rvq_g8_any(w, h128, stages=4, act_rms_rot=act_rms.get(tname), kmeans_iters=kmeans_iters)
                elif profile in ("p3a", "p3b"):
                    st_out = 3 if profile == "p3a" else 2
                    kind, blobs = compress_rvq_g8_any(w, h128, stages=st_out, act_rms_rot=act_rms.get(tname), kmeans_iters=kmeans_iters)
                else:
                    kind, blobs = compress_rvq_g4(w, h128, stages=3, kmeans_iters=kmeans_iters)
            elif is_attn:
                if profile in ("p1", "p3a", "p3b", "p3b_plus", "p3c"):
                    kind, blobs = compress_rvq_g4(w, h128, stages=3, kmeans_iters=kmeans_iters)
                else:
                    w_fp8, sc = quantize_attn_fp8(w)
                    kind, blobs = "fp8", {
                        "w": w_fp8.view(torch.uint8).cpu().numpy().tobytes(),
                        "s": sc.cpu().numpy().tobytes(),
                    }
            else:
                if profile == "p3c":
                    st_g8 = 4 if is_blk0 else (3 if is_down else 2)
                    kind, blobs = compress_rvq_g8_any(w, h128, stages=st_g8, act_rms_rot=act_rms.get(tname), kmeans_iters=kmeans_iters)
                elif profile == "p3b_plus":
                    st_g8 = 4 if is_blk0 else 2
                    kind, blobs = compress_rvq_g8_any(w, h128, stages=st_g8, act_rms_rot=act_rms.get(tname), kmeans_iters=kmeans_iters)
                elif profile in ("p3a", "p3b"):
                    st_g8 = 3 if profile == "p3a" else 2
                    kind, blobs = compress_rvq_g8_any(w, h128, stages=st_g8, act_rms_rot=act_rms.get(tname), kmeans_iters=kmeans_iters)
                else:
                    kind, blobs = compress_rvq_g4(w, h128, stages=(3 if is_blk0 else 2), kmeans_iters=kmeans_iters)

            del w
            if use_cuda:
                torch.cuda.empty_cache()
            for bk, bv in blobs.items():
                writer.write_blob(f"{tname}.{bk}", kind, rows, cols, bv)

            if verbose and is_down:
                blk_i = int(tname.split(".")[1])
                if (blk_i + 1) % 8 == 0 or blk_i == n_layers - 1:
                    print(f"  Converted {blk_i + 1}/{n_layers} layers ({time.time() - t0:.1f}s)", flush=True)

    size_mb = os.path.getsize(out_path) / (1024 ** 2)
    elapsed = time.time() - t0
    if verbose:
        print(f"Saved {out_path} ({size_mb:.2f} MB) in {elapsed:.1f}s", flush=True)
    return {
        "out_path": str(out_path),
        "arch": arch,
        "profile": profile,
        "size_mb": round(size_mb, 2),
        "elapsed_s": round(elapsed, 2),
        "calibrated_tensors": len(act_rms),
        "has_qk_norm": has_qk_norm,
    }


# ---------------------------------------------------------------------------
# MoE Pure Binary Converter (Zero Pickle — Pillar 4 & RF-01)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _profile_moe_hot_experts_from_gguf(
    gguf_path: str,
    n_hot: int,
    prompts: Optional[Sequence[str]] = None,
    device: str = "cuda",
) -> Tuple[List[List[int]], float]:
    """Profiles expert routing frequencies directly layer-by-layer from GGUF (no temp pickle file!)."""
    meta, t_infos, data_off = parse_gguf_header_only(gguf_path)
    arch = meta.get("general.architecture", "qwen2moe")
    n_layers = int(meta[f"{arch}.block_count"])
    dim = int(meta[f"{arch}.embedding_length"])
    n_heads = int(meta[f"{arch}.attention.head_count"])
    head_dim = dim // n_heads
    n_experts = int(meta[f"{arch}.expert_count"])
    top_k = int(meta[f"{arch}.expert_used_count"])
    eps = float(meta[f"{arch}.attention.layer_norm_rms_epsilon"])
    rope_theta = float(meta[f"{arch}.rope.freq_base"])
    n_hot = min(n_hot, n_experts)

    tok = GGUFBPE(meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.merges"])
    cal_prompts = list(prompts) if prompts is not None else DEFAULT_MOE_ROUTING_PROMPTS
    pad_ids = tok.encode(" ")
    pad_id = pad_ids[0] if pad_ids else 0
    seq_len = 64
    batch_ids = []
    for p in cal_prompts:
        ids = tok.encode(f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n")[:seq_len]
        if len(ids) < seq_len:
            ids = ids + [pad_id] * (seq_len - len(ids))
        batch_ids.append(ids)
    B = len(batch_ids)
    ids_t = torch.tensor(batch_ids, dtype=torch.long)

    half = head_dim // 2
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, half, dtype=torch.float32, device=device) / half))
    pos = torch.arange(seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)
    cos = torch.cos(freqs).view(1, 1, seq_len, half)
    sin = torch.sin(freqs).view(1, 1, seq_len, half)
    causal = torch.triu(torch.full((1, 1, seq_len, seq_len), float("-inf"), device=device, dtype=torch.bfloat16), diagonal=1)

    def rms_b(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()).to(x.dtype)

    use_cuda = device == "cuda"
    hot_lists: List[List[int]] = []
    coverages: List[float] = []

    with open(gguf_path, "rb") as gf:
        emb = load_tensor_any(gf, data_off, t_infos["token_embd.weight"], to_cuda=False)
        H = emb[ids_t].to(device=device, dtype=torch.bfloat16)
        del emb

        for l in range(n_layers):
            p = f"blk.{l}"
            an = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_norm.weight"], to_cuda=use_cuda).float()
            fn = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_norm.weight"], to_cuda=use_cuda).float()
            sg = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_gate_inp_shexp.weight"], to_cuda=use_cuda).float()
            rw = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_gate_inp.weight"], to_cuda=use_cuda).float().view(n_experts, dim)

            wq = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_q.weight"], to_cuda=use_cuda)
            wk = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_k.weight"], to_cuda=use_cuda)
            wv = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_v.weight"], to_cuda=use_cuda)
            wo = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_output.weight"], to_cuda=use_cuda)
            bq = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_q.bias"], to_cuda=use_cuda).to(torch.bfloat16) if f"{p}.attn_q.bias" in t_infos else None
            bk = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_k.bias"], to_cuda=use_cuda).to(torch.bfloat16) if f"{p}.attn_k.bias" in t_infos else None
            bv = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_v.bias"], to_cuda=use_cuda).to(torch.bfloat16) if f"{p}.attn_v.bias" in t_infos else None

            hn = rms_b(H, an)
            q = F.linear(hn, wq, bq).view(B, seq_len, n_heads, head_dim).transpose(1, 2)
            k = F.linear(hn, wk, bk).view(B, seq_len, n_heads, head_dim).transpose(1, 2)
            v = F.linear(hn, wv, bv).view(B, seq_len, n_heads, head_dim).transpose(1, 2)
            q = rope_split_half_single(q, cos, sin)
            k = rope_split_half_single(k, cos, sin)
            ao = F.scaled_dot_product_attention(q, k, v, attn_mask=causal).transpose(1, 2).contiguous().view(B, seq_len, dim)
            H = H + F.linear(ao, wo)
            del wq, wk, wv, wo, bq, bk, bv, q, k, v, ao, hn

            hn2 = rms_b(H, fn)
            flat = hn2.view(-1, dim)

            wgs = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_gate_shexp.weight"], to_cuda=use_cuda)
            wus = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_up_shexp.weight"], to_cuda=use_cuda)
            wds = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_down_shexp.weight"], to_cuda=use_cuda)
            sh_mid = F.silu(F.linear(flat, wgs)) * F.linear(flat, wus)
            sh_out = F.linear(sh_mid, wds) * torch.sigmoid(F.linear(flat.float(), sg.unsqueeze(0))).to(torch.bfloat16)
            del wgs, wus, wds, sh_mid

            r_probs = F.softmax(F.linear(flat.float(), rw), dim=-1)
            tw, ti = torch.topk(r_probs, top_k, dim=-1)
            counts = torch.bincount(ti.reshape(-1), minlength=n_experts)
            top_vals, top_idx = torch.topk(counts, n_hot, largest=True)
            hot_lists.append(top_idx.cpu().tolist())
            coverages.append(float(top_vals.sum().item()) / max(float(counts.sum().item()), 1.0))

            ge = load_3d_experts_bf16(gf, data_off, t_infos[f"{p}.ffn_gate_exps.weight"], device=device)
            ue = load_3d_experts_bf16(gf, data_off, t_infos[f"{p}.ffn_up_exps.weight"], device=device)
            de = load_3d_experts_bf16(gf, data_off, t_infos[f"{p}.ffn_down_exps.weight"], device=device)
            moe_out = torch.zeros_like(flat)
            for e in torch.unique(ti).tolist():
                tok_idx, slot_idx = torch.where(ti == e)
                x_e = flat[tok_idx]
                mid_e = F.silu(F.linear(x_e, ge[e])) * F.linear(x_e, ue[e])
                out_e = F.linear(mid_e, de[e]) * tw[tok_idx, slot_idx].to(torch.bfloat16).unsqueeze(1)
                moe_out.index_add_(0, tok_idx, out_e)
            H = H + (sh_out + moe_out).view(B, seq_len, dim)
            del ge, ue, de, sh_out, moe_out, flat, hn2, an, fn, sg, rw
            if use_cuda:
                torch.cuda.empty_cache()

    mean_cov = float(np.mean(coverages)) if coverages else 1.0
    return hot_lists, mean_cov


def convert_moe_to_hpkia_binary(
    gguf_path: str,
    out_path: str,
    n_hot: int = 20,
    kmeans_iters: int = 12,
    device: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Converts a Qwen2MoE GGUF directly into pure binary asymmetric `.hpkia v2.0` (ZERO pickle)."""
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev == "cuda"
    t0 = time.time()
    meta, t_infos, data_off = parse_gguf_header_only(gguf_path)
    arch = meta.get("general.architecture", "qwen2moe")
    if arch != "qwen2moe":
        raise ValueError(f"Expected qwen2moe architecture, got {arch!r}")

    n_layers = int(meta[f"{arch}.block_count"])
    dim = int(meta[f"{arch}.embedding_length"])
    shexp_dim = int(meta[f"{arch}.feed_forward_length"])
    n_heads = int(meta[f"{arch}.attention.head_count"])
    n_kv = int(meta.get(f"{arch}.attention.head_count_kv", n_heads))
    n_experts = int(meta[f"{arch}.expert_count"])
    top_k = int(meta[f"{arch}.expert_used_count"])
    n_hot_eff = min(n_hot, n_experts)
    ge0_dims = t_infos["blk.0.ffn_gate_exps.weight"][0]
    moe_dim = int(ge0_dims[1])
    if dim % 128 != 0 or shexp_dim % 128 != 0 or moe_dim % 128 != 0:
        raise ValueError(
            f"HPKIA v2.0 MoE FWHT128 requires dim, shexp_dim, and moe_dim to be multiples of 128, "
            f"got dim={dim}, shexp_dim={shexp_dim}, moe_dim={moe_dim}"
        )

    if verbose:
        print(
            f"Converting MoE {gguf_path} -> {out_path} "
            f"(profile=moe_asym, {n_hot_eff} Hot L3 + {n_experts - n_hot_eff} Cold L2*, zero-pickle)...",
            flush=True,
        )

    hot_lists, hot_cov = _profile_moe_hot_experts_from_gguf(gguf_path, n_hot=n_hot_eff, device=dev)
    if verbose:
        print(f"  Routing coverage in Top-{n_hot_eff} experts: {100.0 * hot_cov:.1f}%", flush=True)

    h128 = make_hadamard_matrix(128, device=dev)
    keep_meta = HPKIAMeta(
        arch="qwen2moe",
        profile="moe_asym",
        block_count=n_layers,
        dim=dim,
        ffn_dim=shexp_dim,
        n_heads=n_heads,
        n_kv=n_kv,
        eps=float(meta[f"{arch}.attention.layer_norm_rms_epsilon"]),
        rope_base=float(meta[f"{arch}.rope.freq_base"]),
        kd_steps=0,
        tokens=list(meta["tokenizer.ggml.tokens"]),
        merges=list(meta["tokenizer.ggml.merges"]),
        expert_count=n_experts,
        expert_used_count=top_k,
        moe_dim=moe_dim,
        hot_expert_count=n_hot_eff,
    )

    with open(gguf_path, "rb") as gf, HPKIAWriter(out_path, keep_meta) as writer:
        # Token embeddings (stored cleanly as BF16 or raw GGUF blob)
        emb_dims, emb_ttype, emb_off = t_infos["token_embd.weight"]
        emb_nbytes = gguf_tensor_nbytes(emb_dims, emb_ttype)
        gf.seek(data_off + emb_off)
        writer.write_blob("token_embd.weight", f"gguf_{emb_ttype}", int(emb_dims[1]), int(emb_dims[0]), gf.read(emb_nbytes))

        out_norm = load_tensor_any(gf, data_off, t_infos["output_norm.weight"], to_cuda=False).float()
        writer.write_blob("output_norm.weight", "f32", out_norm.numel(), 1, out_norm.numpy().tobytes())

        lm_w = load_tensor_any(gf, data_off, t_infos["output.weight"], to_cuda=use_cuda)
        lm_fp8, lm_sc = quantize_attn_fp8(lm_w)
        writer.write_blob("output.weight.w", "fp8", lm_w.shape[0], lm_w.shape[1], lm_fp8.view(torch.uint8).cpu().numpy().tobytes())
        writer.write_blob("output.weight.s", "fp8", lm_w.shape[0], 1, lm_sc.float().cpu().numpy().tobytes())
        del lm_w, lm_fp8, lm_sc

        for l in range(n_layers):
            tl0 = time.time()
            p = f"blk.{l}"
            for k_norm in ("attn_norm.weight", "ffn_norm.weight", "ffn_gate_inp_shexp.weight"):
                t_norm = load_tensor_any(gf, data_off, t_infos[f"{p}.{k_norm}"], to_cuda=False).float()
                writer.write_blob(f"{p}.{k_norm}", "f32", t_norm.numel(), 1, t_norm.numpy().tobytes())

            router = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_gate_inp.weight"], to_cuda=False).to(torch.bfloat16).reshape(n_experts, dim).contiguous()
            writer.write_blob(f"{p}.router.weight", "bf16", n_experts, dim, router.view(torch.uint16).numpy().tobytes(), shape=[n_experts, dim], dtype="bfloat16")

            hot_list = hot_lists[l]
            hot_map = np.full((n_experts,), -1, dtype=np.int32)
            for slot, eid in enumerate(hot_list):
                hot_map[eid] = slot
            writer.write_blob(f"{p}.hot_map", "i32", n_experts, 1, hot_map.tobytes(), shape=[n_experts], dtype="int32")
            hot_idx_t = torch.tensor(hot_list, dtype=torch.long, device=dev)

            for proj in ("attn_q", "attn_k", "attn_v", "attn_output"):
                w = load_tensor_any(gf, data_off, t_infos[f"{p}.{proj}.weight"], to_cuda=use_cuda)
                w_fp8, w_sc = quantize_attn_fp8(w)
                writer.write_blob(f"{p}.{proj}.weight.w", "fp8", w.shape[0], w.shape[1], w_fp8.view(torch.uint8).cpu().numpy().tobytes())
                writer.write_blob(f"{p}.{proj}.weight.s", "fp8", w.shape[0], 1, w_sc.float().cpu().numpy().tobytes())
                del w, w_fp8, w_sc
                if f"{p}.{proj}.bias" in t_infos:
                    b = load_tensor_any(gf, data_off, t_infos[f"{p}.{proj}.bias"], to_cuda=False).float()
                    writer.write_blob(f"{p}.{proj}.bias", "f32", b.numel(), 1, b.numpy().tobytes())

            # Shared expert directly in FP8 (optimal per benchmark ablation)
            for sh in ("ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"):
                w = load_tensor_any(gf, data_off, t_infos[f"{p}.{sh}.weight"], to_cuda=use_cuda)
                w_fp8, w_sc = quantize_attn_fp8(w)
                writer.write_blob(f"{p}.{sh}.weight.w", "fp8", w.shape[0], w.shape[1], w_fp8.view(torch.uint8).cpu().numpy().tobytes())
                writer.write_blob(f"{p}.{sh}.weight.s", "fp8", w.shape[0], 1, w_sc.float().cpu().numpy().tobytes())
                del w, w_fp8, w_sc

            # Asymmetric 3D Routed Experts: pk12 (uint16 for all E) + pk3 (uint8 for n_hot) + cb + rblk
            for ex in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
                w3d = load_3d_experts_bf16(gf, data_off, t_infos[f"{p}.{ex}.weight"], device=dev)
                E, N, K = w3d.shape
                comp = compress_3d_experts_g8(w3d, h128, stages=3, kmeans_iters=kmeans_iters)
                pk = comp["packed"]
                pk12 = (pk & 0xFFFF).to(torch.uint16).contiguous().cpu()
                pk3 = ((pk[hot_idx_t] >> 16) & 0xFF).to(torch.uint8).contiguous().cpu()
                cb = comp["cb"].contiguous().cpu()        # [3, 256, 8] bf16
                rblk = comp["rblk"].contiguous().cpu()    # [E, N, K//128] bf16

                writer.write_blob(f"{p}.{ex}.pk12", "moe_rvq_g8_asym", E * N, K // 8, pk12.numpy().tobytes(), shape=[E, N, K // 8], dtype="uint16")
                writer.write_blob(f"{p}.{ex}.pk3", "moe_rvq_g8_asym", n_hot_eff * N, K // 8, pk3.numpy().tobytes(), shape=[n_hot_eff, N, K // 8], dtype="uint8")
                writer.write_blob(f"{p}.{ex}.cb", "moe_rvq_g8_asym", 3 * 256, 8, cb.view(torch.uint16).numpy().tobytes(), shape=[3, 256, 8], dtype="bfloat16")
                writer.write_blob(f"{p}.{ex}.rblk", "moe_rvq_g8_asym", E * N, K // 128, rblk.view(torch.uint16).numpy().tobytes(), shape=[E, N, K // 128], dtype="bfloat16")
                del w3d, comp, pk, pk12, pk3, cb, rblk

            if use_cuda:
                torch.cuda.empty_cache()
            if verbose:
                print(f"  MoE Layer {l + 1:2d}/{n_layers} packed in {time.time() - tl0:.2f}s", flush=True)

    size_mb = os.path.getsize(out_path) / (1024 ** 2)
    elapsed = time.time() - t0
    if verbose:
        print(f"Saved binary MoE {out_path} ({size_mb:.2f} MB) in {elapsed:.1f}s", flush=True)
    return {
        "out_path": str(out_path),
        "arch": "qwen2moe",
        "profile": "moe_asym",
        "size_mb": round(size_mb, 2),
        "elapsed_s": round(elapsed, 2),
        "hot_expert_count": n_hot_eff,
        "hot_routing_coverage": round(100.0 * hot_cov, 2),
    }


def repack_legacy_moe_pickle_to_binary(
    legacy_path: str,
    out_path: str,
    gguf_for_tokenizer: Optional[str] = None,
    kd_steps: int = 0,
) -> Dict[str, Any]:
    """Repacks a legacy `torch.save` (pickle) MoE `.hpkia` into pure binary `.hpkia v2.0`."""
    data = torch.load(legacy_path, map_location="cpu", weights_only=False)
    m = data["meta"]
    tokens: List[str] = list(m.get("tokenizer.ggml.tokens", []))
    merges: List[str] = list(m.get("tokenizer.ggml.merges", []))
    if (not tokens) and gguf_for_tokenizer is not None:
        gmeta, _, _ = parse_gguf_header_only(gguf_for_tokenizer)
        tokens = list(gmeta["tokenizer.ggml.tokens"])
        merges = list(gmeta["tokenizer.ggml.merges"])

    n_layers = int(m["qwen2moe.block_count"])
    dim = int(m["qwen2moe.embedding_length"])
    shexp_dim = int(m["qwen2moe.feed_forward_length"])
    n_heads = int(m["qwen2moe.attention.head_count"])
    n_kv = int(m.get("qwen2moe.attention.head_count_kv", n_heads))
    n_experts = int(m["qwen2moe.expert_count"])
    top_k = int(m["qwen2moe.expert_used_count"])
    ex0 = data["layers"][0]["ffn_gate_exps"]
    moe_dim = int(ex0["pk12"].shape[1] if "pk12" in ex0 else ex0["packed"].shape[1])
    n_hot = int(ex0["pk3"].shape[0]) if "pk3" in ex0 else n_experts

    keep_meta = HPKIAMeta(
        arch="qwen2moe",
        profile="moe_asym",
        block_count=n_layers,
        dim=dim,
        ffn_dim=shexp_dim,
        n_heads=n_heads,
        n_kv=n_kv,
        eps=float(m["qwen2moe.attention.layer_norm_rms_epsilon"]),
        rope_base=float(m["qwen2moe.rope.freq_base"]),
        kd_steps=kd_steps,
        tokens=tokens,
        merges=merges,
        expert_count=n_experts,
        expert_used_count=top_k,
        moe_dim=moe_dim,
        hot_expert_count=n_hot,
    )

    with HPKIAWriter(out_path, keep_meta) as writer:
        emb = data["token_embd"].to(torch.bfloat16).contiguous()
        writer.write_blob("token_embd.weight", "bf16", emb.shape[0], emb.shape[1], emb.view(torch.uint16).numpy().tobytes(), shape=list(emb.shape), dtype="bfloat16")
        on = data["output_norm"].float().contiguous()
        writer.write_blob("output_norm.weight", "f32", on.numel(), 1, on.numpy().tobytes())
        lm_w = data["lm_head_fp8"].contiguous()
        lm_s = data["lm_head_sc"].float().contiguous()
        writer.write_blob("output.weight.w", "fp8", lm_w.shape[0], lm_w.shape[1], lm_w.view(torch.uint8).numpy().tobytes())
        writer.write_blob("output.weight.s", "fp8", lm_w.shape[0], 1, lm_s.numpy().tobytes())

        for l, ld in enumerate(data["layers"]):
            p = f"blk.{l}"
            for k_norm in ("attn_norm", "ffn_norm", "ffn_gate_inp_shexp"):
                t_n = ld[k_norm].float().contiguous()
                writer.write_blob(f"{p}.{k_norm}.weight", "f32", t_n.numel(), 1, t_n.numpy().tobytes())
            rt_w = ld["router"].to(torch.bfloat16).reshape(n_experts, dim).contiguous()
            writer.write_blob(f"{p}.router.weight", "bf16", n_experts, dim, rt_w.view(torch.uint16).numpy().tobytes(), shape=[n_experts, dim], dtype="bfloat16")
            hm = ld["hot_map"].to(torch.int32).contiguous() if "hot_map" in ld else torch.arange(n_experts, dtype=torch.int32)
            writer.write_blob(f"{p}.hot_map", "i32", n_experts, 1, hm.numpy().tobytes(), shape=[n_experts], dtype="int32")

            for proj in ("attn_q", "attn_k", "attn_v", "attn_output"):
                w_fp8 = ld[f"{proj}_fp8"].contiguous()
                w_sc = ld[f"{proj}_sc"].float().contiguous()
                writer.write_blob(f"{p}.{proj}.weight.w", "fp8", w_fp8.shape[0], w_fp8.shape[1], w_fp8.view(torch.uint8).numpy().tobytes())
                writer.write_blob(f"{p}.{proj}.weight.s", "fp8", w_fp8.shape[0], 1, w_sc.numpy().tobytes())
                if f"{proj}_bias" in ld:
                    b = ld[f"{proj}_bias"].float().contiguous()
                    writer.write_blob(f"{p}.{proj}.bias", "f32", b.numel(), 1, b.numpy().tobytes())

            for sh in ("ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"):
                w_fp8 = ld[f"{sh}_fp8"].contiguous()
                w_sc = ld[f"{sh}_sc"].float().contiguous()
                writer.write_blob(f"{p}.{sh}.weight.w", "fp8", w_fp8.shape[0], w_fp8.shape[1], w_fp8.view(torch.uint8).numpy().tobytes())
                writer.write_blob(f"{p}.{sh}.weight.s", "fp8", w_fp8.shape[0], 1, w_sc.numpy().tobytes())

            for ex in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
                c = ld[ex]
                if "pk12" in c:
                    pk12 = c["pk12"].to(torch.uint16).contiguous()
                    pk3 = c["pk3"].to(torch.uint8).contiguous()
                else:
                    pk = c["packed"]
                    pk12 = (pk & 0xFFFF).to(torch.uint16).contiguous()
                    pk3 = ((pk >> 16) & 0xFF).to(torch.uint8).contiguous()
                cb = c["cb"].to(torch.bfloat16).contiguous()
                rblk = c["rblk"].to(torch.bfloat16).contiguous()
                E, N, num_v8 = pk12.shape
                H_cnt = pk3.shape[0]
                writer.write_blob(f"{p}.{ex}.pk12", "moe_rvq_g8_asym", E * N, num_v8, pk12.numpy().tobytes(), shape=[E, N, num_v8], dtype="uint16")
                writer.write_blob(f"{p}.{ex}.pk3", "moe_rvq_g8_asym", H_cnt * N, num_v8, pk3.numpy().tobytes(), shape=[H_cnt, N, num_v8], dtype="uint8")
                writer.write_blob(f"{p}.{ex}.cb", "moe_rvq_g8_asym", 3 * 256, 8, cb.view(torch.uint16).numpy().tobytes(), shape=[3, 256, 8], dtype="bfloat16")
                writer.write_blob(f"{p}.{ex}.rblk", "moe_rvq_g8_asym", E * N, rblk.shape[2], rblk.view(torch.uint16).numpy().tobytes(), shape=list(rblk.shape), dtype="bfloat16")

    return {"out_path": str(out_path), "size_mb": round(os.path.getsize(out_path) / (1024 ** 2), 2), "arch": "qwen2moe"}


# ---------------------------------------------------------------------------
# Unified Converter API & OptimizerStage Implementation
# ---------------------------------------------------------------------------
def convert_to_hpkia(
    source: str,
    out_path: str,
    profile: str = "p3c",
    n_hot: int = 20,
    calibrate: bool = True,
    kmeans_iters: int = 10,
    device: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Unified converter: resolves local/HF/Ollama source and converts Dense or MoE to pure binary `.hpkia`."""
    local_gguf = resolve_model_source(source)
    meta, t_infos, _ = parse_gguf_header_only(local_gguf)
    support = check_gguf_support(meta, t_infos)
    if not support["supported"]:
        raise ValueError("Incompatible GGUF model: " + "; ".join(support["reasons"]))
    arch = support["arch"]
    if arch == "qwen2moe" or profile == "moe_asym":
        return convert_moe_to_hpkia_binary(
            local_gguf,
            out_path,
            n_hot=n_hot,
            kmeans_iters=kmeans_iters,
            device=device,
            verbose=verbose,
        )
    return convert_dense_to_hpkia(
        local_gguf,
        out_path,
        profile=profile,
        calibrate=calibrate,
        kmeans_iters=kmeans_iters,
        device=device,
        verbose=verbose,
    )


class ConverterStage(OptimizerStage):
    """Implements OptimizerStage for GGUF/HF -> `.hpkia v2.0` conversion."""

    def __init__(self, n_hot: int = 20, calibrate: bool = True, kmeans_iters: int = 10, device: Optional[str] = None, verbose: bool = True):
        self.n_hot = n_hot
        self.calibrate = calibrate
        self.kmeans_iters = kmeans_iters
        self.device = device
        self.verbose = verbose

    def run(self, src_gguf: str, out_hpkia: str, profile: str = "p3c", steps: int = 0) -> Dict[str, Any]:
        return convert_to_hpkia(
            source=src_gguf,
            out_path=out_hpkia,
            profile=profile,
            n_hot=self.n_hot,
            calibrate=self.calibrate,
            kmeans_iters=self.kmeans_iters,
            device=self.device,
            verbose=self.verbose,
        )
