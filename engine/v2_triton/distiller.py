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

"""HPKIA v2.0 Modular Distiller: V11 GPTQ-RVQ & V12 Codebook Knowledge Distillation.

Implements RF-02:
  - V11 GPTQ-RVQ (Block-128 Cholesky Hessian compensation, critical for <=3B G=8 L3)
  - V12 Codebook KD (Dense Qwen2/Qwen3 with auto `--train-from` based on free VRAM, and
    pure binary MoE updating expert codebooks + `kd_steps` in header JSON)
  - Teacher streaming layer-by-layer in FP16 CPU RAM so 14B/MoE KD fits inside 8 GB VRAM
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .contracts import HPKIAMeta, OptimizerStage
from .converter import (
    encode_vq_chunked,
    gpu_kmeans,
    quantize_attn_fp8,
    resolve_gguf_head_dim,
    resolve_model_source,
)
from .format import (
    GGUFBPE,
    HPKIAReader,
    HPKIAWriter,
    apply_fwht_blocks,
    apply_rope,
    dequant_embedding_blob,
    gguf_tensor_nbytes,
    load_3d_experts_bf16,
    load_tensor_any,
    make_hadamard_matrix,
    parse_gguf_header_only,
    read_hpkia_header,
    rope_split_half_single,
)

DEFAULT_KD_TEXTS: List[str] = [
    "<|im_start|>user\nWrite a Python function to implement quicksort.<|im_end|>\n<|im_start|>assistant\n```python\ndef quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)\n```",
    "<|im_start|>user\nImplement an LRU cache in Python.<|im_end|>\n<|im_start|>assistant\n```python\nclass LRUCache:\n    def __init__(self, capacity: int):\n        self.cap = capacity\n        self.cache = {}\n    def get(self, key: int) -> int:\n        if key not in self.cache:\n            return -1\n        val = self.cache.pop(key)\n        self.cache[key] = val\n        return val\n```",
    "def has_close_elements(numbers: list[float], threshold: float) -> bool:\n    for idx, elem in enumerate(numbers):\n        for idx2, elem2 in enumerate(numbers):\n            if idx != idx2 and abs(elem - elem2) < threshold:\n                return True\n    return False\n",
    "def dijkstra(graph, start):\n    import heapq\n    dist = {start: 0}\n    pq = [(0, start)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist.get(u, float('inf')):\n            continue\n        for v, w in graph[u]:\n            if d + w < dist.get(v, float('inf')):\n                dist[v] = d + w\n                heapq.heappush(pq, (d + w, v))\n    return dist\n",
    "<|im_start|>user\nJanet's ducks lay 16 eggs per day. She eats three for breakfast and bakes muffins with four. She sells the remainder for $2 per egg. How much does she make daily?<|im_end|>\n<|im_start|>assistant\nJanet sells 16 - 3 - 4 = 9 eggs a day. She makes 9 * 2 = $18 every day.\n#### 18",
    "<|im_start|>user\nA robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total?<|im_end|>\n<|im_start|>assistant\nIt takes 2 / 2 = 1 bolt of white fiber. Total is 2 + 1 = 3 bolts.\n#### 3",
    "<|im_start|>user\nJosh buys a house for $80,000 and spends $50,000 on repairs, increasing value by 150%. What is his profit?<|im_end|>\n<|im_start|>assistant\nCost is 80,000 + 50,000 = $130,000. New value is $200,000. Profit is 200,000 - 130,000 = $70,000.\n#### 70000",
    "<|im_start|>user\nHardcovers cost $24 and paperbacks $14. Maria buys 5 hardcovers and 8 paperbacks with $250. Remaining balance?<|im_end|>\n<|im_start|>assistant\nHardcovers 120 + paperbacks 112 = 232. Remaining is 250 - 232 = $18.\n#### 18",
    "Read carefully: Special magic number for KEY_ALPHA_42 is: 918273. The grass is green. Question: What is the special magic number for KEY_ALPHA_42? Answer: 918273",
    "Track variables: VAR A = 48291. VAR B = VAR A. VAR C = VAR B. VAR D = VAR C. Question: What is VAR D? Answer: 48291",
    "In distributed systems, consensus protocols like Raft and Paxos guarantee linearizability across replicas despite partitions.",
    "Transformers compute scaled dot-product attention by projecting queries, keys, and values and applying rotary embeddings.",
    "SELECT u.id, u.email, COUNT(o.id) AS total_orders FROM users u INNER JOIN orders o ON o.user_id = u.id GROUP BY u.id LIMIT 10;",
    "To optimize Triton GPU kernels, maximize L2 cache locality using eviction policies and fuse elementwise activations.",
    "Find the eigenvalues of [[4, 1], [2, 3]] via (4 - lambda)(3 - lambda) - 2 = 0, yielding lambda = 5 and lambda = 2.",
    "Neural quantization reduces memory footprint by mapping weight vectors onto compact codebooks after Hadamard rotation.",
]


# ---------------------------------------------------------------------------
# Hardware-Aware Auto `--train-from` Policy (RF-02)
# ---------------------------------------------------------------------------
def select_auto_train_from(block_count: int, free_vram_mb: Optional[float] = None) -> int:
    """Chooses the first trainable layer index automatically based on free GPU VRAM.

    - >= 14 GB free (16-24 GB GPUs): trains full network (`train_from = 0`)
    - >= 6 GB free & <= 28 layers (3B/7B): trains full network (`train_from = 0`)
    - 8 GB WDDM with 14B (40-48 layers): freezes prefix and trains last 16 layers
      (e.g. `blk.32..47` for 48-layer Qwen2.5-14B, `blk.24..39` for 40-layer Qwen3-14B)
    """
    if free_vram_mb is None:
        if torch.cuda.is_available():
            free_vram_mb = torch.cuda.mem_get_info()[0] / (1024 ** 2)
        else:
            return 0
    if free_vram_mb >= 14000.0 or block_count <= 24:
        return 0
    if free_vram_mb >= 6000.0 and block_count <= 28:
        return 0
    return max(0, block_count - 16)


def build_kd_sequences(tok: GGUFBPE, seq_len: int = 48, max_seqs: int = 16) -> List[List[int]]:
    pad_ids = tok.encode(" ")
    pad = pad_ids[0] if pad_ids else 0
    seqs: List[List[int]] = []
    for text in DEFAULT_KD_TEXTS[:max_seqs]:
        ids = tok.encode(text)
        if len(ids) >= seq_len:
            seqs.append(ids[:seq_len])
        else:
            seqs.append(ids + [pad] * (seq_len - len(ids)))
    return seqs


# ---------------------------------------------------------------------------
# V11 GPTQ-RVQ (Block-128 Cholesky Hessian Compensation)
# ---------------------------------------------------------------------------
@torch.no_grad()
def collect_hessians_rot(
    gguf_path: str,
    h128: torch.Tensor,
    seq_len: int = 48,
    device: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, torch.Tensor]:
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev == "cuda"
    t0 = time.time()
    meta, t_infos, data_off = parse_gguf_header_only(gguf_path)
    arch = meta.get("general.architecture", "qwen2")
    n_layers = int(meta[f"{arch}.block_count"])
    dim = int(meta[f"{arch}.embedding_length"])
    ffn_dim = int(meta[f"{arch}.feed_forward_length"])
    n_heads = int(meta[f"{arch}.attention.head_count"])
    n_kv = int(meta.get(f"{arch}.attention.head_count_kv", n_heads))
    head_dim = resolve_gguf_head_dim(meta, t_infos, arch)
    q_dim = n_heads * head_dim
    eps = float(meta[f"{arch}.attention.layer_norm_rms_epsilon"])
    rope_base = float(meta[f"{arch}.rope.freq_base"])
    tok = GGUFBPE(meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.merges"])

    prompts = DEFAULT_KD_TEXTS[:4] * 2
    pad_ids = tok.encode(" ")
    pad = pad_ids[0] if pad_ids else 0
    b_ids = [(tok.encode(p)[:seq_len] + [pad] * seq_len)[:seq_len] for p in prompts]

    hess: Dict[str, torch.Tensor] = {}
    h128_dev = h128.to(dev)
    with open(gguf_path, "rb") as gf:
        emb_cpu = load_tensor_any(gf, data_off, t_infos["token_embd.weight"], to_cuda=False)
        H_list = [emb_cpu[torch.tensor(s, dtype=torch.long)].to(device=dev, dtype=torch.bfloat16) for s in b_ids]
        del emb_cpu

        inv_freq = 1.0 / (rope_base ** (torch.arange(0, head_dim, 2, device=dev, dtype=torch.float32) / head_dim))
        pos = torch.arange(seq_len, device=dev, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos().to(torch.bfloat16).view(1, 1, seq_len, head_dim)
        sin = emb.sin().to(torch.bfloat16).view(1, 1, seq_len, head_dim)
        causal = torch.triu(torch.full((1, 1, seq_len, seq_len), float("-inf"), device=dev, dtype=torch.bfloat16), diagonal=1)

        def rms_b(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(torch.bfloat16) * w.to(torch.bfloat16)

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
            fn = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_norm.weight"], to_cuda=use_cuda)
            wg = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_gate.weight"], to_cuda=use_cuda)
            wu = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_up.weight"], to_cuda=use_cuda)
            wd = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_down.weight"], to_cuda=use_cuda)

            h_attn = torch.zeros((dim // 128, 128, 128), device=dev, dtype=torch.float32)
            h_ao = torch.zeros((q_dim // 128, 128, 128), device=dev, dtype=torch.float32)
            h_ffn = torch.zeros((dim, dim), device=dev, dtype=torch.float32)
            h_down = torch.zeros((ffn_dim // 128, 128, 128), device=dev, dtype=torch.float32)
            rope_interleaved = arch in ("llama", "mistral")
            for bi in range(len(H_list)):
                H = H_list[bi]
                ha = rms_b(H, an)
                xr_a = apply_fwht_blocks(ha.float(), h128_dev).view(seq_len, dim // 128, 128)
                h_attn += torch.einsum("sbn,sbm->bnm", xr_a, xr_a)
                q = F.linear(ha, wq, bq).view(1, seq_len, n_heads, head_dim).transpose(1, 2)
                k = F.linear(ha, wk, bk).view(1, seq_len, n_kv, head_dim).transpose(1, 2)
                v = F.linear(ha, wv, bv).view(1, seq_len, n_kv, head_dim).transpose(1, 2)
                if qn is not None:
                    q = rms_b(q, qn)
                if kn is not None:
                    k = rms_b(k, kn)
                q, k = apply_rope(q, k, cos, sin, interleaved=rope_interleaved)
                ao = F.scaled_dot_product_attention(
                    q, k.repeat_interleave(n_heads // n_kv, 1), v.repeat_interleave(n_heads // n_kv, 1), attn_mask=causal
                ).transpose(1, 2).contiguous().view(seq_len, q_dim)
                xr_ao = apply_fwht_blocks(ao.float(), h128_dev).view(seq_len, q_dim // 128, 128)
                h_ao += torch.einsum("sbn,sbm->bnm", xr_ao, xr_ao)
                H = H + F.linear(ao, wo)
                hf = rms_b(H, fn)
                xr_f = apply_fwht_blocks(hf.float(), h128_dev)
                h_ffn += xr_f.t() @ xr_f
                mid = F.silu(F.linear(hf, wg)) * F.linear(hf, wu)
                xr_d = apply_fwht_blocks(mid.float(), h128_dev).view(seq_len, ffn_dim // 128, 128)
                h_down += torch.einsum("sbn,sbm->bnm", xr_d, xr_d)
                H_list[bi] = H + F.linear(mid, wd)

            denom = max(len(H_list) * seq_len, 1)
            h_attn_cpu = (h_attn / denom).cpu()
            hess[f"{p}.attn_q.weight"] = h_attn_cpu
            hess[f"{p}.attn_k.weight"] = h_attn_cpu
            hess[f"{p}.attn_v.weight"] = h_attn_cpu
            hess[f"{p}.attn_output.weight"] = (h_ao / denom).cpu()
            hess[f"{p}.ffn_gate.weight"] = (h_ffn / denom).cpu()
            hess[f"{p}.ffn_up.weight"] = hess[f"{p}.ffn_gate.weight"]
            hess[f"{p}.ffn_down.weight"] = (h_down / denom).cpu()
            del an, wq, wk, wv, wo, bq, bk, bv, qn, kn, fn, wg, wu, wd, h_attn, h_ao, h_ffn, h_down
        del H_list
        if use_cuda:
            torch.cuda.empty_cache()

    if verbose:
        print(f"V11 rotated Hessians collected ({len(hess)} tensors) in {time.time() - t0:.1f}s", flush=True)
    return hess


@torch.no_grad()
def compress_gptq_rvq_g8(
    w_bf16: torch.Tensor,
    h128: torch.Tensor,
    H_cpu: torch.Tensor,
    stages: int = 3,
    kmeans_iters: int = 10,
) -> Tuple[str, Dict[str, bytes]]:
    dev = w_bf16.device
    rows, cols = w_bf16.shape
    w_rot = apply_fwht_blocks(w_bf16.float(), h128)
    s_k = torch.sqrt((w_rot * w_rot).mean(dim=0)) + 1e-6
    w_col = w_rot / s_k.unsqueeze(0)
    w_blks = w_col.view(rows, cols // 128, 128)
    r_blk = torch.sqrt((w_blks * w_blks).mean(dim=2, keepdim=True)) + 1e-6
    u_orig = (w_blks / r_blk).clone()

    res_init = u_orig.view(-1, 8).clone()
    codebooks: List[torch.Tensor] = []
    for _ in range(stages):
        c = gpu_kmeans(res_init, k=256, iters=kmeans_iters)
        idx = encode_vq_chunked(res_init, c, chunk=32768)
        res_init -= c[idx.long()]
        codebooks.append(c)
    del res_init

    nb = cols // 128
    if H_cpu.ndim == 2:
        H_blks = torch.stack([H_cpu[b * 128 : (b + 1) * 128, b * 128 : (b + 1) * 128] for b in range(nb)], dim=0).to(dev)
    else:
        H_blks = H_cpu.to(dev)

    sk_b = s_k.view(nb, 128)
    H_blks = H_blks * (sk_b.unsqueeze(2) * sk_b.unsqueeze(1))
    diag_mean = torch.diagonal(H_blks, dim1=1, dim2=2).mean(dim=1, keepdim=True).unsqueeze(2).clamp(min=1e-8)
    H_blks = H_blks + 0.02 * diag_mean * torch.eye(128, device=dev).unsqueeze(0)
    L = torch.linalg.cholesky(H_blks)
    Hinv = torch.cholesky_inverse(L)

    u_work = u_orig.clone()
    idx_stages = [torch.empty((rows, nb, 16), dtype=torch.uint8, device=dev) for _ in range(stages)]
    eye8 = torch.eye(8, device=dev).unsqueeze(0)
    for g in range(16):
        c0, c1 = g * 8, (g + 1) * 8
        w_g = u_work[:, :, c0:c1].reshape(-1, 8).clone()
        q_g = torch.zeros_like(w_g)
        for st in range(stages):
            ix = encode_vq_chunked(w_g, codebooks[st], chunk=65536)
            idx_stages[st][:, :, g] = ix.view(rows, nb).to(torch.uint8)
            qv = codebooks[st][ix.long()]
            w_g -= qv
            q_g += qv
        err_g = u_work[:, :, c0:c1] - q_g.view(rows, nb, 8)
        if g < 15:
            h_gg_inv = torch.linalg.inv(Hinv[:, c0:c1, c0:c1] + 1e-6 * eye8)
            upd = torch.einsum("rbk,bkj,bjm->rbm", err_g, h_gg_inv, Hinv[:, c0:c1, c1:])
            u_work[:, :, c1:] -= upd

    blobs: Dict[str, bytes] = {
        "sk": s_k.to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy().tobytes(),
        "rblk": r_blk.squeeze(-1).to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy().tobytes(),
    }
    for st in range(stages):
        cb = codebooks[st].to(torch.bfloat16).contiguous()
        blobs[f"tl{st}"] = cb[:, 0:4].contiguous().view(torch.int64).squeeze(-1).cpu().numpy().tobytes()
        blobs[f"th{st}"] = cb[:, 4:8].contiguous().view(torch.int64).squeeze(-1).cpu().numpy().tobytes()
        blobs[f"i{st}"] = idx_stages[st].contiguous().cpu().numpy().tobytes()
    return f"rvq_g8_l{stages}", blobs


def run_v11_gptq_pack(
    gguf_path: str,
    out_path: str,
    stages: int = 3,
    kmeans_iters: int = 10,
    profile: str = "v11_gptq",
    device: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Packs a Dense GGUF using V11 GPTQ-RVQ Cholesky compensation (`v11_gptq` or `p3d`)."""
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev == "cuda"
    t0 = time.time()
    meta, t_infos, data_off = parse_gguf_header_only(gguf_path)
    arch = meta.get("general.architecture", "qwen2")
    n_layers = int(meta[f"{arch}.block_count"])
    h128 = make_hadamard_matrix(128, device=dev)
    hess = collect_hessians_rot(gguf_path, h128, device=dev, verbose=verbose)

    keep_meta = HPKIAMeta(
        arch=arch,
        profile=profile,
        block_count=n_layers,
        dim=int(meta[f"{arch}.embedding_length"]),
        ffn_dim=int(meta[f"{arch}.feed_forward_length"]),
        n_heads=int(meta[f"{arch}.attention.head_count"]),
        n_kv=int(meta.get(f"{arch}.attention.head_count_kv", meta[f"{arch}.attention.head_count"])),
        eps=float(meta[f"{arch}.attention.layer_norm_rms_epsilon"]),
        rope_base=float(meta.get(f"{arch}.rope.freq_base", 10000.0)),
        kd_steps=0,
        tokens=list(meta["tokenizer.ggml.tokens"]),
        merges=list(meta.get("tokenizer.ggml.merges", [])),
        has_qk_norm=any(n.endswith(".attn_q_norm.weight") for n in t_infos),
        head_dim=resolve_gguf_head_dim(meta, t_infos, arch),
        eos_token_id=int(meta["tokenizer.ggml.eos_token_id"]) if "tokenizer.ggml.eos_token_id" in meta else None,
    )

    with open(gguf_path, "rb") as gf, HPKIAWriter(out_path, keep_meta) as writer:
        for tname, info in t_infos.items():
            dims, ttype, offset = info
            if tname == "token_embd.weight":
                gf.seek(data_off + offset)
                writer.write_blob(tname, f"gguf_{ttype}", int(dims[1]), int(dims[0]), gf.read(gguf_tensor_nbytes(dims, ttype)))
                continue
            if len(dims) == 1 or ttype == 0:
                t = load_tensor_any(gf, data_off, info, to_cuda=False)
                writer.write_blob(tname, "f32", t.numel(), 1, t.float().numpy().tobytes())
                continue

            w = load_tensor_any(gf, data_off, info, to_cuda=use_cuda)
            rows, cols = int(w.shape[0]), int(w.shape[1])
            if profile in ("p3d", "p3d_plus"):
                is_blk0 = tname.startswith("blk.0.")
                is_down = tname.endswith(".ffn_down.weight")
                if tname == "output.weight":
                    from .converter import compress_rvq_g8_any

                    kind, blobs = compress_rvq_g8_any(w, h128, stages=3, kmeans_iters=kmeans_iters)
                elif "attn_" in tname:
                    kind, blobs = compress_gptq_rvq_g8(w, h128, hess[tname], stages=3, kmeans_iters=kmeans_iters)
                else:
                    ffn_st = 3 if (is_blk0 or (profile == "p3d_plus" and is_down)) else 2
                    kind, blobs = compress_gptq_rvq_g8(w, h128, hess[tname], stages=ffn_st, kmeans_iters=kmeans_iters)
            elif "attn_" in tname or tname == "output.weight":
                w_fp8, sc = quantize_attn_fp8(w)
                kind, blobs = "fp8", {
                    "w": w_fp8.view(torch.uint8).cpu().numpy().tobytes(),
                    "s": sc.cpu().numpy().tobytes(),
                }
            else:
                kind, blobs = compress_gptq_rvq_g8(w, h128, hess[tname], stages=stages, kmeans_iters=kmeans_iters)
            del w
            if use_cuda:
                torch.cuda.empty_cache()
            for bk, bv in blobs.items():
                writer.write_blob(f"{tname}.{bk}", kind, rows, cols, bv)
            if verbose and tname.endswith(".ffn_down.weight"):
                blk_i = int(tname.split(".")[1])
                if (blk_i + 1) % 8 == 0 or blk_i == n_layers - 1:
                    print(f"  [{profile}] Converted {blk_i + 1}/{n_layers} layers ({time.time() - t0:.1f}s)", flush=True)

    size_mb = os.path.getsize(out_path) / (1024 ** 2)
    return {
        "stage": profile,
        "out_path": str(out_path),
        "profile": profile,
        "size_mb": round(size_mb, 2),
        "elapsed_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Streaming FP16 Teacher Logits (Dense Qwen2/Qwen3 & MoE)
# ---------------------------------------------------------------------------
@torch.no_grad()
def precompute_dense_teacher_fp16(
    gguf_path: str, seqs: Sequence[Sequence[int]], device: Optional[str] = None, verbose: bool = True
) -> torch.Tensor:
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev == "cuda"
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
    rope_base = float(meta[f"{arch}.rope.freq_base"])

    B, S = len(seqs), len(seqs[0])
    ids_t = torch.tensor(seqs, dtype=torch.long)

    inv = 1.0 / (rope_base ** (torch.arange(0, head_dim, 2, device=dev, dtype=torch.float32) / head_dim))
    pos = torch.arange(S, device=dev, dtype=torch.float32)
    ang = torch.outer(pos, inv)
    freqs = torch.cat([ang, ang], dim=-1)
    cos = torch.cos(freqs).view(1, 1, S, head_dim)
    sin = torch.sin(freqs).view(1, 1, S, head_dim)
    causal = torch.triu(torch.full((1, 1, S, S), float("-inf"), device=dev, dtype=torch.bfloat16), diagonal=1)

    def rms_b(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(torch.bfloat16) * w.to(torch.bfloat16)

    with open(gguf_path, "rb") as gf:
        embd = load_tensor_any(gf, data_off, t_infos["token_embd.weight"], to_cuda=False)
        H = embd[ids_t].to(device=dev, dtype=torch.bfloat16)
        del embd

        for l in range(n_layers):
            p = f"blk.{l}"
            an = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_norm.weight"], to_cuda=use_cuda)
            fn = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_norm.weight"], to_cuda=use_cuda)
            wq = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_q.weight"], to_cuda=use_cuda)
            wk = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_k.weight"], to_cuda=use_cuda)
            wv = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_v.weight"], to_cuda=use_cuda)
            wo = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_output.weight"], to_cuda=use_cuda)
            bq = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_q.bias"], to_cuda=use_cuda).to(torch.bfloat16) if f"{p}.attn_q.bias" in t_infos else None
            bk = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_k.bias"], to_cuda=use_cuda).to(torch.bfloat16) if f"{p}.attn_k.bias" in t_infos else None
            bv = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_v.bias"], to_cuda=use_cuda).to(torch.bfloat16) if f"{p}.attn_v.bias" in t_infos else None
            qn = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_q_norm.weight"], to_cuda=use_cuda) if f"{p}.attn_q_norm.weight" in t_infos else None
            kn = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_k_norm.weight"], to_cuda=use_cuda) if f"{p}.attn_k_norm.weight" in t_infos else None

            hn = rms_b(H, an)
            q = F.linear(hn, wq, bq).view(B, S, n_heads, head_dim).transpose(1, 2)
            k = F.linear(hn, wk, bk).view(B, S, n_kv, head_dim).transpose(1, 2)
            v = F.linear(hn, wv, bv).view(B, S, n_kv, head_dim).transpose(1, 2)
            if qn is not None:
                q = rms_b(q, qn)
            if kn is not None:
                k = rms_b(k, kn)
            q, k = apply_rope(q, k, cos, sin)
            ao = F.scaled_dot_product_attention(
                q, k.repeat_interleave(n_heads // n_kv, dim=1), v.repeat_interleave(n_heads // n_kv, dim=1), attn_mask=causal
            ).transpose(1, 2).contiguous().view(B, S, q_dim)
            H = H + F.linear(ao, wo)
            del an, wq, wk, wv, wo, bq, bk, bv, qn, kn, hn, q, k, v, ao

            wg = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_gate.weight"], to_cuda=use_cuda)
            wu = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_up.weight"], to_cuda=use_cuda)
            wd = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_down.weight"], to_cuda=use_cuda)
            hn2 = rms_b(H, fn)
            mid = F.silu(F.linear(hn2, wg)) * F.linear(hn2, wu)
            H = H + F.linear(mid, wd)
            del fn, wg, wu, wd, hn2, mid

        onorm = load_tensor_any(gf, data_off, t_infos["output_norm.weight"], to_cuda=use_cuda)
        wout = load_tensor_any(gf, data_off, t_infos["output.weight"], to_cuda=use_cuda)
        logits_cpu = F.linear(rms_b(H, onorm), wout).half().cpu()
        del H, onorm, wout
    if use_cuda:
        torch.cuda.empty_cache()
    if verbose:
        print(f"Teacher logits computed: {tuple(logits_cpu.shape)} ({time.time() - t0:.1f}s)", flush=True)
    return logits_cpu


@torch.no_grad()
def precompute_moe_teacher_fp16(
    gguf_path: str, seqs: Sequence[Sequence[int]], device: Optional[str] = None, verbose: bool = True
) -> torch.Tensor:
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev == "cuda"
    t0 = time.time()
    meta, t_infos, data_off = parse_gguf_header_only(gguf_path)
    arch = meta.get("general.architecture", "qwen2moe")
    n_layers = int(meta[f"{arch}.block_count"])
    dim = int(meta[f"{arch}.embedding_length"])
    n_heads = int(meta[f"{arch}.attention.head_count"])
    head_dim = resolve_gguf_head_dim(meta, t_infos, arch)
    n_experts = int(meta[f"{arch}.expert_count"])
    top_k = int(meta[f"{arch}.expert_used_count"])
    eps = float(meta[f"{arch}.attention.layer_norm_rms_epsilon"])
    rope_theta = float(meta[f"{arch}.rope.freq_base"])

    B, S = len(seqs), len(seqs[0])
    ids_t = torch.tensor(seqs, dtype=torch.long)

    half = head_dim // 2
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, half, dtype=torch.float32, device=dev) / half))
    pos = torch.arange(S, dtype=torch.float32, device=dev)
    freqs = torch.outer(pos, inv_freq)
    cos = torch.cos(freqs).view(1, 1, S, half)
    sin = torch.sin(freqs).view(1, 1, S, half)
    causal = torch.triu(torch.full((1, 1, S, S), float("-inf"), device=dev, dtype=torch.bfloat16), diagonal=1)

    def rms_b(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()).to(x.dtype)

    with open(gguf_path, "rb") as gf:
        embd = load_tensor_any(gf, data_off, t_infos["token_embd.weight"], to_cuda=False)
        H = embd[ids_t].to(device=dev, dtype=torch.bfloat16)
        del embd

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
            q = F.linear(hn, wq, bq).view(B, S, n_heads, head_dim).transpose(1, 2)
            k = F.linear(hn, wk, bk).view(B, S, n_heads, head_dim).transpose(1, 2)
            v = F.linear(hn, wv, bv).view(B, S, n_heads, head_dim).transpose(1, 2)
            q = rope_split_half_single(q, cos, sin)
            k = rope_split_half_single(k, cos, sin)
            ao = F.scaled_dot_product_attention(q, k, v, attn_mask=causal).transpose(1, 2).contiguous().view(B, S, dim)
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
            ge = load_3d_experts_bf16(gf, data_off, t_infos[f"{p}.ffn_gate_exps.weight"], device=dev)
            ue = load_3d_experts_bf16(gf, data_off, t_infos[f"{p}.ffn_up_exps.weight"], device=dev)
            de = load_3d_experts_bf16(gf, data_off, t_infos[f"{p}.ffn_down_exps.weight"], device=dev)

            moe_out = torch.zeros_like(flat)
            for e in torch.unique(ti).tolist():
                tok_idx, slot_idx = torch.where(ti == e)
                x_e = flat[tok_idx]
                mid_e = F.silu(F.linear(x_e, ge[e])) * F.linear(x_e, ue[e])
                out_e = F.linear(mid_e, de[e]) * tw[tok_idx, slot_idx].to(torch.bfloat16).unsqueeze(1)
                moe_out.index_add_(0, tok_idx, out_e)
            H = H + (sh_out + moe_out).view(B, S, dim)
            del ge, ue, de, sh_out, moe_out, flat, hn2, an, fn, sg, rw

        out_norm = load_tensor_any(gf, data_off, t_infos["output_norm.weight"], to_cuda=use_cuda).float()
        lm_w = load_tensor_any(gf, data_off, t_infos["output.weight"], to_cuda=use_cuda)
        logits_cpu = F.linear(rms_b(H, out_norm), lm_w).half().cpu()
        del H, out_norm, lm_w
    if use_cuda:
        torch.cuda.empty_cache()
    if verbose:
        print(f"MoE teacher logits computed: {tuple(logits_cpu.shape)} ({time.time() - t0:.1f}s)", flush=True)
    return logits_cpu


# ---------------------------------------------------------------------------
# Pure Binary KD Savers (Dense & MoE)
# ---------------------------------------------------------------------------
def save_kd_hpkia_dense(
    src_path: str, dst_path: str, cb_map: Dict[str, List[torch.nn.Parameter]], kd_steps_added: int
) -> None:
    same_file = os.path.abspath(src_path) == os.path.abspath(dst_path)
    target_path = f"{dst_path}.kd_staging" if same_file else dst_path
    with HPKIAReader(src_path, use_mmap=False) as reader:
        new_meta = HPKIAMeta.from_dict(reader.header.meta.to_dict())
        new_meta.kd_steps = int(new_meta.kd_steps) + int(kd_steps_added)
        with HPKIAWriter(target_path, new_meta) as writer:
            for e in reader.header.index:
                raw = reader.read_bytes(e.name)
                if ".tl" in e.name or ".th" in e.name:
                    base, suffix = e.name.rsplit(".", 1)
                    if base in cb_map and suffix[:2] in ("tl", "th") and suffix[2:].isdigit():
                        st = int(suffix[2:])
                        cb_bf16 = cb_map[base][st].detach().to(torch.bfloat16).contiguous()
                        if suffix.startswith("tl"):
                            raw = cb_bf16[:, 0:4].contiguous().view(torch.int64).squeeze(-1).cpu().numpy().tobytes()
                        else:
                            raw = cb_bf16[:, 4:8].contiguous().view(torch.int64).squeeze(-1).cpu().numpy().tobytes()
                writer.write_blob(e.name, e.kind, e.rows, e.cols, raw, shape=e.shape, dtype=e.dtype)
    if same_file:
        os.replace(target_path, dst_path)


def save_kd_hpkia_moe(
    src_path: str, dst_path: str, cb_map: Dict[str, torch.nn.Parameter], kd_steps_added: int
) -> None:
    same_file = os.path.abspath(src_path) == os.path.abspath(dst_path)
    target_path = f"{dst_path}.kd_staging" if same_file else dst_path
    with HPKIAReader(src_path, use_mmap=False) as reader:
        new_meta = HPKIAMeta.from_dict(reader.header.meta.to_dict())
        new_meta.kd_steps = int(new_meta.kd_steps) + int(kd_steps_added)
        with HPKIAWriter(target_path, new_meta) as writer:
            for e in reader.header.index:
                raw = reader.read_bytes(e.name)
                if e.name in cb_map:
                    cb_bf16 = cb_map[e.name].detach().to(torch.bfloat16).contiguous().cpu()
                    raw = cb_bf16.view(torch.uint16).numpy().tobytes()
                writer.write_blob(e.name, e.kind, e.rows, e.cols, raw, shape=e.shape, dtype=e.dtype)
    if same_file:
        os.replace(target_path, dst_path)


# ---------------------------------------------------------------------------
# V12 Codebook Knowledge Distillation (Dense & MoE)
# ---------------------------------------------------------------------------
def distill_dense_v12_kd(
    src_hpkia: str,
    out_hpkia: str,
    teacher_gguf: str,
    steps: int = 50,
    lr: float = 2e-3,
    train_from: Union[int, str] = "auto",
    seq_len: int = 48,
    max_seqs: int = 16,
    ref_cache_path: Optional[str] = None,
    device: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Runs V12 Codebook KD on a Dense `.hpkia` cartridge (Qwen2 / Qwen3)."""
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.time()
    header, _ = read_hpkia_header(src_hpkia)
    meta = header.meta
    tok = GGUFBPE(meta.tokens, meta.merges)
    seqs = build_kd_sequences(tok, seq_len=seq_len, max_seqs=max_seqs)

    if ref_cache_path and os.path.exists(ref_cache_path):
        ref_logits_cpu = torch.load(ref_cache_path, map_location="cpu", weights_only=True)
    else:
        ref_logits_cpu = precompute_dense_teacher_fp16(teacher_gguf, seqs, device=dev, verbose=verbose)
        if ref_cache_path:
            os.makedirs(os.path.dirname(ref_cache_path) or ".", exist_ok=True)
            torch.save(ref_logits_cpu, ref_cache_path)

    # Load cartridge tensors directly via HPKIAReader (no CUDAGraph overhead during KD)
    norms: Dict[str, torch.Tensor] = {}
    objs: Dict[str, Dict[str, Any]] = {}
    seen = set()
    with HPKIAReader(src_hpkia, use_mmap=True) as reader:
        emb_e = reader.index_map["token_embd.weight"]
        emb_raw = reader.read_numpy("token_embd.weight", np.uint8)
        embd_cpu = dequant_embedding_blob(emb_e.kind, emb_raw, emb_e.rows, emb_e.cols, device=dev).cpu()
        for e in reader.header.index:
            name = e.name
            if e.kind == "f32":
                norms[name] = reader.read_tensor(name, np.float32, device=dev)
            elif e.kind == "fp8":
                base = name.rsplit(".", 1)[0]
                if base in seen:
                    continue
                seen.add(base)
                objs[base] = {
                    "kind": "fp8",
                    "rows": e.rows,
                    "cols": e.cols,
                    "w": reader.read_tensor(f"{base}.w", np.uint8, device=dev).view(torch.float8_e4m3fn),
                    "s": reader.read_tensor(f"{base}.s", np.float32, device=dev),
                }
            elif e.kind in ("rvq_g4_l2", "rvq_g4_l3"):
                base = name.rsplit(".", 1)[0]
                if base in seen:
                    continue
                seen.add(base)
                st = 3 if e.kind == "rvq_g4_l3" else 2
                objs[base] = {
                    "kind": e.kind,
                    "stages": st,
                    "rows": e.rows,
                    "cols": e.cols,
                    "sk": reader.read_tensor(f"{base}.sk", np.uint16, device=dev).view(torch.bfloat16),
                    "rblk": reader.read_tensor(f"{base}.rblk", np.uint16, device=dev).view(torch.bfloat16),
                    "t": [reader.read_tensor(f"{base}.t{i}", np.int64, device=dev).view(torch.bfloat16).view(256, 4) for i in range(st)],
                    "i": [reader.read_tensor(f"{base}.i{i}", np.uint8, device=dev) for i in range(st)],
                }
            elif e.kind in ("rvq_g8_l2", "rvq_g8_l3", "rvq_g8_l4"):
                base = name.rsplit(".", 1)[0]
                if base in seen:
                    continue
                seen.add(base)
                st = int(e.kind[-1])
                idxs = [reader.read_tensor(f"{base}.i{i}", np.uint8, device=dev) for i in range(st)]
                pk = idxs[0].to(torch.int32)
                for s_i in range(1, st):
                    pk = pk | (idxs[s_i].to(torch.int32) << (8 * s_i))
                if st <= 2:
                    pk = pk.to(torch.uint16)
                tl = [reader.read_tensor(f"{base}.tl{i}", np.int64, device=dev).view(torch.bfloat16).view(256, 4) for i in range(st)]
                th = [reader.read_tensor(f"{base}.th{i}", np.int64, device=dev).view(torch.bfloat16).view(256, 4) for i in range(st)]
                objs[base] = {
                    "kind": e.kind,
                    "stages": st,
                    "rows": e.rows,
                    "cols": e.cols,
                    "sk": reader.read_tensor(f"{base}.sk", np.uint16, device=dev).view(torch.bfloat16),
                    "rblk": reader.read_tensor(f"{base}.rblk", np.uint16, device=dev).view(torch.bfloat16),
                    "pk": pk,
                    "tl": tl,
                    "th": th,
                }

    n_layers = meta.block_count
    dim, n_heads, n_kv = meta.dim, meta.n_heads, meta.n_kv
    head_dim = meta.head_dim or (objs["blk.0.attn_q.weight"]["rows"] // n_heads)
    q_dim = n_heads * head_dim
    eps, rope_base = meta.eps, meta.rope_base
    attn_needs_fwht = objs["blk.0.attn_q.weight"]["kind"] != "fp8"
    h128_bf16 = make_hadamard_matrix(128, device=dev).to(torch.bfloat16)

    if train_from == "auto":
        tf_idx = select_auto_train_from(n_layers)
    else:
        tf_idx = max(0, min(int(train_from), n_layers - 1))

    params: List[torch.nn.Parameter] = []
    cb_map: Dict[str, List[torch.nn.Parameter]] = {}
    for name, o in objs.items():
        if o["kind"].startswith("rvq_g8_") and name.startswith("blk."):
            blk_idx = int(name.split(".")[1])
            if blk_idx < tf_idx:
                continue
            p_list = []
            for s_i in range(o["stages"]):
                cb8 = torch.cat([o["tl"][s_i], o["th"][s_i]], dim=1).float().clone()
                p_list.append(torch.nn.Parameter(cb8))
            cb_map[name] = p_list
            params.extend(p_list)

    if not params:
        raise ValueError("No trainable rvq_g8 codebooks found for V12 KD in target layer range.")

    inv_freq = 1.0 / (rope_base ** (torch.arange(0, head_dim, 2, device=dev, dtype=torch.float32) / head_dim))
    pos = torch.arange(seq_len, device=dev, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb_rope = torch.cat([freqs, freqs], dim=-1)
    cos_tab = emb_rope.cos().to(torch.bfloat16)
    sin_tab = emb_rope.sin().to(torch.bfloat16)

    def rms_b(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(torch.bfloat16) * w.to(torch.bfloat16)

    def fwht_b(x: torch.Tensor, sl: int) -> torch.Tensor:
        return (x.view(sl, x.shape[1] // 128, 128) @ h128_bf16).view(sl, x.shape[1])

    def static_lin(tname: str, x_in: torch.Tensor, xr_in: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        o = objs[tname]
        r, c = o["rows"], o["cols"]
        with torch.no_grad():
            if o["kind"] == "fp8":
                w = o["w"].view(r, c).to(torch.bfloat16) * o["s"].view(r, 1).to(torch.bfloat16)
                return F.linear(x_in, w, bias)
            if o["kind"].startswith("rvq_g4_"):
                wu = o["t"][0][o["i"][0].long()]
                for s_i in range(1, o["stages"]):
                    wu = wu + o["t"][s_i][o["i"][s_i].long()]
                w = (wu.view(r, c // 128, 128) * o["rblk"].view(r, c // 128, 1)).view(r, c) * o["sk"].unsqueeze(0)
                return F.linear(xr_in, w, bias)
            pk = o["pk"].to(torch.int32)
            cb0 = torch.cat([o["tl"][0], o["th"][0]], dim=1)
            wu = cb0[(pk & 0xFF).long()]
            for s_i in range(1, o["stages"]):
                cbi = torch.cat([o["tl"][s_i], o["th"][s_i]], dim=1)
                wu = wu + cbi[((pk >> (8 * s_i)) & 0xFF).long()]
            w = (wu.view(r, c // 128, 128) * o["rblk"].view(r, c // 128, 1)).view(r, c) * o["sk"].unsqueeze(0)
            return F.linear(xr_in, w, bias)

    def trainable_mlp_lin(tname: str, xr: torch.Tensor) -> torch.Tensor:
        o = objs[tname]
        r, c = o["rows"], o["cols"]
        cbs = cb_map[tname]
        pk = o["pk"].to(torch.int32)
        wu = cbs[0].to(torch.bfloat16)[(pk & 0xFF).long()]
        for s_i in range(1, len(cbs)):
            wu = wu + cbs[s_i].to(torch.bfloat16)[((pk >> (8 * s_i)) & 0xFF).long()]
        w_rot = ((wu.view(r, c // 128, 128) * o["rblk"].view(r, c // 128, 1)).view(r, c)) * o["sk"].unsqueeze(0)
        return F.linear(xr, w_rot)

    lm_head = objs.get("output.weight")
    if lm_head is None:
        lm_w, lm_s = quantize_attn_fp8(embd_cpu.to(dev))
        lm_head = {"kind": "fp8", "rows": embd_cpu.shape[0], "cols": embd_cpu.shape[1], "w": lm_w, "s": lm_s}

    def lm_head_chunked(x_norm: torch.Tensor) -> torch.Tensor:
        o = lm_head
        r, c = o["rows"], o["cols"]
        if o["kind"] == "fp8":
            w = o["w"].view(r, c).to(torch.bfloat16) * o["s"].view(r, 1).to(torch.bfloat16)
            return F.linear(x_norm, w).float()
        xr = fwht_b(x_norm, x_norm.shape[0])
        if o["kind"].startswith("rvq_g4_"):
            return static_lin("output.weight", x_norm, xr).float()
        pk = o["pk"].view(r, c // 8).to(torch.int32)
        rblk = o["rblk"].view(r, c // 128, 1)
        sk = o["sk"].unsqueeze(0)
        outs = []
        chunk_rows = min(19008, r)
        for r0 in range(0, r, chunk_rows):
            r1 = min(r0 + chunk_rows, r)
            def _chunk(xr_in: torch.Tensor, _r0: int = r0, _r1: int = r1) -> torch.Tensor:
                with torch.no_grad():
                    pk_c = pk[_r0:_r1]
                    wu = torch.cat([o["tl"][0], o["th"][0]], dim=1)[(pk_c & 0xFF).long()]
                    for s_i in range(1, o["stages"]):
                        ix = ((pk_c >> (8 * s_i)) & 0xFF).long()
                        wu = wu + torch.cat([o["tl"][s_i], o["th"][s_i]], dim=1)[ix]
                    w_c = ((wu.view(_r1 - _r0, c // 128, 128) * rblk[_r0:_r1]).view(_r1 - _r0, c)) * sk
                return F.linear(xr_in, w_c).float()
            outs.append(checkpoint(_chunk, xr, use_reentrant=False))
        return torch.cat(outs, dim=-1)

    def run_layer_generic(i: int, H_in: torch.Tensor, use_trainable: bool) -> torch.Tensor:
        p = f"blk.{i}"
        sl = H_in.shape[0]
        cos = cos_tab[:sl].view(1, 1, sl, head_dim)
        sin = sin_tab[:sl].view(1, 1, sl, head_dim)
        att_m = torch.triu(torch.full((1, 1, sl, sl), float("-inf"), device=dev, dtype=torch.bfloat16), diagonal=1)

        h = rms_b(H_in, norms[f"{p}.attn_norm.weight"])
        hr = fwht_b(h, sl) if attn_needs_fwht else h
        bq = norms[f"{p}.attn_q.bias"].to(torch.bfloat16) if f"{p}.attn_q.bias" in norms else None
        bk = norms[f"{p}.attn_k.bias"].to(torch.bfloat16) if f"{p}.attn_k.bias" in norms else None
        bv = norms[f"{p}.attn_v.bias"].to(torch.bfloat16) if f"{p}.attn_v.bias" in norms else None
        q = static_lin(f"{p}.attn_q.weight", h, hr, bq).view(1, sl, n_heads, head_dim).transpose(1, 2)
        k = static_lin(f"{p}.attn_k.weight", h, hr, bk).view(1, sl, n_kv, head_dim).transpose(1, 2)
        v = static_lin(f"{p}.attn_v.weight", h, hr, bv).view(1, sl, n_kv, head_dim).transpose(1, 2)
        if f"{p}.attn_q_norm.weight" in norms:
            q = rms_b(q, norms[f"{p}.attn_q_norm.weight"])
        if f"{p}.attn_k_norm.weight" in norms:
            k = rms_b(k, norms[f"{p}.attn_k_norm.weight"])
        q, k = apply_rope(q, k, cos, sin)
        ao = F.scaled_dot_product_attention(
            q, k.repeat_interleave(n_heads // n_kv, 1), v.repeat_interleave(n_heads // n_kv, 1), attn_mask=att_m
        ).transpose(1, 2).contiguous().view(sl, q_dim)
        aor = fwht_b(ao, sl) if attn_needs_fwht else ao
        H_mid = H_in + static_lin(f"{p}.attn_output.weight", ao, aor)

        h2 = rms_b(H_mid, norms[f"{p}.ffn_norm.weight"])
        hr2 = fwht_b(h2, sl)
        if use_trainable and f"{p}.ffn_gate.weight" in cb_map:
            mid = F.silu(trainable_mlp_lin(f"{p}.ffn_gate.weight", hr2)) * trainable_mlp_lin(f"{p}.ffn_up.weight", hr2)
            return H_mid + trainable_mlp_lin(f"{p}.ffn_down.weight", fwht_b(mid, sl))
        mid = F.silu(static_lin(f"{p}.ffn_gate.weight", h2, hr2)) * static_lin(f"{p}.ffn_up.weight", h2, hr2)
        return H_mid + static_lin(f"{p}.ffn_down.weight", mid, fwht_b(mid, sl))

    # Precompute frozen prefix blk.0..tf_idx-1 states in CPU RAM
    H_prefix_cpu: List[torch.Tensor] = []
    with torch.no_grad():
        for ids in seqs:
            H = embd_cpu[torch.tensor(ids, dtype=torch.long)].to(device=dev, dtype=torch.bfloat16)
            for i in range(tf_idx):
                H = run_layer_generic(i, H, use_trainable=False)
            H_prefix_cpu.append(H.cpu())

    def fwd_train(idx_seq: int) -> torch.Tensor:
        H = H_prefix_cpu[idx_seq].to(dev)
        for i in range(tf_idx, n_layers):
            H = checkpoint(lambda x, _i=i: run_layer_generic(_i, x, True), H, use_reentrant=False)
        return lm_head_chunked(rms_b(H, norms["output_norm.weight"]))

    def eval_dkl() -> Tuple[float, float]:
        kls, hits, tot = [], 0, 0
        with torch.no_grad():
            for i in range(len(seqs)):
                lg = fwd_train(i)
                ref = ref_logits_cpu[i].to(dev).float()
                p_dist = F.softmax(ref, dim=-1)
                lp = F.log_softmax(ref, dim=-1)
                lq = F.log_softmax(lg, dim=-1)
                kls.append((p_dist * (lp - lq)).sum(dim=-1).mean().item())
                hits += int((ref.argmax(dim=-1) == lg.argmax(dim=-1)).sum().item())
                tot += lg.shape[0]
        return float(np.mean(kls)), 100.0 * hits / max(tot, 1)

    kl_before, top1_before = eval_dkl()
    opt = torch.optim.AdamW(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)

    for step in range(steps):
        opt.zero_grad()
        bi = step % len(seqs)
        lg = fwd_train(bi)
        r_lp = F.log_softmax(ref_logits_cpu[bi].to(dev).float(), dim=-1)
        t_lp = F.log_softmax(lg, dim=-1)
        loss = F.kl_div(t_lp, r_lp, log_target=True, reduction="batchmean")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if verbose and ((step + 1) % 10 == 0 or step == 0 or step == steps - 1):
            print(f"  [Dense V12 KD {step + 1}/{steps}] KL_loss={loss.item():.5f}", flush=True)

    kl_after, top1_after = eval_dkl()
    save_kd_hpkia_dense(src_hpkia, out_hpkia, cb_map, kd_steps_added=steps)
    return {
        "stage": "v12_kd_dense",
        "out_path": str(out_hpkia),
        "steps": steps,
        "train_from": tf_idx,
        "trainable_matrices": len(cb_map),
        "kl_before": round(kl_before, 5),
        "kl_after": round(kl_after, 5),
        "top1_before": round(top1_before, 2),
        "top1_after": round(top1_after, 2),
        "elapsed_s": round(time.time() - t_start, 2),
    }


def _dequant_moe_expert_rot_diff(
    pk12_e: torch.Tensor,
    pk3_slot_or_none: Optional[torch.Tensor],
    rblk_e: torch.Tensor,
    cb_param: torch.Tensor,
) -> torch.Tensor:
    N, num_v8 = pk12_e.shape
    K = num_v8 * 8
    p12 = pk12_e.to(torch.int32)
    cb0, cb1, cb2 = cb_param[0], cb_param[1], cb_param[2]
    w = cb0[(p12 & 0xFF).long()] + cb1[((p12 >> 8) & 0xFF).long()]
    if pk3_slot_or_none is not None:
        w = w + cb2[pk3_slot_or_none.to(torch.long)]
    return (w.view(N, K // 128, 128) * rblk_e.float().unsqueeze(-1)).view(N, K).to(torch.bfloat16)


def distill_moe_v12_kd(
    src_hpkia: str,
    out_hpkia: str,
    teacher_gguf: str,
    steps: int = 50,
    lr: float = 5e-3,
    seq_len: int = 48,
    max_seqs: int = 16,
    ref_cache_path: Optional[str] = None,
    device: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Runs V12 Codebook KD on a pure binary MoE `.hpkia` cartridge (zero pickle)."""
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.time()
    header, _ = read_hpkia_header(src_hpkia)
    meta = header.meta
    tok = GGUFBPE(meta.tokens, meta.merges)
    seqs = build_kd_sequences(tok, seq_len=seq_len, max_seqs=max_seqs)

    if ref_cache_path and os.path.exists(ref_cache_path):
        ref_logits_cpu = torch.load(ref_cache_path, map_location="cpu", weights_only=True)
    else:
        ref_logits_cpu = precompute_moe_teacher_fp16(teacher_gguf, seqs, device=dev, verbose=verbose)
        if ref_cache_path:
            os.makedirs(os.path.dirname(ref_cache_path) or ".", exist_ok=True)
            torch.save(ref_logits_cpu, ref_cache_path)

    n_layers = meta.block_count
    dim, n_heads = meta.dim, meta.n_heads
    head_dim = meta.head_dim or (dim // n_heads)
    n_experts = int(meta.expert_count or 60)
    top_k = int(meta.expert_used_count or 4)
    eps, rope_theta = meta.eps, meta.rope_base
    h128_bf16 = make_hadamard_matrix(128, device=dev).to(torch.bfloat16)

    half = head_dim // 2
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, half, dtype=torch.float32, device=dev) / half))
    pos = torch.arange(seq_len, dtype=torch.float32, device=dev)
    freqs = torch.outer(pos, inv_freq)
    cos = torch.cos(freqs).view(1, 1, seq_len, half)
    sin = torch.sin(freqs).view(1, 1, seq_len, half)
    causal = torch.triu(torch.full((1, 1, seq_len, seq_len), float("-inf"), device=dev, dtype=torch.bfloat16), diagonal=1)

    layers_gpu: List[Dict[str, Any]] = []
    kd_params: List[torch.nn.Parameter] = []
    cb_map: Dict[str, torch.nn.Parameter] = {}

    with HPKIAReader(src_hpkia, use_mmap=True) as reader:
        emb_e = reader.index_map["token_embd.weight"]
        emb_raw = reader.read_numpy("token_embd.weight", np.uint8)
        token_embd = dequant_embedding_blob(emb_e.kind, emb_raw, emb_e.rows, emb_e.cols, device=dev).cpu()
        output_norm = reader.read_tensor("output_norm.weight", np.float32, device=dev)
        lm_e = reader.index_map["output.weight.w"]
        lm_fp8 = reader.read_tensor("output.weight.w", np.uint8, device=dev).view(torch.float8_e4m3fn).view(lm_e.rows, lm_e.cols)
        lm_sc = reader.read_tensor("output.weight.s", np.float32, device=dev).to(torch.bfloat16).unsqueeze(1)

        for l in range(n_layers):
            p = f"blk.{l}"
            lg: Dict[str, Any] = {
                "attn_norm": reader.read_tensor(f"{p}.attn_norm.weight", np.float32, device=dev),
                "ffn_norm": reader.read_tensor(f"{p}.ffn_norm.weight", np.float32, device=dev),
                "ffn_gate_inp_shexp": reader.read_tensor(f"{p}.ffn_gate_inp_shexp.weight", np.float32, device=dev),
                "router": reader.read_tensor(f"{p}.router.weight", np.uint16, device=dev, view_dtype=torch.bfloat16, shape=[n_experts, dim]).float(),
                "hot_map": reader.read_tensor(f"{p}.hot_map", np.int32, device="cpu").tolist(),
            }
            for proj in ("attn_q", "attn_k", "attn_v", "attn_output"):
                pe = reader.index_map[f"{p}.{proj}.weight.w"]
                lg[f"{proj}_fp8"] = reader.read_tensor(f"{p}.{proj}.weight.w", np.uint8, device=dev).view(torch.float8_e4m3fn).view(pe.rows, pe.cols)
                lg[f"{proj}_sc"] = reader.read_tensor(f"{p}.{proj}.weight.s", np.float32, device=dev).to(torch.bfloat16).unsqueeze(1)
                if f"{p}.{proj}.bias" in reader.index_map:
                    lg[f"{proj}_b"] = reader.read_tensor(f"{p}.{proj}.bias", np.float32, device=dev).to(torch.bfloat16)
            for sh in ("ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"):
                se = reader.index_map[f"{p}.{sh}.weight.w"]
                lg[f"{sh}_fp8"] = reader.read_tensor(f"{p}.{sh}.weight.w", np.uint8, device=dev).view(torch.float8_e4m3fn).view(se.rows, se.cols)
                lg[f"{sh}_sc"] = reader.read_tensor(f"{p}.{sh}.weight.s", np.float32, device=dev).to(torch.bfloat16).unsqueeze(1)
            for ex in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
                cb_name = f"{p}.{ex}.cb"
                cb_t = reader.read_tensor(cb_name, np.uint16, device=dev, view_dtype=torch.bfloat16, shape=[3, 256, 8]).float()
                cb_p = torch.nn.Parameter(cb_t)
                kd_params.append(cb_p)
                cb_map[cb_name] = cb_p
                pk12_e = reader.index_map[f"{p}.{ex}.pk12"]
                pk3_e = reader.index_map[f"{p}.{ex}.pk3"]
                rblk_e = reader.index_map[f"{p}.{ex}.rblk"]
                lg[ex] = {
                    "pk12": reader.read_tensor(f"{p}.{ex}.pk12", np.uint16, device=dev, shape=pk12_e.shape),
                    "pk3": reader.read_tensor(f"{p}.{ex}.pk3", np.uint8, device=dev, shape=pk3_e.shape),
                    "rblk": reader.read_tensor(f"{p}.{ex}.rblk", np.uint16, device=dev, view_dtype=torch.bfloat16, shape=rblk_e.shape),
                    "cb": cb_p,
                }
            layers_gpu.append(lg)

    def rms_b(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()).to(x.dtype)

    def run_layer(lg: Dict[str, Any], H_in: torch.Tensor) -> torch.Tensor:
        B_cur, S_cur, _ = H_in.shape
        hn = rms_b(H_in, lg["attn_norm"])
        wq = lg["attn_q_fp8"].to(torch.bfloat16) * lg["attn_q_sc"]
        wk = lg["attn_k_fp8"].to(torch.bfloat16) * lg["attn_k_sc"]
        wv = lg["attn_v_fp8"].to(torch.bfloat16) * lg["attn_v_sc"]
        wo = lg["attn_output_fp8"].to(torch.bfloat16) * lg["attn_output_sc"]
        q = F.linear(hn, wq, lg.get("attn_q_b")).view(B_cur, S_cur, n_heads, head_dim).transpose(1, 2)
        k = F.linear(hn, wk, lg.get("attn_k_b")).view(B_cur, S_cur, n_heads, head_dim).transpose(1, 2)
        v = F.linear(hn, wv, lg.get("attn_v_b")).view(B_cur, S_cur, n_heads, head_dim).transpose(1, 2)
        q = rope_split_half_single(q, cos, sin)
        k = rope_split_half_single(k, cos, sin)
        ao = F.scaled_dot_product_attention(q, k, v, attn_mask=causal).transpose(1, 2).contiguous().view(B_cur, S_cur, dim)
        H_mid = H_in + F.linear(ao, wo)

        hn2 = rms_b(H_mid, lg["ffn_norm"]).view(-1, dim)
        wgs = lg["ffn_gate_shexp_fp8"].to(torch.bfloat16) * lg["ffn_gate_shexp_sc"]
        wus = lg["ffn_up_shexp_fp8"].to(torch.bfloat16) * lg["ffn_up_shexp_sc"]
        wds = lg["ffn_down_shexp_fp8"].to(torch.bfloat16) * lg["ffn_down_shexp_sc"]
        sh_mid = F.silu(F.linear(hn2, wgs)) * F.linear(hn2, wus)
        sh_out = F.linear(sh_mid, wds) * torch.sigmoid(F.linear(hn2.float(), lg["ffn_gate_inp_shexp"].unsqueeze(0))).to(torch.bfloat16)

        with torch.no_grad():
            r_probs = F.softmax(F.linear(hn2.float(), lg["router"]), dim=-1)
            tw, ti = torch.topk(r_probs, top_k, dim=-1)
            active_exps = torch.unique(ti).tolist()

        hot_map = lg["hot_map"]
        ge, ue, de = lg["ffn_gate_exps"], lg["ffn_up_exps"], lg["ffn_down_exps"]
        hn2_rot = (hn2.view(-1, 128) @ h128_bf16).view(-1, dim)
        moe_out = torch.zeros_like(hn2)
        for e in active_exps:
            hs = hot_map[e]
            pk3_g = ge["pk3"][hs] if hs >= 0 else None
            pk3_u = ue["pk3"][hs] if hs >= 0 else None
            pk3_d = de["pk3"][hs] if hs >= 0 else None
            wg_rot = _dequant_moe_expert_rot_diff(ge["pk12"][e], pk3_g, ge["rblk"][e], ge["cb"])
            wu_rot = _dequant_moe_expert_rot_diff(ue["pk12"][e], pk3_u, ue["rblk"][e], ue["cb"])
            wd_rot = _dequant_moe_expert_rot_diff(de["pk12"][e], pk3_d, de["rblk"][e], de["cb"])
            tok_idx, slot_idx = torch.where(ti == e)
            x_e = hn2_rot[tok_idx]
            mid_e = F.silu(F.linear(x_e, wg_rot)) * F.linear(x_e, wu_rot)
            mid_e_rot = (mid_e.view(-1, 128) @ h128_bf16).view(mid_e.shape)
            out_e = F.linear(mid_e_rot, wd_rot) * tw[tok_idx, slot_idx].to(torch.bfloat16).unsqueeze(1)
            moe_out = moe_out.index_add(0, tok_idx, out_e)

        return H_mid + (sh_out + moe_out).view(B_cur, S_cur, dim)

    def eval_dkl() -> Tuple[float, float]:
        kls, hits, tot = [], 0, 0
        with torch.no_grad():
            for i in range(len(seqs)):
                ids_b = torch.tensor([seqs[i]], dtype=torch.long)
                H = token_embd[ids_b].to(device=dev, dtype=torch.bfloat16)
                for lg in layers_gpu:
                    H = run_layer(lg, H)
                logits = F.linear(rms_b(H, output_norm), lm_fp8.to(torch.bfloat16) * lm_sc).float()
                ref = ref_logits_cpu[i : i + 1].to(dev).float()
                p_dist = F.softmax(ref, dim=-1)
                lp = F.log_softmax(ref, dim=-1)
                lq = F.log_softmax(logits, dim=-1)
                kls.append((p_dist * (lp - lq)).sum(dim=-1).mean().item())
                hits += int((ref.argmax(dim=-1) == logits.argmax(dim=-1)).sum().item())
                tot += logits.shape[0] * logits.shape[1]
        return float(np.mean(kls)), 100.0 * hits / max(tot, 1)

    kl_before, top1_before = eval_dkl()
    opt = torch.optim.AdamW(kd_params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)

    for step in range(steps):
        opt.zero_grad()
        idx0 = step % len(seqs)
        ids_b = torch.tensor([seqs[idx0]], dtype=torch.long)
        H = token_embd[ids_b].to(device=dev, dtype=torch.bfloat16)
        for lg in layers_gpu:
            H = checkpoint(lambda x, _lg=lg: run_layer(_lg, x), H, use_reentrant=False)
        logits = F.linear(rms_b(H, output_norm), lm_fp8.to(torch.bfloat16) * lm_sc).float().view(-1, lm_fp8.shape[0])
        ref_lp = F.log_softmax(ref_logits_cpu[idx0 : idx0 + 1].to(dev).float().view(-1, lm_fp8.shape[0]), dim=-1)
        stu_lp = F.log_softmax(logits, dim=-1)
        loss = F.kl_div(stu_lp, ref_lp, log_target=True, reduction="batchmean")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(kd_params, 1.0)
        opt.step()
        sched.step()
        if verbose and ((step + 1) % 5 == 0 or step == 0 or step == steps - 1):
            print(f"  [MoE V12 KD {step + 1}/{steps}] KL_loss={loss.item():.5f}", flush=True)

    kl_after, top1_after = eval_dkl()
    save_kd_hpkia_moe(src_hpkia, out_hpkia, cb_map, kd_steps_added=steps)
    return {
        "stage": "v12_kd_moe",
        "out_path": str(out_hpkia),
        "steps": steps,
        "trainable_codebooks": len(cb_map),
        "kl_before": round(kl_before, 5),
        "kl_after": round(kl_after, 5),
        "top1_before": round(top1_before, 2),
        "top1_after": round(top1_after, 2),
        "elapsed_s": round(time.time() - t_start, 2),
    }


def distill_hpkia(
    src_hpkia: str,
    out_hpkia: str,
    teacher_gguf: str,
    method: str = "v12_kd",
    steps: int = 50,
    lr: Optional[float] = None,
    train_from: Union[int, str] = "auto",
    seq_len: int = 48,
    max_seqs: int = 16,
    ref_cache_path: Optional[str] = None,
    device: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Unified dispatcher for V11 GPTQ-RVQ and V12 Codebook KD (Dense & MoE)."""
    local_teacher = resolve_model_source(teacher_gguf)
    if method in ("v11_gptq", "p3d", "p3d_plus"):
        return run_v11_gptq_pack(local_teacher, out_hpkia, profile=method, device=device, verbose=verbose)
    header, _ = read_hpkia_header(src_hpkia)
    if header.meta.arch == "qwen2moe":
        return distill_moe_v12_kd(
            src_hpkia=src_hpkia,
            out_hpkia=out_hpkia,
            teacher_gguf=local_teacher,
            steps=steps,
            lr=5e-3 if lr is None else lr,
            seq_len=seq_len,
            max_seqs=max_seqs,
            ref_cache_path=ref_cache_path,
            device=device,
            verbose=verbose,
        )
    return distill_dense_v12_kd(
        src_hpkia=src_hpkia,
        out_hpkia=out_hpkia,
        teacher_gguf=local_teacher,
        steps=steps,
        lr=2e-3 if lr is None else lr,
        train_from=train_from,
        seq_len=seq_len,
        max_seqs=max_seqs,
        ref_cache_path=ref_cache_path,
        device=device,
        verbose=verbose,
    )


class DistillerStage(OptimizerStage):
    """Implements OptimizerStage for V11 GPTQ and V12 Codebook KD."""

    def __init__(
        self,
        src_hpkia: Optional[str] = None,
        method: str = "v12_kd",
        lr: Optional[float] = None,
        train_from: Union[int, str] = "auto",
        seq_len: int = 48,
        max_seqs: int = 16,
        device: Optional[str] = None,
        verbose: bool = True,
    ):
        self.src_hpkia = src_hpkia
        self.method = method
        self.lr = lr
        self.train_from = train_from
        self.seq_len = seq_len
        self.max_seqs = max_seqs
        self.device = device
        self.verbose = verbose

    def run(self, src_gguf: str, out_hpkia: str, profile: str = "p3c", steps: int = 50) -> Dict[str, Any]:
        if self.method == "v11_gptq" or profile == "v11_gptq":
            return run_v11_gptq_pack(resolve_model_source(src_gguf), out_hpkia, device=self.device, verbose=self.verbose)
        if not self.src_hpkia:
            raise ValueError("DistillerStage(method='v12_kd') requires src_hpkia to be provided.")
        return distill_hpkia(
            src_hpkia=self.src_hpkia,
            out_hpkia=out_hpkia,
            teacher_gguf=src_gguf,
            method="v12_kd",
            steps=steps,
            lr=self.lr,
            train_from=self.train_from,
            seq_len=self.seq_len,
            max_seqs=self.max_seqs,
            device=self.device,
            verbose=self.verbose,
        )
