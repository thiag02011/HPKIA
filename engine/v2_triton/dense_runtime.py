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

"""HPKIA v2.0 Hardware-Aware Dense Runtime (Qwen2.5 & Qwen3 with QK-Norm).

Implements RF-03, RNF-02, RNF-03, and BaseCartridgeRuntime:
  - Pure binary `HPKIA` loading via `mmap` (zero pickle)
  - Automatic VRAM-aware `max_seq` negotiation (`auto` or explicit)
  - Automatic `Full` (`CUDA free >= 400 MB`) vs `Chunk512` (`< 400 MB`) prefill scratchpad
  - `CUDAGraph` M=1 decode with Champion Multi-row G=8 & Fused RMSNorm+FWHT128 kernels
  - Qwen2 (QKV biases) and Qwen3 (`QK-Norm`, no biases) support
  - Token-by-token streaming (`generate_stream`) with greedy or temp/top-p/top-k sampling
"""

from __future__ import annotations

import math
import os
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
import triton

from .contracts import (
    BaseCartridgeRuntime,
    HPKIAMeta,
    PREFILL_FREE_VRAM_THRESHOLD_MB,
    WDDM_SAFE_RESERVE_MB,
)
from .converter import quantize_attn_fp8
from .env_check import ensure_supported_platform
from .format import (
    GGUFBPE,
    HPKIAReader,
    apply_rope,
    dequant_embedding_blob,
    make_hadamard_matrix,
    rms_norm,
)
from .kernels import (
    fp8_attn_matvec_kernel,
    fused_rmsnorm_fwht128_kernel,
    fwht128_bf16_kernel,
    gqa_sdpa_decode_kernel,
    rvq_fused_gate_up_silu_l2_kernel,
    rvq_fused_gate_up_silu_l3_kernel,
    rvq_g8_dequant_bf16_any_kernel,
    rvq_g8_multirow_kernel,
    rvq_u64_sk_local128_bv128_evict_kernel,
    rvq_u64_sk_local128_l3_bv128_kernel,
)


# ---------------------------------------------------------------------------
# Hardware-Aware Policies & Sampling Helpers
# ---------------------------------------------------------------------------
def negotiate_kv_dtype(
    meta: HPKIAMeta,
    free_vram_mb: float,
    requested: Union[str, bool] = "auto",
    requested_max_seq: Union[int, str] = "auto",
    support_status: str = "cuda_supported",
    reserve_mb: float = WDDM_SAFE_RESERVE_MB,
) -> bool:
    """Returns `kv_fp8` (True=FP8, False=BF16). Prefers BF16 whenever headroom allows."""
    if isinstance(requested, bool):
        return requested
    req = str(requested).strip().lower()
    if req == "fp8":
        return True
    if req == "bf16":
        return False
    if req != "auto":
        raise ValueError(f"Unsupported kv_dtype {requested!r}. Expected 'auto', 'fp8', or 'bf16'.")

    if support_status == "rocm_linux_experimental":
        return False

    head_dim = meta.head_dim or (meta.dim // meta.n_heads)
    seq_target = int(requested_max_seq) if requested_max_seq != "auto" else 2048
    kv_bf16_mb = (2 * meta.block_count * meta.n_kv * head_dim * 2 * seq_target) / (1024.0 ** 2)
    # Use BF16 when VRAM headroom after weights is ample (>= 2 GB, e.g. 3B/7B or >= 12 GB GPUs)
    # and still leaves enough VRAM for Full prefill + WDDM reserve.
    if free_vram_mb >= 2000.0 and (free_vram_mb - kv_bf16_mb - reserve_mb) >= PREFILL_FREE_VRAM_THRESHOLD_MB:
        return False
    return True


def negotiate_max_seq(
    meta: HPKIAMeta,
    free_vram_mb: float,
    kv_fp8: bool = True,
    requested: Union[int, str] = "auto",
    reserve_mb: float = WDDM_SAFE_RESERVE_MB,
) -> int:
    """Computes a safe context window `max_seq` respecting WDDM / GPU VRAM budget."""
    if requested != "auto":
        val = int(requested)
        if val < 32:
            raise ValueError(f"max_seq must be >= 32, got {val}")
        return val

    head_dim = meta.head_dim or (meta.dim // meta.n_heads)
    bytes_per_elem = 1 if kv_fp8 else 2
    kv_bytes_per_tok = 2 * meta.block_count * meta.n_kv * head_dim * bytes_per_elem
    avail_bytes = max(0.0, (free_vram_mb - reserve_mb) * (1024 ** 2))
    max_possible = int(avail_bytes // max(kv_bytes_per_tok, 1))

    for candidate in (8192, 4096, 2048, 1024, 512, 256):
        if max_possible >= candidate:
            return candidate
    return 256


def negotiate_prefill_mode(
    free_vram_mb: float,
    requested: str = "auto",
    threshold_mb: float = PREFILL_FREE_VRAM_THRESHOLD_MB,
) -> Tuple[str, int]:
    """Selects `Full` (chunk=0) vs `Chunk512` (chunk=512) per RF-03."""
    req = requested.lower()
    if req == "auto":
        if free_vram_mb >= threshold_mb:
            return "Full", 0
        return "Chunk512", 512
    if req == "full":
        return "Full", 0
    if req == "chunk512":
        return "Chunk512", 512
    raise ValueError(f"Unsupported prefill_mode {requested!r}. Expected 'auto', 'full', or 'chunk512'.")


def apply_repetition_penalty(
    logits: torch.Tensor,
    seen_tokens: Optional[Sequence[int]] = None,
    penalty: float = 1.0,
) -> torch.Tensor:
    """Applies HuggingFace-style repetition penalty to 1D logits."""
    p = float(penalty)
    if p == 1.0 or not seen_tokens:
        return logits
    out = logits.float().clone()
    vocab = out.numel()
    uniq = sorted({int(t) for t in seen_tokens if 0 <= int(t) < vocab})
    if not uniq:
        return out
    idx = torch.tensor(uniq, device=out.device, dtype=torch.long)
    vals = out.index_select(0, idx)
    penalized = torch.where(vals < 0.0, vals * p, vals / p)
    out.index_copy_(0, idx, penalized)
    return out


def sample_next_token(
    logits: torch.Tensor,
    temp: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 0,
    repetition_penalty: float = 1.0,
    seen_tokens: Optional[Sequence[int]] = None,
) -> int:
    """Samples next token ID from 1D logits (greedy when temp <= 0)."""
    adj_logits = apply_repetition_penalty(logits, seen_tokens=seen_tokens, penalty=repetition_penalty)
    adj_logits = torch.nan_to_num(adj_logits.float(), nan=-1e9, posinf=1e4, neginf=-1e9)
    if temp <= 0.0:
        return int(torch.argmax(adj_logits).item())

    scaled = adj_logits / max(float(temp), 1e-5)
    if top_k > 0 and top_k < scaled.numel():
        top_vals, _ = torch.topk(scaled, top_k)
        scaled = scaled.masked_fill(scaled < top_vals[-1], float("-inf"))

    probs = F.softmax(scaled, dim=-1)
    if not torch.isfinite(probs).all() or float(probs.sum().item()) <= 0.0:
        return int(torch.argmax(adj_logits).item())
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cumsum = torch.cumsum(sorted_probs, dim=-1)
        remove = cumsum - sorted_probs > top_p
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum().clamp(min=1e-12)
        pick = torch.multinomial(sorted_probs, 1)
        return int(sorted_idx[pick].item())

    return int(torch.multinomial(probs, 1).item())


# ---------------------------------------------------------------------------
# DenseRuntime (BaseCartridgeRuntime)
# ---------------------------------------------------------------------------
class DenseRuntime(BaseCartridgeRuntime):
    """Hardware-aware Triton runtime for Dense Qwen2.5 and Qwen3 `.hpkia v2.0` cartridges."""

    def __init__(
        self,
        hpkia_path: Optional[str] = None,
        max_seq: Union[int, str] = "auto",
        kv_fp8: Union[bool, str] = "auto",
        prefill_mode: str = "auto",
        verbose: bool = True,
        allow_unsupported: bool = False,
    ):
        self.verbose = verbose
        self.allow_unsupported = allow_unsupported
        self.hpkia_path: Optional[str] = None
        self.meta: Optional[HPKIAMeta] = None
        self.prefill_mode: str = "Full"
        self.dequant_chunk_n: int = 0
        self.max_seq: int = 0
        self.kv_fp8: bool = True if kv_fp8 == "auto" else bool(kv_fp8)
        self._last_tps: float = 0.0
        self._last_tokens: int = 0
        self._size_mb: float = 0.0
        self._loaded: bool = False
        if hpkia_path is not None:
            self.load(hpkia_path, max_seq=max_seq, kv_fp8=kv_fp8, prefill_mode=prefill_mode)

    @torch.no_grad()
    def load(
        self,
        path: str,
        max_seq: Union[int, str] = "auto",
        kv_fp8: Union[bool, str] = "auto",
        prefill_mode: str = "auto",
    ) -> "DenseRuntime":
        if not torch.cuda.is_available():
            raise RuntimeError("DenseRuntime requires a CUDA/ROCm GPU.")
        sys_env = ensure_supported_platform(allow_unsupported=self.allow_unsupported)
        if self.verbose:
            print(
                f"System: {sys_env.os_name} ({sys_env.cpu_arch}) | CPU={sys_env.cpu_name} ({sys_env.cpu_cores}c) | "
                f"RAM={sys_env.ram_total_mb:.0f} MB | GPU={sys_env.gpu_name} [{sys_env.backend}] | policy={sys_env.support_status}",
                flush=True,
            )

        t0 = time.time()
        self.hpkia_path = str(path)
        self._size_mb = os.path.getsize(path) / (1024 ** 2)

        norms: Dict[str, torch.Tensor] = {}
        objs: Dict[str, Dict[str, Any]] = {}
        seen = set()
        max_elems = 0

        with HPKIAReader(path, use_mmap=True) as reader:
            meta = reader.header.meta
            self.meta = meta
            idx_map = reader.index_map

            emb_e = idx_map["token_embd.weight"]
            emb_raw = reader.read_numpy("token_embd.weight", np.uint8)
            embd_host = dequant_embedding_blob(emb_e.kind, emb_raw, emb_e.rows, emb_e.cols, device="cuda").cpu()
            torch.cuda.empty_cache()
            try:
                embd_cpu = embd_host.pin_memory()
            except Exception:
                embd_cpu = embd_host

            for e in reader.header.index:
                name = e.name
                if e.kind == "f32":
                    norms[name] = reader.read_tensor(name, np.float32, device="cuda")
                elif e.kind == "fp8":
                    base = name.rsplit(".", 1)[0]
                    if base in seen:
                        continue
                    seen.add(base)
                    max_elems = max(max_elems, e.rows * e.cols)
                    objs[base] = {
                        "kind": "fp8",
                        "rows": e.rows,
                        "cols": e.cols,
                        "w": reader.read_tensor(f"{base}.w", np.uint8, device="cuda").view(torch.float8_e4m3fn),
                        "s": reader.read_tensor(f"{base}.s", np.float32, device="cuda"),
                    }
                elif e.kind in ("rvq_g4_l2", "rvq_g4_l3"):
                    base = name.rsplit(".", 1)[0]
                    if base in seen:
                        continue
                    seen.add(base)
                    st = 3 if e.kind == "rvq_g4_l3" else 2
                    max_elems = max(max_elems, e.rows * e.cols)
                    objs[base] = {
                        "kind": e.kind,
                        "stages": st,
                        "rows": e.rows,
                        "cols": e.cols,
                        "sk": reader.read_tensor(f"{base}.sk", np.uint16, device="cuda").view(torch.bfloat16).view(torch.int64),
                        "rblk": reader.read_tensor(f"{base}.rblk", np.uint16, device="cuda").view(torch.bfloat16),
                        "t": [reader.read_tensor(f"{base}.t{i}", np.int64, device="cuda") for i in range(st)],
                        "i": [reader.read_tensor(f"{base}.i{i}", np.uint8, device="cuda") for i in range(st)],
                    }
                elif e.kind in ("rvq_g8_l2", "rvq_g8_l3", "rvq_g8_l4"):
                    base = name.rsplit(".", 1)[0]
                    if base in seen:
                        continue
                    seen.add(base)
                    st = int(e.kind[-1])
                    if base != "output.weight":
                        max_elems = max(max_elems, e.rows * e.cols)
                    idxs = [reader.read_tensor(f"{base}.i{i}", np.uint8, device="cuda") for i in range(st)]
                    pk = idxs[0].to(torch.int32)
                    for s_i in range(1, st):
                        pk = pk | (idxs[s_i].to(torch.int32) << (8 * s_i))
                    if st <= 2:
                        pk = pk.to(torch.uint16)
                    del idxs
                    tl_list = [reader.read_tensor(f"{base}.tl{i}", np.int64, device="cuda") for i in range(st)]
                    th_list = [reader.read_tensor(f"{base}.th{i}", np.int64, device="cuda") for i in range(st)]
                    while len(tl_list) < 4:
                        tl_list.append(tl_list[0])
                        th_list.append(th_list[0])
                    objs[base] = {
                        "kind": e.kind,
                        "stages": st,
                        "rows": e.rows,
                        "cols": e.cols,
                        "sk": reader.read_tensor(f"{base}.sk", np.uint16, device="cuda").view(torch.bfloat16).view(torch.int64),
                        "rblk": reader.read_tensor(f"{base}.rblk", np.uint16, device="cuda").view(torch.bfloat16),
                        "pk": pk,
                        "tl": tl_list,
                        "th": th_list,
                    }

        if "output.weight" not in objs:
            lm_w, lm_s = quantize_attn_fp8(embd_cpu.cuda())
            lm_head = {"kind": "fp8", "rows": embd_cpu.shape[0], "cols": embd_cpu.shape[1], "w": lm_w, "s": lm_s}
            torch.cuda.empty_cache()
        else:
            lm_head = objs["output.weight"]

        max_cols = max((o["cols"] for o in objs.values()), default=0)
        self.max_elems = max_elems
        self.max_cols = max_cols
        self.embd_cpu = embd_cpu
        self.tok = GGUFBPE(meta.tokens, meta.merges)
        self.eos_ids = self.tok.eos_ids(extra_eos_id=meta.eos_token_id)

        free_after_weights_mb = torch.cuda.mem_get_info()[0] / (1024 ** 2)
        self.kv_fp8 = negotiate_kv_dtype(
            meta,
            free_after_weights_mb,
            requested=kv_fp8,
            requested_max_seq=max_seq,
            support_status=sys_env.support_status,
        )
        if self.verbose and sys_env.support_status == "rocm_linux_experimental" and self.kv_fp8:
            print(
                "[WARNING] AMD ROCm (Linux): RDNA3 GPUs lack native FP8; pass --kv-dtype bf16 if FP8 fails.",
                flush=True,
            )
        resolved_max_seq = negotiate_max_seq(meta, free_after_weights_mb, kv_fp8=self.kv_fp8, requested=max_seq)
        self.max_seq = resolved_max_seq

        n_layers = meta.block_count
        dim, ffn_dim = meta.dim, meta.ffn_dim
        n_heads, n_kv = meta.n_heads, meta.n_kv
        head_dim = meta.head_dim or (objs["blk.0.attn_q.weight"]["rows"] // n_heads)
        q_dim = n_heads * head_dim
        eps, rope_base = meta.eps, meta.rope_base

        inv_freq = 1.0 / (rope_base ** (torch.arange(0, head_dim, 2, device="cuda", dtype=torch.float32) / head_dim))
        pos = torch.arange(resolved_max_seq, device="cuda", dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos_tab = emb.cos().to(torch.bfloat16)
        sin_tab = emb.sin().to(torch.bfloat16)

        kv_dt = torch.float8_e4m3fn if self.kv_fp8 else torch.bfloat16
        self.k_cache = torch.zeros((n_layers, n_kv, resolved_max_seq, head_dim), device="cuda", dtype=kv_dt)
        self.v_cache = torch.zeros((n_layers, n_kv, resolved_max_seq, head_dim), device="cuda", dtype=kv_dt)
        self.x_in = torch.empty(dim, device="cuda", dtype=torch.bfloat16)
        x_rot_d = torch.empty(dim, device="cuda", dtype=torch.bfloat16)
        x_rot_q = torch.empty(q_dim, device="cuda", dtype=torch.bfloat16)
        x_rot_f = torch.empty(ffn_dim, device="cuda", dtype=torch.bfloat16)
        qb = torch.empty(q_dim, device="cuda", dtype=torch.float32)
        kb = torch.empty(n_kv * head_dim, device="cuda", dtype=torch.float32)
        vb = torch.empty(n_kv * head_dim, device="cuda", dtype=torch.float32)
        ob = torch.empty(dim, device="cuda", dtype=torch.float32)
        ao_buf = torch.empty((n_heads, head_dim), device="cuda", dtype=torch.bfloat16)
        ffn_mid = torch.empty(ffn_dim, device="cuda", dtype=torch.bfloat16)
        gb = torch.empty(ffn_dim, device="cuda", dtype=torch.float32)
        ub = torch.empty(ffn_dim, device="cuda", dtype=torch.float32)
        db = torch.empty(dim, device="cuda", dtype=torch.float32)
        logits_buf = torch.empty(lm_head["rows"], device="cuda", dtype=torch.float32)

        def run_lin(o: Dict[str, Any], x1: torch.Tensor, xr1: torch.Tensor, out_f32: torch.Tensor) -> None:
            r, c = o["rows"], o["cols"]
            if o["kind"] == "fp8":
                fp8_attn_matvec_kernel[(r,)](o["w"], o["s"], x1, out_f32, r, c, BLOCK_K=256)
            elif o["kind"] == "rvq_g4_l3":
                rvq_u64_sk_local128_l3_bv128_kernel[(r,)](
                    o["i"][0], o["t"][0], o["i"][1], o["t"][1], o["i"][2], o["t"][2],
                    o["rblk"], xr1.view(torch.int64), o["sk"], out_f32, r, c, BLOCK_V=128,
                )
            elif o["kind"] == "rvq_g4_l2":
                rvq_u64_sk_local128_bv128_evict_kernel[(r,)](
                    o["i"][0], o["t"][0], o["i"][1], o["t"][1],
                    o["rblk"], xr1.view(torch.int64), o["sk"], out_f32, r, c, BLOCK_V=128,
                )
            else:
                bn = 16 if o["stages"] <= 2 else 8
                rvq_g8_multirow_kernel[(triton.cdiv(r, bn),)](
                    o["pk"], o["tl"][0], o["th"][0], o["tl"][1], o["th"][1], o["tl"][2], o["th"][2], o["tl"][3], o["th"][3],
                    o["rblk"], xr1.view(torch.int64), o["sk"], out_f32, r, c, STAGES=o["stages"], BLOCK_N=bn, BLOCK_V8=64,
                )

        attn_needs_fwht = objs["blk.0.attn_q.weight"]["kind"] != "fp8"
        self.rope_interleaved = meta.arch in ("llama", "mistral")
        rope_interleaved = self.rope_interleaved
        bdim_d = triton.next_power_of_2(dim)
        gqa_group = n_heads // n_kv
        attn_scale = 1.0 / math.sqrt(head_dim)

        def decode_step(pos_t: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            x = self.x_in
            cos = cos_tab.index_select(0, pos_t).view(1, 1, 1, head_dim)
            sin = sin_tab.index_select(0, pos_t).view(1, 1, 1, head_dim)
            for i in range(n_layers):
                p = f"blk.{i}"
                if attn_needs_fwht:
                    fused_rmsnorm_fwht128_kernel[(1,)](x, norms[f"{p}.attn_norm.weight"], x_rot_d, eps, dim, bdim_d)
                    h = x_rot_d
                else:
                    h = rms_norm(x, norms[f"{p}.attn_norm.weight"], eps)
                run_lin(objs[f"{p}.attn_q.weight"], h, x_rot_d, qb)
                run_lin(objs[f"{p}.attn_k.weight"], h, x_rot_d, kb)
                run_lin(objs[f"{p}.attn_v.weight"], h, x_rot_d, vb)
                q = (qb.to(torch.bfloat16) + norms[f"{p}.attn_q.bias"].to(torch.bfloat16) if f"{p}.attn_q.bias" in norms else qb.to(torch.bfloat16)).view(1, n_heads, 1, head_dim)
                k = (kb.to(torch.bfloat16) + norms[f"{p}.attn_k.bias"].to(torch.bfloat16) if f"{p}.attn_k.bias" in norms else kb.to(torch.bfloat16)).view(1, n_kv, 1, head_dim)
                v = (vb.to(torch.bfloat16) + norms[f"{p}.attn_v.bias"].to(torch.bfloat16) if f"{p}.attn_v.bias" in norms else vb.to(torch.bfloat16)).view(1, n_kv, 1, head_dim)
                if f"{p}.attn_q_norm.weight" in norms:
                    q = rms_norm(q, norms[f"{p}.attn_q_norm.weight"], eps)
                if f"{p}.attn_k_norm.weight" in norms:
                    k = rms_norm(k, norms[f"{p}.attn_k_norm.weight"], eps)
                q, k = apply_rope(q, k, cos, sin, interleaved=self.rope_interleaved)
                if self.kv_fp8:
                    self.k_cache[i].view(torch.uint8).index_copy_(1, pos_t, k.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).view(n_kv, 1, head_dim))
                    self.v_cache[i].view(torch.uint8).index_copy_(1, pos_t, v.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).view(n_kv, 1, head_dim))
                else:
                    self.k_cache[i].index_copy_(1, pos_t, k.view(n_kv, 1, head_dim))
                    self.v_cache[i].index_copy_(1, pos_t, v.view(n_kv, 1, head_dim))
                gqa_sdpa_decode_kernel[(n_heads,)](
                    q.contiguous(),
                    self.k_cache[i],
                    self.v_cache[i],
                    ao_buf,
                    pos_t,
                    gqa_group,
                    head_dim,
                    resolved_max_seq,
                    attn_scale,
                    64,
                )
                ao = ao_buf.view(q_dim)
                if attn_needs_fwht:
                    fwht128_bf16_kernel[(q_dim // 128,)](ao, x_rot_q)
                run_lin(objs[f"{p}.attn_output.weight"], ao, x_rot_q, ob)
                x = x + ob.to(torch.bfloat16)

                fused_rmsnorm_fwht128_kernel[(1,)](x, norms[f"{p}.ffn_norm.weight"], x_rot_d, eps, dim, bdim_d)
                fg = objs[f"{p}.ffn_gate.weight"]
                fu = objs[f"{p}.ffn_up.weight"]
                if fg["kind"] == "rvq_g4_l3":
                    rvq_fused_gate_up_silu_l3_kernel[(ffn_dim,)](
                        fg["i"][0], fg["t"][0], fg["i"][1], fg["t"][1], fg["i"][2], fg["t"][2], fg["rblk"], fg["sk"],
                        fu["i"][0], fu["t"][0], fu["i"][1], fu["t"][1], fu["i"][2], fu["t"][2], fu["rblk"], fu["sk"],
                        x_rot_d.view(torch.int64), ffn_mid, ffn_dim, dim, BLOCK_V=128,
                    )
                elif fg["kind"] == "rvq_g4_l2":
                    rvq_fused_gate_up_silu_l2_kernel[(ffn_dim,)](
                        fg["i"][0], fg["t"][0], fg["i"][1], fg["t"][1], fg["rblk"], fg["sk"],
                        fu["i"][0], fu["t"][0], fu["i"][1], fu["t"][1], fu["rblk"], fu["sk"],
                        x_rot_d.view(torch.int64), ffn_mid, ffn_dim, dim, BLOCK_V=128,
                    )
                else:
                    run_lin(fg, x_rot_d, x_rot_d, gb)
                    run_lin(fu, x_rot_d, x_rot_d, ub)
                    ffn_mid.copy_((F.silu(gb) * ub).to(torch.bfloat16))

                fwht128_bf16_kernel[(ffn_dim // 128,)](ffn_mid, x_rot_f)
                run_lin(objs[f"{p}.ffn_down.weight"], ffn_mid, x_rot_f, db)
                x = x + db.to(torch.bfloat16)

            if lm_head["kind"] != "fp8":
                fused_rmsnorm_fwht128_kernel[(1,)](x, norms["output_norm.weight"], x_rot_d, eps, dim, bdim_d)
                run_lin(lm_head, x_rot_d, x_rot_d, logits_buf)
            else:
                x_out = rms_norm(x, norms["output_norm.weight"], eps)
                run_lin(lm_head, x_out, x_rot_d, logits_buf)
            return torch.argmax(logits_buf)

        self.pos_t = torch.tensor([0], device="cuda", dtype=torch.long)
        self.mask = torch.full((1, 1, 1, resolved_max_seq), float("-inf"), device="cuda", dtype=torch.bfloat16)
        warmup_tok = min(100, embd_cpu.shape[0] - 1)
        self.x_in.copy_(self.embd_cpu[warmup_tok])
        self.mask[0, 0, 0, 0] = 0.0
        decode_step(self.pos_t, self.mask)
        torch.cuda.synchronize()

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                decode_step(self.pos_t, self.mask)
        torch.cuda.current_stream().wait_stream(s)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out_tok = decode_step(self.pos_t, self.mask)
        torch.cuda.synchronize()

        self.norms, self.objs, self.lm_head = norms, objs, lm_head
        self.n_layers, self.dim, self.n_heads, self.n_kv = n_layers, dim, n_heads, n_kv
        self.head_dim, self.q_dim, self.eps = head_dim, q_dim, eps
        self.rope_interleaved = rope_interleaved
        self.cos_tab, self.sin_tab = cos_tab, sin_tab

        # RF-03: Measure CUDA free post-allocation of weights + KV-Cache + CUDAGraph
        free_mb_pre = torch.cuda.mem_get_info()[0] / (1024 ** 2)
        mode_name, chunk_n = negotiate_prefill_mode(free_mb_pre, requested=prefill_mode)
        self.prefill_mode = mode_name
        self.dequant_chunk_n = chunk_n
        if chunk_n == 0:
            self.w_scratch = torch.empty(max(self.max_elems, 1), device="cuda", dtype=torch.bfloat16)
        else:
            self.w_scratch = torch.empty(max(chunk_n * self.max_cols, 1), device="cuda", dtype=torch.bfloat16)

        self.attn_needs_fwht = attn_needs_fwht
        self.h128_bf16 = make_hadamard_matrix(128, device="cuda").to(torch.bfloat16)
        self.run_lin, self.x_rot_d, self.logits_buf = run_lin, x_rot_d, logits_buf
        self._loaded = True

        free_b, _ = torch.cuda.mem_get_info()
        if self.verbose:
            print(
                f"HPKIA v2 Dense ready ({os.path.basename(path)}) in {time.time() - t0:.1f}s | "
                f"arch={meta.arch} profile={meta.profile} max_seq={self.max_seq} kv={'FP8' if self.kv_fp8 else 'BF16'} "
                f"prefill={self.prefill_mode} ({self.w_scratch.numel() * 2 / (1024 ** 2):.1f} MB) | "
                f"CUDA free={free_b / (1024 ** 2):.0f} MB",
                flush=True,
            )
        return self

    @torch.no_grad()
    def _prefill_lin(self, o: Dict[str, Any], x_bf16: torch.Tensor, xr_bf16: torch.Tensor) -> torch.Tensor:
        r, c = o["rows"], o["cols"]
        kind = o["kind"]
        if kind == "fp8":
            w_fp8 = o["w"].view(r, c).to(torch.bfloat16)
            sc = o["s"]
            if sc.numel() == r:
                w = w_fp8 * sc.view(r, 1).to(torch.bfloat16)
            else:
                blk_k = c // (sc.numel() // r)
                w = (w_fp8.view(r, -1, blk_k) * sc.view(r, -1, 1).to(torch.bfloat16)).view(r, c)
            return F.linear(x_bf16, w)
        if kind in ("rvq_g4_l2", "rvq_g4_l3"):
            st = 3 if kind == "rvq_g4_l3" else 2
            cb0 = o["t"][0].view(torch.bfloat16).view(256, 4)
            w_u = cb0[o["i"][0].long()]
            for s in range(1, st):
                w_u = w_u + o["t"][s].view(torch.bfloat16).view(256, 4)[o["i"][s].long()]
            w_rot = (w_u.view(r, c // 128, 128) * o["rblk"].view(r, c // 128, 1)).view(r, c) * o["sk"].view(torch.bfloat16).unsqueeze(0)
            return F.linear(xr_bf16, w_rot)
        # Fast Triton BF16 dequant + cuBLAS F.linear (Full or Chunk512)
        if self.dequant_chunk_n > 0 and r > self.dequant_chunk_n:
            out = torch.empty((xr_bf16.shape[0], r), device="cuda", dtype=torch.bfloat16)
            v8, rbc = c // 8, c // 128
            for n0 in range(0, r, self.dequant_chunk_n):
                cur_n = min(self.dequant_chunk_n, r - n0)
                w_buf = self.w_scratch[: cur_n * c].view(cur_n, c)
                rvq_g8_dequant_bf16_any_kernel[(cur_n, triton.cdiv(v8, 64))](
                    o["pk"][n0 * v8 :],
                    o["tl"][0], o["th"][0], o["tl"][1], o["th"][1], o["tl"][2], o["th"][2], o["tl"][3], o["th"][3],
                    o["rblk"][n0 * rbc :], o["sk"], w_buf, cur_n, c, STAGES=o["stages"], BLOCK_V8=64,
                )
                out[:, n0 : n0 + cur_n] = F.linear(xr_bf16, w_buf)
            return out
        w_buf = self.w_scratch[: r * c].view(r, c)
        rvq_g8_dequant_bf16_any_kernel[(r, triton.cdiv(c // 8, 64))](
            o["pk"],
            o["tl"][0], o["th"][0], o["tl"][1], o["th"][1], o["tl"][2], o["th"][2], o["tl"][3], o["th"][3],
            o["rblk"], o["sk"], w_buf, r, c, STAGES=o["stages"], BLOCK_V8=64,
        )
        return F.linear(xr_bf16, w_buf)

    @torch.no_grad()
    def prefill_chunked(self, ids: Sequence[int], start_pos: int = 0, chunk_size: int = 2048) -> torch.Tensor:
        if start_pos == 0:
            self.mask.fill_(float("-inf"))
        total_n = len(ids)
        last_logits = None

        def rms_b(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(torch.bfloat16) * w.to(torch.bfloat16)

        def fwht_b(x: torch.Tensor, sl: int) -> torch.Tensor:
            return (x.view(sl, x.shape[1] // 128, 128) @ self.h128_bf16).view(sl, x.shape[1])

        for off in range(0, total_n, chunk_size):
            c_ids = ids[off : off + chunk_size]
            sl = len(c_ids)
            p0 = start_pos + off
            p1 = p0 + sl
            self.mask[0, 0, 0, p0:p1] = 0.0

            H = self.embd_cpu[torch.tensor(c_ids, dtype=torch.long)].cuda().to(torch.bfloat16)
            cos = self.cos_tab[p0:p1].view(1, 1, sl, self.head_dim)
            sin = self.sin_tab[p0:p1].view(1, 1, sl, self.head_dim)
            att_m = torch.zeros((1, 1, sl, p1), device="cuda", dtype=torch.bfloat16)
            if sl > 1:
                att_m[0, 0, :, p0:p1] = torch.triu(
                    torch.full((sl, sl), float("-inf"), device="cuda", dtype=torch.bfloat16), diagonal=1
                )

            for i in range(self.n_layers):
                p = f"blk.{i}"
                h = rms_b(H, self.norms[f"{p}.attn_norm.weight"])
                hr = fwht_b(h, sl) if self.attn_needs_fwht else h
                qb_p = self._prefill_lin(self.objs[f"{p}.attn_q.weight"], h, hr)
                kb_p = self._prefill_lin(self.objs[f"{p}.attn_k.weight"], h, hr)
                vb_p = self._prefill_lin(self.objs[f"{p}.attn_v.weight"], h, hr)
                if f"{p}.attn_q.bias" in self.norms:
                    qb_p = qb_p + self.norms[f"{p}.attn_q.bias"].to(torch.bfloat16)
                if f"{p}.attn_k.bias" in self.norms:
                    kb_p = kb_p + self.norms[f"{p}.attn_k.bias"].to(torch.bfloat16)
                if f"{p}.attn_v.bias" in self.norms:
                    vb_p = vb_p + self.norms[f"{p}.attn_v.bias"].to(torch.bfloat16)
                q = qb_p.view(1, sl, self.n_heads, self.head_dim).transpose(1, 2)
                k = kb_p.view(1, sl, self.n_kv, self.head_dim).transpose(1, 2)
                v = vb_p.view(1, sl, self.n_kv, self.head_dim).transpose(1, 2)
                if f"{p}.attn_q_norm.weight" in self.norms:
                    q = rms_b(q, self.norms[f"{p}.attn_q_norm.weight"])
                if f"{p}.attn_k_norm.weight" in self.norms:
                    k = rms_b(k, self.norms[f"{p}.attn_k_norm.weight"])
                q, k = apply_rope(q, k, cos, sin, interleaved=self.rope_interleaved)
                if self.kv_fp8:
                    self.k_cache[i, :, p0:p1, :].copy_(k[0].clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
                    self.v_cache[i, :, p0:p1, :].copy_(v[0].clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
                    kr = self.k_cache[i, :, :p1, :].to(torch.bfloat16).repeat_interleave(self.n_heads // self.n_kv, dim=0).unsqueeze(0)
                    vr = self.v_cache[i, :, :p1, :].to(torch.bfloat16).repeat_interleave(self.n_heads // self.n_kv, dim=0).unsqueeze(0)
                else:
                    self.k_cache[i, :, p0:p1, :].copy_(k[0])
                    self.v_cache[i, :, p0:p1, :].copy_(v[0])
                    kr = self.k_cache[i, :, :p1, :].repeat_interleave(self.n_heads // self.n_kv, dim=0).unsqueeze(0)
                    vr = self.v_cache[i, :, :p1, :].repeat_interleave(self.n_heads // self.n_kv, dim=0).unsqueeze(0)
                ao = F.scaled_dot_product_attention(q, kr, vr, attn_mask=att_m).transpose(1, 2).contiguous().view(sl, self.q_dim)
                aor = fwht_b(ao, sl) if self.attn_needs_fwht else ao
                H = H + self._prefill_lin(self.objs[f"{p}.attn_output.weight"], ao, aor)

                h2 = rms_b(H, self.norms[f"{p}.ffn_norm.weight"])
                hr2 = fwht_b(h2, sl)
                mid = F.silu(self._prefill_lin(self.objs[f"{p}.ffn_gate.weight"], h2, hr2)) * self._prefill_lin(self.objs[f"{p}.ffn_up.weight"], h2, hr2)
                H = H + self._prefill_lin(self.objs[f"{p}.ffn_down.weight"], mid, fwht_b(mid, sl))

            if p1 == start_pos + total_n:
                x_t = rms_norm(H[-1], self.norms["output_norm.weight"], self.eps)
                if self.lm_head["kind"] != "fp8":
                    fwht128_bf16_kernel[(self.dim // 128,)](x_t, self.x_rot_d)
                self.run_lin(self.lm_head, x_t, self.x_rot_d, self.logits_buf)
                last_logits = self.logits_buf.clone()
        return last_logits

    @torch.no_grad()
    def verify_chunk512_equivalence(self, seq_len: int = 32, chunk_n: Optional[int] = None) -> Optional[float]:
        """Measures Cosine Similarity between Full and Chunked prefill logits (RNF-03: >= 0.9998).

        Returns None safely (without OOM) if free VRAM is insufficient for temporary Full scratchpad.
        """
        vocab = self.embd_cpu.shape[0]
        ids = [int((i * 7 + 3) % vocab) for i in range(min(seq_len, self.max_seq - 2))]
        orig_chunk = self.dequant_chunk_n
        orig_scratch = self.w_scratch

        # OOM guard: check VRAM before allocating temporary Full scratchpad
        if orig_scratch.numel() < self.max_elems:
            needed_mb = (self.max_elems * 2) / (1024 ** 2)
            free_mb = torch.cuda.mem_get_info()[0] / (1024 ** 2)
            if free_mb < needed_mb + 64.0:
                return None
            temp_full = torch.empty(self.max_elems, device="cuda", dtype=torch.bfloat16)
            self.w_scratch = temp_full
        self.dequant_chunk_n = 0
        logits_full = self.prefill_chunked(ids, start_pos=0).float()

        # Choose chunk_n smaller than FFN rows so multi-chunk slicing is genuinely exercised
        test_chunk = chunk_n if chunk_n is not None else min(512, max(64, self.meta.ffn_dim // 2))
        self.dequant_chunk_n = test_chunk
        logits_chunk = self.prefill_chunked(ids, start_pos=0).float()

        self.dequant_chunk_n = orig_chunk
        self.w_scratch = orig_scratch
        torch.cuda.synchronize()
        return float(F.cosine_similarity(logits_full.unsqueeze(0), logits_chunk.unsqueeze(0)).item())

    @torch.no_grad()
    def generate_stream(
        self,
        prompt: str,
        max_tokens: int = 256,
        temp: float = 0.0,
        top_p: float = 0.95,
        stop_strs: Optional[Sequence[str]] = None,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
    ) -> Iterator[str]:
        if not self._loaded:
            raise RuntimeError("DenseRuntime is not loaded. Call .load(path) first.")

        ids = self.tok.encode(prompt)
        if not ids:
            ids = [0]
        max_prompt = max(1, self.max_seq - 32)
        if len(ids) > max_prompt:
            ids = ids[-max_prompt:]
        max_tokens = min(int(max_tokens), max(1, self.max_seq - len(ids) - 2))

        last_logits = self.prefill_chunked(ids, start_pos=0, chunk_size=2048)
        seen_ids: List[int] = list(ids)
        first_tok = sample_next_token(
            last_logits,
            temp=temp,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            seen_tokens=seen_ids,
        )

        gen: List[int] = []
        emitted_len = 0
        cur_p = len(ids)
        stops = [s for s in (stop_strs or []) if s]
        max_stop_len = max((len(s) for s in stops), default=0)

        t_dec0 = time.perf_counter()
        next_tok = first_tok
        while len(gen) < max_tokens and cur_p < self.max_seq - 1:
            if next_tok in self.eos_ids:
                break
            gen.append(next_tok)
            seen_ids.append(next_tok)
            decoded = self.tok.decode(gen)

            hit_stop = False
            for s in stops:
                idx = decoded.find(s)
                if idx != -1:
                    if idx > emitted_len:
                        yield decoded[emitted_len:idx]
                    emitted_len = idx
                    hit_stop = True
                    break
            if hit_stop:
                break

            # Hold back tail up to max_stop_len - 1 chars so stop strings are never partially emitted
            safe_end = len(decoded) - (max_stop_len - 1) if max_stop_len > 1 else len(decoded)
            if safe_end > emitted_len:
                yield decoded[emitted_len:safe_end]
                emitted_len = safe_end

            if len(gen) >= max_tokens or cur_p >= self.max_seq - 1:
                break

            self.x_in.copy_(self.embd_cpu[next_tok], non_blocking=True)
            self.pos_t.fill_(cur_p)
            self.mask[0, 0, 0, cur_p] = 0.0
            self.graph.replay()
            if temp <= 0.0 and float(repetition_penalty) == 1.0:
                next_tok = int(self.out_tok.item())
            else:
                next_tok = sample_next_token(
                    self.logits_buf,
                    temp=temp,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    seen_tokens=seen_ids,
                )
            cur_p += 1

        # Flush held-back characters if we didn't stop on a stop string
        if gen:
            final_decoded = self.tok.decode(gen)
            for s in stops:
                if s in final_decoded:
                    final_decoded = final_decoded.split(s, 1)[0]
            if len(final_decoded) > emitted_len:
                yield final_decoded[emitted_len:]

        torch.cuda.synchronize()
        dt = max(time.perf_counter() - t_dec0, 1e-6)
        self._last_tokens = len(gen)
        self._last_tps = max(len(gen) - 1, 1) / dt if len(gen) > 0 else 0.0

    @torch.no_grad()
    def generate_greedy(
        self, prompt_text: str, max_new_tokens: int = 160, stop_strs: Optional[Sequence[str]] = None
    ) -> Tuple[str, float]:
        out = "".join(self.generate_stream(prompt_text, max_tokens=max_new_tokens, temp=0.0, stop_strs=stop_strs))
        return out, self._last_tps

    @torch.no_grad()
    def benchmark_prefill(self, seq_len: int = 512, compare_chunk512: bool = True) -> Dict[str, Any]:
        eff_len = min(seq_len, max(16, self.max_seq - 8))
        vocab = self.embd_cpu.shape[0]
        ids = [int((i * 13 + 5) % vocab) for i in range(eff_len)]
        # Warmup
        self.prefill_chunked(ids[: min(32, eff_len)], start_pos=0)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        self.prefill_chunked(ids, start_pos=0)
        torch.cuda.synchronize()
        dt = max(time.perf_counter() - t0, 1e-6)
        cossim = self.verify_chunk512_equivalence(seq_len=min(32, eff_len)) if compare_chunk512 else None
        return {
            "mode": self.prefill_mode,
            "ttft_512_s": round(dt * (512.0 / eff_len), 4),
            "tps": round(eff_len / dt, 2),
            "chunk512_cossim": round(cossim, 6) if cossim is not None else None,
        }

    @torch.no_grad()
    def benchmark_decode(self, prompt_len: int = 32, gen_tokens: int = 64) -> Dict[str, Any]:
        eff_p = min(prompt_len, max(8, self.max_seq - gen_tokens - 4))
        vocab = self.embd_cpu.shape[0]
        ids = [int((i * 11 + 1) % vocab) for i in range(eff_p)]
        last_logits = self.prefill_chunked(ids, start_pos=0)
        tok_id = int(torch.argmax(last_logits).item())
        cur_p = eff_p
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        steps_done = 0
        for _ in range(gen_tokens):
            if cur_p >= self.max_seq - 1:
                break
            self.x_in.copy_(self.embd_cpu[tok_id], non_blocking=True)
            self.pos_t.fill_(cur_p)
            self.mask[0, 0, 0, cur_p] = 0.0
            self.graph.replay()
            tok_id = int(self.out_tok.item())
            cur_p += 1
            steps_done += 1
        torch.cuda.synchronize()
        dt = max(time.perf_counter() - t0, 1e-6)
        self._last_tps = steps_done / dt
        return {
            "max_seq": self.max_seq,
            "tps": round(self._last_tps, 2),
            "kv_fp8": self.kv_fp8,
            "dyn_thresh": None,
        }

    def stats(self) -> Dict[str, Any]:
        free_b, total_b = torch.cuda.mem_get_info() if torch.cuda.is_available() else (0, 0)
        alloc_b = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        return {
            "gpu_name": gpu_name,
            "vram_total_mb": round(total_b / (1024 ** 2), 2),
            "cuda_free_mb": round(free_b / (1024 ** 2), 2),
            "cuda_allocated_mb": round(alloc_b / (1024 ** 2), 2),
            "file": os.path.basename(self.hpkia_path) if self.hpkia_path else "",
            "size_mb": round(self._size_mb, 2),
            "arch": self.meta.arch if self.meta else "",
            "profile": self.meta.profile if self.meta else "",
            "kd_steps": self.meta.kd_steps if self.meta else 0,
            "max_seq": self.max_seq,
            "kv_fp8": self.kv_fp8,
            "prefill_mode": self.prefill_mode,
            "dyn_thresh": None,
            "last_tps": round(self._last_tps, 2),
            "last_tokens": self._last_tokens,
        }

    def close(self) -> None:
        """Releases CUDAGraph, KV-Cache, scratchpad, and GPU weights cleanly."""
        self._loaded = False
        for attr in ("graph", "k_cache", "v_cache", "w_scratch", "norms", "objs", "lm_head", "embd_cpu"):
            if hasattr(self, attr):
                setattr(self, attr, None)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# Backward-compatible alias
HPKIAV2Runtime = DenseRuntime
