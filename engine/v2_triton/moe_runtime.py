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

"""HPKIA v2.0 Hardware-Aware Asymmetric MoE Runtime (Qwen1.5-MoE / Qwen2MoE).

Implements RF-03, RNF-04, and BaseCartridgeRuntime:
  - 100% pure binary `HPKIA` cartridge loading via `mmap` (zero pickle!)
  - Automatic `dyn0` (`dyn_thresh = -1.0`, full Top-K) when `meta.kd_steps > 0`
  - Embedded BPE tokenizer from `.hpkia` header (no external `.gguf` needed at runtime)
  - CUDAGraph `M=1` solo, `draft` (shared-expert-only), and `M=4` self-speculative verification
  - Vectorized chunked prefill + streaming `generate_stream(...) -> Iterator[str]`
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

from .contracts import BaseCartridgeRuntime, HPKIAMeta
from .env_check import ensure_supported_platform
from .dense_runtime import negotiate_max_seq, sample_next_token
from .format import (
    GGUFBPE,
    HPKIAReader,
    dequant_embedding_blob,
    make_hadamard_matrix,
    rope_split_half_single,
)
from .kernels import (
    apply_rope_mha_kernel,
    fp8_attn_m4_kernel,
    fp8_attn_matvec_kernel,
    fwht128_bf16_kernel,
    kv_write_mha_fp8_kernel,
    mha_sdpa_fp8_kernel,
    rvq_g8_m4_kernel,
    rvq_g8_moe_down_weighted_split_kernel,
    rvq_g8_moe_gate_up_silu_split_kernel,
    rvq_g8_packed_v2_kernel,
)


def unpack_cb_u64(cb_stage: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    u16 = cb_stage.contiguous().view(torch.uint16).to(torch.int64)
    tl_i64 = u16[:, 0] | (u16[:, 1] << 16) | (u16[:, 2] << 32) | (u16[:, 3] << 48)
    th_i64 = u16[:, 4] | (u16[:, 5] << 16) | (u16[:, 6] << 32) | (u16[:, 7] << 48)
    return tl_i64.contiguous(), th_i64.contiguous()


def resolve_moe_dyn_thresh(kd_steps: int, requested: Union[str, float] = "auto") -> float:
    """Implements RF-03 / Pillar 2: enforces `dyn0` (`-1.0`) automatically post-KD (`kd_steps > 0`)."""
    if isinstance(requested, (int, float)):
        return float(requested)
    req = str(requested).lower()
    if req == "auto":
        return -1.0 if kd_steps > 0 else 0.04
    if req == "dyn0":
        return -1.0
    if req == "dyn04":
        return 0.04
    return float(requested)


class MoERuntime(BaseCartridgeRuntime):
    """Hardware-aware pure-binary Triton runtime for Asymmetric MoE `.hpkia v2.0` cartridges."""

    def __init__(
        self,
        hpkia_path: Optional[str] = None,
        max_seq: Union[int, str] = "auto",
        kv_fp8: Union[bool, str] = "auto",
        prefill_mode: str = "auto",
        dyn_thresh: Union[str, float] = "auto",
        verbose: bool = True,
        allow_unsupported: bool = False,
    ):
        self.verbose = verbose
        self.allow_unsupported = allow_unsupported
        self.hpkia_path: Optional[str] = None
        self.meta: Optional[HPKIAMeta] = None
        self.max_seq: int = 0
        self.kv_fp8: bool = True
        self.prefill_mode: str = "MoEChunked"
        self.dyn_thresh_req: Union[str, float] = dyn_thresh
        self.dyn_thresh: float = -1.0
        self._last_tps: float = 0.0
        self._last_tokens: int = 0
        self._size_mb: float = 0.0
        self._loaded: bool = False
        self.graph_solo = None
        self.graph_draft = None
        self.graph_m4 = None
        if hpkia_path is not None:
            self.load(hpkia_path, max_seq=max_seq, kv_fp8=kv_fp8, prefill_mode=prefill_mode)

    @torch.no_grad()
    def load(
        self,
        path: str,
        max_seq: Union[int, str] = "auto",
        kv_fp8: Union[bool, str] = "auto",
        prefill_mode: str = "auto",
    ) -> "MoERuntime":
        if not torch.cuda.is_available():
            raise RuntimeError("MoERuntime requires a CUDA/ROCm GPU.")
        sys_env = ensure_supported_platform(allow_unsupported=self.allow_unsupported)
        if self.verbose:
            print(
                f"System: {sys_env.os_name} ({sys_env.cpu_arch}) | CPU={sys_env.cpu_name} ({sys_env.cpu_cores}c) | "
                f"RAM={sys_env.ram_total_mb:.0f} MB | GPU={sys_env.gpu_name} [{sys_env.backend}] | policy={sys_env.support_status}",
                flush=True,
            )
            if sys_env.support_status == "rocm_linux_experimental":
                print(
                    "[WARNING] AMD ROCm (Linux): MoE uses float8_e4m3fn weights on Attn/SharedExp/lm_head; RDNA3 requires INT8 fallback.",
                    flush=True,
                )

        t0 = time.time()
        self.hpkia_path = str(path)
        self._size_mb = os.path.getsize(path) / (1024 ** 2)
        self.kv_fp8 = True  # MoE Triton SDPA kernel uses packed FP8 KV cache

        with HPKIAReader(path, use_mmap=True) as reader:
            meta = reader.header.meta
            self.meta = meta
            if meta.arch != "qwen2moe":
                raise ValueError(f"MoERuntime expects arch='qwen2moe', got {meta.arch!r}")

            self.n_layers = meta.block_count
            self.dim = meta.dim
            self.shexp_dim = meta.ffn_dim
            self.n_heads = meta.n_heads
            self.head_dim = self.dim // self.n_heads
            self.attn_scale = 1.0 / math.sqrt(self.head_dim)
            self.n_experts = int(meta.expert_count or 60)
            self.top_k = int(meta.expert_used_count or 4)
            self.moe_dim = int(meta.moe_dim or 1408)
            self.rms_eps = meta.eps
            self.rope_theta = meta.rope_base
            self.dyn_thresh = resolve_moe_dyn_thresh(meta.kd_steps, self.dyn_thresh_req)

            self.tok = GGUFBPE(meta.tokens, meta.merges)
            self.eos_ids = self.tok.eos_ids() or {151643, 151645}

            emb_e = reader.index_map["token_embd.weight"]
            emb_raw = reader.read_numpy("token_embd.weight", np.uint8)
            self.token_embd = dequant_embedding_blob(emb_e.kind, emb_raw, emb_e.rows, emb_e.cols, device="cuda").cpu().pin_memory()
            self.output_norm = reader.read_tensor("output_norm.weight", np.float32, device="cuda")

            lm_e = reader.index_map["output.weight.w"]
            self.lm_head_fp8 = reader.read_tensor("output.weight.w", np.uint8, device="cuda").view(torch.float8_e4m3fn).view(lm_e.rows, lm_e.cols)
            self.lm_head_sc = reader.read_tensor("output.weight.s", np.float32, device="cuda")

            self.h128 = make_hadamard_matrix(128, device="cuda").to(torch.bfloat16)
            self.h128_f32 = make_hadamard_matrix(128, device="cuda").float()
            self.ones_dim = torch.ones(self.dim, dtype=torch.bfloat16, device="cuda")
            self.ones_shexp = torch.ones(self.shexp_dim, dtype=torch.bfloat16, device="cuda")

            self.layers: List[Dict[str, Any]] = []
            for l in range(self.n_layers):
                p = f"blk.{l}"
                ld: Dict[str, Any] = {
                    "attn_norm": reader.read_tensor(f"{p}.attn_norm.weight", np.float32, device="cuda"),
                    "ffn_norm": reader.read_tensor(f"{p}.ffn_norm.weight", np.float32, device="cuda"),
                    "ffn_gate_inp_shexp": reader.read_tensor(f"{p}.ffn_gate_inp_shexp.weight", np.float32, device="cuda"),
                    "router": reader.read_tensor(
                        f"{p}.router.weight", np.uint16, device="cuda", view_dtype=torch.bfloat16, shape=[self.n_experts, self.dim]
                    ),
                    "hot_map": reader.read_tensor(f"{p}.hot_map", np.int32, device="cuda", shape=[self.n_experts]),
                }

                for proj in ("attn_q", "attn_k", "attn_v", "attn_output"):
                    pe = reader.index_map[f"{p}.{proj}.weight.w"]
                    ld[f"{proj}_fp8"] = reader.read_tensor(f"{p}.{proj}.weight.w", np.uint8, device="cuda").view(torch.float8_e4m3fn).view(pe.rows, pe.cols)
                    ld[f"{proj}_sc"] = reader.read_tensor(f"{p}.{proj}.weight.s", np.float32, device="cuda")
                    if f"{p}.{proj}.bias" in reader.index_map:
                        ld[f"{proj}_bias"] = reader.read_tensor(f"{p}.{proj}.bias", np.float32, device="cuda").to(torch.bfloat16)

                ld["shexp_is_fp8"] = f"{p}.ffn_gate_shexp.weight.w" in reader.index_map
                if ld["shexp_is_fp8"]:
                    for sh in ("ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"):
                        se = reader.index_map[f"{p}.{sh}.weight.w"]
                        ld[f"{sh}_fp8"] = reader.read_tensor(f"{p}.{sh}.weight.w", np.uint8, device="cuda").view(torch.float8_e4m3fn).view(se.rows, se.cols)
                        ld[f"{sh}_sc"] = reader.read_tensor(f"{p}.{sh}.weight.s", np.float32, device="cuda")

                for ex in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
                    pk12_e = reader.index_map[f"{p}.{ex}.pk12"]
                    pk3_e = reader.index_map[f"{p}.{ex}.pk3"]
                    rblk_e = reader.index_map[f"{p}.{ex}.rblk"]
                    cb = reader.read_tensor(f"{p}.{ex}.cb", np.uint16, device="cuda", view_dtype=torch.bfloat16, shape=[3, 256, 8])
                    tl_list, th_list = [], []
                    for s in range(3):
                        tl_s, th_s = unpack_cb_u64(cb[s])
                        tl_list.append(tl_s)
                        th_list.append(th_s)
                    ld[ex] = {
                        "pk12": reader.read_tensor(f"{p}.{ex}.pk12", np.uint16, device="cuda", shape=pk12_e.shape).contiguous(),
                        "pk3": reader.read_tensor(f"{p}.{ex}.pk3", np.uint8, device="cuda", shape=pk3_e.shape).contiguous(),
                        "rblk": reader.read_tensor(f"{p}.{ex}.rblk", np.uint16, device="cuda", view_dtype=torch.bfloat16, shape=rblk_e.shape).contiguous(),
                        "tl": tl_list,
                        "th": th_list,
                    }
                self.layers.append(ld)

        free_after_weights_mb = torch.cuda.mem_get_info()[0] / (1024 ** 2)
        self.max_seq = negotiate_max_seq(self.meta, free_after_weights_mb, kv_fp8=True, requested=max_seq)

        half = self.head_dim // 2
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, half, dtype=torch.float32, device="cuda") / half))
        positions = torch.arange(self.max_seq, dtype=torch.float32, device="cuda")
        freqs = torch.outer(positions, inv_freq)
        self.cos_tab = torch.cos(freqs).to(torch.bfloat16).contiguous()
        self.sin_tab = torch.sin(freqs).to(torch.bfloat16).contiguous()

        self.k_cache = torch.zeros((self.n_layers, self.max_seq, self.n_heads, self.head_dim), dtype=torch.float8_e4m3fn, device="cuda")
        self.v_cache = torch.zeros((self.n_layers, self.max_seq, self.n_heads, self.head_dim), dtype=torch.float8_e4m3fn, device="cuda")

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

        # Static M=4 buffers (Self-Speculative)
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
        self._loaded = True

        free_mb, total_mb = [x // (1024 * 1024) for x in torch.cuda.mem_get_info()]
        if self.verbose:
            print(
                f"HPKIA v2 MoE ready ({os.path.basename(path)}) in {time.time() - t0:.2f}s | "
                f"max_seq={self.max_seq} kd_steps={meta.kd_steps} dyn_thresh={self.dyn_thresh} | "
                f"CUDA free={free_mb}/{total_mb} MB",
                flush=True,
            )
        return self

    def _shexp_m1(self, ld: Dict[str, Any]) -> None:
        fp8_attn_matvec_kernel[(self.shexp_dim,)](ld["ffn_gate_shexp_fp8"], ld["ffn_gate_shexp_sc"], self.x_norm, self.sh_gate, self.shexp_dim, self.dim, BLOCK_K=256)
        fp8_attn_matvec_kernel[(self.shexp_dim,)](ld["ffn_up_shexp_fp8"], ld["ffn_up_shexp_sc"], self.x_norm, self.sh_up, self.shexp_dim, self.dim, BLOCK_K=256)
        sh_act = F.silu(self.sh_gate) * self.sh_up
        fp8_attn_matvec_kernel[(self.dim,)](ld["ffn_down_shexp_fp8"], ld["ffn_down_shexp_sc"], sh_act, self.sh_out, self.dim, self.shexp_dim, BLOCK_K=256)

    def _shexp_m4(self, ld: Dict[str, Any]) -> None:
        fp8_attn_m4_kernel[(self.shexp_dim,)](ld["ffn_gate_shexp_fp8"], ld["ffn_gate_shexp_sc"], self.x_norm_m4, self.sh_gate_m4, self.shexp_dim, self.dim, BLOCK_K=256)
        fp8_attn_m4_kernel[(self.shexp_dim,)](ld["ffn_up_shexp_fp8"], ld["ffn_up_shexp_sc"], self.x_norm_m4, self.sh_up_m4, self.shexp_dim, self.dim, BLOCK_K=256)
        self.sh_inter_m4.copy_(F.silu(self.sh_gate_m4) * self.sh_up_m4)
        fp8_attn_m4_kernel[(self.dim,)](ld["ffn_down_shexp_fp8"], ld["ffn_down_shexp_sc"], self.sh_inter_m4, self.sh_out_m4, self.dim, self.shexp_dim, BLOCK_K=256)

    def _forward_m1(self, use_routed: bool = True) -> None:
        for l, ld in enumerate(self.layers):
            x_f = self.x.float()
            rms = torch.rsqrt(torch.mean(x_f * x_f) + self.rms_eps)
            self.x_norm.copy_((x_f * rms * ld["attn_norm"]).to(torch.bfloat16))

            fp8_attn_matvec_kernel[(self.dim,)](ld["attn_q_fp8"], ld["attn_q_sc"], self.x_norm, self.q, self.dim, self.dim, BLOCK_K=256)
            fp8_attn_matvec_kernel[(self.dim,)](ld["attn_k_fp8"], ld["attn_k_sc"], self.x_norm, self.k, self.dim, self.dim, BLOCK_K=256)
            fp8_attn_matvec_kernel[(self.dim,)](ld["attn_v_fp8"], ld["attn_v_sc"], self.x_norm, self.v, self.dim, self.dim, BLOCK_K=256)
            if "attn_q_bias" in ld:
                self.q.add_(ld["attn_q_bias"])
            if "attn_k_bias" in ld:
                self.k.add_(ld["attn_k_bias"])
            if "attn_v_bias" in ld:
                self.v.add_(ld["attn_v_bias"])

            apply_rope_mha_kernel[(self.n_heads, 1)](self.q, self.k, self.pos_t, self.cos_tab, self.sin_tab, n_heads=self.n_heads, head_dim=self.head_dim, HALF=self.head_dim // 2)
            kv_write_mha_fp8_kernel[(1,)](self.k, self.v, self.k_cache[l], self.v_cache[l], self.pos_t, kv_stride_pos=self.dim, dim=self.dim)
            mha_sdpa_fp8_kernel[(self.n_heads, 1)](
                self.q, self.k_cache[l], self.v_cache[l], self.attn_out, self.pos_t,
                n_heads=self.n_heads, head_dim=self.head_dim, max_seq=self.max_seq, SCALE=self.attn_scale, BLOCK_T=64,
            )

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
                    self.moe_dim * (self.dim // 8), self.moe_dim * (self.dim // 128), self.moe_dim, self.dim,
                    M_STRIDE=self.top_k, W_THRESH=self.dyn_thresh, BLOCK_V8=256,
                )
                fwht128_bf16_kernel[(self.top_k * (self.moe_dim // 128),)](self.moe_inter.view(-1), self.moe_inter_rot.view(-1))
                rvq_g8_moe_down_weighted_split_kernel[(triton.cdiv(self.dim, 8), 1)](
                    self.topk_idx, self.topk_w, ld["hot_map"],
                    de["pk12"], de["pk3"], de["tl"][0], de["th"][0], de["tl"][1], de["th"][1], de["tl"][2], de["th"][2], de["rblk"],
                    self.moe_inter_rot, self.moe_out,
                    self.dim * (self.moe_dim // 8), self.dim * (self.moe_dim // 128), self.dim, self.moe_dim,
                    TOP_K=self.top_k, W_THRESH=self.dyn_thresh, BLOCK_N=8, BLOCK_V8=64,
                )
                self.x.add_(self.moe_out)

            self._shexp_m1(ld)
            sh_sc = torch.sigmoid(torch.dot(ld["ffn_gate_inp_shexp"], self.x_norm.float())).to(torch.bfloat16)
            self.x.add_(self.sh_out * sh_sc)

        x_f = self.x.float()
        rms = torch.rsqrt(torch.mean(x_f * x_f) + self.rms_eps)
        self.x_norm.copy_((x_f * rms * self.output_norm).to(torch.bfloat16))
        fp8_attn_matvec_kernel[(self.lm_head_fp8.shape[0],)](
            self.lm_head_fp8, self.lm_head_sc, self.x_norm, self.logits, self.lm_head_fp8.shape[0], self.dim, BLOCK_K=256
        )

    def _forward_m4(self) -> None:
        for l, ld in enumerate(self.layers):
            xf = self.x_m4.float()
            rms = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + self.rms_eps)
            self.x_norm_m4.copy_((xf * rms * ld["attn_norm"].unsqueeze(0)).to(torch.bfloat16))

            fp8_attn_m4_kernel[(self.dim,)](ld["attn_q_fp8"], ld["attn_q_sc"], self.x_norm_m4, self.q_m4, self.dim, self.dim, BLOCK_K=256)
            fp8_attn_m4_kernel[(self.dim,)](ld["attn_k_fp8"], ld["attn_k_sc"], self.x_norm_m4, self.k_m4, self.dim, self.dim, BLOCK_K=256)
            fp8_attn_m4_kernel[(self.dim,)](ld["attn_v_fp8"], ld["attn_v_sc"], self.x_norm_m4, self.v_m4, self.dim, self.dim, BLOCK_K=256)
            if "attn_q_bias" in ld:
                self.q_m4.add_(ld["attn_q_bias"].unsqueeze(0))
            if "attn_k_bias" in ld:
                self.k_m4.add_(ld["attn_k_bias"].unsqueeze(0))
            if "attn_v_bias" in ld:
                self.v_m4.add_(ld["attn_v_bias"].unsqueeze(0))

            apply_rope_mha_kernel[(self.n_heads, 4)](self.q_m4, self.k_m4, self.pos_t, self.cos_tab, self.sin_tab, n_heads=self.n_heads, head_dim=self.head_dim, HALF=self.head_dim // 2)
            kv_write_mha_fp8_kernel[(4,)](self.k_m4, self.v_m4, self.k_cache[l], self.v_cache[l], self.pos_t, kv_stride_pos=self.dim, dim=self.dim)
            mha_sdpa_fp8_kernel[(self.n_heads, 4)](
                self.q_m4, self.k_cache[l], self.v_cache[l], self.attn_out_m4, self.pos_t,
                n_heads=self.n_heads, head_dim=self.head_dim, max_seq=self.max_seq, SCALE=self.attn_scale, BLOCK_T=64,
            )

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
                self.moe_dim * (self.dim // 8), self.moe_dim * (self.dim // 128), self.moe_dim, self.dim,
                M_STRIDE=self.top_k, W_THRESH=self.dyn_thresh, BLOCK_V8=256,
            )
            fwht128_bf16_kernel[(4 * self.top_k * (self.moe_dim // 128),)](self.moe_inter_m4.view(-1), self.moe_inter_rot_m4.view(-1))
            rvq_g8_moe_down_weighted_split_kernel[(triton.cdiv(self.dim, 8), 4)](
                self.topk_idx_m4, self.topk_w_m4, ld["hot_map"],
                de["pk12"], de["pk3"], de["tl"][0], de["th"][0], de["tl"][1], de["th"][1], de["tl"][2], de["th"][2], de["rblk"],
                self.moe_inter_rot_m4, self.moe_out_m4,
                self.dim * (self.moe_dim // 8), self.dim * (self.moe_dim // 128), self.dim, self.moe_dim,
                TOP_K=self.top_k, W_THRESH=self.dyn_thresh, BLOCK_N=8, BLOCK_V8=64,
            )

            self._shexp_m4(ld)
            sh_sc = torch.sigmoid(torch.mv(self.x_norm_m4.float(), ld["ffn_gate_inp_shexp"])).to(torch.bfloat16).unsqueeze(1)
            self.x_m4.add_(self.moe_out_m4)
            self.x_m4.add_(self.sh_out_m4 * sh_sc)

        xf = self.x_m4.float()
        rms = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + self.rms_eps)
        self.x_norm_m4.copy_((xf * rms * self.output_norm.unsqueeze(0)).to(torch.bfloat16))
        fp8_attn_m4_kernel[(self.lm_head_fp8.shape[0],)](
            self.lm_head_fp8, self.lm_head_sc, self.x_norm_m4, self.logits_m4, self.lm_head_fp8.shape[0], self.dim, BLOCK_K=256
        )

    def ensure_solo_graph(self) -> None:
        """Captures only the M=1 solo CUDAGraph (saves VRAM vs eagerly capturing draft + M=4)."""
        if self.graph_solo is not None:
            return
        self.pos_t.fill_(0)
        warm_id = min(151644, self.token_embd.shape[0] - 1)
        self.x.copy_(self.token_embd[warm_id].cuda())
        for _ in range(2):
            self._forward_m1(use_routed=True)
        torch.cuda.synchronize()

        self.graph_solo = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_solo):
            self._forward_m1(use_routed=True)
        torch.cuda.synchronize()

    def ensure_graphs(self) -> None:
        """Captures solo, draft, and M=4 speculative CUDAGraphs."""
        self.ensure_solo_graph()
        if self.graph_draft is not None and self.graph_m4 is not None:
            return
        self.pos_t.fill_(0)
        warm_id = min(151644, self.token_embd.shape[0] - 1)
        self.x.copy_(self.token_embd[warm_id].cuda())
        self.x_m4.copy_(self.token_embd[torch.tensor([warm_id] * 4)].cuda())
        for _ in range(2):
            self._forward_m1(use_routed=False)
            self._forward_m4()
        torch.cuda.synchronize()

        self.graph_draft = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_draft):
            self._forward_m1(use_routed=False)

        self.graph_m4 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_m4):
            self._forward_m4()
        torch.cuda.synchronize()

    @staticmethod
    def _unpack_cbs(ex: Dict[str, Any]) -> List[torch.Tensor]:
        cbs = []
        for s in range(3):
            tl = ex["tl"][s].view(torch.uint16).view(256, 4)
            th = ex["th"][s].view(torch.uint16).view(256, 4)
            cbs.append(torch.cat([tl, th], dim=1).contiguous().view(torch.bfloat16).float())
        return cbs

    @torch.no_grad()
    def _dequant_expert_bf16(self, ex: Dict[str, Any], hot_slot: int, e: int, cbs: List[torch.Tensor]) -> torch.Tensor:
        pk12 = ex["pk12"][e].to(torch.int32)
        N, num_v8 = pk12.shape
        K = num_v8 * 8
        w = cbs[0][(pk12 & 0xFF).long()] + cbs[1][((pk12 >> 8) & 0xFF).long()]
        if hot_slot >= 0:
            w = w + cbs[2][ex["pk3"][hot_slot].to(torch.long)]
        w = (w.view(N, K // 128, 128) * ex["rblk"][e].float().unsqueeze(-1)).view(-1, 128)
        return (w @ self.h128_f32).view(N, K).to(torch.bfloat16)

    @torch.no_grad()
    def prefill_chunked(self, ids: Sequence[int], start_pos: int = 0, chunk_size: int = 512) -> torch.Tensor:
        total_n = len(ids)
        last_logits = None

        def rms_b(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps) * w.float()).to(x.dtype)

        for off in range(0, total_n, chunk_size):
            c_ids = ids[off : off + chunk_size]
            sl = len(c_ids)
            p0 = start_pos + off
            p1 = p0 + sl
            H = self.token_embd[torch.tensor(c_ids, dtype=torch.long)].cuda().to(torch.bfloat16).unsqueeze(0)
            cos = self.cos_tab[p0:p1].view(1, 1, sl, self.head_dim // 2)
            sin = self.sin_tab[p0:p1].view(1, 1, sl, self.head_dim // 2)
            causal = torch.zeros((1, 1, sl, p1), device="cuda", dtype=torch.bfloat16)
            if sl > 1:
                causal[0, 0, :, p0:p1] = torch.triu(
                    torch.full((sl, sl), float("-inf"), device="cuda", dtype=torch.bfloat16), diagonal=1
                )

            for l, ld in enumerate(self.layers):
                hn = rms_b(H, ld["attn_norm"])
                wq = ld["attn_q_fp8"].to(torch.bfloat16) * ld["attn_q_sc"].to(torch.bfloat16).unsqueeze(1)
                wk = ld["attn_k_fp8"].to(torch.bfloat16) * ld["attn_k_sc"].to(torch.bfloat16).unsqueeze(1)
                wv = ld["attn_v_fp8"].to(torch.bfloat16) * ld["attn_v_sc"].to(torch.bfloat16).unsqueeze(1)
                wo = ld["attn_output_fp8"].to(torch.bfloat16) * ld["attn_output_sc"].to(torch.bfloat16).unsqueeze(1)

                q = F.linear(hn, wq, ld.get("attn_q_bias")).view(1, sl, self.n_heads, self.head_dim).transpose(1, 2)
                k = F.linear(hn, wk, ld.get("attn_k_bias")).view(1, sl, self.n_heads, self.head_dim).transpose(1, 2)
                v = F.linear(hn, wv, ld.get("attn_v_bias")).view(1, sl, self.n_heads, self.head_dim).transpose(1, 2)
                q = rope_split_half_single(q, cos, sin)
                k = rope_split_half_single(k, cos, sin)

                self.k_cache[l, p0:p1].copy_(k[0].transpose(0, 1).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
                self.v_cache[l, p0:p1].copy_(v[0].transpose(0, 1).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
                kr = self.k_cache[l, :p1].to(torch.bfloat16).transpose(0, 1).unsqueeze(0)
                vr = self.v_cache[l, :p1].to(torch.bfloat16).transpose(0, 1).unsqueeze(0)
                ao = F.scaled_dot_product_attention(q, kr, vr, attn_mask=causal).transpose(1, 2).contiguous().view(1, sl, self.dim)
                H = H + F.linear(ao, wo)

                hn2 = rms_b(H, ld["ffn_norm"]).view(sl, self.dim)
                wgs = ld["ffn_gate_shexp_fp8"].to(torch.bfloat16) * ld["ffn_gate_shexp_sc"].to(torch.bfloat16).unsqueeze(1)
                wus = ld["ffn_up_shexp_fp8"].to(torch.bfloat16) * ld["ffn_up_shexp_sc"].to(torch.bfloat16).unsqueeze(1)
                wds = ld["ffn_down_shexp_fp8"].to(torch.bfloat16) * ld["ffn_down_shexp_sc"].to(torch.bfloat16).unsqueeze(1)
                sh_mid = F.silu(F.linear(hn2, wgs)) * F.linear(hn2, wus)
                sh_out = F.linear(sh_mid, wds) * torch.sigmoid(F.linear(hn2.float(), ld["ffn_gate_inp_shexp"].unsqueeze(0))).to(torch.bfloat16)

                r_probs = F.softmax(F.linear(hn2.float(), ld["router"].float()), dim=-1)
                tw, ti = torch.topk(r_probs, self.top_k, dim=-1)
                ge_cb = self._unpack_cbs(ld["ffn_gate_exps"])
                ue_cb = self._unpack_cbs(ld["ffn_up_exps"])
                de_cb = self._unpack_cbs(ld["ffn_down_exps"])
                hot_map = ld["hot_map"].tolist()

                moe_out = torch.zeros_like(hn2)
                for e in torch.unique(ti).tolist():
                    hs = hot_map[e]
                    wg = self._dequant_expert_bf16(ld["ffn_gate_exps"], hs, e, ge_cb)
                    wu = self._dequant_expert_bf16(ld["ffn_up_exps"], hs, e, ue_cb)
                    wd = self._dequant_expert_bf16(ld["ffn_down_exps"], hs, e, de_cb)
                    tok_idx, slot_idx = torch.where(ti == e)
                    x_e = hn2[tok_idx]
                    mid_e = F.silu(F.linear(x_e, wg)) * F.linear(x_e, wu)
                    out_e = F.linear(mid_e, wd) * tw[tok_idx, slot_idx].to(torch.bfloat16).unsqueeze(1)
                    moe_out.index_add_(0, tok_idx, out_e)
                H = H + (sh_out + moe_out).view(1, sl, self.dim)

            if p1 == start_pos + total_n:
                lm_w = self.lm_head_fp8.to(torch.bfloat16) * self.lm_head_sc.to(torch.bfloat16).unsqueeze(1)
                h_1 = rms_b(H[:, -1:, :], self.output_norm)
                last_logits = F.linear(h_1, lm_w).float().view(-1)
        return last_logits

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
            raise RuntimeError("MoERuntime is not loaded. Call .load(path) first.")
        self.ensure_solo_graph()
        ids = self.tok.encode(prompt)
        if not ids:
            ids = [0]
        max_prompt = max(1, self.max_seq - 32)
        if len(ids) > max_prompt:
            ids = ids[-max_prompt:]
        max_tokens = min(int(max_tokens), max(1, self.max_seq - len(ids) - 2))

        last_logits = self.prefill_chunked(ids, start_pos=0, chunk_size=512)
        next_tok = sample_next_token(last_logits, temp=temp, top_p=top_p, top_k=top_k)

        gen: List[int] = []
        emitted_len = 0
        cur_p = len(ids)
        stops = [s for s in (stop_strs or []) if s]
        max_stop_len = max((len(s) for s in stops), default=0)

        t_dec0 = time.perf_counter()
        while len(gen) < max_tokens and cur_p < self.max_seq - 1:
            if next_tok in self.eos_ids:
                break
            gen.append(next_tok)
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

            safe_end = len(decoded) - (max_stop_len - 1) if max_stop_len > 1 else len(decoded)
            if safe_end > emitted_len:
                yield decoded[emitted_len:safe_end]
                emitted_len = safe_end

            if len(gen) >= max_tokens or cur_p >= self.max_seq - 1:
                break

            self.x.copy_(self.token_embd[next_tok], non_blocking=True)
            self.pos_t.fill_(cur_p)
            self.graph_solo.replay()
            next_tok = sample_next_token(self.logits, temp=temp, top_p=top_p, top_k=top_k)
            cur_p += 1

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
    def benchmark_prefill(self, seq_len: int = 512, compare_chunk512: bool = False) -> Dict[str, Any]:
        eff_len = min(seq_len, max(16, self.max_seq - 8))
        vocab = self.token_embd.shape[0]
        ids = [int((i * 13 + 5) % vocab) for i in range(eff_len)]
        self.prefill_chunked(ids[: min(32, eff_len)], start_pos=0)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        self.prefill_chunked(ids, start_pos=0)
        torch.cuda.synchronize()
        dt = max(time.perf_counter() - t0, 1e-6)
        return {
            "mode": "MoEChunked",
            "ttft_512_s": round(dt * (512.0 / eff_len), 4),
            "tps": round(eff_len / dt, 2),
            "chunk512_cossim": None,
        }

    @torch.no_grad()
    def benchmark_decode(self, prompt_len: int = 32, gen_tokens: int = 64) -> Dict[str, Any]:
        self.ensure_graphs()
        eff_p = min(prompt_len, max(8, self.max_seq - gen_tokens - 4))
        vocab = self.token_embd.shape[0]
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
            self.x.copy_(self.token_embd[tok_id], non_blocking=True)
            self.pos_t.fill_(cur_p)
            self.graph_solo.replay()
            tok_id = int(torch.argmax(self.logits).item())
            cur_p += 1
            steps_done += 1
        torch.cuda.synchronize()
        dt = max(time.perf_counter() - t0, 1e-6)
        self._last_tps = steps_done / dt
        return {
            "max_seq": self.max_seq,
            "tps": round(self._last_tps, 2),
            "kv_fp8": True,
            "dyn_thresh": self.dyn_thresh,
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
            "kv_fp8": True,
            "prefill_mode": self.prefill_mode,
            "dyn_thresh": self.dyn_thresh,
            "last_tps": round(self._last_tps, 2),
            "last_tokens": self._last_tokens,
        }

    def close(self) -> None:
        """Releases CUDAGraphs, KV-Cache, layers, and pinned embeddings cleanly."""
        self._loaded = False
        for attr in ("graph_solo", "graph_draft", "graph_m4", "k_cache", "v_cache", "layers", "token_embd"):
            if hasattr(self, attr):
                setattr(self, attr, None)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# Backward-compatible alias
QwenMoERuntime = MoERuntime
