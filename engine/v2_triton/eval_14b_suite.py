import argparse
import json
import os
import re
import struct
import subprocess
import sys
import time
import urllib.request

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".triton_cache")
os.makedirs(_CACHE_DIR, exist_ok=True)
os.environ.setdefault("TRITON_CACHE_DIR", _CACHE_DIR)
os.environ.setdefault("TRITON_HOME", _CACHE_DIR)

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset

from gpu_fused_bench import dequant_q4k_to_bf16_torch
from gpu_rvq_fwht_bench import make_hadamard_matrix
from gpu_cudagraph_fwht_bench import fwht128_bf16_kernel
from gpu_compact_opt_bench import rvq_u64_sk_local128_bv128_evict_kernel
from gpu_high_impact_bench import (
    fp8_attn_matvec_kernel,
    rvq_u64_sk_local128_l3_bv128_kernel,
    rvq_fused_gate_up_silu_l2_kernel,
    quantize_attn_fp8,
)
from gpu_3profiles_bench import rvq_fused_gate_up_silu_l3_kernel, rvq_g8_sk_local128_kernel
from qwen25_e2e_bench import GGUFBPE, dequant_q6k_to_bf16_torch, rms_norm, apply_rope
from pack_compact_hpllm import dequant_q8_0_to_bf16_torch


class HPKIA14BRuntime:
    @torch.no_grad()
    def __init__(self, hpkia_path: str, max_seq: int = 8256):
        t0 = time.time()
        with open(hpkia_path, "rb") as f:
            assert f.read(5) == b"HPKIA"
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
            dstart = f.tell()
            meta = hdr["meta"]
            idx_map = {e["name"]: e for e in hdr["index"]}

            def r_gpu(name, dt):
                e = idx_map[name]
                f.seek(dstart + e["off"])
                return torch.from_numpy(np.frombuffer(f.read(e["len"]), dtype=dt).copy()).cuda()

            emb_e = idx_map["token_embd.weight"]
            f.seek(dstart + emb_e["off"])
            emb_raw = np.frombuffer(f.read(emb_e["len"]), dtype=np.uint8)
            if emb_e["kind"] == "gguf_8":
                embd_cpu = dequant_q8_0_to_bf16_torch(emb_raw, emb_e["rows"], emb_e["cols"]).cpu().pin_memory()
            elif emb_e["kind"] == "gguf_14":
                embd_cpu = dequant_q6k_to_bf16_torch(emb_raw, emb_e["rows"], emb_e["cols"]).cpu().pin_memory()
            else:
                embd_cpu = dequant_q4k_to_bf16_torch(emb_raw, emb_e["rows"], emb_e["cols"]).cpu().pin_memory()
            torch.cuda.empty_cache()

            norms, objs, seen = {}, {}, set()
            for name, e in idx_map.items():
                if e["kind"] == "f32":
                    norms[name] = r_gpu(name, np.float32)
                elif e["kind"] == "fp8":
                    base = name.rsplit(".", 1)[0]
                    if base in seen: continue
                    seen.add(base)
                    objs[base] = {
                        "kind": "fp8", "rows": e["rows"], "cols": e["cols"],
                        "w": r_gpu(f"{base}.w", np.uint8).view(torch.float8_e4m3fn),
                        "s": r_gpu(f"{base}.s", np.float32),
                    }
                elif e["kind"] in ("rvq_g4_l2", "rvq_g4_l3"):
                    base = name.rsplit(".", 1)[0]
                    if base in seen: continue
                    seen.add(base)
                    st = 3 if e["kind"] == "rvq_g4_l3" else 2
                    objs[base] = {
                        "kind": e["kind"], "rows": e["rows"], "cols": e["cols"],
                        "sk": r_gpu(f"{base}.sk", np.uint16).view(torch.bfloat16).view(torch.int64),
                        "rblk": r_gpu(f"{base}.rblk", np.uint16).view(torch.bfloat16),
                        "t": [r_gpu(f"{base}.t{i}", np.int64) for i in range(st)],
                        "i": [r_gpu(f"{base}.i{i}", np.uint8) for i in range(st)],
                    }
                elif e["kind"] in ("rvq_g8_l2", "rvq_g8_l3"):
                    base = name.rsplit(".", 1)[0]
                    if base in seen: continue
                    seen.add(base)
                    st = 3 if e["kind"] == "rvq_g8_l3" else 2
                    objs[base] = {
                        "kind": e["kind"], "rows": e["rows"], "cols": e["cols"],
                        "sk": r_gpu(f"{base}.sk", np.uint16).view(torch.bfloat16).view(torch.int64),
                        "rblk": r_gpu(f"{base}.rblk", np.uint16).view(torch.bfloat16),
                        "tl": [r_gpu(f"{base}.tl{i}", np.int64) for i in range(st)],
                        "th": [r_gpu(f"{base}.th{i}", np.int64) for i in range(st)],
                        "i": [r_gpu(f"{base}.i{i}", np.uint8) for i in range(st)],
                    }

        if "output.weight" not in objs:
            lm_w, lm_s = quantize_attn_fp8(embd_cpu.cuda())
            lm_head = {"kind": "fp8", "rows": emb_e["rows"], "cols": emb_e["cols"], "w": lm_w, "s": lm_s}
            torch.cuda.empty_cache()
        else:
            lm_head = objs["output.weight"]

        self.embd_cpu = embd_cpu
        self.tok = GGUFBPE(meta["tokens"], meta["merges"])
        self.eos_ids = {self.tok.encode("<|im_end|>")[0], self.tok.encode("<|endoftext|>")[0]}
        self.max_seq = max_seq

        n_layers = meta["block_count"]
        dim, ffn_dim = meta["dim"], meta["ffn_dim"]
        n_heads, n_kv = meta["n_heads"], meta["n_kv"]
        head_dim = dim // n_heads
        eps, rope_base = meta["eps"], meta["rope_base"]

        inv_freq = 1.0 / (rope_base ** (torch.arange(0, head_dim, 2, device="cuda", dtype=torch.float32) / head_dim))
        pos = torch.arange(max_seq, device="cuda", dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos_tab = emb.cos().to(torch.bfloat16)
        sin_tab = emb.sin().to(torch.bfloat16)

        # FP8 KV-Cache so 8K fits cleanly in 8 GB RTX 5060 alongside 14B p3b
        self.k_cache = torch.zeros((n_layers, n_kv, max_seq, head_dim), device="cuda", dtype=torch.float8_e4m3fn)
        self.v_cache = torch.zeros((n_layers, n_kv, max_seq, head_dim), device="cuda", dtype=torch.float8_e4m3fn)
        self.x_in = torch.empty(dim, device="cuda", dtype=torch.bfloat16)
        x_rot_d = torch.empty(dim, device="cuda", dtype=torch.bfloat16)
        x_rot_f = torch.empty(ffn_dim, device="cuda", dtype=torch.bfloat16)
        qb = torch.empty(dim, device="cuda", dtype=torch.float32)
        kb = torch.empty(n_kv * head_dim, device="cuda", dtype=torch.float32)
        vb = torch.empty(n_kv * head_dim, device="cuda", dtype=torch.float32)
        ob = torch.empty(dim, device="cuda", dtype=torch.float32)
        ffn_mid = torch.empty(ffn_dim, device="cuda", dtype=torch.bfloat16)
        gb = torch.empty(ffn_dim, device="cuda", dtype=torch.float32)
        ub = torch.empty(ffn_dim, device="cuda", dtype=torch.float32)
        db = torch.empty(dim, device="cuda", dtype=torch.float32)
        logits_buf = torch.empty(lm_head["rows"], device="cuda", dtype=torch.float32)

        def run_lin(o, x1, xr1, out_f32):
            r, c = o["rows"], o["cols"]
            if o["kind"] == "fp8":
                fp8_attn_matvec_kernel[(r,)](o["w"], o["s"], x1, out_f32, r, c, BLOCK_K=256)
            elif o["kind"] == "rvq_g4_l3":
                rvq_u64_sk_local128_l3_bv128_kernel[(r,)](o["i"][0], o["t"][0], o["i"][1], o["t"][1], o["i"][2], o["t"][2], o["rblk"], xr1.view(torch.int64), o["sk"], out_f32, r, c, BLOCK_V=128)
            elif o["kind"] == "rvq_g4_l2":
                rvq_u64_sk_local128_bv128_evict_kernel[(r,)](o["i"][0], o["t"][0], o["i"][1], o["t"][1], o["rblk"], xr1.view(torch.int64), o["sk"], out_f32, r, c, BLOCK_V=128)
            elif o["kind"] == "rvq_g8_l2":
                rvq_g8_sk_local128_kernel[(r,)](o["i"][0], o["tl"][0], o["th"][0], o["i"][1], o["tl"][1], o["th"][1], o["i"][0], o["tl"][0], o["th"][0], o["rblk"], xr1.view(torch.int64), o["sk"], out_f32, r, c, STAGES=2, BLOCK_V8=64)
            else:
                rvq_g8_sk_local128_kernel[(r,)](o["i"][0], o["tl"][0], o["th"][0], o["i"][1], o["tl"][1], o["th"][1], o["i"][2], o["tl"][2], o["th"][2], o["rblk"], xr1.view(torch.int64), o["sk"], out_f32, r, c, STAGES=3, BLOCK_V8=64)

        attn_needs_fwht = (objs["blk.0.attn_q.weight"]["kind"] != "fp8")

        def decode_step(pos_t, mask):
            x = self.x_in
            cos = cos_tab.index_select(0, pos_t).view(1, 1, 1, head_dim)
            sin = sin_tab.index_select(0, pos_t).view(1, 1, 1, head_dim)
            for i in range(n_layers):
                p = f"blk.{i}"
                h = rms_norm(x, norms[f"{p}.attn_norm.weight"], eps)
                if attn_needs_fwht:
                    fwht128_bf16_kernel[(dim // 128,)](h, x_rot_d)
                run_lin(objs[f"{p}.attn_q.weight"], h, x_rot_d, qb)
                run_lin(objs[f"{p}.attn_k.weight"], h, x_rot_d, kb)
                run_lin(objs[f"{p}.attn_v.weight"], h, x_rot_d, vb)
                q = (qb.to(torch.bfloat16) + norms[f"{p}.attn_q.bias"].to(torch.bfloat16)).view(1, n_heads, 1, head_dim)
                k = (kb.to(torch.bfloat16) + norms[f"{p}.attn_k.bias"].to(torch.bfloat16)).view(1, n_kv, 1, head_dim)
                v = (vb.to(torch.bfloat16) + norms[f"{p}.attn_v.bias"].to(torch.bfloat16)).view(1, n_kv, 1, head_dim)
                q, k = apply_rope(q, k, cos, sin)
                self.k_cache[i].view(torch.uint8).index_copy_(1, pos_t, k.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).view(n_kv, 1, head_dim))
                self.v_cache[i].view(torch.uint8).index_copy_(1, pos_t, v.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).view(n_kv, 1, head_dim))
                kr = self.k_cache[i].to(torch.bfloat16).repeat_interleave(n_heads // n_kv, dim=0).unsqueeze(0)
                vr = self.v_cache[i].to(torch.bfloat16).repeat_interleave(n_heads // n_kv, dim=0).unsqueeze(0)
                ao = F.scaled_dot_product_attention(q, kr, vr, attn_mask=mask).view(dim)
                if attn_needs_fwht:
                    fwht128_bf16_kernel[(dim // 128,)](ao, x_rot_d)
                run_lin(objs[f"{p}.attn_output.weight"], ao, x_rot_d, ob)
                x = x + ob.to(torch.bfloat16)

                h2 = rms_norm(x, norms[f"{p}.ffn_norm.weight"], eps)
                fwht128_bf16_kernel[(dim // 128,)](h2, x_rot_d)
                fg = objs[f"{p}.ffn_gate.weight"]
                fu = objs[f"{p}.ffn_up.weight"]
                if fg["kind"] == "rvq_g4_l3":
                    rvq_fused_gate_up_silu_l3_kernel[(ffn_dim,)](
                        fg["i"][0], fg["t"][0], fg["i"][1], fg["t"][1], fg["i"][2], fg["t"][2], fg["rblk"], fg["sk"],
                        fu["i"][0], fu["t"][0], fu["i"][1], fu["t"][1], fu["i"][2], fu["t"][2], fu["rblk"], fu["sk"],
                        x_rot_d.view(torch.int64), ffn_mid, ffn_dim, dim, BLOCK_V=128
                    )
                elif fg["kind"] == "rvq_g4_l2":
                    rvq_fused_gate_up_silu_l2_kernel[(ffn_dim,)](
                        fg["i"][0], fg["t"][0], fg["i"][1], fg["t"][1], fg["rblk"], fg["sk"],
                        fu["i"][0], fu["t"][0], fu["i"][1], fu["t"][1], fu["rblk"], fu["sk"],
                        x_rot_d.view(torch.int64), ffn_mid, ffn_dim, dim, BLOCK_V=128
                    )
                else:
                    run_lin(fg, h2, x_rot_d, gb)
                    run_lin(fu, h2, x_rot_d, ub)
                    ffn_mid.copy_((F.silu(gb) * ub).to(torch.bfloat16))

                fwht128_bf16_kernel[(ffn_dim // 128,)](ffn_mid, x_rot_f)
                run_lin(objs[f"{p}.ffn_down.weight"], ffn_mid, x_rot_f, db)
                x = x + db.to(torch.bfloat16)

            x = rms_norm(x, norms["output_norm.weight"], eps)
            if lm_head["kind"] != "fp8":
                fwht128_bf16_kernel[(dim // 128,)](x, x_rot_d)
            run_lin(lm_head, x, x_rot_d, logits_buf)
            return torch.argmax(logits_buf)

        self.pos_t = torch.tensor([0], device="cuda", dtype=torch.long)
        self.mask = torch.full((1, 1, 1, max_seq), float("-inf"), device="cuda", dtype=torch.bfloat16)
        self.x_in.copy_(self.embd_cpu[100])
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

        self.norms = norms
        self.objs = objs
        self.lm_head = lm_head
        self.n_layers = n_layers
        self.dim = dim
        self.n_heads = n_heads
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.eps = eps
        self.cos_tab = cos_tab
        self.sin_tab = sin_tab
        self.attn_needs_fwht = attn_needs_fwht
        self.h128_bf16 = make_hadamard_matrix(128, device="cuda").to(torch.bfloat16)
        self.run_lin = run_lin
        self.x_rot_d = x_rot_d
        self.logits_buf = logits_buf
        free_b, _ = torch.cuda.mem_get_info()
        print(f"HPKIA 14B runtime ready ({hpkia_path}) in {time.time()-t0:.1f}s | CUDA free={free_b/(1024**2):.0f} MB", flush=True)

    @torch.no_grad()
    def _prefill_lin(self, o, x_bf16: torch.Tensor, xr_bf16: torch.Tensor) -> torch.Tensor:
        r, c = o["rows"], o["cols"]
        kind = o["kind"]
        if kind == "fp8":
            w = o["w"].to(torch.bfloat16) * o["s"].unsqueeze(1).to(torch.bfloat16)
            return F.linear(x_bf16, w)
        if kind in ("rvq_g4_l2", "rvq_g4_l3"):
            st = 3 if kind == "rvq_g4_l3" else 2
            cb0 = o["t"][0].view(torch.bfloat16).view(256, 4)
            w_u = cb0[o["i"][0].long()]
            for s in range(1, st):
                cbs = o["t"][s].view(torch.bfloat16).view(256, 4)
                w_u = w_u + cbs[o["i"][s].long()]
        else:
            st = 3 if kind == "rvq_g8_l3" else 2
            cb0 = torch.cat([o["tl"][0].view(torch.bfloat16).view(256, 4), o["th"][0].view(torch.bfloat16).view(256, 4)], dim=1)
            w_u = cb0[o["i"][0].long()]
            for s in range(1, st):
                cbs = torch.cat([o["tl"][s].view(torch.bfloat16).view(256, 4), o["th"][s].view(torch.bfloat16).view(256, 4)], dim=1)
                w_u = w_u + cbs[o["i"][s].long()]
        w_rot = (w_u.view(r, c // 128, 128) * o["rblk"].view(r, c // 128, 1)).view(r, c) * o["sk"].view(torch.bfloat16).unsqueeze(0)
        return F.linear(xr_bf16, w_rot)

    @torch.no_grad()
    def prefill_chunked(self, ids, start_pos: int = 0, chunk_size: int = 512, return_all_logits: bool = False):
        if start_pos == 0:
            self.mask.fill_(float("-inf"))
        total_n = len(ids)
        last_logits = None
        all_logits = []

        def rms_b(x, w):
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(torch.bfloat16) * w.to(torch.bfloat16)

        def fwht_b(x, sl):
            return (x.view(sl, x.shape[1] // 128, 128) @ self.h128_bf16).view(sl, x.shape[1])

        for off in range(0, total_n, chunk_size):
            c_ids = ids[off:off + chunk_size]
            sl = len(c_ids)
            p0 = start_pos + off
            p1 = p0 + sl
            self.mask[0, 0, 0, p0:p1] = 0.0

            H = self.embd_cpu[torch.tensor(c_ids, dtype=torch.long)].cuda().to(torch.bfloat16)
            cos = self.cos_tab[p0:p1].view(1, 1, sl, self.head_dim)
            sin = self.sin_tab[p0:p1].view(1, 1, sl, self.head_dim)

            # Causal attention mask for (sl, p1): upper triangle in suffix [p0:p1] masked
            att_m = torch.zeros((1, 1, sl, p1), device="cuda", dtype=torch.bfloat16)
            if sl > 1:
                tri = torch.triu(torch.full((sl, sl), float("-inf"), device="cuda", dtype=torch.bfloat16), diagonal=1)
                att_m[0, 0, :, p0:p1] = tri

            for i in range(self.n_layers):
                p = f"blk.{i}"
                h = rms_b(H, self.norms[f"{p}.attn_norm.weight"])
                hr = fwht_b(h, sl) if self.attn_needs_fwht else h
                q = (self._prefill_lin(self.objs[f"{p}.attn_q.weight"], h, hr) + self.norms[f"{p}.attn_q.bias"].to(torch.bfloat16)).view(1, sl, self.n_heads, self.head_dim).transpose(1, 2)
                k = (self._prefill_lin(self.objs[f"{p}.attn_k.weight"], h, hr) + self.norms[f"{p}.attn_k.bias"].to(torch.bfloat16)).view(1, sl, self.n_kv, self.head_dim).transpose(1, 2)
                v = (self._prefill_lin(self.objs[f"{p}.attn_v.weight"], h, hr) + self.norms[f"{p}.attn_v.bias"].to(torch.bfloat16)).view(1, sl, self.n_kv, self.head_dim).transpose(1, 2)
                q, k = apply_rope(q, k, cos, sin)
                self.k_cache[i, :, p0:p1, :].copy_(k[0].clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
                self.v_cache[i, :, p0:p1, :].copy_(v[0].clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
                kr = self.k_cache[i, :, :p1, :].to(torch.bfloat16).repeat_interleave(self.n_heads // self.n_kv, dim=0).unsqueeze(0)
                vr = self.v_cache[i, :, :p1, :].to(torch.bfloat16).repeat_interleave(self.n_heads // self.n_kv, dim=0).unsqueeze(0)
                ao = F.scaled_dot_product_attention(q, kr, vr, attn_mask=att_m).transpose(1, 2).contiguous().view(sl, self.dim)
                aor = fwht_b(ao, sl) if self.attn_needs_fwht else ao
                H = H + self._prefill_lin(self.objs[f"{p}.attn_output.weight"], ao, aor)

                h2 = rms_b(H, self.norms[f"{p}.ffn_norm.weight"])
                hr2 = fwht_b(h2, sl)
                mid = F.silu(self._prefill_lin(self.objs[f"{p}.ffn_gate.weight"], h2, hr2)) * self._prefill_lin(self.objs[f"{p}.ffn_up.weight"], h2, hr2)
                H = H + self._prefill_lin(self.objs[f"{p}.ffn_down.weight"], mid, fwht_b(mid, sl))

            if return_all_logits:
                for t in range(sl):
                    x_t = rms_norm(H[t], self.norms["output_norm.weight"], self.eps)
                    if self.lm_head["kind"] != "fp8":
                        fwht128_bf16_kernel[(self.dim // 128,)](x_t, self.x_rot_d)
                    self.run_lin(self.lm_head, x_t, self.x_rot_d, self.logits_buf)
                    all_logits.append(self.logits_buf.clone())
            elif p1 == start_pos + total_n:
                x_t = rms_norm(H[-1], self.norms["output_norm.weight"], self.eps)
                if self.lm_head["kind"] != "fp8":
                    fwht128_bf16_kernel[(self.dim // 128,)](x_t, self.x_rot_d)
                self.run_lin(self.lm_head, x_t, self.x_rot_d, self.logits_buf)
                last_logits = self.logits_buf.clone()

        if return_all_logits:
            return torch.stack(all_logits, dim=0)
        return last_logits

    @torch.no_grad()
    def forward_packed_arc(self, batch_exs):
        all_ids = []
        all_pos = []
        spans = []  # per question: (p_last_idx, [(c_off, c_ids), ...])
        total_t = 0
        for ex in batch_exs:
            p_ids = self.tok.encode(f"Question: {ex['question']}\nAnswer:")
            p_off = total_t
            p_len = len(p_ids)
            all_ids.extend(p_ids)
            all_pos.extend(range(p_len))
            total_t += p_len
            p_last = total_t - 1

            c_list = []
            for c_txt in ex["choices"]["text"]:
                c_ids = self.tok.encode(" " + c_txt)
                if len(c_ids) > 1:
                    c_off = total_t
                    all_ids.extend(c_ids[:-1])
                    all_pos.extend(range(p_len, p_len + len(c_ids) - 1))
                    total_t += len(c_ids) - 1
                    c_list.append((c_off, c_ids, c_txt))
                else:
                    c_list.append((-1, c_ids, c_txt))
            spans.append((p_off, p_len, p_last, c_list))

        sl = total_t
        att_m = torch.full((1, 1, sl, sl), float("-inf"), device="cuda", dtype=torch.bfloat16)
        for p_off, p_len, p_last, c_list in spans:
            p_end = p_off + p_len
            att_m[0, 0, p_off:p_end, p_off:p_end] = torch.triu(
                torch.full((p_len, p_len), float("-inf"), device="cuda", dtype=torch.bfloat16), diagonal=1
            )
            for c_off, c_ids, _ in c_list:
                cl = len(c_ids) - 1
                if cl > 0:
                    c_end = c_off + cl
                    att_m[0, 0, c_off:c_end, p_off:p_end] = 0.0
                    att_m[0, 0, c_off:c_end, c_off:c_end] = torch.triu(
                        torch.full((cl, cl), float("-inf"), device="cuda", dtype=torch.bfloat16), diagonal=1
                    )

        H = self.embd_cpu[torch.tensor(all_ids, dtype=torch.long)].cuda().to(torch.bfloat16)
        pos_idx = torch.tensor(all_pos, device="cuda", dtype=torch.long)
        cos = self.cos_tab.index_select(0, pos_idx).view(1, 1, sl, self.head_dim)
        sin = self.sin_tab.index_select(0, pos_idx).view(1, 1, sl, self.head_dim)

        def rms_b(x, w):
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(torch.bfloat16) * w.to(torch.bfloat16)

        def fwht_b(x):
            return (x.view(sl, x.shape[1] // 128, 128) @ self.h128_bf16).view(sl, x.shape[1])

        for i in range(self.n_layers):
            p = f"blk.{i}"
            h = rms_b(H, self.norms[f"{p}.attn_norm.weight"])
            hr = fwht_b(h) if self.attn_needs_fwht else h
            q = (self._prefill_lin(self.objs[f"{p}.attn_q.weight"], h, hr) + self.norms[f"{p}.attn_q.bias"].to(torch.bfloat16)).view(1, sl, self.n_heads, self.head_dim).transpose(1, 2)
            k = (self._prefill_lin(self.objs[f"{p}.attn_k.weight"], h, hr) + self.norms[f"{p}.attn_k.bias"].to(torch.bfloat16)).view(1, sl, self.n_kv, self.head_dim).transpose(1, 2)
            v = (self._prefill_lin(self.objs[f"{p}.attn_v.weight"], h, hr) + self.norms[f"{p}.attn_v.bias"].to(torch.bfloat16)).view(1, sl, self.n_kv, self.head_dim).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)
            kr = k.repeat_interleave(self.n_heads // self.n_kv, dim=1)
            vr = v.repeat_interleave(self.n_heads // self.n_kv, dim=1)
            ao = F.scaled_dot_product_attention(q, kr, vr, attn_mask=att_m).transpose(1, 2).contiguous().view(sl, self.dim)
            aor = fwht_b(ao) if self.attn_needs_fwht else ao
            H = H + self._prefill_lin(self.objs[f"{p}.attn_output.weight"], ao, aor)

            h2 = rms_b(H, self.norms[f"{p}.ffn_norm.weight"])
            hr2 = fwht_b(h2)
            mid = F.silu(self._prefill_lin(self.objs[f"{p}.ffn_gate.weight"], h2, hr2)) * self._prefill_lin(self.objs[f"{p}.ffn_up.weight"], h2, hr2)
            H = H + self._prefill_lin(self.objs[f"{p}.ffn_down.weight"], mid, fwht_b(mid))

        # Compute logits only for needed positions (p_last and c_off..c_end-1)
        need_pos = []
        for _, _, p_last, c_list in spans:
            need_pos.append(p_last)
            for c_off, c_ids, _ in c_list:
                if len(c_ids) > 1:
                    need_pos.extend(range(c_off, c_off + len(c_ids) - 1))
        need_pos = sorted(set(need_pos))
        logits_map = {}
        for pos_p in need_pos:
            x_t = rms_norm(H[pos_p], self.norms["output_norm.weight"], self.eps)
            if self.lm_head["kind"] != "fp8":
                fwht128_bf16_kernel[(self.dim // 128,)](x_t, self.x_rot_d)
            self.run_lin(self.lm_head, x_t, self.x_rot_d, self.logits_buf)
            logits_map[pos_p] = F.log_softmax(self.logits_buf, dim=-1).cpu()

        c_norm, c_raw = 0, 0
        for ex, (_, _, p_last, c_list) in zip(batch_exs, spans):
            scores_norm, scores_raw = [], []
            lp0 = logits_map[p_last]
            for c_off, c_ids, c_txt in c_list:
                ll = float(lp0[c_ids[0]].item())
                for j, tid in enumerate(c_ids[1:]):
                    ll += float(logits_map[c_off + j][tid].item())
                scores_raw.append(ll)
                scores_norm.append(ll / max(len(c_txt), 1))
            ans_key = ex["answerKey"]
            labels = ex["choices"]["label"]
            gold_idx = labels.index(ans_key) if ans_key in labels else int(ans_key) - 1
            if int(np.argmax(scores_norm)) == gold_idx:
                c_norm += 1
            if int(np.argmax(scores_raw)) == gold_idx:
                c_raw += 1
        return c_norm, c_raw

    @torch.no_grad()
    def generate_greedy(self, prompt_text: str, max_new_tokens: int = 160, stop_strs=None) -> str:
        ids = self.tok.encode(prompt_text)
        if len(ids) >= self.max_seq - max_new_tokens - 8:
            ids = ids[-(self.max_seq - max_new_tokens - 8):]
        last_logits = self.prefill_chunked(ids, start_pos=0, chunk_size=2048, return_all_logits=False)
        gen = [int(torch.argmax(last_logits).item())]
        cur_p = len(ids)
        while gen[-1] not in self.eos_ids and len(gen) < max_new_tokens and cur_p < self.max_seq - 1:
            if stop_strs and len(gen) % 4 == 0:
                cur_txt = self.tok.decode(gen)
                if any(s in cur_txt for s in stop_strs):
                    break
            self.x_in.copy_(self.embd_cpu[gen[-1]], non_blocking=True)
            self.pos_t.fill_(cur_p)
            self.mask[0, 0, 0, cur_p] = 0.0
            self.graph.replay()
            gen.append(int(self.out_tok.item()))
            cur_p += 1
        torch.cuda.synchronize()
        if gen and gen[-1] in self.eos_ids:
            gen = gen[:-1]
        out = self.tok.decode(gen)
        if stop_strs:
            for s in stop_strs:
                if s in out:
                    out = out.split(s, 1)[0]
        return out


def ollama_generate(model: str, prompt: str, max_tokens: int, stop=None, num_ctx: int = 2048) -> str:
    body = {
        "model": model,
        "prompt": prompt,
        "raw": True,
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": max_tokens, "num_ctx": num_ctx},
    }
    if stop:
        body["options"]["stop"] = stop
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        return json.loads(resp.read().decode("utf-8")).get("response", "")


def eval_arc_hpkia(rt: HPKIA14BRuntime):
    ds = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test"))
    correct_norm = 0
    correct_raw = 0
    t0 = time.time()
    bs = 12
    for s in range(0, len(ds), bs):
        batch = ds[s:s + bs]
        cn, cr = rt.forward_packed_arc(batch)
        correct_norm += cn
        correct_raw += cr
        done = min(s + bs, len(ds))
        if (s // bs + 1) % 10 == 0 or done == len(ds):
            print(f"  [ARC] {done}/{len(ds)} | acc_norm={100*correct_norm/done:.2f}% | acc={100*correct_raw/done:.2f}% ({time.time()-t0:.1f}s)", flush=True)
    return {"total": len(ds), "acc_norm": round(100 * correct_norm / len(ds), 2), "acc": round(100 * correct_raw / len(ds), 2), "seconds": round(time.time() - t0, 1)}


def run_humaneval_code(code: str) -> bool:
    try:
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=3)
        return p.returncode == 0
    except Exception:
        return False


def eval_humaneval(gen_fn, tag: str, limit: int = 164):
    ds = load_dataset("openai/openai_humaneval", split="test").select(range(limit))
    passed = 0
    t0 = time.time()
    stops = ["\ndef ", "\nclass ", "\nif __name__", "\n#", "<|im_end|>", "<|endoftext|>"]
    for idx, ex in enumerate(ds):
        comp = gen_fn(ex["prompt"], 160, stops)
        full_code = ex["prompt"] + comp + "\n" + ex["test"] + f"\ncheck({ex['entry_point']})\n"
        if run_humaneval_code(full_code):
            passed += 1
        if (idx + 1) % 40 == 0 or idx == len(ds) - 1:
            print(f"  [HumanEval {tag}] {idx+1}/{len(ds)} | pass@1={100*passed/(idx+1):.2f}% ({time.time()-t0:.1f}s)", flush=True)
    return {"total": len(ds), "passed": passed, "pass@1": round(100 * passed / len(ds), 2), "seconds": round(time.time() - t0, 1)}


GSM8K_4SHOT = """Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?
Let's think step by step.
There are 15 trees originally. Then there were 21 trees after some more were planted. So 21 - 15 = 6.
#### 6

Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?
Let's think step by step.
There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5.
#### 5

Question: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?
Let's think step by step.
Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39.
#### 39

Question: Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?
Let's think step by step.
Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8.
#### 8

"""


def extract_num(txt: str) -> str:
    m = re.search(r"####\s*([-+]?\d[\d,]*\.?\d*)", txt)
    if m:
        return m.group(1).replace(",", "")
    nums = re.findall(r"[-+]?\d[\d,]*\.?\d*", txt)
    return nums[-1].replace(",", "") if nums else ""


def eval_gsm8k(gen_fn, tag: str, limit: int = 60):
    ds = load_dataset("openai/gsm8k", "main", split="test").select(range(limit))
    correct = 0
    t0 = time.time()
    stops = ["\nQuestion:", "<|im_end|>", "<|endoftext|>"]
    for idx, ex in enumerate(ds):
        prompt = GSM8K_4SHOT + f"Question: {ex['question']}\nLet's think step by step.\n"
        out = gen_fn(prompt, 220, stops)
        pred = extract_num(out)
        gold = extract_num(ex["answer"])
        if pred == gold and gold != "":
            correct += 1
        if (idx + 1) % 15 == 0 or idx == limit - 1:
            print(f"  [GSM8K {tag}] {idx+1}/{limit} | EM={100*correct/(idx+1):.2f}% ({time.time()-t0:.1f}s)", flush=True)
    return {"total": limit, "correct": correct, "exact_match": round(100 * correct / limit, 2), "seconds": round(time.time() - t0, 1)}


def build_ruler_8k_samples(tok: GGUFBPE):
    filler = (
        "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
        "Water flows downstream through rocky valleys and quiet forests under passing clouds. "
    )
    filler_n = len(tok.encode(filler))
    copies = max(1, (7600 // 18) // max(filler_n, 1))
    samples = []
    # 6 Multi-Key NIAH (~7700 tokens)
    for k in range(6):
        rng = np.random.RandomState(100 + k)
        keys = [f"KEY_{k}_{j}_{rng.randint(1000,9999)}" for j in range(6)]
        vals = [str(rng.randint(100000, 999999)) for _ in range(6)]
        target_j = k % 6
        chunks = [filler * copies for _ in range(18)]
        for j in range(6):
            pos = (j * 3) % len(chunks)
            chunks[pos] += f" Special magic number for {keys[j]} is: {vals[j]}. "
        ctx = " ".join(chunks)
        prompt = (
            f"<|im_start|>user\nRead the following text carefully and find the magic number for {keys[target_j]}.\n\n"
            f"{ctx}\n\nWhat is the special magic number for {keys[target_j]}? Answer with only the number.<|im_end|>\n<|im_start|>assistant\n"
        )
        samples.append(("multi_key", prompt, vals[target_j]))

    # 6 Variable Tracking (~7700 tokens)
    for k in range(6):
        rng = np.random.RandomState(200 + k)
        val = str(rng.randint(10000, 99999))
        names = [f"X{i}" for i in range(6)]
        rng.shuffle(names)
        stmts = [f"VAR {names[0]} = {val}."]
        for j in range(1, 5):
            stmts.append(f"VAR {names[j]} = VAR {names[j-1]}.")
        chunks = [filler * copies for _ in range(18)]
        for j, st in enumerate(stmts):
            chunks[j * 3 + 1] += f" {st} "
        ctx = " ".join(chunks)
        prompt = (
            f"<|im_start|>user\nTrack the variable assignments in the text below.\n\n{ctx}\n\n"
            f"What is the final numeric value of VAR {names[4]}? Answer with only the number.<|im_end|>\n<|im_start|>assistant\n"
        )
        samples.append(("var_track", prompt, val))
    return samples


def eval_ruler_8k(gen_fn, tok: GGUFBPE, tag: str):
    samples = build_ruler_8k_samples(tok)
    ok = 0
    t0 = time.time()
    for idx, (kind, prompt, gold) in enumerate(samples):
        out = gen_fn(prompt, 32, ["<|im_end|>", "\n"])
        hit = gold in out
        if hit:
            ok += 1
        print(f"  [RULER-8K {tag}] {idx+1}/12 ({kind}) | hit={hit} | gold={gold} | pred={out.strip()!r}", flush=True)
    return {"total": 12, "correct": ok, "score": round(100 * ok / 12, 2), "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["p3b", "q3"], required=True)
    ap.add_argument("--tests", default="arc,humaneval,gsm8k,ruler8k")
    ap.add_argument("--he-limit", type=int, default=164)
    ap.add_argument("--gsm-limit", type=int, default=60)
    args = ap.parse_args()

    tests = set(args.tests.split(","))
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt_path = os.path.join(base_dir, f"eval_14b_{args.target}.json")
    results = {}
    if os.path.exists(ckpt_path):
        with open(ckpt_path, "r", encoding="utf-8") as f:
            results = json.load(f)

    if args.target == "p3b":
        rt = HPKIA14BRuntime(os.path.join(base_dir, "qwen25_14b_p3b.hpkia"), max_seq=8256)
        gen_fn = lambda p, mt, st: rt.generate_greedy(p, max_new_tokens=mt, stop_strs=st)
        if "arc" in tests and "arc" not in results:
            results["arc"] = eval_arc_hpkia(rt)
            with open(ckpt_path, "w", encoding="utf-8") as f: json.dump(results, f, indent=2)
        if "humaneval" in tests and "humaneval" not in results:
            results["humaneval"] = eval_humaneval(gen_fn, "p3b", limit=args.he_limit)
            with open(ckpt_path, "w", encoding="utf-8") as f: json.dump(results, f, indent=2)
        if "gsm8k" in tests and "gsm8k" not in results:
            results["gsm8k"] = eval_gsm8k(gen_fn, "p3b", limit=args.gsm_limit)
            with open(ckpt_path, "w", encoding="utf-8") as f: json.dump(results, f, indent=2)
        if "ruler8k" in tests and "ruler8k" not in results:
            results["ruler8k"] = eval_ruler_8k(gen_fn, rt.tok, "p3b")
            with open(ckpt_path, "w", encoding="utf-8") as f: json.dump(results, f, indent=2)
    else:
        # Need tokenizer for RULER 8K prompt construction
        from hpllm_7b_bench import parse_gguf_header_only
        meta, _, _ = parse_gguf_header_only(r"K:\Programas\Modelos\blobs\sha256-667573d263959ccd1ec19da8e677490341cc083d73252dc464f1664c77adb17d")
        tok = GGUFBPE(meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.merges"])
        model_name = "qwen2.5:14b-instruct-q3_K_S"
        gen_fn_2k = lambda p, mt, st: ollama_generate(model_name, p, mt, stop=st, num_ctx=2048)
        gen_fn_8k = lambda p, mt, st: ollama_generate(model_name, p, mt, stop=st, num_ctx=8256)
        if "humaneval" in tests and "humaneval" not in results:
            results["humaneval"] = eval_humaneval(gen_fn_2k, "q3_K_S", limit=args.he_limit)
            with open(ckpt_path, "w", encoding="utf-8") as f: json.dump(results, f, indent=2)
        if "gsm8k" in tests and "gsm8k" not in results:
            results["gsm8k"] = eval_gsm8k(gen_fn_2k, "q3_K_S", limit=args.gsm_limit)
            with open(ckpt_path, "w", encoding="utf-8") as f: json.dump(results, f, indent=2)
        if "ruler8k" in tests and "ruler8k" not in results:
            results["ruler8k"] = eval_ruler_8k(gen_fn_8k, tok, "q3_K_S")
            with open(ckpt_path, "w", encoding="utf-8") as f: json.dump(results, f, indent=2)

    print(f"[DONE {args.target}] {json.dumps(results)}", flush=True)


if __name__ == "__main__":
    main()
