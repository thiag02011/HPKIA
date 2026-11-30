import os
import re
import math
import struct
import time

_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".triton_cache")
os.makedirs(_CACHE_DIR, exist_ok=True)
os.environ.setdefault("TRITON_CACHE_DIR", _CACHE_DIR)
os.environ.setdefault("TRITON_HOME", _CACHE_DIR)

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset

from gpu_fused_bench import (
    MODEL_PATH,
    dequant_q4k_to_bf16_torch,
    compress_tiny_soa_bf16_gpu,
    matvec_tiny_soa_fused_kernel,
)
from gpu_rvq_bench import gpu_kmeans, encode_vq_chunked
from gpu_rvq_fwht_bench import make_hadamard_matrix, apply_fwht_blocks
from gpu_hybrid_u64_bench import pack_table_u64
from gpu_cudagraph_fwht_bench import fwht128_bf16_kernel, rvq_u64_soa_sk_g4_kernel
from gpu_local64v_bench import rvq_u64_sk_local128_bv64_kernel


# ---------------------------------------------------------------------------
# 1. GGUF Full Loader + Q6_K Dequantizer + GPT-2 BPE Tokenizer
# ---------------------------------------------------------------------------
def dequant_q6k_to_bf16_torch(raw_u8: np.ndarray, rows: int, cols: int) -> torch.Tensor:
    n_blk = (rows * cols) // 256
    blk = torch.from_numpy(raw_u8.copy()).cuda().view(n_blk, 210)
    ql = blk[:, 0:128].view(n_blk, 2, 64).to(torch.int32)
    qh = blk[:, 128:192].view(n_blk, 2, 32).to(torch.int32)
    sc = blk[:, 192:208].view(torch.int8).view(n_blk, 2, 8).to(torch.float32)
    d = blk[:, 208:210].contiguous().view(torch.float16).to(torch.float32).unsqueeze(-1)  # (n_blk, 2, 1)

    ql_lo = ql[:, :, 0:32]
    ql_hi = ql[:, :, 32:64]

    q1 = ((ql_lo & 0xF) | (((qh >> 0) & 3) << 4)) - 32
    q2 = ((ql_hi & 0xF) | (((qh >> 2) & 3) << 4)) - 32
    q3 = ((ql_lo >> 4) | (((qh >> 4) & 3) << 4)) - 32
    q4 = ((ql_hi >> 4) | (((qh >> 6) & 3) << 4)) - 32

    # Split each 32-elem group into two 16-elem sub-groups to match sc[0..7]
    def mul_sc(q, sc_idx):
        q16 = q.view(n_blk, 2, 2, 16).to(torch.float32)
        s16 = sc[:, :, sc_idx:sc_idx + 2].unsqueeze(-1)
        return (q16 * s16).view(n_blk, 2, 32)

    out = torch.cat([mul_sc(q1, 0), mul_sc(q2, 2), mul_sc(q3, 4), mul_sc(q4, 6)], dim=2)
    out = (out * d).view(rows, cols).to(torch.bfloat16)
    return out


class GGUFBPE:
    def __init__(self, tokens, merges):
        self.vocab = tokens
        self.tok2id = {t: i for i, t in enumerate(tokens)}
        self.bpe_ranks = {}
        for rank, m in enumerate(merges):
            parts = m.split(" ")
            if len(parts) == 2:
                self.bpe_ranks[(parts[0], parts[1])] = rank
        self.byte_encoder = self._bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self.pat = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+""")
        self.cache = {}

    @staticmethod
    def _bytes_to_unicode():
        bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        return dict(zip(bs, [chr(c) for c in cs]))

    def _bpe(self, token: str):
        if token in self.cache:
            return self.cache[token]
        word = tuple(token)
        if len(word) <= 1:
            return word
        while True:
            pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]
            best = min(pairs, key=lambda p: self.bpe_ranks.get(p, 10**9))
            if best not in self.bpe_ranks:
                break
            first, second = best
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
        self.cache[token] = word
        return word

    def encode(self, text: str):
        ids = []
        # Handle <|im_start|> / <|im_end|> special tokens
        special_re = re.compile(r"(<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>)")
        for chunk in special_re.split(text):
            if not chunk:
                continue
            if chunk in self.tok2id:
                ids.append(self.tok2id[chunk])
                continue
            for m in self.pat.findall(chunk):
                b_str = "".join(self.byte_encoder[b] for b in m.encode("utf-8"))
                for bpe_tok in self._bpe(b_str):
                    if bpe_tok in self.tok2id:
                        ids.append(self.tok2id[bpe_tok])
        return ids

    def decode(self, ids):
        text = "".join(self.vocab[i] for i in ids if 0 <= i < len(self.vocab))
        raw_bytes = bytearray(self.byte_decoder[c] for c in text if c in self.byte_decoder)
        return raw_bytes.decode("utf-8", errors="replace")


def load_qwen25_from_gguf(path: str):
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        version, tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))

        def rs():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        def rv(vt):
            if vt in (0, 1, 7):
                return struct.unpack("<B", f.read(1))[0]
            if vt in (2, 3):
                return struct.unpack("<H", f.read(2))[0]
            if vt == 4:
                return struct.unpack("<I", f.read(4))[0]
            if vt == 5:
                return struct.unpack("<i", f.read(4))[0]
            if vt == 6:
                return struct.unpack("<f", f.read(4))[0]
            if vt in (10, 11, 12):
                return struct.unpack("<Q", f.read(8))[0]
            if vt == 8:
                return rs()
            if vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                return [rv(et) for _ in range(cnt)]
            raise ValueError(f"Unknown vt={vt}")

        meta = {}
        for _ in range(kv_count):
            k = rs()
            vt = struct.unpack("<I", f.read(4))[0]
            meta[k] = rv(vt)

        alignment = meta.get("general.alignment", 32)
        t_infos = []
        for _ in range(tensor_count):
            name = rs()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            t_infos.append((name, dims, ttype, offset))

        pos = f.tell()
        data_off = ((pos + alignment - 1) // alignment) * alignment

        weights = {}
        for name, dims, ttype, offset in t_infos:
            elems = 1
            for d in dims:
                elems *= int(d)
            f.seek(data_off + offset)
            if ttype == 0:  # F32
                arr = np.frombuffer(f.read(elems * 4), dtype=np.float32)
                weights[name] = torch.from_numpy(arr.copy()).cuda()
            elif ttype == 12:  # Q4_K
                rows, cols = int(dims[1]), int(dims[0])
                raw = np.frombuffer(f.read((elems // 256) * 144), dtype=np.uint8)
                weights[name] = dequant_q4k_to_bf16_torch(raw, rows, cols)
            elif ttype == 14:  # Q6_K
                rows, cols = int(dims[1]), int(dims[0])
                raw = np.frombuffer(f.read((elems // 256) * 210), dtype=np.uint8)
                weights[name] = dequant_q6k_to_bf16_torch(raw, rows, cols)
            else:
                raise ValueError(f"Unsupported type {ttype} for {name}")

    tok = GGUFBPE(meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.merges"])
    return meta, weights, tok


# ---------------------------------------------------------------------------
# 2. Qwen2.5-1.5B Transformer (Supports BF16 & Hybrid Compressed Linears)
# ---------------------------------------------------------------------------
def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w).to(x.dtype)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    # q: (B, H, S, D), cos/sin: (1, 1, S, D)
    def rot_half(t):
        d2 = t.shape[-1] // 2
        return torch.cat([-t[..., d2:], t[..., :d2]], dim=-1)
    return (q * cos + rot_half(q) * sin), (k * cos + rot_half(k) * sin)


@torch.no_grad()
def compress_linear_hybrid(w_bf16: torch.Tensor, is_attn: bool, h128: torch.Tensor, mode: str):
    """
    mode:
      'compact': Attn=TinySoA-BF16 (lossless), MLP=FWHT128+sk+Local128 [L1+L2]
      'highfid': Attn=TinySoA-BF16 (lossless), MLP=FWHT128+sk [L1+L2+L3]
    Returns (compressed_obj, reconstructed_bf16_for_ppl, vram_bytes)
    """
    rows, cols = w_bf16.shape
    if is_attn:
        ts = compress_tiny_soa_bf16_gpu(w_bf16)
        vram = ts["lut"].numel() + ts["nibbles"].numel() + ts["escapes"].numel() + ts["lows"].numel() + ts["esc_offsets"].numel() * 4
        return {"kind": "tiny_soa", "ts": ts, "rows": rows, "cols": cols}, w_bf16, vram

    w_f32 = w_bf16.float()
    w_rot = apply_fwht_blocks(w_f32, h128)
    s_k = torch.sqrt((w_rot * w_rot).mean(dim=0)) + 1e-6
    w_col = w_rot / s_k.unsqueeze(0)

    if mode == "compact":
        b_row, stages = 128, 2
        w_blks = w_col.view(rows, cols // b_row, b_row)
        r_blk = torch.sqrt((w_blks * w_blks).mean(dim=2, keepdim=True)) + 1e-6
        w_in = (w_blks / r_blk).view(-1, 4)
    else:
        b_row, stages = 0, 3
        r_blk = None
        w_in = w_col.view(-1, 4)

    residual = w_in.clone()
    recon = torch.zeros_like(w_in)
    t_u64s, idxs = [], []
    vram = cols * 2
    for _ in range(stages):
        c = gpu_kmeans(residual, k=256, iters=10)
        idx = encode_vq_chunked(residual, c, chunk=32768)
        stage = c[idx]
        residual -= stage
        recon += stage
        cb = c.to(torch.bfloat16).contiguous()
        t_u64s.append(pack_table_u64(cb))
        idxs.append(idx.to(torch.uint8).contiguous())
        vram += 256 * 4 * 2 + w_in.shape[0]

    s_k_bf16 = s_k.to(torch.bfloat16).contiguous()
    if r_blk is not None:
        r_blk_bf16 = r_blk.squeeze(-1).to(torch.bfloat16).contiguous()
        vram += r_blk_bf16.numel() * 2
        recon_col = (recon.view(rows, cols // b_row, b_row) * r_blk).view(rows, cols)
    else:
        r_blk_bf16 = None
        recon_col = recon.view(rows, cols)

    recon_rot = recon_col * s_k.unsqueeze(0)
    # Inverse FWHT (H128 is symmetric orthogonal: H^T = H)
    recon_orig = apply_fwht_blocks(recon_rot, h128).to(torch.bfloat16)

    obj = {
        "kind": "rvq_local128" if mode == "compact" else "rvq_l3",
        "rows": rows,
        "cols": cols,
        "stages": stages,
        "sk_u64": s_k_bf16.view(torch.int64),
        "r_blk": r_blk_bf16.view(-1) if r_blk_bf16 is not None else None,
        "t_u64s": t_u64s,
        "idxs": idxs,
    }
    return obj, recon_orig, vram


class Qwen25Runner:
    def __init__(self, meta, weights, mode: str = "bf16", max_seq: int = 512):
        self.n_layers = int(meta["qwen2.5.block_count"] if "qwen2.5.block_count" in meta else meta["qwen2.block_count"])
        self.dim = int(meta["qwen2.embedding_length"])
        self.ffn_dim = int(meta["qwen2.feed_forward_length"])
        self.n_heads = int(meta["qwen2.attention.head_count"])
        self.n_kv = int(meta["qwen2.attention.head_count_kv"])
        self.head_dim = self.dim // self.n_heads
        self.eps = float(meta["qwen2.attention.layer_norm_rms_epsilon"])
        self.rope_base = float(meta["qwen2.rope.freq_base"])
        self.mode = mode

        self.embd = weights["token_embd.weight"]  # (151936, 1536)
        self.lm_head = weights.get("output.weight", self.embd)
        self.out_norm = weights["output_norm.weight"]

        # Precompute RoPE table for max_seq
        inv_freq = 1.0 / (self.rope_base ** (torch.arange(0, self.head_dim, 2, device="cuda", dtype=torch.float32) / self.head_dim))
        pos = torch.arange(max_seq, device="cuda", dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.cos_tab = emb.cos().to(torch.bfloat16)  # (max_seq, head_dim)
        self.sin_tab = emb.sin().to(torch.bfloat16)

        self.h128 = make_hadamard_matrix(128, device="cuda")
        self.layers = []
        self.comp_layers = []
        self.linear_vram_bytes = 0
        self.orig_linear_bytes = 0

        for i in range(self.n_layers):
            p = f"blk.{i}"
            w_dict = {
                "attn_norm": weights[f"{p}.attn_norm.weight"],
                "ffn_norm": weights[f"{p}.ffn_norm.weight"],
                "q_bias": weights[f"{p}.attn_q.bias"].to(torch.bfloat16),
                "k_bias": weights[f"{p}.attn_k.bias"].to(torch.bfloat16),
                "v_bias": weights[f"{p}.attn_v.bias"].to(torch.bfloat16),
            }
            comp_dict = {}
            for key, is_attn in [
                ("attn_q", True), ("attn_k", True), ("attn_v", True), ("attn_output", True),
                ("ffn_gate", False), ("ffn_up", False), ("ffn_down", False),
            ]:
                w = weights[f"{p}.{key}.weight"]
                self.orig_linear_bytes += w.numel() * 2
                if mode == "bf16":
                    w_dict[key] = w
                    self.linear_vram_bytes += w.numel() * 2
                else:
                    cobj, recon_w, vb = compress_linear_hybrid(w, is_attn, self.h128, mode)
                    w_dict[key] = recon_w  # used for batched PPL prefill
                    comp_dict[key] = cobj
                    self.linear_vram_bytes += vb
            self.layers.append(w_dict)
            self.comp_layers.append(comp_dict)

        # Decode buffers for CUDAGraph (batch=1)
        self.max_seq = max_seq
        self.k_cache = torch.zeros((self.n_layers, self.n_kv, max_seq, self.head_dim), device="cuda", dtype=torch.bfloat16)
        self.v_cache = torch.zeros((self.n_layers, self.n_kv, max_seq, self.head_dim), device="cuda", dtype=torch.bfloat16)
        self.x_rot_dim = torch.empty(self.dim, device="cuda", dtype=torch.bfloat16)
        self.x_rot_ffn = torch.empty(self.ffn_dim, device="cuda", dtype=torch.bfloat16)
        self.q_buf = torch.empty(self.dim, device="cuda", dtype=torch.float32)
        self.k_buf = torch.empty(self.n_kv * self.head_dim, device="cuda", dtype=torch.float32)
        self.v_buf = torch.empty(self.n_kv * self.head_dim, device="cuda", dtype=torch.float32)
        self.o_buf = torch.empty(self.dim, device="cuda", dtype=torch.float32)
        self.g_buf = torch.empty(self.ffn_dim, device="cuda", dtype=torch.float32)
        self.u_buf = torch.empty(self.ffn_dim, device="cuda", dtype=torch.float32)
        self.d_buf = torch.empty(self.dim, device="cuda", dtype=torch.float32)

    @torch.no_grad()
    def forward_prefill_ppl(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Batched forward pass (1, S) using exact reconstructed weights for WikiText-2 PPL."""
        B, S = input_ids.shape
        x = self.embd[input_ids]  # (1, S, 1536)
        cos = self.cos_tab[:S].unsqueeze(0).unsqueeze(0)
        sin = self.sin_tab[:S].unsqueeze(0).unsqueeze(0)

        for i in range(self.n_layers):
            lw = self.layers[i]
            h = rms_norm(x, lw["attn_norm"], self.eps)
            q = (F.linear(h, lw["attn_q"], lw["q_bias"])).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
            k = (F.linear(h, lw["attn_k"], lw["k_bias"])).view(B, S, self.n_kv, self.head_dim).transpose(1, 2)
            v = (F.linear(h, lw["attn_v"], lw["v_bias"])).view(B, S, self.n_kv, self.head_dim).transpose(1, 2)

            q, k = apply_rope(q, k, cos, sin)
            k_rep = k.repeat_interleave(self.n_heads // self.n_kv, dim=1)
            v_rep = v.repeat_interleave(self.n_heads // self.n_kv, dim=1)
            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)
            attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, self.dim)
            x = x + F.linear(attn_out, lw["attn_output"])

            h2 = rms_norm(x, lw["ffn_norm"], self.eps)
            gate = F.silu(F.linear(h2, lw["ffn_gate"]).float())
            up = F.linear(h2, lw["ffn_up"]).float()
            x = x + F.linear((gate * up).to(torch.bfloat16), lw["ffn_down"])

        x = rms_norm(x, self.out_norm, self.eps)
        return F.linear(x, self.lm_head)

    def _run_linear_1d(self, comp_obj, x_1d: torch.Tensor, x_rot_1d: torch.Tensor, out_f32: torch.Tensor):
        r, c = comp_obj["rows"], comp_obj["cols"]
        if comp_obj["kind"] == "tiny_soa":
            ts = comp_obj["ts"]
            matvec_tiny_soa_fused_kernel[(r,)](
                ts["nibbles"], ts["escapes"], ts["lows"], ts["esc_offsets"], ts["lut"],
                x_1d, out_f32, r, c, BLOCK_K=256
            )
        elif comp_obj["kind"] == "rvq_local128":
            rvq_u64_sk_local128_bv64_kernel[(r,)](
                comp_obj["idxs"][0], comp_obj["t_u64s"][0],
                comp_obj["idxs"][1], comp_obj["t_u64s"][1],
                comp_obj["idxs"][0], comp_obj["t_u64s"][0],
                comp_obj["r_blk"], x_rot_1d.view(torch.int64), comp_obj["sk_u64"], out_f32,
                r, c, STAGES=2, BLOCK_V=64
            )
        else:
            rvq_u64_soa_sk_g4_kernel[(r,)](
                comp_obj["idxs"][0], comp_obj["t_u64s"][0],
                comp_obj["idxs"][1], comp_obj["t_u64s"][1],
                comp_obj["idxs"][2], comp_obj["t_u64s"][2],
                x_rot_1d.view(torch.int64), comp_obj["sk_u64"], out_f32,
                r, c, STAGES=3, BLOCK_V=64
            )

    @torch.no_grad()
    def decode_step(self, tok_id_t: torch.Tensor, pos_t: torch.Tensor, attn_mask: torch.Tensor):
        """Single-token autoregressive decode step (100% CUDAGraph-safe)."""
        x = self.embd.index_select(0, tok_id_t).squeeze(0)  # (1536,) bf16
        cos = self.cos_tab.index_select(0, pos_t).view(1, 1, 1, self.head_dim)
        sin = self.sin_tab.index_select(0, pos_t).view(1, 1, 1, self.head_dim)

        for i in range(self.n_layers):
            lw = self.layers[i]
            h = rms_norm(x, lw["attn_norm"], self.eps)
            if self.mode == "bf16":
                q = (torch.mv(lw["attn_q"], h) + lw["q_bias"]).view(1, self.n_heads, 1, self.head_dim)
                k = (torch.mv(lw["attn_k"], h) + lw["k_bias"]).view(1, self.n_kv, 1, self.head_dim)
                v = (torch.mv(lw["attn_v"], h) + lw["v_bias"]).view(1, self.n_kv, 1, self.head_dim)
            else:
                cl = self.comp_layers[i]
                self._run_linear_1d(cl["attn_q"], h, h, self.q_buf)
                self._run_linear_1d(cl["attn_k"], h, h, self.k_buf)
                self._run_linear_1d(cl["attn_v"], h, h, self.v_buf)
                q = (self.q_buf.to(torch.bfloat16) + lw["q_bias"]).view(1, self.n_heads, 1, self.head_dim)
                k = (self.k_buf.to(torch.bfloat16) + lw["k_bias"]).view(1, self.n_kv, 1, self.head_dim)
                v = (self.v_buf.to(torch.bfloat16) + lw["v_bias"]).view(1, self.n_kv, 1, self.head_dim)

            q, k = apply_rope(q, k, cos, sin)
            self.k_cache[i].index_copy_(1, pos_t, k.view(self.n_kv, 1, self.head_dim))
            self.v_cache[i].index_copy_(1, pos_t, v.view(self.n_kv, 1, self.head_dim))

            k_rep = self.k_cache[i].repeat_interleave(self.n_heads // self.n_kv, dim=0).unsqueeze(0)
            v_rep = self.v_cache[i].repeat_interleave(self.n_heads // self.n_kv, dim=0).unsqueeze(0)
            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=attn_mask)
            attn_vec = attn_out.view(self.dim)

            if self.mode == "bf16":
                x = x + torch.mv(lw["attn_output"], attn_vec)
            else:
                self._run_linear_1d(cl["attn_output"], attn_vec, attn_vec, self.o_buf)
                x = x + self.o_buf.to(torch.bfloat16)

            h2 = rms_norm(x, lw["ffn_norm"], self.eps)
            if self.mode == "bf16":
                gate = F.silu(torch.mv(lw["ffn_gate"], h2).float())
                up = torch.mv(lw["ffn_up"], h2).float()
                x = x + torch.mv(lw["ffn_down"], (gate * up).to(torch.bfloat16))
            else:
                fwht128_bf16_kernel[(self.dim // 128,)](h2, self.x_rot_dim)
                self._run_linear_1d(cl["ffn_gate"], h2, self.x_rot_dim, self.g_buf)
                self._run_linear_1d(cl["ffn_up"], h2, self.x_rot_dim, self.u_buf)
                ffn_in = (F.silu(self.g_buf) * self.u_buf).to(torch.bfloat16)
                fwht128_bf16_kernel[(self.ffn_dim // 128,)](ffn_in, self.x_rot_ffn)
                self._run_linear_1d(cl["ffn_down"], ffn_in, self.x_rot_ffn, self.d_buf)
                x = x + self.d_buf.to(torch.bfloat16)

        x = rms_norm(x, self.out_norm, self.eps)
        logits = torch.mv(self.lm_head, x)
        return torch.argmax(logits)


@torch.no_grad()
def eval_wikitext2_ppl(runner: Qwen25Runner, wt_ids: torch.Tensor, seq_len: int = 512, max_chunks: int = 20):
    nlls = []
    n_chunks = min(max_chunks, (wt_ids.numel() - 1) // seq_len)
    for c in range(n_chunks):
        chunk = wt_ids[c * seq_len:(c + 1) * seq_len + 1]
        inp = chunk[:-1].unsqueeze(0)
        tgt = chunk[1:]
        logits = runner.forward_prefill_ppl(inp).squeeze(0).float()
        loss = F.cross_entropy(logits, tgt, reduction="mean")
        nlls.append(loss.item())
    return math.exp(sum(nlls) / len(nlls))


@torch.no_grad()
def bench_generate_cudagraph(runner: Qwen25Runner, prompt_ids, gen_tokens: int = 96):
    runner.k_cache.zero_()
    runner.v_cache.zero_()
    tok_t = torch.tensor([0], device="cuda", dtype=torch.long)
    pos_t = torch.tensor([0], device="cuda", dtype=torch.long)
    mask = torch.full((1, 1, 1, runner.max_seq), float("-inf"), device="cuda", dtype=torch.bfloat16)

    # Warmup / prefill prompt
    next_tok = None
    for p, tid in enumerate(prompt_ids):
        tok_t.fill_(tid)
        pos_t.fill_(p)
        mask[0, 0, 0, p] = 0.0
        next_tok = runner.decode_step(tok_t, pos_t, mask)
    torch.cuda.synchronize()

    # Capture decode step in CUDAGraph
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            runner.decode_step(tok_t, pos_t, mask)
    torch.cuda.current_stream().wait_stream(s)

    out_tok_ref = None
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_tok_ref = runner.decode_step(tok_t, pos_t, mask)

    # Reset and run real autoregressive generation with CUDAGraph
    runner.k_cache.zero_()
    runner.v_cache.zero_()
    mask.fill_(float("-inf"))
    for p, tid in enumerate(prompt_ids):
        tok_t.fill_(tid)
        pos_t.fill_(p)
        mask[0, 0, 0, p] = 0.0
        g.replay()
    torch.cuda.synchronize()

    generated = [int(out_tok_ref.item())]
    cur_pos = len(prompt_ids)
    t0 = time.perf_counter()
    for _ in range(gen_tokens - 1):
        tok_t[0].copy_(out_tok_ref)
        pos_t.fill_(cur_pos)
        mask[0, 0, 0, cur_pos] = 0.0
        g.replay()
        generated.append(int(out_tok_ref.item()))
        cur_pos += 1
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return generated, gen_tokens / dt


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)} | Loading Qwen2.5-1.5B from GGUF...")
    meta, weights, tok = load_qwen25_from_gguf(MODEL_PATH)
    print(f"Loaded {len(weights)} tensors. Downloading/loading WikiText-2 test split...")

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_text = "\n\n".join(ds["text"])
    wt_ids = torch.tensor(tok.encode(wt_text)[:20000], device="cuda", dtype=torch.long)
    print(f"WikiText-2 tokens ready: {wt_ids.numel()} tokens\n")

    prompt = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWrite a short Python function to compute the nth Fibonacci number iteratively, and explain its time complexity in one sentence.<|im_end|>\n<|im_start|>assistant\n"
    prompt_ids = tok.encode(prompt)

    for mode, label in [
        ("bf16",    "0. BF16 Original (cuBLAS)"),
        ("compact", "1. Compacto: Hibrido + Local128 [L1+L2]"),
        ("highfid", "2. Alta Fidelidade: Hibrido [L1+L2+L3]"),
    ]:
        runner = Qwen25Runner(meta, weights, mode=mode, max_seq=512)
        ppl = eval_wikitext2_ppl(runner, wt_ids, seq_len=512, max_chunks=20)
        gen_ids, tps = bench_generate_cudagraph(runner, prompt_ids, gen_tokens=80)
        sample = tok.decode(gen_ids).replace("\n", " ")[:180]
        vram_mb = runner.linear_vram_bytes / (1024 ** 2)
        orig_mb = runner.orig_linear_bytes / (1024 ** 2)
        print(f"=== {label} ===")
        print(f"  VRAM (28 camadas Linears): {vram_mb:7.2f} MB / {orig_mb:7.2f} MB ({100*vram_mb/orig_mb:.2f}%)")
        print(f"  WikiText-2 PPL (10.240 toks): {ppl:.3f} | Speed (CUDAGraph): {tps:.1f} tok/s")
        print(f"  Amostra gerada: {sample!r}\n")
        del runner
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
