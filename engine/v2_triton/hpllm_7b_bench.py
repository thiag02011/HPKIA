import argparse
import json
import math
import os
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
    dequant_q4k_to_bf16_torch,
    compress_tiny_soa_bf16_gpu,
    matvec_tiny_soa_fused_kernel,
)
from gpu_rvq_bench import gpu_kmeans, encode_vq_chunked
from gpu_rvq_fwht_bench import make_hadamard_matrix, apply_fwht_blocks
from gpu_cudagraph_fwht_bench import fwht128_bf16_kernel
from gpu_highfid_opt_bench import rvq_u64_evict_l3_kernel
from qwen25_e2e_bench import GGUFBPE, dequant_q6k_to_bf16_torch, rms_norm, apply_rope

QWEN7B_BLOB = r"K:\Programas\Modelos\blobs\sha256-2bada8a7450677000f678be90653b85d364de7db25eb5ea54136ada5f3933730"
HPLLM_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen25_7b_variante_b.hpllm")


def parse_gguf_header_only(path: str):
    """Reads GGUF metadata & tensor index without loading tensor data into RAM."""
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
        t_infos = {}
        for _ in range(tensor_count):
            name = rs()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            t_infos[name] = (dims, ttype, offset)

        pos = f.tell()
        data_off = ((pos + alignment - 1) // alignment) * alignment
    return meta, t_infos, data_off


def load_one_tensor_bf16(f, data_off: int, info, to_cuda: bool = True) -> torch.Tensor:
    dims, ttype, offset = info
    elems = 1
    for d in dims:
        elems *= int(d)
    f.seek(data_off + offset)
    if ttype == 0:
        arr = np.frombuffer(f.read(elems * 4), dtype=np.float32)
        t = torch.from_numpy(arr.copy())
        return t.cuda() if to_cuda else t
    elif ttype == 12:
        rows, cols = int(dims[1]), int(dims[0])
        raw = np.frombuffer(f.read((elems // 256) * 144), dtype=np.uint8)
        t = dequant_q4k_to_bf16_torch(raw, rows, cols)
        return t if to_cuda else t.cpu()
    elif ttype == 14:
        rows, cols = int(dims[1]), int(dims[0])
        raw = np.frombuffer(f.read((elems // 256) * 210), dtype=np.uint8)
        t = dequant_q6k_to_bf16_torch(raw, rows, cols)
        return t if to_cuda else t.cpu()
    raise ValueError(f"Unsupported ttype {ttype}")


@torch.no_grad()
def compress_tensor_for_hpllm(name: str, w_bf16: torch.Tensor, h128: torch.Tensor):
    """Compresses one tensor on GPU into CPU byte chunks and frees GPU memory immediately."""
    rows, cols = w_bf16.shape
    if "attn_" in name:
        ts = compress_tiny_soa_bf16_gpu(w_bf16)
        blobs = {
            "lut": ts["lut"].cpu().numpy().tobytes(),
            "nibbles": ts["nibbles"].cpu().numpy().tobytes(),
            "escapes": ts["escapes"].cpu().numpy().tobytes(),
            "lows": ts["lows"].cpu().numpy().tobytes(),
            "esc_offsets": ts["esc_offsets"].cpu().numpy().tobytes(),
        }
        return {"kind": "tiny_soa", "rows": rows, "cols": cols}, blobs

    # MLP or output.weight -> FWHT128 + s_k + RVQ [L1+L2+L3]
    w_f32 = w_bf16.float()
    w_rot = apply_fwht_blocks(w_f32, h128)
    s_k = torch.sqrt((w_rot * w_rot).mean(dim=0)) + 1e-6
    residual = (w_rot / s_k.unsqueeze(0)).view(-1, 4)

    t_blobs = []
    i_blobs = []
    for _ in range(3):
        c = gpu_kmeans(residual, k=256, iters=10)
        idx = encode_vq_chunked(residual, c, chunk=32768)
        residual -= c[idx]
        t_u64 = c.to(torch.bfloat16).contiguous().view(torch.int64).squeeze(-1).cpu().numpy().tobytes()
        i_u8 = idx.to(torch.uint8).contiguous().cpu().numpy().tobytes()
        t_blobs.append(t_u64)
        i_blobs.append(i_u8)

    sk_bytes = s_k.to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy().tobytes()
    blobs = {
        "sk": sk_bytes,
        "t0": t_blobs[0], "t1": t_blobs[1], "t2": t_blobs[2],
        "i0": i_blobs[0], "i1": i_blobs[1], "i2": i_blobs[2],
    }
    return {"kind": "rvq_l3", "rows": rows, "cols": cols}, blobs


def step_convert():
    print(f"Streaming GGUF -> .hpllm: {HPLLM_PATH}")
    t0 = time.time()
    meta, t_infos, data_off = parse_gguf_header_only(QWEN7B_BLOB)
    h128 = make_hadamard_matrix(128, device="cuda")

    # Save minimal metadata + tokenizer + contiguous tensor payloads
    keep_meta = {
        "block_count": int(meta["qwen2.block_count"]),
        "dim": int(meta["qwen2.embedding_length"]),
        "ffn_dim": int(meta["qwen2.feed_forward_length"]),
        "n_heads": int(meta["qwen2.attention.head_count"]),
        "n_kv": int(meta["qwen2.attention.head_count_kv"]),
        "eps": float(meta["qwen2.attention.layer_norm_rms_epsilon"]),
        "rope_base": float(meta["qwen2.rope.freq_base"]),
        "tokens": meta["tokenizer.ggml.tokens"],
        "merges": meta["tokenizer.ggml.merges"],
    }

    index = []
    data_chunks = bytearray()

    def add_blob(name: str, kind: str, rows: int, cols: int, raw_bytes: bytes):
        off = len(data_chunks)
        data_chunks.extend(raw_bytes)
        index.append({"name": name, "kind": kind, "rows": rows, "cols": cols, "off": off, "len": len(raw_bytes)})

    with open(QWEN7B_BLOB, "rb") as gf:
        # 1. Store token_embd.weight in raw Q6_K bytes (~130-450 MB) or BF16?
        # Keep token_embd in Q6_K raw bytes? Even simpler: store BF16 on CPU/pinned or RVQ!
        # Wait: token_embd is 152064 x 3584 = 1.09 GB BF16; we keep it in Q6_K/BF16 CPU or VRAM.
        # Let's store token_embd in raw GGUF Q6_K/Q4_K? Let's check its type:
        emb_dims, emb_tt, emb_off = t_infos["token_embd.weight"]
        emb_elems = int(emb_dims[0]) * int(emb_dims[1])
        emb_bytes_len = (emb_elems // 256) * (210 if emb_tt == 14 else 144)
        gf.seek(data_off + emb_off)
        add_blob("token_embd.weight", f"gguf_{emb_tt}", int(emb_dims[1]), int(emb_dims[0]), gf.read(emb_bytes_len))

        # 2. output_norm.weight (F32)
        out_n = load_one_tensor_bf16(gf, data_off, t_infos["output_norm.weight"], to_cuda=False)
        add_blob("output_norm.weight", "f32", out_n.numel(), 1, out_n.numpy().tobytes())

        # 3. output.weight -> compress with RVQ [L1+L2+L3] so it fits easily in VRAM (~410 MB)!
        if "output.weight" in t_infos:
            w_out = load_one_tensor_bf16(gf, data_off, t_infos["output.weight"], to_cuda=True)
            tmeta, blobs = compress_tensor_for_hpllm("output.weight", w_out, h128)
            del w_out
            torch.cuda.empty_cache()
            for bk, bv in blobs.items():
                add_blob(f"output.weight.{bk}", tmeta["kind"], tmeta["rows"], tmeta["cols"], bv)

        # 4. Stream all 28 layers one tensor at a time
        n_layers = keep_meta["block_count"]
        for i in range(n_layers):
            p = f"blk.{i}"
            for norm_k in ["attn_norm.weight", "ffn_norm.weight", "attn_q.bias", "attn_k.bias", "attn_v.bias"]:
                t = load_one_tensor_bf16(gf, data_off, t_infos[f"{p}.{norm_k}"], to_cuda=False)
                add_blob(f"{p}.{norm_k}", "f32", t.numel(), 1, t.numpy().tobytes())

            for w_k in ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"]:
                w = load_one_tensor_bf16(gf, data_off, t_infos[f"{p}.{w_k}"], to_cuda=True)
                tmeta, blobs = compress_tensor_for_hpllm(f"{p}.{w_k}", w, h128)
                del w
                torch.cuda.empty_cache()
                for bk, bv in blobs.items():
                    add_blob(f"{p}.{w_k}.{bk}", tmeta["kind"], tmeta["rows"], tmeta["cols"], bv)
            if (i + 1) % 7 == 0 or i == n_layers - 1:
                print(f"  Converted layer {i+1}/{n_layers} | RAM/VRAM safe | elapsed {time.time()-t0:.1f}s")

    header_bytes = json.dumps({"meta": keep_meta, "index": index}).encode("utf-8")
    with open(HPLLM_PATH, "wb") as out_f:
        out_f.write(b"HPLM")
        out_f.write(struct.pack("<Q", len(header_bytes)))
        out_f.write(header_bytes)
        out_f.write(data_chunks)

    total_mb = os.path.getsize(HPLLM_PATH) / (1024 ** 2)
    print(f"Saved .hpllm cartridge: {HPLLM_PATH} ({total_mb:.2f} MB) in {time.time()-t0:.1f}s")


def reconstruct_rvq_bf16(t0_u64, t1_u64, t2_u64, i0, i1, i2, sk_bf16, rows, cols, h128):
    t0 = t0_u64.view(torch.bfloat16).view(256, 4)
    t1 = t1_u64.view(torch.bfloat16).view(256, 4)
    t2 = t2_u64.view(torch.bfloat16).view(256, 4)
    out = torch.empty((rows, cols), device=t0.device, dtype=torch.bfloat16)
    vecs_per_row = cols // 4
    chunk_rows = 8192
    for r0 in range(0, rows, chunk_rows):
        r1 = min(r0 + chunk_rows, rows)
        s0, s1 = r0 * vecs_per_row, r1 * vecs_per_row
        acc = t0[i0[s0:s1].long()].float()
        acc.add_(t1[i1[s0:s1].long()].float())
        acc.add_(t2[i2[s0:s1].long()].float())
        acc = acc.view(r1 - r0, cols) * sk_bf16.float().unsqueeze(0)
        out[r0:r1] = apply_fwht_blocks(acc, h128).to(torch.bfloat16)
    return out


def reconstruct_tiny_soa_bf16(lut, nib, esc, lows, esc_off, rows, cols):
    n = rows * cols
    nib_np = nib.cpu().numpy()
    c0 = nib_np & 0x0F
    c1 = nib_np >> 4
    codes = np.empty(n, dtype=np.uint8)
    codes[0::2] = c0
    codes[1::2] = c1
    lut_np = lut.cpu().numpy()
    esc_np = esc.cpu().numpy()
    hi = np.empty(n, dtype=np.uint8)
    is_esc = (codes == 15)
    hi[~is_esc] = lut_np[codes[~is_esc]]
    hi[is_esc] = esc_np
    lo = lows.cpu().numpy()
    u16 = lo.astype(np.uint16) | (hi.astype(np.uint16) << 8)
    return torch.from_numpy(u16.copy()).cuda().view(torch.bfloat16).view(rows, cols)


def get_wikitext2_ids(tok: GGUFBPE, max_tokens: int = 8192):
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_text = "\n\n".join(ds["text"])
    return torch.tensor(tok.encode(wt_text)[:max_tokens], device="cuda", dtype=torch.long)


@torch.no_grad()
def eval_ppl_streaming(meta, get_layer_weights_fn, embd_gpu, out_norm, lm_head_fn, wt_ids: torch.Tensor, seq_len: int = 512, max_chunks: int = 12):
    """Computes exact WikiText-2 PPL by running layer-by-layer across all chunks (fits easily in 8GB VRAM)."""
    n_layers = meta["block_count"]
    dim = meta["dim"]
    n_heads = meta["n_heads"]
    n_kv = meta["n_kv"]
    head_dim = dim // n_heads
    eps = meta["eps"]
    rope_base = meta["rope_base"]

    inv_freq = 1.0 / (rope_base ** (torch.arange(0, head_dim, 2, device="cuda", dtype=torch.float32) / head_dim))
    pos = torch.arange(seq_len, device="cuda", dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = emb.cos().to(torch.bfloat16).unsqueeze(0).unsqueeze(0)
    sin = emb.sin().to(torch.bfloat16).unsqueeze(0).unsqueeze(0)

    n_chunks = min(max_chunks, (wt_ids.numel() - 1) // seq_len)
    # Build hidden states batch (n_chunks, seq_len, dim)
    inps = torch.stack([wt_ids[c * seq_len:(c + 1) * seq_len] for c in range(n_chunks)], dim=0)
    tgts = torch.stack([wt_ids[c * seq_len + 1:(c + 1) * seq_len + 1] for c in range(n_chunks)], dim=0)
    x = embd_gpu[inps]  # (C, S, D)

    for i in range(n_layers):
        lw = get_layer_weights_fn(i)
        h = rms_norm(x, lw["attn_norm"], eps)
        q = F.linear(h, lw["attn_q"], lw["q_bias"]).view(n_chunks, seq_len, n_heads, head_dim).transpose(1, 2)
        k = F.linear(h, lw["attn_k"], lw["k_bias"]).view(n_chunks, seq_len, n_kv, head_dim).transpose(1, 2)
        v = F.linear(h, lw["attn_v"], lw["v_bias"]).view(n_chunks, seq_len, n_kv, head_dim).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)
        k_rep = k.repeat_interleave(n_heads // n_kv, dim=1)
        v_rep = v.repeat_interleave(n_heads // n_kv, dim=1)
        attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)
        x = x + F.linear(attn_out.transpose(1, 2).contiguous().view(n_chunks, seq_len, dim), lw["attn_output"])

        h2 = rms_norm(x, lw["ffn_norm"], eps)
        gate = F.silu(F.linear(h2, lw["ffn_gate"]).float())
        up = F.linear(h2, lw["ffn_up"]).float()
        x = x + F.linear((gate * up).to(torch.bfloat16), lw["ffn_down"])
        del lw

    x = rms_norm(x, out_norm, eps)
    nlls = []
    for c in range(n_chunks):
        logits = lm_head_fn(x[c]).float()
        nlls.append(F.cross_entropy(logits, tgts[c], reduction="mean").item())
    return math.exp(sum(nlls) / len(nlls))


@torch.no_grad()
def step_hpllm():
    t_load0 = time.time()
    with open(HPLLM_PATH, "rb") as f:
        assert f.read(4) == b"HPLM"
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        data_start = f.tell()
        meta = hdr["meta"]
        idx_map = {e["name"]: e for e in hdr["index"]}

        def read_gpu_u8(name):
            e = idx_map[name]
            f.seek(data_start + e["off"])
            return torch.from_numpy(np.frombuffer(f.read(e["len"]), dtype=np.uint8).copy()).cuda()

        def read_gpu_u64(name):
            e = idx_map[name]
            f.seek(data_start + e["off"])
            return torch.from_numpy(np.frombuffer(f.read(e["len"]), dtype=np.int64).copy()).cuda()

        def read_gpu_i32(name):
            e = idx_map[name]
            f.seek(data_start + e["off"])
            return torch.from_numpy(np.frombuffer(f.read(e["len"]), dtype=np.int32).copy()).cuda()

        def read_gpu_bf16(name):
            e = idx_map[name]
            f.seek(data_start + e["off"])
            return torch.from_numpy(np.frombuffer(f.read(e["len"]), dtype=np.uint16).copy()).cuda().view(torch.bfloat16)

        def read_gpu_f32(name):
            e = idx_map[name]
            f.seek(data_start + e["off"])
            return torch.from_numpy(np.frombuffer(f.read(e["len"]), dtype=np.float32).copy()).cuda()

        # Load token_embd (dequantize Q6_K/Q4_K into VRAM? Or keep Q6_K on CPU and dequant 1-time? Let's put embd in VRAM if fits!)
        emb_e = idx_map["token_embd.weight"]
        f.seek(data_start + emb_e["off"])
        emb_raw = np.frombuffer(f.read(emb_e["len"]), dtype=np.uint8)
        embd_gpu = dequant_q6k_to_bf16_torch(emb_raw, emb_e["rows"], emb_e["cols"]) if emb_e["kind"] == "gguf_14" else dequant_q4k_to_bf16_torch(emb_raw, emb_e["rows"], emb_e["cols"])

        out_norm = read_gpu_f32("output_norm.weight")
        # output.weight RVQ
        out_rvq = {
            "rows": idx_map["output.weight.sk"]["rows"],
            "cols": idx_map["output.weight.sk"]["cols"],
            "sk": read_gpu_bf16("output.weight.sk").view(torch.int64),
            "t0": read_gpu_u64("output.weight.t0"), "t1": read_gpu_u64("output.weight.t1"), "t2": read_gpu_u64("output.weight.t2"),
            "i0": read_gpu_u8("output.weight.i0"), "i1": read_gpu_u8("output.weight.i1"), "i2": read_gpu_u8("output.weight.i2"),
        }

        n_layers = meta["block_count"]
        layers = []
        for i in range(n_layers):
            p = f"blk.{i}"
            ld = {
                "attn_norm": read_gpu_f32(f"{p}.attn_norm.weight"),
                "ffn_norm": read_gpu_f32(f"{p}.ffn_norm.weight"),
                "q_bias": read_gpu_f32(f"{p}.attn_q.bias").to(torch.bfloat16),
                "k_bias": read_gpu_f32(f"{p}.attn_k.bias").to(torch.bfloat16),
                "v_bias": read_gpu_f32(f"{p}.attn_v.bias").to(torch.bfloat16),
            }
            for ak in ["attn_q", "attn_k", "attn_v", "attn_output"]:
                ld[ak] = {
                    "rows": idx_map[f"{p}.{ak}.weight.lut"]["rows"],
                    "cols": idx_map[f"{p}.{ak}.weight.lut"]["cols"],
                    "lut": read_gpu_u8(f"{p}.{ak}.weight.lut"),
                    "nibbles": read_gpu_u8(f"{p}.{ak}.weight.nibbles"),
                    "escapes": read_gpu_u8(f"{p}.{ak}.weight.escapes"),
                    "lows": read_gpu_u8(f"{p}.{ak}.weight.lows"),
                    "esc_offsets": read_gpu_i32(f"{p}.{ak}.weight.esc_offsets"),
                }
            for mk in ["ffn_gate", "ffn_up", "ffn_down"]:
                ld[mk] = {
                    "rows": idx_map[f"{p}.{mk}.weight.sk"]["rows"],
                    "cols": idx_map[f"{p}.{mk}.weight.sk"]["cols"],
                    "sk": read_gpu_bf16(f"{p}.{mk}.weight.sk").view(torch.int64),
                    "t0": read_gpu_u64(f"{p}.{mk}.weight.t0"), "t1": read_gpu_u64(f"{p}.{mk}.weight.t1"), "t2": read_gpu_u64(f"{p}.{mk}.weight.t2"),
                    "i0": read_gpu_u8(f"{p}.{mk}.weight.i0"), "i1": read_gpu_u8(f"{p}.{mk}.weight.i1"), "i2": read_gpu_u8(f"{p}.{mk}.weight.i2"),
                }
            layers.append(ld)

    torch.cuda.synchronize()
    load_sec = time.time() - t_load0
    vram_alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3)
    print(f"[.hpllm Variante B] Loaded 100% resident in VRAM in {load_sec:.2f}s | VRAM allocated: {vram_alloc_gb:.2f} GB")

    dim, ffn_dim = meta["dim"], meta["ffn_dim"]
    n_heads, n_kv = meta["n_heads"], meta["n_kv"]
    head_dim = dim // n_heads
    eps, rope_base = meta["eps"], meta["rope_base"]
    h128 = make_hadamard_matrix(128, device="cuda")

    # 1. Measure Autoregressive tok/s with CUDAGraph
    tok = GGUFBPE(meta["tokens"], meta["merges"])
    prompt = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWrite a short Python function to compute the nth Fibonacci number iteratively, and explain its time complexity in one sentence.<|im_end|>\n<|im_start|>assistant\n"
    prompt_ids = tok.encode(prompt)

    max_seq = 256
    inv_freq = 1.0 / (rope_base ** (torch.arange(0, head_dim, 2, device="cuda", dtype=torch.float32) / head_dim))
    pos = torch.arange(max_seq, device="cuda", dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    cos_tab = emb.cos().to(torch.bfloat16)
    sin_tab = emb.sin().to(torch.bfloat16)

    k_cache = torch.zeros((n_layers, n_kv, max_seq, head_dim), device="cuda", dtype=torch.bfloat16)
    v_cache = torch.zeros((n_layers, n_kv, max_seq, head_dim), device="cuda", dtype=torch.bfloat16)
    x_rot_dim = torch.empty(dim, device="cuda", dtype=torch.bfloat16)
    x_rot_ffn = torch.empty(ffn_dim, device="cuda", dtype=torch.bfloat16)
    x_rot_out = torch.empty(dim, device="cuda", dtype=torch.bfloat16)
    q_buf = torch.empty(dim, device="cuda", dtype=torch.float32)
    k_buf = torch.empty(n_kv * head_dim, device="cuda", dtype=torch.float32)
    v_buf = torch.empty(n_kv * head_dim, device="cuda", dtype=torch.float32)
    o_buf = torch.empty(dim, device="cuda", dtype=torch.float32)
    g_buf = torch.empty(ffn_dim, device="cuda", dtype=torch.float32)
    u_buf = torch.empty(ffn_dim, device="cuda", dtype=torch.float32)
    d_buf = torch.empty(dim, device="cuda", dtype=torch.float32)
    logits_buf = torch.empty(out_rvq["rows"], device="cuda", dtype=torch.float32)

    def run_attn_lin(obj, x_1d, out_f32):
        r, c = obj["rows"], obj["cols"]
        matvec_tiny_soa_fused_kernel[(r,)](obj["nibbles"], obj["escapes"], obj["lows"], obj["esc_offsets"], obj["lut"], x_1d, out_f32, r, c, BLOCK_K=256)

    def run_rvq_lin(obj, x_rot_1d, out_f32):
        r, c = obj["rows"], obj["cols"]
        rvq_u64_evict_l3_kernel[(r,)](obj["i0"], obj["t0"], obj["i1"], obj["t1"], obj["i2"], obj["t2"], x_rot_1d.view(torch.int64), obj["sk"], out_f32, r, c, BLOCK_V=128)

    def decode_step(tok_id_t, pos_t, attn_mask):
        x = embd_gpu.index_select(0, tok_id_t).squeeze(0)
        cos = cos_tab.index_select(0, pos_t).view(1, 1, 1, head_dim)
        sin = sin_tab.index_select(0, pos_t).view(1, 1, 1, head_dim)
        for i in range(n_layers):
            ld = layers[i]
            h = rms_norm(x, ld["attn_norm"], eps)
            run_attn_lin(ld["attn_q"], h, q_buf)
            run_attn_lin(ld["attn_k"], h, k_buf)
            run_attn_lin(ld["attn_v"], h, v_buf)
            q = (q_buf.to(torch.bfloat16) + ld["q_bias"]).view(1, n_heads, 1, head_dim)
            k = (k_buf.to(torch.bfloat16) + ld["k_bias"]).view(1, n_kv, 1, head_dim)
            v = (v_buf.to(torch.bfloat16) + ld["v_bias"]).view(1, n_kv, 1, head_dim)
            q, k = apply_rope(q, k, cos, sin)
            k_cache[i].index_copy_(1, pos_t, k.view(n_kv, 1, head_dim))
            v_cache[i].index_copy_(1, pos_t, v.view(n_kv, 1, head_dim))
            k_rep = k_cache[i].repeat_interleave(n_heads // n_kv, dim=0).unsqueeze(0)
            v_rep = v_cache[i].repeat_interleave(n_heads // n_kv, dim=0).unsqueeze(0)
            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=attn_mask).view(dim)
            run_attn_lin(ld["attn_output"], attn_out, o_buf)
            x = x + o_buf.to(torch.bfloat16)

            h2 = rms_norm(x, ld["ffn_norm"], eps)
            fwht128_bf16_kernel[(dim // 128,)](h2, x_rot_dim)
            run_rvq_lin(ld["ffn_gate"], x_rot_dim, g_buf)
            run_rvq_lin(ld["ffn_up"], x_rot_dim, u_buf)
            ffn_in = (F.silu(g_buf) * u_buf).to(torch.bfloat16)
            fwht128_bf16_kernel[(ffn_dim // 128,)](ffn_in, x_rot_ffn)
            run_rvq_lin(ld["ffn_down"], x_rot_ffn, d_buf)
            x = x + d_buf.to(torch.bfloat16)

        x = rms_norm(x, out_norm, eps)
        fwht128_bf16_kernel[(dim // 128,)](x, x_rot_out)
        run_rvq_lin(out_rvq, x_rot_out, logits_buf)
        return torch.argmax(logits_buf)

    tok_t = torch.tensor([0], device="cuda", dtype=torch.long)
    pos_t = torch.tensor([0], device="cuda", dtype=torch.long)
    mask = torch.full((1, 1, 1, max_seq), float("-inf"), device="cuda", dtype=torch.bfloat16)
    for p, tid in enumerate(prompt_ids):
        tok_t.fill_(tid); pos_t.fill_(p); mask[0, 0, 0, p] = 0.0
        decode_step(tok_t, pos_t, mask)
    torch.cuda.synchronize()

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            decode_step(tok_t, pos_t, mask)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_tok_ref = decode_step(tok_t, pos_t, mask)

    k_cache.zero_(); v_cache.zero_(); mask.fill_(float("-inf"))
    for p, tid in enumerate(prompt_ids):
        tok_t.fill_(tid); pos_t.fill_(p); mask[0, 0, 0, p] = 0.0
        g.replay()
    torch.cuda.synchronize()

    gen_tokens = 80
    generated = [int(out_tok_ref.item())]
    cur_pos = len(prompt_ids)
    t0 = time.perf_counter()
    for _ in range(gen_tokens - 1):
        tok_t[0].copy_(out_tok_ref); pos_t.fill_(cur_pos); mask[0, 0, 0, cur_pos] = 0.0
        g.replay()
        generated.append(int(out_tok_ref.item()))
        cur_pos += 1
    torch.cuda.synchronize()
    tps = gen_tokens / (time.perf_counter() - t0)
    print(f"[.hpllm Variante B] Speed (CUDAGraph, 100% VRAM): {tps:.2f} tok/s")
    print(f"[.hpllm Variante B] Sample: {tok.decode(generated).replace(chr(10), ' ')[:180]!r}")

    # 2. Measure WikiText-2 PPL (reconstruct 1 layer at a time so VRAM stays well under 8 GB)
    del k_cache, v_cache, g
    torch.cuda.empty_cache()
    wt_ids = get_wikitext2_ids(tok, max_tokens=8192)
    out_w = reconstruct_rvq_bf16(out_rvq["t0"], out_rvq["t1"], out_rvq["t2"], out_rvq["i0"], out_rvq["i1"], out_rvq["i2"], out_rvq["sk"].view(torch.bfloat16), out_rvq["rows"], out_rvq["cols"], h128)
    del out_rvq
    torch.cuda.empty_cache()

    def get_lw(i):
        ld = layers[i]
        d = {
            "attn_norm": ld["attn_norm"], "ffn_norm": ld["ffn_norm"],
            "q_bias": ld["q_bias"], "k_bias": ld["k_bias"], "v_bias": ld["v_bias"],
        }
        for ak in ["attn_q", "attn_k", "attn_v", "attn_output"]:
            a = ld[ak]
            d[ak] = reconstruct_tiny_soa_bf16(a["lut"], a["nibbles"], a["escapes"], a["lows"], a["esc_offsets"], a["rows"], a["cols"])
        for mk in ["ffn_gate", "ffn_up", "ffn_down"]:
            m = ld[mk]
            d[mk] = reconstruct_rvq_bf16(m["t0"], m["t1"], m["t2"], m["i0"], m["i1"], m["i2"], m["sk"].view(torch.bfloat16), m["rows"], m["cols"], h128)
        return d

    ppl = eval_ppl_streaming(meta, get_lw, embd_gpu, out_norm, lambda h: F.linear(h, out_w), wt_ids, seq_len=512, max_chunks=8)
    print(f"[.hpllm Variante B] WikiText-2 PPL (4.096 toks): {ppl:.3f}")


@torch.no_grad()
def step_gguf_baselines():
    """Measures Q4_K_M PPL and BF16 PCIe-Offload (half VRAM + half pinned RAM) tok/s & PPL."""
    meta, t_infos, data_off = parse_gguf_header_only(QWEN7B_BLOB)
    tok = GGUFBPE(meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.merges"])
    wt_ids = get_wikitext2_ids(tok, max_tokens=8192)

    meta_norm = {
        "block_count": int(meta["qwen2.block_count"]),
        "dim": int(meta["qwen2.embedding_length"]),
        "ffn_dim": int(meta["qwen2.feed_forward_length"]),
        "n_heads": int(meta["qwen2.attention.head_count"]),
        "n_kv": int(meta["qwen2.attention.head_count_kv"]),
        "eps": float(meta["qwen2.attention.layer_norm_rms_epsilon"]),
        "rope_base": float(meta["qwen2.rope.freq_base"]),
    }

    with open(QWEN7B_BLOB, "rb") as gf:
        embd_gpu = load_one_tensor_bf16(gf, data_off, t_infos["token_embd.weight"], to_cuda=True)
        out_norm = load_one_tensor_bf16(gf, data_off, t_infos["output_norm.weight"], to_cuda=True)
        out_w = load_one_tensor_bf16(gf, data_off, t_infos["output.weight"], to_cuda=True)

        def get_lw_gguf(i):
            p = f"blk.{i}"
            return {
                "attn_norm": load_one_tensor_bf16(gf, data_off, t_infos[f"{p}.attn_norm.weight"], to_cuda=True),
                "ffn_norm": load_one_tensor_bf16(gf, data_off, t_infos[f"{p}.ffn_norm.weight"], to_cuda=True),
                "q_bias": load_one_tensor_bf16(gf, data_off, t_infos[f"{p}.attn_q.bias"], to_cuda=True).to(torch.bfloat16),
                "k_bias": load_one_tensor_bf16(gf, data_off, t_infos[f"{p}.attn_k.bias"], to_cuda=True).to(torch.bfloat16),
                "v_bias": load_one_tensor_bf16(gf, data_off, t_infos[f"{p}.attn_v.bias"], to_cuda=True).to(torch.bfloat16),
                "attn_q": load_one_tensor_bf16(gf, data_off, t_infos[f"{p}.attn_q.weight"], to_cuda=True),
                "attn_k": load_one_tensor_bf16(gf, data_off, t_infos[f"{p}.attn_k.weight"], to_cuda=True),
                "attn_v": load_one_tensor_bf16(gf, data_off, t_infos[f"{p}.attn_v.weight"], to_cuda=True),
                "attn_output": load_one_tensor_bf16(gf, data_off, t_infos[f"{p}.attn_output.weight"], to_cuda=True),
                "ffn_gate": load_one_tensor_bf16(gf, data_off, t_infos[f"{p}.ffn_gate.weight"], to_cuda=True),
                "ffn_up": load_one_tensor_bf16(gf, data_off, t_infos[f"{p}.ffn_up.weight"], to_cuda=True),
                "ffn_down": load_one_tensor_bf16(gf, data_off, t_infos[f"{p}.ffn_down.weight"], to_cuda=True),
            }

        ppl_q4km = eval_ppl_streaming(meta_norm, get_lw_gguf, embd_gpu, out_norm, lambda h: F.linear(h, out_w), wt_ids, seq_len=512, max_chunks=8)
        print(f"[GGUF Q4_K_M Baseline] WikiText-2 PPL (4.096 toks): {ppl_q4km:.3f}")

        # BF16 PCIe-Offload Speed Benchmark:
        # 12 layers (~5.6 GB) in VRAM + 16 layers (~7.4 GB) streamed over PCIe from pinned System RAM!
        n_vram = 12
        vram_layers = [get_lw_gguf(i) for i in range(n_vram)]
        # Keep 1 representative MLP+Attn layer in pinned RAM (~466 MB) and stream it 16 times to simulate 16 offloaded layers without exceeding 16 GB System RAM
        off_sample = {k: v.cpu().pin_memory() for k, v in vram_layers[0].items()}
        dim, n_heads, n_kv = meta_norm["dim"], meta_norm["n_heads"], meta_norm["n_kv"]
        head_dim = dim // n_heads
        eps = meta_norm["eps"]

        x = torch.randn(dim, device="cuda", dtype=torch.bfloat16)
        k_c = torch.zeros((28, n_kv, 128, head_dim), device="cuda", dtype=torch.bfloat16)
        v_c = torch.zeros((28, n_kv, 128, head_dim), device="cuda", dtype=torch.bfloat16)

        def decode_pcie_step():
            cur = x
            for i in range(28):
                lw = vram_layers[i] if i < n_vram else {k: v.cuda(non_blocking=False) for k, v in off_sample.items()}
                h = rms_norm(cur, lw["attn_norm"], eps)
                q = (torch.mv(lw["attn_q"], h) + lw["q_bias"]).view(1, n_heads, 1, head_dim)
                k = (torch.mv(lw["attn_k"], h) + lw["k_bias"]).view(1, n_kv, 1, head_dim)
                v = (torch.mv(lw["attn_v"], h) + lw["v_bias"]).view(1, n_kv, 1, head_dim)
                k_rep = k_c[i].repeat_interleave(n_heads // n_kv, dim=0).unsqueeze(0)
                v_rep = v_c[i].repeat_interleave(n_heads // n_kv, dim=0).unsqueeze(0)
                ao = F.scaled_dot_product_attention(q, k_rep, v_rep).view(dim)
                cur = cur + torch.mv(lw["attn_output"], ao)
                h2 = rms_norm(cur, lw["ffn_norm"], eps)
                g = F.silu(torch.mv(lw["ffn_gate"], h2).float())
                u = torch.mv(lw["ffn_up"], h2).float()
                cur = cur + torch.mv(lw["ffn_down"], (g * u).to(torch.bfloat16))
            return torch.mv(out_w, rms_norm(cur, out_norm, eps))

        decode_pcie_step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(15):
            decode_pcie_step()
        torch.cuda.synchronize()
        tps_pcie = 15 / (time.perf_counter() - t0)
        print(f"[BF16 PCIe-Offload (12 VRAM + 16 RAM)] Speed: {tps_pcie:.2f} tok/s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["convert", "hpllm", "baselines"], required=True)
    args = ap.parse_args()
    if args.step == "convert":
        step_convert()
    elif args.step == "hpllm":
        step_hpllm()
    elif args.step == "baselines":
        step_gguf_baselines()
