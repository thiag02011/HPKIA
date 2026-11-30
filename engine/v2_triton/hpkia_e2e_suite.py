import argparse
import json
import os
import struct
import subprocess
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

from gpu_fused_bench import dequant_q4k_to_bf16_torch
from gpu_rvq_bench import gpu_kmeans, encode_vq_chunked
from gpu_rvq_fwht_bench import make_hadamard_matrix, apply_fwht_blocks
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
from hpllm_7b_bench import parse_gguf_header_only
from pack_compact_hpllm import load_tensor_any, dequant_q8_0_to_bf16_torch

MODELS = {
    "3b": r"K:\Programas\Modelos\blobs\sha256-4420ccb0f1d9e12811d04ae2a28ec881469305f813c62d86c10e595ef8e0111d",
    "7b": r"K:\Programas\Modelos\blobs\sha256-2bada8a7450677000f678be90653b85d364de7db25eb5ea54136ada5f3933730",
}
CKPT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hpkia_e2e_checkpoint.json")


def find_ollama_blob(model_name: str) -> str:
    if model_name in MODELS and os.path.exists(MODELS[model_name]):
        return MODELS[model_name]
    out = subprocess.check_output(["ollama", "show", model_name, "--modelfile"], text=True)
    for line in out.splitlines():
        if line.startswith("FROM "):
            return line[5:].strip()
    raise FileNotFoundError(f"Could not find blob for {model_name}")


def print_vram(tag: str):
    free_b, _ = torch.cuda.mem_get_info()
    alloc_mb = torch.cuda.memory_allocated() / (1024 ** 2)
    res_mb = torch.cuda.memory_reserved() / (1024 ** 2)
    smi = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader"], text=True).strip()
    print(f"[{tag:18s}] CUDA free={free_b/(1024**2):6.0f}MB | alloc={alloc_mb:6.0f}MB res={res_mb:6.0f}MB | nvidia-smi=[{smi}]", flush=True)


@torch.no_grad()
def _prepare_fwht_residual(w_bf16: torch.Tensor, h128: torch.Tensor, group_size: int):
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
def compress_rvq_g4(w_bf16: torch.Tensor, h128: torch.Tensor, stages: int):
    residual, s_k, r_blk = _prepare_fwht_residual(w_bf16, h128, 4)

    blobs = {
        "sk": s_k.to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy().tobytes(),
        "rblk": r_blk.squeeze(-1).to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy().tobytes(),
    }
    del s_k, r_blk
    n_vec = residual.shape[0]
    for st in range(stages):
        c = gpu_kmeans(residual, k=256, iters=10)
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
def gpu_kmeans_weighted(data: torch.Tensor, r_blk: torch.Tensor, col_w: torch.Tensor, cols: int, k: int = 256, iters: int = 10, sample_n: int = 65536) -> torch.Tensor:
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

    perm = torch.randperm(pts.shape[0], device=data.device)[:k]
    centroids = pts[perm].clone()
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
def encode_vq_weighted_chunked(residual: torch.Tensor, centroids: torch.Tensor, col_w: torch.Tensor, chunk: int = 32768) -> torch.Tensor:
    n, g = residual.shape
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
def calibrate_gguf_rms_rot(gguf_path: str, h128: torch.Tensor) -> dict:
    print("Calibrating activation RMS norms (streaming 32 prompts layer-by-layer)...", flush=True)
    t0 = time.time()
    meta, t_infos, data_off = parse_gguf_header_only(gguf_path)
    arch = meta.get("general.architecture", "qwen2")
    n_layers = int(meta[f"{arch}.block_count"])
    dim = int(meta[f"{arch}.embedding_length"])
    n_heads = int(meta[f"{arch}.attention.head_count"])
    n_kv = int(meta[f"{arch}.attention.head_count_kv"])
    head_dim = dim // n_heads
    eps = float(meta[f"{arch}.attention.layer_norm_rms_epsilon"])
    rope_base = float(meta[f"{arch}.rope.freq_base"])

    tok = GGUFBPE(meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.merges"])
    prompts = [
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

    seq_len = 48
    pad_id = tok.encode(" ")[0]
    batch_ids = []
    for pr in prompts[:32]:
        ids = tok.encode(f"<|im_start|>user\n{pr}<|im_end|>\n<|im_start|>assistant\n")[:seq_len]
        if len(ids) < seq_len:
            ids = ids + [pad_id] * (seq_len - len(ids))
        batch_ids.append(ids)
    batch_t = torch.tensor(batch_ids, dtype=torch.long)

    with open(gguf_path, "rb") as gf:
        emb_cpu = load_tensor_any(gf, data_off, t_infos["token_embd.weight"], to_cuda=False)
        H = emb_cpu[batch_t].cuda().to(torch.bfloat16)
        del emb_cpu

        inv_freq = 1.0 / (rope_base ** (torch.arange(0, head_dim, 2, device="cuda", dtype=torch.float32) / head_dim))
        pos = torch.arange(seq_len, device="cuda", dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos().to(torch.bfloat16).view(1, 1, seq_len, head_dim)
        sin = emb.sin().to(torch.bfloat16).view(1, 1, seq_len, head_dim)
        causal = torch.triu(torch.full((1, 1, seq_len, seq_len), float("-inf"), device="cuda", dtype=torch.bfloat16), diagonal=1)

        def rms_batch(x, w):
            xf = x.float()
            inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
            return (xf * inv).to(torch.bfloat16) * w.to(torch.bfloat16)

        def rms_rot(x):
            xr = apply_fwht_blocks(x.reshape(-1, x.shape[-1]).float(), h128)
            return torch.sqrt(xr.pow(2).mean(dim=0)).cpu()

        act_rms = {}
        for i in range(n_layers):
            p = f"blk.{i}"
            an = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_norm.weight"], to_cuda=True)
            wq = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_q.weight"], to_cuda=True)
            wk = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_k.weight"], to_cuda=True)
            wv = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_v.weight"], to_cuda=True)
            wo = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_output.weight"], to_cuda=True)
            bq = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_q.bias"], to_cuda=True).to(torch.bfloat16) if f"{p}.attn_q.bias" in t_infos else None
            bk = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_k.bias"], to_cuda=True).to(torch.bfloat16) if f"{p}.attn_k.bias" in t_infos else None
            bv = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_v.bias"], to_cuda=True).to(torch.bfloat16) if f"{p}.attn_v.bias" in t_infos else None
            qn = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_q_norm.weight"], to_cuda=True) if f"{p}.attn_q_norm.weight" in t_infos else None
            kn = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_k_norm.weight"], to_cuda=True) if f"{p}.attn_k_norm.weight" in t_infos else None

            ha = rms_batch(H, an)
            q = (F.linear(ha, wq, bq)).view(32, seq_len, n_heads, head_dim).transpose(1, 2)
            k = (F.linear(ha, wk, bk)).view(32, seq_len, n_kv, head_dim).transpose(1, 2)
            v = (F.linear(ha, wv, bv)).view(32, seq_len, n_kv, head_dim).transpose(1, 2)
            if qn is not None:
                q = rms_batch(q, qn)
            if kn is not None:
                k = rms_batch(k, kn)
            q, k = apply_rope(q, k, cos, sin)
            kr = k.repeat_interleave(n_heads // n_kv, dim=1)
            vr = v.repeat_interleave(n_heads // n_kv, dim=1)
            ao = F.scaled_dot_product_attention(q, kr, vr, attn_mask=causal).transpose(1, 2).contiguous().view(32, seq_len, dim)
            H = H + F.linear(ao, wo)
            del an, wq, wk, wv, wo, bq, bk, bv, ha, q, k, v, kr, vr, ao

            fn = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_norm.weight"], to_cuda=True)
            wg = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_gate.weight"], to_cuda=True)
            wu = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_up.weight"], to_cuda=True)
            wd = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_down.weight"], to_cuda=True)

            hf = rms_batch(H, fn)
            r_ffn = rms_rot(hf)
            act_rms[f"{p}.ffn_gate.weight"] = r_ffn
            act_rms[f"{p}.ffn_up.weight"] = r_ffn
            mid = F.silu(F.linear(hf, wg)) * F.linear(hf, wu)
            act_rms[f"{p}.ffn_down.weight"] = rms_rot(mid)
            H = H + F.linear(mid, wd)
            del fn, wg, wu, wd, hf, mid

        on = load_tensor_any(gf, data_off, t_infos["output_norm.weight"], to_cuda=True)
        ho = rms_batch(H, on)
        act_rms["output.weight"] = rms_rot(ho)
        del H, on, ho
        torch.cuda.empty_cache()

    print(f"Calibration complete ({len(act_rms)} tensors) in {time.time()-t0:.1f}s", flush=True)
    return act_rms


@torch.no_grad()
def compress_rvq_g8(w_bf16: torch.Tensor, h128: torch.Tensor, stages: int = 3, act_rms_rot: torch.Tensor = None):
    rows, cols = w_bf16.shape
    residual, s_k, r_blk = _prepare_fwht_residual(w_bf16, h128, 8)

    blobs = {
        "sk": s_k.to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy().tobytes(),
        "rblk": r_blk.squeeze(-1).to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy().tobytes(),
    }

    col_w = None
    if act_rms_rot is not None:
        a = act_rms_rot.to(device=w_bf16.device, dtype=torch.float32).clamp(min=1e-6)
        col_scale = (s_k * a).view(cols // 8, 8)
        col_w = (col_scale * col_scale)
        col_w = col_w / col_w.mean().clamp(min=1e-12)
        del a, col_scale

    del s_k
    n_vec = residual.shape[0]
    for st in range(stages):
        if col_w is not None:
            c = gpu_kmeans_weighted(residual, r_blk, col_w, cols, k=256, iters=10)
            idx = encode_vq_weighted_chunked(residual, c, col_w, chunk=32768)
        else:
            c = gpu_kmeans(residual, k=256, iters=10)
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


def convert_to_hpkia(gguf_path: str, out_path: str, profile: str):
    print(f"Converting {gguf_path} -> {out_path} (profile={profile})...", flush=True)
    t0 = time.time()
    meta, t_infos, data_off = parse_gguf_header_only(gguf_path)
    arch = meta.get("general.architecture", "qwen2")
    h128 = make_hadamard_matrix(128, device="cuda")

    keep_meta = {
        "arch": arch,
        "profile": profile,
        "block_count": int(meta[f"{arch}.block_count"]),
        "dim": int(meta[f"{arch}.embedding_length"]),
        "ffn_dim": int(meta[f"{arch}.feed_forward_length"]),
        "n_heads": int(meta[f"{arch}.attention.head_count"]),
        "n_kv": int(meta[f"{arch}.attention.head_count_kv"]),
        "eps": float(meta[f"{arch}.attention.layer_norm_rms_epsilon"]),
        "rope_base": float(meta[f"{arch}.rope.freq_base"]),
        "tokens": meta["tokenizer.ggml.tokens"],
        "merges": meta["tokenizer.ggml.merges"],
    }

    act_rms = calibrate_gguf_rms_rot(gguf_path, h128) if profile == "p3b" else {}

    tmp_path = out_path + ".tmpdata"
    index = []
    cur_off = 0
    n_layers = keep_meta["block_count"]

    with open(gguf_path, "rb") as gf, open(tmp_path, "wb") as df:
        def write_blob(name: str, kind: str, rows: int, cols: int, raw: bytes):
            nonlocal cur_off
            df.write(raw)
            index.append({"name": name, "kind": kind, "rows": rows, "cols": cols, "off": cur_off, "len": len(raw)})
            cur_off += len(raw)

        for tname, info in t_infos.items():
            dims, ttype, offset = info
            if tname == "token_embd.weight":
                elems = int(dims[0]) * int(dims[1])
                bs = (elems // 32) * 34 if ttype == 8 else ((elems // 256) * (210 if ttype == 14 else 144))
                gf.seek(data_off + offset)
                write_blob(tname, f"gguf_{ttype}", int(dims[1]), int(dims[0]), gf.read(bs))
                continue

            if len(dims) == 1 or ttype == 0:
                t = load_tensor_any(gf, data_off, info, to_cuda=False)
                write_blob(tname, "f32", t.numel(), 1, t.numpy().tobytes())
                continue

            w = load_tensor_any(gf, data_off, info, to_cuda=True)
            rows, cols = w.shape
            is_attn = ("attn_" in tname)
            is_blk0 = tname.startswith("blk.0.")
            is_out = (tname == "output.weight")

            if is_out:
                if profile in ("p3a", "p3b"):
                    st_g8 = 3 if profile == "p3a" else 2
                    kind, blobs = compress_rvq_g8(w, h128, stages=st_g8, act_rms_rot=act_rms.get(tname))
                else:
                    kind, blobs = compress_rvq_g4(w, h128, stages=3)
            elif is_attn:
                if profile in ("p1", "p3a", "p3b"):
                    kind, blobs = compress_rvq_g4(w, h128, stages=3)
                else:
                    w_fp8, sc = quantize_attn_fp8(w)
                    kind = "fp8"
                    blobs = {
                        "w": w_fp8.view(torch.uint8).cpu().numpy().tobytes(),
                        "s": sc.cpu().numpy().tobytes(),
                    }
            else:
                if profile in ("p3a", "p3b"):
                    st_g8 = 3 if profile == "p3a" else 2
                    kind, blobs = compress_rvq_g8(w, h128, stages=st_g8, act_rms_rot=act_rms.get(tname))
                else:
                    st = 3 if is_blk0 else 2
                    kind, blobs = compress_rvq_g4(w, h128, stages=st)

            del w
            torch.cuda.empty_cache()
            for bk, bv in blobs.items():
                write_blob(f"{tname}.{bk}", kind, rows, cols, bv)

            if tname.endswith(".ffn_down.weight"):
                blk_i = int(tname.split(".")[1])
                if (blk_i + 1) % 7 == 0 or blk_i == n_layers - 1:
                    print(f"  Converted {blk_i+1}/{n_layers} layers ({time.time()-t0:.1f}s)", flush=True)

    header_bytes = json.dumps({"meta": keep_meta, "index": index}).encode("utf-8")
    with open(out_path, "wb") as out_f, open(tmp_path, "rb") as df:
        out_f.write(b"HPKIA")
        out_f.write(struct.pack("<Q", len(header_bytes)))
        out_f.write(header_bytes)
        while True:
            chunk = df.read(16 * 1024 * 1024)
            if not chunk:
                break
            out_f.write(chunk)
    os.remove(tmp_path)
    print(f"Saved {out_path} ({os.path.getsize(out_path)/(1024**2):.2f} MB) in {time.time()-t0:.1f}s", flush=True)


@torch.no_grad()
def run_hpkia_e2e(hpkia_path: str, model_tag: str, profile: str):
    torch.cuda.empty_cache()
    print_vram("0. Before load")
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

        norms = {}
        objs = {}
        seen = set()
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
                d = {
                    "kind": e["kind"], "rows": e["rows"], "cols": e["cols"],
                    "sk": r_gpu(f"{base}.sk", np.uint16).view(torch.bfloat16).view(torch.int64),
                    "rblk": r_gpu(f"{base}.rblk", np.uint16).view(torch.bfloat16),
                    "t": [r_gpu(f"{base}.t{i}", np.int64) for i in range(st)],
                    "i": [r_gpu(f"{base}.i{i}", np.uint8) for i in range(st)],
                }
                objs[base] = d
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

    # Tied lm_head for 3B (in FP8 so it uses only 311 MB VRAM!)
    lm_head_fp8 = None
    if "output.weight" not in objs:
        lm_w, lm_s = quantize_attn_fp8(embd_cpu.cuda())
        lm_head_fp8 = {"kind": "fp8", "rows": emb_e["rows"], "cols": emb_e["cols"], "w": lm_w, "s": lm_s}
        torch.cuda.empty_cache()
    else:
        lm_head_fp8 = objs["output.weight"]

    torch.cuda.synchronize()
    load_s = time.time() - t0
    print_vram(f"1. Loaded ({load_s:.1f}s)")

    n_layers = meta["block_count"]
    dim, ffn_dim = meta["dim"], meta["ffn_dim"]
    n_heads, n_kv = meta["n_heads"], meta["n_kv"]
    head_dim = dim // n_heads
    eps, rope_base = meta["eps"], meta["rope_base"]
    max_seq = 256

    inv_freq = 1.0 / (rope_base ** (torch.arange(0, head_dim, 2, device="cuda", dtype=torch.float32) / head_dim))
    pos = torch.arange(max_seq, device="cuda", dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    cos_tab = emb.cos().to(torch.bfloat16)
    sin_tab = emb.sin().to(torch.bfloat16)

    k_cache = torch.zeros((n_layers, n_kv, max_seq, head_dim), device="cuda", dtype=torch.bfloat16)
    v_cache = torch.zeros((n_layers, n_kv, max_seq, head_dim), device="cuda", dtype=torch.bfloat16)
    x_in = torch.empty(dim, device="cuda", dtype=torch.bfloat16)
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
    logits_buf = torch.empty(lm_head_fp8["rows"], device="cuda", dtype=torch.float32)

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
        x = x_in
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
            k_cache[i].index_copy_(1, pos_t, k.view(n_kv, 1, head_dim))
            v_cache[i].index_copy_(1, pos_t, v.view(n_kv, 1, head_dim))
            kr = k_cache[i].repeat_interleave(n_heads // n_kv, dim=0).unsqueeze(0)
            vr = v_cache[i].repeat_interleave(n_heads // n_kv, dim=0).unsqueeze(0)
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
        if lm_head_fp8["kind"] != "fp8":
            fwht128_bf16_kernel[(dim // 128,)](x, x_rot_d)
        run_lin(lm_head_fp8, x, x_rot_d, logits_buf)
        return torch.argmax(logits_buf)

    pos_t = torch.tensor([0], device="cuda", dtype=torch.long)
    mask = torch.full((1, 1, 1, max_seq), float("-inf"), device="cuda", dtype=torch.bfloat16)
    x_in.copy_(embd_cpu[100]); mask[0, 0, 0, 0] = 0.0
    decode_step(pos_t, mask)
    torch.cuda.synchronize()

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            decode_step(pos_t, mask)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_tok = decode_step(pos_t, mask)
    print_vram("2. After CUDAGraph")

    tok = GGUFBPE(meta["tokens"], meta["merges"])
    prompt_ids = tok.encode("<|im_start|>user\nWrite a short Python function to compute the nth Fibonacci number iteratively, and explain its time complexity in one sentence.<|im_end|>\n<|im_start|>assistant\n")
    k_cache.zero_(); v_cache.zero_(); mask.fill_(float("-inf"))
    for p, tid in enumerate(prompt_ids):
        x_in.copy_(embd_cpu[tid], non_blocking=True)
        pos_t.fill_(p); mask[0, 0, 0, p] = 0.0
        g.replay()
    torch.cuda.synchronize()

    gen_tokens = 80
    gen_ids = [int(out_tok.item())]
    cur_p = len(prompt_ids)
    t1 = time.perf_counter()
    for _ in range(gen_tokens - 1):
        x_in.copy_(embd_cpu[gen_ids[-1]], non_blocking=True)
        pos_t.fill_(cur_p); mask[0, 0, 0, cur_p] = 0.0
        g.replay()
        gen_ids.append(int(out_tok.item()))
        cur_p += 1
    torch.cuda.synchronize()
    tps = gen_tokens / (time.perf_counter() - t1)
    sample = tok.decode(gen_ids).replace("\n", " ")[:180]
    free_b, _ = torch.cuda.mem_get_info()
    alloc_mb = torch.cuda.memory_allocated() / (1024 ** 2)
    print_vram("3. After gen")
    print(f"[RESULT] {model_tag} {profile} | VRAM={alloc_mb:.1f} MB (CUDA free={free_b/(1024**2):.0f} MB) | Speed={tps:.2f} tok/s | Sample={sample!r}", flush=True)

    ckpt = {}
    if os.path.exists(CKPT_PATH):
        with open(CKPT_PATH, "r", encoding="utf-8") as cf:
            ckpt = json.load(cf)
    ckpt[f"{model_tag}_{profile}"] = {
        "disk_mb": round(os.path.getsize(hpkia_path) / (1024 ** 2), 2),
        "vram_alloc_mb": round(alloc_mb, 1),
        "cuda_free_mb": round(free_b / (1024 ** 2), 1),
        "tps": round(tps, 2),
        "sample": sample,
    }
    with open(CKPT_PATH, "w", encoding="utf-8") as cf:
        json.dump(ckpt, cf, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["3b", "7b", "14b"], required=True)
    ap.add_argument("--profile", choices=["p1", "p2", "p3a", "p3b"], required=True)
    args = ap.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(base_dir, f"qwen25_{args.model}_{args.profile}.hpkia")
    if not os.path.exists(out_path):
        ollama_name = {"3b": "qwen2.5:3b-instruct-q8_0", "7b": "qwen2.5:7b", "14b": "qwen2.5:14b"}[args.model]
        gguf_path = find_ollama_blob(ollama_name)
        convert_to_hpkia(gguf_path, out_path, args.profile)
    run_hpkia_e2e(out_path, args.model, args.profile)


if __name__ == "__main__":
    main()
