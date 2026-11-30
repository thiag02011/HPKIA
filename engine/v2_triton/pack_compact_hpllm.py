import argparse
import json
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

from gpu_fused_bench import (
    dequant_q4k_to_bf16_torch,
    compress_tiny_soa_bf16_gpu,
    matvec_tiny_soa_fused_kernel,
)
from gpu_rvq_bench import gpu_kmeans, encode_vq_chunked
from gpu_rvq_fwht_bench import make_hadamard_matrix, apply_fwht_blocks
from gpu_cudagraph_fwht_bench import fwht128_bf16_kernel, bench_with_cudagraph
from gpu_compact_opt_bench import rvq_u64_sk_local128_bv128_evict_kernel
from qwen25_e2e_bench import GGUFBPE, dequant_q6k_to_bf16_torch, rms_norm, apply_rope
from hpllm_7b_bench import parse_gguf_header_only

QWEN3B_Q8_BLOB = r"K:\Programas\Modelos\blobs\sha256-4420ccb0f1d9e12811d04ae2a28ec881469305f813c62d86c10e595ef8e0111d"
BONSAI9B_BLOB = r"K:\Programas\Modelos\blobs\sha256-95149abdd584f7a69ea5ead38790d5481454428d2c1616527ff0d45422a762b4"


def dequant_q8_0_to_bf16_torch(raw_u8: np.ndarray, rows: int, cols: int) -> torch.Tensor:
    n_blk = (rows * cols) // 32
    blk = torch.from_numpy(raw_u8.copy()).cuda().view(n_blk, 34)
    d = blk[:, 0:2].contiguous().view(torch.float16).to(torch.float32)  # (n_blk, 1)
    qs = blk[:, 2:34].view(torch.int8).to(torch.float32)               # (n_blk, 32)
    return (d * qs).to(torch.bfloat16).view(rows, cols)


def load_tensor_any(f, data_off: int, info, to_cuda: bool = True) -> torch.Tensor:
    dims, ttype, offset = info
    elems = 1
    for d in dims:
        elems *= int(d)
    f.seek(data_off + offset)
    if ttype == 0:  # F32
        arr = np.frombuffer(f.read(elems * 4), dtype=np.float32)
        t = torch.from_numpy(arr.copy())
        return t.cuda() if to_cuda else t
    elif ttype == 1:  # F16
        arr = np.frombuffer(f.read(elems * 2), dtype=np.float16)
        t = torch.from_numpy(arr.copy()).to(torch.bfloat16)
        return t.cuda() if to_cuda else t
    elif ttype == 8:  # Q8_0
        rows, cols = (int(dims[1]), int(dims[0])) if len(dims) == 2 else (1, elems)
        raw = np.frombuffer(f.read((elems // 32) * 34), dtype=np.uint8)
        t = dequant_q8_0_to_bf16_torch(raw, rows, cols)
        return t if to_cuda else t.cpu()
    elif ttype == 12:  # Q4_K
        rows, cols = int(dims[1]), int(dims[0])
        raw = np.frombuffer(f.read((elems // 256) * 144), dtype=np.uint8)
        t = dequant_q4k_to_bf16_torch(raw, rows, cols)
        return t if to_cuda else t.cpu()
    elif ttype == 14:  # Q6_K
        rows, cols = int(dims[1]), int(dims[0])
        raw = np.frombuffer(f.read((elems // 256) * 210), dtype=np.uint8)
        t = dequant_q6k_to_bf16_torch(raw, rows, cols)
        return t if to_cuda else t.cpu()
    raise ValueError(f"Unsupported ttype {ttype}")


@torch.no_grad()
def compress_compact(name: str, w_bf16: torch.Tensor, h128: torch.Tensor):
    """Compresses 2D tensor using Perfil Compacto: Attn->TinySoA-BF16, MLP/Other->FWHT128+sk+Local128 [L1+L2]."""
    rows, cols = w_bf16.shape
    if ("attn_" in name or cols % 128 != 0) and cols % 256 == 0:
        ts = compress_tiny_soa_bf16_gpu(w_bf16)
        return "tiny_soa", {
            "lut": ts["lut"].cpu().numpy().tobytes(),
            "nibbles": ts["nibbles"].cpu().numpy().tobytes(),
            "escapes": ts["escapes"].cpu().numpy().tobytes(),
            "lows": ts["lows"].cpu().numpy().tobytes(),
            "esc_offsets": ts["esc_offsets"].cpu().numpy().tobytes(),
        }
    if cols % 128 != 0 or cols % 4 != 0:
        return "bf16_raw", {"raw": w_bf16.contiguous().view(torch.uint16).cpu().numpy().tobytes()}

    # FWHT128 + s_k + Local128 + RVQ [L1+L2]
    w_f32 = w_bf16.float()
    w_rot = apply_fwht_blocks(w_f32, h128)
    s_k = torch.sqrt((w_rot * w_rot).mean(dim=0)) + 1e-6
    w_col = w_rot / s_k.unsqueeze(0)

    b_row = 128
    w_blks = w_col.view(rows, cols // b_row, b_row)
    r_blk = torch.sqrt((w_blks * w_blks).mean(dim=2, keepdim=True)) + 1e-6
    residual = (w_blks / r_blk).view(-1, 4).clone()

    t_blobs, i_blobs = [], []
    for _ in range(2):
        c = gpu_kmeans(residual, k=256, iters=10)
        idx = encode_vq_chunked(residual, c, chunk=32768)
        residual -= c[idx]
        t_blobs.append(c.to(torch.bfloat16).contiguous().view(torch.int64).squeeze(-1).cpu().numpy().tobytes())
        i_blobs.append(idx.to(torch.uint8).contiguous().cpu().numpy().tobytes())

    return "rvq_local128_l2", {
        "sk": s_k.to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy().tobytes(),
        "rblk": r_blk.squeeze(-1).to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy().tobytes(),
        "t0": t_blobs[0], "t1": t_blobs[1],
        "i0": i_blobs[0], "i1": i_blobs[1],
    }


def convert_gguf_to_compact_hpllm(gguf_path: str, out_path: str):
    t0 = time.time()
    meta, t_infos, data_off = parse_gguf_header_only(gguf_path)
    arch = meta.get("general.architecture", "unknown")
    h128 = make_hadamard_matrix(128, device="cuda")

    keep_meta = {
        "arch": arch,
        "name": meta.get("general.name", os.path.basename(out_path)),
        "block_count": int(meta.get(f"{arch}.block_count", 0)),
        "dim": int(meta.get(f"{arch}.embedding_length", 0)),
        "ffn_dim": int(meta.get(f"{arch}.feed_forward_length", 0)),
        "n_heads": int(meta.get(f"{arch}.attention.head_count", 0)),
        "n_kv": int(meta.get(f"{arch}.attention.head_count_kv", 0)),
        "eps": float(meta.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)),
        "rope_base": float(meta.get(f"{arch}.rope.freq_base", 1000000.0)),
        "tokens": meta.get("tokenizer.ggml.tokens", []),
        "merges": meta.get("tokenizer.ggml.merges", []),
    }

    tmp_data_path = out_path + ".tmpdata"
    index = []
    cur_off = 0
    orig_bf16_bytes = 0

    with open(gguf_path, "rb") as gf, open(tmp_data_path, "wb") as df:
        def write_blob(name: str, kind: str, rows: int, cols: int, raw: bytes):
            nonlocal cur_off
            df.write(raw)
            index.append({"name": name, "kind": kind, "rows": rows, "cols": cols, "off": cur_off, "len": len(raw)})
            cur_off += len(raw)

        for tname, info in t_infos.items():
            dims, ttype, offset = info
            if tname == "token_embd.weight":
                elems = int(dims[0]) * int(dims[1])
                orig_bf16_bytes += elems * 2
                bs = (elems // 32) * 34 if ttype == 8 else ((elems // 256) * (210 if ttype == 14 else 144))
                gf.seek(data_off + offset)
                write_blob(tname, f"gguf_{ttype}", int(dims[1]), int(dims[0]), gf.read(bs))
                continue

            if len(dims) == 1 or ttype == 0:
                t = load_tensor_any(gf, data_off, info, to_cuda=False)
                write_blob(tname, "f32", t.numel(), 1, t.numpy().tobytes())
                continue

            # 2D weight tensor -> compress in Perfil Compacto
            w = load_tensor_any(gf, data_off, info, to_cuda=True)
            rows, cols = w.shape
            orig_bf16_bytes += rows * cols * 2
            kind, blobs = compress_compact(tname, w, h128)
            del w
            torch.cuda.empty_cache()
            for bk, bv in blobs.items():
                write_blob(f"{tname}.{bk}", kind, rows, cols, bv)

    header_bytes = json.dumps({"meta": keep_meta, "index": index}).encode("utf-8")
    with open(out_path, "wb") as out_f, open(tmp_data_path, "rb") as df:
        out_f.write(b"HPLM")
        out_f.write(struct.pack("<Q", len(header_bytes)))
        out_f.write(header_bytes)
        while True:
            chunk = df.read(16 * 1024 * 1024)
            if not chunk:
                break
            out_f.write(chunk)
    os.remove(tmp_data_path)

    out_mb = os.path.getsize(out_path) / (1024 ** 2)
    orig_mb = orig_bf16_bytes / (1024 ** 2)
    print(f"[CONVERT] {out_path}")
    print(f"  Arch={arch} | BF16 Equiv={orig_mb:.2f} MB -> .hpllm Compacto={out_mb:.2f} MB ({100*out_mb/orig_mb:.2f}%) in {time.time()-t0:.1f}s")


@torch.no_grad()
def test_compact_hpllm(hpllm_path: str, run_gen: bool = False):
    torch.cuda.empty_cache()
    t0 = time.time()
    with open(hpllm_path, "rb") as f:
        assert f.read(4) == b"HPLM"
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        data_start = f.tell()
        meta = hdr["meta"]
        idx_map = {e["name"]: e for e in hdr["index"]}

        def read_gpu(name, dtype_np):
            e = idx_map[name]
            f.seek(data_start + e["off"])
            return torch.from_numpy(np.frombuffer(f.read(e["len"]), dtype=dtype_np).copy()).cuda()

        # Load all compressed 2D weights to VRAM and test kernel integrity
        rvq_objs = []
        attn_objs = []
        seen = set()
        embd_cpu = None
        if "token_embd.weight" in idx_map:
            e = idx_map["token_embd.weight"]
            f.seek(data_start + e["off"])
            raw = np.frombuffer(f.read(e["len"]), dtype=np.uint8)
            if e["kind"] == "gguf_8":
                embd_cpu = dequant_q8_0_to_bf16_torch(raw, e["rows"], e["cols"]).cpu().pin_memory()
            elif e["kind"] == "gguf_14":
                embd_cpu = dequant_q6k_to_bf16_torch(raw, e["rows"], e["cols"]).cpu().pin_memory()
            else:
                embd_cpu = dequant_q4k_to_bf16_torch(raw, e["rows"], e["cols"]).cpu().pin_memory()
            torch.cuda.empty_cache()

        norms = {}
        for name, e in idx_map.items():
            if e["kind"] == "f32":
                norms[name] = read_gpu(name, np.float32)
            elif e["kind"] == "tiny_soa":
                base = name.rsplit(".", 1)[0]
                if base in seen:
                    continue
                seen.add(base)
                attn_objs.append((base, {
                    "rows": e["rows"], "cols": e["cols"],
                    "lut": read_gpu(f"{base}.lut", np.uint8),
                    "nibbles": read_gpu(f"{base}.nibbles", np.uint8),
                    "escapes": read_gpu(f"{base}.escapes", np.uint8),
                    "lows": read_gpu(f"{base}.lows", np.uint8),
                    "esc_offsets": read_gpu(f"{base}.esc_offsets", np.int32),
                }))
            elif e["kind"] == "rvq_local128_l2":
                base = name.rsplit(".", 1)[0]
                if base in seen:
                    continue
                seen.add(base)
                rvq_objs.append((base, {
                    "rows": e["rows"], "cols": e["cols"],
                    "sk": read_gpu(f"{base}.sk", np.uint16).view(torch.bfloat16).view(torch.int64),
                    "rblk": read_gpu(f"{base}.rblk", np.uint16).view(torch.bfloat16),
                    "t0": read_gpu(f"{base}.t0", np.int64),
                    "t1": read_gpu(f"{base}.t1", np.int64),
                    "i0": read_gpu(f"{base}.i0", np.uint8),
                    "i1": read_gpu(f"{base}.i1", np.uint8),
                }))

    torch.cuda.synchronize()
    free_b, _ = torch.cuda.mem_get_info()
    alloc_mb = torch.cuda.memory_allocated() / (1024 ** 2)
    print(f"[LOAD] {os.path.basename(hpllm_path)} loaded in {time.time()-t0:.2f}s | VRAM alloc={alloc_mb:.1f} MB | CUDA free={free_b/(1024**2):.1f} MB")

    # Basic kernel pass test on all loaded tensors via CUDAGraph
    max_cols = max([o["cols"] for _, o in attn_objs] + [o["cols"] for _, o in rvq_objs])
    max_rows = max([o["rows"] for _, o in attn_objs] + [o["rows"] for _, o in rvq_objs])
    x_bf16 = torch.randn(max_cols, device="cuda", dtype=torch.bfloat16) * 0.05
    x_rot = torch.empty(max_cols, device="cuda", dtype=torch.bfloat16)
    y_out = torch.empty(max_rows, device="cuda", dtype=torch.float32)

    def run_all_linears():
        for _, o in attn_objs:
            r, c = o["rows"], o["cols"]
            matvec_tiny_soa_fused_kernel[(r,)](o["nibbles"], o["escapes"], o["lows"], o["esc_offsets"], o["lut"], x_bf16[:c], y_out[:r], r, c, BLOCK_K=256)
        for _, o in rvq_objs:
            r, c = o["rows"], o["cols"]
            fwht128_bf16_kernel[(c // 128,)](x_bf16[:c], x_rot[:c])
            rvq_u64_sk_local128_bv128_evict_kernel[(r,)](o["i0"], o["t0"], o["i1"], o["t1"], o["rblk"], x_rot[:c].view(torch.int64), o["sk"], y_out[:r], r, c, BLOCK_V=128)

    ms_graph = bench_with_cudagraph(run_all_linears, iters=50)
    print(f"[KERNEL TEST] {len(attn_objs)} TinySoA + {len(rvq_objs)} RVQ-Compact layers | CUDAGraph pass={ms_graph:.2f} ms ({1000.0/ms_graph:.1f} max_tok/s linear-only)")

    if run_gen and meta["arch"] == "qwen2":
        # Full autoregressive generation test on Qwen2.5-3B Compacto!
        n_layers = meta["block_count"]
        dim, ffn_dim = meta["dim"], meta["ffn_dim"]
        n_heads, n_kv = meta["n_heads"], meta["n_kv"]
        head_dim = dim // n_heads
        eps, rope_base = meta["eps"], meta["rope_base"]

        attn_map = dict(attn_objs)
        rvq_map = dict(rvq_objs)
        out_obj = rvq_map.get("output.weight")
        # Qwen2.5-3B ties lm_head to token_embd if output.weight is absent
        lm_head_gpu = embd_cpu.cuda() if out_obj is None else None

        max_seq = 160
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
        gb = torch.empty(ffn_dim, device="cuda", dtype=torch.float32)
        ub = torch.empty(ffn_dim, device="cuda", dtype=torch.float32)
        db = torch.empty(dim, device="cuda", dtype=torch.float32)

        def r_attn(k, x1, o1):
            a = attn_map[k]
            matvec_tiny_soa_fused_kernel[(a["rows"],)](a["nibbles"], a["escapes"], a["lows"], a["esc_offsets"], a["lut"], x1, o1, a["rows"], a["cols"], BLOCK_K=256)

        def r_rvq(k, xr, o1):
            m = rvq_map[k]
            rvq_u64_sk_local128_bv128_evict_kernel[(m["rows"],)](m["i0"], m["t0"], m["i1"], m["t1"], m["rblk"], xr.view(torch.int64), m["sk"], o1, m["rows"], m["cols"], BLOCK_V=128)

        def step_fn(pos_t, mask):
            x = x_in
            cos = cos_tab.index_select(0, pos_t).view(1, 1, 1, head_dim)
            sin = sin_tab.index_select(0, pos_t).view(1, 1, 1, head_dim)
            for i in range(n_layers):
                p = f"blk.{i}"
                h = rms_norm(x, norms[f"{p}.attn_norm.weight"], eps)
                r_attn(f"{p}.attn_q.weight", h, qb)
                r_attn(f"{p}.attn_k.weight", h, kb)
                r_attn(f"{p}.attn_v.weight", h, vb)
                q = (qb.to(torch.bfloat16) + norms[f"{p}.attn_q.bias"].to(torch.bfloat16)).view(1, n_heads, 1, head_dim)
                k = (kb.to(torch.bfloat16) + norms[f"{p}.attn_k.bias"].to(torch.bfloat16)).view(1, n_kv, 1, head_dim)
                v = (vb.to(torch.bfloat16) + norms[f"{p}.attn_v.bias"].to(torch.bfloat16)).view(1, n_kv, 1, head_dim)
                q, k = apply_rope(q, k, cos, sin)
                k_cache[i].index_copy_(1, pos_t, k.view(n_kv, 1, head_dim))
                v_cache[i].index_copy_(1, pos_t, v.view(n_kv, 1, head_dim))
                kr = k_cache[i].repeat_interleave(n_heads // n_kv, dim=0).unsqueeze(0)
                vr = v_cache[i].repeat_interleave(n_heads // n_kv, dim=0).unsqueeze(0)
                ao = F.scaled_dot_product_attention(q, kr, vr, attn_mask=mask).view(dim)
                r_attn(f"{p}.attn_output.weight", ao, ob)
                x = x + ob.to(torch.bfloat16)

                h2 = rms_norm(x, norms[f"{p}.ffn_norm.weight"], eps)
                fwht128_bf16_kernel[(dim // 128,)](h2, x_rot_d)
                r_rvq(f"{p}.ffn_gate.weight", x_rot_d, gb)
                r_rvq(f"{p}.ffn_up.weight", x_rot_d, ub)
                fi = (F.silu(gb) * ub).to(torch.bfloat16)
                fwht128_bf16_kernel[(ffn_dim // 128,)](fi, x_rot_f)
                r_rvq(f"{p}.ffn_down.weight", x_rot_f, db)
                x = x + db.to(torch.bfloat16)

            x = rms_norm(x, norms["output_norm.weight"], eps)
            logits = torch.mv(lm_head_gpu, x)
            return torch.argmax(logits)

        pos_t = torch.tensor([0], device="cuda", dtype=torch.long)
        mask = torch.full((1, 1, 1, max_seq), float("-inf"), device="cuda", dtype=torch.bfloat16)
        x_in.copy_(embd_cpu[100]); mask[0, 0, 0, 0] = 0.0
        step_fn(pos_t, mask)
        torch.cuda.synchronize()

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                step_fn(pos_t, mask)
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_tok = step_fn(pos_t, mask)

        tok = GGUFBPE(meta["tokens"], meta["merges"])
        prompt_ids = tok.encode("<|im_start|>user\nWrite a short Python function for Fibonacci.<|im_end|>\n<|im_start|>assistant\n")
        k_cache.zero_(); v_cache.zero_(); mask.fill_(float("-inf"))
        for p, tid in enumerate(prompt_ids):
            x_in.copy_(embd_cpu[tid], non_blocking=True)
            pos_t.fill_(p); mask[0, 0, 0, p] = 0.0
            g.replay()
        torch.cuda.synchronize()

        gen_ids = [int(out_tok.item())]
        cur_p = len(prompt_ids)
        t1 = time.perf_counter()
        for _ in range(59):
            x_in.copy_(embd_cpu[gen_ids[-1]], non_blocking=True)
            pos_t.fill_(cur_p); mask[0, 0, 0, cur_p] = 0.0
            g.replay()
            gen_ids.append(int(out_tok.item()))
            cur_p += 1
        torch.cuda.synchronize()
        tps = 60.0 / (time.perf_counter() - t1)
        print(f"[E2E GEN] Speed (CUDAGraph): {tps:.2f} tok/s | Sample: {tok.decode(gen_ids).replace(chr(10), ' ')[:160]!r}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["qwen3b", "bonsai9b"], required=True)
    args = ap.parse_args()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if args.model == "qwen3b":
        out = os.path.join(base_dir, "qwen25_3b_q8_compacto.hpllm")
        convert_gguf_to_compact_hpllm(QWEN3B_Q8_BLOB, out)
        test_compact_hpllm(out, run_gen=True)
    else:
        out = os.path.join(base_dir, "bonsai_9b_q8_compacto.hpllm")
        convert_gguf_to_compact_hpllm(BONSAI9B_BLOB, out)
        test_compact_hpllm(out, run_gen=False)
