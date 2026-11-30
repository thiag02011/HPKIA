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
import triton
import triton.language as tl

from gpu_fused_bench import dequant_q4k_to_bf16_torch
from gpu_rvq_bench import gpu_kmeans, encode_vq_chunked
from gpu_rvq_fwht_bench import make_hadamard_matrix
from gpu_cudagraph_fwht_bench import fwht128_bf16_kernel
from gpu_compact_opt_bench import rvq_u64_sk_local128_bv128_evict_kernel
from gpu_high_impact_bench import (
    fp8_attn_matvec_kernel,
    rvq_u64_sk_local128_l3_bv128_kernel,
    rvq_fused_gate_up_silu_l2_kernel,
    quantize_attn_fp8,
)
from gpu_3profiles_bench import rvq_fused_gate_up_silu_l3_kernel
from qwen25_e2e_bench import GGUFBPE, dequant_q6k_to_bf16_torch, rms_norm, apply_rope
from hpllm_7b_bench import parse_gguf_header_only
from pack_compact_hpllm import load_tensor_any, dequant_q8_0_to_bf16_torch
from bench_frente_a_sweep import rvq_g8_multirow_kernel
from hpkia_e2e_suite import (
    _prepare_fwht_residual,
    compress_rvq_g4,
    gpu_kmeans_weighted,
    encode_vq_weighted_chunked,
    calibrate_gguf_rms_rot,
)
from bench_5_opts import (
    rvq_g8_packed_v2_kernel,
    rvq_g8_fused_gate_up_silu_kernel,
    fused_rmsnorm_fwht128_kernel,
    rvq_g8_dequant_bf16_kernel,
)


@triton.jit
def rvq_g8_dequant_bf16_any_kernel(
    packed_ptr,
    tl0_ptr, th0_ptr, tl1_ptr, th1_ptr, tl2_ptr, th2_ptr, tl3_ptr, th3_ptr,
    rblk_ptr, sk_ptr, out_bf16_ptr,
    N, K,
    STAGES: tl.constexpr,
    BLOCK_V8: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    num_v8 = K // 8
    vo = pid_k * BLOCK_V8 + tl.arange(0, BLOCK_V8)
    mask = vo < num_v8

    pk = tl.load(packed_ptr + pid_n * num_v8 + vo, mask=mask, other=0, eviction_policy="evict_first").to(tl.uint32)
    idx0 = pk & 0xFF
    w_lo = tl.load(tl0_ptr + idx0, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
    w_hi = tl.load(th0_ptr + idx0, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
    w0 = (w_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    w1 = ((w_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    w2 = ((w_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    w3 = ((w_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    w4 = (w_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    w5 = ((w_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    w6 = ((w_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    w7 = ((w_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

    if STAGES >= 2:
        idx1 = (pk >> 8) & 0xFF
        w_lo = tl.load(tl1_ptr + idx1, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        w_hi = tl.load(th1_ptr + idx1, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        w0 += (w_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w1 += ((w_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w2 += ((w_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w3 += ((w_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w4 += (w_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w5 += ((w_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w6 += ((w_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w7 += ((w_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

    if STAGES >= 3:
        idx2 = (pk >> 16) & 0xFF
        w_lo = tl.load(tl2_ptr + idx2, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        w_hi = tl.load(th2_ptr + idx2, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        w0 += (w_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w1 += ((w_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w2 += ((w_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w3 += ((w_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w4 += (w_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w5 += ((w_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w6 += ((w_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w7 += ((w_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

    if STAGES >= 4:
        idx3 = (pk >> 24) & 0xFF
        w_lo = tl.load(tl3_ptr + idx3, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        w_hi = tl.load(th3_ptr + idx3, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
        w0 += (w_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w1 += ((w_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w2 += ((w_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w3 += ((w_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w4 += (w_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w5 += ((w_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w6 += ((w_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w7 += ((w_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

    rb = tl.load(rblk_ptr + pid_n * (K // 128) + (vo // 16), mask=mask, other=0.0).to(tl.float32)
    vo_lo = vo * 2
    vo_hi = vo * 2 + 1
    s_lo = tl.load(sk_ptr + vo_lo, mask=mask, other=0).to(tl.uint64)
    s_hi = tl.load(sk_ptr + vo_hi, mask=mask, other=0).to(tl.uint64)

    o0 = (w0 * rb * (s_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64)
    o1 = (w1 * rb * ((s_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64)
    o2 = (w2 * rb * ((s_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64)
    o3 = (w3 * rb * ((s_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64)
    o4 = (w4 * rb * (s_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64)
    o5 = (w5 * rb * ((s_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64)
    o6 = (w6 * rb * ((s_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64)
    o7 = (w7 * rb * ((s_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64)

    out_i64 = out_bf16_ptr.to(tl.pointer_type(tl.int64))
    base_i64 = pid_n * (K // 4)
    tl.store(out_i64 + base_i64 + vo_lo, (o0 | (o1 << 16) | (o2 << 32) | (o3 << 48)).to(tl.int64), mask=mask)
    tl.store(out_i64 + base_i64 + vo_hi, (o4 | (o5 << 16) | (o6 << 32) | (o7 << 48)).to(tl.int64), mask=mask)


@torch.no_grad()
def compress_rvq_g8_any(w_bf16: torch.Tensor, h128: torch.Tensor, stages: int = 3, act_rms_rot: torch.Tensor = None):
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


def convert_to_hpkia_v2(gguf_path: str, out_path: str, profile: str):
    print(f"Converting {gguf_path} -> {out_path} (profile={profile})...", flush=True)
    t0 = time.time()
    meta, t_infos, data_off = parse_gguf_header_only(gguf_path)
    arch = meta.get("general.architecture", "qwen2")
    h128 = make_hadamard_matrix(128, device="cuda")

    keep_meta = {
        "arch": arch, "profile": profile,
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

    act_rms = calibrate_gguf_rms_rot(gguf_path, h128) if profile in ("p3b", "p3b_plus", "p3c") else {}
    tmp_path = out_path + ".tmpdata"
    index, cur_off, n_layers = [], 0, keep_meta["block_count"]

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
            is_down = tname.endswith(".ffn_down.weight")

            if is_out:
                if profile in ("p3b_plus", "p3c"):
                    kind, blobs = compress_rvq_g8_any(w, h128, stages=4, act_rms_rot=act_rms.get(tname))
                elif profile in ("p3a", "p3b"):
                    kind, blobs = compress_rvq_g8_any(w, h128, stages=(3 if profile == "p3a" else 2), act_rms_rot=act_rms.get(tname))
                else:
                    kind, blobs = compress_rvq_g4(w, h128, stages=3)
            elif is_attn:
                if profile in ("p1", "p3a", "p3b", "p3b_plus", "p3c"):
                    kind, blobs = compress_rvq_g4(w, h128, stages=3)
                else:
                    w_fp8, sc = quantize_attn_fp8(w)
                    kind, blobs = "fp8", {"w": w_fp8.view(torch.uint8).cpu().numpy().tobytes(), "s": sc.cpu().numpy().tobytes()}
            else:
                if profile == "p3c":
                    st_g8 = 4 if is_blk0 else (3 if is_down else 2)
                    kind, blobs = compress_rvq_g8_any(w, h128, stages=st_g8, act_rms_rot=act_rms.get(tname))
                elif profile == "p3b_plus":
                    st_g8 = 4 if is_blk0 else 2
                    kind, blobs = compress_rvq_g8_any(w, h128, stages=st_g8, act_rms_rot=act_rms.get(tname))
                elif profile in ("p3a", "p3b"):
                    st_g8 = 3 if profile == "p3a" else 2
                    kind, blobs = compress_rvq_g8_any(w, h128, stages=st_g8, act_rms_rot=act_rms.get(tname))
                else:
                    kind, blobs = compress_rvq_g4(w, h128, stages=(3 if is_blk0 else 2))

            del w
            torch.cuda.empty_cache()
            for bk, bv in blobs.items():
                write_blob(f"{tname}.{bk}", kind, rows, cols, bv)

            if is_down:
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


class HPKIAV2Runtime:
    @torch.no_grad()
    def __init__(self, hpkia_path: str, max_seq: int = 4096, kv_fp8: bool = True):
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
            max_elems = 0
            for name, e in idx_map.items():
                if e["kind"] == "f32":
                    norms[name] = r_gpu(name, np.float32)
                elif e["kind"] == "fp8":
                    base = name.rsplit(".", 1)[0]
                    if base in seen: continue
                    seen.add(base)
                    max_elems = max(max_elems, e["rows"] * e["cols"])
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
                    max_elems = max(max_elems, e["rows"] * e["cols"])
                    objs[base] = {
                        "kind": e["kind"], "rows": e["rows"], "cols": e["cols"],
                        "sk": r_gpu(f"{base}.sk", np.uint16).view(torch.bfloat16).view(torch.int64),
                        "rblk": r_gpu(f"{base}.rblk", np.uint16).view(torch.bfloat16),
                        "t": [r_gpu(f"{base}.t{i}", np.int64) for i in range(st)],
                        "i": [r_gpu(f"{base}.i{i}", np.uint8) for i in range(st)],
                    }
                elif e["kind"] in ("rvq_g8_l2", "rvq_g8_l3", "rvq_g8_l4"):
                    base = name.rsplit(".", 1)[0]
                    if base in seen: continue
                    seen.add(base)
                    st = int(e["kind"][-1])
                    if base != "output.weight":
                        max_elems = max(max_elems, e["rows"] * e["cols"])
                    # Opt 1: Pack stage indices into uint32 (L3/L4) or uint16 (L2) on GPU
                    idxs = [r_gpu(f"{base}.i{i}", np.uint8) for i in range(st)]
                    pk = idxs[0].to(torch.int32)
                    for s_i in range(1, st):
                        pk = pk | (idxs[s_i].to(torch.int32) << (8 * s_i))
                    if st <= 2:
                        pk = pk.to(torch.uint16)
                    del idxs
                    tl_list = [r_gpu(f"{base}.tl{i}", np.int64) for i in range(st)]
                    th_list = [r_gpu(f"{base}.th{i}", np.int64) for i in range(st)]
                    while len(tl_list) < 4:
                        tl_list.append(tl_list[0]); th_list.append(th_list[0])
                    objs[base] = {
                        "kind": e["kind"], "stages": st, "rows": e["rows"], "cols": e["cols"],
                        "sk": r_gpu(f"{base}.sk", np.uint16).view(torch.bfloat16).view(torch.int64),
                        "rblk": r_gpu(f"{base}.rblk", np.uint16).view(torch.bfloat16),
                        "pk": pk, "tl": tl_list, "th": th_list,
                    }

        if "output.weight" not in objs:
            lm_w, lm_s = quantize_attn_fp8(embd_cpu.cuda())
            lm_head = {"kind": "fp8", "rows": emb_e["rows"], "cols": emb_e["cols"], "w": lm_w, "s": lm_s}
            torch.cuda.empty_cache()
        else:
            lm_head = objs["output.weight"]

        # Track max_cols for optional Chunk512 scratchpad after KV-cache allocation
        max_cols = max((o["cols"] for o in objs.values()), default=0)
        self.max_elems = max_elems
        self.max_cols = max_cols
        self.embd_cpu = embd_cpu
        self.tok = GGUFBPE(meta["tokens"], meta["merges"])
        self.eos_ids = {self.tok.encode("<|im_end|>")[0], self.tok.encode("<|endoftext|>")[0]}
        self.max_seq = max_seq
        self.kv_fp8 = kv_fp8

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

        kv_dt = torch.float8_e4m3fn if kv_fp8 else torch.bfloat16
        self.k_cache = torch.zeros((n_layers, n_kv, max_seq, head_dim), device="cuda", dtype=kv_dt)
        self.v_cache = torch.zeros((n_layers, n_kv, max_seq, head_dim), device="cuda", dtype=kv_dt)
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
            else:
                bn = 16 if o["stages"] <= 2 else 8
                rvq_g8_multirow_kernel[(triton.cdiv(r, bn),)](o["pk"], o["tl"][0], o["th"][0], o["tl"][1], o["th"][1], o["tl"][2], o["th"][2], o["tl"][3], o["th"][3], o["rblk"], xr1.view(torch.int64), o["sk"], out_f32, r, c, STAGES=o["stages"], BLOCK_N=bn, BLOCK_V8=64)

        attn_needs_fwht = (objs["blk.0.attn_q.weight"]["kind"] != "fp8")
        bdim_d = triton.next_power_of_2(dim)
        bdim_f = triton.next_power_of_2(ffn_dim)

        def decode_step(pos_t, mask):
            x = self.x_in
            cos = cos_tab.index_select(0, pos_t).view(1, 1, 1, head_dim)
            sin = sin_tab.index_select(0, pos_t).view(1, 1, 1, head_dim)
            for i in range(n_layers):
                p = f"blk.{i}"
                if attn_needs_fwht:
                    # Opt 3: Fused RMSNorm + FWHT128 (zero intermediate VRAM write)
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
                q, k = apply_rope(q, k, cos, sin)
                if kv_fp8:
                    self.k_cache[i].view(torch.uint8).index_copy_(1, pos_t, k.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).view(n_kv, 1, head_dim))
                    self.v_cache[i].view(torch.uint8).index_copy_(1, pos_t, v.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).view(n_kv, 1, head_dim))
                    kr = self.k_cache[i].to(torch.bfloat16).repeat_interleave(n_heads // n_kv, dim=0).unsqueeze(0)
                    vr = self.v_cache[i].to(torch.bfloat16).repeat_interleave(n_heads // n_kv, dim=0).unsqueeze(0)
                else:
                    self.k_cache[i].index_copy_(1, pos_t, k.view(n_kv, 1, head_dim))
                    self.v_cache[i].index_copy_(1, pos_t, v.view(n_kv, 1, head_dim))
                    kr = self.k_cache[i].repeat_interleave(n_heads // n_kv, dim=0).unsqueeze(0)
                    vr = self.v_cache[i].repeat_interleave(n_heads // n_kv, dim=0).unsqueeze(0)
                ao = F.scaled_dot_product_attention(q, kr, vr, attn_mask=mask).view(dim)
                if attn_needs_fwht:
                    fwht128_bf16_kernel[(dim // 128,)](ao, x_rot_d)
                run_lin(objs[f"{p}.attn_output.weight"], ao, x_rot_d, ob)
                x = x + ob.to(torch.bfloat16)

                # Opt 3: Fused RMSNorm + FWHT128 for MLP input
                fused_rmsnorm_fwht128_kernel[(1,)](x, norms[f"{p}.ffn_norm.weight"], x_rot_d, eps, dim, bdim_d)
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

        self.norms, self.objs, self.lm_head = norms, objs, lm_head
        self.n_layers, self.dim, self.n_heads, self.n_kv = n_layers, dim, n_heads, n_kv
        self.head_dim, self.eps = head_dim, eps
        self.cos_tab, self.sin_tab = cos_tab, sin_tab
        # Auto-select Full vs Chunk512 scratchpad based on remaining VRAM after weights + KV-cache
        free_mb_pre = torch.cuda.mem_get_info()[0] / (1024 ** 2)
        if free_mb_pre >= 400.0:
            self.dequant_chunk_n = 0
            self.w_scratch = torch.empty(self.max_elems, device="cuda", dtype=torch.bfloat16)
            prefill_mode = "Full"
        else:
            self.dequant_chunk_n = 512
            self.w_scratch = torch.empty(512 * self.max_cols, device="cuda", dtype=torch.bfloat16)
            prefill_mode = "Chunk512"

        self.attn_needs_fwht = attn_needs_fwht
        self.h128_bf16 = make_hadamard_matrix(128, device="cuda").to(torch.bfloat16)
        self.run_lin, self.x_rot_d, self.logits_buf = run_lin, x_rot_d, logits_buf
        free_b, _ = torch.cuda.mem_get_info()
        print(f"HPKIA v2 ready ({os.path.basename(hpkia_path)}) in {time.time()-t0:.1f}s | prefill={prefill_mode} ({self.w_scratch.numel()*2/(1024**2):.1f} MB) | CUDA free={free_b/(1024**2):.0f} MB", flush=True)

    @torch.no_grad()
    def _prefill_lin(self, o, x_bf16: torch.Tensor, xr_bf16: torch.Tensor) -> torch.Tensor:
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
        # Opt 5: Fast Triton dequant into reusable scratch buffer + cuBLAS F.linear (Full or Chunk512)
        if self.dequant_chunk_n > 0 and r > self.dequant_chunk_n:
            out = torch.empty((xr_bf16.shape[0], r), device="cuda", dtype=torch.bfloat16)
            v8, rbc = c // 8, c // 128
            for n0 in range(0, r, self.dequant_chunk_n):
                cur_n = min(self.dequant_chunk_n, r - n0)
                w_buf = self.w_scratch[:cur_n * c].view(cur_n, c)
                rvq_g8_dequant_bf16_any_kernel[(cur_n, triton.cdiv(v8, 64))](
                    o["pk"][n0 * v8:], o["tl"][0], o["th"][0], o["tl"][1], o["th"][1], o["tl"][2], o["th"][2], o["tl"][3], o["th"][3],
                    o["rblk"][n0 * rbc:], o["sk"], w_buf, cur_n, c, STAGES=o["stages"], BLOCK_V8=64
                )
                out[:, n0:n0 + cur_n] = F.linear(xr_bf16, w_buf)
            return out
        w_buf = self.w_scratch[:r * c].view(r, c)
        rvq_g8_dequant_bf16_any_kernel[(r, triton.cdiv(c // 8, 64))](
            o["pk"], o["tl"][0], o["th"][0], o["tl"][1], o["th"][1], o["tl"][2], o["th"][2], o["tl"][3], o["th"][3],
            o["rblk"], o["sk"], w_buf, r, c, STAGES=o["stages"], BLOCK_V8=64
        )
        return F.linear(xr_bf16, w_buf)

    @torch.no_grad()
    def prefill_chunked(self, ids, start_pos: int = 0, chunk_size: int = 2048):
        if start_pos == 0:
            self.mask.fill_(float("-inf"))
        total_n = len(ids)
        last_logits = None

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
            att_m = torch.zeros((1, 1, sl, p1), device="cuda", dtype=torch.bfloat16)
            if sl > 1:
                att_m[0, 0, :, p0:p1] = torch.triu(torch.full((sl, sl), float("-inf"), device="cuda", dtype=torch.bfloat16), diagonal=1)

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
                q, k = apply_rope(q, k, cos, sin)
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
                ao = F.scaled_dot_product_attention(q, kr, vr, attn_mask=att_m).transpose(1, 2).contiguous().view(sl, self.dim)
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
    def generate_greedy(self, prompt_text: str, max_new_tokens: int = 160, stop_strs=None):
        ids = self.tok.encode(prompt_text)
        if len(ids) >= self.max_seq - max_new_tokens - 8:
            ids = ids[-(self.max_seq - max_new_tokens - 8):]
        last_logits = self.prefill_chunked(ids, start_pos=0, chunk_size=2048)
        gen = [int(torch.argmax(last_logits).item())]
        cur_p = len(ids)
        t_dec0 = time.perf_counter()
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
        dt = time.perf_counter() - t_dec0
        tps = (len(gen) - 1) / max(dt, 1e-6) if len(gen) > 1 else 0.0
        if gen and gen[-1] in self.eos_ids:
            gen = gen[:-1]
        out = self.tok.decode(gen)
        if stop_strs:
            for s in stop_strs:
                if s in out:
                    out = out.split(s, 1)[0]
        return out, tps
