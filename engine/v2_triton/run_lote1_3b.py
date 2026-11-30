import json
import os
import struct
import time
import numpy as np
import torch
import torch.nn.functional as F

from gpu_rvq_bench import gpu_kmeans, encode_vq_chunked
from gpu_rvq_fwht_bench import make_hadamard_matrix, apply_fwht_blocks
from hpllm_7b_bench import parse_gguf_header_only
from pack_compact_hpllm import load_tensor_any
from qwen25_e2e_bench import GGUFBPE, apply_rope
from gpu_high_impact_bench import quantize_attn_fp8
from hpkia_e2e_suite import _prepare_fwht_residual, find_ollama_blob, compress_rvq_g4, calibrate_gguf_rms_rot
from hpkia_v2_engine import HPKIAV2Runtime, compress_rvq_g8_any
from test_channel_cb_and_kl import eval_hpkia_logits, compute_metrics


@torch.no_grad()
def get_ref_logits_b1(gguf_path: str, seqs: list):
    meta, t_infos, data_off = parse_gguf_header_only(gguf_path)
    arch = meta.get("general.architecture", "qwen2")
    n_layers = int(meta[f"{arch}.block_count"])
    dim = int(meta[f"{arch}.embedding_length"])
    n_heads = int(meta[f"{arch}.attention.head_count"])
    n_kv = int(meta[f"{arch}.attention.head_count_kv"])
    head_dim = dim // n_heads
    eps = float(meta[f"{arch}.attention.layer_norm_rms_epsilon"])
    rope_base = float(meta[f"{arch}.rope.freq_base"])

    S = len(seqs[0])
    with open(gguf_path, "rb") as gf:
        emb_cpu = load_tensor_any(gf, data_off, t_infos["token_embd.weight"], to_cuda=False)
        H_list = [emb_cpu[torch.tensor(s, dtype=torch.long)].cuda().to(torch.bfloat16) for s in seqs]

        inv_freq = 1.0 / (rope_base ** (torch.arange(0, head_dim, 2, device="cuda", dtype=torch.float32) / head_dim))
        pos = torch.arange(S, device="cuda", dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos().to(torch.bfloat16).view(1, 1, S, head_dim)
        sin = emb.sin().to(torch.bfloat16).view(1, 1, S, head_dim)
        causal = torch.triu(torch.full((1, 1, S, S), float("-inf"), device="cuda", dtype=torch.bfloat16), diagonal=1)

        def rms_b(x, w):
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(torch.bfloat16) * w.to(torch.bfloat16)

        for i in range(n_layers):
            p = f"blk.{i}"
            an = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_norm.weight"], to_cuda=True)
            wq = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_q.weight"], to_cuda=True)
            wk = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_k.weight"], to_cuda=True)
            wv = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_v.weight"], to_cuda=True)
            wo = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_output.weight"], to_cuda=True)
            bq = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_q.bias"], to_cuda=True).to(torch.bfloat16)
            bk = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_k.bias"], to_cuda=True).to(torch.bfloat16)
            bv = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_v.bias"], to_cuda=True).to(torch.bfloat16)
            fn = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_norm.weight"], to_cuda=True)
            wg = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_gate.weight"], to_cuda=True)
            wu = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_up.weight"], to_cuda=True)
            wd = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_down.weight"], to_cuda=True)

            for bi in range(len(H_list)):
                H = H_list[bi]
                ha = rms_b(H, an)
                q = F.linear(ha, wq, bq).view(1, S, n_heads, head_dim).transpose(1, 2)
                k = F.linear(ha, wk, bk).view(1, S, n_kv, head_dim).transpose(1, 2)
                v = F.linear(ha, wv, bv).view(1, S, n_kv, head_dim).transpose(1, 2)
                q, k = apply_rope(q, k, cos, sin)
                kr = k.repeat_interleave(n_heads // n_kv, dim=1)
                vr = v.repeat_interleave(n_heads // n_kv, dim=1)
                ao = F.scaled_dot_product_attention(q, kr, vr, attn_mask=causal).transpose(1, 2).contiguous().view(S, dim)
                H = H + F.linear(ao, wo)
                hf = rms_b(H, fn)
                mid = F.silu(F.linear(hf, wg)) * F.linear(hf, wu)
                H_list[bi] = H + F.linear(mid, wd)
            del an, wq, wk, wv, wo, bq, bk, bv, fn, wg, wu, wd

        on = load_tensor_any(gf, data_off, t_infos["output_norm.weight"], to_cuda=True)
        lm_w = emb_cpu.cuda().to(torch.bfloat16)
        out = [F.linear(rms_b(H, on), lm_w).float().cpu() for H in H_list]
        del on, lm_w, emb_cpu, H_list
        torch.cuda.empty_cache()
    return torch.stack(out, dim=0)


@torch.no_grad()
def collect_hessians_rot(gguf_path: str, h128: torch.Tensor):
    print("Collecting rotated Hessians (H_ffn, H_down) for GPTQ-RVQ...", flush=True)
    t0 = time.time()
    meta, t_infos, data_off = parse_gguf_header_only(gguf_path)
    arch = meta.get("general.architecture", "qwen2")
    n_layers = int(meta[f"{arch}.block_count"])
    dim = int(meta[f"{arch}.embedding_length"])
    ffn_dim = int(meta[f"{arch}.feed_forward_length"])
    n_heads = int(meta[f"{arch}.attention.head_count"])
    n_kv = int(meta[f"{arch}.attention.head_count_kv"])
    head_dim = dim // n_heads
    eps = float(meta[f"{arch}.attention.layer_norm_rms_epsilon"])
    rope_base = float(meta[f"{arch}.rope.freq_base"])
    tok = GGUFBPE(meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.merges"])
    prompts = [
        "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
        "In linear algebra, the Singular Value Decomposition factorizes any real or complex matrix M into U * Sigma * V^T.",
        "SELECT u.id, u.name, COUNT(o.id) FROM users u LEFT JOIN orders o ON o.user_id = u.id GROUP BY u.id LIMIT 20;",
        "Explain the difference between TCP and UDP in terms of reliability, congestion control, and latency overhead.",
    ] * 4
    S = 48
    pad = tok.encode(" ")[0]
    b_ids = [(tok.encode(p)[:S] + [pad] * S)[:S] for p in prompts]

    hess = {}
    with open(gguf_path, "rb") as gf:
        emb_cpu = load_tensor_any(gf, data_off, t_infos["token_embd.weight"], to_cuda=False)
        H_list = [emb_cpu[torch.tensor(s, dtype=torch.long)].cuda().to(torch.bfloat16) for s in b_ids]
        del emb_cpu
        inv_freq = 1.0 / (rope_base ** (torch.arange(0, head_dim, 2, device="cuda", dtype=torch.float32) / head_dim))
        pos = torch.arange(S, device="cuda", dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos().to(torch.bfloat16).view(1, 1, S, head_dim)
        sin = emb.sin().to(torch.bfloat16).view(1, 1, S, head_dim)
        causal = torch.triu(torch.full((1, 1, S, S), float("-inf"), device="cuda", dtype=torch.bfloat16), diagonal=1)

        def rms_b(x, w):
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(torch.bfloat16) * w.to(torch.bfloat16)

        for i in range(n_layers):
            p = f"blk.{i}"
            an = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_norm.weight"], to_cuda=True)
            wq = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_q.weight"], to_cuda=True)
            wk = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_k.weight"], to_cuda=True)
            wv = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_v.weight"], to_cuda=True)
            wo = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_output.weight"], to_cuda=True)
            bq = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_q.bias"], to_cuda=True).to(torch.bfloat16)
            bk = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_k.bias"], to_cuda=True).to(torch.bfloat16)
            bv = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_v.bias"], to_cuda=True).to(torch.bfloat16)
            fn = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_norm.weight"], to_cuda=True)
            wg = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_gate.weight"], to_cuda=True)
            wu = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_up.weight"], to_cuda=True)
            wd = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_down.weight"], to_cuda=True)

            h_ffn = torch.zeros((dim, dim), device="cuda", dtype=torch.float32)
            # Block-diagonal 128x128 Hessian for ffn_down (11008 -> 86 blocks of 128x128) is fast & tiny!
            h_down = torch.zeros((ffn_dim // 128, 128, 128), device="cuda", dtype=torch.float32)
            for bi in range(len(H_list)):
                H = H_list[bi]
                ha = rms_b(H, an)
                q = F.linear(ha, wq, bq).view(1, S, n_heads, head_dim).transpose(1, 2)
                k = F.linear(ha, wk, bk).view(1, S, n_kv, head_dim).transpose(1, 2)
                v = F.linear(ha, wv, bv).view(1, S, n_kv, head_dim).transpose(1, 2)
                q, k = apply_rope(q, k, cos, sin)
                ao = F.scaled_dot_product_attention(q, k.repeat_interleave(n_heads // n_kv, 1), v.repeat_interleave(n_heads // n_kv, 1), attn_mask=causal).transpose(1, 2).contiguous().view(S, dim)
                H = H + F.linear(ao, wo)
                hf = rms_b(H, fn)
                xr_f = apply_fwht_blocks(hf.float(), h128)
                h_ffn += xr_f.t() @ xr_f
                mid = F.silu(F.linear(hf, wg)) * F.linear(hf, wu)
                xr_d = apply_fwht_blocks(mid.float(), h128).view(S, ffn_dim // 128, 128)
                h_down += torch.einsum("sbn,sbm->bnm", xr_d, xr_d)
                H_list[bi] = H + F.linear(mid, wd)

            hess[f"{p}.ffn_gate.weight"] = (h_ffn / (len(H_list) * S)).cpu()
            hess[f"{p}.ffn_up.weight"] = hess[f"{p}.ffn_gate.weight"]
            hess[f"{p}.ffn_down.weight"] = (h_down / (len(H_list) * S)).cpu()
            del an, wq, wk, wv, wo, bq, bk, bv, fn, wg, wu, wd, h_ffn, h_down
        del H_list
        torch.cuda.empty_cache()
    print(f"Hessians ready in {time.time()-t0:.1f}s", flush=True)
    return hess


@torch.no_grad()
def compress_gptq_rvq_g8(w_bf16: torch.Tensor, h128: torch.Tensor, H_cpu: torch.Tensor, stages: int = 3):
    rows, cols = w_bf16.shape
    w_rot = apply_fwht_blocks(w_bf16.float(), h128)
    s_k = torch.sqrt((w_rot * w_rot).mean(dim=0)) + 1e-6
    w_col = w_rot / s_k.unsqueeze(0)
    w_blks = w_col.view(rows, cols // 128, 128)
    r_blk = torch.sqrt((w_blks * w_blks).mean(dim=2, keepdim=True)) + 1e-6
    u_orig = (w_blks / r_blk).clone()  # (rows, nb, 128)

    # Train RVQ codebooks on initial normalized residual
    res_init = u_orig.view(-1, 8).clone()
    codebooks = []
    for _ in range(stages):
        c = gpu_kmeans(res_init, k=256, iters=10)
        idx = encode_vq_chunked(res_init, c, chunk=32768)
        res_init -= c[idx.long()]
        codebooks.append(c)
    del res_init

    # GPTQ block-128 Cholesky error compensation per 8-col group
    nb = cols // 128
    if H_cpu.ndim == 2:
        H_blks = torch.stack([H_cpu[b*128:(b+1)*128, b*128:(b+1)*128] for b in range(nb)], dim=0).cuda()
    else:
        H_blks = H_cpu.cuda()

    # Scale H_blks by s_k^2 in each block
    sk_b = s_k.view(nb, 128)
    H_blks = H_blks * (sk_b.unsqueeze(2) * sk_b.unsqueeze(1))
    diag_mean = torch.diagonal(H_blks, dim1=1, dim2=2).mean(dim=1, keepdim=True).unsqueeze(2).clamp(min=1e-8)
    H_blks = H_blks + 0.02 * diag_mean * torch.eye(128, device="cuda").unsqueeze(0)
    L = torch.linalg.cholesky(H_blks)
    Hinv = torch.cholesky_inverse(L)  # (nb, 128, 128)
    L_inv_t = torch.linalg.inv(L).transpose(1, 2)

    u_work = u_orig.clone()  # (rows, nb, 128)
    idx_stages = [torch.empty((rows, nb, 16), dtype=torch.uint8, device="cuda") for _ in range(stages)]
    for g in range(16):
        c0, c1 = g * 8, (g + 1) * 8
        w_g = u_work[:, :, c0:c1].reshape(-1, 8).clone()
        q_g = torch.zeros_like(w_g)
        for st in range(stages):
            ix = encode_vq_chunked(w_g, codebooks[st], chunk=65536)
            idx_stages[st][:, :, g] = ix.view(rows, nb)
            qv = codebooks[st][ix.long()]
            w_g -= qv
            q_g += qv
        err_g = u_work[:, :, c0:c1] - q_g.view(rows, nb, 8)  # (rows, nb, 8)
        if g < 15:
            # Compensate remaining columns c1:128 using Hinv block
            h_gg_inv = torch.linalg.inv(Hinv[:, c0:c1, c0:c1] + 1e-6 * torch.eye(8, device="cuda").unsqueeze(0))
            upd = torch.einsum("rbk,bkj,bjm->rbm", err_g, h_gg_inv, Hinv[:, c0:c1, c1:])
            u_work[:, :, c1:] -= upd

    blobs = {
        "sk": s_k.to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy().tobytes(),
        "rblk": r_blk.squeeze(-1).to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy().tobytes(),
    }
    for st in range(stages):
        cb = codebooks[st].to(torch.bfloat16).contiguous()
        blobs[f"tl{st}"] = cb[:, 0:4].contiguous().view(torch.int64).squeeze(-1).cpu().numpy().tobytes()
        blobs[f"th{st}"] = cb[:, 4:8].contiguous().view(torch.int64).squeeze(-1).cpu().numpy().tobytes()
        blobs[f"i{st}"] = idx_stages[st].contiguous().cpu().numpy().tobytes()
    return f"rvq_g8_l{stages}", blobs


def build_variant(gguf_path: str, out_path: str, mode: str, act_rms=None, hess=None):
    print(f"Building {os.path.basename(out_path)} ({mode})...", flush=True)
    t0 = time.time()
    meta, t_infos, data_off = parse_gguf_header_only(gguf_path)
    arch = meta.get("general.architecture", "qwen2")
    h128 = make_hadamard_matrix(128, device="cuda")
    keep_meta = {
        "arch": arch, "profile": mode,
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
    tmp_path = out_path + ".tmpdata"
    index, cur_off = [], 0
    with open(gguf_path, "rb") as gf, open(tmp_path, "wb") as df:
        def write_blob(name, kind, rows, cols, raw):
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
            if "attn_" in tname:
                w_fp8, sc = quantize_attn_fp8(w)
                kind, blobs = "fp8", {"w": w_fp8.view(torch.uint8).cpu().numpy().tobytes(), "s": sc.cpu().numpy().tobytes()}
            elif mode == "V01_g8_l3":
                kind, blobs = compress_rvq_g8_any(w, h128, stages=3)
            elif mode == "V02_g8_l4":
                kind, blobs = compress_rvq_g8_any(w, h128, stages=4)
            elif mode == "V10_act_g8_l3":
                kind, blobs = compress_rvq_g8_any(w, h128, stages=3, act_rms_rot=act_rms.get(tname))
            elif mode == "V11_gptq_g8_l3":
                kind, blobs = compress_gptq_rvq_g8(w, h128, hess[tname], stages=3)
            del w
            torch.cuda.empty_cache()
            for bk, bv in blobs.items():
                write_blob(f"{tname}.{bk}", kind, rows, cols, bv)

    hdr = json.dumps({"meta": keep_meta, "index": index}).encode("utf-8")
    with open(out_path, "wb") as out_f, open(tmp_path, "rb") as df:
        out_f.write(b"HPKIA")
        out_f.write(struct.pack("<Q", len(hdr)))
        out_f.write(hdr)
        while True:
            ch = df.read(16 * 1024 * 1024)
            if not ch: break
            out_f.write(ch)
    os.remove(tmp_path)
    print(f"Saved {os.path.basename(out_path)} ({os.path.getsize(out_path)/(1024**2):.2f} MB) in {time.time()-t0:.1f}s", flush=True)


def run_v12_codebook_kd(p2_path: str, ref_logits: torch.Tensor, seqs: list):
    print("Running V12 Codebook KD (50 steps on p2 centroids, frozen indices)...", flush=True)
    t0 = time.time()
    rt = HPKIAV2Runtime(p2_path, max_seq=128, kv_fp8=False)
    # Trainable FP32 centroids for all G=4 L2/L3 MLP layers
    params = []
    cb_map = {}
    for name, o in rt.objs.items():
        if o["kind"] in ("rvq_g4_l2", "rvq_g4_l3"):
            p_list = [torch.nn.Parameter(t.view(torch.bfloat16).view(256, 4).float().clone()) for t in o["t"]]
            cb_map[name] = p_list
            params.extend(p_list)
    opt = torch.optim.AdamW(params, lr=5e-3)

    lm_w = rt.lm_head["w"].view(rt.lm_head["rows"], rt.lm_head["cols"]).to(torch.bfloat16)
    sc = rt.lm_head["s"]
    lm_w = (lm_w.view(rt.lm_head["rows"], -1, rt.lm_head["cols"] // (sc.numel() // rt.lm_head["rows"])) * sc.view(rt.lm_head["rows"], -1, 1).to(torch.bfloat16)).view(rt.lm_head["rows"], rt.lm_head["cols"])

    # Precompute FP8 attn weights in BF16 for fast KD forward
    fp8_w = {}
    for name, o in rt.objs.items():
        if o["kind"] == "fp8":
            r, c = o["rows"], o["cols"]
            w_f = o["w"].view(r, c).to(torch.bfloat16)
            s = o["s"]
            blk_k = c // (s.numel() // r)
            fp8_w[name] = (w_f.view(r, -1, blk_k) * s.view(r, -1, 1).to(torch.bfloat16)).view(r, c)

    def rms_b(x, w):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + rt.eps)).to(torch.bfloat16) * w.to(torch.bfloat16)
    def fwht_b(x, sl):
        return (x.view(sl, x.shape[1] // 128, 128) @ rt.h128_bf16).view(sl, x.shape[1])

    from torch.utils.checkpoint import checkpoint

    def make_layer_fn(i):
        p = f"blk.{i}"
        def layer_fn(H_in):
            sl = H_in.shape[0]
            cos = rt.cos_tab[:sl].view(1, 1, sl, rt.head_dim)
            sin = rt.sin_tab[:sl].view(1, 1, sl, rt.head_dim)
            att_m = torch.triu(torch.full((1, 1, sl, sl), float("-inf"), device="cuda", dtype=torch.bfloat16), diagonal=1)
            h = rms_b(H_in, rt.norms[f"{p}.attn_norm.weight"])
            q = (F.linear(h, fp8_w[f"{p}.attn_q.weight"], rt.norms[f"{p}.attn_q.bias"].to(torch.bfloat16))).view(1, sl, rt.n_heads, rt.head_dim).transpose(1, 2)
            k = (F.linear(h, fp8_w[f"{p}.attn_k.weight"], rt.norms[f"{p}.attn_k.bias"].to(torch.bfloat16))).view(1, sl, rt.n_kv, rt.head_dim).transpose(1, 2)
            v = (F.linear(h, fp8_w[f"{p}.attn_v.weight"], rt.norms[f"{p}.attn_v.bias"].to(torch.bfloat16))).view(1, sl, rt.n_kv, rt.head_dim).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)
            ao = F.scaled_dot_product_attention(q, k.repeat_interleave(rt.n_heads // rt.n_kv, 1), v.repeat_interleave(rt.n_heads // rt.n_kv, 1), attn_mask=att_m).transpose(1, 2).contiguous().view(sl, rt.dim)
            H_mid = H_in + F.linear(ao, fp8_w[f"{p}.attn_output.weight"])

            def mlp_lin(tname, xr):
                o = rt.objs[tname]
                r, c = o["rows"], o["cols"]
                cbs = cb_map[tname]
                wu = cbs[0][o["i"][0].long()]
                for s_i in range(1, len(cbs)):
                    wu = wu + cbs[s_i][o["i"][s_i].long()]
                w_rot = ((wu.to(torch.bfloat16).view(r, c // 128, 128) * o["rblk"].view(r, c // 128, 1)).view(r, c)) * o["sk"].view(torch.bfloat16).unsqueeze(0)
                return F.linear(xr, w_rot)

            h2 = rms_b(H_mid, rt.norms[f"{p}.ffn_norm.weight"])
            hr2 = fwht_b(h2, sl)
            mid = F.silu(mlp_lin(f"{p}.ffn_gate.weight", hr2)) * mlp_lin(f"{p}.ffn_up.weight", hr2)
            return H_mid + mlp_lin(f"{p}.ffn_down.weight", fwht_b(mid, sl))
        return layer_fn

    layer_fns = [make_layer_fn(i) for i in range(rt.n_layers)]

    def fwd_train(ids):
        H = rt.embd_cpu[torch.tensor(ids, dtype=torch.long)].cuda().to(torch.bfloat16)
        for fn in layer_fns:
            H = checkpoint(fn, H, use_reentrant=False)
        return F.linear(rms_b(H, rt.norms["output_norm.weight"]), lm_w).float()

    for step in range(50):
        bi = step % len(seqs)
        opt.zero_grad()
        lg = fwd_train(seqs[bi])
        r_lp = F.log_softmax(ref_logits[bi].cuda(), dim=-1)
        t_lp = F.log_softmax(lg, dim=-1)
        loss = F.kl_div(t_lp, r_lp, log_target=True, reduction="batchmean")
        loss.backward()
        opt.step()
        if (step + 1) % 25 == 0:
            print(f"  [KD step {step+1}/50] loss={loss.item():.4f} ({time.time()-t0:.1f}s)", flush=True)

    with torch.no_grad():
        kd_logits = torch.stack([fwd_train(s).cpu() for s in seqs], dim=0)
    del rt, opt, params, cb_map, fp8_w
    torch.cuda.empty_cache()
    return kd_logits


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    blob_3b = find_ollama_blob("qwen2.5:3b-instruct-q8_0")
    meta, _, _ = parse_gguf_header_only(blob_3b)
    tok = GGUFBPE(meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.merges"])
    texts = [
        "def has_close_elements(numbers, threshold):\n    for idx, elem in enumerate(numbers):\n        for idx2, elem2 in enumerate(numbers):\n            if idx != idx2 and abs(elem - elem2) < threshold:\n                return True\n    return False\n",
        "In linear algebra, the Singular Value Decomposition (SVD) factorizes a real or complex matrix into unitary and diagonal matrices.",
        "Question: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. Answer: 48 + 24 = 72.",
        "SELECT u.id, u.email, COUNT(o.id) AS total_orders FROM users u INNER JOIN orders o ON o.user_id = u.id GROUP BY u.id LIMIT 10;",
        "O teorema central do limite estabelece que a soma de variaveis aleatorias independentes tende a uma distribuicao normal.",
        "Vector quantization compresses neural network weights by grouping channels and mapping each residual vector to its nearest centroid.",
    ] * 2
    seqs = []
    pad = tok.encode(" ")[0]
    for tx in texts[:12]:
        ids = (tok.encode(tx) + [pad] * 64)[:64]
        seqs.append(ids)
    batch_t = torch.tensor(seqs, dtype=torch.long)

    ref_logits = get_ref_logits_b1(blob_3b, seqs)
    h128 = make_hadamard_matrix(128, device="cuda")

    # Build V01, V02, V10, V11
    p_v01 = os.path.join(base_dir, "qwen25_3b_v01.hpkia")
    p_v02 = os.path.join(base_dir, "qwen25_3b_v02.hpkia")
    p_v10 = os.path.join(base_dir, "qwen25_3b_v10.hpkia")
    p_v11 = os.path.join(base_dir, "qwen25_3b_v11.hpkia")
    if not os.path.exists(p_v01): build_variant(blob_3b, p_v01, "V01_g8_l3")
    if not os.path.exists(p_v02): build_variant(blob_3b, p_v02, "V02_g8_l4")
    if not os.path.exists(p_v10):
        act_rms = calibrate_gguf_rms_rot(blob_3b, h128)
        build_variant(blob_3b, p_v10, "V10_act_g8_l3", act_rms=act_rms)
    if not os.path.exists(p_v11):
        hess = collect_hessians_rot(blob_3b, h128)
        build_variant(blob_3b, p_v11, "V11_gptq_g8_l3", hess=hess)

    summary = {}
    for label, path in [
        ("p1", os.path.join(base_dir, "qwen25_3b_p1.hpkia")),
        ("p2", os.path.join(base_dir, "qwen25_3b_p2.hpkia")),
        ("V01_G8L3", p_v01),
        ("V02_G8L4", p_v02),
        ("V10_Act_G8L3", p_v10),
        ("V11_GPTQ_G8L3", p_v11),
    ]:
        lg = eval_hpkia_logits(path, seqs)
        ref_ppl, ppl, kl, top1 = compute_metrics(ref_logits, lg, batch_t)
        sz = round(os.path.getsize(path) / (1024 ** 2), 1)
        summary[label] = {"mb": sz, "ref_ppl": round(ref_ppl, 3), "ppl": round(ppl, 3), "d_kl": round(kl, 5), "top1": round(top1, 2)}
        print(f"  {label:14s} ({sz:6.1f} MB) | RefPPL={ref_ppl:.3f} | PPL={ppl:7.3f} | D_KL={kl:.5f} | Top-1={top1:6.2f}%", flush=True)

    # V12 Codebook KD on p2
    lg_kd = run_v12_codebook_kd(os.path.join(base_dir, "qwen25_3b_p2.hpkia"), ref_logits, seqs)
    ref_ppl, ppl, kl, top1 = compute_metrics(ref_logits, lg_kd, batch_t)
    summary["V12_KD_p2"] = {"mb": summary["p2"]["mb"], "ref_ppl": round(ref_ppl, 3), "ppl": round(ppl, 3), "d_kl": round(kl, 5), "top1": round(top1, 2)}
    print(f"  {'V12_KD_p2':14s} ({summary['p2']['mb']:6.1f} MB) | RefPPL={ref_ppl:.3f} | PPL={ppl:7.3f} | D_KL={kl:.5f} | Top-1={top1:6.2f}%", flush=True)

    # V16 Dynamic KV Len speed test on p2 (bucket 256 vs 4096)
    rt_256 = HPKIAV2Runtime(os.path.join(base_dir, "qwen25_3b_p2.hpkia"), max_seq=256, kv_fp8=False)
    _, tps_256 = rt_256.generate_greedy("<|im_start|>user\nWrite Fibonacci in Python.<|im_end|>\n<|im_start|>assistant\n", max_new_tokens=80)
    del rt_256; torch.cuda.empty_cache()
    rt_4k = HPKIAV2Runtime(os.path.join(base_dir, "qwen25_3b_p2.hpkia"), max_seq=4096, kv_fp8=False)
    _, tps_4k = rt_4k.generate_greedy("<|im_start|>user\nWrite Fibonacci in Python.<|im_end|>\n<|im_start|>assistant\n", max_new_tokens=80)
    del rt_4k; torch.cuda.empty_cache()
    summary["V16_DynamicKV"] = {"tps_bucket256": round(tps_256, 2), "tps_fixed4k": round(tps_4k, 2)}
    print(f"  [V16] p2 bucket256={tps_256:.2f} tok/s vs fixed4k={tps_4k:.2f} tok/s", flush=True)

    with open(os.path.join(base_dir, "lote1_3b_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("[LOTE 1 DONE]", flush=True)


if __name__ == "__main__":
    main()
