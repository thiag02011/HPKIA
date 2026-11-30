import argparse
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from hpllm_7b_bench import parse_gguf_header_only
from qwen25_e2e_bench import GGUFBPE, apply_rope
from pack_compact_hpllm import load_tensor_any
from hpkia_v2_engine import HPKIAV2Runtime
from run_v11_v12_v16_3b import save_kd_hpkia_g8

DEFAULT_14B_BLOB = r"K:\Programas\Modelos\blobs\sha256-2049f5674b1e92b4464e5729975c9689fcfbf0b0e4443ccf10b5339f370f9a54"
DEFAULT_14B_SRC = r"d:\Projects\Hiper compressor\main llm compressor\qwen25_14b_p3b_plus.hpkia"
DEFAULT_14B_OUT = r"d:\Projects\Hiper compressor\main llm compressor\qwen25_14b_p3b_plus_kd100.hpkia"
DEFAULT_REF_CACHE = r"C:\Users\TK\.gemini\antigravity\brain\95af0d2d-ec3b-42d5-90f9-b4a742e7ad83\scratch\14b_kd_ref_16x96.pt"


def build_14b_kd_sequences(tok: GGUFBPE):
    texts = [
        # Code
        "<|im_start|>user\nWrite a Python function to implement quicksort.<|im_end|>\n<|im_start|>assistant\n```python\ndef quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)\n```",
        "<|im_start|>user\nImplement an LRU cache in Python.<|im_end|>\n<|im_start|>assistant\n```python\nclass LRUCache:\n    def __init__(self, capacity: int):\n        self.cap = capacity\n        self.cache = {}\n    def get(self, key: int) -> int:\n        if key not in self.cache:\n            return -1\n        val = self.cache.pop(key)\n        self.cache[key] = val\n        return val\n```",
        "def has_close_elements(numbers: list[float], threshold: float) -> bool:\n    for idx, elem in enumerate(numbers):\n        for idx2, elem2 in enumerate(numbers):\n            if idx != idx2:\n                distance = abs(elem - elem2)\n                if distance < threshold:\n                    return True\n    return False\n",
        "def dijkstra(graph, start):\n    import heapq\n    dist = {start: 0}\n    pq = [(0, start)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist.get(u, float('inf')):\n            continue\n        for v, w in graph[u]:\n            if d + w < dist.get(v, float('inf')):\n                dist[v] = d + w\n                heapq.heappush(pq, (d + w, v))\n    return dist\n",
        # Math CoT
        "<|im_start|>user\nJanet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day?<|im_end|>\n<|im_start|>assistant\nJanet sells 16 - 3 - 4 = 9 duck eggs a day. She makes 9 * 2 = $18 every day.\n#### 18",
        "<|im_start|>user\nA robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?<|im_end|>\n<|im_start|>assistant\nIt takes 2 / 2 = 1 bolt of white fiber. So the total amount of fabric is 2 + 1 = 3 bolts.\n#### 3",
        "<|im_start|>user\nJosh decides to try flipping a house. He buys a house for $80,000 and then puts in $50,000 in repairs. This increased the value of the house by 150%. How much profit did he make?<|im_end|>\n<|im_start|>assistant\nThe cost is 80,000 + 50,000 = $130,000. Value increased by 80,000 * 1.5 = $120,000, so new value is $200,000. Profit is 200,000 - 130,000 = $70,000.\n#### 70000",
        "<|im_start|>user\nA bookstore sells hardcover books for $24 each and paperbacks for $14 each. If Maria buys 5 hardcovers and 8 paperbacks with a $250 gift card, how much balance remains?<|im_end|>\n<|im_start|>assistant\nHardcovers cost 5 * 24 = $120. Paperbacks cost 8 * 14 = $112. Total spent is 120 + 112 = $232. Remaining balance is 250 - 232 = $18.\n#### 18",
        # Retrieval / Variable tracking
        "Read carefully: Special magic number for KEY_ALPHA_42 is: 918273. The grass is green and the sky is blue. Special magic number for KEY_BETA_77 is: 445566. Water flows downstream. Question: What is the special magic number for KEY_ALPHA_42? Answer: 918273",
        "Track the variable assignments carefully: VAR A = 48291. The sun is yellow. VAR B = VAR A. Quiet forests under passing clouds. VAR C = VAR B. VAR D = VAR C. Question: What is the final numeric value of VAR D? Answer: 48291",
        # Reasoning & Technical Prose
        "In distributed systems, consensus protocols like Raft and Paxos guarantee linearizability across replicas despite network partitions and node failures by electing a leader and replicating an append-only log before committing state transitions.",
        "Transformers compute scaled dot-product attention by projecting queries, keys, and values, applying rotary positional embeddings to queries and keys, scaling by the inverse square root of head dimension, and aggregating values.",
        "SELECT u.id, u.email, COUNT(o.id) AS total_orders FROM users u INNER JOIN orders o ON o.user_id = u.id WHERE o.status = 'completed' GROUP BY u.id ORDER BY total_orders DESC LIMIT 10;",
        "To optimize CUDA kernels on modern GPUs, minimize uncoalesced global memory transactions, maximize L2 cache locality using eviction policies, avoid register spilling beyond 255 registers per thread, and fuse elementwise activations.",
        "Find the eigenvalues of the 2x2 matrix [[4, 1], [2, 3]] by solving the characteristic polynomial (4 - lambda)(3 - lambda) - 2 = lambda^2 - 7*lambda + 10 = 0, yielding lambda = 5 and lambda = 2.",
        "Neural quantization reduces memory footprint by mapping floating-point weight vectors onto compact codebooks or integer grids, with Hadamard rotations spreading outlier energy evenly across coordinates.",
    ]
    pad = tok.encode(" ")[0]
    seqs = []
    for t in texts:
        ids = tok.encode(t)
        if len(ids) >= 96:
            seqs.append(ids[:96])
        else:
            seqs.append(ids + [pad] * (96 - len(ids)))
    return seqs


@torch.no_grad()
def precompute_14b_teacher_fp16(gguf_path: str, seqs):
    t0 = time.time()
    print(f"Streaming 14B Q4_K_M teacher layer-by-layer over {len(seqs)}x{len(seqs[0])} tokens...", flush=True)
    meta, t_infos, data_off = parse_gguf_header_only(gguf_path)
    arch = meta.get("general.architecture", "qwen2")
    n_layers = int(meta[f"{arch}.block_count"])
    dim = int(meta[f"{arch}.embedding_length"])
    n_heads = int(meta[f"{arch}.attention.head_count"])
    n_kv = int(meta[f"{arch}.attention.head_count_kv"])
    head_dim = dim // n_heads
    eps = float(meta[f"{arch}.attention.layer_norm_rms_epsilon"])
    rope_base = float(meta[f"{arch}.rope.freq_base"])

    B, S = len(seqs), len(seqs[0])
    ids_t = torch.tensor(seqs, dtype=torch.long)

    inv = 1.0 / (rope_base ** (torch.arange(0, head_dim, 2, device="cuda", dtype=torch.float32) / head_dim))
    pos = torch.arange(S, device="cuda", dtype=torch.float32)
    ang = torch.outer(pos, inv)
    freqs = torch.cat([ang, ang], dim=-1)
    cos = torch.cos(freqs).view(1, 1, S, head_dim)
    sin = torch.sin(freqs).view(1, 1, S, head_dim)
    causal = torch.triu(torch.full((1, 1, S, S), float("-inf"), device="cuda", dtype=torch.bfloat16), diagonal=1)

    def rms_b(x, w):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(torch.bfloat16) * w.to(torch.bfloat16)

    with open(gguf_path, "rb") as gf:
        embd = load_tensor_any(gf, data_off, t_infos["token_embd.weight"], to_cuda=False)
        H = embd[ids_t].cuda().to(torch.bfloat16)
        del embd

        for l in range(n_layers):
            p = f"blk.{l}"
            an = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_norm.weight"], to_cuda=True)
            fn = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_norm.weight"], to_cuda=True)
            wq = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_q.weight"], to_cuda=True)
            wk = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_k.weight"], to_cuda=True)
            wv = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_v.weight"], to_cuda=True)
            wo = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_output.weight"], to_cuda=True)
            bq = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_q.bias"], to_cuda=True).to(torch.bfloat16)
            bk = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_k.bias"], to_cuda=True).to(torch.bfloat16)
            bv = load_tensor_any(gf, data_off, t_infos[f"{p}.attn_v.bias"], to_cuda=True).to(torch.bfloat16)

            hn = rms_b(H, an)
            q = F.linear(hn, wq, bq).view(B, S, n_heads, head_dim).transpose(1, 2)
            k = F.linear(hn, wk, bk).view(B, S, n_kv, head_dim).transpose(1, 2)
            v = F.linear(hn, wv, bv).view(B, S, n_kv, head_dim).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)
            q, k = q.to(torch.bfloat16), k.to(torch.bfloat16)
            ao = F.scaled_dot_product_attention(
                q, k.repeat_interleave(n_heads // n_kv, dim=1), v.repeat_interleave(n_heads // n_kv, dim=1), attn_mask=causal
            ).transpose(1, 2).contiguous().view(B, S, dim)
            H = H + F.linear(ao, wo)
            del an, wq, wk, wv, wo, bq, bk, bv, hn, q, k, v, ao

            wg = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_gate.weight"], to_cuda=True)
            wu = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_up.weight"], to_cuda=True)
            wd = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_down.weight"], to_cuda=True)
            hn2 = rms_b(H, fn)
            mid = F.silu(F.linear(hn2, wg)) * F.linear(hn2, wu)
            H = H + F.linear(mid, wd)
            del fn, wg, wu, wd, hn2, mid
            if (l + 1) % 12 == 0 or l == n_layers - 1:
                print(f"  Teacher layer {l+1}/{n_layers} ({time.time()-t0:.1f}s)", flush=True)

        onorm = load_tensor_any(gf, data_off, t_infos["output_norm.weight"], to_cuda=True)
        wout = load_tensor_any(gf, data_off, t_infos["output.weight"], to_cuda=True)
        H_norm = rms_b(H, onorm)
        logits_cpu = F.linear(H_norm, wout).half().cpu()
        del H, onorm, wout, H_norm
    torch.cuda.empty_cache()
    print(f"Teacher logits computed: {tuple(logits_cpu.shape)} ({time.time()-t0:.1f}s)", flush=True)
    return logits_cpu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blob", default=DEFAULT_14B_BLOB)
    ap.add_argument("--src", default=DEFAULT_14B_SRC)
    ap.add_argument("--out", default=DEFAULT_14B_OUT)
    ap.add_argument("--ref-cache", default=DEFAULT_REF_CACHE)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--train-from", type=int, default=32, help="Freeze blk.0..train_from-1 via fast Triton no_grad")
    args = ap.parse_args()

    t_start = time.time()
    meta, _, _ = parse_gguf_header_only(args.blob)
    tok = GGUFBPE(meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.merges"])
    seqs = build_14b_kd_sequences(tok)

    if os.path.exists(args.ref_cache):
        print(f"Loading cached teacher logits from {args.ref_cache}...", flush=True)
        ref_logits_cpu = torch.load(args.ref_cache, map_location="cpu", weights_only=True)
    else:
        os.makedirs(os.path.dirname(args.ref_cache), exist_ok=True)
        ref_logits_cpu = precompute_14b_teacher_fp16(args.blob, seqs)
        torch.save(ref_logits_cpu, args.ref_cache)
        print(f"Saved teacher logits cache -> {args.ref_cache}", flush=True)

    print(f"Loading student {args.src} for {args.steps}-step V12 KD...", flush=True)
    rt = HPKIAV2Runtime(args.src, max_seq=128, kv_fp8=False)
    free_b, _ = torch.cuda.mem_get_info()
    print(f"Student loaded | CUDA free: {free_b // 1048576} MB", flush=True)

    # Trainable codebooks for blk.train_from..n_layers-1 FFN rvq_g8_* layers
    params = []
    cb_map = {}
    for name, o in rt.objs.items():
        if o["kind"].startswith("rvq_g8_") and name.startswith("blk.") and name not in cb_map:
            blk_idx = int(name.split(".")[1])
            if blk_idx < args.train_from:
                continue
            st = o["stages"]
            p_list = []
            for s_i in range(st):
                cb8 = torch.cat(
                    [o["tl"][s_i].view(torch.bfloat16).view(256, 4), o["th"][s_i].view(torch.bfloat16).view(256, 4)],
                    dim=1,
                ).float().clone()
                p_list.append(torch.nn.Parameter(cb8))
            cb_map[name] = p_list
            params.extend(p_list)
    print(f"Trainable rvq_g8 matrices: {len(cb_map)} | codebook tensors: {len(params)}", flush=True)

    def rms_b(x, w):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + rt.eps)).to(torch.bfloat16) * w.to(torch.bfloat16)

    def fwht_b(x, sl):
        return (x.view(sl, x.shape[1] // 128, 128) @ rt.h128_bf16).view(sl, x.shape[1])

    def attn_lin(tname, x_in, bias=None):
        o = rt.objs[tname]
        r, c = o["rows"], o["cols"]
        with torch.no_grad():
            w_u = o["t"][0].view(torch.bfloat16).view(256, 4)[o["i"][0].long()]
            for s_i in range(1, len(o["t"])):
                w_u = w_u + o["t"][s_i].view(torch.bfloat16).view(256, 4)[o["i"][s_i].long()]
            w = (w_u.view(r, c // 128, 128) * o["rblk"].view(r, c // 128, 1)).view(r, c) * o["sk"].view(torch.bfloat16).unsqueeze(0)
        return F.linear(x_in, w, bias)

    def mlp_lin(tname, xr):
        o = rt.objs[tname]
        r, c = o["rows"], o["cols"]
        cbs = cb_map[tname]
        pk = o["pk"].to(torch.int32)
        wu = cbs[0].to(torch.bfloat16)[(pk & 0xFF).long()]
        for s_i in range(1, len(cbs)):
            wu = wu + cbs[s_i].to(torch.bfloat16)[((pk >> (8 * s_i)) & 0xFF).long()]
        w_rot = ((wu.view(r, c // 128, 128) * o["rblk"].view(r, c // 128, 1)).view(r, c)) * o["sk"].view(torch.bfloat16).unsqueeze(0)
        return F.linear(xr, w_rot)

    def lm_head_chunked(xr):
        o = rt.lm_head
        r, c = o["rows"], o["cols"]
        pk = o["pk"].view(r, c // 8).to(torch.int32)
        rblk = o["rblk"].view(r, c // 128, 1)
        sk = o["sk"].view(torch.bfloat16).unsqueeze(0)
        tl = [t.view(torch.bfloat16).view(256, 4) for t in o["tl"][:o["stages"]]]
        th = [t.view(torch.bfloat16).view(256, 4) for t in o["th"][:o["stages"]]]
        outs = []
        chunk_rows = 19008
        for r0 in range(0, r, chunk_rows):
            r1 = min(r0 + chunk_rows, r)
            def _chunk(xr_in, _r0=r0, _r1=r1):
                with torch.no_grad():
                    pk_c = pk[_r0:_r1]
                    wu = torch.cat([tl[0], th[0]], dim=1)[(pk_c & 0xFF).long()]
                    for s_i in range(1, o["stages"]):
                        ix = ((pk_c >> (8 * s_i)) & 0xFF).long()
                        wu = wu + torch.cat([tl[s_i], th[s_i]], dim=1)[ix]
                    w_c = ((wu.view(_r1 - _r0, c // 128, 128) * rblk[_r0:_r1]).view(_r1 - _r0, c)) * sk
                return F.linear(xr_in, w_c).float()
            outs.append(checkpoint(_chunk, xr, use_reentrant=False))
        return torch.cat(outs, dim=-1)

    def make_layer_fn(i):
        p = f"blk.{i}"
        def layer_fn(H_in):
            sl = H_in.shape[0]
            cos = rt.cos_tab[:sl].view(1, 1, sl, rt.head_dim)
            sin = rt.sin_tab[:sl].view(1, 1, sl, rt.head_dim)
            att_m = torch.triu(torch.full((1, 1, sl, sl), float("-inf"), device="cuda", dtype=torch.bfloat16), diagonal=1)
            h = rms_b(H_in, rt.norms[f"{p}.attn_norm.weight"])
            hr = fwht_b(h, sl) if rt.attn_needs_fwht else h
            q = attn_lin(f"{p}.attn_q.weight", hr, rt.norms[f"{p}.attn_q.bias"].to(torch.bfloat16)).view(1, sl, rt.n_heads, rt.head_dim).transpose(1, 2)
            k = attn_lin(f"{p}.attn_k.weight", hr, rt.norms[f"{p}.attn_k.bias"].to(torch.bfloat16)).view(1, sl, rt.n_kv, rt.head_dim).transpose(1, 2)
            v = attn_lin(f"{p}.attn_v.weight", hr, rt.norms[f"{p}.attn_v.bias"].to(torch.bfloat16)).view(1, sl, rt.n_kv, rt.head_dim).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)
            q, k = q.to(torch.bfloat16), k.to(torch.bfloat16)
            ao = F.scaled_dot_product_attention(
                q, k.repeat_interleave(rt.n_heads // rt.n_kv, 1), v.repeat_interleave(rt.n_heads // rt.n_kv, 1), attn_mask=att_m
            ).transpose(1, 2).contiguous().view(sl, rt.dim)
            aor = fwht_b(ao, sl) if rt.attn_needs_fwht else ao
            H_mid = H_in + attn_lin(f"{p}.attn_output.weight", aor)

            h2 = rms_b(H_mid, rt.norms[f"{p}.ffn_norm.weight"])
            hr2 = fwht_b(h2, sl)
            mid = F.silu(mlp_lin(f"{p}.ffn_gate.weight", hr2)) * mlp_lin(f"{p}.ffn_up.weight", hr2)
            return H_mid + mlp_lin(f"{p}.ffn_down.weight", fwht_b(mid, sl))
        return layer_fn

    layer_fns = [make_layer_fn(i) for i in range(args.train_from, rt.n_layers)]

    seqs_tr = [s[:48] for s in seqs]
    ref_tr_cpu = ref_logits_cpu[:, :48, :]

    def run_frozen_prefix(ids):
        sl = len(ids)
        H = rt.embd_cpu[torch.tensor(ids, dtype=torch.long)].cuda().to(torch.bfloat16)
        cos = rt.cos_tab[:sl].view(1, 1, sl, rt.head_dim)
        sin = rt.sin_tab[:sl].view(1, 1, sl, rt.head_dim)
        att_m = torch.triu(torch.full((1, 1, sl, sl), float("-inf"), device="cuda", dtype=torch.bfloat16), diagonal=1)
        with torch.no_grad():
            for i in range(args.train_from):
                p = f"blk.{i}"
                h = rms_b(H, rt.norms[f"{p}.attn_norm.weight"])
                hr = fwht_b(h, sl) if rt.attn_needs_fwht else h
                q = (rt._prefill_lin(rt.objs[f"{p}.attn_q.weight"], h, hr) + rt.norms[f"{p}.attn_q.bias"].to(torch.bfloat16)).view(1, sl, rt.n_heads, rt.head_dim).transpose(1, 2)
                k = (rt._prefill_lin(rt.objs[f"{p}.attn_k.weight"], h, hr) + rt.norms[f"{p}.attn_k.bias"].to(torch.bfloat16)).view(1, sl, rt.n_kv, rt.head_dim).transpose(1, 2)
                v = (rt._prefill_lin(rt.objs[f"{p}.attn_v.weight"], h, hr) + rt.norms[f"{p}.attn_v.bias"].to(torch.bfloat16)).view(1, sl, rt.n_kv, rt.head_dim).transpose(1, 2)
                q, k = apply_rope(q, k, cos, sin)
                q, k = q.to(torch.bfloat16), k.to(torch.bfloat16)
                ao = F.scaled_dot_product_attention(
                    q, k.repeat_interleave(rt.n_heads // rt.n_kv, 1), v.repeat_interleave(rt.n_heads // rt.n_kv, 1), attn_mask=att_m
                ).transpose(1, 2).contiguous().view(sl, rt.dim)
                aor = fwht_b(ao, sl) if rt.attn_needs_fwht else ao
                H_mid = H + rt._prefill_lin(rt.objs[f"{p}.attn_output.weight"], ao, aor)
                h2 = rms_b(H_mid, rt.norms[f"{p}.ffn_norm.weight"])
                hr2 = fwht_b(h2, sl)
                mid = F.silu(rt._prefill_lin(rt.objs[f"{p}.ffn_gate.weight"], h2, hr2)) * rt._prefill_lin(rt.objs[f"{p}.ffn_up.weight"], h2, hr2)
                H = H_mid + rt._prefill_lin(rt.objs[f"{p}.ffn_down.weight"], mid, fwht_b(mid, sl))
        return H.cpu()

    print(f"Precomputing frozen prefix blk.0..{args.train_from-1} states via Triton...", flush=True)
    H_prefix_cpu = [run_frozen_prefix(s) for s in seqs_tr]
    torch.cuda.empty_cache()

    def fwd_train(idx_seq):
        H = H_prefix_cpu[idx_seq].cuda()
        for fn in layer_fns:
            H = checkpoint(fn, H, use_reentrant=False)
        x_norm = rms_b(H, rt.norms["output_norm.weight"])
        xr = fwht_b(x_norm, H.shape[0])
        return lm_head_chunked(xr)

    def eval_dkl():
        kls, hits, tot = [], 0, 0
        with torch.no_grad():
            for i in range(len(seqs_tr)):
                lg = fwd_train(i)
                ref = ref_tr_cpu[i].cuda().float()
                p = F.softmax(ref, dim=-1)
                lp = F.log_softmax(ref, dim=-1)
                lq = F.log_softmax(lg, dim=-1)
                kls.append((p * (lp - lq)).sum(dim=-1).mean().item())
                hits += int((ref.argmax(dim=-1) == lg.argmax(dim=-1)).sum().item())
                tot += lg.shape[0]
        return float(np.mean(kls)), 100.0 * hits / tot

    kl0, top1_0 = eval_dkl()
    print(f"[BEFORE KD] D_KL={kl0:.5f} | Top-1={top1_0:.2f}%", flush=True)

    opt = torch.optim.AdamW(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.1)

    t_kd0 = time.time()
    for step in range(args.steps):
        opt.zero_grad()
        bi = step % len(seqs_tr)
        lg = fwd_train(bi)
        r_lp = F.log_softmax(ref_tr_cpu[bi].cuda().float(), dim=-1)
        t_lp = F.log_softmax(lg, dim=-1)
        loss = F.kl_div(t_lp, r_lp, log_target=True, reduction="batchmean")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if (step + 1) % 10 == 0 or step == 0:
            print(f"  [Step {step+1:3d}/{args.steps}] KL_loss={loss.item():.5f} | lr={sched.get_last_lr()[0]:.5f} | elapsed={time.time()-t_kd0:.1f}s", flush=True)

    kl1, top1_1 = eval_dkl()
    print(f"[AFTER {args.steps} STEPS KD] D_KL={kl1:.5f} ({kl0/max(kl1,1e-6):.2f}x drop) | Top-1={top1_1:.2f}% (was {top1_0:.2f}%)", flush=True)

    save_kd_hpkia_g8(args.src, args.out, cb_map)
    print(f"Done in {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
