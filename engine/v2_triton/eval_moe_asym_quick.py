import math
import os
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import torch
import torch.nn.functional as F

from hpllm_7b_bench import parse_gguf_header_only
from qwen25_e2e_bench import GGUFBPE
from gpu_rvq_fwht_bench import make_hadamard_matrix
from eval_14b_suite import eval_ruler_8k
from moe_hpkia import (
    DEFAULT_MOE_GGUF,
    DEFAULT_MOE_ASYM,
    QwenMoERuntime,
    load_tensor_2d_any,
    load_3d_experts_bf16,
)


def rope_split_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, n_heads, S, head_dim], cos/sin: [1, 1, S, head_dim // 2]
    half = x.shape[-1] // 2
    x0 = x[..., :half].float()
    x1 = x[..., half:].float()
    c = cos.float()
    s = sin.float()
    return torch.cat([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1).to(x.dtype)


def rms_norm_batch(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rms * w.float()).to(x.dtype)


@torch.no_grad()
def compute_q4km_ref_logits(gguf_path: str, prompt_ids_list, eval_last_k: int = 8):
    """Streams Qwen1.5-MoE Q4_K_M GGUF layer-by-layer on GPU to compute exact reference logits."""
    t0 = time.time()
    print(f"Computing GGUF Q4_K_M reference logits over {len(prompt_ids_list)} prompts (last {eval_last_k} toks each)...")
    meta, t_infos, data_off = parse_gguf_header_only(gguf_path)
    n_layers = int(meta["qwen2moe.block_count"])
    dim = int(meta["qwen2moe.embedding_length"])
    n_heads = int(meta["qwen2moe.attention.head_count"])
    head_dim = dim // n_heads
    top_k = int(meta["qwen2moe.expert_used_count"])
    eps = float(meta["qwen2moe.attention.layer_norm_rms_epsilon"])
    rope_theta = float(meta["qwen2moe.rope.freq_base"])

    B = len(prompt_ids_list)
    S = len(prompt_ids_list[0])
    assert all(len(x) == S for x in prompt_ids_list)
    ids_t = torch.tensor(prompt_ids_list, dtype=torch.long)

    half = head_dim // 2
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, half, dtype=torch.float32, device="cuda") / half))
    pos = torch.arange(S, dtype=torch.float32, device="cuda")
    freqs = torch.outer(pos, inv_freq)
    cos = torch.cos(freqs).view(1, 1, S, half)
    sin = torch.sin(freqs).view(1, 1, S, half)
    causal = torch.triu(torch.full((1, 1, S, S), float("-inf"), device="cuda", dtype=torch.bfloat16), diagonal=1)

    with open(gguf_path, "rb") as gf:
        embd = load_tensor_2d_any(gf, data_off, t_infos["token_embd.weight"], to_cuda=False)
        H = embd[ids_t].cuda().to(torch.bfloat16)  # [B, S, dim]
        del embd

        for l in range(n_layers):
            an = load_tensor_2d_any(gf, data_off, t_infos[f"blk.{l}.attn_norm.weight"], to_cuda=True).float()
            fn = load_tensor_2d_any(gf, data_off, t_infos[f"blk.{l}.ffn_norm.weight"], to_cuda=True).float()
            sg = load_tensor_2d_any(gf, data_off, t_infos[f"blk.{l}.ffn_gate_inp_shexp.weight"], to_cuda=True).float()
            rw = load_tensor_2d_any(gf, data_off, t_infos[f"blk.{l}.ffn_gate_inp.weight"], to_cuda=True).float().view(60, dim)

            wq = load_tensor_2d_any(gf, data_off, t_infos[f"blk.{l}.attn_q.weight"], to_cuda=True)
            wk = load_tensor_2d_any(gf, data_off, t_infos[f"blk.{l}.attn_k.weight"], to_cuda=True)
            wv = load_tensor_2d_any(gf, data_off, t_infos[f"blk.{l}.attn_v.weight"], to_cuda=True)
            wo = load_tensor_2d_any(gf, data_off, t_infos[f"blk.{l}.attn_output.weight"], to_cuda=True)
            bq = load_tensor_2d_any(gf, data_off, t_infos[f"blk.{l}.attn_q.bias"], to_cuda=True).to(torch.bfloat16)
            bk = load_tensor_2d_any(gf, data_off, t_infos[f"blk.{l}.attn_k.bias"], to_cuda=True).to(torch.bfloat16)
            bv = load_tensor_2d_any(gf, data_off, t_infos[f"blk.{l}.attn_v.bias"], to_cuda=True).to(torch.bfloat16)

            hn = rms_norm_batch(H, an, eps)
            q = F.linear(hn, wq, bq).view(B, S, n_heads, head_dim).transpose(1, 2)
            k = F.linear(hn, wk, bk).view(B, S, n_heads, head_dim).transpose(1, 2)
            v = F.linear(hn, wv, bv).view(B, S, n_heads, head_dim).transpose(1, 2)
            q = rope_split_half(q, cos, sin)
            k = rope_split_half(k, cos, sin)
            ao = F.scaled_dot_product_attention(q, k, v, attn_mask=causal).transpose(1, 2).contiguous().view(B, S, dim)
            H = H + F.linear(ao, wo)
            del wq, wk, wv, wo, bq, bk, bv, q, k, v, ao, hn

            hn2 = rms_norm_batch(H, fn, eps)
            flat = hn2.view(-1, dim)  # [B*S, dim]

            # Shared expert
            wgs = load_tensor_2d_any(gf, data_off, t_infos[f"blk.{l}.ffn_gate_shexp.weight"], to_cuda=True)
            wus = load_tensor_2d_any(gf, data_off, t_infos[f"blk.{l}.ffn_up_shexp.weight"], to_cuda=True)
            wds = load_tensor_2d_any(gf, data_off, t_infos[f"blk.{l}.ffn_down_shexp.weight"], to_cuda=True)
            sh_mid = F.silu(F.linear(flat, wgs)) * F.linear(flat, wus)
            sh_out = F.linear(sh_mid, wds) * torch.sigmoid(F.linear(flat.float(), sg.unsqueeze(0))).to(torch.bfloat16)
            del wgs, wus, wds, sh_mid

            # Routed 60 experts
            r_probs = F.softmax(F.linear(flat.float(), rw), dim=-1)
            tw, ti = torch.topk(r_probs, top_k, dim=-1)  # [N_tok, 4]
            ge = load_3d_experts_bf16(gf, data_off, t_infos[f"blk.{l}.ffn_gate_exps.weight"])
            ue = load_3d_experts_bf16(gf, data_off, t_infos[f"blk.{l}.ffn_up_exps.weight"])
            de = load_3d_experts_bf16(gf, data_off, t_infos[f"blk.{l}.ffn_down_exps.weight"])

            moe_out = torch.zeros_like(flat)
            for e in torch.unique(ti).tolist():
                tok_idx, slot_idx = torch.where(ti == e)
                x_e = flat[tok_idx]
                mid_e = F.silu(F.linear(x_e, ge[e])) * F.linear(x_e, ue[e])
                out_e = F.linear(mid_e, de[e]) * tw[tok_idx, slot_idx].to(torch.bfloat16).unsqueeze(1)
                moe_out.index_add_(0, tok_idx, out_e)

            H = H + (sh_out + moe_out).view(B, S, dim)
            del ge, ue, de, sh_out, moe_out, flat, hn2, an, fn, sg, rw

        out_norm = load_tensor_2d_any(gf, data_off, t_infos["output_norm.weight"], to_cuda=True).float()
        lm_w = load_tensor_2d_any(gf, data_off, t_infos["output.weight"], to_cuda=True)
        H_eval = rms_norm_batch(H[:, -eval_last_k:, :], out_norm, eps)
        ref_logits = F.linear(H_eval, lm_w).float().cpu()  # [B, eval_last_k, V]
        del H, H_eval, lm_w, out_norm
    torch.cuda.empty_cache()
    print(f"  Q4_K_M ref logits done in {time.time() - t0:.1f}s")
    return ref_logits


def unpack_cbs(ex):
    cbs = []
    for s in range(3):
        tl = ex["tl"][s].view(torch.uint16).view(256, 4)
        th = ex["th"][s].view(torch.uint16).view(256, 4)
        cb = torch.cat([tl, th], dim=1).contiguous().view(torch.bfloat16).float()
        cbs.append(cb)
    return cbs


@torch.no_grad()
def dequant_expert_bf16(ex, hot_slot: int, e: int, cbs, h128_f32: torch.Tensor) -> torch.Tensor:
    pk12 = ex["pk12"][e].to(torch.int32)
    N, num_v8 = pk12.shape
    K = num_v8 * 8
    w = cbs[0][pk12 & 0xFF] + cbs[1][(pk12 >> 8) & 0xFF]
    if hot_slot >= 0:
        w = w + cbs[2][ex["pk3"][hot_slot].to(torch.int32)]
    w = (w.view(N, K // 128, 128) * ex["rblk"][e].float().unsqueeze(-1)).view(-1, 128)
    return (w @ h128_f32).view(N, K).to(torch.bfloat16)


@torch.no_grad()
def prefill_moe_chunked(rt: QwenMoERuntime, h128_f32: torch.Tensor, ids, start_pos: int = 0, chunk_size: int = 512, collect_last_k: int = 0):
    total_n = len(ids)
    logits_out = []
    for off in range(0, total_n, chunk_size):
        c_ids = ids[off:off + chunk_size]
        sl = len(c_ids)
        p0 = start_pos + off
        p1 = p0 + sl
        H = rt.token_embd[torch.tensor(c_ids, dtype=torch.long)].cuda().to(torch.bfloat16).unsqueeze(0)  # [1, sl, D]
        cos = rt.cos_tab[p0:p1].view(1, 1, sl, rt.head_dim // 2)
        sin = rt.sin_tab[p0:p1].view(1, 1, sl, rt.head_dim // 2)
        causal = torch.zeros((1, 1, sl, p1), device="cuda", dtype=torch.bfloat16)
        if sl > 1:
            causal[0, 0, :, p0:p1] = torch.triu(torch.full((sl, sl), float("-inf"), device="cuda", dtype=torch.bfloat16), diagonal=1)

        for l, ld in enumerate(rt.layers):
            hn = rms_norm_batch(H, ld["attn_norm"], rt.rms_eps)
            wq = (ld["attn_q_fp8"].to(torch.bfloat16) * ld["attn_q_sc"].to(torch.bfloat16).unsqueeze(1))
            wk = (ld["attn_k_fp8"].to(torch.bfloat16) * ld["attn_k_sc"].to(torch.bfloat16).unsqueeze(1))
            wv = (ld["attn_v_fp8"].to(torch.bfloat16) * ld["attn_v_sc"].to(torch.bfloat16).unsqueeze(1))
            wo = (ld["attn_output_fp8"].to(torch.bfloat16) * ld["attn_output_sc"].to(torch.bfloat16).unsqueeze(1))

            q = F.linear(hn, wq, ld.get("attn_q_bias")).view(1, sl, rt.n_heads, rt.head_dim).transpose(1, 2)
            k = F.linear(hn, wk, ld.get("attn_k_bias")).view(1, sl, rt.n_heads, rt.head_dim).transpose(1, 2)
            v = F.linear(hn, wv, ld.get("attn_v_bias")).view(1, sl, rt.n_heads, rt.head_dim).transpose(1, 2)
            q = rope_split_half(q, cos, sin)
            k = rope_split_half(k, cos, sin)

            rt.k_cache[l, p0:p1].copy_(k[0].transpose(0, 1).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
            rt.v_cache[l, p0:p1].copy_(v[0].transpose(0, 1).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
            kr = rt.k_cache[l, :p1].to(torch.bfloat16).transpose(0, 1).unsqueeze(0)
            vr = rt.v_cache[l, :p1].to(torch.bfloat16).transpose(0, 1).unsqueeze(0)
            ao = F.scaled_dot_product_attention(q, kr, vr, attn_mask=causal).transpose(1, 2).contiguous().view(1, sl, rt.dim)
            H = H + F.linear(ao, wo)
            del wq, wk, wv, wo, q, k, v, kr, vr, ao, hn

            hn2 = rms_norm_batch(H, ld["ffn_norm"], rt.rms_eps).view(sl, rt.dim)
            # Shared expert (FP8)
            wgs = ld["ffn_gate_shexp_fp8"].to(torch.bfloat16) * ld["ffn_gate_shexp_sc"].to(torch.bfloat16).unsqueeze(1)
            wus = ld["ffn_up_shexp_fp8"].to(torch.bfloat16) * ld["ffn_up_shexp_sc"].to(torch.bfloat16).unsqueeze(1)
            wds = ld["ffn_down_shexp_fp8"].to(torch.bfloat16) * ld["ffn_down_shexp_sc"].to(torch.bfloat16).unsqueeze(1)
            sh_mid = F.silu(F.linear(hn2, wgs)) * F.linear(hn2, wus)
            sh_out = F.linear(sh_mid, wds) * torch.sigmoid(F.linear(hn2.float(), ld["ffn_gate_inp_shexp"].unsqueeze(0))).to(torch.bfloat16)
            del wgs, wus, wds, sh_mid

            # Routed experts (dequant active experts per batch)
            r_probs = F.softmax(F.linear(hn2.float(), ld["router"].float()), dim=-1)
            tw, ti = torch.topk(r_probs, rt.top_k, dim=-1)
            ge_cb = unpack_cbs(ld["ffn_gate_exps"])
            ue_cb = unpack_cbs(ld["ffn_up_exps"])
            de_cb = unpack_cbs(ld["ffn_down_exps"])
            hot_map = ld["hot_map"].tolist()

            moe_out = torch.zeros_like(hn2)
            for e in torch.unique(ti).tolist():
                hs = hot_map[e]
                wg = dequant_expert_bf16(ld["ffn_gate_exps"], hs, e, ge_cb, h128_f32)
                wu = dequant_expert_bf16(ld["ffn_up_exps"], hs, e, ue_cb, h128_f32)
                wd = dequant_expert_bf16(ld["ffn_down_exps"], hs, e, de_cb, h128_f32)
                tok_idx, slot_idx = torch.where(ti == e)
                x_e = hn2[tok_idx]
                mid_e = F.silu(F.linear(x_e, wg)) * F.linear(x_e, wu)
                out_e = F.linear(mid_e, wd) * tw[tok_idx, slot_idx].to(torch.bfloat16).unsqueeze(1)
                moe_out.index_add_(0, tok_idx, out_e)
            H = H + (sh_out + moe_out).view(1, sl, rt.dim)

        if p1 == start_pos + total_n:
            lm_w = (rt.lm_head_fp8.to(torch.bfloat16) * rt.lm_head_sc.to(torch.bfloat16).unsqueeze(1))
            if collect_last_k > 0:
                h_k = rms_norm_batch(H[:, -collect_last_k:, :], rt.output_norm, rt.rms_eps)
                logits_out = F.linear(h_k, lm_w).float().squeeze(0).cpu()
            else:
                h_1 = rms_norm_batch(H[:, -1:, :], rt.output_norm, rt.rms_eps)
                logits_out = F.linear(h_1, lm_w).float().view(-1)
            del lm_w
    return logits_out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ruler-only", action="store_true")
    ap.add_argument("--chunk-size", type=int, default=2048)
    args = ap.parse_args()

    meta, _, _ = parse_gguf_header_only(DEFAULT_MOE_GGUF)
    tok = GGUFBPE(meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.merges"])

    ref_logits = None
    prompt_ids = []
    eval_last_k = 8
    if not args.ruler_only:
        cal_texts = [
        "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)\n",
        "In distributed systems, consensus protocols like Raft and Paxos guarantee linearizability across replicas despite network partitions and node failures by electing a leader and replicating an append-only log before committing state transitions.",
        "Solve step by step: A bookstore sells hardcover books for $24 each and paperbacks for $14 each. If Maria buys 5 hardcovers and 8 paperbacks with a $250 gift card, how much balance remains?",
        "Transformers compute scaled dot-product attention by projecting queries, keys, and values, applying rotary positional embeddings to queries and keys, scaling by the inverse square root of head dimension, and aggregating values.",
        "class LRUCache:\n    def __init__(self, capacity: int):\n        self.cap = capacity\n        self.cache = {}\n    def get(self, key: int) -> int:\n        if key not in self.cache:\n            return -1\n        val = self.cache.pop(key)\n        self.cache[key] = val\n        return val\n",
        "The Earth's atmosphere scatters shorter wavelengths of sunlight, such as blue and violet light, far more efficiently than longer red wavelengths due to Rayleigh scattering from nitrogen and oxygen molecules.",
        "To optimize CUDA kernels on modern GPUs, minimize uncoalesced global memory transactions, maximize L2 cache locality using eviction policies, avoid register spilling beyond 255 registers per thread, and fuse elementwise activations.",
        "If a car accelerates uniformly from 10 m/s to 34 m/s over 6 seconds, its acceleration is 4 m/s^2 and the total distance covered during that interval equals the average velocity multiplied by time.",
        "Binary search finds a target element in a sorted array of N elements in O(log N) comparisons by halving the search interval at each step and comparing the midpoint against the target key.",
        "Photosynthesis converts light energy into chemical energy inside chloroplasts, splitting water molecules to release oxygen while fixing atmospheric carbon dioxide into glucose via the Calvin cycle.",
        "async function fetchWithRetry(url, retries = 3) {\n  for (let i = 0; i < retries; i++) {\n    try {\n      const res = await fetch(url);\n      if (res.ok) return await res.json();\n    } catch (err) { if (i === retries - 1) throw err; }\n  }\n}\n",
        "Entropy in information theory quantifies the expected surprisal of a discrete probability distribution, measured in bits when using base-2 logarithms, and forms the theoretical lower bound for lossless compression.",
        "A mixture-of-experts neural network routes each token to only a sparse subset of expert feed-forward subnetworks using a learned gating projection, scaling total parameter capacity while keeping FLOPs per token nearly constant.",
        "Find the eigenvalues of the 2x2 matrix [[4, 1], [2, 3]] by solving the characteristic polynomial (4 - lambda)(3 - lambda) - 2 = lambda^2 - 7*lambda + 10 = 0, yielding lambda = 5 and lambda = 2.",
        "In SQL, window functions such as ROW_NUMBER(), RANK(), and SUM() OVER (PARTITION BY dept ORDER BY salary DESC) perform calculations across rows related to the current row without collapsing the result set.",
        "Neural quantization reduces memory footprint by mapping floating-point weight vectors onto compact codebooks or integer grids, with Hadamard rotations spreading outlier energy evenly across coordinates.",
        "def dijkstra(graph, start):\n    import heapq\n    dist = {start: 0}\n    pq = [(0, start)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist.get(u, float('inf')): continue\n        for v, w in graph[u]:\n            if d + w < dist.get(v, float('inf')):\n                dist[v] = d + w; heapq.heappush(pq, (d + w, v))\n    return dist\n",
        "HTTP/3 replaces TCP with QUIC over UDP to eliminate head-of-line blocking across multiplexed streams, integrate TLS 1.3 handshake encryption natively, and support zero round-trip connection resumption.",
        "Given f(x) = 3x^3 - 5x^2 + 2x - 7, the first derivative f'(x) = 9x^2 - 10x + 2 locates critical points where the slope vanishes, while the second derivative determines local concavity.",
        "The James Webb Space Telescope operates near the Sun-Earth L2 Lagrange point, using a segmented 6.5-meter gold-coated beryllium mirror and passive five-layer sunshield to observe infrared light from early galaxies.",
        ]
        # Pad/trim to exact 48 tokens each so 20x48 batch runs fast and uniformly
        prompt_ids = []
        for t in cal_texts:
            ids = tok.encode(f"<|im_start|>user\n{t}<|im_end|>\n<|im_start|>assistant\n")
            if len(ids) >= 48:
                prompt_ids.append(ids[:48])
            else:
                prompt_ids.append(([151643] * (48 - len(ids))) + ids)

        ref_logits = compute_q4km_ref_logits(DEFAULT_MOE_GGUF, prompt_ids, eval_last_k=eval_last_k)  # [20, 8, V]

    # Load Asymmetric MoE with max_seq=7900 (~744 MB KV FP8 -> fits in 7.03 GB RTX 5060)
    rt = QwenMoERuntime(DEFAULT_MOE_ASYM, max_seq=7900, dyn_thresh=-1.0)
    rt.recapture_solo_graph(-1.0)
    h128_f32 = make_hadamard_matrix(128).cuda().float()
    free_mb = torch.cuda.mem_get_info()[0] / (1024 ** 2)
    alloc_mb = torch.cuda.memory_allocated() / (1024 ** 2)
    print(f"[ASYM 8K READY] alloc={alloc_mb:.1f} MB | CUDA free={free_mb:.0f} MB")

    # 1. D_KL and Top-1 vs Q4_K_M
    if not args.ruler_only:
        kl_list, top1_hits, tot_tok = [], 0, 0
        for i, p_ids in enumerate(prompt_ids):
            asym_logits = prefill_moe_chunked(rt, h128_f32, p_ids, start_pos=0, chunk_size=512, collect_last_k=eval_last_k)
            p = F.softmax(ref_logits[i], dim=-1)
            log_p = F.log_softmax(ref_logits[i], dim=-1)
            log_q = F.log_softmax(asym_logits, dim=-1)
            kl = (p * (log_p - log_q)).sum(dim=-1)
            kl_list.extend(kl.tolist())
            top1_hits += int((ref_logits[i].argmax(dim=-1) == asym_logits.argmax(dim=-1)).sum().item())
            tot_tok += eval_last_k
        mean_dkl = float(np.mean(kl_list))
        top1_pct = 100.0 * top1_hits / tot_tok
        print(f"\n[MOE ASYM vs Q4_K_M (20x8=160 toks)] D_KL={mean_dkl:.5f} | Top-1 Agreement={top1_pct:.2f}% ({top1_hits}/{tot_tok})")

    # 2. RULER 8K (12 samples)
    def gen_fn_8k(prompt: str, max_new: int, stop_strs):
        ids = tok.encode(prompt)
        if len(ids) > rt.max_seq - max_new - 4:
            ids = ids[-(rt.max_seq - max_new - 4):]
        last_logits = prefill_moe_chunked(rt, h128_f32, ids, start_pos=0, chunk_size=args.chunk_size, collect_last_k=0)
        cur_pos = len(ids)
        gen = [int(torch.argmax(last_logits).item())]
        for _ in range(max_new - 1):
            if gen[-1] in (151643, 151645) or cur_pos >= rt.max_seq - 1:
                break
            rt.x.copy_(rt.token_embd[gen[-1]].cuda())
            rt.pos_t.fill_(cur_pos)
            rt.graph_solo.replay()
            nt = int(torch.argmax(rt.logits).item())
            gen.append(nt)
            cur_pos += 1
        out = tok.decode([t for t in gen if t not in (151643, 151645)])
        for s in stop_strs:
            if s in out:
                out = out.split(s, 1)[0]
        return out

    ruler_res = eval_ruler_8k(gen_fn_8k, tok, "moe_asym")
    print(f"\n[RULER-8K MOE ASYM]: {ruler_res}")


if __name__ == "__main__":
    main()
