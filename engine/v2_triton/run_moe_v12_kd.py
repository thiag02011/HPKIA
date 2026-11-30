import argparse
import math
import os
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from hpllm_7b_bench import parse_gguf_header_only
from qwen25_e2e_bench import GGUFBPE
from gpu_rvq_fwht_bench import make_hadamard_matrix
from moe_hpkia import DEFAULT_MOE_GGUF, DEFAULT_MOE_ASYM
from eval_moe_asym_quick import compute_q4km_ref_logits, rope_split_half, rms_norm_batch

DEFAULT_MOE_ASYM_KD50 = r"d:\Projects\Hiper compressor\main llm compressor\qwen15_moe_a27b_asym_kd50.hpkia"


def build_kd_sequences(tok: GGUFBPE):
    texts = [
        # Code
        "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)\n",
        "class LRUCache:\n    def __init__(self, capacity: int):\n        self.cap = capacity\n        self.cache = {}\n    def get(self, key: int) -> int:\n        if key not in self.cache:\n            return -1\n        val = self.cache.pop(key)\n        self.cache[key] = val\n        return val\n    def put(self, key: int, value: int) -> None:\n        if key in self.cache:\n            self.cache.pop(key)\n        elif len(self.cache) >= self.cap:\n            self.cache.pop(next(iter(self.cache)))\n        self.cache[key] = value\n",
        "def dijkstra(graph, start):\n    import heapq\n    dist = {start: 0}\n    pq = [(0, start)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist.get(u, float('inf')):\n            continue\n        for v, w in graph[u]:\n            if d + w < dist.get(v, float('inf')):\n                dist[v] = d + w\n                heapq.heappush(pq, (d + w, v))\n    return dist\n",
        "def has_close_elements(numbers: list[float], threshold: float) -> bool:\n    for idx, elem in enumerate(numbers):\n        for idx2, elem2 in enumerate(numbers):\n            if idx != idx2:\n                distance = abs(elem - elem2)\n                if distance < threshold:\n                    return True\n    return False\n",
        # Math CoT (GSM8K style)
        "Question: Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day?\nLet's think step by step.\nJanet sells 16 - 3 - 4 = 9 duck eggs a day. She makes 9 * 2 = $18 every day.\n#### 18",
        "Question: A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?\nLet's think step by step.\nIt takes 2 / 2 = 1 bolt of white fiber. So the total amount of fabric is 2 + 1 = 3 bolts.\n#### 3",
        "Question: Josh decides to try flipping a house. He buys a house for $80,000 and then puts in $50,000 in repairs. This increased the value of the house by 150%. How much profit did he make?\nLet's think step by step.\nThe cost of the house and repairs came out to 80,000 + 50,000 = $130,000. He increased the value by 80,000 * 1.5 = $120,000. So the new value is 80,000 + 120,000 = $200,000. So he made a profit of 200,000 - 130,000 = $70,000.\n#### 70000",
        "Question: A bookstore sells hardcover books for $24 each and paperbacks for $14 each. If Maria buys 5 hardcovers and 8 paperbacks with a $250 gift card, how much balance remains?\nLet's think step by step.\nHardcovers cost 5 * 24 = $120. Paperbacks cost 8 * 14 = $112. Total spent is 120 + 112 = $232. Remaining balance is 250 - 232 = $18.\n#### 18",
        # Retrieval / Variable tracking
        "Read carefully: Special magic number for KEY_ALPHA_42 is: 918273. The grass is green and the sky is blue. Special magic number for KEY_BETA_77 is: 445566. Water flows downstream through rocky valleys. Question: What is the special magic number for KEY_ALPHA_42? Answer with only the number.\n918273",
        "Track the variable assignments carefully: VAR A = 48291. The sun is yellow. VAR B = VAR A. Quiet forests under passing clouds. VAR C = VAR B. VAR D = VAR C. Question: What is the final numeric value of VAR D? Answer with only the number.\n48291",
        # Technical prose & reasoning
        "In distributed systems, consensus protocols like Raft and Paxos guarantee linearizability across replicas despite network partitions and node failures by electing a leader and replicating an append-only log before committing state transitions.",
        "Transformers compute scaled dot-product attention by projecting queries, keys, and values, applying rotary positional embeddings to queries and keys, scaling by the inverse square root of head dimension, and aggregating values.",
        "A mixture-of-experts neural network routes each token to only a sparse subset of expert feed-forward subnetworks using a learned gating projection, scaling total parameter capacity while keeping active FLOPs per token nearly constant.",
        "To optimize CUDA kernels on modern GPUs, minimize uncoalesced global memory transactions, maximize L2 cache locality using eviction policies, avoid register spilling beyond 255 registers per thread, and fuse elementwise activations.",
        "Find the eigenvalues of the 2x2 matrix [[4, 1], [2, 3]] by solving the characteristic polynomial (4 - lambda)(3 - lambda) - 2 = lambda^2 - 7*lambda + 10 = 0, yielding lambda = 5 and lambda = 2.",
        "Neural quantization reduces memory footprint by mapping floating-point weight vectors onto compact codebooks or integer grids, with Hadamard rotations spreading outlier energy evenly across coordinates.",
    ]
    seqs = []
    for t in texts:
        ids = tok.encode(f"<|im_start|>user\n{t}<|im_end|>\n<|im_start|>assistant\n")
        if len(ids) >= 96:
            seqs.append(ids[:96])
        else:
            seqs.append(([151643] * (96 - len(ids))) + ids)
    return seqs


@torch.no_grad()
def precompute_teacher_fp16(gguf_path: str, seqs):
    logits_f32 = compute_q4km_ref_logits(gguf_path, seqs, eval_last_k=len(seqs[0]))  # [B, S, V]
    return logits_f32.half()  # ~466 MB CPU RAM


def dequant_expert_rot_diff(pk12_e, pk3_slot_or_none, rblk_e, cb_param):
    """Differentiable rotated-space expert weight reconstruction wrt cb_param [3, 256, 8] float32."""
    N, num_v8 = pk12_e.shape
    K = num_v8 * 8
    p12 = pk12_e.to(torch.int32)
    cb0, cb1, cb2 = cb_param[0], cb_param[1], cb_param[2]
    w = cb0[p12 & 0xFF] + cb1[(p12 >> 8) & 0xFF]
    if pk3_slot_or_none is not None:
        w = w + cb2[pk3_slot_or_none.to(torch.int32)]
    return (w.view(N, K // 128, 128) * rblk_e.float().unsqueeze(-1)).view(N, K).to(torch.bfloat16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=DEFAULT_MOE_ASYM)
    ap.add_argument("--out", default=DEFAULT_MOE_ASYM_KD50)
    ap.add_argument("--gguf", default=DEFAULT_MOE_GGUF)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--lr", type=float, default=5e-3)
    args = ap.parse_args()

    t_start = time.time()
    meta, _, _ = parse_gguf_header_only(args.gguf)
    tok = GGUFBPE(meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.merges"])
    seqs = build_kd_sequences(tok)

    # 1. Precompute Q4_K_M teacher logits once (and cache in scratch)
    cache_pt = r"C:\Users\TK\.gemini\antigravity\brain\95af0d2d-ec3b-42d5-90f9-b4a742e7ad83\scratch\moe_kd_ref_16x96.pt"
    if os.path.exists(cache_pt):
        print(f"Loading cached teacher logits from {cache_pt}...")
        ref_logits_cpu = torch.load(cache_pt, map_location="cpu", weights_only=True)
    else:
        ref_logits_cpu = precompute_teacher_fp16(args.gguf, seqs)  # [16, 96, V] fp16
        os.makedirs(os.path.dirname(cache_pt), exist_ok=True)
        torch.save(ref_logits_cpu, cache_pt)

    # 2. Load student payload (keeping src file untouched, keeping FP8/uint16/uint8 in VRAM!)
    print(f"Loading student {args.src} for {args.steps}-step V12 KD...")
    data = torch.load(args.src, map_location="cpu", weights_only=False)
    n_layers = int(data["meta"]["qwen2moe.block_count"])
    dim = int(data["meta"]["qwen2moe.embedding_length"])
    n_heads = int(data["meta"]["qwen2moe.attention.head_count"])
    head_dim = dim // n_heads
    top_k = int(data["meta"]["qwen2moe.expert_used_count"])
    eps = float(data["meta"]["qwen2moe.attention.layer_norm_rms_epsilon"])
    rope_theta = float(data["meta"]["qwen2moe.rope.freq_base"])

    token_embd = data["token_embd"]
    output_norm = data["output_norm"].cuda()
    lm_fp8 = data["lm_head_fp8"].cuda()
    lm_sc = data["lm_head_sc"].cuda().to(torch.bfloat16).unsqueeze(1)
    h128_bf16 = make_hadamard_matrix(128).cuda().to(torch.bfloat16)

    S = len(seqs[0])
    half = head_dim // 2
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, half, dtype=torch.float32, device="cuda") / half))
    pos = torch.arange(S, dtype=torch.float32, device="cuda")
    freqs = torch.outer(pos, inv_freq)
    cos = torch.cos(freqs).view(1, 1, S, half)
    sin = torch.sin(freqs).view(1, 1, S, half)
    causal = torch.triu(torch.full((1, 1, S, S), float("-inf"), device="cuda", dtype=torch.bfloat16), diagonal=1)

    layers_gpu = []
    kd_params = []
    for ld in data["layers"]:
        lg = {
            "attn_norm": ld["attn_norm"].cuda(),
            "ffn_norm": ld["ffn_norm"].cuda(),
            "ffn_gate_inp_shexp": ld["ffn_gate_inp_shexp"].cuda(),
            "router": ld["router"].cuda().view(60, dim).float(),
            "hot_map": ld["hot_map"].tolist(),
        }
        for p in ("attn_q", "attn_k", "attn_v", "attn_output"):
            lg[f"{p}_fp8"] = ld[f"{p}_fp8"].cuda()
            lg[f"{p}_sc"] = ld[f"{p}_sc"].cuda().to(torch.bfloat16).unsqueeze(1)
            if f"{p}_bias" in ld:
                lg[f"{p}_b"] = ld[f"{p}_bias"].cuda()
        for sh in ("ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"):
            lg[f"{sh}_fp8"] = ld[f"{sh}_fp8"].cuda()
            lg[f"{sh}_sc"] = ld[f"{sh}_sc"].cuda().to(torch.bfloat16).unsqueeze(1)
        for ex in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
            c = ld[ex]
            cb_p = torch.nn.Parameter(c["cb"].cuda().float())
            kd_params.append(cb_p)
            lg[ex] = {
                "pk12": c["pk12"].cuda(),  # uint16 (3.11 GB total!)
                "pk3": c["pk3"].cuda(),    # uint8 (519 MB total!)
                "rblk": c["rblk"].cuda(),
                "cb": cb_p,
            }
        layers_gpu.append(lg)

    free_mb = torch.cuda.mem_get_info()[0] / (1024 ** 2)
    print(f"Student loaded | {len(kd_params)} codebook tensors | CUDA free: {free_mb:.0f} MB")

    def run_layer(lg, H_in):
        B_cur, S_cur, _ = H_in.shape
        hn = rms_norm_batch(H_in, lg["attn_norm"], eps)
        wq = lg["attn_q_fp8"].to(torch.bfloat16) * lg["attn_q_sc"]
        wk = lg["attn_k_fp8"].to(torch.bfloat16) * lg["attn_k_sc"]
        wv = lg["attn_v_fp8"].to(torch.bfloat16) * lg["attn_v_sc"]
        wo = lg["attn_output_fp8"].to(torch.bfloat16) * lg["attn_output_sc"]
        q = F.linear(hn, wq, lg.get("attn_q_b")).view(B_cur, S_cur, n_heads, head_dim).transpose(1, 2)
        k = F.linear(hn, wk, lg.get("attn_k_b")).view(B_cur, S_cur, n_heads, head_dim).transpose(1, 2)
        v = F.linear(hn, wv, lg.get("attn_v_b")).view(B_cur, S_cur, n_heads, head_dim).transpose(1, 2)
        q = rope_split_half(q, cos, sin)
        k = rope_split_half(k, cos, sin)
        ao = F.scaled_dot_product_attention(q, k, v, attn_mask=causal).transpose(1, 2).contiguous().view(B_cur, S_cur, dim)
        H_mid = H_in + F.linear(ao, wo)

        hn2 = rms_norm_batch(H_mid, lg["ffn_norm"], eps).view(-1, dim)
        wgs = lg["ffn_gate_shexp_fp8"].to(torch.bfloat16) * lg["ffn_gate_shexp_sc"]
        wus = lg["ffn_up_shexp_fp8"].to(torch.bfloat16) * lg["ffn_up_shexp_sc"]
        wds = lg["ffn_down_shexp_fp8"].to(torch.bfloat16) * lg["ffn_down_shexp_sc"]
        sh_mid = F.silu(F.linear(hn2, wgs)) * F.linear(hn2, wus)
        sh_out = F.linear(sh_mid, wds) * torch.sigmoid(F.linear(hn2.float(), lg["ffn_gate_inp_shexp"].unsqueeze(0))).to(torch.bfloat16)

        with torch.no_grad():
            r_probs = F.softmax(F.linear(hn2.float(), lg["router"]), dim=-1)
            tw, ti = torch.topk(r_probs, top_k, dim=-1)
            active_exps = torch.unique(ti).tolist()

        hot_map = lg["hot_map"]
        ge, ue, de = lg["ffn_gate_exps"], lg["ffn_up_exps"], lg["ffn_down_exps"]
        hn2_rot = (hn2.view(-1, 128) @ h128_bf16).view(-1, dim)
        moe_out = torch.zeros_like(hn2)
        for e in active_exps:
            hs = hot_map[e]
            pk3_g = ge["pk3"][hs] if hs >= 0 else None
            pk3_u = ue["pk3"][hs] if hs >= 0 else None
            pk3_d = de["pk3"][hs] if hs >= 0 else None
            wg_rot = dequant_expert_rot_diff(ge["pk12"][e], pk3_g, ge["rblk"][e], ge["cb"])
            wu_rot = dequant_expert_rot_diff(ue["pk12"][e], pk3_u, ue["rblk"][e], ue["cb"])
            wd_rot = dequant_expert_rot_diff(de["pk12"][e], pk3_d, de["rblk"][e], de["cb"])
            tok_idx, slot_idx = torch.where(ti == e)
            x_e = hn2_rot[tok_idx]
            mid_e = F.silu(F.linear(x_e, wg_rot)) * F.linear(x_e, wu_rot)
            mid_e_rot = (mid_e.view(-1, 128) @ h128_bf16).view(mid_e.shape)
            out_e = F.linear(mid_e_rot, wd_rot) * tw[tok_idx, slot_idx].to(torch.bfloat16).unsqueeze(1)
            moe_out = moe_out.index_add(0, tok_idx, out_e)

        return H_mid + (sh_out + moe_out).view(B_cur, S_cur, dim)

    def eval_dkl():
        kls, hits, tot = [], 0, 0
        with torch.no_grad():
            for i in range(0, len(seqs), 2):
                ids_b = torch.tensor(seqs[i:i + 2], dtype=torch.long)
                H = token_embd[ids_b].cuda().to(torch.bfloat16)
                for lg in layers_gpu:
                    H = run_layer(lg, H)
                logits = F.linear(rms_norm_batch(H, output_norm, eps), lm_fp8.to(torch.bfloat16) * lm_sc).float()
                ref = ref_logits_cpu[i:i + 2].cuda().float()
                p = F.softmax(ref, dim=-1)
                lp = F.log_softmax(ref, dim=-1)
                lq = F.log_softmax(logits, dim=-1)
                kl = (p * (lp - lq)).sum(dim=-1)
                kls.append(kl.mean().item())
                hits += int((ref.argmax(dim=-1) == logits.argmax(dim=-1)).sum().item())
                tot += logits.shape[0] * logits.shape[1]
        return float(np.mean(kls)), 100.0 * hits / tot

    kl0, top1_0 = eval_dkl()
    print(f"[BEFORE KD] D_KL={kl0:.5f} | Top-1={top1_0:.2f}%")

    opt = torch.optim.AdamW(kd_params, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.1)

    t_kd0 = time.time()
    n_seqs = len(seqs)
    for step in range(args.steps):
        opt.zero_grad()
        idx0 = step % n_seqs
        ids_b = torch.tensor(seqs[idx0:idx0 + 1], dtype=torch.long)
        H = token_embd[ids_b].cuda().to(torch.bfloat16)
        for lg in layers_gpu:
            H = checkpoint(lambda x, _lg=lg: run_layer(_lg, x), H, use_reentrant=False)
        logits = F.linear(rms_norm_batch(H, output_norm, eps), lm_fp8.to(torch.bfloat16) * lm_sc).float().view(-1, lm_fp8.shape[0])
        ref_lp = F.log_softmax(ref_logits_cpu[idx0:idx0 + 1].cuda().float().view(-1, lm_fp8.shape[0]), dim=-1)
        stu_lp = F.log_softmax(logits, dim=-1)
        loss = F.kl_div(stu_lp, ref_lp, log_target=True, reduction="batchmean")
        loss.backward()
        tot_loss = float(loss.item())
        torch.nn.utils.clip_grad_norm_(kd_params, 1.0)
        opt.step()
        sched.step()
        if (step + 1) % 5 == 0 or step == 0:
            print(f"  [Step {step+1:2d}/{args.steps}] KL_loss={tot_loss:.5f} | lr={sched.get_last_lr()[0]:.5f} | elapsed={time.time()-t_kd0:.1f}s", flush=True)

    kl1, top1_1 = eval_dkl()
    print(f"[AFTER {args.steps} STEPS KD] D_KL={kl1:.5f} ({kl0/max(kl1,1e-6):.2f}x drop) | Top-1={top1_1:.2f}% (was {top1_0:.2f}%)")

    # Save updated codebooks into new file (preserving src)
    for l_idx, lg in enumerate(layers_gpu):
        for ex in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
            data["layers"][l_idx][ex]["cb"] = lg[ex]["cb"].detach().to(torch.bfloat16).cpu()
    torch.save(data, args.out)
    print(f"Saved {args.out} ({os.path.getsize(args.out)/(1024**3):.2f} GB) | total={time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
