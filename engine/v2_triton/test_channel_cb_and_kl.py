import json
import os
import struct
import time
import numpy as np
import torch
import torch.nn.functional as F

from gpu_rvq_bench import gpu_kmeans, encode_vq_chunked
from gpu_rvq_fwht_bench import make_hadamard_matrix
from hpllm_7b_bench import parse_gguf_header_only
from pack_compact_hpllm import load_tensor_any
from qwen25_e2e_bench import GGUFBPE, apply_rope
from hpkia_e2e_suite import _prepare_fwht_residual, find_ollama_blob
from hpkia_v2_engine import HPKIAV2Runtime


@torch.no_grad()
def test_channel_bands(w: torch.Tensor, h128: torch.Tensor, stages: int, n_bands: int):
    rows, cols = w.shape
    residual, s_k, r_blk = _prepare_fwht_residual(w, h128, 8)
    res_orig = residual.clone()
    ng_row = cols // 8
    res_3d = residual.view(rows, n_bands, ng_row // n_bands, 8)
    rec_3d = torch.zeros_like(res_3d)
    for b in range(n_bands):
        sub = res_3d[:, b, :, :].reshape(-1, 8).clone()
        sub_rec = torch.zeros_like(sub)
        for _ in range(stages):
            c = gpu_kmeans(sub, k=256, iters=10)
            idx = encode_vq_chunked(sub, c, chunk=32768)
            q = c[idx.long()]
            sub -= q
            sub_rec += q
        rec_3d[:, b, :, :] = sub_rec.view(rows, ng_row // n_bands, 8)

    w_rot_orig = (res_orig.view(rows, cols // 128, 128) * r_blk) * s_k.view(1, cols // 128, 128)
    w_rot_rec = (rec_3d.view(rows, cols // 128, 128) * r_blk) * s_k.view(1, cols // 128, 128)
    a, b_t = w_rot_orig.flatten(), w_rot_rec.flatten()
    cos = F.cosine_similarity(a, b_t, dim=0).item()
    sqnr = 10.0 * torch.log10((a.pow(2).sum() / (a - b_t).pow(2).sum().clamp(min=1e-12))).item()
    cb_kb = n_bands * stages * 256 * 8 * 2 / 1024.0
    return cos, sqnr, cb_kb


@torch.no_grad()
def get_ref_logits_gguf(gguf_path: str, seqs: list):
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
    batch_t = torch.tensor(seqs, dtype=torch.long)

    with open(gguf_path, "rb") as gf:
        emb_cpu = load_tensor_any(gf, data_off, t_infos["token_embd.weight"], to_cuda=False)
        H = emb_cpu[batch_t].cuda().to(torch.bfloat16)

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
            ha = rms_b(H, an)
            q = F.linear(ha, wq, bq).view(B, S, n_heads, head_dim).transpose(1, 2)
            k = F.linear(ha, wk, bk).view(B, S, n_kv, head_dim).transpose(1, 2)
            v = F.linear(ha, wv, bv).view(B, S, n_kv, head_dim).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)
            kr = k.repeat_interleave(n_heads // n_kv, dim=1)
            vr = v.repeat_interleave(n_heads // n_kv, dim=1)
            ao = F.scaled_dot_product_attention(q, kr, vr, attn_mask=causal).transpose(1, 2).contiguous().view(B, S, dim)
            H = H + F.linear(ao, wo)
            del an, wq, wk, wv, wo, bq, bk, bv, ha, q, k, v, kr, vr, ao

            fn = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_norm.weight"], to_cuda=True)
            wg = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_gate.weight"], to_cuda=True)
            wu = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_up.weight"], to_cuda=True)
            wd = load_tensor_any(gf, data_off, t_infos[f"{p}.ffn_down.weight"], to_cuda=True)
            hf = rms_b(H, fn)
            mid = F.silu(F.linear(hf, wg)) * F.linear(hf, wu)
            H = H + F.linear(mid, wd)
            del fn, wg, wu, wd, hf, mid

        on = load_tensor_any(gf, data_off, t_infos["output_norm.weight"], to_cuda=True)
        ho = rms_b(H, on)
        lm_w = emb_cpu.cuda().to(torch.bfloat16)
        logits = F.linear(ho, lm_w).float().cpu()  # (B, S, V)
        del H, on, ho, lm_w, emb_cpu
        torch.cuda.empty_cache()
    return logits


@torch.no_grad()
def eval_hpkia_logits(hpkia_path: str, seqs: list):
    rt = HPKIAV2Runtime(hpkia_path, max_seq=128, kv_fp8=False)
    all_logits = []
    # Collect logits at every token position via prefill_chunked-like pass
    def rms_b(x, w):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + rt.eps)).to(torch.bfloat16) * w.to(torch.bfloat16)
    def fwht_b(x, sl):
        return (x.view(sl, x.shape[1] // 128, 128) @ rt.h128_bf16).view(sl, x.shape[1])

    lm_w = rt.lm_head["w"].view(rt.lm_head["rows"], rt.lm_head["cols"]).to(torch.bfloat16)
    sc = rt.lm_head["s"]
    if sc.numel() == rt.lm_head["rows"]:
        lm_w = lm_w * sc.view(rt.lm_head["rows"], 1).to(torch.bfloat16)
    else:
        blk_k = rt.lm_head["cols"] // (sc.numel() // rt.lm_head["rows"])
        lm_w = (lm_w.view(rt.lm_head["rows"], -1, blk_k) * sc.view(rt.lm_head["rows"], -1, 1).to(torch.bfloat16)).view(rt.lm_head["rows"], rt.lm_head["cols"])

    for ids in seqs:
        sl = len(ids)
        H = rt.embd_cpu[torch.tensor(ids, dtype=torch.long)].cuda().to(torch.bfloat16)
        cos = rt.cos_tab[:sl].view(1, 1, sl, rt.head_dim)
        sin = rt.sin_tab[:sl].view(1, 1, sl, rt.head_dim)
        att_m = torch.triu(torch.full((1, 1, sl, sl), float("-inf"), device="cuda", dtype=torch.bfloat16), diagonal=1)
        for i in range(rt.n_layers):
            p = f"blk.{i}"
            h = rms_b(H, rt.norms[f"{p}.attn_norm.weight"])
            hr = fwht_b(h, sl) if rt.attn_needs_fwht else h
            q = (rt._prefill_lin(rt.objs[f"{p}.attn_q.weight"], h, hr) + rt.norms[f"{p}.attn_q.bias"].to(torch.bfloat16)).view(1, sl, rt.n_heads, rt.head_dim).transpose(1, 2)
            k = (rt._prefill_lin(rt.objs[f"{p}.attn_k.weight"], h, hr) + rt.norms[f"{p}.attn_k.bias"].to(torch.bfloat16)).view(1, sl, rt.n_kv, rt.head_dim).transpose(1, 2)
            v = (rt._prefill_lin(rt.objs[f"{p}.attn_v.weight"], h, hr) + rt.norms[f"{p}.attn_v.bias"].to(torch.bfloat16)).view(1, sl, rt.n_kv, rt.head_dim).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)
            kr = k.repeat_interleave(rt.n_heads // rt.n_kv, dim=1)
            vr = v.repeat_interleave(rt.n_heads // rt.n_kv, dim=1)
            ao = F.scaled_dot_product_attention(q, kr, vr, attn_mask=att_m).transpose(1, 2).contiguous().view(sl, rt.dim)
            aor = fwht_b(ao, sl) if rt.attn_needs_fwht else ao
            H = H + rt._prefill_lin(rt.objs[f"{p}.attn_output.weight"], ao, aor)

            h2 = rms_b(H, rt.norms[f"{p}.ffn_norm.weight"])
            hr2 = fwht_b(h2, sl)
            mid = F.silu(rt._prefill_lin(rt.objs[f"{p}.ffn_gate.weight"], h2, hr2)) * rt._prefill_lin(rt.objs[f"{p}.ffn_up.weight"], h2, hr2)
            H = H + rt._prefill_lin(rt.objs[f"{p}.ffn_down.weight"], mid, fwht_b(mid, sl))

        ho = rms_b(H, rt.norms["output_norm.weight"])
        all_logits.append(F.linear(ho, lm_w).float().cpu())
    del rt
    torch.cuda.empty_cache()
    return torch.stack(all_logits, dim=0)


def compute_metrics(ref_logits, test_logits, batch_t):
    # Next-token shift
    targets = batch_t[:, 1:].reshape(-1)
    r_lp = F.log_softmax(ref_logits[:, :-1, :].reshape(-1, ref_logits.shape[-1]), dim=-1)
    t_lp = F.log_softmax(test_logits[:, :-1, :].reshape(-1, test_logits.shape[-1]), dim=-1)
    ppl = torch.exp(F.nll_loss(t_lp, targets)).item()
    ref_ppl = torch.exp(F.nll_loss(r_lp, targets)).item()
    kl = F.kl_div(t_lp, r_lp, log_target=True, reduction="batchmean").item()
    top1 = (r_lp.argmax(dim=-1) == t_lp.argmax(dim=-1)).float().mean().item() * 100.0
    return ref_ppl, ppl, kl, top1


def main():
    h128 = make_hadamard_matrix(128, device="cuda")
    print("=== PARTE A: Sub-codebooks por Faixa de Canais (K) em G=8 L2 ===", flush=True)
    for mtag, oname, tn in [
        ("3B", "qwen2.5:3b-instruct-q8_0", "blk.14.ffn_gate.weight"),
        ("14B", "qwen2.5:14b", "blk.24.ffn_gate.weight"),
    ]:
        gguf = find_ollama_blob(oname)
        _, t_infos, data_off = parse_gguf_header_only(gguf)
        with open(gguf, "rb") as gf:
            w = load_tensor_any(gf, data_off, t_infos[tn], to_cuda=True)
        print(f"\n[{mtag} {tn} {tuple(w.shape)}]", flush=True)
        for nb in (1, 4, 8):
            cos, sqnr, kb = test_channel_bands(w, h128, 2, nb)
            print(f"  G=8 L2 ({nb} faixas de canais) | cb={kb:5.1f} KB | CosSim={cos:.6f} | SQNR={sqnr:5.2f} dB", flush=True)
        del w
        torch.cuda.empty_cache()

    print("\n=== PARTE B: KL-Divergence, Top-1 Agreement e PPL no Qwen2.5-3B (vs Q8_0) ===", flush=True)
    blob_3b = find_ollama_blob("qwen2.5:3b-instruct-q8_0")
    meta, _, _ = parse_gguf_header_only(blob_3b)
    tok = GGUFBPE(meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.merges"])
    texts = [
        "def has_close_elements(numbers, threshold):\n    for idx, elem in enumerate(numbers):\n        for idx2, elem2 in enumerate(numbers):\n            if idx != idx2 and abs(elem - elem2) < threshold:\n                return True\n    return False\n",
        "In linear algebra, the Singular Value Decomposition (SVD) factorizes a real or complex matrix into unitary and diagonal matrices, enabling low-rank approximation and PCA.",
        "Question: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether? Answer: 48 + 24 = 72.",
        "SELECT u.id, u.email, COUNT(o.id) AS total_orders FROM users u INNER JOIN orders o ON o.user_id = u.id WHERE o.status = 'paid' GROUP BY u.id ORDER BY total_orders DESC LIMIT 10;",
        "O teorema central do limite estabelece que a soma de variaveis aleatorias independentes e identicamente distribuidas tende a uma distribuicao normal conforme o numero de amostras cresce.",
        "Vector quantization compresses neural network weights by grouping channels and mapping each residual vector to its nearest centroid across multiple stages, minimizing quantization error.",
        "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    return quicksort([x for x in arr if x < pivot]) + [x for x in arr if x == pivot] + quicksort([x for x in arr if x > pivot])\n",
        "FlashAttention avoids materializing the quadratic N x N attention matrix in HBM by tiling queries, keys, and values inside fast on-chip SRAM with online softmax rescaling.",
    ] * 2
    seqs = []
    pad = tok.encode(" ")[0]
    for tx in texts[:16]:
        ids = tok.encode(tx)[:64]
        if len(ids) < 64:
            ids = ids + [pad] * (64 - len(ids))
        seqs.append(ids)
    batch_t = torch.tensor(seqs, dtype=torch.long)

    t0 = time.time()
    ref_logits = get_ref_logits_gguf(blob_3b, seqs)
    print(f"Ref Q8_0 logits ready in {time.time()-t0:.1f}s", flush=True)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    for prof in ("p1", "p2", "p3b", "p3c"):
        t1 = time.time()
        lg = eval_hpkia_logits(os.path.join(base_dir, f"qwen25_3b_{prof}.hpkia"), seqs)
        ref_ppl, ppl, kl, top1 = compute_metrics(ref_logits, lg, batch_t)
        print(f"  3B {prof:3s} | Ref PPL={ref_ppl:.3f} | PPL={ppl:8.3f} | D_KL={kl:8.5f} | Top-1={top1:6.2f}% ({time.time()-t1:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
