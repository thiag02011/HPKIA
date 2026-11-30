import json
import os
import struct
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from hpllm_7b_bench import parse_gguf_header_only
from qwen25_e2e_bench import GGUFBPE, apply_rope
from hpkia_e2e_suite import find_ollama_blob
from hpkia_v2_engine import HPKIAV2Runtime
from run_lote1_3b import get_ref_logits_b1
from test_channel_cb_and_kl import eval_hpkia_logits, compute_metrics
from eval_3b_compare import eval_gsm8k_fast, eval_ruler_4k


def save_kd_hpkia_g8(src_path: str, dst_path: str, cb_map: dict):
    with open(src_path, "rb") as f:
        assert f.read(5) == b"HPKIA"
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        dstart = f.tell()
        idx_list = hdr["index"]

        # Read all blobs and replace tl*/th* for updated layers
        blobs = []
        for e in idx_list:
            name = e["name"]
            f.seek(dstart + e["off"])
            raw = f.read(e["len"])
            if ".tl" in name or ".th" in name:
                base, suffix = name.rsplit(".", 1)
                if base in cb_map:
                    st = int(suffix[2:])
                    cb_bf16 = cb_map[base][st].detach().to(torch.bfloat16).contiguous()
                    if suffix.startswith("tl"):
                        raw = cb_bf16[:, 0:4].contiguous().view(torch.int64).squeeze(-1).cpu().numpy().tobytes()
                    else:
                        raw = cb_bf16[:, 4:8].contiguous().view(torch.int64).squeeze(-1).cpu().numpy().tobytes()
            blobs.append((name, e["kind"], e["rows"], e["cols"], raw))

    new_idx = []
    cur_off = 0
    tmp_path = dst_path + ".tmp"
    with open(tmp_path, "wb") as df:
        for name, kind, rows, cols, raw in blobs:
            df.write(raw)
            new_idx.append({"name": name, "kind": kind, "rows": rows, "cols": cols, "off": cur_off, "len": len(raw)})
            cur_off += len(raw)
    new_hdr = json.dumps({"meta": hdr["meta"], "index": new_idx}).encode("utf-8")
    with open(dst_path, "wb") as out_f, open(tmp_path, "rb") as df:
        out_f.write(b"HPKIA")
        out_f.write(struct.pack("<Q", len(new_hdr)))
        out_f.write(new_hdr)
        while True:
            ch = df.read(16 * 1024 * 1024)
            if not ch: break
            out_f.write(ch)
    os.remove(tmp_path)
    print(f"Saved KD model -> {dst_path} ({os.path.getsize(dst_path)/(1024**2):.2f} MB)", flush=True)


def run_v12_kd_on_g8(src_path: str, dst_path: str, ref_logits: torch.Tensor, seqs: list):
    print(f"Running V12 Codebook KD (50 steps) on {os.path.basename(src_path)}...", flush=True)
    t0 = time.time()
    rt = HPKIAV2Runtime(src_path, max_seq=128, kv_fp8=False)

    # Read raw unpacked i0/i1/i2 indices from file for differentiable lookup
    with open(src_path, "rb") as f:
        assert f.read(5) == b"HPKIA"
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        dstart = f.tell()
        idx_map = {e["name"]: e for e in hdr["index"]}
        raw_idxs = {}
        for name, o in rt.objs.items():
            if o["kind"].startswith("rvq_g8_"):
                st = o["stages"]
                arr = []
                for s_i in range(st):
                    e = idx_map[f"{name}.i{s_i}"]
                    f.seek(dstart + e["off"])
                    arr.append(torch.from_numpy(np.frombuffer(f.read(e["len"]), dtype=np.uint8).copy()).cuda())
                raw_idxs[name] = arr

    params = []
    cb_map = {}
    for name, o in rt.objs.items():
        if o["kind"].startswith("rvq_g8_"):
            st = o["stages"]
            p_list = []
            for s_i in range(st):
                cb8 = torch.cat([o["tl"][s_i].view(torch.bfloat16).view(256, 4), o["th"][s_i].view(torch.bfloat16).view(256, 4)], dim=1).float().clone()
                p_list.append(torch.nn.Parameter(cb8))
            cb_map[name] = p_list
            params.extend(p_list)

    opt = torch.optim.AdamW(params, lr=5e-3)

    lm_w = rt.lm_head["w"].view(rt.lm_head["rows"], rt.lm_head["cols"]).to(torch.bfloat16)
    sc = rt.lm_head["s"]
    lm_w = (lm_w.view(rt.lm_head["rows"], -1, rt.lm_head["cols"] // (sc.numel() // rt.lm_head["rows"])) * sc.view(rt.lm_head["rows"], -1, 1).to(torch.bfloat16)).view(rt.lm_head["rows"], rt.lm_head["cols"])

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
                ixs = raw_idxs[tname]
                wu = cbs[0][ixs[0].long()]
                for s_i in range(1, len(cbs)):
                    wu = wu + cbs[s_i][ixs[s_i].long()]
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

    save_kd_hpkia_g8(src_path, dst_path, cb_map)
    del rt, opt, params, cb_map, fp8_w, raw_idxs
    torch.cuda.empty_cache()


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
        seqs.append((tok.encode(tx) + [pad] * 64)[:64])
    batch_t = torch.tensor(seqs, dtype=torch.long)

    p_v11 = os.path.join(base_dir, "qwen25_3b_v11.hpkia")
    p_v11_kd = os.path.join(base_dir, "qwen25_3b_v11_kd.hpkia")
    if not os.path.exists(p_v11_kd):
        ref_logits = get_ref_logits_b1(blob_3b, seqs)
        run_v12_kd_on_g8(p_v11, p_v11_kd, ref_logits, seqs)
    else:
        ref_logits = get_ref_logits_b1(blob_3b, seqs)

    out = {}
    for tag, path in [("V11_GPTQ_G8L3", p_v11), ("V11_V12_KD", p_v11_kd)]:
        lg = eval_hpkia_logits(path, seqs)
        _, _, kl, top1 = compute_metrics(ref_logits, lg, batch_t)

        # V16 Buckets speed (256 vs 4096) + GSM8K (30) + RULER 4K (8)
        rt256 = HPKIAV2Runtime(path, max_seq=256, kv_fp8=False)
        _, tps256 = rt256.generate_greedy("<|im_start|>user\nWrite Fibonacci in Python.<|im_end|>\n<|im_start|>assistant\n", max_new_tokens=80)
        del rt256; torch.cuda.empty_cache()

        rt = HPKIAV2Runtime(path, max_seq=4096, kv_fp8=False)
        _, tps4k = rt.generate_greedy("<|im_start|>user\nWrite Fibonacci in Python.<|im_end|>\n<|im_start|>assistant\n", max_new_tokens=80)
        gen_fn = lambda pr, mt, st: rt.generate_greedy(pr, max_new_tokens=mt, stop_strs=st)[0]
        gsm = eval_gsm8k_fast(gen_fn, tag, limit=30)
        rul = eval_ruler_4k(gen_fn, rt.tok, tag)
        del rt; torch.cuda.empty_cache()

        out[tag] = {
            "mb": round(os.path.getsize(path) / (1024 ** 2), 1),
            "d_kl": round(kl, 5),
            "top1": round(top1, 2),
            "tps_bucket256": round(tps256, 2),
            "tps_fixed4k": round(tps4k, 2),
            "gsm8k": gsm,
            "ruler4k": rul,
        }
        print(f"  [{tag}] D_KL={kl:.5f} | Top-1={top1:.2f}% | 256={tps256:.2f} tok/s | GSM8K={gsm['exact_match']}% | RULER4K={rul['score']}%", flush=True)

    with open(os.path.join(base_dir, "v11_v12_v16_3b_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("[DONE V11+V12+V16]", flush=True)


if __name__ == "__main__":
    main()
