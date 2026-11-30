import json
import os
import re
import subprocess
import sys
import time
import urllib.request

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import torch
from datasets import load_dataset

from hpkia_e2e_suite import find_ollama_blob
from hpkia_v2_engine import HPKIAV2Runtime, convert_to_hpkia_v2
from eval_14b_suite import GSM8K_4SHOT, extract_num, run_humaneval_code


def extract_python_block(txt: str, entry_point: str) -> str:
    m = re.search(r"```python\s*(.*?)```", txt, re.S)
    code = m.group(1) if m else txt
    return code


def eval_humaneval_chat(gen_fn, tag: str, limit: int = 40):
    ds = load_dataset("openai/openai_humaneval", split="test").select(range(limit))
    passed = 0
    t0 = time.time()
    for idx, ex in enumerate(ds):
        prompt = (
            "<|im_start|>system\nYou are an expert Python programmer. Complete the given Python function accurately. Output only the complete Python function inside a ```python code block.<|im_end|>\n"
            f"<|im_start|>user\nComplete this Python function:\n```python\n{ex['prompt']}```<|im_end|>\n<|im_start|>assistant\n```python\n"
        )
        out = gen_fn(prompt, 180, ["```", "<|im_end|>"])
        body = extract_python_block(out, ex["entry_point"])
        if f"def {ex['entry_point']}" in body:
            full_code = body + "\n" + ex["test"] + f"\ncheck({ex['entry_point']})\n"
        else:
            full_code = ex["prompt"] + body + "\n" + ex["test"] + f"\ncheck({ex['entry_point']})\n"
        if run_humaneval_code(full_code):
            passed += 1
        if (idx + 1) % 20 == 0 or idx == limit - 1:
            print(f"  [HumanEval {tag}] {idx+1}/{limit} | pass@1={100*passed/(idx+1):.1f}% ({time.time()-t0:.1f}s)", flush=True)
    return {"total": limit, "passed": passed, "pass@1": round(100 * passed / limit, 2), "seconds": round(time.time() - t0, 1)}


def eval_gsm8k_fast(gen_fn, tag: str, limit: int = 30):
    ds = load_dataset("openai/gsm8k", "main", split="test").select(range(limit))
    correct = 0
    t0 = time.time()
    for idx, ex in enumerate(ds):
        prompt = GSM8K_4SHOT + f"Question: {ex['question']}\nLet's think step by step.\n"
        out = gen_fn(prompt, 220, ["\nQuestion:", "<|im_end|>"])
        if extract_num(out) == extract_num(ex["answer"]) != "":
            correct += 1
        if (idx + 1) % 15 == 0 or idx == limit - 1:
            print(f"  [GSM8K {tag}] {idx+1}/{limit} | EM={100*correct/(idx+1):.1f}% ({time.time()-t0:.1f}s)", flush=True)
    return {"total": limit, "correct": correct, "exact_match": round(100 * correct / limit, 2), "seconds": round(time.time() - t0, 1)}


def eval_ruler_4k(gen_fn, tok, tag: str):
    filler = "The grass is green. The sky is blue. The sun is yellow. Water flows through rocky valleys. "
    filler_n = len(tok.encode(filler))
    copies = max(1, (3600 // 12) // max(filler_n, 1))
    ok, t0 = 0, time.time()
    for k in range(8):
        rng = np.random.RandomState(300 + k)
        if k < 4:
            keys = [f"K_{k}_{j}_{rng.randint(100,999)}" for j in range(4)]
            vals = [str(rng.randint(100000, 999999)) for _ in range(4)]
            chunks = [filler * copies for _ in range(12)]
            for j in range(4):
                chunks[j * 3] += f" Magic number for {keys[j]} is: {vals[j]}. "
            ctx = " ".join(chunks)
            prompt = f"<|im_start|>user\nFind the magic number for {keys[k % 4]}.\n\n{ctx}\n\nAnswer with only the number.<|im_end|>\n<|im_start|>assistant\n"
            gold = vals[k % 4]
        else:
            val = str(rng.randint(10000, 99999))
            names = [f"V{i}" for i in range(5)]
            rng.shuffle(names)
            chunks = [filler * copies for _ in range(12)]
            chunks[1] += f" VAR {names[0]} = {val}. "
            for j in range(1, 4):
                chunks[1 + j * 3] += f" VAR {names[j]} = VAR {names[j-1]}. "
            ctx = " ".join(chunks)
            prompt = f"<|im_start|>user\nTrack variables:\n\n{ctx}\n\nWhat is VAR {names[3]}? Answer with only the number.<|im_end|>\n<|im_start|>assistant\n"
            gold = val
        out = gen_fn(prompt, 24, ["<|im_end|>", "\n"])
        if gold in out:
            ok += 1
    return {"total": 8, "correct": ok, "score": round(100 * ok / 8, 2), "seconds": round(time.time() - t0, 1)}


def ollama_gen(model: str, prompt: str, max_tokens: int, stop=None):
    body = {"model": model, "prompt": prompt, "raw": True, "stream": False, "options": {"temperature": 0.0, "num_predict": max_tokens, "num_ctx": 4096}}
    if stop:
        body["options"]["stop"] = stop
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        d = json.loads(resp.read().decode("utf-8"))
        ec = d.get("eval_count", 0)
        ed = d.get("eval_duration", 1)
        tps = ec / (ed / 1e9) if ed > 0 else 0.0
        return d.get("response", ""), tps


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt_path = os.path.join(base_dir, "eval_3b_all_results.json")
    results = {}
    if os.path.exists(ckpt_path):
        with open(ckpt_path, "r", encoding="utf-8") as f:
            results = json.load(f)

    blob_3b = find_ollama_blob("qwen2.5:3b-instruct-q8_0")
    for prof in ("p3b", "p3c"):
        p = os.path.join(base_dir, f"qwen25_3b_{prof}.hpkia")
        if not os.path.exists(p):
            convert_to_hpkia_v2(blob_3b, p, prof)

    # 1. Measure HPKIA v2 on all 3B profiles (p1, p2, p3b, p3c)
    for prof in ("p1", "p2", "p3b", "p3c"):
        key = f"3b_{prof}_v2"
        if key in results:
            continue
        p = os.path.join(base_dir, f"qwen25_3b_{prof}.hpkia")
        rt = HPKIAV2Runtime(p, max_seq=4096, kv_fp8=False)
        # Speed check (decode tok/s + 512-tok prefill)
        t_p0 = time.perf_counter()
        rt.prefill_chunked([100] * 512, 0, 2048)
        torch.cuda.synchronize()
        prefill_512_s = round(time.perf_counter() - t_p0, 3)

        _, tps = rt.generate_greedy("<|im_start|>user\nWrite a Python function to compute Fibonacci iteratively.<|im_end|>\n<|im_start|>assistant\n", max_new_tokens=80)
        alloc_mb = round(torch.cuda.memory_allocated() / (1024 ** 2), 1)

        gen_fn = lambda pr, mt, st: rt.generate_greedy(pr, max_new_tokens=mt, stop_strs=st)[0]
        he = eval_humaneval_chat(gen_fn, key, limit=40)
        gsm = eval_gsm8k_fast(gen_fn, key, limit=30)
        rul = eval_ruler_4k(gen_fn, rt.tok, key)

        results[key] = {
            "disk_mb": round(os.path.getsize(p) / (1024 ** 2), 2),
            "vram_mb": alloc_mb,
            "tps": round(tps, 2),
            "prefill_512_s": prefill_512_s,
            "humaneval": he,
            "gsm8k": gsm,
            "ruler4k": rul,
        }
        with open(ckpt_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        del rt
        torch.cuda.empty_cache()

    # 2. Measure Ollama 3B baselines (q4_K_M and q8_0)
    from hpllm_7b_bench import parse_gguf_header_only
    meta, _, _ = parse_gguf_header_only(blob_3b)
    from qwen25_e2e_bench import GGUFBPE
    tok_3b = GGUFBPE(meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.merges"])

    for tag, mname in [("3b_q4km", "qwen2.5:3b"), ("3b_q8", "qwen2.5:3b-instruct-q8_0")]:
        if tag in results:
            continue
        _, tps = ollama_gen(mname, "<|im_start|>user\nWrite a Python function to compute Fibonacci iteratively.<|im_end|>\n<|im_start|>assistant\n", 80)
        gen_fn = lambda pr, mt, st, mn=mname: ollama_gen(mn, pr, mt, stop=st)[0]
        he = eval_humaneval_chat(gen_fn, tag, limit=40)
        gsm = eval_gsm8k_fast(gen_fn, tag, limit=30)
        rul = eval_ruler_4k(gen_fn, tok_3b, tag)
        results[tag] = {"tps": round(tps, 2), "humaneval": he, "gsm8k": gsm, "ruler4k": rul}
        with open(ckpt_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    # 3. Measure 14B p3b v2 speed (Antes vs Depois)
    if "14b_p3b_v2_speed" not in results:
        p14 = os.path.join(base_dir, "qwen25_14b_p3b.hpkia")
        rt14 = HPKIAV2Runtime(p14, max_seq=4096, kv_fp8=True)
        t_p0 = time.perf_counter()
        rt14.prefill_chunked([100] * 512, 0, 2048)
        torch.cuda.synchronize()
        p512 = round(time.perf_counter() - t_p0, 3)
        _, tps14 = rt14.generate_greedy("<|im_start|>user\nWrite a Python function to compute Fibonacci iteratively.<|im_end|>\n<|im_start|>assistant\n", max_new_tokens=80)
        results["14b_p3b_v2_speed"] = {"tps": round(tps14, 2), "prefill_512_s": p512, "vram_mb": round(torch.cuda.memory_allocated() / (1024 ** 2), 1)}
        with open(ckpt_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    print("[ALL DONE]", json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
