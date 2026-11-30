import argparse
import os
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

from datasets import load_dataset
from hpkia_v2_engine import HPKIAV2Runtime
from eval_14b_suite import eval_gsm8k, run_humaneval_code


def eval_humaneval_chatml(gen_fn, tag: str, limit: int = 40):
    ds = load_dataset("openai/openai_humaneval", split="test").select(range(limit))
    passed = 0
    t0 = time.time()
    stops = ["```", "<|im_end|>", "<|endoftext|>", "\ndef ", "\nclass ", "\nif __name__"]
    for idx, ex in enumerate(ds):
        prompt_chat = (
            "<|im_start|>user\nComplete the following Python function. Return only the function body continuation.\n"
            f"```python\n{ex['prompt']}```<|im_end|>\n<|im_start|>assistant\n```python\n{ex['prompt']}"
        )
        comp = gen_fn(prompt_chat, 160, stops)
        full_code = ex["prompt"] + comp + "\n" + ex["test"] + f"\ncheck({ex['entry_point']})\n"
        if run_humaneval_code(full_code):
            passed += 1
        if (idx + 1) % 10 == 0 or idx == len(ds) - 1:
            print(f"  [HumanEval-ChatML {tag}] {idx+1}/{len(ds)} | pass@1={100*passed/(idx+1):.2f}% ({time.time()-t0:.1f}s)", flush=True)
    return {"total": len(ds), "passed": passed, "pass@1": round(100 * passed / len(ds), 2), "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hpkia", default=r"d:\Projects\Hiper compressor\main llm compressor\qwen25_14b_p3b_plus.hpkia")
    ap.add_argument("--tag", default="14b_p3b_plus")
    ap.add_argument("--max-seq", type=int, default=2048)
    ap.add_argument("--he-limit", type=int, default=40)
    ap.add_argument("--gsm-limit", type=int, default=30)
    args = ap.parse_args()

    rt = HPKIAV2Runtime(args.hpkia, max_seq=args.max_seq, kv_fp8=True)
    gen_fn = lambda p, mt, st: rt.generate_greedy(p, max_new_tokens=mt, stop_strs=st)[0]

    he_res = eval_humaneval_chatml(gen_fn, args.tag, limit=args.he_limit)
    gsm_res = eval_gsm8k(gen_fn, args.tag, limit=args.gsm_limit)
    print(f"\n[14B QUALITY SUMMARY ({args.tag})]")
    print(f"  HumanEval-{args.he_limit} (ChatML): {he_res}")
    print(f"  GSM8K-{args.gsm_limit} (4-shot):     {gsm_res}")


if __name__ == "__main__":
    main()
