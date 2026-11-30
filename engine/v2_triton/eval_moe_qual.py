import argparse
import os
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

import torch
from datasets import load_dataset

from hpllm_7b_bench import parse_gguf_header_only
from qwen25_e2e_bench import GGUFBPE
from gpu_rvq_fwht_bench import make_hadamard_matrix
from moe_hpkia import QwenMoERuntime, DEFAULT_MOE_GGUF, DEFAULT_MOE_ASYM
from eval_moe_asym_quick import prefill_moe_chunked
from eval_14b_suite import eval_gsm8k, run_humaneval_code


def make_gen_fn(rt: QwenMoERuntime, tok: GGUFBPE, h128_f32: torch.Tensor):
    eos_set = {151643, 151645}

    @torch.no_grad()
    def gen_fn(prompt: str, max_new: int, stop_strs):
        ids = tok.encode(prompt)
        if len(ids) > rt.max_seq - max_new - 4:
            ids = ids[-(rt.max_seq - max_new - 4):]
        last_logits = prefill_moe_chunked(rt, h128_f32, ids, start_pos=0, chunk_size=1024, collect_last_k=0)
        cur_pos = len(ids)
        gen = [int(torch.argmax(last_logits).item())]
        for _ in range(max_new - 1):
            if gen[-1] in eos_set or cur_pos >= rt.max_seq - 1:
                break
            if stop_strs and len(gen) % 4 == 0:
                cur_txt = tok.decode(gen)
                if any(s in cur_txt for s in stop_strs):
                    break
            rt.x.copy_(rt.token_embd[gen[-1]].cuda())
            rt.pos_t.fill_(cur_pos)
            rt.graph_solo.replay()
            gen.append(int(torch.argmax(rt.logits).item()))
            cur_pos += 1
        out = tok.decode([t for t in gen if t not in eos_set])
        if stop_strs:
            for s in stop_strs:
                if s in out:
                    out = out.split(s, 1)[0]
        return out

    return gen_fn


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
    ap.add_argument("--hpkia", default=DEFAULT_MOE_ASYM, help="Path to .hpkia cartridge")
    ap.add_argument("--tag", default="moe_asym_dyn04", help="Label for benchmark output")
    args = ap.parse_args()

    meta, _, _ = parse_gguf_header_only(DEFAULT_MOE_GGUF)
    tok = GGUFBPE(meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.merges"])
    rt = QwenMoERuntime(args.hpkia, max_seq=1024, dyn_thresh=0.04)
    rt.recapture_solo_graph(0.04)
    h128_f32 = make_hadamard_matrix(128).cuda().float()
    gen_fn = make_gen_fn(rt, tok, h128_f32)

    he_res = eval_humaneval_chatml(gen_fn, args.tag, limit=40)
    gsm_res = eval_gsm8k(gen_fn, args.tag, limit=30)
    print(f"\n[MOE ASYM QUALITY SUMMARY ({args.tag})]")
    print(f"  HumanEval-40 (ChatML): {he_res}")
    print(f"  GSM8K-30 (4-shot):     {gsm_res}")


if __name__ == "__main__":
    main()
