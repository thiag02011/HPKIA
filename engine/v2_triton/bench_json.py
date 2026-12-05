# Copyright 2026 HPKIA Authors
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Original repository: https://github.com/thiag02011/HPKIA

"""HPKIA v2.0 Standardized Benchmark Suite & Deterministic JSON Report Generator.

Implements RF-05 and Acceptance Criterion 3:
  - Executes `speed`, `prefill` (with Full vs Chunk512 CosSim), `humaneval`, `gsm8k`, and `ruler8k`
  - Emits schema-validated `BenchmarkReportJSON` (`specs/hpkia_v2_bench.schema.json`)
  - Supports offline injected datasets for fast deterministic TDD validation
"""

from __future__ import annotations

import platform
import re
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import triton

from .env_check import inspect_environment
from .format import format_prompt_for_arch
from .contracts import (
    BaseCartridgeRuntime,
    BenchmarkReportJSON,
    BenchmarkSuite,
    CartridgeReport,
    DecodeReport,
    HardwareReport,
    PrefillReport,
    QualityReport,
)

GSM8K_4SHOT = """Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?
Let's think step by step.
There are 15 trees originally. Then there were 21 trees after some more were planted. So 21 - 15 = 6.
#### 6

Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?
Let's think step by step.
There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5.
#### 5

Question: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?
Let's think step by step.
Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39.
#### 39

Question: Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?
Let's think step by step.
Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8.
#### 8

"""


def run_humaneval_code(code: str, timeout_s: float = 3.0) -> bool:
    import tempfile
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            timeout=timeout_s,
            cwd=tempfile.gettempdir(),
        )
        return proc.returncode == 0
    except Exception:
        return False


def extract_num(txt: str) -> str:
    m = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", txt)
    if m:
        return m.group(1).replace(",", "")
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", txt)
    return nums[-1].replace(",", "") if nums else ""


def eval_humaneval_chatml(
    gen_fn: Callable[[str, int, Sequence[str]], str],
    limit: int = 40,
    items: Optional[Sequence[Dict[str, Any]]] = None,
    max_tokens: int = 160,
    arch: str = "qwen2",
    verbose: bool = True,
) -> Dict[str, Any]:
    if items is None:
        from datasets import load_dataset

        ds = list(load_dataset("openai/openai_humaneval", split="test").select(range(limit)))
    else:
        ds = list(items)[:limit]

    passed = 0
    t0 = time.time()
    stops = ["```", "<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "</s>", "\ndef ", "\nclass ", "\nif __name__"]
    for idx, ex in enumerate(ds):
        user_msg = (
            "Complete the following Python function. Return only the function body continuation.\n"
            f"```python\n{ex['prompt']}```"
        )
        prompt_chat = format_prompt_for_arch([{"role": "user", "content": user_msg}], system_prompt="", arch=arch) + f"```python\n{ex['prompt']}"
        comp = gen_fn(prompt_chat, max_tokens, stops)
        full_code = ex["prompt"] + comp + "\n" + ex["test"] + f"\ncheck({ex['entry_point']})\n"
        if run_humaneval_code(full_code):
            passed += 1
        if verbose and ((idx + 1) % 10 == 0 or idx == len(ds) - 1):
            print(f"  [HumanEval] {idx + 1}/{len(ds)} | pass@1={100.0 * passed / (idx + 1):.2f}%", flush=True)

    total = len(ds)
    return {
        "total": total,
        "passed": passed,
        "pass@1": round(100.0 * passed / max(total, 1), 2),
        "seconds": round(time.time() - t0, 2),
    }


def eval_gsm8k(
    gen_fn: Callable[[str, int, Sequence[str]], str],
    limit: int = 30,
    items: Optional[Sequence[Dict[str, Any]]] = None,
    max_tokens: int = 512,
    verbose: bool = True,
) -> Dict[str, Any]:
    if items is None:
        from datasets import load_dataset

        ds = list(load_dataset("openai/gsm8k", "main", split="test").select(range(limit)))
    else:
        ds = list(items)[:limit]

    correct = 0
    t0 = time.time()
    stops = ["\nQuestion:", "<|im_end|>", "<|endoftext|>"]
    for idx, ex in enumerate(ds):
        prompt = GSM8K_4SHOT + f"Question: {ex['question']}\nLet's think step by step.\n"
        out = gen_fn(prompt, max_tokens, stops)
        pred = extract_num(out)
        gold = extract_num(ex["answer"])
        if pred == gold and gold != "":
            correct += 1
        if verbose and ((idx + 1) % 10 == 0 or idx == len(ds) - 1):
            print(f"  [GSM8K] {idx + 1}/{len(ds)} | EM={100.0 * correct / (idx + 1):.2f}%", flush=True)

    total = len(ds)
    return {
        "total": total,
        "correct": correct,
        "exact_match": round(100.0 * correct / max(total, 1), 2),
        "seconds": round(time.time() - t0, 2),
    }


def build_ruler_8k_samples(
    tok: Any, target_tokens: int = 7600, n_multi_key: int = 6, n_var_track: int = 6, arch: str = "qwen2"
) -> List[Tuple[str, str, str]]:
    filler = (
        "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
        "Water flows downstream through rocky valleys and quiet forests under passing clouds. "
    )
    filler_n = max(len(tok.encode(filler)), 1)
    copies = max(1, (target_tokens // 18) // filler_n)
    samples: List[Tuple[str, str, str]] = []

    for k in range(n_multi_key):
        rng = np.random.RandomState(100 + k)
        keys = [f"KEY_{k}_{j}_{rng.randint(1000, 9999)}" for j in range(6)]
        vals = [str(rng.randint(100000, 999999)) for _ in range(6)]
        target_j = k % 6
        chunks = [filler * copies for _ in range(18)]
        for j in range(6):
            pos = (j * 3) % len(chunks)
            chunks[pos] += f" Special magic number for {keys[j]} is: {vals[j]}. "
        ctx = " ".join(chunks)
        prompt = format_prompt_for_arch(
            [
                {
                    "role": "user",
                    "content": (
                        f"Read the following text carefully and find the magic number for {keys[target_j]}.\n\n"
                        f"{ctx}\n\nWhat is the special magic number for {keys[target_j]}? Answer with only the number."
                    ),
                }
            ],
            system_prompt="",
            arch=arch,
        )
        samples.append(("multi_key", prompt, vals[target_j]))

    for k in range(n_var_track):
        rng = np.random.RandomState(200 + k)
        val = str(rng.randint(10000, 99999))
        names = [f"X{i}" for i in range(6)]
        rng.shuffle(names)
        stmts = [f"VAR {names[0]} = {val}."]
        for j in range(1, 5):
            stmts.append(f"VAR {names[j]} = VAR {names[j - 1]}.")
        chunks = [filler * copies for _ in range(18)]
        for j, st in enumerate(stmts):
            chunks[j * 3 + 1] += f" {st} "
        ctx = " ".join(chunks)
        prompt = format_prompt_for_arch(
            [
                {
                    "role": "user",
                    "content": (
                        f"Track the variable assignments in the text below.\n\n{ctx}\n\n"
                        f"What is the final numeric value of VAR {names[4]}? Answer with only the number."
                    ),
                }
            ],
            system_prompt="",
            arch=arch,
        )
        samples.append(("var_track", prompt, val))

    return samples


def eval_ruler_8k(
    gen_fn: Callable[[str, int, Sequence[str]], str],
    tok: Any,
    target_tokens: int = 7600,
    n_multi_key: int = 6,
    n_var_track: int = 6,
    arch: str = "qwen2",
    verbose: bool = True,
) -> Dict[str, Any]:
    samples = build_ruler_8k_samples(
        tok, target_tokens=target_tokens, n_multi_key=n_multi_key, n_var_track=n_var_track, arch=arch
    )
    ok = 0
    t0 = time.time()
    for idx, (kind, prompt, gold) in enumerate(samples):
        out = gen_fn(prompt, 32, ["<|im_end|>", "<|eot_id|>", "</s>", "\n"])
        if gold in out:
            ok += 1
        if verbose:
            print(f"  [RULER-8K] {idx + 1}/{len(samples)} ({kind}) | hit={gold in out}", flush=True)
    total = len(samples)
    return {
        "total": total,
        "correct": ok,
        "score": round(100.0 * ok / max(total, 1), 2),
        "seconds": round(time.time() - t0, 2),
    }


class BenchmarkRunner(BenchmarkSuite):
    """Implements BenchmarkSuite (Section 9) emitting schema-validated BenchmarkReportJSON."""

    VALID_TESTS = ("speed", "prefill", "humaneval", "gsm8k", "ruler8k")

    def __init__(
        self,
        he_limit: int = 40,
        gsm_limit: int = 30,
        gsm_max_tokens: int = 512,
        prefill_seq_len: int = 512,
        decode_gen_tokens: int = 64,
        ruler_target_tokens: int = 7600,
        ruler_samples_per_task: int = 6,
        humaneval_items: Optional[Sequence[Dict[str, Any]]] = None,
        gsm8k_items: Optional[Sequence[Dict[str, Any]]] = None,
        verbose: bool = True,
    ):
        self.he_limit = he_limit
        self.gsm_limit = gsm_limit
        self.gsm_max_tokens = gsm_max_tokens
        self.prefill_seq_len = prefill_seq_len
        self.decode_gen_tokens = decode_gen_tokens
        self.ruler_target_tokens = ruler_target_tokens
        self.ruler_samples_per_task = ruler_samples_per_task
        self.humaneval_items = humaneval_items
        self.gsm8k_items = gsm8k_items
        self.verbose = verbose

    def run(
        self,
        runtime: BaseCartridgeRuntime,
        tests: Sequence[str] = ("speed", "prefill"),
    ) -> BenchmarkReportJSON:
        requested = [t.strip().lower() for t in tests if t.strip()]
        if "all" in requested:
            requested = list(self.VALID_TESTS)
        for t in requested:
            if t not in self.VALID_TESTS:
                raise ValueError(f"Unknown benchmark test {t!r}. Valid: {self.VALID_TESTS}")

        st = runtime.stats()
        pf_mode = str(st.get("prefill_mode", "N/A"))
        pf_ttft: Optional[float] = None
        pf_tps: Optional[float] = None
        pf_cossim: Optional[float] = None
        dec_tps: Optional[float] = None

        if "prefill" in requested and hasattr(runtime, "benchmark_prefill"):
            pf_res = runtime.benchmark_prefill(seq_len=self.prefill_seq_len, compare_chunk512=True)
            pf_mode = str(pf_res.get("mode", pf_mode))
            pf_ttft = pf_res.get("ttft_512_s")
            pf_tps = pf_res.get("tps")
            pf_cossim = pf_res.get("chunk512_cossim")

        if "speed" in requested and hasattr(runtime, "benchmark_decode"):
            dec_res = runtime.benchmark_decode(prompt_len=32, gen_tokens=self.decode_gen_tokens)
            dec_tps = dec_res.get("tps")

        def gen_fn(prompt: str, max_toks: int, stop_strs: Sequence[str]) -> str:
            return "".join(runtime.generate_stream(prompt, max_tokens=max_toks, temp=0.0, stop_strs=stop_strs))

        he_score: Optional[float] = None
        gsm_score: Optional[float] = None
        ruler_score: Optional[float] = None
        details: Dict[str, Any] = {}

        arch = str(st.get("arch", "qwen2"))
        if "humaneval" in requested:
            he_res = eval_humaneval_chatml(
                gen_fn, limit=self.he_limit, items=self.humaneval_items, arch=arch, verbose=self.verbose
            )
            he_score = he_res["pass@1"]
            details["humaneval"] = he_res

        if "gsm8k" in requested:
            gsm_res = eval_gsm8k(
                gen_fn,
                limit=self.gsm_limit,
                items=self.gsm8k_items,
                max_tokens=self.gsm_max_tokens,
                verbose=self.verbose,
            )
            gsm_score = gsm_res["exact_match"]
            details["gsm8k"] = gsm_res

        if "ruler8k" in requested:
            tok = getattr(runtime, "tok", None)
            if tok is None:
                raise RuntimeError("Runtime must expose `.tok` tokenizer for RULER-8K evaluation.")
            ruler_res = eval_ruler_8k(
                gen_fn,
                tok,
                target_tokens=self.ruler_target_tokens,
                n_multi_key=self.ruler_samples_per_task,
                n_var_track=self.ruler_samples_per_task,
                arch=arch,
                verbose=self.verbose,
            )
            ruler_score = ruler_res["score"]
            details["ruler8k"] = ruler_res

        st_post = runtime.stats()
        sys_env = inspect_environment()
        report = BenchmarkReportJSON(
            hardware=HardwareReport(
                gpu_name=str(st_post.get("gpu_name", "Unknown")),
                vram_total_mb=float(st_post.get("vram_total_mb", 0.0)),
                cuda_free_mb=float(st_post.get("cuda_free_mb", 0.0)),
                cuda_allocated_mb=float(st_post.get("cuda_allocated_mb", 0.0)),
                platform=platform.platform(),
                torch_version=str(torch.__version__),
                triton_version=str(triton.__version__),
                cpu_name=sys_env.cpu_name,
                cpu_arch=sys_env.cpu_arch,
                cpu_cores=sys_env.cpu_cores,
                ram_total_mb=sys_env.ram_total_mb,
                gpu_vendor=sys_env.gpu_vendor,
                backend=sys_env.backend,
                support_status=sys_env.support_status,
            ),
            cartridge=CartridgeReport(
                file=str(st_post.get("file", "")),
                size_mb=float(st_post.get("size_mb", 0.0)),
                profile=str(st_post.get("profile", "")),
                arch=str(st_post.get("arch", "")),
                kd_steps=int(st_post.get("kd_steps", 0)),
            ),
            prefill=PrefillReport(
                mode=pf_mode,
                ttft_512_s=pf_ttft,
                tps=pf_tps,
                chunk512_cossim=pf_cossim,
            ),
            decode=DecodeReport(
                max_seq=int(st_post.get("max_seq", 2048)),
                tps=dec_tps,
                kv_fp8=bool(st_post.get("kv_fp8", True)),
                dyn_thresh=st_post.get("dyn_thresh"),
            ),
            quality=QualityReport(
                humaneval_pass1=he_score,
                gsm8k_em=gsm_score,
                ruler8k_score=ruler_score,
                details=details,
            ),
        )
        errors = report.validate()
        if errors:
            raise ValueError(f"Generated BenchmarkReportJSON failed schema validation: {errors}")
        return report
