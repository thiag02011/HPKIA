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

"""Unified CLI for HPKIA v2.0: `python -m engine.v2_triton <pack|distill|chat|bench|inspect|repack-moe>`."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional, Union

from .bench_json import BenchmarkRunner
from .chat_cli import DEFAULT_SYSTEM_PROMPT, load_runtime, run_chat_cli
from .converter import check_model_support, convert_to_hpkia, repack_legacy_moe_pickle_to_binary
from .distiller import distill_hpkia
from .env_check import format_doctor_report, inspect_environment
from .format import read_hpkia_header


def _parse_int_or_auto(val: str) -> Union[int, str]:
    if str(val).lower() == "auto":
        return "auto"
    return int(val)


def _parse_float_or_auto(val: str) -> Union[float, str]:
    s = str(val).lower()
    if s in ("auto", "dyn0", "dyn04"):
        return s
    return float(val)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hpkia-v2",
        description="HPKIA v2.0 Open Reference Engine (Pack | Distill | Chat CLI | Bench JSON)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # pack
    p_pack = sub.add_parser("pack", help="Convert local GGUF / hf:// / ollama:// to pure binary .hpkia")
    p_pack.add_argument("source", help="Local .gguf path, hf://org/repo/file.gguf, or ollama://model")
    p_pack.add_argument("--out", "-o", required=True, help="Output .hpkia cartridge path")
    p_pack.add_argument(
        "--profile",
        default="p3c",
        choices=["p1", "p2", "p3a", "p3b", "p3b_plus", "p3c", "p3d", "p3d_plus", "moe_asym", "v11_gptq"],
        help="Asymmetric quantization profile (default: p3c)",
    )
    p_pack.add_argument("--n-hot", type=int, default=20, help="Hot L3 experts for moe_asym (default: 20)")
    p_pack.add_argument("--no-calibrate", action="store_true", help="Skip 32-prompt RMS activation calibration")
    p_pack.add_argument("--kmeans-iters", type=int, default=10, help="K-Means iterations per RVQ stage")

    # distill
    p_dist = sub.add_parser("distill", help="Refine .hpkia with V11 GPTQ-RVQ or V12 Codebook KD")
    p_dist.add_argument("src", help="Input .hpkia cartridge (or GGUF when --method v11_gptq)")
    p_dist.add_argument("--teacher", required=True, help="Teacher GGUF path or hf:// URI")
    p_dist.add_argument("--out", "-o", required=True, help="Output distilled .hpkia path")
    p_dist.add_argument("--method", default="v12_kd", choices=["v12_kd", "v11_gptq"])
    p_dist.add_argument("--steps", type=int, default=50, help="KD optimization steps (default: 50)")
    p_dist.add_argument("--lr", type=float, default=None, help="Learning rate override")
    p_dist.add_argument("--train-from", type=_parse_int_or_auto, default="auto", help="First trainable layer or 'auto'")
    p_dist.add_argument("--seq-len", type=int, default=48, help="Sequence length for KD")
    p_dist.add_argument("--max-seqs", type=int, default=16, help="Number of KD calibration sequences")
    p_dist.add_argument("--ref-cache", default=None, help="Optional teacher FP16 logits cache file")

    # chat
    p_chat = sub.add_parser("chat", help="Interactive streaming ChatML terminal session")
    p_chat.add_argument("hpkia", help="Path to .hpkia cartridge")
    p_chat.add_argument("--max-seq", type=_parse_int_or_auto, default="auto", help="Context length or 'auto'")
    p_chat.add_argument("--kv-dtype", default="auto", choices=["auto", "fp8", "bf16"])
    p_chat.add_argument("--prefill-mode", default="auto", choices=["auto", "full", "chunk512"])
    p_chat.add_argument("--dyn-thresh", type=_parse_float_or_auto, default="auto", help="MoE threshold (auto/dyn0/dyn04/float)")
    p_chat.add_argument("--temperature", type=float, default=0.0)
    p_chat.add_argument("--top-p", type=float, default=0.95)
    p_chat.add_argument("--top-k", type=int, default=0)
    p_chat.add_argument("--repetition-penalty", type=float, default=1.1, help="Repetition penalty (default: 1.1)")
    p_chat.add_argument("--keep-history", action="store_true", help="Keep multi-turn history instead of clearing after each reply")
    p_chat.add_argument("--max-tokens", type=int, default=512)
    p_chat.add_argument("--thinking", action="store_true", help="Enable Qwen3 <think> reasoning mode")
    p_chat.add_argument("--system", default=DEFAULT_SYSTEM_PROMPT, help="System prompt")

    # bench
    p_bench = sub.add_parser("bench", help="Run standardized benchmark suite and emit JSON report")
    p_bench.add_argument("hpkia", help="Path to .hpkia cartridge")
    p_bench.add_argument(
        "--tests",
        default="speed,prefill",
        help="Comma-separated tests: speed,prefill,humaneval,gsm8k,ruler8k,all",
    )
    p_bench.add_argument("--out", "-o", required=True, help="Output JSON report path")
    p_bench.add_argument("--max-seq", type=_parse_int_or_auto, default="auto")
    p_bench.add_argument("--kv-dtype", default="auto", choices=["auto", "fp8", "bf16"])
    p_bench.add_argument("--prefill-mode", default="auto", choices=["auto", "full", "chunk512"])
    p_bench.add_argument("--dyn-thresh", type=_parse_float_or_auto, default="auto")
    p_bench.add_argument("--he-limit", type=int, default=40)
    p_bench.add_argument("--gsm-limit", type=int, default=30)
    p_bench.add_argument("--gsm-max-tokens", type=int, default=512)
    p_bench.add_argument("--prefill-seq-len", type=int, default=512)
    p_bench.add_argument("--decode-tokens", type=int, default=64)

    # inspect
    p_insp = sub.add_parser("inspect", help="Inspect and validate .hpkia v2.0 binary header (CPU-only)")
    p_insp.add_argument("hpkia", help="Path to .hpkia cartridge")

    # repack-moe
    p_rep = sub.add_parser("repack-moe", help="Convert legacy pickle MoE .hpkia to pure binary HPKIA v2.0")
    p_rep.add_argument("legacy_hpkia", help="Legacy torch.save MoE .hpkia path")
    p_rep.add_argument("--out", "-o", required=True, help="Output pure binary .hpkia path")
    p_rep.add_argument("--gguf", default=None, help="Optional GGUF path to embed tokenizer vocab/merges")
    p_rep.add_argument("--kd-steps", type=int, default=0, help="Record kd_steps in binary header")

    # doctor
    p_doc = sub.add_parser("doctor", help="Check CPU, RAM, GPU, OS/architecture policy and Python/Triton deps")
    p_doc.add_argument("--json", action="store_true", help="Print full environment diagnostics as JSON")
    p_doc.add_argument("--allow-unsupported", action="store_true", help="Do not fail exit code on unsupported arch/OS")

    # check
    p_chk = sub.add_parser("check", help="Check if a GGUF/HF/Ollama model is structurally compatible with HPKIA v2")
    p_chk.add_argument("source", help="Local .gguf path, hf://org/repo/file.gguf, or ollama://model")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(line_buffering=True)
        except Exception:
            pass

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "pack":
        if args.profile in ("v11_gptq", "p3d", "p3d_plus"):
            res = distill_hpkia(
                src_hpkia=args.source,
                out_hpkia=args.out,
                teacher_gguf=args.source,
                method=args.profile,
            )
        else:
            res = convert_to_hpkia(
                source=args.source,
                out_path=args.out,
                profile=args.profile,
                n_hot=args.n_hot,
                calibrate=not args.no_calibrate,
                kmeans_iters=args.kmeans_iters,
            )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "distill":
        res = distill_hpkia(
            src_hpkia=args.src,
            out_hpkia=args.out,
            teacher_gguf=args.teacher,
            method=args.method,
            steps=args.steps,
            lr=args.lr,
            train_from=args.train_from,
            seq_len=args.seq_len,
            max_seqs=args.max_seqs,
            ref_cache_path=args.ref_cache,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "chat":
        run_chat_cli(
            hpkia_path=args.hpkia,
            max_seq=args.max_seq,
            kv_fp8=args.kv_dtype,
            prefill_mode=args.prefill_mode,
            dyn_thresh=args.dyn_thresh,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
            single_turn=not args.keep_history,
            max_tokens=args.max_tokens,
            thinking=args.thinking,
            system_prompt=args.system,
        )
        return 0

    if args.command == "bench":
        rt = load_runtime(
            args.hpkia,
            max_seq=args.max_seq,
            kv_fp8=args.kv_dtype,
            prefill_mode=args.prefill_mode,
            dyn_thresh=args.dyn_thresh,
        )
        runner = BenchmarkRunner(
            he_limit=args.he_limit,
            gsm_limit=args.gsm_limit,
            gsm_max_tokens=args.gsm_max_tokens,
            prefill_seq_len=args.prefill_seq_len,
            decode_gen_tokens=args.decode_tokens,
        )
        tests = [t.strip() for t in args.tests.split(",") if t.strip()]
        report = runner.run(rt, tests=tests)
        out_path = report.save(args.out)
        print(f"Saved validated benchmark report -> {out_path}")
        print(report.to_json(indent=2))
        return 0

    if args.command == "inspect":
        hdr, data_off = read_hpkia_header(args.hpkia)
        errors = hdr.validate()
        summary = {
            "valid_schema": len(errors) == 0,
            "schema_errors": errors,
            "data_offset_bytes": data_off,
            "tensor_blobs": len(hdr.index),
            "meta": {k: v for k, v in hdr.meta.to_dict().items() if k not in ("tokens", "merges")},
            "vocab_size": len(hdr.meta.tokens),
            "merges_count": len(hdr.meta.merges),
        }
        print(json.dumps(summary, indent=2))
        return 0 if not errors else 1

    if args.command == "repack-moe":
        res = repack_legacy_moe_pickle_to_binary(
            legacy_path=args.legacy_hpkia,
            out_path=args.out,
            gguf_for_tokenizer=args.gguf,
            kd_steps=args.kd_steps,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "doctor":
        env = inspect_environment()
        if args.json:
            print(json.dumps(env.to_dict(), indent=2))
        else:
            print(format_doctor_report(env))
        if env.supported or args.allow_unsupported:
            return 0
        return 1

    if args.command == "check":
        report = check_model_support(args.source)
        print(json.dumps(report, indent=2))
        return 0 if report.get("supported") else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
