# Copyright 2026 HPKIA Authors
# SPDX-License-Identifier: Apache-2.0

"""Thin NDJSON IPC Worker Bridge for HPKIA v2.1 Control Plane (Go -> Python/Triton v2.0).

Protocol (1 JSON object per line over stdin/stdout; all diagnostics go to stderr):
  -> {"cmd":"load", "cartridge_path":"...", "max_seq":8192|"auto", "kv_dtype":"auto"|"fp8"|"bf16", "prefill_mode":"auto"|"full"|"chunk512", "moe_dyn_thresh":-1.0}
  <- {"ok":true, "type":"loaded", "status":{...}}

  -> {"cmd":"status"}
  <- {"ok":true, "type":"status", "status":{...}}

  -> {"cmd":"generate", "prompt":"...", "max_tokens":512, "temperature":0.0, "top_p":0.95, "top_k":0, "repeat_penalty":1.0, "stop":[...]}
  <- {"ok":true, "type":"token", "text":"..."}   (0..N times)
  <- {"ok":true, "type":"done", "stats":{"prompt_tokens":..., "completion_tokens":..., "prefill_ns":..., "eval_ns":...}}

  -> {"cmd":"shutdown"}
  <- {"ok":true, "type":"bye"}

This exact NDJSON wire contract is designed to be replaced drop-in by the native
C++20/CUDA/HIP `hpkia-worker-v3` binary without modifying the Go Control Plane.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

# Isolate stdout strictly for NDJSON frames; redirect all library prints to stderr.
_IPC_OUT = sys.stdout
sys.stdout = sys.stderr

# Optional fallback path to sibling `main v2` if `hpkia-v2` is not pip-installed yet.
_V2_SIBLING = Path(__file__).resolve().parents[2] / "main v2"
if _V2_SIBLING.is_dir() and str(_V2_SIBLING) not in sys.path:
    sys.path.insert(0, str(_V2_SIBLING))

import torch  # noqa: E402
from engine.v2_triton.dense_runtime import DenseRuntime  # noqa: E402
from engine.v2_triton.format import read_hpkia_header  # noqa: E402
from engine.v2_triton.moe_runtime import MoERuntime  # noqa: E402


def _emit(payload: Dict[str, Any]) -> None:
    _IPC_OUT.write(json.dumps(payload, ensure_ascii=False) + "\n")
    _IPC_OUT.flush()


class WorkerState:
    def __init__(self) -> None:
        self.runtime: Optional[Any] = None
        self.cartridge_path: str = ""
        self.arch: str = ""
        self.profile: str = ""

    def unload(self) -> None:
        if self.runtime is not None:
            self.runtime = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        self.cartridge_path = ""
        self.arch = ""
        self.profile = ""

    def status_dict(self) -> Dict[str, Any]:
        free_mb = 0
        if torch.cuda.is_available():
            try:
                free_mb = int(torch.cuda.mem_get_info()[0] / (1024 ** 2))
            except Exception:
                free_mb = 0
        if self.runtime is None:
            return {
                "loaded": False,
                "cartridge_path": "",
                "arch": "",
                "profile": "",
                "max_seq": 0,
                "kv_dtype": "",
                "prefill_mode": "",
                "free_vram_mb": free_mb,
                "engine_version": "v2.0-triton",
            }
        kv_dtype = "fp8" if getattr(self.runtime, "kv_fp8", True) else "bf16"
        pm = str(getattr(self.runtime, "prefill_mode", "full")).lower()
        if "chunk" in pm:
            pm = "chunk512"
        else:
            pm = "full"
        return {
            "loaded": True,
            "cartridge_path": self.cartridge_path,
            "arch": self.arch,
            "profile": self.profile,
            "max_seq": int(getattr(self.runtime, "max_seq", 0)),
            "kv_dtype": kv_dtype,
            "prefill_mode": pm,
            "free_vram_mb": free_mb,
            "engine_version": "v2.0-triton",
        }

    def load(self, req: Dict[str, Any]) -> Dict[str, Any]:
        path = str(req["cartridge_path"])
        max_seq = req.get("max_seq", "auto")
        if isinstance(max_seq, int) and max_seq <= 0:
            max_seq = "auto"
        kv_dtype = str(req.get("kv_dtype") or "auto").lower()
        prefill_mode = str(req.get("prefill_mode") or "auto").lower()
        dyn_thresh = req.get("moe_dyn_thresh", "auto")

        self.unload()
        header, _ = read_hpkia_header(path)
        self.arch = header.meta.arch
        self.profile = header.meta.profile
        self.cartridge_path = os.path.abspath(path)

        if self.arch == "qwen2moe":
            self.runtime = MoERuntime(
                hpkia_path=self.cartridge_path,
                max_seq=max_seq,
                kv_fp8=kv_dtype,
                prefill_mode=prefill_mode,
                dyn_thresh=dyn_thresh,
                verbose=False,
            )
        else:
            self.runtime = DenseRuntime(
                hpkia_path=self.cartridge_path,
                max_seq=max_seq,
                kv_fp8=kv_dtype,
                prefill_mode=prefill_mode,
                verbose=False,
            )
        return self.status_dict()

    def generate(self, req: Dict[str, Any]) -> Dict[str, Any]:
        if self.runtime is None:
            raise RuntimeError("No cartridge loaded in worker.")

        prompt = str(req.get("prompt", ""))
        max_tokens = int(req.get("max_tokens", 512) or 512)
        temp = float(req.get("temperature", 0.0) or 0.0)
        top_p = float(req.get("top_p", 0.95) or 0.95)
        top_k = int(req.get("top_k", 0) or 0)
        repeat_penalty = float(req.get("repeat_penalty", 1.0) or 1.0)
        stops = req.get("stop") or []

        prompt_ids = self.runtime.tok.encode(prompt)
        t0 = time.perf_counter_ns()
        first_tok_ns: Optional[int] = None
        chunks = 0

        for piece in self.runtime.generate_stream(
            prompt=prompt,
            max_tokens=max_tokens,
            temp=temp,
            top_p=top_p,
            stop_strs=stops,
            top_k=top_k,
            repetition_penalty=repeat_penalty,
        ):
            if first_tok_ns is None:
                first_tok_ns = time.perf_counter_ns()
            chunks += 1
            _emit({"ok": True, "type": "token", "text": piece})

        t_end = time.perf_counter_ns()
        prefill_ns = (first_tok_ns - t0) if first_tok_ns is not None else (t_end - t0)
        eval_ns = (t_end - first_tok_ns) if first_tok_ns is not None else 0
        comp_tokens = int(getattr(self.runtime, "_last_tokens", chunks))
        return {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": comp_tokens,
            "prefill_ns": max(0, int(prefill_ns)),
            "eval_ns": max(0, int(eval_ns)),
        }


def main() -> None:
    state = WorkerState()
    _emit({"ok": True, "type": "ready", "engine_version": "v2.0-triton"})

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            cmd = str(req.get("cmd", "")).lower()
            if cmd == "load":
                status = state.load(req)
                _emit({"ok": True, "type": "loaded", "status": status})
            elif cmd == "status":
                _emit({"ok": True, "type": "status", "status": state.status_dict()})
            elif cmd == "generate":
                stats = state.generate(req)
                _emit({"ok": True, "type": "done", "stats": stats})
            elif cmd == "unload":
                state.unload()
                _emit({"ok": True, "type": "unloaded", "status": state.status_dict()})
            elif cmd == "shutdown":
                state.unload()
                _emit({"ok": True, "type": "bye"})
                break
            else:
                _emit({"ok": False, "type": "error", "error": f"unknown cmd: {cmd!r}"})
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            _emit({"ok": False, "type": "error", "error": str(exc)})


if __name__ == "__main__":
    main()
