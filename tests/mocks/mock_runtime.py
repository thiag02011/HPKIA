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

"""Deterministic CPU-only MockCartridgeRuntime implementing BaseCartridgeRuntime.

Allows fast TDD unit testing of `chat_cli.py`, `bench_json.py`, and CLI workflows
without requiring real multi-GB model files or GPU execution.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Union

from engine.v2_triton.contracts import BaseCartridgeRuntime, PREFILL_FREE_VRAM_THRESHOLD_MB
from engine.v2_triton.format import GGUFBPE
from tests.mocks.mock_gguf import build_byte_level_vocab


class MockCartridgeRuntime(BaseCartridgeRuntime):
    """In-memory mock runtime conforming strictly to BaseCartridgeRuntime."""

    def __init__(
        self,
        arch: str = "qwen3",
        profile: str = "p3c",
        cuda_free_mb: float = 483.0,
        vram_total_mb: float = 8151.0,
        size_mb: float = 5839.4,
        kd_steps: int = 0,
        decode_tps: float = 17.28,
        prefill_tps: float = 623.0,
        chunk512_cossim: float = 0.99989,
        responder: Optional[Callable[[str], str]] = None,
    ):
        self.arch = arch
        self.profile = profile
        self.cuda_free_mb = cuda_free_mb
        self.vram_total_mb = vram_total_mb
        self.size_mb = size_mb
        self.kd_steps = kd_steps
        self.decode_tps = decode_tps
        self.prefill_tps = prefill_tps
        self.chunk512_cossim = chunk512_cossim
        self.responder = responder

        self.path: str = "mock_qwen3_14b_p3c.hpkia"
        self.max_seq: int = 2048
        self.kv_fp8: bool = True
        self.prefill_mode: str = "Full" if cuda_free_mb >= PREFILL_FREE_VRAM_THRESHOLD_MB else "Chunk512"
        self.dyn_thresh: Optional[float] = (-1.0 if kd_steps > 0 else 0.04) if arch == "qwen2moe" else None
        tokens, merges = build_byte_level_vocab(512)
        self.tok = GGUFBPE(tokens, merges)
        self.prompts_seen: List[str] = []
        self._last_tps: float = decode_tps
        self._last_tokens: int = 0

    def load(
        self,
        path: str,
        max_seq: Union[int, str] = "auto",
        kv_fp8: bool = True,
        prefill_mode: str = "auto",
    ) -> "MockCartridgeRuntime":
        self.path = str(path)
        self.max_seq = 2048 if max_seq == "auto" else int(max_seq)
        self.kv_fp8 = bool(kv_fp8)
        if prefill_mode == "auto":
            self.prefill_mode = "Full" if self.cuda_free_mb >= PREFILL_FREE_VRAM_THRESHOLD_MB else "Chunk512"
        elif prefill_mode.lower() in ("full", "chunk512"):
            self.prefill_mode = "Full" if prefill_mode.lower() == "full" else "Chunk512"
        else:
            raise ValueError(f"Invalid prefill_mode: {prefill_mode}")
        return self

    def _default_response(self, prompt: str) -> str:
        if self.responder is not None:
            return self.responder(prompt)
        # Smart deterministic responses for bench_json tests:
        # 1. RULER needle retrieval
        m_key = re.search(r"find the magic number for (KEY_\S+?)\.", prompt)
        if m_key:
            key = m_key.group(1)
            m_val = re.search(rf"Special magic number for {re.escape(key)} is:\s*(\d+)", prompt)
            if m_val:
                return m_val.group(1)
        m_var = re.search(r"VAR ([A-Z0-9]+) = (\d+)\.", prompt)
        if m_var and "Track the variable assignments" in prompt:
            return m_var.group(2)
        # 2. GSM8K pattern
        if "Let's think step by step." in prompt:
            return "We calculate carefully.\n#### 42"
        # 3. HumanEval pattern
        if "Complete the following Python function" in prompt:
            return "    return True\n"
        return "Hello from HPKIA v2 mock runtime!"

    def generate_stream(
        self,
        prompt: str,
        max_tokens: int = 256,
        temp: float = 0.0,
        top_p: float = 0.95,
        stop_strs: Optional[Sequence[str]] = None,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
    ) -> Iterator[str]:
        self.prompts_seen.append(prompt)
        full_text = self._default_response(prompt)
        if stop_strs:
            for s in stop_strs:
                if s and s in full_text:
                    full_text = full_text.split(s, 1)[0]
        # Stream word-by-word to simulate realistic token streaming
        parts = re.findall(r"\S+\s*|\s+", full_text)
        emitted = 0
        for part in parts:
            if emitted >= max_tokens:
                break
            emitted += 1
            yield part
        self._last_tokens = emitted
        self._last_tps = self.decode_tps

    def benchmark_prefill(self, seq_len: int = 512, compare_chunk512: bool = True) -> Dict[str, Any]:
        ttft = round(seq_len / max(self.prefill_tps, 1e-6), 4)
        return {
            "mode": self.prefill_mode,
            "ttft_512_s": ttft,
            "tps": round(self.prefill_tps, 2),
            "chunk512_cossim": self.chunk512_cossim if compare_chunk512 else None,
        }

    def benchmark_decode(self, prompt_len: int = 32, gen_tokens: int = 64) -> Dict[str, Any]:
        return {
            "max_seq": self.max_seq,
            "tps": round(self.decode_tps, 2),
            "kv_fp8": self.kv_fp8,
            "dyn_thresh": self.dyn_thresh,
        }

    def stats(self) -> Dict[str, Any]:
        return {
            "gpu_name": "Mock RTX 5060 (8GB WDDM)",
            "vram_total_mb": self.vram_total_mb,
            "cuda_free_mb": self.cuda_free_mb,
            "cuda_allocated_mb": round(self.vram_total_mb - self.cuda_free_mb - 900.0, 2),
            "file": self.path,
            "size_mb": self.size_mb,
            "arch": self.arch,
            "profile": self.profile,
            "kd_steps": self.kd_steps,
            "max_seq": self.max_seq,
            "kv_fp8": self.kv_fp8,
            "prefill_mode": self.prefill_mode,
            "dyn_thresh": self.dyn_thresh,
            "last_tps": self._last_tps,
            "last_tokens": self._last_tokens,
        }
