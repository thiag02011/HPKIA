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

"""Synthetic GGUF v3 generator for fast, deterministic TDD tests (Dense Qwen2/Qwen3 & MoE).

Generates real binary GGUF files readable by `parse_gguf_header_only`, `load_tensor_any`,
`load_3d_experts_bf16`, `converter.py`, and `distiller.py` without requiring multi-GB downloads.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Union

import numpy as np
import torch

from engine.v2_triton.format import GGUFBPE


def build_byte_level_vocab(vocab_size: int = 512) -> Tuple[List[str], List[str]]:
    """Builds a valid GPT-2 byte-level vocabulary with ChatML & Qwen3 special tokens."""
    byte_enc = GGUFBPE._bytes_to_unicode()
    tokens: List[str] = [byte_enc[b] for b in range(256)]

    # Common readable multi-byte tokens via BPE merges
    common_words = [
        "def", "return", "True", "False", "None", "for", "in", "range", "if",
        "else", "user", "assistant", "system", "Question", "Answer", "####",
        "the", "and", "is", "of", "to", "Hello", "world", "python",
    ]
    merges: List[str] = []
    seen = set(tokens)
    for word in common_words:
        encoded = "".join(byte_enc[b] for b in word.encode("utf-8"))
        # Build progressive merges
        cur = encoded[0]
        for ch in encoded[1:]:
            nxt = cur + ch
            if nxt not in seen:
                merges.append(f"{cur} {ch}")
                tokens.append(nxt)
                seen.add(nxt)
            cur = nxt

    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    for sp in specials:
        if sp not in seen:
            tokens.append(sp)
            seen.add(sp)

    while len(tokens) < vocab_size:
        tok = f"<|extra_{len(tokens)}|>"
        tokens.append(tok)
    return tokens[:vocab_size], merges


def encode_q8_0(w_f32: np.ndarray) -> bytes:
    """Encodes a float32 array (numel divisible by 32) into genuine GGUF Q8_0 blocks (34B / 32 elems)."""
    flat = np.ascontiguousarray(w_f32, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(flat), axis=1, keepdims=True)
    d = np.where(amax > 1e-8, amax / 127.0, 1.0 / 127.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    qs = np.clip(np.round(flat / d_f32), -127, 127).astype(np.int8)

    out = bytearray(flat.shape[0] * 34)
    d_bytes = d.tobytes()
    q_bytes = qs.tobytes()
    for i in range(flat.shape[0]):
        out[i * 34 : i * 34 + 2] = d_bytes[i * 2 : i * 2 + 2]
        out[i * 34 + 2 : (i + 1) * 34] = q_bytes[i * 32 : (i + 1) * 32]
    return bytes(out)


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_gguf_kv(key: str, vtype: int, value: Any) -> bytes:
    buf = bytearray()
    buf.extend(_pack_gguf_str(key))
    buf.extend(struct.pack("<I", vtype))
    if vtype == 4:  # uint32
        buf.extend(struct.pack("<I", int(value)))
    elif vtype == 6:  # float32
        buf.extend(struct.pack("<f", float(value)))
    elif vtype == 8:  # string
        buf.extend(_pack_gguf_str(str(value)))
    elif vtype == 9:  # array of strings (elem_type=8)
        elem_type, items = value
        buf.extend(struct.pack("<IQ", elem_type, len(items)))
        for item in items:
            if elem_type == 8:
                buf.extend(_pack_gguf_str(str(item)))
            elif elem_type == 4:
                buf.extend(struct.pack("<I", int(item)))
            else:
                raise ValueError(f"Unsupported array elem_type={elem_type}")
    else:
        raise ValueError(f"Unsupported vtype={vtype}")
    return bytes(buf)


def _write_gguf_file(
    out_path: Union[str, Path],
    kv_entries: Sequence[Tuple[str, int, Any]],
    tensors: Sequence[Tuple[str, Tuple[int, ...], int, bytes]],
    alignment: int = 32,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    header = bytearray()
    header.extend(b"GGUF")
    header.extend(struct.pack("<IQQ", 3, len(tensors), len(kv_entries)))
    for k, vt, v in kv_entries:
        header.extend(_pack_gguf_kv(k, vt, v))

    # Compute aligned tensor offsets
    offsets: List[int] = []
    cur = 0
    for _name, _dims, _ttype, raw in tensors:
        aligned = ((cur + alignment - 1) // alignment) * alignment
        offsets.append(aligned)
        cur = aligned + len(raw)

    for (name, dims, ttype, _raw), off in zip(tensors, offsets):
        header.extend(_pack_gguf_str(name))
        header.extend(struct.pack("<I", len(dims)))
        header.extend(struct.pack(f"<{len(dims)}Q", *dims))
        header.extend(struct.pack("<IQ", ttype, off))

    pad_hdr = ((len(header) + alignment - 1) // alignment) * alignment - len(header)
    header.extend(b"\x00" * pad_hdr)

    with open(out_path, "wb") as f:
        f.write(header)
        written = 0
        for (_name, _dims, _ttype, raw), off in zip(tensors, offsets):
            if off > written:
                f.write(b"\x00" * (off - written))
                written = off
            f.write(raw)
            written += len(raw)
    return out_path


def write_synthetic_dense_gguf(
    out_path: Union[str, Path],
    arch: str = "qwen2",
    n_layers: int = 2,
    dim: int = 256,
    ffn_dim: int = 512,
    n_heads: int = 4,
    n_kv: int = 2,
    vocab_size: int = 512,
    qk_norm: bool = False,
    with_attn_bias: bool = True,
    seed: int = 42,
) -> Path:
    """Creates a minimal, mathematically valid Dense GGUF file (Qwen2 or Qwen3 with QK-Norm)."""
    rng = np.random.RandomState(seed)
    head_dim = dim // n_heads
    kv_dim = n_kv * head_dim
    tokens, merges = build_byte_level_vocab(vocab_size)

    kv_entries = [
        ("general.architecture", 8, arch),
        ("general.alignment", 4, 32),
        (f"{arch}.block_count", 4, n_layers),
        (f"{arch}.embedding_length", 4, dim),
        (f"{arch}.feed_forward_length", 4, ffn_dim),
        (f"{arch}.attention.head_count", 4, n_heads),
        (f"{arch}.attention.head_count_kv", 4, n_kv),
        (f"{arch}.attention.layer_norm_rms_epsilon", 6, 1e-6),
        (f"{arch}.rope.freq_base", 6, 1000000.0),
        ("tokenizer.ggml.tokens", 9, (8, tokens)),
        ("tokenizer.ggml.merges", 9, (8, merges)),
    ]

    tensors: List[Tuple[str, Tuple[int, ...], int, bytes]] = []

    def add_q8(name: str, rows: int, cols: int, scale: float = 0.08):
        w = (rng.randn(rows, cols) * scale).astype(np.float32)
        # GGUF dims order is (cols, rows)
        tensors.append((name, (cols, rows), 8, encode_q8_0(w)))

    def add_f32_1d(name: str, length: int, val_scale: float = 0.0, offset: float = 1.0):
        arr = (offset + rng.randn(length) * val_scale).astype(np.float32)
        tensors.append((name, (length,), 0, arr.tobytes()))

    add_q8("token_embd.weight", vocab_size, dim, scale=0.1)
    for i in range(n_layers):
        p = f"blk.{i}"
        add_f32_1d(f"{p}.attn_norm.weight", dim, val_scale=0.05, offset=1.0)
        add_q8(f"{p}.attn_q.weight", dim, dim)
        add_q8(f"{p}.attn_k.weight", kv_dim, dim)
        add_q8(f"{p}.attn_v.weight", kv_dim, dim)
        add_q8(f"{p}.attn_output.weight", dim, dim)
        if with_attn_bias:
            add_f32_1d(f"{p}.attn_q.bias", dim, val_scale=0.02, offset=0.0)
            add_f32_1d(f"{p}.attn_k.bias", kv_dim, val_scale=0.02, offset=0.0)
            add_f32_1d(f"{p}.attn_v.bias", kv_dim, val_scale=0.02, offset=0.0)
        if qk_norm:
            add_f32_1d(f"{p}.attn_q_norm.weight", head_dim, val_scale=0.05, offset=1.0)
            add_f32_1d(f"{p}.attn_k_norm.weight", head_dim, val_scale=0.05, offset=1.0)
        add_f32_1d(f"{p}.ffn_norm.weight", dim, val_scale=0.05, offset=1.0)
        add_q8(f"{p}.ffn_gate.weight", ffn_dim, dim)
        add_q8(f"{p}.ffn_up.weight", ffn_dim, dim)
        add_q8(f"{p}.ffn_down.weight", dim, ffn_dim)

    add_f32_1d("output_norm.weight", dim, val_scale=0.05, offset=1.0)
    add_q8("output.weight", vocab_size, dim, scale=0.08)

    return _write_gguf_file(out_path, kv_entries, tensors)


def write_synthetic_moe_gguf(
    out_path: Union[str, Path],
    n_layers: int = 2,
    dim: int = 256,
    shexp_dim: int = 256,
    moe_dim: int = 256,
    n_heads: int = 2,
    n_experts: int = 8,
    top_k: int = 4,
    vocab_size: int = 512,
    seed: int = 123,
) -> Path:
    """Creates a minimal, structurally valid Qwen2MoE GGUF file (3D expert tensors + shared expert)."""
    rng = np.random.RandomState(seed)
    tokens, merges = build_byte_level_vocab(vocab_size)
    arch = "qwen2moe"

    kv_entries = [
        ("general.architecture", 8, arch),
        ("general.alignment", 4, 32),
        (f"{arch}.block_count", 4, n_layers),
        (f"{arch}.embedding_length", 4, dim),
        (f"{arch}.feed_forward_length", 4, shexp_dim),
        (f"{arch}.attention.head_count", 4, n_heads),
        (f"{arch}.attention.head_count_kv", 4, n_heads),
        (f"{arch}.expert_count", 4, n_experts),
        (f"{arch}.expert_used_count", 4, top_k),
        (f"{arch}.attention.layer_norm_rms_epsilon", 6, 1e-6),
        (f"{arch}.rope.freq_base", 6, 1000000.0),
        ("tokenizer.ggml.tokens", 9, (8, tokens)),
        ("tokenizer.ggml.merges", 9, (8, merges)),
    ]

    tensors: List[Tuple[str, Tuple[int, ...], int, bytes]] = []

    def add_q8_2d(name: str, rows: int, cols: int, scale: float = 0.08):
        w = (rng.randn(rows, cols) * scale).astype(np.float32)
        tensors.append((name, (cols, rows), 8, encode_q8_0(w)))

    def add_q8_3d(name: str, E: int, N: int, K: int, scale: float = 0.08):
        w = (rng.randn(E, N, K) * scale).astype(np.float32)
        # GGUF dims order is (K, N, E)
        raw = b"".join(encode_q8_0(w[e]) for e in range(E))
        tensors.append((name, (K, N, E), 8, raw))

    def add_f32_1d(name: str, length: int, val_scale: float = 0.0, offset: float = 1.0):
        arr = (offset + rng.randn(length) * val_scale).astype(np.float32)
        tensors.append((name, (length,), 0, arr.tobytes()))

    add_q8_2d("token_embd.weight", vocab_size, dim, scale=0.1)
    for l in range(n_layers):
        p = f"blk.{l}"
        add_f32_1d(f"{p}.attn_norm.weight", dim, val_scale=0.05, offset=1.0)
        add_f32_1d(f"{p}.ffn_norm.weight", dim, val_scale=0.05, offset=1.0)
        add_f32_1d(f"{p}.ffn_gate_inp_shexp.weight", dim, val_scale=0.05, offset=0.0)
        # Router: (dim, n_experts) in GGUF -> [n_experts, dim]
        router_w = (rng.randn(n_experts, dim) * 0.1).astype(np.float32)
        tensors.append((f"{p}.ffn_gate_inp.weight", (dim, n_experts), 0, router_w.tobytes()))

        for proj in ("attn_q", "attn_k", "attn_v", "attn_output"):
            add_q8_2d(f"{p}.{proj}.weight", dim, dim)
            if proj != "attn_output":
                add_f32_1d(f"{p}.{proj}.bias", dim, val_scale=0.02, offset=0.0)

        add_q8_2d(f"{p}.ffn_gate_shexp.weight", shexp_dim, dim)
        add_q8_2d(f"{p}.ffn_up_shexp.weight", shexp_dim, dim)
        add_q8_2d(f"{p}.ffn_down_shexp.weight", dim, shexp_dim)

        add_q8_3d(f"{p}.ffn_gate_exps.weight", n_experts, moe_dim, dim)
        add_q8_3d(f"{p}.ffn_up_exps.weight", n_experts, moe_dim, dim)
        add_q8_3d(f"{p}.ffn_down_exps.weight", n_experts, dim, moe_dim)

    add_f32_1d("output_norm.weight", dim, val_scale=0.05, offset=1.0)
    add_q8_2d("output.weight", vocab_size, dim, scale=0.08)

    return _write_gguf_file(out_path, kv_entries, tensors)
