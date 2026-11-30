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

"""HPKIA v2.0 binary container (mmap-friendly, zero-pickle), GGUF parser/dequantizer,
and GPT-2 BPE tokenizer.

Binary Layout (Section 10 & Pillar 4):
    [0..5)            Magic bytes: b"HPKIA"
    [5..13)           header_len: uint64 little-endian
    [13..13+hlen)     UTF-8 JSON {"meta": {...}, "index": [...]}
    [13+hlen..)       Contiguous raw tensor payload referenced by off & len
"""

from __future__ import annotations

import json
import mmap
import os
import re
import struct
from pathlib import Path
from typing import Any, BinaryIO, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from .contracts import HPKIAHeader, HPKIAMeta, TensorIndexEntry

HPKIA_MAGIC = b"HPKIA"


# ---------------------------------------------------------------------------
# Pure Binary HPKIA Writer & Reader (Dense & MoE — zero pickle)
# ---------------------------------------------------------------------------
class HPKIAWriter:
    """Deterministic streaming writer for pure binary `.hpkia` v2.0 cartridges."""

    def __init__(self, out_path: Union[str, os.PathLike], meta: Union[HPKIAMeta, Dict[str, Any]]):
        self.out_path = Path(out_path)
        self.tmp_path = Path(str(out_path) + ".tmpdata")
        self.meta = meta if isinstance(meta, HPKIAMeta) else HPKIAMeta.from_dict(meta)
        self.index: List[TensorIndexEntry] = []
        self._cur_off = 0
        self._df: Optional[BinaryIO] = None

    def __enter__(self) -> "HPKIAWriter":
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self._df = open(self.tmp_path, "wb")
        return self

    def write_blob(
        self,
        name: str,
        kind: str,
        rows: int,
        cols: int,
        raw: bytes,
        shape: Optional[Sequence[int]] = None,
        dtype: Optional[str] = None,
    ) -> TensorIndexEntry:
        if self._df is None:
            raise RuntimeError("HPKIAWriter must be used inside a context manager.")
        self._df.write(raw)
        entry = TensorIndexEntry(
            name=name,
            kind=kind,
            rows=int(rows),
            cols=int(cols),
            off=self._cur_off,
            len=len(raw),
            shape=[int(x) for x in shape] if shape is not None else None,
            dtype=dtype,
        )
        self.index.append(entry)
        self._cur_off += len(raw)
        return entry

    def finalize(self) -> HPKIAHeader:
        if self._df is not None:
            self._df.close()
            self._df = None
        header = HPKIAHeader(meta=self.meta, index=self.index)
        errors = header.validate()
        if errors:
            if self.tmp_path.exists():
                self.tmp_path.unlink()
            raise ValueError(f"Invalid HPKIA v2 header: {errors}")

        header_bytes = json.dumps(header.to_dict(), separators=(",", ":")).encode("utf-8")
        with open(self.out_path, "wb") as out_f, open(self.tmp_path, "rb") as df:
            out_f.write(HPKIA_MAGIC)
            out_f.write(struct.pack("<Q", len(header_bytes)))
            out_f.write(header_bytes)
            while True:
                chunk = df.read(16 * 1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
        if self.tmp_path.exists():
            self.tmp_path.unlink()
        return header

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is not None:
            if self._df is not None:
                self._df.close()
                self._df = None
            if self.tmp_path.exists():
                self.tmp_path.unlink()
            return
        self.finalize()


def read_hpkia_header(path: Union[str, os.PathLike]) -> Tuple[HPKIAHeader, int]:
    """Reads and validates only the JSON header of a `.hpkia` cartridge without loading payload."""
    file_size = os.path.getsize(path)
    if file_size < 13:
        raise ValueError(f"Truncated HPKIA file {path}: size {file_size} < 13 bytes")
    with open(path, "rb") as f:
        magic = f.read(5)
        if magic != HPKIA_MAGIC:
            raise ValueError(f"Invalid HPKIA magic in {path}: expected {HPKIA_MAGIC!r}, got {magic!r}")
        hlen = struct.unpack("<Q", f.read(8))[0]
        if hlen == 0 or 13 + hlen > file_size:
            raise ValueError(f"Corrupted/truncated HPKIA header in {path}: header_len={hlen}, file_size={file_size}")
        raw_hdr = json.loads(f.read(hlen).decode("utf-8"))
        data_offset = f.tell()
    # Ensure kd_steps exists for legacy v2 dense cartridges
    if "meta" in raw_hdr and "kd_steps" not in raw_hdr["meta"]:
        raw_hdr["meta"]["kd_steps"] = 0
    header = HPKIAHeader.from_dict(raw_hdr)
    for e in header.index:
        if data_offset + e.off + e.len > file_size:
            raise ValueError(
                f"Truncated HPKIA payload in {path}: tensor {e.name!r} "
                f"(end={data_offset + e.off + e.len}) exceeds file_size={file_size}"
            )
    return header, data_offset


class HPKIAReader:
    """Zero-copy mmap-friendly reader for pure binary `.hpkia` v2.0 cartridges."""

    def __init__(self, path: Union[str, os.PathLike], use_mmap: bool = True):
        self.path = Path(path)
        self.use_mmap = use_mmap
        self._f: Optional[BinaryIO] = None
        self._mm: Optional[mmap.mmap] = None
        self.header, self.data_offset = read_hpkia_header(self.path)
        self.index_map: Dict[str, TensorIndexEntry] = {e.name: e for e in self.header.index}

    def __enter__(self) -> "HPKIAReader":
        self._f = open(self.path, "rb")
        if self.use_mmap and self.path.stat().st_size > 0:
            self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._f is not None:
            self._f.close()
            self._f = None

    def read_bytes(self, name: str) -> bytes:
        e = self.index_map[name]
        start = self.data_offset + e.off
        end = start + e.len
        if self._mm is not None:
            return self._mm[start:end]
        if self._f is None:
            raise RuntimeError("HPKIAReader must be used inside a context manager.")
        self._f.seek(start)
        return self._f.read(e.len)

    def read_numpy(self, name: str, dtype: Any) -> np.ndarray:
        e = self.index_map[name]
        start = self.data_offset + e.off
        if self._mm is not None:
            arr = np.frombuffer(self._mm, dtype=dtype, count=e.len // np.dtype(dtype).itemsize, offset=start)
            return arr.copy()
        return np.frombuffer(self.read_bytes(name), dtype=dtype).copy()

    def read_tensor(
        self,
        name: str,
        np_dtype: Any,
        device: str = "cpu",
        view_dtype: Optional[torch.dtype] = None,
        shape: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        arr = self.read_numpy(name, np_dtype)
        t = torch.from_numpy(arr)
        if view_dtype is not None:
            t = t.view(view_dtype)
        if shape is not None:
            t = t.view(*shape)
        elif self.index_map[name].shape is not None and view_dtype is None:
            t = t.view(*self.index_map[name].shape)
        if device != "cpu":
            t = t.to(device)
        return t


# ---------------------------------------------------------------------------
# Tensor Math Helpers (Hadamard, RMSNorm, RoPE)
# ---------------------------------------------------------------------------
def make_hadamard_matrix(b: int = 128, device: str = "cpu") -> torch.Tensor:
    """Builds normalized orthogonal Walsh-Hadamard matrix H of shape (b, b), H @ H.T = I."""
    if b <= 0 or (b & (b - 1)) != 0:
        raise ValueError(f"Hadamard size must be a power of 2, got {b}")
    h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while h.shape[0] < b:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / (b ** 0.5)


@torch.no_grad()
def apply_fwht_blocks(w_f32: torch.Tensor, h_mat: torch.Tensor) -> torch.Tensor:
    """Applies block-wise FWHT along last dimension (cols must be divisible by B)."""
    b = h_mat.shape[0]
    orig_shape = w_f32.shape
    return (w_f32.reshape(-1, b) @ h_mat).reshape(orig_shape)


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, interleaved: bool = False
):
    """RoPE for Q/K of shape (B, H, S, D): split-half (Qwen) or interleaved pairs (Llama/Mistral GGUF)."""
    qf = q.float()
    kf = k.float()
    cf = cos.float()
    sf = sin.float()
    if interleaved:
        half = qf.shape[-1] // 2
        ch = cf[..., :half]
        sh = sf[..., :half]

        def rot_pair(t: torch.Tensor) -> torch.Tensor:
            t0 = t[..., 0::2]
            t1 = t[..., 1::2]
            out0 = t0 * ch - t1 * sh
            out1 = t1 * ch + t0 * sh
            return torch.stack((out0, out1), dim=-1).flatten(-2)

        return rot_pair(qf).to(q.dtype), rot_pair(kf).to(k.dtype)

    def rot_half(t: torch.Tensor) -> torch.Tensor:
        d2 = t.shape[-1] // 2
        return torch.cat([-t[..., d2:], t[..., :d2]], dim=-1)

    return (qf * cf + rot_half(qf) * sf).to(q.dtype), (kf * cf + rot_half(kf) * sf).to(k.dtype)


def rope_split_half_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Split-half RoPE where cos/sin have shape (..., head_dim // 2)."""
    half = x.shape[-1] // 2
    x0 = x[..., :half].float()
    x1 = x[..., half:].float()
    c = cos.float()
    s = sin.float()
    return torch.cat([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1).to(x.dtype)


# ---------------------------------------------------------------------------
# GGUF Streaming Parser & Vectorized Dequantizers (CPU or CUDA)
# ---------------------------------------------------------------------------
def parse_gguf_header_only(path: Union[str, os.PathLike]) -> Tuple[Dict[str, Any], Dict[str, Tuple[Tuple[int, ...], int, int]], int]:
    """Reads GGUF metadata & tensor index without loading tensor data into RAM."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Invalid GGUF file {path}: got magic {magic!r}")
        _version, tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))

        def rs() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        def rv(vt: int) -> Any:
            if vt in (0, 1, 7):
                return struct.unpack("<B", f.read(1))[0]
            if vt in (2, 3):
                return struct.unpack("<H", f.read(2))[0]
            if vt == 4:
                return struct.unpack("<I", f.read(4))[0]
            if vt == 5:
                return struct.unpack("<i", f.read(4))[0]
            if vt == 6:
                return struct.unpack("<f", f.read(4))[0]
            if vt == 10:
                return struct.unpack("<Q", f.read(8))[0]
            if vt == 11:
                return struct.unpack("<q", f.read(8))[0]
            if vt == 12:
                return struct.unpack("<d", f.read(8))[0]
            if vt == 8:
                return rs()
            if vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                return [rv(et) for _ in range(cnt)]
            raise ValueError(f"Unknown GGUF value type vt={vt}")

        meta: Dict[str, Any] = {}
        for _ in range(kv_count):
            k = rs()
            vt = struct.unpack("<I", f.read(4))[0]
            meta[k] = rv(vt)

        alignment = int(meta.get("general.alignment", 32))
        t_infos: Dict[str, Tuple[Tuple[int, ...], int, int]] = {}
        for _ in range(tensor_count):
            name = rs()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            t_infos[name] = (dims, ttype, offset)

        pos = f.tell()
        data_off = ((pos + alignment - 1) // alignment) * alignment
    return meta, t_infos, data_off


def _default_dequant_device(device: Optional[str]) -> str:
    if device is not None:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def _u8_tensor(raw_u8: np.ndarray, dev: str) -> torch.Tensor:
    return torch.from_numpy(np.array(raw_u8, dtype=np.uint8, copy=True)).to(dev)


def dequant_q4k_to_bf16_torch(
    raw_u8: np.ndarray, rows: int, cols: int, device: Optional[str] = None
) -> torch.Tensor:
    dev = _default_dequant_device(device)
    n_blk = (rows * cols) // 256
    blk = _u8_tensor(raw_u8, dev).view(n_blk, 144)
    d = blk[:, 0:2].contiguous().view(torch.float16).to(torch.float32)
    dmin = blk[:, 2:4].contiguous().view(torch.float16).to(torch.float32)
    sc = blk[:, 4:16].to(torch.int32)
    qs = blk[:, 16:144]

    scales = torch.empty((n_blk, 8), device=dev, dtype=torch.float32)
    mins = torch.empty((n_blk, 8), device=dev, dtype=torch.float32)
    for j in range(4):
        scales[:, j] = (sc[:, j] & 63).to(torch.float32)
        mins[:, j] = (sc[:, j + 4] & 63).to(torch.float32)
    for j in range(4, 8):
        scales[:, j] = ((sc[:, j + 4] & 0xF) | ((sc[:, j - 4] >> 6) << 4)).to(torch.float32)
        mins[:, j] = ((sc[:, j + 4] >> 4) | ((sc[:, j] >> 6) << 4)).to(torch.float32)

    d_all = d * scales
    m_all = dmin * mins

    out = torch.empty((n_blk, 256), device=dev, dtype=torch.bfloat16)
    for g in range(4):
        q_chunk = qs[:, g * 32:(g + 1) * 32]
        lo = (q_chunk & 0x0F).to(torch.float32)
        hi = (q_chunk >> 4).to(torch.float32)
        v0 = d_all[:, 2 * g:2 * g + 1] * lo - m_all[:, 2 * g:2 * g + 1]
        v1 = d_all[:, 2 * g + 1:2 * g + 2] * hi - m_all[:, 2 * g + 1:2 * g + 2]
        out[:, g * 64:g * 64 + 32] = v0.to(torch.bfloat16)
        out[:, g * 64 + 32:g * 64 + 64] = v1.to(torch.bfloat16)
    return out.view(rows, cols)


def dequant_q6k_to_bf16_torch(
    raw_u8: np.ndarray, rows: int, cols: int, device: Optional[str] = None
) -> torch.Tensor:
    dev = _default_dequant_device(device)
    n_blk = (rows * cols) // 256
    blk = _u8_tensor(raw_u8, dev).view(n_blk, 210)
    ql = blk[:, 0:128].view(n_blk, 2, 64).to(torch.int32)
    qh = blk[:, 128:192].view(n_blk, 2, 32).to(torch.int32)
    sc = blk[:, 192:208].view(torch.int8).view(n_blk, 2, 8).to(torch.float32)
    d = blk[:, 208:210].contiguous().view(torch.float16).to(torch.float32).unsqueeze(-1)

    ql_lo = ql[:, :, 0:32]
    ql_hi = ql[:, :, 32:64]

    q1 = ((ql_lo & 0xF) | (((qh >> 0) & 3) << 4)) - 32
    q2 = ((ql_hi & 0xF) | (((qh >> 2) & 3) << 4)) - 32
    q3 = ((ql_lo >> 4) | (((qh >> 4) & 3) << 4)) - 32
    q4 = ((ql_hi >> 4) | (((qh >> 6) & 3) << 4)) - 32

    def mul_sc(q: torch.Tensor, sc_idx: int) -> torch.Tensor:
        q16 = q.view(n_blk, 2, 2, 16).to(torch.float32)
        s16 = sc[:, :, sc_idx:sc_idx + 2].unsqueeze(-1)
        return (q16 * s16).view(n_blk, 2, 32)

    out = torch.cat([mul_sc(q1, 0), mul_sc(q2, 2), mul_sc(q3, 4), mul_sc(q4, 6)], dim=2)
    return (out * d).view(rows, cols).to(torch.bfloat16)


def dequant_q8_0_to_bf16_torch(
    raw_u8: np.ndarray, rows: int, cols: int, device: Optional[str] = None
) -> torch.Tensor:
    dev = _default_dequant_device(device)
    n_blk = (rows * cols) // 32
    blk = _u8_tensor(raw_u8, dev).view(n_blk, 34)
    d = blk[:, 0:2].contiguous().view(torch.float16).to(torch.float32)
    qs = blk[:, 2:34].view(torch.int8).to(torch.float32)
    return (d * qs).to(torch.bfloat16).view(rows, cols)


def dequant_q5_0_to_bf16_torch(
    raw_u8: np.ndarray, rows: int, cols: int, device: Optional[str] = None
) -> torch.Tensor:
    dev = _default_dequant_device(device)
    n_blk = (rows * cols) // 32
    blk = _u8_tensor(raw_u8, dev).view(n_blk, 22)
    d = blk[:, 0:2].contiguous().view(torch.float16).to(torch.float32)
    qh = blk[:, 2:6].contiguous().view(torch.int32)
    qs = blk[:, 6:22].to(torch.int32)
    j = torch.arange(16, device=dev, dtype=torch.int32).unsqueeze(0)
    xh0 = ((qh >> j) & 1) << 4
    xh1 = ((qh >> (j + 16)) & 1) << 4
    x0 = ((qs & 0x0F) | xh0) - 16
    x1 = (((qs >> 4) & 0x0F) | xh1) - 16
    vals = torch.cat([x0, x1], dim=1).to(torch.float32) * d
    return vals.to(torch.bfloat16).view(rows, cols)


def gguf_tensor_nbytes(dims: Sequence[int], ttype: int) -> int:
    elems = 1
    for d in dims:
        elems *= int(d)
    if ttype == 0:
        return elems * 4
    if ttype == 1:
        return elems * 2
    if ttype == 6:
        return (elems // 32) * 22
    if ttype == 8:
        return (elems // 32) * 34
    if ttype == 12:
        return (elems // 256) * 144
    if ttype == 14:
        return (elems // 256) * 210
    raise ValueError(f"Unsupported GGUF tensor type {ttype}")


def load_tensor_any(
    f: BinaryIO,
    data_off: int,
    info: Tuple[Tuple[int, ...], int, int],
    to_cuda: bool = True,
) -> torch.Tensor:
    dims, ttype, offset = info
    elems = 1
    for d in dims:
        elems *= int(d)
    dev = "cuda" if (to_cuda and torch.cuda.is_available()) else "cpu"
    f.seek(data_off + offset)
    if ttype == 0:  # F32
        arr = np.frombuffer(f.read(elems * 4), dtype=np.float32)
        t = torch.from_numpy(arr.copy())
        if len(dims) == 2:
            t = t.view(int(dims[1]), int(dims[0]))
        elif len(dims) == 3:
            t = t.view(int(dims[2]), int(dims[1]), int(dims[0]))
        return t.to(dev)
    if ttype == 1:  # F16
        arr = np.frombuffer(f.read(elems * 2), dtype=np.float16)
        t = torch.from_numpy(arr.copy()).to(torch.bfloat16)
        if len(dims) == 2:
            t = t.view(int(dims[1]), int(dims[0]))
        elif len(dims) == 3:
            t = t.view(int(dims[2]), int(dims[1]), int(dims[0]))
        return t.to(dev)
    if ttype == 6:  # Q5_0
        rows, cols = (int(dims[1]), int(dims[0])) if len(dims) == 2 else (1, elems)
        raw = np.frombuffer(f.read((elems // 32) * 22), dtype=np.uint8)
        return dequant_q5_0_to_bf16_torch(raw, rows, cols, device=dev)
    if ttype == 8:  # Q8_0
        rows, cols = (int(dims[1]), int(dims[0])) if len(dims) == 2 else (1, elems)
        raw = np.frombuffer(f.read((elems // 32) * 34), dtype=np.uint8)
        return dequant_q8_0_to_bf16_torch(raw, rows, cols, device=dev)
    if ttype == 12:  # Q4_K
        rows, cols = int(dims[1]), int(dims[0])
        raw = np.frombuffer(f.read((elems // 256) * 144), dtype=np.uint8)
        return dequant_q4k_to_bf16_torch(raw, rows, cols, device=dev)
    if ttype == 14:  # Q6_K
        rows, cols = int(dims[1]), int(dims[0])
        raw = np.frombuffer(f.read((elems // 256) * 210), dtype=np.uint8)
        return dequant_q6k_to_bf16_torch(raw, rows, cols, device=dev)
    raise ValueError(f"Unsupported GGUF ttype {ttype}")


def load_3d_experts_bf16(
    f: BinaryIO,
    data_off: int,
    info: Tuple[Tuple[int, ...], int, int],
    device: Optional[str] = None,
) -> torch.Tensor:
    dims, ttype, offset = info
    K, N, E = int(dims[0]), int(dims[1]), int(dims[2])
    dev = _default_dequant_device(device)
    elems_per_exp = N * K
    f.seek(data_off + offset)
    out = torch.empty((E, N, K), dtype=torch.bfloat16, device=dev)
    if ttype == 0:
        raw_all = np.frombuffer(f.read(E * elems_per_exp * 4), dtype=np.float32).reshape(E, N, K)
        return torch.from_numpy(raw_all.copy()).to(device=dev, dtype=torch.bfloat16)
    if ttype == 1:
        raw_all = np.frombuffer(f.read(E * elems_per_exp * 2), dtype=np.float16).reshape(E, N, K)
        return torch.from_numpy(raw_all.copy()).to(device=dev, dtype=torch.bfloat16)
    if ttype == 12:
        bpe = (elems_per_exp // 256) * 144
        raw_all = np.frombuffer(f.read(E * bpe), dtype=np.uint8).reshape(E, bpe)
        for e in range(E):
            out[e] = dequant_q4k_to_bf16_torch(raw_all[e], N, K, device=dev)
        return out
    if ttype == 8:
        bpe = (elems_per_exp // 32) * 34
        raw_all = np.frombuffer(f.read(E * bpe), dtype=np.uint8).reshape(E, bpe)
        for e in range(E):
            out[e] = dequant_q8_0_to_bf16_torch(raw_all[e], N, K, device=dev)
        return out
    if ttype == 6:
        bpe = (elems_per_exp // 32) * 22
        raw_all = np.frombuffer(f.read(E * bpe), dtype=np.uint8).reshape(E, bpe)
        for e in range(E):
            out[e] = dequant_q5_0_to_bf16_torch(raw_all[e], N, K, device=dev)
        return out
    if ttype == 14:
        bpe = (elems_per_exp // 256) * 210
        raw_all = np.frombuffer(f.read(E * bpe), dtype=np.uint8).reshape(E, bpe)
        for e in range(E):
            out[e] = dequant_q6k_to_bf16_torch(raw_all[e], N, K, device=dev)
        return out
    raise ValueError(f"Unsupported 3D expert ttype {ttype}")


def dequant_embedding_blob(kind: str, raw_u8: np.ndarray, rows: int, cols: int, device: Optional[str] = None) -> torch.Tensor:
    """Dequantizes a stored embedding blob from `.hpkia` into BF16 tensor."""
    if kind == "bf16":
        return torch.from_numpy(raw_u8.view(np.uint16).copy()).view(torch.bfloat16).view(rows, cols)
    if kind == "f32" or kind == "gguf_0":
        return torch.from_numpy(raw_u8.view(np.float32).copy()).to(torch.bfloat16).view(rows, cols)
    if kind == "gguf_1":
        return torch.from_numpy(raw_u8.view(np.float16).copy()).to(torch.bfloat16).view(rows, cols)
    if kind == "gguf_6":
        return dequant_q5_0_to_bf16_torch(raw_u8, rows, cols, device=device)
    if kind == "gguf_8":
        return dequant_q8_0_to_bf16_torch(raw_u8, rows, cols, device=device)
    if kind == "gguf_14":
        return dequant_q6k_to_bf16_torch(raw_u8, rows, cols, device=device)
    return dequant_q4k_to_bf16_torch(raw_u8, rows, cols, device=device)


# ---------------------------------------------------------------------------
# GPT-2 Byte-Level BPE Tokenizer (Qwen2 / Qwen3 / Qwen1.5-MoE)
# ---------------------------------------------------------------------------
class GGUFBPE:
    """Self-contained GPT-2 byte-level BPE tokenizer compatible with GGUF & HPKIA headers."""

    SPECIAL_RE = re.compile(r"(<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>|<think>|</think>)")

    def __init__(self, tokens: Sequence[str], merges: Sequence[str], max_cache_size: int = 65536):
        self.vocab: List[str] = list(tokens)
        self.tok2id: Dict[str, int] = {t: i for i, t in enumerate(self.vocab)}
        self.bpe_ranks: Dict[Tuple[str, str], int] = {}
        for rank, m in enumerate(merges):
            parts = m.split(" ")
            if len(parts) == 2:
                self.bpe_ranks[(parts[0], parts[1])] = rank
        self.byte_encoder = self._bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self.pat = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+""")
        self.max_cache_size = max(1, int(max_cache_size))
        self.cache: Dict[str, Tuple[str, ...]] = {}

    @staticmethod
    def _bytes_to_unicode() -> Dict[int, str]:
        bs = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1))
        )
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        return dict(zip(bs, [chr(c) for c in cs]))

    def _bpe(self, token: str) -> Tuple[str, ...]:
        if token in self.cache:
            return self.cache[token]
        word = tuple(token)
        if len(word) <= 1:
            return word
        while True:
            pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]
            best = min(pairs, key=lambda p: self.bpe_ranks.get(p, 10**9))
            if best not in self.bpe_ranks:
                break
            first, second = best
            new_word: List[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
        if len(self.cache) >= self.max_cache_size:
            self.cache.clear()
        self.cache[token] = word
        return word

    def encode(self, text: str) -> List[int]:
        ids: List[int] = []
        for chunk in self.SPECIAL_RE.split(text):
            if not chunk:
                continue
            if chunk in self.tok2id:
                ids.append(self.tok2id[chunk])
                continue
            for m in self.pat.findall(chunk):
                b_str = "".join(self.byte_encoder[b] for b in m.encode("utf-8"))
                for bpe_tok in self._bpe(b_str):
                    if bpe_tok in self.tok2id:
                        ids.append(self.tok2id[bpe_tok])
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        text = "".join(self.vocab[i] for i in ids if 0 <= i < len(self.vocab))
        raw_bytes = bytearray(self.byte_decoder[c] for c in text if c in self.byte_decoder)
        return raw_bytes.decode("utf-8", errors="replace")

    def eos_ids(self, extra_eos_id: Optional[int] = None) -> set:
        eos = set()
        for tok_str in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "</s>"):
            if tok_str in self.tok2id:
                eos.add(self.tok2id[tok_str])
        if extra_eos_id is not None and int(extra_eos_id) >= 0:
            eos.add(int(extra_eos_id))
        return eos


def format_prompt_for_arch(
    history: List[Dict[str, str]],
    system_prompt: str = "",
    arch: str = "qwen2",
    thinking: bool = False,
) -> str:
    """Renders chat history using the prompt template for `arch` (Qwen ChatML, Llama 3, or Mistral)."""
    if arch == "llama":
        parts: List[str] = ["<|begin_of_text|>"]
        if system_prompt:
            parts.append(f"<|start_header_id|>system<|end_header_id|>\n\n{system_prompt}<|eot_id|>")
        for msg in history:
            parts.append(f"<|start_header_id|>{msg['role']}<|end_header_id|>\n\n{msg['content']}<|eot_id|>")
        parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        return "".join(parts)

    if arch == "mistral":
        parts = ["<s>"]
        first_user = True
        for msg in history:
            role = msg["role"]
            content = msg["content"]
            if role == "user":
                if first_user and system_prompt:
                    parts.append(f"[INST] {system_prompt}\n\n{content} [/INST]")
                else:
                    parts.append(f"[INST] {content} [/INST]")
                first_user = False
            elif role == "assistant":
                parts.append(f" {content}</s>")
        return "".join(parts)

    parts = []
    if system_prompt:
        parts.append(f"<|im_start|>system\n{system_prompt}<|im_end|>\n")

    for i, msg in enumerate(history):
        role = msg["role"]
        content = msg["content"]
        if arch == "qwen3" and role == "user" and i == len(history) - 1 and not thinking:
            if "/no_think" not in content:
                content = f"{content} /no_think"
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")

    if arch == "qwen3" and not thinking:
        parts.append("<|im_start|>assistant\n<think>\n\n</think>\n")
    else:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)
