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

"""Core data models, JSON Schema validation, and internal interfaces for HPKIA v2.0.

Implements Section 8 (Data Structs / JSON Schemas) and Section 9 (Interface Contracts)
of ESTRUTURA_ENGENHARIA_HPKIA_V2.md with zero external DB or schema-library dependencies.
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Union


DENSE_SUPPORTED_ARCHS = ("qwen2", "qwen3", "llama", "mistral")
SUPPORTED_ARCHS = ("qwen2", "qwen3", "llama", "mistral", "qwen2moe")
SUPPORTED_PROFILES = ("p1", "p2", "p3a", "p3b", "p3b_plus", "p3c", "p3d", "p3d_plus", "moe_asym", "v11_gptq")
PREFILL_FREE_VRAM_THRESHOLD_MB = 400.0
WDDM_SAFE_RESERVE_MB = 350.0


def _specs_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "specs"


def load_schema(schema_name: str) -> Dict[str, Any]:
    """Loads a JSON schema file from `main v2/specs/`."""
    path = _specs_dir() / schema_name
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _check_json_type(value: Any, expected_type: Union[str, List[str]]) -> bool:
    if isinstance(expected_type, list):
        return any(_check_json_type(value, t) for t in expected_type)
    if expected_type == "null":
        return value is None
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    return True


def validate_against_schema(instance: Any, schema: Dict[str, Any], path: str = "$") -> List[str]:
    """Lightweight Draft-2020-12 JSON Schema validator (zero third-party dependencies).

    Returns a list of human-readable error strings; empty list means valid.
    """
    errors: List[str] = []

    if "const" in schema and instance != schema["const"]:
        errors.append(f"{path}: expected constant {schema['const']!r}, got {instance!r}")
        return errors

    if "type" in schema and not _check_json_type(instance, schema["type"]):
        errors.append(f"{path}: expected type {schema['type']!r}, got {type(instance).__name__}")
        return errors

    if instance is None:
        return errors

    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: value {instance!r} not in enum {schema['enum']!r}")

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: {instance} < minimum {schema['minimum']}")
        if "exclusiveMinimum" in schema and instance <= schema["exclusiveMinimum"]:
            errors.append(f"{path}: {instance} <= exclusiveMinimum {schema['exclusiveMinimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: {instance} > maximum {schema['maximum']}")

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(f"{path}: string length {len(instance)} < minLength {schema['minLength']}")

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errors.append(f"{path}: list length {len(instance)} < minItems {schema['minItems']}")
        if "items" in schema:
            item_schema = schema["items"]
            for i, item in enumerate(instance):
                errors.extend(validate_against_schema(item, item_schema, f"{path}[{i}]"))

    if isinstance(instance, dict):
        for req in schema.get("required", []):
            if req not in instance:
                errors.append(f"{path}: missing required key {req!r}")
        props = schema.get("properties", {})
        add_props = schema.get("additionalProperties", True)
        for k, v in instance.items():
            if k in props:
                errors.extend(validate_against_schema(v, props[k], f"{path}.{k}"))
            elif add_props is False:
                errors.append(f"{path}: unexpected additional property {k!r}")
            elif isinstance(add_props, dict):
                errors.extend(validate_against_schema(v, add_props, f"{path}.{k}"))

    return errors


# ---------------------------------------------------------------------------
# Header Entities (.hpkia v2.0)
# ---------------------------------------------------------------------------
@dataclass
class TensorIndexEntry:
    name: str
    kind: str
    rows: int
    cols: int
    off: int
    len: int
    shape: Optional[List[int]] = None
    dtype: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "name": self.name,
            "kind": self.kind,
            "rows": int(self.rows),
            "cols": int(self.cols),
            "off": int(self.off),
            "len": int(self.len),
        }
        if self.shape is not None:
            d["shape"] = [int(x) for x in self.shape]
        if self.dtype is not None:
            d["dtype"] = str(self.dtype)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TensorIndexEntry":
        return cls(
            name=str(d["name"]),
            kind=str(d["kind"]),
            rows=int(d["rows"]),
            cols=int(d["cols"]),
            off=int(d["off"]),
            len=int(d["len"]),
            shape=[int(x) for x in d["shape"]] if "shape" in d and d["shape"] is not None else None,
            dtype=str(d["dtype"]) if "dtype" in d and d["dtype"] is not None else None,
        )


@dataclass
class HPKIAMeta:
    arch: str
    profile: str
    block_count: int
    dim: int
    ffn_dim: int
    n_heads: int
    n_kv: int
    eps: float
    rope_base: float
    kd_steps: int = 0
    tokens: List[str] = field(default_factory=list)
    merges: List[str] = field(default_factory=list)
    format_version: str = "2.0"
    expert_count: Optional[int] = None
    expert_used_count: Optional[int] = None
    moe_dim: Optional[int] = None
    hot_expert_count: Optional[int] = None
    has_qk_norm: Optional[bool] = None
    head_dim: Optional[int] = None
    eos_token_id: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "format_version": self.format_version,
            "arch": self.arch,
            "profile": self.profile,
            "block_count": int(self.block_count),
            "dim": int(self.dim),
            "ffn_dim": int(self.ffn_dim),
            "n_heads": int(self.n_heads),
            "n_kv": int(self.n_kv),
            "eps": float(self.eps),
            "rope_base": float(self.rope_base),
            "kd_steps": int(self.kd_steps),
            "tokens": list(self.tokens),
            "merges": list(self.merges),
        }
        if self.expert_count is not None:
            d["expert_count"] = int(self.expert_count)
        if self.expert_used_count is not None:
            d["expert_used_count"] = int(self.expert_used_count)
        if self.moe_dim is not None:
            d["moe_dim"] = int(self.moe_dim)
        if self.hot_expert_count is not None:
            d["hot_expert_count"] = int(self.hot_expert_count)
        if self.has_qk_norm is not None:
            d["has_qk_norm"] = bool(self.has_qk_norm)
        if self.head_dim is not None:
            d["head_dim"] = int(self.head_dim)
        if self.eos_token_id is not None:
            d["eos_token_id"] = int(self.eos_token_id)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "HPKIAMeta":
        return cls(
            arch=str(d["arch"]),
            profile=str(d["profile"]),
            block_count=int(d["block_count"]),
            dim=int(d["dim"]),
            ffn_dim=int(d["ffn_dim"]),
            n_heads=int(d["n_heads"]),
            n_kv=int(d["n_kv"]),
            eps=float(d["eps"]),
            rope_base=float(d["rope_base"]),
            kd_steps=int(d.get("kd_steps", 0)),
            tokens=list(d.get("tokens", [])),
            merges=list(d.get("merges", [])),
            format_version=str(d.get("format_version", "2.0")),
            expert_count=int(d["expert_count"]) if d.get("expert_count") is not None else None,
            expert_used_count=int(d["expert_used_count"]) if d.get("expert_used_count") is not None else None,
            moe_dim=int(d["moe_dim"]) if d.get("moe_dim") is not None else None,
            hot_expert_count=int(d["hot_expert_count"]) if d.get("hot_expert_count") is not None else None,
            has_qk_norm=bool(d["has_qk_norm"]) if d.get("has_qk_norm") is not None else None,
            head_dim=int(d["head_dim"]) if d.get("head_dim") is not None else None,
            eos_token_id=int(d["eos_token_id"]) if d.get("eos_token_id") is not None else None,
        )


@dataclass
class HPKIAHeader:
    meta: HPKIAMeta
    index: List[TensorIndexEntry]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "meta": self.meta.to_dict(),
            "index": [e.to_dict() for e in self.index],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "HPKIAHeader":
        return cls(
            meta=HPKIAMeta.from_dict(d["meta"]),
            index=[TensorIndexEntry.from_dict(e) for e in d["index"]],
        )

    def validate(self) -> List[str]:
        return validate_against_schema(self.to_dict(), load_schema("hpkia_v2_format.schema.json"))


# ---------------------------------------------------------------------------
# Benchmark Report Entities (benchmarks/*.json)
# ---------------------------------------------------------------------------
@dataclass
class HardwareReport:
    gpu_name: str
    vram_total_mb: float
    cuda_free_mb: float
    cuda_allocated_mb: float = 0.0
    platform: str = ""
    torch_version: str = ""
    triton_version: str = ""
    cpu_name: str = ""
    cpu_arch: str = ""
    cpu_cores: int = 0
    ram_total_mb: float = 0.0
    gpu_vendor: str = ""
    backend: str = ""
    support_status: str = ""


@dataclass
class CartridgeReport:
    file: str
    size_mb: float
    profile: str
    arch: str = ""
    kd_steps: int = 0


@dataclass
class PrefillReport:
    mode: str
    ttft_512_s: Optional[float] = None
    tps: Optional[float] = None
    chunk512_cossim: Optional[float] = None


@dataclass
class DecodeReport:
    max_seq: int
    tps: Optional[float] = None
    kv_fp8: bool = True
    dyn_thresh: Optional[float] = None


@dataclass
class QualityReport:
    humaneval_pass1: Optional[float] = None
    gsm8k_em: Optional[float] = None
    ruler8k_score: Optional[float] = None
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkReportJSON:
    hardware: HardwareReport
    cartridge: CartridgeReport
    prefill: PrefillReport
    decode: DecodeReport
    quality: QualityReport
    schema_version: str = "2.0"
    timestamp_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def validate(self) -> List[str]:
        return validate_against_schema(self.to_dict(), load_schema("hpkia_v2_bench.schema.json"))

    def save(self, path: Union[str, os.PathLike]) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        errors = self.validate()
        if errors:
            raise ValueError(f"BenchmarkReportJSON schema validation failed: {errors}")
        out_path.write_text(self.to_json(indent=2), encoding="utf-8")
        return out_path


# ---------------------------------------------------------------------------
# Internal Interface Contracts (Section 9)
# ---------------------------------------------------------------------------
class BaseCartridgeRuntime(ABC):
    """Contract for DenseRuntime and MoERuntime."""

    @abstractmethod
    def load(
        self,
        path: str,
        max_seq: Union[int, str] = "auto",
        kv_fp8: bool = True,
        prefill_mode: str = "auto",
    ) -> "BaseCartridgeRuntime":
        """Loads a .hpkia binary cartridge and negotiates VRAM-safe buffers."""

    @abstractmethod
    def generate_stream(
        self,
        prompt: str,
        max_tokens: int = 256,
        temp: float = 0.0,
        top_p: float = 0.95,
        stop_strs: Optional[Sequence[str]] = None,
        top_k: int = 0,
    ) -> Iterator[str]:
        """Yields decoded text chunks token-by-token."""

    @abstractmethod
    def stats(self) -> Dict[str, Any]:
        """Returns runtime hardware, cartridge, VRAM, prefill mode, and last throughput metrics."""

    def close(self) -> None:
        """Releases GPU buffers, CUDAGraphs, and pinned host memory."""
        return None

    def __enter__(self) -> "BaseCartridgeRuntime":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


class OptimizerStage(ABC):
    """Contract for modular conversion / quantization / distillation stages."""

    @abstractmethod
    def run(
        self,
        src_gguf: str,
        out_hpkia: str,
        profile: str,
        steps: int = 0,
    ) -> Dict[str, Any]:
        """Runs conversion or optimization stage and returns a structured summary dict."""


class BenchmarkSuite(ABC):
    """Contract for benchmark execution producing a schema-validated BenchmarkReportJSON."""

    @abstractmethod
    def run(
        self,
        runtime: BaseCartridgeRuntime,
        tests: Sequence[str],
    ) -> BenchmarkReportJSON:
        """Executes requested benchmark tests and returns a BenchmarkReportJSON."""
