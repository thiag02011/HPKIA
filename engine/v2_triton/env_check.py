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

"""Environment, Hardware Probe, Dependency Verification & Platform Support Policy for HPKIA v2.0.

Detects:
  - OS, CPU architecture (x86_64/AMD64 vs ARM), CPU model & logical cores
  - System RAM (total / available in MB, zero third-party deps)
  - GPU vendor (NVIDIA CUDA vs AMD ROCm/HIP vs CPU-only), GPU name & VRAM
  - Required & optional dependencies (torch, triton / triton-windows, numpy, huggingface_hub, datasets)

Enforces platform safety policy:
  - Windows + NVIDIA CUDA (x86_64): fully supported
  - Linux + NVIDIA CUDA (x86_64): fully supported
  - Linux + AMD ROCm (x86_64): experimental support (recommends --kv-dtype bf16 on RDNA3)
  - Windows + AMD GPU: blocked by default (Triton/ROCm lacks Windows parity)
  - ARM (arm64/aarch64): blocked by default in v2.0
"""

from __future__ import annotations

import ctypes
import importlib.metadata
import os
import platform
import sys
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


INSTALL_LINKS = {
    "pytorch": "https://pytorch.org/get-started/locally/",
    "triton_windows": "https://github.com/woct0rdho/triton-windows",
    "triton_linux": "https://github.com/triton-lang/triton",
    "rocm_linux": "https://rocm.docs.amd.com/projects/install-on-linux/en/latest/",
}


@dataclass
class DependencyStatus:
    name: str
    installed: bool
    version: Optional[str]
    required: bool
    install_hint: str = ""
    url: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SystemEnvironment:
    os_name: str
    platform_str: str
    cpu_arch: str
    cpu_name: str
    cpu_cores: int
    ram_total_mb: float
    ram_avail_mb: float
    python_version: str
    gpu_vendor: str
    backend: str
    gpu_name: str
    vram_total_mb: float
    vram_free_mb: float
    support_status: str
    supported: bool
    warnings: List[str] = field(default_factory=list)
    block_reason: str = ""
    dependencies: List[DependencyStatus] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["dependencies"] = [dep.to_dict() for dep in self.dependencies]
        return d


def _normalize_arch(machine: str) -> str:
    m = machine.strip().lower()
    if m in ("amd64", "x86_64", "x64"):
        return "x86_64"
    if "arm" in m or "aarch64" in m:
        return "arm64"
    return m or "unknown"


def _read_ram_mb(os_name: str) -> Tuple[float, float]:
    if os_name == "Windows":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return (
                    round(stat.ullTotalPhys / (1024.0 * 1024.0), 1),
                    round(stat.ullAvailPhys / (1024.0 * 1024.0), 1),
                )
        except Exception:
            return 0.0, 0.0
    elif os_name == "Linux":
        try:
            meminfo: Dict[str, int] = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.split(":")
                    if len(parts) == 2:
                        val_kb = parts[1].strip().split()[0]
                        meminfo[parts[0].strip()] = int(val_kb)
            tot = meminfo.get("MemTotal", 0) / 1024.0
            avail = meminfo.get("MemAvailable", meminfo.get("MemFree", 0)) / 1024.0
            return round(tot, 1), round(avail, 1)
        except Exception:
            return 0.0, 0.0
    return 0.0, 0.0


def _read_cpu_name(os_name: str) -> str:
    proc = platform.processor().strip()
    if os_name == "Linux" and (not proc or proc == "x86_64"):
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except Exception:
            pass
    return proc or platform.machine() or "Unknown CPU"


def _pkg_version(dist_names: Tuple[str, ...]) -> Optional[str]:
    for name in dist_names:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def _probe_gpu() -> Tuple[str, str, str, float, float]:
    """Returns (gpu_vendor, backend, gpu_name, vram_total_mb, vram_free_mb)."""
    try:
        import torch

        if torch.cuda.is_available():
            hip_ver = getattr(torch.version, "hip", None)
            name = torch.cuda.get_device_name(0)
            free_b, total_b = torch.cuda.mem_get_info()
            v_tot = round(total_b / (1024.0 * 1024.0), 2)
            v_free = round(free_b / (1024.0 * 1024.0), 2)
            if hip_ver or "amd" in name.lower() or "radeon" in name.lower():
                return "amd", "rocm", name, v_tot, v_free
            return "nvidia", "cuda", name, v_tot, v_free
    except Exception:
        pass
    return "none", "cpu", "None (CPU-only)", 0.0, 0.0


def evaluate_platform_support(
    os_name: str,
    cpu_arch: str,
    gpu_vendor: str,
    backend: str,
) -> Tuple[bool, str, List[str], str]:
    """Determines whether the current host platform is supported, experimental, or blocked."""
    warnings: List[str] = []
    if cpu_arch == "arm64":
        return (
            False,
            "blocked_arm",
            warnings,
            f"Unsupported CPU architecture {cpu_arch!r} on {os_name}: HPKIA v2.0 targets x86_64 CUDA/ROCm GPUs. "
            "Pass --allow-unsupported only for experimental Linux ARM64+CUDA setups.",
        )

    if gpu_vendor == "amd" and os_name == "Windows":
        return (
            False,
            "blocked_windows_amd",
            warnings,
            "AMD GPU detected on Windows: Triton + ROCm is not supported on Windows. "
            f"Please run HPKIA v2.0 on Linux with ROCm ({INSTALL_LINKS['rocm_linux']}).",
        )

    if gpu_vendor == "amd" and os_name == "Linux":
        warnings.append(
            "AMD ROCm (Linux) detected [experimental]: if your GPU lacks native FP8 (e.g. RDNA3 RX 7800 XT), "
            "run with `--kv-dtype bf16` and dense profiles (`p3b`/`p3c`)."
        )
        return True, "rocm_linux_experimental", warnings, ""

    if backend == "cuda" and gpu_vendor == "nvidia":
        if os_name == "Windows":
            warnings.append("Windows WDDM detected: DWM reserves ~750-1000 MB; runtime auto-selects Full vs Chunk512.")
        return True, "cuda_supported", warnings, ""

    return (
        False,
        "no_gpu",
        warnings,
        "No active CUDA or ROCm GPU detected in PyTorch. Install GPU-enabled PyTorch + Triton first.",
    )


def check_dependencies(os_name: str) -> List[DependencyStatus]:
    triton_hint = (
        "pip install -U triton-windows"
        if os_name == "Windows"
        else "pip install -U triton"
    )
    triton_url = INSTALL_LINKS["triton_windows"] if os_name == "Windows" else INSTALL_LINKS["triton_linux"]

    torch_hint = (
        "pip install torch --index-url https://download.pytorch.org/whl/cu128"
        if os_name == "Windows"
        else "pip install torch --index-url https://download.pytorch.org/whl/cu128  # or /whl/rocm6.3 for AMD"
    )

    specs = [
        ("numpy", ("numpy",), True, "pip install numpy>=1.26", "https://pypi.org/project/numpy/"),
        ("torch", ("torch",), True, torch_hint, INSTALL_LINKS["pytorch"]),
        ("triton", ("triton-windows", "triton"), True, triton_hint, triton_url),
        ("huggingface_hub", ("huggingface_hub", "huggingface-hub"), True, "pip install huggingface_hub>=0.24", "https://pypi.org/project/huggingface-hub/"),
        ("datasets", ("datasets",), False, "pip install datasets>=2.19  # optional, only for humaneval/gsm8k bench", "https://pypi.org/project/datasets/"),
    ]
    out: List[DependencyStatus] = []
    for label, dists, req, hint, url in specs:
        ver = _pkg_version(dists)
        if ver is None:
            try:
                mod = __import__(label)
                ver = getattr(mod, "__version__", "installed")
            except Exception:
                ver = None
        out.append(
            DependencyStatus(
                name=label,
                installed=(ver is not None),
                version=ver,
                required=req,
                install_hint=hint,
                url=url,
            )
        )
    return out


def inspect_environment() -> SystemEnvironment:
    os_name = platform.system()
    cpu_arch = _normalize_arch(platform.machine())
    cpu_name = _read_cpu_name(os_name)
    cpu_cores = int(os.cpu_count() or 0)
    ram_total_mb, ram_avail_mb = _read_ram_mb(os_name)
    gpu_vendor, backend, gpu_name, vram_total_mb, vram_free_mb = _probe_gpu()
    deps = check_dependencies(os_name)

    supported, status, warnings, block_reason = evaluate_platform_support(
        os_name=os_name,
        cpu_arch=cpu_arch,
        gpu_vendor=gpu_vendor,
        backend=backend,
    )

    py_ok = sys.version_info >= (3, 12)
    if not py_ok:
        warnings.append(f"Python {platform.python_version()} detected; Python >= 3.12 is recommended.")

    missing_req = [d.name for d in deps if d.required and not d.installed]
    if missing_req:
        supported = False
        if not block_reason:
            block_reason = f"Missing required packages: {', '.join(missing_req)}"

    return SystemEnvironment(
        os_name=os_name,
        platform_str=platform.platform(),
        cpu_arch=cpu_arch,
        cpu_name=cpu_name,
        cpu_cores=cpu_cores,
        ram_total_mb=ram_total_mb,
        ram_avail_mb=ram_avail_mb,
        python_version=platform.python_version(),
        gpu_vendor=gpu_vendor,
        backend=backend,
        gpu_name=gpu_name,
        vram_total_mb=vram_total_mb,
        vram_free_mb=vram_free_mb,
        support_status=status,
        supported=supported,
        warnings=warnings,
        block_reason=block_reason,
        dependencies=deps,
    )


def ensure_supported_platform(allow_unsupported: bool = False) -> SystemEnvironment:
    """Validates OS/CPU/GPU policy before GPU execution; blocks Windows+AMD and ARM by default."""
    env = inspect_environment()
    if not env.supported and not allow_unsupported:
        if env.support_status in ("blocked_arm", "blocked_windows_amd"):
            raise RuntimeError(env.block_reason)
    return env


def format_doctor_report(env: SystemEnvironment) -> str:
    lines = [
        "=== HPKIA v2.0 Environment Doctor ===",
        f"OS / Platform : {env.os_name} ({env.platform_str})",
        f"CPU / Arch    : {env.cpu_name} | arch={env.cpu_arch} | cores={env.cpu_cores}",
        f"System RAM    : {env.ram_total_mb:.1f} MB total ({env.ram_avail_mb:.1f} MB available)",
        f"GPU / Backend : {env.gpu_name} | vendor={env.gpu_vendor} | backend={env.backend}",
        f"VRAM          : {env.vram_free_mb:.1f} / {env.vram_total_mb:.1f} MB free",
        f"Python        : {env.python_version}",
        f"Policy Status : {env.support_status} (supported={env.supported})",
        "",
        "Dependencies:",
    ]
    for dep in env.dependencies:
        tag = "OK" if dep.installed else ("MISSING" if dep.required else "OPTIONAL-MISSING")
        ver = dep.version or "-"
        lines.append(f"  [{tag:16s}] {dep.name:16s} {ver}")
        if not dep.installed:
            lines.append(f"      Install: {dep.install_hint}")
            lines.append(f"      Link   : {dep.url}")
    if env.warnings:
        lines.append("")
        lines.append("Warnings:")
        for w in env.warnings:
            lines.append(f"  - {w}")
    if env.block_reason:
        lines.append("")
        lines.append(f"BLOCKED / ERROR: {env.block_reason}")
    return "\n".join(lines)
