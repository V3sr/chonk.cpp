#!/usr/bin/env python3
"""Cross-platform launcher for chonk.cpp (Linux & Windows, multi-GPU VRAM tiers).

Supports 8 NVIDIA CUDA VRAM tiers (8GB, 10GB, 12GB, 16GB, 24GB, 32GB, 48GB, 96GB) plus
AMD 12GB Vulkan (`--backend vulkan`), auto-detecting OS (measured Linux `-fitt` vs
Windows WDDM), GPU VRAM (`nvidia-smi` or `--vram-gib`), and MoE model family
(`nemochonk`, `qwen4-moe`, `deepseek-moe`, `mixtral`, `generic`).

`--preset auto` adds per-model tuning on top (see `MODEL_VARIANTS`). Without `--preset`
the launch plan is the same as in v2.1.

All rejected/drifting knobs (`--suffix-cache`, `v2_d1/d2/d3/e1/k1/k2`,
`LLAMA_MMVQ_MXFP4_REUSE=1`, `--moe-cache-cpu-share > 0` during drafting) are
kept strictly OFF and enforced by `validate_launch_plan`.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import platform
import re
import shlex
import struct
import subprocess
import sys
from typing import Any, BinaryIO, Callable


MODEL_FAMILIES: tuple[str, ...] = (
    "nemochonk",
    "qwen4-moe",
    "deepseek-moe",
    "mixtral",
    "generic",
)

VRAM_TIERS: tuple[str, ...] = (
    "8GB",
    "10GB",
    "12GB",
    "16GB",
    "24GB",
    "32GB",
    "48GB",
    "96GB",
)

BACKENDS: tuple[str, ...] = ("cuda", "vulkan")
OS_CHOICES: tuple[str, ...] = ("linux", "windows")
PRESETS: tuple[str, ...] = ("auto", "speed", "quality", "low-ram", "long-ctx")
SPARSE_DOWN_MODES: tuple[str, ...] = ("off", "cpu", "gpu", "both")
CLIENTS: tuple[str, ...] = ("openwebui", "cline", "claude-code", "openai")

# Same limit as the engine (beta_max in chonk-route-swap.h), so a plan never records a value that is not applied.
MOE_CACHE_BIAS_MAX = 0.10
# CHONK_COLD_POLICY=balanced sets the bias to 0 when the MoE cache on a GPU is smaller than this.
BALANCED_BIAS_MIN_CACHE_MIB = 12 * 1024

PREFETCH_ENV_VARS: tuple[str, ...] = ("LLAMA_CHONK_MOE_PREFETCH", "LLAMA_NEMOCHONK_MOE_PREFETCH")

# GpuInfo.compute_cap when a dry run overrides the VRAM size. "override" means that the probe failed.
COMPUTE_CAP_NOT_PROBED = "not probed in dry run"

# Rejected or drifting knobs from v1/v2 ablations that must NEVER be enabled.
REJECTED_ENV_VARS: tuple[str, ...] = (
    "LLAMA_SUFFIX_CACHE",
    "LLAMA_MOE_CACHE_CRF_HALFLIFE",
    "LLAMA_MOE_CACHE_GDP3_BOOST",
    "LLAMA_MOE_CACHE_PROBATION",
    "LLAMA_V2_D1",
    "LLAMA_V2_D2",
    "LLAMA_V2_D3",
    "LLAMA_V2_E1",
    "LLAMA_V2_K1",
    "LLAMA_V2_K2",
)

# Server options can accumulate across env and argv, even with an explicit draft.
SPEC_ENV_VARS = (
    "LLAMA_ARG_MODEL_DRAFT",
    "LLAMA_ARG_SPEC_DRAFT_MODEL",
    "LLAMA_ARG_SPEC_DRAFT_HF_REPO",
    "LLAMA_ARG_SPEC_TYPE",
    "LLAMA_ARG_SPEC_SYNTH_LEN",
    "LLAMA_ARG_SPEC_SYNTH_RATES",
)
PERF_ENV_VARS = (
    "GGML_CUDA_DISABLE_GRAPHS",
    "LLAMA_MOE_CACHE_IN_GRAPH",
    "LLAMA_MOE_CACHE_TRACE",
    "LLAMA_GRAPH_REUSE_DISABLE",
    "GGML_CUDA_NO_PINNED",
    # Owned by --disk-stream / --pin-experts. A stale value would undo the mode the user picked.
    "LLAMA_MOE_CACHE_WILLNEED",
    "LLAMA_MOE_PIN_EXPERTS",
    # Owned by the v2.1 NemoChonk prefill selector so inherited shell values never leak into
    # --disk-stream, Vulkan, or non-NemoChonk launches.
    "CHONK_MULTI_SHAPE_GF_CACHE",
    "CHONK_PP_SINGLE_SWEEP",
    "CHONK_PP_SINGLE_SWEEP_GROUPED",
    "LLAMA_CHONK_BATCHED_PREFILL",
    "CHONK_GDP3_MMA",
    "CHONK_GDP3_V2",
    "CHONK_GDP3_FUSE_CONV_COPY",
    "CHONK_GDP3_FUSE_NORM",
    "CHONK_SWEEP_FUSE_HC",
    "CHONK_GDP3_STREAM_OVERLAP",
    "CHONK_INDEXER_TC",
    "CHONK_PP_SPARSE_FA_ALL_TILES",
    "CHONK_PP_SPARSE_FA_NCOLS1",
    "CHONK_PP_SPARSE_FA_GQA16",
    "CHONK_PP_DIRECT_TOPK_FA",
    "CHONK_DSA_RADIX_TOPK_2PASS",
    "CHONK_SM120A_MXFP4_TC",
    "CHONK_PREFILL_Q8_MXFP8_TC",
    "CHONK_GDP3_MMA_MODE",
    "CHONK_SM120_MXFP4_W4A4",
    "CHONK_PP_LAYER_MAJOR",
    "CHONK_PREFILL_Q8_INT8_TC",
    "CHONK_MMQ_Q8_0_FAST_PREFILL",
    # Owned by --sparse-down and --moe-cache-bias, which are opt-in on the command line only.
    "CHONK_CPU_SPARSE_DOWN",
    "CHONK_GPU_SPARSE_DOWN",
    "LLAMA_ARG_MOE_CACHE_BIAS",
)

REJECTED_CLI_FLAGS: tuple[str, ...] = (
    "--suffix-cache",
)


class LaunchConfigError(ValueError):
    """Raised when launcher arguments, hardware detection, or guardrails fail."""


@dataclass(frozen=True)
class GpuInfo:
    name: str
    vram_mib: float
    compute_cap: str
    sm_arch: str
    source: str


@dataclass(frozen=True)
class TierProfile:
    tier: str
    backend: str
    os_name: str
    vram_gib: float
    fitt_mib: int
    resident_vram: bool
    use_cmoe: bool
    use_moe_cache_fit: bool
    default_ctx: int
    default_batch: int
    default_ubatch: int
    default_n_parallel: int
    default_spec_depth: int
    draft_ubatch: int
    moe_cache_borrow: int
    fill_ctas: int
    selective_prefill_stream: int
    max_in_graph: int
    cache_ram_mib: int
    vulkan_gpu_moe_layers: int


@dataclass(frozen=True)
class LaunchPlan:
    os_name: str
    backend: str
    model_family: str
    gpu: GpuInfo
    profile: TierProfile
    env: dict[str, str]
    cmd: list[str]
    rejected_knobs_off: dict[str, str]
    preset: str | None = None
    model_variant: str | None = None
    notes: tuple[str, ...] = ()


def detect_os(override: str = "auto") -> str:
    norm = override.strip().lower()
    if norm == "auto":
        return "windows" if platform.system().lower().startswith("win") else "linux"
    if norm in OS_CHOICES:
        return norm
    raise LaunchConfigError(f"unsupported --os '{override}'; expected auto|linux|windows")


# ---------------------------------------------------------------------------
# CPU thread default: physical cores, not a hardcoded 16.
# ---------------------------------------------------------------------------

def parse_cpu_list(text: str) -> set[int]:
    """Parse a Linux cpulist string such as '0-3,8,10-11' into a set of CPU ids."""
    cpus: set[int] = set()
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    return cpus


def count_physical_cores_sysfs(sysfs_root: str | Path = "/sys", allowed: set[int] | None = None) -> int | None:
    """Count physical cores via cpu*/topology/{core_cpus_list,thread_siblings_list}.

    Each physical core is one unique SMT sibling set. When ``allowed`` is given
    (the process affinity mask), only cores with at least one allowed CPU count.
    Returns None if the topology files are missing or unreadable.
    """
    cpu_dir = Path(sysfs_root) / "devices" / "system" / "cpu"
    try:
        entries = [p for p in cpu_dir.iterdir() if re.fullmatch(r"cpu\d+", p.name)]
    except OSError:
        return None
    cores: set[frozenset[int]] = set()
    for entry in entries:
        cpu_id = int(entry.name[3:])
        if allowed is not None and cpu_id not in allowed:
            continue
        siblings = None
        for name in ("core_cpus_list", "thread_siblings_list"):
            try:
                siblings = parse_cpu_list((entry / "topology" / name).read_text())
                break
            except (OSError, ValueError):
                continue
        if not siblings:
            # Offline CPUs have no topology dir; skip them instead of failing.
            continue
        cores.add(frozenset(siblings))
    return len(cores) or None


def count_physical_cores_cpuinfo(cpuinfo: str, allowed: set[int] | None = None) -> int | None:
    """Count unique (physical id, core id) pairs in /proc/cpuinfo text."""
    cores: set[tuple[str, str]] = set()
    for block in re.split(r"\n\s*\n", cpuinfo):
        fields: dict[str, str] = {}
        for line in block.splitlines():
            if ":" in line:
                key, _, val = line.partition(":")
                fields[key.strip()] = val.strip()
        if "core id" not in fields:
            continue
        if allowed is not None and "processor" in fields:
            try:
                if int(fields["processor"]) not in allowed:
                    continue
            except ValueError:
                pass
        cores.add((fields.get("physical id", "0"), fields["core id"]))
    return len(cores) or None


def cgroup_cpu_limit(cgroup_root: str | Path = "/sys/fs/cgroup", proc_self_cgroup: str | None = None) -> int | None:
    """Return ceil(quota/period) from the cgroup v2 cpu.max of this process, or None if unlimited."""
    root = Path(cgroup_root)
    candidates = [root / "cpu.max"]
    if proc_self_cgroup is None:
        try:
            proc_self_cgroup = Path("/proc/self/cgroup").read_text()
        except OSError:
            proc_self_cgroup = ""
    for line in proc_self_cgroup.splitlines():
        if line.startswith("0::"):
            rel = line[3:].strip().lstrip("/")
            if rel:
                candidates.insert(0, root / rel / "cpu.max")
    for path in candidates:
        try:
            quota, period = path.read_text().split()[:2]
        except (OSError, ValueError):
            continue
        if quota == "max":
            return None
        try:
            q, p = int(quota), int(period)
        except ValueError:
            return None
        if q > 0 and p > 0:
            return max(1, -(-q // p))
        return None
    return None


def parse_windows_core_records(buf: bytes) -> int | None:
    """Count RelationProcessorCore (0) records in a GetLogicalProcessorInformationEx buffer.

    Each SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX record starts with
    DWORD Relationship, DWORD Size.
    """
    offset = 0
    cores = 0
    while offset + 8 <= len(buf):
        relationship = int.from_bytes(buf[offset:offset + 4], "little")
        size = int.from_bytes(buf[offset + 4:offset + 8], "little")
        if size <= 0:
            return None
        if relationship == 0:
            cores += 1
        offset += size
    return cores or None


def _windows_physical_cores() -> int | None:
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        fn = kernel32.GetLogicalProcessorInformationEx
        fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)]
        fn.restype = wintypes.BOOL
        length = wintypes.DWORD(0)
        fn(0, None, ctypes.byref(length))  # RelationProcessorCore; expected to fail with the size
        if length.value == 0:
            return None
        buf = ctypes.create_string_buffer(length.value)
        if not fn(0, buf, ctypes.byref(length)):
            return None
        return parse_windows_core_records(buf.raw[: length.value])
    except Exception:  # noqa: BLE001 - any ctypes failure means "unknown"
        return None


def _logical_fallback(logical: int | None) -> int:
    # Same heuristic llama.cpp uses when it cannot read the topology.
    if not logical or logical < 1:
        return 4
    return logical if logical <= 4 else logical // 2


def detect_physical_cores(
    *,
    system: str | None = None,
    sysfs_root: str | Path = "/sys",
    cpuinfo_path: str | Path = "/proc/cpuinfo",
    cgroup_root: str | Path = "/sys/fs/cgroup",
    proc_self_cgroup: str | None = None,
    affinity: set[int] | None = None,
    logical_count: int | None = None,
    windows_probe: Callable[[], int | None] | None = None,
) -> int:
    """Default llama-server thread count: physical cores usable by this process.

    Linux: unique SMT sibling sets from sysfs (then /proc/cpuinfo), limited to the
    affinity mask and capped by the cgroup v2 CPU quota.
    Windows: GetLogicalProcessorInformationEx via ctypes.
    Anything else, or if detection fails: logical/2 (logical if <= 4).
    """
    sys_name = (system or platform.system()).lower()
    if logical_count is None:
        logical_count = os.cpu_count()

    if sys_name.startswith("win"):
        probe = windows_probe or _windows_physical_cores
        cores = probe()
        return cores if cores and cores > 0 else _logical_fallback(logical_count)

    if affinity is None and hasattr(os, "sched_getaffinity"):
        try:
            affinity = set(os.sched_getaffinity(0))
        except OSError:
            affinity = None

    cores = None
    if sys_name == "linux":
        cores = count_physical_cores_sysfs(sysfs_root, affinity)
        if cores is None:
            try:
                cores = count_physical_cores_cpuinfo(Path(cpuinfo_path).read_text(), affinity)
            except OSError:
                cores = None
    if cores is None:
        usable = len(affinity) if affinity else logical_count
        cores = _logical_fallback(usable)

    if sys_name == "linux":
        quota = cgroup_cpu_limit(cgroup_root, proc_self_cgroup)
        if quota is not None:
            cores = min(cores, quota)
    return max(1, cores)


def normalize_sm_arch(compute_cap: str) -> str:
    raw = str(compute_cap).strip().lower()
    if not raw or raw in ("vulkan", "unknown", "n/a"):
        return raw or "unknown"
    if raw.startswith("sm_"):
        return raw
    m = re.fullmatch(r"(\d+)\.(\d+)", raw)
    if m:
        return f"sm_{m.group(1)}{m.group(2)}"
    return raw


def is_blackwell(compute_cap: str) -> bool:
    """True for compute capability 12.0 and later. Unknown or overridden values count as older GPUs."""
    m = re.fullmatch(r"(?:sm_)?(\d+)\.?\d[a-z]?", str(compute_cap).strip().lower())
    return m is not None and int(m.group(1)) >= 12


def parse_nvidia_smi_line(line: str, *, source: str = "nvidia-smi") -> GpuInfo:
    first = line.strip().splitlines()[0]
    parts = [p.strip() for p in first.split(",")]
    if len(parts) < 3:
        raise LaunchConfigError(f"unexpected nvidia-smi output: {line!r}")
    name = parts[0]
    compute_cap = parts[1]
    try:
        vram_mib = float(parts[2])
    except ValueError as exc:
        raise LaunchConfigError(f"invalid VRAM value in nvidia-smi output: {line!r}") from exc
    return GpuInfo(
        name=name,
        vram_mib=round(vram_mib, 2),
        compute_cap=compute_cap,
        sm_arch=normalize_sm_arch(compute_cap),
        source=source,
    )


def _query_nvidia_smi(gpu_index: int | str, smi_runner: Callable[[list[str]], str] | None) -> GpuInfo:
    cmd = [
        "nvidia-smi",
        f"--id={gpu_index}",
        "--query-gpu=name,compute_cap,memory.total",
        "--format=csv,noheader,nounits",
    ]
    if smi_runner is not None:
        return parse_nvidia_smi_line(smi_runner(cmd), source="nvidia-smi")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=10)
    except OSError as exc:
        raise LaunchConfigError(
            f"nvidia-smi unavailable ({exc}); pass --vram-gib or --vram-tier"
        ) from exc
    if proc.returncode != 0 or not proc.stdout.strip():
        raise LaunchConfigError(
            f"nvidia-smi failed (rc={proc.returncode}): {proc.stderr.strip()}; pass --vram-gib or --vram-tier"
        )
    return parse_nvidia_smi_line(proc.stdout, source="nvidia-smi")


def _override_compute_cap(
    *,
    backend: str,
    gpu_index: int | str,
    dry_run: bool,
    smi_runner: Callable[[list[str]], str] | None,
) -> str:
    """Compute capability of the real GPU when only its VRAM size is overridden, or "override" if unknown.

    A VRAM override says nothing about the architecture, so Blackwell prefill must survive it.
    A dry run never spawns nvidia-smi and returns COMPUTE_CAP_NOT_PROBED instead.
    """
    if backend == "vulkan":
        return "vulkan"
    if dry_run and smi_runner is None:
        return COMPUTE_CAP_NOT_PROBED
    if str(gpu_index) in ("", "-1"):
        return "override"
    try:
        return _query_nvidia_smi(gpu_index, smi_runner).compute_cap
    except Exception:  # noqa: BLE001 - best effort, the override must also work without nvidia-smi
        return "override"


def detect_gpu(
    *,
    backend: str,
    vram_gib: float | None = None,
    vram_tier: str = "auto",
    gpu_index: int | str = 0,
    dry_run: bool = False,
    smi_runner: Callable[[list[str]], str] | None = None,
) -> GpuInfo:
    if vram_gib is not None:
        if vram_gib <= 0:
            raise LaunchConfigError(f"--vram-gib must be > 0, got {vram_gib}")
        cap = _override_compute_cap(backend=backend, gpu_index=gpu_index, dry_run=dry_run, smi_runner=smi_runner)
        return GpuInfo(
            name=f"Override-{vram_gib:g}GiB ({backend})",
            vram_mib=round(float(vram_gib) * 1024.0, 2),
            compute_cap=cap,
            sm_arch=normalize_sm_arch(cap),
            source="cli:--vram-gib",
        )

    if vram_tier.lower() != "auto":
        tier_gib = tier_to_nominal_gib(vram_tier)
        cap = _override_compute_cap(backend=backend, gpu_index=gpu_index, dry_run=dry_run, smi_runner=smi_runner)
        return GpuInfo(
            name=f"Override-{normalize_vram_tier(vram_tier)} ({backend})",
            vram_mib=round(tier_gib * 1024.0, 2),
            compute_cap=cap,
            sm_arch=normalize_sm_arch(cap),
            source="cli:--vram-tier",
        )

    if backend == "vulkan":
        return GpuInfo(
            name="AMD Radeon 12GB (Vulkan)",
            vram_mib=12288.0,
            compute_cap="vulkan",
            sm_arch="vulkan",
            source="vulkan-default",
        )

    if dry_run and smi_runner is None:
        # 100% CPU-only dry-run never spawns nvidia-smi unless an explicit runner is injected.
        return GpuInfo(
            name="DryRun-Default-24GB",
            vram_mib=24576.0,
            compute_cap="8.6",
            sm_arch="sm_86",
            source="dry-run-default",
        )

    if str(gpu_index) in ("", "-1"):
        raise LaunchConfigError("CUDA_VISIBLE_DEVICES selects no GPU. Set --gpu-index or select a visible GPU.")
    return _query_nvidia_smi(gpu_index, smi_runner)


def normalize_vram_tier(tier: str) -> str:
    """Accept "24", "24gb" and "24GB" for the same tier."""
    norm = tier.strip().upper()
    return f"{norm}GB" if norm.isdigit() else norm


def tier_to_nominal_gib(tier: str) -> float:
    norm = normalize_vram_tier(tier)
    mapping = {
        "8GB": 8.0,
        "10GB": 10.0,
        "12GB": 12.0,
        "16GB": 16.0,
        "24GB": 24.0,
        "32GB": 32.0,
        "48GB": 48.0,
        "96GB": 96.0,
    }
    if norm not in mapping:
        raise LaunchConfigError(f"invalid VRAM tier '{tier}'; expected one of {VRAM_TIERS}")
    return mapping[norm]


def classify_vram_tier(vram_gib: float, override_tier: str = "auto", *, small_tiers: bool = False) -> str:
    """Map VRAM to a tier. Cards under 12 GB get their own tier only with ``small_tiers`` (set by --preset)."""
    if override_tier.lower() != "auto":
        norm = normalize_vram_tier(override_tier)
        if norm not in VRAM_TIERS:
            raise LaunchConfigError(f"invalid --vram-tier '{override_tier}'; expected one of {VRAM_TIERS}")
        return norm
    if small_tiers and vram_gib <= 9.0:
        return "8GB"
    if small_tiers and vram_gib <= 11.5:
        return "10GB"
    if vram_gib <= 14.0:
        return "12GB"
    if vram_gib <= 20.0:
        return "16GB"
    if vram_gib <= 28.0:
        return "24GB"
    if vram_gib <= 40.0:
        return "32GB"
    if vram_gib <= 72.0:
        return "48GB"
    return "96GB"


_GGUF_ARCH_TO_FAMILY: dict[str, str] = {
    "nemochonk": "nemochonk",
    "qwen4exp": "qwen4-moe",
    "qwen35moe": "qwen4-moe",
    "qwen3next": "qwen4-moe",
    "qwen3moe": "qwen4-moe",
    "qwen2moe": "qwen4-moe",
    "deepseek": "deepseek-moe",
    "deepseek2": "deepseek-moe",
    "deepseek3": "deepseek-moe",
    "deepseek32": "deepseek-moe",
    "deepseek4": "deepseek-moe",
    "deepseek41": "deepseek-moe",
    "mistral3": "mixtral",
    "mistral-large4": "mixtral",
    "nemotron_h": "generic",
    "nemotron-h": "generic",
    "nemotron_h_moe": "generic",
    "openai-moe": "generic",
    "glm5-next": "generic",
}


_GGUF_SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


class _GgufHeader:
    """Forward-only reader for a GGUF v2/v3 header. Raises on anything malformed."""

    def __init__(self, fh: BinaryIO, file_size: int) -> None:
        self.fh = fh
        self.file_size = file_size
        if fh.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        version, self.n_tensors, self.n_kv = self.unpack("<IQQ")
        if version not in (2, 3) or self.n_kv > 65536:
            raise ValueError("unsupported GGUF header")

    def unpack(self, fmt: str) -> tuple[Any, ...]:
        size = struct.calcsize(fmt)
        data = self.fh.read(size)
        if len(data) != size:
            raise EOFError("GGUF header is truncated")
        return struct.unpack(fmt, data)

    def skip_bytes(self, n: int) -> None:
        if n < 0 or self.fh.tell() + n > self.file_size:
            raise EOFError("GGUF seek beyond EOF")
        self.fh.seek(n, os.SEEK_CUR)

    def read_str(self) -> str:
        (slen,) = self.unpack("<Q")
        if slen > 1024 * 1024:
            raise ValueError("unreasonable GGUF string length")
        data = self.fh.read(slen)
        if len(data) != slen:
            raise EOFError("GGUF header is truncated")
        return data.decode("utf-8", errors="replace")

    def skip_str(self) -> None:
        (slen,) = self.unpack("<Q")
        if slen > 16 * 1024 * 1024:
            raise ValueError("unreasonable GGUF string length")
        self.skip_bytes(slen)

    def skip_val(self, vtype: int) -> None:
        if vtype in _GGUF_SCALAR_SIZES:
            self.skip_bytes(_GGUF_SCALAR_SIZES[vtype])
        elif vtype == 8:
            self.skip_str()
        elif vtype == 9:
            elem_type, count = self.unpack("<IQ")
            if elem_type in _GGUF_SCALAR_SIZES:
                self.skip_bytes(_GGUF_SCALAR_SIZES[elem_type] * count)
                return
            if count > 1_000_000:
                raise ValueError("unreasonable GGUF array")
            for _ in range(count):
                self.skip_val(elem_type)
        else:
            raise ValueError(f"unknown GGUF kv type {vtype}")


def read_gguf_architecture(model_path: str | Path) -> str | None:
    """Read general.architecture from a local GGUF v2/v3 header, or None if unreadable."""
    p = Path(model_path)
    try:
        if not p.is_file():
            return None
        with p.open("rb") as fh:
            header = _GgufHeader(fh, p.stat().st_size)
            for _ in range(min(header.n_kv, 4096)):
                key = header.read_str()
                (vtype,) = header.unpack("<I")
                if key == "general.architecture" and vtype == 8:
                    return header.read_str().strip().lower()
                header.skip_val(vtype)
    except Exception:  # noqa: BLE001
        return None
    return None


# The tensors that -cmoe keeps on the host (llm_ffn_exps_cpu_override in llama.cpp).
_EXPERT_TENSOR_RE = re.compile(r"\.ffn_(up|down|gate|gate_up)_(ch|)exps")


def read_gguf_expert_bytes(model_path: str | Path) -> int | None:
    """Sum the file bytes of the MoE expert tensors, or None if the header is unreadable or has no experts."""
    p = Path(model_path)
    try:
        if not p.is_file():
            return None
        file_size = p.stat().st_size
        with p.open("rb") as fh:
            header = _GgufHeader(fh, file_size)
            if header.n_tensors > 1_000_000:
                return None
            alignment = 32
            for _ in range(header.n_kv):
                key = header.read_str()
                (vtype,) = header.unpack("<I")
                if key == "general.alignment" and vtype == 4:
                    (alignment,) = header.unpack("<I")
                else:
                    header.skip_val(vtype)
            tensors: list[tuple[int, bool]] = []
            for _ in range(header.n_tensors):
                name = header.read_str()
                (n_dims,) = header.unpack("<I")
                if n_dims > 8:
                    return None
                header.skip_bytes(8 * n_dims + 4)  # dimensions and ggml type
                (offset,) = header.unpack("<Q")
                tensors.append((offset, _EXPERT_TENSOR_RE.search(name) is not None))
            data_size = file_size - (fh.tell() + alignment - 1) // alignment * alignment
    except Exception:  # noqa: BLE001
        return None

    # A tensor ends where the next one starts, so no table of ggml type sizes is needed.
    tensors.sort()
    ends = [offset for offset, _ in tensors[1:]] + [data_size]
    if not tensors or tensors[-1][0] > data_size:
        return None
    return sum(end - offset for (offset, is_expert), end in zip(tensors, ends) if is_expert) or None


def detect_model_family(model_path: str | Path, override: str = "auto") -> str:
    norm = override.strip().lower()
    if norm != "auto":
        if norm in _VARIANTS_BY_NAME:
            return _VARIANTS_BY_NAME[norm].family
        if norm not in MODEL_FAMILIES:
            raise LaunchConfigError(f"unsupported --model-family '{override}'; expected auto|{ '|'.join(MODEL_FAMILIES) }")
        return norm

    # 1. Authoritative GGUF header metadata when the file is present locally.
    gguf_arch = read_gguf_architecture(model_path)
    if gguf_arch and gguf_arch in _GGUF_ARCH_TO_FAMILY:
        return _GGUF_ARCH_TO_FAMILY[gguf_arch]

    # 2. Match explicit family tokens against the normalized basename ONLY
    #    (never match parent directories like /opt/chonk.cpp/Qwen4-35B.gguf).
    basename = PurePosixPath(str(model_path).replace("\\", "/")).name.lower()
    if any(tok in basename for tok in ("qwen4", "qwen3.5", "qwen3_5", "ornith", "qwen3-next", "qwen3next", "qwen3moe", "qwen3-moe", "qwen2moe")):
        return "qwen4-moe"
    if any(tok in basename for tok in ("deepseek", "dsv2", "dsv3", "dsv4")):
        return "deepseek-moe"
    if any(tok in basename for tok in ("mixtral", "mistral-large", "mistral3")):
        return "mixtral"
    if "nemochonk" in basename:
        return "nemochonk"
    return "generic"


@dataclass(frozen=True)
class ModelVariant:
    """One model that --preset tunes for, matched on GGUF architecture plus general.name or the filename."""

    name: str
    family: str  # one of MODEL_FAMILIES, which selects the env and draft stack
    archs: tuple[str, ...]
    pattern: str
    activation: str  # expert FFN activation in the engine: relu2 | silu | gelu
    # Models around 30B have small dense weights, which leaves VRAM for more context.
    compact: bool = False
    has_mtp: bool = True


_QWEN_MOE_ARCHS = ("qwen4exp", "qwen4moe", "qwen35moe", "qwen3next", "qwen3moe")
_DEEPSEEK_ARCHS = ("deepseek2", "deepseek3", "deepseek32", "deepseek4", "deepseek41")
_NEMOTRON_ARCHS = ("nemotron_h_moe", "nemotron_h")

# First match wins, so names that are also part of another model's name come first.
MODEL_VARIANTS: tuple[ModelVariant, ...] = (
    ModelVariant("nemochonk-95b", "nemochonk", ("nemochonk", "nemotron_h_moe"), r"nemochonk|95b-a7b", "relu2"),
    ModelVariant("ornith-1.5", "qwen4-moe", ("ornith", *_QWEN_MOE_ARCHS), r"ornith", "silu", compact=True),
    ModelVariant("cascade-3-30b-a3b", "generic", _NEMOTRON_ARCHS, r"cascade-?3", "relu2", compact=True),
    ModelVariant("qwen4-35b-a3b", "qwen4-moe", _QWEN_MOE_ARCHS, r"qwen-?4.*35b", "silu", compact=True),
    ModelVariant("qwen3-30b-a3b", "qwen4-moe", ("qwen3moe",), r"qwen-?3-.*30b-a3b", "silu", compact=True, has_mtp=False),
    ModelVariant("gemma-4-26b-a4b", "generic", ("gemma4",), r"gemma-?4.*26b", "gelu", compact=True),
    ModelVariant("deepseek-v4.1-flash", "deepseek-moe", _DEEPSEEK_ARCHS, r"deepseek-?v?4[.-]?1.*flash", "silu"),
    ModelVariant("mistral-5-flash", "mixtral", ("mistral", "mistral3", "mistral4", "mistral_large4"), r"mistral-?5.*flash", "silu"),
)
_VARIANTS_BY_NAME = {v.name: v for v in MODEL_VARIANTS}

# Activation for models that are no known variant. "generic" stays unknown.
_FAMILY_ACTIVATION = {"nemochonk": "relu2", "qwen4-moe": "silu", "deepseek-moe": "silu", "mixtral": "silu"}


@dataclass(frozen=True)
class GgufIdentity:
    architecture: str | None = None
    name: str | None = None
    context_length: int | None = None


def read_gguf_identity(model_path: str | Path) -> GgufIdentity:
    """Read architecture, general.name and the trained context. Fields that cannot be read are None."""
    arch: str | None = None
    name: str | None = None
    ctx: int | None = None
    p = Path(model_path)
    try:
        if p.is_file():
            with p.open("rb") as fh:
                header = _GgufHeader(fh, p.stat().st_size)
                for _ in range(header.n_kv):
                    key = header.read_str()
                    (vtype,) = header.unpack("<I")
                    if key == "general.architecture" and vtype == 8:
                        arch = header.read_str().strip().lower()
                    elif key == "general.name" and vtype == 8:
                        name = header.read_str().strip()
                    elif key.endswith(".context_length") and vtype in (4, 10):
                        (ctx,) = header.unpack("<I" if vtype == 4 else "<Q")
                    else:
                        header.skip_val(vtype)
                    if arch and name and ctx:
                        break
    except Exception:  # noqa: BLE001 - keep what was read before the damage
        pass
    return GgufIdentity(arch or None, name or None, ctx or None)


def _model_label(text: str) -> str:
    """Lower-case a model name and use '-' for spaces and underscores."""
    return re.sub(r"[\s_]+", "-", text.strip().lower())


def _basename(path: str | Path) -> str:
    return PurePosixPath(str(path).replace("\\", "/")).name


def detect_model_variant(
    model_path: str | Path, override: str = "auto", identity: GgufIdentity | None = None,
) -> ModelVariant | None:
    """Find the tuned model. The GGUF architecture must agree when the header is readable."""
    norm = override.strip().lower()
    if norm in _VARIANTS_BY_NAME:
        return _VARIANTS_BY_NAME[norm]
    ident = read_gguf_identity(model_path) if identity is None else identity
    arch = ident.architecture.replace("-", "_") if ident.architecture else None
    labels = [_model_label(t) for t in (ident.name, _basename(model_path)) if t]
    for variant in MODEL_VARIANTS:
        if norm != "auto" and variant.family != norm:
            continue
        if arch is not None and arch not in variant.archs:
            continue
        # Every GGUF with the nemochonk architecture is NemoChonk, whatever the file is called.
        if arch == "nemochonk" or any(re.search(variant.pattern, label) for label in labels):
            return variant
    return None


def detect_ffn_activation(family: str, variant: ModelVariant | None, identity: GgufIdentity) -> str:
    """Activation of the experts: relu2, silu, gelu or unknown."""
    if variant is not None:
        return variant.activation
    if (identity.architecture or "").replace("-", "_") in _NEMOTRON_ARCHS:
        return "relu2"
    return _FAMILY_ACTIVATION.get(family, "unknown")


def detect_draft_type(draft_path: str | Path) -> str | None:
    """Speculation type of a block-diffusion or MTP draft from its header or filename, None if it is neither."""
    ident = read_gguf_identity(draft_path)
    label = " ".join(_model_label(t) for t in (ident.name, _basename(draft_path)) if t)
    if re.search(r"dflash-?2", label):
        return "draft-dflash2"
    if ident.architecture == "dflash" or "dflash" in label:
        return "draft-dflash"
    if "mtp" in label:
        return "draft-mtp"
    return None


def _default_fill_ctas(sm_arch: str, tier: str) -> int:
    if sm_arch in ("sm_89", "sm_120"):
        return 8
    if sm_arch in ("sm_75", "sm_80", "sm_86"):
        return 4
    return 8 if tier in ("32GB", "96GB") else 4


def select_tier_profile(
    gpu: GpuInfo,
    *,
    backend: str,
    os_name: str,
    vram_tier_override: str = "auto",
    force_cmoe: bool = False,
    n_parallel: int | None = None,
    cache_ram_mib: int | None = None,
    vulkan_gpu_moe_layers: int = 3,
    small_tiers: bool = False,
) -> TierProfile:
    if backend not in BACKENDS:
        raise LaunchConfigError(f"unsupported --backend '{backend}'; expected cuda|vulkan")
    if os_name not in OS_CHOICES:
        raise LaunchConfigError(f"unsupported OS '{os_name}'")

    vram_gib = round(gpu.vram_mib / 1024.0, 2)
    tier = classify_vram_tier(vram_gib, vram_tier_override, small_tiers=small_tiers)
    is_linux = os_name == "linux"
    fill_ctas = _default_fill_ctas(gpu.sm_arch, tier)

    if backend == "vulkan":
        # AMD 12GB (or Vulkan) uses static -ot splitting with GDP3=0.
        fitt = 1024 if is_linux else 1536
        ram_mib = 512 if cache_ram_mib is None else int(cache_ram_mib)
        return TierProfile(
            tier=tier,
            backend="vulkan",
            os_name=os_name,
            vram_gib=vram_gib,
            fitt_mib=fitt,
            resident_vram=False,
            use_cmoe=False,
            use_moe_cache_fit=False,
            default_ctx=8192,
            default_batch=512,
            default_ubatch=512,
            default_n_parallel=1 if n_parallel is None else int(n_parallel),
            default_spec_depth=2,
            draft_ubatch=64,
            moe_cache_borrow=0,
            fill_ctas=0,
            selective_prefill_stream=0,
            max_in_graph=8,
            cache_ram_mib=ram_mib,
            vulkan_gpu_moe_layers=max(0, int(vulkan_gpu_moe_layers)),
        )

    # Linux -fitt margins calibrated to the 6 live Vast.ai receipts (docs/receipts/vast_*.json);
    # Windows margins retain WDDM headroom.
    # 8GB and 10GB have no receipt yet. They use smaller batches than 12GB, so they need less headroom.
    tier_table: dict[str, dict[str, Any]] = {
        "8GB": {
            "fitt_win": 1280, "fitt_linux": 1536,
            "ctx": 4096, "batch": 512, "ubatch": 256, "draft_ubatch": 64,
            "borrow": 0, "selective": 0, "max_in_graph": 8, "np": 1, "spec_depth": 2, "resident": False,
        },
        "10GB": {
            "fitt_win": 1536, "fitt_linux": 2048,
            "ctx": 8192, "batch": 512, "ubatch": 512, "draft_ubatch": 64,
            "borrow": 0, "selective": 0, "max_in_graph": 8, "np": 1, "spec_depth": 2, "resident": False,
        },
        "12GB": {
            "fitt_win": 1536, "fitt_linux": 2304,
            "ctx": 8192, "batch": 512, "ubatch": 512, "draft_ubatch": 64,
            "borrow": 0, "selective": 0, "max_in_graph": 8, "np": 1, "spec_depth": 2, "resident": False,
        },
        "16GB": {
            "fitt_win": 1638, "fitt_linux": 2560,
            "ctx": 8192, "batch": 1024, "ubatch": 1024, "draft_ubatch": 64,
            "borrow": 0, "selective": 0, "max_in_graph": 8, "np": 1, "spec_depth": 2, "resident": False,
        },
        "24GB": {
            "fitt_win": 3776, "fitt_linux": 3072,
            "ctx": 16384, "batch": 4096, "ubatch": 4096, "draft_ubatch": 256,
            "borrow": 1, "selective": 1, "max_in_graph": 8, "np": 1, "spec_depth": 2, "resident": False,
        },
        "32GB": {
            "fitt_win": 2560, "fitt_linux": 2560,
            "ctx": 32768, "batch": 4096, "ubatch": 4096, "draft_ubatch": 512,
            "borrow": 1, "selective": 1, "max_in_graph": 32, "np": 1, "spec_depth": 2, "resident": False,
        },
        "48GB": {
            "fitt_win": 2560, "fitt_linux": 2560,
            "ctx": 32768, "batch": 4096, "ubatch": 4096, "draft_ubatch": 512,
            "borrow": 1, "selective": 1, "max_in_graph": 32, "np": 1, "spec_depth": 2, "resident": False,
        },
        "96GB": {
            "fitt_win": 2048, "fitt_linux": 1536,
            "ctx": 65536, "batch": 4096, "ubatch": 4096, "draft_ubatch": 512,
            "borrow": 0 if not force_cmoe else 1, "selective": 0 if not force_cmoe else 1,
            "max_in_graph": 32, "np": 8, "spec_depth": 2, "resident": not force_cmoe,
        },
    }

    cfg = tier_table[tier]
    eff_np = cfg["np"] if n_parallel is None else int(n_parallel)
    if eff_np < 1 or eff_np > 32:
        raise LaunchConfigError(f"--n-parallel must be in 1..32, got {eff_np}")

    # Expand in-graph MoE lookup ceiling for multi-user (-np 2..32) or high-VRAM tiers.
    max_in_graph = cfg["max_in_graph"]
    if eff_np > 1:
        max_in_graph = 32
    default_ctx = max(int(cfg["ctx"]), eff_np * 512)

    resident = bool(cfg["resident"])
    use_cmoe = not resident
    use_moe_cache_fit = not resident

    return TierProfile(
        tier=tier,
        backend="cuda",
        os_name=os_name,
        vram_gib=vram_gib,
        fitt_mib=cfg["fitt_linux"] if is_linux else cfg["fitt_win"],
        resident_vram=resident,
        use_cmoe=use_cmoe,
        use_moe_cache_fit=use_moe_cache_fit,
        default_ctx=default_ctx,
        default_batch=cfg["batch"],
        default_ubatch=cfg["ubatch"],
        default_n_parallel=eff_np,
        default_spec_depth=cfg["spec_depth"],
        draft_ubatch=cfg["draft_ubatch"],
        moe_cache_borrow=cfg["borrow"],
        fill_ctas=fill_ctas,
        selective_prefill_stream=cfg["selective"],
        max_in_graph=max_in_graph,
        cache_ram_mib=0 if cache_ram_mib is None else int(cache_ram_mib),
        vulkan_gpu_moe_layers=0,
    )


def build_vulkan_ot_pattern(gpu_moe_layers: int) -> str:
    """Keep layers [0, gpu_moe_layers) on GPU and override higher MoE layers to CPU.

    Must never emit commas because llama.cpp splits `-ot` on `,`.
    """
    if gpu_moe_layers <= 0:
        return r"blk\.\d+\.ffn_.*_exps\.=CPU"
    digits = str(gpu_moe_layers)
    n_digits = len(digits)
    parts: list[str] = []
    # Match exact n-digit numbers >= gpu_moe_layers without any commas
    for pos in range(n_digits - 1, -1, -1):
        d = int(digits[pos])
        lo = d if pos == n_digits - 1 else d + 1
        if lo <= 9:
            prefix = digits[:pos]
            cur = str(lo) if lo == 9 else f"[{lo}-9]"
            suffix = "[0-9]" * (n_digits - 1 - pos)
            parts.append(f"{prefix}{cur}{suffix}")
    # Match any integer with strictly more than n_digits digits (comma-free)
    parts.append("[1-9]" + "[0-9]" * n_digits + "+")
    return rf"blk\.(?:{'|'.join(parts)})\.ffn_.*_exps\.=CPU"


def _effective_spec_depth(profile: TierProfile, spec_depth: int | None) -> int:
    depth = profile.default_spec_depth if spec_depth is None else int(spec_depth)
    slots = profile.default_n_parallel
    if slots > 16:
        raise LaunchConfigError("--draft requires -np <= 16. More slots leave no room for draft tokens.")
    if depth < 0:
        raise LaunchConfigError("--spec-depth must be non-negative")
    # Match the server's multi-user recurrent snapshot and coalesced decode-width budget (max 32 rows).
    if slots == 1:
        return depth
    return min(depth, 1 if slots >= 11 else 2)


def _nemochonk_prefill_env(*, blackwell: bool, disk_stream: bool) -> dict[str, str]:
    """v2.1 NemoChonk prefill settings. The engine reads them as exact "1"/"0" strings."""
    if disk_stream:
        # The single sweep stages experts asynchronously, so it needs all of them in pinned RAM.
        return {
            "CHONK_PP_SINGLE_SWEEP": "0",
            "CHONK_PP_SINGLE_SWEEP_GROUPED": "0",
            "CHONK_SM120A_MXFP4_TC": "0",
            "CHONK_PREFILL_Q8_MXFP8_TC": "0",
            "CHONK_GDP3_MMA_MODE": "exact",
        }
    return {
        "CHONK_PP_SINGLE_SWEEP": "1",
        "CHONK_PP_SINGLE_SWEEP_GROUPED": "1",
        "LLAMA_CHONK_BATCHED_PREFILL": "1",
        "CHONK_GDP3_MMA": "1",
        "CHONK_GDP3_V2": "1",
        "CHONK_GDP3_FUSE_CONV_COPY": "1",
        "CHONK_GDP3_FUSE_NORM": "1",
        "CHONK_SWEEP_FUSE_HC": "1",
        "CHONK_GDP3_STREAM_OVERLAP": "1",
        "CHONK_INDEXER_TC": "1",
        "CHONK_PP_SPARSE_FA_ALL_TILES": "1",
        "CHONK_PP_SPARSE_FA_NCOLS1": "4",
        "CHONK_PP_SPARSE_FA_GQA16": "1",
        "CHONK_PP_DIRECT_TOPK_FA": "1",
        "CHONK_DSA_RADIX_TOPK_2PASS": "1",
        # Keep CHONK_SM120A_MXFP4_TC=0 even on Blackwell: 5090 rc3/rc4 receipts
        # measured faster PP32K (12,809 tok/s) with MXFP8 + BF16 GDP and TC=0.
        "CHONK_SM120A_MXFP4_TC": "0",
        "CHONK_PREFILL_Q8_MXFP8_TC": "1" if blackwell else "0",
        "CHONK_GDP3_MMA_MODE": "bf16" if blackwell else "exact",
    }


def build_launch_env(
    profile: TierProfile,
    *,
    model_family: str,
    gpu_index: int | str | None = 0,
    has_draft: bool = False,
    spec_depth: int | None = None,
    ludicrous: bool = False,
    experimental_prefetch: bool = False,
    experimental_sniper: bool = False,
    disk_stream: bool = False,
    pin_experts: bool = False,
    compute_cap: str = "unknown",
    temp: float = 0.0,
    exact_prefill: bool = False,
    spec_type: str | None = None,
) -> dict[str, str]:
    if profile.backend == "vulkan":
        return {
            "LLAMA_NEMOCHONK_GDP3": "0",
            "LLAMA_CHONK_MOE_PREFETCH": "0",
            "LLAMA_NEMOCHONK_MOE_PREFETCH": "0",
            "LLAMA_MMVQ_MXFP4_REUSE": "0",
        }

    # Keep generalized MoE prefetch ON only for live-verified families (nemochonk)
    # unless explicitly opted in via --experimental-prefetch.
    # Keep Sniper toggles OFF by default unless --experimental-sniper is set.
    prefetch_on = "1" if not ludicrous and (model_family == "nemochonk" or experimental_prefetch) else "0"
    sniper_on = "1" if experimental_sniper else "0"
    env: dict[str, str] = {
        "LLAMA_CHONK_MOE_PREFETCH": prefetch_on,
        "LLAMA_NEMOCHONK_MOE_PREFETCH": prefetch_on,
        "LLAMA_MOE_CACHE_STATS": "1",
        "LLAMA_MMVQ_MXFP4_REUSE": "0",
        "LLAMA_DRAFT_GPU_ARGMAX": "1",
        "LLAMA_TARGET_GREEDY_ARGMAX": "1" if temp == 0 else "0",
        "LLAMA_CHONK_GRAPH_CACHE": "1",
        "LLAMA_MOE_CACHE_SPLIT_JOIN": sniper_on,
        "LLAMA_MOE_PREFILL_STREAM_LOOKAHEAD": sniper_on,
    }
    if gpu_index is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
        if str(gpu_index).split(",", 1)[0].strip().isdigit():
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

    if profile.use_moe_cache_fit or model_family == "nemochonk":
        env["LLAMA_MOE_CACHE_FILL_CTAS"] = str(profile.fill_ctas)
    if profile.use_moe_cache_fit:
        env["LLAMA_MOE_CACHE_BORROW"] = str(profile.moe_cache_borrow)
        env["LLAMA_MOE_CACHE_MAX_IN_GRAPH"] = str(profile.max_in_graph)
        if profile.default_n_parallel >= 8:
            env["LLAMA_CHONK_MULTI_SLOT"] = "1"
        if profile.selective_prefill_stream:
            env["LLAMA_MOE_PREFILL_STREAM"] = "1"
            env["LLAMA_MOE_PREFILL_STREAM_SELECTIVE"] = "1"

    if model_family == "nemochonk":
        # Verified v2.0.1 CUDA NemoChonk runtime stack (FILL_OPT=0 and class_lru default per #17/#10).
        env.update({
            "LLAMA_NEMOCHONK_GDP3": "compact",
            "LLAMA_CHONK_MEGAFUSE": "1",
            "LLAMA_CHONK_WIDE_MXFP4": "1",
            "LLAMA_CHONK_FILL_OPT": "0",
            "LLAMA_CHONK_FILL_PRIO": "1",
            "LLAMA_MOE_CACHE_EVICT_POLICY": "class_lru",
            "LLAMA_MMQ_Q8_1_FP16_SCALE": "1",
            "LLAMA_MOE_PREFILL_STAGE_OVERLAP": "1",
            "LLAMA_MOE_CACHE_MAX_IN_GRAPH": "32",
            "LLAMA_CHONK_ROLLBACK_STRIDE": "16",
            "CHONK_DSA_RADIX_TOPK": "1",
            "CHONK_SM120_MXFP4_W4A4": "0",
            "CHONK_PP_LAYER_MAJOR": "0",
            "CHONK_PREFILL_Q8_INT8_TC": "0",
            "CHONK_MMQ_Q8_0_FAST_PREFILL": "0",
            "CHONK_MULTI_SHAPE_GF_CACHE": "1",
        })
        env.update(_nemochonk_prefill_env(
            blackwell=is_blackwell(compute_cap) and not exact_prefill, disk_stream=disk_stream))
        if profile.default_n_parallel == 1 and has_draft and temp == 0 and spec_type in (None, "draft-mtp"):
            eff_depth = _effective_spec_depth(profile, spec_depth)
            last_bucket = 30 if profile.moe_cache_borrow == 1 else 31
            env.update({
                "LLAMA_SPEC_WIDE_VERIFY": "1",
                "LLAMA_SPEC_NGRAM_EXACT": "1",
                "LLAMA_SPEC_NGRAM_SCOPE": "session",
                "LLAMA_SPEC_VERIFY_BUCKETS": f"1,2,4,8,16,24,{last_bucket}",
                "LLAMA_SPEC_MTP_BUCKETS": ",".join(str(i) for i in range(1, eff_depth + 1)),
            })

    if disk_stream:
        env["LLAMA_MOE_CACHE_WILLNEED"] = "1"
    if pin_experts:
        env["LLAMA_MOE_PIN_EXPERTS"] = "1"
    if has_draft and spec_type == "draft-dflash2":
        env["CHONK_DFLASH2_BELLMAN"] = "1"

    return env


def _target_path(path: Path, os_name: str) -> str:
    raw = str(path)
    if os_name == "linux":
        return str(PurePosixPath(raw.replace("\\", "/")))
    return str(PureWindowsPath(raw))


def auto_ubatch(default_ubatch: int, ctx: int) -> int:
    """Default -ub for a context size. Compute buffers grow with both, so long contexts need smaller tiles (#17)."""
    if ctx >= 512 * 1024:
        return min(default_ubatch, 512)
    if ctx >= 128 * 1024:
        return min(default_ubatch, 1024)
    return default_ubatch


def build_server_cmd(
    *,
    bin_dir: Path,
    model: Path,
    profile: TierProfile,
    model_family: str,
    host: str = "127.0.0.1",
    port: int = 8080,
    draft: Path | None = None,
    mmproj: Path | None = None,
    no_mmproj_offload: bool = False,
    mmproj_on_demand: bool = False,
    ctx: int | None = None,
    ubatch: int | None = None,
    threads: int | None = None,
    spec_depth: int | None = None,
    cache_mib: int = 0,
    jinja: bool = False,
    map_model: bool = False,
    ludicrous: bool = False,
    no_warmup: bool = False,
    temp: float = 0.0,
    moe_cache_bias: float = 0.0,
    spec_type: str | None = None,
) -> list[str]:
    if not 0.0 <= moe_cache_bias <= MOE_CACHE_BIAS_MAX:
        raise LaunchConfigError(f"--moe-cache-bias must be in 0.0..{MOE_CACHE_BIAS_MAX:.2f}, got {moe_cache_bias}")
    if moe_cache_bias > 0 and not profile.use_cmoe:
        raise LaunchConfigError("--moe-cache-bias requires the CUDA MoE cache (not Vulkan or 96GB resident VRAM)")
    if not math.isfinite(temp) or temp < 0:
        raise LaunchConfigError("--temp must be finite and non-negative")
    if cache_mib < 0:
        raise LaunchConfigError("--cache-mib must be non-negative")
    if cache_mib > 0 and not profile.use_cmoe:
        if profile.resident_vram:
            raise LaunchConfigError("--cache-mib requires --force-cmoe on the 96GB resident tier")
        raise LaunchConfigError("--cache-mib requires CUDA with -cmoe")
    if mmproj_on_demand and mmproj is None:
        raise LaunchConfigError("--mmproj-on-demand requires --mmproj")
    if no_mmproj_offload and mmproj is None:
        raise LaunchConfigError("--no-mmproj-offload requires --mmproj")
    if ludicrous and (profile.backend != "cuda" or profile.resident_vram):
        raise LaunchConfigError("--ludicrous requires CUDA with the in-graph MoE cache (not Vulkan or 96GB resident VRAM)")
    if ubatch is not None and int(ubatch) <= 0:
        raise LaunchConfigError(f"--ubatch must be > 0, got {ubatch}")
    if threads is None:
        threads = detect_physical_cores()
    server_bin = "llama-server.exe" if profile.os_name == "windows" else "llama-server"
    eff_ctx = profile.default_ctx if ctx is None else int(ctx)
    eff_ubatch = auto_ubatch(profile.default_ubatch, eff_ctx) if ubatch is None else int(ubatch)
    eff_batch = max(profile.default_batch, eff_ubatch)
    exe_path = _target_path(bin_dir, profile.os_name)
    exe_full = (
        str(PurePosixPath(exe_path) / server_bin)
        if profile.os_name == "linux"
        else str(PureWindowsPath(exe_path) / server_bin)
    )

    cmd: list[str] = [
        exe_full,
        "-m", _target_path(model, profile.os_name),
        "--host", host,
        "--port", str(port),
        "-ngl", "all",
        "-fit", "off",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-c", str(eff_ctx),
        "-b", str(eff_batch),
        "-ub", str(eff_ubatch),
        "-np", str(profile.default_n_parallel),
        "-t", str(threads),
        "-tb", str(threads),
        "--cache-ram", str(profile.cache_ram_mib),
        "--temp", "0" if temp == 0 else str(temp),
        "--seed", "35028",
    ]
    if no_warmup:
        cmd.append("--no-warmup")

    if profile.backend == "vulkan":
        cmd.extend(["-ot", build_vulkan_ot_pattern(profile.vulkan_gpu_moe_layers)])
    else:
        if profile.use_cmoe:
            cmd.append("-cmoe")
        cmd.extend(["-lm", "mmap" if map_model else "none"])
        if cache_mib > 0:
            cmd.extend(["--moe-cache-mib", str(cache_mib), "--moe-cache-cpu-share", "0.00"])
        elif profile.use_moe_cache_fit:
            cmd.extend(["--moe-cache-fit", "-fitt", str(profile.fitt_mib)])
        if moe_cache_bias > 0:
            cmd.extend(["--moe-cache-bias", f"{moe_cache_bias:g}"])

    if jinja:
        cmd.append("--jinja")

    if ludicrous:
        cmd.append("--ludicrous")

    if mmproj is not None:
        cmd.extend(["--mmproj", _target_path(mmproj, profile.os_name)])
        if mmproj_on_demand:
            cmd.append("--mmproj-on-demand")
        if no_mmproj_offload:
            cmd.append("--no-mmproj-offload")

    if draft is not None:
        eff_depth = _effective_spec_depth(profile, spec_depth)
        use_nemochonk_wide_spec = (
            profile.backend == "cuda"
            and model_family == "nemochonk"
            and profile.default_n_parallel == 1
            and temp == 0
            and spec_type in (None, "draft-mtp")
        )
        if use_nemochonk_wide_spec:
            spec_type = "ngram-mod,draft-mtp"
        elif spec_type is not None:
            pass
        elif model_family == "mixtral":
            spec_type = "draft-simple"
        else:
            spec_type = "draft-mtp"
        cmd.extend([
            "--spec-type", spec_type,
            "--spec-draft-model", _target_path(draft, profile.os_name),
            "--spec-draft-n-max", str(eff_depth),
            "--spec-draft-sampling", "greedy",
            "--spec-draft-ngl", "all",
            "--spec-draft-n-ubatch", str(profile.draft_ubatch),
        ])
        if use_nemochonk_wide_spec:
            cmd.extend([
                "--spec-rs-seq-max", "31",
                "--spec-ngram-mod-n-max", "31",
                "--spec-ngram-mod-n-min", "2",
                "--spec-ngram-mod-n-match", "12",
            ])

    return cmd


def _has_speculation(cmd: list[str], env: dict[str, str]) -> bool:
    return "--spec-type" in cmd or "--spec-draft-model" in cmd or any(env.get(k) for k in SPEC_ENV_VARS)


def _child_env(plan: LaunchPlan) -> dict[str, str]:
    env = os.environ.copy()
    blocked = set(REJECTED_ENV_VARS + SPEC_ENV_VARS + PERF_ENV_VARS)
    if _has_speculation(plan.cmd, env):
        blocked.add("LLAMA_ARG_MOE_CACHE_CPU_SHARE")
    if "--ludicrous" not in plan.cmd:
        blocked.add("CHONK_COLD_TAIL_THRESH")
    if "--moe-cache-bias" not in plan.cmd:
        # The engine falls back to this variable, which would make an exact launch non-exact.
        blocked.add("LLAMA_CHONK_ROUTE_BIAS")
    stripped = sorted(blocked.intersection(env))
    for key in stripped:
        del env[key]
    if stripped:
        print(f"warning: stripped inherited settings: {', '.join(stripped)}", file=sys.stderr)
    env.update(plan.env)
    return env


def validate_launch_plan(plan: LaunchPlan) -> None:
    """Fail closed if any rejected/drifting knob or unsafe combination appears."""
    for key in REJECTED_ENV_VARS:
        val = plan.env.get(key)
        if val not in (None, "", "0", "false", "False"):
            raise LaunchConfigError(f"rejected/drifting env var {key}={val!r} must stay OFF")

    if plan.env.get("LLAMA_MMVQ_MXFP4_REUSE", "0") != "0":
        raise LaunchConfigError("LLAMA_MMVQ_MXFP4_REUSE must stay '0'")

    for flag in REJECTED_CLI_FLAGS:
        if flag in plan.cmd:
            raise LaunchConfigError(f"rejected CLI flag {flag!r} must stay OFF")

    if plan.env.get("CHONK_GPU_SPARSE_DOWN") == "1":
        prefetch = [k for k in PREFETCH_ENV_VARS if plan.env.get(k) == "1"]
        if prefetch:
            raise LaunchConfigError(
                "--sparse-down gpu and both require MoE prefetch off, but this plan sets "
                f"{' and '.join(f'{k}=1' for k in prefetch)}, so the engine would silently stay dense. "
                "Use --sparse-down cpu, add --ludicrous (NON-EXACT, turns prefetch off), or start llama-server "
                f"directly with {' and '.join(f'{k}=0' for k in PREFETCH_ENV_VARS)}."
            )

    has_draft = _has_speculation(plan.cmd, plan.env)
    if "--spec-type" in plan.cmd:
        idx = plan.cmd.index("--spec-type")
        if idx + 1 < len(plan.cmd) and "suffix" in plan.cmd[idx + 1].lower():
            raise LaunchConfigError("suffix speculative cache must stay OFF by default")
    if has_draft:
        if "--moe-cache-cpu-share" in plan.cmd:
            cidx = plan.cmd.index("--moe-cache-cpu-share")
            if cidx + 1 < len(plan.cmd) and float(plan.cmd[cidx + 1]) != 0.0:
                raise LaunchConfigError("--moe-cache-cpu-share must be 0.00 during speculative drafting")
        env_cpu_share = plan.env.get("LLAMA_ARG_MOE_CACHE_CPU_SHARE")
        if env_cpu_share not in (None, "", "0", "0.0", "0.00"):
            try:
                parsed_cpu_share = float(env_cpu_share)
            except ValueError as exc:
                raise LaunchConfigError(f"invalid LLAMA_ARG_MOE_CACHE_CPU_SHARE={env_cpu_share!r}") from exc
            if parsed_cpu_share != 0.0:
                raise LaunchConfigError("LLAMA_ARG_MOE_CACHE_CPU_SHARE must be 0 during speculative drafting")

    if "--spec-type" not in plan.cmd:
        for key in SPEC_ENV_VARS:
            if plan.env.get(key):
                raise LaunchConfigError(f"{key} requires --draft")

    if plan.backend == "vulkan":
        if plan.env.get("LLAMA_NEMOCHONK_GDP3") != "0":
            raise LaunchConfigError("Vulkan backend requires LLAMA_NEMOCHONK_GDP3=0")
        if "-cmoe" in plan.cmd or "--moe-cache-fit" in plan.cmd:
            raise LaunchConfigError("Vulkan backend must use static -ot, not CUDA -cmoe/--moe-cache-fit")
        if "--ludicrous" in plan.cmd:
            raise LaunchConfigError("Vulkan backend does not support --ludicrous CUDA cold-tail pruning")

    if plan.profile.default_n_parallel > 1 and "--spec-rs-seq-max" in plan.cmd:
        raise LaunchConfigError("multi-user (-np > 1) must not emit --spec-rs-seq-max wide RS snapshot bloat")

    if plan.profile.resident_vram:
        if "-cmoe" in plan.cmd:
            raise LaunchConfigError("96GB resident-VRAM mode must omit -cmoe")
        if "--moe-cache-fit" in plan.cmd:
            raise LaunchConfigError("96GB resident-VRAM mode must omit --moe-cache-fit")
        if "--ludicrous" in plan.cmd:
            raise LaunchConfigError("96GB resident-VRAM mode has no cold MoE misses for --ludicrous")


# Total context per tier under --preset: (large models, models around 30B).
_PRESET_CTX: dict[str, tuple[int, int]] = {
    "8GB": (4096, 8192),
    "10GB": (8192, 8192),
    "12GB": (8192, 16384),
    "16GB": (8192, 16384),
    "24GB": (16384, 32768),
    "32GB": (32768, 65536),
    "48GB": (32768, 65536),
    "96GB": (65536, 131072),
}
_LONG_CTX: dict[str, int] = {
    "8GB": 16384,
    "10GB": 16384,
    "12GB": 32768,
    "16GB": 65536,
    "24GB": 131072,
    "32GB": 131072,
    "48GB": 262144,
    "96GB": 262144,
}
_SPEED_CTX_MAX = 8192


def preset_ctx(
    preset: str, profile: TierProfile, variant: ModelVariant | None, trained_ctx: int | None,
) -> int:
    """Default -c for a preset, never above what the model was trained for in each slot."""
    if profile.backend == "vulkan":
        # Static -ot placement does not shrink to fit, so keep the one size that was tested.
        ctx = profile.default_ctx
    elif preset == "long-ctx":
        ctx = _LONG_CTX[profile.tier]
    else:
        ctx = _PRESET_CTX[profile.tier][1 if variant is not None and variant.compact else 0]
        if preset == "speed" and not profile.resident_vram:
            ctx = min(ctx, _SPEED_CTX_MAX)
    slots = profile.default_n_parallel
    ctx = max(ctx, slots * 512)
    if trained_ctx:
        ctx = min(ctx, trained_ctx * slots)
    return ctx


def pick_low_ram_mode(
    profile: TierProfile, *, model: Path, draft: Path | None, available_bytes: int | None,
) -> str | None:
    """Choose "pin-experts" or "disk-stream" when the host cannot hold the whole model, else None."""
    full = estimate_host_ram_bytes(profile, model=model, draft=draft)
    if full is None or available_bytes is None or available_bytes >= full:
        return None
    if read_gguf_expert_bytes(model):
        pinned = estimate_host_ram_bytes(profile, model=model, draft=draft, pin_experts=True)
        if pinned is not None and available_bytes >= pinned:
            return "pin-experts"
    return "disk-stream"


def plan_sparse_down(mode: str, *, backend: str, activation: str) -> tuple[dict[str, str], list[str]]:
    """Env and notes for --sparse-down. The kernels skip exact zeros, which only ReLU^2 experts produce."""
    if mode not in SPARSE_DOWN_MODES:
        raise LaunchConfigError(f"unsupported --sparse-down '{mode}'; expected {'|'.join(SPARSE_DOWN_MODES)}")
    if mode == "off":
        return {}, []
    if backend != "cuda":
        raise LaunchConfigError("--sparse-down requires --backend cuda")
    if activation in ("silu", "gelu"):
        return {}, [
            f"warning: --sparse-down {mode} ignored: this model uses gated {activation.upper()} experts (SwiGLU/GeGLU), "
            "which have no exact zeros to skip. It only helps ReLU^2 models such as NemoChonk."
        ]
    env: dict[str, str] = {}
    notes: list[str] = []
    if activation == "unknown":
        notes.append(
            f"warning: --sparse-down {mode}: could not tell whether this model uses ReLU^2 experts. "
            "Other activations gain nothing from it."
        )
    if mode in ("cpu", "both"):
        env["CHONK_CPU_SPARSE_DOWN"] = "1"
        missing = [k for k in ("LLAMA_CHONK_CPU_COLD_MISS", "CHONK_A03_AVX512_COLD") if os.environ.get(k) != "1"]
        if missing:
            notes.append(
                f"warning: --sparse-down {mode}: the CPU kernel runs in the AVX-512 cold-miss path, which is off. "
                f"Set {' and '.join(f'{k}=1' for k in missing)}, or the engine stays on the dense path."
            )
        if os.environ.get("LLAMA_CHONK_CPU_COLD_Q8_1") == "1":
            notes.append(
                f"warning: --sparse-down {mode}: LLAMA_CHONK_CPU_COLD_Q8_1=1 turns off the FP32 cold path that the CPU "
                "kernel needs, so the engine stays dense. Unset it."
            )
        notes.append("[chonk] --sparse-down cpu needs MXFP4 experts; with other quants the engine stays dense.")
    if mode in ("gpu", "both"):
        env["CHONK_GPU_SPARSE_DOWN"] = "1"
        notes.append("[chonk] --sparse-down gpu needs an engine build that reads CHONK_GPU_SPARSE_DOWN; others ignore it.")
    return env, notes


def balanced_bias_note(profile: TierProfile, cache_mib: int) -> str | None:
    """Explain when CHONK_COLD_POLICY=balanced turns --moe-cache-bias off, or None if that cannot matter."""
    if cache_mib > 0:
        small = cache_mib < BALANCED_BIAS_MIN_CACHE_MIB
    else:
        # The engine sizes the cache at load. A 16 GB card has no room for 12 GiB next to the dense weights and KV.
        small = profile.vram_gib <= 16.5
    balanced = os.environ.get("CHONK_COLD_POLICY") == "balanced"
    if small and balanced:
        return (
            "warning: --moe-cache-bias will have no effect: CHONK_COLD_POLICY=balanced disables it below 12 GiB "
            "of MoE cache, and this plan is under 12 GiB. Unset CHONK_COLD_POLICY to use the bias."
        )
    if small:
        return (
            "[chonk] the planned MoE cache is under 12 GiB. CHONK_COLD_POLICY=balanced disables --moe-cache-bias "
            "at that size, so leave it unset."
        )
    if balanced:
        return (
            "[chonk] CHONK_COLD_POLICY=balanced is set. It disables --moe-cache-bias if the MoE cache "
            "ends up under 12 GiB."
        )
    return None


def create_launch_plan(
    *,
    bin_dir: Path,
    model: Path,
    draft: Path | None = None,
    mmproj: Path | None = None,
    no_mmproj_offload: bool = False,
    mmproj_on_demand: bool = False,
    backend: str = "cuda",
    os_override: str = "auto",
    model_family: str = "auto",
    vram_gib: float | None = None,
    vram_tier: str = "auto",
    gpu_index: int | None = None,
    n_parallel: int | None = None,
    ctx: int | None = None,
    ubatch: int | None = None,
    threads: int | None = None,
    spec_depth: int | None = None,
    cache_mib: int = 0,
    cache_ram_mib: int | None = None,
    vulkan_gpu_moe_layers: int | None = None,
    force_cmoe: bool = False,
    experimental_prefetch: bool = False,
    experimental_sniper: bool = False,
    disk_stream: bool = False,
    pin_experts: bool = False,
    ludicrous: bool = False,
    no_warmup: bool = False,
    jinja: bool = False,
    temp: float = 0.0,
    host: str = "127.0.0.1",
    port: int = 8080,
    dry_run: bool = False,
    smi_runner: Callable[[list[str]], str] | None = None,
    preset: str | None = None,
    moe_cache_bias: float = 0.0,
    sparse_down: str = "off",
    available_ram_bytes: int | None = None,
) -> LaunchPlan:
    os_name = detect_os(os_override)
    eff_backend = backend.strip().lower()
    if preset is not None and preset not in PRESETS:
        raise LaunchConfigError(f"unsupported --preset '{preset}'; expected {'|'.join(PRESETS)}")
    if preset == "quality" and (ludicrous or moe_cache_bias > 0):
        raise LaunchConfigError("--preset quality is exact; drop --ludicrous and --moe-cache-bias")
    if preset == "low-ram" and eff_backend != "cuda":
        raise LaunchConfigError("--preset low-ram streams experts through the CUDA MoE cache; use --backend cuda")
    if disk_stream and pin_experts:
        raise LaunchConfigError("--disk-stream and --pin-experts are two modes; pass one of them")
    if (disk_stream or pin_experts) and eff_backend != "cuda":
        raise LaunchConfigError("--disk-stream and --pin-experts need the CUDA MoE cache; use --backend cuda")
    # nvidia-smi ignores CUDA_VISIBLE_DEVICES. Size for logical device 0
    # while preserving the complete mask and its order for the server.
    mask = os.environ.get("CUDA_VISIBLE_DEVICES", "0") if gpu_index is None else str(gpu_index)
    gpu = detect_gpu(
        backend=eff_backend,
        vram_gib=vram_gib,
        vram_tier=vram_tier,
        gpu_index=mask.split(",", 1)[0].strip(),
        dry_run=dry_run,
        smi_runner=smi_runner,
    )
    eff_family = detect_model_family(model, model_family)
    identity = GgufIdentity()
    variant: ModelVariant | None = None
    if preset is not None or sparse_down != "off" or model_family.strip().lower() in _VARIANTS_BY_NAME:
        identity = read_gguf_identity(model)
        variant = detect_model_variant(model, model_family, identity)
    if preset is not None and model_family.strip().lower() == "auto":
        if variant is not None:
            eff_family = variant.family
        elif eff_family == "nemochonk":
            # Only the filename says NemoChonk, and the header names another architecture.
            eff_family = "generic"
    if vulkan_gpu_moe_layers is None:
        small_card = preset is not None and classify_vram_tier(
            gpu.vram_mib / 1024.0, vram_tier, small_tiers=True) in ("8GB", "10GB")
        vulkan_gpu_moe_layers = 0 if small_card else 3
    if threads is None:
        threads = detect_physical_cores()
    profile = select_tier_profile(
        gpu,
        backend=eff_backend,
        os_name=os_name,
        vram_tier_override=vram_tier,
        force_cmoe=force_cmoe,
        n_parallel=n_parallel,
        cache_ram_mib=cache_ram_mib,
        vulkan_gpu_moe_layers=vulkan_gpu_moe_layers,
        small_tiers=preset is not None,
    )
    notes: list[str] = []
    spec_type: str | None = None
    if preset is not None:
        if ctx is None:
            ctx = preset_ctx(preset, profile, variant, identity.context_length)
        notes.append(f"[chonk] preset {preset}: {variant.name if variant else eff_family} on {profile.tier}, -c {ctx}")
        if variant is None:
            notes.append(
                "[chonk] preset: model not recognized, using safe defaults for its family. "
                "Pass --model-family to pick a tuned model."
            )
        if profile.tier in ("8GB", "10GB"):
            notes.append(f"[chonk] preset: {profile.tier} settings are estimates, not measured. Lower -c or -ub if VRAM runs out.")
        if not (disk_stream or pin_experts) and profile.use_cmoe:
            if preset == "low-ram":
                disk_stream = True
            else:
                mode = pick_low_ram_mode(profile, model=model, draft=draft, available_bytes=available_ram_bytes)
                disk_stream = mode == "disk-stream"
                pin_experts = mode == "pin-experts"
                if mode:
                    notes.append(f"[chonk] preset {preset}: not enough free RAM for the whole model, using --{mode}")
        elif preset == "low-ram" and not profile.use_cmoe:
            notes.append("[chonk] preset low-ram: all weights are in VRAM on this tier, so nothing is streamed from disk")
        if (
            mmproj is not None and not mmproj_on_demand and not no_mmproj_offload
            and profile.tier in ("8GB", "10GB", "12GB")
        ):
            notes.append(
                f"[chonk] hint: add --mmproj-on-demand on a {profile.tier} GPU to free the vision projector's VRAM between images"
            )
        if draft is not None:
            spec_type = detect_draft_type(draft)
            if spec_type is None and variant is not None and not variant.has_mtp:
                spec_type = "draft-simple"
            if spec_type == "draft-dflash2" and spec_depth is None:
                spec_depth = 4
    if (disk_stream or pin_experts) and not profile.use_cmoe:
        raise LaunchConfigError(
            "--disk-stream and --pin-experts need experts in host RAM; add --force-cmoe on the 96GB resident tier"
        )
    env = build_launch_env(
        profile,
        model_family=eff_family,
        gpu_index=mask,
        has_draft=draft is not None,
        spec_depth=spec_depth,
        ludicrous=ludicrous,
        experimental_prefetch=experimental_prefetch,
        experimental_sniper=experimental_sniper,
        disk_stream=disk_stream,
        pin_experts=pin_experts,
        compute_cap=gpu.compute_cap,
        temp=temp,
        exact_prefill=preset == "quality",
        spec_type=spec_type,
    )
    sparse_env, sparse_notes = plan_sparse_down(
        sparse_down, backend=eff_backend, activation=detect_ffn_activation(eff_family, variant, identity))
    env.update(sparse_env)
    notes.extend(sparse_notes)
    cmd = build_server_cmd(
        bin_dir=bin_dir,
        model=model,
        profile=profile,
        model_family=eff_family,
        host=host,
        port=port,
        draft=draft,
        mmproj=mmproj,
        no_mmproj_offload=no_mmproj_offload,
        mmproj_on_demand=mmproj_on_demand,
        ctx=ctx,
        ubatch=ubatch,
        threads=threads,
        spec_depth=spec_depth,
        cache_mib=cache_mib,
        jinja=jinja,
        map_model=disk_stream or pin_experts,
        ludicrous=ludicrous,
        no_warmup=no_warmup,
        temp=temp,
        moe_cache_bias=moe_cache_bias,
        spec_type=spec_type,
    )
    if moe_cache_bias > 0:
        notes.append(
            f"[chonk] NON-EXACT opt-in: --moe-cache-bias={moe_cache_bias:g} may route to cached experts "
            "instead of the exact top choice, so output can differ. Needs a v2.2 engine."
        )
        balanced_note = balanced_bias_note(profile, cache_mib)
        if balanced_note:
            notes.append(balanced_note)
        if disk_stream:
            notes.append("warning: --moe-cache-bias has no effect with disk streaming, routing stays exact")
    rejected_off = {k: "OFF" for k in (*REJECTED_ENV_VARS, *REJECTED_CLI_FLAGS)}
    rejected_off["LLAMA_MMVQ_MXFP4_REUSE"] = "0"
    plan = LaunchPlan(
        os_name=os_name,
        backend=eff_backend,
        model_family=eff_family,
        gpu=gpu,
        profile=profile,
        env=env,
        cmd=cmd,
        rejected_knobs_off=rejected_off,
        preset=preset,
        model_variant=variant.name if variant else None,
        notes=tuple(notes),
    )
    validate_launch_plan(plan)
    return plan


def plan_to_dict(plan: LaunchPlan) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "os": plan.os_name,
        "backend": plan.backend,
        "model_family": plan.model_family,
        "gpu": asdict(plan.gpu),
        "profile": asdict(plan.profile),
        "env": dict(plan.env),
        "cmd": list(plan.cmd),
        "rejected_knobs_off": dict(plan.rejected_knobs_off),
    }
    # v2.2 keys appear only when a v2.2 option set them, so v2.1 consumers see the same JSON.
    if plan.preset is not None:
        payload["preset"] = plan.preset
    if plan.model_variant is not None:
        payload["model_variant"] = plan.model_variant
    if plan.notes:
        payload["notes"] = list(plan.notes)
    return payload


_NUMBER_RE = re.compile(r"-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _is_flag(token: str) -> bool:
    """A token is a flag if it starts with '-' and is not a (negative) number."""
    return token.startswith("-") and len(token) > 1 and not _NUMBER_RE.fullmatch(token)


def group_cmd_args(args: list[str]) -> list[list[str]]:
    """Group argv (without argv[0]) so each flag sits with the values that follow it."""
    groups: list[list[str]] = []
    for tok in args:
        if _is_flag(tok) or not groups:
            groups.append([tok])
        else:
            groups[-1].append(tok)
    return groups


_PS_SAFE_RE = re.compile(r"[A-Za-z0-9_\-.:\\/=,+]+")


def powershell_quote(token: str) -> str:
    """Quote a token for PowerShell argument mode; single quotes stop $ and ` expansion."""
    if token and _PS_SAFE_RE.fullmatch(token) and not token.startswith("@"):
        return token
    return "'" + token.replace("'", "''") + "'"


def format_shell_command(plan: LaunchPlan) -> str:
    groups = group_cmd_args(plan.cmd[1:])
    if plan.os_name == "windows":
        env_lines = ["$env:" + k + " = '" + v.replace("'", "''") + "'" for k, v in plan.env.items()]
        lines = [f"& {powershell_quote(plan.cmd[0])}"]
        lines += ["  " + " ".join(powershell_quote(t) for t in g) for g in groups]
        return "\n".join(env_lines + [" `\n".join(lines)])
    env_parts = [f"{k}={shlex.quote(v)}" for k, v in plan.env.items()]
    cmd_parts = [shlex.quote(plan.cmd[0])] + [" ".join(shlex.quote(t) for t in g) for g in groups]
    return " \\\n  ".join(env_parts + cmd_parts)


def client_base_url(host: str, port: int) -> str:
    """URL a client on this machine uses. A wildcard bind address is not a valid destination."""
    dest = {"": "127.0.0.1", "0.0.0.0": "127.0.0.1", "::": "[::1]"}.get(host.strip("[]"), host.strip("[]"))
    if ":" in dest and not dest.startswith("["):
        dest = f"[{dest}]"
    return f"http://{dest}:{port}"


def build_client_config(
    client: str, *, host: str, port: int, model: Path | None, os_name: str,
) -> dict[str, str]:
    """Connection settings for one client, plus the same settings as pasteable text."""
    if client not in CLIENTS:
        raise LaunchConfigError(f"unsupported --print-client-config '{client}'; expected {'|'.join(CLIENTS)}")
    root = client_base_url(host, port)
    api_url = f"{root}/v1"
    # llama-server accepts any model name, so a short id is enough.
    stem = re.sub(r"\.gguf$", "", _basename(model), flags=re.IGNORECASE) if model is not None else ""
    model_id = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-") or "chonk"
    key = "chonk-local"

    def env_lines(env: dict[str, str]) -> str:
        if os_name == "windows":
            return "\n".join(f"$env:{k} = '{v}'" for k, v in env.items())
        return "\n".join(f"export {k}={shlex.quote(v)}" for k, v in env.items())

    base_url = api_url
    if client == "claude-code":
        # Claude Code adds /v1/messages itself.
        base_url = root
        text = env_lines({
            "ANTHROPIC_BASE_URL": root,
            "ANTHROPIC_AUTH_TOKEN": key,
            "ANTHROPIC_MODEL": model_id,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": model_id,
        }) + "\nclaude"
    elif client == "cline":
        text = json.dumps({
            "API Provider": "OpenAI Compatible",
            "Base URL": api_url,
            "API Key": key,
            "Model ID": model_id,
        }, indent=2)
    elif client == "openwebui":
        text = env_lines({"OPENAI_API_BASE_URL": api_url, "OPENAI_API_KEY": key}) + "\nopen-webui serve"
    else:
        text = env_lines({"OPENAI_BASE_URL": api_url, "OPENAI_API_KEY": key, "OPENAI_MODEL": model_id})
    return {"client": client, "base_url": base_url, "model": model_id, "text": text}


GIB = 1024 ** 3

# Fixed allowance on top of the weights: CUDA/Vulkan runtime host buffers, compute
# graph scratch, tokenizer/vocab, HTTP server, Python parent process.
HOST_RAM_OVERHEAD_GIB = 1.0

# Warn (but still launch) when less than this is left after the estimated load.
HOST_RAM_HEADROOM_WARN_GIB = 4.0


def read_mem_available_bytes(meminfo_path: str | Path = "/proc/meminfo") -> int | None:
    """Return MemAvailable of the host in bytes, or None if it can't be determined.

    Linux reads /proc/meminfo. Windows uses GlobalMemoryStatusEx (ullAvailPhys).
    Anything else, or any read/parse failure, returns None and the check is skipped.
    """
    path = Path(meminfo_path)
    try:
        text = path.read_text(encoding="ascii", errors="replace")
    except OSError:
        text = None
    if text is not None:
        m = re.search(r"^MemAvailable:\s+(\d+)\s*kB", text, re.MULTILINE)
        return int(m.group(1)) * 1024 if m else None

    if sys.platform == "win32":
        try:
            import ctypes

            class _MemStatusEx(ctypes.Structure):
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

            stat = _MemStatusEx()
            stat.dwLength = ctypes.sizeof(_MemStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                return int(stat.ullAvailPhys)
        except Exception:  # noqa: BLE001 - best effort, never block a launch on this
            return None
    return None


def estimate_host_ram_bytes(
    profile: TierProfile,
    *,
    model: Path,
    draft: Path | None = None,
    mmproj: Path | None = None,
    no_mmproj_offload: bool = False,
    pin_experts: bool = False,
) -> int | None:
    """Conservative estimate of host RAM llama-server will pin for this plan.

    CUDA with -cmoe (every tier except 96GB resident) keeps the MoE expert tensors
    in pinned host memory (cudaMallocHost), and --moe-cache-fit only copies a hot
    subset into VRAM. Vulkan does the same through the static -ot ...=CPU override.
    Pinned memory can't be swapped or reclaimed, and the experts are nearly the
    whole file: with the 49.72 GiB Q8_0-MXFP4 GGUF llama-server reports 46512 MiB
    of weights on the CPU (~91%). We count the full target file size to stay on
    the safe side, plus the full draft (it's small and gets staged through host
    memory), the prompt cache (--cache-ram) and a fixed runtime overhead.

    --pin-experts maps the file and copies only the experts into pinned RAM. The
    mapped weights stay reclaimable, so only the experts count. When the GGUF
    header gives no expert size we fall back to the full file size.

    96GB resident mode puts all weights in VRAM, so only draft + overhead count.
    Returns None when the target file can't be stat'ed (llama-server will report
    the missing file itself).
    """
    try:
        target_bytes = Path(model).stat().st_size
    except OSError:
        return None
    draft_bytes = 0
    if draft is not None:
        try:
            draft_bytes = Path(draft).stat().st_size
        except OSError:
            draft_bytes = 0
    mmproj_bytes = 0
    if mmproj is not None and no_mmproj_offload:
        try:
            mmproj_bytes = Path(mmproj).stat().st_size
        except OSError:
            mmproj_bytes = 0

    experts_on_host = profile.backend == "vulkan" or profile.use_cmoe
    weights = target_bytes if experts_on_host else 0
    if pin_experts and experts_on_host:
        weights = read_gguf_expert_bytes(model) or target_bytes
    cache_ram = max(0, int(profile.cache_ram_mib)) * 1024 * 1024
    return weights + draft_bytes + mmproj_bytes + cache_ram + int(HOST_RAM_OVERHEAD_GIB * GIB)


def collect_launch_warnings(
    plan: LaunchPlan,
    *,
    model: Path,
    cache_mib: int = 0,
    mmproj: Path | None = None,
    no_mmproj_offload: bool = False,
    allocated_cache_ratio: float | None = None,
) -> list[str]:
    """Return actionable throughput and VRAM warnings for this launch plan."""
    warnings: list[str] = []

    eff_ubatch = plan.profile.default_ubatch
    if "-ub" in plan.cmd:
        uidx = plan.cmd.index("-ub")
        if uidx + 1 < len(plan.cmd):
            try:
                eff_ubatch = int(plan.cmd[uidx + 1])
            except ValueError:
                pass

    if plan.backend == "cuda" and plan.profile.use_cmoe:
        ratio = allocated_cache_ratio
        if ratio is None and cache_mib > 0:
            try:
                target_bytes = Path(model).stat().st_size
            except OSError:
                target_bytes = 0
            if target_bytes > 0:
                moe_est_mib = max(1.0, (target_bytes * 0.90) / (1024 * 1024))
                ratio = cache_mib / moe_est_mib
        if ratio is not None and ratio < 0.25:
            warnings.append(
                f"warning: allocated MoE cache covers only ~{ratio * 100:.1f}% of MoE weights (< 25%), "
                "which raises PCIe misses and lowers decode speed. Use Q8_0-MXFP4 "
                "(V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF) instead of heavier dense quants "
                "(UD-Q8_K_XL uses ~9.5 GiB dense), or lower -ub and -c to free VRAM for the expert cache."
            )

    if plan.backend == "cuda" and plan.profile.tier == "24GB" and eff_ubatch > 512:
        warnings.append(
            f"warning: -ub {eff_ubatch} on a 24 GB GPU can reserve up to ~3.8 GiB of compute buffer "
            "(and heavy dense quants like UD-Q8_K_XL take ~9.5 GiB), reducing MoE expert cache headroom. "
            "If decode speed is lower than expected, pass --ubatch 512 and use Q8_0-MXFP4 "
            "(V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF)."
        )

    if plan.env.get("LLAMA_MOE_CACHE_WILLNEED") == "1":
        if "--spec-type" in plan.cmd:
            warnings.append(
                "warning: --disk-stream with a draft model uploads the experts of draft tokens that are then rejected. "
                "Without --draft the freed VRAM can go to --cache-mib, which was faster on a 12 GB card."
            )
        if plan.os_name == "windows":
            warnings.append(
                "warning: --disk-stream was only measured on Linux. On Windows the read hints use "
                "PrefetchVirtualMemory and bulk reads use unbuffered I/O, so speed can differ. "
                "Use --pin-experts when the experts fit in RAM."
            )

    if plan.backend == "cuda" and plan.model_family == "nemochonk" and plan.gpu.compute_cap == "override":
        warnings.append(
            "warning: GPU compute-capability detection failed under --vram-tier/--vram-gib, so Blackwell "
            "MXFP8/BF16 prefill defaults stay off (exact Q8_0 path used instead). Check that nvidia-smi works "
            "on RTX 50-series GPUs to auto-enable Blackwell prefill acceleration."
        )
    elif (
        plan.backend == "cuda" and plan.model_family == "nemochonk"
        and plan.gpu.compute_cap == COMPUTE_CAP_NOT_PROBED
    ):
        warnings.append(
            f"[chonk] GPU compute capability {COMPUTE_CAP_NOT_PROBED}. On an RTX 50-series GPU, a real launch "
            "also turns on MXFP8/BF16 prefill."
        )

    hinted = any("--mmproj-on-demand" in note for note in plan.notes)
    if mmproj is not None and not no_mmproj_offload and not hinted and plan.profile.tier in ("8GB", "10GB", "12GB", "16GB", "24GB", "32GB", "48GB"):
        warnings.append(
            f"warning: --mmproj on a {plan.profile.tier} GPU uses ~1.83 GiB (Q8_0) or ~3.38 GiB (BF16) of VRAM, "
            "reducing MoE expert cache capacity. --mmproj-on-demand frees projector VRAM between images. "
            "Pass --no-mmproj-offload to keep the full MoE cache on GPU."
        )

    return warnings


def check_host_ram(
    plan: LaunchPlan,
    *,
    model: Path,
    draft: Path | None = None,
    mmproj: Path | None = None,
    no_mmproj_offload: bool = False,
    available_bytes: int | None,
) -> str | None:
    """Raise LaunchConfigError if the host clearly can't hold the model.

    Returns a warning string when it fits but leaves little headroom, else None.
    Skips silently (returns None) when either number is unknown, and with
    --disk-stream, which reads the experts from disk instead of holding them in RAM.
    """
    if plan.env.get("LLAMA_MOE_CACHE_WILLNEED") == "1":
        return None
    pin_experts = plan.env.get("LLAMA_MOE_PIN_EXPERTS") == "1"
    required = estimate_host_ram_bytes(
        plan.profile,
        model=model,
        draft=draft,
        mmproj=mmproj,
        no_mmproj_offload=no_mmproj_offload,
        pin_experts=pin_experts,
    )
    if required is None or available_bytes is None:
        return None
    req_gib = required / GIB
    avail_gib = available_bytes / GIB
    if available_bytes < required:
        low_ram_hint = ""
        if plan.backend == "cuda" and plan.profile.use_cmoe:
            if not pin_experts:
                low_ram_hint = "pass --pin-experts when the experts alone fit in RAM, "
            low_ram_hint += "pass --disk-stream to read the experts from disk, "
        raise LaunchConfigError(
            f"not enough free RAM: this launch needs about {req_gib:.1f} GiB of host memory "
            f"(MoE experts are kept in pinned RAM) but only {avail_gib:.1f} GiB is available. "
            f"Close other applications, use a smaller quant, {low_ram_hint}or pass --skip-ram-check to try anyway."
        )
    headroom_gib = avail_gib - req_gib
    if headroom_gib < HOST_RAM_HEADROOM_WARN_GIB:
        return (
            f"warning: only ~{headroom_gib:.1f} GiB of RAM will be left after loading "
            f"(needs ~{req_gib:.1f} GiB, {avail_gib:.1f} GiB available); the system may start swapping"
        )
    return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Cross-platform chonk.cpp v2 launcher (Linux + Windows, 8GB-96GB CUDA & 12GB Vulkan)."
    )
    p.add_argument("--bin-dir", type=Path, default=Path("./build/bin"), help="Directory containing llama-server binary")
    p.add_argument("-m", "--model", type=Path, default=None,
                   help="Path to target GGUF model (required, except with --print-client-config alone)")
    p.add_argument(
        "--preset", choices=PRESETS, default=None,
        help=(
            "Tune context, draft type and RAM mode for the detected model and GPU. auto: balanced; speed: context up to 8192; "
            "quality: exact prefill only; low-ram: read experts from disk; long-ctx: largest context for the tier. "
            "Explicit flags win. Default: off (v2.1 settings)"
        ),
    )
    p.add_argument("-md", "--draft", type=Path, default=None, help="Optional draft/MTP GGUF model")
    p.add_argument("--mmproj", type=Path, default=None, help="Optional multimodal vision projector GGUF (e.g. mmproj-Q8_0.gguf, 1.83 GiB)")
    p.add_argument("--mmproj-on-demand", action="store_true", help="Free projector VRAM between images (requires --mmproj)")
    p.add_argument("--no-mmproj-offload", action="store_true", help="Keep the vision projector on CPU so the full MoE expert cache stays on GPU")
    p.add_argument("--backend", choices=BACKENDS, default="cuda", help="Execution backend (cuda|vulkan)")
    p.add_argument("--os", dest="os_override", choices=("auto", *OS_CHOICES), default="auto", help="Target OS profile")
    p.add_argument("--model-family", choices=("auto", *MODEL_FAMILIES, *_VARIANTS_BY_NAME), default="auto",
                   help="MoE model family, or one model that --preset tunes for")
    p.add_argument("--vram-gib", type=float, default=None, help="Override detected GPU VRAM in GiB")
    p.add_argument("--vram-tier", default="auto", help="Override VRAM tier (auto|8GB|10GB|12GB|16GB|24GB|32GB|48GB|96GB)")
    p.add_argument("--gpu-index", type=int, default=None, help="GPU device index for nvidia-smi / CUDA_VISIBLE_DEVICES (preserves ambient CUDA_VISIBLE_DEVICES when omitted)")
    p.add_argument(
        "-np", "--n-parallel", type=int, default=None,
        help=(
            "Concurrent slots (1..32; defaults to 8 on 96GB). At -np 8, 16, or 32, "
            "chonk.cpp v2.0 auto-clamps RS snapshots (W=2 at -np 8, W=1 at -np 16/32) "
            "and coalesces MoE decode waves into one in-graph H2D union"
        ),
    )
    p.add_argument("-c", "--ctx", type=int, default=None, help="Context size override")
    p.add_argument("-ub", "--ubatch", type=int, default=None, help="Physical micro-batch size override (-ub). "
                   "Default: tier value, capped at 1024 from 128K context and 512 from 512K")
    p.add_argument(
        "-t", "--threads", type=int, default=None,
        help="CPU threads for -t/-tb (default: physical cores available to this process)",
    )
    p.add_argument("--spec-depth", type=int, default=None,
                   help="Draft depth (capped at 2 for 2-15 slots and 1 for 16 slots. Omit --draft above 16 slots.)")
    p.add_argument("--cache-mib", type=int, default=0,
                   help="Fixed CUDA MoE cache in MiB (0 = automatic, requires --force-cmoe on 96GB for a fixed size)")
    p.add_argument("--cache-ram", dest="cache_ram_mib", type=int, default=None, help="Prompt cache RAM in MiB")
    p.add_argument("--vulkan-gpu-moe-layers", type=int, default=None,
                   help="MoE layers kept on GPU under --backend vulkan (default: 3, or 0 with --preset on 8GB and 10GB)")
    p.add_argument("--force-cmoe", action="store_true", help="Force -cmoe/--moe-cache-fit even on 96GB tier")
    p.add_argument(
        "--experimental-prefetch",
        action="store_true",
        help=(
            "Opt in to generalized MoE prefetch on non-NemoChonk families "
            "(Qwen4 6/6 bit-exact parity verified on v2 broadening; kept opt-in pending multi-family receipts)"
        ),
    )
    p.add_argument(
        "--experimental-sniper",
        action="store_true",
        help=(
            "Opt in to Sniper split-join and prefill stream lookahead kernels "
            "(4/4 bit-exact on RTX 3090 ABBA; kept opt-in)"
        ),
    )
    p.add_argument(
        "--disk-stream",
        action="store_true",
        help=(
            "For hosts with less RAM than the model: mmap the experts and read them from disk. Decode reads "
            "through the page cache with read hints, bulk prompt batches use direct I/O. Skips the RAM check. "
            "Pass --cache-mib when the MoE cache fit finds no room"
        ),
    )
    p.add_argument(
        "--pin-experts",
        action="store_true",
        help=(
            "For hosts where the experts fit in RAM but the whole model file does not: copy the experts "
            "into pinned RAM and mmap the other weights. Keeps the in-graph MoE cache path"
        ),
    )
    p.add_argument(
        "--ludicrous",
        action="store_true",
        help=(
            "Opt in to experimental cache-aware cold-tail expert pruning "
            "(drops cold PCIe misses below 8%% of selected router weight; default off, KLD-gated <= 0.010)"
        ),
    )
    p.add_argument(
        "--moe-cache-bias", type=float, default=0.0, metavar="F",
        help=(
            f"NON-EXACT opt-in: prefer cached experts when router scores are within F (0.0..{MOE_CACHE_BIAS_MAX:.2f}). "
            "Needs a v2.2 engine. Default: 0 (off, exact)"
        ),
    )
    p.add_argument(
        "--sparse-down", choices=SPARSE_DOWN_MODES, default="off",
        help=(
            "Opt in to skipping exact zeros in ffn_down of ReLU^2 experts (NemoChonk). Same output. "
            "gpu and both need MoE prefetch off, which NemoChonk turns on by default. Default: off"
        ),
    )
    p.add_argument("--jinja", action="store_true", help="Pass --jinja chat template flag")
    p.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip llama-server startup warmup (default: warmup enabled for faster first-pass decode)",
    )
    p.add_argument("--host", default="127.0.0.1", help="Server bind host")
    p.add_argument("--port", type=int, default=8080, help="Server listen port")
    p.add_argument("--temp", "--temperature", type=float, default=0.0,
                   help="Target temperature (default: 0, greedy). MTP drafts stay greedy.")
    p.add_argument("--dry-run", action="store_true", help="CPU-only plan generation; never spawns nvidia-smi or llama-server")
    p.add_argument("--print-cmd", action="store_true", help="Print reproducible command and env without executing")
    p.add_argument(
        "--print-client-config", choices=CLIENTS, default=None,
        help="Print settings that point a client at --host/--port, then exit without starting the server",
    )
    p.add_argument("--json", action="store_true", help="Emit JSON launch plan")
    p.add_argument("--json-out", type=Path, default=None, help="Write JSON launch plan to file")
    p.add_argument("--skip-ram-check", action="store_true", help="Launch even if free host RAM looks too small for the model")
    args = p.parse_args(argv)
    if args.mmproj_on_demand and args.mmproj is None:
        p.error("--mmproj-on-demand requires --mmproj")
    if args.model is None and not _client_config_only(args):
        p.error("the following arguments are required: -m/--model")
    return args


def _client_config_only(args: argparse.Namespace) -> bool:
    """True when the client settings are the whole output, so no plan or GPU probe is needed."""
    wants_plan = args.dry_run or args.print_cmd or args.json or args.json_out is not None
    return args.print_client_config is not None and not wants_plan


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    client_config: dict[str, str] | None = None
    try:
        if args.print_client_config is not None:
            client_config = build_client_config(
                args.print_client_config, host=args.host, port=args.port, model=args.model,
                os_name=detect_os(args.os_override),
            )
            if _client_config_only(args):
                print(client_config["text"])
                return 0
        plan_only = args.dry_run or args.print_cmd or client_config is not None
        plan = create_launch_plan(
            bin_dir=args.bin_dir,
            model=args.model,
            draft=args.draft,
            mmproj=args.mmproj,
            no_mmproj_offload=args.no_mmproj_offload,
            mmproj_on_demand=args.mmproj_on_demand,
            backend=args.backend,
            os_override=args.os_override,
            model_family=args.model_family,
            vram_gib=args.vram_gib,
            vram_tier=args.vram_tier,
            gpu_index=args.gpu_index,
            n_parallel=args.n_parallel,
            ctx=args.ctx,
            ubatch=args.ubatch,
            threads=args.threads,
            spec_depth=args.spec_depth,
            cache_mib=args.cache_mib,
            cache_ram_mib=args.cache_ram_mib,
            vulkan_gpu_moe_layers=args.vulkan_gpu_moe_layers,
            force_cmoe=args.force_cmoe,
            experimental_prefetch=args.experimental_prefetch,
            experimental_sniper=args.experimental_sniper,
            disk_stream=args.disk_stream,
            pin_experts=args.pin_experts,
            ludicrous=args.ludicrous,
            no_warmup=args.no_warmup,
            jinja=args.jinja,
            temp=args.temp,
            host=args.host,
            port=args.port,
            dry_run=args.dry_run,
            preset=args.preset,
            moe_cache_bias=args.moe_cache_bias,
            sparse_down=args.sparse_down,
            # A printed plan may be meant for another machine, so only a real launch looks at free RAM.
            available_ram_bytes=(
                read_mem_available_bytes()
                if args.preset is not None and not plan_only and not args.skip_ram_check else None
            ),
        )
    except LaunchConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    for note in plan.notes:
        print(note, file=sys.stderr)

    payload = plan_to_dict(plan)
    if client_config is not None:
        payload["client_config"] = client_config
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(payload, indent=2))
    elif args.dry_run or args.print_cmd:
        print(format_shell_command(plan))
        if client_config is not None:
            print("\n" + client_config["text"])
    elif client_config is not None:
        print(client_config["text"])

    if plan_only:
        return 0

    # Only checked on a real launch: --dry-run/--print-cmd plans may target another box.
    if not args.skip_ram_check:
        try:
            warning = check_host_ram(
                plan,
                model=args.model,
                draft=args.draft,
                mmproj=args.mmproj,
                no_mmproj_offload=args.no_mmproj_offload,
                available_bytes=read_mem_available_bytes(),
            )
        except LaunchConfigError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if warning:
            print(warning, file=sys.stderr)

    for warn_msg in collect_launch_warnings(
        plan,
        model=args.model,
        cache_mib=args.cache_mib,
        mmproj=args.mmproj,
        no_mmproj_offload=args.no_mmproj_offload,
    ):
        print(warn_msg, file=sys.stderr)

    merged_env = _child_env(plan)
    try:
        validate_launch_plan(replace(plan, env=merged_env))
        proc = subprocess.run(plan.cmd, env=merged_env, check=False)
        return int(proc.returncode)
    except LaunchConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except FileNotFoundError:
        print(f"error: server binary not found: {plan.cmd[0]} (pass --bin-dir)", file=sys.stderr)
        return 127
    except OSError as exc:
        print(f"error: failed to launch {plan.cmd[0]}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
