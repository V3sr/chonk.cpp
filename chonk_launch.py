#!/usr/bin/env python3
"""Cross-platform launcher for chonk.cpp (Linux & Windows, multi-GPU VRAM tiers).

Supports 8 NVIDIA CUDA VRAM tiers (8GB, 10GB, 12GB, 16GB, 24GB, 32GB, 48GB, 96GB) plus
AMD 12GB Vulkan (`--backend vulkan`), auto-detecting OS (measured Linux `-fitt` vs
Windows WDDM), GPU VRAM (`nvidia-smi` or `--vram-gib`), and MoE model family
(`nemochonk`, `qwen4-moe`, `deepseek-moe`, `glm-loop`, `mixtral`, `generic`).

`--preset auto` adds per-model tuning on top (see `MODEL_VARIANTS`). Without `--preset`
the launch plan keeps the default settings of its tier.

A readable GGUF header also feeds `plan_residency`: when weights, KV, state, draft and compute
buffers all fit in VRAM, the plan drops the MoE cache and keeps every expert on the GPU.

`run`, `serve`, `doctor` and `clients` are optional commands in front of the same flags. `run` also
downloads the model (see `MODEL_PACKS`).

All rejected/drifting knobs (`--suffix-cache`, `LLAMA_MMVQ_MXFP4_REUSE=1`,
`--moe-cache-cpu-share > 0` during drafting) are kept strictly OFF and enforced by
`validate_launch_plan`.
"""
from __future__ import annotations

import argparse
import ctypes.util
from dataclasses import asdict, dataclass, replace
import hashlib
import http.client
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import platform
import re
import shlex
import shutil
import struct
import subprocess
import sys
import time
from typing import Any, BinaryIO, Callable
import urllib.error
import urllib.request


MODEL_FAMILIES: tuple[str, ...] = (
    "nemochonk",
    "qwen4-moe",
    "deepseek-moe",
    "glm-loop",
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
NVME_DIRECT_DECODE_MODES: tuple[str, ...] = ("auto", "on", "off")
CLIENTS: tuple[str, ...] = ("openwebui", "cline", "claude-code", "openai")
COMMANDS: tuple[str, ...] = ("run", "serve", "doctor", "clients")

# Same limit as the engine (beta_max in chonk-route-swap.h), so a plan never records a value that is not applied.
MOE_CACHE_BIAS_MAX = 0.10
# CHONK_COLD_POLICY=balanced sets the bias to 0 when the MoE cache on a GPU is smaller than this.
BALANCED_BIAS_MIN_CACHE_MIB = 12 * 1024

# LLAMA_MAX_SEQ in the engine is 256. 64 slots is the most that chonk.cpp plans for.
MAX_PARALLEL = 64

# A resident plan must leave this much VRAM free after every estimate below.
RESIDENT_MIN_SPARE_MIB = 512
# Compute buffers grow with -ub, so these smaller sizes are tried before the plan gives up on residency.
RESIDENT_UBATCH_LADDER: tuple[int, ...] = (4096, 2048, 1024)

# GLM-5.4 (glm-loop) and the other models that is_large_nvme_moe names are larger than most hosts' RAM. Up to the first
# share of free RAM their experts may be copied into pinned memory. Above the second one most reads come from the disk, so
# decode uses direct I/O.
GLM_LOOP_PIN_MAX_RAM_SHARE = 0.75
GLM_LOOP_NVME_MIN_RAM_SHARE = 1.2
# Ranges of CHONK_NVME_THREADS and CHONK_NVME_QD in the engine.
NVME_THREADS_MAX = 32
NVME_QD_MAX = 64
# Set together with direct decode. GLM-5.4 experts are 1.7 to 1.9 MiB, so two neighbors fit in one 4 MiB read.
# 16 reads in flight gave more throughput than 32 on the one drive we tested, a DRAM-less QLC SSD (docs/BENCHMARKS.md).
NVME_DECODE_DEFAULTS: dict[str, str] = {"CHONK_NVME_SLOT_MIB": "4", "CHONK_NVME_QD": "16"}
# Compute buffers grow with -ub. On cards up to this size GLM-5.4 needs that VRAM for its KV cache and experts.
GLM_LOOP_SMALL_VRAM_GIB = 24
GLM_LOOP_SMALL_VRAM_UBATCH = 512
GLM_LOOP_SMALL_VRAM_CTX = 4096

# Hy4.1-flash (hy_v4_flash) stores its 63.5B Engram n-gram hash table (per_layer_token_embd.weight) in shard 2.
# The engine keeps it lazy CPU_Mapped (0 B pinned RAM, 0 B VRAM), so host RAM sizing excludes it.
HY_V4_FLASH_ENGRAM_BYTES = int(33.19 * 1024 ** 3)
HY_V4_FLASH_PIN_RESERVE_BYTES = 4 * 1024 ** 3

# DFly2.1 (hy_v4_flash_dfly) 0.85B speculative drafter defaults and VRAM headroom.
DFLY21_DEFAULT_SPEC_DEPTH = 5
DFLY21_MAX_SPEC_DEPTH = 7
DFLY21_VRAM_HEADROOM_MIB = 1229  # ~1.2 GiB for Q8_0 / BF16 weights, KV and draft buffers
DFLY21_Q4_VRAM_HEADROOM_MIB = 896  # ~0.88 GiB for Q4_K_M (~501 MiB) weights, KV and draft buffers
DFLY21_Q4_MIN_FILE_BYTES = 256 * 1024 * 1024
DFLY21_Q4_MAX_FILE_BYTES = 640 * 1024 * 1024

# Values for --spec-type, as the engine names them (common/speculative.cpp).
SPEC_TYPES: tuple[str, ...] = (
    "draft-simple", "draft-eagle3", "draft-mtp", "draft-dflash", "draft-dspark", "draft-dflash2", "draft-dfly21",
    "draft-lilicorr",
    "ngram-simple", "ngram-map-k", "ngram-map-k4v", "ngram-mod", "ngram-cache",
)
NEMOCHONK_WIDE_SPEC = "ngram-mod,draft-mtp"

# Bytes per element of the KV cache types that llama.cpp accepts.
KV_TYPE_BYTES: dict[str, float] = {
    "f32": 4.0, "f16": 2.0, "bf16": 2.0, "q8_0": 34 / 32, "q5_1": 24 / 32, "q5_0": 22 / 32,
    "q4_1": 20 / 32, "q4_0": 18 / 32, "iq4_nl": 18 / 32,
}

# Values of -ctkidx. "auto" is the engine default.
KV_INDEX_TYPES: tuple[str, ...] = ("auto", *KV_TYPE_BYTES)

# GpuInfo.compute_cap when a dry run overrides the VRAM size. "override" means that the probe failed.
COMPUTE_CAP_NOT_PROBED = "not probed in dry run"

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
    # Tuning knobs of the kernel above. They only matter now that Blackwell turns it on.
    "CHONK_SM120A_MXFP4_TC_MIN_M",
    "CHONK_SM120A_MXFP4_TC_UP_STAGES",
    "CHONK_SM120A_MXFP4_TC_DOWN_STAGES",
    "CHONK_PREFILL_Q8_MXFP8_TC",
    "CHONK_GDP3_MMA_MODE",
    "CHONK_GDP3_V3",
    "CHONK_GDP_CONV_FUSE_V2",
    "CHONK_SWEEP_SHARED_OVERLAP",
    # Owned by --blackwell-fp4-prefill and --full-tail-sweep.
    "CHONK_SM120A_MXFP4_TC_FP4",
    "CHONK_SWEEP_FULL_TAIL",
    "CHONK_SM120_MXFP4_W4A4",
    "CHONK_PP_LAYER_MAJOR",
    "CHONK_PREFILL_Q8_INT8_TC",
    # Owned by --sparse-down and --moe-cache-bias, which are opt-in on the command line only.
    "CHONK_CPU_SPARSE_DOWN",
    "CHONK_GPU_SPARSE_DOWN",
    "LLAMA_ARG_MOE_CACHE_BIAS",
    # Owned by --phase-pure-waves, --hetero-moe and --compact-qsa.
    "CHONK_PHASE_PURE_WAVES",
    "CHONK_HETERO_MOE",
    "CHONK_QSA_COMPACT",
    # Owned by --route-trace and --suffix-patterns.
    "CHONK_ROUTE_TRACE",
    "CHONK_SUFFIX_PATTERNS",
    # Newer kernels that are not proven faster yet. The launcher has no option for them.
    "CHONK_ADAPTIVE_MTP_DP",
    "CHONK_LM_HEAD_2BIT_SCREEN",
    "CHONK_GDP3_V4",
    "CHONK_GDP_OVERLAP_V2",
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
class ResidencyPlan:
    """VRAM budget of one launch, in MiB, and whether every weight fits on the GPU.

    File sizes and context state come from the GGUF headers. compute_mib is an estimate per
    architecture and -ub until a receipt replaces it.
    """

    resident: bool
    file_mib: int  # target weights on the GPU plus an offloaded --mmproj, without host lookup tables
    kv_mib: int
    index_mib: int  # sparse attention index of NemoChonk and Qwen4
    recurrent_mib: int
    draft_mib: int  # draft weights, KV and buffers
    compute_mib: int
    spare_mib: int  # usable VRAM minus everything above; negative when it does not fit
    reason: str
    ubatch: int = 0  # the -ub that this budget assumes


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
    residency: ResidencyPlan | None = None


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


def _compute_cap_major(compute_cap: str) -> int | None:
    """12 for "12.0", "sm_120" or "sm_120a". None if the value is not a compute capability."""
    m = re.fullmatch(r"(?:sm_)?(\d+)\.?\d[a-z]?", str(compute_cap).strip().lower())
    return int(m.group(1)) if m else None


def is_blackwell(compute_cap: str) -> bool:
    """True for compute capability 12.0 and later. Unknown or overridden values count as older GPUs."""
    return (_compute_cap_major(compute_cap) or 0) >= 12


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
    "glm-loop": "glm-loop",
    "mistral3": "mixtral",
    "mistral4": "mixtral",
    "mistral-large4": "mixtral",
    "nemotron_h": "generic",
    "nemotron-h": "generic",
    "nemotron_h_moe": "generic",
    "openai-moe": "generic",
    "glm4moe": "generic",
    "glm-dsa": "generic",
    "glm5-next": "generic",
    "minimax-m2": "generic",
    "minimax-m3": "generic",
    "kimi-k3": "generic",
    "kimi-k31": "generic",
    "step35": "generic",
    "hy_v4_flash": "generic",
    "hy-v4-flash": "generic",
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

    def skip_str_array(self, count: int) -> None:
        """Skip vocabulary-sized string arrays in large reads instead of one read per string."""
        if count > 1_000_000:
            raise ValueError("unreasonable GGUF array")
        base, pos, buf = self.fh.tell(), 0, b""
        for _ in range(count):
            if pos + 8 > len(buf):
                base += pos
                self.fh.seek(base)
                pos, buf = 0, self.fh.read(1024 * 1024)
                if len(buf) < 8:
                    raise EOFError("GGUF header is truncated")
            (slen,) = struct.unpack_from("<Q", buf, pos)
            if slen > 16 * 1024 * 1024:
                raise ValueError("unreasonable GGUF string length")
            pos += 8 + slen
        self.fh.seek(base)
        self.skip_bytes(pos)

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
            if elem_type == 8:
                self.skip_str_array(count)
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
# Host lookup tables. llama.cpp keeps input embeddings in RAM even with -ngl all.
_HOST_TABLE_RE = re.compile(r"^per_layer_token_embd\.")


_GGUF_SCALAR_FORMATS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}
# Per-layer arrays are short. Longer ones are vocabulary data that no plan needs.
_GGUF_MAX_KEPT_ARRAY = 4096


@dataclass(frozen=True)
class GgufLayout:
    """Metadata and tensor sizes of one GGUF file."""

    architecture: str
    kv: dict[str, Any]
    tensors: tuple[tuple[str, int], ...]  # (name, bytes); empty when the file holds no usable tensor data

    def get(self, key: str) -> Any:
        """Value of an architecture key such as "block_count", or None."""
        return self.kv.get(f"{self.architecture}.{key}")


def split_paths(model: str | Path) -> list[Path]:
    """The model file, followed by its other shards when it is the first one of a split GGUF."""
    path = Path(model)
    m = re.fullmatch(r"(.*-)00001(-of-(\d{5})\.gguf)", path.name)
    others = range(2, int(m.group(3)) + 1) if m else ()
    return [path, *(path.with_name(f"{m.group(1)}{i:05d}{m.group(2)}") for i in others)]


def model_file_bytes(model: str | Path) -> int | None:
    """Size of the model on disk with all shards, or None if the given file is missing. Missing shards count as 0."""
    first, *others = split_paths(model)
    try:
        total = first.stat().st_size
    except OSError:
        return None
    return total + sum(p.stat().st_size for p in others if p.is_file())


def read_gguf_layout(model_path: str | Path) -> GgufLayout | None:
    """Read all scalars, short arrays and tensor sizes from a local GGUF, or None if the header is unreadable."""
    p = Path(model_path)
    kv: dict[str, Any] = {}
    offsets: list[tuple[int, str]] = []
    try:
        if not p.is_file():
            return None
        file_size = p.stat().st_size
        with p.open("rb") as fh:
            header = _GgufHeader(fh, file_size)
            if header.n_tensors > 1_000_000:
                return None
            for _ in range(header.n_kv):
                key = header.read_str()
                (vtype,) = header.unpack("<I")
                if vtype in _GGUF_SCALAR_FORMATS:
                    (kv[key],) = header.unpack(_GGUF_SCALAR_FORMATS[vtype])
                elif vtype == 8:
                    # Chat templates can be longer than read_str allows.
                    if key.startswith("general."):
                        kv[key] = header.read_str()
                    else:
                        header.skip_str()
                elif vtype == 9:
                    elem_type, count = header.unpack("<IQ")
                    fmt = _GGUF_SCALAR_FORMATS.get(elem_type)
                    if fmt is not None and count <= _GGUF_MAX_KEPT_ARRAY:
                        kv[key] = header.unpack(f"<{count}{fmt[1]}")
                    elif fmt is not None:
                        header.skip_bytes(_GGUF_SCALAR_SIZES[elem_type] * count)
                    elif elem_type == 8:
                        header.skip_str_array(count)
                    else:
                        return None  # arrays of arrays do not occur in GGUF models
                else:
                    header.skip_val(vtype)
            for _ in range(header.n_tensors):
                name = header.read_str()
                (n_dims,) = header.unpack("<I")
                if n_dims > 8:
                    return None
                header.skip_bytes(8 * n_dims + 4)  # dimensions and ggml type
                (offset,) = header.unpack("<Q")
                offsets.append((offset, name))
            alignment = kv.get("general.alignment") or 32
            data_size = file_size - (fh.tell() + alignment - 1) // alignment * alignment
    except Exception:  # noqa: BLE001
        return None

    # A tensor ends where the next one starts, so no table of ggml type sizes is needed.
    offsets.sort()
    ends = [offset for offset, _ in offsets[1:]] + [data_size]
    if offsets and offsets[-1][0] > data_size:
        offsets = []
    return GgufLayout(
        architecture=str(kv.get("general.architecture") or "").strip().lower(),
        kv=kv,
        tensors=tuple((name, end - offset) for (offset, name), end in zip(offsets, ends)),
    )


def read_gguf_expert_bytes(model_path: str | Path) -> int | None:
    """Sum the file bytes of the MoE expert tensors, or None if the header is unreadable or has no experts."""
    layouts = [read_gguf_layout(p) for p in split_paths(model_path)]
    if None in layouts:
        return None
    return sum(size for part in layouts for name, size in part.tensors if _EXPERT_TENSOR_RE.search(name)) or None


def read_gguf_host_table_bytes(model_path: str | Path) -> int | None:
    """Sum the file bytes of lazy host lookup tables (per_layer_token_embd.*), or None if headers are unreadable."""
    layouts = [read_gguf_layout(p) for p in split_paths(model_path)]
    if None in layouts or not any(part.tensors for part in layouts):
        return None
    return sum(size for part in layouts for name, size in part.tensors if _HOST_TABLE_RE.match(name))


def hy_v4_flash_pinned_bytes(model_path: str | Path) -> int | None:
    """Host RAM bytes pinned for Hy4.1-flash (excluding the lazy CPU_Mapped Engram shard).

    Prefers exact MoE expert tensor bytes from the GGUF headers (which excludes both the
    33.19 GiB lazy per_layer_token_embd.weight shard and VRAM-resident dense weights).
    Falls back to subtracting per_layer_token_embd.*, shard 2, or the constant 33.19 GiB
    Engram table size from total file bytes when headers have no tensor table.
    """
    experts = read_gguf_expert_bytes(model_path)
    if experts is not None:
        return experts
    total = model_file_bytes(model_path)
    if total is None:
        return None
    host_table = read_gguf_host_table_bytes(model_path)
    if host_table is not None:
        return max(0, total - host_table)
    shards = split_paths(model_path)
    if len(shards) >= 2 and shards[1].is_file():
        shard2_size = shards[1].stat().st_size
        if shard2_size >= GIB and shard2_size < total:
            return total - shard2_size
    if total > HY_V4_FLASH_ENGRAM_BYTES:
        first_size: int | None = None
        try:
            first_size = shards[0].stat().st_size
        except OSError:
            pass
        shard2_absent_on_disk = len(shards) >= 2 and not shards[1].is_file() and first_size == total
        if not shard2_absent_on_disk:
            return total - HY_V4_FLASH_ENGRAM_BYTES
    return total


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
    # A readable header names glm-loop itself, so another architecture is not GLM-5.4 whatever the file is called.
    if gguf_arch is None and re.search(_GLM_LOOP_NAME, basename):
        return "glm-loop"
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
    # Larger than the RAM of most hosts, see is_large_nvme_moe.
    large: bool = False


_QWEN_MOE_ARCHS = ("qwen4exp", "qwen4moe", "qwen35moe", "qwen3next", "qwen3moe")
_DEEPSEEK_ARCHS = ("deepseek2", "deepseek3", "deepseek32", "deepseek4", "deepseek41")
_NEMOTRON_ARCHS = ("nemotron_h_moe", "nemotron_h")
_GLM_LOOP_NAME = r"glm[-_ ]?5\.4(?!\d)"

# First match wins, so names that are also part of another model's name come first.
MODEL_VARIANTS: tuple[ModelVariant, ...] = (
    ModelVariant(
        "nemochonk-flash-422b", "nemochonk", ("nemochonk", "nemotron_h_moe"), r"nemochonk-?flash|(?<!\d)422b", "relu2", large=True),
    ModelVariant("nemochonk-95b", "nemochonk", ("nemochonk", "nemotron_h_moe"), r"nemochonk|95b-a7b", "relu2"),
    ModelVariant("ornith-1.5", "qwen4-moe", ("ornith", *_QWEN_MOE_ARCHS), r"ornith", "silu", compact=True),
    ModelVariant("cascade-3-30b-a3b", "generic", _NEMOTRON_ARCHS, r"cascade-?3", "relu2", compact=True),
    ModelVariant("qwen4-35b-a3b", "qwen4-moe", _QWEN_MOE_ARCHS, r"qwen-?4.*35b", "silu", compact=True),
    ModelVariant("qwen3-30b-a3b", "qwen4-moe", ("qwen3moe",), r"qwen-?3-.*30b-a3b", "silu", compact=True, has_mtp=False),
    ModelVariant("gemma-4-26b-a4b", "generic", ("gemma4",), r"gemma-?4.*26b", "gelu", compact=True),
    ModelVariant("deepseek-v4.1-flash", "deepseek-moe", _DEEPSEEK_ARCHS, r"deepseek-?v?4[.-]?1.*flash", "silu", large=True),
    ModelVariant("hy4.1-flash", "generic", ("hy_v4_flash",), r"(?<![a-z])hy-?(?:v4|4[.-]?1)(?!\d|-?bit).*flash", "silu", large=True),
    ModelVariant("glm-5.4", "glm-loop", ("glm_loop",), _GLM_LOOP_NAME, "silu", large=True),
    # (?!\d|-?bit) keeps a quant such as "Step-3-5bit" from reading as version 3.5.
    ModelVariant("glm-5.3-flash", "generic", ("glm5_next",), r"glm-?5[.-]?3(?!\d|-?bit).*flash|glm-?5-?next", "silu", large=True),
    ModelVariant("minimax-m3", "generic", ("minimax_m3",), r"minimax-?m3(?!\d)", "silu", large=True),
    ModelVariant("kimi-k3.1", "generic", ("kimi_k31", "kimi_k3"), r"kimi-?k3[.-]?1(?!\d|-?bit)", "silu", large=True),
    ModelVariant("step-3.5", "generic", ("step35", "step_35", "step3_5"), r"(?<![a-z])step-?3[.-]?5(?!\d|-?bit)", "silu", large=True),
    ModelVariant(
        "mistral-large-4", "mixtral", ("mistral_large4", "mistral4"), r"mistral-?large-?4(?!\d|-?bit)", "silu", large=True),
    ModelVariant("mistral-5-flash", "mixtral", ("mistral", "mistral3", "mistral4", "mistral_large4"), r"mistral-?5.*flash", "silu"),
)
_VARIANTS_BY_NAME = {v.name: v for v in MODEL_VARIANTS}
# The model that a header with this architecture means when no other variant matches its name.
_ARCH_DEFAULT_VARIANT = {"nemochonk": "nemochonk-95b", "glm_loop": "glm-5.4", "hy_v4_flash": "hy4.1-flash"}
# Architectures with one model each, which is large. Their header is enough, whatever the file is called.
_LARGE_MOE_ARCHS = ("glm-loop", "deepseek41", "hy_v4_flash", "minimax-m3", "kimi-k31", "step35")

# Activation for models that are no known variant. "generic" stays unknown.
_FAMILY_ACTIVATION = {"nemochonk": "relu2", "qwen4-moe": "silu", "deepseek-moe": "silu", "glm-loop": "silu", "mixtral": "silu"}


@dataclass(frozen=True)
class FamilyCapabilities:
    """Settings that are only safe for some models. Every field is an allowlist and defaults to off."""

    name: str
    wide_mxfp4: bool = False  # LLAMA_CHONK_WIDE_MXFP4
    suffix_anchor: bool = False  # --suffix-anchor
    qsa_index: bool = False  # pooled sparse attention index, for --compact-qsa


_CAPABILITIES: dict[str, FamilyCapabilities] = {row.name: row for row in (
    FamilyCapabilities("nemochonk", wide_mxfp4=True),
    FamilyCapabilities("qwen4-moe", qsa_index=True),
    # Ornith reports the qwen4-moe family, but it uses the qwen35moe graph, which has no sparse attention index.
    FamilyCapabilities("ornith", suffix_anchor=True),
)}


def is_large_nvme_moe(family: str, variant: ModelVariant | None = None, gguf_arch: str | None = None) -> bool:
    """Whether the model is so large that it can stay on the disk: mapped with -lm auto, and read with direct I/O in decode."""
    return family == "glm-loop" or (variant is not None and variant.large) or gguf_arch in _LARGE_MOE_ARCHS


# <= 24 GB GPUs + >= 4-bit large MoEs suffer W=8 speculative H2D union bloat
# without KLD-verified CoPrune (e.g. Hy4.1-flash IQ4_XS on RTX 4090: 23.91 no-draft vs 20.03 DFly2.1).
LARGE_MOE_4BIT_DRAFT_GUARD_MAX_VRAM_GIB = 24.5
LARGE_MOE_4BIT_EXPERT_BYTES_THRESHOLD = 60 * 1024 ** 3  # 60 GiB fallback if quant tag is opaque

_WIDE_EXPERT_QUANT_RE = re.compile(
    r"(?:^|[-_./])("
    r"i?q4(?:_[01k]|_k_[sml]|_nl|_xs|_s|_m)?|"
    r"mxfp4|fp4|"
    r"i?q5(?:_[01k]|_k_[sml])?|"
    r"q6_k|q8_0|q8_k(?:_xl)?|bf16(?!p)|f16(?!p)|fp16(?!p)|f32(?!p)"
    r")(?:[-_./]|$)",
    re.IGNORECASE,
)
_NARROW_EXPERT_QUANT_RE = re.compile(
    r"(?:^|[-_./])(?:i?q[123](?:_[01k]|_k_[sml]|_xxs|_xs|_s|_m)?)(?:[-_./]|$)",
    re.IGNORECASE,
)

# GGUF general.file_type values >= 4-bit (llama.h LLAMA_FTYPE_*):
_GGUF_FTYPE_4BIT_OR_WIDER = frozenset({
    0,   # ALL_F32
    1,   # MOSTLY_F16
    2,   # MOSTLY_Q4_0
    3,   # MOSTLY_Q4_1
    7,   # MOSTLY_Q8_0
    8,   # MOSTLY_Q5_0
    9,   # MOSTLY_Q5_1
    14,  # MOSTLY_Q4_K_S
    15,  # MOSTLY_Q4_K_M
    16,  # MOSTLY_Q5_K_S
    17,  # MOSTLY_Q5_K_M
    18,  # MOSTLY_Q6_K
    25,  # MOSTLY_IQ4_NL
    30,  # MOSTLY_IQ4_XS
    32,  # MOSTLY_BF16
    38,  # MOSTLY_MXFP4_MOE
})


def is_four_bit_or_wider_moe(
    model_path: str | Path,
    *,
    quant_tag: str = "",
    layout: GgufLayout | None = None,
) -> bool:
    """True when the model's MoE experts are >= 4-bit (or >= 60 GiB expert bytes on disk)."""
    for text in (quant_tag, _basename(model_path)):
        if not text:
            continue
        if _NARROW_EXPERT_QUANT_RE.search(text) and not _WIDE_EXPERT_QUANT_RE.search(text):
            return False
        if _WIDE_EXPERT_QUANT_RE.search(text):
            return True
    eff_layout = read_gguf_layout(model_path) if layout is None else layout
    if eff_layout is not None:
        ftype = eff_layout.kv.get("general.file_type")
        if isinstance(ftype, int):
            return ftype in _GGUF_FTYPE_4BIT_OR_WIDER
    expert_bytes = read_gguf_expert_bytes(model_path)
    return expert_bytes is not None and expert_bytes >= LARGE_MOE_4BIT_EXPERT_BYTES_THRESHOLD


def should_suppress_auto_draft(
    *,
    vram_gib: float,
    large_moe: bool,
    wide_quant: bool,
    explicit_draft: bool,
    force_draft: bool,
    kld_verified_coprune: bool = False,
) -> tuple[bool, str | None]:
    """Return (suppress, note) for the <= 24 GB + >= 4-bit large-MoE drafter guard."""
    if not (large_moe and wide_quant and vram_gib <= LARGE_MOE_4BIT_DRAFT_GUARD_MAX_VRAM_GIB):
        return False, None
    if kld_verified_coprune:
        return False, None
    if explicit_draft or force_draft:
        return (
            False,
            "warning: speculative drafting on a <= 24 GB GPU with a >= 4-bit large MoE can regress "
            "throughput due to W=8 PCIe H2D union bloat (e.g. Hy4.1-flash IQ4_XS on RTX 4090: "
            "23.91 tok/s no-draft vs 20.03 tok/s with DFly2.1); proceeding because draft was explicitly requested.",
        )
    return (
        True,
        "[chonk] auto-draft suppressed: <= 24 GB GPU + >= 4-bit large MoE causes speculative verify "
        "PCIe H2D union bloat without KLD-verified CoPrune (e.g. Hy4.1-flash IQ4_XS: 23.91 no-draft vs "
        "20.03 tok/s with DFly2.1 on RTX 4090). Pass -md <draft> or --force-draft to override.",
    )


def should_suppress_windows_mmap_host_tier(
    *,
    os_name: str,
    load_mode: str,
    moe_cache_host_mib: int | None,
    nvme_direct_decode_active: bool,
    force_host_tier: bool = False,
) -> tuple[bool, str | None]:
    """Guard against Windows -lm mmap + --moe-cache-host-mib page-fault thrashing (37x prefill slowdown)."""
    if (
        os_name != "windows"
        or load_mode != "mmap"
        or moe_cache_host_mib is None
        or moe_cache_host_mib <= 0
        or nvme_direct_decode_active
    ):
        return False, None
    if force_host_tier:
        return (
            False,
            f"[chonk] WARNING: --moe-cache-host-mib {moe_cache_host_mib} with Windows -lm mmap "
            "(without --nvme-direct-decode) collides in page-fault thrashing (measured 37x prefill slowdown: "
            "16.7 -> 0.45 tok/s); proceeding because --force-host-tier was requested.",
        )
    return (
        True,
        f"[chonk] WARNING: omitting --moe-cache-host-mib {moe_cache_host_mib} on Windows with -lm mmap "
        "(without --nvme-direct-decode): HostTier + Windows mmap collide in page-fault thrashing "
        "(measured 37x prefill slowdown: 16.7 -> 0.45 tok/s). Pass --nvme-direct-decode on "
        "or --force-host-tier to override.",
    )


def _is_hy_v4_flash(variant: ModelVariant | None, gguf_arch: str | None) -> bool:
    return (
        (variant is not None and variant.name == "hy4.1-flash")
        or (gguf_arch is not None and gguf_arch.replace("-", "_") == "hy_v4_flash")
    )


def _is_hy_v4_flash_model(model: Path) -> bool:
    ident = read_gguf_identity(model)
    if ident.architecture is not None:
        return ident.architecture.replace("-", "_") == "hy_v4_flash"
    variant = detect_model_variant(model, "auto", ident)
    return variant is not None and variant.name == "hy4.1-flash"


def model_capabilities(family: str, variant: ModelVariant | None = None) -> FamilyCapabilities:
    """Capability row for a model. Ornith has its own, every other model uses the row of its family."""
    row = "ornith" if variant is not None and variant.name.startswith("ornith") else family
    return _CAPABILITIES.get(row) or FamilyCapabilities(row)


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
        if _ARCH_DEFAULT_VARIANT.get(arch) == variant.name or any(re.search(variant.pattern, label) for label in labels):
            return variant
    return None


def detect_ffn_activation(family: str, variant: ModelVariant | None, identity: GgufIdentity) -> str:
    """Activation of the experts: relu2, silu, gelu or unknown."""
    if variant is not None:
        return variant.activation
    if (identity.architecture or "").replace("-", "_") in _NEMOTRON_ARCHS:
        return "relu2"
    return _FAMILY_ACTIVATION.get(family, "unknown")


_DFLY21_NAME_RE = re.compile(r"dfly-?2(?:[.-]?1)?(?!\d)")
_DFLY21_Q4_RE = re.compile(
    r"(?:^|[-_./])(?:i?q4(?:_[01k]|_k_[sml]|_nl|_xs|_s|_m)?|i?q3_k_[sml]|iq3_\w+)(?:[-_./]|$)",
    re.IGNORECASE,
)
_DFLY21_LARGE_QUANT_RE = re.compile(
    r"(?:^|[-_./])(?:q8_0|q6_k|q5_k_[sml]|q5_[01]|bf16|f16|fp16)(?:[-_./]|$)",
    re.IGNORECASE,
)


def is_dfly21_draft(
    draft_path: str | Path, *, layout: GgufLayout | None = None, identity: GgufIdentity | None = None,
) -> bool:
    """True when the draft is a DFly2.1 (hy_v4_flash_dfly) GGUF or has a dfly2 / dfly2.1 filename."""
    arch = layout.architecture if layout is not None and layout.architecture else None
    name = str(layout.kv.get("general.name") or "").strip() if layout is not None else None
    if arch is None:
        ident = read_gguf_identity(draft_path) if identity is None else identity
        arch = ident.architecture
        name = name or ident.name
    if arch is not None:
        return arch.replace("-", "_") == "hy_v4_flash_dfly"
    label = " ".join(_model_label(t) for t in (name, _basename(draft_path)) if t)
    return bool(_DFLY21_NAME_RE.search(label))


def dfly21_vram_headroom_mib(draft_path: str | Path | None) -> int:
    """Conservative VRAM headroom for a DFly2.1 drafter (+896 MiB for Q4_K_M ~501 MiB, +1229 MiB for Q8_0/BF16)."""
    if draft_path is None:
        return DFLY21_VRAM_HEADROOM_MIB
    name = _basename(draft_path)
    if _DFLY21_Q4_RE.search(name):
        return DFLY21_Q4_VRAM_HEADROOM_MIB
    if _DFLY21_LARGE_QUANT_RE.search(name):
        return DFLY21_VRAM_HEADROOM_MIB
    try:
        size = Path(draft_path).stat().st_size
    except OSError:
        size = 0
    if DFLY21_Q4_MIN_FILE_BYTES <= size <= DFLY21_Q4_MAX_FILE_BYTES:
        return DFLY21_Q4_VRAM_HEADROOM_MIB
    return DFLY21_VRAM_HEADROOM_MIB


def detect_draft_type(draft_path: str | Path) -> str | None:
    """Speculation type of a block-diffusion, DFly2.1 or MTP draft from its header or filename, None if it is none."""
    ident = read_gguf_identity(draft_path)
    if is_dfly21_draft(draft_path, identity=ident):
        return "draft-dfly21"
    label = " ".join(_model_label(t) for t in (ident.name, _basename(draft_path)) if t)
    if re.search(r"dflash-?2", label):
        return "draft-dflash2"
    if ident.architecture == "dflash" or "dflash" in label:
        return "draft-dflash"
    if "mtp" in label:
        return "draft-mtp"
    return None


def detect_dflash_header(layout: GgufLayout | None) -> tuple[str, int | None] | None:
    """(--spec-type, block size) of a draft whose header says it is a DFlash model, else None.

    The engine refuses a type that does not match the draft, so this uses the same markers as
    src/models/dflash.cpp. A header without tensors cannot be told apart and counts as DFlash-2.
    """
    if layout is None or layout.architecture != "dflash":
        return None
    names = {name for name, _ in layout.tensors}
    if "markov_w1.weight" in names:
        spec_type = "draft-dspark"
    elif "selector_hidden.weight" in names:
        spec_type = "draft-dflash2"
    elif "lilicorr.hidden_size" in layout.kv:
        spec_type = "draft-lilicorr"
    else:
        spec_type = "draft-dflash" if names else "draft-dflash2"
    block_size = layout.get("block_size")
    return spec_type, block_size if isinstance(block_size, int) and block_size > 1 else None


def normalize_spec_type(value: str) -> str:
    """Check a comma-separated --spec-type list against the names the engine knows."""
    parts = [t.strip().lower() for t in value.split(",")]
    unknown = [t for t in parts if t not in SPEC_TYPES]
    if unknown:
        raise LaunchConfigError(f"unsupported --spec-type '{', '.join(unknown)}'; expected {'|'.join(SPEC_TYPES)}")
    return ",".join(parts)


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

    if n_parallel is not None and not 1 <= int(n_parallel) <= MAX_PARALLEL:
        raise LaunchConfigError(f"--n-parallel must be in 1..{MAX_PARALLEL}, got {n_parallel}")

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

    # Expand in-graph MoE lookup ceiling for multi-user (-np 2 and up) or high-VRAM tiers.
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


# Estimated compute buffers in MiB per architecture: (fixed part, part per 1024 tokens of -ub).
# NemoChonk used up to 2,786 MiB for -ub 4096 on an RTX 5090 with 512 tokens per slot. Longer contexts and the
# other architectures are not measured yet, so the numbers are set high. An architecture that is not listed here keeps the tier table.
_COMPUTE_MIB: dict[str, tuple[int, int]] = {
    "nemochonk": (640, 608),
    "nemotron_h_moe": (448, 512),
    "qwen35moe": (512, 640),
    "qwen4exp": (768, 704),
    "qwen3moe": (512, 640),
    "deepseek41": (1024, 1024),
}
# Gated delta net models: every full_attention_interval-th layer has a KV cache, the others have recurrent state.
_DELTA_NET_ARCHS = ("qwen35moe", "qwen4exp")
# Buffers and vision/draft graph scratch that come on top of a second model file.
_EXTRA_MODEL_MIB = 256
_MIB = 1024 * 1024


def _to_mib(n_bytes: float) -> int:
    return math.ceil(n_bytes / _MIB)


def _per_layer(value: Any, n_layers: int) -> list[int] | None:
    """Expand a GGUF scalar to all layers, or check that an array covers them."""
    if isinstance(value, tuple):
        return [int(v) for v in value[:n_layers]] if len(value) >= n_layers else None
    return [int(value)] * n_layers if value is not None else None


def gpu_weight_bytes(model: str | Path, layout: GgufLayout) -> int | None:
    """Bytes that go to the GPU with -ngl all, over all shards. None if a shard is missing or has no tensors."""
    layouts = [layout]
    count = int(layout.kv.get("split.count") or 1)
    if count > 1:
        shards = split_paths(model)
        if len(shards) != count:
            return None
        for path in shards[1:]:
            shard = read_gguf_layout(path)
            if shard is None:
                return None
            layouts.append(shard)
    if not all(part.tensors for part in layouts[1:]) or not any(part.tensors for part in layouts):
        return None
    return sum(size for part in layouts for name, size in part.tensors if not _HOST_TABLE_RE.match(name))


def estimate_context_mib(
    layout: GgufLayout, *, ctx: int, slots: int = 1, snapshots: int = 0, cache_type_k_idx: str | None = None,
    draft: bool = False,
) -> tuple[int, int, int] | None:
    """(KV, sparse attention index, recurrent state) in MiB, or None if the header does not say enough.

    KV uses q8_0 as the launcher always does. ``draft`` counts only the MTP layers when the file has some.
    """
    arch = layout.architecture
    n_all, n_embd = layout.get("block_count"), layout.get("embedding_length")
    heads = layout.get("attention.head_count")
    if not n_all or not n_embd or not heads:
        return None
    n_head = max(heads) if isinstance(heads, tuple) else heads
    kv_heads = _per_layer(layout.get("attention.head_count_kv") or heads, n_all)
    if kv_heads is None or not n_head:
        return None
    key_len = layout.get("attention.key_length") or n_embd // n_head
    value_len = layout.get("attention.value_length") or n_embd // n_head
    n_mtp = int(layout.get("nextn_predict_layers") or 0)

    recurrent = [False] * n_all
    if arch in _DELTA_NET_ARCHS:
        flags = _per_layer(layout.get("attention.recurrent_layers"), n_all)
        interval = layout.get("full_attention_interval") or 4
        recurrent = (
            [bool(f) for f in flags] if flags is not None
            else [i < n_all - n_mtp and (i + 1) % interval != 0 for i in range(n_all)]
        )
    elif arch in ("nemochonk", "nemotron_h_moe"):
        # Nemotron-H also lists its MoE layers as blocks. They have a feed-forward size and no state.
        ffn = layout.get("feed_forward_length")
        has_ffn = _per_layer(ffn, n_all) if arch == "nemotron_h_moe" and isinstance(ffn, tuple) else None
        recurrent = [kv_heads[i] == 0 and not (has_ffn and has_ffn[i]) for i in range(n_all)]

    layers = range(n_all - n_mtp, n_all) if draft and n_mtp else range(n_all - n_mtp)
    attention = [i for i in layers if not recurrent[i] and kv_heads[i] > 0]
    n_recurrent = sum(recurrent[i] for i in layers)

    kv_bytes = ctx * KV_TYPE_BYTES["q8_0"] * sum(kv_heads[i] * (key_len + value_len) for i in attention)
    if arch == "deepseek41":
        kv_bytes = _deepseek41_kv_bytes(layout, ctx=ctx, slots=slots, kv_heads=[kv_heads[i] for i in layers], key_len=key_len)

    index_bytes = 0.0
    index_width = int(layout.get("attention.indexer.head_count") or 0) * int(layout.get("attention.indexer.key_length") or 0)
    if arch == "nemochonk":
        index_bytes = ctx * KV_TYPE_BYTES["q8_0"] * index_width * len(attention)
    elif arch == "qwen4exp":
        # Two rows per token, raw and pooled. Without a -ctkidx type the engine follows -ctk, so F16 is an upper
        # bound. --compact-qsa is not subtracted, because an older engine ignores it and allocates the full size.
        ratios = _per_layer(layout.get("attention.compress_ratios"), n_all)
        n_index = sum(1 for i in attention if ratios is None or ratios[i])
        index_bytes = ctx * KV_TYPE_BYTES.get(cache_type_k_idx or "auto", KV_TYPE_BYTES["f16"]) * 2 * index_width * n_index

    state_bytes = 0
    if n_recurrent:
        conv, inner, state, groups = (
            layout.get(f"ssm.{key}") for key in ("conv_kernel", "inner_size", "state_size", "group_count"))
        if not (conv and inner and state and groups):
            return None
        width = groups * state
        history = width + 3 * (width + inner) if arch == "nemochonk" else inner + 2 * width
        # Delta net models replay the last inputs on rollback, the others keep one copy per draft position.
        copies = slots * (1 if arch in _DELTA_NET_ARCHS else 1 + snapshots)
        state_bytes = 4 * n_recurrent * copies * ((conv - 1) * history + state * inner)
    return _to_mib(kv_bytes), _to_mib(index_bytes), _to_mib(state_bytes)


def _deepseek41_kv_bytes(layout: GgufLayout, *, ctx: int, slots: int, kv_heads: list[int], key_len: int) -> float:
    """KV of DeepSeek-V4.1, which stores keys only (llama-kv-cache-dsv4.cpp).

    Each layer has a raw window. Only the KV source layers own compressed rows, one per ``compress_ratios`` tokens,
    with the index key next to them. A header without these arrays counts every layer at full length.
    """
    window = min(ctx, slots * (int(layout.get("attention.sliding_window") or ctx) + RESIDENT_UBATCH_LADDER[0]))
    ratios = _per_layer(layout.get("attention.compress_ratios"), len(kv_heads)) or [1] * len(kv_heads)
    sources = layout.get("attention.kv_source_layers")
    owners = [i for i, ratio in enumerate(ratios) if ratio and (not isinstance(sources, tuple) or i in sources)]
    compressed_width = key_len + int(layout.get("attention.indexer.key_length") or 0)
    cells = window * key_len * sum(kv_heads) + sum(ctx / ratios[i] * compressed_width for i in owners)
    return cells * KV_TYPE_BYTES["q8_0"]


def _draft_mib(draft: Path, ctx: int) -> int | None:
    """VRAM of a draft model: weights, KV and a fixed buffer allowance. None if the file is missing."""
    try:
        size = Path(draft).stat().st_size
    except OSError:
        return None
    layout = read_gguf_layout(draft)
    state = estimate_context_mib(layout, ctx=ctx, draft=True) if layout is not None else None
    mib = _to_mib(size) + sum(state or ()) + _EXTRA_MODEL_MIB
    if is_dfly21_draft(draft, layout=layout):
        mib = max(mib, dfly21_vram_headroom_mib(draft))
    return mib


def plan_residency(
    *,
    model: Path,
    profile: TierProfile,
    vram_mib: float,
    ctx: int,
    ubatch: int | None = None,
    draft: Path | None = None,
    mmproj: Path | None = None,
    snapshots: int = 0,
    cache_type_k_idx: str | None = None,
    keep_cache: str | None = None,
) -> ResidencyPlan | None:
    """Decide whether the whole model fits in VRAM. Returns None when the header does not say enough.

    Usable VRAM is the card minus the per-OS -fitt margin of its tier. An explicit ``ubatch`` is never changed
    and neither is ``ctx``. ``keep_cache`` names an option that only works with the MoE cache.
    """
    if profile.backend != "cuda":
        return None
    layout = read_gguf_layout(model)
    if layout is None or layout.architecture not in _COMPUTE_MIB:
        return None
    weights = gpu_weight_bytes(model, layout)
    state = estimate_context_mib(
        layout, ctx=ctx, slots=profile.default_n_parallel, snapshots=snapshots, cache_type_k_idx=cache_type_k_idx)
    if weights is None or state is None:
        return None
    file_mib = _to_mib(weights)
    missing: str | None = None
    if mmproj is not None:
        try:
            file_mib += _to_mib(Path(mmproj).stat().st_size) + _EXTRA_MODEL_MIB
        except OSError:
            missing = "--mmproj"
    draft_mib = 0
    if draft is not None:
        size = _draft_mib(draft, ctx)
        if size is None:
            missing = "--draft"
        draft_mib = size or 0
    kv_mib, index_mib, recurrent_mib = state

    usable = int(vram_mib - profile.fitt_mib)
    fixed = file_mib + kv_mib + index_mib + recurrent_mib + draft_mib
    base, per_1k = _COMPUTE_MIB[layout.architecture]
    first = auto_ubatch(profile.default_ubatch, ctx) if ubatch is None else int(ubatch)
    ladder = [first] if ubatch is not None else [first, *(u for u in RESIDENT_UBATCH_LADDER if u < first)]
    for size in ladder:
        # The attention mask adds two bytes for each context cell and batch row.
        compute_mib = base + math.ceil(per_1k * size / 1024) + _to_mib(2 * ctx * size)
        spare_mib = usable - fixed - compute_mib
        if spare_mib >= RESIDENT_MIN_SPARE_MIB:
            break

    fits = spare_mib >= RESIDENT_MIN_SPARE_MIB
    budget = f"{fixed + compute_mib} of {usable} MiB usable VRAM at -c {ctx} -ub {size}"
    if keep_cache is not None:
        reason = f"cached, because {keep_cache} needs the MoE cache (estimate: {budget})"
    elif missing is not None:
        reason = f"cached, because the {missing} file was not found and its size is unknown"
    elif fits:
        lowered = f", with -ub lowered from {first} to make room" if size != first else ""
        reason = f"resident, all weights in VRAM: about {budget}, {spare_mib} MiB spare{lowered}"
    else:
        reason = (
            f"cached, not everything fits{'' if size == first else f' even with -ub {size}'}: about {budget}, and "
            f"{RESIDENT_MIN_SPARE_MIB} MiB must stay free. -c is unchanged"
        )
    return ResidencyPlan(
        resident=fits and keep_cache is None and missing is None,
        file_mib=file_mib, kv_mib=kv_mib, index_mib=index_mib, recurrent_mib=recurrent_mib,
        draft_mib=draft_mib, compute_mib=compute_mib, spare_mib=spare_mib, reason=reason, ubatch=size,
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


def _uses_wide_spec(profile: TierProfile, model_family: str, temp: float, spec_type: str | None) -> bool:
    """True for the exact n-gram plus MTP stack that greedy single-user NemoChonk uses by default."""
    return (
        profile.backend == "cuda" and model_family == "nemochonk" and profile.default_n_parallel == 1
        and temp == 0 and spec_type in (None, NEMOCHONK_WIDE_SPEC)
    )


def _nemochonk_prefill_env(*, blackwell: bool, disk_stream: bool, ampere: bool = True) -> dict[str, str]:
    """NemoChonk prefill settings. The engine reads them as exact "1"/"0" strings.

    ampere means compute capability 8.0 or later. An unknown one counts too, because the engine checks the GPU again.
    """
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
        # v2.3 kernels. An engine without them ignores these and keeps the v2.1 path above.
        "CHONK_GDP3_V3": "1" if ampere else "0",
        "CHONK_GDP_CONV_FUSE_V2": "1" if ampere else "0",
        "CHONK_SWEEP_SHARED_OVERLAP": "1" if ampere else "0",
        # The v2.1 engine was faster on Blackwell with this off. The 3-stage mxf8f6f4 kernel of v2.3 cuts expert time at
        # PP32K from 1,083 to 802 ms on an RTX 5090 (docs/receipts/v23_rc1_rtx5090_evidence.json, measured with
        # CHONK_SWEEP_FULL_TAIL=1).
        "CHONK_SM120A_MXFP4_TC": "1" if blackwell else "0",
        "CHONK_PREFILL_Q8_MXFP8_TC": "1" if blackwell else "0",
        "CHONK_GDP3_MMA_MODE": "bf16" if blackwell else "exact",
        # Opt-in only, see plan_sweep_opt_ins.
        "CHONK_SM120A_MXFP4_TC_FP4": "0",
        "CHONK_SWEEP_FULL_TAIL": "0",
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
    capabilities: FamilyCapabilities | None = None,
) -> dict[str, str]:
    caps = capabilities or model_capabilities(model_family)
    if profile.backend == "vulkan":
        return {
            "LLAMA_NEMOCHONK_GDP3": "0",
            "LLAMA_CHONK_MOE_PREFETCH": "0",
            "LLAMA_MMVQ_MXFP4_REUSE": "0",
        }

    # Keep generalized MoE prefetch ON only for live-verified families (nemochonk)
    # unless explicitly opted in via --experimental-prefetch.
    # Keep Sniper toggles OFF by default unless --experimental-sniper is set.
    prefetch_on = "1" if not ludicrous and (model_family == "nemochonk" or experimental_prefetch) else "0"
    sniper_on = "1" if experimental_sniper else "0"
    env: dict[str, str] = {
        "LLAMA_CHONK_MOE_PREFETCH": prefetch_on,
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
            "CHONK_MULTI_SHAPE_GF_CACHE": "1",
            "CHONK_ADAPTIVE_MTP_DP": "0",
            "CHONK_LM_HEAD_2BIT_SCREEN": "0",
            "CHONK_GDP3_V4": "0",
            "CHONK_GDP_OVERLAP_V2": "0",
        })
        major = _compute_cap_major(compute_cap)
        env.update(_nemochonk_prefill_env(
            blackwell=is_blackwell(compute_cap) and not exact_prefill, disk_stream=disk_stream,
            ampere=major is None or major >= 8))
        if has_draft and _uses_wide_spec(profile, model_family, temp, spec_type):
            eff_depth = _effective_spec_depth(profile, spec_depth)
            last_bucket = 30 if profile.moe_cache_borrow == 1 else 31
            env.update({
                "LLAMA_SPEC_WIDE_VERIFY": "1",
                "LLAMA_SPEC_NGRAM_EXACT": "1",
                "LLAMA_SPEC_NGRAM_SCOPE": "session",
                "LLAMA_SPEC_VERIFY_BUCKETS": f"1,2,4,8,16,24,{last_bucket}",
                "LLAMA_SPEC_MTP_BUCKETS": ",".join(str(i) for i in range(1, eff_depth + 1)),
            })

    if caps.wide_mxfp4:
        env["LLAMA_CHONK_WIDE_MXFP4"] = "1"
    if disk_stream:
        env["LLAMA_MOE_CACHE_WILLNEED"] = "1"
    if pin_experts:
        env["LLAMA_MOE_PIN_EXPERTS"] = "1"
    if has_draft and "draft-dflash2" in (spec_type or "").split(","):
        env["CHONK_DFLASH2_BELLMAN"] = "1"

    return env


def plan_opt_in_env(
    capabilities: FamilyCapabilities,
    profile: TierProfile,
    *,
    temp: float,
    spec_type: str | None,
    suffix_anchor: bool = False,
    phase_pure_waves: bool = False,
    hetero_moe: bool = False,
    compact_qsa: bool = False,
    cache_type_k_idx: str | None = None,
    has_mmproj: bool = False,
) -> tuple[dict[str, str], list[str]]:
    """Env and notes for the v2.3 opt-in flags. A flag that cannot apply to this launch sets nothing."""
    requested = [name for name, on in (
        ("--suffix-anchor", suffix_anchor), ("--phase-pure-waves", phase_pure_waves),
        ("--hetero-moe", hetero_moe), ("--compact-qsa", compact_qsa),
    ) if on]
    if not requested:
        return {}, []
    if profile.backend != "cuda":
        raise LaunchConfigError(f"{', '.join(requested)} needs --backend cuda")
    env: dict[str, str] = {}
    notes: list[str] = []
    slots = profile.default_n_parallel
    if suffix_anchor:
        if not capabilities.suffix_anchor:
            notes.append("warning: --suffix-anchor is only for Ornith, so it stays off for this model")
        elif slots != 1 or temp != 0:
            notes.append("warning: --suffix-anchor needs -np 1 and --temp 0, so it stays off")
        else:
            env.update({
                "CHONK_SUFFIX_EXTEND_MTP": "1", "CHONK_MTP_ADAPTIVE_N": "1", "CHONK_SUFFIX_ADAPTIVE_W": "1",
            })
            if "draft-mtp" not in (spec_type or "").split(","):
                notes.append("warning: --suffix-anchor extends MTP drafts, so it has no effect without an MTP --draft")
    if phase_pure_waves:
        env["CHONK_PHASE_PURE_WAVES"] = "1"
        if slots == 1:
            notes.append("warning: --phase-pure-waves separates prefill and decode of different users, so it has no effect at -np 1")
    if hetero_moe:
        if profile.resident_vram:
            notes.append(
                "warning: --hetero-moe is inactive: all weights are resident in VRAM, so there are no cold misses to "
                "run on the CPU. Add --force-cmoe to use the MoE cache."
            )
        else:
            # The engine ignores CHONK_HETERO_MOE unless the CPU cold-miss path and one of its kernels are on.
            env["CHONK_HETERO_MOE"] = "1"
            env["LLAMA_CHONK_CPU_COLD_MISS"] = "1"
            q8_1 = os.environ.get("LLAMA_CHONK_CPU_COLD_Q8_1") == "1"
            avx512 = os.environ.get("CHONK_A03_AVX512_COLD")
            if not q8_1 and not avx512:
                env["CHONK_A03_AVX512_COLD"] = "1"
            elif not q8_1 and avx512 != "1" and os.environ.get("LLAMA_CHONK_CPU_COLD_ALLOW_APPROX") != "1":
                notes.append(
                    f"warning: --hetero-moe: CHONK_A03_AVX512_COLD={avx512} from your environment keeps the CPU "
                    "cold-miss path off, so the flag has no effect. Unset it."
                )
            notes.append(
                "[chonk] --hetero-moe computes some cache misses on the CPU, so greedy output can differ from the "
                "GPU-only path."
            )
    if compact_qsa:
        if not capabilities.qsa_index:
            notes.append("warning: --compact-qsa is only for the sparse attention index of Qwen4, so it stays off for this model")
        elif slots != 1:
            notes.append("warning: --compact-qsa needs -np 1, so it stays off")
        elif has_mmproj:
            notes.append("warning: --compact-qsa does not support image input, so it stays off with --mmproj")
        elif cache_type_k_idx not in (None, "auto", "f16"):
            notes.append(f"warning: --compact-qsa stores F16 keys, so it stays off with -ctkidx {cache_type_k_idx}")
        else:
            env["CHONK_QSA_COMPACT"] = "1"
    if any(key in env for key in ("CHONK_PHASE_PURE_WAVES", "CHONK_HETERO_MOE", "CHONK_QSA_COMPACT")):
        notes.append("[chonk] --phase-pure-waves, --hetero-moe and --compact-qsa need a v2.3 engine. Older ones ignore them.")
    return env, notes


def plan_sweep_opt_ins(
    profile: TierProfile,
    *,
    model_family: str,
    compute_cap: str,
    disk_stream: bool,
    blackwell_fp4_prefill: bool = False,
    full_tail_sweep: bool = False,
) -> tuple[dict[str, str], list[str]]:
    """Env and notes for the opt-in flags of the single prefill sweep. A flag that cannot apply sets nothing."""
    requested = [name for name, on in (
        ("--blackwell-fp4-prefill", blackwell_fp4_prefill), ("--full-tail-sweep", full_tail_sweep),
    ) if on]
    if not requested:
        return {}, []
    names = " and ".join(requested)
    if profile.backend != "cuda":
        raise LaunchConfigError(f"{names} needs --backend cuda")
    if model_family != "nemochonk":
        return {}, [f"warning: {names} only works with NemoChonk, so it stays off for this model"]
    if disk_stream:
        return {}, [f"warning: {names} needs the single prefill sweep, which --disk-stream turns off, so it stays off"]
    env: dict[str, str] = {}
    notes: list[str] = []
    if blackwell_fp4_prefill:
        if is_blackwell(compute_cap):
            env.update({"CHONK_SM120A_MXFP4_TC": "1", "CHONK_SM120A_MXFP4_TC_FP4": "1"})
            notes.append(
                "[chonk] --blackwell-fp4-prefill is experimental: long prompts quantize expert activations to FP4 "
                "instead of FP8, so output can differ from the default."
            )
        elif _compute_cap_major(compute_cap) is None:
            notes.append(
                f"warning: --blackwell-fp4-prefill needs a Blackwell GPU (sm_120 or later), but the compute capability "
                f"is unknown ({compute_cap}), so it stays off in this plan"
            )
        else:
            notes.append(
                "warning: --blackwell-fp4-prefill needs a Blackwell GPU (sm_120 or later, RTX 50-series), but this one is "
                f"{normalize_sm_arch(compute_cap)}, so it stays off"
            )
    if full_tail_sweep:
        env["CHONK_SWEEP_FULL_TAIL"] = "1"
        notes.append(
            "[chonk] --full-tail-sweep skips the prompt checkpoint 4 tokens before the end of a swept prompt. The first "
            "answer starts sooner, but regenerating it or continuing the chat can process more of the prompt again."
        )
    if env and (profile.default_n_parallel > 1 or profile.resident_vram):
        why = "-np 1" if profile.default_n_parallel > 1 else "the MoE cache (--force-cmoe)"
        notes.append(f"warning: {names} has no effect here, because the single prefill sweep needs {why}")
    return env, notes


def pick_large_moe_memory(
    model_bytes: int | None, available_bytes: int | None, *, unknown: str = "auto",
) -> tuple[str, bool]:
    """(-lm mode, whether decode mostly reads from the disk) for GLM-5.4 and the other large MoE models.

    -lm none copies every expert into pinned RAM. -lm auto maps the file, and the engine pins at most half of the RAM in
    place. ``unknown`` is the mode when a size is not known. auto cannot run the host out of memory.
    """
    if model_bytes is None or available_bytes is None:
        return unknown, False
    return (
        "none" if model_bytes <= GLM_LOOP_PIN_MAX_RAM_SHARE * available_bytes else "auto",
        model_bytes > GLM_LOOP_NVME_MIN_RAM_SHARE * available_bytes,
    )


pick_glm_loop_memory = pick_large_moe_memory  # the name before other models used the same rule


def pick_hy_v4_flash_memory(
    pinned_bytes: int | None, available_bytes: int | None, *, unknown: str = "none",
) -> tuple[str, bool]:
    """(-lm mode, whether decode mostly reads from the disk) for Hy4.1-flash.

    Hy4.1-flash keeps its 33.19 GiB Engram shard lazy CPU_Mapped (0 B pinned RAM), so
    ``pinned_bytes`` excludes it. Leaving HY_V4_FLASH_PIN_RESERVE_BYTES free lets IQ2_M
    (44.94 GiB pinned) keep full in-graph -lm none on a 64 GB RAM host.
    """
    if pinned_bytes is None or available_bytes is None:
        return unknown, False
    fits_pinned = pinned_bytes + HY_V4_FLASH_PIN_RESERVE_BYTES <= available_bytes
    return (
        "none" if fits_pinned else "auto",
        pinned_bytes > GLM_LOOP_NVME_MIN_RAM_SHARE * available_bytes,
    )


def plan_nvme(
    mode: str, profile: TierProfile, *, stream: bool, pin_experts: bool = False, threads: int | None = None,
    queue_depth: int | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Env and notes for --nvme-direct-decode, --nvme-threads and --nvme-qd. ``stream`` is what auto follows.

    The engine needs LLAMA_MOE_CACHE_DIRECT_IO=1 and mapped experts for CHONK_NVME_DIRECT_DECODE=1 to have an effect.
    On Windows it reads through a completion port (CHONK_NVME_IOCP), which uses the queue depth instead of threads.
    """
    if mode not in NVME_DIRECT_DECODE_MODES:
        raise LaunchConfigError(f"unsupported --nvme-direct-decode '{mode}'; expected {'|'.join(NVME_DIRECT_DECODE_MODES)}")
    if threads is not None and not 1 <= threads <= NVME_THREADS_MAX:
        raise LaunchConfigError(f"--nvme-threads must be in 1..{NVME_THREADS_MAX}, got {threads}")
    if queue_depth is not None and not 1 <= queue_depth <= NVME_QD_MAX:
        raise LaunchConfigError(f"--nvme-qd must be in 1..{NVME_QD_MAX}, got {queue_depth}")
    requested = [name for name, on in (
        ("--nvme-direct-decode on", mode == "on"), ("--nvme-threads", threads is not None), ("--nvme-qd", queue_depth is not None),
    ) if on]
    if requested and profile.backend != "cuda":
        raise LaunchConfigError(f"{' and '.join(requested)} needs --backend cuda")
    if requested and (profile.resident_vram or pin_experts):
        why = "all weights are resident in VRAM" if profile.resident_vram else "--pin-experts keeps the experts in RAM"
        return {}, [f"warning: {' and '.join(requested)} has no effect, because {why}"]
    env: dict[str, str] = {}
    notes: list[str] = []
    if threads is not None:
        env["CHONK_NVME_THREADS"] = str(threads)
    if queue_depth is not None:
        env["CHONK_NVME_QD"] = str(queue_depth)
    direct_decode = False
    if mode == "off":
        env["CHONK_NVME_DIRECT_DECODE"] = "0"
    elif mode == "on":
        env.update({"LLAMA_MOE_CACHE_DIRECT_IO": "1", "CHONK_NVME_DIRECT_DECODE": "1"})
        direct_decode = True
    elif stream and os.environ.get("LLAMA_MOE_CACHE_DIRECT_IO", "").strip() != "0":
        # A value from the user's shell wins over auto. Without the reader, direct decode has no effect.
        env.update({
            key: "1" for key in ("LLAMA_MOE_CACHE_DIRECT_IO", "CHONK_NVME_DIRECT_DECODE") if not os.environ.get(key)
        })
        direct_decode = "CHONK_NVME_DIRECT_DECODE" in env or os.environ["CHONK_NVME_DIRECT_DECODE"].strip() == "1"
    if direct_decode:
        defaults = {**NVME_DECODE_DEFAULTS, **({"CHONK_NVME_IOCP": "1"} if profile.os_name == "windows" else {})}
        env.update({key: val for key, val in defaults.items() if key not in env and not os.environ.get(key)})
    iocp = profile.os_name == "windows" and (
        env.get("CHONK_NVME_IOCP") or os.environ.get("CHONK_NVME_IOCP", "").strip() or "0") != "0"
    if queue_depth is not None and not iocp:
        notes.append("warning: --nvme-qd has no effect here, because only the Windows completion port reader (CHONK_NVME_IOCP=1) uses it")
    if threads is not None and iocp:
        notes.append(
            "warning: --nvme-threads has no effect here, because the Windows completion port reader has no threads. "
            "Use --nvme-qd, or set CHONK_NVME_IOCP=0 to read with threads."
        )
    if env.get("CHONK_NVME_DIRECT_DECODE") == "1":
        notes.append("[chonk] decode reads missing experts from the disk with direct I/O. Needs a v2.3.0 engine, older ones ignore it.")
    return env, notes


def plan_pin_budget(gib: float | None, profile: TierProfile, load_mode: str) -> tuple[dict[str, str], list[str]]:
    """Env and notes for --pin-budget-gib. The engine only pins the experts of a file in place with -lm auto."""
    if gib is None:
        return {}, []
    if not math.isfinite(gib) or gib <= 0:
        raise LaunchConfigError(f"--pin-budget-gib must be > 0, got {gib}")
    if profile.backend != "cuda":
        raise LaunchConfigError("--pin-budget-gib needs --backend cuda")
    if profile.resident_vram:
        return {}, ["warning: --pin-budget-gib has no effect, because all weights are resident in VRAM"]
    notes = ["[chonk] --pin-budget-gib needs a v2.3.0 engine, older ones ignore it. The engine still leaves 4 GiB of RAM free."]
    if load_mode != "auto":
        notes = [f"warning: --pin-budget-gib has no effect with -lm {load_mode}, only with -lm auto"]
    return {"CHONK_PIN_BUDGET_GIB": f"{gib:g}"}, notes


def plan_v30_opt_ins(
    profile: TierProfile,
    *,
    temp: float,
    has_draft: bool,
    expert_set: Path | None = None,
    route_trace: Path | None = None,
    suffix_patterns: bool = False,
) -> tuple[dict[str, str], list[str]]:
    """Env and notes for --expert-set, --route-trace and --suffix-patterns. One that cannot apply sets nothing."""
    env: dict[str, str] = {}
    notes: list[str] = []
    cache_options = [name for name, path in (("--expert-set", expert_set), ("--route-trace", route_trace)) if path is not None]
    if cache_options and profile.backend != "cuda":
        raise LaunchConfigError(f"{' and '.join(cache_options)} needs --backend cuda")
    if cache_options and profile.resident_vram:
        notes.append(
            f"warning: {' and '.join(cache_options)} has no effect, because all weights are resident in VRAM. "
            "Add --force-cmoe to use the MoE cache."
        )
    else:
        if expert_set is not None:
            env["LLAMA_CHONK_EXPERT_SET"] = _target_path(expert_set, profile.os_name)
            if not Path(expert_set).is_file():
                notes.append(f"warning: --expert-set file not found: {expert_set}. The engine then starts with an empty MoE cache.")
        if route_trace is not None:
            env["CHONK_ROUTE_TRACE"] = _target_path(route_trace, profile.os_name)
            notes.append(
                "[chonk] --route-trace runs the expert lookup on the host, which is slower. Leave it off for speed "
                f"benchmarks. It overwrites {route_trace}. Read it with scripts/analyze_glm54_trace.py."
            )
    if suffix_patterns:
        if profile.default_n_parallel != 1 or temp != 0:
            notes.append("warning: --suffix-patterns needs -np 1 and --temp 0, so it stays off")
        elif not has_draft:
            notes.append("warning: --suffix-patterns extends MTP drafts, so it stays off without --draft")
        else:
            env["CHONK_SUFFIX_PATTERNS"] = "1"
    if env:
        notes.append("[chonk] --expert-set, --route-trace and --suffix-patterns need a v2.3.0 engine. Older ones ignore them.")
    return env, notes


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
    moe_cache_host_mib: int | None = None,
    jinja: bool = False,
    load_mode: str = "none",
    swa_full: bool = False,
    ludicrous: bool = False,
    chonk_fast: bool = False,
    no_warmup: bool = False,
    temp: float = 0.0,
    moe_cache_bias: float = 0.0,
    spec_type: str | None = None,
    cache_type_k_idx: str | None = None,
) -> list[str]:
    if not 0.0 <= moe_cache_bias <= MOE_CACHE_BIAS_MAX:
        raise LaunchConfigError(f"--moe-cache-bias must be in 0.0..{MOE_CACHE_BIAS_MAX:.2f}, got {moe_cache_bias}")
    if moe_cache_bias > 0 and not profile.use_cmoe:
        raise LaunchConfigError("--moe-cache-bias requires the CUDA MoE cache (not Vulkan or resident VRAM)")
    if chonk_fast and not profile.use_cmoe:
        raise LaunchConfigError("--chonk-fast requires the CUDA MoE cache (not Vulkan or resident VRAM)")
    if not math.isfinite(temp) or temp < 0:
        raise LaunchConfigError("--temp must be finite and non-negative")
    if cache_mib < 0:
        raise LaunchConfigError("--cache-mib must be non-negative")
    if cache_mib > 0 and not profile.use_cmoe:
        if profile.resident_vram:
            raise LaunchConfigError("--cache-mib requires --force-cmoe when all weights are resident in VRAM")
        raise LaunchConfigError("--cache-mib requires CUDA with -cmoe")
    if moe_cache_host_mib is not None:
        if moe_cache_host_mib < 0:
            raise LaunchConfigError(f"--moe-cache-host-mib must be non-negative, got {moe_cache_host_mib}")
        if not profile.use_cmoe:
            if profile.resident_vram:
                raise LaunchConfigError("--moe-cache-host-mib requires --force-cmoe when all weights are resident in VRAM")
            raise LaunchConfigError("--moe-cache-host-mib requires CUDA with -cmoe")
    if mmproj_on_demand and mmproj is None:
        raise LaunchConfigError("--mmproj-on-demand requires --mmproj")
    if no_mmproj_offload and mmproj is None:
        raise LaunchConfigError("--no-mmproj-offload requires --mmproj")
    if ludicrous and (profile.backend != "cuda" or profile.resident_vram):
        raise LaunchConfigError("--ludicrous requires CUDA with the in-graph MoE cache (not Vulkan or resident VRAM)")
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
    if cache_type_k_idx is not None:
        cmd.extend(["-ctkidx", cache_type_k_idx])
    if no_warmup:
        cmd.append("--no-warmup")

    if profile.backend == "vulkan":
        cmd.extend(["-ot", build_vulkan_ot_pattern(profile.vulkan_gpu_moe_layers)])
    else:
        if profile.use_cmoe:
            cmd.append("-cmoe")
        cmd.extend(["-lm", load_mode])
        if cache_mib > 0:
            cmd.extend(["--moe-cache-mib", str(cache_mib), "--moe-cache-cpu-share", "0.00"])
        elif profile.use_moe_cache_fit:
            cmd.extend(["--moe-cache-fit", "-fitt", str(profile.fitt_mib)])
        if moe_cache_host_mib is not None:
            cmd.extend(["--moe-cache-host-mib", str(moe_cache_host_mib)])
        if moe_cache_bias > 0:
            cmd.extend(["--moe-cache-bias", f"{moe_cache_bias:g}"])
        if chonk_fast:
            cmd.append("--chonk-fast")

    if swa_full:
        cmd.append("--swa-full")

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
        use_nemochonk_wide_spec = _uses_wide_spec(profile, model_family, temp, spec_type)
        if use_nemochonk_wide_spec:
            spec_type = NEMOCHONK_WIDE_SPEC
        elif spec_type is not None:
            pass
        elif model_family == "mixtral":
            spec_type = "draft-simple"
        else:
            spec_type = "draft-mtp"
        is_dfly21 = "draft-dfly21" in spec_type.split(",")
        raw_depth = (
            DFLY21_DEFAULT_SPEC_DEPTH
            if (spec_depth is None and is_dfly21 and profile.default_n_parallel == 1)
            else spec_depth
        )
        eff_depth = _effective_spec_depth(profile, raw_depth)
        if is_dfly21:
            eff_depth = min(eff_depth, DFLY21_MAX_SPEC_DEPTH)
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
    blocked = set(SPEC_ENV_VARS + PERF_ENV_VARS)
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
    if plan.env.get("LLAMA_MMVQ_MXFP4_REUSE", "0") != "0":
        raise LaunchConfigError("LLAMA_MMVQ_MXFP4_REUSE must stay '0'")

    for flag in REJECTED_CLI_FLAGS:
        if flag in plan.cmd:
            raise LaunchConfigError(f"rejected CLI flag {flag!r} must stay OFF")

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
        if "--chonk-fast" in plan.cmd:
            raise LaunchConfigError("Vulkan backend does not support --chonk-fast CUDA MoE routing")
        if "--moe-cache-host-mib" in plan.cmd:
            raise LaunchConfigError("Vulkan backend does not support --moe-cache-host-mib CUDA MoE caching")

    if plan.model_family == "glm-loop" and has_draft and "--swa-full" not in plan.cmd:
        raise LaunchConfigError("GLM-5.4 with speculation needs --swa-full, or a rejected draft can lose tokens of the window")

    if plan.profile.default_n_parallel > 1 and "--spec-rs-seq-max" in plan.cmd:
        raise LaunchConfigError("multi-user (-np > 1) must not emit --spec-rs-seq-max wide RS snapshot bloat")

    if plan.profile.resident_vram:
        if "-cmoe" in plan.cmd:
            raise LaunchConfigError("resident-VRAM mode must omit -cmoe")
        if "--moe-cache-fit" in plan.cmd:
            raise LaunchConfigError("resident-VRAM mode must omit --moe-cache-fit")
        if "--ludicrous" in plan.cmd:
            raise LaunchConfigError("resident-VRAM mode has no cold MoE misses for --ludicrous")
        if "--chonk-fast" in plan.cmd:
            raise LaunchConfigError("resident-VRAM mode has no MoE cache for --chonk-fast")
        if "--moe-cache-host-mib" in plan.cmd:
            raise LaunchConfigError("resident-VRAM mode must omit --moe-cache-host-mib")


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


def plan_sparse_down(
    mode: str, *, backend: str, activation: str, resident: bool = False, planned_env: dict[str, str] | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Env and notes for --sparse-down. The kernels skip exact zeros, which only ReLU^2 experts produce.

    ``planned_env`` holds what other flags already set, for example the cold-miss path of --hetero-moe.
    """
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
    if resident:
        return {}, [
            f"warning: --sparse-down {mode} ignored: it works in the MoE cache, which is off while all weights are "
            "resident in VRAM. Add --force-cmoe to use the MoE cache."
        ]
    child_env = {**os.environ, **(planned_env or {})}
    env: dict[str, str] = {}
    notes: list[str] = []
    if activation == "unknown":
        notes.append(
            f"warning: --sparse-down {mode}: could not tell whether this model uses ReLU^2 experts. "
            "Other activations gain nothing from it."
        )
    if mode in ("cpu", "both"):
        env["CHONK_CPU_SPARSE_DOWN"] = "1"
        missing = [k for k in ("LLAMA_CHONK_CPU_COLD_MISS", "CHONK_A03_AVX512_COLD") if child_env.get(k) != "1"]
        if missing:
            notes.append(
                f"warning: --sparse-down {mode}: the CPU kernel runs in the AVX-512 cold-miss path, which is off. "
                f"Set {' and '.join(f'{k}=1' for k in missing)}, or the engine stays on the dense path."
            )
        if child_env.get("LLAMA_CHONK_CPU_COLD_Q8_1") == "1":
            notes.append(
                f"warning: --sparse-down {mode}: LLAMA_CHONK_CPU_COLD_Q8_1=1 turns off the FP32 cold path that the CPU "
                "kernel needs, so the engine stays dense. Unset it."
            )
        notes.append("[chonk] --sparse-down cpu needs MXFP4 experts; with other quants the engine stays dense.")
    if mode in ("gpu", "both"):
        env["CHONK_GPU_SPARSE_DOWN"] = "1"
        notes.append(
            "[chonk] --sparse-down gpu works with MoE prefetch from the v2.3 engine on. A v2.2 engine stays dense while "
            "prefetch is on, older ones ignore the flag. The server log says whether it is active."
        )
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
    moe_cache_host_mib: int | None = None,
    cache_ram_mib: int | None = None,
    vulkan_gpu_moe_layers: int | None = None,
    force_cmoe: bool = False,
    experimental_prefetch: bool = False,
    experimental_sniper: bool = False,
    disk_stream: bool = False,
    pin_experts: bool = False,
    ludicrous: bool = False,
    chonk_fast: bool = False,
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
    spec_type: str | None = None,
    cache_type_k_idx: str | None = None,
    suffix_anchor: bool = False,
    phase_pure_waves: bool = False,
    hetero_moe: bool = False,
    compact_qsa: bool = False,
    blackwell_fp4_prefill: bool = False,
    full_tail_sweep: bool = False,
    expert_set: Path | None = None,
    route_trace: Path | None = None,
    nvme_direct_decode: str = "auto",
    nvme_threads: int | None = None,
    nvme_qd: int | None = None,
    pin_budget_gib: float | None = None,
    suffix_patterns: bool = False,
    force_draft: bool = False,
    force_host_tier: bool = False,
    quant_tag: str = "",
) -> LaunchPlan:
    os_name = detect_os(os_override)
    eff_backend = backend.strip().lower()
    if preset is not None and preset not in PRESETS:
        raise LaunchConfigError(f"unsupported --preset '{preset}'; expected {'|'.join(PRESETS)}")
    if preset == "quality" and (ludicrous or moe_cache_bias > 0):
        raise LaunchConfigError("--preset quality is exact; drop --ludicrous and --moe-cache-bias")
    if preset == "quality" and chonk_fast:
        raise LaunchConfigError("--preset quality is exact; drop --chonk-fast")
    if preset == "quality" and blackwell_fp4_prefill:
        raise LaunchConfigError("--preset quality is exact; drop --blackwell-fp4-prefill")
    if preset == "low-ram" and eff_backend != "cuda":
        raise LaunchConfigError("--preset low-ram streams experts through the CUDA MoE cache; use --backend cuda")
    if disk_stream and pin_experts:
        raise LaunchConfigError("--disk-stream and --pin-experts are two modes; pass one of them")
    if (disk_stream or pin_experts) and eff_backend != "cuda":
        raise LaunchConfigError("--disk-stream and --pin-experts need the CUDA MoE cache; use --backend cuda")
    if spec_type is not None:
        spec_type = normalize_spec_type(spec_type)
        if draft is None:
            raise LaunchConfigError("--spec-type requires --draft")
    if cache_type_k_idx is not None and cache_type_k_idx not in KV_INDEX_TYPES:
        raise LaunchConfigError(
            f"unsupported --cache-type-k-idx '{cache_type_k_idx}'; expected {'|'.join(KV_INDEX_TYPES)}")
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
    known = variant or detect_model_variant(model, model_family)
    capabilities = model_capabilities(eff_family, known)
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
    if (
        eff_family == "glm-loop" and eff_backend == "cuda" and ubatch is None
        and gpu.vram_mib <= GLM_LOOP_SMALL_VRAM_GIB * 1024
    ):
        size = min(profile.default_ubatch, GLM_LOOP_SMALL_VRAM_UBATCH)
        profile = replace(profile, default_ubatch=size, default_batch=GLM_LOOP_SMALL_VRAM_UBATCH)
        notes.append(
            f"[chonk] -ub {size}: GLM-5.4 on a GPU with up to {GLM_LOOP_SMALL_VRAM_GIB} GB keeps its compute buffer small, "
            "which leaves more VRAM for experts. Pass -ub to change it."
        )
    glm_small_ctx = (
        eff_family == "glm-loop" and eff_backend == "cuda" and ctx is None and preset != "long-ctx"
        and gpu.vram_mib <= GLM_LOOP_SMALL_VRAM_GIB * 1024
    )
    if glm_small_ctx:
        # -np slots share -c and each needs at least 512 tokens.
        size = max(min(profile.default_ctx, GLM_LOOP_SMALL_VRAM_CTX), profile.default_n_parallel * 512)
        profile = replace(profile, default_ctx=size)
        notes.append(
            f"[chonk] -c {size}: GLM-5.4 on a GPU with up to {GLM_LOOP_SMALL_VRAM_GIB} GB keeps its KV cache small, "
            "which leaves more VRAM for experts. Pass -c to change it."
        )
    use_dfly21 = False
    if draft is not None:
        draft_layout = read_gguf_layout(draft)
        dflash = detect_dflash_header(draft_layout)
        dfly21 = is_dfly21_draft(draft, layout=draft_layout)
        if spec_type is None and dfly21:
            spec_type = "draft-dfly21"
        elif spec_type is None and dflash is not None:
            spec_type = dflash[0]
        elif spec_type is None and preset is not None:
            spec_type = detect_draft_type(draft)
            if spec_type is None and variant is not None and not variant.has_mtp:
                spec_type = "draft-simple"
            if spec_type == "draft-mtp" and eff_family == "nemochonk":
                spec_type = None  # the NemoChonk default, which adds n-gram drafts for a single greedy user
            if spec_type == "draft-dflash2" and spec_depth is None:
                spec_depth = 4
        use_dfly21 = "draft-dfly21" in (spec_type or "").split(",")
        if use_dfly21:
            if spec_depth is None and profile.default_n_parallel == 1:
                spec_depth = DFLY21_DEFAULT_SPEC_DEPTH
            elif spec_depth is not None and spec_depth > DFLY21_MAX_SPEC_DEPTH:
                notes.append(
                    f"[chonk] draft-dfly21: clamped --spec-draft-n-max from {spec_depth} to {DFLY21_MAX_SPEC_DEPTH}"
                )
                spec_depth = DFLY21_MAX_SPEC_DEPTH
        elif (
            spec_depth is None and dflash is not None and dflash[1] is not None
            and dflash[0] in (spec_type or "").split(",") and profile.default_n_parallel == 1
        ):
            # One block holds the last accepted token plus block_size - 1 drafted ones.
            spec_depth = dflash[1] - 1
    if preset is not None:
        if ctx is None:
            ctx = profile.default_ctx if glm_small_ctx else preset_ctx(preset, profile, variant, identity.context_length)
        notes.append(f"[chonk] preset {preset}: {variant.name if variant else eff_family} on {profile.tier}, -c {ctx}")
        if variant is None:
            notes.append(
                "[chonk] preset: model not recognized, using safe defaults for its family. "
                "Pass --model-family to pick a tuned model."
            )
        if profile.tier in ("8GB", "10GB"):
            notes.append(f"[chonk] preset: {profile.tier} settings are estimates, not measured. Lower -c or -ub if VRAM runs out.")
    eff_ctx = profile.default_ctx if ctx is None else int(ctx)
    cache_options = {
        "--force-cmoe": force_cmoe,
        "--disk-stream": disk_stream,
        "--pin-experts": pin_experts,
        "--ludicrous": ludicrous,
        "--chonk-fast": chonk_fast,
        "--cache-mib": cache_mib > 0,
        "--moe-cache-host-mib": moe_cache_host_mib is not None,
        "--moe-cache-bias": moe_cache_bias > 0,
    }
    snapshots = 0
    if draft is not None:
        snapshots = _effective_spec_depth(profile, spec_depth)
        if _uses_wide_spec(profile, eff_family, temp, spec_type):
            snapshots = 31
    gguf_arch = read_gguf_architecture(model)
    large_moe = is_large_nvme_moe(eff_family, known, gguf_arch)
    hy_v4_flash = _is_hy_v4_flash(known, gguf_arch)
    if draft is not None:
        wide_quant = is_four_bit_or_wider_moe(model, quant_tag=quant_tag)
        _, draft_guard_note = should_suppress_auto_draft(
            vram_gib=gpu.vram_mib / 1024.0,
            large_moe=large_moe,
            wide_quant=wide_quant,
            explicit_draft=True,
            force_draft=force_draft,
            kld_verified_coprune=False,
        )
        if draft_guard_note:
            notes.append(draft_guard_note)
    residency = plan_residency(
        model=model,
        profile=profile,
        vram_mib=gpu.vram_mib,
        ctx=eff_ctx,
        ubatch=ubatch,
        draft=draft,
        mmproj=None if no_mmproj_offload else mmproj,
        snapshots=snapshots,
        cache_type_k_idx=cache_type_k_idx,
        # The 96GB tier is resident without a budget, so there these options keep their own error messages.
        keep_cache=None if profile.resident_vram else next((name for name, on in cache_options.items() if on), None),
    )
    if residency is not None and residency.resident:
        profile = replace(
            profile, resident_vram=True, use_cmoe=False, use_moe_cache_fit=False,
            moe_cache_borrow=0, selective_prefill_stream=0,
        )
        ubatch = residency.ubatch
    elif profile.resident_vram and (residency is not None or large_moe):
        # The large models are only resident when the budget above proves that they fit.
        profile = replace(
            profile, resident_vram=False, use_cmoe=True, use_moe_cache_fit=True,
            moe_cache_borrow=1, selective_prefill_stream=1,
        )
    if use_dfly21 and eff_backend == "cuda" and profile.use_moe_cache_fit:
        dfly_headroom = dfly21_vram_headroom_mib(draft)
        profile = replace(profile, fitt_mib=profile.fitt_mib + dfly_headroom)
        if cache_mib == 0:
            gib_label = f"{dfly_headroom / 1024:.2f}".rstrip("0").rstrip(".")
            notes.append(
                f"[chonk] draft-dfly21: reserved +{dfly_headroom} MiB (~{gib_label} GiB) VRAM headroom "
                f"for the 0.85B drafter (-fitt {profile.fitt_mib})"
            )
    auto_load_mode, nvme_stream = "none", False
    if eff_backend == "cuda" and not pin_experts:
        if eff_family == "glm-loop":
            auto_load_mode, nvme_stream = pick_large_moe_memory(model_file_bytes(model), available_ram_bytes)
        elif hy_v4_flash and profile.use_cmoe and not disk_stream and preset != "low-ram":
            pinned = hy_v4_flash_pinned_bytes(model)
            auto_load_mode, nvme_stream = pick_hy_v4_flash_memory(pinned, available_ram_bytes, unknown="none")
            if (
                auto_load_mode == "none" and pinned is not None and available_ram_bytes is not None
                and ((model_file_bytes(model) or 0) > pinned or (read_gguf_host_table_bytes(model) or 0) > 0)
            ):
                notes.append(
                    f"[chonk] Hy4.1-flash: excluding lazy Engram shard (per_layer_token_embd, CPU_Mapped) "
                    f"from pinned RAM sizing ({pinned / GIB:.2f} GiB pinned vs {available_ram_bytes / GIB:.1f} GiB free); "
                    "keeping -lm none"
                )
        elif large_moe and profile.use_cmoe and not disk_stream and preset != "low-ram":
            # Other models keep -lm none when a size is unknown. Disk streaming keeps its own way to read.
            auto_load_mode, nvme_stream = pick_large_moe_memory(
                model_file_bytes(model), available_ram_bytes, unknown="none")
    if preset is not None:
        if not (disk_stream or pin_experts) and profile.use_cmoe:
            if preset == "low-ram":
                disk_stream = True
            elif eff_family != "glm-loop" and auto_load_mode != "auto":
                mode = pick_low_ram_mode(profile, model=model, draft=draft, available_bytes=available_ram_bytes)
                disk_stream = mode == "disk-stream"
                pin_experts = mode == "pin-experts"
                if mode:
                    notes.append(f"[chonk] preset {preset}: not enough free RAM for the whole model, using --{mode}")
        elif preset == "low-ram" and not profile.use_cmoe:
            notes.append("[chonk] preset low-ram: all weights are in VRAM, so nothing is streamed from disk")
        if (
            mmproj is not None and not mmproj_on_demand and not no_mmproj_offload
            and profile.tier in ("8GB", "10GB", "12GB")
        ):
            notes.append(
                f"[chonk] hint: add --mmproj-on-demand on a {profile.tier} GPU to free the vision projector's VRAM between images"
            )
    if (disk_stream or pin_experts) and not profile.use_cmoe:
        raise LaunchConfigError(
            "--disk-stream and --pin-experts need experts in host RAM; add --force-cmoe when all weights are resident in VRAM"
        )
    nvme_env, nvme_notes = plan_nvme(
        nvme_direct_decode, profile, stream=nvme_stream, pin_experts=pin_experts, threads=nvme_threads,
        queue_depth=nvme_qd)
    load_mode = "mmap" if disk_stream or pin_experts else auto_load_mode
    if load_mode == "none" and nvme_env.get("CHONK_NVME_DIRECT_DECODE") == "1":
        load_mode = "auto"  # direct I/O only reads experts of a mapped file
    if moe_cache_host_mib is not None and moe_cache_host_mib < 0:
        raise LaunchConfigError(f"--moe-cache-host-mib must be non-negative, got {moe_cache_host_mib}")
    nvme_direct_active = (
        nvme_env.get("CHONK_NVME_DIRECT_DECODE") == "1"
        or (
            nvme_direct_decode != "off"
            and os.environ.get("CHONK_NVME_DIRECT_DECODE", "").strip() == "1"
            and os.environ.get("LLAMA_MOE_CACHE_DIRECT_IO", "").strip() != "0"
        )
    )
    suppress_host_tier, host_tier_warn = should_suppress_windows_mmap_host_tier(
        os_name=os_name,
        load_mode=load_mode,
        moe_cache_host_mib=moe_cache_host_mib,
        nvme_direct_decode_active=nvme_direct_active,
        force_host_tier=force_host_tier,
    )
    eff_moe_cache_host_mib = None if suppress_host_tier else moe_cache_host_mib
    if host_tier_warn:
        notes.append(host_tier_warn)
    pin_env, pin_notes = plan_pin_budget(pin_budget_gib, profile, load_mode)
    if load_mode == "auto":
        notes.append("[chonk] -lm auto: the model file is mapped, so its experts do not have to fit in RAM")
    swa_full = eff_family == "glm-loop" and draft is not None
    if swa_full:
        notes.append(
            "[chonk] --swa-full: GLM-5.4 with a draft keeps the whole window cache, so a rejected draft cannot change the "
            "output. It uses more VRAM."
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
        capabilities=capabilities,
    )
    if experimental_prefetch and profile.resident_vram:
        notes.append(
            "warning: --experimental-prefetch has no effect while all weights are resident in VRAM. "
            "Add --force-cmoe to use the MoE cache."
        )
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
        moe_cache_host_mib=eff_moe_cache_host_mib,
        jinja=jinja,
        load_mode=load_mode,
        swa_full=swa_full,
        ludicrous=ludicrous,
        chonk_fast=chonk_fast,
        no_warmup=no_warmup,
        temp=temp,
        moe_cache_bias=moe_cache_bias,
        spec_type=spec_type,
        cache_type_k_idx=cache_type_k_idx,
    )
    opt_in_env, opt_in_notes = plan_opt_in_env(
        capabilities,
        profile,
        temp=temp,
        spec_type=cmd[cmd.index("--spec-type") + 1] if draft is not None else None,
        suffix_anchor=suffix_anchor,
        phase_pure_waves=phase_pure_waves,
        hetero_moe=hetero_moe,
        compact_qsa=compact_qsa,
        cache_type_k_idx=cache_type_k_idx,
        has_mmproj=mmproj is not None,
    )
    sparse_env, sparse_notes = plan_sparse_down(
        sparse_down, backend=eff_backend, activation=detect_ffn_activation(eff_family, variant, identity),
        resident=profile.resident_vram, planned_env=opt_in_env)
    env.update(sparse_env)
    notes.extend(sparse_notes)
    env.update(opt_in_env)
    notes.extend(opt_in_notes)
    sweep_env, sweep_notes = plan_sweep_opt_ins(
        profile, model_family=eff_family, compute_cap=gpu.compute_cap, disk_stream=disk_stream,
        blackwell_fp4_prefill=blackwell_fp4_prefill, full_tail_sweep=full_tail_sweep)
    env.update(sweep_env)
    notes.extend(sweep_notes)
    v30_env, v30_notes = plan_v30_opt_ins(
        profile, temp=temp, has_draft=draft is not None, expert_set=expert_set, route_trace=route_trace,
        suffix_patterns=suffix_patterns)
    env.update({**nvme_env, **pin_env, **v30_env})
    notes.extend([*nvme_notes, *pin_notes, *v30_notes])
    cpu_share = os.environ.get("LLAMA_ARG_MOE_CACHE_CPU_SHARE")
    if (
        "CHONK_HETERO_MOE" in opt_in_env and cpu_share not in (None, "", "0", "0.0", "0.00")
        # Both of these make the share 0 for the server.
        and "--moe-cache-cpu-share" not in cmd and not _has_speculation(cmd, dict(os.environ))
    ):
        notes.append(
            f"warning: --hetero-moe has no effect with LLAMA_ARG_MOE_CACHE_CPU_SHARE={cpu_share} from your environment. Unset it."
        )
    if cache_type_k_idx is not None:
        notes.append("[chonk] -ctkidx needs a v2.3 engine. Older ones stop with an unknown argument error.")
    slots = profile.default_n_parallel
    if slots > 32:
        notes.append(
            f"[chonk] -np {slots}: {eff_ctx // slots} tokens of context for each slot (-c {eff_ctx}). "
            "Raise -c if requests need more."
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
    if chonk_fast:
        notes.append(
            "[chonk] NON-EXACT opt-in: --chonk-fast enables approximate fast MoE routing, "
            "so output can differ from exact routing. Needs a v2.4.0 engine."
        )
        if hy_v4_flash:
            notes.append(
                "[chonk] Hy4.1-flash keeps --chonk-fast routing fail-closed on its unverified router "
                "unless CHONK_FAST_ALLOW_UNVERIFIED_ROUTER=1 is also set."
            )
    if eff_moe_cache_host_mib is not None:
        notes.append(
            f"[chonk] --moe-cache-host-mib {eff_moe_cache_host_mib}: dynamic host-RAM expert cache budget "
            "(for >RAM models like GLM-5.4 or Hy4.1-flash). Needs a v2.4.0 engine."
        )
    rejected_off = {k: "OFF" for k in REJECTED_CLI_FLAGS}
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
        residency=residency,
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
    if plan.residency is not None:
        payload["residency"] = asdict(plan.residency)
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
    client: str, *, host: str, port: int, model: Path | None, os_name: str, slot_ctx: int | None = None,
) -> dict[str, str]:
    """Connection settings for one client, plus the same settings as pasteable text.

    ``slot_ctx`` is the context of one slot (-c divided by -np), or None when it is not known.
    """
    if client not in CLIENTS:
        raise LaunchConfigError(f"unsupported --print-client-config '{client}'; expected {'|'.join(CLIENTS)}")
    root = client_base_url(host, port)
    api_url = f"{root}/v1"
    # llama-server accepts any model name, so a short id is enough.
    stem = re.sub(r"\.gguf$", "", _basename(model), flags=re.IGNORECASE) if model is not None else ""
    model_id = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-") or "chonk"
    key = "chonk"

    def env_lines(env: dict[str, str]) -> str:
        if os_name == "windows":
            return "\n".join(f"$env:{k} = '{v}'" for k, v in env.items())
        return "\n".join(f"export {k}={shlex.quote(v)}" for k, v in env.items())

    base_url = api_url
    if client == "claude-code":
        # Claude Code adds /v1/messages itself.
        base_url = root
        env = {
            "ANTHROPIC_BASE_URL": root,
            "ANTHROPIC_API_KEY": key,
            "ANTHROPIC_MODEL": model_id,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": model_id,
        }
        if slot_ctx is not None:
            env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = str(slot_ctx)
            note = "# CLAUDE_CODE_MAX_CONTEXT_TOKENS must match the server: -c divided by -np."
        else:
            note = (
                "# Also set CLAUDE_CODE_MAX_CONTEXT_TOKENS to the server's -c divided by -np.\n"
                "# Add -c to this command to have it printed here."
            )
        text = f"{env_lines(env)}\n{note}\nclaude"
    elif client == "cline":
        text = json.dumps({
            "API Provider": "OpenAI Compatible",
            "Base URL": api_url,
            "API Key": key,
            "Model ID": model_id,
        }, indent=2)
    elif client == "openwebui":
        # Each of these sends extra requests to the model after or during a chat.
        text = env_lines({
            "OPENAI_API_BASE_URL": api_url,
            "OPENAI_API_KEY": key,
            "ENABLE_TITLE_GENERATION": "False",
            "ENABLE_TAGS_GENERATION": "False",
            "ENABLE_FOLLOW_UP_GENERATION": "False",
            "ENABLE_AUTOCOMPLETE_GENERATION": "False",
        }) + "\nopen-webui serve"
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

    CUDA with -cmoe (every plan that is not resident) keeps the MoE expert tensors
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

    Resident mode puts all weights in VRAM, so only draft + overhead count.
    Returns None when the target file can't be stat'ed (llama-server will report
    the missing file itself).
    """
    target_bytes = model_file_bytes(model)
    if target_bytes is None:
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
    if experts_on_host and _is_hy_v4_flash_model(model):
        hy_pinned = hy_v4_flash_pinned_bytes(model)
        weights = target_bytes if hy_pinned is None else hy_pinned
    elif pin_experts and experts_on_host:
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
            target_bytes = model_file_bytes(model) or 0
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

    if plan.backend == "cuda" and plan.profile.tier == "24GB" and eff_ubatch > 512 and not plan.profile.resident_vram:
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
            "MXFP4/MXFP8/BF16 prefill defaults stay off (exact Q8_0 path used instead). Check that nvidia-smi works "
            "on RTX 50-series GPUs to auto-enable Blackwell prefill acceleration."
        )
    elif (
        plan.backend == "cuda" and plan.model_family == "nemochonk"
        and plan.gpu.compute_cap == COMPUTE_CAP_NOT_PROBED
    ):
        warnings.append(
            f"[chonk] GPU compute capability {COMPUTE_CAP_NOT_PROBED}. On an RTX 50-series GPU, a real launch "
            "also turns on MXFP4/MXFP8/BF16 prefill."
        )

    hinted = any("--mmproj-on-demand" in note for note in plan.notes)
    if mmproj is not None and not no_mmproj_offload and not hinted and not plan.profile.resident_vram and plan.profile.tier != "96GB":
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
    --disk-stream or -lm auto, which do not have to hold the experts in RAM.
    """
    if plan.env.get("LLAMA_MOE_CACHE_WILLNEED") == "1" or ("-lm", "auto") in zip(plan.cmd, plan.cmd[1:]):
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


COMMAND_HELP = """commands (optional, all flags above also work with them):
  run MODEL                 download the model if needed, then start it with --preset auto
  serve [MODEL | -m FILE]   same as run, also for a GGUF file that you already have
  doctor                    check Python, llama-server, GPU, driver, RAM and disk without using the GPU
  clients NAME              print settings for openwebui, cline, claude-code or openai

MODEL is nemochonk, nemo422b, qwen4, cascade3, ornith15, glm47flash, glm54, hy41flash, or a Hugging Face owner/repo.
Add :QUANT to pick a file, for example: run qwen4:Q6_K
"""
HF_URL = "https://huggingface.co"
_HF_FLAG_RE = re.compile(r"--?hf")
_HF_REPO_RE = re.compile(r"(\w[\w.-]*/\w[\w.-]*)(?::([\w.-]+))?", re.ASCII)
# Files next to a model that are not the model. A quant tag alone would match some of them.
_COMPANION_RE = re.compile(r"mmproj|imatrix|(^|/)(mtp-|dflash|dfly|draft|eagle3|adapters/|lora)|[-_.]draft[-_.]|[-_.]dfly", re.IGNORECASE)
_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})(?=\.gguf$)", re.IGNORECASE)


@dataclass(frozen=True)
class HubFile:
    name: str
    size: int | None = None
    sha256: str | None = None
    tag: str = ""
    env: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class ModelPack:
    alias: str
    repo: str
    files: tuple[HubFile, ...]  # the first one is the default; empty resolves from the Hub listing
    draft: HubFile | None = None
    host_table: HubFile | None = None  # replaces shard 2 and stays in RAM (--ple)
    default_quant: str = ""  # fallback quant when files is empty


# Sizes and SHA-256 values match the README tables. The host table hash comes from the Hub.
MODEL_PACKS: tuple[ModelPack, ...] = (
    ModelPack("nemochonk", "V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF", (
        HubFile("NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf", 53382838528,
                "e79d2191f53f239f8e136d73a755d0cec24f28c12bf636005b4f5465d9cd474a", "Q8_0-MXFP4"),
        HubFile("NemoChonk-Nano-95B-A7B-Preview-Q6_K-MXFP4.gguf", 52189010176,
                "f4a6c4bd3ba7295386db7d239c503aa6d2787b4f3acfbf7e5b8bb3540a64869f", "Q6_K-MXFP4"),
        HubFile("NemoChonk-Nano-95B-A7B-Q6K-F16p-DualBank-H128-IQ3_S-im256.gguf", 45505748960,
                "37dded6c3c280cd4ae6461f665302ca32cd73d32e1aff729c108a921927870e4", "DualBank-H128-IQ3_S-im256",
                (("CHONK_DUALBANK_ENABLE", "1"),)),
    ), draft=HubFile("mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf", 1928586464,
                     "62d56f8c3599cdc8299c33f05ce162053ca425027100b1edefb8ef8080f9069e")),
    ModelPack("qwen4", "V3sr/Qwen4-35B-A3B-chonk-GGUF", (
        HubFile("Qwen4-35B-A3B-Q5_K_M-F16p-00001-of-00002.gguf", 27540528480,
                "848531daae706062c9f9702ea60ad7a32aa3fe522ede7f1b967d3916ceaca0c8", "Q5_K_M-F16p"),
        HubFile("Qwen4-35B-A3B-Q6_K-F16p-00001-of-00002.gguf", 31180854624,
                "ee8a480c99c15436e63d2d91f39f3590f4337028fcd2f7e5a9768752024a5b3e", "Q6_K-F16p"),
    ), host_table=HubFile("Qwen4-35B-A3B-engram-Q8_0.gguf_file", 21760487616,
                          "0d6fdae2bf06db3dc0275cc307f147b2b4f74d0c1406f22713a6ee45ce4e31ec")),
    ModelPack("cascade3", "V3sr/Nemotron-Labs-Cascade-3-30B-A3B-chonk-GGUF", (
        HubFile("Nemotron-Labs-Cascade-3-30B-A3B-Q5_1-F16p.gguf", 26463002240,
                "8f1e88dc3696e861f63d9589e26e23d286a6e19f8d65b92fce31e29b35f805dd", "Q5_1-F16p"),
        HubFile("Nemotron-Labs-Cascade-3-30B-A3B-Q5_1-Q8_0-F16p.gguf", 31052816000,
                "2769eacd7e430524e23c2f74fd4e4c298dcaadd16b04a6e655e06e6b9d4e1cfc", "Q5_1-Q8_0-F16p"),
        HubFile("Nemotron-Labs-Cascade-3-30B-A3B-Q8_0.gguf", 35642629760,
                "9e574f19900816a380ce462e424e0f38d9c48f570c396abcde708d82e34133a6", "Q8_0"),
    )),
    ModelPack("ornith15", "V3sr/Ornith-1.5-35B-A3B-chonk-GGUF", (
        HubFile("Ornith-1.5-35B-A3B-Q4_K_M-Q8p.gguf", 23624382752,
                "298a253b6ed3672f808ea463bab088f95be8349964d692697a1dfffc8db65ae9", "Q4_K_M-Q8p"),
        HubFile("Ornith-1.5-35B-A3B-Q4_K_M-F16p.gguf", 26441709856,
                "95fbbee26ebffe2bb5b1d730b6c6e71dcb6c0e0fbefdab4f3779c583d7c0c3bc", "Q4_K_M-F16p"),
        HubFile("Ornith-1.5-35B-A3B-Q5_K_M-F16p.gguf", 28480141600,
                "4f3bd717988360f091a9aafdf71ec1a62503748ad9cba72d35b5ae1100f3748b", "Q5_K_M-F16p"),
        HubFile("Ornith-1.5-35B-A3B-Q6_K-F16p.gguf", 32116603168,
                "74733f63f79e7ada3c33e0e766c583ed9b477a6265e24a330463864e2e91c1aa", "Q6_K-F16p"),
    )),
    ModelPack("glm47flash", "V3sr/GLM-4.7-Flash-chonk-GGUF", (
        HubFile("GLM-4.7-Flash-Q8_0-BF16p.gguf", 33862223168,
                "3030f56370431ba5806c6d348fa9b70d0ce458ee827a42c0506c809f42ee2289", "Q8_0-BF16p"),
    )),
    ModelPack(
        "hy41flash",
        "V3sr/Hy4.1-flash-chonk-GGUF",
        (),
        draft=HubFile("Hy4.1-flash-DFly2.1-Q4_K_M.gguf"),
        default_quant="IQ2_M",
    ),
    ModelPack(
        "glm54",
        "V3sr/GLM-5.4-chonk-GGUF",
        (),
        default_quant="IQ2_XS",
    ),
    ModelPack(
        "nemo422b",
        "V3sr/NemoChonk-Flash-422B-A24B-chonk-GGUF",
        (),
        default_quant="IQ2_M",
    ),
)


def _gib(n_bytes: int | None) -> str:
    return "size unknown" if n_bytes is None else f"{n_bytes / GIB:.2f} GiB"


@dataclass(frozen=True)
class HubModel:
    """Files of one model on Hugging Face and where they go on this machine."""

    repo: str
    quant: str
    folder: Path
    files: tuple[HubFile, ...]  # the model itself, more than one when it is split
    draft: HubFile | None = None
    host_table: HubFile | None = None
    notes: tuple[str, ...] = ()

    def all_files(self) -> tuple[HubFile, ...]:
        return self.files + tuple(f for f in (self.host_table, self.draft) if f is not None)

    def path(self, file: HubFile) -> Path:
        return self.folder / file.name

    def url(self, file: HubFile) -> str:
        return f"{HF_URL}/{self.repo}/resolve/main/{urllib.request.quote(file.name)}"

    def finish_plan(self, plan: LaunchPlan) -> LaunchPlan:
        env, cmd = {**plan.env, **dict(self.files[0].env)}, list(plan.cmd)
        if self.host_table is not None:
            # README recipe for these files: the table stays in RAM, the input embeddings go to the GPU.
            env["CHONK_QWEN4_HOST_PLE"] = "1"
            device = "CUDA0" if plan.backend == "cuda" else "Vulkan0"
            cmd += ["--ple", _target_path(self.path(self.host_table), plan.os_name),
                    "-ot", f"per_layer_token_embd=CPU,token_embd.weight={device}"]
        return replace(plan, env=env, cmd=cmd)

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo": self.repo, "quant": self.quant, "folder": str(self.folder), "notes": list(self.notes),
            "files": [{"name": f.name, "url": self.url(f), "size": f.size, "sha256": f.sha256, "path": str(self.path(f))}
                      for f in self.all_files()],
        }

    def describe(self) -> str:
        files = self.all_files()
        known = sum(f.size or 0 for f in files)
        lines = [f"Model: {self.repo} ({self.quant})", f"Folder: {self.folder}",
                 f"Download plan: {len(files)} file(s), {_gib(known or None)}"]
        for f in files:
            lines += [f"  {self.url(f)}", f"    {_gib(f.size)}, sha256 {f.sha256 or 'unknown'}"]
        return "\n".join("# " + line for line in [*lines, *self.notes, "Launch command:"])


def unsupported_hf_flag(argv: list[str]) -> str | None:
    """Message for llama-server -hf options that the launcher does not have. Never repeats their values."""
    for token in argv:
        flag = token.partition("=")[0]
        if _HF_FLAG_RE.match(flag) and flag not in ("-hf", "-hfr", "--hf-repo"):
            return (
                "error: -hf OWNER/REPO:QUANT is the only Hugging Face option. Set HF_TOKEN for private repositories.\n"
                "For one exact file, download it first, then pass it:\n"
                "  hf download OWNER/REPO FILE.gguf --local-dir .\n"
                "  chonk -m FILE.gguf --preset auto"
            )
    return None


def _apply_command(p: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Turn the optional command words into the flags that the rest of the launcher uses."""
    command, *rest = args.words or [None]
    args.command, args.hub_spec = command, args.hf_repo
    if command is not None and command not in COMMANDS:
        p.error(f"unknown command '{command}'. Commands: {', '.join(COMMANDS)}. To start a model: chonk run {command}")
    if len(rest) > 1 or (rest and command == "doctor"):
        p.error(f"too many arguments for {command}: {' '.join(rest)}")
    if command == "clients":
        if args.model is not None or args.hf_repo is not None:
            p.error("clients does not take a model. Use: chonk run MODEL --print-client-config NAME")
        if not rest or rest[0] not in CLIENTS:
            p.error(f"clients needs one of: {', '.join(CLIENTS)}")
        args.print_client_config = rest[0]
        return
    if rest:
        if args.model is not None or args.hf_repo is not None:
            p.error(f"pass the model once: either {command} {rest[0]}, -m or -hf")
        if rest[0].lower().endswith(".gguf"):
            args.model = Path(rest[0])
        else:
            args.hub_spec = rest[0]
    if args.model is not None and args.hub_spec is not None:
        p.error("pass -m for a local file or -hf for a download, not both")
    if command in ("run", "serve"):
        if args.model is None and args.hub_spec is None:
            p.error(f"{command} needs a model: {', '.join(pack.alias for pack in MODEL_PACKS)}, OWNER/REPO:QUANT or a .gguf file")
    if args.preset is None and (command in ("run", "serve") or args.hub_spec is not None):
        args.preset = "auto"


def _models_dir(args: argparse.Namespace) -> Path:
    env = os.environ.get("CHONK_MODELS_DIR")
    root = Path(os.path.abspath((args.models_dir or (Path(env) if env else Path("~/.cache/chonk/models"))).expanduser()))
    if any((folder / ".chonk-install").exists() for folder in (root, *root.parents)):
        raise LaunchConfigError(f"{root} is inside the chonk install folder, which every update replaces. Pick another --models-dir.")
    return root


def _pick_pack_file(pack: ModelPack, quant: str) -> HubFile | None:
    """Exact tag first, then a tag that starts with the quant, then one that contains it."""
    want = quant.lower()
    tests = (lambda t: t == want, lambda t: t.startswith(want + "-"), lambda t: f"-{want}-" in f"-{t}-")
    return next((f for test in tests for f in pack.files if test(f.tag.lower())), None)


def resolve_hub_model(spec: str, args: argparse.Namespace, *, offline: bool) -> HubModel:
    """Find the files for an alias or OWNER/REPO, each with an optional :QUANT. Offline never uses the network."""
    aliases = {pack.alias: pack for pack in MODEL_PACKS}
    text = re.sub(r"^(https?://)?(huggingface\.co|hf\.co)/", "", spec.strip()).rstrip("/")
    name, _, quant = text.partition(":")
    pack = aliases.get(re.sub(r"[-_.]", "", name.lower())) if "/" not in name else None
    match = _HF_REPO_RE.fullmatch(f"{pack.repo}:{quant}" if pack and quant else pack.repo if pack else text)
    if match is None:
        raise LaunchConfigError(
            f"unknown model '{spec}'. Use {', '.join(aliases)}, or a Hugging Face repository such as OWNER/REPO:Q4_K_M")
    repo, quant = match.group(1), match.group(2) or ""
    pack = pack or next((p for p in MODEL_PACKS if p.repo.lower() == repo.lower()), None)
    repo = pack.repo if pack else repo
    folder = _models_dir(args).joinpath(*repo.split("/"))
    draft = pack.draft if pack and not args.no_draft and args.draft is None and (args.n_parallel or 1) <= 16 else None
    if pack and pack.files:
        known = _pick_pack_file(pack, quant) if quant else pack.files[0]
        if known is not None:
            return HubModel(repo, known.tag, folder, (known,), draft, pack.host_table)
    eff_quant = quant or (pack.default_quant if pack and pack.default_quant else "")
    if offline:
        stem = re.sub(r"(-chonk)?[-_.]GGUF$", "", repo.split("/")[1], flags=re.IGNORECASE)
        notes = ["Note: the file name is a guess, because this command does not use the network. A real run asks Hugging Face."]
        if pack and pack.files:
            tags = ", ".join(f.tag for f in pack.files)
            notes.insert(0, f"WARNING: {quant} is not in the list of files for this repository. Known: {tags}")
        guess = HubFile(f"{stem}-{eff_quant or 'Q4_K_M'}.gguf")
        return HubModel(repo, eff_quant or "Q4_K_M", folder, (guess,), draft, None, tuple(notes))
    listing = _hub_listing(repo)
    files, tag = _select_hub_files(repo, eff_quant, listing, split_ok=pack is not None and pack.host_table is not None)
    if draft is not None and draft.sha256 is None:
        by_name = {f.name: f for f in listing}
        draft = by_name.get(draft.name) or next(
            (f for f in listing if f.name.lower().endswith(".gguf") and is_dfly21_draft(f.name)),
            draft,
        )
    table = pack.host_table if pack and _SHARD_RE.search(files[0].name) and len(files) == 1 else None
    return HubModel(repo, tag, folder, files, draft, table)


def _select_hub_files(repo: str, quant: str, listing: list[HubFile], *, split_ok: bool) -> tuple[tuple[HubFile, ...], str]:
    """Pick one model from a repository listing. A model that is split into shards counts as one."""
    models: dict[str, list[HubFile]] = {}
    for f in sorted(listing, key=lambda f: f.name):
        if f.name.lower().endswith(".gguf") and not _COMPANION_RE.search(f.name):
            models.setdefault(_SHARD_RE.sub("", f.name), []).append(f)
    names = "\n  ".join(models) or "(no GGUF model files)"
    want = quant or ("" if len(models) == 1 else "Q4_K_M")
    hits = [n for n in models if re.search(rf"(^|[-_./]){re.escape(want)}([-_./]|$)", n, re.IGNORECASE)] if want else list(models)
    hits = [n for n in hits if len(n) == min(map(len, hits))]
    if len(hits) != 1:
        problem = "has more than one file" if hits else "has no file"
        raise LaunchConfigError(f"{repo} {problem} for '{want or 'GGUF'}'. Add :QUANT for one of these:\n  {names}")
    files = models[hits[0]]
    shard = _SHARD_RE.search(files[0].name)
    if shard and len(files) != int(shard.group(2)) and not split_ok:
        raise LaunchConfigError(f"{repo} has only {len(files)} of {int(shard.group(2))} parts of {hits[0]}")
    return tuple(files), want or "GGUF"


def _hub_request(url: str, headers: dict[str, str] | None = None) -> urllib.request.Request:
    req = urllib.request.Request(url, headers={"User-Agent": "chonk-launch", **(headers or {})})
    if os.environ.get("HF_TOKEN"):
        # Unredirected: the token must not follow the redirect to the file storage host.
        req.add_unredirected_header("Authorization", f"Bearer {os.environ['HF_TOKEN']}")
    return req


def _hub_http_error(repo: str, exc: urllib.error.HTTPError) -> LaunchConfigError:
    if exc.code in (401, 403, 404):
        return LaunchConfigError(f"Hugging Face has no public file here for {repo} (HTTP {exc.code}). Check the name, or set HF_TOKEN.")
    return LaunchConfigError(f"Hugging Face answered HTTP {exc.code} for {repo}. Try again later.")


def _hub_listing(repo: str) -> list[HubFile]:
    try:
        with urllib.request.urlopen(_hub_request(f"{HF_URL}/api/models/{repo}/tree/main?recursive=true"), timeout=30) as resp:
            entries = json.load(resp)
        files = [HubFile(e["path"], e.get("size"), (e.get("lfs") or {}).get("oid")) for e in entries if e.get("type") == "file"]
    except urllib.error.HTTPError as exc:
        raise _hub_http_error(repo, exc) from exc
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise LaunchConfigError(f"could not read the file list of {repo} from Hugging Face: {exc}") from exc
    # Names become local paths, so drop anything that could leave the model folder.
    return [f for f in files if re.fullmatch(r"\w[\w.+ -]*(/\w[\w.+ -]*)*", f.name, re.ASCII) and ".." not in f.name]


def free_host_ram(hub: HubModel | None) -> int | None:
    """Free RAM for the model, after the host table that some packs keep there."""
    free = read_mem_available_bytes()
    if free is None or hub is None or hub.host_table is None:
        return free
    return max(0, free - (hub.host_table.size or 0))


def _free_disk(folder: Path) -> int:
    return shutil.disk_usage(next(p for p in (folder, *folder.parents) if p.exists())).free


def preflight_download(hub: HubModel, plan: LaunchPlan) -> None:
    """Fail before a long download when the launch cannot work anyway."""
    if not Path(plan.cmd[0]).is_file():
        raise LaunchConfigError(f"server binary not found: {plan.cmd[0]} (pass --bin-dir, or run: chonk doctor)")
    need = 0
    for f in hub.all_files():
        have = next((p.stat().st_size for p in (hub.path(f), _part_path(hub.path(f))) if p.exists()), 0)
        need += max(0, (f.size or 0) - have)
    free = _free_disk(hub.folder)
    if need and free < need + GIB:
        raise LaunchConfigError(
            f"not enough disk space in {hub.folder}: the download needs {_gib(need)}, {_gib(free)} is free. Pass --models-dir.")


def _part_path(path: Path) -> Path:
    return path.with_name(path.name + ".part")


def _verify_file(path: Path, file: HubFile) -> None:
    """Raise if size or SHA-256 differ. A marker file saves reading an unchanged file again."""
    stat = path.stat()
    marker = path.with_name(path.name + ".verified")
    stamp = f"{file.sha256} {stat.st_size} {stat.st_mtime_ns}"
    if file.size is not None and stat.st_size != file.size:
        raise LaunchConfigError(f"{path} has {stat.st_size} bytes instead of {file.size}")
    if file.sha256 is None:
        print(f"[chonk] {path.name}: no published SHA-256, so the content was not verified", file=sys.stderr)
        return
    if marker.is_file() and marker.read_text(encoding="ascii", errors="replace") == stamp:
        return
    print(f"[chonk] checking SHA-256 of {path.name}", file=sys.stderr)
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(8 * _MIB):
            digest.update(chunk)
    if digest.hexdigest() != file.sha256:
        raise LaunchConfigError(f"SHA-256 mismatch for {path}: got {digest.hexdigest()}, expected {file.sha256}")
    marker.write_text(stamp, encoding="ascii")


def _fetch_with_urllib(hub: HubModel, file: HubFile, part: Path) -> None:
    """Download into a .part file. A later try, or a later run, continues where it stopped."""
    failures = 0
    while True:
        offset = part.stat().st_size if part.exists() else 0
        if file.size is not None and offset >= file.size:
            return
        try:
            req = _hub_request(hub.url(file), {"Range": f"bytes={offset}-"} if offset else None)
            with urllib.request.urlopen(req, timeout=60) as resp:
                if resp.status != 206:
                    offset = 0  # the server sent the whole file
                done, shown = offset, time.monotonic()
                with part.open("ab" if offset else "wb") as out:
                    while chunk := resp.read(_MIB):
                        out.write(chunk)
                        done += len(chunk)
                        failures = 0
                        if time.monotonic() - shown > 5:
                            shown = time.monotonic()
                            print(f"[chonk] {file.name}: {_gib(done)} of {_gib(file.size)}", file=sys.stderr)
            if file.size is None or done >= file.size:
                return
            problem: Exception = OSError("the connection closed early")
        except urllib.error.HTTPError as exc:
            if exc.code < 500 and exc.code != 429:
                raise _hub_http_error(hub.repo, exc) from exc
            problem = exc
        except (OSError, http.client.HTTPException) as exc:
            problem = exc
        failures += 1
        if failures >= 5:
            raise LaunchConfigError(f"download of {file.name} failed: {problem}. Run the same command again to continue.")
        time.sleep(2 ** failures)


def download_hub_model(hub: HubModel) -> None:
    """Fetch missing files and verify all of them. Nothing unverified gets its final name."""
    for file in hub.all_files():
        path, part = hub.path(file), _part_path(hub.path(file))
        if path.exists():
            try:
                _verify_file(path, file)
            except LaunchConfigError as exc:
                raise LaunchConfigError(f"{exc}. Delete the file and run the command again.") from exc
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[chonk] downloading {file.name} ({_gib(file.size)})", file=sys.stderr)
        fetched = path
        try:
            tool = None if part.exists() else shutil.which("hf") or shutil.which("huggingface-cli")
            if tool is not None:
                # The tool resumes on its own, in the .cache folder below staging.
                staging = hub.folder / ".incoming"
                ran = subprocess.run([tool, "download", hub.repo, file.name, "--local-dir", str(staging)],
                                     stdout=subprocess.DEVNULL, check=False)
                fetched = staging / file.name
                if ran.returncode != 0 or not fetched.is_file():
                    print("[chonk] the Hugging Face tool failed, downloading directly", file=sys.stderr)
                    tool = None
            if tool is None:
                fetched = part
                _fetch_with_urllib(hub, file, part)
        except KeyboardInterrupt:
            raise LaunchConfigError("download stopped. Run the same command again to continue.") from None
        try:
            _verify_file(fetched, file)
        except LaunchConfigError as exc:
            fetched.unlink()
            raise LaunchConfigError(f"{exc}. The bad download was deleted. Run the command again.") from exc
        os.replace(fetched, path)
        marker = fetched.with_name(fetched.name + ".verified")
        if marker.exists():
            os.replace(marker, path.with_name(path.name + ".verified"))


def find_bin_dir(bin_dir: Path, os_override: str) -> Path:
    """The default --bin-dir only fits a source build, so commands also look next to the launcher."""
    if bin_dir != Path("./build/bin"):
        return bin_dir
    here = Path(__file__).resolve().parent
    exe = "llama-server.exe" if detect_os(os_override) == "windows" else "llama-server"
    return next((d for d in (bin_dir, here / "bin", here / "build" / "bin") if (d / exe).is_file()), bin_dir)


def running_server_ctx(host: str, port: int) -> int | None:
    """Context of one slot of the server at host:port, or None when none answers."""
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"{client_base_url(host, port)}/props", timeout=1) as resp:
            ctx = json.load(resp)["default_generation_settings"]["n_ctx"]
        return int(ctx) if int(ctx) > 0 else None
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
        return None


def endpoint_banner(plan: LaunchPlan, args: argparse.Namespace) -> str:
    root = client_base_url(args.host, args.port)
    claude = build_client_config("claude-code", host=args.host, port=args.port, model=args.model, os_name=plan.os_name,
                                 slot_ctx=_slot_ctx(plan))
    return (
        "[chonk] endpoints, ready when the server reports that it is listening:\n"
        f"  OpenAI API:    {root}/v1\n"
        f"  Anthropic API: {root}\n"
        "[chonk] Claude Code, in a second terminal:\n" + claude["text"]
    )


def _probe(cmd: list[str]) -> str | None:
    """Output of a short read-only command, or None when it is missing or fails."""
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout.strip() or None if proc.returncode == 0 else None


def _has_vulkan_loader(os_name: str) -> bool:
    if os_name == "windows":
        return (Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32" / "vulkan-1.dll").is_file()
    return ctypes.util.find_library("vulkan") is not None


def run_doctor(args: argparse.Namespace) -> int:
    """Check this machine without starting the server or allocating anything on the GPU."""
    rows: list[tuple[str, str, str]] = []  # status, finding, fix

    def add(ok: bool, finding: str, fix: str = "", *, bad: str = "FAIL") -> None:
        rows.append(("ok" if ok else bad, finding, "" if ok else fix))

    os_name = detect_os(args.os_override)
    add(sys.version_info >= (3, 10) and sys.maxsize > 2 ** 32,
        f"Python {platform.python_version()} ({'64' if sys.maxsize > 2 ** 32 else '32'}-bit)", "Install 64-bit Python 3.10 or newer.")
    server = args.bin_dir / ("llama-server.exe" if os_name == "windows" else "llama-server")
    add(server.is_file(), f"llama-server: {server if server.is_file() else f'not found in {args.bin_dir}'}",
        "Install a release with scripts/install.sh or scripts/install.ps1, or pass --bin-dir with the folder of your build.")
    vulkan = _has_vulkan_loader(os_name)
    if args.backend == "vulkan":
        add(vulkan, f"Vulkan loader: {'found' if vulkan else 'not found'}",
            "Update the GPU driver." if os_name == "windows" else "Install the loader, for example: sudo apt install libvulkan1")
    else:
        out = _probe(["nvidia-smi", "--query-gpu=name,compute_cap,memory.total,driver_version", "--format=csv,noheader,nounits"])
        if out is None:
            add(False, "NVIDIA GPU: nvidia-smi is missing or found no GPU",
                "Install or update the NVIDIA driver (on WSL2, in Windows). Without an NVIDIA GPU use --backend vulkan.")
        for i, line in enumerate(out.splitlines() if out else []):
            driver = line.rsplit(",", 1)[-1].strip()
            try:
                gpu = parse_nvidia_smi_line(line)
                vram_gib = gpu.vram_mib / 1024.0
                add(vram_gib >= 7.5, f"GPU {i}: {gpu.name}, {vram_gib:.1f} GiB VRAM ({classify_vram_tier(vram_gib, small_tiers=True)} "
                    f"tier), compute {gpu.compute_cap}, driver {driver}", "8 GB of VRAM is the smallest size with settings.", bad="warn")
                if tuple(int(n) for n in gpu.compute_cap.split(".")) < (7, 5):
                    add(False, f"GPU {i}: compute capability {gpu.compute_cap} is older than the releases support",
                        "Use a GPU with 7.5 or newer, or build from source.")
            except (LaunchConfigError, ValueError):
                add(False, f"GPU {i}: could not read this nvidia-smi line: {line}", "Pass --vram-gib when you start a model.", bad="warn")
            if driver.split(".")[0].isdigit() and int(driver.split(".")[0]) < 525:
                add(False, f"driver {driver} is too old for CUDA 12", "Update the NVIDIA driver.")
    smallest = min((pack.files[0].size for pack in MODEL_PACKS if pack.files and pack.files[0].size), default=0)
    ram = read_mem_available_bytes()
    add(ram is None or ram >= smallest, f"free RAM: {_gib(ram)}",
        f"The smallest model pack is {_gib(smallest)}. --preset auto reads experts from disk when RAM is short, which is slower.", bad="warn")
    try:
        folder = _models_dir(args)
        disk = _free_disk(folder)
        add(disk >= smallest + GIB, f"free disk: {_gib(disk)} for {folder}",
            f"The smallest model pack is {_gib(smallest)}. Free some space or pass --models-dir.", bad="warn")
    except (LaunchConfigError, OSError) as exc:
        add(False, f"model folder: {exc}", "Pass --models-dir with a folder on a large drive.", bad="warn")
    nvcc = shutil.which("nvcc")
    rows.append(("info", f"CUDA toolkit: {nvcc or 'not found'} (only needed to build from source)", ""))
    if args.backend != "vulkan":
        rows.append(("info", f"Vulkan loader: {'found' if vulkan else 'not found'} (only needed for --backend vulkan)", ""))

    print("chonk doctor")
    for status, finding, fix in rows:
        print(f"  [{status:<4}] {finding}" + (f"\n         fix: {fix}" if fix else ""))
    failed = sum(status == "FAIL" for status, _, _ in rows)
    print(f"{failed} problem(s) to fix before a model can start." if failed else "Ready. Start a model with: chonk run nemochonk")
    return 1 if failed else 0


def _np_arg(value: str) -> int:
    try:
        slots = int(value)
    except ValueError:
        slots = 0
    if not 1 <= slots <= MAX_PARALLEL:
        raise argparse.ArgumentTypeError(f"must be a whole number in 1..{MAX_PARALLEL}, got {value}")
    return slots


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    hf_error = unsupported_hf_flag(sys.argv[1:] if argv is None else argv)
    if hf_error is not None:
        print(hf_error, file=sys.stderr)
        raise SystemExit(2)
    p = argparse.ArgumentParser(
        description="Cross-platform chonk.cpp launcher (Linux + Windows, 8GB-96GB CUDA & 12GB Vulkan).",
        epilog=COMMAND_HELP, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("words", nargs="*", metavar="COMMAND", help="Optional: run, serve, doctor or clients (see below)")
    p.add_argument("-hf", "-hfr", "--hf-repo", dest="hf_repo", default=None, metavar="REPO[:QUANT]",
                   help="Same as the run command: download a GGUF from Hugging Face if needed, then start it")
    p.add_argument("--models-dir", type=Path, default=None,
                   help="Folder for downloaded models (default: $CHONK_MODELS_DIR, else ~/.cache/chonk/models)")
    p.add_argument("--no-draft", action="store_true", help="With run or -hf: do not download or use the pack's draft model")
    p.add_argument(
        "--force-draft",
        action="store_true",
        help="Force auto-attaching a pack drafter even on <= 24 GB GPU + >= 4-bit large MoE",
    )
    p.add_argument("--bin-dir", type=Path, default=Path("./build/bin"), help="Directory containing llama-server binary")
    p.add_argument("-m", "--model", type=Path, default=None,
                   help="Path to target GGUF model (required, except with --print-client-config alone)")
    p.add_argument(
        "--preset", choices=PRESETS, default=None,
        help=(
            "Tune context, draft type and RAM mode for the detected model and GPU. auto: balanced; speed: context up to 8192; "
            "quality: exact prefill only; low-ram: read experts from disk; long-ctx: largest context for the tier. "
            "Explicit flags win. Default: off (tier defaults)"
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
        "-np", "--n-parallel", type=_np_arg, default=None,
        help=(
            f"Concurrent slots (1..{MAX_PARALLEL}; defaults to 8 on 96GB). The slots share -c. At -np 8, 16, or 32, "
            "chonk.cpp v2.0 auto-clamps RS snapshots (W=2 at -np 8, W=1 at -np 16/32) "
            "and coalesces MoE decode waves into one in-graph H2D union"
        ),
    )
    p.add_argument("-c", "--ctx", type=int, default=None, help="Context size override")
    p.add_argument("-ub", "--ubatch", type=int, default=None, help="Physical micro-batch size override (-ub). "
                   "Default: tier value, capped at 1024 from 128K context and 512 from 512K. 512 for GLM-5.4 on GPUs up to 24 GB")
    p.add_argument(
        "-t", "--threads", type=int, default=None,
        help="CPU threads for -t/-tb (default: physical cores available to this process)",
    )
    p.add_argument("--spec-type", default=None, metavar="TYPE",
                   help="Speculation type for --draft, or a comma-separated list. Default: from the draft's GGUF header, "
                   f"else the family default. One of: {', '.join(SPEC_TYPES)}")
    p.add_argument("--suffix-anchor", action="store_true",
                   help="Opt in to longer MTP drafts from repeated text (Ornith only, needs -np 1 and --temp 0). Default: off")
    p.add_argument("-ctkidx", "--cache-type-k-idx", choices=KV_INDEX_TYPES, default=None,
                   help="KV type of the sparse attention index, passed to llama-server. Needs a v2.3 engine. Default: engine default")
    p.add_argument("--phase-pure-waves", action="store_true",
                   help="Opt in to separate prefill and decode batches for multiple users. Needs a v2.3 engine. Default: off")
    p.add_argument("--hetero-moe", action="store_true",
                   help="Opt in to running some experts on the CPU when they are not in the VRAM cache. Turns on the CPU cold-miss "
                   "path, so output is not guaranteed bit-exact. Needs a v2.3 engine. Default: off")
    p.add_argument("--compact-qsa", action="store_true",
                   help="Opt in to a smaller sparse attention index (Qwen4 only, needs -np 1). Needs a v2.3 engine. Default: off")
    p.add_argument("--blackwell-fp4-prefill", action="store_true",
                   help="Experimental opt-in: FP4 instead of FP8 expert activations in long NemoChonk prefill. Needs an RTX 50-series "
                   "(sm_120 or later) GPU and a v2.3 engine. Output can differ from the default. Default: off")
    p.add_argument("--full-tail-sweep", action="store_true",
                   help="Opt in to sweeping the last 4 prompt tokens too, for the fastest single-turn NemoChonk prefill. Skips the "
                   "prompt checkpoint before them, so later turns can reuse less. Needs -np 1 and a v2.3 engine. Default: off")
    p.add_argument("--expert-set", type=Path, default=None, metavar="PATH",
                   help="File that ranks the experts of each layer (text or GGUF). The MoE cache starts with the first ones. Same "
                   "output. scripts/analyze_glm54_trace.py --emit-expert-set writes one. Needs a v2.3.0 engine")
    p.add_argument("--route-trace", type=Path, default=None, metavar="PATH",
                   help="Write the experts that the first 256 decoded tokens select to PATH. Runs the expert lookup on the host, so "
                   "leave it off for speed benchmarks. Needs a v2.3.0 engine")
    p.add_argument("--nvme-direct-decode", choices=NVME_DIRECT_DECODE_MODES, default="auto",
                   help="Read missing experts with direct I/O during decode. auto: on for GLM-5.4 and other large MoE models "
                   "(NemoChonk-Flash-422B, GLM-5.3-Flash, DeepSeek-V4.1-Flash, Hy4.1-flash, MiniMax-M3, Kimi-K3.1, Step-3.5, "
                   "Mistral-Large-4) when the model is over 1.2x the free RAM; on: also maps the model file (-lm auto); off: "
                   "sets CHONK_NVME_DIRECT_DECODE=0. Needs a v2.3.0 engine. Default: auto")
    p.add_argument("--nvme-threads", type=int, default=None, metavar="N",
                   help=f"Reader threads for direct I/O (1..{NVME_THREADS_MAX}). Needs a v2.3.0 engine. Default: engine default (8)")
    p.add_argument("--nvme-qd", type=int, default=None, metavar="N",
                   help=f"Direct I/O reads in flight with the Windows completion port reader (1..{NVME_QD_MAX}). Needs a v2.3.0 engine. "
                   f"Default: {NVME_DECODE_DEFAULTS['CHONK_NVME_QD']} with direct decode (bare engine default: 32)")
    p.add_argument("--pin-budget-gib", type=float, default=None, metavar="G",
                   help="Most host RAM in GiB that the engine may pin for experts with -lm auto. It still leaves 4 GiB free. Needs a "
                   "v2.3.0 engine. Default: half of the RAM minus 4 GiB")
    p.add_argument("--suffix-patterns", action="store_true",
                   help="Opt in to extending MTP drafts with repeated cycles and counted numbers (needs --draft, -np 1 and --temp 0). "
                   "Needs a v2.3.0 engine. Default: off")
    p.add_argument("--spec-depth", type=int, default=None,
                   help="Draft depth (default 2, 5 for DFly2.1 capped at 7, or block size - 1 for a DFlash draft. Capped at 2 for 2-10 slots and 1 for 11-16 slots. Omit --draft above 16 slots.)")
    p.add_argument("--cache-mib", type=int, default=0,
                   help="Fixed CUDA MoE cache in MiB (0 = automatic, a fixed size requires --force-cmoe on 96GB)")
    p.add_argument(
        "--moe-cache-host-mib", type=int, default=None, metavar="N",
        help=(
            "Dynamic host-RAM expert cache budget in MiB, passed to llama-server "
            "(for >RAM models like GLM-5.4 or Hy4.1-flash). Needs a v2.4.0 engine. Default: unset"
        ),
    )
    p.add_argument(
        "--force-host-tier",
        action="store_true",
        help=(
            "Force passing --moe-cache-host-mib even on Windows with -lm mmap "
            "(not recommended without --nvme-direct-decode)"
        ),
    )
    p.add_argument("--cache-ram", dest="cache_ram_mib", type=int, default=None, help="Prompt cache RAM in MiB")
    p.add_argument("--vulkan-gpu-moe-layers", type=int, default=None,
                   help="MoE layers kept on GPU under --backend vulkan (default: 3, or 0 with --preset on 8GB and 10GB)")
    p.add_argument("--force-cmoe", action="store_true", help="Always use -cmoe/--moe-cache-fit, even when all weights fit in VRAM")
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
        "--chonk-fast",
        action="store_true",
        help=(
            "NON-EXACT opt-in: enable approximate fast MoE routing in llama-server "
            "(passes --chonk-fast; output can differ from exact routing). Needs a v2.4.0 engine. Default: off"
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
            "gpu and both need a v2.3 engine to work with MoE prefetch, which NemoChonk turns on by default. Default: off"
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
    p.add_argument("--dry-run", action="store_true", help="Print the plan without looking at this machine's GPU or free RAM. It assumes 24 GB unless --vram-gib or --vram-tier is "
                   "passed. Use --print-cmd to plan for the local GPU")
    p.add_argument("--print-cmd", action="store_true", help="Detect the local GPU and free RAM, then print the command and env without starting the server")
    p.add_argument(
        "--print-client-config", choices=CLIENTS, default=None,
        help="Print settings that point a client at --host/--port, then exit without starting the server",
    )
    p.add_argument("--json", action="store_true", help="Emit JSON launch plan")
    p.add_argument("--json-out", type=Path, default=None, help="Write JSON launch plan to file")
    p.add_argument("--skip-ram-check", action="store_true", help="Launch even if free host RAM looks too small for the model")
    # Installed shims put --bin-dir before the command, so commands and flags can come in any order.
    args = p.parse_intermixed_args(argv)
    _apply_command(p, args)
    if args.command == "doctor":
        return args
    if args.no_draft and args.force_draft:
        p.error("--no-draft and --force-draft cannot be combined")
    if args.mmproj_on_demand and args.mmproj is None:
        p.error("--mmproj-on-demand requires --mmproj")
    if args.model is None and args.hub_spec is None and not _client_config_only(args):
        p.error("the following arguments are required: -m/--model")
    return args


def _client_config_only(args: argparse.Namespace) -> bool:
    """True when the client settings are the whole output, so no plan or GPU probe is needed."""
    wants_plan = args.dry_run or args.print_cmd or args.json or args.json_out is not None
    return args.print_client_config is not None and not wants_plan


def _plan_from_args(args: argparse.Namespace, hub: HubModel | None) -> LaunchPlan:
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
        moe_cache_host_mib=args.moe_cache_host_mib,
        cache_ram_mib=args.cache_ram_mib,
        vulkan_gpu_moe_layers=args.vulkan_gpu_moe_layers,
        force_cmoe=args.force_cmoe,
        experimental_prefetch=args.experimental_prefetch,
        experimental_sniper=args.experimental_sniper,
        disk_stream=args.disk_stream,
        pin_experts=args.pin_experts,
        ludicrous=args.ludicrous,
        chonk_fast=args.chonk_fast,
        no_warmup=args.no_warmup,
        jinja=args.jinja,
        temp=args.temp,
        host=args.host,
        port=args.port,
        dry_run=args.dry_run,
        preset=args.preset,
        moe_cache_bias=args.moe_cache_bias,
        sparse_down=args.sparse_down,
        # --print-cmd shows what a real launch would run here. Only --dry-run does not look at this machine.
        available_ram_bytes=free_host_ram(hub) if not args.dry_run and not args.skip_ram_check else None,
        spec_type=args.spec_type,
        cache_type_k_idx=args.cache_type_k_idx,
        suffix_anchor=args.suffix_anchor,
        phase_pure_waves=args.phase_pure_waves,
        hetero_moe=args.hetero_moe,
        compact_qsa=args.compact_qsa,
        blackwell_fp4_prefill=args.blackwell_fp4_prefill,
        full_tail_sweep=args.full_tail_sweep,
        expert_set=args.expert_set,
        route_trace=args.route_trace,
        nvme_direct_decode=args.nvme_direct_decode,
        nvme_threads=args.nvme_threads,
        nvme_qd=args.nvme_qd,
        pin_budget_gib=args.pin_budget_gib,
        suffix_patterns=args.suffix_patterns,
        force_draft=args.force_draft,
        force_host_tier=args.force_host_tier,
        quant_tag=hub.quant if hub is not None else "",
    )
    return plan if hub is None else hub.finish_plan(plan)


def _slot_ctx(plan: LaunchPlan) -> int | None:
    """Context of one slot, which is what a client can use."""
    total_ctx = int(plan.cmd[plan.cmd.index("-c") + 1])
    return total_ctx // plan.profile.default_n_parallel if total_ctx > 0 else None


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command in ("run", "serve", "doctor") or args.hub_spec is not None:
        args.bin_dir = find_bin_dir(args.bin_dir, args.os_override)
    if args.command == "doctor":
        return run_doctor(args)
    client_config: dict[str, str] | None = None
    hub: HubModel | None = None
    try:
        if args.print_client_config is not None:
            client_config = build_client_config(
                args.print_client_config, host=args.host, port=args.port, model=args.model,
                os_name=detect_os(args.os_override),
                slot_ctx=(
                    args.ctx // (args.n_parallel or 1) if args.ctx
                    else running_server_ctx(args.host, args.port) if args.command == "clients" else None
                ),
            )
            if _client_config_only(args):
                print(client_config["text"])
                return 0
        explicit_draft = args.draft is not None
        draft_guard_note: str | None = None
        plan_only = args.dry_run or args.print_cmd or client_config is not None
        if args.hub_spec is not None:
            hub = resolve_hub_model(args.hub_spec, args, offline=plan_only)
            args.model = hub.path(hub.files[0])
            if hub.draft is not None:
                args.draft = hub.path(hub.draft)
        if hub is not None and hub.draft is not None and not explicit_draft:
            mask = os.environ.get("CUDA_VISIBLE_DEVICES", "0") if args.gpu_index is None else str(args.gpu_index)
            probe_gpu = detect_gpu(
                backend=args.backend.strip().lower(),
                vram_gib=args.vram_gib,
                vram_tier=args.vram_tier,
                gpu_index=mask.split(",", 1)[0].strip(),
                dry_run=args.dry_run,
            )
            eff_family = detect_model_family(args.model, args.model_family)
            identity = read_gguf_identity(args.model)
            known = detect_model_variant(args.model, args.model_family, identity)
            if args.preset is not None and args.model_family.strip().lower() == "auto":
                if known is not None:
                    eff_family = known.family
                elif eff_family == "nemochonk":
                    eff_family = "generic"
            gguf_arch = identity.architecture or read_gguf_architecture(args.model)
            large_moe = is_large_nvme_moe(eff_family, known, gguf_arch)
            wide_quant = is_four_bit_or_wider_moe(args.model, quant_tag=hub.quant)
            suppress, guard_note = should_suppress_auto_draft(
                vram_gib=probe_gpu.vram_mib / 1024.0,
                large_moe=large_moe,
                wide_quant=wide_quant,
                explicit_draft=False,
                force_draft=args.force_draft,
                kld_verified_coprune=False,
            )
            if suppress:
                hub = replace(hub, draft=None)
                args.draft = None
                draft_guard_note = guard_note
        plan = _plan_from_args(args, hub)
        if draft_guard_note:
            plan = replace(plan, notes=(*plan.notes, draft_guard_note))
        if hub is not None and not plan_only:
            # The first plan caught bad flags and a missing GPU. Now the header can size the real one.
            preflight_download(hub, plan)
            download_hub_model(hub)
            plan = _plan_from_args(args, hub)
            if draft_guard_note:
                plan = replace(plan, notes=(*plan.notes, draft_guard_note))
        if client_config is not None:
            # The plan knows the final context, so the settings can name it.
            client_config = build_client_config(
                args.print_client_config, host=args.host, port=args.port, model=args.model, os_name=plan.os_name,
                slot_ctx=_slot_ctx(plan),
            )
    except LaunchConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if plan.gpu.source == "dry-run-default":
        print(
            "[chonk] --dry-run does not look at your GPU and assumes 24 GB of VRAM. Use --print-cmd to plan for the "
            "local GPU, or pass --vram-gib.",
            file=sys.stderr,
        )
    if plan.residency is not None:
        print(f"[chonk] residency: {plan.residency.reason}", file=sys.stderr)
    for note in plan.notes:
        print(note, file=sys.stderr)

    payload = plan_to_dict(plan)
    if client_config is not None:
        payload["client_config"] = client_config
    if hub is not None:
        payload["download"] = hub.to_dict()
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(payload, indent=2))
    elif args.dry_run or args.print_cmd:
        if hub is not None:
            print(hub.describe())  # comment lines, so the output can still be pasted into a shell
        print(format_shell_command(plan))
        if client_config is not None:
            print("\n" + client_config["text"])
    elif client_config is not None:
        print(client_config["text"])

    if (args.command in ("run", "serve") or hub is not None) and client_config is None and not args.json:
        print(endpoint_banner(plan, args), file=sys.stderr)

    if plan_only:
        return 0

    # Only a real launch is refused for lack of RAM. A printed plan is still useful.
    if not args.skip_ram_check:
        try:
            warning = check_host_ram(
                plan,
                model=args.model,
                draft=args.draft,
                mmproj=args.mmproj,
                no_mmproj_offload=args.no_mmproj_offload,
                available_bytes=free_host_ram(hub),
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
