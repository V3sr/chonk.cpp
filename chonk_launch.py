#!/usr/bin/env python3
"""Cross-platform launcher for chonk.cpp v2 (Linux & Windows, multi-GPU VRAM tiers).

Supports all 6 NVIDIA CUDA VRAM tiers (12GB, 16GB, 24GB, 32GB, 48GB, 96GB) plus
AMD 12GB Vulkan (`--backend vulkan`), auto-detecting OS (tighter Linux `-fitt` vs
Windows WDDM), GPU VRAM (`nvidia-smi` or `--vram-gib`), and MoE model family
(`nemochonk`, `qwen4-moe`, `deepseek-moe`, `mixtral`).

All rejected/drifting knobs (`--suffix-cache`, `v2_d1/d2/d3/e1/k1/k2`,
`LLAMA_MMVQ_MXFP4_REUSE=1`, `--moe-cache-cpu-share > 0` during drafting) are
kept strictly OFF and enforced by `validate_launch_plan`.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import platform
import re
import shlex
import subprocess
import sys
from typing import Any, Callable


MODEL_FAMILIES: tuple[str, ...] = (
    "nemochonk",
    "qwen4-moe",
    "deepseek-moe",
    "mixtral",
)

VRAM_TIERS: tuple[str, ...] = (
    "12GB",
    "16GB",
    "24GB",
    "32GB",
    "48GB",
    "96GB",
)

BACKENDS: tuple[str, ...] = ("cuda", "vulkan")
OS_CHOICES: tuple[str, ...] = ("linux", "windows")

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


def detect_gpu(
    *,
    backend: str,
    vram_gib: float | None = None,
    vram_tier: str = "auto",
    gpu_index: int = 0,
    dry_run: bool = False,
    smi_runner: Callable[[list[str]], str] | None = None,
) -> GpuInfo:
    if vram_gib is not None:
        if vram_gib <= 0:
            raise LaunchConfigError(f"--vram-gib must be > 0, got {vram_gib}")
        return GpuInfo(
            name=f"Override-{vram_gib:g}GiB ({backend})",
            vram_mib=round(float(vram_gib) * 1024.0, 2),
            compute_cap="vulkan" if backend == "vulkan" else "override",
            sm_arch="vulkan" if backend == "vulkan" else "override",
            source="cli:--vram-gib",
        )

    if vram_tier.lower() != "auto":
        tier_gib = tier_to_nominal_gib(vram_tier)
        return GpuInfo(
            name=f"Override-{vram_tier.upper()} ({backend})",
            vram_mib=round(tier_gib * 1024.0, 2),
            compute_cap="vulkan" if backend == "vulkan" else "override",
            sm_arch="vulkan" if backend == "vulkan" else "override",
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

    cmd = [
        "nvidia-smi",
        f"--id={gpu_index}",
        "--query-gpu=name,compute_cap,memory.total",
        "--format=csv,noheader,nounits",
    ]
    if smi_runner is not None:
        out = smi_runner(cmd)
    else:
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
        out = proc.stdout
    return parse_nvidia_smi_line(out, source="nvidia-smi")


def tier_to_nominal_gib(tier: str) -> float:
    norm = tier.strip().upper()
    mapping = {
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


def classify_vram_tier(vram_gib: float, override_tier: str = "auto") -> str:
    if override_tier.lower() != "auto":
        norm = override_tier.strip().upper()
        if norm not in VRAM_TIERS:
            raise LaunchConfigError(f"invalid --vram-tier '{override_tier}'; expected one of {VRAM_TIERS}")
        return norm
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


def detect_model_family(model_path: str | Path, override: str = "auto") -> str:
    norm = override.strip().lower()
    if norm != "auto":
        if norm not in MODEL_FAMILIES:
            raise LaunchConfigError(f"unsupported --model-family '{override}'; expected auto|{ '|'.join(MODEL_FAMILIES) }")
        return norm
    name = str(model_path).lower()
    if "nemochonk" in name or "chonk" in name:
        return "nemochonk"
    if any(tok in name for tok in ("qwen4", "qwen3.5", "qwen3_5", "qwen3-next", "qwen3next", "qwen3moe", "qwen3-moe", "qwen2moe")):
        return "qwen4-moe"
    if any(tok in name for tok in ("deepseek", "dsv2", "dsv3", "dsv4")):
        return "deepseek-moe"
    if any(tok in name for tok in ("mixtral", "mistral-large", "mistral3")):
        return "mixtral"
    return "nemochonk"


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
) -> TierProfile:
    if backend not in BACKENDS:
        raise LaunchConfigError(f"unsupported --backend '{backend}'; expected cuda|vulkan")
    if os_name not in OS_CHOICES:
        raise LaunchConfigError(f"unsupported OS '{os_name}'")

    vram_gib = round(gpu.vram_mib / 1024.0, 2)
    tier = classify_vram_tier(vram_gib, vram_tier_override)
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

    # Linux headless/compute drivers need noticeably less display/WDDM margin than Windows.
    tier_table: dict[str, dict[str, Any]] = {
        "12GB": {
            "fitt_win": 1536, "fitt_linux": 1024,
            "ctx": 8192, "batch": 512, "ubatch": 512, "draft_ubatch": 64,
            "borrow": 0, "selective": 0, "max_in_graph": 8, "np": 1, "spec_depth": 2, "resident": False,
        },
        "16GB": {
            "fitt_win": 1638, "fitt_linux": 1152,
            "ctx": 8192, "batch": 1024, "ubatch": 1024, "draft_ubatch": 64,
            "borrow": 0, "selective": 0, "max_in_graph": 8, "np": 1, "spec_depth": 2, "resident": False,
        },
        "24GB": {
            "fitt_win": 3776, "fitt_linux": 2560,
            "ctx": 16384, "batch": 4096, "ubatch": 4096, "draft_ubatch": 256,
            "borrow": 1, "selective": 1, "max_in_graph": 8, "np": 1, "spec_depth": 2, "resident": False,
        },
        "32GB": {
            "fitt_win": 2560, "fitt_linux": 1792,
            "ctx": 32768, "batch": 4096, "ubatch": 4096, "draft_ubatch": 512,
            "borrow": 1, "selective": 1, "max_in_graph": 32, "np": 1, "spec_depth": 2, "resident": False,
        },
        "48GB": {
            "fitt_win": 2560, "fitt_linux": 1792,
            "ctx": 32768, "batch": 4096, "ubatch": 4096, "draft_ubatch": 512,
            "borrow": 1, "selective": 1, "max_in_graph": 32, "np": 1, "spec_depth": 2, "resident": False,
        },
        "96GB": {
            "fitt_win": 2048, "fitt_linux": 1536,
            "ctx": 65536, "batch": 4096, "ubatch": 4096, "draft_ubatch": 512,
            "borrow": 0 if not force_cmoe else 1, "selective": 0 if not force_cmoe else 1,
            "max_in_graph": 32, "np": 8, "spec_depth": 3, "resident": not force_cmoe,
        },
    }

    cfg = tier_table[tier]
    eff_np = cfg["np"] if n_parallel is None else int(n_parallel)
    if eff_np < 1 or eff_np > 8:
        raise LaunchConfigError(f"--n-parallel must be in 1..8, got {eff_np}")

    # Expand in-graph MoE lookup ceiling for multi-user (-np 2..8) or high-VRAM tiers.
    max_in_graph = cfg["max_in_graph"]
    if eff_np > 1:
        max_in_graph = 32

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
        default_ctx=cfg["ctx"],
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
    """Keep layers [0, gpu_moe_layers) on GPU and override higher MoE layers to CPU."""
    if gpu_moe_layers <= 0:
        return r"blk\.\d+\.ffn_.*_exps\.=CPU"
    higher = "|".join(str(i) for i in range(gpu_moe_layers, 10))
    if gpu_moe_layers < 10:
        return rf"blk\.(?:{higher}|[1-9][0-9]+)\.ffn_.*_exps\.=CPU"
    tens = gpu_moe_layers // 10
    ones = gpu_moe_layers % 10
    parts = []
    if ones < 10:
        tail = "|".join(str(i) for i in range(ones, 10))
        parts.append(f"{tens}[{tail}]")
    parts.append(f"[{tens + 1}-9][0-9]")
    parts.append(r"[1-9][0-9]{2,}")
    return rf"blk\.(?:{'|'.join(parts)})\.ffn_.*_exps\.=CPU"


def build_launch_env(
    profile: TierProfile,
    *,
    model_family: str,
    gpu_index: int = 0,
) -> dict[str, str]:
    if profile.backend == "vulkan":
        return {
            "LLAMA_NEMOCHONK_GDP3": "0",
            "LLAMA_CHONK_MOE_PREFETCH": "0",
            "LLAMA_MMVQ_MXFP4_REUSE": "0",
        }

    env: dict[str, str] = {
        "CUDA_VISIBLE_DEVICES": str(gpu_index),
        "LLAMA_CHONK_MOE_PREFETCH": "1",
        "LLAMA_NEMOCHONK_MOE_PREFETCH": "1",
        "LLAMA_MOE_CACHE_STATS": "1",
        "LLAMA_MMVQ_MXFP4_REUSE": "0",
        "LLAMA_DRAFT_GPU_ARGMAX": "1",
        "LLAMA_TARGET_GREEDY_ARGMAX": "1",
        "LLAMA_CHONK_GRAPH_CACHE": "1",
    }

    if model_family == "nemochonk":
        env["LLAMA_NEMOCHONK_GDP3"] = "compact"

    if profile.use_moe_cache_fit:
        env["LLAMA_MOE_CACHE_FILL_CTAS"] = str(profile.fill_ctas)
        env["LLAMA_MOE_CACHE_BORROW"] = str(profile.moe_cache_borrow)
        env["LLAMA_MOE_CACHE_MAX_IN_GRAPH"] = str(profile.max_in_graph)
        if profile.selective_prefill_stream:
            env["LLAMA_MOE_PREFILL_STREAM"] = "1"
            env["LLAMA_MOE_PREFILL_STREAM_SELECTIVE"] = "1"

    return env


def _target_path(path: Path, os_name: str) -> str:
    raw = str(path)
    if os_name == "linux":
        return str(PurePosixPath(raw.replace("\\", "/")))
    return str(PureWindowsPath(raw))


def build_server_cmd(
    *,
    bin_dir: Path,
    model: Path,
    profile: TierProfile,
    model_family: str,
    host: str = "127.0.0.1",
    port: int = 8080,
    draft: Path | None = None,
    ctx: int | None = None,
    threads: int | None = None,
    spec_depth: int | None = None,
    cache_mib: int = 0,
    jinja: bool = False,
) -> list[str]:
    if threads is None:
        threads = detect_physical_cores()
    server_bin = "llama-server.exe" if profile.os_name == "windows" else "llama-server"
    eff_ctx = profile.default_ctx if ctx is None else int(ctx)
    eff_depth = profile.default_spec_depth if spec_depth is None else int(spec_depth)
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
        "-b", str(profile.default_batch),
        "-ub", str(profile.default_ubatch),
        "-np", str(profile.default_n_parallel),
        "-t", str(threads),
        "-tb", str(threads),
        "--cache-ram", str(profile.cache_ram_mib),
        "--no-warmup",
        "--temp", "0",
        "--seed", "35028",
    ]

    if profile.backend == "vulkan":
        cmd.extend(["-ot", build_vulkan_ot_pattern(profile.vulkan_gpu_moe_layers)])
    else:
        if profile.use_cmoe:
            cmd.append("-cmoe")
        cmd.extend(["-lm", "none"])
        if cache_mib > 0:
            cmd.extend(["--moe-cache-mib", str(cache_mib), "--moe-cache-cpu-share", "0.00"])
        elif profile.use_moe_cache_fit:
            cmd.extend(["--moe-cache-fit", "-fitt", str(profile.fitt_mib)])

    if jinja:
        cmd.append("--jinja")

    if draft is not None:
        spec_type = "draft" if model_family == "mixtral" else "draft-mtp"
        cmd.extend([
            "--spec-type", spec_type,
            "--spec-draft-model", _target_path(draft, profile.os_name),
            "--spec-draft-n-max", str(eff_depth),
            "--spec-draft-sampling", "greedy",
            "--spec-draft-ngl", "all",
            "--spec-draft-n-ubatch", str(profile.draft_ubatch),
        ])

    return cmd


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

    if "--spec-type" in plan.cmd:
        idx = plan.cmd.index("--spec-type")
        if idx + 1 < len(plan.cmd) and "suffix" in plan.cmd[idx + 1].lower():
            raise LaunchConfigError("suffix speculative cache must stay OFF by default")
        if "--moe-cache-cpu-share" in plan.cmd:
            cidx = plan.cmd.index("--moe-cache-cpu-share")
            if cidx + 1 < len(plan.cmd) and float(plan.cmd[cidx + 1]) > 0.0:
                raise LaunchConfigError("--moe-cache-cpu-share must be 0.00 during speculative drafting")

    if plan.backend == "vulkan":
        if plan.env.get("LLAMA_NEMOCHONK_GDP3") != "0":
            raise LaunchConfigError("Vulkan backend requires LLAMA_NEMOCHONK_GDP3=0")
        if "-cmoe" in plan.cmd or "--moe-cache-fit" in plan.cmd:
            raise LaunchConfigError("Vulkan backend must use static -ot, not CUDA -cmoe/--moe-cache-fit")

    if plan.profile.resident_vram:
        if "-cmoe" in plan.cmd:
            raise LaunchConfigError("96GB resident-VRAM mode must omit -cmoe")
        if "--moe-cache-fit" in plan.cmd:
            raise LaunchConfigError("96GB resident-VRAM mode must omit --moe-cache-fit")


def create_launch_plan(
    *,
    bin_dir: Path,
    model: Path,
    draft: Path | None = None,
    backend: str = "cuda",
    os_override: str = "auto",
    model_family: str = "auto",
    vram_gib: float | None = None,
    vram_tier: str = "auto",
    gpu_index: int = 0,
    n_parallel: int | None = None,
    ctx: int | None = None,
    threads: int | None = None,
    spec_depth: int | None = None,
    cache_mib: int = 0,
    cache_ram_mib: int | None = None,
    vulkan_gpu_moe_layers: int = 3,
    force_cmoe: bool = False,
    jinja: bool = False,
    host: str = "127.0.0.1",
    port: int = 8080,
    dry_run: bool = False,
    smi_runner: Callable[[list[str]], str] | None = None,
) -> LaunchPlan:
    os_name = detect_os(os_override)
    eff_backend = backend.strip().lower()
    gpu = detect_gpu(
        backend=eff_backend,
        vram_gib=vram_gib,
        vram_tier=vram_tier,
        gpu_index=gpu_index,
        dry_run=dry_run,
        smi_runner=smi_runner,
    )
    eff_family = detect_model_family(model, model_family)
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
    )
    env = build_launch_env(profile, model_family=eff_family, gpu_index=gpu_index)
    cmd = build_server_cmd(
        bin_dir=bin_dir,
        model=model,
        profile=profile,
        model_family=eff_family,
        host=host,
        port=port,
        draft=draft,
        ctx=ctx,
        threads=threads,
        spec_depth=spec_depth,
        cache_mib=cache_mib,
        jinja=jinja,
    )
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
    )
    validate_launch_plan(plan)
    return plan


def plan_to_dict(plan: LaunchPlan) -> dict[str, Any]:
    return {
        "os": plan.os_name,
        "backend": plan.backend,
        "model_family": plan.model_family,
        "gpu": asdict(plan.gpu),
        "profile": asdict(plan.profile),
        "env": dict(plan.env),
        "cmd": list(plan.cmd),
        "rejected_knobs_off": dict(plan.rejected_knobs_off),
    }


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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Cross-platform chonk.cpp v2 launcher (Linux + Windows, 12GB-96GB CUDA & 12GB Vulkan)."
    )
    p.add_argument("--bin-dir", type=Path, default=Path("./build/bin"), help="Directory containing llama-server binary")
    p.add_argument("-m", "--model", type=Path, required=True, help="Path to target GGUF model")
    p.add_argument("-md", "--draft", type=Path, default=None, help="Optional draft/MTP GGUF model")
    p.add_argument("--backend", choices=BACKENDS, default="cuda", help="Execution backend (cuda|vulkan)")
    p.add_argument("--os", dest="os_override", choices=("auto", *OS_CHOICES), default="auto", help="Target OS profile")
    p.add_argument("--model-family", choices=("auto", *MODEL_FAMILIES), default="auto", help="MoE model family")
    p.add_argument("--vram-gib", type=float, default=None, help="Override detected GPU VRAM in GiB")
    p.add_argument("--vram-tier", default="auto", help="Override VRAM tier (auto|12GB|16GB|24GB|32GB|48GB|96GB)")
    p.add_argument("--gpu-index", type=int, default=0, help="GPU device index for nvidia-smi / CUDA_VISIBLE_DEVICES")
    p.add_argument("-np", "--n-parallel", type=int, default=None, help="Concurrent slots (1..8; defaults to 8 on 96GB)")
    p.add_argument("-c", "--ctx", type=int, default=None, help="Context size override")
    p.add_argument(
        "-t", "--threads", type=int, default=None,
        help="CPU threads for -t/-tb (default: physical cores available to this process)",
    )
    p.add_argument("--spec-depth", type=int, default=None, help="Draft speculative depth (--spec-draft-n-max)")
    p.add_argument("--cache-mib", type=int, default=0, help="Fixed MoE cache size in MiB (0 = --moe-cache-fit)")
    p.add_argument("--cache-ram", dest="cache_ram_mib", type=int, default=None, help="Prompt cache RAM in MiB")
    p.add_argument("--vulkan-gpu-moe-layers", type=int, default=3, help="MoE layers kept on GPU under --backend vulkan")
    p.add_argument("--force-cmoe", action="store_true", help="Force -cmoe/--moe-cache-fit even on 96GB tier")
    p.add_argument("--jinja", action="store_true", help="Pass --jinja chat template flag")
    p.add_argument("--host", default="127.0.0.1", help="Server bind host")
    p.add_argument("--port", type=int, default=8080, help="Server listen port")
    p.add_argument("--dry-run", action="store_true", help="CPU-only plan generation; never spawns nvidia-smi or llama-server")
    p.add_argument("--print-cmd", action="store_true", help="Print reproducible command and env without executing")
    p.add_argument("--json", action="store_true", help="Emit JSON launch plan")
    p.add_argument("--json-out", type=Path, default=None, help="Write JSON launch plan to file")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    plan = create_launch_plan(
        bin_dir=args.bin_dir,
        model=args.model,
        draft=args.draft,
        backend=args.backend,
        os_override=args.os_override,
        model_family=args.model_family,
        vram_gib=args.vram_gib,
        vram_tier=args.vram_tier,
        gpu_index=args.gpu_index,
        n_parallel=args.n_parallel,
        ctx=args.ctx,
        threads=args.threads,
        spec_depth=args.spec_depth,
        cache_mib=args.cache_mib,
        cache_ram_mib=args.cache_ram_mib,
        vulkan_gpu_moe_layers=args.vulkan_gpu_moe_layers,
        force_cmoe=args.force_cmoe,
        jinja=args.jinja,
        host=args.host,
        port=args.port,
        dry_run=args.dry_run,
    )

    payload = plan_to_dict(plan)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(payload, indent=2))
    elif args.dry_run or args.print_cmd:
        print(format_shell_command(plan))

    if args.dry_run or args.print_cmd:
        return 0

    merged_env = os.environ.copy()
    for bad in REJECTED_ENV_VARS:
        merged_env.pop(bad, None)
    merged_env.update(plan.env)
    proc = subprocess.run(plan.cmd, env=merged_env, check=False)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
