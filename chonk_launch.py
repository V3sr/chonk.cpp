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
    threads: int = 16,
    spec_depth: int | None = None,
    cache_mib: int = 0,
    jinja: bool = False,
) -> list[str]:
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
    threads: int = 16,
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


def format_shell_command(plan: LaunchPlan) -> str:
    if plan.os_name == "windows":
        env_lines = [f"$env:{k} = \"{v}\"" for k, v in plan.env.items()]
        cmd_str = " ".join(f'"{c}"' if " " in c else c for c in plan.cmd)
        return "\n".join(env_lines + [f"& {cmd_str}"])
    env_parts = [f"{k}={shlex.quote(v)}" for k, v in plan.env.items()]
    cmd_parts = [shlex.quote(c) for c in plan.cmd]
    return " \\\n  ".join(env_parts + cmd_parts)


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

    experts_on_host = profile.backend == "vulkan" or profile.use_cmoe
    weights = target_bytes if experts_on_host else 0
    cache_ram = max(0, int(profile.cache_ram_mib)) * 1024 * 1024
    return weights + draft_bytes + cache_ram + int(HOST_RAM_OVERHEAD_GIB * GIB)


def check_host_ram(
    plan: LaunchPlan,
    *,
    model: Path,
    draft: Path | None = None,
    available_bytes: int | None,
) -> str | None:
    """Raise LaunchConfigError if the host clearly can't hold the model.

    Returns a warning string when it fits but leaves little headroom, else None.
    Skips silently (returns None) when either number is unknown.
    """
    required = estimate_host_ram_bytes(plan.profile, model=model, draft=draft)
    if required is None or available_bytes is None:
        return None
    req_gib = required / GIB
    avail_gib = available_bytes / GIB
    if available_bytes < required:
        raise LaunchConfigError(
            f"not enough free RAM: this launch needs about {req_gib:.1f} GiB of host memory "
            f"(MoE experts are kept in pinned RAM) but only {avail_gib:.1f} GiB is available. "
            "Close other applications, use a smaller quant, or pass --skip-ram-check to try anyway."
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
    p.add_argument("-t", "--threads", type=int, default=16, help="CPU thread count")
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
    p.add_argument("--skip-ram-check", action="store_true", help="Launch even if free host RAM looks too small for the model")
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

    # Only checked on a real launch: --dry-run/--print-cmd plans may target another box.
    if not args.skip_ram_check:
        try:
            warning = check_host_ram(
                plan,
                model=args.model,
                draft=args.draft,
                available_bytes=read_mem_available_bytes(),
            )
        except LaunchConfigError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if warning:
            print(warning, file=sys.stderr)

    merged_env = os.environ.copy()
    for bad in REJECTED_ENV_VARS:
        merged_env.pop(bad, None)
    merged_env.update(plan.env)
    proc = subprocess.run(plan.cmd, env=merged_env, check=False)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
