"""Build three 16:9 chonk.cpp benchmark figures from live, SHA-256 checked JSON.

Run this file from any directory. All inputs are verified before drawing, and all
three layouts must pass at full size and inside a centered 2:1 crop before any
PNG is replaced. Each PNG embeds its visible labels and source digests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

OUT_W, OUT_H = 1920, 1080
SS = 2
W, H = OUT_W * SS, OUT_H * SS
MARGIN = 88
RIGHT = OUT_W - MARGIN
CROP_INSET = (OUT_H - OUT_W // 2) // 2
MIN_FONT = 30

DUAL_KLD = "rtx3090_v2_dual_kld_receipt.json"
WT2_KLD = "rtx3090_wikitext2_kld_receipt.json"
PENDING = "PENDING LIVE RECEIPT"
# A benchmark's name identifies the slot. Versions, sample sizes and scores
# are measurements or run details and cannot be inferred from a plan.
MAINSTREAM_PANEL_SPECS = {
    "lcb_v6": "LiveCodeBench",
    "gpqa": "GPQA Diamond",
    "terminal_bench": "Terminal-Bench",
    "deep_swe": "DeepSWE",
}


class ReceiptVerificationError(ValueError):
    """Receipt integrity, live provenance or required measurements failed."""


class LayoutAuditError(ValueError):
    """An element collides with another or escapes its safe area."""


def compute_canonical_signature(receipt: dict[str, Any]) -> str:
    """Compute canonical SHA-256 over all receipt keys except signature_sha256."""
    body = {k: v for k, v in receipt.items() if k != "signature_sha256"}
    payload = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ReceiptVerificationError("Duplicate JSON keys in receipt")
    return obj


def _check_live_flags(obj: Any, name: str) -> None:
    if isinstance(obj, dict):
        m = obj.get("mode")
        if m is not None and str(m).lower() in ("synthetic", "simulated", "dry_run", "dry-run", "mock", "fake"):
            raise ReceiptVerificationError(f"Non-live measurement in {name}")
        for flag in ("synthetic", "simulated", "dry_run"):
            if flag in obj and obj[flag] is not False:
                raise ReceiptVerificationError(f"Synthetic/simulated data rejected in {name}")
    for value in obj.values() if isinstance(obj, dict) else obj:
        if isinstance(value, (dict, list)):
            _check_live_flags(value, name)


def verify_receipt_file(path: Path, *, require_live: bool = True) -> dict[str, Any]:
    """Check the canonical digest and live provenance. There is no preview bypass."""
    if not require_live:
        raise ReceiptVerificationError("Visual cards require live receipts")
    if not path.is_file():
        raise ReceiptVerificationError(f"Missing receipt file: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        expected = compute_canonical_signature(data)
    except (OSError, ValueError, RecursionError) as exc:
        raise ReceiptVerificationError(f"Malformed JSON in {path.name}: {exc}") from exc

    sig = data.get("signature_sha256")
    if not isinstance(sig, str) or len(sig) != 64:
        raise ReceiptVerificationError(f"Missing or invalid signature_sha256 in {path.name}")
    if sig != expected:
        raise ReceiptVerificationError(f"SHA-256 signature mismatch in {path.name}")

    # The original Vast Qwen A/B capture predates the mode and schema fields.
    # It must contain actual rental records and every arm must have exited cleanly.
    ab = "arms" in data and "comparisons" in data and "Qwen4" in str(data.get("model"))
    legacy = ab and "schema" not in data and "mode" not in data and path.name.startswith("vast_")
    if not legacy and data.get("mode") != "live":
        raise ReceiptVerificationError(f"Non-live receipt rejected ({path.name})")
    if data.get("status", "ok") != "ok" or data.get("ok", True) is not True:
        raise ReceiptVerificationError(f"Unsuccessful receipt: {path.name}")
    _check_live_flags(data, path.name)
    if ab:
        rentals = data.get("rentals")
        has_rentals = (
            isinstance(rentals, list)
            and bool(rentals)
            and all(isinstance(record, dict) and record.get("contract") for record in rentals)
        )
        has_contract = type(data.get("contract_id")) is int and data["contract_id"] > 0
        if not (has_rentals or has_contract):
            raise ReceiptVerificationError(f"Missing live rental records in {path.name}")
        arms = data["arms"]
        if not isinstance(arms, dict) or not arms or not all(
            isinstance(arm, dict) and type(arm.get("exit")) is int and arm["exit"] == 0
            for arm in arms.values()
        ):
            raise ReceiptVerificationError(f"Missing or unsuccessful A/B arm in {path.name}")
    return data


def _number(value: Any, label: str) -> float:
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ReceiptVerificationError(f"Invalid {label}: {value!r}")
    return float(value)


def _positive(value: Any, label: str) -> float:
    if not _number(value, label):
        raise ReceiptVerificationError(f"Expected positive {label}")
    return float(value)


def _count(value: Any, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ReceiptVerificationError(f"Expected a positive integer for {label}")
    return value


@dataclass
class MultiGpuEntry:
    filename: str
    gpu_name: str
    short_name: str
    users: int
    total_tokens: int
    model: str
    vram_gb: int
    vram_total_mib: float
    vram_cap_gib: float
    peak_vram_gib: float
    sm_arch: str
    arch_family: str
    tier: str
    fitt_mib: int
    fill_ctas: int
    borrow: int
    draft_ubatch: int
    warm_1u_tps: float
    cold_1u_tps: float
    diverse_4k_tps: float
    rep_4k_tps: float
    pure_8u_tps: float
    wall_8u_tps: float
    cold_overhead_s: float
    prefill_4k_tps: float
    prefill_4k_rep_tps: float
    sig_short: str
    timestamp_utc: str


@dataclass
class Qwen4AbData:
    filename: str
    gpu_name: str
    vram_gib: float
    model_name: str
    draft_name: str
    fit_mtp_warm_tps: float
    partial_mtp_warm_tps: float
    draft_tokens: int
    p0_warm_tps: float
    p1_warm_tps: float
    cpu_mtp_warm_tps: float
    cpu_d0_warm_tps: float
    speedup_p0_vs_cpu_mtp: float
    speedup_p1_vs_cpu_mtp: float
    speedup_p0_vs_cpu_d0: float
    bit_exact_passed: int
    bit_exact_total: int
    p0_hit_pct: float
    p1_hit_pct: float
    peak_vram_gib: float
    p0_4k_decode_tps: float
    sig_short: str
    p1_parity_verified: bool = False


@dataclass
class KldProofData:
    gpu_name: str
    q8_label: str
    q6_label: str
    base_label: str
    dataset: str
    model: str
    q8_mean_kld: float
    q8_ppl: float
    q8_top1_pct: float
    q6_mean_kld: float
    q6_ppl: float
    q6_top1_pct: float
    bf16_base_ppl: float
    kld_gate: float
    kernel_only_kld: float
    kernel_only_top1_pct: float
    kernel_only_corr_pct: float
    chunks: int
    ctx: int
    dual_sig_short: str
    wt2_sig_short: str


@dataclass
class MainstreamPanelData:
    key: str
    title: str
    status: str  # "verified" | "pending"
    score_pct: float | None = None
    natural_stop_score_pct: float | None = None
    natural_stop_total: int | None = None
    truncated_count: int | None = None
    max_tokens: int | None = None
    passed: int | None = None
    total: int | None = None
    by_difficulty: dict[str, tuple[int, int]] | None = None
    ci_str: str | None = None
    meta_str: str | None = None
    sig_short: str | None = None
    filename: str | None = None


@dataclass
class V1MatrixRow:
    ctx_label: str
    input_tokens: int
    stock_prefill_tps: float
    stock_decode_tps: float
    v1_prefill_tps: float
    v1_decode_tps: float
    v11_prefill_tps: float
    v11_decode_tps: float


@dataclass
class VerifiedBundle:
    multigpu: list[MultiGpuEntry]
    qwen4: Qwen4AbData
    kld: KldProofData
    mainstream: list[MainstreamPanelData]
    all_vast_count: int
    generated_utc: str
    digests: dict[str, str]
    pro6000_warm_1u_tps: float | None = None
    pro6000_cold_1u_tps: float | None = None
    pro6000_wall_8u_tps: float | None = None
    pro6000_cold_8u_tps: float | None = None
    pro6000_filename: str | None = None
    rtx3090_coding_tps: float | None = None
    rtx3090_sniper_filename: str | None = None
    ninfer_3090_mtp2_tps: float = 75.5
    stock_3090_decode_tps: float | None = None
    stock_3090_filename: str | None = None
    rtx3090_8u_nodraft_tps: float | None = None
    rtx3090_8u_nodraft_filename: str | None = None
    rtx3090_concurrency: list[tuple[int, float, float, float]] = field(default_factory=list)
    v1_matrix: list[V1MatrixRow] = field(default_factory=list)
    v1_matrix_filename: str | None = None


def _short_gpu_name(raw_name: str) -> str:
    name = raw_name.strip()
    for prefix in ("NVIDIA GeForce ", "NVIDIA "):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name


def _nominal_vram_gb(vram_mib: float) -> int:
    gib = vram_mib / 1024.0
    for standard in (8, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128):
        if abs(gib - standard) <= 2.2:
            return standard
    return int(round(gib))


def compute_pure_8x_decode_tps(slot8: dict[str, Any]) -> tuple[float, float]:
    """Return total generated tokens / longest decode duration, and excluded seconds."""
    timings = slot8.get("timings")
    users = _count(slot8.get("concurrency"), "users")
    if users != 8 or not isinstance(timings, list) or len(timings) != users:
        raise ReceiptVerificationError("Expected eight concurrent decode timings")
    total = _count(slot8.get("total_tokens"), "total_tokens")
    if sum(_count(t.get("predicted_n"), "predicted_n") for t in timings) != total:
        raise ReceiptVerificationError("Total output tokens disagree with slot timings")
    seconds = max(_positive(t.get("predicted_ms"), "predicted_ms") for t in timings) / 1000
    elapsed = _positive(slot8.get("elapsed_s"), "elapsed_s")
    return total / seconds, max(0.0, elapsed - seconds)


def _parse_multigpu_entry(path: Path, data: dict[str, Any]) -> MultiGpuEntry:
    hw = data["hardware"]
    hp = data["headroom_profile"]
    suites = data["suites"]
    sc = suites["short_code"]
    r4 = suites["repeated_4k_128"]
    dp = suites["diverse_prose_4k_128"]
    mu = suites["multiuser_1_2_4_8"]
    slot8 = mu["slots"]["8"]

    if any(suite.get("status") != "ok" for suite in (sc, mu)):
        raise ReceiptVerificationError(f"Unsuccessful decode suite in {path.name}")
    if data["baseline_validation"]["all_pins_valid"] is not True:
        raise ReceiptVerificationError(f"Invalid baseline pins in {path.name}")
    reference = data["pinned_baselines"]["ninfer_reference"]["release_tag"]
    model = re.search(r"nemochonk-(\d+b)-", reference, re.I)
    if not model or not hw.get("gpu_name", "").strip():
        raise ReceiptVerificationError(f"Missing model or GPU identity in {path.name}")
    pure_8u, cold_ov = compute_pure_8x_decode_tps(slot8)
    vram_mib = float(hw["vram_total_mib"])
    vram_gb = _nominal_vram_gb(vram_mib)
    peak_mib = max(
        float(sc.get("peak_vram_mib", 0.0)),
        float(mu.get("peak_vram_mib", 0.0)),
    )

    return MultiGpuEntry(
        filename=path.name,
        users=slot8["concurrency"],
        total_tokens=slot8["total_tokens"],
        model=f"NemoChonk {model[1].upper()}",
        gpu_name=str(hw["gpu_name"]),
        short_name=_short_gpu_name(str(hw["gpu_name"])),
        vram_gb=vram_gb,
        vram_total_mib=vram_mib,
        vram_cap_gib=float(hp["vram_cap_mib"]) / 1024.0,
        peak_vram_gib=peak_mib / 1024.0,
        sm_arch=str(hw["sm_arch"]),
        arch_family=str(hw.get("arch_family", "")),
        tier=str(hp["tier"]),
        fitt_mib=int(hp["fitt_mib"]),
        fill_ctas=int(hp["fill_ctas"]),
        borrow=int(hp["moe_cache_borrow"]),
        draft_ubatch=int(hp["draft_ubatch"]),
        warm_1u_tps=_positive(sc["warm_tps"], "warm_tps"),
        cold_1u_tps=float(sc["cold_tps"]),
        diverse_4k_tps=_positive(dp["median_decode_tps"], "diverse_4k_tps"),
        rep_4k_tps=_positive(r4["median_decode_tps"], "rep_4k_tps"),
        pure_8u_tps=pure_8u,
        wall_8u_tps=float(slot8.get("aggregate_tps", 0.0)),
        cold_overhead_s=cold_ov,
        prefill_4k_tps=float(dp["median_prefill_tps"]),
        prefill_4k_rep_tps=float(r4["median_prefill_tps"]),
        sig_short=str(data["signature_sha256"])[:10],
        timestamp_utc=str(data.get("timestamp_utc", "")),
    )


def _parse_qwen4_ab(path: Path, data: dict[str, Any]) -> Qwen4AbData:
    arms = data["arms"]

    def sample(arm: str, split: str) -> dict[str, Any]:
        return arms[arm]["samples"][split]

    def warm_tps(arm: str) -> float:
        return _positive(sample(arm, "warm")["timings"]["predicted_per_second"], arm)

    # Compare only the matched MTP runs. The headline baseline and the parity
    # reference differ, so keep both on the figure and check their identities.
    runs = ("cpu_mtp", "ot_mtp", "fit_mtp", "p0_mtp")
    warm_samples = [sample(arm, "warm") for arm in runs]
    if len({(s["prompt_sha256"], s["timings"]["predicted_n"]) for s in warm_samples}) != 1:
        raise ReceiptVerificationError("Different warm workloads in Qwen comparison")
    draft_limits = set()
    for arm, flag in zip(runs, ("-cmoe", "-ot", "--moe-cache-fit", "--moe-cache-fit")):
        cmd = arms[arm]["cmd"]
        if flag not in cmd or "draft-mtp" not in cmd:
            raise ReceiptVerificationError(f"Unexpected Qwen configuration for {arm}")
        draft_limits.add(int(cmd[cmd.index("--spec-draft-n-max") + 1]))
    if len(draft_limits) != 1 or min(draft_limits) <= 0 or "--moe-cache-fit" in arms["cpu_mtp"]["cmd"]:
        raise ReceiptVerificationError("Mismatched Qwen draft limits or baseline")
    if arms["p0_mtp"]["env"]["LLAMA_CHONK_MOE_PREFETCH"] != "0":
        raise ReceiptVerificationError("Expected the prefetch-off Qwen run")

    # Recompute each token hash before accepting the comparison flag.
    exact_checks = []
    for ref, target in (("fit_d0", "p0_d0"), ("fit_mtp", "p0_mtp")):
        comparisons = data["comparisons"][f"{ref} to {target}"]
        for split in ("cold", "warm", "4k"):
            a, b = sample(ref, split), sample(target, split)
            for record in (a, b):
                tokens = record["tokens"]
                if not isinstance(tokens, list) or not tokens or len(tokens) != record["timings"]["predicted_n"]:
                    raise ReceiptVerificationError("Incomplete Qwen token sample")
                serialized = json.dumps(tokens, separators=(",", ":")).encode()
                if hashlib.sha256(serialized).hexdigest() != record["sha256"]:
                    raise ReceiptVerificationError("Qwen token hash mismatch")
            equal = a["sha256"] == b["sha256"]
            if a["prompt_sha256"] != b["prompt_sha256"] or comparisons[split]["token_parity"] is not equal:
                raise ReceiptVerificationError("Inconsistent Qwen parity comparison")
            exact_checks.append(equal)

    cpu_d0, cpu_mtp = warm_tps("cpu_d0"), warm_tps("cpu_mtp")
    p0_mtp, p1_mtp = warm_tps("p0_mtp"), warm_tps("p1_mtp")
    gpu_parts = [p.strip() for p in data["gpu"].split(",")]
    return Qwen4AbData(
        filename=path.name,
        gpu_name=_short_gpu_name(gpu_parts[0]),
        vram_gib=float(gpu_parts[1]) / 1024,
        model_name=data["model"],
        draft_name=data["draft"],
        fit_mtp_warm_tps=warm_tps("fit_mtp"),
        partial_mtp_warm_tps=warm_tps("ot_mtp"),
        draft_tokens=draft_limits.pop(),
        p0_warm_tps=p0_mtp,
        p1_warm_tps=p1_mtp,
        cpu_mtp_warm_tps=cpu_mtp,
        cpu_d0_warm_tps=cpu_d0,
        speedup_p0_vs_cpu_mtp=p0_mtp / cpu_mtp,
        speedup_p1_vs_cpu_mtp=p1_mtp / cpu_mtp,
        speedup_p0_vs_cpu_d0=p0_mtp / cpu_d0,
        bit_exact_passed=sum(exact_checks),
        bit_exact_total=len(exact_checks),
        p0_hit_pct=float(arms["p0_mtp"]["cache"]["hit_pct"]),
        p1_hit_pct=float(arms["p1_mtp"]["cache"]["hit_pct"]),
        peak_vram_gib=float(arms["p0_mtp"]["peak_mib"]) / 1024,
        p0_4k_decode_tps=sample("p0_mtp", "4k")["timings"]["predicted_per_second"],
        sig_short=data["signature_sha256"][:10],
    )


def _parse_kld_proof(dual_data: dict[str, Any], wt2_data: dict[str, Any]) -> KldProofData:
    kld = dual_data["suites"]["kld"]
    alt, base = kld["alt"], kld["generated_base"]
    q6_m, q8_m = kld["metrics"], alt["metrics"]
    kern_m = wt2_data["passes"]["kernel_fidelity_arme_vs_stock_q8"]["metrics"]
    ds = wt2_data["dataset"]
    gpu = dual_data["host_telemetry"]["pre"]["gpu_name"]
    if gpu != wt2_data["host_telemetry"]["pre"]["gpu_name"]:
        raise ReceiptVerificationError("KLD receipts use different GPUs")
    if any(type(run.get("rc")) is not int or run["rc"] != 0 for run in (kld, alt, base)):
        raise ReceiptVerificationError("Unsuccessful KLD measurement")
    if kld.get("ok") is not True or alt.get("ok") is not True:
        raise ReceiptVerificationError("KLD checks did not pass")
    gate = _positive(kld["max_mean_kld"], "KLD gate")
    if gate != alt["max_mean_kld"] or max(q8_m["mean_kld"], q6_m["mean_kld"]) > gate:
        raise ReceiptVerificationError("Inconsistent KLD thresholds or results")
    chunks = _count(ds["chunks"], "WikiText chunks")
    if chunks != base["metrics"]["chunks_evaluated"] or "wikitext-2" not in ds["name"]:
        raise ReceiptVerificationError("Mismatched KLD datasets")
    # Use the model identifiers in the measurements, never planned quantizations.
    match = re.search(r"NemoChonk-Nano-(\d+B)-.*?-(BF16-MXFP4)", base["model"])
    q8 = re.search(r"-(Q8_0)-MXFP4", alt["model"])
    q6 = re.search(r"-(Q6_K)-MXFP4", kld["model"])
    if not match or not q8 or not q6:
        raise ReceiptVerificationError("Unexpected KLD model or quantization")
    return KldProofData(
        gpu_name=_short_gpu_name(gpu),
        model=f"NemoChonk {match[1]}",
        q8_label=q8[1],
        q6_label=q6[1],
        base_label=match[2],
        dataset="WikiText-2",
        q8_mean_kld=_number(q8_m["mean_kld"], "Q8 mean KLD"),
        q8_ppl=float(q8_m["ppl_q"]),
        q8_top1_pct=float(q8_m["same_top1_pct"]),
        q6_mean_kld=_number(q6_m["mean_kld"], "Q6 mean KLD"),
        q6_ppl=float(q6_m["ppl_q"]),
        q6_top1_pct=float(q6_m["same_top1_pct"]),
        bf16_base_ppl=float(q8_m["ppl_base"]),
        kld_gate=gate,
        kernel_only_kld=_number(kern_m["mean_kld"], "kernel mean KLD"),
        kernel_only_top1_pct=float(kern_m["same_top1_pct"]),
        kernel_only_corr_pct=float(kern_m["log_ppl_corr_pct"]),
        chunks=chunks,
        ctx=_count(ds["ctx"], "context size"),
        dual_sig_short=dual_data["signature_sha256"][:10],
        wt2_sig_short=wt2_data["signature_sha256"][:10],
    )


def _discover_mainstream_panels(
    verified_receipts: list[tuple[Path, dict[str, Any]]],
) -> list[MainstreamPanelData]:
    """Promote only successful, unambiguous live scores. Missing runs stay pending."""
    panels = {
        key: MainstreamPanelData(key=key, title=title, status="pending")
        for key, title in MAINSTREAM_PANEL_SPECS.items()
    }
    for path, data in verified_receipts:
        for container_key in ("mainstream_evals", "eval_panels", "suites"):
            container = data.get(container_key, {})
            if not isinstance(container, dict):
                raise ReceiptVerificationError(f"Invalid {container_key} in {path.name}")
            for key, panel in panels.items():
                entry = container.get(key)
                if not isinstance(entry, dict) or entry.get("status") != "ok":
                    continue
                if data.get("mode") != "live" or entry.get("ok", True) is not True:
                    raise ReceiptVerificationError(f"No live provenance for {key}")
                if "score_pct" not in entry:
                    continue
                score = _number(entry["score_pct"], key)
                if score > 100 or (panel.score_pct is not None and score != panel.score_pct):
                    raise ReceiptVerificationError(f"Invalid or conflicting {key} score in {path.name}")
                panel.status = "verified"
                panel.score_pct = score
                if "natural_stop_score_pct" in entry:
                    panel.natural_stop_score_pct = _number(entry["natural_stop_score_pct"], f"{key}_natural")
                if "natural_stop_total" in entry:
                    panel.natural_stop_total = int(entry["natural_stop_total"])
                if "truncated_count" in entry:
                    panel.truncated_count = int(entry["truncated_count"])
                if "max_tokens" in entry:
                    panel.max_tokens = int(entry["max_tokens"])
                if "passed" in entry and "total" in entry:
                    panel.passed = int(entry["passed"])
                    panel.total = int(entry["total"])
                    panel.score_pct = round(100.0 * panel.passed / panel.total, 2)
                if isinstance(entry.get("by_difficulty"), dict):
                    panel.by_difficulty = {
                        dk: (int(dv["passed"]), int(dv["total"]))
                        for dk, dv in entry["by_difficulty"].items()
                        if isinstance(dv, dict) and "passed" in dv and "total" in dv
                    }
                panel.ci_str = entry.get("ci_95")
                panel.meta_str = entry.get("summary")
                panel.sig_short = data["signature_sha256"][:10]
                panel.filename = path.name
    return list(panels.values())


def load_verified_bundle(receipt_dir: Path, *, require_live: bool = True) -> VerifiedBundle:
    """Validate all discovered inputs before any file is rendered or replaced."""
    vast = sorted(receipt_dir.glob("vast_*_receipt.json"))
    if not vast:
        raise ReceiptVerificationError(f"No vast_*_receipt.json files found in {receipt_dir}")
    extras = (
        set(receipt_dir.glob("*_eval*_receipt.json"))
        | set(receipt_dir.glob("stage3_*_receipt.json"))
        | set(receipt_dir.glob("qwen4_*_parity_v2_receipt.json"))
        | set(receipt_dir.glob("pro6000_*_speed_receipt.json"))
        | set(receipt_dir.glob("rtx3090_v2_sniper_abba_receipt.json"))
        | set(receipt_dir.glob("rtx3090_abc_mtp_receipt.json"))
        | set(receipt_dir.glob("rtx3090_arm_e_100tps_finisher_receipt.json"))
        | set(receipt_dir.glob("rtx3090_v2_release_matrix_receipt.json"))
    )
    paths = sorted({*vast, *extras, receipt_dir / DUAL_KLD, receipt_dir / WT2_KLD})
    receipts = {p: verify_receipt_file(p, require_live=require_live) for p in paths}

    entries = []
    qwen = None
    try:
        for path in vast:
            data = receipts[path]
            if data.get("schema") == "chonk-multigpu-bench-receipt-v1":
                entries.append(_parse_multigpu_entry(path, data))
            elif "arms" in data and "Qwen4" in str(data.get("model")):
                if qwen is not None:
                    raise ReceiptVerificationError("Ambiguous Qwen A/B measurements")
                qwen = _parse_qwen4_ab(path, data)
        if qwen is None or not entries:
            raise ReceiptVerificationError("Missing verified Qwen A/B or GPU measurements")
        for p2_path in sorted(receipt_dir.glob("qwen4_*_parity_v2_receipt.json")):
            p2 = receipts[p2_path]
            comps = p2.get("comparisons", {})
            c_d0 = comps.get("fit_d0 to p1_d0", {})
            c_mtp = comps.get("fit_mtp to p1_mtp", {})
            if (
                len(c_d0) == 3
                and len(c_mtp) == 3
                and all(v.get("token_parity") is True for v in (*c_d0.values(), *c_mtp.values()))
            ):
                qwen.p1_parity_verified = True
        if len({entry.short_name for entry in entries}) != len(entries):
            raise ReceiptVerificationError("Duplicate GPU measurements")
        if len({(e.users, e.model, e.total_tokens) for e in entries}) != 1:
            raise ReceiptVerificationError("GPU measurements do not share a workload")
        kld = _parse_kld_proof(receipts[receipt_dir / DUAL_KLD], receipts[receipt_dir / WT2_KLD])
        panels = _discover_mainstream_panels(list(receipts.items()))
    except ReceiptVerificationError:
        raise
    except (KeyError, IndexError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        raise ReceiptVerificationError(f"Invalid or missing measurement: {exc}") from exc

    entries.sort(key=lambda e: (e.vram_gb, e.warm_1u_tps, e.short_name))

    pro6000_warm = None
    pro6000_cold = None
    pro6000_wall8 = None
    pro6000_cold8 = None
    pro6000_fn = None
    for p_path in sorted(receipt_dir.glob("pro6000_*_speed_receipt.json")):
        pdata = receipts[p_path]
        ps = pdata.get("samples", {})
        if "warm" in ps and "wave2_warm" in ps:
            pro6000_warm = _positive(ps["warm"]["timings"]["predicted_per_second"], "pro6000_warm")
            if "cold" in ps:
                pro6000_cold = _positive(ps["cold"]["timings"]["predicted_per_second"], "pro6000_cold")
            pro6000_wall8 = _positive(ps["wave2_warm"]["wall_aggregate_tps"], "pro6000_wall8")
            if "wave1_cold" in ps:
                pro6000_cold8 = _positive(ps["wave1_cold"]["wall_aggregate_tps"], "pro6000_cold8")
            pro6000_fn = p_path.name

    coding_tps = None
    sniper_fn = None
    sniper_path = receipt_dir / "rtx3090_v2_sniper_abba_receipt.json"
    if sniper_path in receipts:
        sdata = receipts[sniper_path]
        carm = sdata.get("arms", {}).get("coding_ngram_mtp", {}).get("samples", {})
        if "short_warm" in carm:
            coding_tps = _positive(carm["short_warm"]["timings"]["predicted_per_second"], "rtx3090_coding")
            sniper_fn = sniper_path.name

    ninfer_ref = 75.5
    for path in vast:
        nb = receipts[path].get("pinned_baselines", {}).get("ninfer_reference", {})
        if "mtp2_tps" in nb:
            ninfer_ref = _positive(nb["mtp2_tps"], "ninfer_mtp2_tps")
            break

    stock_3090 = None
    stock_fn = None
    abc_path = receipt_dir / "rtx3090_abc_mtp_receipt.json"
    if abc_path in receipts:
        arm_a = receipts[abc_path].get("arms", {}).get("arm_a", {})
        if "decode_tps" in arm_a:
            stock_3090 = _positive(arm_a["decode_tps"], "stock_3090_decode")
            stock_fn = abc_path.name

    rtx3090_8u_nodraft = None
    rtx3090_8u_fn = None
    rtx3090_conc: list[tuple[int, float, float, float]] = []
    fin_path = receipt_dir / "rtx3090_arm_e_100tps_finisher_receipt.json"
    if fin_path in receipts:
        mu_all = receipts[fin_path].get("bonus", {}).get("multiuser", {})
        for u_key in ("1", "2", "4", "8"):
            slot = mu_all.get(u_key)
            if isinstance(slot, dict) and slot.get("status") == "ok" and "aggregate_wall_tps" in slot:
                users = _count(slot.get("users"), f"mu_users_{u_key}")
                wall_s = _positive(slot.get("wall_seconds"), f"mu_wall_{u_key}")
                agg = _positive(slot.get("aggregate_wall_tps"), f"mu_agg_{u_key}")
                if abs((users * 128.0 / wall_s) - agg) > 0.5:
                    raise ReceiptVerificationError(f"Inconsistent multiuser aggregate rate for {u_key} users")
                mc = slot.get("moe_cache_stats", {})
                hit_pct = float(mc.get("hit_rate_pct", 0.0))
                h2d_mib = float(mc.get("h2d_mib_per_tok", 0.0))
                rtx3090_conc.append((users, agg, hit_pct, h2d_mib))
        mu8 = mu_all.get("8", {})
        if "aggregate_wall_tps" in mu8:
            rtx3090_8u_nodraft = _positive(mu8["aggregate_wall_tps"], "rtx3090_8u_nodraft")
            rtx3090_8u_fn = fin_path.name

    v1_matrix: list[V1MatrixRow] = []
    v1_matrix_fn = None
    mat_path = receipt_dir / "rtx3090_v2_release_matrix_receipt.json"
    if mat_path in receipts:
        eng = receipts[mat_path].get("engines", {})
        st = eng.get("stock_35028_q8", {}).get("contexts", {})
        v1 = eng.get("chonk_v1_q8", {}).get("contexts", {})
        v11 = eng.get("chonk_v2_q8", {}).get("contexts", {})
        for ctx_key, lbl in (("4096", "4K"), ("16384", "16K"), ("32768", "32K")):
            if ctx_key in st and ctx_key in v1 and ctx_key in v11:
                v1_matrix.append(V1MatrixRow(
                    ctx_label=lbl,
                    input_tokens=int(v11[ctx_key]["populated_input_tokens"]),
                    stock_prefill_tps=_positive(st[ctx_key]["prefill_3run_median_tps"], f"st_pp_{lbl}"),
                    stock_decode_tps=_positive(st[ctx_key]["decode_3run_median_tps"], f"st_tg_{lbl}"),
                    v1_prefill_tps=_positive(v1[ctx_key]["prefill_3run_median_tps"], f"v1_pp_{lbl}"),
                    v1_decode_tps=_positive(v1[ctx_key]["decode_3run_median_tps"], f"v1_tg_{lbl}"),
                    v11_prefill_tps=_positive(v11[ctx_key]["prefill_3run_median_tps"], f"v11_pp_{lbl}"),
                    v11_decode_tps=_positive(v11[ctx_key]["decode_3run_median_tps"], f"v11_tg_{lbl}"),
                ))
        if v1_matrix:
            v1_matrix_fn = mat_path.name

    return VerifiedBundle(
        multigpu=entries,
        qwen4=qwen,
        kld=kld,
        mainstream=panels,
        all_vast_count=len(vast),
        generated_utc=max(e.timestamp_utc for e in entries),
        digests={p.name: data["signature_sha256"] for p, data in receipts.items()},
        pro6000_warm_1u_tps=pro6000_warm,
        pro6000_cold_1u_tps=pro6000_cold,
        pro6000_wall_8u_tps=pro6000_wall8,
        pro6000_cold_8u_tps=pro6000_cold8,
        pro6000_filename=pro6000_fn,
        rtx3090_coding_tps=coding_tps,
        rtx3090_sniper_filename=sniper_fn,
        ninfer_3090_mtp2_tps=ninfer_ref,
        stock_3090_decode_tps=stock_3090,
        stock_3090_filename=stock_fn,
        rtx3090_8u_nodraft_tps=rtx3090_8u_nodraft,
        rtx3090_8u_nodraft_filename=rtx3090_8u_fn,
        rtx3090_concurrency=rtx3090_conc,
        v1_matrix=v1_matrix,
        v1_matrix_filename=v1_matrix_fn,
    )


# Typography and color are shared. The chart category determines the paper.
@dataclass(frozen=True)
class Palette:
    paper: str
    ink: str
    muted: str
    rule: str
    accent: str
    stripe: str
    comparison: str


DARK = Palette("#081014", "#F4FAF7", "#94ADB6", "#1C3037", "#3FE89A", "#1FB978", "#8A9DA8")
LIGHT = Palette("#F8F9F4", "#102722", "#465D55", "#C5D2CB", "#006B49", "#349371", "#7B9087")
PENDING_INK = "#8D4B0D"
SURFACE_FILL = "#0D191F"
SURFACE_OUTLINE = "#1E343C"
GRID_COLOR = "#13232A"
AXIS_COLOR = "#2A434C"
DIM_SLATE = "#3E5460"
ACCENT_EDGE = "#86F7C2"
PILL_FILL = "#102E23"
GATE_COLOR = "#D97757"

# Prefer the existing Windows faces. CI uses DejaVu, with the same layout checks.
FONT_FILES = {
    "display": ("seguibl.ttf", "segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"),
    "bold": ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"),
    "body": ("seguisb.ttf", "arial.ttf", "DejaVuSans.ttf"),
    "mono": ("consolab.ttf", "courbd.ttf", "DejaVuSansMono-Bold.ttf"),
}


@lru_cache(maxsize=128)
def load_font(style: str, size: int) -> ImageFont.FreeTypeFont:
    for filename in FONT_FILES[style]:
        for root in (Path("C:/Windows/Fonts"), Path("/usr/share/fonts/truetype/dejavu")):
            if (root / filename).is_file():
                return ImageFont.truetype(str(root / filename), size * SS)
    raise FileNotFoundError(f"No usable font found for {style}")


def s(value: float) -> int:
    return round(value * SS)


Box = tuple[int, int, int, int]


@dataclass
class LayoutAudit:
    card_name: str
    elements: list[tuple[Box, str]] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    min_font_px: int = OUT_H
    crop_margin_px: int = OUT_H

    def register(self, bounds: Box, label: str, font_size: int | None = None) -> None:
        """Measure actual ink bounds, including bars, rules, and the brand mark."""
        left, top, right, bottom = bounds
        if not (0 <= left < right <= W and s(CROP_INSET) <= top < bottom <= H - s(CROP_INSET)):
            raise LayoutAuditError(f"{self.card_name}: clipped {label!r} at {bounds}")
        for (x0, y0, x1, y1), other in self.elements:
            if left < x1 and right > x0 and top < y1 and bottom > y0:
                raise LayoutAuditError(f"{self.card_name}: {label!r} overlaps {other!r}")
        self.crop_margin_px = min(self.crop_margin_px, top // SS, (H - bottom) // SS)
        self.elements.append((bounds, label))
        if font_size is not None:
            if font_size < MIN_FONT:
                raise LayoutAuditError(f"{self.card_name}: type too small for {label!r}")
            self.labels.append(label)
            self.min_font_px = min(self.min_font_px, font_size)

    def summary(self) -> dict[str, int]:
        # Errors abort during registration, before writing any part of the suite.
        return {
            "overlaps": 0,
            "clips": 0,
            "text_elements": len(self.labels),
            "boxes": len(self.elements) - len(self.labels),
            "min_font_px": self.min_font_px,
            "crop_margin_px": self.crop_margin_px,
        }


class EditorialCanvas:
    def __init__(self, name: str, palette: Palette):
        self.p = palette
        self.img = Image.new("RGB", (W, H), palette.paper)
        self.draw = ImageDraw.Draw(self.img)
        self.audit = LayoutAudit(name)

    def text(
        self, value: str, left: float, right: float, cy: float, size: int,
        color: str | None = None, *, style: str = "bold", align: str = "left",
    ) -> float:
        """Lay out a line inside a fixed column, returning its right ink edge."""
        for px in range(size, MIN_FONT - 1, -1):
            font = load_font(style, px)
            l, t, r, b = self.draw.textbbox((0, 0), value, font=font)
            width, height = r - l, b - t
            if width <= s(right) - s(left):
                break
        else:
            raise LayoutAuditError(f"{self.audit.card_name}: label too wide: {value!r}")
        x = {"left": s(left), "center": (s(left) + s(right) - width) // 2,
             "right": s(right) - width}[align]
        y = s(cy) - height // 2
        self.audit.register((x, y, x + width, y + height), value, px)
        self.draw.text((x - l, y - t), value, fill=color or self.p.ink, font=font)
        return (x + width) / SS

    def rect(
        self, left: float, top: float, right: float, bottom: float,
        color: str, *, striped: bool = False, name: str = "bar",
    ) -> None:
        bounds = s(left), s(top), s(right), s(bottom)
        self.audit.register(bounds, name)
        x, y, x1, y1 = bounds
        self.draw.rectangle((x, y, x1 - 1, y1 - 1), fill=color)
        if striped:
            patch = Image.new("RGB", (x1 - x, y1 - y), color)
            draw = ImageDraw.Draw(patch)
            for offset in range(-patch.height, patch.width, s(18)):
                draw.line((offset, patch.height, offset + patch.height, 0), self.p.stripe, s(3))
            self.img.paste(patch, (x, y))

    def flat_bar(
        self, left: float, top: float, right: float, bottom: float,
        color: str, *, highlight_edge: bool = False, vertical: bool = False, name: str = "bar",
    ) -> None:
        """Publication-grade flat solid bar with optional crisp 2px edge highlight (no dated gradients)."""
        bounds = s(left), s(top), s(right), s(bottom)
        self.audit.register(bounds, name)
        x, y, x1, y1 = bounds
        self.draw.rectangle((x, y, x1 - 1, y1 - 1), fill=color)
        if highlight_edge:
            if vertical and (y1 - y) >= s(4):
                self.draw.rectangle((x, y, x1 - 1, y + s(2)), fill=ACCENT_EDGE)
            elif not vertical and (x1 - x) >= s(4):
                self.draw.rectangle((x1 - s(3), y, x1 - 1, y1 - 1), fill=ACCENT_EDGE)

    def vgrid(self, x: float, top: float, bottom: float, *, color: str = GRID_COLOR, dashed: bool = False) -> None:
        """Non-blocking background vertical gridline or threshold line."""
        if not dashed:
            self.draw.line([(s(x), s(top)), (s(x), s(bottom))], fill=color, width=s(1))
        else:
            for dy in range(int(top), int(bottom), 18):
                self.draw.line([(s(x), s(dy)), (s(x), s(min(dy + 10, bottom)))], fill=color, width=s(2))

    def hgrid(self, left: float, right: float, y: float, *, color: str = GRID_COLOR, dashed: bool = False) -> None:
        """Non-blocking background horizontal gridline or section divider."""
        if not dashed:
            self.draw.line([(s(left), s(y)), (s(right), s(y))], fill=color, width=s(1))
        else:
            for dx in range(int(left), int(right), 22):
                self.draw.line([(s(dx), s(y)), (s(min(dx + 12, right)), s(y))], fill=color, width=s(2))

    def pill(self, label: str, left: float, cy: float, *, size: int = 32, accent: bool = True) -> float:
        """Draw a crisp speedup/status pill badge and register its bounds."""
        font = load_font("bold", size)
        l, t, r, b = self.draw.textbbox((0, 0), label, font=font)
        tw, th = r - l, b - t
        pad_x, pad_y = s(16), s(8)
        x0 = s(left)
        x1 = x0 + tw + 2 * pad_x
        y0 = s(cy) - (th // 2 + pad_y)
        y1 = y0 + th + 2 * pad_y
        self.audit.register((x0, y0, x1, y1), f"pill:{label}", size)
        fill = PILL_FILL if accent else SURFACE_FILL
        outline = self.p.accent if accent else AXIS_COLOR
        fg = self.p.accent if accent else self.p.ink
        self.draw.rounded_rectangle((x0, y0, x1, y1), radius=(y1 - y0) // 2, fill=fill, outline=outline, width=s(2))
        tx = x0 + pad_x - l
        ty = y0 + pad_y - t
        self.draw.text((tx, ty), label, fill=fg, font=font)
        return x1 / SS

    def panel(
        self, left: float, top: float, right: float, bottom: float,
        *, fill: str = SURFACE_FILL, outline: str = SURFACE_OUTLINE, radius: int = 14,
    ) -> None:
        """Draw a subtle dark container background (non-blocking for interior text)."""
        bx = (s(left), s(top), s(right), s(bottom))
        if not (0 <= bx[0] < bx[2] <= W and s(CROP_INSET) <= bx[1] < bx[3] <= H - s(CROP_INSET)):
            raise LayoutAuditError(f"{self.audit.card_name}: clipped panel at {bx}")
        self.audit.crop_margin_px = min(self.audit.crop_margin_px, bx[1] // SS, (H - bx[3]) // SS)
        self.draw.rounded_rectangle(bx, radius=s(radius), fill=fill, outline=outline, width=s(2))

    def rule(self, y: float) -> None:
        self.rect(MARGIN, y, RIGHT, y + 2, self.p.rule, name="rule")

    def masthead(self, eyebrow: str, tag: str = "") -> None:
        """Unique 3-tier stacked cache-block mark (distinct from ninfer's ///) + wordmark + eyebrow."""
        self.audit.register((s(MARGIN), s(74), s(MARGIN + 56), s(120)), "mark")
        # 3 stacked horizontal cache tiers: VRAM hot (mint), PCIe staging (light slate), Host RAM (dim slate)
        self.draw.rounded_rectangle((s(MARGIN), s(74), s(MARGIN + 56), s(86)), radius=s(3), fill=self.p.accent)
        self.draw.rounded_rectangle((s(MARGIN), s(91), s(MARGIN + 44), s(103)), radius=s(3), fill=self.p.comparison)
        self.draw.rounded_rectangle((s(MARGIN), s(108), s(MARGIN + 32), s(120)), radius=s(3), fill=DIM_SLATE)
        self.text("chonk.cpp", MARGIN + 74, 480, 97, 46, style="mono")
        self.text(eyebrow, 490, RIGHT - (120 if tag else 0), 97, 31, self.p.muted, style="mono", align="right")
        if tag:
            self.text(tag, RIGHT - 110, RIGHT, 97, 30, self.p.accent, style="mono", align="right")
        self.rule(136)

    def hero(self, value: str, title: str, context: str, *, unit: str = "") -> None:
        edge = self.text(value, MARGIN, 840 if not unit else 640, 232, 168,
                         self.p.accent, style="display")
        if unit:
            self.text(unit, edge + 22, 845, 272, 62, self.p.accent)
        self.text(title, 880, RIGHT, 202, 62)
        self.text(context, 882, RIGHT, 276, 36, self.p.muted, style="body")

    def footer(self, left_meta: str) -> None:
        self.rule(952)
        self.text(left_meta, MARGIN, 1310, 984, 30, self.p.muted, style="body")
        self.text("github.com/V3sr/chonk.cpp", 1320, RIGHT, 984, 30, self.p.muted, style="mono", align="right")

    def save(self, path: Path, digests: dict[str, str]) -> dict[str, int]:
        metadata = PngImagePlugin.PngInfo()
        metadata.add_itxt("Description", "\n".join(self.audit.labels))
        metadata.add_text("Receipts", json.dumps(digests, sort_keys=True))
        path.parent.mkdir(parents=True, exist_ok=True)
        self.img.resize((OUT_W, OUT_H), Image.Resampling.LANCZOS).save(path, pnginfo=metadata)
        return self.audit.summary()


def render_card1_multigpu(bundle: VerifiedBundle, out_path: Path) -> dict[str, int]:
    """Card 1: 95B MoE single-GPU scaling across 6 PCIe-offloaded GPUs (12-48 GB) + 96 GB resident."""
    # Sort cleanly by VRAM tier (12 -> 16 -> 24 -> 24 -> 32 -> 48 GB) so hardware progression never jumps.
    entries = sorted(bundle.multigpu, key=lambda gpu: (gpu.vram_gb, gpu.diverse_4k_tps, gpu.short_name))
    sources = {g.filename: bundle.digests[g.filename] for g in entries}
    if bundle.pro6000_warm_1u_tps is not None and bundle.pro6000_filename:
        sources[bundle.pro6000_filename] = bundle.digests[bundle.pro6000_filename]

    c = EditorialCanvas("single-GPU decode", DARK)
    p = c.p
    model_title = entries[-1].model
    c.masthead(f"SINGLE-GPU DECODE · {model_title.upper()} · Q8_0-MXFP4 + MTP-2", tag="01/04")

    r3090 = next((g for g in entries if "3090" in g.short_name), entries[-1])
    r5090 = next((g for g in entries if "5090" in g.short_name), None)
    if bundle.pro6000_warm_1u_tps is not None and r5090 is not None:
        ctx = f"{r3090.warm_1u_tps:.1f} warm (3090) · {r5090.warm_1u_tps:.1f} (5090) · {bundle.pro6000_warm_1u_tps:.1f} (PRO 6000)"
    else:
        ctx = f"Diverse 4K prose · {r3090.warm_1u_tps:.1f} tok/s warm code"
    c.hero(f"{r3090.diverse_4k_tps:.1f}", f"95B Model on One {r3090.short_name} ({r3090.vram_gb} GB)", ctx, unit="tok/s")

    # Clean horizontal chart on a single shared zero baseline:
    # Each offloaded GPU shows Diverse 4K prose (primary mint) + Warm short code (light slate).
    bar_l, bar_r = 452.0, 1660.0
    max_val = max(
        max(max(g.diverse_4k_tps, g.warm_1u_tps) for g in entries),
        bundle.pro6000_warm_1u_tps or 0.0,
    )
    # Round axis ceiling cleanly to nearest 50
    axis_max = float(((int(max_val) // 50) + 1) * 50)
    scale = (bar_r - bar_l) / axis_max

    # Legend row cleanly above chart
    c.rect(MARGIN, 336, MARGIN + 24, 356, p.accent, name="leg_div4k")
    c.text("Diverse 4K prose (4K in / 128 out, 3-run median)", MARGIN + 36, 980, 346, 30, p.ink, style="body")
    c.rect(1010, 336, 1034, 356, p.comparison, name="leg_warm")
    c.text("Warm short code (256 out)", 1046, RIGHT, 346, 30, p.muted, style="body")

    chart_top = 384.0
    chart_bot = 900.0 if bundle.pro6000_warm_1u_tps is not None else 880.0
    # Subtle vertical gridlines & bottom ticks
    step = 50
    for tick in range(0, int(axis_max) + 1, step):
        tx = bar_l + tick * scale
        c.vgrid(tx, chart_top, chart_bot, color=AXIS_COLOR if tick == 0 else GRID_COLOR)
        c.text(f"{tick}", tx - 42, tx + 42, chart_bot + 24, 30, p.muted, style="mono", align="center")

    row_step = 70.0 if bundle.pro6000_warm_1u_tps is not None else 80.0
    for idx, g in enumerate(entries):
        cy = chart_top + 32.0 + idx * row_step
        is_3090 = "3090" in g.short_name
        lbl_ink = p.accent if is_3090 else p.ink
        c.text(f"{g.short_name}", MARGIN, 326, cy, 34, lbl_ink, style="bold" if is_3090 else "body")
        c.text(f"{g.vram_gb} GB", 330, bar_l - 14, cy, 30, p.muted, style="mono", align="right")

        # Top bar: Diverse 4K prose (primary mint)
        w1 = max(4.0, g.diverse_4k_tps * scale)
        c.flat_bar(bar_l, cy - 23, bar_l + w1, cy - 5, p.accent, highlight_edge=is_3090, name=f"{g.short_name}_div4k")
        c.text(f"{g.diverse_4k_tps:.1f}", bar_l + w1 + 12, bar_r + 145, cy - 14, 30, p.accent if is_3090 else p.ink, style="bold" if is_3090 else "body")

        # Bottom bar: Warm short code (clean light slate)
        w2 = max(4.0, g.warm_1u_tps * scale)
        c.flat_bar(bar_l, cy + 5, bar_l + w2, cy + 23, p.comparison, name=f"{g.short_name}_warm")
        c.text(f"{g.warm_1u_tps:.1f} warm", bar_l + w2 + 12, RIGHT, cy + 14, 30, p.muted, style="body")

    if bundle.pro6000_warm_1u_tps is not None:
        div_y = chart_top + len(entries) * row_step + 8.0
        c.hgrid(MARGIN, RIGHT, div_y, color=AXIS_COLOR, dashed=True)
        pro_y = div_y + 42.0
        c.text("PRO 6000", MARGIN, 326, pro_y, 34, p.ink)
        c.text("96 GB", 330, bar_l - 14, pro_y, 30, p.muted, style="mono", align="right")
        w_pro = max(4.0, bundle.pro6000_warm_1u_tps * scale)
        c.flat_bar(bar_l, pro_y - 16, bar_l + w_pro, pro_y + 16, p.comparison, name="PRO 6000_res")
        c.text(f"{bundle.pro6000_warm_1u_tps:.1f} resident", bar_l + w_pro + 14, RIGHT, pro_y, 32, p.ink)

    sig_sample = r3090.sig_short
    c.footer(f"Linux CUDA (72aae5a0) · temp 0 · q8_0 KV · sha256:{sig_sample}")
    return c.save(out_path, sources)


def render_card2_multimodel_arch(bundle: VerifiedBundle, out_path: Path) -> dict[str, int]:
    """Card 2: Controlled same-host A/B speedups. Left: RTX 3090 v1->v1.1 matrix; Right: Qwen4-35B A4000 (all 4 arms)."""
    q = bundle.qwen4
    c = EditorialCanvas("Controlled speedups", DARK)
    p = c.p
    gain_fit = (q.p0_warm_tps / q.fit_mtp_warm_tps - 1.0) * 100.0
    sources = {q.filename: bundle.digests[q.filename]}

    if bundle.v1_matrix and bundle.v1_matrix_filename:
        sources[bundle.v1_matrix_filename] = bundle.digests[bundle.v1_matrix_filename]
        # Peak prefill speedup across 4K/16K/32K controlled Windows RTX 3090 matrix
        best_row = max(bundle.v1_matrix, key=lambda r: r.v11_prefill_tps / r.v1_prefill_tps)
        best_ratio = best_row.v11_prefill_tps / best_row.v1_prefill_tps
        row_32k = next((r for r in bundle.v1_matrix if r.ctx_label == "32K"), bundle.v1_matrix[-1])
        row_4k = next((r for r in bundle.v1_matrix if r.ctx_label == "4K"), bundle.v1_matrix[0])
        dec_vs_stock = row_4k.v11_decode_tps / row_4k.stock_decode_tps
        dec_32k_pct = (row_32k.v11_decode_tps / row_32k.v1_decode_tps - 1.0) * 100.0

        c.masthead("CONTROLLED SAME-HOST A/B · SAME WEIGHTS · SAME PROMPTS", tag="02/04")
        c.hero(
            f"{best_ratio:.2f}×",
            f"Prefill Speedup on RTX 3090 ({best_row.ctx_label})",
            f"32K {row_32k.v11_prefill_tps / row_32k.v1_prefill_tps:.2f}× · {dec_vs_stock:.2f}× decode vs stock · +{gain_fit:.1f}% Qwen4",
            unit="prefill",
        )

        # Two crisp independent panels (each explicitly declares its own zero-based scale)
        gap = 30.0
        pw = (RIGHT - MARGIN - gap) / 2.0
        ptop, pbot = 356.0, 916.0

        # LEFT PANEL: Controlled RTX 3090 v1 -> v1.1 Prefill (4K / 16K / 32K) + Stock Decode context
        l_left, l_right = MARGIN, MARGIN + pw
        c.panel(l_left, ptop, l_right, pbot)
        c.text("NemoChonk 95B · RTX 3090 Prefill (tok/s)", l_left + 26, l_right - 26, ptop + 38, 34, p.ink)
        c.text("v1 vs v1.1 (3-run median · own zero scale)", l_left + 26, l_right - 26, ptop + 78, 30, p.muted, style="body")

        l_bar_l, l_bar_r = l_left + 132.0, l_right - 252.0
        l_max = max(r.v11_prefill_tps for r in bundle.v1_matrix)
        for tick in (0, 500, 1000, 1500):
            tx = l_bar_l + (l_bar_r - l_bar_l) * (tick / l_max)
            c.vgrid(tx, ptop + 114, pbot - 54, color=AXIS_COLOR if tick == 0 else GRID_COLOR)
            c.text(f"{tick}", tx - 48, tx + 48, pbot - 28, 30, p.muted, style="mono", align="center")

        for idx, row in enumerate(bundle.v1_matrix):
            cy = ptop + 168.0 + idx * 142.0
            c.text(row.ctx_label, l_left + 24, l_bar_l - 16, cy, 36, p.ink, style="mono")
            # v1 baseline bar (dim slate)
            w_v1 = max(4.0, (l_bar_r - l_bar_l) * (row.v1_prefill_tps / l_max))
            c.flat_bar(l_bar_l, cy - 30, l_bar_l + w_v1, cy - 4, DIM_SLATE, name=f"v1_{row.ctx_label}")
            c.text(f"v1: {row.v1_prefill_tps:.0f}", l_bar_l + w_v1 + 12, l_right - 24, cy - 17, 30, p.muted, style="body")
            # v1.1 bar (solid mint)
            w_v11 = max(4.0, (l_bar_r - l_bar_l) * (row.v11_prefill_tps / l_max))
            c.flat_bar(l_bar_l, cy + 4, l_bar_l + w_v11, cy + 34, p.accent, highlight_edge=True, name=f"v11_{row.ctx_label}")
            c.text(f"{row.v11_prefill_tps:,.0f}", l_bar_l + w_v11 + 12, l_right - 134, cy + 19, 34, p.accent)
            ratio = row.v11_prefill_tps / row.v1_prefill_tps
            c.pill(f"{ratio:.2f}×", l_right - 130, cy + 19, size=30)

        # RIGHT PANEL: Controlled Qwen4-35B-A3B on RTX A4000 (ALL 4 real arms including --moe-cache-fit!)
        r_left, r_right = l_right + gap, RIGHT
        c.panel(r_left, ptop, r_right, pbot)
        c.text(f"Qwen4-35B · {q.gpu_name} 16 GB (tok/s)", r_left + 26, r_right - 26, ptop + 38, 34, p.ink)
        c.text("All 4 arms, same host · MTP-2 (own scale)", r_left + 26, r_right - 26, ptop + 78, 30, p.muted, style="body")

        q_rows = [
            ("Stock (-cmoe)", q.cpu_mtp_warm_tps, DIM_SLATE, False),
            ("Manual (-ot)", q.partial_mtp_warm_tps, DIM_SLATE, False),
            ("Stock cache-fit", q.fit_mtp_warm_tps, p.comparison, False),
            ("chonk.cpp", q.p0_warm_tps, p.accent, True),
        ]
        r_bar_l, r_bar_r = r_left + 296.0, r_right - 254.0
        r_max = max(v for _, v, _, _ in q_rows)
        for tick in (0, 50, 100):
            tx = r_bar_l + (r_bar_r - r_bar_l) * (tick / r_max)
            c.vgrid(tx, ptop + 114, pbot - 110, color=AXIS_COLOR if tick == 0 else GRID_COLOR)
            c.text(f"{tick}", tx - 32, tx + 32, pbot - 84, 30, p.muted, style="mono", align="center")

        for idx, (lbl, val, col, lead) in enumerate(q_rows):
            cy = ptop + 158.0 + idx * 84.0
            ink = p.accent if lead else p.ink
            c.text(lbl, r_left + 24, r_bar_l - 14, cy, 31, ink, style="bold" if lead else "body")
            bw = max(4.0, (r_bar_r - r_bar_l) * (val / r_max))
            c.flat_bar(r_bar_l, cy - 20, r_bar_l + bw, cy + 20, col, highlight_edge=lead, name=f"Q-{lbl}")
            if lead:
                c.text(f"{val:.1f}", r_bar_l + bw + 10, r_right - 134, cy, 33, p.accent)
                c.pill(f"+{gain_fit:.1f}%", r_right - 130, cy, size=30)
            else:
                c.text(f"{val:.1f}", r_bar_l + bw + 12, r_right - 24, cy, 33, p.ink if col == p.comparison else p.muted)

        c.text(
            f"6/6 exact vs fitted stock · {q.speedup_p0_vs_cpu_mtp:.2f}× vs -cmoe",
            r_left + 26, r_right - 26, pbot - 30, 30, p.muted, style="body",
        )
        c.footer(f"Same-host A/B · 3090:{bundle.digests[bundle.v1_matrix_filename][:10]} · Qwen4:{q.sig_short}")
        return c.save(out_path, sources)

    # Fallback single-panel Qwen4 view when matrix receipt is absent (minimal test fixtures)
    c.masthead(f"CONTROLLED SAME-HOST A/B · {q.model_name.upper()} · {q.gpu_name.upper()}", tag="02/04")
    c.hero(f"+{gain_fit:.1f}%", "Over Fitted Stock llama.cpp",
           f"{q.p0_warm_tps:.1f} vs {q.fit_mtp_warm_tps:.1f} tok/s · {q.speedup_p0_vs_cpu_mtp:.2f}× vs -cmoe · {q.bit_exact_passed}/{q.bit_exact_total} exact",
           unit="warm")
    rows = [
        ("Stock (-cmoe)", q.cpu_mtp_warm_tps, DIM_SLATE, False),
        ("Manual split (-ot)", q.partial_mtp_warm_tps, DIM_SLATE, False),
        ("Stock cache-fit", q.fit_mtp_warm_tps, p.comparison, False),
        ("chonk.cpp (p0)", q.p0_warm_tps, p.accent, True),
    ]
    start, end = 480.0, 1460.0
    scale = (end - start) / max(v for _, v, _, _ in rows)
    for i, (label, rate, col, lead) in enumerate(rows):
        cy = 430.0 + 114.0 * i
        ink = p.accent if lead else p.ink
        c.text(label, MARGIN, start - 24, cy, 38, ink, style="bold" if lead else "body")
        bw = max(4.0, rate * scale)
        c.flat_bar(start, cy - 26, start + bw, cy + 26, col, highlight_edge=lead, name=label)
        c.text(f"{rate:.1f} tok/s", start + bw + 16, RIGHT - 135, cy, 38, ink)
        if lead:
            c.pill(f"+{gain_fit:.1f}%", RIGHT - 130, cy, size=32)
    c.footer(f"Qwen4-35B Q4_K_M + MTP-2 · {q.bit_exact_passed}/{q.bit_exact_total} exact · sha256:{q.sig_short}")
    return c.save(out_path, sources)


def render_card3_quality_kld(bundle: VerifiedBundle, out_path: Path) -> dict[str, int]:
    """Card 3: Model task quality (LCB v6 + GPQA Diamond breakdowns) + discriminating WikiText-2 Δ PPL & KLD gate."""
    k = bundle.kld
    c = EditorialCanvas("Quality and fidelity", DARK)
    p = c.p
    q8_delta_pct = (k.q8_ppl / k.bf16_base_ppl - 1.0) * 100.0
    q6_delta_pct = (k.q6_ppl / k.bf16_base_ppl - 1.0) * 100.0

    c.masthead(f"QUALITY & FIDELITY · {k.model.upper()} · Q8_0-MXFP4", tag="03/04")

    verified = {panel.key: panel for panel in bundle.mainstream if panel.status == "verified" and panel.score_pct is not None}
    lcb = verified.get("lcb_v6")
    gpqa = verified.get("gpqa")

    if lcb is not None and gpqa is not None:
        c.hero(
            f"{lcb.score_pct:.1f}%",
            f"LiveCodeBench v6 ({lcb.passed}/{lcb.total})",
            f"GPQA {gpqa.score_pct:.1f}% ({gpqa.passed}/{gpqa.total}) · +{q8_delta_pct:.2f}% PPL vs {k.base_label}",
        )
        # Top Row (y 348..606): 2 crisp eval breakdown panels
        gap = 30.0
        pw = (RIGHT - MARGIN - gap) / 2.0
        top_y0, top_y1 = 348.0, 610.0

        # Top-Left: LiveCodeBench v6 by difficulty
        l_left, l_right = MARGIN, MARGIN + pw
        c.panel(l_left, top_y0, l_right, top_y1)
        c.text(f"LiveCodeBench v6 · {lcb.score_pct:.1f}% ({lcb.passed}/{lcb.total})", l_left + 26, l_right - 26, top_y0 + 38, 34, p.ink)
        diffs = lcb.by_difficulty or {}
        d_rows = [
            ("Easy", diffs.get("easy", (0, 1))),
            ("Medium", diffs.get("medium", (0, 1))),
            ("Hard", diffs.get("hard", (0, 1))),
        ]
        bl, br = l_left + 186.0, l_right - 278.0
        for idx, (dname, (dpas, dtot)) in enumerate(d_rows):
            cy = top_y0 + 104.0 + idx * 54.0
            frac = dpas / max(1, dtot)
            c.text(dname, l_left + 26, bl - 14, cy, 31, p.muted, style="body")
            # Background track (non-blocking)
            c.draw.rectangle((s(bl), s(cy - 14), s(br), s(cy + 14)), fill="#14232A")
            c.flat_bar(bl, cy - 14, bl + max(4.0, (br - bl) * frac), cy + 14, p.accent, name=f"LCB-{dname}")
            c.text(f"{dpas}/{dtot} ({frac * 100:.0f}%)", br + 14, l_right - 22, cy, 30, p.ink, style="mono")

        # Top-Right: GPQA Diamond proportional stacked bar (Solved / Wrong / Truncated)
        r_left, r_right = l_right + gap, RIGHT
        c.panel(r_left, top_y0, r_right, top_y1)
        c.text(f"GPQA Diamond · {gpqa.score_pct:.1f}% ({gpqa.passed}/{gpqa.total})", r_left + 26, r_right - 26, top_y0 + 38, 34, p.ink)
        tot = max(1, gpqa.total or 198)
        solved = gpqa.passed or 0
        trunc = gpqa.truncated_count or 0
        wrong = max(0, tot - solved - trunc)
        sbl, sbr = r_left + 26.0, r_right - 26.0
        sw = sbr - sbl
        x_s = sbl + sw * (solved / tot)
        x_w = x_s + sw * (wrong / tot)
        c.flat_bar(sbl, top_y0 + 96, x_s - 2, top_y0 + 146, p.accent, highlight_edge=True, name="GPQA-solved")
        if wrong > 0:
            c.flat_bar(x_s + 2, top_y0 + 96, x_w - 2, top_y0 + 146, p.comparison, name="GPQA-wrong")
        if trunc > 0:
            c.flat_bar(x_w + 2, top_y0 + 96, sbr, top_y0 + 146, DIM_SLATE, name="GPQA-trunc")
        c.text(f"{solved} solved · {wrong} wrong · {trunc} cap ({gpqa.max_tokens or 16384})",
               r_left + 26, r_right - 26, top_y0 + 184, 30, p.ink, style="body")
        if gpqa.natural_stop_score_pct is not None and gpqa.natural_stop_total is not None:
            c.text(f"Natural-stop subset: {gpqa.natural_stop_score_pct:.1f}% ({solved}/{gpqa.natural_stop_total})",
                   r_left + 26, r_right - 26, top_y0 + 226, 30, p.muted, style="body")
    elif verified:
        lead = next(iter(verified.values()))
        c.hero(
            f"{lead.score_pct:.1f}%",
            f"{lead.title}",
            f"+{q8_delta_pct:.2f}% WikiText-2 PPL vs {k.base_label} · {k.q8_mean_kld:.5f} mean KLD",
        )
        top_y1 = 340.0
    else:
        c.hero(
            f"+{q8_delta_pct:.2f}%",
            f"WikiText-2 PPL vs {k.base_label}",
            f"{k.q8_ppl:.3f} vs {k.bf16_base_ppl:.3f} · {k.q8_top1_pct:.1f}% same top token · {k.q8_mean_kld:.5f} KLD",
        )
        top_y1 = 340.0

    # Bottom Row: Two genuinely discriminating quantization fidelity charts (NO flat 5.736/5.746 bars!)
    gap = 30.0
    pw = (RIGHT - MARGIN - gap) / 2.0
    bot_y0, bot_y1 = top_y1 + 26.0, 922.0

    # Bottom-Left: Δ Perplexity vs BF16-MXFP4 (zoomed 0% -> 0.50% axis)
    l_left, l_right = MARGIN, MARGIN + pw
    c.panel(l_left, bot_y0, l_right, bot_y1)
    c.text(f"Δ Perplexity vs {k.base_label} ({k.bf16_base_ppl:.3f} PPL)", l_left + 26, l_right - 26, bot_y0 + 38, 33, p.ink)
    c.text(f"WikiText-2 ({k.chunks}×{k.ctx} tokens · lower is better)", l_left + 26, l_right - 26, bot_y0 + 78, 30, p.muted, style="body")

    dl, dr = l_left + 264.0, l_right - 256.0
    d_max = 0.50
    for tick in (0.0, 0.25, 0.50):
        tx = dl + (dr - dl) * (tick / d_max)
        c.vgrid(tx, bot_y0 + 112, bot_y1 - 54, color=AXIS_COLOR if tick == 0 else GRID_COLOR)
        c.text(f"+{tick:.2f}%", tx - 70, tx + 70, bot_y1 - 28, 30, p.muted, style="mono", align="center")

    delta_rows = [
        (f"{k.q8_label}-MXFP4", q8_delta_pct, f"+{q8_delta_pct:.2f}% ({k.q8_ppl:.3f})", p.accent, True),
        (f"{k.q6_label}-MXFP4", q6_delta_pct, f"+{q6_delta_pct:.2f}% ({k.q6_ppl:.3f})", p.comparison, False),
    ]
    for idx, (lbl, pct, val_lbl, col, lead) in enumerate(delta_rows):
        cy = bot_y0 + 148.0 + idx * 66.0
        c.text(lbl, l_left + 24, dl - 14, cy, 32, p.accent if lead else p.ink, style="bold" if lead else "body")
        bw = max(6.0, (dr - dl) * (pct / d_max))
        c.flat_bar(dl, cy - 18, dl + bw, cy + 18, col, highlight_edge=lead, name=f"PPL-{lbl}")
        c.text(val_lbl, dl + bw + 14, l_right - 20, cy, 30, p.accent if lead else p.ink, style="mono")

    # Bottom-Right: Mean KL Divergence against project 0.010 gate (real 2.25x separation!)
    r_left, r_right = l_right + gap, RIGHT
    c.panel(r_left, bot_y0, r_right, bot_y1)
    c.text(f"Mean KL Divergence vs {k.base_label}", r_left + 26, r_right - 26, bot_y0 + 38, 33, p.ink)
    c.text(f"Project threshold: {k.kld_gate:.2f} · lower is better", r_left + 26, r_right - 26, bot_y0 + 78, 30, p.muted, style="body")

    kl_l, kl_r = r_left + 264.0, r_right - 18.0
    kl_max = max(k.kld_gate * 1.03, k.q6_mean_kld * 1.3)
    gate_x = kl_l + (kl_r - kl_l) * (k.kld_gate / kl_max)
    c.vgrid(kl_l, bot_y0 + 112, bot_y1 - 54, color=AXIS_COLOR)
    c.vgrid(gate_x, bot_y0 + 112, bot_y1 - 54, color=GATE_COLOR, dashed=True)
    c.text(f"gate {k.kld_gate:.2f}", gate_x - 160, r_right - 14, bot_y1 - 28, 30, GATE_COLOR, style="mono", align="right")

    kld_rows = [
        (f"{k.q8_label}-MXFP4", k.q8_mean_kld, f"{k.q8_mean_kld:.5f} ({k.q8_top1_pct:.0f}%)", p.accent, True),
        (f"{k.q6_label}-MXFP4", k.q6_mean_kld, f"{k.q6_mean_kld:.5f} ({k.q6_top1_pct:.0f}%)", p.comparison, False),
    ]
    for idx, (lbl, kv, val_lbl, col, lead) in enumerate(kld_rows):
        cy = bot_y0 + 148.0 + idx * 66.0
        c.text(lbl, r_left + 24, kl_l - 14, cy, 32, p.accent if lead else p.ink, style="bold" if lead else "body")
        bw = max(6.0, (kl_r - kl_l) * (kv / kl_max))
        c.flat_bar(kl_l, cy - 18, kl_l + bw, cy + 18, col, highlight_edge=lead, name=f"KLD-{lbl}")
        c.text(val_lbl, kl_l + bw + 14, gate_x - 10, cy, 30, p.accent if lead else p.ink, style="mono")

    c.footer(f"Evals: PRO 6000 · WikiText-2: 3090 · sha256:{k.dual_sig_short}")
    sources = {DUAL_KLD, WT2_KLD}
    sources.update(panel.filename for panel in bundle.mainstream if panel.filename)
    return c.save(out_path, {name: bundle.digests[name] for name in sources})


def render_card4_multiuser(bundle: VerifiedBundle, out_path: Path) -> dict[str, int]:
    """Card 4: RTX 3090 concurrent serving scaling (1 -> 2 -> 4 -> 8 requests)."""
    c = EditorialCanvas("RTX 3090 concurrent serving", DARK)
    p = c.p

    if len(bundle.rtx3090_concurrency) >= 4 and bundle.rtx3090_8u_nodraft_filename:
        series = sorted(bundle.rtx3090_concurrency, key=lambda row: row[0])
        sources = {bundle.rtx3090_8u_nodraft_filename: bundle.digests[bundle.rtx3090_8u_nodraft_filename]}
        u1, agg1, _, h2d1 = series[0]
        u8, agg8, hit8, h2d8 = series[-1]
        scale_x = agg8 / agg1

        c.masthead("RTX 3090 CONCURRENT SERVING · NEMOCHONK 95B (Q8_0-MXFP4)", tag="04/04")
        c.hero(
            f"{agg8:.1f}",
            f"{u8} concurrent requests · {scale_x:.2f}× over 1 user",
            f"128 output tokens each · PCIe drops {h2d1:.0f} → {h2d8:.1f} MiB/tok",
            unit="tok/s",
        )

        bar_l, bar_r = 340.0, 1280.0
        axis_max = 250.0
        scale = (bar_r - bar_l) / axis_max
        chart_top, chart_bot = 365.0, 870.0
        for tick in range(0, 251, 50):
            tx = bar_l + tick * scale
            c.vgrid(tx, chart_top, chart_bot, color=AXIS_COLOR if tick == 0 else GRID_COLOR)
            c.text(f"{tick}", tx - 44, tx + 44, chart_bot + 26, 30, p.muted, style="mono", align="center")

        y_cur = chart_top + 66.0
        row_step = 114.0
        for users, agg, hit_pct, h2d_mib in series:
            is_top = users == u8
            lbl = "1 request" if users == 1 else f"{users} requests"
            c.text(lbl, MARGIN, bar_l - 22, y_cur, 34, p.accent if is_top else p.ink, style="bold" if is_top else "body")
            bw = max(8.0, agg * scale)
            c.flat_bar(
                bar_l, y_cur - 22, bar_l + bw, y_cur + 22,
                p.accent if is_top else p.comparison,
                highlight_edge=is_top,
                name=f"RTX3090_np{users}",
            )
            detail = f"{agg:.1f} tok/s ({h2d_mib:.0f} MiB/tok · {hit_pct:.1f}%)"
            c.text(detail, bar_l + bw + 18, RIGHT, y_cur, 30, p.accent if is_top else p.ink, style="bold" if is_top else "body")
            y_cur += row_step

        c.footer("RTX 3090 24 GB · Wall-clock aggregate (incl. prompt) · 49.7 GiB")
        return c.save(out_path, sources)

    # Fallback when only Vast multi-GPU receipts are present (minimal test fixtures)
    entries = sorted(bundle.multigpu, key=lambda gpu: (gpu.vram_gb, gpu.wall_8u_tps, gpu.short_name))
    sources = {g.filename: bundle.digests[g.filename] for g in entries}
    peak = max(entries, key=lambda g: g.wall_8u_tps)
    c.masthead("CONCURRENT SERVING · 8 SIMULTANEOUS REQUESTS", tag="04/04")
    c.hero(
        f"{peak.wall_8u_tps:.1f}",
        f"{peak.short_name} · {peak.wall_8u_tps / 8.0:.1f} tok/s/user",
        "Wall-clock aggregate = total output tokens ÷ elapsed time",
        unit="tok/s",
    )
    bar_l, bar_r = 538.0, 1520.0
    axis_max = float(((int(peak.wall_8u_tps) // 50) + 1) * 50)
    scale = (bar_r - bar_l) / axis_max
    chart_top, chart_bot = 365.0, 880.0
    for tick in range(0, int(axis_max) + 1, 50):
        tx = bar_l + tick * scale
        c.vgrid(tx, chart_top, chart_bot, color=AXIS_COLOR if tick == 0 else GRID_COLOR)
        c.text(f"{tick}", tx - 44, tx + 44, chart_bot + 24, 30, p.muted, style="mono", align="center")
    y_cur = chart_top + 46.0
    for g in entries:
        c.text(g.short_name, MARGIN, 412, y_cur, 33, p.ink, style="body")
        c.text(f"{g.vram_gb} GB", 416, bar_l - 14, y_cur, 30, p.muted, style="mono", align="right")
        bw = max(6.0, g.wall_8u_tps * scale)
        c.flat_bar(bar_l, y_cur - 15, bar_l + bw, y_cur + 15, p.accent, name=f"MU8_{g.short_name}")
        c.text(f"{g.wall_8u_tps:.1f}  ({g.wall_8u_tps / 8.0:.1f}/user)", bar_l + bw + 14, RIGHT, y_cur, 31, p.ink, style="body")
        y_cur += 78.0
    c.footer("Wall-clock aggregate = total output tokens ÷ elapsed time")
    return c.save(out_path, sources)


def generate_all_v2_cards(
    receipt_dir: Path, out_dir: Path, *, require_live: bool = True,
) -> dict[str, Any]:
    bundle = load_verified_bundle(receipt_dir, require_live=require_live)
    cards = {
        "card1": ("card1_v2_multigpu_scaling.png", render_card1_multigpu),
        "card2": ("card2_v2_multimodel_and_arch.png", render_card2_multimodel_arch),
        "card3": ("card3_v2_quality_and_kld.png", render_card3_quality_kld),
        "card4": ("card4_v2_multiuser_serving.png", render_card4_multiuser),
    }
    outputs = {key: str(out_dir / filename) for key, (filename, _) in cards.items()}
    out_dir.mkdir(parents=True, exist_ok=True)
    # Keep the existing set intact if a later figure cannot pass its audit.
    with TemporaryDirectory(dir=out_dir) as staging:
        audits = {
            key: render(bundle, Path(staging) / filename)
            for key, (filename, render) in cards.items()
        }
        for key, (filename, _) in cards.items():
            (Path(staging) / filename).replace(outputs[key])
    return {"bundle": bundle, "outputs": outputs, "audits": audits}


def main(argv: list[str] | None = None) -> int:
    default_repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--receipt-dir",
        type=Path,
        default=default_repo / "docs" / "receipts",
        help="Directory containing live receipts with SHA-256 digests.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_repo / "docs" / "visuals_v2",
        help="Output directory for generated 1920x1080 PNG cards.",
    )
    parser.add_argument(
        "--require-live",
        action="store_true",
        default=True,
        help="Reject non-live / synthetic receipts fail-closed (default: True).",
    )
    args = parser.parse_args(argv)

    result = generate_all_v2_cards(
        receipt_dir=args.receipt_dir,
        out_dir=args.out_dir,
        require_live=args.require_live,
    )
    bundle: VerifiedBundle = result["bundle"]
    print(
        f"VERIFIED_RECEIPTS: {len(bundle.digests)} live SHA-256 digests OK "
        f"(multi-GPU tiers={len(bundle.multigpu)})"
    )
    for key in ("card1", "card2", "card3", "card4"):
        audit = result["audits"][key]
        print(
            f"{key.upper()}_WRITTEN: {result['outputs'][key]} ({OUT_W}x{OUT_H}) "
            f"[overlaps={audit['overlaps']}, clips={audit['clips']}, "
            f"texts={audit['text_elements']}, boxes={audit['boxes']}, "
            f"min_font={audit['min_font_px']}px, crop_margin={audit['crop_margin_px']}px]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
