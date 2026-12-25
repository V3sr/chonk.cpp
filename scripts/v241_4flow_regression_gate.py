#!/usr/bin/env python3
"""Fail-closed 4-flow user-regression gate (<= 3.0% max regression) for chonk.cpp v2.4.1+.

Enforces a strict regression ceiling across all four real user flows:
  1. cold_novel        : Unseen diverse prompt geomean (cache_prompt=false)
  2. long_ctx_decode   : Long-context prefill + decode at 64K-81K (p64k / p81k)
  3. cpu_mmproj_vision : CPU-mmproj (--mmproj --no-mmproj-offload) image+text decode
  4. iterative_edit    : Iterative code edit (192t refactor)

Supports:
  - Standalone 4-flow JSON schema (top-level or nested under "flows").
  - chonk.cpp v2.4 vast_v240_multimodel_bench.py receipt JSON schema, with optional
    --baseline-extra / --candidate-extra overlays for long_ctx_decode and cpu_mmproj_vision.
  - Optional --kld-gate enforcement:
      * default / lossless rows : KLD <= 0.000 (exact / unpruned) and no greedy mismatch
      * verified --chonk-fast   : KLD <= --max-fast-kld (default 0.015)
  - Built-in --self-test suite validating pass, p81k fail, vision fail, edit fail,
    missing/zero-tok fail-closed, v2.4 receipt parsing, and KLD gate checks.

Zero GPU usage, stdlib only, pure ASCII + LF.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


REQUIRED_FLOWS: tuple[str, ...] = (
    "cold_novel",
    "long_ctx_decode",
    "cpu_mmproj_vision",
    "iterative_edit",
)

FLOW_LABELS: dict[str, str] = {
    "cold_novel": "Cold Novel (geomean)",
    "long_ctx_decode": "Long-Ctx Decode (p81k)",
    "cpu_mmproj_vision": "CPU-mmproj Vision Decode",
    "iterative_edit": "Iterative Code Edit (192t)",
}

# Canonical key -> accepted input aliases in standalone or extended receipt JSONs.
FLOW_ALIASES: dict[str, tuple[str, ...]] = {
    "cold_novel": (
        "cold_novel",
        "cold_novel_geomean_tps",
        "cold_novel_tps",
        "cold",
    ),
    "long_ctx_decode": (
        "long_ctx_decode",
        "p81k",
        "long_context_decode",
        "long_ctx",
        "long_ctx_decode_tps",
        "p81k_decode_tps",
    ),
    "cpu_mmproj_vision": (
        "cpu_mmproj_vision",
        "cpu_mmproj",
        "vision_decode",
        "vision",
        "mmproj_cpu",
        "mmproj_vision",
        "cpu_mmproj_vision_tps",
    ),
    "iterative_edit": (
        "iterative_edit",
        "iterative_edit_geomean_tps",
        "iterative_edit_agg_tps",
        "iterative_code_edit",
        "code_edit",
        "edit",
    ),
}

# Value keys checked inside a flow dict, in priority order.
TPS_VALUE_KEYS: tuple[str, ...] = (
    "tps",
    "decode_tps",
    "tg_tps",
    "geomean_tps",
    "agg_tps",
    "tok_s",
    "tokens_per_second",
)

PP_VALUE_KEYS: tuple[str, ...] = (
    "pp_tps",
    "prefill_tps",
    "prompt_tps",
)


@dataclass(frozen=True)
class FlowSample:
    tps: float | None
    pp_tps: float | None = None
    source: str = ""
    error: str | None = None


@dataclass(frozen=True)
class NormalizedReceipt:
    schema: str
    label: str
    mode: str  # "lossless" | "chonk_fast" | "unknown"
    flows: dict[str, FlowSample]
    kld: float | None = None
    greedy_match: bool | None = None
    arm_error: str | None = None


@dataclass(frozen=True)
class FlowVerdict:
    flow: str
    label: str
    baseline_tps: float | None
    candidate_tps: float | None
    delta_pct: float | None
    min_delta_pct: float
    status: str  # "PASS" | "FAIL"
    reason: str
    baseline_pp_tps: float | None = None
    candidate_pp_tps: float | None = None
    pp_delta_pct: float | None = None


@dataclass(frozen=True)
class GateVerdict:
    verdict: str  # "PASS" | "FAIL"
    max_regression_pct: float
    kld_gate_enabled: bool
    kld_status: str  # "SKIPPED" | "PASS" | "FAIL"
    kld_reason: str
    baseline_label: str
    candidate_label: str
    candidate_mode: str
    candidate_kld: float | None
    flows: tuple[FlowVerdict, ...]
    failing_flows: tuple[str, ...]
    summary: str


def _parse_positive_float(value: Any) -> tuple[float | None, str | None]:
    if value is None or isinstance(value, bool):
        return None, "missing"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None, f"non_numeric({value!r})"
    if not math.isfinite(num):
        return None, f"non_finite({value!r})"
    if num <= 0.0:
        return None, f"non_positive({num})"
    return num, None


def _parse_nonneg_float(value: Any) -> tuple[float | None, str | None]:
    if value is None or isinstance(value, bool):
        return None, "missing"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None, f"non_numeric({value!r})"
    if not math.isfinite(num):
        return None, f"non_finite({value!r})"
    if num < 0.0:
        return None, f"negative({num})"
    return num, None


def _extract_flow_entry(raw: Any, flow_name: str, source: str) -> FlowSample:
    if isinstance(raw, dict):
        if raw.get("error"):
            return FlowSample(tps=None, source=source, error=f"flow_error({raw['error']})")
        preferred_keys = (
            f"{flow_name}_geomean_tps",
            f"{flow_name}_agg_tps",
            f"{flow_name}_tps",
            *TPS_VALUE_KEYS,
        )
        tps_val: Any = None
        tps_key = ""
        for key in preferred_keys:
            if key in raw and raw[key] is not None:
                tps_val = raw[key]
                tps_key = key
                break
        tps, err = _parse_positive_float(tps_val)
        pp_val: Any = None
        for pkey in (f"{flow_name}_pp_tps", *PP_VALUE_KEYS):
            if pkey in raw and raw[pkey] is not None:
                pp_val = raw[pkey]
                break
        pp_tps: float | None = None
        if pp_val is not None:
            parsed_pp, pp_err = _parse_positive_float(pp_val)
            if pp_err is not None:
                return FlowSample(
                    tps=tps,
                    pp_tps=None,
                    source=f"{source}.{tps_key or 'tps'}",
                    error=f"invalid_pp_tps({pp_err})",
                )
            pp_tps = parsed_pp
        return FlowSample(
            tps=tps,
            pp_tps=pp_tps,
            source=f"{source}.{tps_key}" if tps_key else source,
            error=err,
        )
    tps, err = _parse_positive_float(raw)
    return FlowSample(tps=tps, source=source, error=err)


def _normalize_mode(raw_mode: Any, arm_name: str = "") -> str:
    text = str(raw_mode or "").strip().lower()
    arm_low = arm_name.strip().lower()
    if "chonk_fast" in text or "chonk-fast" in text or "fast" == text or "chonk_fast" in arm_low:
        return "chonk_fast"
    if text in ("lossless", "exact", "default", "stock_llamacpp", "stock_equiv"):
        return "lossless"
    if "lossless" in arm_low or "stock" in arm_low:
        return "lossless"
    return "lossless" if not text else text


def _select_v24_arm(
    data: dict[str, Any],
    *,
    model_key: str | None,
    arm_name: str | None,
    role: str,
) -> tuple[str, dict[str, Any]]:
    models = data.get("models")
    if not isinstance(models, dict) or not models:
        raise ValueError(f"{role}: v2.4 receipt has empty or invalid 'models' map")

    if model_key is not None:
        if model_key not in models:
            avail = ", ".join(sorted(models.keys()))
            raise ValueError(f"{role}: model '{model_key}' not found in receipt (available: {avail})")
        chosen_model = model_key
    elif len(models) == 1:
        chosen_model = next(iter(models.keys()))
    else:
        avail = ", ".join(sorted(models.keys()))
        raise ValueError(f"{role}: receipt has multiple models ({avail}); pass --model")

    m_obj = models[chosen_model]
    if not isinstance(m_obj, dict):
        raise ValueError(f"{role}: model entry '{chosen_model}' is not an object")
    arms = m_obj.get("arms")
    if not isinstance(arms, list) or not arms:
        raise ValueError(f"{role}: model '{chosen_model}' has no arms")

    if arm_name is not None:
        matched = [a for a in arms if isinstance(a, dict) and a.get("arm") == arm_name]
        if not matched:
            avail_arms = ", ".join(str(a.get("arm", "?")) for a in arms if isinstance(a, dict))
            raise ValueError(f"{role}: arm '{arm_name}' not found in '{chosen_model}' (available: {avail_arms})")
        chosen_arm = matched[0]
    elif len(arms) == 1:
        chosen_arm = arms[0]
    else:
        # Prefer the primary lossless v2.4 arm if present, otherwise require explicit --arm.
        preferred = ("arm3_lossless_v240_full", "arm1_lossless_nodraft")
        chosen_arm = None
        for pname in preferred:
            for a in arms:
                if isinstance(a, dict) and a.get("arm") == pname:
                    chosen_arm = a
                    break
            if chosen_arm is not None:
                break
        if chosen_arm is None:
            avail_arms = ", ".join(str(a.get("arm", "?")) for a in arms if isinstance(a, dict))
            raise ValueError(
                f"{role}: model '{chosen_model}' has multiple arms ({avail_arms}); pass --arm"
            )

    label = f"{chosen_model}:{chosen_arm.get('arm', 'unknown')}"
    return label, chosen_arm


def _extract_kld(container: dict[str, Any]) -> float | None:
    for key in ("kld", "mean_kld", "kld_mean", "measured_kld"):
        if key in container and container[key] is not None:
            val, err = _parse_nonneg_float(container[key])
            if err is not None:
                raise ValueError(f"invalid {key}={container[key]!r} ({err})")
            return val
    return None


def _extract_flows_from_mapping(
    mapping: dict[str, Any],
    *,
    prefix: str,
) -> dict[str, FlowSample]:
    found: dict[str, FlowSample] = {}
    nested_flows = mapping.get("flows") if isinstance(mapping.get("flows"), dict) else {}
    nested_buckets = mapping.get("buckets") if isinstance(mapping.get("buckets"), dict) else {}

    for flow in REQUIRED_FLOWS:
        sample: FlowSample | None = None
        for alias in FLOW_ALIASES[flow]:
            if alias in nested_flows:
                sample = _extract_flow_entry(nested_flows[alias], flow, f"{prefix}.flows.{alias}")
                break
        if sample is None:
            for alias in FLOW_ALIASES[flow]:
                if alias in nested_buckets:
                    sample = _extract_flow_entry(nested_buckets[alias], flow, f"{prefix}.buckets.{alias}")
                    break
        if sample is None:
            for alias in FLOW_ALIASES[flow]:
                if alias in mapping:
                    sample = _extract_flow_entry(mapping[alias], flow, f"{prefix}.{alias}")
                    break
        if sample is not None:
            found[flow] = sample
    return found


def normalize_receipt(
    data: dict[str, Any],
    *,
    role: str,
    model_key: str | None = None,
    arm_name: str | None = None,
    extra: dict[str, Any] | None = None,
) -> NormalizedReceipt:
    if not isinstance(data, dict):
        raise ValueError(f"{role}: receipt root must be a JSON object")

    is_v24 = isinstance(data.get("models"), dict)
    arm_error: str | None = None
    greedy_match: bool | None = None

    if is_v24:
        label, arm_obj = _select_v24_arm(data, model_key=model_key, arm_name=arm_name, role=role)
        schema = "v24_multimodel_receipt"
        mode = _normalize_mode(arm_obj.get("mode"), str(arm_obj.get("arm", "")))
        if arm_obj.get("error"):
            arm_error = str(arm_obj["error"])
        if "greedy_match_vs_nodraft" in arm_obj and arm_obj["greedy_match_vs_nodraft"] is not None:
            greedy_match = bool(arm_obj["greedy_match_vs_nodraft"])
        flows = _extract_flows_from_mapping(arm_obj, prefix=label)
        # Also allow model-level or receipt-level extra flow records (e.g. p81k / vision attached to receipt).
        top_flows = _extract_flows_from_mapping(data, prefix="root")
        for k, v in top_flows.items():
            flows.setdefault(k, v)
        kld = _extract_kld(arm_obj)
        if kld is None:
            kld = _extract_kld(data)
    else:
        schema = "standalone_4flow"
        label = str(data.get("label") or data.get("name") or data.get("model") or role)
        mode = _normalize_mode(data.get("mode"), label)
        if data.get("error"):
            arm_error = str(data["error"])
        if "greedy_match_vs_nodraft" in data and data["greedy_match_vs_nodraft"] is not None:
            greedy_match = bool(data["greedy_match_vs_nodraft"])
        flows = _extract_flows_from_mapping(data, prefix=label)
        kld = _extract_kld(data)

    if extra is not None:
        if not isinstance(extra, dict):
            raise ValueError(f"{role}: extra overlay must be a JSON object")
        extra_flows = _extract_flows_from_mapping(extra, prefix="extra")
        flows.update(extra_flows)
        if kld is None:
            kld = _extract_kld(extra)
        if "mode" in extra and mode == "lossless":
            mode = _normalize_mode(extra.get("mode"), label)

    return NormalizedReceipt(
        schema=schema,
        label=label,
        mode=mode,
        flows=flows,
        kld=kld,
        greedy_match=greedy_match,
        arm_error=arm_error,
    )


def evaluate_gate(
    baseline: NormalizedReceipt,
    candidate: NormalizedReceipt,
    *,
    max_regression_pct: float = 3.0,
    kld_gate: bool = False,
    max_fast_kld: float = 0.015,
    max_lossless_kld: float = 0.0,
) -> GateVerdict:
    if not math.isfinite(max_regression_pct) or max_regression_pct < 0.0:
        raise ValueError(f"max_regression_pct must be finite and >= 0, got {max_regression_pct}")
    min_delta_pct = -float(max_regression_pct)

    flow_verdicts: list[FlowVerdict] = []
    failing_flows: list[str] = []

    for flow in REQUIRED_FLOWS:
        label = FLOW_LABELS[flow]
        b_sample = baseline.flows.get(flow)
        c_sample = candidate.flows.get(flow)

        if baseline.arm_error:
            flow_verdicts.append(FlowVerdict(
                flow=flow,
                label=label,
                baseline_tps=b_sample.tps if b_sample else None,
                candidate_tps=c_sample.tps if c_sample else None,
                delta_pct=None,
                min_delta_pct=min_delta_pct,
                status="FAIL",
                reason=f"BASELINE_ARM_ERROR: {baseline.arm_error}",
            ))
            failing_flows.append(flow)
            continue

        if candidate.arm_error:
            flow_verdicts.append(FlowVerdict(
                flow=flow,
                label=label,
                baseline_tps=b_sample.tps if b_sample else None,
                candidate_tps=c_sample.tps if c_sample else None,
                delta_pct=None,
                min_delta_pct=min_delta_pct,
                status="FAIL",
                reason=f"CANDIDATE_ARM_ERROR: {candidate.arm_error}",
            ))
            failing_flows.append(flow)
            continue

        if b_sample is None:
            flow_verdicts.append(FlowVerdict(
                flow=flow,
                label=label,
                baseline_tps=None,
                candidate_tps=c_sample.tps if c_sample else None,
                delta_pct=None,
                min_delta_pct=min_delta_pct,
                status="FAIL",
                reason="MISSING_BASELINE_FLOW",
            ))
            failing_flows.append(flow)
            continue

        if c_sample is None:
            flow_verdicts.append(FlowVerdict(
                flow=flow,
                label=label,
                baseline_tps=b_sample.tps,
                candidate_tps=None,
                delta_pct=None,
                min_delta_pct=min_delta_pct,
                status="FAIL",
                reason="MISSING_CANDIDATE_FLOW",
            ))
            failing_flows.append(flow)
            continue

        if b_sample.error or b_sample.tps is None or b_sample.tps <= 0.0:
            flow_verdicts.append(FlowVerdict(
                flow=flow,
                label=label,
                baseline_tps=b_sample.tps,
                candidate_tps=c_sample.tps,
                delta_pct=None,
                min_delta_pct=min_delta_pct,
                status="FAIL",
                reason=f"INVALID_BASELINE_THROUGHPUT({b_sample.error or 'le_zero'})",
            ))
            failing_flows.append(flow)
            continue

        if c_sample.error or c_sample.tps is None or c_sample.tps <= 0.0:
            flow_verdicts.append(FlowVerdict(
                flow=flow,
                label=label,
                baseline_tps=b_sample.tps,
                candidate_tps=c_sample.tps,
                delta_pct=None,
                min_delta_pct=min_delta_pct,
                status="FAIL",
                reason=f"INVALID_CANDIDATE_THROUGHPUT({c_sample.error or 'le_zero'})",
            ))
            failing_flows.append(flow)
            continue

        delta_pct = ((c_sample.tps - b_sample.tps) / b_sample.tps) * 100.0
        pp_delta_pct: float | None = None
        reasons: list[str] = []
        if flow == "long_ctx_decode":
            if b_sample.pp_tps is None or b_sample.pp_tps <= 0.0:
                reasons.append("MISSING_LONG_CTX_PP_TPS(baseline)")
            if c_sample.pp_tps is None or c_sample.pp_tps <= 0.0:
                reasons.append("MISSING_LONG_CTX_PP_TPS(candidate)")
        if b_sample.pp_tps is not None and b_sample.pp_tps > 0.0 and c_sample.pp_tps is not None and c_sample.pp_tps > 0.0:
            pp_delta_pct = ((c_sample.pp_tps - b_sample.pp_tps) / b_sample.pp_tps) * 100.0

        if delta_pct < min_delta_pct:
            reasons.append(f"DECODE_REGRESSION({delta_pct:+.2f}% < {min_delta_pct:+.2f}%)")
        if pp_delta_pct is not None and pp_delta_pct < min_delta_pct:
            reasons.append(f"PREFILL_REGRESSION({pp_delta_pct:+.2f}% < {min_delta_pct:+.2f}%)")

        status = "FAIL" if reasons else "PASS"
        if status == "FAIL":
            failing_flows.append(flow)
        flow_verdicts.append(FlowVerdict(
            flow=flow,
            label=label,
            baseline_tps=round(b_sample.tps, 4),
            candidate_tps=round(c_sample.tps, 4),
            delta_pct=round(delta_pct, 3),
            min_delta_pct=min_delta_pct,
            status=status,
            reason="; ".join(reasons) if reasons else "OK",
            baseline_pp_tps=round(b_sample.pp_tps, 3) if b_sample.pp_tps is not None else None,
            candidate_pp_tps=round(c_sample.pp_tps, 3) if c_sample.pp_tps is not None else None,
            pp_delta_pct=round(pp_delta_pct, 3) if pp_delta_pct is not None else None,
        ))

    # Optional KLD gate check.
    kld_status = "SKIPPED"
    kld_reason = "not requested"
    if kld_gate:
        if candidate.mode == "chonk_fast":
            if candidate.kld is None:
                kld_status = "FAIL"
                kld_reason = "MISSING_KLD_FOR_CHONK_FAST"
            elif candidate.kld > max_fast_kld:
                kld_status = "FAIL"
                kld_reason = f"KLD_EXCEEDS_FAST_LIMIT({candidate.kld:.4f} > {max_fast_kld:.4f})"
            else:
                kld_status = "PASS"
                kld_reason = f"OK(chonk_fast kld={candidate.kld:.4f} <= {max_fast_kld:.4f})"
        else:
            if candidate.greedy_match is False:
                kld_status = "FAIL"
                kld_reason = "GREEDY_MISMATCH_ON_LOSSLESS_ROW"
            elif candidate.kld is not None and candidate.kld > max_lossless_kld:
                kld_status = "FAIL"
                kld_reason = f"KLD_EXCEEDS_LOSSLESS_LIMIT({candidate.kld:.4f} > {max_lossless_kld:.4f})"
            else:
                kld_status = "PASS"
                kld_val = 0.0 if candidate.kld is None else candidate.kld
                kld_reason = f"OK(lossless kld={kld_val:.4f} <= {max_lossless_kld:.4f})"

    overall_pass = (len(failing_flows) == 0) and (kld_status != "FAIL")
    verdict = "PASS" if overall_pass else "FAIL"
    if overall_pass:
        summary = f"PASS: all {len(REQUIRED_FLOWS)} flows within >= {min_delta_pct:+.2f}% regression ceiling"
    else:
        parts: list[str] = []
        if failing_flows:
            parts.append("failing_flows=" + ",".join(failing_flows))
        if kld_status == "FAIL":
            parts.append("kld=" + kld_reason)
        summary = "FAIL: " + "; ".join(parts)

    return GateVerdict(
        verdict=verdict,
        max_regression_pct=float(max_regression_pct),
        kld_gate_enabled=kld_gate,
        kld_status=kld_status,
        kld_reason=kld_reason,
        baseline_label=baseline.label,
        candidate_label=candidate.label,
        candidate_mode=candidate.mode,
        candidate_kld=candidate.kld,
        flows=tuple(flow_verdicts),
        failing_flows=tuple(failing_flows),
        summary=summary,
    )


def format_ascii_table(result: GateVerdict) -> str:
    headers = ("Flow", "Baseline tok/s", "Candidate tok/s", "Delta %", "Floor %", "Status", "Detail")
    rows: list[tuple[str, ...]] = []
    for fv in result.flows:
        b_str = f"{fv.baseline_tps:.2f}" if fv.baseline_tps is not None else "MISSING"
        c_str = f"{fv.candidate_tps:.2f}" if fv.candidate_tps is not None else "MISSING"
        d_str = f"{fv.delta_pct:+.2f}%" if fv.delta_pct is not None else "N/A"
        f_str = f"{fv.min_delta_pct:+.2f}%"
        detail = fv.reason
        if fv.pp_delta_pct is not None:
            detail = f"{detail} | pp={fv.baseline_pp_tps:.1f}->{fv.candidate_pp_tps:.1f} ({fv.pp_delta_pct:+.2f}%)"
        rows.append((fv.flow, b_str, c_str, d_str, f_str, fv.status, detail))

    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    lines = [
        f"4-Flow Regression Gate | baseline={result.baseline_label} | candidate={result.candidate_label}",
        sep,
        "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |",
        sep,
    ]
    for row in rows:
        lines.append("| " + " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)) + " |")
    lines.append(sep)
    if result.kld_gate_enabled:
        lines.append(f"KLD Gate : {result.kld_status} ({result.kld_reason})")
    lines.append(f"VERDICT  : {result.summary}")
    return "\n".join(lines)


def verdict_to_dict(result: GateVerdict) -> dict[str, Any]:
    payload = asdict(result)
    payload["flows"] = [asdict(f) for f in result.flows]
    payload["failing_flows"] = list(result.failing_flows)
    return payload


def _load_json(path: Path) -> dict[str, Any]:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"failed to read {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"expected JSON object in {path}")
    return obj


def run_self_test() -> int:
    """Built-in deterministic self-test suite covering all 5 required gate scenarios plus schema & KLD checks."""
    base_4flow = {
        "label": "v2.1_baseline",
        "mode": "lossless",
        "flows": {
            "cold_novel": 33.13,
            "long_ctx_decode": {"tps": 42.50, "pp_tps": 1480.0},
            "cpu_mmproj_vision": 28.40,
            "iterative_edit": 31.79,
        },
        "kld": 0.0,
    }

    checks: list[tuple[str, bool, str]] = []

    def record(name: str, ok: bool, detail: str) -> None:
        checks.append((name, ok, detail))

    # (i) Clean pass: minor jitter within [-3.0%, +inf)
    cand_pass = {
        "label": "v2.4.1_clean",
        "mode": "lossless",
        "flows": {
            "cold_novel": 33.40,
            "long_ctx_decode": {"tps": 41.99, "pp_tps": 1460.0},  # -1.20% decode, -1.35% prefill
            "cpu_mmproj_vision": 28.10,  # -1.06%
            "iterative_edit": 33.10,  # +4.12%
        },
        "kld": 0.0,
    }
    res_pass = evaluate_gate(
        normalize_receipt(base_4flow, role="baseline"),
        normalize_receipt(cand_pass, role="candidate"),
        max_regression_pct=3.0,
        kld_gate=True,
    )
    record(
        "case_1_clean_pass",
        res_pass.verdict == "PASS" and res_pass.kld_status == "PASS" and not res_pass.failing_flows,
        res_pass.summary,
    )

    # (ii) -3.8% p81k long-context decode fail (catches @ppgsew Issue #7 p81k regression)
    cand_p81k = {
        "label": "v2.3_p81k_regress",
        "mode": "lossless",
        "flows": {
            "cold_novel": 33.20,
            "p81k": {"tps": round(42.50 * (1.0 - 0.038), 4), "pp_tps": 1480.0},
            "cpu_mmproj_vision": 28.40,
            "iterative_edit": 31.80,
        },
    }
    res_p81k = evaluate_gate(
        normalize_receipt(base_4flow, role="baseline"),
        normalize_receipt(cand_p81k, role="candidate"),
        max_regression_pct=3.0,
    )
    p81k_row = next(f for f in res_p81k.flows if f.flow == "long_ctx_decode")
    record(
        "case_2_p81k_minus_3.8_fail",
        res_p81k.verdict == "FAIL"
        and res_p81k.failing_flows == ("long_ctx_decode",)
        and p81k_row.delta_pct is not None
        and abs(p81k_row.delta_pct - (-3.8)) < 0.05,
        f"verdict={res_p81k.verdict} failing={res_p81k.failing_flows} delta={p81k_row.delta_pct}%",
    )

    # (iii) -11.5% CPU-mmproj vision fail (catches @ppgsew Issue #7 vision regression)
    cand_vision = {
        "label": "v2.3_vision_regress",
        "mode": "lossless",
        "flows": {
            "cold_novel": 33.15,
            "long_ctx_decode": {"tps": 42.50, "pp_tps": 1480.0},
            "cpu_mmproj_vision": round(28.40 * (1.0 - 0.115), 4),
            "iterative_edit": 31.80,
        },
    }
    res_vision = evaluate_gate(
        normalize_receipt(base_4flow, role="baseline"),
        normalize_receipt(cand_vision, role="candidate"),
        max_regression_pct=3.0,
    )
    vis_row = next(f for f in res_vision.flows if f.flow == "cpu_mmproj_vision")
    record(
        "case_3_vision_minus_11.5_fail",
        res_vision.verdict == "FAIL"
        and res_vision.failing_flows == ("cpu_mmproj_vision",)
        and vis_row.delta_pct is not None
        and abs(vis_row.delta_pct - (-11.5)) < 0.05,
        f"verdict={res_vision.verdict} failing={res_vision.failing_flows} delta={vis_row.delta_pct}%",
    )

    # (iv) -19.9% iterative edit fail (catches DE-022 copy-lock regression)
    cand_edit = {
        "label": "v2.4_de022_edit_regress",
        "mode": "lossless",
        "flows": {
            "cold_novel": 33.50,
            "long_ctx_decode": {"tps": 42.60, "pp_tps": 1480.0},
            "cpu_mmproj_vision": 28.45,
            "iterative_edit": round(31.79 * (1.0 - 0.199), 4),
        },
    }
    res_edit = evaluate_gate(
        normalize_receipt(base_4flow, role="baseline"),
        normalize_receipt(cand_edit, role="candidate"),
        max_regression_pct=3.0,
    )
    edit_row = next(f for f in res_edit.flows if f.flow == "iterative_edit")
    record(
        "case_4_edit_minus_19.9_fail",
        res_edit.verdict == "FAIL"
        and res_edit.failing_flows == ("iterative_edit",)
        and edit_row.delta_pct is not None
        and abs(edit_row.delta_pct - (-19.9)) < 0.05,
        f"verdict={res_edit.verdict} failing={res_edit.failing_flows} delta={edit_row.delta_pct}%",
    )

    # (v) Missing / zero-tok flow fail-closed
    cand_missing_and_zero = {
        "label": "v2.4.1_missing_zero",
        "mode": "lossless",
        "flows": {
            "cold_novel": 0.0,
            "long_ctx_decode": {"tps": 42.50, "pp_tps": 1480.0},
            # cpu_mmproj_vision intentionally missing
            "iterative_edit": -5.0,
        },
    }
    res_bad = evaluate_gate(
        normalize_receipt(base_4flow, role="baseline"),
        normalize_receipt(cand_missing_and_zero, role="candidate"),
        max_regression_pct=3.0,
    )
    record(
        "case_5_missing_zero_fail_closed",
        res_bad.verdict == "FAIL"
        and set(res_bad.failing_flows) == {"cold_novel", "cpu_mmproj_vision", "iterative_edit"},
        f"verdict={res_bad.verdict} failing={res_bad.failing_flows}",
    )

    # (vi) v2.4 vast_v240_multimodel_bench.py receipt schema + overlay + KLD gate
    v24_base = {
        "benchmark_hygiene": "3_bucket_strict",
        "gpu_tier": "3090",
        "models": {
            "nemochonk_gsq_iq3xxs": {
                "arms": [
                    {
                        "arm": "arm3_lossless_v240_full",
                        "mode": "lossless",
                        "cold_novel_geomean_tps": 93.04,
                        "iterative_edit_geomean_tps": 90.44,
                        "greedy_match_vs_nodraft": True,
                    }
                ]
            }
        },
    }
    v24_base_extra = {"flows": {"long_ctx_decode": {"tps": 62.0, "pp_tps": 1480.0}, "cpu_mmproj_vision": 54.0}}
    v24_cand_fast_ok = {
        "benchmark_hygiene": "3_bucket_strict",
        "gpu_tier": "3090",
        "models": {
            "nemochonk_gsq_iq3xxs": {
                "arms": [
                    {
                        "arm": "arm4_chonk_fast_balanced",
                        "mode": "chonk_fast",
                        "cold_novel_geomean_tps": 95.01,
                        "iterative_edit_geomean_tps": 89.20,
                        "kld": 0.0120,
                    }
                ]
            }
        },
    }
    v24_cand_extra = {"flows": {"long_ctx_decode": {"tps": 61.5, "pp_tps": 1475.0}, "cpu_mmproj_vision": 53.8}}
    res_v24_ok = evaluate_gate(
        normalize_receipt(v24_base, role="baseline", extra=v24_base_extra),
        normalize_receipt(v24_cand_fast_ok, role="candidate", extra=v24_cand_extra),
        max_regression_pct=3.0,
        kld_gate=True,
        max_fast_kld=0.015,
    )
    record(
        "case_6_v24_schema_and_kld_pass",
        res_v24_ok.verdict == "PASS" and res_v24_ok.kld_status == "PASS",
        res_v24_ok.summary,
    )

    # (vii) KLD gate rejects unverified high-KLD --chonk-fast row (e.g. Hy4.1 KLD=0.3638 > 0.015)
    v24_cand_kld_fail = json.loads(json.dumps(v24_cand_fast_ok))
    v24_cand_kld_fail["models"]["nemochonk_gsq_iq3xxs"]["arms"][0]["kld"] = 0.3638
    res_kld_fail = evaluate_gate(
        normalize_receipt(v24_base, role="baseline", extra=v24_base_extra),
        normalize_receipt(v24_cand_kld_fail, role="candidate", extra=v24_cand_extra),
        max_regression_pct=3.0,
        kld_gate=True,
        max_fast_kld=0.015,
    )
    record(
        "case_7_kld_gate_rejects_0.3638",
        res_kld_fail.verdict == "FAIL" and res_kld_fail.kld_status == "FAIL",
        res_kld_fail.summary,
    )

    # (viii) Missing long_ctx_decode pp_tps fails closed
    cand_no_pp = {
        "label": "v2.4.2_missing_pp",
        "mode": "lossless",
        "flows": {
            "cold_novel": 33.40,
            "long_ctx_decode": 42.50,
            "cpu_mmproj_vision": 28.40,
            "iterative_edit": 31.80,
        },
    }
    res_no_pp = evaluate_gate(
        normalize_receipt(base_4flow, role="baseline"),
        normalize_receipt(cand_no_pp, role="candidate"),
        max_regression_pct=3.0,
    )
    no_pp_row = next(f for f in res_no_pp.flows if f.flow == "long_ctx_decode")
    record(
        "case_8_missing_long_ctx_pp_tps_fail_closed",
        res_no_pp.verdict == "FAIL"
        and res_no_pp.failing_flows == ("long_ctx_decode",)
        and "MISSING_LONG_CTX_PP_TPS" in no_pp_row.reason,
        f"verdict={res_no_pp.verdict} reason={no_pp_row.reason}",
    )

    print("=== v241_4flow_regression_gate.py --self-test ===")
    all_ok = True
    for name, ok, detail in checks:
        tag = "PASS" if ok else "FAIL"
        if not ok:
            all_ok = False
        print(f"  [{tag}] {name}: {detail}")
    print("\nSample failing table (case 2: -3.8% p81k):")
    print(format_ascii_table(res_p81k))
    print(f"\nSELF-TEST RESULT: {'ALL PASS' if all_ok else 'FAILED'} ({sum(ok for _, ok, _ in checks)}/{len(checks)})")
    return 0 if all_ok else 1


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Fail-closed 4-flow user-regression gate (<= 3.0% max regression) for chonk.cpp v2.4.1."
    )
    p.add_argument("--baseline", type=Path, default=None, help="Baseline receipt JSON path")
    p.add_argument("--candidate", type=Path, default=None, help="Candidate receipt JSON path")
    p.add_argument("--baseline-extra", type=Path, default=None, help="Optional extra 4-flow JSON merged into baseline")
    p.add_argument("--candidate-extra", type=Path, default=None, help="Optional extra 4-flow JSON merged into candidate")
    p.add_argument("--model", default=None, help="Model key inside v2.4 multimodel receipt JSON")
    p.add_argument("--arm", default=None, help="Arm name inside v2.4 receipt JSON (applied to both unless overridden)")
    p.add_argument("--baseline-arm", default=None, help="Baseline arm name override inside v2.4 receipt JSON")
    p.add_argument("--candidate-arm", default=None, help="Candidate arm name override inside v2.4 receipt JSON")
    p.add_argument(
        "--max-regression-pct",
        type=float,
        default=3.0,
        help="Maximum allowed regression percentage per flow (default: 3.0 -> delta_pct >= -3.0)",
    )
    p.add_argument(
        "--kld-gate",
        action="store_true",
        help="Enforce KLD ceilings (default <= 0.015 for --chonk-fast, <= 0.000 / exact for lossless rows)",
    )
    p.add_argument("--max-fast-kld", type=float, default=0.015, help="Max KLD for --chonk-fast rows (default: 0.015)")
    p.add_argument("--max-lossless-kld", type=float, default=0.0, help="Max KLD for lossless rows (default: 0.0)")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON verdict to stdout")
    p.add_argument("--json-out", type=Path, default=None, help="Write machine-readable JSON verdict to file")
    p.add_argument("--self-test", action="store_true", help="Run built-in 4-flow regression gate self-test suite")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.baseline is None or args.candidate is None:
        parser.error("--baseline and --candidate are required unless --self-test is set")

    try:
        base_raw = _load_json(args.baseline)
        cand_raw = _load_json(args.candidate)
        base_extra = _load_json(args.baseline_extra) if args.baseline_extra is not None else None
        cand_extra = _load_json(args.candidate_extra) if args.candidate_extra is not None else None

        base_arm = args.baseline_arm if args.baseline_arm is not None else args.arm
        cand_arm = args.candidate_arm if args.candidate_arm is not None else args.arm

        baseline = normalize_receipt(base_raw, role="baseline", model_key=args.model, arm_name=base_arm, extra=base_extra)
        candidate = normalize_receipt(cand_raw, role="candidate", model_key=args.model, arm_name=cand_arm, extra=cand_extra)
        result = evaluate_gate(
            baseline,
            candidate,
            max_regression_pct=args.max_regression_pct,
            kld_gate=args.kld_gate,
            max_fast_kld=args.max_fast_kld,
            max_lossless_kld=args.max_lossless_kld,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    payload = verdict_to_dict(result)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(format_ascii_table(result))

    return 0 if result.verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
