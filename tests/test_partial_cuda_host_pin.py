"""CPU-only integrity and apply-order tests for partial CUDA_Host MoE pinning patches."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import subprocess

import pytest

ROOT = Path(__file__).resolve().parent.parent
# same order as V2_0_STACK in scripts/build_linux_cuda.sh
V2_0_STACK = tuple(
    ROOT / "patches" / name
    for name in (
        "chonk-v2.0.patch",
        "chonk-v2.0.1-fixes.patch",
        "nemochonk-sparse-fattn.patch",
        "chonk-v2.0-mmproj-on-demand.patch",
        "chonk-v2.0.2-fixes.patch",
    )
)
PARTIAL_PIN_PATCH = ROOT / "patches" / "chonk-v2.0-partial-cuda-host-pin.patch"
MIXED_PREFILL_PATCH = ROOT / "patches" / "chonk-v2.0-mixed-group-prefill-stream.patch"

PINNED_BASE_COMMIT = "80ca635e13fe0baadbb82861e5937b0400ce7ba2"
PARTIAL_PIN_SHA256 = "86aacfa76e170a41267d6fe536a44b75c240c122993196e6dca908d3191ec064"
MIXED_PREFILL_SHA256 = "e1ec862f584b878da92410e67c2f96102488ea1036693ca93d6caa1660d334e5"


def _find_pinned_llama_repo() -> Path | None:
    candidates: list[Path] = []
    env_repo = os.environ.get("CHONK_LLAMA_SRC")
    if env_repo:
        candidates.append(Path(env_repo))
    candidates.append(ROOT / "llama_src")
    for candidate in candidates:
        if not (candidate / ".git").exists():
            continue
        check = subprocess.run(
            ["git", "-C", str(candidate), "cat-file", "-e", f"{PINNED_BASE_COMMIT}^{{commit}}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if check.returncode == 0:
            return candidate
    return None


def _check_patch_whitespace_and_sha(patch: Path, expected_sha256: str) -> str:
    assert patch.is_file(), f"Missing patch: {patch}"
    raw = patch.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == expected_sha256
    assert b"\r" not in raw, f"CRLF line endings found in {patch.name}"
    text = raw.decode("utf-8")
    trailing = [
        lineno
        for lineno, line in enumerate(text.splitlines(), start=1)
        if line.startswith("+") and not line.startswith("+++") and line.endswith((" ", "\t"))
    ]
    assert not trailing, f"Trailing whitespace on added lines in {patch.name}: {trailing}"
    return text


def test_partial_pin_patch_integrity_and_expected_files() -> None:
    text = _check_patch_whitespace_and_sha(PARTIAL_PIN_PATCH, PARTIAL_PIN_SHA256)
    expected = {
        "src/llama-model-loader.cpp",
        "src/llama-model-loader.h",
        "src/llama-model.cpp",
        "src/llama-model.h",
        "src/llama-moe-cache.cpp",
        "src/llama-moe-cache.h",
    }
    actual = re.findall(r"^diff --git a/(.+?) b/\1$", text, flags=re.MULTILINE)
    assert len(actual) == 6
    assert set(actual) == expected
    assert "LLAMA_MOE_PIN_RESERVE_MIB" in text
    assert "LLAMA_MOE_PIN_LAYERS" in text
    assert "LLAMA_MOE_PIN_ORDER" in text
    assert "g_partial_pin_total_bytes" in text
    assert "partial_pin_layer_capped = cap_set && pin_layers_cap > 0;" in text
    assert "LLAMA_MOE_PIN_WINDOWS" in text
    assert "llama_moe_cache_mem_available()" in text


def test_mixed_group_prefill_patch_integrity_and_expected_files() -> None:
    text = _check_patch_whitespace_and_sha(MIXED_PREFILL_PATCH, MIXED_PREFILL_SHA256)
    actual = re.findall(r"^diff --git a/(.+?) b/\1$", text, flags=re.MULTILINE)
    assert actual == ["src/llama-moe-cache.cpp"]
    assert "multi_non_borrowed" in text
    assert "g.n_slots > p->pool->n_slots" in text


def test_patches_apply_cleanly_after_consolidated_v2_0(tmp_path: Path) -> None:
    repo = _find_pinned_llama_repo()
    if repo is None:
        pytest.skip("Set CHONK_LLAMA_SRC to a local checkout containing the pinned base commit")

    work = tmp_path / "llama_verify"
    subprocess.run(
        ["git", "clone", "--shared", "--no-checkout", str(repo), str(work)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(["git", "-C", str(work), "config", "core.longpaths", "true"], check=True)
    subprocess.run(["git", "-C", str(work), "config", "core.autocrlf", "false"], check=True)
    subprocess.run(
        ["git", "-C", str(work), "checkout", "--detach", PINNED_BASE_COMMIT],
        check=True,
        capture_output=True,
        text=True,
    )

    for patch, whitespace in (
        *((patch, "nowarn") for patch in V2_0_STACK),
        (PARTIAL_PIN_PATCH, "error"),
        (MIXED_PREFILL_PATCH, "error"),
    ):
        check = subprocess.run(
            ["git", "-C", str(work), "apply", f"--whitespace={whitespace}", "--check", str(patch)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert check.returncode == 0, f"{patch.name} check failed: {check.stderr}"
        applied = subprocess.run(
            ["git", "-C", str(work), "apply", f"--whitespace={whitespace}", str(patch)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert applied.returncode == 0, f"{patch.name} apply failed: {applied.stderr}"

    # Verify clean reverse order
    for patch in (MIXED_PREFILL_PATCH, PARTIAL_PIN_PATCH):
        rev_check = subprocess.run(
            ["git", "-C", str(work), "apply", "--reverse", "--check", str(patch)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert rev_check.returncode == 0, f"{patch.name} reverse check failed: {rev_check.stderr}"
        rev_apply = subprocess.run(
            ["git", "-C", str(work), "apply", "--reverse", str(patch)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert rev_apply.returncode == 0, f"{patch.name} reverse apply failed: {rev_apply.stderr}"
