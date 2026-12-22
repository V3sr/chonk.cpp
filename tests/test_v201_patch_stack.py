"""CPU-only integrity, apply-order, and CI pin tests for the v2.0.1 patch stack."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import subprocess

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
PINNED_BASE_COMMIT = "80ca635e13fe0baadbb82861e5937b0400ce7ba2"

V2_0_PATCH = ROOT / "patches" / "chonk-v2.0.patch"
V2_0_1_FIXES_PATCH = ROOT / "patches" / "chonk-v2.0.1-fixes.patch"
SPARSE_PATCH = ROOT / "patches" / "nemochonk-sparse-fattn.patch"
MMPROJ_PATCH = ROOT / "patches" / "chonk-v2.0-mmproj-on-demand.patch"
V2_0_2_FIXES_PATCH = ROOT / "patches" / "chonk-v2.0.2-fixes.patch"
V2_1_PATCH = ROOT / "patches" / "chonk-v2.1.patch"

SPARSE_PATCH_SHA256 = "3f0ad35bb9148786c13787897559a0ffa96b9cd20de8777c6e2b6277cc573fe0"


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


@pytest.mark.parametrize("patch_path", [V2_0_1_FIXES_PATCH, SPARSE_PATCH, MMPROJ_PATCH, V2_0_2_FIXES_PATCH, V2_1_PATCH])
def test_v201_followup_patches_lf_and_no_trailing_whitespace(patch_path: Path) -> None:
    raw = patch_path.read_bytes()
    assert raw, f"Empty patch: {patch_path}"
    assert b"\r" not in raw, f"CR byte found in {patch_path.name}"
    text = raw.decode("utf-8")
    trailing = [
        lineno
        for lineno, line in enumerate(text.splitlines(), start=1)
        if line.startswith("+") and not line.startswith("+++") and line.endswith((" ", "\t"))
    ]
    assert not trailing, f"Trailing whitespace in {patch_path.name} on lines {trailing}"


def test_sparse_patch_integrity_and_expected_files() -> None:
    raw = SPARSE_PATCH.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SPARSE_PATCH_SHA256
    text = raw.decode("utf-8")
    expected = {
        "src/llama-graph.cpp",
        "src/llama-graph.h",
        "src/models/nemochonk.cpp",
    }
    actual = re.findall(r"^diff --git a/(.+?) b/\1$", text, flags=re.MULTILINE)
    assert len(actual) == 3
    assert set(actual) == expected
    assert "int64_t   n_kv_max) const" in text
    assert "auto * kv_rows = mask ? nullptr : inp->self_attn_mask.rows;" in text
    assert "il, mask, mask ? hparams.indexer_top_k : 0);" in text


def test_v201_fixes_and_mmproj_patch_expected_guards() -> None:
    fixes = V2_0_1_FIXES_PATCH.read_text(encoding="utf-8")
    assert "if (neg_env != env)" in fixes
    assert "const bool host_part_bound = hp.ok && !hp.cold_ok;" in fixes
    assert "in-graph MoE cache/prefetch disabled" in fixes

    mmproj = MMPROJ_PATCH.read_text(encoding="utf-8")
    assert "--mmproj-on-demand" in mmproj
    assert "if (!ctx_params.on_demand)" in mmproj
    assert "failed to reset on-demand scheduler" in mmproj

    fixes_202 = V2_0_2_FIXES_PATCH.read_text(encoding="utf-8")
    assert "params_base.fit_params || params_base.moe_cache_fit" in fixes_202
    assert "[chonk] in_graph=" in fixes_202
    assert "GGML_CUDA_DISABLE_GRAPHS" in fixes_202
    assert "chonk_multiuser_rs_draft_cap" in fixes_202

    v21 = V2_1_PATCH.read_text(encoding="utf-8")
    assert "CHONK_INDEXER_TC" in v21
    assert "CHONK_GDP3_STREAM_OVERLAP" in v21
    assert "CHONK_PREFILL_Q8_MXFP8_TC" in v21
    assert "LLAMA_MOE_PIN_EXPERTS" in v21
    assert "LLAMA_MOE_CACHE_WILLNEED" in v21
    assert "GGML_CUDA_GRAPH_VERIFY" in v21
    assert "common_fit_target" in v21


def test_v201_full_4patch_stack_applies_and_reverses_cleanly(tmp_path: Path) -> None:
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

    stack = [
        (V2_0_PATCH, "nowarn"),
        (V2_0_1_FIXES_PATCH, "error"),
        (SPARSE_PATCH, "error"),
        (MMPROJ_PATCH, "error"),
        (V2_0_2_FIXES_PATCH, "error"),
        (V2_1_PATCH, "error"),
    ]
    for patch, ws in stack:
        check = subprocess.run(
            ["git", "-C", str(work), "apply", f"--whitespace={ws}", "--check", str(patch)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert check.returncode == 0, f"{patch.name} check failed: {check.stderr}"
        applied = subprocess.run(
            ["git", "-C", str(work), "apply", f"--whitespace={ws}", str(patch)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert applied.returncode == 0, f"{patch.name} apply failed: {applied.stderr}"

    # Reverse the full 4-patch stack back to pristine 80ca635e.
    for patch, _ in reversed(stack):
        rev = subprocess.run(
            ["git", "-C", str(work), "apply", "--reverse", str(patch)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert rev.returncode == 0, f"{patch.name} reverse failed: {rev.stderr}"

    status = subprocess.run(
        ["git", "-C", str(work), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert status.stdout.strip() == "", f"Dirty tree after full reverse: {status.stdout}"


def test_ci_preflight_provides_the_pinned_repo() -> None:
    workflow = ROOT / ".github" / "workflows" / "ci-preflight.yml"
    data = yaml.safe_load(workflow.read_text(encoding="utf-8"))
    steps = data["jobs"]["preflight"]["steps"]
    fetch = next(s for s in steps if s.get("name") == "Fetch pinned llama.cpp base for patch apply tests")
    assert PINNED_BASE_COMMIT in fetch["run"]
    test_step = next(s for s in steps if s.get("name") == "Run CPU-only test suite")
    assert test_step["env"]["CHONK_LLAMA_SRC"] == "${{ github.workspace }}/llama_src"


def test_release_workflow_resolve_config_provides_the_pinned_repo() -> None:
    workflow = ROOT / ".github" / "workflows" / "release-binaries.yml"
    data = yaml.safe_load(workflow.read_text(encoding="utf-8"))
    assert data["env"]["LLAMA_CPP_BASE_SHA"] == PINNED_BASE_COMMIT
    steps = data["jobs"]["resolve-config"]["steps"]
    fetch = next(s for s in steps if s.get("name") == "Fetch pinned llama.cpp base for patch apply tests")
    assert ("${LLAMA_CPP_BASE_SHA}" in fetch["run"]) or (PINNED_BASE_COMMIT in fetch["run"])
    test_step = next(s for s in steps if s.get("name") == "Run CPU-only test suite")
    assert test_step["env"]["CHONK_LLAMA_SRC"] == "${{ github.workspace }}/llama_src"
