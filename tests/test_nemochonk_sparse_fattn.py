"""CPU-only integrity and apply-order tests for the NemoChonk sparse-attention backport."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import subprocess

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
PATCH = ROOT / "patches" / "nemochonk-sparse-fattn.patch"
V2_0_PATCH = ROOT / "patches" / "chonk-v2.0.patch"
PINNED_BASE_COMMIT = "80ca635e13fe0baadbb82861e5937b0400ce7ba2"
PATCH_SHA256 = "3f0ad35bb9148786c13787897559a0ffa96b9cd20de8777c6e2b6277cc573fe0"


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


def test_sparse_patch_integrity_and_expected_files() -> None:
    raw = PATCH.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PATCH_SHA256
    assert b"\r" not in raw
    text = raw.decode("utf-8")
    trailing = [
        lineno
        for lineno, line in enumerate(text.splitlines(), start=1)
        if line.startswith("+") and not line.startswith("+++") and line.endswith((" ", "\t"))
    ]
    assert not trailing, f"Trailing whitespace on added lines: {trailing}"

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


def test_sparse_patch_applies_after_consolidated_v2_0(tmp_path: Path) -> None:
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

    for patch, whitespace in ((V2_0_PATCH, "nowarn"), (PATCH, "error")):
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

    reverse = subprocess.run(
        ["git", "-C", str(work), "apply", "--reverse", "--check", str(PATCH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert reverse.returncode == 0, "The combined tree does not contain the exact sparse patch"

    graph = (work / "src" / "llama-graph.cpp").read_text(encoding="utf-8")
    model = (work / "src" / "models" / "nemochonk.cpp").read_text(encoding="utf-8")
    assert "build_attn_mha(q, k, v, kq_mask, kv_rows, kq_b, nullptr, sinks, v_mla, n_kv_max, kq_scale, il," in graph
    assert "auto * kv_rows = mask ? nullptr : inp->self_attn_mask.rows;" in graph
    assert "il, mask, mask ? hparams.indexer_top_k : 0);" in model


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
