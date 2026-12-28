"""CPU-only pytest suite for chonk.cpp 1-click prebuilt release pipeline & installers.

Verifies:
1. .github/workflows/release-binaries.yml YAML schema, triggers, matrix targets,
   pinned llama.cpp SHA, CUDA architectures, patch checks, caching, and SHA256SUMS.
2. Bash syntax (bash -n), LF line endings, and --dry-run behavior for all .sh scripts.
3. PowerShell 5.1 AST parsing (Parser::ParseFile) and -DryRun behavior for install.ps1.
4. Documentation cleanliness (concise V2_RELEASE_ROADMAP.md, no em/en/double dashes,
   and untouched README.md).
"""
from __future__ import annotations

from pathlib import Path
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW_PATH = ROOT / ".github" / "workflows" / "release-binaries.yml"
INSTALL_SH = ROOT / "scripts" / "install.sh"
INSTALL_PS1 = ROOT / "scripts" / "install.ps1"
RUN_CHONK_SH = ROOT / "scripts" / "run_chonk.sh"
BUILD_LINUX_SH = ROOT / "scripts" / "build_linux_cuda.sh"
ROADMAP_DOC = ROOT / "docs" / "V2_RELEASE_ROADMAP.md"
LINUX_DOC = ROOT / "docs" / "LINUX.md"

# Patches that were folded into patches/chonk-v2.3.patch. Nothing may refer to them again.
RETIRED_PATCHES = (
    "release_bundle/chonk-v1.1.patch",
    "patches/chonk-v2-broadening.patch",
    "patches/chonk-v2-sniper-strikes.patch",
    "patches/chonk-v2.0.patch",
    "patches/chonk-v2.0.1-fixes.patch",
    "patches/chonk-v2.0.2-fixes.patch",
    "patches/chonk-v2.0-mmproj-on-demand.patch",
    "patches/nemochonk-sparse-fattn.patch",
    "patches/chonk-v2.1.patch",
    "patches/chonk-v2.2.patch",
)


def _find_git_bash() -> str | None:
    candidates = [
        r"C:\Program Files\Git\bin\bash.exe",
        shutil.which("bash"),
    ]
    for cand in candidates:
        if cand and Path(cand).is_file() and "system32" not in cand.lower():
            return cand
    return None


def _find_powershell() -> str | None:
    for cand in ("powershell.exe", "powershell", "pwsh"):
        exe = shutil.which(cand)
        if exe:
            return exe
    return None


def _require_powershell(reason: str) -> str:
    """Return a PowerShell executable; skip locally if none, but fail in CI."""
    ps_exe = _find_powershell()
    if ps_exe is None:
        if os.environ.get("CI"):
            pytest.fail(f"PowerShell required in CI for {reason}")
        pytest.skip(f"PowerShell not installed; skipping {reason}")
    return ps_exe


# ---------------------------------------------------------------------------
# 1. GitHub Actions Release Workflow Verification
# ---------------------------------------------------------------------------

def test_release_workflow_yaml_and_schema() -> None:
    assert WORKFLOW_PATH.is_file()
    raw = WORKFLOW_PATH.read_text(encoding="utf-8")
    data = yaml.safe_load(raw)
    assert isinstance(data, dict)

    # PyYAML 1.1 parses unquoted `on:` as boolean True
    triggers = data.get("on") or data.get(True)
    assert isinstance(triggers, dict)
    assert "push" not in triggers, "release-binaries.yml must be workflow_dispatch-only to avoid double-trigger overwrite on tag publish"
    assert data["permissions"] == {"contents": "read"}
    assert data["jobs"]["release"]["permissions"] == {"contents": "write"}

    dispatch_inputs = triggers["workflow_dispatch"]["inputs"]
    assert set(dispatch_inputs) == {"release_tag", "draft_release", "cuda_fa_quants"}
    assert dispatch_inputs["cuda_fa_quants"]["default"] == "all"

    env = data["env"]
    assert env["LLAMA_CPP_BASE_SHA"] == "5090ef2882aa8c665218b633b840ef48afd186c0"
    assert env["CUDA_ARCHS"] == "75;80;86;89;120a-real"
    assert env["CUDA_VERSION"].startswith("12.8")
    assert env["SCCACHE_VERSION"] == "v0.23.0"
    assert env["SCCACHE_WIN_SHA256"] == "7c206a459043cedd80071427ab405001db4dc839fef9eb39989f24246d3d201e"

    jobs = data["jobs"]
    assert {"resolve-config", "build", "release"}.issubset(jobs.keys())

    matrix_entries = jobs["build"]["strategy"]["matrix"]["include"]
    targets = {entry["target"]: entry for entry in matrix_entries}
    assert len(matrix_entries) == len(targets) == 4
    assert set(targets.keys()) == {
        "linux-x64-cuda",
        "windows-x64-cuda",
        "linux-x64-vulkan",
        "windows-x64-vulkan",
    }

    # Verify pinned SHA assertion, git apply --check, caching, Vulkan flag, and SHA256SUMS
    build_steps = jobs["build"]["steps"]
    step_runs = "\n".join(s.get("run", "") for s in build_steps)
    step_uses = [s.get("uses", "") for s in build_steps]

    assert "git -C llama_src rev-parse HEAD" in step_runs
    assert "git -C llama_src apply --whitespace=error --check" in step_runs
    assert set(re.findall(r"[\w./-]+\.patch\b", raw)) == {"patches/chonk-v2.4.patch", "/patches/chonk-v2.4.patch"}
    cache_keys = [s["with"]["key"] for s in build_steps if s.get("uses", "").startswith("actions/cache@")]
    assert any("hashFiles('patches/chonk-v2.4.patch')" in key for key in cache_keys)
    assert "-DGGML_VULKAN=ON" in step_runs
    assert "LLAMA_NEMOCHONK_GDP3=0" in step_runs
    assert any(u.startswith("actions/cache@") for u in step_uses)

    # Ensure embedded heredocs in YAML run blocks start at column 0 (no leading spaces)
    for step in build_steps:
        if "Stage and package bundle (Linux)" in step.get("name", ""):
            assert "\n#!/usr/bin/env bash\n" in step["run"]

    release_steps = jobs["release"]["steps"]
    release_runs = "\n".join(s.get("run", "") for s in release_steps)
    release_uses = [s.get("uses", "") for s in release_steps]
    assert "SHA256SUMS.txt" in release_runs
    assert "sha256sum -c SHA256SUMS.txt" in release_runs
    assert any(u.startswith("softprops/action-gh-release@") for u in release_uses)
    assert "prerelease" in jobs["resolve-config"]["outputs"]
    assert "cuda_fa_quants" in jobs["resolve-config"]["outputs"]
    resolve_runs = "\n".join(s.get("run", "") for s in jobs["resolve-config"]["steps"])
    assert "pillow" in resolve_runs
    assert "git branch main origin/main" in resolve_runs
    assert "INPUT_RELEASE_TAG" in resolve_runs
    assert "${{ inputs.release_tag }}" not in resolve_runs


def test_release_workflow_reliability_and_script_syntax() -> None:
    """Prevent CI regressions seen in early release runs and syntax-check every inline script."""
    raw = WORKFLOW_PATH.read_text(encoding="utf-8")
    data = yaml.safe_load(raw)

    # 1. Forbid fragile third-party Vulkan source builders and MSBuild CUDA toolset traps
    assert "humbletim/setup-vulkan-sdk" not in raw, "Do not use humbletim/setup-vulkan-sdk"
    assert "vulkan-components:" not in raw
    assert 'Visual Studio 17 2022' not in raw, "Use Ninja Multi-Config + vcvarsall.bat on Windows"
    assert "-T" not in raw or "cuda=" not in raw, "Do not rely on MSBuild Visual Studio CUDA toolset integration"

    # 2. Assert pinned upstream-proven SDK and build configurations
    env = data["env"]
    assert env["VULKAN_VERSION"] == "1.4.357.0"

    build_steps = data["jobs"]["build"]["steps"]
    step_runs = "\n".join(s.get("run", "") for s in build_steps)
    assert "libvulkan-dev" in step_runs
    assert "vulkansdk-windows-X64-" in step_runs
    for pkg in ("cuda_nvcc", "cuda_cudart", "libcublas", "cuda_cccl", "cuda_nvml_dev", "cuda_nvtx"):
        assert pkg in step_runs, f"Missing required Windows CUDA redistrib archive: {pkg}"
    assert "vcvarsall.bat" in step_runs
    assert '"Ninja Multi-Config"' in step_runs
    assert '"-DCMAKE_CUDA_ARCHITECTURES=%CUDA_ARCHS%"' in step_runs, (
        "Windows cmd must double-quote -DCMAKE_CUDA_ARCHITECTURES=%CUDA_ARCHS% so ';' is not split"
    )

    # 3. Fail-closed runtime library bundling, portable CPU ISA baseline, and symlink hygiene
    assert "cp -a" in step_runs
    assert "-xtype l" in step_runs
    assert "Missing required CUDA runtime DLL" in step_runs
    assert "Missing required CUDA runtime library" in step_runs
    assert "--portable" in step_runs
    assert "scripts/verify_linux_bundle_isa.py" in step_runs
    assert "cpu_isa=x86-64-avx2-fma" in step_runs
    win_build = next(s["run"] for s in build_steps if s.get("name") == "Configure and build (Windows)")
    assert win_build.count("-DGGML_NATIVE=OFF") == 2, "Both Windows CUDA and Vulkan release builds must set -DGGML_NATIVE=OFF"
    assert win_build.count("-DGGML_AVX2=ON") == 2
    assert win_build.count("-DGGML_AVX512=OFF") == 2

    # 4. Syntax-check every inline bash and pwsh step across all jobs in the workflow
    bash_exe = _find_git_bash()
    ps_exe = _find_powershell()
    assert bash_exe is not None, "bash required for workflow script syntax verification"
    if ps_exe is None and os.environ.get("CI"):
        pytest.fail("PowerShell required in CI for workflow script syntax verification")

    expr_re = re.compile(r"\$\{\{.*?\}\}")
    checked_bash = 0
    checked_pwsh = 0

    for job_name, job in data["jobs"].items():
        for step in job.get("steps", []):
            run_body = step.get("run")
            if not run_body:
                continue
            shell = step.get("shell", "bash")
            sanitized = expr_re.sub("dummy_value", run_body)
            step_label = f"{job_name} / {step.get('name', '<unnamed>')}"

            if shell == "bash":
                checked_bash += 1
                with tempfile.NamedTemporaryFile("w", suffix=".sh", encoding="utf-8", newline="\n", delete=False) as tf:
                    tf.write(sanitized)
                    tmp_path = Path(tf.name)
                try:
                    proc = subprocess.run([bash_exe, "-n", str(tmp_path)], capture_output=True, text=True, check=False)
                    assert proc.returncode == 0, f"bash -n failed in {step_label}: {proc.stderr}"
                finally:
                    tmp_path.unlink(missing_ok=True)
            elif shell == "pwsh":
                checked_pwsh += 1
                if ps_exe is None:
                    continue
                with tempfile.NamedTemporaryFile("w", suffix=".ps1", encoding="utf-8", newline="\n", delete=False) as tf:
                    tf.write(sanitized)
                    tmp_path = Path(tf.name)
                try:
                    ast_check = (
                        "$tokens = $null; $errors = $null; "
                        f"[void][System.Management.Automation.Language.Parser]::ParseFile('{tmp_path}', [ref]$tokens, [ref]$errors); "
                        "if ($errors -and $errors.Count -gt 0) { "
                        "$errors | ForEach-Object { Write-Error $_.Message }; exit 1 "
                        "}"
                    )
                    proc = subprocess.run([ps_exe, "-NoProfile", "-Command", ast_check], capture_output=True, text=True, check=False)
                    assert proc.returncode == 0, f"PowerShell AST parse failed in {step_label}: {proc.stderr}"
                finally:
                    tmp_path.unlink(missing_ok=True)

    assert checked_bash >= 6
    assert checked_pwsh >= 4


def test_ci_preflight_workflow_exists_and_valid() -> None:
    preflight_path = ROOT / ".github" / "workflows" / "ci-preflight.yml"
    assert preflight_path.is_file()
    data = yaml.safe_load(preflight_path.read_text(encoding="utf-8"))
    triggers = data.get("on") or data.get(True)
    assert "main" in triggers["push"]["branches"]
    assert "main" in triggers["pull_request"]["branches"]
    jobs = data["jobs"]
    assert {"preflight", "engine-ctest", "windows-installer-ps51"}.issubset(jobs.keys())
    steps = jobs["preflight"]["steps"]
    assert any("pytest tests/" in s.get("run", "") for s in steps)
    assert any("pillow" in s.get("run", "") for s in steps)
    ctest_runs = "\n".join(s.get("run", "") for s in jobs["engine-ctest"]["steps"])
    assert "-DGGML_CUDA=OFF" in ctest_runs
    assert "-DLLAMA_BUILD_TESTS=ON" in ctest_runs
    assert "ctest --test-dir llama_build" in ctest_runs
    win_runs = "\n".join(s.get("run", "") for s in jobs["windows-installer-ps51"]["steps"])
    assert jobs["windows-installer-ps51"]["runs-on"] == "windows-latest"
    assert "-ExecutionPolicy Restricted" in win_runs
    assert "-ExecutionPolicy Bypass" in win_runs
    assert "-Encoding OEM" in win_runs


# ---------------------------------------------------------------------------
# 2. Shell Script Syntax (bash -n), LF Line Endings, and Dry-Run Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("script_path", [INSTALL_SH, RUN_CHONK_SH, BUILD_LINUX_SH])
def test_shell_scripts_lf_and_bash_syntax(script_path: Path) -> None:
    assert script_path.is_file()
    raw = script_path.read_bytes()
    assert b"\r\n" not in raw, f"{script_path.name} must use LF line endings"
    bash_exe = _find_git_bash()
    assert bash_exe is not None, "Git Bash or POSIX bash required for bash -n verification"
    proc = subprocess.run([bash_exe, "-n", str(script_path)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"bash -n failed for {script_path.name}: {proc.stderr}"


@pytest.mark.parametrize(
    ("extra_args", "expected_backend", "expected_suffix"),
    [
        ([], "cuda", "linux-x64-cuda.tar.gz"),
        (["--backend", "vulkan", "--version", "v2.0.0"], "vulkan", "linux-x64-vulkan.tar.gz"),
    ],
)
def test_install_sh_dry_run_and_fail_closed_checksum(
    extra_args: list[str],
    expected_backend: str,
    expected_suffix: str,
) -> None:
    bash_exe = _find_git_bash()
    assert bash_exe is not None
    proc = subprocess.run(
        [bash_exe, str(INSTALL_SH), "--dry-run", *extra_args],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert f"backend={expected_backend}" in proc.stdout
    assert expected_suffix in proc.stdout
    assert "SHA256SUMS.txt" in proc.stdout
    assert "chonk --model " in proc.stdout

    # Confirm fail-closed SHA-256 verification logic exists in install.sh
    text = INSTALL_SH.read_text(encoding="utf-8")
    assert "SHA256 mismatch" in text
    assert 'if [ "${ACTUAL_SHA}" != "${EXPECTED_SHA}" ]' in text


# ---------------------------------------------------------------------------
# 3. PowerShell 5.1 AST Parse Check and Dry-Run Tests
# ---------------------------------------------------------------------------

def test_install_ps1_ast_parse_ps51() -> None:
    assert INSTALL_PS1.is_file()
    ps_exe = _require_powershell("install.ps1 AST parse verification")

    ast_check = (
        "$tokens = $null; $errors = $null; "
        f"[void][System.Management.Automation.Language.Parser]::ParseFile('{INSTALL_PS1}', [ref]$tokens, [ref]$errors); "
        "if ($errors -and $errors.Count -gt 0) { "
        "$errors | ForEach-Object { Write-Error $_.Message }; exit 1 "
        "}"
    )
    proc = subprocess.run(
        [ps_exe, "-NoProfile", "-Command", ast_check],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"PowerShell AST parse failed: {proc.stderr}"


@pytest.mark.parametrize(
    ("extra_args", "expected_backend", "expected_suffix"),
    [
        ([], "cuda", "windows-x64-cuda.zip"),
        (["-Backend", "vulkan", "-Version", "v2.0.0"], "vulkan", "windows-x64-vulkan.zip"),
    ],
)
def test_install_ps1_dry_run_and_fail_closed_checksum(
    extra_args: list[str],
    expected_backend: str,
    expected_suffix: str,
) -> None:
    ps_exe = _require_powershell("install.ps1 dry-run verification")
    proc = subprocess.run(
        [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(INSTALL_PS1), "-DryRun", *extra_args],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert f"backend={expected_backend}" in proc.stdout
    assert expected_suffix in proc.stdout
    assert "SHA256SUMS.txt" in proc.stdout
    assert "chonk --model " in proc.stdout

    text = INSTALL_PS1.read_text(encoding="utf-8")
    assert "Get-FileHash" in text
    assert "SHA256 mismatch" in text
    assert "SecurityProtocolType]::Tls12" in text


# ---------------------------------------------------------------------------
# 4. Docs Hygiene & README Preservation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rel", [
    "README.md", "scripts/README.md", "docs/BENCHMARKS.md", "docs/LINUX.md", "docs/CLIENTS.md",
    "docs/V2_RELEASE_ROADMAP.md", "docs/README.md", "docs/releases.md", "docs/troubleshooting.md",
    "docs/contributors.md",
    *(f"docs/models/{name}.md" for name in (
        "README", "hy41flash", "nemochonk", "nemo422b", "ling33", "glm54", "glm47flash",
        "glm53flash", "deepseek41", "qwen4", "ornith15", "cascade3", "other-moe",
    )),
    *(f"docs/benchmarks/{name}.md" for name in (
        "README", "methodology", "serving", "quality", "hy41flash", "nemochonk", "glm54", "qwen4", "ling33",
    )),
    *(f"docs/architecture/{name}.md" for name in ("README", "expert-cache", "engine-routing")),
])
def test_release_docs_are_ascii_lf(rel):
    data = (ROOT / rel).read_bytes()
    assert data.isascii() and b"\r" not in data and data.endswith(b"\n")


def test_roadmap_doc_clean_and_readme_links_valid() -> None:
    assert ROADMAP_DOC.is_file()
    doc = ROADMAP_DOC.read_text(encoding="utf-8")
    assert "\u2014" not in doc, "Em dash found in V2_RELEASE_ROADMAP.md"
    assert "\u2013" not in doc, "En dash found in V2_RELEASE_ROADMAP.md"
    assert " -- " not in doc.replace("chonk --model", ""), "Prose double dash found in V2_RELEASE_ROADMAP.md"
    assert "5090ef2882aa8c665218b633b840ef48afd186c0" in doc

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "\u2014" not in readme, "Em dash found in README.md"
    assert "\u2013" not in readme, "En dash found in README.md"
    assert "Not reported" not in readme, "Unwanted 'Not reported' cell found in README.md"
    assert not re.search(r"slot\s*#", readme, flags=re.IGNORECASE), "Internal 'Slot #' reference found in README.md"
    docs = ROOT / "docs"
    for page in (ROOT / "README.md", docs / "BENCHMARKS.md", docs / "releases.md",
                 *(docs / "benchmarks").rglob("*.md"), *(docs / "models").rglob("*.md")):
        content = page.read_text(encoding="utf-8")
        for stale in ("09d3048", "865.6", "card5_v11_to_v20"):
            assert stale not in content, f"Stale {stale} reference found in {page}"
    assert "5090ef2882aa8c665218b633b840ef48afd186c0" in readme
    assert "8989d0cb02c59a7962dc75fbb92a0eb6d81d4fe2" in readme
    assert "2f2ac13" in (ROOT / "docs/benchmarks/nemochonk.md").read_text(encoding="ascii")
    assert "scripts/install.sh" in readme
    assert "scripts/install.ps1" in readme
    assert "docs/BENCHMARKS.md" in readme
    owners = {
        "README.md": "docs/visuals_v2/chonk_v24_hero",
        "docs/architecture/README.md": "../visuals_v2/chonk_v24_arch",
        "docs/benchmarks/README.md": "../charts_v2/card_v24_cold_speedups",
        "docs/benchmarks/serving.md": "../charts_v2/card4_multiuser_scaling",
        "docs/benchmarks/quality.md": "../charts_v2/card3_quality_and_vram_envelope",
        "docs/benchmarks/qwen4.md": "../charts_v2/card1_qwen4_exact_3090",
    }
    for page, prefix in owners.items():
        path = ROOT / page
        content = path.read_text(encoding="ascii")
        assets = [f"{prefix}_{theme}.png" for theme in ("dark", "light")]
        if page == "docs/benchmarks/serving.md":
            assets.append("../visuals_v2/chonk_v2_5090_8agent_race_readme.gif")
        for asset in assets:
            assert asset in content, f"Missing visual in {page}: {asset}"
            assert (path.parent / asset).is_file(), asset
    assert not (ROOT / "docs/visuals_v2/chonk_v2_viral_race_readme.gif").exists()
    assert (ROOT / "docs/visuals_v2/social_preview_v2.png").is_file()
    assert len(list((ROOT / "docs/visuals_v2").iterdir())) == 6
    assert len(list((ROOT / "docs/charts_v2").iterdir())) == 8
    for ex in ("examples/chonk_swarm_demo.py", "examples/chonk_best_of_n.py", "examples/chonk_pr_audit_swarm.py"):
        assert (ROOT / ex).is_file(), f"Missing workflow example: {ex}"
    # Confirm every relative markdown file/image link and HTML src/srcset in README resolves on disk
    rel_targets = re.findall(r"\]\(([^)#\s]+)\)", readme) + re.findall(r'(?:src|srcset)="([^"]+)"', readme)
    for target in rel_targets:
        if target.startswith(("http://", "https://")):
            continue
        assert (ROOT / target).exists(), f"Broken relative link in README.md: {target}"

    benchmarks_path = ROOT / "docs" / "BENCHMARKS.md"
    assert benchmarks_path.is_file(), "Missing docs/BENCHMARKS.md"
    bench = benchmarks_path.read_text(encoding="utf-8")
    assert "\u2014" not in bench, "Em dash found in docs/BENCHMARKS.md"
    assert "\u2013" not in bench, "En dash found in docs/BENCHMARKS.md"
    assert "Not reported" not in bench, "Unwanted 'Not reported' cell found in docs/BENCHMARKS.md"
    assert not re.search(r"slot\s*#", bench, flags=re.IGNORECASE), "Internal 'Slot #' reference found in docs/BENCHMARKS.md"
    assert "2f2ac13f27b785c79689b4f5bd628d173b51230e" in bench
    bench_targets = re.findall(r"\]\(([^)#\s]+)\)", bench) + re.findall(r'(?:src|srcset)="([^"]+)"', bench)
    for target in bench_targets:
        if target.startswith(("http://", "https://")):
            continue
        assert (benchmarks_path.parent / target).exists(), f"Broken relative link in docs/BENCHMARKS.md: {target}"


def test_release_workflow_engine_p0_p1_gates() -> None:
    """Verify the engine patch, commit pin, sm_120a TC, NCCL off, --threads 2, licenses and bundle info."""
    patch_file = ROOT / "patches" / "chonk-v2.4.patch"
    assert patch_file.is_file() and patch_file.stat().st_size > 1_000_000

    raw = WORKFLOW_PATH.read_text(encoding="utf-8")
    data = yaml.safe_load(raw)
    assert data["env"]["CHONK_ENGINE_COMMIT"] == "8989d0cb02c59a7962dc75fbb92a0eb6d81d4fe2"
    for legacy in ("use_v2_0", "apply_v2", "v1.1"):
        assert legacy not in raw, f"Legacy build mode left in the release workflow: {legacy}"

    build_steps = data["jobs"]["build"]["steps"]
    step_runs = "\n".join(s.get("run", "") for s in build_steps)
    assert "-DCHONK_SM120A_MXFP4_TC=ON" in step_runs
    assert "-DCMAKE_DISABLE_FIND_PACKAGE_NCCL=ON" in step_runs
    assert "-DLLAMA_BUILD_COMMIT=" in step_runs
    assert "engine_commit=" in step_runs
    assert "--threads 0" not in step_runs

    steps = {s["name"]: s for s in build_steps if "name" in s}
    quants = "${{ needs.resolve-config.outputs.cuda_fa_quants == 'all' && 'all' || 'rc' }}"
    for tool, platform, path in (("ccache", "Linux", "~/.ccache"), ("sccache", "Windows", r"C:\sccache")):
        cache = steps[f"Cache {tool} ({platform})"]
        assert cache["if"] == f"matrix.platform == '{platform.lower()}'"
        assert cache["uses"] == "actions/cache@v4"
        assert cache["with"]["path"] == path
        base = tool + "-v2-${{ matrix.target }}-${{ env.LLAMA_CPP_BASE_SHA }}-"
        patch = base + "${{ hashFiles('patches/chonk-v2.4.patch') }}-"
        assert cache["with"]["key"] == patch + quants
        assert cache["with"]["restore-keys"].splitlines() == [patch, base]

    cache_size = "${{ matrix.backend == 'cuda' && '3G' || '500M' }}"
    linux = steps["Configure and build (Linux)"]
    assert '--cmake-arg "-DCMAKE_CUDA_FLAGS=--threads 2"' in linux["run"]
    assert linux["env"]["CCACHE_MAXSIZE"] == cache_size
    assert linux["env"]["CCACHE_COMPRESS"] == "1"
    assert linux["env"]["CCACHE_COMPRESSLEVEL"] == "6"
    assert linux["env"]["CCACHE_SLOPPINESS"] == "time_macros,include_file_mtime"
    assert "ccache --zero-stats" in linux["run"]

    install = steps["Install sccache (Windows)"]
    assert install["if"] == "matrix.platform == 'windows'"
    assert "Get-FileHash" in install["run"] and "$env:SCCACHE_WIN_SHA256" in install["run"]

    windows = steps["Configure and build (Windows)"]
    assert windows["env"]["SCCACHE_DIR"] == r"C:\sccache"
    assert windows["env"]["SCCACHE_CACHE_SIZE"] == cache_size
    assert windows["env"]["SCCACHE_IDLE_TIMEOUT"] == "0"
    cuda, vulkan = windows["run"].split(") else (")
    for build in (cuda, vulkan):
        assert "-DCMAKE_POLICY_DEFAULT_CMP0141=NEW" in build
        assert '"-DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=" ^' in build
        assert "-DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded" not in build
        assert "-DCMAKE_C_COMPILER_LAUNCHER=sccache" in build
        assert "-DCMAKE_CXX_COMPILER_LAUNCHER=sccache" in build
    assert "-DCMAKE_CUDA_COMPILER_LAUNCHER=sccache" in cuda
    assert '"-DCMAKE_CUDA_FLAGS=--threads 2"' in cuda
    assert "sccache --stop-server" in windows["run"]

    # P0.5 license packaging: both Linux and Windows archives must bundle MIT LICENSE + upstream llama.cpp LICENSE
    linux_pkg = next(s["run"] for s in build_steps if s.get("name") == "Stage and package bundle (Linux)")
    win_pkg = next(s["run"] for s in build_steps if s.get("name") == "Stage and package bundle (Windows)")
    assert linux_pkg.count('cp chonk_launch.py "${STAGE}/chonk_launch.py"') == 1
    assert win_pkg.count('Copy-Item "chonk_launch.py" (Join-Path $stage "chonk_launch.py") -Force') == 1
    assert 'cp LICENSE "${STAGE}/LICENSE"' in linux_pkg
    assert 'cp llama_src/LICENSE "${STAGE}/LICENSE-llama.cpp.txt"' in linux_pkg
    assert 'Copy-Item "LICENSE" (Join-Path $stage "LICENSE") -Force' in win_pkg
    assert 'Copy-Item "llama_src\\LICENSE" (Join-Path $stage "LICENSE-llama.cpp.txt") -Force' in win_pkg
    assert "engine_commit=${CHONK_ENGINE_COMMIT}\nengine_v2_4_commit=${CHONK_ENGINE_COMMIT}\n" in linux_pkg
    assert "engine_commit=$env:CHONK_ENGINE_COMMIT\nengine_v2_4_commit=$env:CHONK_ENGINE_COMMIT\n" in win_pkg
    assert "sha256sum patches/chonk-v2.4.patch" in linux_pkg
    assert "chonk_v2_4_sha256=${V24_SHA256}\nEOF\n" in linux_pkg
    assert 'Get-FileHash -Algorithm SHA256 "patches/chonk-v2.4.patch"' in win_pkg
    assert 'chonk_v2_4_sha256=$v24Sha256\n"@' in win_pkg
    assert 'cp scripts/analyze_glm54_trace.py "${STAGE}/scripts/analyze_glm54_trace.py"' in linux_pkg
    assert 'Copy-Item "scripts\\analyze_glm54_trace.py" (Join-Path $scriptsStage "analyze_glm54_trace.py") -Force' in win_pkg
    assert "python3 scripts/verify_linux_bundle_isa.py" in linux_pkg
    assert "python scripts/verify_windows_bundle_dlls.py" in win_pkg


def test_staged_launcher_works_without_native(tmp_path):
    stage = tmp_path / "release bundle"
    stage.mkdir()
    launcher = stage / "chonk_launch.py"
    shutil.copyfile(ROOT / launcher.name, launcher)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHONPATH", "CHONK_", "GGML_", "LLAMA_", "CUDA_"))}
    env["CHONK_MODELS_DIR"] = str(tmp_path / "models")

    def run(*args, expected=0):
        result = subprocess.run(
            [sys.executable, "-I", "-B", str(launcher), *args], cwd=stage, env=env,
            capture_output=True, text=True, timeout=30,
        )
        assert result.returncode == expected, result.stderr
        return result

    assert "--engine" in run("--help").stdout
    flags = ["--dry-run", "-m", "model.gguf", "--os", "linux", "--threads", "8"]
    assert "llama-server" in run(*flags).stdout
    refused = run(*flags, "--engine", "cuda-native", expected=2)
    assert "[chonk] engine=none" in refused.stderr and not refused.stdout
    for target in ("linux", "windows"):
        for backend in ("cuda", "vulkan"):
            flags = ["--dry-run", "--json", "--os", target, "--backend", backend]
            for args in (["run", "nemochonk"], ["run", "glm54", "--engine", "llama"]):
                result = run(*args, *flags)
                payload = json.loads(result.stdout)
                assert (payload["os"], payload["backend"]) == (target, backend)
                assert "llama-server" in payload["cmd"][0]
                assert result.stderr.count("[chonk] engine=llama ") == 1
    assert list(stage.iterdir()) == [launcher]


def test_retired_patches_are_gone() -> None:
    for rel in RETIRED_PATCHES:
        assert not (ROOT / rel).exists(), f"Retired patch is back: {rel}"
    for path in (
        LINUX_DOC,
        ROADMAP_DOC,
        WORKFLOW_PATH,
        ROOT / ".gitattributes",
        ROOT / "scripts" / "build_linux_cuda.sh",
        ROOT / "scripts" / "Containerfile.linux-cuda",
    ):
        text = path.read_text(encoding="utf-8")
        for rel in RETIRED_PATCHES:
            assert Path(rel).name not in text, f"{path.name} still names {rel}"
    for path in (LINUX_DOC, ROADMAP_DOC):
        assert "patches/chonk-v2.4.patch" in path.read_text(encoding="utf-8")


def test_readme_does_not_link_retired_patches() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert not [rel for rel in RETIRED_PATCHES if rel in readme]
    assert "patches/chonk-v2.4.patch" in readme
