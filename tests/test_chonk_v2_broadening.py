"""CPU-only pytest suite for chonk.cpp v2 broadening (launcher, scripts, and C++ patch).

Zero GPU usage, zero nvidia-smi/CUDA execution, zero network calls.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import chonk_launch as cl  # noqa: E402


# ---------------------------------------------------------------------------
# 1. All 6 NVIDIA VRAM Tiers + AMD 12GB Vulkan
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("smi_line", "expected_tier", "expected_sm", "expected_ctas", "expected_borrow", "expected_max_in_graph"),
    [
        ("NVIDIA GeForce RTX 3060, 8.6, 12288", "12GB", "sm_86", 4, 0, 8),
        ("NVIDIA RTX A4000, 8.6, 16384", "16GB", "sm_86", 4, 0, 8),
        ("Tesla T4, 7.5, 15360", "16GB", "sm_75", 4, 0, 8),
        ("NVIDIA GeForce RTX 3090, 8.6, 24576", "24GB", "sm_86", 4, 1, 8),
        ("NVIDIA GeForce RTX 4090, 8.9, 24564", "24GB", "sm_89", 8, 1, 8),
        ("NVIDIA GeForce RTX 5090, 12.0, 32607", "32GB", "sm_120", 8, 1, 32),
        ("NVIDIA RTX A6000, 8.6, 49140", "48GB", "sm_86", 4, 1, 32),
        ("NVIDIA L40S, 8.9, 46068", "48GB", "sm_89", 8, 1, 32),
        ("NVIDIA RTX PRO 6000 Blackwell, 12.0, 98304", "96GB", "sm_120", 8, 0, 32),
    ],
)
def test_all_six_nvidia_vram_tiers(
    smi_line: str,
    expected_tier: str,
    expected_sm: str,
    expected_ctas: int,
    expected_borrow: int,
    expected_max_in_graph: int,
) -> None:
    plan = cl.create_launch_plan(
        bin_dir=Path("/opt/chonk/bin"),
        model=Path("/models/NemoChonk-Nano-95B-Q8_0-MXFP4.gguf"),
        draft=Path("/models/mtp-NemoChonk-Nano.gguf"),
        os_override="linux",
        smi_runner=lambda _cmd: smi_line,
    )
    assert plan.gpu.sm_arch == expected_sm
    assert plan.profile.tier == expected_tier
    assert plan.profile.fill_ctas == expected_ctas
    assert plan.profile.moe_cache_borrow == expected_borrow
    assert plan.profile.max_in_graph == expected_max_in_graph
    assert plan.env["LLAMA_CHONK_MOE_PREFETCH"] == "1"
    assert plan.env["LLAMA_NEMOCHONK_MOE_PREFETCH"] == "1"
    assert plan.env["LLAMA_NEMOCHONK_GDP3"] == "compact"
    assert plan.env["LLAMA_MMVQ_MXFP4_REUSE"] == "0"


def test_amd_12gb_vulkan_profile() -> None:
    plan = cl.create_launch_plan(
        bin_dir=Path("C:/bin"),
        model=Path("D:/models/NemoChonk-Nano-Q4_K_M-MXFP4.gguf"),
        backend="vulkan",
        os_override="windows",
        vram_gib=12.0,
        dry_run=True,
    )
    assert plan.backend == "vulkan"
    assert plan.profile.tier == "12GB"
    assert plan.env["LLAMA_NEMOCHONK_GDP3"] == "0"
    assert plan.env["LLAMA_CHONK_MOE_PREFETCH"] == "0"
    assert "-cmoe" not in plan.cmd
    assert "--moe-cache-fit" not in plan.cmd
    assert "-ot" in plan.cmd
    ot_pattern = plan.cmd[plan.cmd.index("-ot") + 1]
    assert ot_pattern.endswith("=CPU")
    regex = re.compile(ot_pattern.removesuffix("=CPU"))
    # Layers 0..2 stay on GPU, layers 3..39 route to CPU
    for il in range(3):
        assert regex.search(f"blk.{il}.ffn_gate_up_exps.weight") is None
    for il in range(3, 40):
        assert regex.search(f"blk.{il}.ffn_gate_up_exps.weight") is not None
    assert plan.cmd[0].endswith("llama-server.exe")


# ---------------------------------------------------------------------------
# 2. Linux vs Windows Headroom Margins & 96GB Resident-VRAM Mode
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("tier", ["12GB", "16GB", "24GB", "32GB", "48GB", "96GB"])
def test_linux_tighter_fitt_than_windows(tier: str) -> None:
    win_plan = cl.create_launch_plan(
        bin_dir=Path("C:/bin"),
        model=Path("C:/models/qwen4-35b-a3b.gguf"),
        os_override="windows",
        vram_tier=tier,
        dry_run=True,
    )
    lin_plan = cl.create_launch_plan(
        bin_dir=Path("/usr/local/bin"),
        model=Path("/models/qwen4-35b-a3b.gguf"),
        os_override="linux",
        vram_tier=tier,
        dry_run=True,
    )
    assert lin_plan.profile.fitt_mib < win_plan.profile.fitt_mib
    assert win_plan.cmd[0].endswith("llama-server.exe")
    assert lin_plan.cmd[0].endswith("/llama-server")


def test_96gb_resident_vram_and_np8_batching() -> None:
    plan = cl.create_launch_plan(
        bin_dir=Path("/opt/chonk/bin"),
        model=Path("/models/NemoChonk-Nano-95B.gguf"),
        draft=Path("/models/mtp.gguf"),
        os_override="linux",
        vram_gib=96.0,
        dry_run=True,
    )
    assert plan.profile.tier == "96GB"
    assert plan.profile.resident_vram is True
    assert "-cmoe" not in plan.cmd
    assert "--moe-cache-fit" not in plan.cmd
    assert "-np" in plan.cmd and plan.cmd[plan.cmd.index("-np") + 1] == "8"
    assert "--spec-draft-n-max" in plan.cmd and plan.cmd[plan.cmd.index("--spec-draft-n-max") + 1] == "3"

    # Opt-in --force-cmoe (e.g. >96GB model like DeepSeek-671B) enables cache + max_in_graph=32
    forced = cl.create_launch_plan(
        bin_dir=Path("/opt/chonk/bin"),
        model=Path("/models/DeepSeek-V3-671B.gguf"),
        os_override="linux",
        vram_gib=96.0,
        force_cmoe=True,
        dry_run=True,
    )
    assert forced.profile.resident_vram is False
    assert "-cmoe" in forced.cmd
    assert "--moe-cache-fit" in forced.cmd
    assert forced.env["LLAMA_MOE_CACHE_MAX_IN_GRAPH"] == "32"


def test_multiuser_np_bumps_max_in_graph_to_32() -> None:
    p1 = cl.create_launch_plan(
        bin_dir=Path("/bin"),
        model=Path("/m/NemoChonk.gguf"),
        os_override="linux",
        vram_tier="24GB",
        n_parallel=1,
        dry_run=True,
    )
    p8 = cl.create_launch_plan(
        bin_dir=Path("/bin"),
        model=Path("/m/NemoChonk.gguf"),
        os_override="linux",
        vram_tier="24GB",
        n_parallel=8,
        dry_run=True,
    )
    assert p1.env["LLAMA_MOE_CACHE_MAX_IN_GRAPH"] == "8"
    assert p8.env["LLAMA_MOE_CACHE_MAX_IN_GRAPH"] == "32"


# ---------------------------------------------------------------------------
# 3. Model Family Detection & Env Flags (NemoChonk, Qwen4, DeepSeek, Mixtral)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("model_name", "expected_family", "expect_gdp3", "expected_spec_type"),
    [
        ("NemoChonk-Nano-95B-Q8_0-MXFP4.gguf", "nemochonk", True, "draft-mtp"),
        ("Qwen4-35B-A3B-Q4_K_M.gguf", "qwen4-moe", False, "draft-mtp"),
        ("Qwen3.5-MoE-35B-A3B.gguf", "qwen4-moe", False, "draft-mtp"),
        ("Qwen3Next-80B-A3B.gguf", "qwen4-moe", False, "draft-mtp"),
        ("DeepSeek-V3-0324-UD-Q4_K_XL.gguf", "deepseek-moe", False, "draft-mtp"),
        ("Mixtral-8x22B-Instruct-Q4_K_M.gguf", "mixtral", False, "draft"),
    ],
)
def test_model_family_detection_and_flags(
    model_name: str,
    expected_family: str,
    expect_gdp3: bool,
    expected_spec_type: str,
) -> None:
    plan = cl.create_launch_plan(
        bin_dir=Path("/bin"),
        model=Path(f"/models/{model_name}"),
        draft=Path("/models/draft.gguf"),
        os_override="linux",
        vram_tier="24GB",
        dry_run=True,
    )
    assert plan.model_family == expected_family
    assert ("LLAMA_NEMOCHONK_GDP3" in plan.env) is expect_gdp3
    assert plan.env["LLAMA_CHONK_MOE_PREFETCH"] == "1"
    assert plan.cmd[plan.cmd.index("--spec-type") + 1] == expected_spec_type


# ---------------------------------------------------------------------------
# 4. Rejected / Drifting Knob Guardrails & Dry-Run CPU Purity
# ---------------------------------------------------------------------------

def test_rejected_knobs_strictly_off_and_validated() -> None:
    plan = cl.create_launch_plan(
        bin_dir=Path("/bin"),
        model=Path("/m/Qwen4-35B-A3B.gguf"),
        draft=Path("/m/mtp.gguf"),
        os_override="linux",
        vram_tier="32GB",
        dry_run=True,
    )
    for bad_env in cl.REJECTED_ENV_VARS:
        assert bad_env not in plan.env
    assert "--suffix-cache" not in plan.cmd
    assert plan.env["LLAMA_MMVQ_MXFP4_REUSE"] == "0"

    # Tampering any rejected knob into env/cmd must fail closed
    for bad_env in ("LLAMA_SUFFIX_CACHE", "LLAMA_V2_D1", "LLAMA_V2_E1", "LLAMA_V2_K2", "LLAMA_MOE_CACHE_PROBATION"):
        bad_plan = cl.LaunchPlan(
            os_name=plan.os_name,
            backend=plan.backend,
            model_family=plan.model_family,
            gpu=plan.gpu,
            profile=plan.profile,
            env={**plan.env, bad_env: "1"},
            cmd=list(plan.cmd),
            rejected_knobs_off=plan.rejected_knobs_off,
        )
        with pytest.raises(cl.LaunchConfigError):
            cl.validate_launch_plan(bad_plan)

    bad_cmd_plan = cl.LaunchPlan(
        os_name=plan.os_name,
        backend=plan.backend,
        model_family=plan.model_family,
        gpu=plan.gpu,
        profile=plan.profile,
        env=dict(plan.env),
        cmd=[*plan.cmd, "--suffix-cache"],
        rejected_knobs_off=plan.rejected_knobs_off,
    )
    with pytest.raises(cl.LaunchConfigError, match="suffix-cache"):
        cl.validate_launch_plan(bad_cmd_plan)


def test_dry_run_and_json_export_never_invoke_subprocesses(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def _forbid(*args, **kwargs):
        raise AssertionError(f"subprocess must NEVER run in --dry-run/--print-cmd: {args}")

    monkeypatch.setattr(subprocess, "run", _forbid)
    monkeypatch.setattr(subprocess, "Popen", _forbid)

    json_out = tmp_path / "plan.json"
    rc = cl.main([
        "--dry-run",
        "--json",
        "--json-out", str(json_out),
        "--os", "linux",
        "--vram-tier", "48GB",
        "-m", "/models/Qwen4-35B-A3B.gguf",
    ])
    assert rc == 0
    stdout_obj = json.loads(capsys.readouterr().out)
    file_obj = json.loads(json_out.read_text(encoding="utf-8"))
    assert stdout_obj == file_obj
    assert stdout_obj["profile"]["tier"] == "48GB"
    assert stdout_obj["profile"]["fitt_mib"] == 1792
    assert stdout_obj["env"]["LLAMA_CHONK_MOE_PREFETCH"] == "1"


# ---------------------------------------------------------------------------
# 5. Shell Script Syntax Checks & C++ Broadening Patch Integrity
# ---------------------------------------------------------------------------

def _find_git_bash() -> str | None:
    candidates = [
        r"C:\Program Files\Git\bin\bash.exe",
        shutil.which("bash"),
    ]
    for cand in candidates:
        if cand and Path(cand).is_file() and "system32" not in cand.lower():
            return cand
    return None


def test_linux_shell_scripts_syntax_and_lf() -> None:
    scripts = [
        ROOT / "scripts" / "run_chonk.sh",
        ROOT / "scripts" / "build_linux_cuda.sh",
    ]
    bash_exe = _find_git_bash()
    assert bash_exe is not None, "Git Bash or POSIX bash required for bash -n verification"

    for script in scripts:
        raw = script.read_bytes()
        assert b"\r\n" not in raw, f"{script.name} must use LF line endings for Linux"
        proc = subprocess.run([bash_exe, "-n", str(script)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"bash -n failed for {script}: {proc.stderr}"


def test_cpp_broadening_patch_integrity_and_apply_check() -> None:
    patch_file = ROOT / "patches" / "chonk-v2-broadening.patch"
    assert patch_file.is_file()
    text = patch_file.read_text(encoding="utf-8")

    # Verify expected generalized symbols and architecture coverage
    assert "LLAMA_CHONK_MOE_PREFETCH" in text
    assert "LLAMA_NEMOCHONK_MOE_PREFETCH" in text
    assert "configured_max_in_graph" in text
    assert "after_lookup" in text
    for rel_path in (
        "src/llama-moe-cache.cpp",
        "src/models/qwen4exp.cpp",
        "src/models/qwen35moe.cpp",
        "src/models/qwen3next.cpp",
        "src/models/deepseek2.cpp",
        "src/models/deepseek4.cpp",
    ):
        assert f"a/{rel_path}" in text

    repo_dir = ROOT / "llama_src"
    if (repo_dir / ".git").is_dir():
        verify_tree = ROOT / "_pytest_verify_v11"
        if verify_tree.exists():
            subprocess.run(["git", "-C", str(repo_dir), "worktree", "remove", "--force", str(verify_tree)], check=False)
        # Lab checkouts carry a v1.1-base ref. A llama_src created by
        # scripts/build_linux_cuda.sh only has the pinned base commit, so
        # rebuild the v1.1 tree from it by applying chonk-v1.1.patch.
        has_v11_ref = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "--verify", "--quiet", "v1.1-base^{commit}"],
            capture_output=True,
            check=False,
        ).returncode == 0
        try:
            subprocess.run(
                ["git", "-C", str(repo_dir), "worktree", "add", "--detach", str(verify_tree),
                 "v1.1-base" if has_v11_ref else "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(["git", "-C", str(verify_tree), "config", "core.longpaths", "true"], check=True)
            if not has_v11_ref:
                subprocess.run(
                    ["git", "-C", str(verify_tree), "apply", "--whitespace=nowarn",
                     str(ROOT / "release_bundle" / "chonk-v1.1.patch")],
                    check=True,
                    capture_output=True,
                    text=True,
                )
            chk = subprocess.run(
                ["git", "-C", str(verify_tree), "apply", "--whitespace=error", "--check", str(patch_file)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert chk.returncode == 0, f"git apply --check failed: {chk.stderr}"
        finally:
            subprocess.run(["git", "-C", str(repo_dir), "worktree", "remove", "--force", str(verify_tree)], check=False)
