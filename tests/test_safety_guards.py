"""Host RAM preflight in chonk_launch.py and the install dir guard in install.sh.

CPU-only: no GPU, no nvidia-smi, no network. Model files are sparse.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import chonk_launch as cl  # noqa: E402

GIB = 1024 ** 3
INSTALL_SH = ROOT / "scripts" / "install.sh"


def _sparse(path: Path, size: int) -> Path:
    with path.open("wb") as fh:
        if sys.platform == "win32":
            import ctypes
            import msvcrt

            FSCTL_SET_SPARSE = 0x000900C4
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.DeviceIoControl.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32,
                ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p,
            ]
            k32.DeviceIoControl.restype = ctypes.c_int
            k32.SetFilePointerEx.argtypes = [
                ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_uint32,
            ]
            k32.SetFilePointerEx.restype = ctypes.c_int
            k32.SetEndOfFile.argtypes = [ctypes.c_void_p]
            k32.SetEndOfFile.restype = ctypes.c_int
            handle = msvcrt.get_osfhandle(fh.fileno())
            returned = ctypes.c_uint32(0)
            if not k32.DeviceIoControl(handle, FSCTL_SET_SPARSE, None, 0, None, 0, ctypes.byref(returned), None):
                raise OSError(ctypes.get_last_error(), "FSCTL_SET_SPARSE failed")
            if not k32.SetFilePointerEx(handle, size, None, 0):
                raise OSError(ctypes.get_last_error(), "SetFilePointerEx failed")
            if not k32.SetEndOfFile(handle):
                raise OSError(ctypes.get_last_error(), "SetEndOfFile failed")
        else:
            fh.truncate(size)
    return path


def _plan(model: Path, draft: Path | None = None, tier: str = "24GB") -> cl.LaunchPlan:
    return cl.create_launch_plan(
        bin_dir=Path("/opt/chonk/bin"),
        model=model,
        draft=draft,
        os_override="linux",
        vram_tier=tier,
    )


# ---------------------------------------------------------------------------
# RAM preflight
# ---------------------------------------------------------------------------

def test_read_mem_available_from_fake_meminfo(tmp_path: Path) -> None:
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal:       65536000 kB\n"
        "MemFree:         1000000 kB\n"
        "MemAvailable:   59768832 kB\n"
        "Buffers:           12345 kB\n",
        encoding="ascii",
    )
    assert cl.read_mem_available_bytes(meminfo) == 59768832 * 1024


def test_read_mem_available_missing_field_or_file(tmp_path: Path) -> None:
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 1024 kB\n", encoding="ascii")
    assert cl.read_mem_available_bytes(meminfo) is None
    if sys.platform != "win32":
        assert cl.read_mem_available_bytes(tmp_path / "nope") is None


def test_estimate_counts_full_target_when_experts_on_host(tmp_path: Path) -> None:
    model = _sparse(tmp_path / "NemoChonk-Nano-95B-Q8_0-MXFP4.gguf", 50 * GIB)
    draft = _sparse(tmp_path / "mtp-NemoChonk-Nano.gguf", 2 * GIB)
    plan = _plan(model, draft)
    assert plan.profile.use_cmoe
    est = cl.estimate_host_ram_bytes(plan.profile, model=model, draft=draft)
    assert est == 50 * GIB + 2 * GIB + int(cl.HOST_RAM_OVERHEAD_GIB * GIB)

    vk = cl.create_launch_plan(
        bin_dir=Path("/opt/chonk/bin"), model=model, backend="vulkan", os_override="linux"
    )
    vk_est = cl.estimate_host_ram_bytes(vk.profile, model=model)
    assert vk_est == 50 * GIB + vk.profile.cache_ram_mib * 1024 * 1024 + int(cl.HOST_RAM_OVERHEAD_GIB * GIB)


def test_estimate_resident_96gb_skips_target_weights(tmp_path: Path) -> None:
    model = _sparse(tmp_path / "NemoChonk.gguf", 50 * GIB)
    draft = _sparse(tmp_path / "mtp.gguf", 2 * GIB)
    plan = _plan(model, draft, tier="96GB")
    assert plan.profile.resident_vram and not plan.profile.use_cmoe
    est = cl.estimate_host_ram_bytes(plan.profile, model=model, draft=draft)
    assert est == 2 * GIB + int(cl.HOST_RAM_OVERHEAD_GIB * GIB)


def test_estimate_missing_model_returns_none(tmp_path: Path) -> None:
    plan = _plan(tmp_path / "missing.gguf")
    assert cl.estimate_host_ram_bytes(plan.profile, model=tmp_path / "missing.gguf") is None
    assert cl.check_host_ram(plan, model=tmp_path / "missing.gguf", available_bytes=1) is None


def test_check_host_ram_fails_with_both_numbers(tmp_path: Path) -> None:
    model = _sparse(tmp_path / "NemoChonk.gguf", 50 * GIB)
    plan = _plan(model)
    with pytest.raises(cl.LaunchConfigError) as exc:
        cl.check_host_ram(plan, model=model, available_bytes=30 * GIB)
    msg = str(exc.value)
    assert "51.0 GiB" in msg and "30.0 GiB" in msg
    assert "--skip-ram-check" in msg


def test_check_host_ram_warns_on_low_headroom(tmp_path: Path) -> None:
    model = _sparse(tmp_path / "NemoChonk.gguf", 50 * GIB)
    plan = _plan(model)
    warning = cl.check_host_ram(plan, model=model, available_bytes=53 * GIB)
    assert warning is not None and "2.0 GiB" in warning
    assert cl.check_host_ram(plan, model=model, available_bytes=64 * GIB) is None
    assert cl.check_host_ram(plan, model=model, available_bytes=None) is None


def test_measured_3090_box_passes_without_warning(tmp_path: Path) -> None:
    # 49.72 GiB target + 1.80 GiB MTP draft with ~57 GiB MemAvailable on a 64 GB host.
    model = _sparse(tmp_path / "NemoChonk.gguf", int(49.72 * GIB))
    draft = _sparse(tmp_path / "mtp.gguf", int(1.80 * GIB))
    plan = _plan(model, draft)
    assert cl.check_host_ram(plan, model=model, draft=draft, available_bytes=57 * GIB) is None


def _main_args(model: Path, *extra: str) -> list[str]:
    return ["--os", "linux", "--vram-tier", "24GB", "-m", str(model), *extra]


def test_main_refuses_launch_when_ram_too_small(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def _forbid(*args, **kwargs):
        raise AssertionError("llama-server must not start when the RAM check fails")

    model = _sparse(tmp_path / "NemoChonk.gguf", 50 * GIB)
    monkeypatch.setattr(cl, "read_mem_available_bytes", lambda *a, **k: 8 * GIB)
    monkeypatch.setattr(subprocess, "run", _forbid)
    assert cl.main(_main_args(model)) == 2
    assert "not enough free RAM" in capsys.readouterr().err


def test_main_skip_ram_check_launches(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def _fake_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    def _no_read(*a, **k):
        raise AssertionError("meminfo must not be read with --skip-ram-check")

    model = _sparse(tmp_path / "NemoChonk.gguf", 50 * GIB)
    monkeypatch.setattr(cl, "read_mem_available_bytes", _no_read)
    monkeypatch.setattr(subprocess, "run", _fake_run)
    assert cl.main(_main_args(model, "--skip-ram-check")) == 0
    # --vram-tier also asks nvidia-smi for the compute capability, only the server launch counts here.
    launches = [c for c in calls if c[0] != "nvidia-smi"]
    assert len(launches) == 1 and launches[0][0].endswith("llama-server")


def test_printed_plans_are_not_refused_for_lack_of_ram(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def _no_read(*a, **k):
        raise AssertionError("meminfo must not be read for --dry-run")

    model = _sparse(tmp_path / "NemoChonk.gguf", 50 * GIB)
    monkeypatch.setattr(cl, "read_mem_available_bytes", _no_read)
    assert cl.main(_main_args(model, "--dry-run")) == 0
    # --print-cmd plans for the free RAM of this machine, but it starts nothing.
    monkeypatch.setattr(cl, "read_mem_available_bytes", lambda *a, **k: 8 * GIB)
    assert cl.main(_main_args(model, "--print-cmd")) == 0


# ---------------------------------------------------------------------------
# install.sh install dir guard
# ---------------------------------------------------------------------------

def _bash() -> str:
    if sys.platform == "win32":
        pytest.skip("POSIX bash required")
    exe = shutil.which("bash")
    if exe is None or "system32" in exe.lower():
        pytest.skip("POSIX bash required")
    return exe


def _check_dir(home: Path, target: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, HOME=str(home))
    return subprocess.run(
        [_bash(), "-c", 'source "$1" && check_install_dir "$2"', "_", str(INSTALL_SH), target],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


@pytest.fixture()
def fake_home(tmp_path: Path) -> Path:
    home = tmp_path / "home" / "user"
    home.mkdir(parents=True)
    (home / "notes.txt").write_text("keep me\n", encoding="utf-8")
    return home


@pytest.mark.parametrize(
    "target",
    ["", "/", "{home}", "{home}/", "{home}/../user", "{home}/..", "{home}/stuff", "{home}/afile", "{home}/link"],
)
def test_install_dir_guard_refuses(fake_home: Path, target: str) -> None:
    _bash()
    stuff = fake_home / "stuff"
    stuff.mkdir()
    (stuff / "thesis.tex").write_text("x\n", encoding="utf-8")
    (fake_home / "afile").write_text("x\n", encoding="utf-8")
    (fake_home / "link").symlink_to(fake_home)
    proc = _check_dir(fake_home, target.format(home=fake_home))
    assert proc.returncode != 0
    assert "error:" in proc.stderr
    assert (fake_home / "notes.txt").is_file()
    assert (stuff / "thesis.tex").is_file()


def test_install_dir_guard_allows_fresh_empty_and_previous_installs(fake_home: Path) -> None:
    assert _check_dir(fake_home, str(fake_home / ".local" / "share" / "chonk")).returncode == 0

    empty = fake_home / "empty"
    empty.mkdir()
    assert _check_dir(fake_home, str(empty)).returncode == 0

    marked = fake_home / "marked"
    marked.mkdir()
    (marked / ".chonk-install").write_text("chonk.cpp latest cuda\n", encoding="utf-8")
    (marked / "junk").write_text("x\n", encoding="utf-8")
    assert _check_dir(fake_home, str(marked)).returncode == 0

    legacy = fake_home / "legacy"
    (legacy / "bin").mkdir(parents=True)
    (legacy / "chonk_launch.py").write_text("", encoding="utf-8")
    (legacy / "bin" / "llama-server").write_text("", encoding="utf-8")
    proc = _check_dir(fake_home, str(legacy))
    assert proc.returncode == 0, proc.stderr


def test_install_sh_dry_run_rejects_home_install_dir(fake_home: Path) -> None:
    env = dict(os.environ, HOME=str(fake_home))
    proc = subprocess.run(
        [_bash(), str(INSTALL_SH), "--dry-run", "--install-dir", str(fake_home)],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert proc.returncode == 2
    assert "refusing" in proc.stderr
    assert (fake_home / "notes.txt").is_file()


def test_install_sh_piped_to_bash_still_runs() -> None:
    proc = subprocess.run(
        [_bash(), "-s", "--", "--dry-run"],
        input=INSTALL_SH.read_text(encoding="utf-8"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "[dry-run] install_dir=" in proc.stdout


def test_install_ps1_has_install_dir_guard() -> None:
    text = (ROOT / "scripts" / "install.ps1").read_text(encoding="utf-8")
    assert "function Assert-ChonkInstallDir" in text
    guard_idx = text.rindex("Assert-ChonkInstallDir $InstallDir")
    assert guard_idx < text.index("Move-Item -LiteralPath $stageDir -Destination $installFull")
    assert "Remove-Item -Path $InstallDir -Recurse -Force" not in text
    assert ".chonk-install" in text
    assert "$backupDir" in text


def test_public_repo_hygiene_no_local_paths_or_internal_queues() -> None:
    """Block personal scratch paths, machine LUIDs, internal queues, and raw GPQA Q&A from tracked files."""
    import json

    tracked = subprocess.check_output(
        ["git", "-C", str(ROOT), "ls-files"], text=True
    ).splitlines()
    scratch_rx = re.compile(
        r"\.t3[/\\]+scr" + r"atch|C:[/\\]+Users[/\\]+An" + r"dy|E:[/\\]+mod" + r"els[/\\]+nemochonk",
        re.I,
    )
    queue_name = "SIGNAL_" + "ROLLOUT_QUEUE"
    gpqa_qa_rx = re.compile(r'"correct_an' + r'swer"\s*:|"gold_let' + r'ter"\s*:')

    def _scan_json(obj: object, rel: str, violations: list[str]) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if str(k).lower() == "luid":
                    violations.append(f"{rel}: machine-local luid field")
                _scan_json(v, rel, violations)
        elif isinstance(obj, list):
            for item in obj:
                _scan_json(item, rel, violations)
        elif isinstance(obj, str):
            if scratch_rx.search(obj):
                violations.append(f"{rel}: personal local/scratch path in JSON string")

    violations: list[str] = []
    for rel in tracked:
        assert queue_name not in rel, f"Internal queue file must never be tracked: {rel}"
        if rel.endswith((".png", ".gif", ".jpg", ".ico", ".pdf", ".mp4")):
            continue
        p = ROOT / rel
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if scratch_rx.search(txt):
            violations.append(f"{rel}: personal local/scratch path")
        if queue_name in txt:
            violations.append(f"{rel}: internal queue reference")
        if rel.startswith("docs/receipts/") and gpqa_qa_rx.search(txt):
            violations.append(f"{rel}: raw GPQA Q&A fields in public receipt")
        if rel.endswith(".json"):
            try:
                _scan_json(json.loads(txt), rel, violations)
            except json.JSONDecodeError:
                pass
    assert not violations, "Public-repo hygiene violations:\n" + "\n".join(violations)


# ---------------------------------------------------------------------------
# Vision (--mmproj) and Issue #7 throughput/VRAM warnings
# ---------------------------------------------------------------------------

def test_mmproj_and_no_mmproj_offload_flags(tmp_path: Path) -> None:
    model = _sparse(tmp_path / "NemoChonk.gguf", 50 * GIB)
    mmproj = _sparse(tmp_path / "mmproj-Q8_0.gguf", 2 * GIB)

    plan_gpu = cl.create_launch_plan(
        bin_dir=Path("/opt/chonk/bin"),
        model=model,
        mmproj=mmproj,
        os_override="linux",
        vram_tier="24GB",
    )
    assert "--mmproj" in plan_gpu.cmd
    assert plan_gpu.cmd[plan_gpu.cmd.index("--mmproj") + 1] == str(mmproj).replace("\\", "/")
    assert "--no-mmproj-offload" not in plan_gpu.cmd

    warns_gpu = cl.collect_launch_warnings(plan_gpu, model=model, mmproj=mmproj, no_mmproj_offload=False)
    assert any("--no-mmproj-offload" in w and "1.83 GiB" in w for w in warns_gpu)

    plan_cpu = cl.create_launch_plan(
        bin_dir=Path("/opt/chonk/bin"),
        model=model,
        mmproj=mmproj,
        no_mmproj_offload=True,
        os_override="linux",
        vram_tier="24GB",
    )
    assert "--no-mmproj-offload" in plan_cpu.cmd
    warns_cpu = cl.collect_launch_warnings(plan_cpu, model=model, mmproj=mmproj, no_mmproj_offload=True)
    assert not any("--no-mmproj-offload" in w for w in warns_cpu)

    # Host RAM estimate includes mmproj when kept on CPU
    est_cpu = cl.estimate_host_ram_bytes(plan_cpu.profile, model=model, mmproj=mmproj, no_mmproj_offload=True)
    est_gpu = cl.estimate_host_ram_bytes(plan_gpu.profile, model=model, mmproj=mmproj, no_mmproj_offload=False)
    assert est_cpu == est_gpu + 2 * GIB

    with pytest.raises(cl.LaunchConfigError, match="--no-mmproj-offload requires --mmproj"):
        cl.create_launch_plan(
            bin_dir=Path("/opt/chonk/bin"),
            model=model,
            no_mmproj_offload=True,
            os_override="linux",
            vram_tier="24GB",
        )


def test_issue7_low_cache_and_large_ubatch_warnings(tmp_path: Path) -> None:
    model = _sparse(tmp_path / "NemoChonk.gguf", 50 * GIB)

    # Default 24GB uses -ub 4096 -> triggers large -ub warning
    plan_default = _plan(model, tier="24GB")
    warns_default = cl.collect_launch_warnings(plan_default, model=model)
    assert any("-ub 4096" in w and "3.8 GiB" in w and "UD-Q8_K_XL" in w for w in warns_default)

    # Explicit --ubatch 512 clears the large -ub warning
    plan_ub512 = cl.create_launch_plan(
        bin_dir=Path("/opt/chonk/bin"),
        model=model,
        ubatch=512,
        os_override="linux",
        vram_tier="24GB",
    )
    assert plan_ub512.cmd[plan_ub512.cmd.index("-ub") + 1] == "512"
    warns_ub512 = cl.collect_launch_warnings(plan_ub512, model=model)
    assert not any("-ub " in w and "3.8 GiB" in w for w in warns_ub512)

    # Small explicit --cache-mib (< 25% of MoE weights) triggers low-cache warning
    plan_small_cache = cl.create_launch_plan(
        bin_dir=Path("/opt/chonk/bin"),
        model=model,
        ubatch=512,
        cache_mib=6000,
        os_override="linux",
        vram_tier="24GB",
    )
    warns_small = cl.collect_launch_warnings(plan_small_cache, model=model, cache_mib=6000)
    assert any("< 25%" in w and "UD-Q8_K_XL" in w for w in warns_small)

    # >= 25% cache does not trigger low-cache warning
    warns_ok = cl.collect_launch_warnings(plan_ub512, model=model, cache_mib=13000)
    assert not any("< 25%" in w for w in warns_ok)

