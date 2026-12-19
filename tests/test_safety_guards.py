"""Host RAM preflight in chonk_launch.py and the install dir guard in install.sh.

CPU-only: no GPU, no nvidia-smi, no network. Model files are sparse.
"""
from __future__ import annotations

import os
from pathlib import Path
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
    assert len(calls) == 1 and calls[0][0].endswith("llama-server")


def test_main_dry_run_and_print_cmd_skip_ram_check(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def _no_read(*a, **k):
        raise AssertionError("meminfo must not be read for --dry-run/--print-cmd")

    model = _sparse(tmp_path / "NemoChonk.gguf", 50 * GIB)
    monkeypatch.setattr(cl, "read_mem_available_bytes", _no_read)
    assert cl.main(_main_args(model, "--dry-run")) == 0
    assert cl.main(_main_args(model, "--print-cmd")) == 0


# ---------------------------------------------------------------------------
# install.sh install dir guard
# ---------------------------------------------------------------------------

def _bash() -> str:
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
    assert guard_idx < text.index("Remove-Item -Path $InstallDir -Recurse -Force")
    assert ".chonk-install" in text
