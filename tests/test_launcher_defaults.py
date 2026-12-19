"""Thread-count default and --print-cmd formatting for chonk_launch.py (CPU-only)."""
from __future__ import annotations

from pathlib import Path
import shlex
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import chonk_launch as cl  # noqa: E402


# ---------------------------------------------------------------------------
# Physical core detection
# ---------------------------------------------------------------------------

def _make_sysfs(root: Path, cores: int, smt: int, offline: tuple[int, ...] = ()) -> Path:
    """Fake /sys with Linux-style numbering: cpu N and N+cores are SMT siblings."""
    cpu_dir = root / "devices" / "system" / "cpu"
    for core in range(cores):
        siblings = [core + k * cores for k in range(smt)]
        for cpu in siblings:
            d = cpu_dir / f"cpu{cpu}"
            d.mkdir(parents=True, exist_ok=True)
            if cpu in offline:
                continue
            topo = d / "topology"
            topo.mkdir()
            text = ",".join(str(c) for c in siblings) + "\n"
            (topo / "thread_siblings_list").write_text(text)
    (cpu_dir / "cpufreq").mkdir(parents=True, exist_ok=True)  # non-cpuN entries are ignored
    return root


@pytest.mark.parametrize("text,expected", [
    ("0-3", {0, 1, 2, 3}),
    ("0,12", {0, 12}),
    ("0-1,8,10-11\n", {0, 1, 8, 10, 11}),
])
def test_parse_cpu_list(text: str, expected: set[int]) -> None:
    assert cl.parse_cpu_list(text) == expected


@pytest.mark.parametrize("cores,smt", [(12, 2), (16, 2), (8, 1), (4, 4)])
def test_sysfs_counts_sibling_sets(tmp_path: Path, cores: int, smt: int) -> None:
    root = _make_sysfs(tmp_path, cores, smt)
    assert cl.count_physical_cores_sysfs(root) == cores


def test_sysfs_respects_affinity_and_skips_offline(tmp_path: Path) -> None:
    root = _make_sysfs(tmp_path, 12, 2, offline=(11, 23))
    assert cl.count_physical_cores_sysfs(root) == 11
    # taskset -c 0-3,12-15 -> 4 cores; taskset -c 0,12 -> 1 core
    assert cl.count_physical_cores_sysfs(root, {0, 1, 2, 3, 12, 13, 14, 15}) == 4
    assert cl.count_physical_cores_sysfs(root, {0, 12}) == 1
    assert cl.count_physical_cores_sysfs(root, {0, 1, 2, 3}) == 4


def test_sysfs_missing_returns_none(tmp_path: Path) -> None:
    assert cl.count_physical_cores_sysfs(tmp_path / "nope") is None


def _cpuinfo(sockets: int, cores: int, smt: int) -> str:
    blocks = []
    proc = 0
    for s in range(sockets):
        for t in range(smt):
            for c in range(cores):
                blocks.append(f"processor\t: {proc}\nphysical id\t: {s}\ncore id\t\t: {c}\nflags\t\t: fpu\n")
                proc += 1
    return "\n".join(blocks)


def test_cpuinfo_counts_unique_core_pairs() -> None:
    assert cl.count_physical_cores_cpuinfo(_cpuinfo(1, 12, 2)) == 12
    assert cl.count_physical_cores_cpuinfo(_cpuinfo(2, 8, 2)) == 16
    assert cl.count_physical_cores_cpuinfo(_cpuinfo(1, 12, 2), allowed={0, 1, 12, 13}) == 2
    assert cl.count_physical_cores_cpuinfo("processor\t: 0\nBogoMIPS\t: 50\n") is None


def test_cgroup_cpu_limit(tmp_path: Path) -> None:
    (tmp_path / "cpu.max").write_text("max 100000\n")
    assert cl.cgroup_cpu_limit(tmp_path, proc_self_cgroup="0::/\n") is None
    (tmp_path / "cpu.max").write_text("250000 100000\n")
    assert cl.cgroup_cpu_limit(tmp_path, proc_self_cgroup="0::/\n") == 3
    nested = tmp_path / "user.slice" / "app.scope"
    nested.mkdir(parents=True)
    (nested / "cpu.max").write_text("400000 100000\n")
    assert cl.cgroup_cpu_limit(tmp_path, proc_self_cgroup="0::/user.slice/app.scope\n") == 4
    assert cl.cgroup_cpu_limit(tmp_path / "missing", proc_self_cgroup="") is None


def test_detect_linux_prefers_sysfs_and_caps(tmp_path: Path) -> None:
    sysfs = _make_sysfs(tmp_path / "sys", 12, 2)
    cg = tmp_path / "cg"
    cg.mkdir()
    common = dict(system="Linux", sysfs_root=sysfs, cgroup_root=cg, proc_self_cgroup="0::/\n",
                  cpuinfo_path=tmp_path / "none")
    assert cl.detect_physical_cores(**common, affinity=set(range(24))) == 12
    assert cl.detect_physical_cores(**common, affinity={0, 1, 12, 13}) == 2
    (cg / "cpu.max").write_text("800000 100000\n")
    assert cl.detect_physical_cores(**common, affinity=set(range(24))) == 8


def test_detect_linux_falls_back_to_cpuinfo_then_logical(tmp_path: Path) -> None:
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text(_cpuinfo(1, 6, 2))
    common = dict(system="Linux", sysfs_root=tmp_path / "nosys", cgroup_root=tmp_path / "nocg",
                  proc_self_cgroup="")
    assert cl.detect_physical_cores(**common, cpuinfo_path=cpuinfo, affinity=set(range(12))) == 6
    assert cl.detect_physical_cores(**common, cpuinfo_path=tmp_path / "x", affinity=set(range(24))) == 12
    assert cl.detect_physical_cores(**common, cpuinfo_path=tmp_path / "x", affinity={0, 1, 2}) == 3


def test_detect_windows_uses_probe_or_half_logical() -> None:
    assert cl.detect_physical_cores(system="Windows", windows_probe=lambda: 12, logical_count=24) == 12
    assert cl.detect_physical_cores(system="Windows", windows_probe=lambda: None, logical_count=24) == 12
    assert cl.detect_physical_cores(system="Windows", windows_probe=lambda: None, logical_count=4) == 4
    assert cl._logical_fallback(None) == 4


def _win_record(relationship: int, size: int = 48) -> bytes:
    return relationship.to_bytes(4, "little") + size.to_bytes(4, "little") + b"\0" * (size - 8)


def test_parse_windows_core_records() -> None:
    buf = b"".join(_win_record(0) for _ in range(12))
    assert cl.parse_windows_core_records(buf) == 12
    assert cl.parse_windows_core_records(_win_record(0) + _win_record(2, 80) + _win_record(0)) == 2
    assert cl.parse_windows_core_records(b"") is None
    assert cl.parse_windows_core_records(b"\0" * 8) is None  # zero size must not loop forever


def test_threads_default_and_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cl, "detect_physical_cores", lambda **_kw: 7)
    base = ["--dry-run", "--os", "linux", "--vram-gib", "24", "-m", "/m/nemochonk.gguf"]

    plan = cl.create_launch_plan(bin_dir=Path("/b"), model=Path("/m/x.gguf"), os_override="linux", vram_gib=24)
    i = plan.cmd.index("-t")
    assert plan.cmd[i:i + 4] == ["-t", "7", "-tb", "7"]

    plan = cl.create_launch_plan(bin_dir=Path("/b"), model=Path("/m/x.gguf"), os_override="linux",
                                 vram_gib=24, threads=16)
    i = plan.cmd.index("-t")
    assert plan.cmd[i:i + 4] == ["-t", "16", "-tb", "16"]

    assert cl.parse_args(base).threads is None
    assert cl.parse_args([*base, "-t", "5"]).threads == 5


def test_run_chonk_sh_only_passes_threads_when_set(tmp_path: Path) -> None:
    # Fake python that dumps its argv, so we see exactly what run_chonk.sh forwards.
    fake = tmp_path / "fakepy"
    fake.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n')
    fake.chmod(0o755)
    script = ROOT / "scripts" / "run_chonk.sh"

    def run(*args: str, threads_env: str | None = None) -> list[str]:
        env = {"PATH": "/usr/bin:/bin", "PYTHON_BIN": str(fake)}
        if threads_env is not None:
            env["CHONK_THREADS"] = threads_env
        out = subprocess.run(["bash", str(script), "-m", "/m.gguf", *args], env=env,
                             capture_output=True, text=True, check=True).stdout
        return out.splitlines()

    assert "--threads" not in run()
    argv = run("-t", "9")
    assert argv[argv.index("--threads") + 1] == "9"
    argv = run(threads_env="11")
    assert argv[argv.index("--threads") + 1] == "11"


# ---------------------------------------------------------------------------
# --print-cmd formatting
# ---------------------------------------------------------------------------

def test_group_cmd_args_keeps_values_with_flags() -> None:
    args = ["-m", "/x/m.gguf", "--no-warmup", "--temp", "0", "--offset", "-1", "-x", "-.5", "--jinja",
            "--moe-cache-fit", "-fitt", "2560", "--pair", "a", "b"]
    assert cl.group_cmd_args(args) == [
        ["-m", "/x/m.gguf"], ["--no-warmup"], ["--temp", "0"], ["--offset", "-1"], ["-x", "-.5"],
        ["--jinja"], ["--moe-cache-fit"], ["-fitt", "2560"], ["--pair", "a", "b"],
    ]


def _plans() -> list[cl.LaunchPlan]:
    kw = dict(bin_dir=Path("/opt/chonk dir/bin"), threads=12)
    return [
        cl.create_launch_plan(model=Path("/models/Nemo Chonk's.gguf"), draft=Path("/models/mtp.gguf"),
                              os_override="linux", vram_gib=24, jinja=True, **kw),
        cl.create_launch_plan(model=Path("/models/qwen4-moe.gguf"), os_override="linux", vram_tier="96GB", **kw),
        cl.create_launch_plan(model=Path("/models/m.gguf"), os_override="linux", backend="vulkan",
                              vram_gib=12, **kw),
    ]


@pytest.mark.parametrize("plan", _plans(), ids=["cuda-24-draft", "cuda-96", "vulkan-12"])
def test_posix_print_cmd_round_trips(plan: cl.LaunchPlan) -> None:
    text = cl.format_shell_command(plan)
    lines = text.split("\n")
    for line in lines[:-1]:
        assert line.endswith(" \\")
    # every flag line starts with the flag
    for line in lines[len(plan.env) + 1:]:
        assert line.startswith("  -")
    assert "  -m " in text and "  --no-warmup \\" in text

    tokens = shlex.split(text.replace(" \\\n", " "))
    n_env = len(plan.env)
    assert tokens[:n_env] == [f"{k}={v}" for k, v in plan.env.items()]
    assert tokens[n_env:] == plan.cmd


def _ps_split(text: str) -> list[str]:
    """Tiny PowerShell argument-mode tokenizer: bare words and '...' with '' escapes."""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        if text[i].isspace():
            i += 1
            continue
        buf = ""
        while i < n and not text[i].isspace():
            if text[i] == "'":
                i += 1
                while True:
                    if text[i] == "'" and i + 1 < n and text[i + 1] == "'":
                        buf += "'"
                        i += 2
                    elif text[i] == "'":
                        i += 1
                        break
                    else:
                        buf += text[i]
                        i += 1
            else:
                assert text[i] not in "$`\"|;&(){}@", f"unquoted special char in {text!r}"
                buf += text[i]
                i += 1
        out.append(buf)
    return out


@pytest.mark.parametrize("backend,vram", [("cuda", 24), ("vulkan", 12)])
def test_windows_print_cmd_round_trips(backend: str, vram: int) -> None:
    plan = cl.create_launch_plan(
        bin_dir=Path(r"C:\Program Files\chonk$x\bin"), model=Path(r"D:\models\Nemo Chonk's.gguf"),
        draft=Path(r"D:\models\mtp.gguf"), os_override="windows", backend=backend, vram_gib=vram, threads=12,
    )
    text = cl.format_shell_command(plan)
    lines = text.split("\n")
    n_env = len(plan.env)
    for (k, v), line in zip(plan.env.items(), lines[:n_env]):
        assert line == f"$env:{k} = '{v}'"
    cmd_lines = lines[n_env:]
    assert cmd_lines[0].startswith("& ")
    for line in cmd_lines[:-1]:
        assert line.endswith(" `")
    joined = " ".join(line[:-2] if line.endswith(" `") else line for line in cmd_lines)
    assert _ps_split(joined[2:]) == plan.cmd
