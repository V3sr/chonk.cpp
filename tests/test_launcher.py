"""CPU-only tests for chonk_launch.py and its shell wrappers. No server, GPU or network needed."""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import chonk_launch as cl  # noqa: E402

# --- thread defaults, CPU detection and --print-cmd -----------------------------------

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


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX run_chonk.sh test")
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
    assert "  -m " in text and "  --temp 0 \\" in text
    assert "--no-warmup" not in plan.cmd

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


def test_disk_stream_maps_experts_and_enables_read_hints() -> None:
    kw = dict(bin_dir=Path("/opt/chonk/bin"), model=Path("/models/nemochonk.gguf"), os_override="linux", vram_gib=12, threads=10)
    default = cl.create_launch_plan(**kw)
    stream = cl.create_launch_plan(disk_stream=True, **kw)

    assert default.cmd[default.cmd.index("-lm") + 1] == "none"
    assert "LLAMA_MOE_CACHE_WILLNEED" not in default.env
    assert stream.cmd[stream.cmd.index("-lm") + 1] == "mmap"
    assert stream.env["LLAMA_MOE_CACHE_WILLNEED"] == "1"


def test_pin_experts_maps_the_model_and_pins_the_experts() -> None:
    plan = cl.create_launch_plan(bin_dir=Path("/opt/chonk/bin"), model=Path("/models/qwen4-moe.gguf"), os_override="linux",
                                 vram_gib=12, threads=10, pin_experts=True)

    assert plan.cmd[plan.cmd.index("-lm") + 1] == "mmap"
    assert plan.env["LLAMA_MOE_PIN_EXPERTS"] == "1"
    assert "LLAMA_MOE_CACHE_WILLNEED" not in plan.env


def test_low_ram_modes_exclude_each_other_and_need_cuda() -> None:
    kw = dict(bin_dir=Path("/opt/chonk/bin"), model=Path("/models/nemochonk.gguf"), os_override="linux", vram_gib=12, threads=10)

    with pytest.raises(cl.LaunchConfigError, match="pass one of them"):
        cl.create_launch_plan(disk_stream=True, pin_experts=True, **kw)
    for mode in ("disk_stream", "pin_experts"):
        with pytest.raises(cl.LaunchConfigError, match="--backend cuda"):
            cl.create_launch_plan(backend="vulkan", **{mode: True}, **kw)


def test_disk_stream_warns_about_a_draft_model() -> None:
    kw = dict(bin_dir=Path("/opt/chonk/bin"), model=Path("/models/nemochonk.gguf"), os_override="linux", vram_gib=12, threads=10,
              disk_stream=True)
    with_draft = cl.create_launch_plan(draft=Path("/models/mtp.gguf"), **kw)
    without_draft = cl.create_launch_plan(**kw)

    assert any("draft model" in w for w in cl.collect_launch_warnings(with_draft, model=kw["model"]))
    assert not any("draft model" in w for w in cl.collect_launch_warnings(without_draft, model=kw["model"]))


# ---------------------------------------------------------------------------
# v2.0 flags: opt-in --ludicrous and multi-user -np 8 / 16 / 32 serving
# ---------------------------------------------------------------------------

def test_ludicrous_is_opt_in_and_cuda_only() -> None:
    base = dict(bin_dir=Path("/opt/chonk/bin"), model=Path("/m/NemoChonk.gguf"), os_override="linux", vram_gib=24, threads=12)
    default_plan = cl.create_launch_plan(**base)
    assert "--ludicrous" not in default_plan.cmd

    lud_plan = cl.create_launch_plan(**base, ludicrous=True)
    assert "--ludicrous" in lud_plan.cmd
    assert cl.parse_args(["-m", "/m/x.gguf", "--ludicrous"]).ludicrous is True
    assert cl.parse_args(["-m", "/m/x.gguf"]).ludicrous is False

    # Round-trip formatted command on both Linux and Windows
    posix_text = cl.format_shell_command(lud_plan)
    assert "--ludicrous" in shlex.split(posix_text.replace(" \\\n", " "))

    win_lud = cl.create_launch_plan(
        bin_dir=Path(r"C:\chonk\bin"), model=Path(r"D:\m\NemoChonk.gguf"),
        os_override="windows", vram_gib=24, threads=12, ludicrous=True,
    )
    assert "--ludicrous" in win_lud.cmd

    # Vulkan and 96GB resident VRAM must fail closed on --ludicrous
    with pytest.raises(cl.LaunchConfigError, match="ludicrous"):
        cl.create_launch_plan(bin_dir=Path("/b"), model=Path("/m/x.gguf"), backend="vulkan", os_override="linux", vram_gib=12, ludicrous=True)
    with pytest.raises(cl.LaunchConfigError, match="ludicrous"):
        cl.create_launch_plan(bin_dir=Path("/b"), model=Path("/m/x.gguf"), os_override="linux", vram_tier="96GB", ludicrous=True)


@pytest.mark.parametrize("np_val", [8, 16, 32])
def test_multiuser_np_8_16_32_profiles(np_val: int) -> None:
    plan = cl.create_launch_plan(
        bin_dir=Path("/opt/chonk/bin"), model=Path("/m/NemoChonk.gguf"),
        os_override="linux", vram_gib=24, n_parallel=np_val, threads=12,
    )
    assert plan.profile.default_n_parallel == np_val
    assert plan.profile.max_in_graph == 32
    assert plan.env["LLAMA_MOE_CACHE_MAX_IN_GRAPH"] == "32"
    assert plan.env["LLAMA_CHONK_MULTI_SLOT"] == "1"
    assert plan.cmd[plan.cmd.index("-np") + 1] == str(np_val)
    ctx_val = int(plan.cmd[plan.cmd.index("-c") + 1])
    assert ctx_val >= np_val * 512


@pytest.mark.parametrize("bad_np", [0, -1, 65, 128])
def test_multiuser_rejects_out_of_range_np(bad_np: int) -> None:
    with pytest.raises(cl.LaunchConfigError, match="1..64"):
        cl.create_launch_plan(
            bin_dir=Path("/opt/chonk/bin"), model=Path("/m/NemoChonk.gguf"),
            os_override="linux", vram_gib=24, n_parallel=bad_np, threads=12,
        )


# ---------------------------------------------------------------------------
# v2.0.0 verified benchmark stack (2f2ac13): CUDA NemoChonk single & multi-user
# ---------------------------------------------------------------------------

EXPECTED_NEMOCHONK_V2_ENV = {
    "LLAMA_NEMOCHONK_GDP3": "compact",
    "LLAMA_CHONK_MEGAFUSE": "1",
    "LLAMA_CHONK_WIDE_MXFP4": "1",
    "LLAMA_CHONK_FILL_OPT": "0",
    "LLAMA_CHONK_FILL_PRIO": "1",
    "LLAMA_MOE_CACHE_EVICT_POLICY": "class_lru",
    "LLAMA_MMQ_Q8_1_FP16_SCALE": "1",
    "LLAMA_MOE_PREFILL_STAGE_OVERLAP": "1",
    "LLAMA_MOE_CACHE_SPLIT_JOIN": "0",
    "LLAMA_MOE_CACHE_FILL_CTAS": "4",
    "LLAMA_MOE_CACHE_MAX_IN_GRAPH": "32",
    "LLAMA_CHONK_ROLLBACK_STRIDE": "16",
    "CHONK_DSA_RADIX_TOPK": "1",
    "CHONK_SM120_MXFP4_W4A4": "0",
    "CHONK_PP_LAYER_MAJOR": "0",
    "CHONK_SM120A_MXFP4_TC": "0",
}

EXPECTED_NEMOCHONK_WIDE_SPEC_ENV = {
    "LLAMA_SPEC_WIDE_VERIFY": "1",
    "LLAMA_SPEC_NGRAM_EXACT": "1",
    "LLAMA_SPEC_NGRAM_SCOPE": "session",
    "LLAMA_SPEC_VERIFY_BUCKETS": "1,2,4,8,16,24,30",
    "LLAMA_SPEC_MTP_BUCKETS": "1,2",
}


@pytest.mark.parametrize("os_name,vram_gib", [("linux", 24), ("windows", 24), ("linux", 32)])
def test_nemochonk_cuda_single_user_emits_v2_benchmark_stack(os_name: str, vram_gib: int) -> None:
    plan = cl.create_launch_plan(
        bin_dir=Path("/opt/chonk/bin"),
        model=Path("/m/NemoChonk-Nano-95B-Q8_0-MXFP4.gguf"),
        draft=Path("/m/mtp-NemoChonk-Nano.gguf"),
        os_override=os_name,
        vram_gib=vram_gib,
        threads=12,
        dry_run=True,
    )
    expected_env = dict(EXPECTED_NEMOCHONK_V2_ENV)
    if vram_gib == 32:
        expected_env["LLAMA_MOE_CACHE_FILL_CTAS"] = "8"
    for k, v in expected_env.items():
        assert plan.env.get(k) == v, f"missing/wrong env {k}: got {plan.env.get(k)!r}, expected {v!r}"
    for k, v in EXPECTED_NEMOCHONK_WIDE_SPEC_ENV.items():
        assert plan.env.get(k) == v, f"missing/wrong wide-spec env {k}: got {plan.env.get(k)!r}, expected {v!r}"

    assert plan.cmd[plan.cmd.index("--spec-type") + 1] == "ngram-mod,draft-mtp"
    assert plan.cmd[plan.cmd.index("--spec-rs-seq-max") + 1] == "31"
    assert plan.cmd[plan.cmd.index("--spec-ngram-mod-n-max") + 1] == "31"
    assert plan.cmd[plan.cmd.index("--spec-ngram-mod-n-min") + 1] == "2"
    assert plan.cmd[plan.cmd.index("--spec-ngram-mod-n-match") + 1] == "12"
    if os_name == "windows" and vram_gib == 24:
        assert plan.profile.fitt_mib >= 3584


def test_nemochonk_cuda_no_draft_keeps_v2_env_without_wide_spec() -> None:
    plan = cl.create_launch_plan(
        bin_dir=Path("/opt/chonk/bin"),
        model=Path("/m/NemoChonk-Nano-95B-Q8_0-MXFP4.gguf"),
        os_override="linux",
        vram_gib=24,
        threads=12,
        dry_run=True,
    )
    for k, v in EXPECTED_NEMOCHONK_V2_ENV.items():
        assert plan.env.get(k) == v
    for k in EXPECTED_NEMOCHONK_WIDE_SPEC_ENV:
        assert k not in plan.env
    assert "--spec-type" not in plan.cmd
    assert "--spec-rs-seq-max" not in plan.cmd


@pytest.mark.parametrize("np_val", [8, 16])
def test_nemochonk_cuda_multiuser_omits_rs_seq_max_31_bloat(np_val: int) -> None:
    plan = cl.create_launch_plan(
        bin_dir=Path("/opt/chonk/bin"),
        model=Path("/m/NemoChonk-Nano-95B-Q8_0-MXFP4.gguf"),
        draft=Path("/m/mtp-NemoChonk-Nano.gguf"),
        os_override="linux",
        vram_gib=24,
        n_parallel=np_val,
        threads=12,
        dry_run=True,
    )
    for k, v in EXPECTED_NEMOCHONK_V2_ENV.items():
        assert plan.env.get(k) == v
    for k in EXPECTED_NEMOCHONK_WIDE_SPEC_ENV:
        assert k not in plan.env
    assert plan.cmd[plan.cmd.index("--spec-type") + 1] == "draft-mtp"
    assert "--spec-rs-seq-max" not in plan.cmd
    assert "--spec-ngram-mod-n-max" not in plan.cmd
    assert plan.env["LLAMA_CHONK_MULTI_SLOT"] == "1"


def test_vulkan_and_non_nemochonk_keep_safety_invariants() -> None:
    vk = cl.create_launch_plan(
        bin_dir=Path("/opt/chonk/bin"),
        model=Path("/m/NemoChonk-Nano-95B-Q4_K_M.gguf"),
        draft=Path("/m/mtp.gguf"),
        backend="vulkan",
        os_override="linux",
        vram_gib=12,
        threads=12,
        dry_run=True,
    )
    assert vk.env["LLAMA_NEMOCHONK_GDP3"] == "0"
    assert "LLAMA_CHONK_MEGAFUSE" not in vk.env
    assert "LLAMA_SPEC_WIDE_VERIFY" not in vk.env
    assert vk.cmd[vk.cmd.index("--spec-type") + 1] == "draft-mtp"
    assert "--spec-rs-seq-max" not in vk.cmd

    qwen = cl.create_launch_plan(
        bin_dir=Path("/opt/chonk/bin"),
        model=Path("/m/Qwen4-35B-A3B-UD-IQ4_XS.gguf"),
        draft=Path("/m/dflash2.gguf"),
        os_override="linux",
        vram_gib=24,
        threads=12,
        dry_run=True,
    )
    assert "LLAMA_CHONK_MEGAFUSE" not in qwen.env
    assert "LLAMA_SPEC_WIDE_VERIFY" not in qwen.env
    assert qwen.cmd[qwen.cmd.index("--spec-type") + 1] == "draft-mtp"
    assert "--spec-rs-seq-max" not in qwen.cmd


def test_nemochonk_wide_ngram_spec_gated_on_greedy_temp_zero() -> None:
    common = dict(
        bin_dir=Path("/opt/chonk/bin"),
        model=Path("/m/NemoChonk-Nano-95B-Q8_0-MXFP4.gguf"),
        draft=Path("/m/mtp-NemoChonk-Nano.gguf"),
        os_override="linux",
        vram_gib=24,
        threads=12,
        dry_run=True,
    )
    greedy = cl.create_launch_plan(**common, temp=0.0)
    assert greedy.cmd[greedy.cmd.index("--spec-type") + 1] == "ngram-mod,draft-mtp"
    assert greedy.cmd[greedy.cmd.index("--spec-rs-seq-max") + 1] == "31"
    for k, v in EXPECTED_NEMOCHONK_WIDE_SPEC_ENV.items():
        assert greedy.env.get(k) == v

    sampled = cl.create_launch_plan(**common, temp=0.7)
    for k, v in EXPECTED_NEMOCHONK_V2_ENV.items():
        assert sampled.env.get(k) == v
    for k in EXPECTED_NEMOCHONK_WIDE_SPEC_ENV:
        assert k not in sampled.env
    assert sampled.env["LLAMA_TARGET_GREEDY_ARGMAX"] == "0"
    assert sampled.cmd[sampled.cmd.index("--spec-type") + 1] == "draft-mtp"
    assert "--spec-rs-seq-max" not in sampled.cmd
    assert "--spec-ngram-mod-n-max" not in sampled.cmd


def test_warmup_enabled_by_default_and_no_warmup_opt_out() -> None:
    common = dict(
        bin_dir=Path("/opt/chonk/bin"),
        model=Path("/m/NemoChonk-Nano-95B-Q8_0-MXFP4.gguf"),
        draft=Path("/m/mtp-NemoChonk-Nano.gguf"),
        vram_gib=24,
        threads=12,
        dry_run=True,
    )
    for os_name in ("linux", "windows"):
        default_plan = cl.create_launch_plan(**common, os_override=os_name)
        assert "--no-warmup" not in default_plan.cmd

        opt_out_plan = cl.create_launch_plan(**common, os_override=os_name, no_warmup=True)
        assert "--no-warmup" in opt_out_plan.cmd

    assert cl.parse_args(["-m", "/m/x.gguf"]).no_warmup is False
    assert cl.parse_args(["-m", "/m/x.gguf", "--no-warmup"]).no_warmup is True

    posix_opt_out = cl.create_launch_plan(**common, os_override="linux", no_warmup=True)
    assert "--no-warmup" in shlex.split(cl.format_shell_command(posix_opt_out).replace(" \\\n", " "))


# --- spec, cache and prefill env contract, release build flags ------------------------

MODEL = Path("NemoChonk.gguf")
DRAFT = Path("mtp.gguf")
SPEC_KEYS = (
    "LLAMA_ARG_MODEL_DRAFT",
    "LLAMA_ARG_SPEC_DRAFT_MODEL",
    "LLAMA_ARG_SPEC_DRAFT_HF_REPO",
    "LLAMA_ARG_SPEC_TYPE",
    "LLAMA_ARG_SPEC_SYNTH_LEN",
    "LLAMA_ARG_SPEC_SYNTH_RATES",
)
SHARE = "LLAMA_ARG_MOE_CACHE_CPU_SHARE"
TAIL = "CHONK_COLD_TAIL_THRESH"


def dry_plan(**kwargs):
    return cl.create_launch_plan(bin_dir=Path("bin"), model=MODEL, dry_run=True, threads=2, **kwargs)


@pytest.fixture
def launches(monkeypatch):
    calls = []
    for key in (*SPEC_KEYS, SHARE, TAIL, "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"):
        monkeypatch.delenv(key, raising=False)

    def capture(cmd, **kwargs):
        calls.append((cmd, kwargs.get("env")))
        return subprocess.CompletedProcess(cmd, 0, stdout="Test GPU, 8.9, 24576\n", stderr="")

    monkeypatch.setattr(subprocess, "run", capture)
    return calls


def test_projector_cli(launches, capsys):
    args = ["-m", str(MODEL), "--skip-ram-check", "--mmproj-on-demand"]
    with pytest.raises(SystemExit) as exc:
        cl.main(args)
    assert exc.value.code == 2
    assert "--mmproj-on-demand requires --mmproj" in capsys.readouterr().err
    assert not launches
    assert cl.main([*args, "--mmproj", "vision.gguf"]) == 0
    cmd, _ = launches[-1]
    assert cmd[cmd.index("--mmproj") + 1] == "vision.gguf"
    assert cmd.count("--mmproj-on-demand") == 1
    with pytest.raises(cl.LaunchConfigError, match="requires --mmproj"):
        dry_plan(mmproj_on_demand=True)


@pytest.mark.parametrize("tier", ["12GB", "16GB", "24GB", "32GB", "48GB", "96GB"])
def test_projector_warning(tier):
    projector = Path("vision.gguf")
    p = dry_plan(vram_tier=tier, mmproj=projector)
    assert "--mmproj-on-demand" not in p.cmd
    warnings = cl.collect_launch_warnings(p, model=MODEL, mmproj=projector)
    assert any("--mmproj-on-demand" in w and "between images" in w for w in warnings) == (tier != "96GB")


@pytest.mark.parametrize("draft", [False, True])
def test_parent_overrides_removed(launches, monkeypatch, capsys, draft):
    ambient = {
        "GGML_CUDA_DISABLE_GRAPHS": "0", "LLAMA_MOE_CACHE_IN_GRAPH": "0",
        "LLAMA_MOE_CACHE_TRACE": "1", "LLAMA_GRAPH_REUSE_DISABLE": "1",
        "GGML_CUDA_NO_PINNED": "1", TAIL: "0.08", SHARE: "0.5",
        "LLAMA_ARG_MODEL_DRAFT": "private.gguf", "LLAMA_ARG_SPEC_DRAFT_MODEL": "private.gguf",
        "LLAMA_ARG_SPEC_TYPE": "draft-mtp",
    }
    for key, value in ambient.items():
        monkeypatch.setenv(key, value)
    args = ["-m", str(MODEL), "--skip-ram-check"]
    if draft:
        args.extend(["--draft", str(DRAFT)])
    assert cl.main(args) == 0
    cmd, env = launches[-1]
    assert ("--spec-type" in cmd) == draft
    assert not ambient.keys() & env.keys()
    assert all(os.environ[k] == v for k, v in ambient.items())
    warning = capsys.readouterr().err
    assert "warning:" in warning and "private.gguf" not in warning
    assert all(k in warning for k in ambient)


def test_cli_draft_alone_removes_share(launches, monkeypatch):
    monkeypatch.setenv(SHARE, "0.5")
    assert cl.main(["-m", str(MODEL), "--draft", str(DRAFT), "--skip-ram-check"]) == 0
    assert SHARE not in launches[-1][1]


@pytest.mark.parametrize("key", SPEC_KEYS)
def test_env_only_draft_rejected(key):
    p = dry_plan()
    with pytest.raises(cl.LaunchConfigError, match=key):
        cl.validate_launch_plan(replace(p, env={**p.env, key: "draft-mtp"}))


@pytest.mark.parametrize("value", ["0.5", "-1", "nan", "inf", "bad"])
def test_spec_share_guard(value):
    p = dry_plan(draft=DRAFT)
    with pytest.raises(cl.LaunchConfigError, match=SHARE):
        cl.validate_launch_plan(replace(p, env={**p.env, SHARE: value}))


def test_ludicrous_preserves_tail_and_disables_prefetch(launches, monkeypatch):
    monkeypatch.setenv(TAIL, "0.04")
    monkeypatch.setenv(SHARE, "0.1")
    assert cl.main(["-m", str(MODEL), "--skip-ram-check", "--ludicrous", "--experimental-prefetch"]) == 0
    cmd, env = launches[-1]
    assert "--ludicrous" in cmd
    assert env[TAIL] == "0.04" and env[SHARE] == "0.1"
    assert env["LLAMA_CHONK_MOE_PREFETCH"] == env["LLAMA_NEMOCHONK_MOE_PREFETCH"] == "0"


@pytest.mark.parametrize("mask,index,expected", [
    (None, None, "0"), ("2", None, "2"), ("3,1", None, "3,1"),
    ("GPU-01234567-89ab-cdef-0123-456789abcdef", None, "GPU-01234567-89ab-cdef-0123-456789abcdef"),
    ("2", "1", "1"),
])
def test_selected_device(launches, monkeypatch, mask, index, expected):
    if mask is not None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
    args = ["-m", str(MODEL), "--skip-ram-check"]
    if index is not None:
        args.extend(["--gpu-index", index])
    assert cl.main(args) == 0
    (probe, _), (_, env) = launches
    first = expected.split(",")[0]
    assert f"--id={first}" in probe
    assert env["CUDA_VISIBLE_DEVICES"] == expected
    if first.isdigit():
        assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert env["LLAMA_MOE_CACHE_FILL_CTAS"] == "8"


@pytest.mark.parametrize("mask", ["", "-1"])
def test_empty_device_mask_never_probes_zero(launches, monkeypatch, mask):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    assert cl.main(["-m", str(MODEL), "--skip-ram-check"]) == 2
    assert not launches


@pytest.mark.parametrize("cap,gib,ctas", [
    ("7.5", 16, 4), ("8.0", 32, 4), ("8.6", 24, 4), ("8.9", 24, 8), ("12.0", 32, 8),
    ("unknown", 12, 4), ("unknown", 24, 4), ("unknown", 32, 8), ("unknown", 96, 8),
])
def test_nemo_fill_ctas(cap, gib, ctas):
    p = dry_plan(smi_runner=lambda _: f"Test GPU, {cap}, {gib * 1024}")
    assert p.env["LLAMA_MOE_CACHE_FILL_CTAS"] == str(ctas)


@pytest.mark.parametrize("tier,force,last", [
    ("16GB", False, 31), ("24GB", False, 30), ("96GB", False, 31), ("96GB", True, 30),
])
def test_wide_verify_buckets(tier, force, last):
    p = dry_plan(vram_tier=tier, force_cmoe=force, n_parallel=1, draft=DRAFT)
    assert p.env["LLAMA_SPEC_VERIFY_BUCKETS"] == f"1,2,4,8,16,24,{last}"


@pytest.mark.parametrize("slots,depth,expected", [
    (1, 0, 0), (1, 1, 1), (1, 3, 3), (1, 5, 5), (2, 4, 2), (8, 1, 1), (10, 4, 2), (11, 4, 1), (15, 4, 1), (16, 2, 1),
])
def test_effective_depth(slots, depth, expected):
    p = dry_plan(n_parallel=slots, draft=DRAFT, spec_depth=depth)
    assert p.cmd[p.cmd.index("--spec-draft-n-max") + 1] == str(expected)
    if slots == 1:
        assert p.env["LLAMA_SPEC_MTP_BUCKETS"] == ",".join(map(str, range(1, expected + 1)))
    else:
        assert "LLAMA_SPEC_MTP_BUCKETS" not in p.env


def test_resident_default_depth():
    p = dry_plan(vram_tier="96GB", draft=DRAFT)
    assert p.profile.default_n_parallel == 8
    assert p.profile.default_spec_depth == 2
    assert p.cmd[p.cmd.index("--spec-draft-n-max") + 1] == "2"


@pytest.mark.parametrize("slots", [17, 32])
def test_zero_draft_capacity(slots):
    with pytest.raises(cl.LaunchConfigError, match="--draft.*16"):
        dry_plan(n_parallel=slots, draft=DRAFT)
    assert "--spec-type" not in dry_plan(n_parallel=slots).cmd


@pytest.mark.parametrize("args", [
    ["--cache-mib", "-1"], ["--cache-mib", "1024", "--vram-tier", "96GB"],
    ["--cache-mib", "1024", "--backend", "vulkan"],
])
def test_invalid_fixed_cache(launches, capsys, args):
    assert cl.main(["-m", str(MODEL), "--skip-ram-check", *args]) == 2
    assert "--cache-mib" in capsys.readouterr().err
    assert all(cmd[0] == "nvidia-smi" for cmd, _ in launches)


def test_forced_fixed_cache():
    cmd = dry_plan(vram_tier="96GB", force_cmoe=True, cache_mib=1024).cmd
    assert "-cmoe" in cmd and "--moe-cache-fit" not in cmd
    assert cmd[cmd.index("--moe-cache-mib") + 1] == "1024"


def build_steps():
    workflow = ROOT / ".github/workflows/release-binaries.yml"
    return yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]["build"]["steps"]


def test_windows_cuda_flags_survive_cmd_block_parsing():
    # cmd expands %VAR% when it parses a whole ( ) block. A flag set inside the cuda block
    # would reach cmake empty, so every flag there is a literal argument.
    steps = build_steps()
    win = next(s["run"] for s in steps if s.get("name") == "Configure and build (Windows)")
    linux = next(s["run"] for s in steps if s.get("name") == "Configure and build (Linux)")
    flag = "-DCHONK_SM120A_MXFP4_TC=ON"
    assert f"--cmake-arg {flag}" in linux
    before, blocks = win.split('if "${{ matrix.backend }}"=="cuda" (')
    cuda, vulkan = blocks.split(") else (")
    assert f"{flag} ^" in cuda.split("cmake -S")[1]
    assert flag not in before and flag not in vulkan
    vulkan = vulkan.split("\n)")[0]
    for block in (cuda, vulkan):
        assert '"-DLLAMA_BUILD_COMMIT=%CHONK_ENGINE_COMMIT%" ^' in block
        assert not re.search(r"^\s*set\b", block, re.M), "set inside a cmd block is not visible in that block"
        # Only workflow-level env values may be expanded there.
        assert set(re.findall(r"%(\w+)%", block)) <= {"CHONK_ENGINE_COMMIT", "CUDA_ARCHS"}


def test_both_cuda_jobs_verify_cache_before_packaging(tmp_path):
    steps = build_steps()
    index = next(i for i, s in enumerate(steps) if "CHONK_SM120A_MXFP4_TC:BOOL=ON" in s.get("run", ""))
    check = steps[index]
    assert check["if"] == "matrix.backend == 'cuda'"
    assert check["shell"] == "python"
    names = [s.get("name") for s in steps]
    for platform in ("Linux", "Windows"):
        assert names.index(f"Configure and build ({platform})") < index < names.index(f"Stage and package bundle ({platform})")
    cache = tmp_path / "build/CMakeCache.txt"
    cache.parent.mkdir()
    for value, ok in [(None, False), ("OFF", False), ("ONLY", False), ("ON", True)]:
        if value is not None:
            cache.write_bytes(f"CHONK_SM120A_MXFP4_TC:BOOL={value}\r\n".encode())
        result = subprocess.run([sys.executable, "-c", check["run"]], cwd=tmp_path, capture_output=True)
        assert (result.returncode == 0) == ok


# --- NemoChonk env matrix, low-RAM modes, release arch set ----------------------------

GIB = 1024 ** 3
MIB = 1024 ** 2
NEMO = Path("NemoChonk.gguf")

SWEEP = {
    "CHONK_PP_SINGLE_SWEEP": "1",
    "CHONK_PP_SINGLE_SWEEP_GROUPED": "1",
    "LLAMA_CHONK_BATCHED_PREFILL": "1",
    "CHONK_GDP3_MMA": "1",
    "CHONK_GDP3_V2": "1",
    "CHONK_GDP3_FUSE_CONV_COPY": "1",
    "CHONK_GDP3_FUSE_NORM": "1",
    "CHONK_SWEEP_FUSE_HC": "1",
    "CHONK_GDP3_STREAM_OVERLAP": "1",
    "CHONK_INDEXER_TC": "1",
    "CHONK_PP_SPARSE_FA_ALL_TILES": "1",
    "CHONK_PP_SPARSE_FA_NCOLS1": "4",
    "CHONK_PP_SPARSE_FA_GQA16": "1",
    "CHONK_PP_DIRECT_TOPK_FA": "1",
    "CHONK_DSA_RADIX_TOPK_2PASS": "1",
}
V23_SWEEP = {
    "CHONK_GDP3_V3": "1",
    "CHONK_GDP_CONV_FUSE_V2": "1",
    "CHONK_SWEEP_SHARED_OVERLAP": "1",
    "CHONK_SM120A_MXFP4_TC_FP4": "0",
    "CHONK_SWEEP_FULL_TAIL": "0",
}
OLDER_GPU = {"CHONK_SM120A_MXFP4_TC": "0", "CHONK_PREFILL_Q8_MXFP8_TC": "0", "CHONK_GDP3_MMA_MODE": "exact"}
BLACKWELL = {"CHONK_SM120A_MXFP4_TC": "1", "CHONK_PREFILL_Q8_MXFP8_TC": "1", "CHONK_GDP3_MMA_MODE": "bf16"}
ALWAYS = {
    "CHONK_MULTI_SHAPE_GF_CACHE": "1",
    "CHONK_SM120_MXFP4_W4A4": "0",
    "CHONK_PP_LAYER_MAJOR": "0",
    "LLAMA_CHONK_FILL_OPT": "0",
    "LLAMA_MOE_CACHE_EVICT_POLICY": "class_lru",
    "LLAMA_MMVQ_MXFP4_REUSE": "0",
    "CHONK_PREFILL_Q8_INT8_TC": "0",
    "CHONK_MMQ_Q8_0_FAST_PREFILL": "0",
}


def gpu_plan(cap="8.6", gib=24, model=NEMO, **kwargs):
    kwargs.setdefault("os_override", "linux")
    if kwargs.get("backend") != "vulkan" and "vram_tier" not in kwargs:
        kwargs["smi_runner"] = lambda _: f"Test GPU, {cap}, {gib * 1024}"
    return cl.create_launch_plan(bin_dir=Path("bin"), model=model, dry_run=True, threads=2, **kwargs)


def subset(env, want):
    return {k: env.get(k) for k in want}


# ---------------------------------------------------------------------------
# NemoChonk env matrix
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cap, gib, arch", [
    ("8.0", 48, OLDER_GPU), ("8.6", 24, OLDER_GPU), ("8.9", 24, OLDER_GPU),
    ("12.0", 32, BLACKWELL), ("12.1", 96, BLACKWELL),
    ("unknown", 32, OLDER_GPU), ("[N/A]", 32, OLDER_GPU),
])
@pytest.mark.parametrize("mode", [{}, {"pin_experts": True, "force_cmoe": True}])
def test_nemochonk_env_by_gpu(cap, gib, arch, mode):
    want = {**SWEEP, **V23_SWEEP, **arch, **ALWAYS}
    assert subset(gpu_plan(cap, gib, **mode).env, want) == want


@pytest.mark.parametrize("cap, expected", [
    ("12.0", True), ("12.1", True), ("sm_120", True), ("sm_120a", True), ("13.0", True),
    ("8.9", False), ("sm_89", False), ("9.0", False), ("override", False), ("unknown", False), ("", False), ("vulkan", False),
])
def test_blackwell_detection(cap, expected):
    assert cl.is_blackwell(cap) is expected


@pytest.mark.parametrize("cap, gib", [("8.6", 24), ("12.0", 32)])
def test_disk_stream_turns_the_single_sweep_off(cap, gib):
    env = gpu_plan(cap, gib, disk_stream=True).env
    want = {"CHONK_PP_SINGLE_SWEEP": "0", "CHONK_PP_SINGLE_SWEEP_GROUPED": "0", **OLDER_GPU, **ALWAYS}
    assert subset(env, want) == want
    assert not V23_SWEEP.keys() & env.keys()


@pytest.mark.parametrize("kwargs", [
    {"model": Path("Qwen4-35B-A3B.gguf")}, {"model": Path("Qwen4-35B-A3B.gguf"), "pin_experts": True}, {"backend": "vulkan"},
])
def test_other_families_and_vulkan_get_no_v21_prefill_env(kwargs):
    env = gpu_plan("12.0", 32, **kwargs).env
    assert not {*SWEEP, *V23_SWEEP, *BLACKWELL, "CHONK_MULTI_SHAPE_GF_CACHE"} & env.keys()


def test_direct_build_launch_env_defaults_to_the_older_gpu_paths():
    env = cl.build_launch_env(gpu_plan().profile, model_family="nemochonk")
    assert subset(env, OLDER_GPU) == OLDER_GPU


# ---------------------------------------------------------------------------
# --pin-experts and --disk-stream
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["disk_stream", "pin_experts"])
def test_low_ram_modes_need_host_experts(mode):
    with pytest.raises(cl.LaunchConfigError, match="--force-cmoe"):
        gpu_plan(vram_tier="96GB", **{mode: True})
    assert "-cmoe" in gpu_plan(vram_tier="96GB", force_cmoe=True, **{mode: True}).cmd


@pytest.mark.parametrize("os_name, mode, warned", [
    ("windows", "disk_stream", True), ("linux", "disk_stream", False), ("windows", "pin_experts", False),
])
def test_only_windows_disk_stream_warns_about_the_os(os_name, mode, warned):
    p = gpu_plan(os_override=os_name, **{mode: True})
    assert any("only measured on Linux" in w for w in cl.collect_launch_warnings(p, model=NEMO)) is warned


def gguf(path: Path, tensors: list[tuple[str, int]], alignment: int | None = None) -> Path:
    """Write a GGUF v3 header and extend the file to its data size without writing the data."""
    def text(s: str) -> bytes:
        return struct.pack("<Q", len(s)) + s.encode()

    kv = [text("general.architecture") + struct.pack("<I", 8) + text("nemochonk"),
          text("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) + text("a") + text("bc")]
    if alignment is not None:
        kv.append(text("general.alignment") + struct.pack("<II", 4, alignment))
    infos, offset = b"", 0
    for name, size in tensors:
        infos += text(name) + struct.pack("<IQQIQ", 2, 8, 8, 0, offset)
        offset += size
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)) + b"".join(kv) + infos
    align = alignment or 32
    with path.open("wb") as fh:
        fh.write(head)
        fh.truncate((len(head) + align - 1) // align * align + offset)
    return path


@pytest.mark.parametrize("alignment", [None, 4096])
def test_expert_bytes_count_only_host_expert_tensors(tmp_path, alignment):
    model = gguf(tmp_path / "m.gguf", [
        ("token_embd.weight", 5 * MIB), ("blk.1.ffn_up_exps.weight", 3 * MIB), ("blk.1.ffn_gate_inp.weight", MIB),
        ("blk.1.ffn_down_exps.weight", 2 * MIB), ("blk.1.ffn_up_shexp.weight", MIB), ("blk.2.ffn_gate_exps.weight", 4 * MIB),
    ], alignment)
    assert cl.read_gguf_architecture(model) == "nemochonk"
    assert cl.read_gguf_expert_bytes(model) == 9 * MIB


def test_expert_bytes_unknown_for_dense_truncated_or_missing_files(tmp_path):
    dense = gguf(tmp_path / "dense.gguf", [("blk.0.ffn_up.weight", MIB)])
    cut = tmp_path / "cut.gguf"
    cut.write_bytes(dense.read_bytes()[:90])
    for path in (dense, cut, tmp_path / "missing.gguf"):
        assert cl.read_gguf_expert_bytes(path) is None


@pytest.fixture
def small_model(tmp_path, monkeypatch):
    """A 40 MiB file with 24 MiB of experts, with the fixed RAM allowance set to zero."""
    monkeypatch.setattr(cl, "HOST_RAM_OVERHEAD_GIB", 0.0)
    monkeypatch.setattr(cl, "HOST_RAM_HEADROOM_WARN_GIB", 4 * MIB / GIB)
    return gguf(tmp_path / "NemoChonk.gguf", [("per_layer_token_embd.weight", 16 * MIB), ("blk.1.ffn_up_exps.weight", 24 * MIB)])


def test_pin_experts_checks_ram_against_the_experts(small_model):
    p = gpu_plan(model=small_model, pin_experts=True)
    assert cl.check_host_ram(p, model=small_model, available_bytes=30 * MIB) is None
    assert "will be left" in cl.check_host_ram(p, model=small_model, available_bytes=26 * MIB)
    with pytest.raises(cl.LaunchConfigError, match="not enough free RAM") as exc:
        cl.check_host_ram(p, model=small_model, available_bytes=23 * MIB)
    assert "--disk-stream" in str(exc.value) and "--pin-experts" not in str(exc.value)

    with pytest.raises(cl.LaunchConfigError, match="--pin-experts.*--disk-stream"):
        cl.check_host_ram(gpu_plan(model=small_model), model=small_model, available_bytes=30 * MIB)


def test_pin_experts_falls_back_to_the_file_size(tmp_path):
    model = tmp_path / "NemoChonk.gguf"
    model.write_bytes(b"\0" * MIB)
    p = gpu_plan(model=model, pin_experts=True)
    assert cl.estimate_host_ram_bytes(p.profile, model=model, pin_experts=True) == MIB + int(cl.HOST_RAM_OVERHEAD_GIB * GIB)


def test_vulkan_ram_error_does_not_suggest_cuda_flags(small_model):
    with pytest.raises(cl.LaunchConfigError, match="--skip-ram-check") as exc:
        cl.check_host_ram(gpu_plan(model=small_model, backend="vulkan"), model=small_model, available_bytes=MIB)
    assert "--pin-experts" not in str(exc.value) and "--disk-stream" not in str(exc.value)


@pytest.mark.parametrize("flag, code", [("--pin-experts", 2), ("--disk-stream", 0)])
def test_main_ram_check_per_mode(small_model, monkeypatch, capsys, flag, code):
    """With less RAM than the experts only --disk-stream may start. Stale mode settings must not leak in."""
    envs = []

    def fake_run(cmd, **kwargs):
        envs.append(kwargs["env"])
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(cl, "read_mem_available_bytes", lambda: 8 * MIB)
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setenv("LLAMA_MOE_PIN_EXPERTS", "1")
    assert cl.main(["-m", str(small_model), "--os", "linux", "--vram-tier", "24GB", flag]) == code
    assert len(envs) == (code == 0)
    if code == 0:
        assert "LLAMA_MOE_PIN_EXPERTS" not in envs[0]
        assert envs[0]["LLAMA_MOE_CACHE_WILLNEED"] == "1"
    else:
        assert "not enough free RAM" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Release arch set and trace simulator
# ---------------------------------------------------------------------------

def test_release_builds_include_a100():
    workflow = yaml.safe_load((ROOT / ".github/workflows/release-binaries.yml").read_text(encoding="utf-8"))
    archs = workflow["env"]["CUDA_ARCHS"]
    assert archs.split(";") == ["75", "80", "86", "89", "120a-real"]
    assert f'RELEASE_CUDA_ARCHS="{archs}"' in (ROOT / "scripts/build_linux_cuda.sh").read_text(encoding="utf-8")


def test_moe_trace_sim_reports_tier_hits(tmp_path):
    lookups = [(0, (1, 2)), (0, (1, 3)), (0, (1, 2))]
    data = b"MCT1" + struct.pack("<III", 1, 2, 1) + struct.pack("<IIII", 0, 4, 1, 0)
    data += struct.pack("<ddQQQ", 0, 0, 0, 0, 0) + struct.pack("<IQ", 1, MIB)
    data += b"".join(struct.pack("<iiiii", layer, 2, 2, *ids) for layer, ids in lookups)
    trace = tmp_path / "trace.bin"
    trace.write_bytes(data)
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts/moe_trace_sim.py"), str(trace), "--vram-gib", "1", "--ram-gib", "0"],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    assert out[0] == "3 lookups, 1.00 MiB per expert, 4 experts per layer"
    # 6 selections, 3 distinct experts: half hit VRAM and each of the 3 tokens reads 1 MiB.
    assert out[2].split() == ["1.0", "0.0", "50.0%", "0.0%", "50.0%", "1.0", "1.0", "830.0"]


def test_vram_override_warns_about_blackwell_detection():
    def broken(cmd):
        raise OSError("no driver")
    p = gpu_plan(vram_tier="32GB", smi_runner=broken)
    warns = cl.collect_launch_warnings(p, model=NEMO)
    assert any("compute-capability detection failed" in w for w in warns)


def test_child_env_strips_leaked_v21_prefill_vars(monkeypatch):
    monkeypatch.setenv("CHONK_GDP3_V2", "1")
    monkeypatch.setenv("CHONK_INDEXER_TC", "1")
    monkeypatch.setenv("CHONK_PREFILL_Q8_MXFP8_TC", "1")
    monkeypatch.setenv("CHONK_SM120A_MXFP4_TC", "1")
    env_disk = cl._child_env(gpu_plan(disk_stream=True))
    assert "CHONK_GDP3_V2" not in env_disk
    assert "CHONK_INDEXER_TC" not in env_disk
    assert env_disk["CHONK_PREFILL_Q8_MXFP8_TC"] == "0"
    assert env_disk["CHONK_SM120A_MXFP4_TC"] == "0"
    env_qwen = cl._child_env(gpu_plan(model=Path("Qwen4-35B-A3B.gguf")))
    assert "CHONK_PREFILL_Q8_MXFP8_TC" not in env_qwen
    assert "CHONK_SM120A_MXFP4_TC" not in env_qwen


# --- issue #17: -ub shrinks at long context, an explicit --ubatch wins ----------------

K = 1024


def flags(**kwargs):
    cmd = cl.create_launch_plan(bin_dir=Path("bin"), model=MODEL, dry_run=True, threads=2, **kwargs).cmd
    assert cmd.count("-ub") == cmd.count("-b") == 1
    return {f: int(cmd[cmd.index(f) + 1]) for f in ("-c", "-b", "-ub")}


@pytest.mark.parametrize("ctx, cap", [
    (32 * K, None), (64 * K, None), (128 * K - 1, None),
    (128 * K, 1024), (256 * K, 1024), (512 * K - 1, 1024),
    (512 * K, 512), (1024 * K, 512),
])
@pytest.mark.parametrize("tier, default", [
    ("12GB", 512), ("16GB", 1024), ("24GB", 4096), ("32GB", 4096), ("48GB", 4096), ("96GB", 4096),
])
def test_auto_ubatch(tier, default, ctx, cap):
    got = flags(vram_tier=tier, ctx=ctx)
    # min(): a tier that already runs a smaller tile is never raised
    assert got["-ub"] == (default if cap is None else min(default, cap))
    assert got["-c"] == ctx
    # the logical batch is a separate setting and keeps the tier value
    assert got["-b"] == flags(vram_tier=tier, ctx=32 * K)["-b"] >= got["-ub"]


@pytest.mark.parametrize("ctx", [32 * K, 128 * K, 512 * K, 1024 * K])
@pytest.mark.parametrize("ubatch", [256, 2048, 8192])
def test_explicit_ubatch_wins(ctx, ubatch):
    got = flags(vram_tier="24GB", ctx=ctx, ubatch=ubatch)
    assert got["-ub"] == ubatch and got["-b"] >= ubatch


def test_default_ctx_is_unchanged():
    for tier in ("12GB", "16GB", "24GB", "32GB", "48GB", "96GB"):
        plan = cl.create_launch_plan(bin_dir=Path("bin"), model=MODEL, dry_run=True, threads=2, vram_tier=tier)
        assert int(plan.cmd[plan.cmd.index("-ub") + 1]) == plan.profile.default_ubatch


def test_cli(monkeypatch):
    calls = []

    def capture(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="Test GPU, 8.9, 24576\n", stderr="")

    monkeypatch.setattr(subprocess, "run", capture)
    args = ["-m", str(MODEL), "--skip-ram-check", "--ctx", str(512 * K)]
    for extra, want in ([], "512"), (["--ubatch", "2048"], "2048"):
        assert cl.main(args + extra) == 0
        assert calls[-1][calls[-1].index("-ub") + 1] == want


# --- GPU tiers, profiles, model families, rejected knobs, dry-run purity --------------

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
# 2. Measured Linux vs Windows Headroom Margins & 96GB Resident-VRAM Mode
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("tier", "expected_win_fitt", "expected_linux_fitt"),
    [
        ("12GB", 1536, 2304),
        ("16GB", 1638, 2560),
        ("24GB", 3776, 3072),
        ("32GB", 2560, 2560),
        ("48GB", 2560, 2560),
        ("96GB", 2048, 1536),
    ],
)
def test_measured_linux_and_windows_fitt_profiles(
    tier: str, expected_win_fitt: int, expected_linux_fitt: int
) -> None:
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
    assert win_plan.profile.fitt_mib == expected_win_fitt
    assert lin_plan.profile.fitt_mib == expected_linux_fitt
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
    assert "--spec-draft-n-max" in plan.cmd and plan.cmd[plan.cmd.index("--spec-draft-n-max") + 1] == "2"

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
        model=Path("/m/Qwen4-35B-A3B.gguf"),
        os_override="linux",
        vram_tier="24GB",
        n_parallel=1,
        dry_run=True,
    )
    p8 = cl.create_launch_plan(
        bin_dir=Path("/bin"),
        model=Path("/m/Qwen4-35B-A3B.gguf"),
        os_override="linux",
        vram_tier="24GB",
        n_parallel=8,
        dry_run=True,
    )
    assert p1.env["LLAMA_MOE_CACHE_MAX_IN_GRAPH"] == "8"
    assert p8.env["LLAMA_MOE_CACHE_MAX_IN_GRAPH"] == "32"

    # NemoChonk CUDA always enables max_in_graph=32 for wide verify & multi-user serving.
    nemo_p1 = cl.create_launch_plan(
        bin_dir=Path("/bin"),
        model=Path("/m/NemoChonk.gguf"),
        os_override="linux",
        vram_tier="24GB",
        n_parallel=1,
        dry_run=True,
    )
    assert nemo_p1.env["LLAMA_MOE_CACHE_MAX_IN_GRAPH"] == "32"


# ---------------------------------------------------------------------------
# 3. Model Family Detection & Env Flags (NemoChonk, Qwen4, DeepSeek, Mixtral)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("model_path", "expected_family", "expect_gdp3", "expected_prefetch", "expected_spec_type"),
    [
        ("/models/NemoChonk-Nano-95B-Q8_0-MXFP4.gguf", "nemochonk", True, "1", "ngram-mod,draft-mtp"),
        ("/models/Qwen4-35B-A3B-Q4_K_M.gguf", "qwen4-moe", False, "0", "draft-mtp"),
        ("/opt/chonk.cpp/Qwen4-35B-A3B.gguf", "qwen4-moe", False, "0", "draft-mtp"),
        ("/models/Qwen3.5-MoE-35B-A3B.gguf", "qwen4-moe", False, "0", "draft-mtp"),
        ("/models/Qwen3Next-80B-A3B.gguf", "qwen4-moe", False, "0", "draft-mtp"),
        (r"C:\chonk\models\DeepSeek-V3-0324-UD-Q4_K_XL.gguf", "deepseek-moe", False, "0", "draft-mtp"),
        ("/chonk.cpp/Mixtral-8x22B-Instruct-Q4_K_M.gguf", "mixtral", False, "0", "draft-simple"),
        ("/models/llama-3.3-70b-q4.gguf", "generic", False, "0", "draft-mtp"),
        ("/opt/qwen4/model.gguf", "generic", False, "0", "draft-mtp"),
    ],
)
def test_model_family_detection_and_flags(
    model_path: str,
    expected_family: str,
    expect_gdp3: bool,
    expected_prefetch: str,
    expected_spec_type: str,
) -> None:
    plan = cl.create_launch_plan(
        bin_dir=Path("/bin"),
        model=Path(model_path),
        draft=Path("/models/draft.gguf"),
        os_override="linux",
        vram_tier="24GB",
        dry_run=True,
    )
    assert plan.model_family == expected_family
    assert ("LLAMA_NEMOCHONK_GDP3" in plan.env) is expect_gdp3
    assert plan.env["LLAMA_CHONK_MOE_PREFETCH"] == expected_prefetch
    assert plan.env["LLAMA_NEMOCHONK_MOE_PREFETCH"] == expected_prefetch
    assert plan.cmd[plan.cmd.index("--spec-type") + 1] == expected_spec_type


def test_experimental_prefetch_opt_in_and_cpu_share_env_guard() -> None:
    opted_in = cl.create_launch_plan(
        bin_dir=Path("/bin"),
        model=Path("/opt/chonk.cpp/Qwen4-35B-A3B.gguf"),
        draft=Path("/models/mtp.gguf"),
        os_override="linux",
        vram_tier="16GB",
        experimental_prefetch=True,
        dry_run=True,
    )
    assert opted_in.model_family == "qwen4-moe"
    assert opted_in.env["LLAMA_CHONK_MOE_PREFETCH"] == "1"
    assert opted_in.env["LLAMA_MOE_CACHE_SPLIT_JOIN"] == "0"
    assert opted_in.env["LLAMA_MOE_PREFILL_STREAM_LOOKAHEAD"] == "0"

    # Vulkan -ot regex must be comma-free and exact for cutoffs >= 10
    for cutoff in (0, 3, 9, 10, 19, 90, 95, 100, 128):
        pat = cl.build_vulkan_ot_pattern(cutoff)
        assert "," not in pat, f"comma in -ot pattern for cutoff={cutoff}: {pat}"
        rx = re.compile(pat.removesuffix("=CPU"))
        for il in range(max(0, cutoff - 3), cutoff):
            assert rx.search(f"blk.{il}.ffn_gate_up_exps.weight") is None, f"cutoff={cutoff} matched {il}"
        for il in (cutoff, cutoff + 1, cutoff + 15, 250):
            assert rx.search(f"blk.{il}.ffn_gate_up_exps.weight") is not None, f"cutoff={cutoff} missed {il}"

    # Invalid --vram-tier returns exit code 2 cleanly instead of uncaught traceback
    assert cl.main(["--dry-run", "--vram-tier", "13GB", "-m", "/models/NemoChonk.gguf"]) == 2

    sniper_opted_in = cl.create_launch_plan(
        bin_dir=Path("/bin"),
        model=Path("/models/NemoChonk-Nano-95B.gguf"),
        os_override="linux",
        vram_tier="24GB",
        experimental_sniper=True,
        dry_run=True,
    )
    assert sniper_opted_in.env["LLAMA_MOE_CACHE_SPLIT_JOIN"] == "1"
    assert sniper_opted_in.env["LLAMA_MOE_PREFILL_STREAM_LOOKAHEAD"] == "1"

    bad_cpu_share = cl.LaunchPlan(
        os_name=opted_in.os_name,
        backend=opted_in.backend,
        model_family=opted_in.model_family,
        gpu=opted_in.gpu,
        profile=opted_in.profile,
        env={**opted_in.env, "LLAMA_ARG_MOE_CACHE_CPU_SHARE": "0.25"},
        cmd=list(opted_in.cmd),
        rejected_knobs_off=opted_in.rejected_knobs_off,
    )
    with pytest.raises(cl.LaunchConfigError, match="must be 0 during speculative drafting"):
        cl.validate_launch_plan(bad_cpu_share)

    # Ambient LLAMA_ARG_MODEL_DRAFT + LLAMA_ARG_MOE_CACHE_CPU_SHARE must also fail closed
    no_cli_draft = cl.create_launch_plan(
        bin_dir=Path("/bin"),
        model=Path("/models/NemoChonk-Nano-95B.gguf"),
        os_override="linux",
        vram_tier="24GB",
        dry_run=True,
    )
    bad_env_draft = cl.LaunchPlan(
        os_name=no_cli_draft.os_name,
        backend=no_cli_draft.backend,
        model_family=no_cli_draft.model_family,
        gpu=no_cli_draft.gpu,
        profile=no_cli_draft.profile,
        env={
            **no_cli_draft.env,
            "LLAMA_ARG_MODEL_DRAFT": "/models/mtp.gguf",
            "LLAMA_ARG_MOE_CACHE_CPU_SHARE": "0.25",
        },
        cmd=list(no_cli_draft.cmd),
        rejected_knobs_off=no_cli_draft.rejected_knobs_off,
    )
    with pytest.raises(cl.LaunchConfigError, match="must be 0 during speculative drafting"):
        cl.validate_launch_plan(bad_env_draft)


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
    assert stdout_obj["profile"]["fitt_mib"] == 2560
    assert stdout_obj["env"]["LLAMA_CHONK_MOE_PREFETCH"] == "0"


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
