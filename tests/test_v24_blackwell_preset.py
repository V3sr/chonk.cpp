"""v2.4 launcher: default NemoChonk prefill kernels per GPU, --blackwell-fp4-prefill and --full-tail-sweep."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chonk_launch as cl  # noqa: E402

NEMO = Path("NemoChonk-Nano-95B-A7B-Q8_0-MXFP4.gguf")
V3 = {"CHONK_GDP3_V3": "1", "CHONK_GDP_CONV_FUSE_V2": "1", "CHONK_SWEEP_SHARED_OVERLAP": "1"}
OPT_IN_OFF = {"CHONK_SM120A_MXFP4_TC_FP4": "0", "CHONK_SWEEP_FULL_TAIL": "0"}
BLACKWELL = {"CHONK_SM120A_MXFP4_TC": "1", "CHONK_PREFILL_Q8_MXFP8_TC": "1", "CHONK_GDP3_MMA_MODE": "bf16"}
EXACT = {"CHONK_SM120A_MXFP4_TC": "0", "CHONK_PREFILL_Q8_MXFP8_TC": "0", "CHONK_GDP3_MMA_MODE": "exact"}
FP4 = {"CHONK_SM120A_MXFP4_TC": "1", "CHONK_SM120A_MXFP4_TC_FP4": "1"}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in (*cl.PERF_ENV_VARS, *cl.SPEC_ENV_VARS, "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(key, raising=False)


def plan(cap="12.0", gib=32, model=NEMO, **kw):
    kw.setdefault("smi_runner", lambda _cmd: f"Test GPU, {cap}, {gib * 1024}")
    return cl.create_launch_plan(bin_dir=Path("bin"), model=model, os_override="linux", threads=8, **kw)


def has(p, want):
    assert {k: p.env.get(k) for k in want} == want


def warnings(p):
    return [n for n in p.notes if n.startswith("warning:")]


@pytest.mark.parametrize(("cap", "gib", "arch"), [
    ("12.0", 32, BLACKWELL), ("12.1", 96, BLACKWELL),
    ("8.0", 48, EXACT), ("8.6", 24, EXACT), ("8.9", 24, EXACT), ("9.0", 96, EXACT),
])
@pytest.mark.parametrize("preset", (None, "auto"))
def test_defaults_per_gpu(cap, gib, arch, preset):
    p = plan(cap, gib, preset=preset, force_cmoe=True)
    has(p, {**V3, **arch, **OPT_IN_OFF})
    assert not warnings(p)


def test_v3_kernels_need_sm_80():
    has(plan("7.5", 24), {**dict.fromkeys(V3, "0"), **EXACT, **OPT_IN_OFF})


def test_quality_preset_stays_exact_on_blackwell():
    has(plan(preset="quality"), {**V3, **EXACT, **OPT_IN_OFF})
    with pytest.raises(cl.LaunchConfigError, match="drop --blackwell-fp4-prefill"):
        plan(preset="quality", blackwell_fp4_prefill=True)


@pytest.mark.parametrize("override", ({"vram_gib": 24}, {"vram_tier": "24GB"}))
def test_vram_override_keeps_the_detected_gpu(override):
    p = plan(**override)
    assert (p.gpu.compute_cap, p.gpu.sm_arch, p.profile.tier) == ("12.0", "sm_120", "24GB")
    has(p, {**V3, **BLACKWELL, **OPT_IN_OFF})
    has(plan(blackwell_fp4_prefill=True, **override), FP4)
    has(plan("8.6", **override), {**V3, **EXACT})


def test_opt_in_flags_on_blackwell():
    fp4 = plan(blackwell_fp4_prefill=True)
    has(fp4, {**V3, **BLACKWELL, **FP4, "CHONK_SWEEP_FULL_TAIL": "0"})
    assert any("experimental" in n for n in fp4.notes)
    tail = plan(full_tail_sweep=True)
    has(tail, {**V3, **BLACKWELL, "CHONK_SM120A_MXFP4_TC_FP4": "0", "CHONK_SWEEP_FULL_TAIL": "1"})
    assert any("checkpoint" in n for n in tail.notes)
    both = plan(blackwell_fp4_prefill=True, full_tail_sweep=True)
    has(both, {**FP4, "CHONK_SWEEP_FULL_TAIL": "1"})
    assert not warnings(fp4) + warnings(tail) + warnings(both)


@pytest.mark.parametrize(("cap", "arch"), [("8.6", "sm_86"), ("8.9", "sm_89"), ("9.0", "sm_90")])
def test_fp4_warns_and_stays_off_on_older_gpus(cap, arch):
    p = plan(cap, 24, blackwell_fp4_prefill=True, full_tail_sweep=True)
    has(p, {**V3, **EXACT, "CHONK_SM120A_MXFP4_TC_FP4": "0", "CHONK_SWEEP_FULL_TAIL": "1"})
    (warning,) = warnings(p)
    assert "needs a Blackwell GPU" in warning and arch in warning


def test_fp4_stays_off_when_the_gpu_is_unknown():
    p = plan(vram_gib=32, dry_run=True, smi_runner=None, blackwell_fp4_prefill=True)
    has(p, {**V3, **EXACT, **OPT_IN_OFF})
    (warning,) = warnings(p)
    assert cl.COMPUTE_CAP_NOT_PROBED in warning


def test_opt_in_flags_that_cannot_apply():
    flags = {"blackwell_fp4_prefill": True, "full_tail_sweep": True}
    with pytest.raises(cl.LaunchConfigError, match="needs --backend cuda"):
        plan(backend="vulkan", **flags)
    assert not {*V3, *BLACKWELL, *OPT_IN_OFF} & plan(backend="vulkan").env.keys()

    qwen = plan(model=Path("Qwen4-35B-A3B.gguf"), **flags)
    assert not {*V3, *BLACKWELL, *OPT_IN_OFF} & qwen.env.keys()
    assert any("only works with NemoChonk" in w for w in warnings(qwen))

    disk = plan(disk_stream=True, **flags)
    has(disk, EXACT)
    assert not {*V3, *OPT_IN_OFF} & disk.env.keys()
    assert any("--disk-stream" in w for w in warnings(disk))

    assert any("needs -np 1" in w for w in warnings(plan(n_parallel=4, **flags)))
    assert any("--force-cmoe" in w for w in warnings(plan(gib=96, n_parallel=1, **flags)))


def test_inherited_values_cannot_change_the_plan(monkeypatch, capsys):
    stale = {
        "CHONK_GDP3_V3": "0", "CHONK_GDP_CONV_FUSE_V2": "0", "CHONK_SWEEP_SHARED_OVERLAP": "0",
        "CHONK_SM120A_MXFP4_TC": "0", "CHONK_SM120A_MXFP4_TC_FP4": "1", "CHONK_SWEEP_FULL_TAIL": "1",
        "CHONK_SM120A_MXFP4_TC_MIN_M": "8", "CHONK_SM120A_MXFP4_TC_UP_STAGES": "2", "CHONK_SM120A_MXFP4_TC_DOWN_STAGES": "2",
    }
    for key, val in stale.items():
        monkeypatch.setenv(key, val)
    child = cl._child_env(plan())
    want = {**V3, **BLACKWELL, **OPT_IN_OFF}
    assert {k: child.get(k) for k in want} == want
    assert not [k for k in child if k.endswith(("_MIN_M", "_STAGES"))]
    assert "CHONK_SWEEP_FULL_TAIL" in capsys.readouterr().err
    other = cl._child_env(plan(model=Path("Qwen4-35B-A3B.gguf")))
    assert not stale.keys() & other.keys()


def test_cli_flags_reach_the_plan(monkeypatch, capsys):
    args = cl.parse_args(["-m", str(NEMO)])
    assert not args.blackwell_fp4_prefill and not args.full_tail_sweep
    monkeypatch.setattr(cl.subprocess, "run", lambda cmd, **_kw: cl.subprocess.CompletedProcess(
        cmd, 0, stdout="RTX 5090, 12.0, 32607\n", stderr=""))
    argv = ["-m", str(NEMO), "--os", "linux", "--print-cmd", "--vram-gib", "32"]
    assert cl.main([*argv, "--blackwell-fp4-prefill", "--full-tail-sweep"]) == 0
    out = capsys.readouterr().out
    for key, val in {**V3, **FP4, "CHONK_SWEEP_FULL_TAIL": "1"}.items():
        assert f"{key}={val}" in out
