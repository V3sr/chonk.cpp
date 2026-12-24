"""v2.3.0 launcher: GLM-5.4 (glm-loop), DeepSeek-V4.1-Flash (deepseek41), expert cache flags and helper scripts."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import chonk_launch as cl  # noqa: E402
from test_v23_residency_and_ux import MIB, value, write_gguf  # noqa: E402

GB = 10**9
GIB = 1024**3
GLM_BYTES = 185 * GB
DIRECT = {"LLAMA_MOE_CACHE_DIRECT_IO": "1", "CHONK_NVME_DIRECT_DECODE": "1"}
READS = {"CHONK_NVME_SLOT_MIB": "4", "CHONK_NVME_QD": "16"}
NVME_KEYS = (*READS, "CHONK_NVME_IOCP")
OFF_KNOBS = ("CHONK_ADAPTIVE_MTP_DP", "CHONK_LM_HEAD_2BIT_SCREEN", "CHONK_GDP3_V4", "CHONK_GDP_OVERLAP_V2")
NEMO = Path("NemoChonk-Nano-95B-A7B-Q8_0-MXFP4.gguf")
DEEPSEEK = {
    "block_count": 4, "embedding_length": 4096, "attention.head_count": 64, "attention.head_count_kv": 1,
    "attention.key_length": 512, "attention.value_length": 512, "attention.sliding_window": 128,
    "attention.indexer.key_length": 128, "attention.compress_ratios": (0, 1, 2, 2), "attention.kv_source_layers": (1, 2),
}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in (*cl.PERF_ENV_VARS, *cl.SPEC_ENV_VARS, *DIRECT, *NVME_KEYS, "CUDA_VISIBLE_DEVICES", "CHONK_NVME_THREADS",
                "CHONK_PIN_BUDGET_GIB", "LLAMA_CHONK_EXPERT_SET"):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def glm(tmp_path, monkeypatch):
    """A GLM-5.4 header whose file counts as 185 GB."""
    path = write_gguf(tmp_path / "model.gguf", "glm-loop", {"block_count": 2, "loop.count": 2})
    real = cl.model_file_bytes
    monkeypatch.setattr(cl, "model_file_bytes", lambda m: GLM_BYTES if Path(m) == path else real(m))
    return path


def plan(model, gib=24, cap="8.6", ram_gb=None, os_name="linux", **kw):
    kw.setdefault("smi_runner", lambda _cmd: f"Test GPU, {cap}, {gib * 1024}")
    return cl.create_launch_plan(
        bin_dir=Path("bin"), model=Path(model), os_override=os_name, threads=8,
        available_ram_bytes=None if ram_gb is None else int(ram_gb * GB), **kw)


def direct_env(p):
    return {k: p.env[k] for k in DIRECT if k in p.env}


def nvme_env(p):
    return {k: p.env[k] for k in NVME_KEYS if k in p.env}


def warnings(p):
    return [n for n in p.notes if n.startswith("warning:")]


# ---------------------------------------------------------------- detection


@pytest.mark.parametrize(("filename", "arch", "family", "variant"), [
    ("model.gguf", "glm-loop", "glm-loop", "glm-5.4"),
    ("DeepSeek-V4.1-Flash-Q4_K_M.gguf", "deepseek41", "deepseek-moe", "deepseek-v4.1-flash"),
    ("model.gguf", "deepseek41", "deepseek-moe", None),  # the header does not say which V4.1 size it is
    ("GLM-5.4-IQ1_S.gguf", "llama", "generic", None),  # the header wins over the name
    ("GLM-5.4-IQ1_S.gguf", None, "glm-loop", "glm-5.4"),
    ("glm_5.4-Q2_K.gguf", None, "glm-loop", None),
    ("GLM-5-4bit.gguf", None, "generic", None),
    ("GLM-5.40B.gguf", None, "generic", None),
    ("GLM-4.7-Flash-Q8_0.gguf", None, "generic", None),
])
def test_detection(tmp_path, filename, arch, family, variant):
    path = write_gguf(tmp_path / filename, arch) if arch else tmp_path / filename
    assert cl.detect_model_family(path) == family
    if variant or arch:
        found = cl.detect_model_variant(path, "auto")
        assert (found.name if found else None) == variant


def test_split_model_counts_every_shard(tmp_path):
    first = write_gguf(tmp_path / "m-00001-of-00003.gguf", "glm-loop", None, {"blk.0.ffn_down_exps.weight": 64})
    second = write_gguf(tmp_path / "m-00002-of-00003.gguf", "glm-loop", None, {"blk.1.ffn_down_exps.weight": 96, "x": 32})
    assert cl.model_file_bytes(first) == first.stat().st_size + second.stat().st_size
    assert cl.read_gguf_expert_bytes(first) is None  # the third shard is missing
    write_gguf(tmp_path / "m-00003-of-00003.gguf", "glm-loop", None, {"blk.2.ffn_up_exps.weight": 128})
    assert cl.read_gguf_expert_bytes(first) == 64 + 96 + 128
    assert cl.model_file_bytes(tmp_path / "missing.gguf") is None


# ---------------------------------------------------------------- GLM-5.4


@pytest.mark.parametrize("preset", (None, "auto", "quality"))
@pytest.mark.parametrize("os_name", ("linux", "windows"))
def test_glm_larger_than_ram_reads_from_the_disk(glm, preset, os_name):
    p = plan(glm, ram_gb=64, preset=preset, os_name=os_name)
    assert p.model_family == "glm-loop"
    assert value(p, "-lm") == "auto" and "none" not in p.cmd
    assert "-cmoe" in p.cmd and "--moe-cache-fit" in p.cmd
    assert direct_env(p) == DIRECT
    # The mapped file does not have to fit in RAM, so the launch is not refused.
    assert cl.check_host_ram(p, model=glm, available_bytes=64 * GB) is None


@pytest.mark.parametrize("preset", (None, "auto"))
@pytest.mark.parametrize(("ram_gb", "load_mode", "direct"), [
    (GLM_BYTES / GB / 1.21, "auto", DIRECT),
    (GLM_BYTES / GB / 1.19, "auto", {}),
    (GLM_BYTES / GB / 0.76, "auto", {}),
    (256, "none", {}),  # 0.72 of the free RAM
    (None, "auto", {}),  # --dry-run does not know the free RAM
])
def test_glm_memory_rule(glm, preset, ram_gb, load_mode, direct):
    p = plan(glm, ram_gb=ram_gb, preset=preset)
    assert value(p, "-lm") == load_mode and direct_env(p) == direct
    assert "--moe-cache-fit" in p.cmd


def test_glm_unknown_size_never_copies_into_ram(tmp_path):
    p = plan(tmp_path / "GLM-5.4-IQ1_S.gguf", ram_gb=1000)
    assert value(p, "-lm") == "auto" and not direct_env(p)


@pytest.mark.parametrize("gib", (12, 24, 32, 96))
def test_glm_uses_the_moe_cache_on_every_tier(glm, gib):
    p = plan(glm, gib, "12.0", ram_gb=64)
    assert not p.profile.resident_vram
    assert "-cmoe" in p.cmd and "--moe-cache-fit" in p.cmd
    assert p.env["LLAMA_MOE_CACHE_BORROW"] == ("0" if gib == 12 else "1")


@pytest.mark.parametrize(("shell", "expected"), [
    ({"LLAMA_MOE_CACHE_DIRECT_IO": "0"}, {}),
    ({"CHONK_NVME_DIRECT_DECODE": "0"}, {"LLAMA_MOE_CACHE_DIRECT_IO": "1"}),
    ({"CHONK_NVME_DIRECT_DECODE": "0", "LLAMA_MOE_CACHE_DIRECT_IO": "1"}, {}),
])
def test_glm_keeps_direct_io_values_from_the_shell(glm, monkeypatch, shell, expected):
    for key, val in shell.items():
        monkeypatch.setenv(key, val)
    p = plan(glm, ram_gb=64)
    assert direct_env(p) == expected
    child = cl._child_env(p)
    assert all(child[key] == val for key, val in shell.items())


def test_glm_low_ram_modes(glm):
    for kw in ({"preset": "low-ram"}, {"disk_stream": True}):
        p = plan(glm, ram_gb=64, **kw)
        assert value(p, "-lm") == "mmap" and p.env["LLAMA_MOE_CACHE_WILLNEED"] == "1" and direct_env(p) == DIRECT
    p = plan(glm, ram_gb=64, pin_experts=True)
    assert value(p, "-lm") == "mmap" and not direct_env(p)


@pytest.mark.parametrize("spec_depth", (None, 2))
def test_glm_speculation_keeps_the_full_window(glm, tmp_path, spec_depth):
    draft = write_gguf(tmp_path / "mtp.gguf", "glm-loop")
    p = plan(glm, ram_gb=64, draft=draft, spec_depth=spec_depth)
    assert p.cmd.count("--swa-full") == 1 and any("--swa-full" in n for n in p.notes)
    assert "--swa-full" not in plan(glm, ram_gb=64).cmd
    p.cmd.remove("--swa-full")
    with pytest.raises(cl.LaunchConfigError, match="swa-full"):
        cl.validate_launch_plan(p)


def test_other_models_do_not_get_the_glm_flags(tmp_path):
    target = write_gguf(tmp_path / "q.gguf", "qwen4exp")
    p = plan(target, ram_gb=1, draft=write_gguf(tmp_path / "mtp.gguf", "qwen4exp"))
    assert "--swa-full" not in p.cmd and value(p, "-lm") == "none" and not direct_env(p)


def test_print_cmd_matches_the_real_launch_and_dry_run_reads_no_ram(glm, monkeypatch, capsys):
    """--print-cmd once skipped the free RAM, so it left out the direct I/O variables that a real launch sets."""
    launched = {}

    def fake_run(cmd, env=None, **_kw):
        if "smi" not in str(cmd[0]):
            launched.update(cmd=cmd, env=env)
        return subprocess.CompletedProcess(cmd, 0, stdout="Test GPU, 8.6, 24576", stderr="")

    monkeypatch.setattr(cl.subprocess, "run", fake_run)
    monkeypatch.setattr(cl, "read_mem_available_bytes", lambda: 64 * GB)
    base = ["serve", str(glm), "--vram-gib", "24", "--backend", "cuda", "--os", "windows", "--threads", "8"]
    expected = {**DIRECT, **READS, "CHONK_NVME_IOCP": "1"}

    assert cl.main([*base, "--print-cmd"]) == 0
    printed = capsys.readouterr().out
    assert not launched
    assert dict(re.findall(r"^\$env:(\w+) = '([^']*)'$", printed, flags=re.M)).items() >= expected.items()
    assert cl.main(base) == 0
    assert {k: launched["env"][k] for k in expected} == expected
    assert "  -lm auto" in printed and launched["cmd"][launched["cmd"].index("-lm") + 1] == "auto"

    monkeypatch.setattr(cl, "read_mem_available_bytes", lambda: pytest.fail("read free RAM"))
    capsys.readouterr()
    for flags in (["--dry-run"], ["--dry-run", "--print-cmd"], ["--skip-ram-check", "--print-cmd"]):
        assert cl.main([*base, *flags]) == 0
        out = capsys.readouterr().out
        assert "llama-server" in out and not [key for key in expected if key in out]


@pytest.mark.parametrize(("gib", "kw", "ctx"), [
    (12, {}, 4096), (24, {}, 4096), (24, {"preset": "auto"}, 4096), (24, {"preset": "speed"}, 4096),
    (24, {"n_parallel": 16}, 8192),  # 512 tokens for each slot
    (24, {"ctx": 16384}, 16384), (24, {"ctx": 16384, "preset": "auto"}, 16384), (24, {"preset": "long-ctx"}, 131072),
    (32, {}, 32768), (32, {"preset": "auto"}, 32768),
])
def test_glm_small_context_up_to_24_gb(glm, gib, kw, ctx):
    p = plan(glm, gib, ram_gb=64, **kw)
    assert value(p, "-c") == str(ctx)
    assert any(n.startswith("[chonk] -c ") for n in p.notes) is (gib <= 24 and "ctx" not in kw and kw.get("preset") != "long-ctx")


@pytest.mark.parametrize("preset", (None, "auto"))
@pytest.mark.parametrize(("gib", "ubatch", "expected"), [
    (24, None, ("512", "512")), (16, None, ("512", "512")), (12, None, ("512", "512")),
    (24.5, None, ("4096", "4096")), (32, None, ("4096", "4096")),
    (24, 2048, ("4096", "2048")), (24, 256, ("4096", "256")),  # an explicit -ub keeps the tier's -b
])
def test_glm_small_ubatch_up_to_24_gb(glm, preset, gib, ubatch, expected):
    p = plan(glm, ram_gb=64, preset=preset, vram_gib=gib, ubatch=ubatch)
    assert (value(p, "-b"), value(p, "-ub")) == expected
    small = ubatch is None and gib <= 24
    assert any(n.startswith("[chonk] -ub 512: GLM-5.4") for n in p.notes) is small
    if small:
        assert not [w for w in cl.collect_launch_warnings(p, model=glm) if "-ub" in w]


def test_glm_small_ubatch_never_raises_a_lower_tier_default(glm):
    assert value(plan(glm, 8, preset="auto"), "-ub") == "256"


def test_other_models_keep_the_24_gb_ubatch(tmp_path):
    p = plan(write_gguf(tmp_path / "q.gguf", "qwen4exp"))
    assert (value(p, "-b"), value(p, "-ub")) == ("4096", "4096")


# ---------------------------------------------------------------- DeepSeek-V4.1-Flash


@pytest.fixture
def deepseek(tmp_path, monkeypatch):
    """A DeepSeek-V4.1 header that claims the given weight size next to a host-side Engram table."""
    real = cl.read_gguf_layout

    def make(gib, table_gib=0):
        path = write_gguf(tmp_path / "model.gguf", "deepseek41")
        kv = {f"deepseek41.{key}": val for key, val in DEEPSEEK.items()}
        tensors = (("blk.0.ffn_down_exps.weight", gib * GIB), ("per_layer_token_embd.weight", table_gib * GIB))
        layout = cl.GgufLayout("deepseek41", kv, tensors)
        monkeypatch.setattr(cl, "read_gguf_layout", lambda p: layout if Path(p) == path else real(p))
        return path

    return make


@pytest.mark.parametrize("preset", (None, "auto"))
@pytest.mark.parametrize(("weights_gib", "table_gib", "gib", "resident"), [
    (80, 0, 96, True), (80, 60, 96, True), (94, 0, 96, False), (80, 0, 24, False), (80, 0, 32, False), (18, 0, 32, True),
])
def test_deepseek_residency(deepseek, preset, weights_gib, table_gib, gib, resident):
    p = plan(deepseek(weights_gib, table_gib), gib, "12.0", preset=preset)
    assert p.profile.resident_vram is resident
    assert value(p, "-ngl") == "all"
    assert ("-cmoe" in p.cmd) is not resident and ("--moe-cache-fit" in p.cmd) is not resident


def test_deepseek_without_a_budget_uses_the_cache(tmp_path):
    p = plan(write_gguf(tmp_path / "model.gguf", "deepseek41"), 96, "12.0")
    assert not p.profile.resident_vram and "-cmoe" in p.cmd and "--moe-cache-fit" in p.cmd


def test_deepseek_kv_estimate():
    layout = cl.GgufLayout("deepseek41", {f"deepseek41.{k}": v for k, v in DEEPSEEK.items()}, ())
    ctx, window = 65536, 128 + cl.RESIDENT_UBATCH_LADDER[0]
    # Raw window on 4 layers, compressed rows with their index key on source layers 1 (ratio 1) and 2 (ratio 2).
    cells = 4 * window * 512 + (ctx + ctx / 2) * (512 + 128)
    assert cl.estimate_context_mib(layout, ctx=ctx)[0] == pytest.approx(cells * cl.KV_TYPE_BYTES["q8_0"] / MIB, abs=1)
    del layout.kv["deepseek41.attention.kv_source_layers"]
    assert cl.estimate_context_mib(layout, ctx=ctx)[0] > cells * cl.KV_TYPE_BYTES["q8_0"] / MIB


# ---------------------------------------------------------------- flags


def cached(tmp_path, **kw):
    return plan(write_gguf(tmp_path / "q.gguf", "qwen4exp"), **kw)


def test_flags_are_off_by_default(tmp_path):
    p = cached(tmp_path)
    names = ("LLAMA_CHONK_EXPERT_SET", "CHONK_ROUTE_TRACE", "CHONK_NVME_THREADS", "CHONK_SUFFIX_PATTERNS", "CHONK_PIN_BUDGET_GIB",
             *NVME_KEYS, *DIRECT)
    assert not [n for n in names if n in p.env]


def test_flags_reach_the_plan(tmp_path):
    ranks, trace = tmp_path / "ranks.txt", tmp_path / "trace.txt"
    ranks.write_text("")
    args = cl.parse_args([
        "-m", str(write_gguf(tmp_path / "q.gguf", "qwen4exp")), "--vram-gib", "24", "--backend", "cuda", "--expert-set", str(ranks),
        "--route-trace", str(trace), "--nvme-direct-decode", "on", "--nvme-threads", "4", "--suffix-patterns",
        "--nvme-qd", "24", "--pin-budget-gib", "12.5",
        "--draft", str(write_gguf(tmp_path / "mtp.gguf", "qwen4exp"))])
    env = cl._plan_from_args(args, None).env
    os_name = "windows" if sys.platform == "win32" else "linux"
    assert env["LLAMA_CHONK_EXPERT_SET"] == cl._target_path(ranks, os_name)
    assert env["CHONK_ROUTE_TRACE"] == cl._target_path(trace, os_name)
    assert (env["CHONK_NVME_THREADS"], env["CHONK_SUFFIX_PATTERNS"]) == ("4", "1")
    assert (env["CHONK_NVME_QD"], env["CHONK_PIN_BUDGET_GIB"]) == ("24", "12.5")
    assert {k: env[k] for k in DIRECT} == DIRECT


def test_expert_set_and_route_trace_notes(tmp_path):
    p = cached(tmp_path, expert_set=tmp_path / "missing.txt", route_trace=tmp_path / "t.txt")
    assert any("not found" in n for n in warnings(p))
    assert any("lookup on the host" in n and "benchmarks" in n for n in p.notes)
    with pytest.raises(cl.LaunchConfigError, match="--route-trace needs --backend cuda"):
        cached(tmp_path, backend="vulkan", vram_gib=24, route_trace=tmp_path / "t.txt")


def test_cache_flags_have_no_effect_when_resident(deepseek, tmp_path):
    p = plan(deepseek(40), 96, "12.0", expert_set=tmp_path / "e", route_trace=tmp_path / "t",
             nvme_direct_decode="on", nvme_threads=2, nvme_qd=8, pin_budget_gib=16)
    assert p.profile.resident_vram and len(warnings(p)) == 3
    assert not {"LLAMA_CHONK_EXPERT_SET", "CHONK_ROUTE_TRACE", "CHONK_NVME_THREADS", "CHONK_PIN_BUDGET_GIB",
                *NVME_KEYS, *DIRECT} & set(p.env)


def test_nvme_direct_decode_modes(glm, tmp_path):
    p = cached(tmp_path, nvme_direct_decode="on")
    assert direct_env(p) == DIRECT and value(p, "-lm") == "auto"  # direct I/O needs a mapped file
    p = plan(glm, ram_gb=64, nvme_direct_decode="off")
    assert direct_env(p) == {"CHONK_NVME_DIRECT_DECODE": "0"} and value(p, "-lm") == "auto"
    p = cached(tmp_path, pin_experts=True, nvme_direct_decode="on")
    assert not direct_env(p) and any("--pin-experts" in n for n in warnings(p))
    with pytest.raises(cl.LaunchConfigError, match="needs --backend cuda"):
        cached(tmp_path, backend="vulkan", vram_gib=24, nvme_direct_decode="on")
    with pytest.raises(cl.LaunchConfigError, match="unsupported"):
        cached(tmp_path, nvme_direct_decode="maybe")


@pytest.mark.parametrize("threads", (0, 33))
def test_nvme_threads_range(tmp_path, threads):
    with pytest.raises(cl.LaunchConfigError, match=r"1\.\.32"):
        cached(tmp_path, nvme_threads=threads)


@pytest.mark.parametrize(("os_name", "iocp"), [("linux", {}), ("windows", {"CHONK_NVME_IOCP": "1"})])
def test_direct_decode_sets_the_read_defaults(glm, tmp_path, os_name, iocp):
    assert nvme_env(plan(glm, ram_gb=64, os_name=os_name)) == {**READS, **iocp}
    assert nvme_env(cached(tmp_path, os_name=os_name, nvme_direct_decode="on")) == {**READS, **iocp}
    # Nothing to tune when decode does not read from the disk.
    for p in (plan(glm, ram_gb=256, os_name=os_name), plan(glm, ram_gb=64, os_name=os_name, nvme_direct_decode="off"),
              plan(glm, ram_gb=64, os_name=os_name, pin_experts=True)):
        assert not nvme_env(p)


@pytest.mark.parametrize("mode", ("auto", "on"))
@pytest.mark.parametrize(("key", "val"), [("CHONK_NVME_IOCP", "0"), ("CHONK_NVME_QD", "8"), ("CHONK_NVME_SLOT_MIB", "2")])
def test_read_defaults_keep_values_from_the_shell(glm, monkeypatch, mode, key, val):
    monkeypatch.setenv(key, val)
    p = plan(glm, ram_gb=64, os_name="windows", nvme_direct_decode=mode)
    assert nvme_env(p) == {k: v for k, v in {**READS, "CHONK_NVME_IOCP": "1"}.items() if k != key}
    assert cl._child_env(p)[key] == val


@pytest.mark.parametrize(("shell", "on"), [
    ({"CHONK_NVME_DIRECT_DECODE": "1"}, True), ({"CHONK_NVME_DIRECT_DECODE": "0"}, False), ({"LLAMA_MOE_CACHE_DIRECT_IO": "0"}, False),
])
def test_read_defaults_follow_direct_decode_from_the_shell(glm, monkeypatch, shell, on):
    for key, val in shell.items():
        monkeypatch.setenv(key, val)
    assert bool(nvme_env(plan(glm, ram_gb=64, os_name="windows"))) is on


def test_nvme_qd_flag_wins_over_the_default_and_the_shell(glm, monkeypatch):
    monkeypatch.setenv("CHONK_NVME_QD", "8")
    p = plan(glm, ram_gb=64, os_name="windows", nvme_qd=64)
    assert cl._child_env(p)["CHONK_NVME_QD"] == "64" and not warnings(p)


def test_nvme_options_name_the_reader_that_ignores_them(glm, monkeypatch):
    def ignored(os_name, **kw):
        found = warnings(plan(glm, ram_gb=64, os_name=os_name, **kw))
        return [flag for flag in ("--nvme-qd", "--nvme-threads") if any(n.startswith(f"warning: {flag} has") for n in found)]

    both = {"nvme_qd": 16, "nvme_threads": 4}
    assert ignored("linux", **both) == ["--nvme-qd"] and ignored("windows", **both) == ["--nvme-threads"]
    monkeypatch.setenv("CHONK_NVME_IOCP", "0")
    assert ignored("windows", **both) == ["--nvme-qd"]


@pytest.mark.parametrize("depth", (0, -1, 65))
def test_nvme_qd_range(tmp_path, depth):
    with pytest.raises(cl.LaunchConfigError, match=r"--nvme-qd must be in 1\.\.64"):
        cached(tmp_path, nvme_qd=depth)
    assert [cached(tmp_path, nvme_qd=n).env["CHONK_NVME_QD"] for n in (1, 64)] == ["1", "64"]


@pytest.mark.parametrize("gib", (0, -1, float("nan"), float("inf")))
def test_pin_budget_range(glm, gib):
    with pytest.raises(cl.LaunchConfigError, match="--pin-budget-gib must be > 0"):
        plan(glm, pin_budget_gib=gib)


def test_pin_budget_needs_a_mapped_file(glm, tmp_path):
    p = plan(glm, ram_gb=64, pin_budget_gib=48)
    assert p.env["CHONK_PIN_BUDGET_GIB"] == "48" and not warnings(p)
    assert any("no effect with -lm none" in n for n in warnings(cached(tmp_path, pin_budget_gib=48)))
    for kw in ({"pin_budget_gib": 48}, {"nvme_qd": 8}):
        with pytest.raises(cl.LaunchConfigError, match="needs --backend cuda"):
            cached(tmp_path, backend="vulkan", vram_gib=24, **kw)


@pytest.mark.parametrize(("kw", "on"), [
    ({}, True), ({"temp": 0.7}, False), ({"n_parallel": 4}, False), ({"draft": None}, False),
])
def test_suffix_patterns_needs_one_greedy_user_with_a_draft(tmp_path, kw, on):
    kw = {"draft": write_gguf(tmp_path / "mtp.gguf", "qwen4exp"), **kw}
    p = cached(tmp_path, suffix_patterns=True, **kw)
    assert (p.env.get("CHONK_SUFFIX_PATTERNS") == "1") is on
    assert any("--suffix-patterns" in n for n in warnings(p)) is not on


def test_inherited_opt_ins_do_not_reach_the_server(tmp_path, monkeypatch):
    names = ("CHONK_SUFFIX_PATTERNS", "CHONK_ROUTE_TRACE", *OFF_KNOBS)
    for name in names:
        monkeypatch.setenv(name, "1")
    child = cl._child_env(cached(tmp_path))
    assert not [n for n in names if n in child]


# ---------------------------------------------------------------- NemoChonk prefill defaults


@pytest.mark.parametrize(("cap", "gib", "tensor_core"), [("12.0", 32, "1"), ("8.6", 24, "0"), ("8.9", 24, "0")])
def test_blackwell_defaults(cap, gib, tensor_core):
    env = plan(NEMO, gib, cap).env
    assert env["CHONK_SM120A_MXFP4_TC"] == tensor_core
    assert {env[k] for k in ("CHONK_GDP3_V3", "CHONK_GDP_CONV_FUSE_V2", "CHONK_SWEEP_SHARED_OVERLAP")} == {"1"}
    assert {env[k] for k in ("CHONK_SM120A_MXFP4_TC_FP4", "CHONK_SWEEP_FULL_TAIL", *OFF_KNOBS)} == {"0"}


# ---------------------------------------------------------------- standalone test modules


def test_v23_module_collects_without_the_repo_root_on_the_path():
    """`python -m pytest` adds the working directory to sys.path. A plain `pytest` does not, so run from tests/."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--collect-only", "-p", "no:cacheprovider", "test_v23_residency_and_ux.py"],
        cwd=ROOT / "tests", env=env, capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stdout + out.stderr


# ---------------------------------------------------------------- helper scripts


def run_script(name, *args):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / name), *map(str, args)], capture_output=True, text=True, check=False)


def test_analyze_trace_end_to_end(tmp_path):
    trace, ranks = tmp_path / "trace.txt", tmp_path / "ranks.txt"
    trace.write_text("\n".join([
        "# row 0 blk.0.ffn_down_exps.weight n_expert=4 visit_weight=2",
        "tok=0 visit=0 row=0 cycle=0 hits=1 misses=1 direct_bytes=1000 ids=1,2",
        "tok=0 visit=1 row=0 cycle=1 hits=2 misses=0 direct_bytes=0 ids=2,3",
        "tok=1 visit=0 row=0 cycle=0 hits=2 misses=0 direct_bytes=0 ids=2,3",
        "tok=1 visit=1 row=0 cycle=1 hits=1 misses=1 direct_bytes=1000 ids=2,3",
        "tok=2 visit=0 ro",  # the process was killed here
    ]), newline="\n")
    out = run_script("analyze_glm54_trace.py", trace, "--emit-expert-set", ranks)
    assert out.returncode == 0, out.stderr
    assert "ignored the unfinished last line" in out.stdout and "tokens 2  visits 4  rows 1" in out.stdout
    assert "hit rate 75.00%" in out.stdout and "VERDICT: PASS: 75.00%" in out.stdout
    assert ranks.read_text().splitlines()[1] == "blk.0.ffn_down_exps.weight 2 3 1 0"
    assert "VERDICT: FAIL" in run_script("analyze_glm54_trace.py", trace, "--threshold", "80").stdout
    trace.write_text("not a trace\n")
    assert run_script("analyze_glm54_trace.py", trace).returncode == 1


def test_seam_gate(tmp_path):
    def patch(line):
        path = tmp_path / "p.patch"
        path.write_text(
            f"diff --git a/src/a.cpp b/src/a.cpp\n--- a/src/a.cpp\n+++ b/src/a.cpp\n@@ -1 +1 @@\n-old\n+{line}\n", newline="\n")
        return path

    ok = run_script("check_v30_seams.py", "--patch", patch("new"))
    assert ok.returncode == 0 and re.search(r"^modified 1 .*\nPASS$", ok.stdout.strip())
    assert run_script("check_v30_seams.py", "--patch", patch("new"), "--ceiling", "0").returncode == 1
    for extra in ((), ("--strict",)):  # --strict is a no-op that old callers still pass
        banned = run_script("check_v30_seams.py", "--patch", patch("if (phys_il != il) {}"), *extra)
        assert banned.returncode == 1 and "VisitSchedule" in banned.stdout and "ceiling 77" in banned.stdout


@pytest.mark.parametrize("name", ("check_v30_seams.py", "analyze_glm54_trace.py"))
def test_helper_scripts_are_documentation_for_github(name):
    assert (ROOT / "scripts" / name).read_bytes().startswith(b"#!/usr/bin/env python3\n")
    rules = (ROOT / ".gitattributes").read_text().splitlines()
    assert "scripts/*.py linguist-documentation" in rules and f"scripts/{name} text eol=lf" in rules


def test_nvme_qd_help_matches_decode_default(capsys):
    with pytest.raises(SystemExit) as exc:
        cl.parse_args(["--help"])
    assert exc.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    expected = f"Default: {cl.NVME_DECODE_DEFAULTS['CHONK_NVME_QD']} with direct decode"
    assert expected in help_text
