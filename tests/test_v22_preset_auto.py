"""Contract tests for the v2.2 launcher options: --preset, opt-in flags and client settings."""

from dataclasses import replace
import itertools
import json
from pathlib import Path
import struct
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import chonk_launch as cl  # noqa: E402

TIERS = ("8", "10", "12", "16", "24", "32")

# variant: (GGUF architecture, general.name, launcher family)
MODELS = {
    "nemochonk-95b": ("nemochonk", "NemoChonk Nano 95B A7B", "nemochonk"),
    "qwen4-35b-a3b": ("qwen35moe", "Qwen4 35B A3B", "qwen4-moe"),
    "cascade-3-30b-a3b": ("nemotron_h_moe", "Nemotron Cascade 3 30B A3B", "generic"),
    "gemma-4-26b-a4b": ("gemma4", "Gemma 4 26B A4B It", "generic"),
    "qwen3-30b-a3b": ("qwen3moe", "Qwen3 30B A3B Instruct", "qwen4-moe"),
    "ornith-1.5": ("qwen35moe", "Ornith 1.5", "qwen4-moe"),
    "deepseek-v4.1-flash": ("deepseek41", "DeepSeek V4.1 Flash", "deepseek-moe"),
}
LARGE = {"nemochonk-95b", "deepseek-v4.1-flash"}
CTX = {  # tier: (large models, models around 30B)
    "8": (4096, 8192), "10": (8192, 8192), "12": (8192, 16384),
    "16": (8192, 16384), "24": (16384, 32768), "32": (32768, 65536),
}
UBATCH = {"8": 256, "10": 512, "12": 512, "16": 1024, "24": 4096, "32": 4096}

# Settings that only the NemoChonk graph understands.
NEMOCHONK_ONLY = {
    "LLAMA_NEMOCHONK_GDP3", "LLAMA_CHONK_MEGAFUSE", "LLAMA_CHONK_WIDE_MXFP4", "LLAMA_CHONK_BATCHED_PREFILL",
    "LLAMA_CHONK_ROLLBACK_STRIDE", "LLAMA_MOE_CACHE_EVICT_POLICY",
}


def _str(text):
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(path, arch, name=None, ctx=None):
    kvs = [_str("general.architecture") + struct.pack("<I", 8) + _str(arch)]
    if name is not None:
        kvs.append(_str("general.name") + struct.pack("<I", 8) + _str(name))
    if ctx is not None:
        kvs.append(_str(f"{arch}.context_length") + struct.pack("<II", 4, ctx))
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(kvs))
    return path


def smi(cap="8.6", mib=24576, name="Test GPU"):
    return lambda cmd: f"{name}, {cap}, {mib}\n"


def plan(model, **kw):
    kw.setdefault("os_override", "linux")
    kw.setdefault("threads", 8)
    kw.setdefault("dry_run", True)
    return cl.create_launch_plan(bin_dir=Path("bin"), model=Path(model), **kw)


def value(p, flag):
    return p.cmd[p.cmd.index(flag) + 1]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in (
        "CUDA_VISIBLE_DEVICES", "LLAMA_CHONK_CPU_COLD_MISS", "CHONK_A03_AVX512_COLD", "LLAMA_CHONK_CPU_COLD_Q8_1",
        "CHONK_COLD_POLICY", "LLAMA_CHONK_ROUTE_BIAS",
    ):
        monkeypatch.delenv(key, raising=False)


# ---------------------------------------------------------------- preset matrix


@pytest.mark.parametrize("preset", ("auto", "low-ram"))
@pytest.mark.parametrize("variant", MODELS)
@pytest.mark.parametrize("tier", TIERS)
def test_preset_matrix(tmp_path, tier, variant, preset):
    arch, name, family = MODELS[variant]
    # The filename says nothing, so this also proves that the header is used.
    p = plan(write_gguf(tmp_path / "model.gguf", arch, name), preset=preset, vram_tier=tier)

    assert (p.model_variant, p.model_family, p.profile.tier) == (variant, family, f"{tier}GB")
    assert int(value(p, "-c")) == CTX[tier][0 if variant in LARGE else 1]
    assert int(value(p, "-ub")) == UBATCH[tier]
    assert {"-cmoe", "--moe-cache-fit"} <= set(p.cmd)
    assert int(value(p, "-fitt")) >= 1024

    streams = preset == "low-ram"
    assert (p.env.get("LLAMA_MOE_CACHE_WILLNEED") == "1") is streams
    assert value(p, "-lm") == ("mmap" if streams else "none")

    if family == "nemochonk":
        assert p.env["LLAMA_NEMOCHONK_GDP3"] == "compact"
        assert p.env["CHONK_PP_SINGLE_SWEEP"] == ("0" if streams else "1")
    else:
        # MOE_PREFETCH=0 is the documented off switch, every other NemoChonk setting must be absent.
        assert not NEMOCHONK_ONLY & set(p.env)
        assert not [k for k in p.env if k.startswith("CHONK_")]
        assert p.env["LLAMA_NEMOCHONK_MOE_PREFETCH"] == "0"

    # v2.2 opt-ins stay off.
    assert "--moe-cache-bias" not in p.cmd
    assert not {"CHONK_CPU_SPARSE_DOWN", "CHONK_GPU_SPARSE_DOWN"} & set(p.env)


@pytest.mark.parametrize("filename, variant", [
    ("NemoChonk-Nano-95B-A7B-Q8_0-MXFP4.gguf", "nemochonk-95b"),
    ("Qwen4-35B-A3B-Q4_K_M.gguf", "qwen4-35b-a3b"),
    ("Nemotron-Cascade-3-30B-A3B-Q5_1.gguf", "cascade-3-30b-a3b"),
    ("gemma-4-26B-A4B-it-Q4.gguf", "gemma-4-26b-a4b"),
    ("Qwen3-Coder-30B-A3B-Instruct.gguf", "qwen3-30b-a3b"),
    ("Ornith-1.5-Q4.gguf", "ornith-1.5"),
    ("DeepSeek-V4.1-Flash-Q4.gguf", "deepseek-v4.1-flash"),
    ("Mistral-5-Flash-Q4.gguf", "mistral-5-flash"),
    ("Llama-3-8B.gguf", None),
])
def test_variant_from_filename(filename, variant):
    found = cl.detect_model_variant(f"/models/nemochonk/{filename}")
    assert (found.name if found else None) == variant


@pytest.mark.parametrize("arch, name, variant", [
    ("nemotron_h_moe", "NemoChonk Nano 95B A7B", "nemochonk-95b"),
    ("nemochonk", None, "nemochonk-95b"),
    ("mistral-large4", "Mistral 5 Flash", "mistral-5-flash"),
    ("qwen3moe", "Qwen3 235B A22B", None),
])
def test_variant_from_header(tmp_path, arch, name, variant):
    found = cl.detect_model_variant(write_gguf(tmp_path / "x.gguf", arch, name))
    assert (found.name if found else None) == variant


def test_header_beats_misleading_filename(tmp_path):
    # An architecture we do not map must not receive NemoChonk settings because of its filename.
    model = write_gguf(tmp_path / "nemochonk-merge.gguf", "llama", "Some Llama")
    p = plan(model, preset="auto", vram_tier="24GB")
    assert (p.model_variant, p.model_family) == (None, "generic")
    assert not NEMOCHONK_ONLY & set(p.env)
    assert any("not recognized" in n for n in p.notes)


# ---------------------------------------------------------------- tiers and compute capability


@pytest.mark.parametrize("gib, tier, preset_tier", [
    (8, "12GB", "8GB"), (10, "12GB", "10GB"), (11, "12GB", "10GB"), (12, "12GB", "12GB"),
    (16, "16GB", "16GB"), (24, "24GB", "24GB"), (32, "32GB", "32GB"), (48, "48GB", "48GB"),
])
def test_small_tiers_only_with_preset(gib, tier, preset_tier):
    assert plan("m.gguf", vram_gib=gib).profile.tier == tier
    assert plan("m.gguf", vram_gib=gib, preset="auto").profile.tier == preset_tier


@pytest.mark.parametrize("spelling", ("24", "24gb", "24GB"))
def test_tier_spellings(spelling):
    assert plan("m.gguf", vram_tier=spelling).profile.tier == "24GB"


@pytest.mark.parametrize("override", ({"vram_gib": 24}, {"vram_tier": "24"}))
@pytest.mark.parametrize("preset", (None, "auto"))
def test_vram_override_keeps_blackwell(override, preset):
    # v2.1 Gate 2 P2: an override replaced compute_cap and silently dropped MXFP8 and BF16.
    p = plan("NemoChonk-95B.gguf", preset=preset, smi_runner=smi("12.0", 32607), **override)
    assert (p.gpu.compute_cap, p.gpu.sm_arch) == ("12.0", "sm_120")
    assert p.profile.tier == "24GB"
    assert p.env["CHONK_PREFILL_Q8_MXFP8_TC"] == "1"
    assert p.env["CHONK_GDP3_MMA_MODE"] == "bf16"
    assert p.env["CHONK_SM120A_MXFP4_TC"] == "0"


def test_vram_override_without_blackwell():
    p = plan("NemoChonk-95B.gguf", vram_gib=24, smi_runner=smi("8.6"))
    assert (p.gpu.compute_cap, p.env["CHONK_PREFILL_Q8_MXFP8_TC"]) == ("8.6", "0")


def test_real_launch_with_override_keeps_blackwell(monkeypatch, tmp_path):
    calls = []

    def run(cmd, **kw):
        calls.append((cmd[0], kw.get("env")))
        return cl.subprocess.CompletedProcess(cmd, 0, stdout="RTX 5090, 12.0, 32607\n", stderr="")
    monkeypatch.setattr(cl.subprocess, "run", run)
    args = ["-m", str(tmp_path / "NemoChonk.gguf"), "--os", "linux", "--vram-gib", "24", "--skip-ram-check"]
    assert cl.main(args) == 0
    assert calls[0][0] == "nvidia-smi" and calls[1][0].endswith("llama-server") and len(calls) == 2
    assert calls[1][1]["CHONK_PREFILL_Q8_MXFP8_TC"] == "1"


def test_vram_override_survives_missing_nvidia_smi():
    def broken(cmd):
        raise OSError("no driver")
    p = plan("NemoChonk-95B.gguf", vram_gib=24, smi_runner=broken)
    assert (p.gpu.compute_cap, p.env["CHONK_PREFILL_Q8_MXFP8_TC"]) == ("override", "0")


@pytest.mark.parametrize("override", ({"vram_gib": 24}, {"vram_tier": "24"}))
def test_dry_run_override_is_not_a_failed_probe(override):
    p = plan("NemoChonk-95B.gguf", **override)
    assert cl.plan_to_dict(p)["gpu"]["compute_cap"] == "not probed in dry run"
    assert p.env["CHONK_PREFILL_Q8_MXFP8_TC"] == "0"
    warns = cl.collect_launch_warnings(p, model=Path("NemoChonk-95B.gguf"))
    assert any("not probed in dry run" in w for w in warns)
    assert not any("detection failed" in w or "nvidia-smi" in w for w in warns)


# ---------------------------------------------------------------- the other presets


def test_explicit_flags_win():
    p = plan("Qwen4-35B-A3B.gguf", preset="auto", vram_tier="24GB", ctx=4096, ubatch=256)
    assert (value(p, "-c"), value(p, "-ub")) == ("4096", "256")


def test_ctx_never_exceeds_training(tmp_path):
    model = write_gguf(tmp_path / "m.gguf", "qwen3moe", "Qwen3 30B A3B", ctx=40960)
    p = plan(model, preset="long-ctx", vram_tier="24GB")
    assert value(p, "-c") == "40960"


@pytest.mark.parametrize("tier, ctx, ubatch", [
    ("8GB", 16384, 256), ("16GB", 65536, 1024), ("24GB", 131072, 1024), ("48GB", 262144, 1024),
])
def test_long_ctx(tier, ctx, ubatch):
    p = plan("Qwen4-35B-A3B.gguf", preset="long-ctx", vram_tier=tier)
    assert (value(p, "-c"), value(p, "-ub")) == (str(ctx), str(ubatch))


def test_auto_ubatch_at_512k():
    p = plan("Qwen4-35B-A3B.gguf", preset="auto", vram_tier="24GB", ctx=524288)
    assert value(p, "-ub") == "512"


def test_speed_and_quality():
    kw = dict(vram_tier="32GB", smi_runner=smi("12.0", 32607))
    assert value(plan("NemoChonk-95B.gguf", preset="speed", **kw), "-c") == "8192"
    quality = plan("NemoChonk-95B.gguf", preset="quality", **kw)
    assert quality.env["CHONK_PREFILL_Q8_MXFP8_TC"] == "0"
    assert quality.env["CHONK_GDP3_MMA_MODE"] == "exact"
    for inexact in ({"ludicrous": True}, {"moe_cache_bias": 0.05}):
        with pytest.raises(cl.LaunchConfigError, match="quality is exact"):
            plan("NemoChonk-95B.gguf", preset="quality", **kw, **inexact)


def test_low_ram_edges():
    pinned = plan("m.gguf", preset="low-ram", vram_tier="12GB", pin_experts=True)
    assert pinned.env["LLAMA_MOE_PIN_EXPERTS"] == "1"
    assert "LLAMA_MOE_CACHE_WILLNEED" not in pinned.env
    resident = plan("m.gguf", preset="low-ram", vram_tier="96GB")
    assert "LLAMA_MOE_CACHE_WILLNEED" not in resident.env
    with pytest.raises(cl.LaunchConfigError, match="backend cuda"):
        plan("m.gguf", preset="low-ram", backend="vulkan", vram_tier="12GB")


@pytest.mark.parametrize("free_gib, expert_gib, expected", [
    (64, 20, None), (24, 20, "LLAMA_MOE_PIN_EXPERTS"), (16, 20, "LLAMA_MOE_CACHE_WILLNEED"),
    (24, None, "LLAMA_MOE_CACHE_WILLNEED"),
])
def test_auto_picks_ram_mode(monkeypatch, free_gib, expert_gib, expected):
    def estimate(profile, *, model, draft=None, pin_experts=False):
        return int((expert_gib if pin_experts else 30) * cl.GIB)
    monkeypatch.setattr(cl, "estimate_host_ram_bytes", estimate)
    monkeypatch.setattr(cl, "read_gguf_expert_bytes", lambda m: expert_gib and expert_gib * cl.GIB)
    p = plan("m.gguf", preset="auto", vram_tier="12GB", available_ram_bytes=free_gib * cl.GIB)
    modes = {"LLAMA_MOE_PIN_EXPERTS", "LLAMA_MOE_CACHE_WILLNEED"} & set(p.env)
    assert modes == ({expected} if expected else set())


@pytest.mark.parametrize("tier, hinted", [("8GB", True), ("12GB", True), ("24GB", False)])
def test_mmproj_hint(tier, hinted):
    p = plan("gemma-4-26B-A4B.gguf", preset="auto", vram_tier=tier, mmproj=Path("mmproj.gguf"))
    assert any("--mmproj-on-demand" in n for n in p.notes) is hinted
    assert "--mmproj-on-demand" not in p.cmd


@pytest.mark.parametrize("model, draft, preset, spec, depth", [
    ("Qwen4-35B-A3B.gguf", "Qwen4-35B-dflash2.gguf", "auto", "draft-dflash2", "4"),
    ("Qwen4-35B-A3B.gguf", "Qwen4-35B-dflash2.gguf", None, "draft-mtp", "2"),
    ("Qwen4-35B-A3B.gguf", "mtp.gguf", "auto", "draft-mtp", "2"),
    ("Qwen3-30B-A3B.gguf", "Qwen3-0.6B.gguf", "auto", "draft-simple", "2"),
    ("NemoChonk-95B.gguf", "mtp.gguf", "auto", "ngram-mod,draft-mtp", "2"),
])
def test_draft_type(model, draft, preset, spec, depth):
    p = plan(model, draft=Path(draft), preset=preset, vram_tier="24GB")
    assert (value(p, "--spec-type"), value(p, "--spec-draft-n-max")) == (spec, depth)
    assert (p.env.get("CHONK_DFLASH2_BELLMAN") == "1") is (spec == "draft-dflash2")


def test_vulkan_small_cards_keep_experts_on_cpu():
    assert plan("m.gguf", backend="vulkan", vram_gib=8).profile.vulkan_gpu_moe_layers == 3
    assert plan("m.gguf", backend="vulkan", vram_gib=8, preset="auto").profile.vulkan_gpu_moe_layers == 0


# ---------------------------------------------------------------- opt-in flags


def test_moe_cache_bias_default_and_valid():
    assert "--moe-cache-bias" not in plan("m.gguf", vram_tier="24GB").cmd
    p = plan("m.gguf", vram_tier="24GB", moe_cache_bias=0.10)
    assert value(p, "--moe-cache-bias") == "0.1"
    assert any(n.startswith("[chonk] NON-EXACT opt-in: --moe-cache-bias=0.1") for n in p.notes)


@pytest.mark.parametrize("bad", (-0.01, 0.11, 0.25, float("nan"), float("inf")))
def test_moe_cache_bias_range(bad):
    with pytest.raises(cl.LaunchConfigError, match="moe-cache-bias"):
        plan("m.gguf", vram_tier="24GB", moe_cache_bias=bad)


@pytest.mark.parametrize("kw, policy, expected", [
    ({"vram_tier": "12GB"}, None, "[chonk] the planned MoE cache is under 12 GiB"),
    ({"vram_tier": "16GB"}, "balanced", "warning: --moe-cache-bias will have no effect"),
    ({"vram_tier": "24GB", "cache_mib": 12287}, "balanced", "warning: --moe-cache-bias will have no effect"),
    ({"vram_tier": "24GB", "cache_mib": 12288}, None, None),
    ({"vram_tier": "24GB"}, "balanced", "[chonk] CHONK_COLD_POLICY=balanced is set"),
    ({"vram_tier": "24GB"}, "turbo", None),
])
def test_balanced_policy_note(monkeypatch, kw, policy, expected):
    if policy:
        monkeypatch.setenv("CHONK_COLD_POLICY", policy)
    notes = [n for n in plan("m.gguf", moe_cache_bias=0.05, **kw).notes if "CHONK_COLD_POLICY=balanced" in n]
    assert len(notes) == (expected is not None)
    assert not expected or notes[0].startswith(expected)
    assert not any("CHONK_COLD_POLICY" in n for n in plan("m.gguf", **kw).notes)


@pytest.mark.parametrize("kw", ({"backend": "vulkan", "vram_tier": "12GB"}, {"vram_tier": "96GB"}))
def test_moe_cache_bias_needs_cache(kw):
    with pytest.raises(cl.LaunchConfigError, match="CUDA MoE cache"):
        plan("m.gguf", moe_cache_bias=0.05, **kw)


@pytest.mark.parametrize("mode, keys", [
    ("off", set()), ("cpu", {"CHONK_CPU_SPARSE_DOWN"}), ("gpu", {"CHONK_GPU_SPARSE_DOWN"}),
    ("both", {"CHONK_CPU_SPARSE_DOWN", "CHONK_GPU_SPARSE_DOWN"}),
])
def test_sparse_down_relu2(mode, keys):
    # The GPU path needs prefetch off, and --ludicrous is the flag that turns it off.
    p = plan("NemoChonk-95B.gguf", vram_tier="24GB", sparse_down=mode, ludicrous=mode in ("gpu", "both"))
    assert {k for k in p.env if k.endswith("_SPARSE_DOWN")} == keys
    assert any("cold-miss path, which is off" in n for n in p.notes) is (mode in ("cpu", "both"))


@pytest.mark.parametrize("tier", TIERS)
def test_gpu_sparse_down_never_planned_with_prefetch(tier):
    planned = rejected = 0
    for preset, mode, draft, ludicrous in itertools.product(
            (None, "auto"), cl.SPARSE_DOWN_MODES, (None, Path("mtp.gguf")), (False, True)):
        kw = dict(vram_tier=tier, preset=preset, sparse_down=mode, draft=draft, ludicrous=ludicrous)
        try:
            env = plan("NemoChonk-95B.gguf", **kw).env
        except cl.LaunchConfigError as exc:
            assert mode in ("gpu", "both") and not ludicrous
            assert "prefetch off" in str(exc) and "--sparse-down cpu" in str(exc)
            rejected += 1
            continue
        if env.get("CHONK_GPU_SPARSE_DOWN") == "1":
            planned += 1
            assert (env["LLAMA_CHONK_MOE_PREFETCH"], env["LLAMA_NEMOCHONK_MOE_PREFETCH"]) == ("0", "0")
    assert (planned, rejected) == (8, 8)


@pytest.mark.parametrize("key", ("LLAMA_CHONK_MOE_PREFETCH", "LLAMA_NEMOCHONK_MOE_PREFETCH"))
def test_gpu_sparse_down_rejects_either_prefetch_variable(key):
    p = plan("NemoChonk-95B.gguf", vram_tier="24GB", sparse_down="gpu", ludicrous=True)
    with pytest.raises(cl.LaunchConfigError, match=f"{key}=1"):
        cl.validate_launch_plan(replace(p, env={**p.env, key: "1"}))


@pytest.mark.parametrize("mode", ("cpu", "both"))
def test_cpu_sparse_down_warns_about_q8_1(monkeypatch, mode):
    for key in ("LLAMA_CHONK_CPU_COLD_MISS", "CHONK_A03_AVX512_COLD", "LLAMA_CHONK_CPU_COLD_Q8_1"):
        monkeypatch.setenv(key, "1")
    p = plan("NemoChonk-95B.gguf", vram_tier="24GB", sparse_down=mode, ludicrous=mode == "both")
    assert ["LLAMA_CHONK_CPU_COLD_Q8_1=1" in n for n in p.notes if n.startswith("warning")] == [True]


def test_sparse_down_cold_miss_enabled(monkeypatch):
    monkeypatch.setenv("LLAMA_CHONK_CPU_COLD_MISS", "1")
    monkeypatch.setenv("CHONK_A03_AVX512_COLD", "1")
    p = plan("NemoChonk-95B.gguf", vram_tier="24GB", sparse_down="cpu")
    assert not any(n.startswith("warning") for n in p.notes)


@pytest.mark.parametrize("model", ("Qwen4-35B-A3B.gguf", "gemma-4-26B-A4B.gguf", "DeepSeek-V4.1-Flash.gguf"))
def test_sparse_down_ignored_for_gated_experts(model):
    p = plan(model, vram_tier="24GB", sparse_down="both")
    assert not [k for k in p.env if k.endswith("_SPARSE_DOWN")]
    assert any("SwiGLU" in n for n in p.notes)


def test_inherited_opt_ins_are_stripped(monkeypatch):
    for key in ("CHONK_CPU_SPARSE_DOWN", "CHONK_GPU_SPARSE_DOWN", "LLAMA_ARG_MOE_CACHE_BIAS"):
        monkeypatch.setenv(key, "1")
    env = cl._child_env(plan("NemoChonk-95B.gguf", vram_tier="24GB"))
    assert not {"CHONK_CPU_SPARSE_DOWN", "CHONK_GPU_SPARSE_DOWN", "LLAMA_ARG_MOE_CACHE_BIAS"} & set(env)


@pytest.mark.parametrize("preset", (None, "auto", "quality"))
def test_inherited_route_bias_is_stripped(monkeypatch, capsys, preset):
    monkeypatch.setenv("LLAMA_CHONK_ROUTE_BIAS", "0.05")
    assert "LLAMA_CHONK_ROUTE_BIAS" not in cl._child_env(plan("NemoChonk-95B.gguf", vram_tier="24GB", preset=preset))
    assert "LLAMA_CHONK_ROUTE_BIAS" in capsys.readouterr().err
    if preset != "quality":
        biased = plan("NemoChonk-95B.gguf", vram_tier="24GB", preset=preset, moe_cache_bias=0.05)
        assert cl._child_env(biased)["LLAMA_CHONK_ROUTE_BIAS"] == "0.05"


# ---------------------------------------------------------------- command line


BASE = ["-m", "NemoChonk-95B.gguf", "--os", "linux", "--vram-tier", "24", "--dry-run"]


def test_plan_without_preset_keeps_v21_json(capsys):
    assert cl.main([*BASE, "--json"]) == 0
    out = capsys.readouterr()
    assert not {"preset", "model_variant", "notes", "client_config"} & set(json.loads(out.out))
    assert out.err == ""


def test_notices_go_to_stderr(capsys):
    assert cl.main([*BASE, "--preset", "auto", "--moe-cache-bias", "0.1", "--json"]) == 0
    out = capsys.readouterr()
    payload = json.loads(out.out)
    assert (payload["preset"], payload["model_variant"]) == ("auto", "nemochonk-95b")
    assert "[chonk] NON-EXACT opt-in: --moe-cache-bias=0.1" in out.err
    assert cl.main([*BASE, "--moe-cache-bias", "0.3"]) == 2


@pytest.mark.parametrize("client, expected", [
    ("openwebui", ["OPENAI_API_BASE_URL=http://127.0.0.1:9001/v1"]),
    ("cline", ['"Base URL": "http://127.0.0.1:9001/v1"', '"Model ID": "My-Model"']),
    ("claude-code", ["ANTHROPIC_BASE_URL=http://127.0.0.1:9001\n", "ANTHROPIC_MODEL=My-Model"]),
    ("openai", ["OPENAI_BASE_URL=http://127.0.0.1:9001/v1", "OPENAI_MODEL=My-Model"]),
])
def test_client_config(monkeypatch, capsys, client, expected):
    def no_process(*a, **k):
        raise AssertionError("must not start a process")
    monkeypatch.setattr(cl.subprocess, "run", no_process)
    args = ["--print-client-config", client, "--host", "0.0.0.0", "--port", "9001", "--os", "linux"]
    assert cl.main(["-m", "/x/My Model.gguf", *args]) == 0
    text = capsys.readouterr().out
    assert all(e in text for e in expected)
    # The model is optional, because nothing is launched.
    assert cl.main(args) == 0
    assert "9001" in capsys.readouterr().out


def test_client_config_with_plan(capsys):
    assert cl.main([*BASE, "--print-client-config", "openai"]) == 0
    out = capsys.readouterr().out
    assert out.index("llama-server") < out.index("OPENAI_BASE_URL")
    assert cl.main([*BASE, "--json", "--print-client-config", "claude-code"]) == 0
    config = json.loads(capsys.readouterr().out)["client_config"]
    assert config["base_url"] == "http://127.0.0.1:8080"


def test_client_config_windows_and_ipv6():
    text = cl.build_client_config("openai", host="::1", port=8080, model=None, os_name="windows")["text"]
    assert "$env:OPENAI_BASE_URL = 'http://[::1]:8080/v1'" in text


def test_model_still_required_without_client_config(capsys):
    with pytest.raises(SystemExit) as exc:
        cl.main(["--dry-run"])
    assert exc.value.code == 2
    assert "-m/--model" in capsys.readouterr().err


def test_v22_files_are_ascii():
    for rel in ("chonk_launch.py", "docs/CLIENTS.md", "tests/conftest.py", "tests/test_v22_preset_auto.py"):
        assert (ROOT / rel).read_bytes().isascii(), rel
