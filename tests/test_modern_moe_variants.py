"""Launcher support for the large MoE models of late 2026: detection, -lm auto and direct NVMe decode."""

from pathlib import Path

import pytest

import chonk_launch as cl
from test_v23_residency_and_ux import MIB, value, write_gguf

GIB = 1024**3
DIRECT = {"LLAMA_MOE_CACHE_DIRECT_IO": "1", "CHONK_NVME_DIRECT_DECODE": "1"}
NVME = ("CHONK_NVME_SLOT_MIB", "CHONK_NVME_QD", "CHONK_NVME_IOCP")

# variant: (GGUF architecture, general.name, filename, launcher family)
MODERN = {
    "nemochonk-flash-422b": ("nemochonk", "NemoChonk Flash 422B", "NemoChonk-Flash-422B-Q4_K_M.gguf", "nemochonk"),
    "glm-5.3-flash": ("glm5-next", "GLM 5.3 Flash", "GLM-5.3-Flash-Q4_K_M.gguf", "generic"),
    "minimax-m3": ("minimax-m3", "MiniMax M3", "MiniMax-M3-Q4_K_M.gguf", "generic"),
    "kimi-k3.1": ("kimi-k31", "Kimi K3.1", "Kimi-K3.1-Q2_K.gguf", "generic"),
    "step-3.5": ("step35", "Step 3.5 Flash", "Step-3.5-Flash-Q4_K_M.gguf", "generic"),
    "mistral-large-4": ("mistral-large4", "Mistral Large 4", "Mistral-Large-4-Q4_K_M.gguf", "mixtral"),
}
DEEPSEEK = ("deepseek41", "DeepSeek V4.1 Flash", "DeepSeek-V4.1-Flash-Q4_K_M.gguf", "deepseek-moe")
LARGE = {**MODERN, "deepseek-v4.1-flash": DEEPSEEK}
# Models that keep -lm none and the --preset RAM fallback, whatever their size.
OTHERS = {
    "nemochonk-95b": ("nemochonk", "NemoChonk Nano 95B A7B"),
    "qwen4-35b-a3b": ("qwen35moe", "Qwen4 35B A3B"),
    "ornith-1.5": ("qwen35moe", "Ornith 1.5"),
    "cascade-3-30b-a3b": ("nemotron_h_moe", "Nemotron Cascade 3 30B A3B"),
    "gemma-4-26b-a4b": ("gemma4", "Gemma 4 26B A4B"),
    "qwen3-30b-a3b": ("qwen3moe", "Qwen3 30B A3B"),
    None: ("llama", "Some Model"),
}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in (*cl.PERF_ENV_VARS, *cl.SPEC_ENV_VARS, *DIRECT, *NVME, "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def sized(tmp_path, monkeypatch):
    """Write a header whose file counts as ``gib`` GiB."""
    sizes = {}
    real = cl.model_file_bytes
    monkeypatch.setattr(cl, "model_file_bytes", lambda m: sizes.get(Path(m)) or real(m))

    def make(arch, name, gib=100):
        path = write_gguf(tmp_path / "model.gguf", arch, name=name)
        sizes[path] = int(gib * GIB)
        return path

    return make


def plan(model, ram_gib=None, gib=24, os_name="linux", **kw):
    return cl.create_launch_plan(
        bin_dir=Path("bin"), model=Path(model), os_override=os_name, threads=8,
        smi_runner=lambda _cmd: f"Test GPU, 12.0, {gib * 1024}",
        available_ram_bytes=None if ram_gib is None else int(ram_gib * GIB), **kw)


def env_of(p, keys):
    return {k: p.env[k] for k in keys if k in p.env}


def variant_name(*args):
    found = cl.detect_model_variant(*args)
    return found.name if found else None


# ---------------------------------------------------------------- detection


@pytest.mark.parametrize("variant", MODERN)
def test_header_and_filename_detection(tmp_path, variant):
    arch, name, filename, family = MODERN[variant]
    by_name = write_gguf(tmp_path / "model.gguf", arch, name=name)
    by_file = write_gguf(tmp_path / filename, arch)
    for path in (by_name, by_file, tmp_path / "missing" / filename):
        assert variant_name(path) == variant
        assert cl.detect_model_family(path) == family
        p = plan(path, preset="auto")
        assert (p.model_variant, p.model_family) == (variant, family)
    # A readable header of another architecture wins over the filename.
    assert variant_name(write_gguf(tmp_path / filename, "llama")) is None
    assert cl.detect_model_family("m.gguf", variant) == family and variant_name("m.gguf", variant) == variant
    assert cl._VARIANTS_BY_NAME[variant].activation == ("relu2" if family == "nemochonk" else "silu")


@pytest.mark.parametrize("arch, name, variant", [
    ("nemochonk", "NemoChonk Flash 422B", "nemochonk-flash-422b"),
    ("nemotron_h_moe", "Nemotron 422B", "nemochonk-flash-422b"),
    ("nemochonk", "NemoChonk Nano 95B A7B", "nemochonk-95b"),
    ("nemotron_h_moe", "NemoChonk Nano 95B A7B", "nemochonk-95b"),
    ("nemochonk", None, "nemochonk-95b"),  # a bare header still means the 95B model
    ("nemochonk", "Some finetune", "nemochonk-95b"),
    ("nemotron_h_moe", "Nemotron Cascade 3 30B A3B", "cascade-3-30b-a3b"),
    ("mistral4", "Mistral Large 4", "mistral-large-4"),
    ("mistral-large4", "Mistral 5 Flash", "mistral-5-flash"),
    ("mistral4", "Mistral Small 4", None),
    ("kimi-k3", "Kimi K3.1", "kimi-k3.1"),
    ("kimi-k3", "Kimi K3", None),
    ("glm5-next", "GLM5 Next", "glm-5.3-flash"),
])
def test_names_that_share_an_architecture(tmp_path, arch, name, variant):
    assert variant_name(write_gguf(tmp_path / "model.gguf", arch, name=name)) == variant


@pytest.mark.parametrize("filename, variant", [
    ("NemoChonk-Nano-95B-A7B-Q8_0.gguf", "nemochonk-95b"), ("nemochonk_flash-Q4.gguf", "nemochonk-flash-422b"),
    ("MiniMax-M30.gguf", None), ("MiniMax-M2.gguf", None), ("Kimi-K3.gguf", None), ("Kimi-K3.10.gguf", None),
    ("Kimi-K3-1bit.gguf", None), ("Step-3-5bit.gguf", None), ("Step-3.55.gguf", None), ("Mistral-Large-3.gguf", None),
    ("Mistral-Large-4bit.gguf", None), ("GLM-5.3.gguf", None), ("GLM-4.7-Flash.gguf", None), ("GLM-5.4-Q2.gguf", "glm-5.4"),
])
def test_near_miss_filenames(filename, variant):
    assert variant_name(filename) == variant


@pytest.mark.parametrize("arch, family", [
    ("glm4moe", "generic"), ("glm-dsa", "generic"), ("glm5-next", "generic"), ("minimax-m2", "generic"),
    ("minimax-m3", "generic"), ("kimi-k3", "generic"), ("kimi-k31", "generic"), ("step35", "generic"),
    ("mistral4", "mixtral"), ("mistral-large4", "mixtral"),
])
def test_architecture_families(tmp_path, arch, family):
    # The header decides, not a distillation source in the filename.
    assert cl.detect_model_family(write_gguf(tmp_path / "deepseek-distill.gguf", arch)) == family


# ---------------------------------------------------------------- RAM rule


@pytest.mark.parametrize("preset", (None, "auto", "quality"))
@pytest.mark.parametrize("variant", LARGE)
def test_memory_rule(sized, variant, preset):
    model = sized(*LARGE[variant][:2])
    for ram_gib, load_mode, direct in (
        (512, "none", {}), (100 / 0.74, "none", {}), (100 / 0.76, "auto", {}), (100 / 1.19, "auto", {}),
        (100 / 1.21, "auto", DIRECT), (32, "auto", DIRECT),
        (None, "none", {}),  # --dry-run does not know the free RAM
    ):
        p = plan(model, ram_gib, preset=preset)
        assert (value(p, "-lm"), env_of(p, DIRECT)) == (load_mode, direct), ram_gib
        assert "-cmoe" in p.cmd and "--moe-cache-fit" in p.cmd
        # Direct decode replaces the --disk-stream and --pin-experts fallback of the presets.
        if load_mode == "auto":
            assert not {"LLAMA_MOE_CACHE_WILLNEED", "LLAMA_MOE_PIN_EXPERTS"} & set(p.env)
            assert cl.check_host_ram(p, model=model, available_bytes=int(ram_gib * GIB)) is None


@pytest.mark.parametrize("os_name, iocp", [("linux", {}), ("windows", {"CHONK_NVME_IOCP": "1"})])
@pytest.mark.parametrize("variant", LARGE)
def test_direct_decode_read_defaults(sized, variant, os_name, iocp):
    model = sized(*LARGE[variant][:2])
    assert env_of(plan(model, 64, os_name=os_name), NVME) == {"CHONK_NVME_SLOT_MIB": "4", "CHONK_NVME_QD": "16", **iocp}
    assert not env_of(plan(model, 512, os_name=os_name), NVME)


def test_explicit_modes_win(sized):
    model = sized(*MODERN["minimax-m3"][:2])
    for kw in ({"disk_stream": True}, {"preset": "low-ram"}):
        p = plan(model, 32, **kw)
        assert value(p, "-lm") == "mmap" and p.env["LLAMA_MOE_CACHE_WILLNEED"] == "1" and not env_of(p, DIRECT)
    p = plan(model, 32, pin_experts=True)
    assert value(p, "-lm") == "mmap" and not env_of(p, DIRECT)
    p = plan(model, 32, preset="auto", nvme_direct_decode="off")
    assert value(p, "-lm") == "auto" and env_of(p, DIRECT) == {"CHONK_NVME_DIRECT_DECODE": "0"}
    p = plan(model, 32, backend="vulkan", vram_gib=24)
    assert "-lm" not in p.cmd and not env_of(p, DIRECT)


@pytest.mark.parametrize("arch, large", [
    ("minimax-m3", True), ("kimi-k31", True), ("step35", True), ("deepseek41", True), ("glm-loop", True),
    # These architectures are shared with other models, so the name has to say which one it is.
    ("mistral-large4", False), ("glm5-next", False), ("nemochonk", False),
])
def test_header_without_a_name(sized, arch, large):
    p = plan(sized(arch, None), 64)
    assert (value(p, "-lm") == "auto") is large and (env_of(p, DIRECT) == DIRECT) is large


@pytest.mark.parametrize("variant", LARGE)
def test_96_gb_keeps_the_cache_without_a_budget(tmp_path, variant):
    arch, name, filename, _family = LARGE[variant]
    for path in (write_gguf(tmp_path / "model.gguf", arch, name=name), tmp_path / "missing" / filename):
        p = plan(path, gib=96)
        assert not p.profile.resident_vram and "-cmoe" in p.cmd and "--moe-cache-fit" in p.cmd


def test_resident_model_is_not_read_from_the_disk(sized, monkeypatch):
    model = sized("nemotron_h_moe", "NemoChonk Flash 422B", 60)
    kv = {f"nemotron_h_moe.{k}": v for k, v in {
        "block_count": 1, "embedding_length": 64, "attention.head_count": 1, "attention.head_count_kv": 1,
        "feed_forward_length": 0, "ssm.conv_kernel": 4, "ssm.state_size": 16, "ssm.group_count": 1, "ssm.inner_size": 64,
    }.items()}
    layout = cl.GgufLayout("nemotron_h_moe", kv, (("blk.0.ffn_down_exps.weight", 60 * 1024 * MIB),))
    monkeypatch.setattr(cl, "read_gguf_layout", lambda _p: layout)
    p = plan(model, 32, gib=96)
    assert p.profile.resident_vram and "-cmoe" not in p.cmd
    assert value(p, "-lm") == "none" and not env_of(p, DIRECT)


# ---------------------------------------------------------------- other models


@pytest.mark.parametrize("variant", OTHERS)
def test_other_models_keep_their_ram_modes(sized, variant):
    model = sized(*OTHERS[variant])
    assert variant_name(model) == variant
    p = plan(model, 32)
    assert value(p, "-lm") == "none" and not env_of(p, DIRECT)
    p = plan(model, 32, preset="auto")
    assert value(p, "-lm") == "mmap" and p.env["LLAMA_MOE_CACHE_WILLNEED"] == "1" and not env_of(p, DIRECT)


def test_glm_rule_keeps_its_name_and_unknown_sizes():
    assert cl.pick_glm_loop_memory(None, 10) == cl.pick_glm_loop_memory(10, None) == ("auto", False)
    assert [cl.pick_glm_loop_memory(n, 100) for n in (75, 76, 120, 121)] == [
        ("none", False), ("auto", False), ("auto", False), ("auto", True)]


def test_help_names_the_large_models(capsys):
    with pytest.raises(SystemExit):
        cl.parse_args(["--help"])
    text = " ".join(capsys.readouterr().out.split()).replace("- ", "-").lower()
    assert all(v.name in text for v in cl.MODEL_VARIANTS if v.large)
