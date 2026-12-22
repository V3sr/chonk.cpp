"""v2.1 launcher contracts: NemoChonk env matrix, low-RAM modes and the release arch set. CPU only."""
from pathlib import Path
import struct
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import chonk_launch as cl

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
OLDER_GPU = {"CHONK_SM120A_MXFP4_TC": "0", "CHONK_PREFILL_Q8_MXFP8_TC": "0", "CHONK_GDP3_MMA_MODE": "exact"}
BLACKWELL = {"CHONK_SM120A_MXFP4_TC": "0", "CHONK_PREFILL_Q8_MXFP8_TC": "1", "CHONK_GDP3_MMA_MODE": "bf16"}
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


def plan(cap="8.6", gib=24, model=NEMO, **kwargs):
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
    want = {**SWEEP, **arch, **ALWAYS}
    assert subset(plan(cap, gib, **mode).env, want) == want


@pytest.mark.parametrize("cap, expected", [
    ("12.0", True), ("12.1", True), ("sm_120", True), ("sm_120a", True), ("13.0", True),
    ("8.9", False), ("sm_89", False), ("9.0", False), ("override", False), ("unknown", False), ("", False), ("vulkan", False),
])
def test_blackwell_detection(cap, expected):
    assert cl.is_blackwell(cap) is expected


@pytest.mark.parametrize("cap, gib", [("8.6", 24), ("12.0", 32)])
def test_disk_stream_turns_the_single_sweep_off(cap, gib):
    env = plan(cap, gib, disk_stream=True).env
    want = {"CHONK_PP_SINGLE_SWEEP": "0", "CHONK_PP_SINGLE_SWEEP_GROUPED": "0", **OLDER_GPU, **ALWAYS}
    assert subset(env, want) == want


@pytest.mark.parametrize("kwargs", [
    {"model": Path("Qwen4-35B-A3B.gguf")}, {"model": Path("Qwen4-35B-A3B.gguf"), "pin_experts": True}, {"backend": "vulkan"},
])
def test_other_families_and_vulkan_get_no_v21_prefill_env(kwargs):
    env = plan("12.0", 32, **kwargs).env
    assert not {*SWEEP, *BLACKWELL, "CHONK_MULTI_SHAPE_GF_CACHE"} & env.keys()


def test_direct_build_launch_env_defaults_to_the_older_gpu_paths():
    env = cl.build_launch_env(plan().profile, model_family="nemochonk")
    assert subset(env, OLDER_GPU) == OLDER_GPU


# ---------------------------------------------------------------------------
# --pin-experts and --disk-stream
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["disk_stream", "pin_experts"])
def test_low_ram_modes_need_host_experts(mode):
    with pytest.raises(cl.LaunchConfigError, match="--force-cmoe"):
        plan(vram_tier="96GB", **{mode: True})
    assert "-cmoe" in plan(vram_tier="96GB", force_cmoe=True, **{mode: True}).cmd


@pytest.mark.parametrize("os_name, mode, warned", [
    ("windows", "disk_stream", True), ("linux", "disk_stream", False), ("windows", "pin_experts", False),
])
def test_only_windows_disk_stream_warns_about_the_os(os_name, mode, warned):
    p = plan(os_override=os_name, **{mode: True})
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
    p = plan(model=small_model, pin_experts=True)
    assert cl.check_host_ram(p, model=small_model, available_bytes=30 * MIB) is None
    assert "will be left" in cl.check_host_ram(p, model=small_model, available_bytes=26 * MIB)
    with pytest.raises(cl.LaunchConfigError, match="not enough free RAM") as exc:
        cl.check_host_ram(p, model=small_model, available_bytes=23 * MIB)
    assert "--disk-stream" in str(exc.value) and "--pin-experts" not in str(exc.value)

    with pytest.raises(cl.LaunchConfigError, match="--pin-experts.*--disk-stream"):
        cl.check_host_ram(plan(model=small_model), model=small_model, available_bytes=30 * MIB)


def test_pin_experts_falls_back_to_the_file_size(tmp_path):
    model = tmp_path / "NemoChonk.gguf"
    model.write_bytes(b"\0" * MIB)
    p = plan(model=model, pin_experts=True)
    assert cl.estimate_host_ram_bytes(p.profile, model=model, pin_experts=True) == MIB + int(cl.HOST_RAM_OVERHEAD_GIB * GIB)


def test_vulkan_ram_error_does_not_suggest_cuda_flags(small_model):
    with pytest.raises(cl.LaunchConfigError, match="--skip-ram-check") as exc:
        cl.check_host_ram(plan(model=small_model, backend="vulkan"), model=small_model, available_bytes=MIB)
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
    p = plan(vram_tier="32GB")
    warns = cl.collect_launch_warnings(p, model=NEMO)
    assert any("compute-capability detection" in w for w in warns)


def test_child_env_strips_leaked_v21_prefill_vars(monkeypatch):
    monkeypatch.setenv("CHONK_GDP3_V2", "1")
    monkeypatch.setenv("CHONK_INDEXER_TC", "1")
    monkeypatch.setenv("CHONK_PREFILL_Q8_MXFP8_TC", "1")
    monkeypatch.setenv("CHONK_SM120A_MXFP4_TC", "1")
    env_disk = cl._child_env(plan(disk_stream=True))
    assert "CHONK_GDP3_V2" not in env_disk
    assert "CHONK_INDEXER_TC" not in env_disk
    assert env_disk["CHONK_PREFILL_Q8_MXFP8_TC"] == "0"
    assert env_disk["CHONK_SM120A_MXFP4_TC"] == "0"
    env_qwen = cl._child_env(plan(model=Path("Qwen4-35B-A3B.gguf")))
    assert "CHONK_PREFILL_Q8_MXFP8_TC" not in env_qwen
    assert "CHONK_SM120A_MXFP4_TC" not in env_qwen
