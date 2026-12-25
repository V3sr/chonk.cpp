"""v2.4.0 launcher flags (--chonk-fast, --moe-cache-host-mib), Hy4.1-flash Hub pack, and DFly2.1-Q4_K_M headroom."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import chonk_launch as cl  # noqa: E402
from test_v23_residency_and_ux import value, write_gguf  # noqa: E402

GIB = 1024 ** 3
MIB = 1024 ** 2
DIRECT = {"LLAMA_MOE_CACHE_DIRECT_IO": "1", "CHONK_NVME_DIRECT_DECODE": "1"}
NVME = ("CHONK_NVME_SLOT_MIB", "CHONK_NVME_QD", "CHONK_NVME_IOCP")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in (*cl.PERF_ENV_VARS, *cl.SPEC_ENV_VARS, *DIRECT, *NVME, "CUDA_VISIBLE_DEVICES", "HF_TOKEN"):
        monkeypatch.delenv(key, raising=False)


def plan(model="NemoChonk-Nano-95B.gguf", *, ram_gib=None, gib=24, cap="8.6", os_name="linux", **kw):
    kw.setdefault("smi_runner", lambda _cmd: f"NVIDIA GeForce RTX 3090, {cap}, {gib * 1024}")
    return cl.create_launch_plan(
        bin_dir=Path("bin"),
        model=Path(model),
        os_override=os_name,
        threads=8,
        available_ram_bytes=None if ram_gib is None else int(ram_gib * GIB),
        **kw,
    )


# ---------------------------------------------------------------- --chonk-fast


def test_chonk_fast_default_off_and_opt_in_emits_flag():
    assert cl.parse_args(["-m", "model.gguf"]).chonk_fast is False
    assert cl.parse_args(["-m", "model.gguf", "--chonk-fast"]).chonk_fast is True

    default_plan = plan()
    assert "--chonk-fast" not in default_plan.cmd

    for os_name in ("linux", "windows"):
        fast_plan = plan(os_name=os_name, chonk_fast=True)
        assert "--chonk-fast" in fast_plan.cmd
        assert "-cmoe" in fast_plan.cmd
        assert any("NON-EXACT opt-in: --chonk-fast" in n for n in fast_plan.notes)


def test_chonk_fast_guardrails():
    with pytest.raises(cl.LaunchConfigError, match="quality.*chonk-fast"):
        plan(preset="quality", chonk_fast=True)

    with pytest.raises(cl.LaunchConfigError, match="chonk-fast"):
        plan(backend="vulkan", gib=12, chonk_fast=True)

    with pytest.raises(cl.LaunchConfigError, match="chonk-fast"):
        plan(vram_tier="96GB", gib=96, cap="12.0", chonk_fast=True)

    # 96GB with --force-cmoe or a large MoE model keeps -cmoe, so --chonk-fast works.
    p96_force = plan(vram_tier="96GB", gib=96, cap="12.0", force_cmoe=True, chonk_fast=True)
    assert "--chonk-fast" in p96_force.cmd and "-cmoe" in p96_force.cmd

    p96_hy = plan("Hy4.1-flash-IQ2_M-00001-of-00002.gguf", gib=96, cap="12.0", chonk_fast=True)
    assert "--chonk-fast" in p96_hy.cmd and "-cmoe" in p96_hy.cmd

    # validate_launch_plan also fails closed if --chonk-fast is manually injected.
    vk_plan = plan(backend="vulkan", gib=12)
    with pytest.raises(cl.LaunchConfigError, match="chonk-fast"):
        cl.validate_launch_plan(cl.replace(vk_plan, cmd=[*vk_plan.cmd, "--chonk-fast"]))

    res_plan = plan(vram_tier="96GB", gib=96, cap="12.0")
    with pytest.raises(cl.LaunchConfigError, match="chonk-fast"):
        cl.validate_launch_plan(cl.replace(res_plan, cmd=[*res_plan.cmd, "--chonk-fast"]))


# ---------------------------------------------------------------- --moe-cache-host-mib


def test_moe_cache_host_mib_default_unset_and_passes_value():
    assert cl.parse_args(["-m", "model.gguf"]).moe_cache_host_mib is None
    assert cl.parse_args(["-m", "model.gguf", "--moe-cache-host-mib", "24576"]).moe_cache_host_mib == 24576

    default_plan = plan()
    assert "--moe-cache-host-mib" not in default_plan.cmd

    for os_name in ("linux", "windows"):
        p_glm = plan("GLM-5.4-IQ1_M.gguf", os_name=os_name, ram_gib=64, moe_cache_host_mib=24576)
        assert value(p_glm, "--moe-cache-host-mib") == "24576"
        assert "-cmoe" in p_glm.cmd
        assert any("--moe-cache-host-mib 24576" in n for n in p_glm.notes)

    p_zero = plan("Hy4.1-flash-Q4_K_M-00001-of-00002.gguf", moe_cache_host_mib=0)
    assert value(p_zero, "--moe-cache-host-mib") == "0"


def test_moe_cache_host_mib_guardrails():
    with pytest.raises(cl.LaunchConfigError, match="non-negative"):
        plan(moe_cache_host_mib=-1)

    with pytest.raises(cl.LaunchConfigError, match="moe-cache-host-mib"):
        plan(backend="vulkan", gib=12, moe_cache_host_mib=16384)

    with pytest.raises(cl.LaunchConfigError, match="force-cmoe"):
        plan(vram_tier="96GB", gib=96, cap="12.0", moe_cache_host_mib=16384)

    p96_force = plan(vram_tier="96GB", gib=96, cap="12.0", force_cmoe=True, moe_cache_host_mib=32768)
    assert value(p96_force, "--moe-cache-host-mib") == "32768"

    vk_plan = plan(backend="vulkan", gib=12)
    with pytest.raises(cl.LaunchConfigError, match="moe-cache-host-mib"):
        cl.validate_launch_plan(cl.replace(vk_plan, cmd=[*vk_plan.cmd, "--moe-cache-host-mib", "16384"]))

    res_plan = plan(vram_tier="96GB", gib=96, cap="12.0")
    with pytest.raises(cl.LaunchConfigError, match="moe-cache-host-mib"):
        cl.validate_launch_plan(cl.replace(res_plan, cmd=[*res_plan.cmd, "--moe-cache-host-mib", "16384"]))


def test_cli_roundtrip_v24_flags_and_help(capsys):
    rc = cl.main([
        "-m", "Hy4.1-flash-Q4_K_M-00001-of-00002.gguf",
        "--chonk-fast",
        "--moe-cache-host-mib", "32768",
        "--dry-run",
        "--os", "linux",
        "--threads", "8",
        "--json",
    ])
    assert rc == 0
    out = capsys.readouterr()
    payload = json.loads(out.out)
    cmd = payload["cmd"]
    assert "--chonk-fast" in cmd
    assert cmd[cmd.index("--moe-cache-host-mib") + 1] == "32768"
    assert "approximate fast MoE routing" in out.err

    with pytest.raises(SystemExit) as exc:
        cl.parse_args(["--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "--chonk-fast" in help_text and "approximate fast MoE routing" in help_text
    assert "--moe-cache-host-mib" in help_text and "Hy4.1-flash" in help_text


# ---------------------------------------------------------------- V3sr/Hy4.1-flash-chonk-GGUF & DFly2.1-Q4_K_M


@pytest.mark.parametrize("spec", ("hy41flash", "hy4.1-flash", "V3sr/Hy4.1-flash-chonk-GGUF"))
def test_hy41_pack_registered_offline_and_wires_dfly21_q4(spec, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CHONK_MODELS_DIR", str(tmp_path / "models"))
    rc = cl.main(["run", spec, "--dry-run", "--os", "linux", "--threads", "8", "--json"])
    assert rc == 0
    out = capsys.readouterr()
    payload = json.loads(out.out)
    dl = payload["download"]
    assert dl["repo"] == "V3sr/Hy4.1-flash-chonk-GGUF"
    assert dl["quant"] == "IQ2_M"
    assert [f["name"] for f in dl["files"]] == [
        "Hy4.1-flash-IQ2_M.gguf",
        "Hy4.1-flash-DFly2.1-Q4_K_M.gguf",
    ]
    cmd = payload["cmd"]
    assert cmd[cmd.index("--spec-type") + 1] == "draft-dfly21"
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "5"
    assert cmd[cmd.index("--spec-draft-model") + 1].endswith("Hy4.1-flash-DFly2.1-Q4_K_M.gguf")
    assert cmd[cmd.index("-fitt") + 1] == str(3072 + cl.DFLY21_Q4_VRAM_HEADROOM_MIB)

    # --no-draft drops the DFly2.1 drafter from download and command.
    rc_nd = cl.main(["run", spec, "--no-draft", "--dry-run", "--os", "linux", "--threads", "8", "--json"])
    assert rc_nd == 0
    payload_nd = json.loads(capsys.readouterr().out)
    assert [f["name"] for f in payload_nd["download"]["files"]] == ["Hy4.1-flash-IQ2_M.gguf"]
    assert "--spec-type" not in payload_nd["cmd"]


def test_hy41_pack_online_listing_selects_shards_and_skips_both_dfly21_drafters(tmp_path, monkeypatch):
    monkeypatch.setenv("CHONK_MODELS_DIR", str(tmp_path / "models"))
    listing = [
        cl.HubFile("Hy4.1-flash-DFly2.1-Q4_K_M.gguf", 525_336_576, "a" * 64),
        cl.HubFile("Hy4.1-flash-DFly2.1-Q8_0.gguf", 943_718_400, "b" * 64),
        cl.HubFile("Hy4.1-flash-IQ2_M-00001-of-00002.gguf", 56_264_000_000, "c" * 64),
        cl.HubFile("Hy4.1-flash-IQ2_M-00002-of-00002.gguf", 35_637_000_000, "d" * 64),
        cl.HubFile("Hy4.1-flash-Q4_K_M-00001-of-00002.gguf", 97_818_000_000, "e" * 64),
        cl.HubFile("Hy4.1-flash-Q4_K_M-00002-of-00002.gguf", 35_637_000_000, "f" * 64),
    ]
    monkeypatch.setattr(cl, "_hub_listing", lambda repo: listing)
    args = cl.parse_args(["run", "hy41flash"])

    # Default quant (IQ2_M) picks both IQ2_M shards and attaches DFly2.1-Q4_K_M with its live sha256.
    hub_iq2 = cl.resolve_hub_model("hy41flash", args, offline=False)
    assert [f.name for f in hub_iq2.files] == [
        "Hy4.1-flash-IQ2_M-00001-of-00002.gguf",
        "Hy4.1-flash-IQ2_M-00002-of-00002.gguf",
    ]
    assert hub_iq2.draft == listing[0]

    # Explicit :Q4_K_M selects the 2 target Q4_K_M shards and must never confuse DFly2.1-Q4_K_M for a target.
    hub_q4 = cl.resolve_hub_model("V3sr/Hy4.1-flash-chonk-GGUF:Q4_K_M", args, offline=False)
    assert [f.name for f in hub_q4.files] == [
        "Hy4.1-flash-Q4_K_M-00001-of-00002.gguf",
        "Hy4.1-flash-Q4_K_M-00002-of-00002.gguf",
    ]
    assert hub_q4.draft == listing[0]

    # If a repo only carries Q8_0 drafter, resolve_hub_model falls back to it cleanly.
    q8_only = [f for f in listing if f.name != "Hy4.1-flash-DFly2.1-Q4_K_M.gguf"]
    monkeypatch.setattr(cl, "_hub_listing", lambda repo: q8_only)
    hub_fallback = cl.resolve_hub_model("hy41flash", args, offline=False)
    assert hub_fallback.draft == listing[1]


@pytest.mark.parametrize(("os_name", "base_fitt"), [("linux", 3072), ("windows", 3776)])
def test_dfly21_q4_k_m_reserves_896_mib_vs_1229_for_q8_0(tmp_path, os_name, base_fitt):
    target = write_gguf(tmp_path / "Hy4.1-flash-IQ2_M-00001-of-00002.gguf", "hy_v4_flash")
    draft_q4 = write_gguf(tmp_path / "Hy4.1-flash-DFly2.1-Q4_K_M.gguf", "hy_v4_flash_dfly")
    draft_q8 = write_gguf(tmp_path / "Hy4.1-flash-DFly2.1-Q8_0.gguf", "hy_v4_flash_dfly")

    assert cl.is_dfly21_draft(draft_q4) is True
    assert cl.detect_draft_type(draft_q4) == "draft-dfly21"
    assert cl.dfly21_vram_headroom_mib(draft_q4) == cl.DFLY21_Q4_VRAM_HEADROOM_MIB == 896
    assert cl.dfly21_vram_headroom_mib(draft_q8) == cl.DFLY21_VRAM_HEADROOM_MIB == 1229

    p_q4 = plan(target, draft=draft_q4, os_name=os_name)
    assert value(p_q4, "--spec-type") == "draft-dfly21"
    assert value(p_q4, "--spec-draft-n-max") == "5"
    assert int(value(p_q4, "-fitt")) == base_fitt + cl.DFLY21_Q4_VRAM_HEADROOM_MIB
    assert any("draft-dfly21: reserved +896 MiB" in n for n in p_q4.notes)
    assert cl._draft_mib(draft_q4, ctx=16384) == cl.DFLY21_Q4_VRAM_HEADROOM_MIB

    p_q8 = plan(target, draft=draft_q8, os_name=os_name)
    assert int(value(p_q8, "-fitt")) == base_fitt + cl.DFLY21_VRAM_HEADROOM_MIB
    assert any("draft-dfly21: reserved +1229 MiB" in n for n in p_q8.notes)
    assert cl._draft_mib(draft_q8, ctx=16384) == cl.DFLY21_VRAM_HEADROOM_MIB


def test_dfly21_size_based_headroom_for_untagged_filename(tmp_path, monkeypatch):
    draft = write_gguf(tmp_path / "dfly_custom.gguf", "hy_v4_flash_dfly")
    real_stat = Path.stat

    monkeypatch.setattr(Path, "stat", lambda self, *a, **kw: SimpleNamespace(st_size=501 * MIB) if self == draft else real_stat(self, *a, **kw))
    assert cl.dfly21_vram_headroom_mib(draft) == cl.DFLY21_Q4_VRAM_HEADROOM_MIB

    monkeypatch.setattr(Path, "stat", lambda self, *a, **kw: SimpleNamespace(st_size=900 * MIB) if self == draft else real_stat(self, *a, **kw))
    assert cl.dfly21_vram_headroom_mib(draft) == cl.DFLY21_VRAM_HEADROOM_MIB


def test_v24_changed_files_are_pure_ascii_and_lf():
    for rel in (
        "chonk_launch.py",
        ".github/workflows/release-binaries.yml",
        "scripts/build_linux_cuda.sh",
        "tests/test_hy_v4_flash.py",
        "tests/test_v24_flags.py",
        "tests/test_release_kit.py",
        "tests/test_build_linux_cuda.py",
    ):
        raw = (ROOT / rel).read_bytes()
        assert raw.isascii(), f"non-ASCII byte in {rel}"
        assert b"\r" not in raw, f"CR byte found in {rel}"
