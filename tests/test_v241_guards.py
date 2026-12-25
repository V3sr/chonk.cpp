"""v2.4.1 launcher guards (24 GB >=4-bit large-MoE drafter guard, Windows -lm mmap HostTier guard) and 4-flow gate tests."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import chonk_launch as cl  # noqa: E402
from test_v23_residency_and_ux import value  # noqa: E402

GIB = 1024 ** 3
DIRECT = ("LLAMA_MOE_CACHE_DIRECT_IO", "CHONK_NVME_DIRECT_DECODE")
NVME = ("CHONK_NVME_SLOT_MIB", "CHONK_NVME_QD", "CHONK_NVME_IOCP")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in (*cl.PERF_ENV_VARS, *cl.SPEC_ENV_VARS, *DIRECT, *NVME, "CUDA_VISIBLE_DEVICES", "HF_TOKEN"):
        monkeypatch.delenv(key, raising=False)


def _gguf_str(text: str) -> bytes:
    raw = text.encode("ascii")
    return struct.pack("<Q", len(raw)) + raw


def write_gguf_with_ftype(path: Path, arch: str, file_type: int | None = None, name: str | None = None) -> Path:
    """Write a minimal GGUF v3 header with general.architecture and optional general.file_type."""
    items = [_gguf_str("general.architecture") + struct.pack("<I", 8) + _gguf_str(arch)]
    if name is not None:
        items.append(_gguf_str("general.name") + struct.pack("<I", 8) + _gguf_str(name))
    if file_type is not None:
        items.append(_gguf_str("general.file_type") + struct.pack("<II", 4, file_type))
    head = b"GGUF" + struct.pack("<IQQ", 3, 0, len(items)) + b"".join(items)
    path.write_bytes(head.ljust((len(head) + 31) // 32 * 32, b"\0"))
    return path


def plan(model="Hy4.1-flash-IQ4_XS-00001-of-00002.gguf", *, ram_gib=None, gib=24, cap="8.6", os_name="linux", **kw):
    kw.setdefault("smi_runner", lambda _cmd: f"NVIDIA GeForce RTX 4090, {cap}, {gib * 1024}")
    return cl.create_launch_plan(
        bin_dir=Path("bin"),
        model=Path(model),
        os_override=os_name,
        threads=8,
        available_ram_bytes=None if ram_gib is None else int(ram_gib * GIB),
        **kw,
    )


# ---------------------------------------------------------------- 24 GB 4-bit large-MoE drafter guard (v2.4.1)


@pytest.mark.parametrize(("filename", "expected"), [
    # >= 4-bit expert quants -> True
    ("Hy4.1-flash-IQ4_XS-00001-of-00002.gguf", True),
    ("Hy4.1-flash-Q4_K_M.gguf", True),
    ("Hy4.1-flash-Q5_K_M.gguf", True),
    ("Hy4.1-flash-Q6_K.gguf", True),
    ("Hy4.1-flash-Q8_0.gguf", True),
    ("Hy4.1-flash-MXFP4.gguf", True),
    # < 4-bit expert quants (including hybrid BF16p projector/dense packs) -> False
    ("Hy4.1-flash-IQ2_M-00001-of-00002.gguf", False),
    ("Hy4.1-flash-IQ2_M-BF16p.gguf", False),
    ("Hy4.1-flash-IQ3_XS-BF16p.gguf", False),
    ("GLM-5.4-GSQ-RCO-IQ1_M.gguf", False),
    ("NemoChonk-GSQ-RCO-IQ3_XXS.gguf", False),
])
def test_quant_classifier_4bit_vs_sub4bit(filename, expected):
    assert cl.is_four_bit_or_wider_moe(filename) is expected


@pytest.mark.parametrize("spec", ("hy41flash:IQ4_XS", "hy41flash:Q4_K_M"))
@pytest.mark.parametrize("vram_gib", ("12", "16", "24"))
def test_24gb_4bit_hy41_suppresses_auto_draft(spec, vram_gib, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CHONK_MODELS_DIR", str(tmp_path / "models"))
    rc = cl.main(["run", spec, "--dry-run", "--json", "--vram-gib", vram_gib, "--os", "linux", "--threads", "8"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    cmd = payload["cmd"]
    assert "--spec-draft-model" not in cmd
    assert "-md" not in cmd
    assert "--spec-type" not in cmd
    dl_names = [f["name"] for f in payload["download"]["files"]]
    assert not any("Hy4.1-flash-DFly2.1" in name for name in dl_names)
    assert any("auto-draft suppressed" in n for n in payload.get("notes", []))


@pytest.mark.parametrize("spec", ("hy41flash:IQ2_M", "hy41flash"))
def test_24gb_iq2m_hy41_keeps_auto_draft(spec, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CHONK_MODELS_DIR", str(tmp_path / "models"))
    rc = cl.main(["run", spec, "--dry-run", "--json", "--vram-gib", "24", "--os", "linux", "--threads", "8"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    cmd = payload["cmd"]
    assert cmd[cmd.index("--spec-type") + 1] == "draft-dfly21"
    assert "--spec-draft-model" in cmd
    assert not any("auto-draft suppressed" in n for n in payload.get("notes", []))


@pytest.mark.parametrize("vram_gib", ("32", "48"))
def test_32gb_and_48gb_4bit_hy41_keeps_auto_draft(vram_gib, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CHONK_MODELS_DIR", str(tmp_path / "models"))
    rc = cl.main(["run", "hy41flash:IQ4_XS", "--dry-run", "--json", "--vram-gib", vram_gib, "--os", "linux", "--threads", "8"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    cmd = payload["cmd"]
    assert cmd[cmd.index("--spec-type") + 1] == "draft-dfly21"
    assert "--spec-draft-model" in cmd
    assert not any("auto-draft suppressed" in n for n in payload.get("notes", []))
    assert not any("PCIe H2D union bloat" in n for n in payload.get("notes", []))


def test_24gb_4bit_hy41_force_draft_and_explicit_md_override(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CHONK_MODELS_DIR", str(tmp_path / "models"))

    # 1. --force-draft keeps pack drafter and emits non-blocking warning
    rc_force = cl.main([
        "run", "hy41flash:IQ4_XS", "--force-draft", "--dry-run", "--json",
        "--vram-gib", "24", "--os", "linux", "--threads", "8",
    ])
    assert rc_force == 0
    p_force = json.loads(capsys.readouterr().out)
    assert p_force["cmd"][p_force["cmd"].index("--spec-type") + 1] == "draft-dfly21"
    assert any("Hy4.1-flash-DFly2.1" in f["name"] for f in p_force["download"]["files"])
    assert any("warning: speculative drafting" in n and "PCIe H2D union bloat" in n for n in p_force.get("notes", []))

    # 2. Explicit -md preserves drafter and emits non-blocking warning
    rc_md = cl.main([
        "-m", "Hy4.1-flash-IQ4_XS-00001-of-00002.gguf",
        "-md", "Hy4.1-flash-DFly2.1-Q4_K_M.gguf",
        "--vram-gib", "24", "--dry-run", "--json", "--os", "linux", "--threads", "8",
    ])
    assert rc_md == 0
    p_md = json.loads(capsys.readouterr().out)
    assert p_md["cmd"][p_md["cmd"].index("--spec-type") + 1] == "draft-dfly21"
    assert "--spec-draft-model" in p_md["cmd"]
    assert any("warning: speculative drafting" in n and "PCIe H2D union bloat" in n for n in p_md.get("notes", []))


def test_24gb_nemochonk_95b_unaffected(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CHONK_MODELS_DIR", str(tmp_path / "models"))
    rc = cl.main(["run", "nemochonk", "--dry-run", "--json", "--vram-gib", "24", "--os", "linux", "--threads", "8"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    cmd = payload["cmd"]
    assert cmd[cmd.index("--spec-draft-model") + 1].endswith("mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf")
    assert not any("auto-draft suppressed" in n for n in payload.get("notes", []))
    assert not any("PCIe H2D union bloat" in n for n in payload.get("notes", []))


def test_no_draft_and_force_draft_mutually_exclusive():
    with pytest.raises(SystemExit) as exc:
        cl.parse_args(["run", "hy41flash:IQ4_XS", "--no-draft", "--force-draft"])
    assert exc.value.code == 2


def test_gguf_header_ftype_fallback_for_opaque_filename(tmp_path, monkeypatch):
    # Opaque filename: general.file_type=30 (IQ4_XS) -> True; file_type=26 (IQ2_M) -> False
    gguf_iq4 = write_gguf_with_ftype(tmp_path / "hy41-flash-custom-a.gguf", "hy_v4_flash", file_type=30)
    gguf_iq2 = write_gguf_with_ftype(tmp_path / "hy41-flash-custom-b.gguf", "hy_v4_flash", file_type=26)
    assert cl.is_four_bit_or_wider_moe(gguf_iq4) is True
    assert cl.is_four_bit_or_wider_moe(gguf_iq2) is False

    # Opaque filename + missing file_type: falls back to >= 60 GiB expert bytes threshold
    gguf_no_ftype = write_gguf_with_ftype(tmp_path / "hy41-flash-custom-c.gguf", "hy_v4_flash", file_type=None)
    monkeypatch.setattr(cl, "read_gguf_expert_bytes", lambda _p: 80 * GIB)
    assert cl.is_four_bit_or_wider_moe(gguf_no_ftype) is True
    monkeypatch.setattr(cl, "read_gguf_expert_bytes", lambda _p: 45 * GIB)
    assert cl.is_four_bit_or_wider_moe(gguf_no_ftype) is False


# ---------------------------------------------------------------- Windows -lm mmap + --moe-cache-host-mib guard


@pytest.mark.parametrize("extra_kw", [
    {"disk_stream": True},
    {"preset": "low-ram"},
    {"pin_experts": True},
])
def test_windows_mmap_omits_host_tier_with_warning(extra_kw):
    p = plan(
        "Hy4.1-flash-Q4_K_M-00001-of-00002.gguf",
        os_name="windows",
        moe_cache_host_mib=12288,
        **extra_kw,
    )
    assert value(p, "-lm") == "mmap"
    assert "--moe-cache-host-mib" not in p.cmd
    assert any(
        n.startswith("[chonk] WARNING:") and "-lm mmap" in n and "37x" in n
        for n in p.notes
    )
    assert not any("dynamic host-RAM expert cache budget" in n for n in p.notes)


def test_windows_auto_forced_disk_stream_omits_host_tier(monkeypatch):
    # Reproduces live Windows catch: --preset auto auto-forces --disk-stream (-lm mmap)
    # when free host RAM is smaller than the model, colliding with --moe-cache-host-mib 12288.
    monkeypatch.setattr(cl, "model_file_bytes", lambda _m: 50 * GIB)
    monkeypatch.setattr(cl, "read_gguf_expert_bytes", lambda _m: None)
    p = plan(
        "NemoChonk-Nano-95B-Q8_0-MXFP4.gguf",
        os_name="windows",
        preset="auto",
        ram_gib=32,
        moe_cache_host_mib=12288,
    )
    assert value(p, "-lm") == "mmap"
    assert p.env.get("LLAMA_MOE_CACHE_WILLNEED") == "1"
    assert "--moe-cache-host-mib" not in p.cmd
    assert any(
        n.startswith("[chonk] WARNING:") and "-lm mmap" in n and "37x" in n
        for n in p.notes
    )


def test_windows_force_host_tier_override_keeps_flag_with_warning():
    p = plan(
        "Hy4.1-flash-Q4_K_M-00001-of-00002.gguf",
        os_name="windows",
        disk_stream=True,
        moe_cache_host_mib=12288,
        force_host_tier=True,
    )
    assert value(p, "-lm") == "mmap"
    assert value(p, "--moe-cache-host-mib") == "12288"
    assert any(
        n.startswith("[chonk] WARNING:") and "--force-host-tier" in n and "37x" in n
        for n in p.notes
    )


def test_windows_mmap_allows_zero_host_tier():
    p = plan(
        "Hy4.1-flash-Q4_K_M-00001-of-00002.gguf",
        os_name="windows",
        disk_stream=True,
        moe_cache_host_mib=0,
    )
    assert value(p, "-lm") == "mmap"
    assert value(p, "--moe-cache-host-mib") == "0"
    assert not any("37x" in n for n in p.notes)


def test_windows_with_nvme_direct_decode_allows_host_tier(monkeypatch):
    # Explicit --nvme-direct-decode on (with or without --disk-stream) passes --moe-cache-host-mib cleanly
    for extra in ({}, {"disk_stream": True}):
        p_direct = plan(
            "Hy4.1-flash-Q4_K_M-00001-of-00002.gguf",
            os_name="windows",
            nvme_direct_decode="on",
            moe_cache_host_mib=12288,
            **extra,
        )
        assert p_direct.env.get("CHONK_NVME_DIRECT_DECODE") == "1"
        assert value(p_direct, "--moe-cache-host-mib") == "12288"
        assert not any("37x" in n for n in p_direct.notes)

    # GLM-5.4 754B auto direct decode on Windows (64 GB RAM, 240 GiB model) passes --moe-cache-host-mib cleanly
    monkeypatch.setattr(cl, "model_file_bytes", lambda _m: 240 * GIB)
    p_glm = plan(
        "GLM-5.4-IQ1_M.gguf",
        os_name="windows",
        ram_gib=64,
        moe_cache_host_mib=24576,
    )
    assert value(p_glm, "-lm") == "auto"
    assert p_glm.env.get("CHONK_NVME_DIRECT_DECODE") == "1"
    assert value(p_glm, "--moe-cache-host-mib") == "24576"
    assert not any("37x" in n for n in p_glm.notes)


@pytest.mark.parametrize("extra_kw", [
    {"disk_stream": True},
    {"preset": "low-ram"},
    {"pin_experts": True},
    {},
])
def test_linux_allows_host_tier_without_interference(extra_kw):
    p = plan(
        "Hy4.1-flash-Q4_K_M-00001-of-00002.gguf",
        os_name="linux",
        moe_cache_host_mib=12288,
        **extra_kw,
    )
    assert value(p, "--moe-cache-host-mib") == "12288"
    assert not any("37x" in n for n in p.notes)


def test_windows_host_tier_guard_cli_roundtrip(capsys):
    # Default Windows --disk-stream + --moe-cache-host-mib -> omitted + warning
    rc1 = cl.main([
        "-m", "Hy4.1-flash-Q4_K_M-00001-of-00002.gguf",
        "--os", "windows",
        "--disk-stream",
        "--moe-cache-host-mib", "12288",
        "--dry-run", "--json", "--threads", "8",
    ])
    assert rc1 == 0
    out1 = capsys.readouterr()
    payload1 = json.loads(out1.out)
    assert "--moe-cache-host-mib" not in payload1["cmd"]
    assert "[chonk] WARNING:" in out1.err and "37x" in out1.err

    # With --nvme-direct-decode on -> passes through cleanly
    rc2 = cl.main([
        "-m", "Hy4.1-flash-Q4_K_M-00001-of-00002.gguf",
        "--os", "windows",
        "--disk-stream",
        "--nvme-direct-decode", "on",
        "--moe-cache-host-mib", "12288",
        "--dry-run", "--json", "--threads", "8",
    ])
    assert rc2 == 0
    out2 = capsys.readouterr()
    payload2 = json.loads(out2.out)
    assert payload2["cmd"][payload2["cmd"].index("--moe-cache-host-mib") + 1] == "12288"
    assert "37x" not in out2.err

    # With --force-host-tier -> kept with warning
    rc3 = cl.main([
        "-m", "Hy4.1-flash-Q4_K_M-00001-of-00002.gguf",
        "--os", "windows",
        "--disk-stream",
        "--moe-cache-host-mib", "12288",
        "--force-host-tier",
        "--dry-run", "--json", "--threads", "8",
    ])
    assert rc3 == 0
    out3 = capsys.readouterr()
    payload3 = json.loads(out3.out)
    assert payload3["cmd"][payload3["cmd"].index("--moe-cache-host-mib") + 1] == "12288"
    assert "[chonk] WARNING:" in out3.err and "--force-host-tier" in out3.err


# ---------------------------------------------------------------- 4-flow regression gate integration


def test_v241_4flow_regression_gate_self_test_subprocess():
    script = ROOT / "scripts" / "v241_4flow_regression_gate.py"
    assert script.is_file()
    proc = subprocess.run(
        [sys.executable, str(script), "--self-test"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "SELF-TEST RESULT: ALL PASS (8/8)" in proc.stdout


def test_v241_4flow_regression_gate_module_api():
    script = ROOT / "scripts" / "v241_4flow_regression_gate.py"
    spec = importlib.util.spec_from_file_location("v241_4flow_regression_gate", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    assert mod.run_self_test() == 0

    base = mod.normalize_receipt({
        "label": "base",
        "flows": {
            "cold_novel": 30.0,
            "long_ctx_decode": {"tps": 40.0, "pp_tps": 1200.0},
            "cpu_mmproj_vision": 25.0,
            "iterative_edit": 32.0,
        },
    }, role="baseline")
    cand_bad = mod.normalize_receipt({
        "label": "cand",
        "flows": {
            "cold_novel": 30.0,
            "p81k": {"tps": 38.48, "pp_tps": 1200.0},
            "cpu_mmproj_vision": 22.125,
            "iterative_edit": 32.0,
        },
    }, role="candidate")
    verdict = mod.evaluate_gate(base, cand_bad, max_regression_pct=3.0)
    assert verdict.verdict == "FAIL"
    assert set(verdict.failing_flows) == {"long_ctx_decode", "cpu_mmproj_vision"}

    # p64k alias is rejected and missing pp_tps fails closed
    assert "p64k" not in mod.FLOW_ALIASES["long_ctx_decode"]
    assert "p64k_p81k" not in mod.FLOW_ALIASES["long_ctx_decode"]
    assert "p64k_decode_tps" not in mod.FLOW_ALIASES["long_ctx_decode"]
    cand_no_pp = mod.normalize_receipt({
        "label": "cand_no_pp",
        "flows": {"cold_novel": 30.0, "long_ctx_decode": 40.0, "cpu_mmproj_vision": 25.0, "iterative_edit": 32.0},
    }, role="candidate")
    verdict_no_pp = mod.evaluate_gate(base, cand_no_pp, max_regression_pct=3.0)
    assert verdict_no_pp.verdict == "FAIL"
    assert verdict_no_pp.failing_flows == ("long_ctx_decode",)


# ---------------------------------------------------------------- v2.4.2 launcher & alias regressions


def test_v242_model_pack_aliases_glm54_and_nemo422b():
    packs = {p.alias: p for p in cl.MODEL_PACKS}
    assert packs["glm54"].repo == "V3sr/GLM-5.4-chonk-GGUF"
    assert packs["glm54"].default_quant == "IQ2_XS"
    assert packs["nemo422b"].repo == "V3sr/NemoChonk-Flash-422B-A24B-chonk-GGUF"
    assert packs["nemo422b"].default_quant == "IQ2_M"
    assert "glm54" in cl.COMMAND_HELP and "nemo422b" in cl.COMMAND_HELP


def test_v242_split_model_low_cache_warning_uses_total_shards(tmp_path):
    shard1 = tmp_path / "Hy4.1-flash-IQ2_M-Q6p-00001-of-00002.gguf"
    shard2 = tmp_path / "Hy4.1-flash-IQ2_M-Q6p-00002-of-00002.gguf"
    shard1.write_bytes(b"\0" * (2 * 1024 * 1024))
    shard2.write_bytes(b"\0" * (2 * 1024 * 1024))
    p = plan(str(shard1), gib=24)
    # 4 MiB total shards * 0.90 = 3.6 MiB -> cache_mib=0.5 triggers <25% warning;
    # if only shard1 (2 MiB) were read, 0.5 / 1.8 = 27.8% would wrongly suppress it.
    warnings = cl.collect_launch_warnings(p, model=shard1, cache_mib=0.5)
    assert any("covers only ~" in w for w in warnings)


def test_v242_hy41_chonk_fast_note_mentions_unverified_router():
    p = plan("Hy4.1-flash-IQ2_M-Q6p-00001-of-00002.gguf", gib=24, chonk_fast=True)
    assert any("CHONK_FAST_ALLOW_UNVERIFIED_ROUTER=1" in n for n in p.notes)
    p_nemo = plan("NemoChonk-Nano-95B-Q8_0-MXFP4.gguf", gib=24, chonk_fast=True)
    assert not any("CHONK_FAST_ALLOW_UNVERIFIED_ROUTER=1" in n for n in p_nemo.notes)


# ---------------------------------------------------------------- ASCII + LF hygiene


def test_v241_files_are_pure_ascii_and_lf():
    for rel in (
        "chonk_launch.py",
        "scripts/v241_4flow_regression_gate.py",
        "tests/test_v241_guards.py",
        ".gitattributes",
    ):
        raw = (ROOT / rel).read_bytes()
        assert raw.isascii(), f"non-ASCII byte in {rel}"
        assert b"\r" not in raw, f"CR byte found in {rel}"
