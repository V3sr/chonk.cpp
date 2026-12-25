"""First-class Hy4.1-flash (hy_v4_flash) and DFly2.1 (hy_v4_flash_dfly) launcher tests."""

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import chonk_launch as cl  # noqa: E402
from test_v23_residency_and_ux import value, write_gguf  # noqa: E402

GIB = 1024 ** 3
DIRECT = {"LLAMA_MOE_CACHE_DIRECT_IO": "1", "CHONK_NVME_DIRECT_DECODE": "1"}
NVME = ("CHONK_NVME_SLOT_MIB", "CHONK_NVME_QD", "CHONK_NVME_IOCP")

# Verified live silicon sizes for Hy4.1-flash (220B / 11.3B, 2-shard structure).
ENGRAM_BYTES = int(33.19 * GIB)
IQ2_M_SHARD1_BYTES = int(52.40 * GIB)
IQ2_M_EXPERT_BYTES = int(44.94 * GIB)
IQ2_M_DENSE_BYTES = IQ2_M_SHARD1_BYTES - IQ2_M_EXPERT_BYTES
IQ2_M_TOTAL_BYTES = IQ2_M_SHARD1_BYTES + ENGRAM_BYTES


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in (*cl.PERF_ENV_VARS, *cl.SPEC_ENV_VARS, *DIRECT, *NVME, "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(key, raising=False)


def plan(model, *, ram_gib=None, gib=24, cap="8.6", os_name="linux", **kw):
    kw.setdefault("smi_runner", lambda _cmd: f"NVIDIA GeForce RTX 3090, {cap}, {gib * 1024}")
    return cl.create_launch_plan(
        bin_dir=Path("bin"),
        model=Path(model),
        os_override=os_name,
        threads=8,
        available_ram_bytes=None if ram_gib is None else int(ram_gib * GIB),
        **kw,
    )


def env_of(p, keys):
    return {k: p.env[k] for k in keys if k in p.env}


@pytest.fixture
def hy41_pack(tmp_path, monkeypatch):
    """Create a 2-shard Hy4.1-flash GGUF pair with synthetic tensor and file sizes."""
    layouts = {}
    sizes = {}
    real_layout = cl.read_gguf_layout
    real_bytes = cl.model_file_bytes
    monkeypatch.setattr(cl, "read_gguf_layout", lambda p: layouts.get(Path(p)) or real_layout(p))
    monkeypatch.setattr(cl, "model_file_bytes", lambda m: sizes.get(Path(m)) if Path(m) in sizes else real_bytes(m))

    def make(
        stem="Hy4.1-flash-IQ2_M",
        *,
        shard1_bytes=IQ2_M_SHARD1_BYTES,
        expert_bytes=IQ2_M_EXPERT_BYTES,
        engram_bytes=ENGRAM_BYTES,
        with_tensors=True,
    ):
        shard1 = write_gguf(tmp_path / f"{stem}-00001-of-00002.gguf", "hy_v4_flash", name="Hy4.1-flash")
        shard2 = write_gguf(tmp_path / f"{stem}-00002-of-00002.gguf", "hy_v4_flash", name="Hy4.1-flash")
        sizes[shard1] = shard1_bytes + engram_bytes
        if with_tensors:
            dense = max(0, shard1_bytes - expert_bytes)
            s1_tensors = []
            if dense:
                s1_tensors.append(("blk.0.attn_q.weight", dense))
            if expert_bytes:
                s1_tensors.append(("blk.0.ffn_down_exps.weight", expert_bytes))
            layouts[shard1] = cl.GgufLayout("hy_v4_flash", {"general.architecture": "hy_v4_flash", "split.count": 2}, tuple(s1_tensors))
            layouts[shard2] = cl.GgufLayout(
                "hy_v4_flash",
                {"general.architecture": "hy_v4_flash", "split.count": 2},
                (("per_layer_token_embd.weight", engram_bytes),),
            )
        return shard1

    return make


# ---------------------------------------------------------------- detection


def test_hy41_header_and_filename_detection(tmp_path):
    by_arch_only = write_gguf(tmp_path / "model.gguf", "hy_v4_flash")
    by_name = write_gguf(tmp_path / "named.gguf", "hy_v4_flash", name="Hy4.1 Flash")
    by_file = write_gguf(tmp_path / "Hy4.1-flash-IQ2_M-00001-of-00002.gguf", "hy_v4_flash")
    missing = tmp_path / "missing" / "Hy4.1-flash-IQ2_M-00001-of-00002.gguf"

    for path in (by_arch_only, by_name, by_file, missing):
        assert cl.detect_model_family(path) == "generic"
        variant = cl.detect_model_variant(path)
        assert variant is not None and variant.name == "hy4.1-flash"
        assert variant.activation == "silu" and variant.large is True
        p = plan(path, preset="auto")
        assert (p.model_variant, p.model_family) == ("hy4.1-flash", "generic")

    # Readable header of another architecture wins over filename.
    wrong_arch = write_gguf(tmp_path / "Hy4.1-flash-IQ2_M.gguf", "llama")
    assert cl.detect_model_variant(wrong_arch) is None

    # A DFly2.1 drafter header must not be misidentified as the 220B target model.
    drafter = write_gguf(tmp_path / "Hy4.1-flash-DFly2.1.gguf", "hy_v4_flash_dfly")
    assert cl.detect_model_variant(drafter) is None

    # Explicit --model-family hy4.1-flash works.
    assert cl.detect_model_family("m.gguf", "hy4.1-flash") == "generic"
    assert cl.detect_model_variant("m.gguf", "hy4.1-flash").name == "hy4.1-flash"


@pytest.mark.parametrize(("filename", "expected"), [
    ("Hy4.1-flash-IQ2_M-00001-of-00002.gguf", "hy4.1-flash"),
    ("Hy4.1-Flash-Q4_K_M-00001-of-00002.gguf", "hy4.1-flash"),
    ("Hy-4.1-flash-IQ3_XS-BF16p.gguf", "hy4.1-flash"),
    ("hy_v4_flash-IQ2_M.gguf", "hy4.1-flash"),
    ("Hy4.10-flash.gguf", None),
    ("Hy4-1bit-flash.gguf", None),
    ("Hy4.1.gguf", None),
    ("SkyHy4.1-flash.gguf", None),
])
def test_hy41_filename_variants_and_near_misses(filename, expected):
    found = cl.detect_model_variant(filename)
    assert (found.name if found else None) == expected


def test_hy41_sparse_down_ignored_and_96gb_keeps_cache(tmp_path):
    model = write_gguf(tmp_path / "Hy4.1-flash-IQ2_M-00001-of-00002.gguf", "hy_v4_flash")
    p_sparse = plan(model, sparse_down="both")
    assert not [k for k in p_sparse.env if k.endswith("_SPARSE_DOWN")]
    assert any("SwiGLU" in n for n in p_sparse.notes)

    p96 = plan(model, gib=96, cap="12.0")
    assert not p96.profile.resident_vram and "-cmoe" in p96.cmd and "--moe-cache-fit" in p96.cmd


# ---------------------------------------------------------------- lazy Engram RAM sizing


@pytest.mark.parametrize("preset", (None, "auto", "quality"))
@pytest.mark.parametrize("ram_gib", (50, 54, 60, 64))
def test_iq2_m_keeps_lm_none_on_64gb_consumer_pc(hy41_pack, tmp_path, preset, ram_gib):
    model = hy41_pack()
    draft = write_gguf(tmp_path / "Hy4.1-flash-DFly2.1-Q8_0.gguf", "hy_v4_flash_dfly")
    assert cl.read_gguf_host_table_bytes(model) == ENGRAM_BYTES
    assert cl.read_gguf_expert_bytes(model) == IQ2_M_EXPERT_BYTES
    assert cl.hy_v4_flash_pinned_bytes(model) == IQ2_M_EXPERT_BYTES

    p = plan(model, draft=draft, ram_gib=ram_gib, preset=preset)
    assert value(p, "-lm") == "none"
    assert "-cmoe" in p.cmd and "--moe-cache-fit" in p.cmd
    assert not env_of(p, DIRECT)
    assert not {"LLAMA_MOE_CACHE_WILLNEED", "LLAMA_MOE_PIN_EXPERTS"} & set(p.env)
    assert any("excluding lazy Engram shard" in n for n in p.notes)
    # Real-launch host RAM check must not refuse IQ2_M on 50+ GiB free RAM.
    warn = cl.check_host_ram(p, model=model, draft=draft, available_bytes=int(ram_gib * GIB))
    if ram_gib >= 52:
        assert warn is None


@pytest.mark.parametrize(("stem", "shard1_gib", "expert_gib", "ram_gib", "load_mode", "direct"), [
    # IQ2_M (52.40 GiB shard 1, 44.94 GiB experts) across RAM tiers.
    ("Hy4.1-flash-IQ2_M", 52.40, 44.94, 50, "none", {}),
    ("Hy4.1-flash-IQ2_M", 52.40, 44.94, 48, "auto", {}),
    ("Hy4.1-flash-IQ2_M", 52.40, 44.94, 32, "auto", DIRECT),
    # IQ2_M-BF16p (61.07 GiB shard 1, 44.94 GiB experts): dense BF16p goes to VRAM.
    ("Hy4.1-flash-IQ2_M-BF16p", 61.07, 44.94, 52, "none", {}),
    # IQ3_XS-BF16p (69.00 GiB shard 1, ~56 GiB experts): needs -lm auto on 64 GB, -lm none on 96 GB.
    ("Hy4.1-flash-IQ3_XS-BF16p", 69.00, 56.00, 54, "auto", {}),
    ("Hy4.1-flash-IQ3_XS-BF16p", 69.00, 56.00, 84, "none", {}),
    # Q4_K_M (91.10 GiB shard 1, ~80 GiB experts): direct NVMe on 64 GB, -lm none on 128 GB.
    ("Hy4.1-flash-Q4_K_M", 91.10, 80.00, 54, "auto", DIRECT),
    ("Hy4.1-flash-Q4_K_M", 91.10, 80.00, 110, "none", {}),
])
def test_hy41_quant_memory_matrix(hy41_pack, stem, shard1_gib, expert_gib, ram_gib, load_mode, direct):
    model = hy41_pack(stem, shard1_bytes=int(shard1_gib * GIB), expert_bytes=int(expert_gib * GIB))
    p = plan(model, ram_gib=ram_gib, preset="auto")
    assert value(p, "-lm") == load_mode
    assert env_of(p, DIRECT) == direct
    if load_mode == "auto":
        assert cl.check_host_ram(p, model=model, available_bytes=int(ram_gib * GIB)) is None


def test_hy41_engram_fallback_without_expert_tensors(hy41_pack, tmp_path):
    # Case 1: per_layer_token_embd tensor present, no expert tensors -> subtracts exact Engram shard.
    m_table = hy41_pack("Hy4.1-flash-table", shard1_bytes=IQ2_M_SHARD1_BYTES, expert_bytes=0, engram_bytes=ENGRAM_BYTES)
    assert cl.hy_v4_flash_pinned_bytes(m_table) == IQ2_M_SHARD1_BYTES
    assert value(plan(m_table, ram_gib=64), "-lm") == "none"

    # Case 2: headerless / mocked total size (85.59 GiB) -> subtracts constant 33.19 GiB Engram size.
    m_notensors = hy41_pack("Hy4.1-flash-notensors", with_tensors=False)
    assert cl.hy_v4_flash_pinned_bytes(m_notensors) == IQ2_M_TOTAL_BYTES - cl.HY_V4_FLASH_ENGRAM_BYTES
    assert value(plan(m_notensors, ram_gib=64), "-lm") == "none"
    assert env_of(plan(m_notensors, ram_gib=32), DIRECT) == DIRECT

    # Case 3: only shard 1 exists on disk (no shard 2) -> never double-subtracts 33.19 GiB.
    only_s1 = tmp_path / "Hy4.1-flash-IQ2_M-00001-of-00002.gguf"
    only_s1.write_bytes(b"\0" * 1024)
    assert cl.hy_v4_flash_pinned_bytes(only_s1) == 1024


def test_hy41_explicit_ram_modes_and_dry_run(hy41_pack):
    model = hy41_pack()
    assert value(plan(model, ram_gib=None), "-lm") == "none"
    for kw in ({"disk_stream": True}, {"preset": "low-ram"}):
        p = plan(model, ram_gib=54, **kw)
        assert value(p, "-lm") == "mmap" and p.env["LLAMA_MOE_CACHE_WILLNEED"] == "1"
    p_pin = plan(model, ram_gib=54, pin_experts=True)
    assert value(p_pin, "-lm") == "mmap" and p_pin.env["LLAMA_MOE_PIN_EXPERTS"] == "1"
    p_off = plan(model, ram_gib=32, nvme_direct_decode="off")
    assert value(p_off, "-lm") == "auto" and env_of(p_off, DIRECT) == {"CHONK_NVME_DIRECT_DECODE": "0"}


# ---------------------------------------------------------------- DFly2.1 drafter


@pytest.mark.parametrize("preset", (None, "auto"))
def test_dfly21_auto_selected_by_header_or_filename(tmp_path, preset):
    target = write_gguf(tmp_path / "Hy4.1-flash-IQ2_M-00001-of-00002.gguf", "hy_v4_flash")
    by_header = write_gguf(tmp_path / "generic_drafter.gguf", "hy_v4_flash_dfly")
    by_names = (
        tmp_path / "Hy4.1-flash-DFly2.1-Q8_0.gguf",
        tmp_path / "dfly2-0.85B.gguf",
        tmp_path / "dfly-2.1-BF16.gguf",
        tmp_path / "Hy4.1-flash-dfly21.gguf",
    )
    for draft in (by_header, *by_names):
        assert cl.is_dfly21_draft(draft) is True
        assert cl.detect_draft_type(draft) == "draft-dfly21"
        p = plan(target, draft=draft, preset=preset, os_name="linux")
        assert value(p, "--spec-type") == "draft-dfly21"
        assert value(p, "--spec-draft-n-max") == "5"
        assert value(p, "-fitt") == str(3072 + cl.DFLY21_VRAM_HEADROOM_MIB)
        assert any("draft-dfly21: reserved +1229 MiB" in n for n in p.notes)


def test_dfly21_header_wins_over_filename_and_near_misses(tmp_path):
    not_dfly = write_gguf(tmp_path / "dfly2.1.gguf", "dflash")
    assert cl.is_dfly21_draft(not_dfly) is False
    assert cl.is_dfly21_draft(tmp_path / "dfly20.gguf") is False
    assert cl.is_dfly21_draft(tmp_path / "dflash2.gguf") is False


@pytest.mark.parametrize(("os_name", "base_fitt"), [("linux", 3072), ("windows", 3776)])
def test_dfly21_reserves_1_2_gib_vram_headroom_per_os(tmp_path, os_name, base_fitt):
    target = write_gguf(tmp_path / "Hy4.1-flash-IQ2_M-00001-of-00002.gguf", "hy_v4_flash")
    draft = write_gguf(tmp_path / "Hy4.1-flash-DFly2.1.gguf", "hy_v4_flash_dfly")
    base = plan(target, os_name=os_name)
    with_draft = plan(target, draft=draft, os_name=os_name)
    assert int(value(base, "-fitt")) == base_fitt
    assert int(value(with_draft, "-fitt")) == base_fitt + cl.DFLY21_VRAM_HEADROOM_MIB
    # Residency planner also floors DFly2.1 drafter VRAM at ~1.2 GiB.
    assert cl._draft_mib(draft, ctx=16384) >= cl.DFLY21_VRAM_HEADROOM_MIB


@pytest.mark.parametrize(("kw", "expected_depth", "clamped"), [
    ({}, "5", False),
    ({"spec_depth": 3}, "3", False),
    ({"spec_depth": 7}, "7", False),
    ({"spec_depth": 8}, "7", True),
    ({"spec_depth": 16}, "7", True),
    ({"n_parallel": 2}, "2", False),
    ({"n_parallel": 12}, "1", False),
])
def test_dfly21_depth_default_and_clamp(tmp_path, kw, expected_depth, clamped):
    target = write_gguf(tmp_path / "Hy4.1-flash-IQ2_M-00001-of-00002.gguf", "hy_v4_flash")
    draft = write_gguf(tmp_path / "Hy4.1-flash-DFly2.1.gguf", "hy_v4_flash_dfly")
    p = plan(target, draft=draft, **kw)
    assert value(p, "--spec-type") == "draft-dfly21"
    assert value(p, "--spec-draft-n-max") == expected_depth
    assert any("clamped --spec-draft-n-max" in n for n in p.notes) is clamped


def test_dfly21_explicit_spec_type_and_override(tmp_path):
    target = write_gguf(tmp_path / "Hy4.1-flash-IQ2_M-00001-of-00002.gguf", "hy_v4_flash")
    generic_draft = write_gguf(tmp_path / "custom.gguf", "llama")
    p_explicit = plan(target, draft=generic_draft, spec_type="draft-dfly21", spec_depth=10)
    assert value(p_explicit, "--spec-type") == "draft-dfly21"
    assert value(p_explicit, "--spec-draft-n-max") == "7"
    assert value(p_explicit, "-fitt") == str(3072 + cl.DFLY21_VRAM_HEADROOM_MIB)

    # User explicitly choosing draft-simple overrides DFly2.1 auto-selection.
    dfly_draft = write_gguf(tmp_path / "Hy4.1-flash-DFly2.1.gguf", "hy_v4_flash_dfly")
    p_override = plan(target, draft=dfly_draft, spec_type="draft-simple", spec_depth=4)
    assert value(p_override, "--spec-type") == "draft-simple"
    assert value(p_override, "--spec-draft-n-max") == "4"
    assert value(p_override, "-fitt") == "3072"


def test_hub_listing_skips_dfly_companion():
    files = [
        cl.HubFile("Hy4.1-flash-DFly2.1-Q8_0.gguf", 1, "0" * 64),
        cl.HubFile("Hy4.1-flash-IQ2_M-00001-of-00002.gguf", 1, "0" * 64),
        cl.HubFile("Hy4.1-flash-IQ2_M-00002-of-00002.gguf", 1, "0" * 64),
    ]
    selected, _ = cl._select_hub_files("V3sr/Hy4.1-flash-chonk-GGUF", "IQ2_M", files, split_ok=False)
    assert [f.name for f in selected] == [
        "Hy4.1-flash-IQ2_M-00001-of-00002.gguf",
        "Hy4.1-flash-IQ2_M-00002-of-00002.gguf",
    ]


# ---------------------------------------------------------------- CLI --print-cmd and hygiene


def test_cli_print_cmd_rtx3090_64gb(hy41_pack, tmp_path, monkeypatch, capsys):
    model = hy41_pack()
    draft = write_gguf(tmp_path / "Hy4.1-flash-DFly2.1-Q8_0.gguf", "hy_v4_flash_dfly")
    monkeypatch.setattr(cl, "read_mem_available_bytes", lambda: int(54 * GIB))
    rc = cl.main([
        "-m", str(model),
        "-md", str(draft),
        "--preset", "auto",
        "--vram-gib", "24",
        "--os", "linux",
        "--threads", "8",
        "--print-cmd",
        "--json",
    ])
    assert rc == 0
    out = capsys.readouterr()
    payload = json.loads(out.out)
    cmd = payload["cmd"]
    assert payload["model_variant"] == "hy4.1-flash"
    assert cmd[cmd.index("-lm") + 1] == "none"
    assert cmd[cmd.index("--spec-type") + 1] == "draft-dfly21"
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "5"
    assert cmd[cmd.index("-fitt") + 1] == str(3072 + cl.DFLY21_VRAM_HEADROOM_MIB)
    assert "CHONK_NVME_DIRECT_DECODE" not in payload["env"]
    assert "excluding lazy Engram shard" in out.err


def test_hy41_files_are_pure_ascii_and_lf():
    for rel in ("chonk_launch.py", "tests/test_hy_v4_flash.py"):
        raw = (ROOT / rel).read_bytes()
        assert raw.isascii(), f"non-ASCII byte in {rel}"
        assert b"\r" not in raw, f"CR byte found in {rel}"
