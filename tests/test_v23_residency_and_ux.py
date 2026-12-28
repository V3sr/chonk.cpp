"""v2.3 launcher: residency planner, model wiring, opt-in flags, -hf guard and client recipes."""

import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import chonk_launch as cl  # noqa: E402

MIB = 1024 * 1024
TIERS = {"8": 8192, "10": 10240, "12": 12288, "16": 16384, "24": 24576, "32": 32768, "48": 49152, "96": 98304}

# Header values of the released packs.
CASCADE = {
    "block_count": 52, "embedding_length": 2688, "context_length": 1048576,
    "attention.head_count": 32, "attention.key_length": 128, "attention.value_length": 128,
    "attention.head_count_kv": tuple(2 if i in (5, 12, 19, 26, 33, 42) else 0 for i in range(52)),
    "feed_forward_length": tuple(
        1856 if i in (1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51) else 0
        for i in range(52)),
    "ssm.conv_kernel": 4, "ssm.state_size": 128, "ssm.group_count": 8, "ssm.inner_size": 4096,
}
ORNITH = {
    "block_count": 41, "nextn_predict_layers": 1, "embedding_length": 2048, "context_length": 262144,
    "attention.head_count": 16, "attention.head_count_kv": 2, "attention.key_length": 256,
    "attention.value_length": 256, "full_attention_interval": 4,
    "ssm.conv_kernel": 4, "ssm.state_size": 128, "ssm.group_count": 16, "ssm.inner_size": 4096,
}
CASCADE_MIB = 17142  # 16.7 GiB
ORNITH_MIB = 27161  # Ornith Q5_K_M, 26.5 GiB


def _string(text):
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(path, arch, kv=None, tensors=None, name=None):
    """Write a small GGUF. ``tensors`` maps names to byte sizes."""
    items = [_string("general.architecture") + struct.pack("<I", 8) + _string(arch)]
    if name:
        items.append(_string("general.name") + struct.pack("<I", 8) + _string(name))
    # A vocabulary sits between the settings in real files, so the reader has to skip it.
    items.append(_string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 3) + b"".join(map(_string, ("a", "", "bcd"))))
    for key, val in (kv or {}).items():
        full = _string(key if key.startswith(("split.", "lilicorr.")) else f"{arch}.{key}")
        if isinstance(val, tuple):
            items.append(full + struct.pack(f"<IIQ{len(val)}I", 9, 4, len(val), *val))
        else:
            items.append(full + struct.pack("<II", 4, val))
    infos, offset = b"", 0
    for tensor, size in (tensors or {}).items():
        infos += _string(tensor) + struct.pack("<IQIQ", 1, size, 24, offset)
        offset += (size + 31) // 32 * 32
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors or {}), len(items)) + b"".join(items) + infos
    path.write_bytes(head.ljust((len(head) + 31) // 32 * 32, b"\0") + b"\0" * offset)
    return path


@pytest.fixture
def pack(tmp_path, monkeypatch):
    """Create a model file whose header claims the given weight size, without writing gigabytes."""
    layouts = {}
    real = cl.read_gguf_layout
    monkeypatch.setattr(cl, "read_gguf_layout", lambda path: layouts.get(Path(path).name) or real(path))

    def make(filename, arch, hparams, mib):
        path = write_gguf(tmp_path / filename, arch)
        kv = {f"{arch}.{key}": val for key, val in hparams.items()}
        layouts[filename] = cl.GgufLayout(arch, kv, (("blk.0.ffn_down_exps.weight", mib * MIB),))
        return path

    return make


@pytest.fixture
def cascade(pack):
    return pack("Cascade-3-30B-A3B.gguf", "nemotron_h_moe", CASCADE, CASCADE_MIB)


@pytest.fixture
def ornith(pack):
    return pack("Ornith-1.5-35B-A3B-Q5_K_M.gguf", "qwen35moe", ORNITH, ORNITH_MIB)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in (
        "CUDA_VISIBLE_DEVICES", "LLAMA_CHONK_CPU_COLD_MISS", "CHONK_A03_AVX512_COLD", "LLAMA_CHONK_CPU_COLD_Q8_1",
        "LLAMA_CHONK_CPU_COLD_ALLOW_APPROX", "LLAMA_ARG_MOE_CACHE_CPU_SHARE",
    ):
        monkeypatch.delenv(key, raising=False)


def plan(model, tier="24", os_name="linux", **kw):
    kw.setdefault("threads", 8)
    runner = lambda _cmd: f"Test GPU, 8.6, {TIERS[tier]}\n"  # noqa: E731
    return cl.create_launch_plan(bin_dir=Path("bin"), model=Path(model), os_override=os_name, smi_runner=runner, **kw)


def value(p, flag):
    return p.cmd[p.cmd.index(flag) + 1]


# ---------------------------------------------------------------- residency


@pytest.mark.parametrize("os_name", ("windows", "linux"))
@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize(("arch", "hparams", "mib", "resident_from"), [
    ("nemotron_h_moe", CASCADE, CASCADE_MIB, 24),
    ("qwen35moe", ORNITH, ORNITH_MIB, 32),
    ("nemotron_h_moe", CASCADE, 50913, 96),
])
def test_residency_matrix(pack, tier, os_name, arch, hparams, mib, resident_from):
    p = plan(pack("model.gguf", arch, hparams, mib), tier, os_name)
    r = p.residency

    assert r.resident == (int(tier) >= resident_from)
    assert p.profile.resident_vram == r.resident
    assert ("-cmoe" in p.cmd, "--moe-cache-fit" in p.cmd) == (not r.resident, not r.resident)
    usable = TIERS[tier] - p.profile.fitt_mib
    assert r.spare_mib == usable - (
        r.file_mib + r.kv_mib + r.index_mib + r.recurrent_mib + r.draft_mib + r.compute_mib)
    if r.resident:
        assert r.spare_mib >= 512
        assert "LLAMA_MOE_PREFILL_STREAM" not in p.env
        assert int(value(p, "-ub")) == r.ubatch


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("arch", ("nemochonk", "qwen35moe", "qwen4exp", "nemotron_h_moe", "deepseek2", "mixtral"))
def test_unusable_header_keeps_the_tier_table(tmp_path, tier, arch):
    p = plan(write_gguf(tmp_path / "model.gguf", arch), tier)
    assert p.residency is None
    assert ("-cmoe" in p.cmd) == (tier != "96")
    assert "residency" not in cl.plan_to_dict(p)


@pytest.mark.parametrize("option", [
    {"force_cmoe": True}, {"cache_mib": 4096}, {"disk_stream": True}, {"pin_experts": True}, {"ludicrous": True},
])
def test_cache_options_keep_the_cache_on_a_model_that_fits(cascade, option):
    p = plan(cascade, **option)
    assert "-cmoe" in p.cmd and not p.residency.resident
    assert next(iter(option)).replace("_", "-") in p.residency.reason


def test_force_cmoe_wins_on_96gb(cascade):
    assert "-cmoe" in plan(cascade, "96", force_cmoe=True).cmd


def test_ubatch_shrinks_and_context_never_does(ornith, cascade):
    default = plan(ornith, "32", ctx=32768)
    assert (default.residency.resident, value(default, "-ub"), value(default, "-c")) == (True, "2048", "32768")
    assert "lowered from 4096" in default.residency.reason

    # An explicit -ub is not changed, so the same model goes back to the cache.
    explicit = plan(ornith, "32", ctx=32768, ubatch=4096)
    assert (explicit.residency.resident, value(explicit, "-ub")) == (False, "4096")

    # Nothing fits here. The cached plan keeps the tier's own -ub and the user's -c.
    huge = plan(cascade, ctx=1048576)
    assert (huge.residency.resident, value(huge, "-c"), value(huge, "-ub")) == (False, "1048576", "512")


def test_context_state_matches_hand_calculation():
    layout = lambda arch, hp: cl.GgufLayout(arch, {f"{arch}.{k}": v for k, v in hp.items()}, ())  # noqa: E731
    # Cascade: 6 attention layers x 2 KV heads x 256 values. 23 state layers x 4 bytes x (3 x 6144 + 128 x 4096).
    assert cl.estimate_context_mib(layout("nemotron_h_moe", CASCADE), ctx=32768) == (102, 0, 48)
    # Without replay, every draft position keeps its own copy of the state.
    assert cl.estimate_context_mib(layout("nemotron_h_moe", CASCADE), ctx=32768, slots=2, snapshots=2)[2] == 286
    # Ornith: 10 of 40 layers have a KV cache, the MTP layer is not counted, and it needs no copies.
    ornith_state = cl.estimate_context_mib(layout("qwen35moe", ORNITH), ctx=32768, snapshots=2)
    assert ornith_state == (340, 0, 63)


def test_reader_sums_shards_without_the_host_table(tmp_path):
    first = tmp_path / "m-00001-of-00002.gguf"
    write_gguf(first, "qwen4exp", {"split.count": 2, "block_count": 2}, {"a": 64, "per_layer_token_embd.weight": 4096, "b": 96})
    assert cl.gpu_weight_bytes(first, cl.read_gguf_layout(first)) is None  # second shard is missing
    write_gguf(tmp_path / "m-00002-of-00002.gguf", "qwen4exp", None, {"c": 320})
    layout = cl.read_gguf_layout(first)
    assert layout.get("block_count") == 2
    assert cl.gpu_weight_bytes(first, layout) == 64 + 96 + 320


def test_draft_and_projector_count_against_the_budget(cascade, tmp_path):
    draft = write_gguf(tmp_path / "mtp-draft.gguf", "nemotron_h_moe")
    base = plan(cascade).residency
    with_draft = plan(cascade, draft=draft).residency
    assert with_draft.draft_mib > 0 and with_draft.spare_mib < base.spare_mib
    assert plan(cascade, mmproj=draft).residency.file_mib > base.file_mib
    assert plan(cascade, mmproj=draft, no_mmproj_offload=True).residency.file_mib == base.file_mib
    missing = plan(cascade, draft=tmp_path / "missing.gguf")
    assert not missing.residency.resident and "--draft file was not found" in missing.residency.reason


def test_reason_is_printed_and_exported(cascade, capsys):
    args = ["-m", str(cascade), "--dry-run", "--vram-tier", "24GB", "--threads", "8"]
    assert cl.main(args) == 0
    out = capsys.readouterr()
    assert "[chonk] residency: resident, all weights in VRAM" in out.err
    assert "residency" not in out.out  # stdout stays a command that can be pasted
    assert cl.main([*args, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["residency"]["resident"] is True


# ---------------------------------------------------------------- model wiring


def test_capability_rows_keep_model_settings_apart(ornith, tmp_path):
    p = plan(ornith, "24", compact_qsa=True)
    assert p.model_family == "qwen4-moe"  # reported as before
    assert "CHONK_QSA_COMPACT" not in p.env and "LLAMA_CHONK_WIDE_MXFP4" not in p.env
    qwen = plan(write_gguf(tmp_path / "Qwen4-35B-A3B.gguf", "qwen4exp"), compact_qsa=True)
    assert qwen.env["CHONK_QSA_COMPACT"] == "1"
    assert plan(write_gguf(tmp_path / "n.gguf", "nemochonk")).env["LLAMA_CHONK_WIDE_MXFP4"] == "1"


def test_dflash_header_sets_type_and_depth(tmp_path):
    target = write_gguf(tmp_path / "Qwen4-35B-A3B.gguf", "qwen4exp")
    draft = write_gguf(tmp_path / "draft.gguf", "dflash", {"block_size": 8})
    p = plan(target, draft=draft)
    assert (value(p, "--spec-type"), value(p, "--spec-draft-n-max")) == ("draft-dflash2", "7")
    assert p.env["CHONK_DFLASH2_BELLMAN"] == "1"
    assert value(plan(target, draft=draft, preset="auto"), "--spec-draft-n-max") == "7"
    assert value(plan(target, draft=draft, spec_depth=3), "--spec-draft-n-max") == "3"
    assert value(plan(target, draft=draft, n_parallel=2), "--spec-draft-n-max") == "2"
    explicit = plan(target, draft=draft, spec_type="draft-dflash")
    assert value(explicit, "--spec-type") == "draft-dflash" and "CHONK_DFLASH2_BELLMAN" not in explicit.env


@pytest.mark.parametrize(("kv", "tensors", "expected"), [
    ({}, {"selector_hidden.weight": 32}, "draft-dflash2"),
    ({}, {"markov_w1.weight": 32, "selector_hidden.weight": 32}, "draft-dspark"),
    ({"lilicorr.hidden_size": 64}, {"fc.weight": 32}, "draft-lilicorr"),
    ({}, {"fc.weight": 32}, "draft-dflash"),
])
def test_dflash_variants_get_the_type_the_engine_accepts(tmp_path, kv, tensors, expected):
    draft = write_gguf(tmp_path / "draft.gguf", "dflash", kv, tensors)
    assert cl.detect_dflash_header(cl.read_gguf_layout(draft)) == (expected, None)


def test_explicit_spec_type(tmp_path):
    target = write_gguf(tmp_path / "n.gguf", "nemochonk")
    draft = write_gguf(tmp_path / "mtp.gguf", "nemochonk")
    assert value(plan(target, draft=draft), "--spec-type") == "ngram-mod,draft-mtp"
    mtp = plan(target, draft=draft, spec_type="draft-mtp")
    assert value(mtp, "--spec-type") == "draft-mtp" and "LLAMA_SPEC_WIDE_VERIFY" not in mtp.env
    with pytest.raises(cl.LaunchConfigError, match="--spec-type requires --draft"):
        plan(target, spec_type="draft-mtp")
    for bad in ("suffix", "draft-mtp,nope"):
        with pytest.raises(cl.LaunchConfigError, match="unsupported --spec-type"):
            plan(target, draft=draft, spec_type=bad)


SUFFIX_VARS = {"CHONK_SUFFIX_EXTEND_MTP", "CHONK_MTP_ADAPTIVE_N", "CHONK_SUFFIX_ADAPTIVE_W"}


def test_suffix_anchor_is_gated(ornith, cascade, tmp_path):
    draft = write_gguf(tmp_path / "mtp.gguf", "qwen35moe")
    on = plan(ornith, draft=draft, suffix_anchor=True)
    assert {k: on.env.get(k) for k in SUFFIX_VARS} == dict.fromkeys(SUFFIX_VARS, "1")
    off = [
        plan(ornith, draft=draft),
        plan(ornith, draft=draft, suffix_anchor=True, n_parallel=2),
        plan(ornith, draft=draft, suffix_anchor=True, temp=0.7),
        plan(cascade, draft=draft, suffix_anchor=True),
    ]
    assert not any(SUFFIX_VARS & set(p.env) for p in off)
    assert all(any("--suffix-anchor" in n for n in p.notes) for p in off[1:])


def test_opt_in_flags_are_off_by_default_and_need_cuda(cascade):
    names = {"CHONK_PHASE_PURE_WAVES", "CHONK_HETERO_MOE", "CHONK_QSA_COMPACT"}
    default = plan(cascade)
    assert not names & set(default.env) and "-ctkidx" not in default.cmd
    p = plan(cascade, n_parallel=4, phase_pure_waves=True, hetero_moe=True, cache_type_k_idx="q8_0", force_cmoe=True)
    assert p.env["CHONK_PHASE_PURE_WAVES"] == p.env["CHONK_HETERO_MOE"] == "1"
    assert value(p, "-ctkidx") == "q8_0"
    assert names <= set(cl.PERF_ENV_VARS)  # inherited values cannot turn them on
    with pytest.raises(cl.LaunchConfigError, match="--hetero-moe needs --backend cuda"):
        plan(cascade, backend="vulkan", hetero_moe=True)


def test_sweep_opt_ins_stay_off_for_other_models(ornith):
    p = plan(ornith, blackwell_fp4_prefill=True, full_tail_sweep=True)
    assert not [k for k in p.env if "SM120A" in k or "FULL_TAIL" in k]
    assert any("only works with NemoChonk" in n for n in p.notes)


HETERO = {"CHONK_HETERO_MOE": "1", "LLAMA_CHONK_CPU_COLD_MISS": "1"}
HETERO_VARS = {*HETERO, "CHONK_A03_AVX512_COLD", "LLAMA_CHONK_CPU_COLD_Q8_1"}


@pytest.mark.parametrize(("user", "emitted", "inactive"), [
    ({}, {**HETERO, "CHONK_A03_AVX512_COLD": "1"}, False),
    ({"LLAMA_CHONK_CPU_COLD_MISS": "0"}, {**HETERO, "CHONK_A03_AVX512_COLD": "1"}, False),
    ({"LLAMA_CHONK_CPU_COLD_Q8_1": "0"}, {**HETERO, "CHONK_A03_AVX512_COLD": "1"}, False),
    # The user already chose a kernel, so the launcher does not add one.
    ({"LLAMA_CHONK_CPU_COLD_Q8_1": "1"}, HETERO, False),
    ({"CHONK_A03_AVX512_COLD": "1"}, HETERO, False),
    ({"CHONK_A03_AVX512_COLD": "0", "LLAMA_CHONK_CPU_COLD_Q8_1": "1"}, HETERO, False),
    ({"CHONK_A03_AVX512_COLD": "0", "LLAMA_CHONK_CPU_COLD_ALLOW_APPROX": "1"}, HETERO, False),
    ({"CHONK_A03_AVX512_COLD": "0"}, HETERO, True),
])
def test_hetero_moe_turns_on_the_cold_miss_path(ornith, monkeypatch, user, emitted, inactive):
    for key, val in user.items():
        monkeypatch.setenv(key, val)
    p = plan(ornith, hetero_moe=True)
    assert not p.profile.resident_vram
    assert {k: v for k, v in p.env.items() if k in HETERO_VARS} == emitted
    assert any("greedy output can differ" in n for n in p.notes)
    assert any("Unset it" in n for n in p.notes if n.startswith("warning")) is inactive

    # The engine turns HeteroMoE on only with a cold-miss request and one of the three kernels.
    child = cl._child_env(p)
    kernels = ("CHONK_A03_AVX512_COLD", "LLAMA_CHONK_CPU_COLD_Q8_1", "LLAMA_CHONK_CPU_COLD_ALLOW_APPROX")
    assert child["CHONK_HETERO_MOE"] == child["LLAMA_CHONK_CPU_COLD_MISS"] == "1"
    assert any(child.get(k) == "1" for k in kernels) is not inactive


def test_hetero_moe_is_inactive_on_a_resident_plan(cascade, ornith):
    p = plan(cascade, hetero_moe=True)
    assert p.profile.resident_vram and not HETERO_VARS & set(p.env)
    assert any(n.startswith("warning: --hetero-moe is inactive") and "--force-cmoe" in n for n in p.notes)
    cached = plan(cascade, hetero_moe=True, force_cmoe=True)
    assert HETERO.items() <= cached.env.items() and not any("is inactive" in n for n in cached.notes)
    assert not HETERO_VARS & set(plan(ornith).env)  # off by default


def test_hetero_moe_warns_about_a_cpu_share(ornith, tmp_path, monkeypatch):
    warned = lambda **kw: any("CPU_SHARE=0.25" in n for n in plan(ornith, hetero_moe=True, **kw).notes)  # noqa: E731
    assert not warned()
    monkeypatch.setenv("LLAMA_ARG_MOE_CACHE_CPU_SHARE", "0.25")
    assert warned()
    # The launcher already makes the share 0 for these launches.
    assert not warned(cache_mib=4096)
    assert not warned(draft=write_gguf(tmp_path / "mtp.gguf", "qwen35moe"))


def test_hetero_moe_gives_sparse_down_cpu_its_cold_path(tmp_path):
    model = write_gguf(tmp_path / "n.gguf", "nemochonk")
    needs_path = lambda **kw: any("cold-miss path, which is off" in n for n in plan(model, sparse_down="cpu", **kw).notes)  # noqa: E731
    assert needs_path() and not needs_path(hetero_moe=True)


def test_cache_only_options_say_so_on_a_resident_plan(cascade):
    p = plan(cascade, sparse_down="both", experimental_prefetch=True)
    assert p.profile.resident_vram and not [k for k in p.env if k.endswith("_SPARSE_DOWN")]
    for flag in ("--sparse-down both ignored", "--experimental-prefetch has no effect"):
        assert any(n.startswith("warning") and flag in n for n in p.notes)
    cached = plan(cascade, sparse_down="both", experimental_prefetch=True, force_cmoe=True)
    assert len([k for k in cached.env if k.endswith("_SPARSE_DOWN")]) == 2
    assert not any("resident in VRAM" in n for n in cached.notes)


def test_compact_qsa_stays_off_where_the_engine_drops_it(tmp_path):
    qwen = write_gguf(tmp_path / "Qwen4-35B-A3B.gguf", "qwen4exp")
    mmproj = write_gguf(tmp_path / "mmproj.gguf", "clip")
    for kw in ({"cache_type_k_idx": "auto"}, {"cache_type_k_idx": "f16"}):
        p = plan(qwen, compact_qsa=True, **kw)
        assert p.env["CHONK_QSA_COMPACT"] == "1" and value(p, "-ctkidx") == kw["cache_type_k_idx"]
    for kw, reason in (({"cache_type_k_idx": "q8_0"}, "-ctkidx q8_0"), ({"mmproj": mmproj}, "--mmproj")):
        p = plan(qwen, compact_qsa=True, **kw)
        assert "CHONK_QSA_COMPACT" not in p.env
        assert any(n.startswith("warning: --compact-qsa") and reason in n for n in p.notes)


def test_command_line_reaches_every_new_option(ornith, tmp_path, capsys):
    draft = write_gguf(tmp_path / "mtp.gguf", "qwen35moe")
    args = ["-m", str(ornith), "-md", str(draft), "--dry-run", "--json", "--vram-tier", "24GB", "--threads", "8"]
    assert cl.main([
        *args, "--spec-type", "draft-mtp", "--suffix-anchor", "--phase-pure-waves", "--hetero-moe", "--compact-qsa",
        "-ctkidx", "f16",
    ]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert SUFFIX_VARS | {"CHONK_PHASE_PURE_WAVES", "CHONK_HETERO_MOE"} <= set(payload["env"])
    assert payload["cmd"][payload["cmd"].index("-ctkidx") + 1] == "f16"


def test_np_64(cascade, capsys):
    p = plan(cascade, n_parallel=64, ctx=65536)
    assert value(p, "-np") == "64"
    assert any("1024 tokens of context for each slot" in n for n in p.notes)
    with pytest.raises(cl.LaunchConfigError, match="1..64"):
        plan(cascade, n_parallel=65, backend="vulkan")
    with pytest.raises(SystemExit) as exc:
        cl.main(["-m", str(cascade), "-np", "65", "--dry-run"])
    assert exc.value.code == 2 and "1..64, got 65" in capsys.readouterr().err


# ---------------------------------------------------------------- command line and recipes


@pytest.mark.parametrize("args", [["-hft", "secret-token"], ["-hftsecret-token"], ["--hf-token=secret-token"]])
def test_other_hf_flags_fail_with_instructions(args, capsys):
    with pytest.raises(SystemExit) as exc:
        cl.main(args)
    out = capsys.readouterr()
    assert exc.value.code == 2 and out.out == ""
    assert "hf download OWNER/REPO" in out.err and "chonk -m FILE.gguf --preset auto" in out.err
    assert "secret-token" not in out.err


@pytest.mark.skipif(sys.platform == "win32" or shutil.which("bash") is None, reason="needs a Linux shell")
def test_run_chonk_passes_hf_to_the_launcher():
    env = {**os.environ, "PYTHON_BIN": sys.executable}
    run = subprocess.run(
        ["bash", str(ROOT / "scripts/run_chonk.sh"), "--port", "8123", "-hf", "me/Pack:Q6_K", "--dry-run"],
        env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert "huggingface.co/me/Pack/" in run.stdout and "--port 8123" in run.stdout


def test_dry_run_says_that_it_assumed_a_gpu(cascade, capsys):
    assert cl.main(["-m", str(cascade), "--dry-run", "--threads", "8"]) == 0
    assert "Use --print-cmd" in capsys.readouterr().err
    assert cl.main(["-m", str(cascade), "--dry-run", "--threads", "8", "--vram-gib", "24"]) == 0
    assert "Use --print-cmd" not in capsys.readouterr().err


def test_claude_code_context_matches_the_server(cascade, capsys):
    client = ["--print-client-config", "claude-code", "--os", "linux"]
    assert cl.main([*client, "-c", "65536", "-np", "2"]) == 0
    assert "export CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768\n" in capsys.readouterr().out
    assert cl.main(client) == 0  # no number is made up when the context is not known
    out = capsys.readouterr().out
    assert "CLAUDE_CODE_MAX_CONTEXT_TOKENS=" not in out and "CLAUDE_CODE_MAX_CONTEXT_TOKENS to the server's -c" in out
    assert cl.main([*client, "-m", str(cascade), "--dry-run", "--vram-tier", "24GB", "--threads", "8"]) == 0
    assert "export CLAUDE_CODE_MAX_CONTEXT_TOKENS=16384\n" in capsys.readouterr().out


def test_openwebui_background_requests_are_off(capsys):
    assert cl.main(["--print-client-config", "openwebui", "--os", "windows"]) == 0
    printed, guide = capsys.readouterr().out, (ROOT / "docs/CLIENTS.md").read_text(encoding="utf-8")
    for feature in ("TITLE", "TAGS", "FOLLOW_UP", "AUTOCOMPLETE"):
        assert f"$env:ENABLE_{feature}_GENERATION = 'False'" in printed
        assert f"export ENABLE_{feature}_GENERATION=False" in guide


def test_docs_and_installers_give_commands_that_work():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    quickstart = readme.split("## Quickstart")[1].split("## Models", 1)[0]
    assert "--preset auto" in quickstart and "chonk doctor" in quickstart
    assert "chonk run nemochonk" in quickstart
    assert "curl.exe -i http://localhost:8080/health" in quickstart
    assert "curl -i http://localhost:8080/health" in quickstart
    assert "powershell -NoProfile -ExecutionPolicy Bypass -File install.ps1 -Version v2.6.0" in quickstart
    assert "bash install.sh --version v2.6.0" in quickstart
    for extension in ("sh", "ps1"):
        assert f"https://raw.githubusercontent.com/V3sr/chonk.cpp/v2.6.0/scripts/install.{extension}" in quickstart
    assert "](docs/V2_RELEASE_ROADMAP.md#manual-verification)" in quickstart
    guide = (ROOT / "docs/V2_RELEASE_ROADMAP.md").read_text(encoding="ascii")
    verification = guide.split("## Manual verification\n")[1].split("\n## ")[0]
    assert "sha256sum --check --ignore-missing SHA256SUMS.txt" in verification
    assert "ackend cuda" not in quickstart and "WSL2" in quickstart
    for script in ("install.sh", "install.ps1"):
        text = (ROOT / "scripts" / script).read_text(encoding="utf-8")
        assert "NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf" in text and "NemoChonk-Nano-95B-Q8_0" not in text
        assert not re.search(r'= ?"?(12|24)\.0', text)  # unknown VRAM is reported as unknown
        assert "nvidia-smi is missing or found no GPU" in text
