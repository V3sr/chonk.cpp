import hashlib
import io
import itertools
import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

import chonk_launch as cl
from test_v23_residency_and_ux import write_gguf


LING_REPO = "V3sr/Ling-3.3-flash-chonk-GGUF"
LING_SHARDS = [f"Ling-3.3-flash-IQ2_XS-Q6p-{i:05d}-of-00014.gguf" for i in range(1, 15)]
LING_DRAFT = "Ling-3.3-flash-dspark-Q4_K_M.gguf"
LING_SOURCE = "V3sr/Ling-3.3-flash-dspark-chonk-GGUF"
LING_REV = "6c9c4f97d8e694b4e2470ede1541695f27a9a2b3"
LING_DRAFT_SIZE = 3806780960
LING_DRAFT_SHA = "ec30e87346260e0c7ee26fd95eae20da6370d46346a68fcaf075c447b8ec7230"


def unexpected(*args, **kwargs):
    pytest.fail(f"unexpected side effect: {args!r}")


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for key in tuple(os.environ):
        if key.startswith(("CHONK_", "LLAMA_", "GGML_", "CUDA_", "HF_TOKEN")):
            monkeypatch.delenv(key)
    monkeypatch.setattr(cl, "_models_dir", lambda args: Path("models"))
    monkeypatch.setattr(cl.urllib.request, "urlopen", unexpected)
    monkeypatch.setattr(cl.subprocess, "run", unexpected)
    for name in ("_hub_listing", "_query_nvidia_smi", "_probe", "preflight_download"):
        monkeypatch.setattr(cl, name, unexpected)


def launch(capsys, argv, *, code=0, selected="llama"):
    assert cl.main(argv) == code
    out = capsys.readouterr()
    decisions = [line for line in out.err.splitlines() if line.startswith("[chonk] engine=")]
    assert len(decisions) == 1, out.err
    assert decisions[0].startswith(f"[chonk] engine={selected} ")
    return out, decisions[0]


def value(cmd, flag):
    assert cmd.count(flag) == 1
    return cmd[cmd.index(flag) + 1]


def test_release_engine_defaults():
    assert cl.NATIVE_QUALIFIED_TUPLES == ()
    assert cl.ENGINES == ("auto", "cuda-native", "llama")
    packs = {p.alias: p for p in cl.MODEL_PACKS}
    assert all(packs[name].auto_draft is False for name in ("ling33", "glm54", "nemo422b"))


@pytest.mark.parametrize("argv", [
    ["run", "ling33"], ["serve", "model.gguf"], ["-m", "model.gguf"], ["-hf", "org/model:Q4_K_M"],
])
def test_engine_before_or_after_command(argv):
    flags = ["--backend", "cuda", "--os", "linux", "-np", "2", "-c", "8192", "-t", "8"]
    before = cl.parse_args([*flags, "--engine=llama", *argv])
    after = cl.parse_args([*argv, "--engine", "llama", *flags])
    assert before == after
    assert (before.engine, before.backend, before.os_override) == ("llama", "cuda", "linux")
    assert (before.n_parallel, before.ctx, before.threads) == (2, 8192, 8)
    assert before.preset == (None if argv[0] == "-m" else "auto")


@pytest.mark.parametrize("engine", [None, "auto", "llama"])
def test_legacy_planning_digest(capsys, engine):
    aliases = ("nemochonk", "qwen4", "cascade3", "ornith15", "glm47flash", "hy41flash", "glm54", "nemo422b")
    records = []
    for alias, target, backend in itertools.product(aliases, ("linux", "windows"), ("cuda", "vulkan")):
        argv = ["run", alias, "--os", target, "--backend", backend, "--vram-gib", "24", "--threads", "8", "--dry-run", "--json"]
        if engine:
            argv.extend(["--engine", engine])
        out, line = launch(capsys, argv)
        assert f"requested={engine or 'auto'} backend={backend} reason=" in line
        p = json.loads(out.out)
        assert p["backend"] == backend and "llama-server" in p["cmd"][0]
        if engine:
            assert (p["engine_requested"], p["engine"]) == (engine, "llama")
        else:
            assert not {"engine", "engine_requested", "engine_reason"} & p.keys()
        keys = ("cmd", "env", "model_family", "profile", "rejected_knobs_off")
        records.append([alias, target, backend, {k: p[k] for k in keys}])
    assert len(records) == 32
    digest = hashlib.sha256(json.dumps(records, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "e73dbf1b287708628e5e94ddf3375041bbd331020308750f54f9a1922f69f48e"


@pytest.mark.parametrize("alias", [
    "ling33", "ling-3.3", "ling-3.3-flash", "ling33flash", "LING33:IQ2_XS", LING_REPO, f"https://huggingface.co/{LING_REPO}",
])
def test_ling_preview_without_draft(capsys, alias):
    out, line = launch(capsys, ["run", alias, "--dry-run", "--json"])
    assert "requested=auto backend=cuda reason=hub_compat" in line
    plan = json.loads(out.out)
    download = plan["download"]
    assert (download["repo"], download["quant"]) == (LING_REPO, "IQ2_XS")
    assert [f["name"] for f in download["files"]] == LING_SHARDS
    assert "unverified" in " ".join(download["notes"])
    assert Path(value(plan["cmd"], "-m")) == Path("models", LING_REPO, LING_SHARDS[0])
    assert "--spec-type" not in plan["cmd"] and "--spec-draft-model" not in plan["cmd"]


@pytest.mark.parametrize("alias, flags, name, source, revision, spec, depth", [
    ("ling33", [], LING_DRAFT, LING_SOURCE, LING_REV, "draft-dspark", "4"),
    ("glm54", ["--engine", "llama"], "GLM-5.4-DFlash2-Q4_K_M.gguf", "V3sr/GLM-5.4-DFlash2-chonk-GGUF",
     "28c03d0298a5db2a30f9bdc02c2954b77cfb7915", "draft-dflash2", "7"),
])
def test_forced_companion_preview(capsys, alias, flags, name, source, revision, spec, depth):
    out, line = launch(capsys, ["run", alias, *flags, "--force-draft", "--dry-run", "--json"])
    plan = json.loads(out.out)
    cmd = plan["cmd"]
    *targets, draft = plan["download"]["files"]
    assert (draft["name"], draft["repo"], draft["revision"]) == (name, source, revision)
    assert draft["url"] == f"https://huggingface.co/{source}/resolve/{revision}/{name}"
    assert Path(value(cmd, "--spec-draft-model")) == Path(draft["path"]) == Path("models", source, name)
    assert (value(cmd, "--spec-type"), value(cmd, "--spec-draft-n-max")) == (spec, depth)
    assert Path(value(cmd, "-m")) == Path(targets[0]["path"])
    if alias == "ling33":
        assert (draft["size"], draft["sha256"]) == (LING_DRAFT_SIZE, LING_DRAFT_SHA)
        assert [f["name"] for f in targets] == LING_SHARDS
        assert "requested=auto backend=cuda reason=hub_compat" in line
    else:
        assert (plan["engine"], plan["engine_requested"], plan["engine_reason"]) == ("llama", "llama", "forced_llama")
        assert "--swa-full" in cmd
        assert plan["env"]["CHONK_DFLASH2_BELLMAN"] == "1"


@pytest.mark.parametrize("alias, flags, quant, reason", [
    ("glm54", [], "IQ2_XS", "hub_compat"),
    ("nemo422b", ["--backend", "vulkan"], "IQ2_M", "vulkan_backend"),
])
def test_target_only_preview(capsys, alias, flags, quant, reason):
    out, line = launch(capsys, ["run", alias, *flags, "--dry-run", "--json"])
    plan = json.loads(out.out)
    assert f"backend={plan['backend']} reason={reason}" in line
    assert plan["download"]["quant"] == quant
    target, = plan["download"]["files"]
    assert quant in target["name"] and Path(value(plan["cmd"], "-m")) == Path(target["path"])
    assert not {"--spec-type", "--spec-draft-model", "--swa-full"} & set(plan["cmd"])


def test_serve_auto(capsys):
    out, line = launch(capsys, ["serve", "model.gguf", "--engine", "auto", "--dry-run"])
    assert "requested=auto backend=cuda reason=unverified_model" in line
    assert "llama-server" in out.out and "model.gguf" in out.out


DS_STEM = "DeepSeek-V4.1-Flash-1214"
DS_REPO = f"V3sr/{DS_STEM}-chonk-GGUF"
DS_REV = "9fb192567de47aa12c0325b98b49d44901d41903"
DS_SHARDS = [f"{DS_STEM}-IQ2_XS-Q6p-{i:05d}-of-00004.gguf" for i in range(1, 5)]
DS_TABLE = f"{DS_STEM}-engram-Q8_0.gguf"
DS_DRAFT = f"{DS_STEM}-DSpark-Q4_K_M.gguf"


@pytest.mark.parametrize("alias", [
    "deepseek41", "deepseek-v4.1", "deepseek-v4.1-flash", "deepseek41flash", "deepseekv41flash",
    "deepseekv41", "deepseek41:IQ2_XS", "deepseek41:IQ2_XS-Q6p", DS_REPO, f"{DS_REPO}:IQ2_XS-Q6p",
])
@pytest.mark.parametrize("system", ["windows", "linux"])
def test_deepseek_pack(capsys, alias, system):
    out, line = launch(capsys, ["run", alias, "--os", system, "--dry-run", "--json",
                                "--ram-gib", "512", "--sm", "120", "--vram-gib", "32"])
    assert "reason=hub_compat" in line
    data = json.loads(out.out)
    dl, cmd = data["download"], data["cmd"]
    assert dl["repo"] == DS_REPO and dl["quant"] == "IQ2_XS" and dl["host_table_lazy"]
    assert [f["name"] for f in dl["files"]] == DS_SHARDS + [DS_TABLE]
    assert [f["size"] for f in dl["files"]] == [43873019456, 43738638688, 44970688288, 42660027360, 208902736768]
    for f in dl["files"]:
        assert f["revision"] == DS_REV and len(f["sha256"]) == 64
        assert f["url"] == f"https://huggingface.co/{DS_REPO}/resolve/{DS_REV}/{f['name']}"
    assert value(cmd, "-m").endswith(DS_SHARDS[0])
    assert value(cmd, "--ple").endswith(DS_TABLE)
    assert value(cmd, "--lazy-mode") == "on" and value(cmd, "-lm") == "mmap"
    assert not {"-ot", "-md", "--spec-draft-model", "--spec-type", "--mmproj"} & set(cmd)
    assert "CHONK_QWEN4_HOST_PLE" not in out.out
    assert "RAM-resident" not in out.out and "disk-backed" in out.out


def test_deepseek_draft_and_local_overrides(capsys):
    argv = ["run", "deepseek41", "--force-draft", "--dry-run", "--json"]
    data = json.loads(launch(capsys, argv)[0].out)
    cmd, files = data["cmd"], data["download"]["files"]
    assert [f["name"] for f in files] == DS_SHARDS + [DS_TABLE, DS_DRAFT]
    assert files[-1]["revision"] == DS_REV and files[-1]["size"] == 8153296032
    assert value(cmd, "-md").endswith(DS_DRAFT) and value(cmd, "--spec-type") == "draft-dspark"
    assert "--spec-draft-model" not in cmd
    data = json.loads(launch(capsys, argv + ["-md", "local.gguf", "--mmproj", "vision.gguf"])[0].out)
    assert len(data["download"]["files"]) == 5
    assert value(data["cmd"], "--spec-draft-model") == "local.gguf"
    assert value(data["cmd"], "--mmproj") == "vision.gguf"


def test_deepseek_manifest_and_docs():
    args = cl.parse_args(["run", "deepseek41", "--dry-run", "--force-draft"])
    hub = cl.resolve_hub_model(args.hub_spec, args, offline=True)
    guide = (Path(cl.__file__).parent / "docs/models/deepseek41.md").read_text(encoding="ascii")
    assert DS_REV in guide
    for f in hub.all_files():
        assert f"| `{f.name}` | {f.size:,} | `{f.sha256}` |" in guide
    assert [f.sha256 for f in hub.all_files()] == [
        "6ed8a8fd765b475dd26b9d970046cba9b508237a43de5b28d40c597c1e0261ee",
        "8685f61bb9d07416c3daaecdaa5fed8f49f98c92076b3bf24cb3fa99459e1c4a",
        "ac7a5411697405a033972c845d489c8fcc302c018b00b2907acdfb8e9934081e",
        "f9445f20cde9e2d56280fa1daf2ea75e3a3d26ed8c5574f829734792b884c0f9",
        "a74221a41a6b48e4e474c3c414f2faaa2afdbd68e023a257803bd0b3e76d940c",
        "9c58fa97d7659ae01d073c628a41d735b5785fba330bc3bd1fd59a351369369b",
    ]


def test_deepseek_wrong_revision(monkeypatch):
    pack = cl._pack_aliases()["deepseek41"]
    first, *rest = pack.pinned_listing
    broken = replace(pack, pinned_listing=(replace(first, revision="a" * 40), *rest))
    monkeypatch.setattr(cl, "MODEL_PACKS", (broken,))
    args = cl.parse_args(["run", "deepseek41"])
    with pytest.raises(cl.LaunchConfigError, match="revision"):
        cl.resolve_hub_model(args.hub_spec, args, offline=False)


def test_deepseek_resume_and_hash(monkeypatch):
    args = cl.parse_args(["run", "deepseek41", "--dry-run"])
    hub = cl.resolve_hub_model("deepseek41", args, offline=True)
    table = replace(hub.host_table, size=6, sha256=hashlib.sha256(b"abcdef").hexdigest())
    hub = replace(hub, files=(), host_table=table)
    hub.folder.mkdir(parents=True)
    path = hub.path(table)
    partial = cl._part_path(path)
    partial.write_bytes(b"abc")

    def resume(req, timeout):
        assert req.get_header("Range") == "bytes=3-"
        assert req.full_url == f"https://huggingface.co/{DS_REPO}/resolve/{DS_REV}/{DS_TABLE}"
        response = io.BytesIO(b"def")
        response.status = 206
        return response

    monkeypatch.setattr(cl.urllib.request, "urlopen", resume)
    cl.download_hub_model(hub)
    assert path.read_bytes() == b"abcdef" and not partial.exists()
    path.write_bytes(b"broken")
    with pytest.raises(cl.LaunchConfigError, match="SHA-256 mismatch"):
        cl.download_hub_model(replace(hub, host_table=replace(table, revision="a" * 40)))


@pytest.mark.parametrize("dry", [[], ["--dry-run"]])
@pytest.mark.parametrize("argv, reason", [
    (["run", "ling33"], "local_gguf_required"),
    (["-hf", "org/model:Q4_K_M"], "local_gguf_required"),
    (["-m", "model.gguf", "--backend", "vulkan"], "native_requires_cuda"),
    (["-m", "model.gguf"], "unverified_model"),
    (["-m", "renamed.gguf"], "moe_unsupported"),
    (["-m", "muse-glimmer.gguf"], "unverified_model"),
    (["-m", "dense.gguf", "-c", "8192"], None),
])
def test_native_fails_before_side_effects(monkeypatch, capsys, argv, reason, dry):
    write_gguf(Path("renamed.gguf"), "bailingmoe3")
    write_gguf(Path("dense.gguf"), "muse-glimmer", tensors={"output.weight": 32})
    Path("muse-glimmer.gguf").write_bytes(b"GGUF")
    for name in ("detect_gpu", "_query_native_gpu_facts", "resolve_hub_model", "download_hub_model"):
        monkeypatch.setattr(cl, name, unexpected)
    out, line = launch(capsys, [*argv, "--engine", "cuda-native", *dry], code=2, selected="none")
    reason = reason or ("dry_run_unverified" if dry else "no_verified_tuple")
    assert "requested=cuda-native" in line and line.endswith(f"reason={reason}")
    assert not out.out and "error:" in out.err and not Path("models").exists()


@pytest.mark.parametrize("flags, error", [
    (["--engine", "llama", "--engine", "cuda-native"], "conflicting --engine"),
    (["--engine=invalid"], "invalid choice"),
])
def test_engine_parse_errors(monkeypatch, capsys, flags, error):
    for name in ("detect_gpu", "_query_native_gpu_facts", "resolve_hub_model", "download_hub_model"):
        monkeypatch.setattr(cl, name, unexpected)
    with pytest.raises(SystemExit) as exc:
        cl.main(["run", "ling33", *flags])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert error in err and "[chonk] engine=" not in err


@pytest.mark.parametrize("companion", [
    "Ling-dspark", "Ling-dflash", "Ling-dflash2", "Ling-dflash-2", "mtp-Ling", "mmproj", "adapters/Ling",
])
def test_sorted_ling_shards_exclude_companions(companion):
    listing = [cl.HubFile(name) for name in reversed(LING_SHARDS)]
    listing.append(cl.HubFile(f"{companion}-IQ2_XS.gguf"))
    files, quant = cl._select_hub_files(LING_REPO, "IQ2_XS", listing, split_ok=False)
    assert quant == "IQ2_XS" and [f.name for f in files] == LING_SHARDS


@pytest.mark.parametrize("stems, error", [
    (["A-00001-of-00002", "A-00001-of-00002"], "duplicate shard"),
    (["A-00001-of-00003", "A-00003-of-00003"], "only 2 of 3"),
    (["A-00000-of-00002", "A-00002-of-00002"], "out-of-range"),
    (["A-00001-of-00002", "A-00003-of-00002"], "out-of-range"),
    (["A-00001-of-00002", "B-00002-of-00002"], "more than one file"),
    (["A-00001-of-00002", "A-00002-of-00003"], "inconsistent shard totals"),
    (["A-00001-of-00002", "A-00002-of-00002", "A"], "mixes split and unsplit"),
])
def test_reject_malformed_splits(stems, error):
    files = [cl.HubFile(f"IQ2_XS-{stem}.gguf") for stem in stems]
    with pytest.raises(cl.LaunchConfigError, match=error):
        cl._select_hub_files(LING_REPO, "IQ2_XS", files, split_ok=False)


@pytest.mark.parametrize("error", ["not found", "size mismatch", "SHA-256 mismatch"])
def test_pinned_companion_preflight(monkeypatch, capsys, error):
    draft = next(p.draft for p in cl.MODEL_PACKS if p.alias == "ling33")
    bad = {"not found": [], "size mismatch": [replace(draft, size=1)],
           "SHA-256 mismatch": [replace(draft, sha256="0" * 64)]}

    def listing(repo, *, revision="main"):
        if repo == LING_REPO:
            return [cl.HubFile(name) for name in LING_SHARDS]
        assert (repo, revision) == (LING_SOURCE, LING_REV)
        return bad[error]

    monkeypatch.setattr(cl, "_hub_listing", listing)
    monkeypatch.setattr(cl, "download_hub_model", unexpected)
    out, _ = launch(capsys, ["run", "ling33", "--force-draft"], code=2)
    assert error in out.err and LING_DRAFT in out.err and not Path("models").exists()


@pytest.mark.parametrize("tool", ["hf", "urllib", "hf-failed"])
def test_pinned_companion_download(monkeypatch, tmp_path, tool):
    body = b"tiny draft"
    draft = cl.HubFile(LING_DRAFT, len(body), hashlib.sha256(body).hexdigest(), source_repo=LING_SOURCE, revision=LING_REV)
    target = cl.HubFile("target.gguf")
    hub = cl.HubModel(LING_REPO, "IQ2_XS", tmp_path / LING_REPO, (target,), draft=draft, models_root=tmp_path)
    hub.folder.mkdir(parents=True)
    hub.path(target).write_bytes(b"target")
    folder = tmp_path / LING_SOURCE
    staging = folder / ".incoming"
    monkeypatch.setattr(cl.shutil, "which", lambda name: "hf" if name == "hf" and tool != "urllib" else None)

    def download(cmd, **kwargs):
        assert cmd == ["hf", "download", LING_SOURCE, LING_DRAFT, "--revision", LING_REV, "--local-dir", str(staging)]
        if tool == "hf":
            staging.mkdir(parents=True, exist_ok=True)
            (staging / LING_DRAFT).write_bytes(body)
        return subprocess.CompletedProcess(cmd, int(tool != "hf"))

    run = Mock(side_effect=download)
    response = io.BytesIO(body)
    response.status = 200
    urlopen = Mock(return_value=response)
    monkeypatch.setattr(cl.subprocess, "run", run)
    monkeypatch.setattr(cl.urllib.request, "urlopen", urlopen)
    cl.download_hub_model(hub)
    assert run.call_count == int(tool != "urllib")
    assert urlopen.call_count == int(tool != "hf")
    if urlopen.called:
        assert urlopen.call_args.args[0].full_url == f"https://huggingface.co/{LING_SOURCE}/resolve/{LING_REV}/{LING_DRAFT}"
    assert (folder / LING_DRAFT).read_bytes() == body
    assert not (hub.folder / LING_DRAFT).exists()


@pytest.mark.parametrize("mask, index, device", [("GPU-test", None, "GPU-test"), ("0,1", 2, "2")])
def test_native_probe_uses_selected_device(monkeypatch, mask, index, device):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    probe = Mock(return_value="Test GPU, 8.9, 24576, 22000, 570.12, GPU-test")
    facts, reason = cl._query_native_gpu_facts(index, smi_runner=probe)
    assert reason == "ok" and facts.uuid == "GPU-test"
    probe.assert_called_once()
    assert f"--id={device}" in probe.call_args.args[0]


@pytest.mark.parametrize("mask, reason", [("", "no_visible_gpu"), ("0,1", "ambiguous_gpu_mask")])
def test_native_probe_rejects_invalid_masks(monkeypatch, mask, reason):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    assert cl._query_native_gpu_facts(None, smi_runner=unexpected) == (None, reason)


@pytest.fixture
def native(tmp_path, monkeypatch):
    model = write_gguf(tmp_path / "dense model.gguf", "muse-glimmer", tensors={"output.weight": 32})
    bundle = tmp_path / "native bundle"
    (bundle / "bin").mkdir(parents=True)
    manifest = {
        "schema_version": 1, "artifact_id": "test-native", "service_abi": "test-v1",
        "os": cl.detect_os(), "arch": "x86_64", "quant_signature": "test-quant",
        "service_relpath": "service.py", "python_relpath": "bin/python", "bin_relpath": "bin",
    }
    files = {}
    for name in ("service.py", "bin/python", "bin/runtime"):
        data = name.encode()
        (bundle / name).write_bytes(data)
        files[name] = hashlib.sha256(data).hexdigest()
    manifest["files"] = files
    data = json.dumps(manifest).encode()
    (bundle / "manifest.json").write_bytes(data)
    row = cl.NativeTuple(
        artifact_id="test-native", qualification_id="test-only", manifest_sha256=hashlib.sha256(data).hexdigest(),
        service_abi="test-v1", service_relpath="service.py", python_relpath="bin/python", bin_relpath="bin",
        required_files=tuple(files.items()), model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        model_name="test-dense", architecture="muse-glimmer", quant_signature="test-quant",
        os_name=cl.detect_os(), arch="x86_64", gpu_sku="Test GPU", sm_arch="sm_89",
        min_driver=(550,), max_driver=(600,), min_vram_mib=24000, min_free_vram_mib=18000, ctx_per_slot=8192, slots=1,
    )
    facts = cl.NativeGpuFacts("Test GPU", 24576, 22000, "8.9", "sm_89", "570.12", "GPU-test", row.os_name, row.arch)
    monkeypatch.setattr(cl, "NATIVE_QUALIFIED_TUPLES", (row,))
    monkeypatch.setenv("CHONK_NATIVE_DIR", str(bundle))
    monkeypatch.setattr(cl, "_query_native_gpu_facts", lambda *a, **kw: (facts, "ok"))
    return model, bundle, row, facts


@pytest.mark.parametrize("engine, reason", [("auto", "verified_tuple"), ("cuda-native", "forced_verified")])
def test_verified_native_plan(native, monkeypatch, capsys, engine, reason):
    model, bundle, row, facts = native
    argv = ["-m", str(model), "-c", "8192", "--engine", engine]
    args = cl.parse_args(argv)
    decision = cl.select_engine(args)
    assert decision == cl.EngineDecision(engine, "cuda-native", reason, "test-native")
    plan = cl.build_native_plan(args, decision, tuple_row=row, bundle_dir=bundle, gpu_facts=facts)
    assert isinstance(plan, cl.NativePlan)
    assert (plan.slots, plan.ctx_per_slot, plan.device_uuid) == (1, 8192, "GPU-test")
    assert plan.cmd == [
        str(bundle / "bin/python"), "-B", str(bundle / "service.py"), "-m", str(model),
        "--bin-dir", str(bundle / "bin"), "--host", "127.0.0.1", "--port", "8080", "--slots", "1",
        "--ctx", "8192", "--preset", "lossless", "--no-draft", "--attn-zenmargin", "off", "--model-name", "test-dense",
    ]
    assert plan.env == {"CUDA_VISIBLE_DEVICES": "GPU-test"}
    for key in ("LLAMA_DRAFT", "GGML_LOG", "CHONK_DRAFT", "GLIMMER_HOME", "HF_TOKEN", "OPENAI_API_KEY",
                "HUGGING_FACE_TOKEN", "HUGGINGFACE_TOKEN", "ANTHROPIC_API_KEY", "PYTHONPATH", "UNRELATED"):
        monkeypatch.setenv(key, "forbidden")
    child = cl.native_child_env(plan)
    assert child == {k: os.environ[k] for k in cl.NATIVE_ENV_ALLOWLIST if k in os.environ} | plan.env
    assert "forbidden" not in child.values() and child["PATH"] == os.environ["PATH"]
    cl.validate_native_plan(plan)
    with pytest.raises(cl.LaunchConfigError, match="loopback"):
        cl.validate_native_plan(replace(plan, cmd=["0.0.0.0" if x == "127.0.0.1" else x for x in plan.cmd]))
    for flag in ("--spec-type", "-ngl", "-cmoe"):
        with pytest.raises(cl.LaunchConfigError, match="forbidden llama flag"):
            cl.validate_native_plan(replace(plan, cmd=[*plan.cmd, flag]))
    invalid = replace(plan, env={**plan.env, "LLAMA_DRAFT": "1"})
    for check in (cl.native_child_env, cl.validate_native_plan):
        with pytest.raises(cl.LaunchConfigError, match="forbidden environment"):
            check(invalid)
    run = Mock(return_value=subprocess.CompletedProcess(plan.cmd, 17))
    monkeypatch.setattr(cl.subprocess, "run", run)
    _, line = launch(capsys, argv, code=17, selected="cuda-native")
    assert f"reason={reason} artifact=test-native" in line
    run.assert_called_once_with(plan.cmd, env=child, check=False)


@pytest.mark.parametrize("change, reason", [
    ({"name": "Other GPU"}, "unsupported_gpu"),
    ({"sm_arch": "sm_86"}, "unsupported_sm"),
    ({"driver": "549.99"}, "unsupported_driver"),
    ({"driver": "601.0"}, "unsupported_driver"),
    ({"vram_mib": 23000}, "insufficient_vram"),
    ({"free_vram_mib": 17000}, "insufficient_free_vram"),
    ({"os_name": "other"}, "unsupported_os"),
    ({"arch": "arm64"}, "unsupported_arch"),
])
def test_native_device_mismatch(native, change, reason):
    model, _, _, facts = native
    for engine, selected in (("auto", "llama"), ("cuda-native", None)):
        args = cl.parse_args(["-m", str(model), "-c", "8192", "--engine", engine])
        assert cl.select_engine(args, gpu_facts=replace(facts, **change)) == cl.EngineDecision(engine, selected, reason)


@pytest.mark.parametrize("flags", [
    ["--host", "0.0.0.0"], ["--vram-gib", "24"], ["--force-draft"], ["--threads", "8"], ["-np", "2"],
])
def test_native_unsupported_options(native, flags, monkeypatch, capsys):
    model, _, _, _ = native
    monkeypatch.setattr(cl, "_query_native_gpu_facts", unexpected)
    _, line = launch(capsys, ["-m", str(model), "-c", "8192", "--engine=cuda-native", *flags], code=2, selected="none")
    assert line.endswith("reason=unsupported_options")


@pytest.mark.parametrize("kv, tensor", [
    ({"expert_count": 8}, "output.weight"),
    ({}, "blk.0.ffn_down_exps.weight"),
])
def test_moe_rejected_even_with_matching_digest(native, monkeypatch, kv, tensor):
    model, _, row, _ = native
    write_gguf(model, "muse-glimmer", kv=kv, tensors={tensor: 32})
    row = replace(row, model_sha256=hashlib.sha256(model.read_bytes()).hexdigest())
    monkeypatch.setattr(cl, "NATIVE_QUALIFIED_TUPLES", (row,))
    monkeypatch.setattr(cl, "_query_native_gpu_facts", unexpected)
    for engine, selected, reason in (("auto", "llama", "moe_model"), ("cuda-native", None, "moe_unsupported")):
        args = cl.parse_args(["-m", str(model), "-c", "8192", "--engine", engine])
        assert cl.select_engine(args) == cl.EngineDecision(engine, selected, reason)


@pytest.mark.parametrize("file, reason", [
    ("manifest.json", "artifact_invalid"), ("bin/runtime", "artifact_invalid"), ("dense model.gguf", "source_sha256_mismatch"),
])
def test_native_digest_mismatch(native, file, reason):
    model, bundle, _, _ = native
    path = model if file == model.name else bundle / file
    path.write_bytes(path.read_bytes() + b" ")
    for engine, selected, expected in (("auto", "llama", reason), ("cuda-native", None, reason), ("llama", "llama", "forced_llama")):
        args = cl.parse_args(["-m", str(model), "-c", "8192", "--engine", engine])
        assert cl.select_engine(args) == cl.EngineDecision(engine, selected, expected)


def test_native_doctor(native, monkeypatch, capsys):
    _, bundle, row, _ = native
    (bundle / "bin" / ("llama-server.exe" if row.os_name == "windows" else "llama-server")).touch()
    monkeypatch.setattr(cl, "_has_vulkan_loader", lambda os_name: True)
    monkeypatch.setattr(cl, "_free_disk", lambda path: 512 * cl.GIB)
    monkeypatch.setattr(cl, "read_mem_available_bytes", lambda: 512 * cl.GIB)
    monkeypatch.setattr(cl, "_query_native_gpu_facts", unexpected)
    monkeypatch.setattr(cl, "_probe", lambda cmd: "Test GPU, 8.9, 24576, 570.12")
    argv = ["doctor", "--engine", "cuda-native", "--bin-dir", str(bundle / "bin")]
    assert cl.main(argv) == 0
    assert "verified bundle test-native" in capsys.readouterr().out
    manifest = bundle / "manifest.json"
    data = json.loads(manifest.read_bytes())
    data["files"]["bin/python"] = "0" * 64
    manifest.write_bytes(json.dumps(data).encode())
    assert cl.main(argv) == 1
    assert "manifest.json SHA-256 mismatch" in capsys.readouterr().out
    monkeypatch.setattr(cl, "_probe", unexpected)
    assert cl.main([*argv, "--backend", "vulkan"]) == 1
    assert "requires --backend cuda" in capsys.readouterr().out
