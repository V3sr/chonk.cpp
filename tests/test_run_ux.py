from dataclasses import replace
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

import chonk_launch as cl


FULL = frozenset("avx2 f16c fma avx512f sha_ni".split())
WIN = cl.RunFacts("windows", 128, 112, 24, 23, 86, 135, 62.5, flags=FULL, bus="nvme", mbps=4600, direct=True)
LINUX = cl.RunFacts("linux", 256, 236, 32, 31, 120, flags=FULL, bus="nvme", mbps=4600, direct=True)
LING = cl.RUN_MODELS["ling33"]
XS, M, MX, NV = "IQ2_XS", "IQ2_M", "MXFP4", "NVFP4"


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def blocked(*args, **kwargs):
        pytest.fail(f"unexpected process, network or download: {args!r}")

    monkeypatch.chdir(tmp_path)
    for key in tuple(cl.os.environ):
        if key.startswith(("CHONK_", "LLAMA_", "CUDA_")):
            monkeypatch.delenv(key)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setenv("CHONK_MODELS_DIR", str(tmp_path / "weights"))
    monkeypatch.setattr(cl.subprocess, "run", blocked)
    monkeypatch.setattr(cl.urllib.request, "urlopen", blocked)
    monkeypatch.setattr(cl, "download_hub_model", blocked)
    monkeypatch.setattr(cl, "_probe", blocked)


@pytest.mark.parametrize("host,expected", [
    (WIN, (XS, XS, XS)),
    (replace(LINUX, vram=24, free=23, sm=89), (M, M, XS)),
    (LINUX, (M, M, XS)),
    (replace(LINUX, ram=384, available=360), (NV, NV, M)),
    (replace(WIN, ram=512, available=490, commit=560, vram=32, free=31, sm=120), (NV, NV, NV)),
    (cl.RunFacts("macos", 128, 112, 96, 92, 0, uma=True, arch="arm64"), (XS, XS, XS)),
])
def test_hardware_matrix(host, expected):
    for alias, sku in zip(("ling33", "deepseek41", "glm54"), expected):
        m = cl.RUN_MODELS[alias]
        p = cl.select_optimal_sku(host, m)
        assert p.sku == sku
        assert p.gpu + p.host + p.spill == pytest.approx(p.weights + m.state + m.extra_gpu + m.extra_host)
        assert not host.uma or p.host == 0
        assert 0 <= p.hit <= 100
        lines = cl.render_3line_memory_plan(host, p, "http://127.0.0.1:8080")
        assert len(lines) == 3 and all(x.isascii() and len(x) <= 96 for x in lines)
        assert sku in lines[0] and ("UMA" if host.uma else "RAM") in lines[1]
        assert "Cache:" in lines[2] and "Tune:" in lines[2]


@pytest.mark.parametrize("host,sku", [
    (replace(LINUX, ram=336, available=300), MX),
    (replace(LINUX, ram=384, available=360, sm=89), M),
    (replace(LINUX, ram=447.99, available=420, sm=89), M),
    (replace(LINUX, ram=448, available=420, sm=89), NV),
    (replace(LINUX, ram=400, vram=400, free=393, available=393, uma=True, sm=0), NV),
    (replace(LINUX, ram=512, available=110), XS),
    (replace(LINUX, ram=512, available=470, commit=140), XS),
])
def test_eligibility(host, sku):
    assert cl.select_optimal_sku(host, LING).sku == sku


def test_exact_fit_and_floor():
    gpu, ram, _ = cl.safe_budgets_gib(LINUX, LING)
    sizes = {NV: gpu + ram, MX: 190, M: 170, XS: 150, "IQ1_M": 1, "IQ2_XXS": 1}
    assert cl.select_optimal_sku(LINUX, LING, sizes).sku == NV
    sizes[NV] = math.nextafter(sizes[NV], math.inf)
    assert cl.select_optimal_sku(LINUX, LING, sizes).sku == MX
    assert cl.select_optimal_sku(WIN, LING, sizes, explicit=NV).spill > 0
    with pytest.raises(cl.LaunchConfigError):
        cl.select_optimal_sku(WIN, LING, {k: v for k, v in sizes.items() if k != XS})


def test_render_ascii_and_snapshot():
    p = cl.select_optimal_sku(WIN, LING)
    lines = cl.render_3line_memory_plan(WIN, p, "http://127.0.0.1:8080")
    assert lines == [
        "[chonk] Model : Ling-3.3-flash -> IQ2_XS (160.0 GiB) | minimizes disk spill",
        "[chonk] Memory: VRAM 19.4/24G | RAM 88.9/128G | NVMe 52.9G (direct I/O, ~73% hit)",
        "[chonk] API   : http://127.0.0.1:8080 /v1 + /v1/messages | Cache: off | Tune: live",
    ]
    dirty = replace(p, model=replace(LING, name="\n\u2603\x1b" * 100))
    lines = cl.render_3line_memory_plan(WIN, dirty, "a" * 500)
    assert len("\n".join(lines).splitlines()) == 3
    assert all(s.isascii() and s.isprintable() and len(s) <= 96 for s in lines)


def diagnostics(h, **kw):
    return {d.code: d for d in cl.run_preflight_diagnostics(h, cl.select_optimal_sku(h, LING), **kw)}


@pytest.mark.parametrize("changes,options,code,severity", [
    (dict(free=11.2), {}, "E101", "ERROR"),
    ({}, {}, "E102", "WARN"),
    (dict(nonlocal_free=0), dict(strict_pin=True), "E102", "ERROR"),
    (dict(commit=7.999), {}, "E103", "ERROR"),
    ({}, dict(mmap_host=True), "E103", "ERROR"),
    (dict(flags=FULL - {"avx2"}), {}, "E201", "ERROR"),
    (dict(flags=FULL - {"f16c"}), {}, "E201", "ERROR"),
    (dict(flags=FULL - {"fma"}), {}, "E201", "ERROR"),
    (dict(flags=FULL | {"no_osxsave"}), {}, "E201", "ERROR"),
    (dict(flags=FULL - {"avx512f"}), {}, "W202", "WARN"),
    (dict(flags=FULL - {"sha_ni"}), {}, "W202", "WARN"),
    (dict(mbps=150), {}, "W301", "WARN"),
    (dict(mbps=599.99), {}, "W301", "WARN"),
    (dict(bus="sata"), {}, "W301", "WARN"),
    (dict(bus="usb3"), {}, "W301", "WARN"),
    (dict(direct=False), {}, "W302", "WARN"),
    (dict(mbps=149.99), {}, "E303", "ERROR"),
    (dict(rotational=True), {}, "E303", "ERROR"),
    (dict(bus="usb2"), {}, "E303", "ERROR"),
    (dict(bus="usb2"), dict(allow_slow_disk=True), "E303", "WARN"),
])
def test_diagnostics(changes, options, code, severity):
    d = diagnostics(replace(WIN, **changes), **options)["CHONK-" + code]
    assert d.severity == severity and all((d.title, d.measured, d.cause, d.fix))
    assert str(d).startswith(f"[CHONK-{code}] {severity}")
    assert len(str(d).splitlines()) == 4


def test_boundaries():
    assert "CHONK-E103" not in diagnostics(replace(WIN, commit=8))
    assert "CHONK-W301" not in diagnostics(replace(WIN, mbps=600))
    assert not diagnostics(replace(LINUX, bus="usb2", direct=False, rotational=True, mbps=0))
    assert not diagnostics(replace(LINUX, flags=frozenset(), arch="arm64"))
    assert "-cpu host" in diagnostics(replace(WIN, flags={"hypervisor"}))["CHONK-E201"].fix
    assert cl.select_optimal_sku(replace(WIN, mbps=350), LING).direct
    p = cl.select_optimal_sku(replace(WIN, mbps=349.99), LING)
    assert not p.direct and p.host == 0
    assert cl.select_optimal_sku(replace(LINUX, available=100, direct=False), LING).host > 0


@pytest.mark.parametrize("model,ram,sm,expected", [
    ("ling-3.3", 128, 86, XS), ("ling33", 256, 120, M), ("ling33", 512, 120, NV),
    ("ling33:IQ2_XS", 512, 120, XS), ("ling33:NVFP4", 128, 86, NV),
    ("glm-5.4", 512, 120, NV), ("nemochonk-422b", 256, 89, M),
])
def test_dry_cli(capsys, model, ram, sm, expected):
    assert cl.main(["run", model, "--dry-run", "--json", "--os", "linux", "--threads", "8",
                    "--ram-gib", str(ram), "--sm", str(sm), "--vram-gib", "32", "--port", "9123"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["download"]["quant"] == data["memory_estimate"]["sku"] == expected
    assert len(data["memory_plan"]) == 3 and "9123" in data["memory_plan"][2]
    assert expected in data["cmd"][data["cmd"].index("-m") + 1]


def test_unknown_and_invalid(capsys):
    assert cl.main(["run", "unknown-alias", "--dry-run", "--ram-gib", "512"]) == 2
    assert "unknown model" in capsys.readouterr().err
    for flags in (["--ram-gib", "1"], ["--dry-run", "--ram-gib", "nan"], ["--dry-run", "--sm", "-1"]):
        with pytest.raises(SystemExit):
            cl.parse_args(["run", "ling33", *flags])


@pytest.mark.parametrize("quant", [NV, MX, M, "Q8_0", "Q6p", "Q4_K_M"])
@pytest.mark.parametrize("offline", [True, False])
def test_deepseek_rejects_quant_before_fetch(quant, offline):
    spec = f"deepseek41:{quant}"
    with pytest.raises(cl.LaunchConfigError, match="IQ2_XS"):
        cl.resolve_hub_model(spec, cl.parse_args(["run", spec]), offline=offline)


@pytest.mark.parametrize("mode", ["-lm", "--load-mode"])
def test_deepseek_rejects_unmapped(mode, capsys):
    with pytest.raises(SystemExit):
        cl.parse_args(["run", "deepseek41", mode, "none"])
    assert "mmap" in capsys.readouterr().err


def test_deepseek_comma_path_before_fetch(capsys):
    assert cl.main(["run", "deepseek41", "--models-dir", "a,b"]) == 2
    assert "comma" in capsys.readouterr().err


@pytest.mark.parametrize("system", ["windows", "linux"])
@pytest.mark.parametrize("draft,total", [(False, 384145110560), (True, 392298406592)])
def test_deepseek_online_and_preview(monkeypatch, system, draft, total):
    facts = replace(WIN if system == "windows" else LINUX, ram=64, available=56, direct=None)
    monkeypatch.setattr(cl, "_run_facts", lambda *_: facts)
    monkeypatch.setattr(cl, "read_mem_available_bytes", lambda: 56 * cl.GIB)
    args = cl.parse_args(["run", "deepseek41", "--os", system, "--dry-run"] + (["--force-draft"] if draft else []))
    hub = cl.resolve_hub_model(args.hub_spec, args, offline=False)
    assert hub == cl.resolve_hub_model(args.hub_spec, args, offline=True)
    assert len(hub.files) == 4 and hub.host_table_lazy and hub.host_table
    assert sum(f.size for f in hub.all_files()) == total
    assert cl.free_host_ram(hub) == 56 * cl.GIB
    assert cl.free_host_ram(cl.resolve_hub_model("qwen4", args, offline=True)) == 56 * cl.GIB - 21760487616
    args.model = hub.path(hub.files[0])
    args.draft = hub.path(hub.draft) if draft else None
    plan = cl._plan_from_args(args, hub)
    h, p = args.run_memory
    assert p.sku == XS and p.weights == pytest.approx(175242373792 / cl.GIB)
    assert p.model.extra_host == 32 and p.direct is None
    assert p.gpu + p.host + p.spill == pytest.approx(p.weights + p.model.state + p.model.extra_gpu + 32)
    fit = cl._download_fit(hub, plan, args.run_memory)
    assert all(x in fit for x in (cl._gib(total), "163.21 GiB", "194.56 GiB", "disk-backed", "1 GiB reserve",
                                  "speed and minimum RAM are unmeasured"))
    server = Path("server")
    server.touch()
    plan = replace(plan, cmd=[str(server), *plan.cmd[1:]])
    hub.folder.mkdir(parents=True)
    cl._part_path(hub.path(hub.host_table)).write_bytes(b"abc")
    monkeypatch.setattr(cl, "_free_disk", lambda _: total - 3 + cl.GIB - 1)
    with pytest.raises(cl.LaunchConfigError, match="not enough disk"):
        cl.preflight_download(hub, plan)
    monkeypatch.setattr(cl, "_free_disk", lambda _: total - 3 + cl.GIB)
    cl.preflight_download(hub, plan)
    args.model.touch()
    args.dry_run = False
    monkeypatch.setattr(cl, "read_gguf_layout", lambda _: object())
    monkeypatch.setattr(cl, "gpu_weight_bytes", lambda *_: 160 * cl.GIB)
    monkeypatch.setattr(cl, "read_gguf_expert_bytes", lambda _: 150 * cl.GIB)
    monkeypatch.setattr(cl, "read_gguf_host_table_bytes", lambda _: 0)
    monkeypatch.setattr(cl, "estimate_context_mib", lambda *a, **kw: (1024, 512))
    _, final = cl._local_memory(args, plan, hub)
    assert final.model.extra_host == 32 and final.weights == 160 and final.host < h.available


@pytest.mark.parametrize("system,host", [("windows", replace(WIN, vram=32, free=31)), ("linux", LINUX)])
def test_deepseek_launch_after_download(monkeypatch, capsys, system, host):
    calls = []
    monkeypatch.setattr(cl, "_run_facts", lambda *_: host)
    monkeypatch.setattr(cl, "_override_compute_cap", lambda **kw: "8.6")
    monkeypatch.setattr(cl, "read_mem_available_bytes", lambda: 256 * cl.GIB)
    monkeypatch.setattr(cl, "_free_disk", lambda _: 400 * cl.GIB)
    monkeypatch.setenv("CHONK_QWEN4_HOST_PLE", "1")
    monkeypatch.setattr(cl, "download_hub_model", lambda hub: calls.append(hub))
    monkeypatch.setattr(cl.subprocess, "run",
                        lambda cmd, **kw: calls.append((cmd, kw["env"])) or SimpleNamespace(returncode=17))
    Path("llama-server.exe" if system == "windows" else "llama-server").touch()
    assert cl.main(["run", "deepseek41", "--os", system, "--threads", "8", "--vram-gib", "32",
                    "--bin-dir", ".", "--force-draft"]) == 17
    hub, (cmd, env) = calls
    assert len(hub.all_files()) == 6 and "CHONK_QWEN4_HOST_PLE" not in env
    assert cmd[cmd.index("-lm") + 1] == "mmap"
    assert cmd[cmd.index("--ple") + 1].endswith(hub.host_table.name)
    assert cmd[cmd.index("-md") + 1].endswith(hub.draft.name)
    assert "365.36 GiB + 1 GiB reserve" in capsys.readouterr().err


def test_deepseek_draft_vram_before_download(monkeypatch, capsys):
    monkeypatch.setattr(cl, "_run_facts", lambda *_: WIN)
    monkeypatch.setattr(cl, "_override_compute_cap", lambda **kw: "8.6")
    monkeypatch.setattr(cl, "read_mem_available_bytes", lambda: 112 * cl.GIB)
    assert cl.main(["run", "deepseek41", "--os", "windows", "--threads", "8",
                    "--vram-gib", "24", "--force-draft"]) == 2
    assert "CHONK-E101" in capsys.readouterr().err


def test_deepseek_plan_guard():
    args = cl.parse_args(["run", "deepseek41", "--dry-run"])
    hub = cl.resolve_hub_model(args.hub_spec, args, offline=True)
    args.model = hub.path(hub.files[0])
    plan = cl._plan_from_args(args, hub)
    assert plan.host_table_lazy
    for flag in ("-lm", "--load-mode"):
        with pytest.raises(cl.LaunchConfigError, match="mmap"):
            cl.validate_launch_plan(replace(plan, cmd=plan.cmd + [flag, "none"]))
    with pytest.raises(cl.LaunchConfigError, match="already supplies"):
        hub.finish_plan(plan)


def test_deepseek_split_selection():
    args = cl.parse_args(["run", "deepseek41", "--dry-run", "--force-draft"])
    hub = cl.resolve_hub_model(args.hub_spec, args, offline=True)
    files = list(reversed(hub.all_files()))
    assert cl._select_hub_files("other/repo", XS, files, split_ok=False)[0] == hub.files
    with pytest.raises(cl.LaunchConfigError, match="no file"):
        cl._select_hub_files("other/repo", "Q8_0", files, split_ok=False)
    for invalid in (files[:-1], files + [files[-1]]):
        with pytest.raises(cl.LaunchConfigError, match="only|duplicate"):
            cl._select_hub_files("other/repo", XS, invalid, split_ok=False)


def test_one_listing_available_only(monkeypatch):
    calls = []
    files = [cl.HubFile(f"Ling-{q}.gguf") for q in (XS, M, "IQ1_M", "IQ2_XXS", "Q4_K_M")]
    files += [cl.HubFile("Ling-NVFP4-00001-of-00002.gguf"), cl.HubFile("mtp-Ling-MXFP4.gguf")]
    monkeypatch.setattr(cl, "_hub_listing", lambda repo: calls.append(repo) or files)
    monkeypatch.setattr(cl, "_run_facts", lambda *_: replace(LINUX, ram=512, available=480))
    args = cl.parse_args(["run", "ling33"])
    hub = cl.resolve_hub_model("ling33", args, offline=False)
    assert hub.quant == M and len(calls) == 1 and hub.files == (files[1],)
    assert cl.resolve_hub_model("ling33:IQ2_XS", args, offline=False).quant == XS


def test_repository_actual_sizes(monkeypatch):
    listing = [cl.HubFile(f"Repo-{q}.gguf", n * cl.GIB) for q, n in [(NV, 333), (MX, 285), (M, 200), (XS, 150)]]
    listing.append(cl.HubFile("mmproj-Q4_K_M.gguf"))
    monkeypatch.setattr(cl, "_hub_listing", lambda repo: listing)
    monkeypatch.setattr(cl, "_run_facts", lambda *_: LINUX)
    args = cl.parse_args(["run", "owner/repo"])
    assert cl.resolve_hub_model("owner/repo", args, offline=False).quant == M
    listing[:] = [cl.HubFile("Repo-IQ1_M.gguf")]
    with pytest.raises(cl.LaunchConfigError):
        cl.resolve_hub_model("ling33", cl.parse_args(["run", "ling33"]), offline=False)


@pytest.mark.parametrize("quants", [("Q8_0", "Q4_K_M", M, XS), ("Q4_K_M", "IQ1_M")])
def test_repository_keeps_default_quant(monkeypatch, quants):
    listing = [cl.HubFile(f"Repo-{q}.gguf", 10 * cl.GIB) for q in quants]
    monkeypatch.setattr(cl, "_hub_listing", lambda repo: listing)
    monkeypatch.setattr(cl, "_run_facts", lambda *_: LINUX)
    args = cl.parse_args(["run", "owner/repo"])
    hub = cl.resolve_hub_model("owner/repo", args, offline=False)
    assert hub.quant == "Q4_K_M" and hub.files[0].name == "Repo-Q4_K_M.gguf"


def test_print_cmd_reports_insufficient_vram(monkeypatch, capsys):
    monkeypatch.setattr(cl, "_probe", lambda cmd: "GPU-ab, 8.6, 24576, 12000")
    monkeypatch.setattr(cl, "_query_nvidia_smi", lambda *_: cl.parse_nvidia_smi_line("RTX 3090, 8.6, 24576"))
    monkeypatch.setattr(cl, "_run_host_memory", lambda: (128, 112, 135))
    monkeypatch.setattr(cl, "_run_flags", lambda: FULL)
    monkeypatch.setattr(cl, "_run_storage", lambda path, h, uuid: h)
    monkeypatch.setattr(cl, "read_mem_available_bytes", lambda: 112 * cl.GIB)
    monkeypatch.setattr(cl, "_hub_listing", lambda repo: [cl.HubFile("Ling-IQ2_XS.gguf")])
    args = ["run", "ling33", "--os", "windows", "--threads", "8"]
    assert cl.main(args + ["--print-cmd"]) == 0
    out, err = capsys.readouterr()
    assert "llama-server" in out and "IQ2_XS" in out
    assert "[CHONK-E101] ERROR" in err and "11.72 GiB free" in err
    assert cl.main(args) == 2
    assert "[CHONK-E101] ERROR" in capsys.readouterr().err


@pytest.mark.parametrize("host,code,extra", [
    (replace(WIN, free=8), "E101", []), (WIN, "E102", ["--strict-pin"]),
    (replace(WIN, commit=2), "E103", []), (replace(WIN, flags=frozenset()), "E201", []),
    (replace(WIN, rotational=True), "E303", []),
])
def test_fatal_before_download(monkeypatch, capsys, host, code, extra):
    monkeypatch.setattr(cl, "_run_facts", lambda *_: host)
    monkeypatch.setattr(cl, "_hub_listing", lambda repo: [cl.HubFile("Ling-IQ2_XS.gguf")])
    monkeypatch.setattr(cl, "_override_compute_cap", lambda **kw: "8.6")
    monkeypatch.setattr(cl, "read_mem_available_bytes", lambda: 112 * cl.GIB)
    assert cl.main(["run", "ling33", "--threads", "8", "--vram-gib", "24", *extra]) == 2
    assert "CHONK-" + code in capsys.readouterr().err


@pytest.mark.parametrize("changes,extra,key,value", [
    ({}, [], "CHONK_PIN_BUDGET_GIB", "56.25"),
    (dict(bus="sata"), [], "CHONK_NVME_QD", "4"),
    (dict(direct=False), [], "CHONK_NVME_DIRECT_DECODE", "0"),
    (dict(mbps=100), ["--allow-slow-disk"], "CHONK_NVME_DIRECT_DECODE", "0"),
])
def test_guard_effects(monkeypatch, capsys, changes, extra, key, value):
    monkeypatch.setattr(cl, "_run_facts", lambda *_: replace(WIN, **changes))
    assert cl.main(["run", "ling33", "--dry-run", "--json", "--ram-gib", "128",
                    "--os", "windows", "--threads", "8", *extra]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["env"][key] == value


@pytest.mark.parametrize("client", ["claude-code", "cursor", "openclaw"])
@pytest.mark.parametrize("system", ["linux", "windows"])
def test_connect(client, system, capsys):
    assert cl.main(["connect", client, "--model", "ling-3.3", "--port", "8787", "--os", system]) == 0
    out = capsys.readouterr().out
    base = "http://127.0.0.1:8787"
    assert "chonk-local" in out and "ling-3.3" in out and base in out
    if client == "cursor":
        assert base + "/v1" in out and "loopback" in out
    elif client == "openclaw":
        provider = json.loads(out)["models"]["providers"]["chonk"]
        assert provider["baseUrl"] == base and provider["api"] == "anthropic-messages"
    else:
        assert out.startswith("$env:" if system == "windows" else "export ")
        assert base + "/v1" not in out and "ANTHROPIC_AUTH_TOKEN" in out and "claude --model ling-3.3" in out
    assert not list(Path.cwd().iterdir())


def test_connect_rejects_unsafe_input():
    for extra in (["--host", "0.0.0.0"], ["--port", "65536"], ["-m", "x;echo"], ["-m", "x'y"]):
        assert cl.main(["connect", "claude-code", *extra]) == 2



def test_local_shards_and_user_path(monkeypatch, capsys):
    from test_v23_residency_and_ux import write_gguf

    paths = [Path(f"Local-NVFP4-{n:05d}-of-00002.gguf") for n in (1, 2)]
    for i, path in enumerate(paths):
        write_gguf(path, "bailingmoe3", {"split.count": 2},
                   {f"blk.{i}.ffn_down_exps.weight": 4096, f"blk.{i}.attn.weight": 1024})
    assert cl.main(["run", str(paths[0]), "--dry-run", "--ram-gib", "128", "--os", "linux",
                    "--threads", "8", "--engine", "llama", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["memory_estimate"]["sku"] == NV
    assert data["memory_estimate"]["weights"] == 10240 / cl.GIB
    assert "download" not in data and str(paths[0]) in data["cmd"]


@pytest.mark.parametrize("age,uuid,expected", [(1, "gpu1", True), (30 * 86400, "gpu1", False),
                                              (-20, "gpu1", False), (1, "gpu2", False)])
def test_profile_freshness(monkeypatch, age, uuid, expected):
    monkeypatch.setattr(cl, "_probe", lambda cmd: None)
    data = dict(schema_version=2, created_unix_s=cl.time.time() - age,
                host=dict(os="windows", arch="x86_64", cpu_isa=sorted(FULL)), gpu=dict(uuid=uuid),
                storage=dict(mount_root=str(Path.cwd()), direct_io_ok=False, bus="usb3",
                             random_mib_s={"512": 500}))
    Path(".chonk").mkdir()
    Path(".chonk/autotune.json").write_text(json.dumps(data))
    h = cl._run_storage(Path.cwd(), replace(WIN, flags=None, mbps=None, direct=None), "gpu1")
    assert (h.tune.startswith("cached")) == expected
    if expected:
        assert h.mbps == pytest.approx(524.288) and h.direct is False and h.flags == FULL
    else:
        assert h.mbps is None and h.flags is None


def test_empty_cached_cpu_isa_is_unknown():
    data = dict(schema_version=2, created_unix_s=cl.time.time(), gpu=dict(uuid="gpu1"),
                host=dict(os="windows", arch="x86_64", cpu_isa=[]), storage=dict(mount_root=str(Path.cwd())))
    Path(".chonk").mkdir()
    Path(".chonk/autotune.json").write_text(json.dumps(data))
    h = cl._run_storage(Path.cwd(), replace(WIN, flags=None), "gpu1")
    assert h.tune.startswith("cached") and h.flags is None
    assert "CHONK-E201" not in diagnostics(h)


def test_schema_one_storage_only():
    path = Path("model.gguf").resolve()
    path.write_bytes(b"mock")
    data = dict(schema=1, sampled_unix=cl.time.time(), system="linux",
                hardware=dict(storage=dict(file=str(path), file_bytes=4, direct=True, random_mib_s={"512": 100})))
    Path(".chonk").mkdir()
    Path(".chonk/autotune.json").write_text(json.dumps(data))
    h = cl._run_storage(path, LINUX, "gpu1")
    assert h.available == LINUX.available and h.free == LINUX.free and h.mbps == pytest.approx(104.8576)


@pytest.mark.parametrize("line", [None, "GPU-ab, 8.6, 24576, [N/A]", "bad telemetry"])
def test_vram_override_without_telemetry(monkeypatch, capsys, line):
    from test_v23_residency_and_ux import write_gguf

    def storage(path, h, uuid):
        assert uuid == ""
        assert (h.vram, h.free, h.sm, h.ram, h.available, h.commit) == (24, 24, 86, 128, 112, 135)
        return h

    write_gguf(Path("local.gguf"), "bailingmoe3", tensors={"blk.0.ffn_down_exps.weight": 4096})
    monkeypatch.setattr(cl, "_probe", lambda cmd: line)
    monkeypatch.setattr(cl, "_override_compute_cap", lambda **kw: "override")
    monkeypatch.setattr(cl, "_run_host_memory", lambda: (128, 112, 135))
    monkeypatch.setattr(cl, "_run_flags", lambda: FULL)
    monkeypatch.setattr(cl, "read_mem_available_bytes", lambda: 112 * cl.GIB)
    monkeypatch.setattr(cl, "_run_storage", storage)
    for model in ("ling33", "local.gguf"):
        args = ["run", model, "--print-cmd", "--vram-gib", "24", "--threads", "8"]
        assert cl.main(args) == 0
        out, err = capsys.readouterr()
        assert "llama-server" in out and "[chonk] Memory:" in err
    args = cl.parse_args(["run", "ling33", "--vram-tier", "24GB"])
    assert cl._run_facts(args, Path.cwd()).vram == 24
    with pytest.raises(cl.LaunchConfigError, match="Cannot size this run"):
        cl._run_facts(cl.parse_args(["run", "ling33"]), Path.cwd())


def test_vram_override_requires_host_memory(monkeypatch):
    def unavailable():
        raise OSError("host RAM unavailable")

    monkeypatch.setattr(cl, "_probe", lambda cmd: None)
    monkeypatch.setattr(cl, "_run_host_memory", unavailable)
    args = cl.parse_args(["run", "ling33", "--vram-gib", "24"])
    with pytest.raises(cl.LaunchConfigError, match="host RAM unavailable"):
        cl._run_facts(args, Path.cwd())


def test_selected_gpu_and_live_headroom(monkeypatch):
    calls = []
    monkeypatch.setattr(cl, "_probe", lambda cmd: calls.append(cmd) or "GPU-ab, 12.0, 32768, 20480")
    monkeypatch.setattr(cl, "_run_host_memory", lambda: (512, 108, 300))
    monkeypatch.setattr(cl, "_run_storage", lambda path, h, uuid: h)
    monkeypatch.setattr(cl, "_run_flags", lambda: FULL)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,2")
    h = cl._run_facts(cl.parse_args(["run", "ling33"]), Path.cwd())
    assert "--id=3" in calls[0] and h.sm == 120 and h.free == 20
    assert cl.select_optimal_sku(h, LING).sku == XS
    h = cl._run_facts(cl.parse_args(["run", "ling33", "--vram-gib", "24"]), Path.cwd())
    assert (h.vram, h.free, h.sm) == (24, 20, 120)


def test_doctor_optional_notice(monkeypatch, capsys):
    monkeypatch.setattr(cl, "_host_arch", lambda: "x86_64")
    monkeypatch.setattr(cl, "_run_flags", lambda: FULL - {"sha_ni"})
    monkeypatch.setattr(cl, "_probe", lambda cmd: None)
    monkeypatch.setattr(cl, "_has_vulkan_loader", lambda os_name: True)
    cl.main(["doctor", "--backend", "vulkan"])
    assert "CHONK-W202" in capsys.readouterr().out
    monkeypatch.setattr(cl, "_run_facts", lambda *_: replace(LINUX, flags=FULL - {"sha_ni"}))
    assert cl.main(["run", "ling33", "--dry-run", "--ram-gib", "256", "--threads", "8"]) == 0
    assert "CHONK-W202" not in capsys.readouterr().err


SPILL_KEYS = {"CHONK_HOST_RESERVATIONS", "CHONK_HOST_PAGEABLE_EXPAND", "CHONK_TIER_ENGINE", "CHONK_PREFILL_TIER"}


def spill_plan(monkeypatch, capsys, host, *flags):
    monkeypatch.setattr(cl, "_run_facts", lambda *_: host)
    assert cl.main(["run", "ling33", "--os", host.system, "--ram-gib", str(host.ram), "--threads", "8",
                    "--dry-run", "--json", *flags]) == 0
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("available,expected", [(15.99, None), (16, 4096), (48.49, 37120), (100, 49152)])
def test_linux_spill_defaults(monkeypatch, capsys, available, expected):
    data = spill_plan(monkeypatch, capsys, replace(LINUX, available=available))
    env, cmd = data["env"], data["cmd"]
    assert data["memory_estimate"]["spill"] > 0
    assert env["LLAMA_MOE_CACHE_DIRECT_IO"] == env["CHONK_NVME_DIRECT_DECODE"] == "1"
    assert all(env[key] == "1" for key in SPILL_KEYS)
    assert "CHONK_NVME_IORING" not in env and "CHONK_NVME_READ_FIXED" not in env
    if expected is None:
        assert "--moe-cache-host-mib" not in cmd
    else:
        assert cmd.count("--moe-cache-host-mib") == 1
        assert int(cmd[cmd.index("--moe-cache-host-mib") + 1]) == expected


@pytest.mark.parametrize("budget", ["0", "8192"])
def test_spill_overrides(monkeypatch, capsys, budget):
    for key in (*SPILL_KEYS, "CHONK_NVME_READ_FIXED"):
        monkeypatch.setenv(key, "0")
    monkeypatch.setenv("CHONK_NVME_IORING", "1")
    data = spill_plan(monkeypatch, capsys, replace(LINUX, available=48), "--moe-cache-host-mib", budget)
    assert SPILL_KEYS.isdisjoint(data["env"]) and "CHONK_NVME_READ_FIXED" not in data["env"]
    cmd = data["cmd"]
    assert cmd.count("--moe-cache-host-mib") == 1 and cmd[cmd.index("--moe-cache-host-mib") + 1] == budget


@pytest.mark.parametrize("host", [replace(LINUX, available=48), WIN])
def test_spill_ioring_opt_in(monkeypatch, capsys, host):
    monkeypatch.setenv("CHONK_NVME_IORING", "1")
    data = spill_plan(monkeypatch, capsys, host)
    env, cmd = data["env"], data["cmd"]
    assert "CHONK_NVME_IORING" not in env
    if host.system == "linux":
        assert env["CHONK_NVME_READ_FIXED"] == "1"
    else:
        assert "CHONK_NVME_READ_FIXED" not in env
        assert int(cmd[cmd.index("--moe-cache-host-mib") + 1]) == data["memory_estimate"]["pin"] * 1024


@pytest.mark.parametrize("host,flags", [(LINUX, []), (replace(LINUX, available=48), ["--pin-experts"])])
def test_pinned_skips_spill_defaults(monkeypatch, capsys, host, flags):
    monkeypatch.setenv("CHONK_NVME_IORING", "1")
    data = spill_plan(monkeypatch, capsys, host, *flags)
    assert bool(data["memory_estimate"]["spill"]) == bool(flags)
    assert SPILL_KEYS.isdisjoint(data["env"]) and "CHONK_NVME_READ_FIXED" not in data["env"]
    assert data["env"].get("CHONK_NVME_DIRECT_DECODE") != "1"
    assert "--moe-cache-host-mib" not in data["cmd"]


def test_spill_fast_startup(monkeypatch, capsys):
    monkeypatch.setenv("CHONK_FAST_STARTUP", "1")
    env = spill_plan(monkeypatch, capsys, replace(LINUX, available=48))["env"]
    assert env["CHONK_HOST_RESERVATIONS"] == env["CHONK_TIER_ENGINE"] == "1"
    assert "CHONK_PREFILL_TIER" not in env and "CHONK_HOST_PAGEABLE_EXPAND" not in env


@pytest.mark.parametrize("value", ["0", "off", "", " False "])
def test_spill_reservations_disabled(monkeypatch, capsys, value):
    monkeypatch.setenv("CHONK_HOST_RESERVATIONS", value)
    env = spill_plan(monkeypatch, capsys, replace(LINUX, available=48))["env"]
    assert "CHONK_HOST_RESERVATIONS" not in env and "CHONK_HOST_PAGEABLE_EXPAND" not in env
    assert env["CHONK_TIER_ENGINE"] == env["CHONK_PREFILL_TIER"] == "1"


@pytest.mark.parametrize("host,overrides,mode,budget", [
    (replace(LINUX, available=48), {}, "linux-direct", "36864 MiB"),
    (replace(LINUX, available=48), {"CHONK_NVME_IORING": "1"}, "linux-ioring-fixed", "36864 MiB"),
    (replace(LINUX, available=48), {"CHONK_NVME_IORING": "1", "CHONK_NVME_READ_FIXED": "0"}, "linux-ioring", "36864 MiB"),
    (replace(LINUX, available=48), {"CHONK_HOST_TIER_MIB": "0"}, "linux-direct", "off"),
    (replace(LINUX, available=48), {"CHONK_HOST_TIER_MIB": "8192"}, "linux-direct", "8192 MiB"),
    (replace(LINUX, available=48), {"LLAMA_ARG_MOE_CACHE_HOST_MIB": "0"}, "linux-direct", "off"),
    (WIN, {"LLAMA_ARG_MOE_CACHE_HOST_MIB": "8192"}, "windows-iocp", "8192 MiB"),
    (WIN, {"CHONK_NVME_IORING": "1"}, "windows-iocp", "57600 MiB"),
    (replace(LINUX, available=48, direct=False), {}, "mmap", "off"),
    (LINUX, {}, "pinned", "off"),
])
def test_fit_before_download(monkeypatch, capsys, host, overrides, mode, budget):
    for key, value in overrides.items():
        monkeypatch.setenv(key, value)
    files = [cl.HubFile(f"Ling-IQ2_XS-{i:05d}-of-00002.gguf", 80 * cl.GIB) for i in (1, 2)]
    monkeypatch.setattr(cl, "_hub_listing", lambda repo: files)
    monkeypatch.setattr(cl, "_run_facts", lambda *_: host)
    monkeypatch.setattr(cl, "_override_compute_cap", lambda **kw: "8.6")
    monkeypatch.setattr(cl, "read_mem_available_bytes", lambda: host.available * cl.GIB)
    monkeypatch.setattr(cl, "preflight_download", lambda hub, plan: None)

    before, started = [], []
    monkeypatch.setattr(cl, "download_hub_model", lambda hub: before.append(capsys.readouterr().err))
    monkeypatch.setattr(cl.subprocess, "run",
                        lambda cmd, **kw: started.append((cmd, kw["env"])) or SimpleNamespace(returncode=0))
    assert cl.main(["run", "ling33", "--os", host.system, "--threads", "8", "--vram-gib", "24"]) == 0
    assert len(before) == 1
    line, = [s for s in before[0].splitlines() if s.startswith("[chonk] Fit:")]
    assert XS in line and "download 160.00 GiB" in line and f"RAM {host.available:.2f} GiB" in line
    assert f"HostTier {budget} | I/O {mode} |" in line
    cmd, env = started[0]
    assert overrides.items() <= env.items()
    if "CHONK_HOST_TIER_MIB" in overrides or "LLAMA_ARG_MOE_CACHE_HOST_MIB" in overrides:
        assert "--moe-cache-host-mib" not in cmd
    assert ("fits without spill" if host == LINUX else "minimizes disk spill") in line


def test_successful_run_with_mocked_server(monkeypatch, capsys):
    started = []
    monkeypatch.setattr(cl, "_run_facts", lambda *_: WIN)
    monkeypatch.setattr(cl, "_hub_listing", lambda repo: [cl.HubFile("Ling-IQ2_XS.gguf"), cl.HubFile("Ling-IQ2_M.gguf")])
    monkeypatch.setattr(cl, "_override_compute_cap", lambda **kw: "8.6")
    monkeypatch.setattr(cl, "read_mem_available_bytes", lambda: 112 * cl.GIB)
    monkeypatch.setattr(cl, "preflight_download", lambda hub, plan: None)
    monkeypatch.setattr(cl, "download_hub_model", lambda hub: started.append(hub.quant))
    monkeypatch.setattr(cl.subprocess, "run",
                        lambda cmd, **kwargs: started.append((cmd, kwargs["env"])) or SimpleNamespace(returncode=17))
    assert cl.main(["run", "ling33", "--os", "windows", "--threads", "8", "--vram-gib", "24"]) == 17
    assert started[0] == XS and len(started) == 2
    cmd, env = started[1]
    assert env["CHONK_PIN_BUDGET_GIB"] == "56.25" and env["CHONK_NVME_DIRECT_DECODE"] == "1"
    assert cmd[cmd.index("-lm") + 1] == "auto"
    assert all(env[key] == "1" for key in SPILL_KEYS)
    assert cmd[cmd.index("--moe-cache-host-mib") + 1] == "57600"
    assert "CHONK-E102" in capsys.readouterr().err



def test_inherited_limits_and_mmap(monkeypatch, capsys):
    monkeypatch.setenv("CHONK_PIN_BUDGET_GIB", "12")
    monkeypatch.setenv("CHONK_NVME_QD", "2")
    monkeypatch.setattr(cl, "_run_facts", lambda *_: replace(WIN, bus="sata"))
    args = ["run", "ling33", "--dry-run", "--ram-gib", "128", "--os", "windows", "--threads", "8", "--json"]
    assert cl.main(args) == 0
    data = json.loads(capsys.readouterr().out)
    assert float(data["env"]["CHONK_PIN_BUDGET_GIB"]) == 12
    assert data["env"]["CHONK_NVME_QD"] == "2"
    assert cl.main(args + ["--disk-stream", "--moe-cache-host-mib", "8192", "--nvme-direct-decode", "off"]) == 0
    out, err = capsys.readouterr()
    assert "[CHONK-E103] ERROR" in err and json.loads(out)["memory_plan"]


def test_default_offline_preview(capsys):
    assert cl.main(["run", "ling33", "--dry-run", "--os", "linux", "--threads", "8"]) == 0
    out = capsys.readouterr()
    lines = [x for x in out.err.splitlines() if x.startswith(("[chonk] Model ", "[chonk] Memory:", "[chonk] API "))]
    assert len(lines) == 3 and "offline pack default" in lines[0]
    assert all(x.isascii() and len(x) <= 96 for x in lines)


@pytest.mark.parametrize("flags", [["-c", "0"], ["-c", "-1"], ["-np", "2", "-c", "1"]])
def test_connect_rejects_invalid_context(flags, capsys):
    assert cl.main(["connect", "claude-code", *flags]) == 2
    assert not capsys.readouterr().out


def test_connect_slot_context(capsys):
    assert cl.main(["connect", "claude-code", "-c", "16384", "-np", "2", "--os", "linux"]) == 0
    assert "export CLAUDE_CODE_MAX_CONTEXT_TOKENS=8192" in capsys.readouterr().out
