"""chonk run, serve, doctor, clients and -hf, plus end-to-end runs of both installers.

No test uses the network, a GPU or a real model file. Downloads come from small fake files.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.error
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import chonk_launch as cl  # noqa: E402

INSTALL_SH, INSTALL_PS1 = ROOT / "scripts/install.sh", ROOT / "scripts/install.ps1"
PACKS = {pack.alias: pack for pack in cl.MODEL_PACKS}
WINDOWS = sys.platform == "win32"
linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="install.sh installs on Linux")
windows_only = pytest.mark.skipif(not WINDOWS, reason="needs Windows PowerShell 5.1")


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    def no_network(*args, **kwargs):
        raise AssertionError("this test tried to use the network")

    monkeypatch.setattr(cl.urllib.request, "urlopen", no_network)
    monkeypatch.setenv("CHONK_MODELS_DIR", str(tmp_path / "models"))
    for name in ("HF_TOKEN", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising=False)


def dry(capsys, *args):
    assert cl.main([*args, "--dry-run", "--os", "linux", "--threads", "8"]) == 0
    return capsys.readouterr()


# ---------------------------------------------------------------- run, serve and -hf


def test_hf_flag_is_not_help(capsys):
    """argparse used to read -hf as -h, print the help and exit with 0."""
    out = dry(capsys, "-hf", "V3sr/Qwen4-35B-A3B-chonk-GGUF:Q4_K_M")
    assert "usage:" not in out.out + out.err
    assert "# Model: V3sr/Qwen4-35B-A3B-chonk-GGUF (Q4_K_M)" in out.out
    assert "llama-server" in out.out and "Qwen4-35B-A3B-Q4_K_M.gguf" in out.out
    # The repository has no such file. Its only Q4_K_M is a small draft model, which must not be served.
    assert "WARNING: Q4_K_M is not in the list" in out.out and "Q5_K_M-F16p, Q6_K-F16p" in out.out
    assert "dflash" not in out.out


@pytest.mark.parametrize("alias", ["nemochonk", "qwen4", "cascade3", "ornith15"])
def test_run_alias_prints_the_verified_download_and_command(alias, capsys):
    pack, out = PACKS[alias], dry(capsys, "run", alias)
    main_file = pack.files[0]
    assert f"https://huggingface.co/{pack.repo}/resolve/main/{main_file.name}" in out.out
    assert main_file.sha256 in out.out and f"/{main_file.name} \\\n" in out.out
    assert "[chonk] preset auto:" in out.err
    assert "http://127.0.0.1:8080/v1" in out.err and "ANTHROPIC_BASE_URL=http://127.0.0.1:8080\n" in out.err
    ctx = re.search(r" -c (\d+) ", out.out).group(1)
    assert f"CLAUDE_CODE_MAX_CONTEXT_TOKENS={ctx}\n" in out.err
    # Everything before the command is a comment, so the whole output can be pasted.
    head = out.out.split("# Launch command:\n")[0]
    assert all(line.startswith("#") for line in head.splitlines())


def test_run_adds_the_extra_files_of_a_pack(capsys):
    nemo = dry(capsys, "run", "nemochonk").out
    assert "mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf \\\n" in nemo and "--spec-type" in nemo
    assert "mtp-" not in dry(capsys, "run", "nemochonk", "--no-draft").out
    assert "mtp-" not in dry(capsys, "run", "nemochonk", "-np", "32").out
    assert "CHONK_DUALBANK_ENABLE=1" in dry(capsys, "run", "nemochonk:DualBank").out
    qwen = dry(capsys, "run", "qwen4").out
    assert "CHONK_QWEN4_HOST_PLE=1" in qwen and "per_layer_token_embd=CPU,token_embd.weight=CUDA0" in qwen
    assert re.search(r"--ple \S+/Qwen4-35B-A3B-engram-Q8_0\.gguf_file", qwen)


@pytest.mark.parametrize(("spec", "expected"), [
    ("Qwen-4:q6_k", "Qwen4-35B-A3B-Q6_K-F16p-00001-of-00002.gguf"),
    ("cascade3:Q8_0", "Nemotron-Labs-Cascade-3-30B-A3B-Q8_0.gguf"),
    ("v3sr/ornith-1.5-35b-a3b-chonk-gguf:Q4_K_M", "Ornith-1.5-35B-A3B-Q4_K_M-Q8p.gguf"),
    ("https://huggingface.co/V3sr/GLM-4.7-Flash-chonk-GGUF", "GLM-4.7-Flash-Q8_0-BF16p.gguf"),
])
def test_quant_and_name_matching(spec, expected, capsys):
    payload = json.loads(dry(capsys, "run", spec, "--json").out)
    assert payload["download"]["files"][0]["name"] == expected
    assert payload["cmd"][payload["cmd"].index("-m") + 1].endswith(expected)


def test_run_unlisted_repository_offline(capsys):
    out = dry(capsys, "run", "V3sr/org-repo:Q6_K").out
    assert "# Model: V3sr/org-repo (Q6_K)" in out and "org-repo-Q6_K.gguf" in out
    assert "the file name is a guess" in out and "sha256 unknown" in out


@pytest.mark.parametrize("spec", ["nemochunk", "../evil:Q4", "a/b/c", "-x/repo", "owner/..", "a\\b"])
def test_unknown_model_is_a_clear_error(spec, capsys):
    assert cl.main(["--dry-run", f"-hf={spec}"]) == 2
    err = capsys.readouterr().err
    assert "error: unknown model" in err and "nemochonk, qwen4, cascade3, ornith15" in err


@pytest.mark.parametrize(("args", "message"), [
    (["nemochonk"], "To start a model: chonk run nemochonk"),
    (["run"], "run needs a model"),
    (["run", "qwen4", "cascade3"], "too many arguments"),
    (["run", "qwen4", "-m", "x.gguf"], "pass the model once"),
    (["-hf", "a/b", "-m", "x.gguf"], "not both"),
    (["clients", "emacs"], "clients needs one of"),
    (["--dry-run"], "-m/--model"),
])
def test_bad_command_lines(args, message, capsys):
    with pytest.raises(SystemExit) as exc:
        cl.main(args)
    assert exc.value.code == 2 and message in capsys.readouterr().err


def test_flags_before_and_after_the_command(capsys):
    """The installed shim puts --bin-dir and --backend in front of what the user types."""
    out = dry(capsys, "--bin-dir", "/opt/chonk/bin", "--backend", "cuda", "run", "cascade3", "--port", "9001", "-c", "4096").out
    assert "/opt/chonk/bin/llama-server" in out and "--port 9001" in out and "-c 4096" in out


def test_serve_takes_a_local_file_and_plain_model_is_unchanged(capsys):
    served = dry(capsys, "serve", "cascade.gguf")
    assert "Download plan" not in served.out and "-m cascade.gguf" in served.out and "OpenAI API" in served.err
    plain = dry(capsys, "-m", "cascade.gguf")
    assert "preset" not in plain.err and "OpenAI API" not in plain.err


def test_catalog_matches_the_readme():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for pack in cl.MODEL_PACKS:
        for f in (*pack.files, *filter(None, [pack.draft])):
            if f.sha256 is None:
                continue
            row = next(line for line in readme.splitlines() if f"{pack.repo}/resolve/main/{f.name})" in line and "`" in line
                       and f.sha256 in line)
            assert f"{f.size:,}" in row, f.name


# ---------------------------------------------------------------- Hub listing


def listing(*names):
    return [cl.HubFile(n, 1, "0" * 64) for n in names]


def pick(names, quant="", **kw):
    files, _ = cl._select_hub_files("a/b", quant, listing(*names), split_ok=False, **kw)
    return [f.name for f in files]


def test_listing_skips_companion_files():
    names = ["dflash2-M-Q4_K_M.gguf", "mmproj-M-Q4_K_M.gguf", "mtp-M-Q4_K_M.gguf", "adapters/x-Q4_K_M.gguf", "M-Q5_K_M.gguf"]
    with pytest.raises(cl.LaunchConfigError, match="has no file for 'Q4_K_M'") as exc:
        pick(names, "Q4_K_M")
    assert "M-Q5_K_M" in str(exc.value) and "dflash" not in str(exc.value)
    assert pick(names) == ["M-Q5_K_M.gguf"]


def test_listing_picks_plain_quant_and_all_shards():
    assert pick(["M-UD-Q4_K_M.gguf", "M-Q4_K_M.gguf", "M-Q8_0.gguf"]) == ["M-Q4_K_M.gguf"]
    shards = ["Q8/M-Q8_0-00002-of-00002.gguf", "Q8/M-Q8_0-00001-of-00002.gguf"]
    assert pick(shards, "q8_0") == sorted(shards)
    with pytest.raises(cl.LaunchConfigError, match="only 1 of 2 parts"):
        pick(shards[:1], "Q8_0")
    with pytest.raises(cl.LaunchConfigError, match="more than one"):
        pick(["A-Q4_K_M.gguf", "B-Q4_K_M.gguf"], "Q4_K_M")


def test_listing_drops_names_that_leave_the_folder(monkeypatch):
    rows = [{"type": "file", "path": p, "size": 3, "lfs": {"oid": "ab"}}
            for p in ("ok-Q8_0.gguf", "../evil.gguf", "/abs.gguf", "a\\b.gguf", "C:x.gguf", "d/.hidden.gguf")]
    monkeypatch.setattr(cl.urllib.request, "urlopen", lambda req, timeout: io.BytesIO(json.dumps(rows).encode()))
    assert cl._hub_listing("a/b") == [cl.HubFile("ok-Q8_0.gguf", 3, "ab")]


# ---------------------------------------------------------------- download


class FakeHub:
    """Stands in for urlopen. Serves one body, with Range support, and can cut replies short."""

    def __init__(self, body, cut=()):
        self.body, self.cut, self.requests = body, list(cut), []

    def __call__(self, req, timeout):
        self.requests.append(req)
        start = int(re.search(r"\d+", req.get_header("Range", "bytes=0-")).group())
        end = self.cut.pop(0) if self.cut else len(self.body)
        reply = io.BytesIO(self.body[start:end])
        reply.status = 206 if start else 200
        return reply


@pytest.fixture
def hub(monkeypatch, tmp_path):
    body = os.urandom(3000)
    monkeypatch.setattr(cl.shutil, "which", lambda name: None)
    monkeypatch.setattr(cl.time, "sleep", lambda s: None)
    file = cl.HubFile("M-Q8_0.gguf", len(body), hashlib.sha256(body).hexdigest())
    return cl.HubModel("a/b", "Q8_0", tmp_path / "dl", (file,)), body


def test_download_resumes_and_verifies(hub, monkeypatch):
    model, body = hub
    fake = FakeHub(body, cut=[1000, 2000])
    monkeypatch.setattr(cl.urllib.request, "urlopen", fake)
    monkeypatch.setenv("HF_TOKEN", "secret")
    cl.download_hub_model(model)
    path = model.path(model.files[0])
    assert path.read_bytes() == body and not cl._part_path(path).exists()
    assert [r.get_header("Range") for r in fake.requests] == [None, "bytes=1000-", "bytes=2000-"]
    # A normal header would be sent on to the storage host after the redirect.
    assert all("Authorization" not in r.headers and r.unredirected_hdrs["Authorization"] == "Bearer secret" for r in fake.requests)
    cl.download_hub_model(model)
    assert len(fake.requests) == 3  # already there
    path.write_bytes(b"x" * len(body))  # same size, other content
    os.utime(path, (1, 1))  # two writes in one clock tick would otherwise look unchanged
    with pytest.raises(cl.LaunchConfigError, match="SHA-256 mismatch.*Delete the file"):
        cl.download_hub_model(model)
    assert path.exists()


def test_bad_download_never_gets_its_final_name(hub, monkeypatch):
    model, body = hub
    monkeypatch.setattr(cl.urllib.request, "urlopen", FakeHub(b"x" * len(body)))
    with pytest.raises(cl.LaunchConfigError, match="SHA-256 mismatch"):
        cl.download_hub_model(model)
    assert list(model.folder.iterdir()) == []


def test_download_gives_up_and_keeps_the_part(hub, monkeypatch):
    model, body = hub
    monkeypatch.setattr(cl.urllib.request, "urlopen", FakeHub(body, cut=[500] * 20))
    with pytest.raises(cl.LaunchConfigError, match="Run the same command again"):
        cl.download_hub_model(model)
    assert cl._part_path(model.path(model.files[0])).stat().st_size == 500


def test_missing_repository_is_not_retried(hub, monkeypatch):
    calls = []

    def missing(req, timeout):
        calls.append(req)
        raise urllib.error.HTTPError(req.full_url, 404, "nope", {}, None)

    monkeypatch.setattr(cl.urllib.request, "urlopen", missing)
    with pytest.raises(cl.LaunchConfigError, match="HTTP 404.*HF_TOKEN"):
        cl.download_hub_model(hub[0])
    assert len(calls) == 1


@pytest.mark.parametrize("works", [True, False])
def test_hugging_face_tool_is_used_with_a_fallback(hub, monkeypatch, works):
    model, body = hub
    fake = FakeHub(body)

    def run_tool(cmd, **kwargs):
        assert cmd[1:4] == ["download", "a/b", "M-Q8_0.gguf"]
        if works:
            staging = Path(cmd[cmd.index("--local-dir") + 1])
            staging.mkdir(parents=True)
            (staging / "M-Q8_0.gguf").write_bytes(body)
        return subprocess.CompletedProcess(cmd, 0 if works else 1)

    monkeypatch.setattr(cl.shutil, "which", lambda name: "/usr/bin/hf" if name == "hf" else None)
    monkeypatch.setattr(cl.subprocess, "run", run_tool)
    monkeypatch.setattr(cl.urllib.request, "urlopen", fake)
    cl.download_hub_model(model)
    assert model.path(model.files[0]).read_bytes() == body and len(fake.requests) == (0 if works else 1)


@pytest.fixture
def tiny_pack(monkeypatch, tmp_path):
    """A real launch of a small fake model: only the server process is replaced."""
    body = b"not a gguf, but the hash is right"
    file = cl.HubFile("Tiny-Q8_0.gguf", len(body), hashlib.sha256(body).hexdigest(), "Q8_0")
    monkeypatch.setattr(cl, "MODEL_PACKS", (cl.ModelPack("tiny", "V3sr/Tiny-GGUF", (file,)),))
    monkeypatch.setattr(cl.shutil, "which", lambda name: None)
    monkeypatch.setattr(cl.urllib.request, "urlopen", FakeHub(body))
    monkeypatch.setattr(cl, "read_mem_available_bytes", lambda: 64 * cl.GIB)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    started = []
    monkeypatch.setattr(cl.subprocess, "run", lambda cmd, **kw: started.append(cmd) or subprocess.CompletedProcess(cmd, 0))
    return ["run", "tiny", "--bin-dir", str(bin_dir), "--vram-gib", "24", "--threads", "8"], bin_dir, started


def test_real_run_downloads_then_launches(tiny_pack, tmp_path, capsys):
    args, bin_dir, started = tiny_pack
    (bin_dir / ("llama-server.exe" if WINDOWS else "llama-server")).touch()
    assert cl.main(args) == 0
    model = tmp_path / "models/V3sr/Tiny-GGUF/Tiny-Q8_0.gguf"
    server = started[-1]
    assert model.is_file() and server[server.index("-m") + 1] == str(model)
    assert "http://127.0.0.1:8080/v1" in capsys.readouterr().err


def test_nothing_is_downloaded_when_the_launch_cannot_work(tiny_pack, tmp_path, monkeypatch, capsys):
    args, bin_dir, _ = tiny_pack
    assert cl.main(args) == 2 and "server binary not found" in capsys.readouterr().err
    (bin_dir / ("llama-server.exe" if WINDOWS else "llama-server")).touch()
    monkeypatch.setattr(cl, "_free_disk", lambda folder: 1000)
    assert cl.main(args) == 2 and "not enough disk space" in capsys.readouterr().err
    (tmp_path / "models").mkdir()
    (tmp_path / "models/.chonk-install").touch()
    assert cl.main(args) == 2 and "every update replaces" in capsys.readouterr().err
    assert not (tmp_path / "models/V3sr").exists()


# ---------------------------------------------------------------- doctor and clients


@pytest.fixture
def machine(monkeypatch, tmp_path):
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin/llama-server").touch()
    monkeypatch.setattr(cl, "_probe", lambda cmd: "NVIDIA GeForce RTX 3090, 8.6, 24576, 610.88")
    monkeypatch.setattr(cl, "read_mem_available_bytes", lambda: 64 * cl.GIB)
    monkeypatch.setattr(cl, "_free_disk", lambda folder: 500 * cl.GIB)
    monkeypatch.setattr(cl, "_has_vulkan_loader", lambda os_name: False)
    return ["doctor", "--os", "linux", "--bin-dir", str(tmp_path / "bin")]


def test_doctor_passes(machine, capsys):
    assert cl.main(machine) == 0
    out = capsys.readouterr().out
    assert "RTX 3090, 24.0 GiB VRAM (24GB tier), compute 8.6, driver 610.88" in out
    assert "FAIL" not in out and "warn" not in out and "Ready" in out and len(out.splitlines()) < 24


@pytest.mark.parametrize(("change", "finding", "fix"), [
    ("binary", "llama-server: not found", "scripts/install.sh"),
    ("gpu", "nvidia-smi is missing or found no GPU", "NVIDIA driver"),
    ("old_gpu", "compute capability 6.1", "7.5 or newer"),
    ("old_driver", "driver 470.10 is too old", "Update the NVIDIA driver"),
])
def test_doctor_fails_with_a_fix(machine, change, finding, fix, monkeypatch, tmp_path, capsys):
    probe = {"gpu": None, "old_gpu": "GTX 1080, 6.1, 8192, 580.1", "old_driver": "RTX 3090, 8.6, 24576, 470.10"}
    if change == "binary":
        (tmp_path / "bin/llama-server").unlink()
    else:
        monkeypatch.setattr(cl, "_probe", lambda cmd: probe[change])
    assert cl.main(machine) == 1
    out = capsys.readouterr().out
    assert finding in out and fix in out and "1 problem(s) to fix" in out


def test_doctor_low_ram_is_a_warning_and_vulkan_needs_no_nvidia(machine, monkeypatch, capsys):
    monkeypatch.setattr(cl, "read_mem_available_bytes", lambda: 4 * cl.GIB)
    assert cl.main(machine) == 0 and "[warn] free RAM: 4.00 GiB" in capsys.readouterr().out
    monkeypatch.setattr(cl, "_probe", lambda cmd: pytest.fail("no NVIDIA check is needed"))
    assert cl.main([*machine, "--backend", "vulkan"]) == 1 and "libvulkan1" in capsys.readouterr().out


def test_clients_claude_code_contract(monkeypatch, capsys):
    args = ["clients", "claude-code", "--port", "8080"]
    monkeypatch.setattr(cl, "running_server_ctx", lambda host, port: pytest.fail("-c is known"))
    assert cl.main([*args, "-c", "65536", "--os", "linux"]) == 0
    out = capsys.readouterr().out
    for line in ("ANTHROPIC_BASE_URL=http://127.0.0.1:8080", "ANTHROPIC_API_KEY=chonk", "CLAUDE_CODE_MAX_CONTEXT_TOKENS=65536"):
        assert f"export {line}\n" in out
    assert cl.main([*args, "-c", "65536", "--os", "windows"]) == 0
    assert "$env:CLAUDE_CODE_MAX_CONTEXT_TOKENS = '65536'\n" in capsys.readouterr().out
    monkeypatch.setattr(cl, "running_server_ctx", lambda host, port: 16384)
    assert cl.main([*args, "--os", "linux"]) == 0
    assert "CLAUDE_CODE_MAX_CONTEXT_TOKENS=16384\n" in capsys.readouterr().out


def test_guide_matches_the_printed_settings(capsys):
    guide = (ROOT / "docs/CLIENTS.md").read_text(encoding="utf-8")
    for os_name in ("linux", "windows"):
        assert cl.main(["clients", "claude-code", "-c", "32768", "--os", os_name]) == 0
        settings = capsys.readouterr().out.split("\n#")[0]
        assert settings in guide
    config = json.loads(guide.split("```json\n")[1].split("```")[0])
    assert config["providers"]["chonk"]["settings"]["baseURL"] == "http://127.0.0.1:8080/v1"
    assert "not yet run a full Claude Code session" in guide


# ---------------------------------------------------------------- installers


def posix_sh():
    if not WINDOWS:
        return shutil.which("sh")
    git = shutil.which("git")
    sh = Path(git).resolve().parents[1] / "bin/sh.exe" if git else None
    return str(sh) if sh and sh.is_file() else None


@pytest.mark.skipif(posix_sh() is None, reason="needs a POSIX shell")
def test_install_sh_syntax_and_dry_run():
    assert subprocess.run([posix_sh(), "-n", str(INSTALL_SH)], capture_output=True).returncode == 0
    # Piped, the way that the one-line install runs it.
    run = subprocess.run([posix_sh(), "-s", "--", "--dry-run", "--version", "v9.9.9"], input=INSTALL_SH.read_bytes(),
                         capture_output=True, check=False)
    out = run.stdout.decode()
    assert run.returncode == 0, run.stderr.decode()
    assert "releases/download/v9.9.9/SHA256SUMS.txt" in out and "linux-x64-cuda.tar.gz" in out and "chonk run nemochonk" in out


def bundle_files(server):
    return {"chonk_launch.py": (ROOT / "chonk_launch.py").read_bytes(), f"bin/{server}": b"#!/bin/sh\n"}


@pytest.fixture
def linux_box(tmp_path):
    """HOME plus a PATH where curl copies files from a folder instead of using the network."""
    web, tools, home = tmp_path / "web", tmp_path / "tools", tmp_path / "it's home"
    for folder in (web, tools, home):
        folder.mkdir()
    name = "chonk-v9.9.9-linux-x64-cuda.tar.gz"
    with tarfile.open(web / name, "w:gz") as tar:
        for path, data in bundle_files("llama-server").items():
            info = tarfile.TarInfo(f"chonk-v9.9.9/{path}")
            info.size, info.mode = len(data), 0o755
            tar.addfile(info, io.BytesIO(data))
    (web / "SHA256SUMS.txt").write_text(f"{hashlib.sha256((web / name).read_bytes()).hexdigest()}  {name}\n")
    (tools / "curl").write_text(f'#!/bin/sh\nfor a; do url="$a"; done\nwhile [ "$1" != -o ]; do shift; done\n'
                                f'exec cp "{web}/${{url##*/}}" "$2"\n')
    (tools / "nvidia-smi").write_text('#!/bin/sh\necho "NVIDIA GeForce RTX 3090, 24576"\n')
    for tool in tools.iterdir():
        tool.chmod(0o755)
    env = {"PATH": f"{tools}:/usr/bin:/bin", "HOME": str(home), "PYTHON_BIN": sys.executable}

    def install(*args):
        return subprocess.run(["sh", str(INSTALL_SH), *args], env=env, capture_output=True, text=True, check=False)

    return install, home, web / name, env


@linux_only
def test_install_sh_end_to_end(linux_box):
    install, home, _, env = linux_box
    check = install("--check-only")
    assert check.returncode == 0 and "backend=cuda" in check.stdout and list(home.iterdir()) == []
    for _ in range(2):  # the second run is an update
        run = install()
        assert run.returncode == 0, run.stderr
        assert "SHA256 verified" in run.stdout and "24.0 GiB" in run.stdout
    assert sorted(p.name for p in (home / ".local/share").iterdir()) == ["chonk"]
    shim = home / ".local/bin/chonk"
    out = subprocess.run([str(shim), "run", "nemochonk", "--dry-run"], env=env, capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
    assert "NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf" in out.stdout and ".local/share/chonk/bin/llama-server" in out.stdout
    # The shim passes its backend first, so the one that the user types wins. The launcher sets the Vulkan env.
    out = subprocess.run([str(shim), "-m", "nemochonk.gguf", "--backend", "vulkan", "--dry-run", "--json"], env=env,
                         capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
    plan = json.loads(out.stdout)
    assert plan["backend"] == "vulkan" and plan["env"]["LLAMA_NEMOCHONK_GDP3"] == "0"


@linux_only
def test_install_sh_rejects_a_changed_archive(linux_box):
    install, home, archive, _ = linux_box
    with archive.open("ab") as fh:
        fh.write(b"x")
    run = install()
    assert run.returncode == 1 and "SHA256 mismatch" in run.stderr
    assert list(home.iterdir()) == []


@linux_only
def test_install_sh_check_only_names_a_missing_python(linux_box):
    install, home, _, env = linux_box
    env["PYTHON_BIN"] = "/bin/false"
    run = install("--check-only")
    assert run.returncode == 1 and "Python 3.10 or newer" in run.stderr and list(home.iterdir()) == []


def powershell(command, **kw):
    return subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", command],
                          capture_output=True, text=True, check=False, **kw)


@windows_only
def test_install_ps1_parses_and_dry_runs():
    parse = powershell(
        "$e = $null; $t = $null; [void][System.Management.Automation.Language.Parser]::ParseFile("
        f"'{INSTALL_PS1}', [ref]$t, [ref]$e); \"$($PSVersionTable.PSVersion.Major) errors=$($e.Count)\"")
    assert parse.stdout.strip() == "5 errors=0", parse.stdout + parse.stderr
    run = powershell(f"& '{INSTALL_PS1}' -DryRun -Version v9.9.9")
    assert run.returncode == 0, run.stderr
    assert "releases/download/v9.9.9/SHA256SUMS.txt" in run.stdout and "windows-x64-cuda.zip" in run.stdout
    assert "chonk run nemochonk" in run.stdout


@windows_only
@pytest.mark.parametrize("tampered", [False, True])
def test_install_ps1_end_to_end(tmp_path, tampered):
    web, target = tmp_path / "web", tmp_path / "chonk"
    web.mkdir()
    name = "chonk-v9.9.9-windows-x64-vulkan.zip"
    with zipfile.ZipFile(web / name, "w") as z:
        for path, data in bundle_files("llama-server.exe").items():
            z.writestr(path, data)
    digest = "0" * 64 if tampered else hashlib.sha256((web / name).read_bytes()).hexdigest()
    (web / "SHA256SUMS.txt").write_text(f"{digest}  {name}\n")
    # -NoPath: a test must not edit the PATH of the user who runs it.
    run = powershell(
        "function Invoke-WebRequest($Uri, $OutFile, [switch]$UseBasicParsing) "
        f"{{ Copy-Item -LiteralPath (Join-Path '{web}' ($Uri -split '/')[-1]) -Destination $OutFile }}; "
        f"& '{INSTALL_PS1}' -Backend vulkan -NoPath -InstallDir '{target}'")
    if tampered:
        assert run.returncode != 0 and "SHA256 mismatch" in run.stderr and not target.exists()
        return
    assert run.returncode == 0, run.stderr
    assert "Added" not in run.stdout and "chonk run nemochonk" in run.stdout
    out = subprocess.run([str(target / "bin/chonk.cmd"), "run", "cascade3", "--dry-run"], capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
    assert "Nemotron-Labs-Cascade-3-30B-A3B-Q5_1-F16p.gguf" in out.stdout and r"\bin\llama-server.exe" in out.stdout


def test_changed_files_are_ascii():
    for rel in ("chonk_launch.py", "scripts/install.sh", "scripts/install.ps1", "scripts/run_chonk.sh", "docs/CLIENTS.md",
                ".gitattributes", "tests/test_v30_ux_cli_installers.py", "tests/test_v23_residency_and_ux.py", "tests/test_release_kit.py",
                "tests/test_v30_models_and_ux.py", "scripts/check_v30_seams.py", "scripts/analyze_glm54_trace.py"):
        data = (ROOT / rel).read_bytes()
        assert data.isascii(), f"{rel} has a non-ASCII character such as an en or em dash"
        if rel.endswith(".sh"):
            assert b"\r" not in data
