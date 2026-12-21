"""CPU-only tests for scripts/build_linux_cuda.sh.

Every test runs the script with --dry-run and a --src that does not exist, so
nothing is cloned or built. nvidia-smi and ldconfig are replaced by fake shell
scripts placed first on PATH, which makes the GPU and driver detection
deterministic on any host.
"""
from __future__ import annotations

from pathlib import Path
import os
import re
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
BUILD_LINUX_SH = ROOT / "scripts" / "build_linux_cuda.sh"
PINNED_SHA = "80ca635e13fe0baadbb82861e5937b0400ce7ba2"
RELEASE_ARCHS = "75;86;89;120a-real"

BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(sys.platform == "win32" or BASH is None, reason="POSIX bash test")

LIBCUDA_PRESENT = "\tlibcuda.so.1 (libc6,x86-64) => /usr/lib/x86_64-linux-gnu/libcuda.so.1"


def _write_tool(bin_dir: Path, name: str, body: str) -> None:
    tool = bin_dir / name
    tool.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8", newline="\n")
    tool.chmod(0o755)


def _run(
    tmp_path: Path,
    *args: str,
    gpu_caps: list[str] | None = None,
    nvidia_smi_fails: bool = False,
    libcuda: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run the script in dry-run mode with fake nvidia-smi/ldconfig on PATH.

    gpu_caps=None and nvidia_smi_fails=False means no nvidia-smi at all.
    """
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir(exist_ok=True)
    if nvidia_smi_fails:
        _write_tool(bin_dir, "nvidia-smi", "echo 'NVIDIA-SMI has failed' >&2\nexit 9")
    elif gpu_caps is not None:
        lines = "\n".join(f"echo '{cap}'" for cap in gpu_caps)
        _write_tool(bin_dir, "nvidia-smi", lines)
    _write_tool(bin_dir, "ldconfig", f"printf '%s\\n' '{LIBCUDA_PRESENT}'" if libcuda else "exit 0")

    # Keep the system tools the script needs, but hide any real nvidia-smi.
    sys_dirs = [d for d in os.environ.get("PATH", "").split(os.pathsep) if d]
    if gpu_caps is None and not nvidia_smi_fails:
        sys_dirs = [d for d in sys_dirs if not (Path(d) / "nvidia-smi").exists()]
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([str(bin_dir), *sys_dirs])
    for var in ("CMAKE_CUDA_ARCHITECTURES", "CMAKE_BUILD_TYPE", "BUILD_JOBS",
                "LLAMA_CPP_BASE_SHA", "LLAMA_CPP_REPO"):
        env.pop(var, None)

    src = tmp_path / "missing_src"
    return subprocess.run(
        [BASH, str(BUILD_LINUX_SH), "--dry-run", "--src", str(src), *args],
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
        cwd=str(tmp_path),
    )


def _ok(result: subprocess.CompletedProcess[str]) -> list[str]:
    assert result.returncode == 0, result.stderr
    return result.stdout.splitlines()


def _cmd_lines(lines: list[str]) -> list[str]:
    return [line for line in lines if line.startswith("+ ")]


def _configure_line(lines: list[str]) -> str:
    configure = [line for line in lines if line.startswith("+ cmake -S ")]
    assert len(configure) == 1, lines
    return configure[0]


def _archs(lines: list[str]) -> str:
    for token in _configure_line(lines).split():
        if token.startswith("-DCMAKE_CUDA_ARCHITECTURES="):
            return token.split("=", 1)[1]
    raise AssertionError("no CMAKE_CUDA_ARCHITECTURES in configure line")


def test_dry_run_fetches_pinned_sha_without_touching_disk(tmp_path: Path) -> None:
    lines = _ok(_run(tmp_path, gpu_caps=["8.6"]))
    fetch = [line for line in lines if " fetch " in line]
    assert len(fetch) == 1
    assert fetch[0].endswith(f"origin {PINNED_SHA}")
    assert "--depth 1" in fetch[0]
    assert any("checkout -q --detach FETCH_HEAD" in line for line in lines)
    assert not (tmp_path / "missing_src").exists()


def test_v1_patch_applied_and_v2_only_with_flag(tmp_path: Path) -> None:
    plain = _cmd_lines(_ok(_run(tmp_path, gpu_caps=["8.6"])))
    applies = [line for line in plain if " apply " in line]
    assert len(applies) == 1
    assert applies[0].endswith("release_bundle/chonk-v1.1.patch")
    assert "--whitespace=nowarn" in applies[0]
    assert not any("chonk-v2-broadening.patch" in line for line in plain)

    v2 = _cmd_lines(_ok(_run(tmp_path, "--v2", gpu_caps=["8.6"])))
    applies = [line for line in v2 if " apply " in line]
    assert len(applies) == 3
    assert applies[0].endswith("release_bundle/chonk-v1.1.patch")
    assert applies[1].endswith("patches/chonk-v2-broadening.patch")
    assert applies[2].endswith("patches/chonk-v2-sniper-strikes.patch")
    assert "--whitespace=error" in applies[1]
    assert "--whitespace=error" in applies[2]


def test_step_order_fetch_patch_configure_build(tmp_path: Path) -> None:
    cmds = _cmd_lines(_ok(_run(tmp_path, "--v2", gpu_caps=["8.6"])))
    idx = {
        "fetch": next(i for i, c in enumerate(cmds) if " fetch " in c),
        "v1": next(i for i, c in enumerate(cmds) if "chonk-v1.1.patch" in c),
        "v2": next(i for i, c in enumerate(cmds) if "chonk-v2-broadening.patch" in c),
        "sniper": next(i for i, c in enumerate(cmds) if "chonk-v2-sniper-strikes.patch" in c),
        "configure": next(i for i, c in enumerate(cmds) if c.startswith("+ cmake -S ")),
        "build": next(i for i, c in enumerate(cmds) if c.startswith("+ cmake --build ")),
    }
    assert idx["fetch"] < idx["v1"] < idx["v2"] < idx["sniper"] < idx["configure"] < idx["build"]
    build = cmds[idx["build"]]
    for target in ("llama-server", "llama-cli", "llama-perplexity"):
        assert target in build


def test_no_fetch_skips_git(tmp_path: Path) -> None:
    cmds = _cmd_lines(_ok(_run(tmp_path, "--no-fetch", gpu_caps=["8.6"])))
    assert not any(c.startswith("+ git ") for c in cmds)
    assert any(c.startswith("+ cmake -S ") for c in cmds)


@pytest.mark.parametrize(
    ("caps", "expected"),
    [
        (["8.6"], "86"),
        (["12.0"], "120a-real"),
        (["8.9", "8.6", "8.6"], "86;89"),
        (["8.6", "12.0"], "120a-real;86"),
        (["7.5", "12.1"], "121a-real;75"),
        (["12.1", "7.5", "12.0"], "120a-real;121a-real;75"),
    ],
)
def test_auto_arch_from_nvidia_smi(tmp_path: Path, caps: list[str], expected: str) -> None:
    lines = _ok(_run(tmp_path, gpu_caps=caps))
    assert _archs(lines) == expected
    assert f"Detected CUDA compute capability: {expected}" in lines


def test_no_nvidia_smi_falls_back_to_release_set(tmp_path: Path) -> None:
    lines = _ok(_run(tmp_path))
    assert _archs(lines) == RELEASE_ARCHS
    assert any(line.startswith("nvidia-smi unavailable") for line in lines)


def test_failing_nvidia_smi_falls_back_to_release_set(tmp_path: Path) -> None:
    lines = _ok(_run(tmp_path, nvidia_smi_fails=True))
    assert _archs(lines) == RELEASE_ARCHS


@pytest.mark.parametrize(
    ("value", "expected"),
    [("all", RELEASE_ARCHS), ("86", "86"), ("86;89", "86;89"), ("native", "native")],
)
def test_explicit_cuda_archs_override_detection(tmp_path: Path, value: str, expected: str) -> None:
    lines = _ok(_run(tmp_path, "--cuda-archs", value, gpu_caps=["12.0"]))
    assert _archs(lines) == expected
    assert not any(line.startswith("Detected CUDA") for line in lines)


def test_cuda_configure_flags(tmp_path: Path) -> None:
    configure = _configure_line(_ok(_run(tmp_path, gpu_caps=["8.6"])))
    assert "-DGGML_CUDA=ON" in configure
    assert "-DGGML_CUDA_FA_QUANTS=all" in configure
    assert "-DLLAMA_CURL=OFF" in configure
    assert "-DCMAKE_BUILD_TYPE=Release" in configure
    assert f"-B {tmp_path / 'missing_src' / 'build'}" in configure


@pytest.mark.parametrize("extra", [[], ["--vulkan"]])
def test_relocatable_rpath_matches_release_workflow(tmp_path: Path, extra: list[str]) -> None:
    configure = _configure_line(_ok(_run(tmp_path, *extra, gpu_caps=["8.6"])))
    assert "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON" in configure.split()
    assert "-DCMAKE_INSTALL_RPATH=$ORIGIN" in configure.split()

    workflow = (ROOT / ".github" / "workflows" / "release-binaries.yml").read_text(encoding="utf-8")
    assert './scripts/build_linux_cuda.sh "${args[@]}"' in workflow
    assert "-DCMAKE_BUILD_WITH_INSTALL_RPATH=" not in workflow
    assert "-DCMAKE_INSTALL_RPATH=" not in workflow


def test_vulkan_has_no_cuda_flags(tmp_path: Path) -> None:
    lines = _ok(_run(tmp_path, "--vulkan", gpu_caps=["8.6"], libcuda=False))
    configure = _configure_line(lines)
    assert "-DGGML_VULKAN=ON" in configure
    assert "-DGGML_CUDA=OFF" in configure
    assert "CMAKE_CUDA_ARCHITECTURES" not in configure
    assert "--allow-shlib-undefined" not in configure
    assert not any(line.startswith("Detected CUDA") for line in lines)


def test_missing_libcuda_adds_allow_shlib_undefined(tmp_path: Path) -> None:
    lines = _ok(_run(tmp_path, gpu_caps=["8.6"], libcuda=False))
    assert "-DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined" in _configure_line(lines)
    assert any(line.startswith("No libcuda.so.1 on this host") for line in lines)


def test_present_libcuda_links_normally(tmp_path: Path) -> None:
    lines = _ok(_run(tmp_path, gpu_caps=["8.6"], libcuda=True))
    assert "--allow-shlib-undefined" not in _configure_line(lines)


def test_jobs_and_build_dir_flags(tmp_path: Path) -> None:
    build_dir = tmp_path / "out"
    cmds = _cmd_lines(_ok(_run(tmp_path, "-j", "3", "--build-dir", str(build_dir), gpu_caps=["8.6"])))
    build = next(c for c in cmds if c.startswith("+ cmake --build "))
    assert build.startswith(f"+ cmake --build {build_dir} ")
    assert build.endswith("-j 3")
    assert f"-B {build_dir}" in _configure_line(cmds)


def test_bundle_cuda_libs_only_when_asked(tmp_path: Path) -> None:
    plain = _ok(_run(tmp_path, gpu_caps=["8.6"]))
    assert not any("libcudart" in line for line in plain)

    lines = _ok(_run(tmp_path, "--bundle-cuda-libs", gpu_caps=["8.6"]))
    cmds = _cmd_lines(lines)
    bundle = [c for c in cmds if "libcudart" in c]
    assert len(bundle) == 1
    assert "libcublasLt" in bundle[0] and "libnccl" in bundle[0]
    build_idx = next(i for i, c in enumerate(cmds) if c.startswith("+ cmake --build "))
    assert cmds.index(bundle[0]) > build_idx

    vulkan = _ok(_run(tmp_path, "--vulkan", "--bundle-cuda-libs", gpu_caps=["8.6"]))
    assert not any("libcudart" in line for line in vulkan)


def test_containerfile_builds_with_the_script() -> None:
    containerfile = ROOT / "scripts" / "Containerfile.linux-cuda"
    text = containerfile.read_text(encoding="utf-8")
    assert "FROM docker.io/nvidia/cuda:12.8.1-devel-ubuntu24.04" in text
    for pkg in ("cmake", "ninja-build", "git", "ca-certificates", "python3"):
        assert re.search(rf"^\s+{re.escape(pkg)} \\$", text, re.M), pkg
    assert 'ENTRYPOINT ["/src/scripts/build_linux_cuda.sh", "--bundle-cuda-libs"]' in text


def test_unknown_argument_exits_2(tmp_path: Path) -> None:
    result = _run(tmp_path, "--bogus", gpu_caps=["8.6"])
    assert result.returncode == 2
    assert "Unknown argument: --bogus" in result.stderr
    assert "Usage:" in result.stderr
    assert not any(line.startswith("+ ") for line in result.stdout.splitlines())


def test_help_exits_0(tmp_path: Path) -> None:
    result = _run(tmp_path, "--help")
    assert result.returncode == 0
    assert "--cuda-archs" in result.stdout
    assert "--portable" in result.stdout


def test_portable_flag_disables_native_and_locks_avx2_baseline(tmp_path: Path) -> None:
    native_cfg = _configure_line(_ok(_run(tmp_path, gpu_caps=["8.6"])))
    assert "-DGGML_NATIVE=OFF" not in native_cfg

    portable_cfg = _configure_line(_ok(_run(tmp_path, "--portable", gpu_caps=["8.6"]))).split()
    for flag in (
        "-DGGML_NATIVE=OFF",
        "-DGGML_SSE42=ON",
        "-DGGML_AVX=ON",
        "-DGGML_AVX2=ON",
        "-DGGML_FMA=ON",
        "-DGGML_F16C=ON",
        "-DGGML_BMI2=ON",
        "-DGGML_AVX_VNNI=OFF",
        "-DGGML_AVX512=OFF",
        "-DGGML_AVX512_VBMI=OFF",
        "-DGGML_AVX512_VNNI=OFF",
        "-DGGML_AVX512_BF16=OFF",
        "-DGGML_AMX_TILE=OFF",
        "-DGGML_AMX_INT8=OFF",
        "-DGGML_AMX_BF16=OFF",
    ):
        assert flag in portable_cfg, f"missing {flag} in --portable configure args"

    workflow = (ROOT / ".github" / "workflows" / "release-binaries.yml").read_text(encoding="utf-8")
    assert "--portable" in workflow
    assert "scripts/verify_linux_bundle_isa.py" in workflow


def test_native_build_warns_about_host_isa_sigill_risk(tmp_path: Path) -> None:
    # Regression guard for issue #6: a native build on a GFNI/AVX-512 host
    # bakes those instructions into libggml-cpu.so, which then SIGILLs on
    # machines without them. The script must say so before building.
    native = _run(tmp_path, gpu_caps=["8.6"])
    assert native.returncode == 0, native.stderr
    assert "warning: native CPU build (no --portable)" in native.stderr
    assert "pass --portable" in native.stderr

    portable = _run(tmp_path, "--portable", gpu_caps=["8.6"])
    assert portable.returncode == 0, portable.stderr
    assert "warning: native CPU build" not in portable.stderr

    # An explicit -DGGML_NATIVE=OFF via --cmake-arg is the same opt-out.
    explicit = _run(tmp_path, "--cmake-arg", "-DGGML_NATIVE=OFF", gpu_caps=["8.6"])
    assert explicit.returncode == 0, explicit.stderr
    assert "warning: native CPU build" not in explicit.stderr


def test_v2_0_flag_applies_consolidated_and_sparse_patches_and_enables_cuda_v2_flags(tmp_path: Path) -> None:
    lines = _ok(_run(tmp_path, "--v2.0", "--portable", "--cuda-archs", "all", gpu_caps=["8.6"]))
    cmds = _cmd_lines(lines)
    applies = [c for c in cmds if " apply " in c]
    assert len(applies) == 2
    assert applies[0].endswith("patches/chonk-v2.0.patch")
    assert applies[1].endswith("patches/nemochonk-sparse-fattn.patch")
    assert "--whitespace=nowarn" in applies[0]
    assert "--whitespace=error" in applies[1]
    assert cmds.index(applies[0]) < cmds.index(applies[1]) < cmds.index(_configure_line(lines))

    cfg = _configure_line(lines)
    assert "-DLLAMA_BUILD_COMMIT=2f2ac13f27b785c79689b4f5bd628d173b51230e" in cfg
    assert "-DCMAKE_DISABLE_FIND_PACKAGE_NCCL=ON" in cfg
    assert "-DCMAKE_CUDA_FLAGS=--threads 0" in cfg
    assert "-DCHONK_SM120A_MXFP4_TC=ON" in cfg

    # Without 120a-real (e.g. single RTX 3090 sm_86), do not force CHONK_SM120A_MXFP4_TC=ON
    cfg_3090 = _configure_line(_ok(_run(tmp_path, "--v2.0", "--portable", gpu_caps=["8.6"])))
    assert "-DLLAMA_BUILD_COMMIT=2f2ac13f27b785c79689b4f5bd628d173b51230e" in cfg_3090
    assert "-DCHONK_SM120A_MXFP4_TC=ON" not in cfg_3090


def _find_pinned_llama_repo() -> Path | None:
    candidates: list[Path] = []
    env_repo = os.environ.get("CHONK_LLAMA_SRC")
    if env_repo:
        candidates.append(Path(env_repo))
    candidates.append(ROOT / "llama_src")
    for candidate in candidates:
        if not (candidate / ".git").exists():
            continue
        check = subprocess.run(
            ["git", "-C", str(candidate), "cat-file", "-e", f"{PINNED_SHA}^{{commit}}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if check.returncode == 0:
            return candidate
    return None


def _run_prepare_v2_0(tmp_path: Path, src: Path) -> subprocess.CompletedProcess[str]:
    """Invoke prepare_source directly with fake cmake/nvcc so no compile runs."""
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir(exist_ok=True)
    _write_tool(bin_dir, "cmake", "exit 0")
    _write_tool(bin_dir, "nvcc", "exit 0")
    _write_tool(bin_dir, "nvidia-smi", "echo '8.9'")
    _write_tool(bin_dir, "ldconfig", f"printf '%s\\n' '{LIBCUDA_PRESENT}'")

    sys_dirs = [d for d in os.environ.get("PATH", "").split(os.pathsep) if d]
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([str(bin_dir), *sys_dirs])
    for var in ("CMAKE_CUDA_ARCHITECTURES", "CMAKE_BUILD_TYPE", "BUILD_JOBS",
                "LLAMA_CPP_BASE_SHA", "LLAMA_CPP_REPO"):
        env.pop(var, None)

    return subprocess.run(
        [BASH, str(BUILD_LINUX_SH), "--v2.0", "--portable", "--src", str(src), "--build-dir", str(tmp_path / "build")],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
        cwd=str(tmp_path),
    )


def test_v2_0_rerun_guard_accepts_combined_and_rejects_sparse_only(tmp_path: Path) -> None:
    repo = _find_pinned_llama_repo()
    if repo is None:
        pytest.skip("Set CHONK_LLAMA_SRC to a local checkout containing the pinned base commit")

    src = tmp_path / "llama_work"
    subprocess.run(
        ["git", "clone", "--shared", "--no-checkout", str(repo), str(src)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(["git", "-C", str(src), "checkout", "--detach", PINNED_SHA], check=True, capture_output=True)

    # First run applies consolidated v2.0 + sparse patch; second run hits the combined rerun guard.
    first = _run_prepare_v2_0(tmp_path, src)
    assert first.returncode == 0, first.stderr
    assert "Applied: chonk-v2.0.patch" in first.stdout
    assert "Applied: nemochonk-sparse-fattn.patch" in first.stdout

    second = _run_prepare_v2_0(tmp_path, src)
    assert second.returncode == 0, second.stderr
    assert "Already applied: chonk-v2.0.patch + nemochonk-sparse-fattn.patch" in second.stdout

    # Revert consolidated v2.0 in a separate clone while keeping only the 3 sparse-patched files.
    sparse_only = tmp_path / "llama_sparse_only"
    subprocess.run(
        ["git", "clone", "--shared", "--no-checkout", str(repo), str(sparse_only)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(["git", "-C", str(sparse_only), "checkout", "--detach", PINNED_SHA], check=True, capture_output=True)
    for rel in ("src/llama-graph.cpp", "src/llama-graph.h", "src/models/nemochonk.cpp"):
        shutil.copyfile(src / rel, sparse_only / rel)

    bad = _run_prepare_v2_0(tmp_path, sparse_only)
    assert bad.returncode != 0
    assert "nemochonk-sparse-fattn.patch appears applied" in bad.stderr
    assert "chonk-v2.0.patch is not completely applied" in bad.stderr
    assert "Already applied: chonk-v2.0.patch + nemochonk-sparse-fattn.patch" not in bad.stdout

    # Also verify a partial combined tree missing one non-overlapping v2.0 file is rejected.
    missing_one = tmp_path / "llama_missing_one"
    subprocess.run(
        ["git", "clone", "--shared", "--no-checkout", str(repo), str(missing_one)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(["git", "-C", str(missing_one), "checkout", "--detach", PINNED_SHA], check=True, capture_output=True)
    v2_0_first = _run_prepare_v2_0(tmp_path, missing_one)
    assert v2_0_first.returncode == 0, v2_0_first.stderr
    v2_0_patch_text = (ROOT / "patches" / "chonk-v2.0.patch").read_text(encoding="utf-8")
    non_sparse_match = re.search(
        r"^diff --git a/(?!src/llama-graph\.cpp |src/llama-graph\.h |src/models/nemochonk\.cpp )(.+?) b/\1$",
        v2_0_patch_text,
        flags=re.MULTILINE,
    )
    assert non_sparse_match is not None
    non_sparse_file = non_sparse_match.group(1)
    in_head = subprocess.run(
        ["git", "-C", str(missing_one), "cat-file", "-e", f"HEAD:{non_sparse_file}"],
        capture_output=True,
        check=False,
    )
    if in_head.returncode == 0:
        subprocess.run(
            ["git", "-C", str(missing_one), "checkout", "--", non_sparse_file],
            check=True,
            capture_output=True,
        )
    else:
        (missing_one / non_sparse_file).unlink()

    bad_partial = _run_prepare_v2_0(tmp_path, missing_one)
    assert bad_partial.returncode != 0
    assert "chonk-v2.0.patch is not completely applied" in bad_partial.stderr
