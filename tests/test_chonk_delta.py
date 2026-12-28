import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts import check_chonk_delta as delta
from scripts import chonk_mutants as mutants


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "scripts/chonk_delta.json"
M = json.loads(MANIFEST.read_text(encoding="ascii"))
WORKFLOW = ROOT / ".github/workflows/ci-preflight.yml"
PATCH = ROOT / "patches/chonk-v2.4.patch"
SLOT = M["slots"][0]
COPY = "CHONK_SUFFIX_COPY_LOCK"
SWITCH = "CHONK_SAMPLE"
FIRST = M["upstream_allowlist"][0]


def block(path, text="after", added=True):
    header = f"diff --git a/{path} b/{path}\n"
    body = "".join(f"+{line}\n" for line in text.splitlines())
    if added:
        header += f"new file mode 100644\n--- /dev/null\n+++ b/{path}\n@@ -0,0 +1,{len(text.splitlines())} @@\n"
    else:
        header += f"--- a/{path}\n+++ b/{path}\n@@ -1 +1,{len(text.splitlines())} @@\n-before\n"
    return header + body


def entry(key, default=None):
    if key in ("CHONK_EXPERT_PACK", "CHONK_PROMPT_CACHE_DIR"):
        return f'CHONK_ENV_ENTRY("{key}", "path", "{default or ""}", "free", "engine", "NONE")'
    if default is None:
        default = "0"
    ref = M["veto_refs"].get(key, "NONE")
    return f'CHONK_ENV_ENTRY("{key}", "bool", "{default}", "0..1", "test", "{ref}")'


def baseline():
    upstream = "".join(block(path, added=False) for path in M["upstream_allowlist"])
    profile = 'chonk_setenv_if_unset("CHONK_SAMPLE", "1");'
    return upstream + "".join(block(p, profile if p == delta.TURBO else "added") for p in M["baseline_added_paths"])


def candidate(*flags):
    names = set(M["dead_end_defaults_off"]) | M["veto_refs"].keys() | {SWITCH, *flags}
    entries = [entry(name) for name in sorted(names)]
    entries.extend(f'CHONK_DEAD_END_POLICY("{ref}", "{policy}", "off")'
                   for policy, ref in M["registry_policies"].items())
    entries.append('CHONK_TURBO_ENTRY("CHONK_SAMPLE", "1")')
    return baseline() + block(delta.REGISTRY, "\n".join(entries)) + "".join(
        block(path) for path in SLOT["added_engine_files"][1:])


def invoke(*args):
    return subprocess.run([sys.executable, delta.__file__, "--manifest", MANIFEST, *args],
                          text=True, capture_output=True, cwd=ROOT)


def run(tmp_path, patch=None, launcher='env = {"CHONK_SAMPLE": "1"}', workflow=None, error=None):
    for name, text in (("before", baseline()), ("after", candidate() if patch is None else patch),
                       ("launcher.py", launcher), ("workflow.yml", workflow or WORKFLOW.read_text())):
        (tmp_path / name).write_text(text, encoding="ascii", newline="\n")
    result = invoke("--patch", tmp_path / "after", "--base-patch", tmp_path / "before", "--slot", "05",
                    "--workflow", tmp_path / "workflow.yml", "--launcher", tmp_path / "launcher.py")
    assert result.returncode == int(error is not None), result.stderr
    if error:
        assert error in result.stderr, result.stderr
    else:
        assert "99 upstream, 186 added" in result.stdout


def test_manifest_and_workflow():
    assert M["schema_version"] == 1
    assert M["base_commit"] == "5090ef2882aa8c665218b633b840ef48afd186c0"
    assert M["baseline_tag"] == "public-1fba03f-04c4aaa9"
    assert M["upstream_allowlist"] == sorted(set(M["upstream_allowlist"]))
    assert len(M["upstream_allowlist"]) == 99
    assert len(set(M["baseline_added_paths"])) == M["baseline_added_count"] == 183
    assert SLOT["slot"] == "05" and SLOT["running_added_count"] == 186
    assert SLOT["max_upstream_files"] == SLOT["max_upstream_add"] == SLOT["max_upstream_del"] == 0
    assert set(M["dead_end_policies"]) == {f"DE-{n:03}" for n in range(1, 23)}
    assert len(M["required_ctests"]) == len(set(M["required_ctests"])) == 72
    assert len(M["build_targets"]) == len(set(M["build_targets"])) == 55
    assert M["slots"][1]["slot"] == "06" and M["slots"][1]["running_added_count"] == 188
    assert M["slots"][2]["slot"] == "07" and M["slots"][2]["running_added_count"] == 192
    for slot in M["slots"]:
        assert set(slot["new_ctests"]) <= set(M["required_ctests"])
        if slot["slot"] == "17":
            assert "test-chonk-bailing3-compat" in M["build_targets"]
        elif slot["slot"] == "19":
            assert {"test-chonk-chpk", "test-chonk-adaptive-spec"} <= set(M["build_targets"])
        else:
            assert set(slot["new_ctests"]) <= set(M["build_targets"])
    workflow = WORKFLOW.read_text(encoding="ascii")
    delta.workflow(workflow, M)
    assert "--slot 23a --workflow" in workflow
    assert 'CHONK_UNION_EXE="llama_build/bin/test-chonk-bailing3-compat" python3 -B tests/test_chonk_union_direct.py -v' in workflow
    assert "python3 scripts/check_chonk_delta.py --manifest scripts/chonk_delta.json" in workflow


def test_engine_asan_server_workflow():
    job = yaml.safe_load(WORKFLOW.read_text(encoding="ascii"))["jobs"]["engine-asan-server"]
    commands = "\n".join(step.get("run", "") for step in job["steps"])
    for lang in ("C", "CXX"):
        assert f'-DCMAKE_{lang}_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer -g1"' in commands
    for option in ("LLAMA_BUILD_COMMON", "LLAMA_BUILD_TOOLS", "LLAMA_BUILD_SERVER", "LLAMA_BUILD_TESTS"):
        assert f"-D{option}=ON" in commands
    assert "-DGGML_NATIVE=OFF" in commands and "-DGGML_CUDA=OFF" in commands and "-DGGML_VULKAN=OFF" in commands
    ctest_job = yaml.safe_load(WORKFLOW.read_text(encoding="ascii"))["jobs"]["engine-ctest"]
    ctest_commands = "\n".join(step.get("run", "") for step in ctest_job["steps"])
    assert "-DGGML_NATIVE=OFF" in ctest_commands
    assert 'targets=$(python3 -c \'import json; print(*json.load(open("scripts/chonk_delta.json"))["build_targets"])\')' in commands
    assert 'read -ra targets <<< "$targets"' in commands
    assert any(line.startswith("cmake --build ") and line.endswith('--target llama-server "${targets[@]}"')
               for line in commands.splitlines())
    assert 'tests=$(python3 -c \'import json; print("|".join(json.load(open("scripts/chonk_delta.json"))["required_ctests"]))\')' in commands
    assert any(line.startswith("ctest ") and '-R "^($tests)$"' in line for line in commands.splitlines())
    assert "llama-server --help" in commands
    assert commands.index("test_pack_cpk4.py --emit") < commands.index("ctest --test-dir")
    assert job["env"]["ASAN_OPTIONS"] == "detect_leaks=0:halt_on_error=1"
    assert job["env"]["UBSAN_OPTIONS"] == "print_stacktrace=1:halt_on_error=1"
    assert job["env"]["CUDA_VISIBLE_DEVICES"] == "-1"


def test_live_patch_matches_chonk_delta_manifest():
    digest = hashlib.sha256(PATCH.read_bytes()).hexdigest()
    if digest == M["baseline_patch_sha256"]:
        args = ["baseline"]
    else:
        slot = {
            "8a2d0c1d2bd21e2897acaf0cc7bda544d7ee26b422c7e11ec2b75a972effaf52": "05",
            "79df2ddc3368ec4095f87a00ffb4b8fdba330aa16f8bc82753e665e7804a6745": "06",
            "34846b53ab1272a7020d0e452b2431f20f33c80e78acd629eea57ba711fb0459": "07",
            "b31f5adeed7b4f3750b9edfd595be20334493636569399fb40f829c7aa7cbebf": "08",
            "6484a23e999fd098ef80f137571ff0f29d9e978b723ca947c6a338eb84723be9": "09",
            "d5e9d060ab7eebfe0f5e276fc1d3cace1265c307faf64e0cd100a49e4145f56e": "10",
            "eef01eaed760679a3fcc46037bfbcd5ddae9c6662c8366cc845ec0f1c9b09197": "11",
            "1e07bdbb6491d81c4025ab28e595223fab0feb5c2bce49b4716640c443449fb3": "12",
            "bc75b41c270198f35bd6a38b57bdde63519b01cccd42bdea464a8e076d335487": "13",
            "f5aa10f32d41a1c7d3627d5b75ff6bdb91898a631a5dcf48b71b310581eacada": "14",
            "bb46fccc69afa6fef4b9d148dc02cf169288a9961777e821b467933583bfca90": "15",
            "9933fa60a5eba96d9a10379bec055a2cf13ba954fafba29da2dff2f1c13b8fb7": "16",
            "38431970facfa95767028364c45b0e52edf098c54e00f2966b03c1b375c48758": "17",
            "a95029d63dfe84bf495c3f6f6deb01326f6c2d2a4cbcbd9350bbb68284435d68": "18",
            "2824ebe26d3846c5f68bb989c0106de33d26b83169ffc45fc0e498286dd576a5": "19",
            "4b2bb1b6e0795235c136e6ea3505c9e6cacec26a01495300086caad9178ea551": "19",
            "21aa089e8a71df8ce938b615f8951c80e33a4c1982a37623802ca004fa810fab": "20",
            "81b5e44767d2beebbe6d2b97f3f61821b1d33a69aecb8adbf493e286d2400364": "20",
            "6e261270d8c16600e1c8db50c64fc9a5cbc2615140a30b5922b29a6d7659fad1": "21",
            "ea594e080cccb72fc9a9348578044cc8dd27131b01a7f82aebaa97ed55560bfa": "22",
            "e3d12f6c6602aede4c5da116e51e50b09e61614331c8f0605f76b39dd8981ec9": "23",
        }.get(digest, "23a")
        if slot >= "08":
            check_slot_defaults(PATCH.read_bytes().decode(), slot, ROOT / "chonk_launch.py")
        args = [slot, "--launcher", ROOT / "chonk_launch.py"]
    result = invoke("--patch", PATCH, "--workflow", WORKFLOW, "--slot", *args)
    assert result.returncode == 0, result.stderr
    if args[0] == "23a":
        assert result.stdout.strip() == "PASS slot 23a: 109 upstream, 228 added"


def test_slot_05_preserves_every_upstream_edit():
    files = delta.parse_patch(PATCH.read_bytes().decode())
    slot = M["slots"][1]
    if slot["added_engine_files"][0] in files:
        llama_src = os.environ.get("CHONK_LLAMA_SRC")
        base_repo = Path(llama_src) if llama_src else (ROOT / "llama_src")
        if not llama_src and not (base_repo / ".git").exists():
            pytest.skip("Set CHONK_LLAMA_SRC to verify per-slot upstream line budgets against pinned base")
        slot16 = M["slots"][11]
        if slot16["added_engine_files"][0] in files:
            parent = "1fdc8788bab959a4c050fa4dbb91ad28ac16f772"
            prior17 = delta.parse_patch(delta.git("show", f"{parent}:patches/chonk-v2.4.patch", cwd=ROOT))
            paths = M["upstream_allowlist"] + slot16["added_upstream_paths"]
            slot18, slot19, slot20, slot21, slot22, slot23, slot23a = M["slots"][13:20]
            if "test_nemochonk_compact_rollback_parity" in files["tests/chonk/test-chonk-trajectory.cpp"].text:
                prior23 = delta.parse_patch(
                    delta.git("show", "9a1f4cc25163e56e0657ca60a580003151f7749e:patches/chonk-v2.4.patch", cwd=ROOT)
                )
                stats = delta.patch_stats(prior23, files, delta.upstream_paths(M, M["slots"][:20]))
                assert stats == {"src/llama-context.cpp": (1, 1)}
                delta.check_budget(stats, slot23a)
                files = prior23
            if slot23["added_engine_files"][0] in files:
                prior22 = delta.parse_patch(
                    delta.git("show", "de5e6ab4f39f4650ab181c6efa6cb281b9f4d6df:patches/chonk-v2.4.patch", cwd=ROOT)
                )
                delta.check_budget(delta.patch_stats(prior22, files, delta.upstream_paths(M, M["slots"])), slot23)
                files = prior22
            if slot22["flags"][0] in files[delta.REGISTRY].text:
                prior21 = delta.parse_patch(
                    delta.git("show", "6762c68126cd4b4f5f0494a8cbaa460f185bfe53:patches/chonk-v2.4.patch", cwd=ROOT)
                )
                stats = delta.patch_stats(prior21, files, paths + slot19["added_upstream_paths"],
                                          base_repo=base_repo, base_commit=M["base_commit"])
                delta.check_budget(stats, slot22)
                files = prior21
            if slot21["added_engine_files"][0] in files:
                prior20 = delta.parse_patch(
                    delta.git("show", "c4fdf1661aea384df4021a1667e84049a1b6c2e6:patches/chonk-v2.4.patch", cwd=ROOT)
                )
                stats = delta.patch_stats(prior20, files, paths + slot19["added_upstream_paths"],
                                          base_repo=base_repo, base_commit=M["base_commit"])
                delta.check_budget(stats, slot21)
                files = prior20
            if slot20["added_engine_files"][0] in files:
                prior19 = delta.parse_patch(
                    delta.git("show", "75c6a5afa4503dd51bc571715d2c32427eec461d:patches/chonk-v2.4.patch", cwd=ROOT)
                )
                vk = "ggml/src/ggml-vulkan/ggml-vulkan.cpp"
                pr31_vk = "be52db6c02b08db430d0d7bf8ef2bd19a2e0df5b60dd36347894e37d3f2bd5b3"
                if hashlib.sha256(json.dumps(files[vk].edits).encode()).hexdigest() == pr31_vk:
                    prior19[vk] = files[vk]
                stats = delta.patch_stats(prior19, files, paths + slot19["added_upstream_paths"],
                                          base_repo=base_repo, base_commit=M["base_commit"])
                delta.check_budget(stats, slot20)
                files = prior19
            if slot19["added_engine_files"][0] in files:
                prior18 = delta.parse_patch(
                    delta.git("show", "68e246480298150e2a309991ad6439f365b6c19c:patches/chonk-v2.4.patch", cwd=ROOT)
                )
                stats = delta.patch_stats(prior18, files, paths + slot19["added_upstream_paths"],
                                          base_repo=base_repo, base_commit=M["base_commit"])
                slot18_paths = set(slot18["allowed_upstream_paths"])
                assert slot18_paths.isdisjoint(slot19["allowed_upstream_paths"])
                delta.check_budget({p: v for p, v in stats.items() if p in slot18_paths}, slot18)
                delta.check_budget({p: v for p, v in stats.items() if p not in slot18_paths}, slot19)
                files = prior18
            elif slot18["added_engine_files"][0] in files:
                prior18 = delta.parse_patch(
                    delta.git("show", "68e246480298150e2a309991ad6439f365b6c19c:patches/chonk-v2.4.patch", cwd=ROOT)
                )
                stats = delta.patch_stats(prior18, files, paths, base_repo=base_repo, base_commit=M["base_commit"])
                delta.check_budget(stats, slot18)
                files = prior18
            stats = delta.patch_stats(prior17, files, paths, base_repo=base_repo, base_commit=M["base_commit"])
            delta.check_budget(stats, M["slots"][12])
            files = prior17
            desktop15 = delta.git("show", "d479e7e054d7b487d66f46b80f60a1e5d8c52675:patches/chonk-v2.4.patch",
                                  cwd=ROOT)
            prior16 = delta.parse_patch(desktop15)
            stats = delta.patch_stats(prior16, files, paths, base_repo=base_repo, base_commit=M["base_commit"])
            delta.check_budget(stats, slot16)
            files = prior16
        polish15_ref = delta.git("show", "1418d62d5dda1565d4e48834657f065361621e06:patches/chonk-v2.4.patch",
                                 cwd=ROOT)
        prior15_polish = delta.parse_patch(polish15_ref)
        desktop15_stats = delta.patch_stats(prior15_polish, files, M["upstream_allowlist"],
                                            base_repo=base_repo, base_commit=M["base_commit"])
        if desktop15_stats:
            delta.check_budget(desktop15_stats, {
                "slot": "15-desktop",
                "max_upstream_files": 1,
                "max_upstream_add": 38,
                "max_upstream_del": 16,
                "allowed_upstream_paths": [
                    "src/llama-moe-cache.cpp",
                ],
                "upstream_file_budgets": {
                    "src/llama-moe-cache.cpp": {"add": 38, "del": 16},
                },
            })
            files = prior15_polish
        slot15_patch = delta.git("show", "98632185aa1d0d7e1579678c539b15296d96781e:patches/chonk-v2.4.patch",
                                 cwd=ROOT)
        prior15 = delta.parse_patch(slot15_patch)
        polish15_stats = delta.patch_stats(prior15, files, M["upstream_allowlist"],
                                           base_repo=base_repo, base_commit=M["base_commit"])
        if polish15_stats:
            delta.check_budget(polish15_stats, {
                "slot": "15-polish",
                "max_upstream_files": 2,
                "max_upstream_add": 32,
                "max_upstream_del": 2,
                "allowed_upstream_paths": [
                    "src/llama-moe-cache.cpp",
                    "tools/server/server-context.cpp",
                ],
                "upstream_file_budgets": {
                    "src/llama-moe-cache.cpp": {"add": 6, "del": 0},
                    "tools/server/server-context.cpp": {"add": 26, "del": 2},
                },
            })
            files = prior15
        for index, parent in ((10, "a0ded092871443600cc2e54bd80e7b780ae2161f"),
                              (9, "89dda795846efa29a98072c053ca8d0ffc2242ce"),
                              (8, "4dbf64f88b8d62047deb5d3e488b85db004aff67"),
                              (7, "e495e6c9bbb7d29225f931ef84a037d9652b01c3"),
                              (6, "0eb58efd55e02f1537b073c5782c70e28f436b6c")):
            current = M["slots"][index]
            if current["added_engine_files"][0] not in files:
                continue
            prior = delta.parse_patch(delta.git("show", f"{parent}:patches/chonk-v2.4.patch", cwd=ROOT))
            stats = delta.patch_stats(prior, files, M["upstream_allowlist"],
                                      base_repo=base_repo, base_commit=M["base_commit"])
            delta.check_budget(stats, current)
            files = prior
        slot10_patch = delta.git("show", "0063e30457e177482e2247b82f51ec34b6c47960:patches/chonk-v2.4.patch",
                                 cwd=ROOT)
        prior10 = delta.parse_patch(slot10_patch)
        hardening_stats = delta.patch_stats(prior10, files, M["upstream_allowlist"],
                                            base_repo=base_repo, base_commit=M["base_commit"])
        if hardening_stats:
            delta.check_budget(hardening_stats, {
                "slot": "10-hardening",
                "max_upstream_files": 4,
                "max_upstream_add": 68,
                "max_upstream_del": 16,
                "allowed_upstream_paths": [
                    "conversion/bailingmoe3.py",
                    "src/llama-context.cpp",
                    "src/llama-moe-cache.h",
                    "src/llama-moe-cache.cpp",
                ],
                "upstream_file_budgets": {
                    "conversion/bailingmoe3.py": {"add": 0, "del": 2},
                    "src/llama-context.cpp": {"add": 2, "del": 2},
                    "src/llama-moe-cache.h": {"add": 1, "del": 1},
                    "src/llama-moe-cache.cpp": {"add": 65, "del": 11},
                },
            })
            files = prior10
        for index, parent in ((5, "2607b59ca673b99f406330be540ad5427eec002b"),
                              (4, "894bf0d183b8691fccec5ef28e532fb298414a0b"),
                              (3, "de4c9e76b825caeae57fcafca5b624a4b3f5a5d7")):
            current = M["slots"][index]
            if current["added_engine_files"][0] not in files:
                continue
            prior = delta.parse_patch(delta.git("show", f"{parent}:patches/chonk-v2.4.patch", cwd=ROOT))
            stats = delta.patch_stats(prior, files, M["upstream_allowlist"],
                                      base_repo=base_repo, base_commit=M["base_commit"])
            delta.check_budget(stats, current)
            files = prior
        previous = delta.parse_patch(delta.git("show", "38a9f9f969bc4e85d787e03242d32bed274d15a2:patches/chonk-v2.4.patch",
                                              cwd=ROOT))
        stats = delta.patch_stats(previous, files, M["upstream_allowlist"],
                                  base_repo=base_repo, base_commit=M["base_commit"])
        delta.check_budget(stats, slot)
        files = previous
    edits = {path: file.edits for path, file in files.items() if not file.added}
    digest = hashlib.sha256(json.dumps(edits, sort_keys=True).encode()).hexdigest()
    assert digest == M["baseline_upstream_sha256"]


def test_slot_08_manifest():
    previous = MANIFEST.read_bytes().split(b'  "slots": [\n', 1)[1].split(b',\n    {\n      "slot": "08"', 1)[0]
    assert hashlib.sha256(previous).hexdigest() == "376fac0386f469866f472e92e8d9a1ce3f18f6ce865d136a12b2f31bc5034ab3"
    slot = M["slots"][3]
    assert slot["slot"] == "08" and slot["milestone"] == "v3.0"
    assert slot["running_added_count"] == 194
    assert slot["added_engine_files"] == ["src/chonk/host-reservation.h", "tests/chonk/test-chonk-host-reservation.cpp"]
    assert slot["new_ctests"] == ["test-chonk-host-reservation"]
    assert slot["flags"] == ["CHONK_HOST_RESERVATIONS"] and slot["required_receipts"] == []
    assert (slot["max_upstream_files"], slot["max_upstream_add"], slot["max_upstream_del"]) == (2, 85, 20)
    assert slot["allowed_upstream_paths"] == ["src/llama-model.cpp", "src/llama-moe-cache.cpp"]


@pytest.mark.parametrize("model,cache,third,error", [
    ((31, 6), (54, 14), False, None),
    ((32, 0), (0, 0), False, "src/llama-model.cpp: +32/-0"),
    ((0, 0), (55, 0), False, "src/llama-moe-cache.cpp: +55/-0"),
    ((0, 7), (0, 0), False, "src/llama-model.cpp: +0/-7"),
    ((0, 0), (0, 15), False, "src/llama-moe-cache.cpp: +0/-15"),
    ((1, 0), (1, 0), True, "disallowed ['src/llama-context.cpp']"),
])
def test_slot_08_export(tmp_path, model, cache, third, error):
    check_slot_export(tmp_path, 3, {
        "src/llama-model.cpp": model,
        "src/llama-moe-cache.cpp": cache,
        "src/llama-context.cpp": (int(third), 0),
    }, error)


def test_slot_09_manifest():
    previous = MANIFEST.read_bytes().split(b'  "slots": [\n', 1)[1].split(b',\n    {\n      "slot": "09"', 1)[0]
    assert hashlib.sha256(previous).hexdigest() == "6926677c25e1edca2ca9c5b3e85ed890e0355cd7e50d0377c2192981385d46a0"
    slot = M["slots"][4]
    assert slot["slot"] == "09" and slot["milestone"] == "v3.0"
    assert slot["running_added_count"] == 196
    assert slot["added_engine_files"] == ["src/chonk/read-ticket.h", "tests/chonk/test-chonk-nvme-pipeline.cpp"]
    assert slot["new_ctests"] == ["test-chonk-nvme-pipeline"]
    assert slot["flags"] == ["CHONK_TIER_ENGINE"] and slot["required_receipts"] == []
    assert (slot["max_upstream_files"], slot["max_upstream_add"], slot["max_upstream_del"]) == (1, 126, 32)
    assert slot["allowed_upstream_paths"] == ["src/llama-moe-cache.cpp"]
    assert slot["upstream_file_budgets"] == {"src/llama-moe-cache.cpp": {"add": 126, "del": 32}}


@pytest.mark.parametrize("model,cache,error", [
    ((0, 0), (126, 32), None),
    ((0, 0), (127, 0), "1 files +127/-0"),
    ((0, 0), (0, 33), "1 files +0/-33"),
    ((1, 0), (1, 0), "disallowed ['src/llama-model.cpp']"),
])
def test_slot_09_export(tmp_path, model, cache, error):
    check_slot_export(tmp_path, 4, {"src/llama-model.cpp": model, "src/llama-moe-cache.cpp": cache}, error)


def test_slot_10_manifest():
    previous = MANIFEST.read_bytes().split(b'  "slots": [\n', 1)[1].split(b',\n    {\n      "slot": "10"', 1)[0]
    assert hashlib.sha256(previous).hexdigest() == "8af85222d2b5e37ba9ac2587ca22c5d989bc5f137bac081218e279f5f9c7a5a3"
    slot = M["slots"][5]
    assert slot["slot"] == "10" and slot["milestone"] == "v3.0"
    assert slot["running_added_count"] == 198
    assert slot["added_engine_files"] == ["src/chonk/prefill-admission.h", "tests/chonk/test-chonk-prefill-tier.cpp"]
    assert slot["new_ctests"] == ["test-chonk-prefill-tier"]
    assert slot["flags"] == ["CHONK_PREFILL_TIER"] and slot["required_receipts"] == []
    assert (slot["max_upstream_files"], slot["max_upstream_add"], slot["max_upstream_del"]) == (3, 106, 13)
    budgets = {
        "src/llama-context.cpp": {"add": 26, "del": 3},
        "src/llama-moe-cache.h": {"add": 6, "del": 0},
        "src/llama-moe-cache.cpp": {"add": 74, "del": 10},
    }
    assert slot["allowed_upstream_paths"] == list(budgets)
    assert slot["upstream_file_budgets"] == budgets


@pytest.mark.parametrize("changes,error", [
    ({"src/llama-context.cpp": (26, 3), "src/llama-moe-cache.h": (6, 0), "src/llama-moe-cache.cpp": (74, 10)}, None),
    ({"src/llama-context.cpp": (27, 0)}, "src/llama-context.cpp: +27/-0"),
    ({"src/llama-moe-cache.h": (7, 0)}, "src/llama-moe-cache.h: +7/-0"),
    ({"src/llama-moe-cache.cpp": (75, 0)}, "src/llama-moe-cache.cpp: +75/-0"),
    ({"src/llama-context.cpp": (0, 4)}, "src/llama-context.cpp: +0/-4"),
    ({"src/llama-moe-cache.h": (0, 1)}, "src/llama-moe-cache.h: +0/-1"),
    ({"src/llama-moe-cache.cpp": (0, 11)}, "src/llama-moe-cache.cpp: +0/-11"),
    ({"src/llama-context.cpp": (1, 0), "src/llama-moe-cache.h": (1, 0), "src/llama-moe-cache.cpp": (1, 0),
      "src/llama-model.cpp": (1, 0)}, "4 files +4/-0, disallowed ['src/llama-model.cpp']"),
])
def test_slot_10_export(tmp_path, changes, error):
    check_slot_export(tmp_path, 5, changes, error)


def test_slot_11_manifest():
    prior = MANIFEST.read_bytes().split(b'  "slots": [\n', 1)[1].split(b',\n    {\n      "slot": "11"', 1)[0]
    assert hashlib.sha256(prior).hexdigest() == "f34f3fcbb5a53f8be6130873d3519cc9af1194fcc3b73faa4f54f3b675a4be6d"
    slot = M["slots"][6]
    assert slot["slot"] == "11" and slot["running_added_count"] == 200
    assert slot["added_engine_files"] == ["src/chonk/prefetch-credit.h", "tests/chonk/test-chonk-prefetch-credit.cpp"]
    assert slot["flags"] == ["CHONK_PREDICTIVE_BUDGET"] and slot["new_ctests"] == ["test-chonk-prefetch-credit"]
    assert slot["allowed_upstream_paths"] == ["src/llama-moe-cache.cpp"]
    assert slot["upstream_file_budgets"] == {"src/llama-moe-cache.cpp": {"add": 58, "del": 12}}


@pytest.mark.parametrize("plus,minus,error", [(58, 12, None), (59, 12, "+59/-12"), (58, 13, "+58/-13")])
def test_slot_11_export(tmp_path, plus, minus, error):
    check_slot_export(tmp_path, 6, {"src/llama-moe-cache.cpp": (plus, minus)}, error)


def test_slot_12_manifest():
    prior = MANIFEST.read_bytes().split(b'  "slots": [\n', 1)[1].split(b',\n    {\n      "slot": "12"', 1)[0]
    assert hashlib.sha256(prior).hexdigest() == "cca1fec3da4750cc9cab6c9ad32ea8a1e411eeb6d85f267af5e2aff2d741acb3"
    slot = M["slots"][7]
    assert slot["slot"] == "12" and slot["milestone"] == "v3.0"
    assert slot["running_added_count"] == 202
    assert slot["added_engine_files"] == ["common/chonk-spec-union.h", "tests/chonk/test-chonk-spec-union.cpp"]
    assert slot["new_ctests"] == ["test-chonk-spec-union"]
    assert slot["flags"] == ["CHONK_SPEC_UNION"] and slot["required_receipts"] == []
    assert (slot["max_upstream_files"], slot["max_upstream_add"], slot["max_upstream_del"]) == (3, 113, 32)
    budgets = {
        "common/speculative.h": {"add": 5, "del": 0},
        "common/speculative.cpp": {"add": 76, "del": 26},
        "tools/server/server-context.cpp": {"add": 32, "del": 6},
    }
    assert slot["allowed_upstream_paths"] == list(budgets)
    assert slot["upstream_file_budgets"] == budgets


@pytest.mark.parametrize("changes,error", [
    ({"common/speculative.h": (5, 0), "common/speculative.cpp": (76, 26), "tools/server/server-context.cpp": (32, 6)}, None),
    ({"common/speculative.h": (6, 0)}, "common/speculative.h: +6/-0"),
    ({"common/speculative.h": (0, 1)}, "common/speculative.h: +0/-1"),
    ({"common/speculative.cpp": (77, 0)}, "common/speculative.cpp: +77/-0"),
    ({"common/speculative.cpp": (0, 27)}, "common/speculative.cpp: +0/-27"),
    ({"tools/server/server-context.cpp": (33, 0)}, "tools/server/server-context.cpp: +33/-0"),
    ({"tools/server/server-context.cpp": (0, 7)}, "tools/server/server-context.cpp: +0/-7"),
    ({"src/llama-context.cpp": (1, 0)}, "disallowed ['src/llama-context.cpp']"),
])
def test_slot_12_export(tmp_path, changes, error):
    check_slot_export(tmp_path, 7, changes, error)


def test_slot_13_manifest():
    prior = MANIFEST.read_bytes().split(b'  "slots": [\n', 1)[1].split(b',\n    {\n      "slot": "13"', 1)[0]
    assert hashlib.sha256(prior).hexdigest() == "78365263e0ed0b79a1787033435d17b3a508b2f70604661434cee1011fe13a1f"
    slot = M["slots"][8]
    assert slot["slot"] == "13" and slot["milestone"] == "v3.0"
    assert slot["running_added_count"] == 204
    assert slot["added_engine_files"] == ["src/chonk/expert-pack.h", "tests/chonk/test-chonk-expert-pack.cpp"]
    assert slot["new_ctests"] == ["test-chonk-expert-pack"]
    assert slot["flags"] == ["CHONK_EXPERT_PACK"] and slot["required_receipts"] == []
    assert (slot["max_upstream_files"], slot["max_upstream_add"], slot["max_upstream_del"]) == (1, 64, 8)
    assert slot["allowed_upstream_paths"] == ["src/llama-moe-cache.cpp"]
    assert slot["upstream_file_budgets"] == {"src/llama-moe-cache.cpp": {"add": 64, "del": 8}}


@pytest.mark.parametrize("changes,error", [
    ({"src/llama-moe-cache.cpp": (64, 8)}, None),
    ({"src/llama-moe-cache.cpp": (65, 0)}, "1 files +65/-0"),
    ({"src/llama-moe-cache.cpp": (0, 9)}, "1 files +0/-9"),
    ({"src/llama-context.cpp": (1, 0)}, "disallowed ['src/llama-context.cpp']"),
])
def test_slot_13_export(tmp_path, changes, error):
    check_slot_export(tmp_path, 8, changes, error)


def test_slot_14_manifest():
    prior = MANIFEST.read_bytes().split(b'  "slots": [\n', 1)[1].split(b',\n    {\n      "slot": "14"', 1)[0]
    assert hashlib.sha256(prior).hexdigest() == "ff2b379f14548b4b1a90f33bcf0660193eafd289b8944ec63b02b924a5ebbff0"
    slot = M["slots"][9]
    assert slot["slot"] == "14" and slot["milestone"] == "v3.0"
    assert slot["running_added_count"] == 206
    assert slot["added_engine_files"] == ["ggml/src/ggml-cuda/chonk/slot14.cuh", "ggml/src/ggml-cuda/chonk/mmvq-strip.cuh"]
    assert slot["new_ctests"] == [] and slot["required_receipts"] == []
    assert slot["flags"] == ["CHONK_MMVQ_STRIP", "CHONK_CSA_INDIRECT"]
    assert (slot["max_upstream_files"], slot["max_upstream_add"], slot["max_upstream_del"]) == (4, 133, 6)
    budgets = {
        "ggml/src/ggml-cuda/mmvq.cu": {"add": 10, "del": 0},
        "ggml/src/ggml-cuda/lightning-indexer.cu": {"add": 84, "del": 4},
        "ggml/src/ggml-cuda/fusion.cu": {"add": 23, "del": 0},
        "src/models/bailingmoe3.cpp": {"add": 16, "del": 2},
    }
    assert slot["allowed_upstream_paths"] == list(budgets)
    assert slot["upstream_file_budgets"] == budgets


@pytest.mark.parametrize("changes,error", [
    ({
        "ggml/src/ggml-cuda/mmvq.cu": (10, 0),
        "ggml/src/ggml-cuda/lightning-indexer.cu": (84, 4),
        "ggml/src/ggml-cuda/fusion.cu": (23, 0),
        "src/models/bailingmoe3.cpp": (16, 2),
    }, None),
    ({"ggml/src/ggml-cuda/mmvq.cu": (11, 0)}, "mmvq.cu: +11/-0"),
    ({"ggml/src/ggml-cuda/mmvq.cu": (0, 1)}, "mmvq.cu: +0/-1"),
    ({"ggml/src/ggml-cuda/lightning-indexer.cu": (85, 0)}, "lightning-indexer.cu: +85/-0"),
    ({"ggml/src/ggml-cuda/lightning-indexer.cu": (0, 5)}, "lightning-indexer.cu: +0/-5"),
    ({"ggml/src/ggml-cuda/fusion.cu": (24, 0)}, "fusion.cu: +24/-0"),
    ({"ggml/src/ggml-cuda/fusion.cu": (0, 1)}, "fusion.cu: +0/-1"),
    ({"src/models/bailingmoe3.cpp": (17, 0)}, "bailingmoe3.cpp: +17/-0"),
    ({"src/models/bailingmoe3.cpp": (0, 3)}, "bailingmoe3.cpp: +0/-3"),
    ({"src/llama-context.cpp": (1, 0)}, "disallowed ['src/llama-context.cpp']"),
])
def test_slot_14_export(tmp_path, changes, error):
    check_slot_export(tmp_path, 9, changes, error)


def test_slot_15_manifest():
    prior = MANIFEST.read_bytes().split(b'  "slots": [\n', 1)[1].split(b',\n    {\n      "slot": "15"', 1)[0]
    assert hashlib.sha256(prior).hexdigest() == "0624757c80fbc29d30a8f903d7dfa7fa0329a0f9e1270db08a1b8a0d5f6cab1b"
    slot = M["slots"][10]
    assert slot["slot"] == "15" and slot["milestone"] == "v3.0"
    assert slot["running_added_count"] == 209
    assert slot["added_engine_files"] == [
        "src/chonk/nvme-linux.cpp", "src/chonk/nvme-reader.h", "tests/chonk/test-chonk-linux-reader.cpp",
    ]
    assert slot["new_ctests"] == ["test-chonk-linux-reader"] and slot["required_receipts"] == []
    for fault in ("setup", "direct", "register", "submit", "zero"):
        assert f"test-chonk-linux-reader-{fault}" in M["required_ctests"]
    assert slot["flags"] == ["CHONK_NVME_READ_FIXED"]
    assert (slot["max_upstream_files"], slot["max_upstream_add"], slot["max_upstream_del"]) == (4, 118, 10)
    budgets = {
        "src/CMakeLists.txt": {"add": 46, "del": 0},
        "src/llama-model.cpp": {"add": 19, "del": 0},
        "src/llama-model.h": {"add": 5, "del": 0},
        "src/llama-moe-cache.cpp": {"add": 48, "del": 10},
    }
    assert slot["allowed_upstream_paths"] == list(budgets)
    assert slot["upstream_file_budgets"] == budgets


@pytest.mark.parametrize("changes,error", [
    ({
        "src/CMakeLists.txt": (46, 0),
        "src/llama-model.cpp": (19, 0),
        "src/llama-model.h": (5, 0),
        "src/llama-moe-cache.cpp": (48, 10),
    }, None),
    ({"src/CMakeLists.txt": (47, 0)}, "CMakeLists.txt: +47/-0"),
    ({"src/CMakeLists.txt": (0, 1)}, "CMakeLists.txt: +0/-1"),
    ({"src/llama-model.cpp": (20, 0)}, "llama-model.cpp: +20/-0"),
    ({"src/llama-model.cpp": (0, 1)}, "llama-model.cpp: +0/-1"),
    ({"src/llama-model.h": (6, 0)}, "llama-model.h: +6/-0"),
    ({"src/llama-model.h": (0, 1)}, "llama-model.h: +0/-1"),
    ({"src/llama-moe-cache.cpp": (49, 0)}, "llama-moe-cache.cpp: +49/-0"),
    ({"src/llama-moe-cache.cpp": (0, 11)}, "1 files +0/-11"),
    ({"src/llama-context.cpp": (1, 0)}, "disallowed ['src/llama-context.cpp']"),
])
def test_slot_15_export(tmp_path, changes, error):
    check_slot_export(tmp_path, 10, changes, error)


def test_slot_16_manifest():
    prior = MANIFEST.read_bytes().split(b'  "slots": [\n', 1)[1].split(b',\n    {\n      "slot": "16"', 1)[0]
    assert hashlib.sha256(prior).hexdigest() == "959d4d7661122eb6403c01e3cbe53305a35eeb52918ef5904301058233426d27"
    slot = M["slots"][11]
    assert slot["slot"] == "16" and slot["milestone"] == "v2.6"
    assert slot["running_added_count"] == 211
    assert slot["added_engine_files"] == ["src/chonk/fast-startup.h", "tests/chonk/test-chonk-fast-startup.cpp"]
    assert slot["new_ctests"] == ["test-chonk-fast-startup"] and slot["required_receipts"] == []
    assert slot["flags"] == ["CHONK_FAST_STARTUP"]
    assert (slot["max_upstream_files"], slot["max_upstream_add"], slot["max_upstream_del"]) == (17, 248, 35)
    assert slot["added_upstream_paths"] == ["src/llama-ext.h", "src/llama-model-loader.h", "src/llama.cpp"]
    paths = set(M["upstream_allowlist"] + slot["added_upstream_paths"])
    assert len(paths) == 102
    budgets = {
        "common/common.cpp": {"add": 8, "del": 4},
        "common/fit.cpp": {"add": 2, "del": 0},
        "common/fit.h": {"add": 1, "del": 0},
        "include/llama.h": {"add": 2, "del": 0},
        "src/llama-context.cpp": {"add": 13, "del": 2},
        "src/llama-context.h": {"add": 1, "del": 0},
        "src/llama-ext.h": {"add": 1, "del": 0},
        "src/llama-model-loader.cpp": {"add": 33, "del": 9},
        "src/llama-model-loader.h": {"add": 7, "del": 2},
        "src/llama-model.cpp": {"add": 38, "del": 5},
        "src/llama-model.h": {"add": 4, "del": 0},
        "src/llama-moe-cache.cpp": {"add": 106, "del": 11},
        "src/llama-moe-cache.h": {"add": 1, "del": 0},
        "src/llama.cpp": {"add": 12, "del": 2},
        "tools/server/server-context.cpp": {"add": 7, "del": 0},
        "tools/server/server-queue.cpp": {"add": 7, "del": 0},
        "tools/server/server-queue.h": {"add": 5, "del": 0},
    }
    assert slot["allowed_upstream_paths"] == list(budgets)
    assert slot["upstream_file_budgets"] == budgets


@pytest.mark.parametrize("changes,error", [
    ({p: (b["add"], b["del"]) for p, b in M["slots"][11]["upstream_file_budgets"].items()}, None),
    ({"src/llama-ext.h": (2, 0)}, "llama-ext.h: +2/-0"),
    ({"src/llama-model-loader.h": (7, 3)}, "llama-model-loader.h: +7/-3"),
    ({"src/llama-moe-cache.cpp": (107, 0)}, "llama-moe-cache.cpp: +107/-0"),
    ({"src/CMakeLists.txt": (1, 0)}, "disallowed ['src/CMakeLists.txt']"),
    ({"src/llama.cpp": (0, 0)}, "upstream paths: missing ['src/llama.cpp']"),
])
def test_slot_16_export(tmp_path, changes, error):
    check_slot_export(tmp_path, 11, changes, error)


def test_slot_17_manifest():
    prior = MANIFEST.read_bytes().split(b'  "slots": [\n', 1)[1].split(b',\n    {\n      "slot": "17"', 1)[0]
    assert hashlib.sha256(prior).hexdigest() == "47fae466d750cfba572054f5682b90cf9e013d4c6c3688434f3bb9c61b50c6dd"
    slot = M["slots"][12]
    assert slot["slot"] == "17" and slot["milestone"] == "v2.6"
    assert slot["running_added_count"] == 211 and slot["added_engine_files"] == []
    assert slot["new_ctests"] == ["test-chonk-union-direct", "test-chonk-union-oracle", "test-chonk-union-off"]
    assert slot["flags"] == ["CHONK_SPEC_UNION_ORACLE"] and slot["required_receipts"] == []
    assert (slot["max_upstream_files"], slot["max_upstream_add"], slot["max_upstream_del"]) == (4, 48, 8)
    budgets = {
        "common/speculative.cpp": {"add": 7, "del": 1},
        "src/llama-context.cpp": {"add": 9, "del": 0},
        "src/models/bailingmoe3.cpp": {"add": 17, "del": 2},
        "tools/server/server-context.cpp": {"add": 15, "del": 5},
    }
    assert slot["allowed_upstream_paths"] == list(budgets)
    assert slot["upstream_file_budgets"] == budgets


@pytest.mark.parametrize("changes,error", [
    ({p: (b["add"], b["del"]) for p, b in M["slots"][12]["upstream_file_budgets"].items()}, None),
    ({"common/speculative.cpp": (8, 1)}, "speculative.cpp: +8/-1"),
    ({"src/llama-context.cpp": (9, 1)}, "llama-context.cpp: +9/-1"),
    ({"src/models/bailingmoe3.cpp": (18, 2)}, "bailingmoe3.cpp: +18/-2"),
    ({"tools/server/server-context.cpp": (15, 6)}, "server-context.cpp: +15/-6"),
    ({"src/CMakeLists.txt": (1, 0)}, "disallowed ['src/CMakeLists.txt']"),
])
def test_slot_17_export(tmp_path, changes, error):
    check_slot_export(tmp_path, 12, changes, error)


def test_slot_18_manifest():
    prior = MANIFEST.read_bytes().split(b'  "slots": [\n', 1)[1].split(b',\n    {\n      "slot": "18"', 1)[0]
    assert hashlib.sha256(prior).hexdigest() == "9ebe071bd27ec4b619880e40a6ddfa89ee2289089a94c8d5625292105d49321a"
    slot = M["slots"][13]
    assert slot["slot"] == "18" and slot["milestone"] == "v2.6"
    assert slot["running_added_count"] == 214
    assert slot["added_engine_files"] == [
        "ggml/src/ggml-cuda/chonk/iq-lop3-gemv.cuh",
        "src/chonk/vram-rpb-admit.h",
        "tests/chonk/test-chonk-v26-gemv-rpb.cpp",
    ]
    assert slot["new_ctests"] == ["test-chonk-v26-gemv-rpb"]
    assert slot["flags"] == ["CHONK_IQ_LOP3_GEMV", "CHONK_VRAM_RPB_ADMIT"]
    assert slot["required_receipts"] == []
    assert (slot["max_upstream_files"], slot["max_upstream_add"], slot["max_upstream_del"]) == (2, 42, 2)
    budgets = {
        "ggml/src/ggml-cuda/mmvq.cu": {"add": 13, "del": 0},
        "src/llama-moe-cache.cpp": {"add": 29, "del": 2},
    }
    assert slot["allowed_upstream_paths"] == list(budgets)
    assert slot["upstream_file_budgets"] == budgets


@pytest.mark.parametrize("changes,error", [
    ({"ggml/src/ggml-cuda/mmvq.cu": (13, 0), "src/llama-moe-cache.cpp": (29, 2)}, None),
    ({"ggml/src/ggml-cuda/mmvq.cu": (14, 0)}, "mmvq.cu: +14/-0"),
    ({"ggml/src/ggml-cuda/mmvq.cu": (0, 1)}, "mmvq.cu: +0/-1"),
    ({"src/llama-moe-cache.cpp": (30, 2)}, "llama-moe-cache.cpp: +30/-2"),
    ({"src/llama-moe-cache.cpp": (29, 3)}, "1 files +29/-3"),
    ({"ggml/src/ggml-cuda/mmvq.cu": (14, 0), "src/llama-moe-cache.cpp": (29, 2)}, "2 files +43/-2"),
    ({"src/CMakeLists.txt": (1, 0)}, "disallowed ['src/CMakeLists.txt']"),
])
def test_slot_18_export(tmp_path, changes, error):
    check_slot_export(tmp_path, 13, changes, error)


def test_slot_19_manifest():
    prior = MANIFEST.read_bytes().split(b'  "slots": [\n', 1)[1].split(b',\n    {\n      "slot": "19"', 1)[0]
    assert hashlib.sha256(prior).hexdigest() == "638c23df6bccb64c1761ca562935ad9db50a0737db617eff7a79a9d404b90a9e"
    slot = M["slots"][14]
    assert slot["slot"] == "19" and slot["milestone"] == "v2.6"
    assert (len(delta.upstream_paths(M, M["slots"][:15])), slot["running_added_count"]) == (109, 223)
    vk = "ggml/src/ggml-vulkan/"
    shaders = vk + "vulkan-shaders/"
    assert shaders in M["new_file_prefixes"]
    assert slot["added_engine_files"] == [
        "common/chonk-adaptive-spec.h",
        "common/chonk-chpk-mamba.hpp",
        "common/chonk-chpk.hpp",
        shaders + "count_experts_tiny.comp",
        shaders + "mul_mat_vecq_id_grouped.comp",
        "tests/chonk/31-chpk.cmake",
        "tests/chonk/40-adaptive-spec.cmake",
        "tests/chonk/test-chonk-adaptive-spec.cpp",
        "tests/chonk/test-chonk-chpk.cpp",
    ]
    assert slot["new_ctests"] == ["test-chonk-chpk", "test-chonk-adaptive-spec"] + [
        f"test-chonk-adaptive-spec-{spec}-union-{union}" for spec in (0, 1, 10) for union in (0, 1)
    ]
    assert slot["flags"] == [
        "CHONK_ADAPTIVE_SPEC", "CHONK_EXPERT_PACK_VERIFY_READS", "CHONK_PROMPT_CACHE_DIR",
        "GGML_VK_IQ_GROUPED", "GGML_VK_XE2_CM1_I8",
    ]
    assert slot["required_receipts"] == []
    assert (slot["max_upstream_files"], slot["max_upstream_add"], slot["max_upstream_del"]) == (10, 397, 36)
    budgets = {
        "common/speculative.cpp": {"add": 94, "del": 3},
        "common/speculative.h": {"add": 2, "del": 0},
        vk + "ggml-vulkan-buffers.cpp": {"add": 10, "del": 9},
        vk + "ggml-vulkan-common.h": {"add": 7, "del": 3},
        vk + "ggml-vulkan-types.h": {"add": 4, "del": 0},
        vk + "ggml-vulkan.cpp": {"add": 186, "del": 9},
        shaders + "mul_mmq_cm1.comp": {"add": 31, "del": 3},
        shaders + "mul_mmq_cm1_funcs.glsl": {"add": 7, "del": 4},
        shaders + "vulkan-shaders-gen.cpp": {"add": 5, "del": 0},
        "tools/server/server-context.cpp": {"add": 51, "del": 5},
    }
    assert slot["added_upstream_paths"] == [path for path in budgets if path.startswith(vk)]
    assert slot["allowed_upstream_paths"] == list(budgets)
    assert slot["upstream_file_budgets"] == budgets


@pytest.mark.parametrize("added,deleted,error", [
    (94, 3, None),
    (95, 3, "10 files +398/-36"),
    (94, 4, "10 files +397/-37"),
])
def test_slot_19_export_limits(tmp_path, added, deleted, error):
    changes = {p: (b["add"], b["del"]) for p, b in M["slots"][14]["upstream_file_budgets"].items()}
    changes["common/speculative.cpp"] = (added, deleted)
    check_slot_export(tmp_path, 14, changes, error)


@pytest.mark.parametrize("changes,error", [
    ({}, None),
    ({"common/speculative.cpp": (95, 0)}, "speculative.cpp: +95/-0"),
    ({"ggml/src/ggml-vulkan/ggml-vulkan.cpp": (186, 10)}, "ggml-vulkan.cpp: +186/-10"),
    ({"src/CMakeLists.txt": (1, 0)}, "disallowed ['src/CMakeLists.txt']"),
    ({"ggml/src/ggml-vulkan/ggml-vulkan-types.h": (0, 0)}, "upstream paths: missing"),
])
def test_slot_19_export(tmp_path, changes, error):
    check_slot_export(tmp_path, 14, changes, error)


def test_slot_20_manifest():
    prior = MANIFEST.read_bytes().split(b'  "slots": [\n', 1)[1].split(b',\n    {\n      "slot": "20"', 1)[0]
    assert hashlib.sha256(prior).hexdigest() == "6250831e0e8f96049713bb79d19608564b8000376b94a87e10fcc40da11c0045"
    slot = M["slots"][15]
    assert slot["slot"] == "20" and slot["milestone"] == "v2.5.1"
    assert (len(delta.upstream_paths(M, M["slots"][:16])), slot["running_added_count"]) == (109, 225)
    assert slot["added_engine_files"] == [
        "src/chonk/prefill-mixed-banks.h",
        "tests/chonk/test-chonk-prefill-mixed-banks.cpp",
    ]
    assert slot["new_ctests"] == ["test-chonk-prefill-mixed-banks"]
    assert slot["flags"] == ["CHONK_PREFILL_STREAM_MIXED"]
    assert slot["required_receipts"] == []
    assert (slot["max_upstream_files"], slot["max_upstream_add"], slot["max_upstream_del"]) == (1, 148, 20)
    assert slot["allowed_upstream_paths"] == ["src/llama-moe-cache.cpp"]
    assert slot["upstream_file_budgets"] == {"src/llama-moe-cache.cpp": {"add": 148, "del": 20}}


@pytest.mark.parametrize("changes,error", [
    ({"src/llama-moe-cache.cpp": (148, 20)}, None),
    ({"src/llama-moe-cache.cpp": (149, 20)}, "1 files +149/-20"),
    ({"src/llama-moe-cache.cpp": (148, 21)}, "1 files +148/-21"),
    ({"src/CMakeLists.txt": (1, 0)}, "disallowed ['src/CMakeLists.txt']"),
])
def test_slot_20_export(tmp_path, changes, error):
    check_slot_export(tmp_path, 15, changes, error)


def test_slot_21_manifest():
    prior = MANIFEST.read_bytes().split(b'  "slots": [\n', 1)[1].split(b',\n    {\n      "slot": "21"', 1)[0]
    assert hashlib.sha256(prior).hexdigest() == "db1bf1f96f2a68a3b1ee3ad15781dbd020be4add496e7f868030d66c75f33bdc"
    slot = M["slots"][16]
    assert slot["slot"] == "21" and slot["milestone"] == "v2.6"
    assert (len(delta.upstream_paths(M, M["slots"][:17])), slot["running_added_count"]) == (109, 226)
    assert slot["added_engine_files"] == ["src/chonk/moe-stats-guard.h"]
    assert slot["new_ctests"] == slot["flags"] == slot["required_receipts"] == []
    assert "test-chonk-issue7-fixes" in M["required_ctests"]
    assert (slot["max_upstream_files"], slot["max_upstream_add"], slot["max_upstream_del"]) == (2, 52, 38)
    assert slot["allowed_upstream_paths"] == ["src/llama-moe-cache.cpp", "tools/server/server-context.cpp"]
    assert slot["upstream_file_budgets"] == {
        "src/llama-moe-cache.cpp": {"add": 51, "del": 37},
        "tools/server/server-context.cpp": {"add": 1, "del": 1},
    }


@pytest.mark.parametrize("changes,error", [
    ({"src/llama-moe-cache.cpp": (51, 37), "tools/server/server-context.cpp": (1, 1)}, None),
    ({"src/llama-moe-cache.cpp": (52, 37)}, "llama-moe-cache.cpp: +52/-37"),
    ({"tools/server/server-context.cpp": (1, 2)}, "server-context.cpp: +1/-2"),
    ({"src/CMakeLists.txt": (1, 0)}, "disallowed ['src/CMakeLists.txt']"),
])
def test_slot_21_export(tmp_path, changes, error):
    check_slot_export(tmp_path, 16, changes, error)


def test_slot_22_manifest():
    prior = MANIFEST.read_bytes().split(b'  "slots": [\n', 1)[1].split(b',\n    {\n      "slot": "22"', 1)[0]
    assert hashlib.sha256(prior).hexdigest() == "2ff4fb89838158f19ba921b327b8aebb8690a0d8b1ff23717aadebea374bd9e4"
    slot = M["slots"][17]
    assert slot["slot"] == "22" and slot["milestone"] == "v2.6"
    assert (len(delta.upstream_paths(M, M["slots"][:18])), slot["running_added_count"]) == (109, 226)
    assert slot["added_engine_files"] == slot["new_ctests"] == slot["required_receipts"] == []
    assert slot["flags"] == ["CHONK_PREFILL_TIER_SPARSE"]
    assert "test-chonk-prefill-tier" in M["required_ctests"]
    assert (slot["max_upstream_files"], slot["max_upstream_add"], slot["max_upstream_del"]) == (1, 61, 18)
    assert slot["allowed_upstream_paths"] == ["src/llama-moe-cache.cpp"]
    assert slot["upstream_file_budgets"] == {"src/llama-moe-cache.cpp": {"add": 61, "del": 18}}


@pytest.mark.parametrize("changes,error", [
    ({"src/llama-moe-cache.cpp": (61, 18)}, None),
    ({"src/llama-moe-cache.cpp": (62, 18)}, "1 files +62/-18"),
    ({"src/llama-moe-cache.cpp": (61, 19)}, "1 files +61/-19"),
    ({"src/CMakeLists.txt": (1, 0)}, "disallowed ['src/CMakeLists.txt']"),
])
def test_slot_22_export(tmp_path, changes, error):
    check_slot_export(tmp_path, 17, changes, error)


def test_slot_23_manifest():
    prior = MANIFEST.read_bytes().split(b'  "slots": [\n', 1)[1].split(b',\n    {\n      "slot": "23"', 1)[0]
    assert hashlib.sha256(prior).hexdigest() == "d5db17c0c6cb2ca68de69fcb8518842013f1995cb2f1b6b1145f09703db090cc"
    slot = M["slots"][18]
    assert slot["slot"] == "23" and slot["milestone"] == "v2.6"
    assert (len(delta.upstream_paths(M, M["slots"][:19])), slot["running_added_count"]) == (109, 228)
    assert slot["added_engine_files"] == [
        "src/chonk/shared-prefix-plan.h",
        "tests/chonk/test-chonk-shared-prefix.cpp",
    ]
    assert slot["new_ctests"] == ["test-chonk-shared-prefix"]
    assert slot["flags"] == slot["required_receipts"] == []
    assert slot["max_upstream_files"] == slot["max_upstream_add"] == slot["max_upstream_del"] == 0
    assert slot["allowed_upstream_paths"] == [] and slot["upstream_file_budgets"] == {}


@pytest.mark.parametrize("changes,error", [
    ({}, None),
    ({"src/llama-moe-cache.cpp": (1, 0)}, "1 files +1/-0"),
    ({"tools/server/server-context.cpp": (0, 1)}, "1 files +0/-1"),
])
def test_slot_23_export(tmp_path, changes, error):
    check_slot_export(tmp_path, 18, changes, error)


def test_slot_23a_manifest():
    prior = MANIFEST.read_bytes().split(b'  "slots": [\n', 1)[1].split(b',\n    {\n      "slot": "23a"', 1)[0]
    assert hashlib.sha256(prior).hexdigest() == "b86fde7ef32026d98fe43cb195213c10e2ff1e1591885e91e00f497fbd6e601a"
    slot = M["slots"][19]
    assert slot["slot"] == "23a" and slot["milestone"] == "v2.6"
    assert (len(delta.upstream_paths(M, M["slots"][:20])), slot["running_added_count"]) == (109, 228)
    assert slot["added_engine_files"] == slot["new_ctests"] == slot["flags"] == slot["required_receipts"] == []
    assert (slot["max_upstream_files"], slot["max_upstream_add"], slot["max_upstream_del"]) == (1, 1, 1)
    assert slot["allowed_upstream_paths"] == ["src/llama-context.cpp"]
    assert slot["upstream_file_budgets"] == {"src/llama-context.cpp": {"add": 1, "del": 1}}


@pytest.mark.parametrize("changes,error", [
    ({"src/llama-context.cpp": (1, 1)}, None),
    ({"src/llama-context.cpp": (2, 1)}, "1 files +2/-1"),
    ({"src/llama-context.cpp": (1, 2)}, "1 files +1/-2"),
    ({"src/llama-moe-cache.cpp": (1, 1)}, "disallowed ['src/llama-moe-cache.cpp']"),
])
def test_slot_23a_export(tmp_path, changes, error):
    check_slot_export(tmp_path, 19, changes, error)


def upstream_block(path, added=1, deleted=0):
    if not added and not deleted:
        return ""
    header = f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n"
    return header + f"@@ -1,{deleted + 1} +1,{added + 1} @@\n before\n" + "-old\n" * deleted + "+new\n" * added


def slot_patch(index):
    slots = M["slots"][1:index + 1]
    flags = [flag for slot in slots for flag in slot["flags"]]
    upstream = "".join(upstream_block(path) for slot in slots for path in slot.get("added_upstream_paths", []))
    return candidate(*flags) + upstream + "".join(block(path) for slot in slots for path in slot["added_engine_files"])


def check_slot_export(tmp_path, index, changes, error):
    slot = M["slots"][index]
    before, after = slot_patch(index - 1), slot_patch(index)
    for path, (added, deleted) in changes.items():
        if path in slot.get("added_upstream_paths", []):
            after = after.replace(upstream_block(path), upstream_block(path, added, deleted))
            continue
        original = block(path, added=False)
        before = before.replace(original, block(path, "after\n" + "old\n" * deleted, False))
        after = after.replace(original, block(path, "after\n" + "new\n" * added, False))
    base, head = tmp_path / "before.patch", tmp_path / "after.patch"
    base.write_text(before, encoding="ascii", newline="\n")
    head.write_text(after, encoding="ascii", newline="\n")
    result = invoke("--slot", slot["slot"], "--base-patch", base, "--patch", head, "--workflow", WORKFLOW)
    assert result.returncode == int(error is not None), result.stderr
    if error:
        assert error in result.stderr
    else:
        count = 99 + sum(len(s.get("added_upstream_paths", [])) for s in M["slots"][:index + 1])
        assert f"PASS slot {slot['slot']}: {count} upstream, {slot['running_added_count']} added" in result.stdout
        if slot["slot"] >= "08":
            check_slot_defaults(after, slot["slot"])


def check_slot_defaults(patch, slot, launcher=None):
    flags = [flag for item in M["slots"] if "08" <= item["slot"] <= slot for flag in item["flags"]]
    defaults = M["dead_end_defaults_off"] + flags
    files = delta.parse_patch(patch)
    delta.environment(files, dict(M, dead_end_defaults_off=defaults), launcher)
    entries, turbo = delta.registry(files[delta.REGISTRY].text, M)
    for key in ("CHONK_EXPERT_PACK", "CHONK_PROMPT_CACHE_DIR"):
        if key in flags and (entries[key] or turbo.get(key)):
            raise ValueError(f"registry default must be off: {key}")


def test_slot_13_zero_is_a_nonempty_path():
    key = "CHONK_EXPERT_PACK"
    patch = slot_patch(8).replace(entry(key), entry(key, "0"))
    with pytest.raises(ValueError, match=f"registry default must be off: {key}"):
        check_slot_defaults(patch, "13")


@pytest.mark.parametrize("index,flag", [
    (3, "CHONK_HOST_RESERVATIONS"), (4, "CHONK_TIER_ENGINE"), (5, "CHONK_PREFILL_TIER"), (6, "CHONK_PREDICTIVE_BUDGET"),
    (7, "CHONK_SPEC_UNION"), (8, "CHONK_EXPERT_PACK"),
    (9, "CHONK_MMVQ_STRIP"), (9, "CHONK_CSA_INDIRECT"),
    (10, "CHONK_NVME_READ_FIXED"), (11, "CHONK_FAST_STARTUP"), (12, "CHONK_SPEC_UNION_ORACLE"),
    (13, "CHONK_IQ_LOP3_GEMV"), (13, "CHONK_VRAM_RPB_ADMIT"),
    (14, "CHONK_ADAPTIVE_SPEC"), (14, "CHONK_EXPERT_PACK_VERIFY_READS"), (14, "CHONK_PROMPT_CACHE_DIR"),
    (15, "CHONK_PREFILL_STREAM_MIXED"), (17, "CHONK_PREFILL_TIER_SPARSE"),
])
@pytest.mark.parametrize("source", ["registry", "engine", "launcher"])
def test_slot_default_on(tmp_path, index, flag, source):
    patch = slot_patch(index)
    launcher = None
    if source == "registry":
        patch = patch.replace(entry(flag), entry(flag, "1"))
    elif source == "engine":
        path = "src/llama-moe-cache.cpp"
        patch = patch.replace(block(path, added=False), block(path, f'env_flag("{flag}", true)', False))
    else:
        launcher = tmp_path / "launcher.py"
        launcher.write_text(f'env["{flag}"] = "1"', encoding="ascii")
    with pytest.raises(ValueError, match=f"{source} default must be off: {flag}"):
        check_slot_defaults(patch, M["slots"][index]["slot"], launcher)


@pytest.mark.parametrize("flag,value", [
    ("GGML_VK_IQ_GROUPED", "1"), ("GGML_VK_XE2_CM1_I8", "1"), ("CHONK_PROMPT_CACHE_DIR", "0"),
])
def test_slot_19_export_default_on(flag, value):
    patch = slot_patch(14).replace(entry(flag), entry(flag, value))
    with pytest.raises(ValueError, match=f"registry default must be off: {flag}"):
        check_slot_defaults(patch, "19")


def test_clean_export(tmp_path):
    run(tmp_path)


def test_hundredth_upstream_path(tmp_path):
    run(tmp_path, candidate() + block("src/rogue.cpp", added=False), error="upstream paths")


def test_same_count_swap(tmp_path):
    run(tmp_path, candidate().replace(FIRST, "src/rogue.cpp"), error="upstream paths")


@pytest.mark.parametrize("part,diagnostic", [
    ("|budget-fuzz", "required_ctests"), ("test-chonk-env-deadend-guard", "build_targets")
])
def test_workflow_drop(tmp_path, part, diagnostic):
    run(tmp_path, workflow=WORKFLOW.read_text().replace(part, ""), error=diagnostic)


@pytest.mark.parametrize("source", ['env["CHONK_RENAMED"] = "0"', 'getenv("LLAMA_NEMOCHONK_ROGUE")'])
def test_unregistered_launcher_key(tmp_path, source):
    run(tmp_path, launcher=source, error="unregistered launcher")


@pytest.mark.parametrize("path,source", [
    ("common/chonk-fit.h", 'getenv("LLAMA_NEMOCHONK_ROGUE")'),
    ("ggml/src/ggml-alloc.c", 'getenv("CHONK_ROGUE")'),
    ("common/chonk-fit.h", '"http://example.com"; getenv("CHONK_ROGUE")'),
    ("common/chonk-fit.h", r'"quoted \" /*"; getenv("CHONK_ROGUE")'),
    ("common/chonk-fit.h", 'R"doc(" // /*)doc"; getenv("CHONK_ROGUE")'),
    ("common/chonk-fit.h", 'getenv(R"(CHONK_ROGUE)")'),
    ("scripts/hidraft_replay.py", "getenv('CHONK_ROGUE')"),
])
def test_unregistered_engine_key(tmp_path, path, source):
    added = path in M["baseline_added_paths"]
    original = block(path, "added" if added else "after", added)
    patch = tmp_path / "after"
    patch.write_text(candidate().replace(original, block(path, source, added)), newline="\n")
    result = invoke("--patch", patch, "--slot", "05")
    assert result.returncode == 1 and f"unregistered engine keys in {path}" in result.stderr


def test_engine_include():
    files = delta.parse_patch(candidate())
    files["src/chonk/options.inc"] = delta.File(True, 'getenv("CHONK_ROGUE")', [])
    with pytest.raises(ValueError, match="unregistered engine keys in src/chonk/options.inc"):
        delta.environment(files, M, None)


@pytest.mark.parametrize("source", [
    'env_flag("CHONK_SUFFIX_COPY_LOCK", true)',
    'foo("CHONK_MM_SMALL_K", 1)',
    'cfg::read("CHONK_MM_SMALL_K", "1", 0)',
    'helper("CHONK_MM_SMALL_K", True)',
    'const char * e = std::getenv("CHONK_SUFFIX_COPY_LOCK"); bool on = !e || e[0] != \'0\';',
    'auto e = getenv("CHONK_MM_SMALL_K");\nreturn e == nullptr || enabled(e);',
    'auto val = getenv("CHONK_MM_SMALL_K");\n\nreturn val == NULL || enabled(val);',
    'auto val = getenv("CHONK_MM_SMALL_K");\nreturn !val || enabled(val);',
    'auto val = getenv("CHONK_MM_SMALL_K");\nreturn val == nullptr ? true : enabled(val);',
    'return getenv("CHONK_MM_SMALL_K") == NULL || enabled();',
    'bool on = getenv("CHONK_MM_SMALL_K") == NULL || enabled();',
    'auto v = getenv("CHONK_MM_SMALL_K"); if (!v || enabled(v)) { enable(); return; }',
])
def test_engine_default_on(tmp_path, source):
    path = "common/chonk-fit.h"
    run(tmp_path, candidate().replace(block(path, "added"), block(path, source)), error="engine default must be off")


def test_engine_defaults_off(tmp_path):
    path = "common/chonk-fit.h"
    source = (
        '/* getenv("CHONK_ROGUE")\n */ const char * url = "http://x"; // getenv("CHONK_ROGUE")\n'
        'foo("CHONK_MM_SMALL_K", false);\n'
        'foo("CHONK_SAMPLE", true);\n'
        'auto val = getenv("CHONK_MM_SMALL_K");\n'
        'if (!val || !*val) return false;\n'
        'bool other = !value || enabled(value);\n'
        'return val == nullptr ? false : enabled(val);'
    )
    run(tmp_path, candidate().replace(block(path, "added"), block(path, source)))


def test_registry_default_on(tmp_path):
    run(tmp_path, candidate().replace(entry(COPY), entry(COPY, "1")), error="registry default must be off")


@pytest.mark.parametrize("source", [
    'profile = {"CHONK_SUFFIX_COPY_LOCK": "1"}',
    'env["CHONK_SUFFIX_COPY_LOCK"] = "1"',
    'env.setdefault("CHONK_SUFFIX_COPY_LOCK", "1")',
    'env.update(CHONK_SUFFIX_COPY_LOCK="1")',
    'key = "CHONK_" + "SUFFIX_COPY_LOCK"\nenv[key] = "1"',
    'profile = (("CHONK_SUFFIX_COPY_LOCK", "1"),)',
    'enabled = env_flag("CHONK_SUFFIX_COPY_LOCK", True)',
])
def test_launcher_default_on(tmp_path, source):
    run(tmp_path, launcher=source, error="launcher default must be off")


def test_unapproved_prefix(tmp_path):
    run(tmp_path, candidate().replace(SLOT["added_engine_files"][-1], "src/rogue.cpp"), error="unapproved new file")


@pytest.mark.parametrize("added,deleted", [(23, 0), (22, 1)])
def test_per_file_budget_below_slot_totals(added, deleted):
    slot = M["slots"][1]
    path = "src/llama-context.cpp"
    assert added < slot["max_upstream_add"] and deleted < slot["max_upstream_del"]
    delta.check_budget({path: (22, 0)}, slot)
    with pytest.raises(ValueError, match=path):
        delta.check_budget({path: (added, deleted)}, slot)


def test_patch_stats_preserves_form_feed(monkeypatch):
    monkeypatch.setattr(delta, "git", lambda *args, **kwargs: "first\fline\nsecond\n")
    before = {FIRST: delta.File(False, "", [])}
    after = {FIRST: delta.File(False, "", [(1, "-second"), (2, "+changed")])}
    assert delta.patch_stats(before, after, [FIRST], ROOT, M["base_commit"]) == {FIRST: (1, 1)}


def test_slot_16_new_upstream_against_base(monkeypatch):
    path = "src/llama-model-loader.h"
    monkeypatch.setattr(delta, "git", lambda *args, **kwargs: "before\nold\nold\n")
    after = delta.parse_patch(upstream_block(path, 7, 2))
    assert delta.patch_stats({}, after, [path], ROOT, M["base_commit"]) == {path: (7, 2)}


def test_upstream_line_budget(tmp_path):
    bad = candidate().replace(block(FIRST, added=False), block(FIRST, "after\nextra", False))
    run(tmp_path, bad, error="+1/-0")


@pytest.mark.parametrize("change,error", [
    (lambda s: s + block(FIRST, added=False), "duplicate path"),
    (lambda s: s.replace(" b/" + FIRST, " b/swap.cpp", 1), "renamed"),
    (lambda s: s + "GIT binary patch\n", "binary"),
    (lambda s: s.replace(entry(COPY), entry(SWITCH)), "duplicate registry"),
    (lambda s: s.replace(entry(COPY), 'CHONK_ENV_ENTRY("X")'), "malformed registry"),
    (lambda s: s.replace(entry(COPY), entry("CHONK_RENAMED")), "registry references"),
    (lambda s: s.replace('CHONK_TURBO_ENTRY("CHONK_SAMPLE", "1")', 'CHONK_TURBO_ENTRY("CHONK_SAMPLE", "0")'),
     "Turbo profile"),
    (lambda s: s.replace("+added\n", '+parse_flag("CHONK_SUFFIX_COPY_LOCK", true)\n'), "engine default"),
    (lambda s: s.replace("+added\n", '+getenv("CHONK_RENAMED")\n'), "unregistered engine"),
    (lambda s: s.replace("strict_exclusive", "other_policy"), "policy inventory"),
    (lambda s: s.replace(entry(SWITCH), 'CHONK_TURBO_ENTRY("CHONK_SAMPLE", "1")'), "duplicate registry"),
    (lambda s: s.replace(entry(SWITCH), 'CHONK_TURBO_ENTRY("CHONK_SAMPLE")'), "malformed registry"),
    (lambda s: s.replace(block(SLOT["added_engine_files"][-1]), ""), "added count"),
])
def test_bad_export(tmp_path, change, error):
    run(tmp_path, change(candidate()), error=error)


@pytest.mark.parametrize("source,needle", [
    ("def radix_eligible(n): return n <= 65536", "65537"),
    ("def apply_free_floor(n): return max(0, n - 8 * GiB)", "4 * GiB"),
])
def test_boundary_mutants(tmp_path, source, needle):
    base, head = tmp_path / "base", tmp_path / "head"
    base.mkdir()
    head.mkdir()
    text = "GiB = 1 << 30\n" + source + "\n"
    if "radix" in source:
        text += "assert [radix_eligible(n) for n in (65535, 65536, 65537)] == [True, True, False]\n"
    else:
        text += "assert [apply_free_floor((8 << 30) + n) for n in (-1, 0, 1)] == [0, 0, 1]\n"
    path = head / "guard.py"
    path.write_text(text, encoding="ascii")
    items = list(mutants.collect(base, head, "python", []))
    chosen = [m for m in items if m.line == 2 and needle in m.after]
    assert len(chosen) == 1 and chosen[0].critical
    cmd = f'"{sys.executable}" guard.py'
    assert mutants.execute(head, None, cmd, None) is False
    report = mutants.score(chosen, lambda m: mutants.execute(head, m, cmd, None), 40)
    assert report["passed"] and report["critical_valid"] == report["critical_killed"] == 1
    assert path.read_text() == text


def test_seed_and_thresholds():
    lines = "return a < b;\nreturn bitmap_cols <= 65536;\n"
    items = list(mutants.candidates("a.cpp", lines, {1, 2}))
    ordered = mutants.sample(items, 0x20261225)
    assert ordered == mutants.sample(items, 0x20261225)
    assert ordered[0].critical and not ordered[-1].critical
    normal = ordered[-1]
    assert mutants.score([normal] * 17, lambda m: True, 40)["passed"]
    for n in (16, 17):
        outcomes = iter([True] * n + [False] * (20 - n))
        assert mutants.score([normal] * 20, lambda m: next(outcomes), 40)["passed"] == (n == 17)
    assert not mutants.score(ordered, lambda m: None, 40)["passed"]
    assert not mutants.score(ordered + [normal] * 30, lambda m: not m.critical, 40)["passed"]
    assert mutants.self_test()["passed"]


@pytest.mark.parametrize("index", [0, 11])
def test_materialized_engine_pair(tmp_path, index):
    base, head = tmp_path / "a", tmp_path / "b"
    slot = M["slots"][index]
    for root, source in ((base, slot_patch(index - 1) if index else baseline()), (head, slot_patch(index))):
        for name, file in delta.parse_patch(source).items():
            path = root / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(file.text + "\n", newline="\n")
    for name in slot.get("added_upstream_paths", []):
        (base / name).write_text("before\n", newline="\n")
    args = ["--base", base, "--head", head, "--slot", slot["slot"]]
    result = invoke(*args)
    assert result.returncode == 0, result.stderr
    if index == 11:
        (head / "src/llama-ext.h").write_text("before\n", newline="\n")
        result = invoke(*args)
        assert result.returncode == 1 and "upstream paths: missing ['src/llama-ext.h']" in result.stderr
        (head / "src/llama-ext.h").write_text("before\nextra\nextra\n", newline="\n")
        result = invoke(*args)
        assert result.returncode == 1 and "llama-ext.h: +2/-0" in result.stderr
        return
    (head / FIRST).write_text("after\nextra\n", newline="\n")
    result = invoke(*args)
    assert result.returncode == 1 and "+1/-0" in result.stderr


def test_mutant_cli_only_changed_lines(tmp_path):
    base, head = tmp_path / "a", tmp_path / "b"
    for folder, op in ((base, "<"), (head, "<=")):
        folder.mkdir()
        (folder / "guard.py").write_text(f"def radix_eligible(n): return n {op} 65536\n")
        (folder / "verify.py").write_text(
            "from guard import radix_eligible\nassert radix_eligible(65536) and not radix_eligible(65537)\n"
        )
    cmd = [sys.executable, mutants.__file__, "--base", base, "--head", head, "--seed", "0x20261225",
           "--max-valid", "40", "--lang", "python"]
    dry = json.loads(subprocess.check_output([*cmd, "--dry-run"]))
    assert len(dry) == 2 and all(m["path"] == "guard.py" and m["critical"] for m in dry)
    report = json.loads(subprocess.check_output([*cmd, "--test-cmd", f'"{sys.executable}" verify.py']))
    assert report["critical_valid"] == report["critical_killed"] == 2
    assert not (head / "__pycache__").exists()


@pytest.mark.parametrize("path,needle", [
    ("ggml/src/ggml-cuda/chonk/chonk-prefill.cuh", "bitmap_cols = 65537"),
    ("src/chonk/aeons-budget.h", "kWindowsFreeRamFloor = 4 * GiB"),
])
@pytest.mark.parametrize("stdout,stderr,killed", [
    ("", "guard.cpp:1: error: static assertion failed: boundary", True),
    ("guard.cpp(1): error C2338: boundary", "", True),
    ("", "guard.cpp:1: error: expected ';'", False),
    ("", "guard.cpp:1: fatal error: guard.h: No such file or directory", False),
])
def test_real_cpp_guard_expressions(tmp_path, monkeypatch, path, needle, stdout, stderr, killed):
    files = delta.parse_patch(PATCH.read_bytes().decode())
    source = files[path].text
    target = tmp_path / path
    target.parent.mkdir(parents=True)
    target.write_text(source, encoding="utf-8")
    items = mutants.candidates(path, source, range(1, len(source.splitlines()) + 1))
    item, = [m for m in items if m.critical and needle in m.after]

    def build(cmd, *, cwd, **kwargs):
        assert cmd == "build" and needle in (cwd / path).read_text(encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 1, stdout, stderr)

    monkeypatch.setattr(mutants, "run_command", build)
    report = mutants.score([item], lambda m: mutants.execute(tmp_path, m, "test", "build"), 1)
    assert report["valid"] == report["killed"] == int(killed)
    assert report["invalid"] == int(not killed) and report["passed"] is killed
    assert target.read_text(encoding="utf-8") == source


@pytest.mark.parametrize("code", [0, 1, 2, 3, 134, -6, None])
def test_mutant_test_outcome(tmp_path, monkeypatch, code):
    source = "bitmap_cols = 65536"
    (tmp_path / "guard.py").write_text(source)
    item, = mutants.candidates("guard.py", source, {1})

    def test(cmd, *, timeout, **kwargs):
        assert timeout == 0.25
        if code is None:
            raise subprocess.TimeoutExpired(cmd, timeout)
        return subprocess.CompletedProcess(cmd, code)

    monkeypatch.setattr(mutants, "run_command", test)
    report = mutants.score([item], lambda m: mutants.execute(tmp_path, m, "test", None, timeout_s=0.25), 1)
    assert report["valid"] == 1 and report["invalid"] == 0
    assert report["killed"] == int(code != 0) and report["survived"] == int(code == 0)
    assert report["passed"] == (code != 0)


@pytest.mark.parametrize("build", [True, False])
def test_mutant_shell_timeout(tmp_path, build):
    source = "bitmap_cols = 65536\nimport time\ntime.sleep(2)\n"
    (tmp_path / "guard.py").write_text(source)
    item, = mutants.candidates("guard.py", source, {1})
    cmd = f'"{sys.executable}" guard.py'
    assert mutants.execute(tmp_path, item, cmd, cmd if build else None, timeout_s=0.2) is True


def test_real_host_copy_plan():
    files = delta.parse_patch(PATCH.read_bytes().decode())
    assert "limit = cap_sz / devs;" in files["src/chonk/host-copy-plan.h"].text
