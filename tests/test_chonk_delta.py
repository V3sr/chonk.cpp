import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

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
    if key == "CHONK_EXPERT_PACK":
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
    assert len(M["required_ctests"]) == len(set(M["required_ctests"])) == 58
    assert len(M["build_targets"]) == len(set(M["build_targets"])) == 50
    assert M["slots"][1]["slot"] == "06" and M["slots"][1]["running_added_count"] == 188
    assert M["slots"][2]["slot"] == "07" and M["slots"][2]["running_added_count"] == 192
    for slot in M["slots"]:
        assert set(slot["new_ctests"]) <= set(M["required_ctests"]) & set(M["build_targets"])
    workflow = WORKFLOW.read_text(encoding="ascii")
    delta.workflow(workflow, M)
    assert "--slot 16 --workflow" in workflow
    assert "python3 scripts/check_chonk_delta.py --manifest scripts/chonk_delta.json" in workflow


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
            "b72e3b1e3381f6e7e84420874d4b51a18c4f1f06381ac24d5a98bd1d9840be5a": "15",
        }.get(digest, "16")
        if slot >= "08":
            check_slot_defaults(PATCH.read_bytes().decode(), slot, ROOT / "chonk_launch.py")
        args = [slot, "--launcher", ROOT / "chonk_launch.py"]
    result = invoke("--patch", PATCH, "--workflow", WORKFLOW, "--slot", *args)
    assert result.returncode == 0, result.stderr


def test_slot_05_preserves_every_upstream_edit():
    files = delta.parse_patch(PATCH.read_bytes().decode())
    slot = M["slots"][1]
    if slot["added_engine_files"][0] in files:
        llama_src = os.environ.get("CHONK_LLAMA_SRC")
        base_repo = Path(llama_src) if llama_src else (ROOT / "llama_src")
        if not llama_src and not (base_repo / ".git").exists():
            pytest.skip("Set CHONK_LLAMA_SRC to verify per-slot upstream line budgets against pinned base")
        for index, parent in ((11, "45269d77cfeec0818fe12145cb26ca4a76874ec2"),
                              (10, "a0ded092871443600cc2e54bd80e7b780ae2161f"),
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
    slot = M["slots"][11]
    assert slot["slot"] == "16" and slot["milestone"] == "v3.0"
    assert slot["running_added_count"] == 211
    assert slot["added_engine_files"] == [
        "src/chonk/prefill-mixed-banks.h", "tests/chonk/test-chonk-prefill-mixed-banks.cpp",
    ]
    assert slot["new_ctests"] == ["test-chonk-prefill-mixed-banks"] and slot["required_receipts"] == []
    assert slot["flags"] == ["CHONK_PREFILL_STREAM_MIXED"]
    assert (slot["max_upstream_files"], slot["max_upstream_add"], slot["max_upstream_del"]) == (1, 156, 20)
    assert slot["upstream_file_budgets"] == {"src/llama-moe-cache.cpp": {"add": 156, "del": 20}}


@pytest.mark.parametrize("changes,error", [
    ({"src/llama-moe-cache.cpp": (156, 20)}, None),
    ({"src/llama-moe-cache.cpp": (157, 0)}, "1 files +157/-0"),
    ({"src/llama-moe-cache.cpp": (0, 21)}, "1 files +0/-21"),
    ({"src/llama-context.cpp": (1, 0)}, "disallowed ['src/llama-context.cpp']"),
])
def test_slot_16_export(tmp_path, changes, error):
    check_slot_export(tmp_path, 11, changes, error)


def slot_patch(index):
    slots = M["slots"][1:index + 1]
    flags = [flag for slot in slots for flag in slot["flags"]]
    return candidate(*flags) + "".join(block(path) for slot in slots for path in slot["added_engine_files"])


def check_slot_export(tmp_path, index, changes, error):
    slot = M["slots"][index]
    before, after = slot_patch(index - 1), slot_patch(index)
    for path, (added, deleted) in changes.items():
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
        assert f"PASS slot {slot['slot']}: 99 upstream, {slot['running_added_count']} added" in result.stdout
        if slot["slot"] >= "08":
            check_slot_defaults(after, slot["slot"])


def check_slot_defaults(patch, slot, launcher=None):
    flags = [flag for item in M["slots"] if "08" <= item["slot"] <= slot for flag in item["flags"]]
    defaults = M["dead_end_defaults_off"] + flags
    files = delta.parse_patch(patch)
    delta.environment(files, dict(M, dead_end_defaults_off=defaults), launcher)
    if "CHONK_EXPERT_PACK" in flags:
        entries, turbo = delta.registry(files[delta.REGISTRY].text, M)
        if entries["CHONK_EXPERT_PACK"] or turbo.get("CHONK_EXPERT_PACK"):
            raise ValueError("registry default must be off: CHONK_EXPERT_PACK")


def test_slot_13_zero_is_a_nonempty_path():
    key = "CHONK_EXPERT_PACK"
    patch = slot_patch(8).replace(entry(key), entry(key, "0"))
    with pytest.raises(ValueError, match=f"registry default must be off: {key}"):
        check_slot_defaults(patch, "13")


@pytest.mark.parametrize("index,flag", [
    (3, "CHONK_HOST_RESERVATIONS"), (4, "CHONK_TIER_ENGINE"), (5, "CHONK_PREFILL_TIER"), (6, "CHONK_PREDICTIVE_BUDGET"),
    (7, "CHONK_SPEC_UNION"), (8, "CHONK_EXPERT_PACK"),
    (9, "CHONK_MMVQ_STRIP"), (9, "CHONK_CSA_INDIRECT"),
    (10, "CHONK_NVME_READ_FIXED"),
    (11, "CHONK_PREFILL_STREAM_MIXED"),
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


def test_materialized_engine_pair(tmp_path):
    base, head = tmp_path / "a", tmp_path / "b"
    for root, source in ((base, baseline()), (head, candidate())):
        for name, file in delta.parse_patch(source).items():
            path = root / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(file.text + "\n", newline="\n")
    args = ["--base", base, "--head", head, "--slot", "05"]
    result = invoke(*args)
    assert result.returncode == 0, result.stderr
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
