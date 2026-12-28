"""CPU-only tests for the engine patch: patches/chonk-v2.4.patch over the pinned llama.cpp base.

Zero GPU usage, zero network calls. The apply test needs a local llama.cpp checkout
that contains the pinned commit (CHONK_LLAMA_SRC or ./llama_src).
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
PINNED_BASE_COMMIT = "5090ef2882aa8c665218b633b840ef48afd186c0"
PATCH = ROOT / "patches" / "chonk-v2.4.patch"


@pytest.fixture(scope="module")
def patch_text() -> str:
    # Decode the bytes: text mode would hide CR bytes.
    return PATCH.read_bytes().decode("utf-8")


@pytest.fixture(scope="module")
def added(patch_text: str) -> str:
    """Every line the patch adds, without the leading "+"."""
    return "\n".join(
        line[1:]
        for line in patch_text.split("\n")
        if line.startswith("+") and not line.startswith("+++")
    )


def _missing(text: str, sentinels: tuple[str, ...]) -> list[str]:
    return [s for s in sentinels if s not in text]


def _git(*args: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *map(str, args)], capture_output=True, text=True, encoding="utf-8", check=False
    )


def _find_pinned_llama_repo() -> Path | None:
    candidates: list[Path] = []
    env_repo = os.environ.get("CHONK_LLAMA_SRC")
    if env_repo:
        candidates.append(Path(env_repo))
    candidates.append(ROOT / "llama_src")
    for candidate in candidates:
        if not (candidate / ".git").exists():
            continue
        if _git("-C", candidate, "cat-file", "-e", f"{PINNED_BASE_COMMIT}^{{commit}}").returncode == 0:
            return candidate
    return None


# --- the patch file -----------------------------------------------------------------


def test_the_engine_is_exactly_one_patch() -> None:
    assert [p.name for p in sorted(ROOT.rglob("*.patch")) if "llama_src" not in p.parts] == [PATCH.name]


def test_patch_lf_and_no_trailing_whitespace() -> None:
    raw = PATCH.read_bytes()
    assert len(raw) > 2000, "Engine patch unexpectedly small"
    assert b"\r" not in raw, f"CR byte found in {PATCH.name}"
    assert b"\0" not in raw and b"GIT binary patch" not in raw, "Engine patch must be plain text"
    trailing = [
        lineno
        for lineno, line in enumerate(raw.decode("utf-8").splitlines(), start=1)
        if line.startswith("+") and not line.startswith("+++") and line.endswith((" ", "\t"))
    ]
    assert not trailing, f"Trailing whitespace on added lines: {trailing[:10]}"


def test_patch_touches_expected_files_once(patch_text: str) -> None:
    files = re.findall(r"^diff --git a/(.+?) b/\1$", patch_text, flags=re.MULTILINE)
    assert len(files) == len(re.findall(r"^diff --git ", patch_text, flags=re.MULTILINE)), "Renames in the patch"
    assert len(files) == len(set(files)), "A file appears twice"
    expected = {
        "common/speculative.cpp",
        "ggml/include/ggml-chonk-cuda.h",
        "ggml/src/ggml-cuda/chonk/gated-delta-net-mma.cu",
        "ggml/src/ggml-cuda/chonk/graph-cache-validate.h",
        "ggml/src/ggml-cuda/ggml-cuda.cu",
        "ggml/src/ggml-cuda/graph.cuh",
        "ggml/src/ggml-cuda/internal-ops.cu",
        "ggml/src/ggml-cuda/internal-ops.cuh",
        "src/chonk/chonk-prefill.h",
        "src/chonk/chonk-runtime.h",
        "src/chonk/expert-key.h",
        "src/chonk/expert-set.h",
        "src/chonk/expert-store.h",
        "src/chonk/nvme-direct.cpp",
        "src/chonk/route-trace.cpp",
        "src/chonk/shared-prefix-plan.h",
        "src/chonk/visit-schedule.h",
        "src/llama-context.cpp",
        "src/llama-graph.cpp",
        "src/llama-graph.h",
        "src/llama-moe-cache.cpp",
        "src/llama-moe-cache.h",
        "src/models/nemochonk.cpp",
        "src/models/qwen4exp.cpp",
        "tests/chonk/test-chonk-shared-prefix.cpp",
        "tests/chonk/test-draft-fit.cpp",
    }
    assert expected <= set(files), f"Missing from the patch: {sorted(expected - set(files))}"
    new = patch_text.count("\nnew file mode ")
    desktop_sha = "bb46fccc69afa6fef4b9d148dc02cf169288a9961777e821b467933583bfca90"
    counts = (99, 209) if hashlib.sha256(patch_text.encode()).hexdigest() == desktop_sha else (109, 228)
    assert (len(files) - new, new) == counts, "Update the file counts in README.md and docs/BENCHMARKS.md too"


# --- features that must stay in the engine --------------------------------------------

FEATURES: dict[str, tuple[str, ...]] = {
    "moe-prefetch-all-families": (
        "LLAMA_CHONK_MOE_PREFETCH",
        "LLAMA_NEMOCHONK_MOE_PREFETCH",
        "configured_max_in_graph",
        "after_lookup",
        "between_passes",
        "defer_after_lookup",
    ),
    "graph-shape-cache": (
        "static constexpr size_t max_slots = 128;",
        "std::array<slot, max_slots> slots = {};",
        "LLAMA_CUDA_GRAPH_SLOTS",
        "active_slots()",
    ),
    # Default 32 rows, env override capped at 64.
    "in-graph-window": (
        "LLAMA_MOE_CACHE_MAX_IN_GRAPH",
        "return rows > 0 && *end == '\\0' ? int32_t(std::min(rows, 64L)) : 32;",
        "static const int64_t limit = chonk_configured_graph_rows();",
        "static constexpr int64_t max_batch = 64;",
        "g.n_slots / n_expert_used",
    ),
    "draft-verify-buckets": (
        "LLAMA_SPEC_VERIFY_BUCKETS",
        "common_speculative_bucket_draft_len",
    ),
    "prefill-stream-lookahead": (
        "LLAMA_MOE_PREFILL_STREAM_LOOKAHEAD",
        "LLAMA_MOE_PREFILL_LOOKAHEAD_K",
        'enabled_default_true("LLAMA_MOE_PREFILL_STREAM_LOOKAHEAD")',
        "bool llama_moe_cache::prestage_layer(size_t ordinal)",
        "cache.prestage_layer(j + 1)",
        "ggml_cuda_prefill_flush",
        # The bounce producer is joined before stage_layer mutates shared plan/stats/transfer state.
        "if (!p.join())",
        # Delta padding never overwrites a pre-staged selected expert.
        "const bool pad_next = p.selective && last < lru.n_expert && !used[last];",
        # Telemetry keys in MOE_CACHE_STATS.
        "prefill_lookahead",
        "prefill_prestaged_pairs",
        "prefill_prestage_hit_pairs",
    ),
    "split-join-cache-fill": (
        "LLAMA_MOE_CACHE_SPLIT_JOIN",
        "cache_split_join_enabled",
        "cache_join_fill_for",
        "cache_join_fill_at",
        "cache_join_fills",
        "cache_fill_unwrap",
        "cache_node_depends_on_fill",
        "cache_node_reads_rows",
        "struct open_fill",
        # Fusion safety: pre-join sibling MUL_MAT_ID nodes that share src[2] before ggml_cuda_try_fuse.
        "sib->op == GGML_OP_MUL_MAT_ID && sib->src[2] == node->src[2]",
    ),
    # The device is selected even when prestage already waited on the free bank.
    "prefill-device-selection": (
        "GGML_BACKEND_API bool ggml_cuda_prefill_set_device(struct ggml_cuda_prefill * p);",
        "bool ggml_cuda_prefill_set_device(ggml_cuda_prefill * p)",
        "return p && cudaSetDevice(p->device) == cudaSuccess;",
        "return ggml_cuda_prefill_set_device(p) &&",
        "if (has_prestage ? !ggml_cuda_prefill_set_device(p.cuda) : !ggml_cuda_prefill_begin(p.cuda, bank))",
    ),
    "ngram-acceptance-accounting": (
        "virtual void on_draft_truncated(llama_seq_id /*seq_id*/, size_t n_draft) {",
        "void on_draft_truncated(llama_seq_id seq_id, size_t n_draft) override",
        "sinfos[seq_id].n_draft_last = n_draft;",
        "impl->on_draft_truncated(seq_id, result.size());",
        "GGML_ASSERT(result_q.empty() || result_q.size() == result.size());",
    ),
    # Issue #9: margin (>= 64 MiB) and headroom (>= 256 MiB) before the MoE cache borrows the
    # compute buffer, and a refused borrow says why.
    "issue-9-borrow-guards": (
        "static size_t moe_borrow_margin(size_t need, size_t divisor, bool wide) {",
        "std::max({ need/divisor, need/4, size_t(64) << 20 })",
        "moe_borrow_budget(",
        "if (wide && (avail <= (size_t(256) << 20) || avail > total || total == SIZE_MAX)) {",
        "insufficient headroom for MoE cache borrowing",
        "LLAMA_MOE_CACHE_BORROW=1 has no effect: %s",
        "dropped the borrowed group of %zu layers",
        # Every sched_graph_realloc invalidates the borrowed banks.
        "lctx->moe_cache->borrow_invalidate();",
    ),
    # Issue #9: the CUDA graph cache also watches the source pointers of custom/cache_fill nodes.
    "issue-9-graph-cache-watches": (
        "uint8_t      kind;",
        "const bool watch_io = node->op == GGML_OP_MUL_MAT_ID || node->op == GGML_OP_CUSTOM;",
        "GGML_CUDA_GRAPH_WATCH_NODE_SRC",
        "GGML_CUDA_GRAPH_VERIFY",
        "GGML_CUDA_DISABLE_GRAPHS",
    ),
    "pr-10-low-ram": (
        "LLAMA_MOE_PIN_EXPERTS",
        "LLAMA_MOE_CACHE_WILLNEED",
    ),
    "pr-13-mmproj-on-demand": (
        "--mmproj-on-demand",
        "mtmd_on_demand_guard",
        "if (on_demand)",
        "failed to reset on-demand scheduler",
    ),
    "pr-14-sparse-attention": (
        "int64_t   n_kv_max) const",
        "ggml_tensor * kv_rows = mask ? nullptr : inp->self_attn_mask.rows;",
        "n_kv_max = n_top;",
    ),
    "v2.0.1-fixes": (
        'return neg_env != env ? neg_env : "";',
        "const bool host_part_bound = hp.ok && !hp.cold_ok;",
        "in-graph MoE cache/prefetch disabled",
    ),
    "v2.0.2-fixes": (
        "params_base.mmproj_reserve.add(",
        "[chonk] in_graph=",
        "chonk_multiuser_rs_draft_cap",
    ),
    "draft-vram-fit": (
        "common_fit_target",
        "common_fit_draft_reserve",
        "common_fit_draft_uses_device",
    ),
    # Shorter batches take the generic kernel.
    "gdp3-mma-min-batch": ("dst->src[0]->ne[2] >= 64",),
    "v2.1-kernels": (
        "CHONK_INDEXER_TC",
        "CHONK_PREFILL_Q8_MXFP8_TC",
        "CHONK_GDP3_STREAM_OVERLAP",
        "CHONK_SM120A_MXFP4_TC",
    ),
    "v2.2-opt-ins": (
        "LLAMA_ARG_MOE_CACHE_BIAS",
        "CHONK_CPU_SPARSE_DOWN",
        "GPU sparse ffn_down is active for",
        "CHONK_GPU_SPARSE_DOWN=1 has no effect, staying dense",
    ),
    "v2.3-opt-ins": (
        "CHONK_GDP3_V3",
        "CHONK_GDP_CONV_FUSE_V2",
        "CHONK_SWEEP_SHARED_OVERLAP",
        "CHONK_SWEEP_FULL_TAIL",
        "CHONK_SM120A_MXFP4_TC_FP4",
        "CHONK_HETERO_MOE",
        "CHONK_PHASE_PURE_WAVES",
        "CHONK_QSA_COMPACT",
        "--cache-type-k-idx",
    ),
    "v2.3.0-seams": (
        "ExpertKey",
        "VisitSchedule",
        "ExpertStore",
        "ExpertSet",
        "DraftPolicy",
    ),
    "v2.3.0-unified-server": (
        "CHONK_SWEEP_UNIFIED",
        "CHONK_PP_SINGLE_SWEEP_MTP",
        "CHONK_SUFFIX_PATTERNS",
    ),
    "v2.3.0-large-models": (
        "LLM_ARCH_GLM_LOOP",
        "LLM_ARCH_DEEPSEEK41",
        "CHONK_NVME_DIRECT_DECODE",
        "CHONK_NVME_IOCP",
        "CHONK_NVME_QD",
        "CHONK_NVME_SLOT_MIB",
        "CHONK_PIN_BUDGET_GIB",
        "CHONK_ROUTE_TRACE",
        "LLAMA_CHONK_EXPERT_SET",
    ),
    "wave-a3-apro-loop-exit": (
        "CHONK_APRO_MOE",
        "class AproTracker",
        "CHONK_GLM_LOOP_EXIT",
        "class LoopExitController",
    ),
    "wave-a4-rivet-bevy": (
        "CHONK_BEVY_WAVES",
        "struct BevyWaveClassifier",
        "CHONK_RIVET_SELFSPEC",
        "struct RivetResidentMask",
    ),
    "pr1-hosttier-hardening": (
        "will_spill_nvme",
        "kWindowsFreeRamFloor",
        "effective_host_tier_mib",
        "decode_nvme_bytes",
    ),
    "pr2-ling33-day0": (
        "bailing3_build_inp_kpool",
        "bailing3_rope_to_neox",
        "bailing3_rope_leading_norm",
        "indexer_kpool_select_tail",
        "indexer_compressor_gate",
        "indexer_compressor_ape",
    ),
    "pr3-iocp-dsv41": (
        "stage_aligned",
        "set_pre_destroy_drain",
        "zero_copy_inserts",
        "run_direct",
        "submit_async",
        "CHONK_NVME_SHADOW_PREFETCH",
    ),
    "slot23a-nemochonk-compact-rollback": (
        "(model.arch == LLM_ARCH_NEMOCHONK && !hparams.ssm_gdp_compact_state)",
        "static void test_nemochonk_compact_rollback_parity()",
        "test_nemochonk_compact_rollback_parity();",
    ),
    "slot23-shared-prefix": (
        "plan_shared_prefix(",
        "llama_build_and_test(test-chonk-shared-prefix.cpp LABEL main)",
    ),
    "slot22-prefill-tier-sparse": (
        'CHONK_ENV_ENTRY("CHONK_PREFILL_TIER_SPARSE", "bool", "0", "0..1", "engine", "NONE")',
        "inline bool prefill_tier_sparse_enabled()",
        "void prepare_hits_only(",
        "const bool tier_sparse = !bulk && chonk::prefill_tier_sparse_enabled();",
        "pimpl->prefill_tier.prepare_hits_only(",
        "struct PrefillWaveTrace",
        "test_sparse_prefill_hits_only_384_385_lru_and_wave_trace();",
    ),
    "slot21-issue7-telemetry": (
        "moe-stats-guard.h",
        "should_emit_moe_cache_stats",
        "prompt_checkpoint host_ms=",
    ),
    "slot20-prefill-mixed-banks": (
        "CHONK_PREFILL_STREAM_MIXED",
        "prefill-mixed-banks.h",
        "test-chonk-prefill-mixed-banks",
        "lease_mixed",
        "ncols_eligible",
    ),
    "pr18-slot15-linux-iouring": (
        "CHONK_NVME_READ_FIXED",
        "CHONK_LINUX_URING",
        "nvme-reader.h",
        "nvme-linux.cpp",
        "test-chonk-linux-reader",
    ),
    "pr17-slot14-mmvq-csa": (
        "CHONK_MMVQ_STRIP",
        "CHONK_CSA_INDIRECT",
        "mmvq-strip.cuh",
        "slot14.cuh",
    ),
    "pr16-slot13-cpk4": (
        "CHONK_EXPERT_PACK",
        "expert-pack.h",
        "test-chonk-expert-pack",
    ),
    "pr15-slot12-amdr-union": (
        "CHONK_SPEC_UNION",
        "chonk-spec-union.h",
        "test-chonk-spec-union",
        "chonk_union::Round",
        "common_speculative_union_verify(spec.get()",
        "common_speculative_union_settle(spec.get()",
    ),
    "slot11-predictive": (
        "CHONK_PREDICTIVE_BUDGET",
        "prefetch-credit.h",
        "test-chonk-prefetch-credit",
        "hopt_tail_only",
    ),
    "pr12-slot10-prefill-tier": (
        "CHONK_PREFILL_TIER",
        "prefill-admission.h",
        "test-chonk-prefill-tier",
    ),
    "pr11-slot09-tier-engine": (
        "CHONK_TIER_ENGINE",
        "read-ticket.h",
        "test-chonk-nvme-pipeline",
    ),
    "pr10-slot08-host-reservation": (
        "CHONK_HOST_RESERVATIONS",
        "host-reservation.h",
        "test-chonk-host-reservation",
    ),
    "pr9-slot07-kld-rollback-oracle": (
        "compute_kl_fp64",
        "test-chonk-kld-math",
        "test-chonk-trajectory",
        "test-chonk-tiny-moe-sha",
    ),
    "pr8-slot06-phase-ledger": (
        "llama_chonk_phase_snapshot",
        "llama_chonk_phase_tag",
        "llama_chonk_phase_commit",
        "test-chonk-phase-ledger",
    ),
    "pr7-slot05-delta-env-guard": (
        "CHONK_ENV_ENTRY",
        "CHONK_DEAD_END_POLICY",
        "test-chonk-env-deadend-guard",
        "test-chonk-budget-fuzz",
    ),
    "pr6-bailing3-kpool-leaf-fix": (
        "struct leaf_alloc * leaf_alloc = &galloc->leaf_allocs[i];",
        "test_gallocr_standalone_leaf_growth",
        "test_ling33_kpool_pad_boundary_growth",
    ),
    "pr4-hopt-dspark-apro": (
        "CHONK_HOPT_SPLIT_DEPTH",
        "BACKBONE_LING3_MLA",
        "AproHostAction",
        "host_tier_action",
        "nvme_fill_frac",
        "extract_final_inp",
    ),
}


@pytest.mark.parametrize("feature", FEATURES)
def test_patch_keeps_feature(feature: str, added: str) -> None:
    missing = _missing(added, FEATURES[feature])
    assert not missing, f"{feature}: missing from the lines the patch adds: {missing}"


def test_prefill_producer_never_skips_device_selection(added: str) -> None:
    assert "if (!has_prestage && !ggml_cuda_prefill_begin(p.cuda, bank))" not in added


def test_small_expert_count_clamp_bounds(added: str) -> None:
    assert "if (n_expert <= 0)" in added
    assert "const size_t max_k = std::max<size_t>(1, size_t(n_expert) / 2);" in added
    assert "const size_t min_k = std::min<size_t>(32, max_k);" in added
    assert "const size_t min_k = std::min<size_t>(32, size_t(n_expert));" not in added

    # The clamp precondition (1 <= min_k <= max_k) holds for all N >= 1, including Mixtral N=8 and 1 <= N < 64.
    for n_expert in range(1, 513):
        max_k = max(1, n_expert // 2)
        min_k = min(32, max_k)
        assert 1 <= min_k <= max_k, f"Invalid clamp bounds for N={n_expert}: min_k={min_k}, max_k={max_k}"
        for ubatch_tokens in (1, 16, 64, 512, 2048, 8192, 32768):
            raw = (ubatch_tokens * n_expert) // 8192
            k_tok = max(min_k, min(raw, max_k))
            assert min_k <= k_tok <= max_k
            if n_expert >= 64:
                assert min_k == 32 and max_k == n_expert // 2


def test_radix_eligible_boundaries_compiled_in_ci(patch_text: str, tmp_path: Path) -> None:
    """Extract chonk_dsa::radix_eligible() from the patch and verify boundaries (compiled with g++ in CI)."""
    match = re.search(
        r"^diff --git a/ggml/src/ggml-cuda/chonk/chonk-prefill\.cuh b/ggml/src/ggml-cuda/chonk/chonk-prefill\.cuh\n(.*?)(?=^diff --git |\Z)",
        patch_text,
        flags=re.MULTILINE | re.DOTALL,
    )
    assert match, "Missing chonk-prefill.cuh in patch"
    header = "\n".join(
        line[1:]
        for line in match.group(1).splitlines()
        if line.startswith("+") and not line.startswith("+++")
    )
    bm = re.search(r"(constexpr int bitmap_cols\s*=\s*[^;]+;)", header)
    fn = re.search(r"(inline bool radix_eligible\s*\([^)]*\)\s*\{.*?\n\})", header, flags=re.DOTALL)
    assert bm and fn, "Could not extract bitmap_cols / radix_eligible from chonk-prefill.cuh"
    assert "ncols <= bitmap_cols && nrows > row_threshold" in fn.group(1), (
        f"Unexpected radix_eligible body: {fn.group(1)}"
    )

    gxx = shutil.which("g++")
    if gxx is None:
        if os.environ.get("CI"):
            pytest.fail("g++ is required in CI to compile the radix_eligible() boundary test")
        return

    cpp_src = tmp_path / "test_radix_eligible_ci.cpp"
    exe_path = tmp_path / "test_radix_eligible_ci"
    cpp_src.write_text(
        "#include <cassert>\n"
        "#include <climits>\n"
        "#include <cstdint>\n"
        "#include <initializer_list>\n\n"
        f"{bm.group(1)}\n\n"
        f"{fn.group(1)}\n\n"
        "int main() {\n"
        "    for (int threshold : {1, 2}) {\n"
        "        for (int64_t ncols : {int64_t(2047), int64_t(2048), int64_t(65535), int64_t(65536),\n"
        "                              int64_t(65537), int64_t(66560), int64_t(81920), int64_t(131072),\n"
        "                              int64_t(131073), int64_t(140000)}) {\n"
        "            for (int64_t nrows : {int64_t(0), int64_t(1), int64_t(2), int64_t(3),\n"
        "                                  int64_t(4), int64_t(16), int64_t(17), int64_t(512)}) {\n"
        "                for (int64_t k : {int64_t(0), int64_t(1), int64_t(32), int64_t(33),\n"
        "                                  int64_t(2048), int64_t(2049)}) {\n"
        "                    const bool expect = ncols >= 2048 && ncols <= 65536 &&\n"
        "                                        nrows > threshold && k > 0 && k <= 2048;\n"
        "                    assert(radix_eligible(ncols, nrows, k, threshold) == expect);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        assert(!radix_eligible(65536, int64_t(INT32_MAX) + 1, 2048, threshold));\n"
        "    }\n"
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    comp = subprocess.run(
        [gxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(cpp_src), "-o", str(exe_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert comp.returncode == 0, f"g++ compile failed: {comp.stderr}"
    run = subprocess.run([str(exe_path)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"radix_eligible boundary test failed: {run.stderr}"


def test_tune_hint_and_mmproj_host_budget_in_ci(patch_text: str, tmp_path: Path) -> None:
    """Verify common.cpp tune_hint and mmproj_reserve.host accounting directly from the patch."""
    match = re.search(
        r"^diff --git a/common/common\.cpp b/common/common\.cpp\n(.*?)(?=^diff --git |\Z)",
        patch_text,
        flags=re.MULTILINE | re.DOTALL,
    )
    assert match, "Missing common/common.cpp in patch"
    added_common = "\n".join(
        line[1:]
        for line in match.group(1).splitlines()
        if line.startswith("+") and not line.startswith("+++")
    )
    hint_m = re.search(r"tune_hint\s*=\s*([^;]+);", added_common)
    assert hint_m, "Missing tune_hint assignment in common/common.cpp"
    hint_expr = hint_m.group(1).strip()
    assert "!pinned" in hint_expr, f"tune_hint must suppress pinned CUDA experts: {hint_expr}"
    assert "params.mmproj_reserve.host" in added_common
    assert "host.compute + params.mmproj_reserve.host" in added_common
    assert "m.mem.back().compute + params.mmproj_reserve.host" in added_common

    gxx = shutil.which("g++")
    if gxx is None:
        if os.environ.get("CI"):
            pytest.fail("g++ is required in CI to compile the tune_hint / mmproj host-budget check")
        return

    cpp_src = tmp_path / "test_tune_hint_ci.cpp"
    exe_path = tmp_path / "test_tune_hint_ci"
    cpp_src.write_text(
        "#include <cassert>\n"
        "#include <cstdint>\n\n"
        "static bool eval_tune_hint(bool igpu, bool pinned, double cached, int64_t ram_avail, int64_t ram_need) {\n"
        f"    return {hint_expr};\n"
        "}\n\n"
        "static int64_t eval_ram_need(int64_t host_model, int64_t ctx, int64_t compute, int64_t mmproj_host) {\n"
        "    return host_model + ctx + compute + mmproj_host;\n"
        "}\n\n"
        "int main() {\n"
        "    // Pinned CUDA host experts must NEVER print the --moe-cache-cpu-share hint.\n"
        "    assert(!eval_tune_hint(false, true, 0.20, 96000, 60000));\n"
        "    // Integrated GPU must never print the hint.\n"
        "    assert(!eval_tune_hint(true, false, 0.20, 96000, 60000));\n"
        "    // Unpinned discrete GPU with <50% cache and sufficient RAM prints the hint.\n"
        "    assert(eval_tune_hint(false, false, 0.35, 96000, 60000));\n"
        "    // Unpinned discrete GPU where mmproj_host pushes ram_need over ram_avail suppresses the hint.\n"
        "    const int64_t need = eval_ram_need(58000, 1000, 500, 2000);\n"
        "    assert(need == 61500);\n"
        "    assert(!eval_tune_hint(false, false, 0.35, 60000, need));\n"
        "    assert(!eval_tune_hint(false, false, 0.50, 96000, 60000));\n"
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    comp = subprocess.run(
        [gxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(cpp_src), "-o", str(exe_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert comp.returncode == 0, f"g++ compile failed: {comp.stderr}"
    run = subprocess.run([str(exe_path)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"tune_hint / mmproj host-budget test failed: {run.stderr}"


# --- live apply on the pinned base ----------------------------------------------------


def test_patch_applies_and_reverses_cleanly_on_pinned_base(tmp_path: Path) -> None:
    repo = _find_pinned_llama_repo()
    if repo is None:
        pytest.skip("Set CHONK_LLAMA_SRC to a local checkout containing the pinned base commit")

    work = tmp_path / "llama_verify"
    clone = _git("clone", "--shared", "--no-checkout", repo, work)
    assert clone.returncode == 0, clone.stderr
    for key, value in (("core.longpaths", "true"), ("core.autocrlf", "false")):
        assert _git("-C", work, "config", key, value).returncode == 0
    checkout = _git("-C", work, "checkout", "--detach", PINNED_BASE_COMMIT)
    assert checkout.returncode == 0, checkout.stderr

    # error: the patch must stay free of whitespace errors.
    for args in (("--whitespace=error", "--check"), ("--whitespace=error",)):
        applied = _git("-C", work, "apply", *args, PATCH)
        assert applied.returncode == 0, f"git apply {args} failed: {applied.stderr}"
    assert _git("-C", work, "diff", "HEAD").stdout, "The patch changed nothing"

    # Spot-check the patched files, not only the patch text.
    moe_cache_cpp = (work / "src" / "llama-moe-cache.cpp").read_text(encoding="utf-8")
    assert not _missing(
        moe_cache_cpp,
        (
            "static const int64_t limit = chonk_configured_graph_rows();",
            "g.n_slots / n_expert_used",
            "has_prestage ? !ggml_cuda_prefill_set_device(p.cuda) : !ggml_cuda_prefill_begin(p.cuda, bank)",
            "const size_t max_k = std::max<size_t>(1, size_t(n_expert) / 2);",
            "const size_t min_k = std::min<size_t>(32, max_k);",
        ),
    )
    speculative_cpp = (work / "common" / "speculative.cpp").read_text(encoding="utf-8")
    assert not _missing(
        speculative_cpp,
        (
            "impl->on_draft_truncated(seq_id, result.size());",
            "sinfos[seq_id].n_draft_last = n_draft;",
            "GGML_ASSERT(result_q.empty() || result_q.size() == result.size());",
        ),
    )

    reversed_ = _git("-C", work, "apply", "--reverse", "--whitespace=error", PATCH)
    assert reversed_.returncode == 0, f"reverse failed: {reversed_.stderr}"
    status = _git("-C", work, "status", "--porcelain")
    assert status.returncode == 0 and status.stdout == "", f"Dirty tree after reverse: {status.stdout}"
    diff = _git("-C", work, "diff", "--binary", "HEAD")
    assert diff.returncode == 0 and diff.stdout == "", "Reverse apply left a diff"


# --- both workflows run the apply test above --------------------------------------------


def test_ci_preflight_provides_the_pinned_repo() -> None:
    workflow = ROOT / ".github" / "workflows" / "ci-preflight.yml"
    data = yaml.safe_load(workflow.read_text(encoding="utf-8"))
    assert data["env"]["LLAMA_CPP_BASE_SHA"] == PINNED_BASE_COMMIT
    steps = data["jobs"]["preflight"]["steps"]
    fetch = next(s for s in steps if s.get("name") == "Fetch pinned llama.cpp base for patch apply tests")
    assert ("${LLAMA_CPP_BASE_SHA}" in fetch["run"]) or (PINNED_BASE_COMMIT in fetch["run"])
    test_step = next(s for s in steps if s.get("name") == "Run CPU-only test suite")
    assert test_step["env"]["CHONK_LLAMA_SRC"] == "${{ github.workspace }}/llama_src"


def test_release_workflow_resolve_config_provides_the_pinned_repo() -> None:
    workflow = ROOT / ".github" / "workflows" / "release-binaries.yml"
    data = yaml.safe_load(workflow.read_text(encoding="utf-8"))
    assert data["env"]["LLAMA_CPP_BASE_SHA"] == PINNED_BASE_COMMIT
    steps = data["jobs"]["resolve-config"]["steps"]
    fetch = next(s for s in steps if s.get("name") == "Fetch pinned llama.cpp base for patch apply tests")
    assert ("${LLAMA_CPP_BASE_SHA}" in fetch["run"]) or (PINNED_BASE_COMMIT in fetch["run"])
    test_step = next(s for s in steps if s.get("name") == "Run CPU-only test suite")
    assert test_step["env"]["CHONK_LLAMA_SRC"] == "${{ github.workspace }}/llama_src"


def test_bailingmoe3_dspark_preserves_expert_groups(patch_text: str) -> None:
    match = re.search(
        r"^diff --git a/conversion/bailingmoe3\.py b/conversion/bailingmoe3\.py\n(.*?)(?=^diff --git |\Z)",
        patch_text,
        flags=re.MULTILINE | re.DOTALL,
    )
    assert match, "Missing conversion/bailingmoe3.py in patch"
    body = "\n".join(
        line[1:]
        for line in match.group(1).splitlines()
        if line.startswith("+") and not line.startswith("+++")
    )
    init_match = re.search(
        r"class BailingMoeV3DSparkModel\b.*?def __init__\(.*?\n(.*?)\n    def ",
        body,
        flags=re.DOTALL,
    )
    assert init_match, "Missing BailingMoeV3DSparkModel.__init__ in conversion/bailingmoe3.py"
    init_body = init_match.group(1)
    assert 'merged.pop("text_config", None)' in init_body
    assert '"n_group"' not in init_body
    assert '"topk_group"' not in init_body
    assert "w.add_expert_group_count(int(n_group))" in body
    assert "w.add_expert_group_used_count(int(topk_group))" in body
