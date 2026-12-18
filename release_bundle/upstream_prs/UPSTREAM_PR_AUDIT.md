# Upstream PR Factory Audit & Consolidation Matrix (`chonk.cpp`)

**Audit timestamp:** 2026-12-18 UTC (read-only GitHub inspection, CPU-only patch verification)
**Live upstream HEADs checked:**
- `ggml-org/llama.cpp` `master`: `9f7ebbcb92adac5dda02cd4ed6d92e3d796f4567` (18 commits past `#35028` @ `80ca635e`)
- `vllm-project/vllm` `main`: `bf26f0df638cf15049e49a2115f03dff87508cfb`
- `vllm-project/vllm#75326` head: `b4ba5f85324f7a54149b031723a347f2f3c0199f` (`OPEN`, CI Buildkite `#111731` running)

---

## 1. Live Upstream Status & Overlap Audit

| Upstream PR | Repo | Live State | Relevance / Overlap Verdict |
| --- | --- | --- | --- |
| `#35028` | `ggml-org/llama.cpp` | **MERGED** (2026-12-17 22:02Z) | Base NemoChonk Nano/Flash support (`80ca635e`). |
| `#35052` | `ggml-org/llama.cpp` | **MERGED** (2026-12-18 00:21Z) | Built-in NemoChonk MTP tensors (`3ea58b1`). Shifted `src/models/nemochonk.cpp` lines; all patches cleanly rebased onto `9f7ebbc`. |
| `#35025` | `ggml-org/llama.cpp` | **OPEN** (`eauchs`) | Adds pending-input recurrent replay (`rs_replay`) for NemoChonk's *padded square* GDN path. **Complementary** to `05` (rectangular `GGML_OP_GATED_DELTA_PRODUCT` op). **Overlaps** `src/llama-arch.cpp` and `src/llama-context.cpp` with `06` (compact GDP3 snapshot rollback); wait for `05` and rebase `06` onto `#35025` if `#35025` merges first. |
| `#35007` | `ggml-org/llama.cpp` | **OPEN** (`MichelePiperno`) | Direct-I/O SSD read-ahead for large prompt batches (`--moe-cache-prefetch`), disabled during decode. **Orthogonal** to `03` (CUDA `cache_fill` `__ldcs`/ballot) and `04` (same-layer `shortcut_moe_pos1` decode/mixer overlap). |
| `#32066` | `ggml-org/llama.cpp` | **OPEN** (`sanmai`) | Speculative upload of layer `l+1` experts while layer `l` computes. **Distinct** from `04`, which uses NemoChonk's exact same-layer `shortcut_moe_pos1` routing (zero wasted PCIe transfers). |
| `#31037` / `#31031` | `ggml-org/llama.cpp` | **OPEN** | General trimmed draft output head / vocab support. **Supersedes** the NemoChonk-specific 32K `draft_output_vocab_map` experiment from raw `pr5` (kept in `chonk.cpp` repo only). |
| `#35078` | `ggml-org/llama.cpp` | **OPEN** | Vulkan `BK=32` lightning indexer variant. **Orthogonal** to `01` (CUDA 4-head prefill tile precision fix). |
| `#26812` | `ggml-org/llama.cpp` | **OPEN** | Multi-tile CUDA argmax throughput split. **Orthogonal** to `02` (lowest-index tie-breaking and leading-NaN CPU parity fix). |
| `#75326` | `vllm-project/vllm` | **OPEN** (`mgoin`) | Mistral 5 NemoChonk support. Commit `228b28c432` deleted `mxfp4_routed_experts.py` and moved routed experts to the standard MXFP4 oracle (where `--moe-backend humming` already works on SM12x). At `02:51Z`, `@mgalexander` posted the exact 1-line `sparse_mqa.py` SM12x fix on `#75326`; `all_reduce_wide_residual.py:150` still needs the `is_device_capability_family(100)` guard. |

---

## 2. Consolidated OSS PR Factory Matrix (`release_bundle/upstream_prs/`)

Every patch below was rebased onto live upstream HEAD, scrubbed of internal lab identifiers, verified pure ASCII + LF, and checked with `git apply --check`, `git apply --index --check`, and `git apply --whitespace=error --check`. All six `llama.cpp` patches (`01` through `06`) also apply sequentially together onto `9f7ebbc` with zero conflicts.

| # | Slug | Target Repo | Standalone vs Stacked | Diff Size | `git apply --check` on Live HEAD | Upstream Overlap Verdict | Recommendation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `01` | `01_llamacpp_cuda_lightning_indexer_fp32_tile` | `ggml-org/llama.cpp` | Standalone (`master` `9f7ebbc`) | 2 files, `+36/-18` | **PASS** | None (`#35078` is Vulkan only) | **Open Day-0** |
| `02` | `02_llamacpp_cuda_argmax_tiebreak_parity` | `ggml-org/llama.cpp` | Standalone (`master` `9f7ebbc`) | 1 file, `+5/-3` | **PASS** | None (`#26812` is multi-tile perf) | **Open Day-0** |
| `03` | `03_llamacpp_cuda_moe_cache_fill_streaming` | `ggml-org/llama.cpp` | Standalone (`master` `9f7ebbc`) | 1 file, `+25/-13` | **PASS** | None (`#35007` is SSD prefill) | **Open Day-0** |
| `04` | `04_llamacpp_nemochonk_shortcut_moe_overlap` | `ggml-org/llama.cpp` | Standalone (`master` `9f7ebbc`) | 6 files, `+80/-24` | **PASS** | Orthogonal to `#35007` / `#32066` | **Open Day-0** |
| `05` | `05_llamacpp_gdp3_native_op` | `ggml-org/llama.cpp` | Standalone (`master` `9f7ebbc`) | 14 files, `+613/-21` | **PASS** | Complementary to `#35025` (padded GDN) | **Open Day-0** |
| `06` | `06_llamacpp_gdp3_compact_rollback` | `ggml-org/llama.cpp` | Stacked on `05` | 8 files, `+74/-28` | **PASS** (on `9f7ebbc + 05`) | Coordinates with `#35025` on `llama-arch.cpp` / `llama-context.cpp` | **Stacked (wait on `05`)** |
| `07` | `07_vllm_sm120_sparse_mqa_and_residual_guard` | `vllm-project/vllm` | Stacked on `#75326` (`b4ba5f8532`) | 2 files, `+3/-2` | **PASS** (on `#75326` head; N/A on `main`) | Targets unmerged `#75326`; 2 of 4 legacy hunks obsolete after `228b28c432` | **Stacked / Hold (wait on `#75326` merge + live G4 receipt)** |

---

## 3. Mapping: Raw Lab Bundles (`pr1..pr5`) -> Consolidated Disposition

| Raw Lab Bundle / Patch | Disposition | Notes |
| --- | --- | --- |
| `pr1_llamacpp_gdp3` (`gdp3_pr1_on_merged_35028.patch`) | -> **`05_llamacpp_gdp3_native_op`** (Open Day-0) | Cleanly rebased onto `9f7ebbc`; populated with verified RTX 3090 receipts from `rtx3090_day0_receipt.json` (zero `[TBD:...]` placeholders). |
| `pr2_llamacpp_dsa_topk_cuda8k` (`llamacpp_35028_dsa_topk_and_longctx_fix.patch`) | -> **`01_llamacpp_cuda_lightning_indexer_fp32_tile`** (Open Day-0) | Cleanly rebased onto `9f7ebbc`; populated with verified RTX 3090 rank-flip & NaN repro receipts. |
| `pr3_vllm_sm120_humming_tanh16` (`vllm_mistral5_sm120_humming_and_clamp16.patch`) | -> **`07_vllm_sm120_sparse_mqa_and_residual_guard`** (Stacked / Hold on `#75326`) | Rebased to 2 files (`+3/-2`) against live `#75326@b4ba5f8532` after `228b28c432` removed `mxfp4_routed_experts.py`. Legacy 4-file patch remains in `pr3_vllm_sm120_humming_tanh16/` only for the pinned `mistral/Mistral5-NemoChonk-Preview@16916ca8` fork used by the Colab G4 notebook. |
| `pr4_llamacpp_shortcut_moe_prefetch` (overlap hunks) + `pr5` (`build_shared` overlap hunk) | -> **`04_llamacpp_nemochonk_shortcut_moe_overlap`** (Open Day-0) | Single-concern NemoChonk graph overlap (mixer + dense shared FFN inside `after_lookup`). |
| `pr4_llamacpp_shortcut_moe_prefetch` (`LLAMA_MOE_CACHE_STATS=1` JSON telemetry) | -> **Keep in `chonk.cpp` repo only** | Benchmarking instrumentation (`dev.clock` +3 counters, `stderr` JSON); not idiomatic upstream API. |
| `pr5` (`argmax.cu` tie-breaking & leading-NaN fix) | -> **`02_llamacpp_cuda_argmax_tiebreak_parity`** (Open Day-0) | Split out of `pr5` kitchen sink as a pure 1-file (`+5/-3`) CUDA correctness bugfix. |
| `pr5` (`internal-ops.cu` drop L1 prefetch, warp-ballot fast exit, `__ldcs` streaming loads) | -> **`03_llamacpp_cuda_moe_cache_fill_streaming`** (Open Day-0) | Split out of `pr5` kitchen sink as a pure 1-file (`+25/-13`), zero-env-var CUDA kernel PR. |
| `pr5` (`ggml_gated_delta_product_ext` + compact GDP3 partial rollback) | -> **`06_llamacpp_gdp3_compact_rollback`** (Stacked on `05`) | Split out cleanly onto `05`; coordinate with `#35025` if `#35025` merges first. |
| `pr5` (`LLAMA_MOE_CACHE_FILL_CTAS` env var) | -> **Keep in `chonk.cpp` repo only** | Hardware-specific tuning knob (`4` CTAs optimal on RTX 3090 vs upstream `2`); upstream prefers auto-tuning or clean constants over env vars. |
| `pr5` (`LLAMA_MOE_CACHE_BORROW=0` env var) | -> **Keep in `chonk.cpp` repo only** | Env-var bypass for `moe_cache_borrow_reserve`; fork-specific tuning knob for 24 GB VRAM budgets. |
| `pr5` (`LLAMA_DRAFT_GPU_ARGMAX=1` + 32K `nemochonk.draft_output_vocab_map`) | -> **Keep in `chonk.cpp` repo only** | Hardcoded 262K -> 32K identity prefix map hurt acceptance (`69.48% -> 58.55%`), is unused in the winning `107.92 tok/s` run, and is superseded upstream by `#31037` / `#31031`. `llama_attach_draft_argmax` adds a NemoChonk-only `LLAMA_API` symbol behind an env var; keep in `chonk.cpp` unless generalized into model-agnostic backend sampling later. |

---

## 4. Recommended Submission Order

1. **Open Day-0 on `ggml-org/llama.cpp` `master` (5 independent PRs, zero conflicts):**
   - `01_llamacpp_cuda_lightning_indexer_fp32_tile` (highest-priority bugfix)
   - `02_llamacpp_cuda_argmax_tiebreak_parity` (8-line CUDA correctness bugfix)
   - `03_llamacpp_cuda_moe_cache_fill_streaming` (clean 1-file CUDA kernel optimization)
   - `04_llamacpp_nemochonk_shortcut_moe_overlap` (`+10.63%` verified decode win, zero wasted transfers)
   - `05_llamacpp_gdp3_native_op` (`48 -> 24 MiB` compact state, `1.143x` kernel speedup, `19/19` parity)
2. **Open Stacked Follow-Up on `ggml-org/llama.cpp` after `05` merges (1 PR):**
   - `06_llamacpp_gdp3_compact_rollback` (rebase onto `#35025` if `#35025` lands first)
3. **Hold on `vllm-project/vllm` (1 PR):**
   - `07_vllm_sm120_sparse_mqa_and_residual_guard` (wait for `#75326` merge + live SM120 G4 smoke/Hopper parity receipt; check if `#75326` folds the `sparse_mqa.py` 1-liner in before merging)
4. **Ship full 107.92 tok/s tuning stack in `chonk.cpp` repo:**
   - Includes `01` through `06` plus the `chonk.cpp`-only tuning knobs (`LLAMA_MOE_CACHE_FILL_CTAS`, `LLAMA_MOE_CACHE_BORROW=0`, `LLAMA_DRAFT_GPU_ARGMAX=1`, `LLAMA_MOE_CACHE_STATS=1`).
