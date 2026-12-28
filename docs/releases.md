# Release history

[Install v2.6.0](../README.md#quickstart) | [Verify an archive](V2_RELEASE_ROADMAP.md#manual-verification) | [Performance by build](benchmarks/README.md)

## What's New in v2.6.0

This release uses `llama.cpp` base `5090ef28` and engine `2e9fb79b`. See the [full build pins](V2_RELEASE_ROADMAP.md#engine-provenance).

- Fixes the `chonk run nemochonk` startup crash ([#28](https://github.com/V3sr/chonk.cpp/issues/28)) that affected v2.5.0 and v2.5.1 by disabling `rs_replay` when NemoChonk compact GDP snapshots are active.
- Adds one-command `chonk run deepseek41` for [DeepSeek-V4.1-Flash-1214](models/deepseek41.md) with `--ple --lazy-mode on` for the `Q8_0` Engram table.
- Adds opt-in NVMe prefill RAM reuse (`CHONK_PREFILL_TIER_SPARSE=1`, off by default) for sparse prefill waves, plus Issue [#7](https://github.com/V3sr/chonk.cpp/issues/7) telemetry logging and Issue [#26](https://github.com/V3sr/chonk.cpp/issues/26) OpenCode client notes.

## What's New in v2.5.1

This release uses `llama.cpp` base `5090ef28` and engine `10175ab6`. See the [full build pins](V2_RELEASE_ROADMAP.md#engine-provenance).

- Opt-in mixed-quant overlapped prefill streaming (`CHONK_PREFILL_STREAM_MIXED=1`, off by default), contributed by `@chadstthomas-svg` in [PR #27](https://github.com/V3sr/chonk.cpp/pull/27) for mixed quantized expert types with `LLAMA_MOE_PREFILL_STAGE_OVERLAP=1`.
- Opt-in `CHONK_SPEC_UNION=1` now allows `--jinja` chat template stop strings (`antiprompt`) while preserving stop-word truncation via `process_token()`.
- Opt-in `CHONK_IQ_LOP3_GEMV=1` restricts `MUL_MAT_ID` dispatch to `ncols_dst == 1` so multi-row speculative verification falls back cleanly to stock MMVQ/MMQ.

## What's New in v2.5.0

This release uses `llama.cpp` base `5090ef28` and engine `315052d5`. See the [full build pins](V2_RELEASE_ROADMAP.md#engine-provenance).

- `chonk run ling33` selects a [Ling-3.3-flash](models/ling33.md) text pack for your hardware. Drafting is off by default. Add `--force-draft` for the verified DSpark revision `6c9c4f97`.
- `chonk run` plans memory and downloads missing files. [`chonk connect`](CLIENTS.md) prints client settings. `chonk doctor --share` generates a redacted hardware report locally without uploading it.
- On [NVMe spill](LINUX.md#glm-54-deepseek-v41-flash-and-large-moe-models), `chonk run` enables HostTier reservations, tier management, prefill and pageable expansion automatically. With enough free RAM, pageable memory can fill the gap between the pinned allocation and a 48-50 GiB HostTier budget.
- Experimental options including `CHONK_NVME_IORING`, `CHONK_NVME_SHADOW_PREFETCH` and `CHONK_DUALBANK_ENABLE` remain off by default.

## What's New in v2.4.2

The [published v2.4.2 release](https://github.com/V3sr/chonk.cpp/releases/tag/v2.4.2) uses `llama.cpp` base `80ca635` and engine `5385768`. See the [source build notes](../README.md#source-builds) for this checkout's pins.

- CUDA again uses upstream multi-CTA `top_k_radix_cuda` for top-k inputs above 65K ([#7](https://github.com/V3sr/chonk.cpp/issues/7)). Wide-step fusion now checks for overlap.
- Startup seeding now accounts for prefill headroom and the host-to-device transfer budget. The release also fixes skipped DFly2.1 drafts and host RAM estimates for on-demand vision projectors.
- The launcher adds `glm54` and `nemo422b`. The release also suppresses a misleading `--moe-cache-cpu-share` hint for pinned CUDA experts.
- The Windows installer handles execution policy, full paths and OEM encoding for `chonk.cmd`.

### v2.4.1

- Fixed biased-router scoring in `--chonk-fast` and cache sizing with `--no-mmproj-offload`. The loader accepts BF16 `engram_lookup_norm` and bare `exp_probs_b`.
- Added optional startup seeding and adaptive drafting (`CHONK_DFLY21_EWMA_ADAPT=1`), plus checks for drafting on large 4-bit MoEs with 24 GB cards and Windows `mmap` with HostTier.

### v2.4.0

- Added Hy4.1-flash with a lazily mapped Engram shard, the 0.85B DFly2.1 draft and optional CUDA fusion (`CHONK_HY4_FUSED_OPS=1`) adapted from MIT-licensed `valinor-llm`.
- Added `--chonk-fast` and HostTier, a RAM cache for experts read from disk. [PR #15](https://github.com/V3sr/chonk.cpp/pull/15) added partial `CUDA_Host` pinning through `HostCopyPlan`.
- Fixed an out-of-bounds write for negative expert IDs in `mmvq.cu` ([#9](https://github.com/V3sr/chonk.cpp/issues/9)) and aligned DFlash-2 with upstream changes #35740 and #35503.

### v2.3

- `chonk run nemochonk` downloads missing files and starts the server. `chonk serve` and `chonk -hf` use `--preset auto`. Check your setup with `chonk doctor` and print [client settings](CLIENTS.md) with `chonk clients openai`.
- CUDA checks GGUF metadata for VRAM fit. For [large models](LINUX.md#glm-54-deepseek-v41-flash-and-large-moe-models), it maps files above 0.75x free RAM and reads missing experts from NVMe above 1.2x.
- The [engine and launcher](BENCHMARKS.md#day-1-glm-54-and-deepseek-v41-flash-support) added GLM-5.4 and DeepSeek-V4.1-Flash support.
- `f1abcd2` groups chonk code behind [six interfaces](BENCHMARKS.md#what-changed-in-the-engine). `GET /chonk_stats` reports cache, prefill and batch counters.
- When `-ctk` uses fewer than 8 bits, the Qwen4 sparse index defaults to `q8_0`.

### v2.2

- `--preset auto` sizes context, batches and VRAM headroom for seven MoE families on 8 to 32 GB cards. `--print-client-config` covers Open WebUI, Cline, Claude Code and OpenAI clients.
- Incremental SSE parsing cut CPU parser time for an 8,192-token Qwen4 reply from 2,774 ms to 2.05 ms (1,353x).
- `--moe-cache-bias` favors cached experts on close scores. `--sparse-down cpu|gpu|both` skips zeros in ReLU^2 experts. GPU mode supports MoE prefetch since v2.3.

### v2.1

- Single-sweep prefill overlaps transfers with `gdp3_v2` and adds a 4x faster BF16 `lightning_indexer` and Blackwell MXFP8.
- Added `--pin-experts` and `--disk-stream` ([#10](https://github.com/V3sr/chonk.cpp/pull/10)), automatic `-ub` scaling at 128K to 1M context ([#17](https://github.com/V3sr/chonk.cpp/issues/17)), `--mmproj-on-demand` ([#13](https://github.com/V3sr/chonk.cpp/pull/13)) and a sparse attention cap ([#14](https://github.com/V3sr/chonk.cpp/pull/14)).
- CUDA builds added A100 support. RTX 5090 reached 764.6 tok/s on code edits. CPU improvements cover top-k filtering, n-gram lookup beyond 64K and host cache planning.
- Added the `[chonk]` startup banner, draft VRAM sizing fix, host-range checks and `GGML_CUDA_GRAPH_VERIFY=1`.
