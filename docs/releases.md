# Release history

[Install v2.6.0](../README.md#quickstart) | [Verify an archive](V2_RELEASE_ROADMAP.md#manual-verification) | [Performance by build](benchmarks/README.md)

## What's New in v2.6.0

- Fixed the v2.5.0 and v2.5.1 startup crash in `chonk run nemochonk` ([#28](https://github.com/V3sr/chonk.cpp/issues/28)). NemoChonk disables `rs_replay` while compact GDP snapshots are active.
- `chonk run deepseek41` starts [DeepSeek-V4.1-Flash-1214](models/deepseek41.md) and reads the `Q8_0` Engram table on demand (`--ple --lazy-mode on`).
- Set `CHONK_PREFILL_TIER_SPARSE=1` to reuse experts cached in RAM during sparse NVMe prefill waves. This is off by default.
- Telemetry skips empty MoE cache reports and logs prompt checkpoint timings ([#7](https://github.com/V3sr/chonk.cpp/issues/7)).
- The [OpenCode guide](CLIENTS.md#opencode) covers Jinja errors caused by out-of-order tool calls and replies ([#26](https://github.com/V3sr/chonk.cpp/issues/26)).

`llama.cpp` base `5090ef28` | Engine `2e9fb79b` | [Full build pins](V2_RELEASE_ROADMAP.md#engine-provenance)

## What's New in v2.5.1

All three options are off by default.

- With `LLAMA_MOE_PREFILL_STAGE_OVERLAP=1`, set `CHONK_PREFILL_STREAM_MIXED=1` to stream experts of different quantization types during overlapped prefill ([PR #27](https://github.com/V3sr/chonk.cpp/pull/27) by `@chadstthomas-svg`).
- `CHONK_SPEC_UNION=1` now accepts `--jinja` chat template stop strings (`antiprompt`). `process_token()` still truncates output at stop words.
- `CHONK_IQ_LOP3_GEMV=1` limits `MUL_MAT_ID` dispatch to `ncols_dst == 1`. Multi-row speculative verification falls back to stock MMVQ/MMQ.

`llama.cpp` base `5090ef28` | Engine `10175ab6` | [Full build pins](V2_RELEASE_ROADMAP.md#engine-provenance)

## What's New in v2.5.0

- `chonk run ling33` picks a [Ling-3.3-flash](models/ling33.md) text pack for your hardware. Add `--force-draft` to enable drafting with verified DSpark revision `6c9c4f97`.
- `chonk run` plans memory use and downloads missing files. [`chonk connect`](CLIENTS.md) prints client settings. `chonk doctor --share` saves a redacted hardware report locally without uploading it.
- With [NVMe spill](LINUX.md#glm-54-deepseek-v41-flash-and-large-moe-models), `chonk run` automatically enables HostTier reservations, tier management, prefill and pageable expansion. If RAM permits, pageable memory supplements pinned memory to reach the 48-50 GiB HostTier budget.
- Experimental flags `CHONK_NVME_IORING`, `CHONK_NVME_SHADOW_PREFETCH` and `CHONK_DUALBANK_ENABLE` remain off by default.

`llama.cpp` base `5090ef28` | Engine `315052d5` | [Full build pins](V2_RELEASE_ROADMAP.md#engine-provenance)

## What's New in v2.4.2

- CUDA again uses upstream multi-CTA `top_k_radix_cuda` for top-k inputs above 65K ([#7](https://github.com/V3sr/chonk.cpp/issues/7)). Wide-step fusion now checks for overlap.
- Startup seeding accounts for prefill headroom and the host-to-device transfer budget. Fixed skipped DFly2.1 drafts and host RAM estimates for on-demand vision projectors.
- Added `glm54` and `nemo422b` to the launcher. Removed a misleading `--moe-cache-cpu-share` hint for pinned CUDA experts.
- The Windows installer handles execution policy, full paths and OEM encoding for `chonk.cmd`.

[Published v2.4.2](https://github.com/V3sr/chonk.cpp/releases/tag/v2.4.2) used `llama.cpp` base `80ca635` and engine `5385768`. See [source builds](../README.md#source-builds) for this checkout's pins.

### v2.4.1

- Fixed biased-router scoring in `--chonk-fast` and cache sizing with `--no-mmproj-offload`. The loader accepts BF16 `engram_lookup_norm` and bare `exp_probs_b`.
- Added optional startup seeding and adaptive drafting (`CHONK_DFLY21_EWMA_ADAPT=1`).
- Added checks for large 4-bit MoE drafting on 24 GB cards and Windows `mmap` with HostTier.

### v2.4.0

- Added Hy4.1-flash with a lazily mapped Engram shard and the 0.85B DFly2.1 draft. Optional CUDA fusion (`CHONK_HY4_FUSED_OPS=1`) adapts code from MIT-licensed `valinor-llm`.
- Added `--chonk-fast` and HostTier, a RAM cache for experts read from disk. [PR #15](https://github.com/V3sr/chonk.cpp/pull/15) added partial `CUDA_Host` pinning through `HostCopyPlan`.
- Fixed an out-of-bounds write for negative expert IDs in `mmvq.cu` ([#9](https://github.com/V3sr/chonk.cpp/issues/9)). Updated DFlash-2 for upstream changes #35740 and #35503.

### v2.3

- `chonk run nemochonk` downloads missing files and starts the server. `chonk serve` and `chonk -hf` use `--preset auto`.
- `chonk doctor` checks your setup. `chonk clients openai` prints [client settings](CLIENTS.md).
- CUDA checks GGUF metadata for VRAM fit. For [large models](LINUX.md#glm-54-deepseek-v41-flash-and-large-moe-models), it maps files above 0.75x free RAM and reads missing experts from NVMe above 1.2x.
- The [engine and launcher](BENCHMARKS.md#day-1-glm-54-and-deepseek-v41-flash-support) support GLM-5.4 and DeepSeek-V4.1-Flash.
- `f1abcd2` groups chonk code behind [six interfaces](BENCHMARKS.md#what-changed-in-the-engine). `GET /chonk_stats` reports cache, prefill and batch counters.
- When `-ctk` uses fewer than 8 bits, the Qwen4 sparse index defaults to `q8_0`.

### v2.2

- `--preset auto` sizes context, batches and VRAM headroom for seven MoE families on 8 to 32 GB cards. `--print-client-config` covers Open WebUI, Cline, Claude Code and OpenAI clients.
- Incremental SSE parsing cut CPU parser time for an 8,192-token Qwen4 reply from 2,774 ms to 2.05 ms (1,353x).
- `--moe-cache-bias` favors cached experts on close scores. `--sparse-down cpu|gpu|both` skips zeros in ReLU^2 experts. GPU mode supports MoE prefetch since v2.3.

### v2.1

- Single-sweep prefill overlaps transfers with `gdp3_v2`. Added a 4x faster BF16 `lightning_indexer` and Blackwell MXFP8 support.
- Added `--pin-experts` and `--disk-stream` ([#10](https://github.com/V3sr/chonk.cpp/pull/10)), plus `--mmproj-on-demand` ([#13](https://github.com/V3sr/chonk.cpp/pull/13)).
- `-ub` scales automatically at 128K to 1M context ([#17](https://github.com/V3sr/chonk.cpp/issues/17)). Added a sparse attention cap ([#14](https://github.com/V3sr/chonk.cpp/pull/14)).
- CUDA builds support A100. The RTX 5090 reached 764.6 tok/s on code edits.
- Improved CPU top-k filtering, n-gram lookup beyond 64K and host cache planning.
- Fixed draft VRAM sizing. Added the `[chonk]` startup banner, host-range checks and `GGML_CUDA_GRAPH_VERIFY=1`.
