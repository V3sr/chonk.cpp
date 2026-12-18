# chonk.cpp

**Mistral 5 Nano (95B) at 107.9 tok/s on one 24 GB RTX 3090.** That's the median for 128 generated tokens after a 4,096-token prompt. The same setup read the prompt at 576 tok/s.

On a short Python prompt, stock `llama.cpp` generated 28.0 tok/s cold. With chonk.cpp I got **93.1 cold and 99.4 warm**.

The native MXFP4 experts stay in system RAM. The test PC had 64 GB of RAM and used up to 21.88 GiB of dedicated VRAM.

[Run on Windows](#windows-quickstart) | [See the benchmarks](#benchmarks) | [Check output quality](#output-checks) | [Try Colab G4](#colab-g4)

| [Watch the terminal demo](release_bundle/viral_kit/nemochonk_3090_108tps_demo.mp4) | [Compare workloads](#benchmarks) |
| --- | --- |
| ![Stacked terminal demo on one RTX 3090](release_bundle/viral_kit/nemochonk_3090_108tps_demo.gif) | ![Decode speeds by workload](release_bundle/viral_kit/card1_hero_speed.png) |

## Windows quickstart

You need a [patched llama.cpp build](#patches), both the 49.72 GiB Q8_0-MXFP4 target and 1.80 GiB MTP-2 draft GGUF (both hosted on [Hugging Face](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF)). The launcher starts a local server. It assumes you already have the binaries and weights.

From the repo root, set `$root` to your weights directory and `$bin` to the folder containing the patched `llama-server.exe`.

```powershell
$root = 'E:\models\nemochonk-nano'
$bin = '.\bin'
$model = Join-Path $root 'q8_trunk_mxfp4\NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf'
$draft = Join-Path $root 'mtp_quant\mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf'
$launcher = '.\release_bundle\run_nemochonk_3090_108tps.ps1'
& $launcher -BinDir $bin -ModelPath $model -DraftPath $draft
```

The [launcher](release_bundle/run_nemochonk_3090_108tps.ps1) listens on `127.0.0.1:8080`. For a cold and warm comparison, send the same prompt twice with temperature 0, seed 35028 and `cache_prompt=false`.

### Colab G4

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/V3sr/chonk.cpp/blob/main/release_bundle/colab_g4_nemochonk_nano.ipynb) [G4 setup guide](release_bundle/COLAB_G4_GUIDE.md) | [Notebook](release_bundle/colab_g4_nemochonk_nano.ipynb)

The notebook targets a 96 GB RTX PRO 6000 Blackwell. The benchmarks below ran on the 3090.

## Benchmarks

I used one RTX 3090, a Ryzen 9 9950X3D2, 64 GB DDR5 and Windows 11. The base was [llama.cpp #35028](https://github.com/ggml-org/llama.cpp/pull/35028) at `80ca635e13fe0baadbb82861e5937b0400ce7ba2`.

**Short prompt.** Each run generated 256 tokens for the same Python task, merging overlapping intervals. The final configuration reached **3.32x cold** and **3.55x warm** against stock's cold result.

| Configuration | Cold tok/s | Warm tok/s |
| --- | ---: | ---: |
| Stock static offload | 28.00 | n/a |
| Compact GDP3 and expert cache | 62.95 | n/a |
| Add PCIe prefetch | 69.64 | n/a |
| Q4_K_M draft with MTP-2 | 68.70 | 71.94 |
| chonk.cpp with Q3Kout-Q2Kexp, MTP-2, rollback and GPU argmax | 93.09 | 99.41 |

**Other workloads.** The 4k test used a repeated passage. The code edit used a separate prompt and the concurrency test measured total throughput across requests.

| Workload | Result | What the rate counts |
| --- | ---: | --- |
| 4,096 in, 128 out | 107.92 tok/s | Median decode across three runs, excluding prefill |
| Code edit | 158.34 tok/s | Warm decode with `ngram-mod` and MTP-2 |
| 8 simultaneous requests | 209.08 tok/s | Total tokens divided by elapsed time, 128 per request |

[Stock and prefetch](docs/receipts/rtx3090_abc_mtp_receipt.json) | [Q4_K_M runs](docs/receipts/rtx3090_arm_d_maxperf_receipt.json) | [Final runs and other workloads](docs/receipts/rtx3090_arm_e_100tps_finisher_receipt.json)

## Output checks

All three cold runs matched the BF16 MTP-1 draft run token for token on the short prompt (SHA-256 prefix `a3c1796485c1b8a3`). Stock static offload produced a different sequence. The [CUDA tests](docs/receipts/rtx3090_day0_receipt.json) passed 19/19 GDP3 cases with fast math on and again with it off.

I measured the change in next-token predictions on [WikiText-2](docs/receipts/rtx3090_wikitext2_kld_receipt.json) with `llama-perplexity --kl-divergence` over 32 chunks of 512 tokens. Against the official BF16-MXFP4 model, perplexity rose **0.17%**. Long-context task accuracy remains open.

| Stock reference | Mean KLD | Perplexity, patched vs stock | Same top-1 | Log-PPL correlation |
| --- | ---: | --- | ---: | ---: |
| Same Q8_0-MXFP4 weights | 0.002110 | 5.7456 vs 5.7421 | 98.15% | 99.95% |
| Official BF16-MXFP4 | 0.002111 | 5.7456 vs 5.7357 | 98.125% | 99.94% |

## How the model fits

The 49.72 GiB model has a Q8_0 trunk and 56 routed MXFP4 expert tensors. The expert weights take 44.6 GiB in pinned system RAM. Windows counts that allocation as shared memory. A 12,447 MiB cache holds frequently used experts on the GPU.

The router picks experts before the mixer finishes. A CUDA stream fetches missing weights over PCIe while the mixer and shared feed-forward network run. Prefetch raised decode from 62.95 to 69.64 tok/s at the same 85.24% cache hit rate with identical output. When the model rejects draft tokens, chonk.cpp rolls back the recurrent state in place.

![Expert prefetch and WikiText-2 results](release_bundle/viral_kit/card2_kld_and_arch.png)

### What slowed it down

- [CPU sharing](docs/receipts/rtx3090_arm_d_maxperf_receipt.json) at 0.15 and 0.25 cost 8.7 and 9.2 warm tok/s against 0.00 without drafting. Moving Q4_K_M draft experts to the CPU cost 6.0 cold tok/s.
- The [32K draft head](docs/receipts/rtx3090_arm_e_plus_strike_receipt.json) dropped acceptance from 69.48% to 58.55%. MXFP4 reuse cost 1.5 warm tok/s.
- The fastest decode setup read 4,096 input tokens at 576 tok/s. A [separate run without drafts](docs/receipts/rtx3090_arm_e_plus_strike_receipt.json) reached 1,618 tok/s with `-ub 8192`.

## Patches

Five standalone patches target `ggml-org/llama.cpp` `master` (submitted upstream one PR at a time per `llama.cpp`'s new-contributor policy), plus one stacked compact-rollback follow-up (`06`) and one held `vllm-project/vllm` SM12x follow-up (`07`, waiting on `#75326`). Fork-only tuning knobs (`LLAMA_MOE_CACHE_FILL_CTAS`, `LLAMA_MOE_CACHE_BORROW=0`, `LLAMA_DRAFT_GPU_ARGMAX`, `LLAMA_MOE_CACHE_STATS`) stay in `chonk.cpp`. See the [audit matrix](release_bundle/upstream_prs/UPSTREAM_PR_AUDIT.md).

| Patch | Change | Status | Link |
| --- | --- | --- | --- |
| [llama.cpp 01](release_bundle/upstream_prs/01_llamacpp_cuda_lightning_indexer_fp32_tile/PR_BODY.md) | Avoid half2 narrowing in the 4-head CUDA lightning indexer tile | Patch ready (upstream 1-at-a-time) | [patch](release_bundle/upstream_prs/UPSTREAM_PR_AUDIT.md) |
| [llama.cpp 02](release_bundle/upstream_prs/02_llamacpp_cuda_argmax_tiebreak_parity/PR_BODY.md) | Fix CUDA ARGMAX lowest-index tie-breaking and leading-NaN parity | Patch ready (upstream 1-at-a-time) | [patch](release_bundle/upstream_prs/UPSTREAM_PR_AUDIT.md) |
| [llama.cpp 03](release_bundle/upstream_prs/03_llamacpp_cuda_moe_cache_fill_streaming/PR_BODY.md) | Stream MoE cache fills with `__ldcs` and skip hit-only layers | Patch ready (upstream 1-at-a-time) | [patch](release_bundle/upstream_prs/UPSTREAM_PR_AUDIT.md) |
| [llama.cpp 04](release_bundle/upstream_prs/04_llamacpp_nemochonk_shortcut_moe_overlap/PR_BODY.md) | Overlap NemoChonk shortcut MoE cache fills with mixer and shared FFN | Patch ready (upstream 1-at-a-time) | [patch](release_bundle/upstream_prs/UPSTREAM_PR_AUDIT.md) |
| [llama.cpp 05](release_bundle/upstream_prs/05_llamacpp_gdp3_native_op/PR_BODY.md) | Add rectangular `GATED_DELTA_PRODUCT` op and 24 MiB compact state | Patch ready (upstream 1-at-a-time) | [patch](release_bundle/upstream_prs/UPSTREAM_PR_AUDIT.md) |
| [llama.cpp 06](release_bundle/upstream_prs/06_llamacpp_gdp3_compact_rollback/PR_BODY.md) | Add multi-slot snapshot retention for compact GDP3 rollback | Stacked on 05 | [patch](release_bundle/upstream_prs/06_llamacpp_gdp3_compact_rollback/PR_BODY.md) |
| [vLLM 07](release_bundle/upstream_prs/07_vllm_sm120_sparse_mqa_and_residual_guard/PR_BODY.md) | Enable SM12x Triton sparse MQA and guard SM100-only MNNVL residual fusion | Hold on vLLM #75326 | [patch](release_bundle/upstream_prs/07_vllm_sm120_sparse_mqa_and_residual_guard/PR_BODY.md) |

For v2 I plan to test double-buffered pp4096 prefill and run uncapped 32K/65K LiveCodeBench v6 and cyber evaluations.

Star chonk.cpp to follow those runs. If you test a 3090, 4090 or 5090, share your prompt length, prefill rate and cold and warm decode speeds.
