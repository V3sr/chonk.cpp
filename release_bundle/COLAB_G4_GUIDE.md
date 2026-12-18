# One-Click Google Colab G4 Companion Guide (`RTX PRO 6000 Blackwell 96 GB`, `sm_120`)

Drop-in README section and "Open in Colab" badge snippet for our Day-1 `Mistral 5 NemoChonk-Nano-95B-A7B` v1.0 release. Companion notebook: `colab_g4_nemochonk_nano.ipynb`.

---

## Drop-In README Badge Snippet

Replace `<OWNER>/<REPO>` and the notebook path (e.g. `notebooks/colab_g4_nemochonk_nano.ipynb`) with your public v1.0 repository coordinates before publishing:

```markdown
[![Open In Colab (G4 96GB)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<OWNER>/<REPO>/blob/main/notebooks/colab_g4_nemochonk_nano.ipynb)
```

---

## Drop-In README Section: Run on Google Colab G4 (96 GB Blackwell `sm_120`)

### Run `NemoChonk-Nano-95B-A7B` Live on Google Colab G4 (96 GB VRAM)

[![Open In Colab (G4 96GB)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<OWNER>/<REPO>/blob/main/notebooks/colab_g4_nemochonk_nano.ipynb)

`mistralai/NemoChonk-Nano-95B-A7B-Preview` (revision `9cd610c3f4de49ebdaed5ca745acee74757713d6`, 95.2B total / 6.7B active, MXFP8 trunk + packed MXFP4 routed experts, ~58 GiB weights) fits **entirely inside VRAM** on a single **Google Colab G4 (`RTX PRO 6000 Blackwell`, `sm_120`, 96 GB)** with **~38 GB of headroom** left for long-context KV cache (`128K-256K`), DSA indexer tables, and activations.

| Colab GPU Runtime | Compute Cap | VRAM | Path 1 (`llama.cpp` `#35028` + GDP3 + DSA fix) | Path 2 (`vLLM#75326` + Humming `sm_120`) |
| --- | --- | ---: | --- | --- |
| **Colab G4 (RTX PRO 6000 Blackwell)** | `sm_120` | 96 GB | Full VRAM (`120a-real`, ~38 GB KV headroom, MTP-3) | Supported (community `sm_120` HummingIndexedExperts route) |
| **Colab H100 / H200** | `sm_90` | 80-141 GB | Full VRAM (`90`, >=20 GB KV headroom) | Official Hopper Mistral vLLM fork (official gold route) |
| **Colab A100-80GB** | `sm_80` | 80 GB | Full VRAM (`80`, ~22 GB KV headroom) | Unsupported (vLLM fork requires SM90 / SM100 / patched SM120) |
| **Colab L4** | `sm_89` | 24 GB | Partial CPU expert offload only (`-cmoe` / `-ot`) | Unsupported (~59 GiB weights exceed VRAM) |

### What the Companion Notebook Runs (4 Steps)

1. **Hardware & Environment Detection:** Queries `nvidia-smi` and `nvcc`, verifies `RTX PRO 6000` (`sm_120`, 96 GB) vs A100/H100/L4, auto-sets `CMAKE_CUDA_ARCHITECTURES=120a-real` (required for Blackwell FP4 Tensor Core MMA; never bare `120`) and `TORCH_CUDA_ARCH_LIST=12.0`, checks free disk space, and optionally reads `HF_TOKEN` from Colab Secrets without printing it.
2. **Path 1 (`llama.cpp` Master `#35028` + Compact `GDP3` + 4-Head Lightning Indexer Fix + MTP `draft-mtp`):**
   - Checks out pinned `ggml-org/llama.cpp` merged `#35028` (`80ca635e13fe0baadbb82861e5937b0400ce7ba2`), verifies SHA-256 and applies:
     - `gdp3_pr1_on_merged_35028.patch` (`bee0dc58078e57d2cfba1f92be5e4d4ecbadb29df8cfd9968001e4bb251b81d0`): native rectangular `GGML_OP_GATED_DELTA_PRODUCT` (`LLAMA_NEMOCHONK_GDP3=compact`, halving 32-mixer F32 recurrent state from `48 MiB` to `24 MiB` per sequence when `n_rs_seq == 0`).
     - `llamacpp_35028_dsa_topk_and_longctx_fix.patch` (`37a66df8b3ae13e168a7c3c548751aa2e1f614870f777f7c38b24e65ab19c861`): fixes 4-head CUDA prefill tile (`lightning_indexer_kernel_tile`) F32/BF16/quantized key narrowing (`half2` -> `float2` in 32-key tiles, preserving the `33,152 B` shared-memory budget), eliminating F32 rank inversion and masked `NaN`, plus `n_kv` parity assert and `min(n_kv, indexer_top_k)` clamp.
   - Runs `test-backend-ops` CUDA parity/perf checks on `GATED_DELTA_PRODUCT`, `LIGHTNING_INDEXER`, and `TOP_K` / `TOP_K_MASK`.
   - Launches `llama-server` fully in VRAM (`-ngl all -fa on -c 131072`, anti-loop defaults `--temp 1.0 --top-p 1.0 --min-p 0.005 --top-k 0`, never `top_p=0.95`) with optional native MTP-3 (`--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-sampling greedy --spec-draft-ngl all`).
3. **Path 2 (`vLLM#75326` + `@nkuhn-vmw` `HummingIndexedExperts` + `tanh clamp 16` `sm_120` Patch):**
   - Runs a fast CPU-safe fail-closed numerical self-check of `MoEActivation.CLAMPED_RELU2_NO_MUL`: `relu(16.0 * tanh(x / 16.0))^2` (`<= 256.0`), proving why unclamped `FlashInferB12xExperts` / `b12x` (`relu(64)^2 = 4096.0`, 16x overshoot) must never be substituted.
   - Materializes and SHA-256 verifies our 4-file `sm_120` patch (`c5cb44ec97256c976da95e3dd7aff93c9417b8df32bac5ec45dfa04e2dd745d4`) against `mistral/Mistral5-NemoChonk-Preview@16916ca8d880553d3fa46e40715654c1b6d2f2c3`, reproducing `@nkuhn-vmw`'s 3 predicate edits from [`vllm-project/vllm#75326#issuecomment-7823604545`](https://github.com/vllm-project/vllm/pull/75326#issuecomment-7823604545) (with credit to `@Jucedik23` in comments `7817511042` and `7817894799`) plus an SM10x MNNVL residual fusion guard.
   - Builds an isolated venv (`TORCH_CUDA_ARCH_LIST=12.0`), sets `VLLM_HUMMING_MOE_GEMM_TYPE=indexed`, runs a finite TP1 `>2048`-token DSA smoke check asserting `activation_tanh_clamp_scale == 16.0` and `Using HummingIndexedExperts` (failing closed on `b12x`, `CuTe`, or `FlashMLA`), and optionally starts OpenAI-compatible `vllm serve` on port `8000`.
4. **Live Reproducible Speed Probe + `CTIBench` Mini-Smoke:**
   - Auto-detects the running Path 1 (`:8080`) or Path 2 (`:8000`) server, measures uncached prefill/decode throughput (`PP2048` / `TG512` on `llama-server` or end-to-end `TG256` on `vllm`), runs a reproducible `CTIBench` mini-smoke (`AI4Sec/cti-bench@9237e1636ee3e168fbe5ebdcc1c571de0525e568`, `cti-rcm.tsv` exact CWE match + `cti-ate.tsv` MITRE ATT&CK parent macro-F1, seed `35028`), and writes a live JSON receipt to `/content/colab_g4_smoke_receipt.json`.

### Evidence & Attribution Policy

- **Runnable recipes only (zero fabricated Colab numbers):** All Colab G4 cells in `colab_g4_nemochonk_nano.ipynb` are runnable recipes; live G4 throughput and CTIBench numbers are produced on your own Colab G4 runtime in Step 4.
- **Verified external community references (REPORTED upstream, not measured on Colab here):**
  - **@ServeurpersoCom** (Dec 17 2026, RTX PRO 6000 Blackwell, `llama.cpp` merged `#35028`): REPORTED `118 tok/s` (and `146 tok/s` with MTP) and long-context retrieval to `193K` (MTP to `115K`).
  - **@nkuhn-vmw** ([`vllm-project/vllm#75326#issuecomment-7823604545`](https://github.com/vllm-project/vllm/pull/75326#issuecomment-7823604545), Dec 17 2026 22:46 UTC, RTX PRO 6000 Max-Q 300W 96 GB `sm_120`, PR snapshot `57966bc23dac` + Humming `0.1.21.post1`): REPORTED `106.4 tok/s` median (`c=1`), `648.8 tok/s` aggregate (`c=16`), `9/9` smoke checks, `59.05 GiB` weights, `89.9 GiB` VRAM, `3,721,938` KV tokens at `max_model_len=262144`, MTP-3 acceptance `2.32-2.55` on code. Credit also to **@Jucedik23** (`vllm#75326` comments `7817511042` and `7817894799`).
- **Separate local RTX 3090 (`sm_86`) kernel receipts (not G4):** Compact `GDP3` halved 32-mixer F32 state (`48 MiB -> 24 MiB`), passed `19/19` CUDA parity (fast-math on and off), and ran `1.143x` faster in isolated decode (`490.3 us -> 429.0 us`); the 4-head Lightning Indexer fix resolved F32 rank inversion and masked `NaN -> -inf`.
- **Official gold & license:** Official Mistral vLLM gold logit capture stays on Hopper (`H100`/`H200`, `SM90`); Path 2 is a community `sm_120` route. Review `LICENSE.md` of `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Ecosystem Open-Weight License) before downloading weights.
