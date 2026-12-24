<picture><source media="(prefers-color-scheme: dark)" srcset="docs/visuals_v2/chonk_v2_hero_dark.svg"><img src="docs/visuals_v2/chonk_v2_hero_light.svg" alt="chonk.cpp v2.0 on RTX 5090: single-user decode and aggregate serving"></picture>

Run NemoChonk 95B on one 12 to 32 GB NVIDIA GPU. chonk.cpp keeps hot experts in VRAM and the rest in system RAM.

[Quickstart](#quickstart) · [GPUs & Speed](#gpus--speed) · [Serving](#multi-user-serving--live-race) · [Quality](#quality--fidelity) · [Benchmarks](docs/BENCHMARKS.md) · [Qwen4](#qwen4-35b-a3b) · [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/V3sr/chonk.cpp/blob/main/release_bundle/colab_g4_nemochonk_nano.ipynb)

## Quickstart

Install [v2.3.0](https://github.com/V3sr/chonk.cpp/releases/tag/v2.3.0) with 64-bit Python 3.10+, a CUDA-compatible NVIDIA driver and an x86-64 CPU with AVX2, FMA, F16C and BMI2.

**Windows PowerShell**
```powershell
Invoke-WebRequest https://raw.githubusercontent.com/V3sr/chonk.cpp/v2.3.0/scripts/install.ps1 -UseBasicParsing -OutFile install.ps1 -ErrorAction Stop
powershell -NoProfile -File install.ps1 -Version v2.3.0
```
**Linux Bash**
```bash
curl -fLO https://raw.githubusercontent.com/V3sr/chonk.cpp/v2.3.0/scripts/install.sh &&
bash install.sh --version v2.3.0
```

Both installers detect CUDA or Vulkan and check the SHA-256 of the download. If you download an archive yourself, check it in its folder:
```bash
curl -fLO https://github.com/V3sr/chonk.cpp/releases/download/v2.3.0/SHA256SUMS.txt &&
sha256sum --check --ignore-missing SHA256SUMS.txt
```
```powershell
Invoke-WebRequest https://github.com/V3sr/chonk.cpp/releases/download/v2.3.0/SHA256SUMS.txt -UseBasicParsing -OutFile SHA256SUMS.txt
Get-ChildItem chonk-*.zip | ForEach-Object { if (Select-String -Quiet -SimpleMatch (Get-FileHash $_).Hash SHA256SUMS.txt) { "OK $_" } else { "MISMATCH $_" } }
```
**WSL2:** update the NVIDIA driver in Windows. Do not install a Linux NVIDIA driver inside WSL2.

Save the [Q8_0 target](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/resolve/main/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf) and [MTP draft](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/resolve/main/mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf) together outside the install folder. If you used the installer, open a new terminal in the model folder and start the server.
```bash
chonk -m NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf -md mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf --preset auto
```
`--preset auto` picks the context size and memory settings for your GPU. Add `--print-cmd` to see them without starting the server, or `-c` to set the context yourself.

If you unpacked the archive manually, run this command from its root with both files in the `models` subfolder.
```bash
python chonk_launch.py -m models/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf -md models/mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf --bin-dir bin --preset auto
```
When `GET /health` on port `8080` returns HTTP 200, the server is ready.

<details><summary>Model downloads and SHA-256 checksums</summary>

| Model | File or source | Size | Use or mean KLD |
| - | - | - | - |
| NemoChonk | [`Q8_0-MXFP4`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/blob/main/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf) | 53.38 GB | Speed tables. 0.00211 KLD vs BF16-MXFP4 |
| NemoChonk | [`Q6_K-MXFP4`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/blob/main/NemoChonk-Nano-95B-A7B-Preview-Q6_K-MXFP4.gguf) | 52.19 GB | 0.00475 KLD vs BF16-MXFP4. 0.001809 KLD vs stock over 572 chunks |
| NemoChonk | [`DualBank-H128-IQ3_S-im256`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/blob/main/NemoChonk-Nano-95B-A7B-Q6K-F16p-DualBank-H128-IQ3_S-im256.gguf) | 42.38 GiB | 0.030447 KLD vs Q6_K-MXFP4. Set `CHONK_DUALBANK_ENABLE=1` |
| NemoChonk | [`mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/blob/main/mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf) | 1.80 GiB | Optional MTP draft |
| NemoChonk | [ggml-org Q8_0 projector](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/main/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf) | 1.83 GB | Vision |
| Qwen4 | [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main) `UD-IQ4_XS`, `UD-Q4_K_M`, `Q8_0` | Varies | Speed tests used UD-IQ4_XS shard 1. [ggml-org](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/main) lists plain `Q4_K_M`. |
| Qwen4 | [`Q5_K_M-F16p`](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/blob/main/Qwen4-35B-A3B-Q5_K_M-F16p-00001-of-00002.gguf) | 25.65 GiB | 0.037270 KLD vs Q8_0 (92.89% Top-1). Pair with the engram table below |
| Qwen4 | [`Q6_K-F16p`](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/blob/main/Qwen4-35B-A3B-Q6_K-F16p-00001-of-00002.gguf) | 29.04 GiB | 0.028761 KLD vs Q8_0 (93.68% Top-1). Pair with the engram table below |
| Qwen4 | [`dflash2-Qwen4-35B-A3B-Q4_K_M.gguf`](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/blob/main/dflash2-Qwen4-35B-A3B-Q4_K_M.gguf) | 229 MiB | DFlash-2 draft for text |
| Qwen4 | [`Qwen4-35B-A3B-engram-Q8_0.gguf_file`](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/blob/main/Qwen4-35B-A3B-engram-Q8_0.gguf_file) | 20.27 GiB | Host embedding table. **0.0000 PLE KLD**. Keep the extension. |
| Qwen4 | [`mmproj-Qwen4-35B-A3B-Q8_0.gguf`](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/blob/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) | 586 MiB | Vision projector |
| Qwen4 | [`adapters/qwen4_astra_wsp_v4.gguf`](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/blob/main/adapters/qwen4_astra_wsp_v4.gguf) | 489 KiB | LoRA adapter. **0.000205 KLD** over 16 chunks |
| Cascade-3 30B | [`Q5_1-F16p`](https://huggingface.co/V3sr/Nemotron-Labs-Cascade-3-30B-A3B-chonk-GGUF/blob/main/Nemotron-Labs-Cascade-3-30B-A3B-Q5_1-F16p.gguf) | 24.65 GiB | 0.026284 KLD vs BF16 (93.48% Top-1) |
| Cascade-3 30B | [`Q5_1-Q8_0-F16p`](https://huggingface.co/V3sr/Nemotron-Labs-Cascade-3-30B-A3B-chonk-GGUF/blob/main/Nemotron-Labs-Cascade-3-30B-A3B-Q5_1-Q8_0-F16p.gguf) | 28.92 GiB | 0.022101 KLD vs BF16 (93.63% Top-1) |
| Cascade-3 30B | [`Q8_0`](https://huggingface.co/V3sr/Nemotron-Labs-Cascade-3-30B-A3B-chonk-GGUF/blob/main/Nemotron-Labs-Cascade-3-30B-A3B-Q8_0.gguf) | 33.20 GiB | 0.017355 KLD vs BF16 (94.66% Top-1) |
| Ornith-1.5 35B | [`Q4_K_M-Q8p`](https://huggingface.co/V3sr/Ornith-1.5-35B-A3B-chonk-GGUF/blob/main/Ornith-1.5-35B-A3B-Q4_K_M-Q8p.gguf) | 22.00 GiB | 0.043806 KLD vs BF16 (90.73% Top-1). Compact Q4_K_M pack (F16 SSM, Q8_0 attention, shared experts, embeddings and output, Q5_K down) |
| Ornith-1.5 35B | [`Q4_K_M-F16p`](https://huggingface.co/V3sr/Ornith-1.5-35B-A3B-chonk-GGUF/blob/main/Ornith-1.5-35B-A3B-Q4_K_M-F16p.gguf) | 24.63 GiB | 0.039918 KLD vs BF16 (91.08% Top-1) |
| Ornith-1.5 35B | [`Q5_K_M-F16p`](https://huggingface.co/V3sr/Ornith-1.5-35B-A3B-chonk-GGUF/blob/main/Ornith-1.5-35B-A3B-Q5_K_M-F16p.gguf) | 26.52 GiB | 0.028103 KLD vs BF16 (93.48% Top-1) |
| Ornith-1.5 35B | [`Q6_K-F16p`](https://huggingface.co/V3sr/Ornith-1.5-35B-A3B-chonk-GGUF/blob/main/Ornith-1.5-35B-A3B-Q6_K-F16p.gguf) | 29.91 GiB | 0.023866 KLD vs BF16 (93.97% Top-1) |
| GLM-4.7-Flash | [`Q8_0-BF16p`](https://huggingface.co/V3sr/GLM-4.7-Flash-chonk-GGUF/blob/main/GLM-4.7-Flash-Q8_0-BF16p.gguf) | 31.54 GiB | 0.018182 KLD vs BF16 (96.86% Top-1). Keeps MLA in native BF16. 3.4x lower KLD than stock Q8_0 |

The Ornith `Q4_K_M-Q8p` and GLM-4.7-Flash files also run in stock `llama.cpp`.

| File | Bytes | SHA-256 | Use |
| - | - | - | - |
| [`NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/resolve/main/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf) | 53,382,838,528 | `e79d2191f53f239f8e136d73a755d0cec24f28c12bf636005b4f5465d9cd474a` | 0.00211 KLD vs BF16-MXFP4 |
| [`NemoChonk-Nano-95B-A7B-Preview-Q6_K-MXFP4.gguf`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/resolve/main/NemoChonk-Nano-95B-A7B-Preview-Q6_K-MXFP4.gguf) | 52,189,010,176 | `f4a6c4bd3ba7295386db7d239c503aa6d2787b4f3acfbf7e5b8bb3540a64869f` | 0.00475 KLD vs BF16-MXFP4. 0.001809 KLD vs stock over 572 chunks |
| [`NemoChonk-Nano-95B-A7B-Q6K-F16p-DualBank-H128-IQ3_S-im256.gguf`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/resolve/main/NemoChonk-Nano-95B-A7B-Q6K-F16p-DualBank-H128-IQ3_S-im256.gguf) | 45,505,748,960 | `37dded6c3c280cd4ae6461f665302ca32cd73d32e1aff729c108a921927870e4` | 42.38 GiB, 0.030447 KLD vs Q6_K-MXFP4 |
| [`mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/resolve/main/mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf) | 1,928,586,464 | `62d56f8c3599cdc8299c33f05ce162053ca425027100b1edefb8ef8080f9069e` | Optional MTP draft |
| [`Nemotron-Labs-Cascade-3-30B-A3B-Q5_1-F16p.gguf`](https://huggingface.co/V3sr/Nemotron-Labs-Cascade-3-30B-A3B-chonk-GGUF/resolve/main/Nemotron-Labs-Cascade-3-30B-A3B-Q5_1-F16p.gguf) | 26,463,002,240 | `8f1e88dc3696e861f63d9589e26e23d286a6e19f8d65b92fce31e29b35f805dd` | 24.65 GiB, 0.026284 KLD vs BF16 |
| [`Nemotron-Labs-Cascade-3-30B-A3B-Q5_1-Q8_0-F16p.gguf`](https://huggingface.co/V3sr/Nemotron-Labs-Cascade-3-30B-A3B-chonk-GGUF/resolve/main/Nemotron-Labs-Cascade-3-30B-A3B-Q5_1-Q8_0-F16p.gguf) | 31,052,816,000 | `2769eacd7e430524e23c2f74fd4e4c298dcaadd16b04a6e655e06e6b9d4e1cfc` | 28.92 GiB, 0.022101 KLD vs BF16 |
| [`Nemotron-Labs-Cascade-3-30B-A3B-Q8_0.gguf`](https://huggingface.co/V3sr/Nemotron-Labs-Cascade-3-30B-A3B-chonk-GGUF/resolve/main/Nemotron-Labs-Cascade-3-30B-A3B-Q8_0.gguf) | 35,642,629,760 | `9e574f19900816a380ce462e424e0f38d9c48f570c396abcde708d82e34133a6` | 33.20 GiB, 0.017355 KLD vs BF16 |
| [`Qwen4-35B-A3B-Q5_K_M-F16p-00001-of-00002.gguf`](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/resolve/main/Qwen4-35B-A3B-Q5_K_M-F16p-00001-of-00002.gguf) | 27,540,528,480 | `848531daae706062c9f9702ea60ad7a32aa3fe522ede7f1b967d3916ceaca0c8` | 25.65 GiB, 0.037270 KLD vs Q8_0 |
| [`Qwen4-35B-A3B-Q6_K-F16p-00001-of-00002.gguf`](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/resolve/main/Qwen4-35B-A3B-Q6_K-F16p-00001-of-00002.gguf) | 31,180,854,624 | `ee8a480c99c15436e63d2d91f39f3590f4337028fcd2f7e5a9768752024a5b3e` | 29.04 GiB, 0.028761 KLD vs Q8_0 |
| [`Ornith-1.5-35B-A3B-Q4_K_M-Q8p.gguf`](https://huggingface.co/V3sr/Ornith-1.5-35B-A3B-chonk-GGUF/resolve/main/Ornith-1.5-35B-A3B-Q4_K_M-Q8p.gguf) | 23,624,382,752 | `298a253b6ed3672f808ea463bab088f95be8349964d692697a1dfffc8db65ae9` | 22.00 GiB, 0.043806 KLD vs BF16 |
| [`Ornith-1.5-35B-A3B-Q4_K_M-F16p.gguf`](https://huggingface.co/V3sr/Ornith-1.5-35B-A3B-chonk-GGUF/resolve/main/Ornith-1.5-35B-A3B-Q4_K_M-F16p.gguf) | 26,441,709,856 | `95fbbee26ebffe2bb5b1d730b6c6e71dcb6c0e0fbefdab4f3779c583d7c0c3bc` | 24.63 GiB, 0.039918 KLD vs BF16 |
| [`Ornith-1.5-35B-A3B-Q5_K_M-F16p.gguf`](https://huggingface.co/V3sr/Ornith-1.5-35B-A3B-chonk-GGUF/resolve/main/Ornith-1.5-35B-A3B-Q5_K_M-F16p.gguf) | 28,480,141,600 | `4f3bd717988360f091a9aafdf71ec1a62503748ad9cba72d35b5ae1100f3748b` | 26.52 GiB, 0.028103 KLD vs BF16 |
| [`Ornith-1.5-35B-A3B-Q6_K-F16p.gguf`](https://huggingface.co/V3sr/Ornith-1.5-35B-A3B-chonk-GGUF/resolve/main/Ornith-1.5-35B-A3B-Q6_K-F16p.gguf) | 32,116,603,168 | `74733f63f79e7ada3c33e0e766c583ed9b477a6265e24a330463864e2e91c1aa` | 29.91 GiB, 0.023866 KLD vs BF16 |
| [`GLM-4.7-Flash-Q8_0-BF16p.gguf`](https://huggingface.co/V3sr/GLM-4.7-Flash-chonk-GGUF/resolve/main/GLM-4.7-Flash-Q8_0-BF16p.gguf) | 33,862,223,168 | `3030f56370431ba5806c6d348fa9b70d0ce458ee827a42c0506c809f42ee2289` | 31.54 GiB, 0.018182 KLD vs BF16 |

</details>
<details><summary>Vision commands for NemoChonk and Qwen4</summary>

Run one server at a time without a draft. Add `--no-mmproj-offload` to run the image encoder on CPU, or set `LLAMA_ARG_MMPROJ_ON_DEMAND=1` (or `--mmproj-on-demand` on `llama-server`, v2.0.1+) to run it on the GPU without keeping projector weights in VRAM between images (note: on Windows, pinned projector weights count toward the shared GPU memory limit).
```text
chonk -m NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf --mmproj mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf -c 8192 -np 1
```
For Qwen4 set `CHONK_QWEN4_HOST_PLE=1` and use the patched server.
```text
llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple Qwen4-35B-A3B-engram-Q8_0.gguf_file -ot "per_layer_token_embd=CPU,token_embd.weight=CUDA0" --mmproj mmproj-Qwen4-35B-A3B-Q8_0.gguf -c 4096 -np 1
```
On a Windows RTX 3090, both servers returned HTTP 200. We checked status only and used Q6_K for NemoChonk.

</details>

## What's New in v2.3

- **Faster long prefill:** On one RTX 5090, PP32K rose from `11,620` tok/s with v2.1 settings to **`13,355`** with FP8 activations and **`14,212`** with FP4 activations. On an RTX 3090 it rose from `4,016` to **`4,332`**. `chonk` now turns on the new sweep kernels for NemoChonk, plus the FP8 expert kernel on RTX 50-series cards. FP4 (`--blackwell-fp4-prefill`) and the full-prompt sweep (`--full-tail-sweep`) are opt-in. The runs above used the full-prompt sweep, and the RTX 3090 run used BF16 GDP, so the defaults are not timed yet.
- **Longer draft checks after repeated text (opt-in):** `CHONK_ADAPTIVE_SUFFIX_W=1` verifies up to 32 rows after an exact match. On the RTX 5090, four of five prompts ran 3.3% to 4.8% faster and one ran 0.3% slower, with the same tokens as the control.
- **Phase-pure serving (opt-in):** `--phase-pure-waves` keeps prefill and decode in separate batches, for long prompts mixed with active decodes. It cut short-prompt throughput at 32 users from `715.6` to `481.7` tok/s, so it stays off by default.
- **CPU help for cache misses (opt-in):** On an RTX 3090, `--hetero-moe` with the longer draft checks ran a new Rust prompt 20.0% faster and the cold prompt 17.3% slower. Output is not guaranteed bit-exact.
- **Live counters:** `GET /chonk_stats` reports the MoE cache, prefill and batch counters of a running server.
- **Qwen4 index fix:** With `-ctk` below 8 bits, the sparse attention index now uses `q8_0`. To restore a state saved by an older version with such a `-ctk`, pass its type with `-ctkidx`, for example `-ctkidx q4_0`.
- **Still one engine patch:** [patches/chonk-v2.3.patch](patches/chonk-v2.3.patch) replaces the v2.2 patch and the v2.3-rc1 patch over the same pinned `llama.cpp` `80ca635e`.
- **Still open:** We have not reproduced or closed the long-session CUDA crash in [#9](https://github.com/V3sr/chonk.cpp/issues/9).

| PP32K (tok/s) | v2.1 settings | v2.3 exact GDP | v2.3 BF16 GDP | v2.3 BF16 GDP + FP8 experts | v2.3 BF16 GDP + FP4 experts |
| - | - | - | - | - | - |
| RTX 5090 | 11,620 | 12,086 | N/A | **13,355** | **14,212** |
| RTX 3090 | 4,016 | 4,147 | **4,332** | N/A | N/A |

*Each row compares runs on one machine. The RTX 3090 values are the better of two runs, and its v2.1 settings use exact GDP. All v2.3 columns used the full-prompt sweep, which `chonk` keeps off unless you pass `--full-tail-sweep`. [Settings, both runs and limits](docs/BENCHMARKS.md#v23-prefill-and-serving-update-rtx-5090--rtx-3090). The GPUs & Speed table below still shows v2.0 results. This table was measured on v2.3-rc1.*

### Cleaner engine (`f1abcd2`)

v2.3.0 ships engine commit `f1abcd2`. Our code now changes 77 upstream `llama.cpp` files instead of 137. The backport of upstream GLM-5.4 support ([ggml-org/llama.cpp#35707](https://github.com/ggml-org/llama.cpp/pull/35707) by Atomic Chat) changes 11 more. The rest of our code sits in its own files behind six seams:

| Seam | What it owns |
| - | - |
| ExpertKey | The identity of an expert |
| VisitSchedule | The order in which layers run, including loops |
| ExpertStore | Reading experts from RAM or NVMe |
| ExpertSet | The ranking that fills the MoE cache at startup |
| DraftPolicy | How many draft tokens to verify |
| HookShim | The small hooks left in upstream files |

This is a cleanup, not a speedup. On an RTX 3090, PP32K had a median of `3,947` tok/s against `3,916` for the earlier v2.3 build. That 0.8% is smaller than the spread between runs, so we call it even. All 12 replies were identical. [Every run](docs/BENCHMARKS.md#prefill-parity-with-the-earlier-v23-build).

### One server for long prompts and drafts (opt-in)

`CHONK_SWEEP_UNIFIED=1 CHONK_PP_SINGLE_SWEEP_MTP=1` lets one NemoChonk server use the fast prompt sweep with an MTP draft loaded and long drafts allowed. Before, that combination could not use the sweep. On an RTX 3090, the second of two runs reached `3,633` tok/s on PP32K and `146.4` tok/s on a JSON list, with the same output as v2.3. The first runs were slower, at `2,882` and `104.1`. [Settings and both runs](docs/BENCHMARKS.md#one-server-for-long-prompts-and-drafts).

### GLM-5.4 754B and DeepSeek-V4.1-Flash

`chonk` recognizes GLM-5.4 (`glm-loop`) and DeepSeek-V4.1-Flash (`deepseek41`) from the GGUF header and picks the memory settings.

We ran a 185 GB [GLM-5.4 IQ1_M GGUF](https://huggingface.co/AtomicChat/GLM-5.4-Uncensored-GSQ-RCO-GGUF) on one RTX 3090 with 64 GB of RAM. It works, but it is slow: **0.27 tok/s** in one 16-token run with tuned settings; longer 48-token replies in a separate run got **0.14 to 0.16 tok/s**, because most experts come from the SSD. Think of it as proof that the model runs, not as a chat setup. The command below uses launcher defaults, which we have not timed.

```bash
chonk -m GLM-5.4-Uncensored-GSQ-RCO-IQ1_M-00001-of-00005.gguf
```

- **Direct NVMe reads:** A 31-token prompt with a 16-token reply took 203 seconds. With normal file mapping, the same request had not finished after 600 seconds.
- **The drive sets the speed:** The test drive is a budget QLC SSD without DRAM, and direct reads averaged 0.86 GB/s. We have not tested another drive, so we make no claim for faster ones.
- **DeepSeek-V4.1-Flash:** The engine and launcher support it. We have no speed results for it yet.

[Loop trace, NVMe comparison and limits](docs/BENCHMARKS.md#glm-54-754b-from-nvme).

## What's New in v2.2

- **`--preset auto`:** Picks the context, batch size and VRAM headroom for 8 to 32 GB cards and 7 MoE model families. The plans are checked by dry run, not timed on every card.
- **Incremental SSE chat streaming:** The server parses only the new text instead of the whole reply for each token. In a CPU benchmark of an 8,192-token Qwen4 reply, parsing took 2.05 ms instead of 2,774 ms (1,353x less). This is parser time, not decode speed.
- **Experimental opt-ins, off by default:** `--moe-cache-bias` prefers cached experts when router scores are close (NON-EXACT). `--sparse-down cpu|gpu|both` skips exact zeros in ReLU^2 experts such as NemoChonk. The GPU mode works with MoE prefetch from the v2.3 engine on. The v2.2 engine stays dense while prefetch is on, which is the NemoChonk default. The server log says whether the mode is active. In RTX 3090 release-candidate tests, the bias and the GPU mode were slower than the default in most runs and changed the greedy output.
- **Client setup:** `--print-client-config` prints settings for Open WebUI, Cline, Claude Code and OpenAI clients. See [docs/CLIENTS.md](docs/CLIENTS.md).
- **One engine patch:** The v2.2 patch replaced the v2.1 patch. The v2.3 patch now replaces both.

## What's New in v2.1

- **Single-sweep long-context prefill (`12,809 tok/s` PP32K on RTX 5090, `3,912 tok/s` on RTX 3090):** Layer-major grouped sweep, 2nd-stream ping-pong `gdp3_v2` overlap, 4x faster BF16 Tensor Core `lightning_indexer`, and Blackwell `cublasLt` MXFP8 (`0.000001` WT2 mean KLD; `10,644 tok/s` pure exact `Q8_0` without MXFP8).
- **Low-RAM and high-context modes:** Built-in `--pin-experts` and `--disk-stream` ([#10](https://github.com/V3sr/chonk.cpp/pull/10)), automatic `-ub` scaling at 128K to 1M context ([#17](https://github.com/V3sr/chonk.cpp/issues/17)), `--mmproj-on-demand` ([#13](https://github.com/V3sr/chonk.cpp/pull/13)), and sparse attention cap ([#14](https://github.com/V3sr/chonk.cpp/pull/14)).
- **Broadened GPU and serving stack:** Added `sm_80` (A100, Discussion #18) to prebuilt CUDA releases, `812.0 tok/s` C32 aggregate and `764.6 tok/s` code-edit decode on RTX 5090, and bit-exact CPU runtime speedups (top-k prefilter, sliding >64K n-gram index, faster host cache planning).
- **Hardening and diagnostics:** Mandatory 2-line `[chonk]` startup diagnostic banner, Draft-VRAM `ctx_other` fit fix, and defensive CUDA graph and host-range guards (`GGML_CUDA_GRAPH_VERIFY=1`).
- **Single consolidated engine patch:** Collapsed the multi-file patch stack into one patch over pinned `llama.cpp` `80ca635e`.

## GPUs & Speed
Budget about 64 GB of system RAM for Q8_0 or Q6_K, 48 GB for Compact H128-IQ3_S and 32 GB for Qwen4-35B-A3B.

| GPU | Peak VRAM (MiB) | Cold (tok/s) | Warm (tok/s) | C32 aggregate (tok/s) |
| - | - | - | - | - |
| RTX 3060 12 GB | 10,019 | 14.9 | 28.1 | N/A |
| RTX A4000 16 GB | 12,967 | 40.3 | 67.3 | N/A |
| RTX 3090 24 GB | 21,672 | 102.6 | **216.7** | **431.8** |
| RTX 4090 24 GB | 21,626 | 112.9 | **236.9** | **443.8** |
| RTX 5090 32 GB | 30,100 | 218.5 | **623.4** | **733.5** |

*Cold = first request on a running server. Warm = immediate repeat of the same prompt. Both exclude prefill. C32 divides total output tokens from 32 concurrent requests by wall time, including prefill. [Host specs and methodology](docs/BENCHMARKS.md).*

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/charts_v2/card2_multigpu_nemochonk_dark.png"><img src="docs/charts_v2/card2_multigpu_nemochonk_light.png" width="1200" alt="Cold and Warm decode on the same Python prompt"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/charts_v2/card5_v11_to_v20_dark.png"><img src="docs/charts_v2/card5_v11_to_v20_light.png" width="1200" alt="v1.1 and v2.0 decode and C8 throughput"></picture>

## Multi-User Serving & Live Race
Stop the single-request server. Restart without the draft for 32 slots of 512 tokens each.
```bash
chonk -m NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf -c 16384 -np 32
```

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/charts_v2/card4_multiuser_scaling_dark.png"><img src="docs/charts_v2/card4_multiuser_scaling_light.png" width="1200" alt="Concurrent batch throughput"></picture>

<details><summary>Watch eight coding agents race on one RTX 5090 and run the examples</summary>

Linux RTX 5090 · Q8_0-MXFP4 · 8 agents · 6.9s parallel vs 16.2s serial · 2.33x faster · 261.7 tok/s · 8/8 PASS on both runs.

![Serial and parallel runs of the same eight Python tasks](docs/visuals_v2/chonk_v2_5090_8agent_race_readme.gif)

- [Generate and test eight modules](examples/chonk_swarm_demo.py)
- [Pick a solution by running tests](examples/chonk_best_of_n.py)
- [Browse all examples](examples/), including parallel Git diff review

Each script accepts `--mock-server` for a CPU dry run. Run generated code in a disposable environment without secrets.

</details>

## vs Strata v0.2.36

| Dimension | Strata v0.2.36 (Ultra 47.2 GiB) | chonk.cpp v2.1 (Q8_0 49.7 GiB) |
| - | - | - |
| Format | NemoChonk `.strata` pack | Q8_0-MXFP4 GGUF |
| Concurrent slots | NemoChonk controller, `1` slot (`PARALLEL_MAX = 1`) | **`32` slots** (`812.0` v2.1 5090; `443.8` / `431.8` v2.0 4090 / 3090 tok/s) |
| Single-user decode (5090 / 4090 / 3090) | `326.5` / `139.5` / `119.7` *(published DMTP-5)* | **`218.5-623.4`** / **`112.9-236.9`** / **`102.6-216.7`** *(v2.0 5-GPU Cold-Warm; v2.1 5090 code edit `764.6`, Diverse 4K `563.4`)* |
| Long prefill PP32K (5090 / 3090) | `10,116` / `3,178` *(published)* | **`12,809`** / **`3,912`** *(5090 MXFP8 + overlap, `0.000001` WT2 KLD; `10,644` pure exact `Q8_0`)* |
| Long prefill PP32K, v2.3 opt-in (5090 / 3090) | `10,116` / `3,178` *(published)* | **`14,212`** / **`4,332`** *(FP4 experts on 5090, BF16 GDP on 3090)* |

*chonk.cpp v2.1 leads on PP32K on both tested GPUs (+26.6% on 5090, +23.1% on 3090; v2.1 has no 4090 run) and concurrent serving. Strata's published results use different hosts, packs and prompts. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the v2.1 and v2.3 prefill tables.*

## Quality & Fidelity
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/charts_v2/card3_quality_and_vram_envelope_dark.png"><img src="docs/charts_v2/card3_quality_and_vram_envelope_light.png" width="1200" alt="Drop-in llama.cpp accuracy, kernel parity and hosted GGUF scores"></picture>

chonk.cpp is a drop-in llama.cpp replacement: run any standard GGUF with near-zero drift vs stock (0.001809 mean KLD across all 572 WikiText-2 chunks, PPL 6.6908 vs 6.6890).

Our hosted NemoChonk packs and Qwen4 companions pass a <= 0.050 KLD gate (0.00211 to 0.03045 for NemoChonk). All ten 512-token code edits matched exactly; short generations can diverge ([docs/BENCHMARKS.md](docs/BENCHMARKS.md)).

## Qwen4-35B-A3B
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/charts_v2/card1_qwen4_exact_3090_dark.png"><img src="docs/charts_v2/card1_qwen4_exact_3090_light.png" width="1200" alt="Fresh Qwen4 decode and a separate edit"></picture>

On a Windows RTX 3090, four new prompts averaged **195.7 tok/s** with the embedding table in host RAM. All five token hashes matched the quantized reference, including a separate edit (**5/5 bit-exact**).

Download [Unsloth shard 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf), the [host table](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/resolve/main/Qwen4-35B-A3B-engram-Q8_0.gguf_file) and the [draft](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/resolve/main/dflash2-Qwen4-35B-A3B-Q4_K_M.gguf). The table replaces shard 2. Keep the `.gguf_file` extension.

Put the patched `llama-server` from chonk.cpp on PATH. In the model folder, set the two variables for your shell.

- PowerShell: `$env:CHONK_QWEN4_HOST_PLE=1; $env:CHONK_DFLASH2_BELLMAN=1`
- Bash: `export CHONK_QWEN4_HOST_PLE=1 CHONK_DFLASH2_BELLMAN=1`

```text
llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple Qwen4-35B-A3B-engram-Q8_0.gguf_file -ot "per_layer_token_embd=CPU,token_embd.weight=CUDA0" -c 8192 -np 1 --spec-type draft-dflash2 --spec-draft-model dflash2-Qwen4-35B-A3B-Q4_K_M.gguf --spec-draft-sampling greedy --spec-draft-n-max 4 --temp 0
```

## FAQ, Architecture & Receipts
<details><summary>FAQ and troubleshooting</summary>

- **Slower on Windows?** Compare Cold with Cold and Warm with Warm. Set `--temp 0` on the client and server. Sampling at `--temp 0.8` can reduce draft acceptance. Check PCIe under load (Gen3 vs Gen4), leave VRAM for WDDM and check that `--print-cmd` shows `-lm none`, which disables `mmap`. `--dry-run` does not look at your GPU. It assumes 24 GB unless you pass `--vram-gib`.
- **Linux `SIGILL`?** v1.2.0 required GFNI ([#6](https://github.com/V3sr/chonk.cpp/issues/6)). Use v1.2.2 or newer. Portable builds target AVX2, FMA, F16C and BMI2. CI checks the ISA and [#11](https://github.com/V3sr/chonk.cpp/pull/11) warns about native builds.
- **`pattern ^ses` warning?** The JSON Schema converter needs both anchors. Use `^ses.*$` for a single line starting with `ses`.

</details>
<details><summary>Architecture and expert transfers</summary>

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/visuals_v2/chonk_v2_arch_dark.svg"><img src="docs/visuals_v2/chonk_v2_arch_light.svg" alt="Expert requests share transfers from host RAM to the GPU cache"></picture>

</details>
<details><summary>Implementation, source builds and receipts</summary>

See [csrc/](csrc/) for the C++ and CUDA code that caches experts, selects graphs, saves GDP3 snapshots and runs greedy decode. You can run [the host self-test](csrc/chonk_selftest.cpp) with a C++17 compiler, no weights or GPU required. The single consolidated patch [patches/chonk-v2.3.patch](patches/chonk-v2.3.patch) applies cleanly onto pinned llama.cpp `80ca635e13fe0baadbb82861e5937b0400ce7ba2` (built on v2.0 engine base `2f2ac13f27b785c79689b4f5bd628d173b51230e` plus v2.1 prefill, sparse attention backport of [ggml-org/llama.cpp#35176](https://github.com/ggml-org/llama.cpp/pull/35176), `--mmproj-on-demand`, low-RAM support, the v2.2 opt-in kernels and incremental chat parser, the v2.3 opt-in prefill and serving kernels, and a backport of GLM-5.4 support from [ggml-org/llama.cpp#35707](https://github.com/ggml-org/llama.cpp/pull/35707)). It is engine commit `f1abcd2faf7bb445cf104796d40e75a8e8204f25`. For Linux CUDA, run `bash scripts/build_linux_cuda.sh --v2.3 --portable` in the tagged checkout. See [benchmarks and Windows checks](docs/BENCHMARKS.md) and [archived receipts](docs/receipts/).

</details>

## Community & Commercial

- **GPU numbers & troubleshooting:** Share your hardware, quant, and tok/s results in [GitHub Discussions](https://github.com/V3sr/chonk.cpp/discussions).
- **Release updates:** Watch releases on this repo (`Watch -> Custom -> Releases`) for Day-0 MoE support and `v2.x` updates.
- **Commercial & custom inference:** Running large MoEs on-prem, building AI workstations, or need Day-0 consumer-GPU bring-up and custom kernel work? Reach out at <andy@v3sr.ca>.

Thanks to [thereisnotime](https://github.com/thereisnotime) ([#1](https://github.com/V3sr/chonk.cpp/pull/1), [#2](https://github.com/V3sr/chonk.cpp/pull/2), [#3](https://github.com/V3sr/chonk.cpp/issues/3), [#4](https://github.com/V3sr/chonk.cpp/pull/4)), [endursa](https://github.com/endursa) ([#5](https://github.com/V3sr/chonk.cpp/issues/5)), [lesterppo](https://github.com/lesterppo) ([#6](https://github.com/V3sr/chonk.cpp/issues/6), [#11](https://github.com/V3sr/chonk.cpp/pull/11)), [SampleGHUsername](https://github.com/SampleGHUsername) ([#8](https://github.com/V3sr/chonk.cpp/issues/8), [#9](https://github.com/V3sr/chonk.cpp/issues/9)), [Mechazawa](https://github.com/Mechazawa) ([#10](https://github.com/V3sr/chonk.cpp/pull/10)), [jaw2ay](https://github.com/jaw2ay) ([#12](https://github.com/V3sr/chonk.cpp/issues/12)), [nqzssss](https://github.com/nqzssss) ([#13](https://github.com/V3sr/chonk.cpp/pull/13)), [carteakey](https://github.com/carteakey) ([#14](https://github.com/V3sr/chonk.cpp/pull/14), [#16](https://github.com/V3sr/chonk.cpp/pull/16)), [ppgsew](https://github.com/ppgsew) ([#17](https://github.com/V3sr/chonk.cpp/issues/17)), and [vadimbz](https://github.com/vadimbz) ([#18](https://github.com/V3sr/chonk.cpp/discussions/18)).

[MIT](LICENSE) · Built on [llama.cpp](https://github.com/ggml-org/llama.cpp) by the ggml authors. [NemoChonk weights](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md) © 2026 Mistral · [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B) Apache-2.0.
