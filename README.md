<picture><source media="(prefers-color-scheme: dark)" srcset="docs/visuals_v2/chonk_v24_hero_dark.svg"><img src="docs/visuals_v2/chonk_v24_hero_light.svg" alt="chonk.cpp v2.4: sparse MoE inference on one NVIDIA GPU with standard GGUFs. Cold decode: Hy4.1-flash 220B at 82.5 tok/s on one RTX 5090 with the opt-in hy4-ops flag on (69.0 default), 3.56x vs untuned CPU offload. NemoChonk-95B at 93.0 tok/s on one RTX 3090, 4.09x. Hy4.1-flash 220B at 39.0 tok/s on one RTX 3090, 2.27x."></picture>

**chonk.cpp** is a single-GPU NVIDIA CUDA (and Vulkan) sparse MoE inference engine for standard GGUFs that caches active experts in VRAM and streams cold experts from host RAM or NVMe. Its [model library](#supported-models) covers **Hy4.1-flash (220B)**, **NemoChonk-95B**, **GLM-5.4 (754B)**, **Qwen4-35B-A3B**, and standard llama.cpp MoE checkpoints across 12-48 GB NVIDIA GPUs.

[Quickstart](#quickstart) | [What's New](#whats-new-in-v24) | [GPUs & Speed](#gpus--speed) | [Ecosystem](#ecosystem-comparison-2026-12-24) | [Quality](#quality--fidelity) | [Benchmarks](docs/BENCHMARKS.md) | [Clients](docs/CLIENTS.md) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/V3sr/chonk.cpp/blob/main/release_bundle/colab_g4_nemochonk_nano.ipynb)

## Quickstart

Install [v2.4.0](https://github.com/V3sr/chonk.cpp/releases/tag/v2.4.0) with 64-bit Python 3.10+, a CUDA-compatible NVIDIA driver and an x86-64 CPU with AVX2, FMA, F16C and BMI2.

**Windows PowerShell**
```powershell
Invoke-WebRequest https://raw.githubusercontent.com/V3sr/chonk.cpp/v2.4.0/scripts/install.ps1 -UseBasicParsing -OutFile install.ps1 -ErrorAction Stop
powershell -NoProfile -File install.ps1 -Version v2.4.0
```
**Linux Bash**
```bash
curl -fLO https://raw.githubusercontent.com/V3sr/chonk.cpp/v2.4.0/scripts/install.sh &&
bash install.sh --version v2.4.0
```

Both installers detect CUDA or Vulkan and check the SHA-256 of the download. If you download an archive yourself, check it in its folder:
```bash
curl -fLO https://github.com/V3sr/chonk.cpp/releases/download/v2.4.0/SHA256SUMS.txt &&
sha256sum --check --ignore-missing SHA256SUMS.txt
```
```powershell
Invoke-WebRequest https://github.com/V3sr/chonk.cpp/releases/download/v2.4.0/SHA256SUMS.txt -UseBasicParsing -OutFile SHA256SUMS.txt
Get-ChildItem chonk-*.zip | ForEach-Object { if (Select-String -Quiet -SimpleMatch (Get-FileHash $_).Hash SHA256SUMS.txt) { "OK $_" } else { "MISMATCH $_" } }
```
**WSL2:** update the NVIDIA driver in Windows. Do not install a Linux NVIDIA driver inside WSL2.

If you used the installer, open a new terminal and launch **Hy4.1-flash (220B) + DFly2.1** or **NemoChonk-95B**:
```bash
# Hy4.1-flash (220B) + 0.85B DFly2.1 drafter (V3sr/Hy4.1-flash-chonk-GGUF)
chonk run hy41flash

# NemoChonk-95B + MTP-2 drafter (V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF)
chonk run nemochonk
```
`chonk run hy41flash` pulls the [Hy4.1-flash chonk pack](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF) and `DFly2.1-Q4_K_M` drafter (all hosted packs live under [V3sr on Hugging Face](https://huggingface.co/V3sr)). `chonk run nemochonk` downloads the [Q8_0 target](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/resolve/main/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf) and [MTP draft](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/resolve/main/mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf) if needed and starts the server with `--preset auto`.

If you already saved model and draft files outside the install folder, run from that folder:
```bash
# Hy4.1-flash (220B) + DFly2.1
chonk -m Hy4.1-flash-IQ2_M-00001-of-00002.gguf -md Hy4.1-flash-DFly2.1-Q4_K_M.gguf --preset auto

# NemoChonk-95B + MTP-2
chonk -m NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf -md mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf --preset auto
```
`--preset auto` picks the context size and memory settings for your GPU. Add `--print-cmd` to see them without starting the server, or `-c` to set the context yourself.

If you unpacked the archive manually, run this command from its root with the GGUFs in the `models` subfolder.
```bash
python chonk_launch.py -m models/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf -md models/mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf --bin-dir bin --preset auto
```
When `GET /health` on port `8080` returns HTTP 200, the server is ready.

### Supported models

chonk keeps hot experts in VRAM and streams the rest from system RAM or NVMe. To use your own GGUF, run `chonk serve MODEL.gguf` or `chonk -hf OWNER/REPO:QUANT`.

<details><summary>Hy4.1-flash (220B) + DFly2.1</summary>

For **Hy4.1-flash (220B)** (`hy_v4_flash`), chonk keeps the 33.2 GiB Engram lookup shard lazy-mapped out of the VRAM and pinned-RAM budget so `IQ2_M` fits in 64 GB host RAM with zero measured direct NVMe traffic. Pair any standard `hy_v4_flash` GGUF with `DFly2.1` (`--spec-type draft-dfly21`) from [V3sr/Hy4.1-flash-chonk-GGUF](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF) or browse all packs at [V3sr on Hugging Face](https://huggingface.co/V3sr).

- **Hosted `V3sr` packs & drafters (not separately timed in the table below):** [`V3sr/Hy4.1-flash-chonk-GGUF`](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF) (`IQ2_M-BF16p`, `IQ3_XS-BF16p`, `Hy4.1-flash-DFly2.1-Q4_K_M.gguf` 501 MiB, `Hy4.1-flash-DFly2.1-Q8_0.gguf` 868 MiB, `mmproj`).
- **Timed community GGUFs:** [`Xylolabs/Hy4.1-flash-GGUF`](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF) (`IQ2_M` pre-23:05Z and 4-bit `IQ4_XS`), paired with `V3sr`'s `Hy4.1-flash-DFly2.1-Q4_K_M.gguf` drafter.
- **Opt-in fused CUDA ops:** Set `CHONK_HY4_FUSED_OPS=1` on PCIe 5.0 / RTX 5090 for `+19.6%` unpruned-routing cold decode (`82.48` vs `68.98` default).

</details>
<details><summary>NemoChonk 95B and Flash 422B</summary>

For **NemoChonk 95B**, `chonk run nemochonk` pairs the hosted `V3sr` Q8_0-MXFP4 target with the MTP draft (used in historical v2.0 tables). The v2.4 RTX 3090 table below timed [`ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) (`IQ3_XXS` + `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`). For **NemoChonk-Flash-422B** (`nemochonk`), supply your own GGUF.

| File | Size | SHA-256 | Notes / Mean KLD |
| - | - | - | - |
| [`NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/resolve/main/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf) | 53.38 GB (53,382,838,528 B) | `e79d2191f53f239f8e136d73a755d0cec24f28c12bf636005b4f5465d9cd474a` | v2.0 speed tables. 0.00211 KLD vs BF16-MXFP4 |
| [`NemoChonk-Nano-95B-A7B-Preview-Q6_K-MXFP4.gguf`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/resolve/main/NemoChonk-Nano-95B-A7B-Preview-Q6_K-MXFP4.gguf) | 52.19 GB (52,189,010,176 B) | `f4a6c4bd3ba7295386db7d239c503aa6d2787b4f3acfbf7e5b8bb3540a64869f` | 0.00475 KLD vs BF16-MXFP4. 0.001809 KLD vs stock over 572 chunks |
| [`NemoChonk-Nano-95B-A7B-Q6K-F16p-DualBank-H128-IQ3_S-im256.gguf`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/resolve/main/NemoChonk-Nano-95B-A7B-Q6K-F16p-DualBank-H128-IQ3_S-im256.gguf) | 42.38 GiB (45,505,748,960 B) | `37dded6c3c280cd4ae6461f665302ca32cd73d32e1aff729c108a921927870e4` | 0.030447 KLD vs Q6_K-MXFP4. Set `CHONK_DUALBANK_ENABLE=1` |
| [`mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/resolve/main/mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf) | 1.80 GiB (1,928,586,464 B) | `62d56f8c3599cdc8299c33f05ce162053ca425027100b1edefb8ef8080f9069e` | Optional MTP draft |
| [ggml-org Q8_0 projector](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/main/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf) | 1.83 GB | - | Vision projector |

</details>
<details><summary>GLM-5.4 and GLM-5.3-Flash</summary>

Bring your own GGUF for **GLM-5.4** (`glm-loop`) or **GLM-5.3-Flash** (`glm5-next`). For GLM-5.4, the cache prioritizes experts the loop visits more often and supports `--moe-cache-host-mib` for dynamic host-RAM caching above NVMe.

**GLM-4.7-Flash** is available as a hosted pack.

| File | Size | SHA-256 | Notes / Mean KLD |
| - | - | - | - |
| [`GLM-4.7-Flash-Q8_0-BF16p.gguf`](https://huggingface.co/V3sr/GLM-4.7-Flash-chonk-GGUF/resolve/main/GLM-4.7-Flash-Q8_0-BF16p.gguf) | 31.54 GiB (33,862,223,168 B) | `3030f56370431ba5806c6d348fa9b70d0ce458ee827a42c0506c809f42ee2289` | 0.018182 KLD vs BF16 (96.86% Top-1). Keeps MLA in native BF16. Also runs in stock `llama.cpp` |

</details>
<details><summary>DeepSeek-V4.1-Flash</summary>

Use a `deepseek41` GGUF. On CUDA, the engine can [read missing experts directly from NVMe](docs/LINUX.md#glm-54-deepseek-v41-flash-and-large-moe-models) during decode. Benchmarks are pending.

</details>
<details><summary>Qwen4 and Ornith-1.5</summary>

| File | Size | SHA-256 | Notes / Mean KLD |
| - | - | - | - |
| [`Qwen4-35B-A3B-Q5_K_M-F16p-00001-of-00002.gguf`](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/resolve/main/Qwen4-35B-A3B-Q5_K_M-F16p-00001-of-00002.gguf) | 25.65 GiB (27,540,528,480 B) | `848531daae706062c9f9702ea60ad7a32aa3fe522ede7f1b967d3916ceaca0c8` | 0.037270 KLD vs Q8_0 (92.89% Top-1). Pair with engram table below |
| [`Qwen4-35B-A3B-Q6_K-F16p-00001-of-00002.gguf`](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/resolve/main/Qwen4-35B-A3B-Q6_K-F16p-00001-of-00002.gguf) | 29.04 GiB (31,180,854,624 B) | `ee8a480c99c15436e63d2d91f39f3590f4337028fcd2f7e5a9768752024a5b3e` | 0.028761 KLD vs Q8_0 (93.68% Top-1). Pair with engram table below |
| [`Qwen4-35B-A3B-engram-Q8_0.gguf_file`](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/blob/main/Qwen4-35B-A3B-engram-Q8_0.gguf_file) | 20.27 GiB | - | Host embedding table. **0.0000 PLE KLD**. Keep the extension |
| [`dflash2-Qwen4-35B-A3B-Q4_K_M.gguf`](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/blob/main/dflash2-Qwen4-35B-A3B-Q4_K_M.gguf) | 229 MiB | - | DFlash-2 draft for text |
| [`mmproj-Qwen4-35B-A3B-Q8_0.gguf`](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/blob/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) | 586 MiB | - | Vision projector |
| [`adapters/qwen4_astra_wsp_v4.gguf`](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/blob/main/adapters/qwen4_astra_wsp_v4.gguf) | 489 KiB | - | LoRA adapter. **0.000205 KLD** over 16 chunks |
| [Unsloth Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main) / [ggml-org](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/main) | Varies | - | Speed tests used Unsloth `UD-IQ4_XS` shard 1; ggml-org lists plain `Q4_K_M` |
| [`Ornith-1.5-35B-A3B-Q4_K_M-Q8p.gguf`](https://huggingface.co/V3sr/Ornith-1.5-35B-A3B-chonk-GGUF/resolve/main/Ornith-1.5-35B-A3B-Q4_K_M-Q8p.gguf) | 22.00 GiB (23,624,382,752 B) | `298a253b6ed3672f808ea463bab088f95be8349964d692697a1dfffc8db65ae9` | 0.043806 KLD vs BF16 (90.73% Top-1). Also runs in stock `llama.cpp` |
| [`Ornith-1.5-35B-A3B-Q4_K_M-F16p.gguf`](https://huggingface.co/V3sr/Ornith-1.5-35B-A3B-chonk-GGUF/resolve/main/Ornith-1.5-35B-A3B-Q4_K_M-F16p.gguf) | 24.63 GiB (26,441,709,856 B) | `95fbbee26ebffe2bb5b1d730b6c6e71dcb6c0e0fbefdab4f3779c583d7c0c3bc` | 0.039918 KLD vs BF16 (91.08% Top-1) |
| [`Ornith-1.5-35B-A3B-Q5_K_M-F16p.gguf`](https://huggingface.co/V3sr/Ornith-1.5-35B-A3B-chonk-GGUF/resolve/main/Ornith-1.5-35B-A3B-Q5_K_M-F16p.gguf) | 26.52 GiB (28,480,141,600 B) | `4f3bd717988360f091a9aafdf71ec1a62503748ad9cba72d35b5ae1100f3748b` | 0.028103 KLD vs BF16 (93.48% Top-1) |
| [`Ornith-1.5-35B-A3B-Q6_K-F16p.gguf`](https://huggingface.co/V3sr/Ornith-1.5-35B-A3B-chonk-GGUF/resolve/main/Ornith-1.5-35B-A3B-Q6_K-F16p.gguf) | 29.91 GiB (32,116,603,168 B) | `74733f63f79e7ada3c33e0e766c583ed9b477a6265e24a330463864e2e91c1aa` | 0.023866 KLD vs BF16 (93.97% Top-1) |

</details>
<details><summary>Other MoE families</summary>

| Model | GGUF Architecture | Notes |
| - | - | - |
| MiniMax-M3 | `minimax-m3` | Auto NVMe decode above 1.2x free RAM on CUDA; benchmarks pending |
| Kimi-K3.1 | `kimi-k31` | Auto NVMe decode above 1.2x free RAM on CUDA; benchmarks pending |
| Step-3.5 | `step35` | Auto NVMe decode above 1.2x free RAM on CUDA; benchmarks pending |
| Mistral-Large-4 | `mistral-large4` | Auto NVMe decode above 1.2x free RAM on CUDA; benchmarks pending |
| Gemma-4-26B-A4B | `gemma4` | Compact MoE preset; benchmarks pending |

**Cascade-3-30B-A3B** is available in three hosted packs.

| File | Size | SHA-256 | Notes / Mean KLD |
| - | - | - | - |
| [`Nemotron-Labs-Cascade-3-30B-A3B-Q5_1-F16p.gguf`](https://huggingface.co/V3sr/Nemotron-Labs-Cascade-3-30B-A3B-chonk-GGUF/resolve/main/Nemotron-Labs-Cascade-3-30B-A3B-Q5_1-F16p.gguf) | 24.65 GiB (26,463,002,240 B) | `8f1e88dc3696e861f63d9589e26e23d286a6e19f8d65b92fce31e29b35f805dd` | 0.026284 KLD vs BF16 (93.48% Top-1) |
| [`Nemotron-Labs-Cascade-3-30B-A3B-Q5_1-Q8_0-F16p.gguf`](https://huggingface.co/V3sr/Nemotron-Labs-Cascade-3-30B-A3B-chonk-GGUF/resolve/main/Nemotron-Labs-Cascade-3-30B-A3B-Q5_1-Q8_0-F16p.gguf) | 28.92 GiB (31,052,816,000 B) | `2769eacd7e430524e23c2f74fd4e4c298dcaadd16b04a6e655e06e6b9d4e1cfc` | 0.022101 KLD vs BF16 (93.63% Top-1) |
| [`Nemotron-Labs-Cascade-3-30B-A3B-Q8_0.gguf`](https://huggingface.co/V3sr/Nemotron-Labs-Cascade-3-30B-A3B-chonk-GGUF/resolve/main/Nemotron-Labs-Cascade-3-30B-A3B-Q8_0.gguf) | 33.20 GiB (35,642,629,760 B) | `9e574f19900816a380ce462e424e0f38d9c48f570c396abcde708d82e34133a6` | 0.017355 KLD vs BF16 (94.66% Top-1) |

</details>
<details><summary>Vision commands for NemoChonk and Qwen4</summary>

Run without a draft. Pass `--no-mmproj-offload` to keep the image encoder on CPU, or `--mmproj-on-demand` to free projector VRAM between images (on Windows, pinned projector weights still count toward shared GPU memory).
```text
chonk -m NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf --mmproj mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf -c 8192 -np 1
```
For Qwen4, set `CHONK_QWEN4_HOST_PLE=1` and run `llama-server`:
```text
llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple Qwen4-35B-A3B-engram-Q8_0.gguf_file -ot "per_layer_token_embd=CPU,token_embd.weight=CUDA0" --mmproj mmproj-Qwen4-35B-A3B-Q8_0.gguf -c 4096 -np 1
```
Both servers returned HTTP 200 on a Windows RTX 3090 (status check only; NemoChonk used Q6_K).

</details>

## What's New in v2.4

- **Day-0 `Hy4.1-flash (220B)` + `DFly2.1`:** Native `hy_v4_flash` support keeping the 33.2 GiB Engram lookup table lazy-mapped out of the VRAM and pinned-RAM budget, built-in `0.85B` `DFly2.1` speculative drafting (`--spec-type draft-dfly21`), and opt-in fused CUDA non-GEMM ops (`CHONK_HY4_FUSED_OPS=1`, adapting the MIT-licensed `valinor-llm` fusion concept to NVIDIA CUDA).
- **Dynamic Host-RAM Tier (`--moe-cache-host-mib`) & PR `#15`:** Per-expert dynamic host-RAM cache between GPU VRAM and NVMe for `>RAM` models such as `GLM-5.4 (754B)`, paired with bounded `CUDA_Host` pinning (`HostCopyPlan`, ported from [PR #15](https://github.com/V3sr/chonk.cpp/pull/15) by `@carteakey`).
- **Opt-In `--chonk-fast` (Default OFF):** Single-flag approximate routing preset (`PSR` + `CoPrune-Cost`); unpruned routing stays the default. On `NemoChonk-95B`, `PSR` only (`tau=0.35`) on `Q8_0-MXFP4` measured `0.0120` WikiText-2 mean KLD (`95.5%` same top-p); full `--chonk-fast` KLD on `NemoChonk IQ3_XXS` is not measured. On `Hy4.1-flash IQ2_M`, `--chonk-fast` measured `0.3638` mean KLD (`0.0300` median, `83.6%` top-1) due to an `ffn_exp_probs_b` router-bias omission in `PSR`/`CoPrune`; `Hy4.1-flash` `--chonk-fast` results are excluded from headlines and the fix lands in `v2.4.1`.
- **Hardening & Upstream Alignment:** Fixed `mmvq.cu` negative expert-ID out-of-bounds zeroing (hardening against Issue `#9`), aligned upstream `#35740` / `#35503` DFlash-2 handling (`--[no-]spec-draft-full-block`), added `Hy4.1-flash` / `--chonk-fast` / `--moe-cache-host-mib` to `chonk_launch.py`, and kept `DE-021` (`CHONK_ESE_GROUPED_MMVQ=0`) and `DE-022` (`CHONK_SUFFIX_COPY_LOCK=0`) OFF by default.
- **Contributors & Model Requests:** Thanks to `@carteakey` ([PR #15](https://github.com/V3sr/chonk.cpp/pull/15)) and everyone filing reproducible build, VRAM, and stability reports. Request new sparse MoE models, quants, or GPU tiers in [GitHub Discussions](https://github.com/V3sr/chonk.cpp/discussions).

<details><summary>Earlier releases (v2.3, v2.2, v2.1)</summary>

### v2.3

- **Launch.** `chonk run nemochonk` downloads missing files and starts the server. `chonk serve` and `chonk -hf` default to `--preset auto`. Use `chonk doctor` to check your setup and `chonk clients openai` to print [client settings](docs/CLIENTS.md).
- **Memory planning.** On CUDA, the launcher checks GGUF metadata to estimate whether the model fits in VRAM. For [large MoEs](docs/LINUX.md#glm-54-deepseek-v41-flash-and-large-moe-models), it maps files above 0.75x free RAM and reads missing experts directly from NVMe above 1.2x.
- **Model support.** The [engine and launcher](docs/BENCHMARKS.md#day-1-glm-54-and-deepseek-v41-flash-support) added GLM-5.4 and DeepSeek-V4.1-Flash support.
- **NemoChonk 95B prefill.** The opt-in [v2.3-rc1 sweep](docs/BENCHMARKS.md#v23-prefill-and-serving-update-rtx-5090--rtx-3090) reached 14,212 tok/s at PP32K on RTX 5090 (FP4) and 4,332 tok/s on RTX 3090 (BF16 GDP).
- **Engine (`f1abcd2`).** Isolated chonk code behind [six interfaces](docs/BENCHMARKS.md#what-changed-in-the-engine). `GET /chonk_stats` reports cache, prefill and batch counters.
- **Qwen4.** When `-ctk` uses fewer than 8 bits, the sparse index defaults to `q8_0`.

### v2.2

- **`--preset auto`:** Picks the context, batch size and VRAM headroom for 8 to 32 GB cards and 7 MoE model families. The plans are checked by dry run, not timed on every card.
- **Incremental SSE chat streaming:** The server parses only the new text instead of the whole reply for each token. In a CPU benchmark of an 8,192-token Qwen4 reply, parsing took 2.05 ms instead of 2,774 ms (1,353x less). This is parser time, not decode speed.
- **Experimental opt-ins, off by default:** `--moe-cache-bias` prefers cached experts when router scores are close (NON-EXACT). `--sparse-down cpu|gpu|both` skips exact zeros in ReLU^2 experts such as NemoChonk. The GPU mode works with MoE prefetch from the v2.3 engine on. The v2.2 engine stays dense while prefetch is on, which is the NemoChonk default. The server log says whether the mode is active. In RTX 3090 release-candidate tests, the bias and the GPU mode were slower than the default in most runs and changed the greedy output.
- **Client setup:** `--print-client-config` prints settings for Open WebUI, Cline, Claude Code and OpenAI clients. See [docs/CLIENTS.md](docs/CLIENTS.md).
- **One engine patch:** The v2.2 patch replaced the v2.1 patch. The v2.4 patch now supersedes all prior patches.

### v2.1

- **Single-sweep long-context prefill (`12,809 tok/s` PP32K on RTX 5090, `3,912 tok/s` on RTX 3090):** Layer-major grouped sweep, 2nd-stream ping-pong `gdp3_v2` overlap, 4x faster BF16 Tensor Core `lightning_indexer`, and Blackwell `cublasLt` MXFP8 (`0.000001` WT2 mean KLD; `10,644 tok/s` pure exact `Q8_0` without MXFP8).
- **Low-RAM and high-context modes:** Built-in `--pin-experts` and `--disk-stream` ([#10](https://github.com/V3sr/chonk.cpp/pull/10)), automatic `-ub` scaling at 128K to 1M context ([#17](https://github.com/V3sr/chonk.cpp/issues/17)), `--mmproj-on-demand` ([#13](https://github.com/V3sr/chonk.cpp/pull/13)), and sparse attention cap ([#14](https://github.com/V3sr/chonk.cpp/pull/14)).
- **Broadened GPU and serving stack:** Added `sm_80` (A100, Discussion #18) to prebuilt CUDA releases, `812.0 tok/s` C32 aggregate and `764.6 tok/s` code-edit decode on RTX 5090, and bit-exact CPU runtime speedups (top-k prefilter, sliding >64K n-gram index, faster host cache planning).
- **Hardening and diagnostics:** Mandatory 2-line `[chonk]` startup diagnostic banner, Draft-VRAM `ctx_other` fit fix, and defensive CUDA graph and host-range guards (`GGML_CUDA_GRAPH_VERIFY=1`).
- **Single consolidated engine patch:** Collapsed the multi-file patch stack into one patch over pinned `llama.cpp` `80ca635e`.

</details>

## GPUs & Speed

### v2.4 Unpruned-Routing Single-GPU Decode (`Hy4.1-flash 220B`)

Measured on `v2.4.0` (`d576e87` / `f6a079d`) with `Xylolabs/Hy4.1-flash-GGUF` (pre-23:05Z `IQ2_M`, or 4-bit `IQ4_XS` on 4090) + `V3sr` `Hy4.1-flash-DFly2.1-Q4_K_M.gguf` (`501 MiB`), using unpruned routing and zero measured direct NVMe traffic.

| GPU Tier (VRAM) | Config | `-ot` Cold (`tok/s`) | chonk Cold (`tok/s`) | Speedup vs `-ot` | Warm (`tok/s`) | Edit (`tok/s`) | JSON (`tok/s`) |
| - | - | -: | -: | -: | -: | -: | -: |
| RTX 3060 (12 GB) | `IQ2_M` + `DFly2.1` | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` |
| RTX A4000 (16 GB) | `IQ2_M` + `DFly2.1` | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` |
| **RTX 3090 (24 GB)** | `IQ2_M` + `DFly2.1` (default) | `17.17` | **`38.97`** | **`2.27x`** | **`39.75`** | **`38.00`** | **`40.51`** |
| **RTX 4090 (24 GB)** | `IQ4_XS` 4-bit (no-draft) | `12.63` | **`23.91`** | **`1.89x`** | **`23.02`** | **`22.43`** | `N/A` |
| **RTX 5090 (32 GB)** | `IQ2_M` + `DFly2.1` (`arm3`, `CHONK_HY4_FUSED_OPS=1`) | `23.18` | **`82.48`** | **`3.56x`** | **`82.69`** | **`83.81`** | **`102.05`** |
| **RTX 5090 (32 GB)** | `IQ2_M` + `DFly2.1` (`arm2`, default `hy4-ops` off) | `23.18` | **`68.98`** | **`2.98x`** | **`85.98`** | **`85.48`** | **`103.71`** |
| RTX A6000 (48 GB) | `IQ2_M` + `DFly2.1` | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` |

*RTX 5090 no-draft `PP5.6K` (5,570 tokens): `746.8 tok/s`. On RTX 4090 `IQ4_XS` 4-bit, enabling raw `DFly2.1` verify bloat without fast routing ran at `20.03 tok/s` Cold vs `23.91 tok/s` no-draft; RTX 4090 completed all timed buckets cleanly before an arm-teardown timeout.*

### v2.4 Multi-Model Coverage (`NemoChonk-95B` & `GLM-5.4 754B` on RTX 3090 24 GB)

| Model | GGUF / Mode | `-ot` Cold (`tok/s`) | chonk Cold (`tok/s`) | Speedup vs `-ot` | Warm (`tok/s`) | Edit (`tok/s`) | Fidelity |
| - | - | -: | -: | -: | -: | -: | - |
| **`NemoChonk-95B`** | `ISTA-DASLab GSQ-RCO IQ3_XXS` + `MTP-2` (Unpruned routing) | `22.74` | **`93.04`** | **`4.09x`** | **`101.35`** | **`90.44`** | Unpruned routing, zero measured direct NVMe traffic |
| **`NemoChonk-95B`** | `ISTA-DASLab GSQ-RCO IQ3_XXS` + `MTP-2` (`--chonk-fast`) | `22.74` | **`95.01`** | **`4.18x`** | **`114.06`** | `86.65` | Full `--chonk-fast` KLD on `IQ3_XXS` not measured (`PSR` only `tau=0.35` on `Q8_0-MXFP4`: `0.0120` KLD, `95.5%` top-p) |
| **`GLM-5.4 (754B)`** | `GSQ-RCO IQ1_M` (`HostTier` unpruned, NVMe) | `0.27` (base IOCP) | **`1.29-1.35`** | - | **`1.29-1.35`** | `pending` | Bit-exact vs IOCP baseline |

*Methodology & disclosures: `-ot` = CPU expert offload, untuned (`-ot ffn_.*_exps=CPU`, no `-cmoe`, no drafter). Compare configurations within each GPU only; the 5090 ran a different prompt set. v2.4 replaces v2.0's repeat-prompt Warm metric with unseen-prompt geomeans (Cold: 3 unseen prompts x 128t; Warm: 2 separate unseen prompts x 128t; Edit: 192t refactor; JSON: separate 192t minified-schema prompt; all `cache_prompt=false`, excluding prefill). All `Hy4.1-flash` and `NemoChonk-95B` rows above had zero measured direct NVMe traffic.*

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/charts_v2/card_v24_cold_speedups_dark.png"><img src="docs/charts_v2/card_v24_cold_speedups_light.png" width="1200" alt="chonk.cpp v2.4 cold decode speedups vs untuned CPU expert offload across RTX 3090, RTX 4090, and RTX 5090"></picture>

<details><summary>Historical v2.0 / v2.1 Multi-User (C32), Prefill (PP32K) & Qwen4 Baselines</summary>

### v2.0 5-GPU `NemoChonk-95B` Baseline & `C32` Multi-User Serving (`2f2ac13`)

NemoChonk 95B `V3sr` Q8_0-MXFP4, measured on v2.0 (`2f2ac13`). Budget about 64 GB of system RAM for Q8_0 or Q6_K, 48 GB for Compact H128-IQ3_S and 32 GB for Qwen4-35B-A3B.

| GPU | Peak VRAM (MiB) | Cold (tok/s) | Warm (tok/s, repeat prompt) | C32 aggregate (tok/s) |
| - | - | - | - | - |
| RTX 3060 12 GB | 10,019 | 14.9 | 28.1 | N/A |
| RTX A4000 16 GB | 12,967 | 40.3 | 67.3 | N/A |
| RTX 3090 24 GB | 21,672 | 102.6 | **216.7** | **431.8** |
| RTX 4090 24 GB | 21,626 | 112.9 | **236.9** | **443.8** |
| RTX 5090 32 GB | 30,100 | 218.5 | **623.4** | **733.5** |

*v2.0 methodology: Cold = first request on a running server; Warm = immediate repeat of the same prompt (v2.4 replaces this repeat-prompt Warm metric with unseen-prompt geomeans above). Both exclude prefill. C32 divides total output tokens from 32 concurrent requests by wall time, including prefill (`812.0 tok/s` C32 on v2.1 RTX 5090). [Host specs and methodology](docs/BENCHMARKS.md).*

### Multi-User Serving (`-np 32`) & 8-Agent Race

Stop the single-request server. Restart without the draft for 32 slots of 512 tokens each:
```bash
chonk -m NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf -c 16384 -np 32
```

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/charts_v2/card4_multiuser_scaling_dark.png"><img src="docs/charts_v2/card4_multiuser_scaling_light.png" width="1200" alt="Concurrent batch throughput"></picture>

Linux RTX 5090 | Q8_0-MXFP4 | 8 agents | 6.9s parallel vs 16.2s serial | 2.33x faster | 261.7 tok/s | 8/8 PASS on both runs.

![Serial and parallel runs of the same eight Python tasks](docs/visuals_v2/chonk_v2_5090_8agent_race_readme.gif)

- [Generate and test eight modules](examples/chonk_swarm_demo.py)
- [Pick a solution by running tests](examples/chonk_best_of_n.py)
- [Browse all examples](examples/), including parallel Git diff review

Each script accepts `--mock-server` for a CPU dry run. Run generated code in a disposable environment without secrets.

### Long-Context Prefill (`PP32K`, v2.1 & v2.3-rc1)

- **v2.1 (`NemoChonk-95B Q8_0-MXFP4`):** `12,809 tok/s` on RTX 5090 (`MXFP8` + overlap, `0.000001` WT2 KLD; `10,644 tok/s` pure `Q8_0`) and `3,912 tok/s` on RTX 3090.
- **v2.3-rc1 opt-in (`NemoChonk-95B`):** `14,212 tok/s` on RTX 5090 (FP4 experts) and `4,332 tok/s` on RTX 3090 (BF16 GDP). No v2.1 or v2.3-rc1 RTX 4090 prefill measurement was recorded. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### Qwen4-35B-A3B (`v2.0`, Windows RTX 3090)

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/charts_v2/card1_qwen4_exact_3090_dark.png"><img src="docs/charts_v2/card1_qwen4_exact_3090_light.png" width="1200" alt="Fresh Qwen4 decode and a separate edit"></picture>

On a Windows RTX 3090, four new prompts averaged **195.7 tok/s** with the embedding table in host RAM. All five token hashes matched the quantized reference, including a separate edit (**5/5 bit-exact**).

Download [Unsloth shard 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf), the [host table](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/resolve/main/Qwen4-35B-A3B-engram-Q8_0.gguf_file) and the [draft](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/resolve/main/dflash2-Qwen4-35B-A3B-Q4_K_M.gguf). The table replaces shard 2. Keep the `.gguf_file` extension.

Put the patched `llama-server` from chonk.cpp on PATH. In the model folder, set the two variables for your shell.

- PowerShell: `$env:CHONK_QWEN4_HOST_PLE=1; $env:CHONK_DFLASH2_BELLMAN=1`
- Bash: `export CHONK_QWEN4_HOST_PLE=1 CHONK_DFLASH2_BELLMAN=1`

```text
llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple Qwen4-35B-A3B-engram-Q8_0.gguf_file -ot "per_layer_token_embd=CPU,token_embd.weight=CUDA0" -c 8192 -np 1 --spec-type draft-dflash2 --spec-draft-model dflash2-Qwen4-35B-A3B-Q4_K_M.gguf --spec-draft-sampling greedy --spec-draft-n-max 4 --temp 0
```

</details>

## Ecosystem Comparison (2026-12-24)

*Published tok/s across different hosts, packs, and prompts. No cross-engine ranking.*

| Engine | License | Format & Backends | Published Single-GPU & Multi-User Figures |
| - | - | - | - |
| **`chonk.cpp v2.4.0`** | MIT | Standard GGUF; NVIDIA CUDA (+ Vulkan), prebuilt Win/Linux | `Hy4.1-flash IQ2_M + DFly2.1` 5090 Cold/Warm/JSON `82.48 / 82.69 / 102.05` (`hy4-ops` opt-in) & `68.98 / 85.98 / 103.71` (default), `PP5570` `746.8` no-draft; 3090 Cold `38.97`; 4090 `IQ4_XS` no-draft `23.91`; `NemoChonk-95B` 3090 Cold/Warm `93.04 / 101.35`; historical `-np 32` `431.8` (3090) / `812.0` (5090 v2.1) & `PP32K` `3,912-4,332` / `12,809-14,212` |
| **`llama.cpp` (`-ot`)** | MIT | Standard GGUF; CPU expert offload (untuned) | `Hy4.1-flash` 3090/4090/5090 `17.17 / 12.63 / 23.18`; `NemoChonk-95B` 3090 `22.74` |
| **[`Strata v0.2.42`](https://github.com/Niko1221/Strata/releases/tag/v0.2.42)** | MIT | GGUF / `.strata` | Single-slot `NemoChonk IQ3_S DMTP-5` (seeded/64K warm) `126.7 / 198.6 / 247.3` (3090/4090/5090); no `Hy4.1-flash` listed |
| **[`Valinor v1.1.0`](https://github.com/chaples55/valinor-llm/releases/tag/v1.1.0)** | MIT | Standard GGUF; AMD ROCm/HIP only | `Hy4.1-flash` `1x/2x RX 7900 XT` weighted `35.9 / 57.7`, dual JSON `77.5`, agentic `96.7` |
| **[`Seppia v0.8.4`](https://github.com/sfumato-ai/seppia/blob/v0.8.4/LICENSE)** | BUSL-1.1 (`<$1M`) | Custom pack | No `Hy4.1-flash` listed |

## Quality & Fidelity
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/charts_v2/card_v24_5090_workloads_kld_dark.png"><img src="docs/charts_v2/card_v24_5090_workloads_kld_light.png" width="1200" alt="chonk.cpp v2.4 RTX 5090 Hy4.1-flash workload breakdown and WikiText-2 KLD fidelity disclosure"></picture>

On NemoChonk Q6_K-MXFP4, chonk.cpp averaged 0.001809 KLD against stock llama.cpp across 572 WikiText-2 chunks. Perplexity was 6.6908 vs 6.6890.

Our hosted `V3sr` NemoChonk packs and Qwen4 companions pass a <= 0.050 KLD gate (0.00211 to 0.03045 for NemoChonk). For opt-in `--chonk-fast`, `PSR` only (`tau=0.35`, one half of `--chonk-fast`) measured `0.0120` WikiText-2 mean KLD on `NemoChonk-95B Q8_0-MXFP4` (`95.5%` same top-p; full `--chonk-fast` KLD on `NemoChonk IQ3_XXS` is not measured), while full `--chonk-fast` measured `0.3638` mean KLD (`0.0300` median, `83.6%` top-1) on `Hy4.1-flash IQ2_M` (held out of headlines; fix queued for `v2.4.1`). All ten 512-token code edits matched exactly; short generations can diverge ([docs/BENCHMARKS.md](docs/BENCHMARKS.md)).

## FAQ, Architecture & Receipts
<details><summary>FAQ and troubleshooting</summary>

- **Slower on Windows?** Compare Cold with Cold and Warm with Warm. Set `--temp 0` on the client and server. Sampling at `--temp 0.8` can reduce draft acceptance. Check PCIe under load (Gen3 vs Gen4), leave VRAM for WDDM and check that `--print-cmd` shows `-lm none`, which disables `mmap`. `--dry-run` does not look at your GPU. It assumes 24 GB unless you pass `--vram-gib`.
- **Linux `SIGILL`?** v1.2.0 required GFNI ([#6](https://github.com/V3sr/chonk.cpp/issues/6)). Use v1.2.2 or newer. Portable builds target AVX2, FMA, F16C and BMI2. CI checks the ISA and [#11](https://github.com/V3sr/chonk.cpp/pull/11) warns about native builds.
- **`pattern ^ses` warning?** The JSON Schema converter needs both anchors. Use `^ses.*$` for a single line starting with `ses`.

</details>
<details><summary>Architecture and expert transfers</summary>

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/visuals_v2/chonk_v24_arch_dark.svg"><img src="docs/visuals_v2/chonk_v24_arch_light.svg" alt="chonk.cpp v2.4 VRAM expert cache, dynamic HostTier, and lazy Engram architecture"></picture>

</details>
<details><summary>Implementation, source builds and receipts</summary>

- **C++ and CUDA code:** See [csrc/](csrc/) for the expert cache, graph selector, GDP3 snapshots and greedy decode kernels. Run [the host self-test](csrc/chonk_selftest.cpp) with a C++17 compiler (no weights or GPU required).
- **Single consolidated patch:** [patches/chonk-v2.4.patch](patches/chonk-v2.4.patch) applies cleanly onto pinned `llama.cpp` `80ca635e13fe0baadbb82861e5937b0400ce7ba2` and reproduces engine commit `f6a079df94c24a7d56dbce707f8c22e0aae410ce`.
- **Engine lineage:** Built from the v2.0 baseline `2f2ac13f27b785c79689b4f5bd628d173b51230e` plus v2.1 prefill, sparse attention backport ([ggml-org/llama.cpp#35176](https://github.com/ggml-org/llama.cpp/pull/35176)), `--mmproj-on-demand`, low-RAM support, v2.2/v2.3 kernels, GLM-5.4 support ([ggml-org/llama.cpp#35707](https://github.com/ggml-org/llama.cpp/pull/35707)), and v2.4 Day-0 `Hy4.1-flash` + `DFly2.1` + `HostTier`.
- **Linux source builds & receipts:** Run `bash scripts/build_linux_cuda.sh --v2.4 --portable` in the tagged checkout. See [benchmarks and Windows checks](docs/BENCHMARKS.md) and [archived receipts](docs/receipts/).

</details>

## Community & Commercial

- **Model, quant & GPU requests:** Share your hardware, quant, and tok/s results or request new MoE models in [GitHub Discussions](https://github.com/V3sr/chonk.cpp/discussions).
- **Release updates:** Watch releases on this repo (`Watch -> Custom -> Releases`) for Day-0 MoE support and `v2.x` updates.
- **Commercial & custom inference:** Running large MoEs on-prem, building AI workstations, or need Day-0 consumer-GPU bring-up and custom kernel work? Reach out at <andy@v3sr.ca>.

Thanks to [thereisnotime](https://github.com/thereisnotime) ([#1](https://github.com/V3sr/chonk.cpp/pull/1), [#2](https://github.com/V3sr/chonk.cpp/pull/2), [#3](https://github.com/V3sr/chonk.cpp/issues/3), [#4](https://github.com/V3sr/chonk.cpp/pull/4)), [endursa](https://github.com/endursa) ([#5](https://github.com/V3sr/chonk.cpp/issues/5)), [lesterppo](https://github.com/lesterppo) ([#6](https://github.com/V3sr/chonk.cpp/issues/6), [#11](https://github.com/V3sr/chonk.cpp/pull/11)), [SampleGHUsername](https://github.com/SampleGHUsername) ([#8](https://github.com/V3sr/chonk.cpp/issues/8)), [Mechazawa](https://github.com/Mechazawa) ([#10](https://github.com/V3sr/chonk.cpp/pull/10)), [jaw2ay](https://github.com/jaw2ay) ([#12](https://github.com/V3sr/chonk.cpp/issues/12)), [nqzssss](https://github.com/nqzssss) ([#13](https://github.com/V3sr/chonk.cpp/pull/13)), [carteakey](https://github.com/carteakey) ([#14](https://github.com/V3sr/chonk.cpp/pull/14), [#15](https://github.com/V3sr/chonk.cpp/pull/15), [#16](https://github.com/V3sr/chonk.cpp/pull/16)), [ppgsew](https://github.com/ppgsew) ([#17](https://github.com/V3sr/chonk.cpp/issues/17)), and [vadimbz](https://github.com/vadimbz) ([#18](https://github.com/V3sr/chonk.cpp/discussions/18)).

[MIT](LICENSE) | Built on [llama.cpp](https://github.com/ggml-org/llama.cpp) by the ggml authors. [NemoChonk weights](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md) (c) 2026 Mistral | [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B) Apache-2.0.
