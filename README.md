<picture><source media="(prefers-color-scheme: dark)" srcset="docs/visuals_v2/chonk_v24_hero_dark.svg"><img src="docs/visuals_v2/chonk_v24_hero_light.svg" alt="chonk.cpp v2.4: sparse MoE inference on one NVIDIA GPU with standard GGUFs. Cold decode with unpruned routing on V3sr Hy4.1-flash IQ2_M-Q6p: 101.1 tok/s on one RTX 5090 (5.77x vs untuned CPU offload), 94.3 tok/s on one RTX 6000 Ada (5.21x), 41.8 tok/s on one RTX 3090 (2.71x)."></picture>

**chonk.cpp runs sparse MoE models on a single GPU.** It keeps hot experts in VRAM and streams the rest from system RAM or NVMe. It supports CUDA and Vulkan. The [model library](#supported-models) covers 12 to 96 GB NVIDIA GPUs with standard GGUFs for **Hy4.1-flash (220B)**, **NemoChonk-95B**, **GLM-5.4 (754B)** and **Qwen4-35B-A3B**.

[Quickstart](#quickstart) | [Models](#supported-models) | [What's New](#whats-new-in-v24) | [GPUs & Speed](#gpus--speed) | [Serving](#multi-user-serving--live-race) | [Ecosystem](#ecosystem-comparison) | [Quality](#quality--fidelity) | [Benchmarks](docs/BENCHMARKS.md) | [Clients](docs/CLIENTS.md) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/V3sr/chonk.cpp/blob/main/release_bundle/colab_g4_nemochonk_nano.ipynb)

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

Both installers detect CUDA or Vulkan and verify the download's SHA-256. On WSL2, update the NVIDIA driver in Windows only.

Open a new terminal and run one of these commands.

```bash
# Hy4.1-flash IQ2_M + DFly2.1 Q4_K_M
chonk run hy41flash

# NemoChonk-95B Q8_0-MXFP4 + MTP-2
chonk run nemochonk
```

The launcher downloads missing files from [V3sr](https://huggingface.co/V3sr) and starts the server. `--preset auto` picks the context and memory settings for your GPU. Use `--print-cmd` to preview them or `-c` to set the context. The server is ready when `GET /health` on port `8080` returns HTTP 200.

<details><summary>Use local GGUFs or verify a manual download</summary>

Run one command from the folder with your model and draft. Keep both Hy4.1-flash shards together.

```bash
chonk -m Hy4.1-flash-IQ2_M-Q6p-00001-of-00002.gguf -md Hy4.1-flash-DFly2.1-Q4_K_M.gguf --preset auto
chonk -m NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf -md mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf --preset auto
```

For a manual install, verify the archive in its download folder.

```bash
curl -fLO https://github.com/V3sr/chonk.cpp/releases/download/v2.4.0/SHA256SUMS.txt &&
sha256sum --check --ignore-missing SHA256SUMS.txt
```
```powershell
Invoke-WebRequest https://github.com/V3sr/chonk.cpp/releases/download/v2.4.0/SHA256SUMS.txt -UseBasicParsing -OutFile SHA256SUMS.txt
Get-ChildItem chonk-*.zip | ForEach-Object { if (Select-String -Quiet -SimpleMatch (Get-FileHash $_).Hash SHA256SUMS.txt) { "OK $_" } else { "MISMATCH $_" } }
```

Extract the archive, put the GGUFs in `models/` and run the launcher from the archive root.

```bash
python chonk_launch.py -m models/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf -md models/mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf --bin-dir bin --preset auto
```

</details>

### Supported models

Run your own GGUF with `chonk serve MODEL.gguf` or `chonk -hf OWNER/REPO:QUANT`. Browse the hosted packs and checksums below.

<details><summary>Hy4.1-flash (220B) + DFly2.1</summary>

Choose a [Hy4.1-flash pack](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF) and download both shards with the same prefix. The engine maps the 33.19 GiB Engram shard on demand, outside VRAM and pinned RAM.
Pair any `hy_v4_flash` GGUF with the DFly2.1 draft. The default draft is `DFly2.1-Q4_K_M`.

| File | Size | SHA-256 | Notes |
| - | - | - | - |
| [`Hy4.1-flash-IQ2_M-Q6p-00001-of-00002.gguf`](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF/resolve/main/Hy4.1-flash-IQ2_M-Q6p-00001-of-00002.gguf) | 53.25 GiB (57,177,205,088 B) | `49a3816690808ff1976d961bd71bdaa6b43f449aa5296549ecd2408c1e7aaf60` | IQ2_M Part 1/2: 6.04 GiB Q6_K/Q8_0/F32 compact trunk, IQ2_S gate/up, IQ3_XXS down, 0 IQ2_XXS |
| [`Hy4.1-flash-IQ2_M-Q6p-00002-of-00002.gguf`](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF/resolve/main/Hy4.1-flash-IQ2_M-Q6p-00002-of-00002.gguf) | 33.19 GiB (35,640,346,656 B) | `e82c6a7f53671bd4db8281c62d5c7309530f164cac31b871cbd678a5d2a12908` | IQ2_M Part 2/2 (lazy IQ4_NL Engram table; shared bytes across all 4 packs) |
| [`Hy4.1-flash-IQ3_XS-Q6p-00001-of-00002.gguf`](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF/resolve/main/Hy4.1-flash-IQ3_XS-Q6p-00001-of-00002.gguf) | 61.18 GiB (65,689,545,056 B) | `c6dfb51ad84290e563c52cddefc0e36e4c5a724f172088f1fb77f56231fadae4` | IQ3_XS Part 1/2: 6.04 GiB Q6_K/Q8_0/F32 compact trunk, IQ3_XXS gate/up, IQ3_S down, Wiener #35058 |
| [`Hy4.1-flash-IQ3_XS-Q6p-00002-of-00002.gguf`](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF/resolve/main/Hy4.1-flash-IQ3_XS-Q6p-00002-of-00002.gguf) | 33.19 GiB (35,640,346,656 B) | `e82c6a7f53671bd4db8281c62d5c7309530f164cac31b871cbd678a5d2a12908` | IQ3_XS Part 2/2 (lazy IQ4_NL Engram table; shared bytes across all 4 packs) |
| [`Hy4.1-flash-IQ4_XS-Q6p-00001-of-00002.gguf`](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF/resolve/main/Hy4.1-flash-IQ4_XS-Q6p-00001-of-00002.gguf) | 81.00 GiB (86,970,394,976 B) | `7c6425a378884bc04b805cea7b1b298b87baa2cea2a2897cea59c568275a71bf` | IQ4_XS Part 1/2: 6.04 GiB Q6_K/Q8_0/F32 compact trunk, IQ4_XS gate/up, IQ4_NL down |
| [`Hy4.1-flash-IQ4_XS-Q6p-00002-of-00002.gguf`](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF/resolve/main/Hy4.1-flash-IQ4_XS-Q6p-00002-of-00002.gguf) | 33.19 GiB (35,640,346,656 B) | `e82c6a7f53671bd4db8281c62d5c7309530f164cac31b871cbd678a5d2a12908` | IQ4_XS Part 2/2 (lazy IQ4_NL Engram table; shared bytes across all 4 packs) |
| [`Hy4.1-flash-Q4_K_M-Q6p-00001-of-00002.gguf`](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF/resolve/main/Hy4.1-flash-Q4_K_M-Q6p-00001-of-00002.gguf) | 89.65 GiB (96,256,584,032 B) | `0f28d0b507ecf7ac7a13e1085cea76f380f9adc03f1d5f6d38722850f9138d1e` | Q4_K_M Part 1/2: 6.04 GiB Q6_K/Q8_0/F32 compact trunk, Q4_K gate/up, Q5_K down |
| [`Hy4.1-flash-Q4_K_M-Q6p-00002-of-00002.gguf`](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF/resolve/main/Hy4.1-flash-Q4_K_M-Q6p-00002-of-00002.gguf) | 33.19 GiB (35,640,346,656 B) | `e82c6a7f53671bd4db8281c62d5c7309530f164cac31b871cbd678a5d2a12908` | Q4_K_M Part 2/2 (lazy IQ4_NL Engram table; shared bytes across all 4 packs) |
| [`Hy4.1-flash-DFly2.1-Q4_K_M.gguf`](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF/resolve/main/Hy4.1-flash-DFly2.1-Q4_K_M.gguf) | 501.3 MiB (525,674,976 B) | `62ddd4831301d0c17e9edafb3b1af07aa144822b39b696d0cc224a8322e429f7` | Standalone 0.85B DFly2.1 drafter (60-KV schema, default) |
| [`Hy4.1-flash-DFly2.1-Q8_0.gguf`](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF/resolve/main/Hy4.1-flash-DFly2.1-Q8_0.gguf) | 868.4 MiB (910,535,136 B) | `0a66d7aeb25ccf38799d01279a0adbc5e567898fa18e68876dae16d0062c9af6` | Standalone 0.85B DFly2.1 drafter (Q8_0) |
| [`Hy4.1-flash-DFly2.1-BF16.gguf`](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF/resolve/main/Hy4.1-flash-DFly2.1-BF16.gguf) | 1.59 GiB (1,709,316,576 B) | `885ad80a7f8160f4619f93bbe62fd5c79db6e0add89870573f439381e903f6f1` | Standalone 0.85B DFly2.1 drafter (BF16) |
| [`mmproj-Hy4.1-flash-Q8_0.gguf`](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF/resolve/main/mmproj-Hy4.1-flash-Q8_0.gguf) | 748.2 MiB (784,523,520 B) | `7788773e0c147e16ff547e81254d5353602167162f1ccf6be2dec8e41d41e16a` | Vision projector (Q8_0) |
| [`mmproj-Hy4.1-flash-BF16.gguf`](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF/resolve/main/mmproj-Hy4.1-flash-BF16.gguf) | 996.0 MiB (1,044,397,440 B) | `8a006ab19e895a614f9a919bc90fdcfca34ad82e8b2c368accc83ab618a06f15` | Vision projector (BF16) |

</details>
<details><summary>NemoChonk 95B and Flash 422B</summary>

`chonk run nemochonk` pairs the 95B `Q8_0-MXFP4` model with the MTP draft. For NemoChonk-Flash-422B, supply your own `nemochonk` GGUF.
Budget about 64 GB of system RAM for Q8_0 or Q6_K and 48 GB for Compact H128-IQ3_S.

| File | Size | SHA-256 | Notes / Mean KLD |
| - | - | - | - |
| [`NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/resolve/main/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf) | 53.38 GB (53,382,838,528 B) | `e79d2191f53f239f8e136d73a755d0cec24f28c12bf636005b4f5465d9cd474a` | v2.0 speed tables. 0.00211 KLD vs BF16-MXFP4 |
| [`NemoChonk-Nano-95B-A7B-Preview-Q6_K-MXFP4.gguf`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/resolve/main/NemoChonk-Nano-95B-A7B-Preview-Q6_K-MXFP4.gguf) | 52.19 GB (52,189,010,176 B) | `f4a6c4bd3ba7295386db7d239c503aa6d2787b4f3acfbf7e5b8bb3540a64869f` | 0.00475 KLD vs BF16-MXFP4. 0.001809 KLD vs stock over 572 chunks |
| [`NemoChonk-Nano-95B-A7B-Q6K-F16p-DualBank-H128-IQ3_S-im256.gguf`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/resolve/main/NemoChonk-Nano-95B-A7B-Q6K-F16p-DualBank-H128-IQ3_S-im256.gguf) | 42.38 GiB (45,505,748,960 B) | `37dded6c3c280cd4ae6461f665302ca32cd73d32e1aff729c108a921927870e4` | 0.030447 KLD vs Q6_K-MXFP4. Set `CHONK_DUALBANK_ENABLE=1` |
| [`mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/resolve/main/mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf) | 1.80 GiB (1,928,586,464 B) | `62d56f8c3599cdc8299c33f05ce162053ca425027100b1edefb8ef8080f9069e` | Optional MTP draft |
| [ggml-org Q8_0 projector](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/main/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf) | 1.83 GB | - | Vision projector |

</details>
<details><summary>GLM-5.4, GLM-5.3-Flash and GLM-4.7-Flash</summary>

Pair [GLM-5.4](https://huggingface.co/V3sr/GLM-5.4-chonk-GGUF) with a [DFlash-2 draft](https://huggingface.co/V3sr/GLM-5.4-DFlash2-chonk-GGUF). The `glm-loop` cache favors experts the loop visits most often.
For GLM-5.3-Flash, supply a `glm5-next` GGUF. GLM-4.7-Flash also runs in stock `llama.cpp`.

| File | Size | SHA-256 | Notes / Mean KLD |
| - | - | - | - |
| [`GLM-5.4-DFlash2-Q4_K_M.gguf`](https://huggingface.co/V3sr/GLM-5.4-DFlash2-chonk-GGUF/resolve/main/GLM-5.4-DFlash2-Q4_K_M.gguf) | 1.05 GiB (1,132,707,904 B) | `d3aec27c61ea442efaf8ab9801edc056153b466ce00758187a4955567f03d4c5` | 5-layer DFlash2 drafter (block_size=8) for GLM-5.4 |
| [`GLM-5.4-DFlash2-Q8_0.gguf`](https://huggingface.co/V3sr/GLM-5.4-DFlash2-chonk-GGUF/resolve/main/GLM-5.4-DFlash2-Q8_0.gguf) | 1.91 GiB (2,051,907,648 B) | `119d06c82f46c8752a7dd228561a09b4d6d12445d3e592dad895555e233d46fd` | 5-layer DFlash2 drafter (Q8_0) for GLM-5.4 |
| [`GLM-5.4-DFlash2-BF16.gguf`](https://huggingface.co/V3sr/GLM-5.4-DFlash2-chonk-GGUF/resolve/main/GLM-5.4-DFlash2-BF16.gguf) | 3.59 GiB (3,852,958,432 B) | `6e4740ece85e02e7e4119a7da788d4d1f1fb68a83175bef1b898bb808f1753a5` | 5-layer DFlash2 drafter (BF16) for GLM-5.4 |
| [`GLM-4.7-Flash-Q8_0-BF16p.gguf`](https://huggingface.co/V3sr/GLM-4.7-Flash-chonk-GGUF/resolve/main/GLM-4.7-Flash-Q8_0-BF16p.gguf) | 31.54 GiB (33,862,223,168 B) | `3030f56370431ba5806c6d348fa9b70d0ce458ee827a42c0506c809f42ee2289` | 0.018182 KLD vs BF16 (96.86% Top-1). Keeps MLA in native BF16. Also runs in stock `llama.cpp` |

</details>
<details><summary>DeepSeek-V4.1-Flash</summary>

Use a `deepseek41` GGUF. CUDA can [read missing experts directly from NVMe](docs/LINUX.md#glm-54-deepseek-v41-flash-and-large-moe-models) during decode.

</details>
<details><summary>Qwen4 and Ornith-1.5</summary>

For Qwen4-35B-A3B, budget about 32 GB of system RAM. Download shard 1 and the host embedding table in place of shard 2.
For Ornith-1.5, choose one of the four single-file packs.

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
For Qwen4, set `CHONK_QWEN4_HOST_PLE=1` and use the patched `llama-server`.
```text
llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple Qwen4-35B-A3B-engram-Q8_0.gguf_file -ot "per_layer_token_embd=CPU,token_embd.weight=CUDA0" --mmproj mmproj-Qwen4-35B-A3B-Q8_0.gguf -c 4096 -np 1
```

</details>

## What's New in v2.4

- **v2.4.1 fixes and opt-in speedups.** Fixed biased-router scoring in `--chonk-fast` (`NemoChonk-95B` verified at **0.005647 KLD** / 97.06% Top-1 across 32 WikiText-2 chunks; unverified routers including `Hy4.1-flash` fail closed unless `CHONK_FAST_ALLOW_UNVERIFIED_ROUTER=1`). Fixed device-aware `--no-mmproj-offload` cache fitting, lifted CUDA radix top-k through 131,072 tokens ([#7](https://github.com/V3sr/chonk.cpp/issues/7)), and added `V3sr BF16p` loader support for BF16 `engram_lookup_norm` and bare `exp_probs_b`. Added opt-in lossless `CHONK_STARTUP_SEED=1`, `CHONK_DFLY21_EWMA_ADAPT=1`, and launcher guards for 24 GB 4-bit drafters and Windows `mmap` + HostTier.
- **Day-0 Hy4.1-flash (220B).** Lazy-mapped 33.2 GiB Engram shard, 0.85B DFly2.1 speculative decoding (`--spec-type draft-dfly21`), and opt-in fused CUDA ops (`CHONK_HY4_FUSED_OPS=1`) adapting `valinor-llm`'s MIT-licensed fusion design.
- **Models larger than RAM.** Dynamic host-RAM expert cache (`--moe-cache-host-mib`) for 754B-class models like GLM-5.4, plus `HostCopyPlan` partial `CUDA_Host` pinning ([PR #15](https://github.com/V3sr/chonk.cpp/pull/15) by `@carteakey`).
- **Engine and launcher.** Fixed an out-of-bounds write for negative expert IDs in `mmvq.cu` ([#9](https://github.com/V3sr/chonk.cpp/issues/9)) and aligned DFlash-2 with upstream `#35740` and `#35503`. `chonk_launch.py` supports Hy4.1-flash, `--chonk-fast` and `--moe-cache-host-mib`.

<details><summary>Earlier releases (v2.3, v2.2, v2.1)</summary>

### v2.3

- **Launch.** `chonk run nemochonk` downloads missing files and starts the server. `chonk serve` and `chonk -hf` use `--preset auto`. Check your setup with `chonk doctor` and print [client settings](docs/CLIENTS.md) with `chonk clients openai`.
- **Large MoEs.** CUDA checks GGUF metadata for VRAM fit. For [large models](docs/LINUX.md#glm-54-deepseek-v41-flash-and-large-moe-models), it maps files above 0.75x free RAM and reads missing experts from NVMe above 1.2x.
- **Model support.** The [engine and launcher](docs/BENCHMARKS.md#day-1-glm-54-and-deepseek-v41-flash-support) added GLM-5.4 and DeepSeek-V4.1-Flash support.
- **Engine.** `f1abcd2` groups chonk code behind [six interfaces](docs/BENCHMARKS.md#what-changed-in-the-engine). `GET /chonk_stats` reports cache, prefill and batch counters.
- **Qwen4.** When `-ctk` uses fewer than 8 bits, the sparse index defaults to `q8_0`.

### v2.2

- **Automatic setup.** `--preset auto` sizes context, batches and VRAM headroom for seven MoE families on 8 to 32 GB cards. `--print-client-config` covers Open WebUI, Cline, Claude Code and OpenAI clients.
- **Chat streaming.** Incremental SSE parsing cut CPU parser time for an 8,192-token Qwen4 reply from 2,774 ms to 2.05 ms (1,353x).
- **Opt-in routing and kernels.** `--moe-cache-bias` favors cached experts on close scores. `--sparse-down cpu|gpu|both` skips zeros in ReLU^2 experts. GPU mode supports MoE prefetch since v2.3.

### v2.1

- **Long prompts.** Single-sweep prefill overlaps transfers with `gdp3_v2` and adds a 4x faster BF16 `lightning_indexer` and Blackwell MXFP8.
- **Memory.** Added `--pin-experts` and `--disk-stream` ([#10](https://github.com/V3sr/chonk.cpp/pull/10)), automatic `-ub` scaling at 128K to 1M context ([#17](https://github.com/V3sr/chonk.cpp/issues/17)), `--mmproj-on-demand` ([#13](https://github.com/V3sr/chonk.cpp/pull/13)) and a sparse attention cap ([#14](https://github.com/V3sr/chonk.cpp/pull/14)).
- **Runtime.** CUDA builds added A100 support. RTX 5090 reached 764.6 tok/s on code edits. CPU improvements cover top-k filtering, n-gram lookup beyond 64K and host cache planning.
- **Diagnostics.** Added the `[chonk]` startup banner, draft VRAM sizing fix, host-range checks and `GGML_CUDA_GRAPH_VERIFY=1`.

</details>

## GPUs & Speed

### Hy4.1-flash (220B)

Decode in tok/s with unpruned routing on [V3sr `IQ2_M-Q6p`](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF) (6.04 GiB compact trunk) paired with the [V3sr DFly2.1 Q4_K_M draft](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF), using the same prompt set across all seven GPUs (v2.4.1).

| GPU / mode | VRAM / Host RAM (MoE cache) | `-ot` cold | chonk cold | Speedup | Warm | Edit | JSON | Agentic |
| - | -: | -: | -: | -: | -: | -: | -: | -: |
| RTX 3060 12 GB (default) | 11.0 / 48.4 GiB (3.8 GiB) | 4.22 | **13.75** | **3.26x** | 14.16 | 12.21 | 11.63 | 13.57 |
| RTX 5080 16 GB (default) | 14.8 / 48.3 GiB (7.5 GiB) | 11.30 | **38.88** | **3.44x** | 44.67 | 37.06 | 40.37 | 44.58 |
| RTX 3090 24 GB (default) | 22.6 / 48.4 GiB (15.3 GiB) | 15.44 | **41.81** | **2.71x** | 45.75 | 49.76 | 39.51 | 43.72 |
| RTX 4090 24 GB (default) | 22.6 / 48.4 GiB (15.2 GiB) | 19.22 | **47.98** | **2.50x** | 49.35 | 45.31 | 47.09 | 50.05 |
| RTX 5090 32 GB (default) | 30.4 / 48.3 GiB (22.9 GiB) | 17.53 | **101.13** | **5.77x** | **108.32** | 88.94 | 94.42 | **102.81** |
| RTX 5090 32 GB (`CHONK_HY4_FUSED_OPS=1`) | 30.4 / 48.3 GiB (22.9 GiB) | 17.53 | **103.41** | **5.90x** | 100.47 | 91.87 | **100.17** | **104.28** |
| RTX 6000 Ada 48 GB (default) | 46.4 / 48.3 GiB (38.9 GiB) | 18.10 | **94.27** | **5.21x** | **112.11** | **129.44** | **100.68** | **121.55** |
| RTX PRO 6000 96 GB Max-Q (default) | 54.9 / 48.3 GiB (47.2 GiB) | 28.79 | **115.46** | **4.01x** | **141.65** | **120.69** | **115.71** | **138.62** |

*No-draft PP5.6K: **634.1** (PRO 6000), **571.8** (5090), **525.8** (5080), **374.4** (6000 Ada), **367.1** (4090), **308.5** (3090), **200.9 tok/s** (3060); zero measured direct NVMe traffic across all seven GPUs. With `CHONK_HY4_FUSED_OPS=1`, RTX PRO 6000 reached 128.52 JSON / **148.47 Agentic** (112.12 Cold) and RTX 3090 reached 50.36 Edit / 45.25 Agentic (41.66 Cold). On RTX 4090 24 GB with 4-bit `IQ4_XS` (no draft), decode ran 23.91 Cold (1.89x vs 12.63 `-ot`), 23.02 Warm and 22.43 Edit.*

### NemoChonk-95B and GLM-5.4 (754B)

Decode in tok/s with unpruned routing across the same seven GPUs (v2.4.1). NemoChonk used [ISTA-DASLab GSQ-RCO](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) (`IQ3_XXS` + `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`). GLM-5.4 used NVMe on RTX 3090 and matched the IOCP baseline bit for bit.

| Model | GPU / mode | VRAM / Host RAM (MoE cache) | Baseline cold | chonk cold | Speedup | Warm | Edit |
| - | - | -: | -: | -: | -: | -: | -: |
| NemoChonk-95B | RTX 3060 12 GB, `IQ3_XXS` + MTP-2 | 11.0 / 33.8 GiB (4.2 GiB) | 8.99 (`-ot`) | **48.18** | **5.36x** | 57.85 | 44.93 |
| NemoChonk-95B | RTX 5080 16 GB, `IQ3_XXS` + MTP-2 | 14.9 / 33.8 GiB (7.9 GiB) | 28.88 (`-ot`) | **115.86** | **4.01x** | **129.88** | **119.33** |
| NemoChonk-95B | RTX 3090 24 GB, `IQ3_XXS` + MTP-2 | 22.6 / 33.8 GiB (15.7 GiB) | 24.22 (`-ot`) | **85.89** | **3.55x** | 105.13 | 84.02 |
| NemoChonk-95B | RTX 4090 24 GB, `IQ3_XXS` + MTP-2 | 22.6 / 33.7 GiB (15.6 GiB) | 29.59 (`-ot`) | **101.87** | **3.44x** | **127.48** | **103.55** |
| NemoChonk-95B | RTX 5090 32 GB, `IQ3_XXS` + MTP-2 | 30.5 / 33.8 GiB (23.3 GiB) | 50.28 (`-ot`) | **195.14** | **3.88x** | **258.66** | **197.83** |
| NemoChonk-95B | RTX 6000 Ada 48 GB, `IQ3_XXS` + MTP-2 | 37.5 / 33.7 GiB (30.5 GiB) | 41.75 (`-ot`) | **134.34** | **3.22x** | **170.69** | **122.62** |
| NemoChonk-95B | RTX PRO 6000 96 GB Max-Q, `IQ3_XXS` + MTP-2 | 37.7 / 33.8 GiB (30.5 GiB) | 64.60 (`-ot`) | **186.29** | **2.88x** | **225.29** | **156.89** |
| GLM-5.4 (754B) | RTX 3090 24 GB, GSQ-RCO `IQ1_M` + HostTier | 21.6 / 23.0 GiB HostTier | 0.27 (IOCP) | **1.29-1.35** | - | 1.29-1.35 | - |

*Opt-in `--chonk-fast` (verified **0.0056 KLD** on NemoChonk) accelerates PCIe-bound 12 to 24 GB cards (RTX 3060 **52.59** Cold / **58.58** Warm / 46.61 Edit; RTX 3090 **110.70** Warm / **101.28** Edit; RTX 4090 **132.21** Warm), whereas default unpruned routing is faster on PCIe 5.0 16 GB and 32 to 96 GB cards where VRAM hit rates reach 96.6 to 98.7%. On v2.4.0, NemoChonk-95B on RTX 3090 ran 90.62 Cold (3.99x vs 22.74 `-ot`) and 101.45 Warm by default (93.04 Cold with `CHONK_HY4_FUSED_OPS=1`).*<br>*Cold and Warm use geometric means over 3 and 2 unseen prompts respectively, excluding prefill. Compare within each GPU row.*<br>
*`-ot` baseline uses the same build with `LLAMA_MOE_CACHE_IN_GRAPH=0`, untuned CPU expert offload (`-ot "ffn_.*_exps=CPU"`), and no draft; chonk rows include `DFly2.1` / `MTP-2` speculative decoding and unpruned routing. Hy4.1-flash and NemoChonk had zero measured direct NVMe traffic. [Benchmark guide](docs/BENCHMARKS.md).*

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/charts_v2/card_v24_cold_speedups_dark.png"><img src="docs/charts_v2/card_v24_cold_speedups_light.png" width="1200" alt="chonk.cpp v2.4 cold decode speedups vs untuned CPU expert offload across RTX 3090, RTX 4090, RTX 5090, and RTX 6000 Ada"></picture>

## Multi-User Serving & Live Race

Stop the single-request server. Restart NemoChonk without the draft for 32 slots of 512 tokens each.

```bash
chonk -m NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf -c 16384 -np 32
```

With 32 concurrent requests, aggregate throughput reached **431.8 tok/s** on RTX 3090 and **443.8 tok/s** on RTX 4090 in v2.0. RTX 5090 reached **812.0 tok/s** in v2.1.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/charts_v2/card4_multiuser_scaling_dark.png"><img src="docs/charts_v2/card4_multiuser_scaling_light.png" width="1200" alt="Concurrent batch throughput"></picture>

<details><summary>Watch eight coding agents race on one RTX 5090 and run the examples</summary>

Linux RTX 5090 | Q8_0-MXFP4 | 8 agents | 6.9s parallel vs 16.2s serial | 2.33x faster | 261.7 tok/s | 8/8 PASS on both runs.

![Serial and parallel runs of the same eight Python tasks](docs/visuals_v2/chonk_v2_5090_8agent_race_readme.gif)

- [Generate and test eight modules](examples/chonk_swarm_demo.py)
- [Pick a solution by running tests](examples/chonk_best_of_n.py)
- [Browse all examples](examples/), including parallel Git diff review

Each script accepts `--mock-server` for a CPU dry run. Run generated code in a disposable environment without secrets.

</details>

<details><summary>More benchmarks: v2.0 5-GPU NemoChonk, PP32K prefill & Qwen4-35B-A3B</summary>

### NemoChonk-95B Q8_0-MXFP4 (v2.0)

In v2.0 (`2f2ac13`), Cold measures the first request on a running server. Warm repeats the same prompt immediately. Both exclude prefill. C32 includes prefill across 32 concurrent requests.

| GPU | Peak VRAM (MiB) | Cold (tok/s) | Warm (tok/s, repeat prompt) | C32 aggregate (tok/s) |
| - | - | - | - | - |
| RTX 3060 12 GB | 10,019 | 14.9 | 28.1 | N/A |
| RTX A4000 16 GB | 12,967 | 40.3 | 67.3 | N/A |
| RTX 3090 24 GB | 21,672 | 102.6 | **216.7** | **431.8** |
| RTX 4090 24 GB | 21,626 | 112.9 | **236.9** | **443.8** |
| RTX 5090 32 GB | 30,100 | 218.5 | **623.4** | **733.5** |

### NemoChonk PP32K prefill

| GPU | v2.1 (tok/s) | [v2.3-rc1 opt-in](docs/BENCHMARKS.md#v23-prefill-and-serving-update-rtx-5090--rtx-3090) (tok/s) |
| - | -: | -: |
| RTX 5090 | 12,809 (MXFP8 + overlap) | **14,212** (FP4) |
| RTX 3090 | 3,912 | **4,332** (BF16 GDP) |

On RTX 5090, MXFP8 averaged 0.000001 KLD on WikiText-2. Pure `Q8_0` reached 10,644 tok/s.

### Qwen4-35B-A3B (v2.0)

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/charts_v2/card1_qwen4_exact_3090_dark.png"><img src="docs/charts_v2/card1_qwen4_exact_3090_light.png" width="1200" alt="Fresh Qwen4 decode and a separate edit"></picture>

On a Windows RTX 3090, four new prompts averaged **195.7 tok/s** with the embedding table in host RAM. All five token hashes matched the quantized reference, including a separate edit.

Download [Unsloth shard 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf), the [host table](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/resolve/main/Qwen4-35B-A3B-engram-Q8_0.gguf_file) and the [draft](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/resolve/main/dflash2-Qwen4-35B-A3B-Q4_K_M.gguf). The table replaces shard 2. Keep the `.gguf_file` extension.

Put the patched `llama-server` on PATH and set both variables in your model folder.

- PowerShell: `$env:CHONK_QWEN4_HOST_PLE=1; $env:CHONK_DFLASH2_BELLMAN=1`
- Bash: `export CHONK_QWEN4_HOST_PLE=1 CHONK_DFLASH2_BELLMAN=1`

```text
llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple Qwen4-35B-A3B-engram-Q8_0.gguf_file -ot "per_layer_token_embd=CPU,token_embd.weight=CUDA0" -c 8192 -np 1 --spec-type draft-dflash2 --spec-draft-model dflash2-Qwen4-35B-A3B-Q4_K_M.gguf --spec-draft-sampling greedy --spec-draft-n-max 4 --temp 0
```

</details>

## Ecosystem Comparison

*Published figures across different hosts, packs, and prompts.*

| Engine | License | Format and backend | Workload | tok/s |
| - | - | - | - | - |
| **chonk.cpp v2.4.1** | MIT | GGUF, CUDA / Vulkan, Windows / Linux | Hy4.1-flash `IQ2_M-Q6p` + DFly2.1, 5090 cold | **101.13** default / **103.41** fused |
| llama.cpp `-ot` | MIT | GGUF, CPU expert offload | Hy4.1-flash `IQ2_M-Q6p`, 5090 cold | 17.53 untuned |
| [Strata v0.2.42](https://github.com/Niko1221/Strata/releases/tag/v0.2.42) | MIT | GGUF / `.strata`, single slot | NemoChonk `IQ3_S` DMTP-5, seeded 64K warm | 126.7 / 198.6 / 247.3 (3090 / 4090 / 5090) |
| [Valinor v1.1.0](https://github.com/chaples55/valinor-llm/releases/tag/v1.1.0) | MIT | GGUF, AMD ROCm/HIP only | Hy4.1-flash, 1 / 2 RX 7900 XT | 35.9 / 57.7 weighted |
| [Seppia v0.8.4](https://github.com/sfumato-ai/seppia/blob/v0.8.4/LICENSE) | BUSL-1.1 (`<$1M`) | Custom pack | Hy4.1-flash unlisted | - |

Valinor's dual-GPU run reached 77.5 tok/s on JSON and 96.7 tok/s on agentic tasks. Strata lists no Hy4.1-flash result.

## Quality & Fidelity

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/charts_v2/card3_quality_and_vram_envelope_dark.png"><img src="docs/charts_v2/card3_quality_and_vram_envelope_light.png" width="1200" alt="Drop-in llama.cpp accuracy, kernel parity and hosted GGUF scores"></picture>

Routing is unpruned by default. On NemoChonk `Q6_K-MXFP4`, chonk.cpp averaged **0.001809 KLD** against stock `llama.cpp` across 572 WikiText-2 chunks (PPL 6.6908 vs 6.6890).

V3sr's hosted NemoChonk and Qwen4 packs pass the [`<= 0.050` KLD gate](docs/BENCHMARKS.md#quantization-error) (0.00211 to 0.03045 for NemoChonk). [All ten 512-token code edits](docs/BENCHMARKS.md#w31-token-agreement) matched exactly. Approximate routing (`--chonk-fast`) is off by default; verified `NemoChonk-95B` (`IQ3_XXS`) measured **0.005647 KLD** (97.06% Top-1 across 32 WikiText-2 chunks), while unverified routers such as `Hy4.1-flash` fail closed unless explicitly opted in.

## FAQ, Architecture & Receipts

<details><summary>FAQ and troubleshooting</summary>

- **Slower on Windows?** Compare the same workload at `--temp 0` on both client and server. Higher temperatures can lower draft acceptance. Check PCIe speed under load, leave VRAM for WDDM and look for `-lm none` in `--print-cmd` to confirm `mmap` is off.
- **Wrong VRAM estimate?** `--dry-run` assumes 24 GB. Set `--vram-gib` to match your card.
- **Linux `SIGILL`?** Upgrade from v1.2.0 to v1.2.2 or later to avoid the GFNI requirement ([#6](https://github.com/V3sr/chonk.cpp/issues/6)). Use a [portable build](https://github.com/V3sr/chonk.cpp/pull/11) for AVX2, FMA, F16C and BMI2.
- **`pattern ^ses` warning?** The JSON Schema converter needs both anchors. Use `^ses.*$` to match one line starting with `ses`.

</details>
<details><summary>Architecture and expert transfers</summary>

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/visuals_v2/chonk_v24_arch_dark.svg"><img src="docs/visuals_v2/chonk_v24_arch_light.svg" alt="chonk.cpp v2.4 VRAM expert cache, dynamic HostTier, and lazy Engram architecture"></picture>

</details>
<details><summary>Implementation, source builds and receipts</summary>

- **Source.** [C++ and CUDA](csrc/) cover the expert cache, graph selector, GDP3 snapshots and greedy decode. Run the [host self-test](csrc/chonk_selftest.cpp) with a C++17 compiler, without weights or a GPU.
- **Patch.** Apply [patches/chonk-v2.4.patch](patches/chonk-v2.4.patch) to `llama.cpp` `80ca635e13fe0baadbb82861e5937b0400ce7ba2` to reproduce `5234e8a3778cffc64ef9724629a20f35d79430bd`.
- **Upstream.** The patch includes [sparse attention](https://github.com/ggml-org/llama.cpp/pull/35176), [GLM-5.4](https://github.com/ggml-org/llama.cpp/pull/35707) and DFlash-2 block controls (`--[no-]spec-draft-full-block`).
- **Linux build.** Run `bash scripts/build_linux_cuda.sh --v2.4 --portable` in the tagged checkout. See [benchmarks and Windows checks](docs/BENCHMARKS.md) and [archived receipts](docs/receipts/).

</details>

## Community & Commercial

- Share your GPU, quant and tok/s or request a model in [GitHub Discussions](https://github.com/V3sr/chonk.cpp/discussions).
- Follow new releases with `Watch -> Custom -> Releases`.
- For on-prem inference, workstation builds or custom CUDA kernels, contact <andy@v3sr.ca>.

### Contributors

Thanks to [thereisnotime](https://github.com/thereisnotime) ([#1](https://github.com/V3sr/chonk.cpp/pull/1), [#2](https://github.com/V3sr/chonk.cpp/pull/2), [#3](https://github.com/V3sr/chonk.cpp/issues/3), [#4](https://github.com/V3sr/chonk.cpp/pull/4)), [endursa](https://github.com/endursa) ([#5](https://github.com/V3sr/chonk.cpp/issues/5)), [lesterppo](https://github.com/lesterppo) ([#6](https://github.com/V3sr/chonk.cpp/issues/6), [#11](https://github.com/V3sr/chonk.cpp/pull/11)), [SampleGHUsername](https://github.com/SampleGHUsername) ([#8](https://github.com/V3sr/chonk.cpp/issues/8), [#9](https://github.com/V3sr/chonk.cpp/issues/9)), [Mechazawa](https://github.com/Mechazawa) ([#10](https://github.com/V3sr/chonk.cpp/pull/10)), [jaw2ay](https://github.com/jaw2ay) ([#12](https://github.com/V3sr/chonk.cpp/issues/12)), [nqzssss](https://github.com/nqzssss) ([#13](https://github.com/V3sr/chonk.cpp/pull/13)), [carteakey](https://github.com/carteakey) ([#14](https://github.com/V3sr/chonk.cpp/pull/14), [#15](https://github.com/V3sr/chonk.cpp/pull/15), [#16](https://github.com/V3sr/chonk.cpp/pull/16)), [ppgsew](https://github.com/ppgsew) ([#17](https://github.com/V3sr/chonk.cpp/issues/17)), and [vadimbz](https://github.com/vadimbz) ([#18](https://github.com/V3sr/chonk.cpp/discussions/18)).

[MIT](LICENSE) | Built on [llama.cpp](https://github.com/ggml-org/llama.cpp) by the ggml authors. [NemoChonk weights](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md) (c) 2026 Mistral | [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B) Apache-2.0.
