# Building and running chonk.cpp on Linux

You need git, CMake 3.21+, a C++ compiler and the CUDA toolkit (12.4 or newer, 12.8 or newer for Blackwell). The NVIDIA driver must be installed to run, not to build.

## Build

```bash
./scripts/build_linux_cuda.sh
```

The script:

1. Fetches llama.cpp at the pinned base commit (`80ca635e13fe0baadbb82861e5937b0400ce7ba2`) into `llama_src/` and checks the SHA.
2. Applies `release_bundle/chonk-v1.1.patch`. Re-running is safe: an already applied patch is skipped.
3. Builds `llama-server`, `llama-cli` and `llama-perplexity` for the compute capability `nvidia-smi` reports (for example `86` on an RTX 3090).

Options:

| Flag | Effect |
| --- | --- |
| `--cuda-archs all` | Build the release arch set `75;86;89;120a-real` |
| `--cuda-archs "86;89"` | Build an explicit CMake arch list |
| `--v2` | Also apply `patches/chonk-v2-broadening.patch` |
| `--no-fetch` | Build an existing `--src` tree as-is |
| `--vulkan` | Build the Vulkan backend instead of CUDA |
| `--dry-run` | Print the steps without running them |

Building inside a container or on a CI runner without a driver works too. The script detects the missing `libcuda.so.1` and links with `-Wl,--allow-shlib-undefined`, the same as llama.cpp's CUDA container build.

## Run

Download the [Q8_0-MXFP4 target and MTP-2 draft](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF), then:

```bash
./scripts/run_chonk.sh \
  --model ~/models/nemochonk-nano/q8_trunk_mxfp4/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf \
  --draft ~/models/nemochonk-nano/mtp_quant/mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf
```

The server listens on `127.0.0.1:8080`. `run_chonk.sh` picks up `llama_src/build/bin` by default; pass `--bin-dir` for another location.

The MoE experts (46,512 MiB for Q8_0-MXFP4) are pinned in system RAM, so 64 GB of RAM is the practical minimum. Close large applications before starting; with 64 GB the server leaves about 9 GiB free.

## Measured on Linux

One RTX 3090 (driver 580.196.07), 64 GB RAM, CUDA 12.8.1, Q8_0-MXFP4 with MTP-2, launcher defaults (16K context, 24GB tier). Median of three runs, 128 tokens out, prompt caching off, needle at 50% depth.

| Input tokens | Prefill tok/s | Decode tok/s | Needle |
| -: | -: | -: | --- |
| 4,355 | 1,264.90 | 101.90 | pass |
| 14,675 | 1,614.06 | 102.99 | pass |

The model is a reasoning model: with a 128 token cap the passphrase showed up in `reasoning_content`, and a separate 768 token run returned it as the final answer.
