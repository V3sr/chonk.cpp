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
| `--v1.2`, `--v2` | Also apply `patches/chonk-v2-broadening.patch` and `patches/chonk-v2-sniper-strikes.patch` |
| `--v2.0` | Apply `patches/chonk-v2.0.patch`, then `patches/nemochonk-sparse-fattn.patch` (the ggml-org/llama.cpp#35176 backport) |
| `--no-fetch` | Build an existing `--src` tree as-is |
| `--vulkan` | Build the Vulkan backend instead of CUDA |
| `--bundle-cuda-libs` | Copy cudart, cuBLAS and NCCL next to the binaries, for hosts with only the driver |
| `--dry-run` | Print the steps without running them |

Building inside a container or on a CI runner without a driver works too. The script detects the missing `libcuda.so.1` and links with `-Wl,--allow-shlib-undefined`, the same as llama.cpp's CUDA container build.

The binaries are relocatable. Like the release builds they use an `$ORIGIN` RPATH, so you can copy or move `llama_src/build/bin` anywhere and `llama-server` still finds `libllama*.so` and `libggml*.so` next to it.

## Build in a container

`scripts/Containerfile.linux-cuda` pins the toolchain (CUDA 12.8.1 on Ubuntu 24.04 with CMake, Ninja, git and Python). The image holds no source: you mount the checkout at `/src` and the build lands in `llama_src/build/bin` on the host, same as a native build.

```bash
podman build -t localhost/chonk-linux-build:cuda12.8 -f scripts/Containerfile.linux-cuda .
podman run --rm -v "$PWD":/src:Z localhost/chonk-linux-build:cuda12.8 --cuda-archs 86
```

The container always runs with `--bundle-cuda-libs`, so the CUDA runtime from the image (about 1 GB, mostly cuBLASLt) is copied into `llama_src/build/bin` and the host needs nothing but the NVIDIA driver.

Arguments after the image name go to `build_linux_cuda.sh`, so `--v2`, `--v2.0`, `--vulkan` (needs the Vulkan SDK, not in this image) and the rest work as above. Without GPU passthrough there is no `nvidia-smi` in the container, so pass `--cuda-archs` for your card (`86` for a 3090, `89` for a 4090, `120a-real` for a 5090). Leave it out and you get the full release set `75;86;89;120a-real`, which works everywhere but takes longer to build.

Docker works the same way: replace `podman` with `docker`, drop the `:Z` and add `--user "$(id -u):$(id -g)"` so the build output isn't owned by root.

The image also has pytest, so the CPU test suite runs in it:

```bash
podman run --rm -v "$PWD":/src:Z --entrypoint python3 localhost/chonk-linux-build:cuda12.8 -m pytest -p no:cacheprovider tests/
```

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
