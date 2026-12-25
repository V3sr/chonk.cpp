# Building and running chonk.cpp on Linux

You need git, CMake 3.21+, a C++ compiler and the CUDA toolkit (12.4 or newer, 12.8 or newer for Blackwell). The NVIDIA driver must be installed to run, not to build.

## Build

```bash
./scripts/build_linux_cuda.sh
```

The script:

1. Fetches llama.cpp at the pinned base commit (`5090ef2882aa8c665218b633b840ef48afd186c0`) into `llama_src/` and checks the SHA.
2. Applies [`patches/chonk-v2.4.patch`](../patches/chonk-v2.4.patch), which contains the whole chonk engine. Re-running is safe: an already applied patch is skipped. A source tree patched by an older chonk.cpp release is rejected, so delete `llama_src` once when you upgrade.
3. Builds `llama-server`, `llama-cli` and `llama-perplexity` for the compute capability `nvidia-smi` reports (for example `86` on an RTX 3090).

Options:

| Flag | Effect |
| --- | --- |
| `--cuda-archs all` | Build the release arch set `75;80;86;89;120a-real` |
| `--cuda-archs "86;89"` | Build an explicit CMake arch list |
| `--v1.2`, `--v2`, `--v2.0`, `--v2.1`, `--v2.2` | Deprecated. Same as `--v2.3`, with a warning |
| `--v2.3`, `--low-ram` | Accepted, but not needed. Every build already uses the v2.3 engine |
| `--no-fetch` | Build an existing `--src` tree as-is |
| `--vulkan` | Build the Vulkan backend instead of CUDA |
| `--portable` | Build portable x86-64 AVX2/FMA binaries (`-DGGML_NATIVE=OFF`, no host-only GFNI/AVX-512) |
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

Arguments after the image name go to `build_linux_cuda.sh`, so `--portable`, `--vulkan` (needs the Vulkan SDK, not in this image) and the rest work as above. Without GPU passthrough there is no `nvidia-smi` in the container, so pass `--cuda-archs` for your card (`86` for a 3090, `89` for a 4090, `120a-real` for a 5090). Leave it out and you get the full release set `75;80;86;89;120a-real`, which works everywhere but takes longer to build.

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

## Less RAM than the model

The default launch reads the whole model into RAM. A host with less RAM has two other modes. Both need the CUDA backend and a v2.1 or newer engine. The engine patch contains the support, so the prebuilt binaries work and no extra build flag is needed. Older engines ignore both settings. Pass one of the two flags: the launcher rejects both together.

| Launcher flag | Use it when | What runs |
| --- | --- | --- |
| `--pin-experts` | The experts fit in RAM, the whole file does not | Fast path: lookup and fill inside the GPU graph |
| `--disk-stream` | The experts do not fit in RAM | Host lookup per layer, experts read from disk on demand |

```bash
./scripts/run_chonk.sh --pin-experts --cache-mib 7000 --model ...
./scripts/run_chonk.sh --disk-stream --cache-mib 4000 --model ...
```

Both modes map the model file (`-lm mmap`). `--pin-experts` checks free RAM against the size of the expert tensors in the GGUF header. `--disk-stream` skips the RAM check. On the 96GB tier the experts live in VRAM, so both flags need `--force-cmoe` there.

### `--pin-experts`

The loader copies the MoE expert tensors into pinned host memory and leaves all other CPU-side weights mapped. Large lookup tables, for example the per-layer token embeddings of Qwen4-35B-A3B (10.7 GiB at Q4_K_M), stay on disk and in the page cache.

The in-graph lookup needs experts that the GPU can read at their host address. Registering a read-only file mapping in place (`cudaHostRegister` with `cudaHostRegisterReadOnly`) does that on some systems. It fails with "operation not supported" where the device attribute `cudaDevAttrHostRegisterReadOnlySupported` is 0, seen with the NVIDIA open kernel module 620.85. The copy into pinned memory works on every system, Windows included.

### `--disk-stream`

The server reads experts from disk in two ways:

- Decode and small batches read through the page cache, so the experts of the last tokens stay in RAM. Before a layer uploads its missing experts, the server asks the kernel to read them (`madvise(MADV_WILLNEED)`). The kernel reads them at full queue depth, and the upload does not wait on one page fault at a time.
- A batch that uses more than three quarters of the experts of a layer reads them with direct I/O. That is faster for bulk data and does not push the decode experts out of the page cache.

The in-graph lookup, the router-ahead prefetch and the v2.1 single-sweep prefill are off in this mode, because they need all experts in pinned RAM. Streaming prefill is also off while direct I/O is active.

On Windows the read hints use `PrefetchVirtualMemory` and bulk reads use unbuffered I/O. This mode was only measured on Linux, so the launcher prints a warning on Windows.

Run this mode without a draft model. Most of the decode time is the upload of missing experts to the GPU, at 6 to 7 GB/s on PCIe 3.0. Each draft token selects its own experts, and the server uploads the misses before it knows if the token is accepted. Without the draft, each pass uploads the experts of one token, and the VRAM of the draft goes to the MoE cache. The launcher prints a warning when `--disk-stream` and `--draft` come together.

### GLM-5.4, DeepSeek-V4.1-Flash and large MoE models

`chonk_launch.py` recognizes GLM-5.4 (`glm-loop`), GLM-5.3-Flash (`glm5-next`), NemoChonk-Flash-422B (`nemochonk`), DeepSeek-V4.1-Flash (`deepseek41`), MiniMax-M3 (`minimax-m3`), Kimi-K3.1 (`kimi-k31`), Step-3.5 (`step35`) and Mistral-Large-4 (`mistral-large4`) from the GGUF header and filename. They need the v2.3.0 engine or later. Speed benchmarks for these models are not published in v2.3.0 (GLM-5.4 benchmarks are held for `Q4` GGUFs and `v3.0.0`). See [support status and limits](BENCHMARKS.md#day-1-glm-54-and-deepseek-v41-flash-support).

- **Large >RAM MoEs (`--nvme-direct-decode auto`):** Uses the MoE cache unless GGUF layout metadata proves the model fits in VRAM. On CUDA, if the model is over 0.75x the free RAM, the file is mapped (`-lm auto`) instead of copied. Over 1.2x, missing experts are read with direct I/O during decode, in reads of up to 4 MiB.
- **GLM-5.4 (`glm-loop`):** Also defaults to `-c 4096 -ub 512` on GPUs up to 24 GB (pass a larger `-c` for coding agents such as Claude Code), maps the file when size or free RAM is unknown, and adds `--swa-full` with `--draft`.

| Option (CUDA, v2.3.0 engine) | Effect |
|---|---|
| `--nvme-direct-decode auto\|on\|off` | Direct I/O for missing experts during decode. `auto` follows the large-MoE rule above |
| `--nvme-threads N` | Reader threads for direct I/O, 1 to 32 |
| `--nvme-qd N` | Reads in flight on Windows, 1 to 64. The default is 16. Linux reads with threads instead |
| `--pin-budget-gib G` | Most host RAM to pin for experts with `-lm auto`. The engine still leaves 4 GiB free |
| `--expert-set PATH` | Fills the MoE cache at the start from a ranking of experts |
| `--route-trace PATH` | Records the selected experts for `scripts/analyze_glm54_trace.py`. Slower, so leave it off for speed benchmarks |
| `--suffix-patterns` | Extends MTP drafts with repeated patterns. Needs `--draft`, `-np 1` and `--temp 0` |

### Measurements

Contributed with PR #10, on the v1.2 engine unless a note says otherwise. RTX 3060 12 GB, 31 GiB RAM, i9-10900KF, NVMe at 3.4 GB/s, 8K context.

| Model and mode | Case | Result |
| --- | --- | --- |
| Qwen4-35B-A3B UD-Q4_K_M (32.8 GiB), `--pin-experts`, built-in MTP, 7.0 GiB MoE cache | Decode | 54 to 63 tok/s |
| Same, 5.0 GiB MoE cache, separate MTP file | Decode | 49 to 59 tok/s |
| Same model, `--disk-stream`, 3.0 GiB MoE cache | Decode | 29 to 36 tok/s |
| NemoChonk-Nano-95B Q8_0-MXFP4 (49.7 GiB), `--disk-stream`, no draft, 4.6 GiB MoE cache, 32K context, `-ub 512` | Decode, 400 tokens | 12.5 to 13.6 tok/s |
| Same, 4.0 to 4.6 GiB MoE cache | 45 LiveCodeBench v6 problems, 442,000 tokens | 13.3 tok/s median |
| Same model, MTP-2, 2.0 GiB MoE cache, 32K context, `-ub 2048` | Decode, 400 tokens, same prompts | 7.1 to 8.0 tok/s |
| Same model, MTP-2, 2.8 GiB MoE cache, 8K context | Decode, 64 tokens, cold page cache | 8.7 to 9.6 tok/s |
| Same | Decode, 64 tokens, warm page cache | 11.5 to 13.9 tok/s |
| Same model, MTP-2, `-b 2048 -ub 2048`, 2.4 GiB MoE cache | 4,742-token prompt from a cold start | 41 s, then 9.1 tok/s decode |
| Same model, MTP-2, `-b 4096 -ub 4096`, 2.0 GiB MoE cache | 4,742-token prompt from a cold start | 31 s, then 7.8 tok/s decode |
| NemoChonk without low-RAM support (`-lm auto`, MoE cache fit of 1,313 MiB, direct I/O) | Decode | 3.9 to 5.2 tok/s |

Notes:

- In disk-stream mode the MoE cache hit rate sets the speed. On the 95B model without a draft it was 62% at 3.4 GiB and 67% at 4.6 GiB. With MTP-2 and 2.0 GiB it was 43%.
- Keep the launcher default `LLAMA_MOE_CACHE_EVICT_POLICY=class_lru` in disk-stream mode. On the v2.0 engine with a 4.0 GiB cache the hit rate was 63% with `class_lru` and `class_lru_mult`, 62% with `s3fifo`, and 46% with `wtinylfu`.
- The measurements in the table are from the v1.2 engine. On the v2.0 engine the same host gave 9.7 to 12.5 tok/s in disk-stream mode with a 4.0 GiB cache. A 4.6 GiB cache does not load there with a 32K context.
- Leave VRAM for the desktop. A 4.6 GiB cache left under 400 MiB free on the 12 GB card, and a browser could not draw its windows.
- `--moe-cache-fit` can report "no room" on a 12 GB card when the desktop holds VRAM. Pass `--cache-mib`.
- In disk-stream mode, decode speed follows the disk when the page cache is cold. The same host gave 5.9 tok/s cold with the disk at 870 MB/s.
- Store the model without filesystem compression. On btrfs, use a directory with `chattr +C`.
- `scripts/moe_trace_sim.py` replays a `LLAMA_MOE_CACHE_TRACE` file through a VRAM tier and a RAM tier. It shows the disk load for a given amount of RAM before you try it. Record the trace by starting `llama-server` directly, because the launcher removes that variable.

## Measured on Linux

One RTX 3090 (driver 580.196.07), 64 GB RAM, CUDA 12.8.1, Q8_0-MXFP4 with MTP-2, launcher defaults (16K context, 24GB tier). Median of three runs, 128 tokens out, prompt caching off, needle at 50% depth.

| Input tokens | Prefill tok/s | Decode tok/s | Needle |
| -: | -: | -: | --- |
| 4,355 | 1,264.90 | 101.90 | pass |
| 14,675 | 1,614.06 | 102.99 | pass |

The model is a reasoning model: with a 128 token cap the passphrase showed up in `reasoning_content`, and a separate 768 token run returned it as the final answer.
