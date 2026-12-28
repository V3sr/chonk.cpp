# Building and running chonk.cpp on Linux

For [prebuilt binaries](../README.md#quickstart), skip the build steps. To build from source, install Git, CMake 3.21+ and a C++ compiler. The launcher needs 64-bit Python 3.10+.

- For CUDA, use toolkit 12.4+ or 12.8+ for Blackwell, including the full release architecture set. You need the NVIDIA driver to run the binaries.
- For Vulkan, install the Vulkan SDK and use `--vulkan`. At runtime you need the loader and a compatible GPU driver.

## Build

```bash
bash scripts/build_linux_cuda.sh --v2.4 --portable
```

This checkout fetches `llama.cpp` base `5090ef2882aa8c665218b633b840ef48afd186c0` into `llama_src/`, checks the commit and applies [`patches/chonk-v2.4.patch`](../patches/chonk-v2.4.patch). The script skips an already applied patch. If the tree contains a different patch or base, use `--src` with a fresh directory.

The script builds `llama-server`, `llama-cli` and `llama-perplexity` in `llama_src/build/bin`. Keep the shared libraries with the binaries. The `$ORIGIN` RPATH lets the executables find them there.

| Flag | Effect |
| --- | --- |
| `--src DIR`, `--build-dir DIR` | Choose the source and build directories. The build directory defaults to `<src>/build`. |
| `--cuda-archs auto` | Use the compute capabilities reported by `nvidia-smi`. Fall back to the release set if detection fails. |
| `--cuda-archs all` | Build the release set `75;80;86;89;120a-real`. |
| `--cuda-archs "86;89"` | Pass an explicit architecture list to CMake. Use `120a-real` for Blackwell FP4 on an RTX 5090. |
| `--v2.4`, `--v2.3`, `--low-ram` | Compatibility flags. Fetched builds already use the v2.4 patch. With `--no-fetch`, these enable chonk's CMake settings without applying a patch. |
| `--v1.2`, `--v2`, `--v2.0`, `--v2.1`, `--v2.2` | Deprecated aliases for `--v2.4`. They print a warning. |
| `--no-fetch` | Use the existing source as-is. Skip cloning, the SHA check and patching. |
| `--vulkan` | Build Vulkan instead of CUDA. |
| `--portable` | Disable native CPU tuning. The x86-64 baseline requires AVX2, FMA, F16C and BMI2. |
| `--bundle-cuda-libs` | Copy CUDA runtime dependencies into `bin/`. Ignored for Vulkan. |
| `--dry-run` | Print build steps without running the build. |

Without `--portable`, the compiler can use CPU instructions unavailable on other machines. A binary built this way may exit with `SIGILL` on another CPU.

CUDA release builds disable NCCL. The bundling step uses `ldd` on `libggml-cuda.so` and copies the resolved cudart, cuBLAS and cuBLASLt libraries it finds. It copies NCCL only if linked and resolved. If none of these libraries resolve, bundling fails.

On build hosts without `libcuda.so.1`, the script uses `-Wl,--allow-shlib-undefined` to defer driver symbol resolution until runtime.

## Build in a container

`scripts/Containerfile.linux-cuda` pins the toolchain (CUDA 12.8.1 on Ubuntu 24.04 with CMake, Ninja, git and Python). Mount your checkout at `/src` to write the build to `llama_src/build/bin` on the host.

```bash
podman build -t localhost/chonk-linux-build:cuda12.8 -f scripts/Containerfile.linux-cuda .
podman run --rm -v "$PWD":/src:Z localhost/chonk-linux-build:cuda12.8 --cuda-archs 86
```

The image's entrypoint passes `--bundle-cuda-libs`. It includes the CUDA toolkit but lacks the Vulkan SDK. Without GPU detection, specify your architecture to avoid compiling the full release set. Use `86` for an RTX 3090, `89` for a 4090 or `120a-real` for a 5090. Add `--portable` if the target CPU differs from the build host.

For Docker, replace `podman` with `docker`, drop `:Z` and add `--user "$(id -u):$(id -g)"` to `docker run` so the build output belongs to you.

Run the CPU tests in the container with the following command. Windows-only PowerShell 5.1 tests skip on Linux.

```bash
podman run --rm -v "$PWD":/src:Z --entrypoint python3 localhost/chonk-linux-build:cuda12.8 -m pytest -p no:cacheprovider tests/
```

## Run

Download the [Q8_0-MXFP4 target and MTP-2 draft](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF). Adjust the paths below to match your model directory.

```bash
./scripts/run_chonk.sh \
  --model ~/models/nemochonk-nano/q8_trunk_mxfp4/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf \
  --draft ~/models/nemochonk-nano/mtp_quant/mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf
```

The server listens on `127.0.0.1:8080`. For the source build above, `run_chonk.sh` finds `llama_src/build/bin`. Pass `--bin-dir` for another location. For a Vulkan build, add `--backend vulkan`.

For this 95B `Q8_0-MXFP4` example, 64 GB of system RAM is a practical minimum for the default full-RAM load (`-lm none`). The experts alone occupy 46,512 MiB of pinned RAM. That minimum does not apply to `--disk-stream` or direct NVMe decode.

## Less RAM than the model

The CUDA MoE cache supports two explicit low-RAM modes. Choose one. The launcher rejects both flags together.

| Launcher flag | Use it when | What runs |
| --- | --- | --- |
| `--pin-experts` | Only the experts fit in RAM | Lookup and fill inside the GPU graph |
| `--disk-stream` | The experts do not fit in RAM | Host lookup per layer, experts read from disk on demand |

```bash
./scripts/run_chonk.sh --pin-experts --cache-mib 7000 --model ...
./scripts/run_chonk.sh --disk-stream --cache-mib 4000 --model ...
```

Both modes map the model file (`-lm mmap`). `--pin-experts` checks free RAM against the size of the expert tensors in the GGUF header. `--disk-stream` skips the RAM check. If the launcher would keep all weights in VRAM, use `--force-cmoe` to enable the expert cache before selecting either mode.

### `--pin-experts`

The loader copies the MoE expert tensors into pinned host memory and leaves all other CPU-side weights mapped. Large lookup tables, for example the per-layer token embeddings of Qwen4-35B-A3B (10.7 GiB at Q4_K_M), stay on disk and in the page cache.

The in-graph lookup needs experts that the GPU can read at their host address. Registering a read-only file mapping in place (`cudaHostRegister` with `cudaHostRegisterReadOnly`) does that on some systems. It fails with "operation not supported" where the device attribute `cudaDevAttrHostRegisterReadOnlySupported` is 0, seen with the NVIDIA open kernel module 620.85. Copying the experts into pinned memory avoids that dependency, but still requires enough free RAM.

### `--disk-stream`

Decode and small batches use the page cache. On Linux, `madvise(MADV_WILLNEED)` asks the kernel to read missing experts ahead of the upload. Batches that need more than three quarters of a layer's experts use direct I/O to avoid displacing recently used pages.

Disk streaming disables in-graph lookup, router-ahead prefetch and single-sweep prefill because they need pinned experts. Streaming prefill is also off while direct I/O is active.

Start without a draft. Verifying draft tokens can require extra expert uploads even if the server rejects those tokens. The draft also takes VRAM away from the expert cache. The launcher warns when you combine `--disk-stream` and `--draft`.

### GLM-5.4, DeepSeek-V4.1-Flash and large MoE models

In v2.5.0, run `chonk run ling33` for Ling-3.3-flash text inference (`bailingmoe3`). Add `--force-draft` for DSpark. See the [Ling recipe](models/ling33.md) and [supported models](models/README.md) for pack sizes and checksums.

With the current source launcher, preview DeepSeek-V4.1-Flash-1214 offline with `python3 chonk_launch.py run deepseek41 --dry-run`. Remove `--dry-run` to fetch the [pinned text pack](models/deepseek41.md). Allow 357.76 GiB for the files plus 1 GiB free. With `--force-draft`, allow 365.36 GiB plus the same reserve.

The four backbone shards occupy 163.21 GiB. The launcher passes the first to `-m` and the separate 194.56 GiB Engram to `--ple` with `-lm mmap --lazy-mode on`. Keep the files on fast local storage in a path without commas. Engram reads can still hit disk when the experts fit in RAM. The 32 GiB host allowance is provisional. Speed and minimum RAM are unmeasured.

The launcher also recognizes GLM-5.4 (`glm-loop`), GLM-5.3-Flash (`glm5-next`), NemoChonk-Flash-422B, DeepSeek-V4.1-Flash (`deepseek41`), MiniMax-M3, Kimi-K3.1, Step-3.5 and Mistral-Large-4.

For large MoEs on CUDA, the launcher uses the expert cache unless the GGUF layout shows that the model fits in VRAM. With automatic memory selection, it maps the file (`-lm auto`) above 0.75x free RAM and enables direct NVMe reads for missing experts above 1.2x free RAM. Hy4.1-flash excludes the lazily mapped Engram shard from its pinned-memory calculation.

HostTier caches experts in system RAM. When a large MoE spills to NVMe with direct I/O and the CUDA expert cache, `chonk run` sets four defaults unless you use `--pin-experts`.

| Environment default | Effect |
| --- | --- |
| `CHONK_HOST_RESERVATIONS=1` | Reserve host memory for the cache. |
| `CHONK_TIER_ENGINE=1` | Manage expert placement across memory tiers. |
| `CHONK_PREFILL_TIER=1` | Use the cache during prompt prefill. |
| `CHONK_HOST_PAGEABLE_EXPAND=1` | Use pageable RAM when the pinned allocation falls short. |

Set any variable to `0` in the environment to turn it off. Disabling reservations also skips automatic pageable expansion. `CHONK_FAST_STARTUP=1` skips both the prefill and pageable expansion defaults. Explicit settings take precedence. Use `--moe-cache-host-mib 0` to disable HostTier entirely.

The engine can also select HostTier automatically above 1.2x free RAM. Disabling direct I/O or reserving the loop-carry cache suppresses that selection.

CPK4 fast-open checks the header and index with SHA-256 and spot-checks 64 B samples per expert shard. On untrusted storage, set `CHONK_EXPERT_PACK_VERIFY_STARTUP=1` to verify the full pack against the source shards at startup and `CHONK_EXPERT_PACK_VERIFY_READS=1` to check each packed read. To verify the full payload offline, run `python3 scripts/pack_cpk4.py verify -m SHARD*.gguf -o PACK.cpk4` with the original shards.

GLM-5.4 maps the model even if file size or free RAM is unknown. On CUDA cards up to 24 GB, a single slot defaults to `-c 4096 -ub 512`. Use `-c` for a larger context. The launcher adds `--swa-full` when using a draft. See [GLM-5.4 measurements and limits](BENCHMARKS.md#day-1-glm-54-and-deepseek-v41-flash-support).

| CUDA launcher option | Effect |
| --- | --- |
| `--moe-cache-host-mib N` | Set a HostTier budget in MiB. Use `0` to disable it or omit the option for automatic sizing. Only raw `llama-server` accepts `auto`. |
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

With a 128-token cap the passphrase appeared in `reasoning_content`. A separate 768-token run returned it in the final answer.
