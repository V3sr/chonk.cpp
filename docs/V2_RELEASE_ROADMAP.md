# chonk.cpp v2.1 Prebuilt Release Architecture

chonk.cpp ships prebuilt binaries and 1-line installers alongside the cross-platform GPU tier launcher so users do not need to clone `llama.cpp`, apply patches, or compile CUDA manually.

## Release Artifacts

Each manual `workflow_dispatch` release build produces four self-contained archives from pinned `llama.cpp` base commit `80ca635e13fe0baadbb82861e5937b0400ce7ba2` with [`patches/chonk-v2.1.patch`](../patches/chonk-v2.1.patch) (engine commit `364cd0dc9b9a047ce090eb26b98297d3c966882d`), verified against `SHA256SUMS.txt` and bound to the engine commit and the patch SHA-256 in `BUNDLE_INFO.txt`:

- `linux-x64-cuda`: Portable x86-64 AVX2/FMA Ubuntu binaries (`llama-server`, `llama-cli`, `llama-perplexity`) for `sm_75;sm_80;sm_86;sm_89;sm_120a-real` (`-DCHONK_SM120A_MXFP4_TC=ON`, NCCL disabled), bundled CUDA 12.8 shared runtime libs, `chonk_launch.py`, `scripts/run_chonk.sh`, `LICENSE`, and `LICENSE-llama.cpp.txt`.
- `windows-x64-cuda`: Portable x86-64 AVX2/FMA Windows binaries (`llama-server.exe`, `llama-cli.exe`, `llama-perplexity.exe`), CUDA 12.8 runtime DLLs, `chonk_launch.py`, `LICENSE`, and `LICENSE-llama.cpp.txt`.
- `linux-x64-vulkan`: Linux Vulkan binaries (`-DGGML_VULKAN=ON`) for AMD/Intel 12GB+ GPUs with `LLAMA_NEMOCHONK_GDP3=0`, `LICENSE`, and `LICENSE-llama.cpp.txt`.
- `windows-x64-vulkan`: Windows Vulkan binaries (`-DGGML_VULKAN=ON`) for AMD/Intel 12GB+ GPUs with `LLAMA_NEMOCHONK_GDP3=0`, `LICENSE`, and `LICENSE-llama.cpp.txt`.

## Engine Patch

- Every build applies one file, `patches/chonk-v2.1.patch`, directly onto pinned `llama.cpp` `80ca635e13fe0baadbb82861e5937b0400ce7ba2`. It replaces the earlier v1.x and v2.0.x patch stack.
- The patch includes a backport of the open upstream sparse attention PR [ggml-org/llama.cpp#35176](https://github.com/ggml-org/llama.cpp/pull/35176).
- Apply it with `git apply --whitespace=nowarn`. Two files in the patch end with a blank line, which `--whitespace=error` rejects.

## 1-Line Public Installers

- Linux: `curl -fsSL https://raw.githubusercontent.com/V3sr/chonk.cpp/main/scripts/install.sh | bash`
- Windows: `irm https://raw.githubusercontent.com/V3sr/chonk.cpp/main/scripts/install.ps1 | iex`

Both installers verify `SHA256SUMS.txt` fail-closed before extraction, stage upgrades atomically with backup/rollback, auto-detect NVIDIA CUDA vs Vulkan, install the `chonk` CLI shim, and print the 1-line `chonk --model ...` command.
