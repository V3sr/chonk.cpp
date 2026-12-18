# chonk.cpp v2 Prebuilt Release Roadmap

chonk.cpp v2 eliminates manual `llama.cpp` cloning, patching, and CUDA compilation for end users by shipping prebuilt binaries and 1-line installers alongside the cross-platform tier launcher.

## Release Artifacts

Each tagged release (`v*`) or manual `workflow_dispatch` builds four self-contained bundles from pinned `llama.cpp` commit `80ca635e13fe0baadbb82861e5937b0400ce7ba2`, verified against `SHA256SUMS.txt`:

- `linux-x64-cuda`: Ubuntu binaries (`llama-server`, `llama-cli`, `llama-perplexity`) for `sm_75;sm_86;sm_89;sm_120a-real`, shared runtime libs, `chonk_launch.py`, and `scripts/run_chonk.sh`.
- `windows-x64-cuda`: Windows binaries (`llama-server.exe`, `llama-cli.exe`, `llama-perplexity.exe`), CUDA 12.8 runtime DLLs, `chonk_launch.py`, and `release_bundle/run_nemochonk_3090_108tps.ps1`.
- `linux-x64-vulkan`: Linux Vulkan binaries (`-DGGML_VULKAN=ON`) for AMD/Intel 12GB+ GPUs with `LLAMA_NEMOCHONK_GDP3=0`.
- `windows-x64-vulkan`: Windows Vulkan binaries (`-DGGML_VULKAN=ON`) for AMD/Intel 12GB+ GPUs with `LLAMA_NEMOCHONK_GDP3=0`.

## Patch Mode Toggle

- `v1.*` tags build v1.1 hotfix binaries using `release_bundle/chonk-v1.1.patch`.
- `v2.*` tags and default `workflow_dispatch` runs (`apply_v2_broadening=true`) stack `patches/chonk-v2-broadening.patch` on top of v1.1 to enable generalized MoE prefetch (`LLAMA_CHONK_MOE_PREFETCH=1`) across NemoChonk, Qwen4/Qwen3.5-MoE/Qwen3-Next, DeepSeek-MoE, and Mixtral.

## 1-Line Public Installers

- Linux: `curl -fsSL https://raw.githubusercontent.com/V3sr/chonk.cpp/main/scripts/install.sh | bash`
- Windows: `irm https://raw.githubusercontent.com/V3sr/chonk.cpp/main/scripts/install.ps1 | iex`

Both installers fetch `SHA256SUMS.txt` first, verify the downloaded archive checksum fail-closed before extraction, auto-detect NVIDIA CUDA vs Vulkan, install the `chonk` CLI shim, and print the 1-line `chonk --model ...` command.
