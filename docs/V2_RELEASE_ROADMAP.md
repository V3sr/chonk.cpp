# chonk.cpp v2.0.0 Prebuilt Release Architecture

chonk.cpp ships prebuilt binaries and 1-line installers alongside the cross-platform GPU tier launcher so users do not need to clone `llama.cpp`, apply patches, or compile CUDA manually.

## Release Artifacts

Each manual `workflow_dispatch` release build produces four self-contained archives from pinned `llama.cpp` base commit `80ca635e13fe0baadbb82861e5937b0400ce7ba2` with consolidated `patches/chonk-v2.0.patch` (unified engine commit `2f2ac13f27b785c79689b4f5bd628d173b51230e`) followed by [`patches/nemochonk-sparse-fattn.patch`](../patches/nemochonk-sparse-fattn.patch) (backport of [ggml-org/llama.cpp#35176](https://github.com/ggml-org/llama.cpp/pull/35176)), verified against `SHA256SUMS.txt` and bound to the exact built commit SHA and patch SHA-256:

- `linux-x64-cuda`: Portable x86-64 AVX2/FMA Ubuntu binaries (`llama-server`, `llama-cli`, `llama-perplexity`) for `sm_75;sm_86;sm_89;sm_120a-real` (`-DCHONK_SM120A_MXFP4_TC=ON`, NCCL disabled), bundled CUDA 12.8 shared runtime libs, `chonk_launch.py`, `scripts/run_chonk.sh`, `LICENSE`, and `LICENSE-llama.cpp.txt`.
- `windows-x64-cuda`: Portable x86-64 AVX2/FMA Windows binaries (`llama-server.exe`, `llama-cli.exe`, `llama-perplexity.exe`), CUDA 12.8 runtime DLLs, `chonk_launch.py`, `LICENSE`, and `LICENSE-llama.cpp.txt`.
- `linux-x64-vulkan`: Linux Vulkan binaries (`-DGGML_VULKAN=ON`) for AMD/Intel 12GB+ GPUs with `LLAMA_NEMOCHONK_GDP3=0`, `LICENSE`, and `LICENSE-llama.cpp.txt`.
- `windows-x64-vulkan`: Windows Vulkan binaries (`-DGGML_VULKAN=ON`) for AMD/Intel 12GB+ GPUs with `LLAMA_NEMOCHONK_GDP3=0`, `LICENSE`, and `LICENSE-llama.cpp.txt`.

## Patch Mode

- Default `v2.0.0` builds (`use_v2_0_engine=true`) apply `patches/chonk-v2.0.patch` (engine `2f2ac13`) and then `patches/nemochonk-sparse-fattn.patch` directly onto pinned `llama.cpp` `80ca635e13fe0baadbb82861e5937b0400ce7ba2`. The second patch backports ggml-org/llama.cpp#35176 and has SHA-256 `3f0ad35bb9148786c13787897559a0ffa96b9cd20de8777c6e2b6277cc573fe0`.
- Setting `use_v2_0_engine=false` preserves the legacy `v1.1`/`v1.2` hotfix path (`release_bundle/chonk-v1.1.patch`, plus optional `patches/chonk-v2-broadening.patch` and `patches/chonk-v2-sniper-strikes.patch`). The sparse-attention backport is not applied on this path.

## 1-Line Public Installers

- Linux: `curl -fsSL https://raw.githubusercontent.com/V3sr/chonk.cpp/main/scripts/install.sh | bash`
- Windows: `irm https://raw.githubusercontent.com/V3sr/chonk.cpp/main/scripts/install.ps1 | iex`

Both installers verify `SHA256SUMS.txt` fail-closed before extraction, stage upgrades atomically with backup/rollback, auto-detect NVIDIA CUDA vs Vulkan, install the `chonk` CLI shim, and print the 1-line `chonk --model ...` command.
