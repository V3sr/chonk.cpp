# chonk.cpp prebuilt releases

Use the [quickstart](../README.md#quickstart) to install the v2.5.1 binaries. You need 64-bit Python 3.10+, an x86-64 CPU with AVX2, FMA, F16C and BMI2, and a compatible GPU driver. Vulkan also needs a loader.

## Installation and upgrades

1. Download the Bash or PowerShell installer from the release tag.
2. Run the installer with the same version pinned. It selects CUDA or Vulkan, downloads the matching archive and checks its SHA-256 against `SHA256SUMS.txt` before extraction. A missing, ambiguous or mismatched checksum stops installation.

The installers preserve unmanaged files. They back up managed files during replacement and attempt to restore them if an upgrade fails. Keep model downloads outside the install directory.

After installing the `chonk` command, the installers print the next steps. Run `chonk doctor` to check your setup and `chonk run nemochonk` to download the model and start the server.

## Manual verification

For a manual install, download the archive for your OS and backend from the [v2.5.1 release](https://github.com/V3sr/chonk.cpp/releases/tag/v2.5.1). Verify it in the download directory before extracting it.

```bash
curl -fLO https://github.com/V3sr/chonk.cpp/releases/download/v2.5.1/SHA256SUMS.txt &&
sha256sum --check --ignore-missing SHA256SUMS.txt
```

On Windows, set `$archive` to the exact filename you downloaded.

```powershell
$archive = 'chonk-v2.5.1-windows-x64-cuda.zip'
Invoke-WebRequest https://github.com/V3sr/chonk.cpp/releases/download/v2.5.1/SHA256SUMS.txt -UseBasicParsing -OutFile SHA256SUMS.txt -ErrorAction Stop
$pattern = '^([0-9a-fA-F]{64})\s+\*?' + [regex]::Escape($archive) + '$'
$expected = @(foreach ($line in (Get-Content -LiteralPath SHA256SUMS.txt -ErrorAction Stop)) {
    if ($line -cmatch $pattern) { $Matches[1] }
})
if ($expected.Count -ne 1) { throw "Expected exactly one SHA-256 for $archive" }
$actual = (Get-FileHash -LiteralPath $archive -Algorithm SHA256 -ErrorAction Stop).Hash
if ($actual -ne $expected[0]) { throw "SHA-256 mismatch for $archive" }
"Verified $archive"
```

Keep models outside the install directory. From the extracted archive root, run the launcher with `--bin-dir bin`. It defaults to CUDA. For a Vulkan archive, pass `--backend vulkan` as shown in this Linux example.

```bash
python3 chonk_launch.py --bin-dir bin --backend vulkan -m ~/models/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf --preset auto
```

Check the [model catalog](models/README.md) for separate weight checksums. See [release history](releases.md) for changes between builds.

## Release archives

The [release workflow](../.github/workflows/release-binaries.yml) builds four archives. Each includes `llama-server`, `llama-cli`, `llama-perplexity`, the Python launcher, licenses and `BUNDLE_INFO.txt`. Linux archives also include `run_chonk.sh`.

| Backend | Linux tar.gz | Windows zip | Runtime |
| - | - | - | - |
| CUDA | `linux-x64-cuda` | `windows-x64-cuda` | Bundled CUDA 12.8 runtime and cuBLAS libraries. NCCL disabled. |
| Vulkan | `linux-x64-vulkan` | `windows-x64-vulkan` | System Vulkan driver and loader. The launcher sets `LLAMA_NEMOCHONK_GDP3=0`. |

CUDA release builds target `75;80;86;89;120a-real` and enable `CHONK_SM120A_MXFP4_TC` for Blackwell. See the [Linux build guide](LINUX.md) for source builds.

## Engine provenance

Check `BUNDLE_INFO.txt` for the engine commit and patch SHA-256 of a specific archive.

The current v2.6 source builds apply [`patches/chonk-v2.4.patch`](../patches/chonk-v2.4.patch) to `llama.cpp` base `5090ef2882aa8c665218b633b840ef48afd186c0`. The patch comes from engine commit `a0020c81bcf9bfc9b04fbdb607c7129ffc205318` (v2.5.1 used `10175ab6`, v2.5.0 used `315052d5`) and includes the [sparse attention backport](https://github.com/ggml-org/llama.cpp/pull/35176).
