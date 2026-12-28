# Choose a model

The [v2.5.0 installers](../../README.md#quickstart) include `chonk run ling33` and the [engine selector](../architecture/engine-routing.md). See the [model table](../../README.md#supported-models) for download links.

| Run with `chonk run` | Catalog quant | Files and setup |
| - | - | - |
| `nemochonk` | `Q8_0-MXFP4` | [95B, Compact, MTP and vision](nemochonk.md) |
| `hy41flash` | `IQ2_M` | [Paired shards and DFly2.1](hy41flash.md) |
| `qwen4` | `Q5_K_M-F16p` | [Shard 1, host table and vision](qwen4.md) |
| `glm54` | `IQ2_XS` | [754B and optional DFlash2](glm54.md) |
| `nemo422b` | `IQ2_M` | [Flash 422B](nemo422b.md) |
| `ling33` | `IQ2_XS` | [14 shards and optional DSpark](ling33.md) |
| `deepseek41` | `IQ2_XS-Q6p` | [Flash 1214 text, four shards, mapped Engram and optional DSpark](deepseek41.md) |
| `glm47flash` | `Q8_0-BF16p` | [GLM-4.7-Flash](glm47flash.md) |
| `ornith15` | `Q4_K_M-Q8p` | [Ornith-1.5](ornith15.md) |
| `cascade3` | `Q5_1-F16p` | [Cascade-3](cascade3.md) |

For local files, see [GLM-5.3-Flash](glm53flash.md) and [other MoE presets](other-moe.md). These page names are not download aliases.

## Plan the download

The DeepSeek alias requires the current source launcher. Drafting is off by default. It downloads 357.76 GiB for text or 365.36 GiB with `--force-draft`. Keep another 1 GiB free for either plan. The [pinned manifest](deepseek41.md) lists each file and SHA-256.

Use `chonk serve MODEL.gguf` for a local model or `chonk -hf OWNER/REPO:QUANT` to download one. A dash in a checksum column means no verified hash is listed.

Use `chonk run nemochonk --dry-run` to preview a plan offline. The launcher may estimate file names and sizes until it can read the repository listing. CUDA runs can select a different pack for Ling, GLM-5.4 and Flash 422B based on memory and available shards. Specify `:QUANT` to reproduce a pack, for example `chonk run glm54:IQ2_XS`.

For a source checkout on Linux, replace `chonk` with `python3 chonk_launch.py --bin-dir llama_src/build/bin`. Store the weights outside the install directory. Compare the SHA-256 of each file with its row before using a manual download.

## Drafts and memory

Drafting supports up to 16 slots (`-np 16`). Above that, the launcher skips automatic drafts and rejects explicit ones. On cards with 24 GB or less, it also skips automatic drafts for large MoEs quantized at 4 bits or more. Use `--force-draft` to override the VRAM guard or `-md FILE` to supply your own draft.

Ling, GLM-5.4 and Flash 422B start without a draft. For vision, supply a matching projector and leave drafting off. Check [memory mapping and NVMe](../LINUX.md#less-ram-than-the-model) if the weights exceed free RAM. See [troubleshooting](../troubleshooting.md) and [benchmark recipes](../benchmarks/README.md) before comparing speeds.
