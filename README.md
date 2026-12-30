<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/V3sr/chonk.cpp/main/docs/visuals_v2/chonk_v24_hero_dark.png">
    <img src="https://raw.githubusercontent.com/V3sr/chonk.cpp/main/docs/visuals_v2/chonk_v24_hero_light.png" alt="chonk.cpp: sparse MoE inference on one NVIDIA GPU" width="100%">
  </picture>
</p>

<a name="chonkcpp"></a>Run 95B to 560B MoE models on one GPU with RAM or NVMe offload.

[Quickstart](#quickstart) | [Models](#models) | [Clients](#clients) | [v2.6.0 highlights](#v260-highlights) | [Source builds](#source-builds) | [Docs](#docs) | [Releases](https://github.com/V3sr/chonk.cpp/releases)

## GPUs & Speed

| Model | RAM (GiB) | RTX 3090 (Cold / Warm) | RTX 5090 (Cold / Warm) |
| :-- | --: | --: | --: |
| [NemoChonk 95B](docs/benchmarks/nemochonk.md)<br>IQ3_XXS, MTP-2 | 33.8 | **85.9 / 105.1** | **195.1 / 258.7** |
| [Hy4.1-flash 220B](docs/benchmarks/hy41flash.md)<br>IQ2_M-Q6p, DFly2.1 Q4_K_M | 48.4 / 48.3 | **41.8 / 45.8** | **103.2 / 105.7** |
| [Ling-3.3-flash 560B (RAM)](docs/benchmarks/ling33.md)<br>IQ2_XS-Q6p, No draft | 150.2 / 150.3 | **13.3 / 14.3** | **33.0 / 32.2** |
| [Ling-3.3-flash 560B (SSD)](docs/benchmarks/ling33.md)<br>IQ2_XS-Q6p, Opt-in spill | 53.6 | **6.43 / 6.14** | **15.34 / 15.14** |

Cold / Warm decode in tok/s (RAM follows GPU order). v2.4.1 (3-prompt / 2-prompt geometric means): Nemo on both GPUs, Hy on 3090. v2.5.0 (single-request 300 tok, engine `23727490`; 3090 Ling RAM from earlier build `1fba03fb`): Hy and Ling on PCIe 5.0 x16 RTX 5090, Ling SSD on 3090 (real 62.7 GiB 64 GB PC; zero-override default 5.83 / 5.60 at 35.8 GiB) and 5090 (capped to 53.6 GiB RSS on a 251 GiB host, 13.7 GB/s SSD reads). Same-box PCIe 5.0 5090 Hy4.1 vs mainline `llama.cpp --moe-cache-mib` (no draft, 68.45 cold): 71.57 chonk no draft, 103.23 chonk + DFly2.1 (1.51x). `llama.cpp 5090ef28` does not load this Ling GGUF; Ling KLD vs BF16 is not measured yet. [Full benchmarks & methodology](docs/benchmarks/README.md).

## v2.6.0 Highlights

- Fixed the v2.5.0 and v2.5.1 startup crash in `chonk run nemochonk` ([#28](https://github.com/V3sr/chonk.cpp/issues/28)).
- `chonk run deepseek41` starts [DeepSeek-V4.1-Flash-1214](docs/models/deepseek41.md) with on-demand reads from the `Q8_0` Engram table (`--ple --lazy-mode on`).
- Opt in to RAM reuse during sparse NVMe prefill with `CHONK_PREFILL_TIER_SPARSE=1`.
- MoE cache telemetry skips empty reports ([#7](https://github.com/V3sr/chonk.cpp/issues/7)). The [OpenCode guide](docs/CLIENTS.md#opencode) covers Jinja errors caused by out-of-order messages ([#26](https://github.com/V3sr/chonk.cpp/issues/26)).

[v2.6.0 release](https://github.com/V3sr/chonk.cpp/releases/tag/v2.6.0) | [Release notes](docs/releases.md) | [Ling 560B and Hy4.1 220B cold/warm results](#gpus--speed)

## Quickstart

[Verify the download](docs/V2_RELEASE_ROADMAP.md#manual-verification) | On WSL2, update the Windows GPU driver only.

**Windows (PowerShell)**

```powershell
Invoke-WebRequest https://raw.githubusercontent.com/V3sr/chonk.cpp/v2.6.0/scripts/install.ps1 -UseBasicParsing -OutFile install.ps1 -ErrorAction Stop
powershell -NoProfile -ExecutionPolicy Bypass -File install.ps1 -Version v2.6.0
```

**Linux (Bash)**

```bash
curl -fLO https://raw.githubusercontent.com/V3sr/chonk.cpp/v2.6.0/scripts/install.sh &&
bash install.sh --version v2.6.0
```

```bash
chonk doctor
chonk run nemochonk --dry-run
chonk run nemochonk
```

The first `chonk run nemochonk` downloads ~51.5 GiB. In another terminal, run `curl.exe -i http://localhost:8080/health` (Windows) or `curl -i http://localhost:8080/health` (Linux).

### Local GGUFs

```bash
chonk -m model.gguf --preset auto
```

<a name="supported-models"></a>

## Models

| Model | Command | Weights |
| :-- | :-- | :-- |
| [Ling-3.3-flash 560B][ling] | `chonk run ling33` | [IQ2_XS-Q6p][ling-gguf] + [optional DSpark][ling-dspark] |
| [NemoChonk 95B][nemo] | `chonk run nemochonk` | [Q8_0-MXFP4][nemo-gguf] |
| [Hy4.1-flash 220B][hy] | `chonk run hy41flash` | [IQ2_M-Q6p][hy-gguf] |
| [NemoChonk Flash 422B][flash] | `chonk run nemo422b` | [IQ2_M][flash-gguf] |
| [GLM-5.4][glm] | `chonk run glm54` | [IQ2_XS][glm-gguf] |

[GLM-5.3-Flash](docs/models/glm53flash.md) | [GLM-4.7-Flash](docs/models/glm47flash.md) | [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | [Qwen4](docs/models/qwen4.md) | [Ornith-1.5](docs/models/ornith15.md) | [Cascade-3](docs/models/cascade3.md)

## Clients

```bash
chonk connect claude-code
chonk connect cursor
chonk connect openclaw
```

[OpenAI-compatible API](docs/CLIENTS.md) at `http://127.0.0.1:8080/v1`

## Docs

- [Model guides](docs/models/README.md) | [Architecture](docs/architecture/README.md) | [Examples](examples/README.md) | [Troubleshooting](docs/troubleshooting.md)
- <a name="faq-architecture--receipts"></a>[Benchmarks](docs/BENCHMARKS.md) | <a name="multi-user-serving--live-race"></a>[Serving](docs/benchmarks/serving.md) | <a name="quality--fidelity"></a>[Quality](docs/benchmarks/quality.md) | [Receipts](docs/receipts/)
- <a name="hy41-flash-220b"></a>[Hy4.1](docs/benchmarks/hy41flash.md#hy41-flash-220b) | <a name="nemochonk-95b-and-glm-54-754b"></a>[NemoChonk & GLM](docs/benchmarks/nemochonk.md#nemochonk-95b-and-glm-54-754b) | <a name="nemochonk-95b-q8_0-mxfp4-v20"></a>[Q8_0](docs/benchmarks/nemochonk.md#nemochonk-95b-q8_0-mxfp4-v20) | <a name="nemochonk-pp32k-prefill"></a>[PP32K](docs/benchmarks/nemochonk.md#nemochonk-pp32k-prefill) | <a name="qwen4-35b-a3b-v20"></a>[Qwen4](docs/benchmarks/qwen4.md#qwen4-35b-a3b-v20)
- <a name="release-history"></a>[Release notes](docs/releases.md) | <a name="whats-new-in-v260"></a>[v2.6.0](docs/releases.md#whats-new-in-v260) | <a name="whats-new-in-v251"></a>[v2.5.1](docs/releases.md#whats-new-in-v251) | <a name="whats-new-in-v250"></a>[v2.5.0](docs/releases.md#whats-new-in-v250) | <a name="whats-new-in-v242"></a>[v2.4.2](docs/releases.md#whats-new-in-v242) | <a name="v241"></a>[v2.4.1](docs/releases.md#v241) | <a name="v240"></a>[v2.4.0](docs/releases.md#v240) | <a name="v23"></a>[v2.3](docs/releases.md#v23) | <a name="v22"></a>[v2.2](docs/releases.md#v22) | <a name="v21"></a>[v2.1](docs/releases.md#v21)

### Source builds

Apply [patches/chonk-v2.4.patch](patches/chonk-v2.4.patch) to `llama.cpp` base `5090ef2882aa8c665218b633b840ef48afd186c0` for engine `2e9fb79bf96e03f8165e766d5e9847c5136d8627`.

[Linux build guide](docs/LINUX.md) | [Build scripts](scripts/README.md)

## Community

<a name="community--commercial"></a>[Issues](https://github.com/V3sr/chonk.cpp/issues) | [Discussions](https://github.com/V3sr/chonk.cpp/discussions) | [Commercial inquiries][contact]

Built on [llama.cpp](https://github.com/ggml-org/llama.cpp). <a name="contributors"></a>[Contributors](docs/contributors.md) | [MIT license](LICENSE)

[contact]: mailto:andy@v3sr.ca
[ling]: docs/models/ling33.md
[nemo]: docs/models/nemochonk.md
[hy]: docs/models/hy41flash.md
[flash]: docs/models/nemo422b.md
[glm]: docs/models/glm54.md
[ling-gguf]: https://huggingface.co/V3sr/Ling-3.3-flash-chonk-GGUF
[ling-dspark]: https://huggingface.co/V3sr/Ling-3.3-flash-dspark-chonk-GGUF
[nemo-gguf]: https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF
[hy-gguf]: https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF
[flash-gguf]: https://huggingface.co/V3sr/NemoChonk-Flash-422B-A24B-chonk-GGUF
[glm-gguf]: https://huggingface.co/V3sr/GLM-5.4-chonk-GGUF
