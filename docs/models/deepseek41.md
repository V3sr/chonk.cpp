# DeepSeek-V4.1-Flash

[Model catalog](README.md)

The current source launcher supports DeepSeek-V4.1-Flash-1214 text inference on Linux and Windows. The v2.5.1 installer predates this alias. From a source checkout, substitute `python chonk_launch.py` for `chonk` and pass `--bin-dir` if needed.

```bash
chonk run deepseek41 --dry-run
chonk run deepseek41
```

The preview works offline. Add `--json` for the paths, pinned URLs, byte counts and SHA-256 digests. The second command downloads and verifies the files before starting the server. Run it again to resume an interrupted download. Choose a folder outside the install directory with `--models-dir`. Avoid commas because the engine treats them as separators in `--ple`.

`deepseekv41`, `deepseek41flash`, `deepseekv41flash` and `V3sr/DeepSeek-V4.1-Flash-1214-chonk-GGUF` select the same pack. Both `:IQ2_XS` and `:IQ2_XS-Q6p` select the only available backbone. The pack includes no vision projector.

**Storage and memory**

| Selection | Bytes | GiB |
| --- | ---: | ---: |
| Four backbone shards | 175,242,373,792 | 163.21 |
| Required disk-backed Engram | 208,902,736,768 | 194.56 |
| Text total | 384,145,110,560 | 357.76 |
| Optional DSpark Q4_K_M | 8,153,296,032 | 7.59 |
| Text with DSpark | 392,298,406,592 | 365.36 |

Keep **1 GiB free in addition** to the remaining download. Totals use exact bytes before rounding. Drafting is off by default. To opt in, run `chonk run deepseek41 --force-draft`. This adds the pinned DSpark file with `-md` and `--spec-type draft-dspark`.

The engine finds the other three shards from the first shard passed to `-m`. It reads the separate Engram on demand with `--ple FILE -lm mmap --lazy-mode on`. Keep all five files available. Disabling mmap prevents lazy reads. Even when experts fit in memory, Engram pages can still come from disk. See the [Linux guide](../LINUX.md) for NVMe and memory mapping options.

The planner includes a provisional 32 GiB host allowance. It does not count the entire Engram as resident RAM or VRAM. Speed, minimum RAM, minimum VRAM and mean KLD are unmeasured for this pack.

**Pinned files**

[Hub revision `9fb192567de47aa12c0325b98b49d44901d41903`](https://huggingface.co/V3sr/DeepSeek-V4.1-Flash-1214-chonk-GGUF/tree/9fb192567de47aa12c0325b98b49d44901d41903)

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `DeepSeek-V4.1-Flash-1214-IQ2_XS-Q6p-00001-of-00004.gguf` | 43,873,019,456 | `6ed8a8fd765b475dd26b9d970046cba9b508237a43de5b28d40c597c1e0261ee` |
| `DeepSeek-V4.1-Flash-1214-IQ2_XS-Q6p-00002-of-00004.gguf` | 43,738,638,688 | `8685f61bb9d07416c3daaecdaa5fed8f49f98c92076b3bf24cb3fa99459e1c4a` |
| `DeepSeek-V4.1-Flash-1214-IQ2_XS-Q6p-00003-of-00004.gguf` | 44,970,688,288 | `ac7a5411697405a033972c845d489c8fcc302c018b00b2907acdfb8e9934081e` |
| `DeepSeek-V4.1-Flash-1214-IQ2_XS-Q6p-00004-of-00004.gguf` | 42,660,027,360 | `f9445f20cde9e2d56280fa1daf2ea75e3a3d26ed8c5574f829734792b884c0f9` |
| `DeepSeek-V4.1-Flash-1214-engram-Q8_0.gguf` | 208,902,736,768 | `a74221a41a6b48e4e474c3c414f2faaa2afdbd68e023a257803bd0b3e76d940c` |
| `DeepSeek-V4.1-Flash-1214-DSpark-Q4_K_M.gguf` | 8,153,296,032 | `9c58fa97d7659ae01d073c628a41d735b5785fba330bc3bd1fd59a351369369b` |
