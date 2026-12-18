## Overview

Avoid narrowing keys in the 4-head, 128-wide `lightning_indexer_kernel_tile`. Rounding to `half2` can reverse two scores or turn a finite key into infinity before the mask adds negative infinity.

- Keep 64 keys per block for `GGML_TYPE_F16` and `GGML_TYPE_F8_E4M3`. Use 32 keys and `float2` for the other key types to keep the same shared memory size.
- In `build_indexer_mask`, assert that the indexer and attention caches agree on `n_kv`. Use the smaller of `n_kv` and `hparams.indexer_top_k` for both the dense path check and `ggml_top_k`.

## Additional information

<details>
<summary>RTX 3090 regression test on 80ca635e, before rebase</summary>

The test compared the original build with a build that also included the rectangular delta product op. It called `ggml_lightning_indexer` directly with 8 tokens, 4 heads, 128 components and 8,448 F32 keys.

Set the first head's weight to 1 and its query to (1, 1). Set the first component of keys 0 through 2046 to 2. Use the keys below and mask key 8193 with negative infinity. All other inputs are zero.

| Key | First two components | Original score | Patched score |
| --- | --- | ---: | ---: |
| 8191 | 1 + 2^-12, 0 | 1 | 1.000244140625 |
| 8192 | 1, 2^-13 | 1.0001220703125 | 1.0001220703125 |
| 8193 | 65536, 0 | NaN | -inf |

This tests the scores only. It does not exercise the model's cache assertion.

</details>

## Requirements

- [ ] I have read and agree with the [contributing guidelines](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md)
- [ ] I checked the diff for unrelated changes and consistency with the surrounding code.
- AI usage disclosure: YES. AI helped analyze the kernel, write the regression test and draft this description.

_Written with Codex_
