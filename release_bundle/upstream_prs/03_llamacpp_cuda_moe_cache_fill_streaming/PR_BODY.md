## Overview

Scan the copy list in `cache_fill` one warp at a time. A negative entry can precede a valid copy, so checking just the first entry would skip some misses.

- After `ggml_cuda_pdl_sync`, use `__ballot_sync` and `__ffs` to find the first copy. Return if the list has none.
- Use `__ldcs` for 16-byte aligned `uint4` loads. Keep the byte copy for unaligned data and tails.
- Remove the `prefetch.global.L1` loop over the slot lists in `cache_assign`.

## Additional information

<details>
<summary>CUDA compiler output</summary>

An earlier build with the same copy loop and additional launch tuning used 40 registers per thread for `cache_fill` on sm_86 and 120 on sm_120a. Neither build spilled registers.

The standalone change still needs a cache correctness test and a timing comparison.

</details>

## Requirements

- [ ] I have read and agree with the [contributing guidelines](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md)
- [ ] I checked the diff for unrelated changes and consistency with the surrounding code.
- AI usage disclosure: YES. AI helped refactor the kernels, inspect compiler output and draft this description.

_Written with Codex_
