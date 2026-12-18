## Overview

Retain the last `n_slots` token states in `ggml_gated_delta_product_ext`. The single final state cannot restore an earlier token when the decoder rejects part of a draft.

- Write the retained states newest first on CPU and CUDA. Keep `ggml_gated_delta_product` as the one-slot wrapper.
- In `build_gdp`, copy the final state and up to `cparams.n_rs_seq` earlier states per sequence. Keep the rollback limit at zero for noncompact NemoChonk and warn when clamping a request.
- Add 16 multi-slot cases in `tests/test-backend-ops.cpp` for F32 and BF16 inputs with one or two sequences.

## Additional information

This depends on the rectangular gated delta product op. It also removes the explicit `cparams.rs_replay` check from the native path.

<details>
<summary>CPU snapshot checks before rebase</summary>

In an earlier build, 12 CPU cases compared the outputs and retained states byte for byte against repeated one-token calls. They covered strided values and a nine-token input with four retained states.

The new backend cases cover all states for two, three and four tokens and the last four states for 17 tokens. CUDA rollback and draft rejection still need verification on this stack.

</details>

## Requirements

- [ ] I have read and agree with the [contributing guidelines](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md)
- [ ] I checked the diff for unrelated changes and consistency with the surrounding code.
- AI usage disclosure: YES. AI helped implement snapshot retention, extend the tests and draft this description.

_Written with Codex_
