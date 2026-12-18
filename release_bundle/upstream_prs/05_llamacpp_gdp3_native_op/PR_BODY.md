## Overview

Add `GGML_OP_GATED_DELTA_PRODUCT` for NemoChonk. The current graph expands each token into three steps and pads 64 value columns to 128 to fit a square state.

- Use one decay, three delta updates and one read per token in `build_gdp`. Keep the value tensor's update and token strides separate.
- Add CPU and CUDA implementations, reuse `handle_gated_delta_net` for split placement and bump `RPC_PROTO_PATCH_VERSION` to 1.
- Add 19 evaluation cases and performance cases in `tests/test-backend-ops.cpp`.

## Additional information

`LLAMA_NEMOCHONK_GDP3` defaults to the padded graph. Set it to `1` to use the rectangular op with the existing square allocation or to `compact` to allocate 128 by 64 values per head. The native graph requires F32 state, `cparams.n_rs_seq == 0` and replay off. Compact mode aborts if those conditions fail.

<details>
<summary>RTX 3090 operator tests on 80ca635e, before rebase</summary>

```sh
test-backend-ops test -o GATED_DELTA_PRODUCT -b CUDA0 -j 1
```

| CUDA build | Cases passed | Maximum NMSE |
| --- | ---: | ---: |
| Fast math on | 19/19 | 6.55e-10 |
| Fast math off | 19/19 | 6.56e-11 |

A one-token graph with 32 mixers and 24 heads per mixer allocated 48 MiB of F32 state per sequence with square storage and 24 MiB with compact storage. These tests used synthetic inputs.

</details>

## Requirements

- [ ] I have read and agree with the [contributing guidelines](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md)
- [ ] I checked the diff for unrelated changes and consistency with the surrounding code.
- AI usage disclosure: YES. AI helped implement the CPU and CUDA kernels, write the tests and draft this description.

_Written with Codex_
