## Overview

Move the MoE cache lookup ahead of the mixer in `build_trunk`. The router and latent projection both read `shortcut`, so the cache can start fetching the selected experts before the mixer runs.

- Enable this order by setting `LLAMA_NEMOCHONK_MOE_PREFETCH` to `1` when `can_prefetch` allows an in-graph lookup. Keep the existing order by default and for random routing.
- Call `after_lookup` in `build_moe_ffn` during graph construction. Build the mixer and shared FFN there, before the routed experts consume the cache slots.

## Additional information

<details>
<summary>NemoChonk Nano on an RTX 3090, earlier graph</summary>

An earlier build on 80ca635e moved the lookup before the mixer but still built the shared FFN after the routed experts. It also used compact recurrent state and cache instrumentation.

With Q8_0 trunk weights and MXFP4 experts, all six 256-token greedy runs produced the same output hash. Three used prefetch and three did not.

The revised shared FFN order still needs a separate comparison.

</details>

## Requirements

- [ ] I have read and agree with the [contributing guidelines](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md)
- [ ] I checked the diff for unrelated changes and consistency with the surrounding code.
- AI usage disclosure: YES. AI helped change graph construction, write the benchmark scripts and draft this description.

_Written with Codex_
