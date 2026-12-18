## Overview

Make `argmax_f32` prefer the first maximum, as the greedy sampler does. The current shuffle order can select a later column when two values tie.

- In both `ggml_cuda_shfl_xor` reductions, choose the smaller valid column on equal values.
- Treat a NaN in column zero as `INFINITY` during the reduction. This keeps column zero selected even if a later value is positive infinity.

The change affects every caller of the CUDA kernel. The CPU argmax operator is unchanged.

## Additional information

<details>
<summary>Reduction checks and CUDA compilation</summary>

A CPU simulation of the two reductions matched greedy selection in 12/12 cases at widths 32,768 and 262,144. These included equal maxima at columns 1 and 1024, all negative infinities and a leading NaN.

The sm_86 build used 16 registers per thread and 256 bytes of shared memory with no spills. The edge cases still need a CUDA run.

</details>

## Requirements

- [ ] I have read and agree with the [contributing guidelines](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md)
- [ ] I checked the diff for unrelated changes and consistency with the surrounding code.
- AI usage disclosure: YES. AI helped check the reduction against greedy sampling and draft this description.

_Written with Codex_
