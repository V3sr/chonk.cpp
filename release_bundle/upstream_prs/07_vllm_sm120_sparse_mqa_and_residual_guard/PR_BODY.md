## Summary

**Hold / Follow-up to open PR `vllm-project/vllm#75326` (currently OPEN at head `b4ba5f85324f7a54149b031723a347f2f3c0199f`, not yet merged to `main`).**

Enables SM12x (`sm_120` RTX PRO 6000 Blackwell and `sm_121` DGX Spark GB10) support for Mistral 5 NemoChonk in `vllm` on top of `#75326`:

1. `vllm/models/mistral/mistral_large5/nvidia/sparse_mqa.py`: widens `MistralSparseMQABackend.supports_compute_capability` from `capability.major in (9, 10)` to `(9, 10, 12)`. FlashMLA remains gated on `is_device_capability_family(100)`, so SM12x runs the Triton BF16/FP8 sparse MQA path.
2. `vllm/models/mistral/mistral_large5/nvidia/all_reduce_wide_residual.py`: changes `torch.cuda.get_device_capability()[0] < 10` to `not current_platform.is_device_capability_family(100)` so SM12x TP2+ falls back cleanly to standard all-reduce plus Triton wide-residual instead of probing SM100-only CuTe-DSL MNNVL fusion.

### Upstream State Update (Dec 18, 2026)

- In `#75326`, commit `228b28c432` ("Simplify Mistral 5 quantization to one config and a standard MXFP4 backend") deleted `mxfp4_routed_experts.py` and moved routed experts to the standard MXFP4 oracle (`vllm/model_executor/layers/fused_moe/oracle/mxfp4.py`), where `--moe-backend humming` already works on SM12x (preserving `MoEActivation.CLAMPED_RELU2_NO_MUL` with `activation_tanh_clamp_scale=16.0`). Therefore the two MoE hunks from the older Mistral fork patch (`mistral/Mistral5-NemoChonk-Preview@16916ca8`) are now obsolete on `#75326` HEAD.
- On Dec 18, 2026 (`02:51 UTC`), `@mgalexander` independently confirmed on `#75326` that `b4ba5f8532` runs `NemoChonk-Nano-95B-A7B-Preview` end-to-end on GB10 (`sm_121`) with this exact `sparse_mqa.py` one-liner and `--moe-backend humming`.
- Attribution: builds on earlier SM120/SM121 diagnostics from `@nkuhn-vmw`, `@Jucedik23`, and `@mgalexander` in `vllm-project/vllm#75326`.

### Verification & Hold Criteria

- Patch verified with `git apply --check`, `git apply --whitespace=error --check`, and Python `ast.parse` on live `#75326` files at `b4ba5f85324f7a54149b031723a347f2f3c0199f`.
- **Do not open against `vllm-project/vllm` `main` yet:** `vllm/models/mistral/mistral_large5/` does not exist on `main` (`bf26f0df`) until `#75326` merges. Wait for `#75326` to merge (checking whether `#75326` folds SM12x in first) and capture a live SM120 G4 smoke + Hopper logit parity receipt before opening.
- Note: the legacy 4-file patch in `release_bundle/pr3_vllm_sm120_humming_tanh16/` remains applicable only for the pinned `mistral/Mistral5-NemoChonk-Preview@16916ca8` fork used by the Colab G4 notebook.
