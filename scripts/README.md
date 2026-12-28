# Script index

Run scripts from the repository root. Check the [release tag and engine pins](../docs/V2_RELEASE_ROADMAP.md#engine-provenance) before mixing a launcher and a server.

## Install and build

- [PowerShell](install.ps1) and [Bash](install.sh) install a release archive. Use the [pinned commands](../README.md#quickstart).
- [Linux CUDA builder](build_linux_cuda.sh), [container recipe](Containerfile.linux-cuda) and [Linux runner](run_chonk.sh) follow the [Linux guide](../docs/LINUX.md).
- [Linux ISA check](verify_linux_bundle_isa.py) and [Windows DLL check](verify_windows_bundle_dlls.py) validate release bundles.

## Measure and inspect

- [run_v26_silicon_suite.py](run_v26_silicon_suite.py) previews the S1-S5 plan by default. Follow the [v2.6 silicon verification runbook](../docs/SILICON_VERIFICATION_V26.md) for live `GET /chonk_stats` capture and S3/S4 server overrides.
- Review callers of `chonk_agent_bench.py`, `generate_v2_cards.py`, `chonk_mutants.py` and `chonk_ship_gate.py`. Keep all four scripts.
- [Agent benchmark](chonk_agent_bench.py), [paired comparisons](chonk_aba_harness.py) and [KLD gate](chonk_kld_gate.py) cover different parts of the [measurement protocol](../docs/benchmarks/methodology.md).
- [GLM trace analysis](analyze_glm54_trace.py) reads route traces and can produce an expert set. [Trace simulation](moe_trace_sim.py) models cache behavior offline.
- [Chart generator](generate_v2_cards.py) produces benchmark cards. See the [published summaries](../docs/benchmarks/README.md) for build labels.

## Validate changes

- [Patch checks](check_chonk_delta.py) use the [delta manifest](chonk_delta.json). [Seam checks](check_v30_seams.py) inspect the patch layout.
- [Schema lint](lint_gguf_schema.py) checks GGUF metadata. [CPK4 packing](pack_cpk4.py) handles pack creation.
- [Mutation tests](chonk_mutants.py), [four-flow regression gate](v241_4flow_regression_gate.py) and [ship gate](chonk_ship_gate.py) complement the [test suite](../tests/).

[Documentation](../docs/README.md) | [Contribution guide](../.github/CONTRIBUTING.md)
