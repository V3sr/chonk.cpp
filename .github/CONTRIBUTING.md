# Contributing to chonk.cpp

For a crash or wrong output, open a [bug report](https://github.com/V3sr/chonk.cpp/issues/new?template=bug_report.yml). For measured results, use the [benchmark form](https://github.com/V3sr/chonk.cpp/issues/new?template=benchmark_report.yml). Report security issues [privately](SECURITY.md).

## Start with a reproducer

Give the smallest public input that shows the problem. Include the release tag or commit, exact command and relevant log lines. Replace personal paths, credentials and private prompts before sharing.

## Test the change

For launcher changes, add a regression case under [tests](../tests/) and run the launcher tests from the repository root with Python 3 and pytest.

```bash
python -m pytest -q tests/test_launcher.py
```

For a Linux CUDA change, follow the [build guide](../docs/LINUX.md). Include the upstream revision and patch order. Say which operating systems, drivers and GPUs you actually tested. Label CPU-only checks and list any skipped tests.

## Measure performance

Compare both commits on the same host with identical weights, prompts, sampler, context, concurrency and cache state. Retain failed trials. Report cold and warm timings separately. State the aggregation method and include individual samples.

For exact-output claims, hash the same representation on each build and give the number of matches over all comparisons. Report any first differing token. If routing or sampling changes, describe the quality check and its result.

## Open a pull request

Keep each pull request focused on one change. Explain the observed problem, what changed and how a reviewer can repeat the check. Link the issue and include before and after results where relevant. Leave weights, build products and private logs out of the diff.
