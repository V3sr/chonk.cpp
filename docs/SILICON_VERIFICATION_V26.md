# Hour-18 GPU verification for v2.6

## Before launch

Get explicit approval for live hourly, storage and inbound/outbound bandwidth rates, a hard dollar cap per box and a shutdown deadline.
Track charges and stop before the cap. Budget DeepSeek IQ2_XS Mean KLD separately. Run S1 first. Only a pass unlocks Wave 3.
Run S2 and S3 on the same box, then S4 and S5. Report **built**, **tested on CPU** and **measured on GPU** separately.

| Test | Box | Procedure | Pass or stop |
| --- | --- | --- | --- |
| S1 DeepSeek smoke | 24/32 GB GPU, 64 GB RAM, >=450 GB free NVMe | Run `chonk run deepseek41` from [source](models/deepseek41.md). Check Engram mapping and resident memory. | Coherent on 3 prompts, Engram outside RAM, no OOM and receipt saved. S1 measures no KLD. |
| S2 Prefill matrix | RTX 3090, 64 GB RAM, KC3000-class NVMe | Run A/B/A with `CHONK_PREFILL_TIER_SPARSE=0/1/0` at each `-ub` 512/2048/4096. Send 113/1024/4096 token prompts per arm. | Match greedy tokens, keep decode within noise and get >=10% faster prefill on prompt 2. Otherwise keep OFF. |
| S3 Expert trace | Same box as S2 | Set `LLAMA_MOE_PREFILL_TRACE=1`. Measure repeated experts across waves and turns and the last 4-token wave cost. | Reconcile both arms within 5% as below or stop. |
| S4 Attention profile | 24 GB+ GPU | Profile 8 and 16 concurrent agents on `qwen4`. | Require eligible attention >=1/11 at both loads or stop shared-prefix work. |
| S5 CUDA regression | RTX 3090 and RTX 5090 | Run A/B/A against v2.5.1 defaults on each GPU. | Require matching greedy tokens and speed within noise of v2.5.1 on both or hold the candidate. |

## Plan and capture

Preview offline with `python scripts/run_v26_silicon_suite.py --test all --dry-run` or replace `all` with S1 through S5.
After approval run one test per host at a time, e.g. `python scripts/run_v26_silicon_suite.py --test S2 --run --stats-dir snapshots --out S2.json 2>local.log`.
Create a fresh snapshots directory per test and GPU. In another terminal send prompts at temperature 0 with `--seed` (default 42, exported as `SILICON_SEED`).
Capture `GET /chonk_stats` before and after each prompt. **Before server shutdown**, save the final response under that arm's `stats_file`,
e.g. `curl -fsS http://127.0.0.1:8080/chonk_stats -o snapshots/S2-1.json`. Stop the server cleanly to advance. With `--stats-dir`, missing files fail the run.
The runner imports cumulative `phase_ledger.{prefill,decode}.{demand_direct_bytes,demand_host_bytes}` into flat `per_phase_bytes` keys.
Use snapshot differences for each prompt. Unavailable fields stay null, including host bytes on the pinned build.
Never use legacy `prefill_nvme_bytes` or `decode_nvme_bytes` for S2 short prompts. Non-bulk prefill reads can count as decode.

S3/S4 require local weights, a clean environment and verified memory headroom. The runner expands `{server}` from the `--print-cmd --json` plan
and applies overrides directly to the server. Custom `--chonk-cmd` launchers must support that format.

- S3 uses 516 uncached prompt tokens at `-ub 512`. Confirm a 512+4 split. At `LLAMA_MOE_CACHE_MAX_IN_GRAPH=8`, add the 516 minus 512-only
  residual only if startup logs `ubatches of up to N tokens look up and fill the cache within the graph` (N >= 4) with no `rows=4` wave.
  If startup logs `in-graph MoE cache/prefetch disabled`, compare plain wave `nvme_bytes` against `phase_ledger.prefill.demand_direct_bytes`.
  Repeat with `LLAMA_MOE_CACHE_MAX_IN_GRAPH=0` and `LLAMA_MOE_CACHE_IN_GRAPH=0` (zero limit alone falls back to 32); require a `rows=4` wave
  and compare the full sum without residual. Count `distinct` per layer and `gpu_hits`/`ram_hits` per tensor.
- S4 uses Q8_0 K/V, `--kv-unified` and `-np 8 -c 32768` or `-np 16 -c 65536` (4096 tokens per agent).
  Send concurrent completions with `cache_prompt=true` and >=2048 shared prefix tokens. Require slot logs confirming
  `copying the first` >=2048 tokens from another slot for physical KV sharing. In Nsight Systems (`nsys profile --stats=true`),
  restrict the GPU kernel summary to steady decode after all prefills. Divide eligible `flash_attn_ext*` time by all kernel time
  in that window. `LLAMA_CHONK_PROFILE=1` lacks attention timing. NemoChonk needs a separate path.

Match host, weights, quant, prompts, context and seed across A/B/A. Check drift between A runs. Split prefill and decode for
[Cold Novel, Warm Novel and Iterative Edit](benchmarks/methodology.md). Keep raw logs, profiles and client results local.
Check each arm's `engine_sha` against actual binaries. S5 uses `build/v2.5.1/bin` and `build/bin` (candidate pin or `--engine-sha`).
`--out` checkpoints after each arm. Failure stops execution. Review command paths before sharing. An executed receipt alone proves no GPU pass.
