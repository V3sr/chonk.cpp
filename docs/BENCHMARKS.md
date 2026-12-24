# chonk.cpp v2.3, v2.1 & v2.0 benchmarks

## v2.3.0 engine (`f1abcd2`, RTX 3090)

v2.3.0 ships engine commit `f1abcd2faf7bb445cf104796d40e75a8e8204f25`. The v2.3 tables in the next section were measured on `v2.3-rc1` and have not been rerun on this commit.

All runs in this section used one RTX 3090 24 GB on Windows 11 with 64 GB of RAM.

### What changed in the engine

The first v2.3 patch changed 137 upstream `llama.cpp` files. The new one changes 77 for our own code, plus 11 for the backport of upstream GLM-5.4 support ([ggml-org/llama.cpp#35707](https://github.com/ggml-org/llama.cpp/pull/35707) by Atomic Chat). It adds 126 new files. Our code now sits behind six seams: ExpertKey, VisitSchedule, ExpertStore, ExpertSet, DraftPolicy and HookShim.

### Prefill parity with the earlier v2.3 build

PP32K prompt tok/s on `NemoChonk-Nano-95B-A7B-Preview-Q4_K_M-MXFP4.gguf`. We started each server twice, in the order of the rows.

| Server start | Run 1 | Run 2 | Run 3 |
| - | - | - | - |
| Earlier v2.3, first start | 3,428.38 | 3,553.25 | 3,769.36 |
| `f1abcd2`, first start | 3,443.80 | 3,941.92 | 3,997.40 |
| Earlier v2.3, second start | 3,893.76 | 4,087.76 | 4,062.14 |
| `f1abcd2`, second start | 3,853.64 | 3,898.23 | 3,952.46 |

*Without run 1 of each start, the median is 3,947.19 for `f1abcd2` and 3,915.75 for the earlier build (+0.8%). The best single run is 2.2% lower on `f1abcd2` (3,997.40 against 4,087.76). Both gaps are smaller than the spread between runs, so this shows no regression and no gain. All 12 runs returned the same 8 tokens. Settings: `-ngl 99 -cmoe --moe-cache-mib 6144 -c 36864 -b 32768 -ub 2048 -lm none`, BF16 GDP and the full-prompt sweep.*

### One server for long prompts and drafts

NemoChonk with the MTP draft in one server, `-ub 4096`, `--spec-draft-n-max 2` and `--spec-rs-seq-max 31`. It adds `CHONK_SWEEP_UNIFIED=1 CHONK_PP_SINGLE_SWEEP_MTP=1 CHONK_SUFFIX_PATTERNS=1` to the BF16 sweep settings.

| Test | Run 1 (tok/s) | Run 2 (tok/s) | Drafts accepted | Same output as v2.3 |
| - | - | - | - | - |
| PP32K | 2,881.85 | 3,633.45 | n/a | Yes, both runs |
| JSON list, 192 tokens | 104.11 | 146.42 | 184/184, both runs | Yes, both runs |

*Run 1 is the first request of its kind after the server started. The JSON list repeats one simple pattern, so every draft was accepted. Expect less on normal text. This test ran on `222420f`, six commits before `f1abcd2`, and has not been repeated. `chonk_launch.py` does not set the first two variables, and it clears inherited `CHONK_SUFFIX_PATTERNS`, so set the first two yourself and pass `--suffix-patterns` when using the launcher.*

### GLM-5.4 754B from NVMe

GLM-5.4 runs layers 26 to 53 twice per token. The file is `GLM-5.4-Uncensored-GSQ-RCO-IQ1_M` in five parts, 185.00 GB, all with matching SHA-256. That is about three times the RAM of the test PC, so most experts come from the SSD. The GPU held 15,253 MiB of weights and a 5,093 MiB expert cache.

One 31-token prompt with 16 output tokens, one run per row:

| Expert reads | Pinned RAM (MiB) | Prompt (tok/s) | Decode (tok/s) | Read speed (GB/s) |
| - | - | - | - | - |
| Direct I/O, completion port, 16 in flight (default read settings) | 16,248 | 0.210 | **0.272** | **0.860** |
| Direct I/O, 16 reader threads | 16,248 | 0.168 | 0.271 | 0.597 |
| Direct I/O, completion port, 16 in flight + `--expert-set` | 16,248 | **0.280** | 0.175 | 0.807 |
| Direct I/O, completion port, 32 in flight | 14,904 | 0.209 | 0.127 | 0.633 |
| File mapping, no direct I/O | 16,248 | did not finish | did not finish | n/a |

- **Direct I/O against file mapping:** The default finished the request in 202.9 seconds. File mapping had not finished after 600 seconds, when the test stopped it. It never reported a decode speed, so we give no ratio.
- **Completion port against threads:** Reads were 44% faster and the prompt 25% faster. Decode was the same.
- **Expert ranking:** `--expert-set` made the prompt 33% faster and decode 36% slower, so it stays off by default.
- **Queue depth:** 16 reads in flight beat 32, and 16 is now the launcher default with direct decode (bare `llama-server` still defaults to 32). The run with 32 had 1,344 MiB less pinned RAM, and its read speed includes one extra request, so the comparison is not exact.
- **Output:** All four finished runs returned the same text.

**Loop trace:** A separate run recorded the experts of 128 tokens. In the looped layers, 52.09% of the experts picked in the second pass were also picked in the first pass for the same token (14,469 of 27,776). The cache hit rate was 18.2% outside the loop, 35.7% in the first pass and 49.0% in the second. That fits with the second pass reusing experts from the first, but we ran no control without the loop-aware cache. The three prompts of this run decoded at 0.136 to 0.160 tok/s with 32 reads in flight and 19,968 MiB pinned.

**The drive:** The test SSD is a Crucial P3 Plus 4 TB (`CT4000P3PSSD8`), a budget QLC drive without DRAM. It keeps its address table in a small buffer in host RAM. Scattered expert reads probably overflow that buffer, which would explain direct reads below 1 GB/s, but we did not measure it. We have not tested any other drive.

**Settings:** `-cmoe --moe-cache-fit -fitt 1536 -c 4096 -b 512 -ub 512 -np 1 -lm auto -ctk q8_0 -ctv q8_0`, with `CHONK_PIN_BUDGET_GIB=16` for the table. `CHONK_PIN_BUDGET_GIB=16` is not a launcher default (the launcher omits it so the engine defaults to half of host RAM minus 4 GiB), and `chonk_launch.py` leaves more VRAM free, so its expert cache is smaller than in these runs.

**DeepSeek-V4.1-Flash:** The engine and launcher support it (`deepseek41`). We have no speed results for it yet.

**Issue #9 is still open.** These short runs do not cover the long-session failure.

*The receipts and logs for this section are not in this repository.*

---

## v2.3 prefill and serving update (RTX 5090 & RTX 3090)

Engine commit `80cdf04eabbe6077debf7a4d00ac4fe74be75f92` (`v2.3-rc1`), NemoChonk-Nano-95B-A7B `Q8_0-MXFP4`. Every v2.3 kernel below is off by default in the engine. The v2.1 settings ran on the same v2.3 build with the new kernels off.

### RTX 5090 32 GB prefill (Linux, PCIe 5.0 x16, driver 595.91.07)

| Settings (same machine, 0 errors) | PP16K (tok/s) | PP32K (tok/s) | PP32K vs v2.1 | Expert time at PP32K (ms) | 16/16 Exact | PP32K KL | Swept KL, 3 windows |
| - | - | - | - | - | - | - | - |
| v2.1 exact `Q8_0` (reference) | 8,722.77 | 9,702.82 | n/a | 1,180.4 | reference | reference | reference |
| v2.1 MXFP8 + BF16 `gdp3_v2` | 10,149.73 | 11,619.94 | baseline | 1,082.8 | 16/16 | 0.000000 | n/a |
| v2.3 exact `gdp3_v3` + `shared_overlap` + `full_tail` | 11,109.43 | 12,086.09 | +4.0% | 1,088.6 | 16/16 | 0.000000 | 0.000004 |
| v2.3 BF16 `gdp3_v3` + both + 3-stage `mxf8f6f4` | 11,974.01 | **13,354.72** | **+14.9%** | 801.7 | 16/16 | 0.000000 | 0.000003 |
| v2.3 BF16 `gdp3_v3` + both + 3-stage `m16n8k64` `mxf4nvf4` | 12,809.62 | **14,212.48** | **+22.3%** | **662.3** | 16/16 | 0.000000 | 0.000002 |

*In the v2.3 rows, exact and BF16 describe GDP only. All three v2.3 rows keep MXFP8 on. KL compares the top 64 next-token probabilities with the reference. The three swept windows (two 8K, one 16K) used synthetic text because `wiki.test.raw` was not on that host, so they are not WikiText-2 results. Both v2.3 Blackwell results are above Strata's published 10,116 tok/s (+32.0% and +40.5%), which came from a different host and prompt. The v2.1 settings reached 12,809 tok/s on the faster host in the v2.1 section below, so compare gains only within one table.*

Settings for the v2.3 rows, on top of the v2.1 prefill settings:

- All three: `CHONK_GDP3_V3=1 CHONK_GDP_CONV_FUSE_V2=1 CHONK_SWEEP_SHARED_OVERLAP=1 CHONK_SWEEP_FULL_TAIL=1`
- `mxf8f6f4`: add `CHONK_SM120A_MXFP4_TC=1`
- `mxf4nvf4`: add `CHONK_SM120A_MXFP4_TC=1 CHONK_SM120A_MXFP4_TC_FP4=1`

`chonk_launch.py` sets these for NemoChonk on CUDA, except with `--disk-stream`. It replaces inherited values of these variables.

| GPU | Default | Opt-in |
| - | - | - |
| RTX 50-series (`sm_120` or later) | BF16 `gdp3_v3`, conv fusion, `shared_overlap`, MXFP8, `mxf8f6f4` | `--full-tail-sweep` for the `mxf8f6f4` row, plus `--blackwell-fp4-prefill` for the `mxf4nvf4` row |
| RTX 30 and 40-series, A100, H100 (`sm_80` to `sm_90`) | exact `gdp3_v3`, conv fusion, `shared_overlap` | `--full-tail-sweep` |

*The defaults leave `CHONK_SWEEP_FULL_TAIL` at 0 to keep the checkpoint 4 tokens before the end of the prompt. Every row with `mxf8f6f4`, `mxf4nvf4` or `shared_overlap` ran with it at 1, so we have not timed the exact default combination. The decode and serving runs below did not turn on the v2.3 prefill kernels. `--preset quality` keeps exact GDP and `Q8_0` experts on every GPU.*

### RTX 5090 single user

The `W<=32` adaptive suffix (`CHONK_ADAPTIVE_SUFFIX_W=1`) returned the same tokens as the control on all five prompts, with 0 errors. Both runs matched the archived greedy hashes on the two code edits only (2/5).

| Prompt | Control (tok/s) | Adaptive suffix (tok/s) | Change |
| - | - | - | - |
| Cold | 153.46 | 158.66 | +3.4% |
| Warm | 205.79 | 215.73 | +4.8% |
| Novel Rust | 140.12 | 145.31 | +3.7% |
| Code Edit 1 | 326.34 | 325.24 | -0.3% |
| Code Edit 2 | 690.17 | 712.76 | +3.3% |

*One pass per prompt. The run also set `CHONK_FATE_PREFETCH=1`, but the engine ignores it while the normal MoE prefetch is on, as it was here. Expert transfers fell from 49.41 to 46.33 MiB per token (-6.2%) and the cache hit rate rose from 89.62% to 90.41%. Those two counters are not like for like, because the control also served extra 4K prompts.*

### RTX 5090 serving

| Mode | Slots | Output (tok/s) | Mixed batches | Mixed batches avoided | Peak VRAM (MiB) |
| - | - | - | - | - | - |
| Default | 32 | **715.56** | 1 | 0 | 22,550 |
| `--phase-pure-waves` | 32 | 481.74 | 0 | 38 | 22,600 |
| `--phase-pure-waves` | 64 | 324.45 | 0 | 58 | 20,620 |

*0 errors, 128 output tokens per request. The 64-slot run used a smaller expert cache (11,264 instead of 14,336 MiB) and has no default run to compare with. Phase-pure batches are meant for long prefills next to active decodes, which this short-prompt test does not measure. They stay off by default.*

### RTX 3090 24 GB (Windows 11)

| Settings (same machine, 0 errors) | PP32K run 1 | PP32K run 2 | Best vs control |
| - | - | - | - |
| v2.1 exact settings (control) | 4,016.40 | 4,014.10 | baseline |
| v2.3 exact `gdp3_v3` | 3,964.80 | 4,241.63 | +5.6% |
| v2.3 exact `gdp3_v3` + `shared_overlap` + `full_tail` | 4,147.30 | 4,012.82 | +3.3% |
| v2.3 BF16 `gdp3_v3` + `shared_overlap` + `full_tail` | 4,316.15 | **4,331.67** | **+7.85%** |

*Prompt tok/s. The two exact v2.3 rows varied by 3% to 7% between runs, and each had one run at or below the control. Only the BF16 row was faster in both. The top-64 KL on a 4K text probe was 0.000002 for exact `gdp3_v3` and 0.000004 for BF16, with the same top token. The script's WikiText-2 paths do not exist on this machine and it then falls back to repeated synthetic text, so we do not count these as WikiText-2 results.*

**`gdp3_v3` microbenchmark:** The two-pass WY kernel ran 1.683x faster than `gdp3_v2` in exact mode (3.749 to 2.227 ms, 6.78e-6 relative L2 error) and 1.575x faster in compensated BF16 mode (3.466 to 2.200 ms, 7.30e-6). The BF16 error is 416x smaller than in `gdp3_v2`.

| Prompt | Default (tok/s) | `--hetero-moe` + adaptive suffix (tok/s) | Change |
| - | - | - | - |
| Cold | 72.78 | 60.21 | -17.3% |
| Warm | 86.97 | 88.70 | +2.0% |
| Novel Rust | 61.84 | **74.22** | **+20.0%** |
| Code Edit 1 | 115.78 | 118.82 | +2.6% |
| Code Edit 2 | **231.36** | 226.47 | -2.1% |

*One pass per prompt. The default matched all five archived greedy hashes. HeteroMoE computes some cache misses on the CPU and is not guaranteed bit-exact. `CHONK_FATE_PREFETCH=1` was set here too, and the server log says it had no effect.*

**Phase-pure canary (`-np 4`):** A 4,096-token prompt ran next to two decode requests with 0 mixed batches, 6 avoided and 4 bulk prefill batches. The first request's code word was still correct afterwards. `GET /chonk_stats` returned the cache, prefill and batch counters.

### Compatibility and evidence

- **Qwen4 index type:** `-ctkidx` sets the type of the sparse attention index. The default, `auto`, uses `q8_0` when `-ctk` is below 8 bits. Before v2.3 the index used the same low-bit type as `-ctk`. To restore a state saved that way, pass the old type, for example `-ctk q4_0 -ctkidx q4_0`.
- **Issue #9 is still open.** These runs do not cover the long-session failure.
- **Receipts:** All RTX 5090 numbers are in [v23_rc1_rtx5090_evidence.json](receipts/v23_rc1_rtx5090_evidence.json). For the RTX 3090, [v23_rc1_rtx3090_phase_pure_canary.json](receipts/v23_rc1_rtx3090_phase_pure_canary.json) covers the canary only. The RTX 3090 prefill and decode rates come from server logs that are not in this repository. Its microbenchmark, KL and hash results come from the run report and have no archived receipt.

---

## v2.1 prefill and serving update (RTX 5090 & RTX 3090)

v2.1 adds the layer-major grouped single-sweep prefill executor, 2nd-stream ping-pong `gdp3_v2` overlap, 4x Q-tile BF16 Tensor Core `lightning_indexer`, and Blackwell `cublasLt` MXFP8 (`VEC32_UE8M0`), all measured on NemoChonk-Nano-95B-A7B `Q8_0-MXFP4` with `-lm none`, `-c 36864`, `-b 32768`, `-ub 2048`.

### RTX 5090 32 GB (Linux, PCIe 5.0 x16 54.3 GB/s, driver 595.99.02)

| Arm (within-box, 0 errors) | PP16K (tok/s) | PP32K (tok/s) | PP32K Wall (ms) | WT2 Mean KL | 16/16 Exact |
| - | - | - | - | - | - |
| `rc3` exact oracle (control) | 8,964.54 | 9,582.07 | 3,419.7 | oracle | oracle |
| v2.1 pure exact `Q8_0` (no MXFP8) | 9,670.28 | **10,644.37** | 3,078.4 | 0.000000 (PP32K) | 16/16 |
| v2.1 Blackwell MXFP8 + exact `gdp3_v2` | 9,861.92 | **12,466.67** | 2,628.5 | **0.000000** (max 1e-6) | 16/16 |
| v2.1 Blackwell MXFP8 + BF16 `gdp3_v2` | **11,287.92** | **12,809.03** | **2,558.2** | **0.000001** (max 2e-6) | 16/16 |

*Host-variance note: within-box gain on this RTX 5090 host is +33.7% (9,582 to 12,809 tok/s, peak VRAM 20,226 MiB). On the same host with `--moe-cache-fit -fitt 2560` (20,209.6 MiB cache), single-user decode reached **764.57 tok/s** on Code Edit 2 (512/512 SHA exact; 2/5 overall across the 5-prompt parity set, with Code Edit 1 & 2 exact and Cold, Warm, and Novel Rust diverging), **575.97 tok/s** on Repeated 4K, and **563.38 tok/s** on Diverse 4K; multi-user serving reached **417.53 tok/s** (`-np 8`), **657.61 tok/s** (`-np 16`), and **812.01 tok/s** (`-np 32`, 22,552 MiB VRAM).*

### RTX 3090 24 GB (Windows 11, PCIe 4.0 x16, Ryzen 9 9950X3D2, 64 GB RAM)

| Arm (within-box, 0 errors) | PP32K (tok/s) | PP32K Wall (ms) | Peak VRAM (MiB) | WT2 Mean KL | 16/16 Exact |
| - | - | - | - | - | - |
| `rc3` exact oracle (control) | 3,236.17 | 10,125.6 | 17,900 | oracle | oracle |
| v2.1 exact `Q8_0` (`exact` `gdp3_v2`) | **3,697.47** | 8,862.3 | 18,129 | **0.000000** (max 1e-6) | 16/16 |
| v2.1 `bf16` `gdp3_v2` | **3,912.38** | ~8,375.5 | 18,129 | **0.000000** (max 1e-6) | 16/16 |

*With the full v2.1 combined launcher defaults enabled on RTX 3090 (`--moe-cache-fit -fitt 3776`), single-user decode matched **5/5 bit-exact greedy SHAs** (Code Edit 2: 214.28 tok/s, Warm: 95.08 tok/s) and bit-exact sampled SHAs (`temp=0.6, top_k=40`, 184.83 tok/s) with 0 errors.*

---

## v2.0 five-GPU baseline

Build `2f2ac13f27b785c79689b4f5bd628d173b51230e`. The Linux runs used NemoChonk 95B Q8_0-MXFP4. Decode excludes prefill. Serving counts generated tokens over elapsed time, including prefill.

## Vast hosts

Host RAM is the installed capacity of each rented machine. We measured peak VRAM on a single short Python request. The 3090, 4090 and 5090 decode results come from the three-GPU rerun.

| GPU | Host RAM (GiB) | Context | Peak VRAM (MiB) | Draft | Backend |
| - | - | - | - | - | - |
| RTX 3060 12 GB | 251.73 | 8192 | 10019 | MTP | CUDA |
| RTX A4000 16 GB | 2003.89 | 16384 | 12967 | MTP | CUDA |
| RTX 3090 24 GB | 125.66 | 16384 | 21672 | MTP | CUDA |
| RTX 4090 24 GB | 503.51 | 16384 | 21626 | MTP | CUDA |
| RTX 5090 32 GB | 123.47 | 16384 | 30100 | MTP | CUDA |

*Short code, one request.* Host RAM shows installed capacity. The 16 GB RTX A4000 reported 15,352 MiB of VRAM.

| Campaign | RTX | RAM (GiB) | VRAM (MiB) | Architecture | Driver | OS |
| - | - | - | - | - | - | - |
| Five GPUs | 5090 | 251.41 | 32,607 | sm_120 | 610.57.04 | Linux 5.15.0-194-generic |
| Five GPUs | 4090 | 503.52 | 24,564 | sm_89 | 615.71.09 | Linux 6.8.0-155-generic |
| Five GPUs | 3090 | 125.45 | 24,576 | sm_86 | 615.71.09 | Linux 6.8.0-147-generic |
| Five GPUs | A4000 | 2003.89 | 15,352 | sm_86 | 595.112.07 | Linux 6.8.0-151-generic |
| Five GPUs | 3060 | 251.73 | 12,288 | sm_86 | 620.85.02 | Linux 7.0.0-44-generic |
| Decode rerun | 5090 | 123.47 | 32,607 | sm_120 | 580.178.04 | Linux 6.8.0-147-generic |
| Decode rerun | 4090 | 503.51 | 24,564 | sm_89 | 610.57.04 | Linux 6.8.0-138-generic |
| Decode rerun | 3090 | 125.66 | 24,576 | sm_86 | 615.71.09 | Linux 6.8.0-155-generic |

## Decode and prompt processing

We sent the same Python prompt twice to a running server. **Cold** measures the first request. **Warm** measures the repeat in the same session.

We reran decode on the 3090, 4090 and 5090 at `2f2ac13` using `n_match=12` with startup warmup enabled. As of `b586071`, `chonk_launch.py` uses `n_match=12` and keeps startup warmup on by default. The five-GPU run covers the A4000 and 3060, C1 to C32 serving, prefill and eight-chunk KLD.

| RTX | Cold | Warm | Diverse 4K | Repeated 4K | PP4K | PP32K |
| - | - | - | - | - | - | - |
| 5090 | 218.53 | 623.40 | 501.28 | 550.06 | 2,879 | 3,852 |
| 4090 | 112.92 | 236.85 | 184.37 | 278.98 | 1,652 | 2,565 |
| 3090 | 102.64 | 216.71 | 172.57 | 254.08 | 1,128 | 2,081 |
| A4000 | 40.34 | 67.29 | 52.30 | 55.18 | 1,175 | 1,198 |
| 3060 | 14.94 | 28.11 | 19.95 | 20.34 | 374 | 384 |

*Decode, tok/s excluding prefill.* Linux, 41 in / 256 out for code, `temp=0`, `cache_prompt=false`, MTP and session n-gram speculation. Sampling (`temp > 0`) or Windows WDDM can change the rates. Each 4K decode column gives the median of three passes per text, 128 tokens out.

Cold decode on the 4090 fell from 113.07 tok/s in v1.1 to 112.92 (-0.15 tok/s, -0.1%). Warm results improved on all three cards.

**Code edits, decode tok/s.** Each edit matched all 512 tokens from its archived greedy control. All six short outputs diverged in the rerun (6/12 sequences matched overall).

| RTX | Code Edit 1 | Code Edit 2 |
| - | - | - |
| 5090 | 380.65 | 734.69 |
| 4090 | 142.19 | 249.75 |
| 3090 | 127.72 | 239.21 |

*PP counts prompt tokens/s with one output token.* PP32K used a 33,792-token context. The table uses the standard profile. Two experimental 5090 prefill runs exceeded its 30,559 MiB cap.

| RTX | PP4K (prompt tok/s) | PP32K (prompt tok/s) |
| - | - | - |
| 5090 | 2,878.52 | 3,852.05 |
| 4090 | 1,652.03 | 2,565.27 |
| 3090 | 1,128.47 | 2,080.73 |
| A4000 | 1,174.54 | 1,197.80 |
| 3060 | 373.91 | 384.18 |

## From v1.1 to v2.0

The 5090 ran at 2.30x its v1.1 speed on Cold decode, 3.64x on Warm and 4.11x on diverse 4K. The 3090 gained 5.3% on Cold decode and 59.5% on diverse 4K. The 4090 gained 64% on diverse 4K but slipped from 113.07 to 112.92 tok/s on Cold decode (-0.1%).

| RTX | Version | Cold | Warm | Diverse 4K | C8 | C32 |
| - | - | - | - | - | - | - |
| 5090 | [v1.1](receipts/vast_rtx5090_32gb_v1_1_receipt.json) | 94.9 | 171.4 | 122.0 | 143.3 | n/a |
| 5090 | v2.0 | 218.5 | 623.4 | 501.3 | 467.1 | 733.5 |
| 4090 | [v1.1](receipts/vast_rtx4090_24gb_v1_1_receipt.json) | 113.1 | 134.3 | 112.2 | 167.6 | n/a |
| 4090 | v2.0 | 112.9 | 236.9 | 184.4 | 186.9 | 443.8 |
| 3090 | [v1.1](receipts/vast_rtx3090_24gb_v1_1_receipt.json) | 97.5 | 119.3 | 108.2 | 130.6 | n/a |
| 3090 | v2.0 | 102.6 | 216.7 | 172.6 | 215.2 | 431.8 |

*Linux, tok/s.* The first three rates measure decode. C8 and C32 include prefill across the batch. Both versions used 41 in / 256 out for code and 128 out per batch request. At C8, v1.1 used 45 input tokens and v2.0 used 30 input tokens. The hosts and settings changed, and v1.1 stopped at C8.

- A [separate RTX 3090 run](receipts/rtx3090_arm_e_100tps_finisher_receipt.json) reached 209.1 tok/s at C8. The table uses the Linux suite common to all three cards.
- On the [same Windows RTX 3090](receipts/rtx3090_v2_release_matrix_receipt.json), stock `llama.cpp` decoded at 37.2 tok/s and v1.1 (the archive's `chonk_v2_q8` entry) at 91.3 tok/s. These are three-run medians with Q8_0-MXFP4, 4K context, 3,806 input and 128 output tokens.

## Concurrent serving

*Method.* Linux, Q8_0-MXFP4, no draft, temperature 0. We streamed one batch per setting using numbered copies of the same Python task (30 input / 128 output tokens each). Only the 5090 ran a 64-token warmup per request at each setting. At C32 (512 ctx/slot), we divided 4,096 output tokens by wall time including prefill. 189/189 requests finished in 18/18 batches. We didn't grade the answers.

Each column doubles the number of simultaneous requests. Rates are total output tok/s.

| RTX | -np 1 | -np 2 | -np 4 | -np 8 | -np 16 | -np 32 |
| - | - | - | - | - | - | - |
| 5090 | 118.89 | 191.57 | 276.66 | 467.10 | 656.16 | 733.52 |
| 4090 | 60.94 | 87.55 | 140.78 | 186.89 | 336.33 | 443.76 |
| 3090 | 56.74 | 90.49 | 136.26 | 215.21 | 313.61 | 431.81 |

At eight requests, the 16 GB A4000 delivered 103.93 tok/s and the 12 GB 3060 delivered 33.93 tok/s. We ran those two batches separately.

| RTX | C32 output tok/s | p95 at C8 | p95 at C16 | p95 at C32 |
| - | - | - | - | - |
| 5090 | 733.52 | 2.19 s | 3.11 s | 5.57 s |
| 4090 | 443.76 | 5.46 s | 6.07 s | 9.19 s |
| 3090 | 431.81 | 4.76 s | 6.52 s | 9.48 s |

*p95 is the time by which 95% of clients in that batch finished.*

## Eight coding agents on one GPU

Linux RTX 5090 · Q8_0-MXFP4 · 8 agents · 6.9s parallel vs 16.2s serial · 2.33x faster · 261.7 tok/s · 8/8 PASS on both runs.

The [swarm example](https://github.com/V3sr/chonk.cpp/blob/v2.0.0/examples/chonk_swarm_demo.py) executes generated Python. **It is not a sandbox.** Use a disposable environment without secrets.

## W31 token agreement

**In the original five-GPU run, W31 matched the greedy control on 11/20 sequences** (10/10 edits, 1/10 short cases). Only the 4090 matched Short 1. Every GPU diverged on Short 2.

| RTX | Short 1 | Short 2 | Edit 1 | Edit 2 | Mean KLD (8 chunks) |
| - | - | - | - | - | - |
| 5090 | 11/256 | 35/512 | 512/512 | 512/512 | 0.000000 |
| 4090 | 256/256 | 224/512 | 512/512 | 512/512 | 0.000000 |
| 3090 | 25/256 | 104/512 | 512/512 | 512/512 | 0.000001 |
| A4000 | 212/256 | 116/512 | 512/512 | 512/512 | 0.000000 |
| 3060 | 122/256 | 58/512 | 512/512 | 512/512 | 0.000000 |

*Cells count matching token positions.* The two short tests used the same 49-token prompt and generated 256 and 512 tokens respectively. Each GPU matched both 512-token edits. The last column gives mean KLD for Q8_0-MXFP4 on eight WikiText-2 chunks.

With `n_match=12`, all six edits in the three-GPU rerun matched the archived control. All six short outputs diverged.

| RTX | Short 1 | Short 2 | Edit 1 | Edit 2 |
| - | - | - | - | - |
| 5090 | 9/256 | 26/512 | 512/512 | 512/512 |
| 4090 | 212/256 | 224/512 | 512/512 | 512/512 |
| 3090 | 25/256 | 104/512 | 512/512 | 512/512 |

## Model downloads and SHA-256 checksums

| Model | File or source | Size | Use or mean KLD |
| - | - | - | - |
| NemoChonk | [`Q8_0-MXFP4`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/blob/main/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf) | 53.38 GB | Speed tables. 0.00211 KLD vs BF16-MXFP4 |
| NemoChonk | [`Q6_K-MXFP4`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/blob/main/NemoChonk-Nano-95B-A7B-Preview-Q6_K-MXFP4.gguf) | 52.19 GB | 0.00475 KLD vs BF16-MXFP4. 0.001809 KLD vs stock over 572 chunks |
| NemoChonk | [`DualBank-H128-IQ3_S-im256`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/blob/main/NemoChonk-Nano-95B-A7B-Q6K-F16p-DualBank-H128-IQ3_S-im256.gguf) | 42.38 GiB | 0.030447 KLD vs Q6_K-MXFP4. Set `CHONK_DUALBANK_ENABLE=1` |
| NemoChonk | [`mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/blob/main/mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf) | 1.80 GiB | Optional MTP draft |
| NemoChonk | [ggml-org Q8_0 projector](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/main/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf) | 1.83 GB | Vision |
| Qwen4 | [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main) `UD-IQ4_XS`, `UD-Q4_K_M`, `Q8_0` | Varies | Speed tests used UD-IQ4_XS shard 1. [ggml-org](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/main) lists plain `Q4_K_M`. |
| Qwen4 | [`dflash2-Qwen4-35B-A3B-Q4_K_M.gguf`](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/blob/main/dflash2-Qwen4-35B-A3B-Q4_K_M.gguf) | 229 MiB | DFlash-2 draft for text |
| Qwen4 | [`Qwen4-35B-A3B-engram-Q8_0.gguf_file`](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/blob/main/Qwen4-35B-A3B-engram-Q8_0.gguf_file) | 20.27 GiB | Host embedding table. **0.0000 PLE KLD**. Keep the extension. |
| Qwen4 | [`mmproj-Qwen4-35B-A3B-Q8_0.gguf`](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/blob/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) | 586 MiB | Vision projector |
| Qwen4 | [`adapters/qwen4_astra_wsp_v4.gguf`](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/blob/main/adapters/qwen4_astra_wsp_v4.gguf) | 489 KiB | LoRA adapter. **0.000205 KLD** over 16 chunks |

| File | Bytes | SHA-256 | Use |
| - | - | - | - |
| [`NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/resolve/main/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf) | 53,382,838,528 | `e79d2191f53f239f8e136d73a755d0cec24f28c12bf636005b4f5465d9cd474a` | 0.00211 KLD vs BF16-MXFP4 |
| [`NemoChonk-Nano-95B-A7B-Preview-Q6_K-MXFP4.gguf`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/resolve/main/NemoChonk-Nano-95B-A7B-Preview-Q6_K-MXFP4.gguf) | 52,189,010,176 | `f4a6c4bd3ba7295386db7d239c503aa6d2787b4f3acfbf7e5b8bb3540a64869f` | 0.00475 KLD vs BF16-MXFP4. 0.001809 KLD vs stock over 572 chunks |
| [`NemoChonk-Nano-95B-A7B-Q6K-F16p-DualBank-H128-IQ3_S-im256.gguf`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/resolve/main/NemoChonk-Nano-95B-A7B-Q6K-F16p-DualBank-H128-IQ3_S-im256.gguf) | 45,505,748,960 | `37dded6c3c280cd4ae6461f665302ca32cd73d32e1aff729c108a921927870e4` | 42.38 GiB, 0.030447 KLD vs Q6_K-MXFP4 |
| [`mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/resolve/main/mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf) | 1,928,586,464 | `62d56f8c3599cdc8299c33f05ce162053ca425027100b1edefb8ef8080f9069e` | Optional MTP draft |

## Quantization error

On a Windows RTX 3090, Q6_K-MXFP4 completed 572/572 WikiText-2 chunks (292,864 tokens processed). Mean KLD was 0.001809 ± 0.000025 against reused stock logits. PPL was 6.6908 vs 6.6890 for stock. SameTopP was 98.045%.

**Compact H128-IQ3_S** (42.38 GiB) averaged 0.030447 KLD against Q6_K-MXFP4 on 32 WikiText-2 chunks in an earlier Windows RTX 3090 run. Load it with `CHONK_DUALBANK_ENABLE=1` in chonk.cpp. The speed tests used Q8_0-MXFP4. We left out Uniform-IQ3_S because its KLD (0.142915) exceeded 0.050.

The Qwen4 UD-IQ4_XS body scored 0.160167 KLD, above the companion cutoff of 0.050. Download the body separately from Unsloth. The five-prompt test below checks token agreement at that same quantization.

## Archived Pack Evaluations (`docs/receipts/`)

These older runs used the public `Q8_0-MXFP4` pack. We did not rerun them on `2f2ac13`.

- [LiveCodeBench v6](receipts/stage3_lcb_v6_colab_g4_receipt.json) on RTX PRO 6000 with 32K context. **89.1%** (156/175 problems passed).
- [GPQA Diamond](receipts/stage3_gpqa_diamond_pro6000_receipt.json) on RTX PRO 6000. **82.3%** (163/198 correct). We counted all 198 questions, including 22 truncated answers at the 16K cap.
- [WikiText-2](receipts/rtx3090_v2_dual_kld_receipt.json) on RTX 3090, 32 chunks with `BF16-MXFP4` as the reference. `Q8_0-MXFP4` measured **0.00211** mean KLD (98.1% same top-1) and `Q6_K-MXFP4` measured **0.00475** (96.9% same top-1).

## Qwen4-35B-A3B

Qwen4-35B-A3B averaged **195.66 tok/s** on four fresh prompts after warmup on a Windows RTX 3090. A separate edit reached 247.26 tok/s. Both rates measure decode.

We kept the per-layer embedding table in host RAM. We generated 512 tokens per prompt in one pass with [Unsloth's UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) and a DFlash-2 draft from the [V3sr companions](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/tree/main). At K2048, SHA-256 hashes of the output tokens confirmed 5/5 bit-exact matches to the quantized reference.

| Prompt | Input tokens | Decode (tok/s) |
| - | - | - |
| Rust interval tree | 17 | 169.53 |
| Graph proof | 25 | 178.17 |
| Queue latency | 29 | 214.72 |
| Short Python function | 46 | 220.20 |
| Separate edit | 616 | 247.26 |

## Community RTX 4070 12 GB (64 GB DDR5, Linux CUDA `sm_89`)

Contributed Linux `sm_89` measurements by `carteakey` on a personal desktop: NVIDIA GeForce RTX 4070 (`12,282 MiB` VRAM, driver `620.85.02`), Intel Core i5-12600K, 64 GB DDR5 (`61 GiB` reported), Linux `7.3.9-1-cachyos`. All runs used `NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE` (`45,696 MiB` MoE experts across 28 layers), `q8_0` KV cache, and `MemorySwapMax=0` (`swap_peak=0`). Because the pack and host differ from the Vast `Q8_0-MXFP4` tables above, these numbers are kept separate.

### `V3sr/chonk.cpp` v2.0.0 + `#35176` vs `carteakey/megachonk`

`MegaChonk` ([`carteakey/megachonk`](https://github.com/carteakey/megachonk)) is a community RTX 4070 Ada `sm_89` fork of `chonk.cpp`, adding `llama.cpp#35314` (`mm-small-k`), `#33995`, `#34667`, `#35301`, `#35356`, partial `CUDA_Host` layer pinning, and `#13` (`--mmproj-on-demand`).

| Build / Profile | Context | `-ub` | Slots | Steady Decode | Peak Decode | PP2K | PP4K | PP16K | Peak VRAM | Swap |
| - | - | - | - | - | - | - | - | - | - | - |
| v2.0.0 + `#35176` (PR `#14`), `BORROW=0`, no draft | 131072 | 2048 | 1,183 | 41.29 t/s | 45.74 t/s | 573.3 t/s | 645.0 t/s | 741.7 t/s | 11,693 MiB | 0 |
| v2.0.0 + `#35176` (PR `#14`), `BORROW=0`, no draft | 131072 | 4096 | 771 | 36.59 t/s | 40.03 t/s | 744.1 t/s | 835.4 t/s | 981.9 t/s | 11,713 MiB | 0 |
| MegaChonk 6K burst (`v1.2.2`-based branch, `BORROW=1`, streaming prefill) | 6144 | 4096 | 2,075 | 51.59 t/s | 54.41 t/s | 1,029.4 t/s | 1,209.8 t/s | n/a | 11,777 MiB | 0 |
| MegaChonk 128K daily (`v2.0.0` + `#35314` + partial-pin, `BORROW=0`) | 131072 | 2048 | 1,183 | 42.33 t/s | 44.25 t/s | n/a | 671.8 t/s | 791.5 t/s | 11,605 MiB | 0 |
| MegaChonk 128K max-prefill (`76a8362`, `BORROW=0`) | 131072 | 4096 | 771 | 37.08 t/s | 38.37 t/s | 793.8 t/s | 887.7 t/s | 1,056.6 t/s | 11,655 MiB | 0 |
| MegaChonk 128K partial-pin 24/28 (`v1.2.2`-based branch, needle run, `10.3 GiB` min free RAM) | 131072 | 512 | n/a | 39.50 t/s | n/a | n/a | n/a | 323.7 t/s (130K) | 11,377 MiB | 0 |

*Notes on table rows.* PP4K used 4,325 prompt tokens and PP16K used 18,302 prompt tokens. The MegaChonk 6K burst (`v1.2.2`-based branch) booted in `27.8 s` (`328.3 t/s` `pp512`), and the MegaChonk 128K daily driver improved substantially over `-ub 512` (`323.8 t/s` `pp4096` / `333.0 t/s` `pp16k`). On needle checks, the MegaChonk partial-pin `24/28` run (`v1.2.2`-based branch) retrieved a 129,999-token needle exactly at 98.05% depth (`39.50 t/s` decode, `323.7 t/s` prefill, `10,266 MiB` min free RAM). On v2.0.0 + `#35176` (`-ub 2048`), the 22K needle probe ran under `CHONK_TURBO=1` and retrieved `COBALT-4419` exactly at 21,370 tokens (`726.9 t/s` prefill, `34.39 t/s` decode).

**4,088-position KLD vs `llama.cpp` f16 KV (`8` chunks x `n_ctx=1024`, same `MXFP4_MOE` GGUF; note that at `n_ctx=1024` the sparse-attention mask is inactive):**

- v2.0.0 + `#35176` (PR `#14`, `q8_0` KV): `0.002872 ± 0.000112`, median `0.000671`, `Same top p: 97.896 ± 0.224%`.
- MegaChonk (`q8_0` KV, identical in full-pin and partial-pin `24/28`): `0.002763 ± 0.000109`, median `0.000619`, `Same top p: 98.043 ± 0.217%`.

### Notes for other 12 GB owners

- **`CHONK_TURBO=1` regressed 12 GB Ada decode.** On v2.0.0 + `#35176` at `-c 131072`, steady decode fell from `41.29` to `34.82 t/s` at `-ub 2048` and from `36.59` to `30.69 t/s` at `-ub 4096`. On this card it was slower, so it was left off.
- **Drafting trade-offs on 12 GB.** Adding the `1.80 GiB` MTP draft plus `--spec-rs-seq-max 31` squeezed the MoE cache to `403-832` slots and slowed decode to `23.8-33.8 t/s` versus `42.3-51.6 t/s` without a draft (and both MTP arms dropped connection mid-sweep). `--spec-type ngram-mod` alone raised repeated warm code to `55.34 t/s`, though diverse steady decode dropped to `35.55 t/s` at `889` slots.
- **PR `#13` (`--mmproj-on-demand`) + `#35356` interaction.** On-demand loading encoded a 512x512 PNG on GPU in `1.56 s` warm (`3.78 s` cold) with only a `+176 MiB` peak VRAM spike over post-load (`8,245` to `8,421 MiB`; `+256 MiB` over `8,165 MiB` idle). On MegaChonk with `#35356`, `--moe-cache-fit` initially reserved the full `3,219 MiB` projector size and shrank the 12 GB MoE cache to `171` slots; skipping the `mmproj` reservation in MegaChonk commit `18bb55f` restored `1,101` slots. In `chonk.cpp v2.0.1`, `mtmd_get_memory_usage` skips projector weight reservation (keeping compute buffer reservation) when `--mmproj-on-demand` is set for direct `llama-server` runs with `-fit` enabled.

## Published comparisons

### What Strata measured

Against chonk.cpp v2.0, Strata led on PP32K on all three GPUs. On the 5090, Ultra reported 10,116.3 prompt tok/s and v2.0 measured 3,852.05. v2.1 measured 12,809.03 on the 5090 and 3,912.38 on the 3090; v2.1 has no 4090 run. The opt-in v2.3 kernels reached 14,212.48 and 4,331.67. The teams used different prompts and packs on different hosts.

| Engine | Workload | RTX 5090 | RTX 4090 | RTX 3090 |
| - | - | - | - | - |
| chonk.cpp v2.0 | Cold | 218.5 | 112.9 | 102.6 |
| chonk.cpp v2.0 | Diverse 4K | 501.3 | 184.4 | 172.6 |
| chonk.cpp v2.0 | Code Edit 1 | 380.7 | 142.2 | 127.7 |
| chonk.cpp v2.0 | Code Edit 2 | 734.7 | 249.8 | 239.2 |
| chonk.cpp v2.0 | Warm | 623.4 | 236.9 | 216.7 |
| chonk.cpp v2.0 | Concurrent C32 (aggregate) | 733.5 | 443.8 | 431.8 |
| chonk.cpp v2.0 | PP32K | 3,852 | 2,565 | 2,081 |
| chonk.cpp v2.1 | PP32K | **12,809** | n/a | **3,912** |
| chonk.cpp v2.3 (opt-in) | PP32K | **14,212** | n/a | **4,332** |
| Strata | Ultra DMTP-5 | 326.5 | 139.5 | 119.7 |
| Strata | Compact DMTP-5 | 367.8 | 210.3 | 146.6 |
| Strata | Controller limit (requests) | 1 | 1 | 1 |
| Strata | Ultra PP32K | 10,116 | 7,350 | 3,178 |

*Rates in tok/s.* PP32K counts prompt tokens. C32 counts total output across 32 requests. Our public `Q8_0-MXFP4` GGUF on `2f2ac13` matched the greedy control on 512/512 tokens for Code Edit 2 on each card. [Strata 0.2.36](https://github.com/Niko1221/Strata/releases/tag/v0.2.36) used a writing prompt, 128K context and Ultra or Compact `.strata` packs.

We didn't measure Strata batch throughput. The limit applies to the NemoChonk controller. Strata sets `PARALLEL_MAX = 1` in `nemochonk_family.py:89` in [0.2.36](https://github.com/Niko1221/Strata/blob/v0.2.36/terminal/strata_control/nemochonk_family.py#L89) and [0.2.36.1](https://github.com/Niko1221/Strata/blob/v0.2.36.1/terminal/strata_control/nemochonk_family.py#L89). Strata also ships GGUF code. Both engines publish their code under MIT. Upstream llama.cpp also supports expert caching and parallel serving.

Strata Compact measured 0.0669 mean KL against BF16 in [0.2.35](https://github.com/Niko1221/Strata/releases/tag/v0.2.35) and 0.0418 against the original model in the [pack card](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata). Our H128-IQ3_S reference was Q6_K-MXFP4. The references and samples differ, so the KL scores cannot rank the files.

### Windows checks and credits

We tested the #8 fix and tried to reproduce #9 on a Windows RTX 3090 at `2f2ac13`.

- #8. `/tokenize` returned HTTP 200 for three 100,000-character inputs and one 98,000-character input.
- #9. With `-c 256000` allocated, a 43-token prompt generated 1,024 tokens at 80.93 tok/s with zero logged errors. Most of the context stayed empty. This does not cover the long-session failure, so #9 stays open.

chonk.cpp builds on [llama.cpp](https://github.com/ggml-org/llama.cpp) by the ggml authors (MIT). Thanks to [lesterppo for the CPU portability warning in #11](https://github.com/V3sr/chonk.cpp/pull/11) and SampleGHUsername for [#8](https://github.com/V3sr/chonk.cpp/issues/8) and [#9](https://github.com/V3sr/chonk.cpp/issues/9).

Mistral and NVIDIA pretrained NemoChonk through the Nemotron Coalition. The [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md) covers its weights. © 2026 Mistral. [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B) uses Apache-2.0. We used [Unsloth's UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) and the [ggml-org projector](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF).

On the same Windows run, `nemo_vision` and `qwen_vision` returned HTTP 200. We checked response status only.

### Experimental Flags

We left `--ludicrous` off. It prunes cold experts and can change the output.
