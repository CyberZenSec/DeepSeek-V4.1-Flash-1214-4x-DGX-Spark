# DeepSeek V4.1 Flash 1214 benchmark report

[Per-workload data and methodology](1214/README.md) · [Recipe](../docs/RECIPE-1214.md) · [Chart data](../assets/numbers.json)

<!-- measurements start -->
Measured on **2026-12-31** with thinking off and temperature zero. Solo decode excludes the first token. Concurrent rates include prefill.

| Workload | Balanced | Lossless |
| --- | ---: | ---: |
| Solo chat | 89.9 tok/s | 88.8 tok/s |
| Solo code | 160.3 tok/s | 156.7 tok/s |
| 16 distinct tasks | 526.6 tok/s | 395.9 tok/s |
| 64 clients | 1,266.5 tok/s | 671.7 tok/s |
| Two simultaneous edits, 64 rows | 520.5 tok/s | 292.0 tok/s |
| 128K cold prefill | 22,058 tok/s | 14,844 tok/s |
| 128K warm first token | 131.2 ms | 132.4 ms |
| First token with a new image | 348.4 ms | 348.6 ms |
| HumanEval pass@1 | 158/164 | 159/164 |
<!-- measurements end -->

![Four-Spark profile comparison](../docs/assets/01-overview-specs.png)

[Concurrent coding](../docs/assets/02-decode-c1-to-c32.png) · [Long documents](../docs/assets/03-prefill-256k-kv-cache.png) · [Evaluation scores](../docs/assets/04-quality-effort-ab.png)

---

<details>
<summary>Archived 1017 report from December 5, 2026</summary>

# 4× NVIDIA DGX Spark — Wave 12 Final Full Benchmark, `c=1` Workloads & OpenLLMs IQ v1 Report

**Date:** 2026-12-05  
**Cluster:** 4× NVIDIA DGX Spark (GB10 `sm_121a`, 128 GiB unified LPDDR5X @ 273 GB/s each, 512 GiB aggregate, switchless 200G RoCEv2 ConnectX-7 ring with hardware ASIC hairpin)  
**Engine:** Pico v2 (`dsgb10_rank` + `dsfront`), `spark-max` Wave 12 Final (`7630149`..`4cec002` / `a3c9df0`)  
**Model:** `DeepSeek-V4.1-Flash-1017` (Keys-abliterated `wo_b` layers 10–35 overlay)  
**Raw Data:** `results/decode_workloads.json`, `results/full-bench.json`, `results/kl_comparison.json` · Live Hub: https://openllms.bonellisystems.com/

---

## Executive Summary — Wave 12 Final Highlights

Wave 12 Final prioritizes **maximum intelligence and bit-exact fidelity first**, then pushes lossless hardware speed back up with zero quality regression:

1. **90.02 / 100 (`max`) & 88.11 / 100 (`low`) OpenLLMs Intelligence Index v1 (`1,108` items, Seed `20261202`, `T=1.0, p=1.0`):**
   - **`max` (`20K` cap, `144.54m` @ `538.2 comp tok/s`, `2.05×` faster than 100% Exact-FP8 W12B `88.49`):** **`90.02 / 100`** — HumanEval-164 **`99.39%`** (`617s`), APPS-Competition **`80.00%`** (`24/30`), AIME 25+26 **`96.67%`** (`58/60`: `29/30` + `29/30`), GPQA Diamond **`90.40%`** (`179/198`), MMLU-Pro **`87.00%`**, BFCL v3 **`78.91%`**, IFEval **`97.74%`** (`96.5%` strict).
   - **`low` (`8K` cap, `54.91m` @ `514.5 comp tok/s`):** **`88.11 / 100`** (`+12.77` pts vs Wave 11 `75.34`) — HumanEval-164 **`98.78%`** (`244s`), APPS-Competition **`76.67%`**, AIME 25+26 **`83.34%`** (`76.7%` / `90.0%`), GPQA Diamond **`89.39%`**, MMLU-Pro **`88.00%`**, BFCL v3 **`82.42%`**, IFEval **`98.15%`** (`97.0%` strict).
   - **Zero integrity failures across all `2,216` runs (`7.08M` tokens):** `0` DSML leaks, `0` empty replies, `0` truncations, `0` token-limit kills, `0` sample errors.
2. **Float32 Gumbel-Max `+INF` Bug Fix & Bit-Exact `DSGB10_CERT=2` Certified LM-Head (`7630149`, `75f8a37`):**
   - Eliminated upstream `((float)(0xFFFFFF) + 0.5f) * 2^-24 == 1.0f -> +INF` Gumbel noise bug (`~0.77%/tok` garbage injection at `top_p=1.0`); replaced with exact 23-bit `unit()` + `-logf(-log1pf(-v))`.
   - Added Cauchy-Schwarz bit-exact Gumbel-max LM-head pruning (`DSGB10_CERT=2`): verified live across **`8,846` rows / `35,384` rank-rows on all 4 ranks with `0` mismatches**, pruning **`96.3%–99.6%`** of BF16X LM-head CTAs (`13.3×` margin) and producing 100% bit-identical CRC32 tokens vs `CERT=1`.
   - Paired with bit-exact `DSGB10_WIDE_MOE_BM=auto` (`R<=192:16`, `R<=320:32`, else `64`), `gemm_bf16x_head` `M<=640`, MLE-calibrated `DSGB10_GCOUPLE_CF=0.835,-0.044` & `DSGB10_CF_TAIL=0.355,0.473`, monotonic `--spec-row-ms 15.39..36.33`, and `DSGB10_COPY_ENTER=16`.
3. **Opt-In `R5-A@300` Recurrent-Depth Looping (`d=2`, `6e9bfdd`) & Nighttime Dreaming (`pico-dream` Tiers 1+2+3, `ac4b05a`):**
   - `d=1` default path stays untouched (`0%` overhead); `-loop` alias / `loop_depth: 2` runs two latent core passes (`L24..35` with isolated per-pass 128-tok SWA KV rings + 8-site stem LoRA).
   - `dreaming/pico_dream.py` defaults to zero-downtime Tier 2 episodic consolidation + context distillation + prefix warming, with opt-in gated Tier 3 LoRA maintenance & canary rollback.
4. **Formal CUDA & Rust Property / Fuzz Tests (`75f8a37`):**
   - `wave12_invariants_test.cu`: PASS (`2^20` Gumbel finiteness + parity `mean=0.5767, var=1.6405`; `10,000` adversarial `CERT=2` trials `0` mismatches; `28,023` empty-rank NaN-free checks; `R=1..640` bounds).
   - `spec_batch_test`: PASS (`39,931,808` checks over `20,000` iterations, `0` failed).
   - `dsfront` `cargo test`: **`53/53` PASS** (including 160-trial UTF-8 DSML chunk-invariance fuzzing).
   - `tools/wave12_gate.py`: **`7/7` PASS** live.

---

## 1. `c=1` 5-Workload Decode & TTFT Matrix (`results/decode_workloads.json`)

3 runs per workload per effort mode (`45` total runs, `20/20` OpenAI API/Tools/CJK=0 gate PASS, `0` leaks):

| Workload | `OFF` Median tok/s (`runs`) | `OFF` Median TTFT | `low` Median tok/s (`runs`) | `low` Median TTFT | `max` Median tok/s (`runs`) | `max` Median TTFT | Integrity |
|---|---:|---:|---:|---:|---:|---:|---|
| **Prose** | **93.2** (`94.3, 92.3, 93.2`) | `132.1 ms` | **96.2** (`93.9, 96.2, 97.0`) | `161.0 ms` | **98.7** (`103.4, 98.7, 95.3`) | `158.6 ms` | `0` leaks |
| **Code** | **149.9** (`144.7, 149.9, 176.5`) | `134.9 ms` | **170.4** (`170.4, 156.7, 195.9`) | `167.9 ms` | **146.6** (`147.7, 146.6, 144.9`) | `167.6 ms` | `0` leaks |
| **Chat** | **108.3** (`108.3, 116.1, 103.3`) | `189.9 ms` | **118.0** (`120.7, 118.0, 104.0`) | `200.6 ms` | **117.1** (`117.1, 118.6, 103.4`) | `203.6 ms` | `0` leaks |
| **JSON** | **164.8** (`161.5, 164.8, 176.7`) | `191.0 ms` | **165.0** (`157.0, 167.3, 165.0`) | `197.2 ms` | **166.4** (`150.0, 166.4, 170.2`) | `199.7 ms` | `9/9` valid JSON, `0` leaks |
| **Agentic** *(~6.9K prompt)* | **190.7** (`190.7, 195.7, 189.0`) | `269.2 ms` | **198.5** (`180.4, 198.5, 198.8`) | `301.1 ms` | **162.0** (`196.0, 145.2, 162.0`) | `274.7 ms` | `9/9` valid tools, `0` leaks |

---

## 2. Concurrency & Goodput (`standard_bench`, `results/full-bench.json`)

### 2A. Thinking OFF (`max_tokens=512`, `t=0.0`)

- **Max Goodput SLO (`TTFT p95 < 2s` & `per-stream > 15 tok/s`):** **96 streams** — **`1,521.71 tok/s`**, `17.70 tok/s/stream` mean (`16.50` min), `1,301.99 ms` TTFT p95, `2.972 req/s`.
- **126 streams:** `1,652.96 tok/s` (`14.86 tok/s/stream`, `1,662.25 ms` TTFT p95) in the full sequential sweep (`1,676.8 tok/s` / `15.0/u` isolated).

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 (ms) | ITL p50 / p95 (ms) | Peak GPU VRAM (GiB) | SLO |
|---:|---:|---:|---:|---|---|---:|:---:|
| 1 | 138.38 (138.38) | 131.87 | 0.258 | 172.9 / 172.9 | 0.02 / 34.03 | 115.63 | **PASS** |
| 2 | 93.70 (93.11) | 176.56 | 0.345 | 223.3 / 286.8 | 0.02 / 39.29 | 115.64 | **PASS** |
| 4 | 71.01 (66.90) | 254.24 | 0.497 | 400.5 / 401.3 | 0.02 / 50.66 | 115.65 | **PASS** |
| 8 | 54.17 (50.26) | 392.84 | 0.767 | 241.4 / 242.9 | 0.02 / 72.30 | 115.68 | **PASS** |
| 16 | 42.09 (39.84) | 620.77 | 1.212 | 348.9 / 352.6 | 0.01 / 90.25 | 115.68 | **PASS** |
| 32 | 32.33 (30.01) | 929.88 | 1.816 | 564.6 / 572.4 | 0.01 / 120.93 | 115.65 | **PASS** |
| 48 | 26.51 (24.61) | 1,143.02 | 2.232 | 700.0 / 711.8 | 0.01 / 142.44 | 115.67 | **PASS** |
| 64 | 22.96 (21.21) | 1,309.51 | 2.558 | 895.5 / 908.1 | 0.01 / 168.65 | 115.69 | **PASS** |
| 80 | 20.05 (18.49) | 1,424.53 | 2.782 | 1,073.5 / 1,092.4 | 0.01 / 193.56 | 115.67 | **PASS** |
| **96** | **17.70 (16.50)** | **1,521.71** | **2.972** | **1,285.9 / 1,302.0** | **0.01 / 213.31** | **115.69** | **PASS (MAX GOODPUT)** |
| 126 | 14.86 (13.68) | **1,652.96** | 3.228 | 1,640.8 / 1,662.3 | 0.01 / 244.97 | 115.67 | FAIL (`<15/u`) |

### 2B. Thinking ON (`max_tokens=1024`, `t=0.0`)

- **Max Goodput SLO (`TTFT p95 < 2s` & `per-stream > 15 tok/s`):** **80 streams** — **`1,207.41 tok/s`**, `16.20 tok/s/stream` mean (`15.40` min), `1,376.53 ms` TTFT p95, `1.179 req/s`.
- **126 streams:** `1,410.23 tok/s` default (`1,443.1 tok/s` with opt-in `DSGB10_DRAFT_WIDE_ND=64:4,80:3`).

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 (ms) | ITL p50 / p95 (ms) | Peak GPU VRAM (GiB) | SLO |
|---:|---:|---:|---:|---|---|---:|:---:|
| 1 | 113.68 (113.68) | 111.37 | 0.109 | 178.2 / 178.2 | 0.03 / 27.44 | 115.68 | **PASS** |
| 2 | 74.68 (74.64) | 145.49 | 0.142 | 268.7 / 345.5 | 0.02 / 39.53 | 115.70 | **PASS** |
| 4 | 53.40 (52.75) | 205.57 | 0.201 | 528.7 / 529.5 | 0.02 / 57.75 | 115.69 | **PASS** |
| 8 | 40.14 (38.05) | 301.10 | 0.294 | 300.0 / 302.2 | 0.03 / 68.47 | 115.74 | **PASS** |
| 16 | 33.19 (31.74) | 501.53 | 0.490 | 434.2 / 437.4 | 0.02 / 85.93 | 115.72 | **PASS** |
| 32 | 25.22 (24.08) | 759.18 | 0.741 | 645.8 / 654.3 | 0.02 / 111.71 | 115.69 | **PASS** |
| 48 | 20.66 (20.00) | 943.57 | 0.921 | 899.4 / 908.6 | 0.01 / 133.91 | 115.71 | **PASS** |
| 64 | 18.01 (17.26) | 1,084.49 | 1.059 | 1,117.6 / 1,131.7 | 0.01 / 154.32 | 115.73 | **PASS** |
| **80** | **16.20 (15.40)** | **1,207.41** | **1.179** | **1,361.5 / 1,376.5** | **0.01 / 172.48** | **115.72** | **PASS (MAX GOODPUT ON)** |
| 96 | 14.49 (13.61) | 1,279.67 | 1.250 | 1,594.2 / 1,617.3 | 0.01 / 192.03 | 115.74 | FAIL (`<15/u`) |
| 126 | 11.89 (11.41) | **1,410.23** | 1.377 | 1,796.6 / 2,246.8 | 0.01 / 219.86 | 115.76 | FAIL (`<15/u`, `>2s`) |

---

## 3. Context Depth Sweep (`0K → 1M`, Thinking OFF & ON)

| Target Depth | Prompt Tokens | Cold Prefill (tok/s) | Cold TTFT (s) | Cached TTFT (s) | Cache Hit | Cached Eff. Prefill (tok/s) | Decode @ Depth (tok/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0K | 36 | 264.1 | 0.136 | — | — | — | 110.8 |
| 16K | 13,793 | 13,180.9 *(15,110.4 ON)* | 1.046 | 0.217 | 97% | 63,510 | 140.1 |
| 32K | 27,654 | 14,344.9 *(15,599.2 ON)* | 1.928 | 0.256 | 96% | 108,163 | 138.1 |
| 64K | 55,476 | 14,860.3 *(16,385.7 ON)* | 3.733 | 0.197 | 100% | 281,985 | 125.0 |
| **128K** | **110,799** | **16,297.1** | **6.799** | **0.204** | **100%** | **544,395** | **137.7** |
| 256K | 221,612 | 16,147.1 | 13.725 | 0.223 | 100% | 993,336 | 120.9 |
| 512K | 443,621 | 15,860.5 | 27.970 | 0.225 | 100% | 1,972,733 | 118.0 |
| **1M** | **846,432** | **14,743.7** | **57.410** | **0.289** | **100%** | **2,930,007** | **130.1** |

Peak GPU VRAM per rank across all depths up to `1M` (`846,432` tok): **`116.12 GiB`**, **`0.0 MiB` swap delta**, **`0` OOM / spill**.

---

## 4. OpenLLMs Intelligence Index v1, Quality & Verification Gates

| Benchmark / Gate | Wave 12 Final Result | Notes |
|---|---|---|
| **OpenLLMs IQ v1 `max` (`1,108` items, `20K` cap)** | **`90.02 / 100`** (`144.54m` @ `538.2 comp tok/s`) | HE `99.39%`, APPS `80.00%`, AIME `96.67%` (`58/60`), GPQA `90.40%`, MMLU-Pro `87.00%`, BFCL `78.91%`, IFEval `97.74%`, `0/0/0/0/0` integrity |
| **OpenLLMs IQ v1 `low` (`1,108` items, `8K` cap)** | **`88.11 / 100`** (`54.91m` @ `514.5 comp tok/s`) | HE `98.78%`, APPS `76.67%`, AIME `83.34%`, GPQA `89.39%`, MMLU-Pro `88.00%`, BFCL `82.42%`, IFEval `98.15%`, `0/0/0/0/0` integrity |
| **Matched Decode KL & PPL** | **`0.02689 nats`** (`-74.7%` vs W11) · **`1.1162` PPL** | Matches lossless `1.1184` PPL; `0` CJK leaks at `T=1.0, p=1.0` |
| **OpenAI API & Tool Gate** | **`20/20 PASS`** | Includes `sampling_t1_p1_no_cjk (cjk=0)`, `tool_parallel`, `json_object`, `logprobs_top5` |
| **RULER (`16K–128K`)** | **`16/16 (100%)` MN · `4/4 (100%)` QA** | `12/12 (100%)` near-AGG |
| **Structured JSON & Tools (Suite)** | **`12/12` JSON + `8/8` Tools (`100%`)** | `off/on × short/long` |
| **Spot Checks & Long-Out** | **`12/12` Spot (`6/6` OFF + `6/6` ON) · `4K/8K` PASS** | OFF `152.5 tok/s` (`rep16=0.0`), ON `152.4 tok/s` (`8,216 tok`, `rep16=0.0064`) |
| **Formal CUDA & Rust Proofs** | **100% PASS** | `wave12_invariants_test`, `spec_batch_test` (`39.9M` checks), `dsfront cargo test` (`53/53`), `wave12_gate.py` (`7/7`) |

</details>
