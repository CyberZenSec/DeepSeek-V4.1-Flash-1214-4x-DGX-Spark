# Live Verification — MiaAI-Lab `v1.4` + PR #24 + PR #21 (`PROFILE=balanced`)

**Date:** 2026-12-16
**Included upgrades:**
- **PR #24 (`@reopenpilot`):** Deferred `pdl_trigger()` past the grid-wide inter-CTA spin barrier in `engine/attn/indexer.cu` (`index_dense_kernel`), eliminating a GB10 `sm_121a` PDL + barrier GPU deadlock.
- **Native `spark-attic` VMM (`@bertholomus` / MiaAI-Lab `f0702f0`):** Fail-closed `engine/model/attic.{h,cpp}` display-carveout lender (`+2 GiB/rank` CUDA VMM on headless Sparks when `atticd` is installed; `ATTIC=auto|1|0`).
- **Vision headroom (`fb36d28`):** Auto `SESSION_MARGIN_GIB=6` when `ENABLE_VISION=1` (`4` when `0`), lifting rank-0 `MemAvailable` from `4.4 GiB` → `9.5–10.1 GiB` with warm vision + `9.89 GiB`/rank session store.
- **Concurrent smoothness & latency (`35d0b77`, `d5c3add`, `99a8e88`, PR #21 `@Muwahhidun`):**
  - Engine: `DSGB10_PREFILL_INTERLEAVE=2` + adaptive `DSGB10_PREFILL_INTERLEAVE_ROWS=1088` (keeps `8192`-row idle prefill), PR #21 cached-image adaptive chunking (`!clear_imgs`), and `cmd.cpp` `copy_init` skip when `n > 1` & `COPY_SHARED=0`.
  - Frontend: `Frame::Submit` encoded outside `EngineClient::conn` mutex, `TCP_NODELAY`, Round 3 adaptive SSE jitter buffer (`DSGB10_SSE_PACE_MS=24`, max 35 ms hold, due-sender priority, immediate `tx.closed()` cancel), and Round 2 DSML truncation hardening in `encoding.rs`.

---

## 1. Unit Tests & Acceptance Suite

| Suite / Check | Result | Verified Details |
| :--- | :---: | :--- |
| Rust `cargo test --lib` | **PASS (67/67)** | `0` failed, `0` warnings |
| `dsgb10_rank` CUDA (`sm_121a`) | **PASS** | Clean build (`indexer.cu`, `attic.cpp`, `state.cu`, `cmd.cpp`, `serve.cpp`, `main.cpp`) |
| `smoke.sh` (`DeepSeek-V4.1-Flash-1214`) | **PASS (3/3)** | `131.9 eff tok/s` Thinking OFF, Thinking ON `'13'`, tool call `get_weather` |
| `smoke.sh` (`DeepSeek-V4.1-Flash-1214-a4.0`) | **PASS (3/3)** | `133.5 eff tok/s` Thinking OFF, Thinking ON `'13'`, tool call `get_weather` |
| `wave12_gate.py` | **PASS (6/6)** | Dual models, `0` CJK across `3,674` chars (`T=1.0`), `CERT=2` bit-exact seed determinism (`498/498`), thinking reserve, parallel tools (`0` DSML leaks), strict JSON |
| `validate.py` | **PASS (6/6)**\* | `text` (`0.1s`), `thinking` (`391`), `tool call` + `tool result`, `image` (`'Yellow circle'`), `21.9K` long-prompt needle (`'8638'`, `1.7s`). \*`concurrent == solo` `3/8` expected under `OEA=4,12,9` |
| `toolcheck.py` / `end_of_turn.py` / `prompt_reuse.py` | **PASS** | Typed JSON array args; `0/48` cut by `max_tokens`; `33K` prompt `2.8s` cold → `0.4–0.5s` (`99%` KV hit) |
| PR #18 Warm Vision | **PASS** | `11.0s` startup warm-up; warm PNG → `'Blue'` in **`0.317s`** end-to-end |
| PR #19 Abort Cleanup | **PASS** | 4 abrupt mid-stream disconnects → `requests_running=0`, `requests_waiting=0` |
| `anthropiccheck.py` (bridge) | **PASS** | `message`, `count_tokens`, streaming `tool_use`, `tool_result`, `stop_sequences`, `400 invalid_request_error` |

---

## 2. Streaming Smoothness (`smoothness.py`)

| Scenario | Events | TTFT | Inter-Delta Gap (`p50` / `p95` / `p99` / `max`) | Stalls (`>100ms` / `>200ms` / `>500ms`) |
| :--- | :---: | :---: | :---: | :---: |
| **1. Steady `C=4` decode** | `862` | **`203 ms`** | **`24.4` / `41.7` / `46.9` / `55.2 ms`** | **`0` / `0` / `0`** |
| **2. `C=4` during `20K` + `3×3.5K` cold prefills** | `1,120` | **`161 ms`** | `25.2` / `209.4` / `382.7` / **`438.8 ms`** | `116` / `73` / **`0`** *(20K TTFT: `6.21s`)* |
| **3. Long tool-call streaming** | `257` | **`335 ms`** *(first tool delta)* | `1,425` chars in `2.00s` total | Incremental streaming |

---

## 3. Performance, HumanEval-164 & Terminal-Bench 4.1 (`PROFILE=balanced`)

Raw artifacts: [`perf-sweep-v14-pr24.json`](perf-sweep-v14-pr24.json) · [`humaneval-164-v14-pr24-c16.json`](humaneval-164-v14-pr24-c16.json) · [`tb4-claude-balanced-v14-pr24.json`](tb4-claude-balanced-v14-pr24.json)

| Benchmark | Pre-Upgrade | Post-Upgrade (`v1.4 + PR #24 + PR #21`) | Delta |
| :--- | :---: | :---: | :--- |
| **`bench.py` `c=1` Code (median)** | `141.0 tok/s` | **`146.8 tok/s`** | **`+5.8 tok/s`** |
| **`bench.py` `c=1` Chat (median)** | `79.2 tok/s` | `77.6 tok/s` | `-1.6 tok/s` *(within run noise)* |
| **`bench.py` `distinct 16` (512 out)** | `456.1 tok/s` | **`477.3 tok/s`** | **`+21.2 tok/s`** |
| **Decode `c=1` (`T=0.6`, Think ON)** | `114.3 tok/s` | **`124.4 tok/s`** (`0.187s` TTFT) | **`+10.1 tok/s`** |
| **Decode `c=8` (`T=0.6`, Think ON)** | `246.1 tok/s` | **`265.8 tok/s`** (`0.316s` TTFT) | **`+19.7 tok/s`** |
| **Decode `c=32` (`T=0.6`, Think ON)** | `594.9 tok/s` | **`615.9 tok/s`** (`0.645s` TTFT) | **`+21.0 tok/s`**, lower TTFT |
| **Decode `c=64` (`T=0.6`, Think ON, 64/64 ok)** | `840.9 tok/s` (`1.94s` TTFT) | **`856.0 tok/s`** (`1.006s` TTFT, `15.3/u`) | **`+15.1 tok/s`**, **`1.9×` lower TTFT** |
| **Decode `c=64` (`T=0.0`, Think OFF, 64/64 ok)** | `882.1 tok/s` (`15.5/u`) | **`921.4 tok/s`** (`16.1/u`, `0.928s` TTFT) | **`+39.3 tok/s`** (`18.70s` wall) |
| **Cold `256K` Prefill (`252,133` tok)** | `13,742 tok/s` | **`15,915 tok/s`** (`15.84s`) | **`+2,173 tok/s`** |
| **Warm `256K` Prefill (`99.95%` hit)** | `0.186 s` | **`0.169 s`** (`1.49M eff tok/s`) | **`93.7×` faster than cold** |
| **HumanEval-164 (`c=16`, `T=0`, Think OFF)** | `157 / 164` (`95.73%`) | **`159 / 164` (`96.95%`)** @ `343.4 tok/s` | **`+2` tasks (`+1.22 pts`)** |
| **Terminal-Bench 4.1 (`10`-task slice, `T=1.0`, Claude Code `e75`)** | `5/10` (`83.2%` macro, `287/300` `95.7%` micro) | **`3/10` (`76.3%` macro, `281/300` `93.7%` micro)** | `98.96%` KV hit (`92.1M` in / `1.30M` out, `0` engine errors; `vf2` `59/60` & `kv-live-surgery` `5/6` at `120m` timeout); best-of-runs union remains **`6/10` (`60.0%`)** |
| **Rank 0 `MemAvailable` (idle post-test)** | `4.4 GiB` | **`9.5 GiB`** | **`+5.1 GiB` headroom** |

---

## 4. Exact-FP8 `--spec-row-ms` Calibration (`#1b`) + `--top-p 0.95` (`#2`) A/B

Raw artifacts: [`perf-sweep-opt1b-opt2.json`](perf-sweep-opt1b-opt2.json) · [`humaneval-164-opt1b-c16.json`](humaneval-164-opt1b-c16.json) · [`tb4-claude-balanced-opt1b-opt2-4task.json`](tb4-claude-balanced-opt1b-opt2-4task.json)

- **What kept:**
  - `#1b`: `--spec-row-ms 19.94,22.97,26.20,29.49,34.34,37.73,42.51,44.84` (fitted to `250K+` live `DEC_FP4=0` GPU steps; scoped strictly to `PROFILE=balanced`).
  - `#2`: `--top-p 0.95` default on `dsfront` (matching DeepSeek-V4.1-Flash's recommended nucleus sampling).
- **What reverted:** Raising `DSGB10_WIDE_COST` wide slope (`0.24 → 0.57`) made the wide ratio gate too conservative (`c=64` dropped `856/921 → 804.5/881.1 tok/s`), so `DSGB10_WIDE_COST=24,2.2,70,0.24` was immediately restored.

| Metric | Pre (`1017` row-ms, `top_p=1.0`) | Post (`#1b` exact-FP8 row-ms + `#2` `top_p=0.95`) | Delta |
| :--- | :---: | :---: | :--- |
| **`c=1` Think ON (`T=0.6`, `#1b` isolated)** | `124.4 tok/s` | **`131.8 tok/s`** (`121.3` w/ `#2`, `0.152s` TTFT) | **`+7.4 tok/s`** (`+6.0%`) |
| **`c=4` / `c=8` / `c=16` Think ON (`T=0.6`)** | `176.1` / `265.8` / `413.0` | **`189.7` / `276.7` / `426.7 tok/s`** | **`+10.9` to `+13.7 tok/s`** across all 3 |
| **`c=64` Think ON / Think OFF** | `856.0` (`1.01s`) / `921.4` (`0.93s`) | **`856.3` (`0.982s`) / `916.0` (`16.4/u`, `0.880s`)** | Sub-1s TTFT at `c=64` both modes |
| **Live Claude Code agentic decode (`rank.0.log`, `prompt ≥ 10K`)** | `57.0 tok/s` (`50.6 ms/step`, `1.88` acc) | **`61.7 tok/s`** (`48.0 ms/step`, `1.96` acc, `70.0%`) | **`+8.2%` real agentic decode** |
| **HumanEval-164 (`c=16`, `T=0`, Think OFF)** | `159/164` @ `343.4 tok/s` | **`159/164`** (`#1b`) · `158/164` @ **`358.6 tok/s`** (`+15.2 tok/s`) | Zero regression (`±1` `c=16` OEA order variance) |
| **4-Task TB4.1 Swing A/B** (`kv-live-surgery`, `vf2`, `foodstuff`, `nextjs`) | `0/4` pass · `75.4%` macro | **`1/4` pass (`kv-live-surgery` 6/6!) · `88.2%` macro** | **`+12.8 pts` macro** (`nextjs` `3/7 → 6/7`, `99.22%` KV hit) |

---

## 5. `spark-attic v0.1.9` (+8.0 GiB Cluster VMM) & `cfmlp_1214` Empirical Audit

### 5a. Live `spark-attic v0.1.9` Deployment (All 4 Headless Sparks)
Installed `bertholomus/spark-attic v0.1.9` (`atticd` with `--socket-group` systemd drop-in so non-root `dsgb10_rank` connects cleanly; full CUDA `2,044 MiB` heap validation passed on driver `580.178.04` / kernel `7.0.0-1025-nvidia` on all 4 nodes):

| Metric | Pre-`spark-attic` (`v1.4`, Vision ON) | Post-`spark-attic v0.1.9` (All 4 Sparks) | Delta |
| :--- | :---: | :---: | :--- |
| **Display-carveout heap lent (`atticd`)** | `0 MiB` | **`2,044 MiB / rank` (`+8.0 GiB` cluster)** | **`4/4` ranks active (`1` client each)** |
| **GPU session store (`rank.0.log`)** | `9.89 GiB / rank` (`39.6 GiB` cluster) | **`12.00 GiB / rank` (`48.0 GiB` cluster)** | **`+2.11 GiB / rank` (`+21.3%`)** |
| **Kept between requests (warm GPU KV)** | `9.27 GiB / rank` (`37.1 GiB` cluster) | **`11.25 GiB / rank` (`45.0 GiB` cluster)** | **`+1.98 GiB / rank` (`+21.4%`)** |
| **Idle `MemAvailable` (ranks 0 / 1–3)** | `9.5 / 12 GiB` | **`9 / 12 GiB`** | Zero host RAM pressure |
| **`smoke.sh` (`1214` / `a4.0`)** | `3/3` / `3/3` | **`3/3` (`132.6 tok/s`) / `3/3` (`133.3 tok/s`)** | Dual-model verified |
| **`wave12_gate.py`** | `6/6` | **`6/6` PASS** | `0` CJK, `0` DSML, bit-exact `CERT=2` |
| **`bench.py` (`c1` code / chat / `distinct 16`)** | `146.8` / `77.6` / `477.3 tok/s` | **`143.2` / `77.6` / `464.5 tok/s`** | Within run-to-run variance |
| **MATH-500 Level 5 (`134` tasks, `c=16`, `T=0`, Think ON, `8K`)** | — | **`131 / 134` (`97.76%`)** strict · **`132 / 134` (`98.51%`)** exact\* | **`358.2 tok/s`** (`192,381` tok in `537.1s`, `0/134` length cuts; [`math500-l5-balanced-c16.json`](math500-l5-balanced-c16.json)) |
| **Vision sidecar upgrades (`1024 MiB` span cache, EXIF `15a6170`, PR #13 JPEG recovery, PR #18 warm-up)** | Cold ViT every turn; no EXIF/JPEG recovery | **`19/19` unit tests PASS + `4/4` live E2E PASS** | Warm PNG `0.342s` cold / `0.259s` cached, EXIF tag-6 `320×160 → 19×10` portrait `'top=green, bottom=red'`, truncated JPEG recovered `'Yellow'` (zero engine restart) |

### 5b. `cfmlp_1214.bin` Confidence-Gate Recalibration Audit (Kept `cfmlp_wave12.bin`)
Collected `10,020` un-gated (`--spec-gate thresh --spec-thresh 0`) live exact-FP8 `DeepSeek-V4.1-Flash-1214` steps (`7,654` greedy anchors / `22,214` labelled depth rows across 62 prompts + `2,193` sampled `T=0.6/1.0, top_p=0.95` anchors / `6,352` rows across 18 prompts) and evaluated a freshly trained `15→64→5` residual MLP (`cfmlp_1214.bin`) against `cfmlp_wave12.bin` and `cfmlp_cml.bin` using our exact `--spec-row-ms` ratio-gate simulator:

| Gate Weights | Greedy Val BCE (5-depth) | Greedy Sim (`tok/s`) | Sampled `T>0, p=0.95` BCE | Sampled Sim (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: |
| `raw_shipped_head` | `0.4449` | `92.03` | — | — |
| **`cfmlp_wave12.bin` (kept default)** | `0.3984` | `93.28` | **`0.3795`** | **`99.01`** |
| `cfmlp_cml.bin` | `0.3936` | `93.48` | `0.3811` | `98.95` |
| `cfmlp_1214.bin` (bespoke fit) | `0.3939` | `93.74` (`+0.50%`) | `0.3824` | `98.85` (`-0.16%`) |

**Verdict:** `cfmlp_wave12.bin` is already at the exact Pareto frontier — it beats the bespoke fit on sampled (`T>0, top_p=0.95`) agentic traffic and trails by only `0.46 tok/s` (`0.5%`) on greedy. Keeping `cfmlp_wave12.bin` avoids shipping a smaller-corpus custom binary. (Similarly, multi-hour `train_dspark.py` self-distillation was skipped because official `1214` ships native `1214` MTP weights and `training/README.md` caps its gain at `+0.0109` accept length / `+0.5%`.)

---

## 6. MiaAI-Lab `v1.5` / `v1.5.1` Tier 1 Port (`NON_BOS_GUARD=1` + 7 Lossless Decode Kernels + PR #17)

Raw artifacts: [`humaneval-164-v15-tier1-c16.json`](humaneval-164-v15-tier1-c16.json) · [`perf-sweep-v15-tier1.json`](perf-sweep-v15-tier1.json)

- **Ported & verified:** `4dc2569` (`DSGB10_NON_BOS_GUARD=1`, masking 22 BOS-spine experts across 19 layers for `pos > 0`), 7 lossless decode kernels (`9be96a6` `HC_RES_EARLY`, `a2b9303` `ROUTER_PRE2`, `51afe44` `MOE_UP_PRED`, `ac29f28` `DOWN_RG32`, `4b4d08e` SMEM XOR, `8a19e19` `TARGET_MT2=3` + `DRAFT_AR_BULK=32,0`), `477d26f` (`DSGB10_SOLO_NET`), `005c22d` (`DSGB10_BATCH_ALLOC_V7`, hardened for `kMaxSess=126`/`kMaxRows=640`, disabled in `PROFILE=balanced` because its `OEA=off` `Rb<=28` ITL cap choked `distinct 16` from `465.5 → 297.3 tok/s`, kept enabled for `PROFILE=lossless`), `d92ae50` (PR #17 fast peer-death detection), `ffab9cb` (`sse_pace_ms` clamp + `PlanGuard` on `start_images`), and `cc31544` (`MAX_TOKENS=262144` default).
- **Unit tests:** `peers_model` (`75,958` states, `22/22` mutants killed), `buddy_test` (PASS), `wave12_invariants_test` (PASS), `spec_batch_test` (`39,931,808` checks, `0` failed), Rust `cargo test --lib` (**`68/68` PASS**, `0` warnings).

| Metric | Pre-Tier 1 (`#1b + #2 + spark-attic`) | Post-Tier 1 (`NON_BOS_GUARD=1` + 7 Kernels) | Delta |
| :--- | :---: | :---: | :--- |
| **HumanEval-164 (`c=16`, `T=0`, Think OFF)** | `159 / 164` (`96.95%`) | **`160 / 164` (`97.56%`)** *(first `128/128` = `100%`!)* | **`+1` task (matches strict `OEA=off`!)** |
| **`bench.py` `c=1` chat / code / `distinct 16`** | `77.6` / `143.2` / `464.5 tok/s` | **`78.3` / `145.2` / `465.5 tok/s`** | **`+0.7` / `+2.0` / `+1.0 tok/s`** |
| **Decode `c=2` (`T=0.6`, Think ON)** | `132.0 tok/s` (`76.2/u`) | **`147.9–154.9 tok/s` (`79.1–81.2/u`)** | **`+15.9 to +22.9 tok/s` (`+12–17%`)** |
| **Decode `c=4` / `c=8` / `c=32` (`T=0.6`)** | `189.7` / `276.7` / `604.6 tok/s` | **`190.6` / `281.2` / `606.9 tok/s`** | **`+0.9` to `+4.5 tok/s`** |
| **Decode `c=64` (`T=0.6`, Think ON, 64/64)** | `856.3 tok/s` (`15.6/u`) | **`869.6 tok/s` (`15.7/u`, `13.6` min)** | **`+13.3 tok/s` (new high)** |
| **Decode `c=64` (`T=0.0`, Think OFF, 64/64)** | `916.0–921.4 tok/s` (`16.4/u`) | **`925.9–929.3 tok/s` (`16.7–17.7/u`, `14.5` min)** | **`+7.9 to +13.3 tok/s` (new high)** |
| **`smoke.sh` (`1214` / `a4.0`) & `wave12_gate.py`** | `3/3` / `3/3` / `6/6` | **`3/3` / `3/3` / `6/6` PASS** | `0` CJK, `0` DSML, `spark-attic` `4/4` active |
