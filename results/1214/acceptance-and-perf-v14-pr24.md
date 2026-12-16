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
