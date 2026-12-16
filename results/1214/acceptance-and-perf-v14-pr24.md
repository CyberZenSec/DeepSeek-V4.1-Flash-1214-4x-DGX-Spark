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

## 3. Performance Regression Check (`PROFILE=balanced`)

| Benchmark | Pre-Upgrade | Post-Upgrade | Delta |
| :--- | :---: | :---: | :---: |
| **`bench.py` `c=1` Code (median)** | `141.0 tok/s` | **`146.8 tok/s`** | **`+5.8 tok/s`** |
| **`bench.py` `c=1` Chat (median)** | `79.2 tok/s` | `77.6 tok/s` | `-1.6 tok/s` *(within run noise)* |
| **`bench.py` `distinct 16` (512 out)** | `456.1 tok/s` | **`477.3 tok/s`** | **`+21.2 tok/s`** |
| **`c=64` Think ON (`T=0.6`, 64/64 ok)** | `840.9 tok/s` (`1.94s` TTFT) | **`835.1 tok/s` (`0.937s` TTFT)** | **`2.1×` lower TTFT**, faster wall (`20.55s` vs `21.41s`) |
| **`c=64` Think OFF (`T=0.0`, 64/64 ok)** | `882.1 tok/s` (`15.5/u`) | **`876.1 tok/s` (`15.8/u`)** | Faster wall (`19.04s` vs `19.19s`) |
| **Cold `256K` Prefill (`256,294` tok)** | `13,742 tok/s` | **`15,246 tok/s`** (`16.81s`) | **`+1,504 tok/s`** |
| **Warm `256K` Prefill (`99.95%` hit)** | `0.186 s` | **`0.188 s`** (`1.36M eff tok/s`) | Parity (`89.4×` faster than cold) |
| **Rank 0 `MemAvailable` (idle post-test)** | `4.4 GiB` | **`9.5 GiB`** | **`+5.1 GiB` headroom** |
