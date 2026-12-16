# Live Acceptance & Performance Verification (`PROFILE=balanced`, post-PR #18 & PR #19)

**Date:** 2026-12-15
**Stack:** `DeepSeek-V4.1-Flash-1214` (+ simultaneous `DeepSeek-V4.1-Flash-1214-a4.0` overlay) on 4× NVIDIA DGX Spark (GB10, TP=4, switchless 2×200G ConnectX-7 hairpin), `PROFILE=balanced` (`DEC_FP4=0`, `WIDE_FP4=0`, `OEA=4,12,9`, `FQ_RENORM=0`, PR #37 Engram `iowq_affinity`, MiaAI-Lab PR #18 vision warm-up, MiaAI-Lab PR #19 `SessionTable::unplan()` + `PlanGuard`).
**Raw sweep artifact:** [`perf-sweep-post-pr18-pr19.json`](perf-sweep-post-pr18-pr19.json)

---

## 1. Acceptance Tests

| Suite / Check | Result | Verified Behavior |
| :--- | :---: | :--- |
| `smoke.sh` (`DeepSeek-V4.1-Flash-1214`) | **PASS (3/3)** | Thinking OFF `130.9 eff tok/s` (`256 tok / 1.96s`); Thinking ON `'13'` (`0.43s`); Tool call `get_weather` (`0.56s`) |
| `smoke.sh` (`DeepSeek-V4.1-Flash-1214-a4.0`) | **PASS (3/3)** | Thinking OFF `131.7 eff tok/s` (`256 tok / 1.94s`); Thinking ON `'13'` (`0.37s`); Tool call `get_weather` (`0.42s`) |
| `wave12_gate.py` | **PASS (6/6)** | Both models advertised; `0` CJK leaks across `3,674` chars (`T=1.0, top_p=1.0`); `CERT=2` bit-exact seed determinism (`498/498` match); non-empty thinking reserve; parallel tool calls (`0` DSML leaks); strict JSON schema |
| `validate.py` | **PASS (6/6)**\* | `text` (`0.1s`), `thinking` (`391`), `tool call` + `tool result`, `image` (`'Yellow circle'`), `21.9K` long-prompt needle (`'8638'`, `1.7s`). \*`concurrent == solo` differed (`3/8`), expected under `PROFILE=balanced` (`OEA=4,12,9` batch-reroutes multi-session decode; bit-exact only in `PROFILE=lossless`) |
| `toolcheck.py` | **PASS** | Typed JSON array arg `add_tags({"doc_id": 42, "tags": ["urgent", "finance", "q3"]})` |
| `end_of_turn.py` | **PASS** | `0/48` replies cut by `max_tokens` |
| `prompt_reuse.py` | **PASS** | `33K` prompt: `2.8s` cold → `0.5s / 0.4s / 0.4s` (`99%` KV cache hit across interleaved conversations) |
| **PR #18 Vision warm latency** | **PASS** | `dsgx10-vision` startup warm-up (`11.0s`); warm 128×128 PNG → `'Blue'` in **`0.343s`** end-to-end (`201` prompt tok) |
| **PR #19 Cancel / abort cleanup** | **PASS** | `67/67` Rust `cargo test --lib` passing + 4 abrupt mid-stream socket drops → `requests_running=0`, `requests_waiting=0`, `0` leaked sessions |
| `anthropiccheck.py` + chunked POST | **PASS (7/7)** | `message`, `count_tokens` (`43 vs 42`), streaming `tool_use` (49 SSE events), `tool_result`, `stop_sequences`, `400 invalid_request_error`, authenticated `Transfer-Encoding: chunked` |
| Claude Code (`claude-ds`) CLI smoke | **PASS** | End-to-end Claude Code → Anthropic `/v1/messages` bridge → 4× DGX Spark ring |

---

## 2. Performance Benchmarks

### A. `tools/bench/bench.py` (`T=0.0`, thinking OFF, 512 output tokens)

| Workload | Throughput | Runs |
| :--- | :---: | :--- |
| **Code (`c=1`, 3-run median)** | **`141.0 tok/s`** | `[141.9, 141.0, 140.6]` |
| **Chat (`c=1`, 3-run median)** | **`79.2 tok/s`** | `[93.7, 79.2, 77.2]` |
| **Distinct 16 users (`c=16`)** | **`456.1 tok/s`** | `8,192` tokens in `18.0s` |

### B. Decode Concurrency (`T=0.6`, thinking ON `effort=25`, 256 output tokens/user)

| Concurrency | Aggregate Decode | Aggregate Wall | Per-User | Median TTFT | Wall |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`c=1`** | **`114.3 tok/s`** | `105.6 tok/s` | `114.3 tok/s` | `0.183s` | `2.42s` |
| **`c=2`** | **`155.6 tok/s`** | `147.5 tok/s` | `81.2 tok/s` | `0.348s` | `3.47s` |
| **`c=4`** | **`179.2 tok/s`** | `163.1 tok/s` | `50.2 tok/s` | `0.562s` | `6.28s` |
| **`c=8`** | **`246.1 tok/s`** | `236.8 tok/s` | `33.6 tok/s` | `0.327s` | `8.65s` |
| **`c=16`** | **`410.9 tok/s`** | `391.3 tok/s` | `29.2 tok/s` | `0.501s` | `10.47s` |
| **`c=32`** | **`594.9 tok/s`** | `562.9 tok/s` | `21.6 tok/s` | `0.787s` | `14.55s` |
| **`c=64` (Think ON, `T=0.6`)** | **`840.9 tok/s`** | `765.2 tok/s` | `15.4 tok/s` (`13.2` min) | `1.937s` (`2.182s` max) | `21.41s` (`64/64 ok`) |
| **`c=64` (Think OFF, `T=0.0`)** | **`882.1 tok/s`** | `853.9 tok/s` | `15.5 tok/s` (`13.8` min) | **`0.621s`** (`0.630s` max) | `19.19s` (`64/64 ok`) |

*(Under `PROFILE=balanced`, thinking-ON multi-session steps use `DSGB10_THINK_EXACT=3` + exact FP8 wide; thinking-OFF `distinct 16` hits `456.1 tok/s`.)*

### C. Cold & Warm Prefill (`8K` → `256K`)

| Context | Actual Tokens | Cached | TTFT | Prefill Speed |
| :---: | :---: | :---: | :---: | :---: |
| **8K (cold)** | `7,873` | `0` | `1.508s`\* | `5,221 tok/s` |
| **32K (cold)** | `31,502` | `0` | `2.194s` | **`14,355 tok/s`** |
| **64K (cold)** | `63,005` | `0` | `4.076s` | **`15,458 tok/s`** |
| **128K (cold)** | `126,031` | `0` | `8.898s` | **`14,164 tok/s`** |
| **256K (cold)** | `252,141` | `0` | `18.348s` | **`13,742 tok/s`** |
| **256K (warm)** | `252,143` | `252,014` (`99.95%`) | **`0.186s`** | **`1.36M eff tok/s` (`98.6×` faster)** |

*(\*8K ran immediately after `c=32` KV eviction; 32K–256K held steady at `13.7K–15.5K tok/s`.)*
