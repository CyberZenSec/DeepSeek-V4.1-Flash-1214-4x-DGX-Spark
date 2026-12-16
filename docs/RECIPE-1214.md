# DeepSeek-V4.1-Flash-1214 Production Recipe (4× NVIDIA DGX Spark)

This repository packages the validated **DeepSeek-V4.1-Flash-1214** stack on a 4× NVIDIA DGX Spark (GB10 `sm_121a`, 128 GiB unified each, TP=4, switchless 2×200G ConnectX-7 hairpin) ring, built first on **Patrick Moorhead's [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4) (Pico v2)** (over Andy Shu's `blaesus/dsgx10`), together with `bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark` Wave 12 (`3448989`) and `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks` `v1.3` upgrades.

![Architecture & Specs Overview](assets/01-overview-specs.png)

## Selected Production Configuration

```bash
PROFILE=balanced
MODEL_REPO=deepseek-ai/DeepSeek-V4.1-Flash-1214
MODEL_NAME=DeepSeek-V4.1-Flash-1214
SLOTS=64
BIG_SLOTS=0
KV_UNITS=112
WIDE_ROWS=256
ENABLE_VISION=1
PICO_FRONT_EXTRA="--thinking --effort 25 --max-image-rows 80000 --max-image-rows-in-flight 80000 --max-body-mb 128"
MS_SET="HOST_WFE=7 PREFILL_INTERLEAVE=2"
```

> **Why `PROFILE=balanced` is now the default:** Combines exact FP8 low-concurrency decode (`DEC_FP4=0`, `DEC_GATE=0`) and exact FP8 wide (`WIDE_FP4=0`) with MiaAI-Lab's lossless-accuracy **`OEA=4,12,9`** (keeps top-4 experts exact, `THINK_OEA=4,12`, `FQ_RENORM=0`), Wave 12's **`15.6–15.9K tok/s`** cold prefill, Wave 12's 100%-lossless ratio draft gate (`cfmlp_wave12.bin`), and **PR #37 Engram `iowq_affinity`** (which cut `c=8..32` TTFT by **3.6–4.4×**). Scored **`5/10` (`50.0%`) full pass, `83.2%` macro, and `287/300` (`95.7%`) micro sub-tests** (`0` timeouts, `0` exceptions, `44.8m` avg wall, `99.05%` KV cache hit) on the full 10-task Terminal-Bench 4.1 slice — beating `PROFILE=lossless` (`3/10`, `74.1%` macro, `269/300` micro, `52.2m` avg) with **`0` tasks regressed**, plus **`157/164` (`95.73%`) HumanEval-164 at `c=16` (`355.7 tok/s`)** while running **`+25–54%` faster at `c=1` (`125–154 tok/s`)**, **`+37–66%` faster at `c=8..16` (`342 / 555 tok/s`)**, **`+47%` faster at `c=32` (`691 tok/s`)**, and **`+35%` faster on cold prefill (`15.6–15.9K tok/s`)**. Set `PROFILE=lossless` if you need strict `0.0000` KL bit-exactness at `c≥8`, or `PROFILE=max-speed` for maximum raw synthetic throughput.

> **Why `PROFILE=lossless` is now the default:** On our 63-trial **Terminal-Bench 4.1 (`terminal-bench-cpu-only`)** agentic evaluation (see below), switching from `PROFILE=max-speed` (`WIDE_FP4=15`) to exact FP8 **`PROFILE=lossless`** + `256K` `max_tokens` raised Claude Code `e75` macro unit-test accuracy by **`+16.7` points** (`57.4%` → **`74.1%`**, `89.7%` micro, `0` timeouts, `0` thinking-reserve cutoffs) while finishing **faster** end-to-end (`47.0m` vs `48.8m` average wall time, `-27%` wall time on the controlled 3-task A/B) because exact weights emit `14–38%` fewer meandering/retry tokens while still sustaining `116–149 tok/s` at `138K` context (`99.3%` KV cache hit). Set `PROFILE=max-speed` + `MS_SET="HOST_WFE=7 PREFILL_INTERLEAVE=2 WIDE_FP4=15"` only if maximizing raw `c=16..32` synthetic throughput.

### Model, Quantization & Memory Footprint
- **Checkpoint:** `deepseek-ai/DeepSeek-V4.1-Flash-1214` (40 layers, 384 routed MoE experts + 1 shared, top-6 active, 64 attention heads, 4 KV-source layers `[2, 8, 14, 20]` with 2× compression + 128-tok SWA + TopK-512 sparse indexer, 2 Engram layers `[1, 14]`, 3-layer DSpark MTP block drafter, 32-layer Vision encoder).
- **Quants & Weights:** Native **FP4 MoE** (`32×32` `ue8m0` scales) + **FP8** (`ue8m0`) attention/dense + **BF16** norms/router/LM-head — **`72.38 GiB/rank` (`289.5 GiB` cluster)**, with `DEC_FP4=15`, `WIDE_FP4=15`, `DRAFT_FP4=79` (100% lossless), and `CERT=2` bit-exact LM-head. **Zero MoE expert pruning** and **exact draft verification** at all temperatures.
- **Context & Dynamic Buddy KV Pool (PR #15):** `1,048,576` (**1M**) max context/session (YaRN 16×); **`112` × 64K dynamic buddy KV units = `7.34M` active GPU tokens** shared across `64` logical slots + **`32 GiB/rank` (`128 GiB` cluster) persistent NVMe spill**.

## Live Concurrency Decode Scaling (`c=1` → `c=64`)

![Decode Scaling c=1 to c=64](assets/02-decode-c1-to-c32.png)

Measured live on the default **`PROFILE=balanced`** stack (`DEC_FP4=0` exact FP8 decode, `WIDE_FP4=0` exact FP8 wide, `OEA=4,12,9`, `FQ_RENORM=0`, PR #37 Engram `iowq_affinity`, `thinking=ON`, `T=0.6`, `effort=low`):

| Concurrency | Aggregate (`PROFILE=balanced`) | Per User | Median TTFT | vs `PROFILE=lossless` |
|---:|---:|---:|---:|---:|
| **`c=1`** | `104.0–119.0 tok/s` | `108.5–124.7 /u` *(Claude Code: `110–169`, `265` on `COPY=1`)* | `0.153–0.159 s` | `+19%` |
| **`c=2`** | `138.8 tok/s` | `77.7 /u` | `0.332 s` | — |
| **`c=4`** | `214.6–217.1 tok/s` | `58.9–60.3 /u` | `0.390–0.460 s` | `+22%` |
| **`c=8`** | `311.8–342.3 tok/s` | `48.7–49.6 /u` | `0.248–0.298 s` | `+37%` (`3.6×` lower TTFT) |
| **`c=16`** | `486.7–555.0 tok/s` | `35.5–39.5 /u` | `0.392–0.400 s` | `+66%` (`3.9×` lower TTFT) |
| **`c=32`** | **`663.3–691.2 tok/s`** | **`26.6–27.5 /u`** | **`0.628–0.666 s`** | **`+47%` (`4.4×` lower TTFT)** |
| **`c=64`** | **`840.9 tok/s`** *(Think OFF: **`882.1 tok/s`**)* | **`15.4–15.5 /u`** | **`1.937 s`** *(OFF: **`0.621 s`**)* | **`64/64 ok` (full 64-slot scale)** |

Single-user reference modes: **`429.5 tok/s`** Copy/Code Edit (`T=0`, `DSGB10_COPY=1`), **`169.7 tok/s`** Fast Non-Thinking Chat (`thinking=false`), **`126.9 tok/s`** 10-task Coding median (`effort=25`, `T=0.6`), **`108.1 tok/s`** Thinking (`T=1.0`, `0` CJK leaks).

## Long-Context Prefill (`8K` → `256K`) & Dynamic Buddy KV Pool

![Long-Context Prefill 8K to 256K & KV Cache](assets/03-prefill-256k-kv-cache.png)

Raw end-to-end `prompt_tokens / TTFT` (no overhead subtraction, 0% cache hit on cold runs):

| Target Context | Actual Prompt Tokens | Cold TTFT | Raw Cold Prefill Speed |
|---:|---:|---:|---:|
| `~8K` | `9,608` | `0.738 s` | `13,013 tok/s` |
| `~32K` | `38,488` | `2.476 s` | `15,545 tok/s` |
| `~64K` | `77,008` | `4.784 s` | **`16,097 tok/s`** |
| `~128K` | `154,008` | `10.319 s` | `14,924 tok/s` |
| **`~300K` (cold)** | **`308,048`** | **`19.413 s`** | **`15,868 tok/s`** |
| **`~300K` (warm 99.7% hit)** | **`308,051` (`307,200` cached)** | **`0.252 s`** | **`77× faster` (`1.22M eff`)** |

## Quality, Effort Pareto Curve & Controlled A/B Results

![Quality, Effort U-Curve & Before/After A/B](assets/04-quality-effort-ab.png)

Why this **hybrid Wave 12** configuration won our controlled 3-axis A/B benchmark (raw artifacts in [`results/1214/`](../results/1214/)):
- **Unpruned Wave 12 quality (`PROFILE=max-speed`):** No MoE expert pruning and exact draft verification lifted 10-task executable coding `pass@1` from **`8/10` → `9/10`** while keeping **`0`** Han/CJK leaks.
- **Default `--effort 25` (measured Pareto sweet spot):** Sweeping `chat/0`, `10`, `15`, `25`, `35`, `50` showed a trained-anchor U-curve where `effort=25` cuts thinking tokens by **40.4%** (`1,925 → 1,146`) and mean coding wall time by **29.0%** (`19.60s → 13.91s`, **1.41× faster**) while holding **9/10 coding pass@1** and **4/4 agentic** (untrained values `10`/`15` backfire to `1,519–2,025` think tokens). Non-thinking `chat` mode (`thinking=false`) runs **5.3× faster** (`3.68s`, **169.7 tok/s**) with **4/4 agentic** and **7/10 coding**.
- **Monotonic `EFFORT_LEVELS` in `dsfront` (`13dfb9b`):** Patched `server.rs` to strictly monotonic DeepSeek-V4.1 anchors: `none=0`, `minimal=1`, **`low=25`**, **`medium=50`**, **`high=75`**, **`xhigh=90`**, `ultra=95`, `max=100` (omitted effort uses `--effort 25`).
- **4-bit wide concurrent decode (`WIDE_FP4=15`) + PR #17 + PR #9:** Lifted `8u@18K + cold 22K` aggregate throughput by **+29.4%** (`177.8 → 230.1 tok/s`, `28.8 tok/s/u`), cut warm TTFT `p95` by **5.1×** (`964 ms → 190 ms`, `99.8%` cache hit), and cut cold `22K` arrival TTFT by **2.25×** (`4.97s → 2.21s`).

| Metric | Baseline (`fast-quality`, pre-patch) | **Winner (`max-speed` + `WIDE_FP4=15` + PR `#9/#15/#17/#19` + `_Prompt`)** |
|---|---:|---:|
| Coding `pass@1` (10 tasks) | `8/10` | **`9/10`** |
| Agentic `pass@1` (tools, JSON, literal tags) | `3/4` | **`4/4` (100%)** |
| Coding mean wall (`effort=25` vs baseline) | `21.38 s` | **`13.91 s` (1.54× faster)** |
| `think_low` `T=1.0` decode | `89.2 tok/s` | **`108.1 tok/s` (+21.2%)** |
| `33.8K` cold / warm cached TTFT | `7.76 s` / `0.155 s` | **`2.30 s` / `0.121 s` (3.4× cold)** |
| `8u@18K + cold 22K` agg (per-user) | `177.8 tok/s` (`22.2/u`) | **`230.1 tok/s` (`28.8/u`, +29.4%)** |
| `8u@18K` warm TTFT `p95` | `964 ms` | **`190 ms` (5.1× faster)** |
| Han / CJK leaks | `0` | **`0`** |

## Terminal-Bench 4.1 Agentic Validation (63 Trials: Lossless vs Max-Speed & Claude Code vs OpenCode)

Controlled evaluation on the fixed 10-task runnable slice of **`terminal-bench/terminal-bench-cpu-only`** (`T=1.0, top_p=1.0`, `1M` ctx, raw artifacts in [`results/1214/tb4-master-comparison.json`](../results/1214/tb4-master-comparison.json) & [`results/1214/tb4-master-comparison.md`](../results/1214/tb4-master-comparison.md)):

| Run / Configuration | Harness | Effort | Full Pass | Macro Sub-Tests | Micro Sub-Tests | Timeouts | Reserve Cutoffs | Avg Wall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`PROFILE=balanced` (`OEA=4,12,9` + PR #37) + `256K` (DEFAULT)** | **Claude Code** | **`high` (75)** | **`5/10` (`50%`)** | **`83.2%`** | **`95.7%` (`287/300`)** | **`0`** | **`0`** | **`44.8 m`** |
| `PROFILE=lossless` + `256K` `max_tokens` | Claude Code | `high` (75) | `3/10` (`30%`) | `74.1%` | `89.7%` (`269/300`) | `0` | `0` | `52.2 m` |
| `PROFILE=max-speed` + `WIDE_FP4=15` (`32K` `max_tokens`) | Claude Code | `high` (75) | `3/10` (`30%`) | `57.4%` | `66.1%` | `1` | `10` | `48.8 m` |
| `PROFILE=max-speed` + `WIDE_FP4=15` (effort sweep) | OpenCode | `low` (25) | `2/10` (`20%`) | `66.7%` | `78.1%` | `0` | `0` | `23.7 m` |
| `PROFILE=max-speed` + `WIDE_FP4=15` (effort sweep) | OpenCode | `high` (75) | `1/10` (`10%`) | `53.0%` (`68.6%` no-TO) | `62.7%` | `3` | `0` | `47.5 m` |
| `PROFILE=max-speed` + `WIDE_FP4=15` (effort sweep) | OpenCode | `medium` (50) | `0/10` (`0%`) | `46.8%` | `66.3%` | `4` | `0` | `51.6 m` |
| `PROFILE=max-speed` + `WIDE_FP4=15` (effort sweep) | OpenCode | `max` (100) | `1/10` (`10%`) | `37.3%` | `53.0%` | `6` | `0` | `63.6 m` |

Key takeaways:
- **Exact FP8 (`PROFILE=lossless`) + `256K` output limit beats `max-speed` on both quality AND wall-clock time:** **`+16.7 pts` macro sub-tests** (`74.1%` vs `57.4%`), **`0` timeouts** (fixed `biped-contact-dynamics` 90m timeout → `100%` PASS in `76.5m`), **`0` thinking-reserve cutoffs** (vs `10` at `32K`), `116–149 tok/s` decode at `138K` ctx, and **`99.3%` KV cache hit** (`117.1M` input tokens).
- **Controlled 3-task lossless A/B (`nextjs-performance`, `log-pipeline`, `cpp-to-rust`):** Flipped `nextjs-performance` from `5/7` FAIL → **`7/7` PASS** in **`9.4m` vs `16.3m`** (`-42%` wall time, `-38%` output tokens).
- **Claude Code union across runs on the 10-task slice:** **`6/10` (`60.0%`)** full pass (`biped-contact-dynamics`, `formal-crypto`, `kv-live-surgery`, `react-lead-form`, `vf2-speedup-networkx`, `nextjs-performance`) — right at DeepSeek's `61.1%` full-suite reference — and **`87.1%`** best-of-runs macro sub-tests. Raw `PROFILE=balanced` artifacts: [`results/1214/tb4-claude-balanced-256k.json`](../results/1214/tb4-claude-balanced-256k.json) and [`results/1214/humaneval-164-balanced-c16.json`](../results/1214/humaneval-164-balanced-c16.json).
- **Official model-card recommendation for agentic harnesses:** `PROFILE=lossless`, `T=1.0`, `top_p=1.0`, `context=1M`, `max_tokens=262144` (`256K`), `effort=high (75)` with Claude Code (`effort=25` for OpenCode).

## Included Patches & Community PRs

### Engine & Runtime
- **PR #15 (Dynamic buddy KV unit pool `--kv-units` + `ops::reset_unit_state`):** `112`-unit (`7.34M`-token) binary buddy pool shared across `64` logical slots, eliminating the 5-session cap for `>64K..1M` agents (verified live with **8 concurrent ~100K-token sessions / 797K total prompt tokens in 50.6s at 15.8K tok/s**) and lifting rank-0 free VRAM from `1.85 → 4.39 GiB` (`buddy_test: ALL PASS`).
- **PR #17 (`1M` warm batched prefill + `DSGB10_BATCH_MIN_MS`):** Extends `batch_prefill_packed` warm prefix batching from `16K` to full `1M` context.
- **PR #9 (`DSGB10_PREFILL_INTERLEAVE=2`):** Decodes 2 steps for active flights between 8K prefill chunks so cold arrivals do not stall decoding agents.
- **PR #26 (`fast-quality` profile + `guard_seed` + exact JSON)** · **PR #32** (OEA PDL race fix) · **PR #16** (fork collision fix) · **PR #14** (Engram pad alignment) · **PR #25** (race-free `compressor_emit`) · **PR #18** (`1024`/`2048` early KV snapshots) · **PR #13** (`HOST_WFE=7` ~2% idle CPU).
- **16 KB CUDA `__constant__` CJK Logit Bitmask (`engine/model/cjk_ban_mask.h`):** Masks `36,008` Han/CJK/mojibake tokens across `sample.cu`, `CERT=2`, and `dspark.cu` (auto-enabled on non-Han prompts, auto-unlocked on Han prompts, overridable via `allow_cjk`).
- **NAS-safe `evict_cache.py` (`0b2d8d9`):** Removes global `os.sync()` so `systemctl restart` never blocks on unrelated NAS writeback.
- **MiaAI-Lab `v1.3` / `Picom-code` upgrades integrated (`PROFILE=balanced`):**
  - **PR #37 (`IORING_REGISTER_IOWQ_AFF`):** Pins Engram's `io-wq` kernel workers off CPU 9 and other pinned engine CPUs (`{5, 6, 12, 15}`), cutting concurrent `c=8..32` TTFT by **3.6–4.4×** (`c=8` `0.89s → 0.25s`, `c=16` `1.51s → 0.39s`, `c=32` `2.77s → 0.63s`).
  - **Commit `537b29f` (`serve.cpp`):** Replaces the `rot_` 100%-CPU spin-wait when flights wait on slots with a 2 ms sleep + 10 s rate-limited diagnostic log.
  - **Gentler `OEA=4,12,9` + `THINK_OEA=4,12` + `FQ_RENORM=0`:** Keeps top-4 experts exact in wide batches (`c≥9` rows) while leaving `c=1..2` strictly exact FP8.
  - **Nested `function.namespace` fix (`frontend/src/server.rs`):** Preserves `function.namespace` alongside top-level `tool.namespace`.

### Frontend (`dsfront`) & Vision
- **PR #19 (Prompt/stream disconnect cancel):** Aborts in-flight prefill/decode immediately on client disconnect (`42,176`-token cold prompt cancelled in `555 ms` / `0` decode tokens).
- **1214 `_Prompt` special-span protection & `StreamParser` control-token marking (`62063ea`):** Literal `<think>`, `</think>`, `<｜DSML｜...>` in code/diffs round-trip untouched via plain BPE (`64/64` `cargo test --lib` passing).
- **Monotonic `EFFORT_LEVELS` (`13dfb9b`):** `none=0, minimal=1, low=25, medium=50, high=75, xhigh=90, ultra=95, max=100`.
- **PR #11** (incremental DSML tool streaming) · **PR #2** (dual Prometheus `/metrics`) · **PR #21** (`LoopGuard` 512 threshold) · **PR #34** (`--max-tokens 0` follows full 1M context) · **Vision scaling** (`kMaxImages=200`, `80K` image rows, `dsgx10-vision:v2` pointed at `1214`).

## Optional Abliterated Variant (`Blackfrost-AI/Ablagent` `deepseek-v4.1-flash-1214-a4.0`)

`prepare-weights.sh --abliterated` (or `MODEL_VARIANT=abliterated` in `.env`) integrates the hash-locked **[`Blackfrost-AI/Ablagent` `deepseek-v4.1-flash-1214-a4.0`](https://github.com/Blackfrost-AI/Ablagent/tree/main/recipes/deepseek-v4.1-flash-1214-a4.0)** native FP8 DWM (`α = 4.0`, zero SFT) recipe directly into the 4× DGX Spark weight conversion pipeline:
- **CPU-only sparse overlay (`~1.1 GB`, no GPU or `275 GB` shard copy required):** Sparse-clones the `~1 MB` recipe pack (including the bundled `801 KB` fresh-`1214` `hard32` direction bank), runs `scripts/verify_package.py`, builds the `26` patched `layer-00014..00039-wo-b.safetensors` files via `blackfrost_engine.build_fp8_overlay`, and verifies `0` shrunk scales and `0` non-target edits via `blackfrost_engine.verify_fp8_overlay`.
- **100% protected-payload preservation:** Only the `52` `layers.14..39.attn.wo_b` + `.scale` tensors are redirected in `ckpt-ablit/model.safetensors.index.json`; all `L0–L13` weights, all `384` routed MXFP4 experts, Engram tables, Vision encoder, and all `2,401` DSpark MTP tensors remain byte-identical to upstream `DeepSeek-V4.1-Flash-1214`.
- **Requirements:** `pip install numpy safetensors` on rank 0 before running `./prepare-weights.sh --abliterated` (remove existing `~/dsgb10/weights/rank*.dsw` first if switching from `official`).

### Simultaneous Dual-Model Serving (`DeepSeek-V4.1-Flash-1214` + `DeepSeek-V4.1-Flash-1214-a4.0`)

Instead of choosing only one checkpoint, this repo supports serving **both** official `DeepSeek-V4.1-Flash-1214` and Blackfrost `a4.0` **concurrently inside a single `dsgb10_rank` ring**:
- **How it works (`DSGB10_ABLIT_OVERLAY` + `dsfront --ablit-alias a4.0`):** Each rank loads the `26` `L14..L39` `attn.wo_b` + `.scale` overlay tensors into L1-tiled host-RAM banks alongside the official `wo_b` bank (`520.5 MiB` host RAM/rank, **`0` extra steady-state GPU VRAM**). On a variant transition, `Model::set_ablit()` swaps those `26` matrices in-place inside the existing writable weight arena, refreshes `wob_4`/`sob_4` and `prefill` shards (`prefill_refresh_wob`), and leaves all captured CUDA graphs, `DSpark` drafting, `COPY=1`, and `WIDE_FP4=15` untouched.
- **Strict batch & KV isolation:** `dsfront` tags sessions by `ablit` mode (preventing cross-model KV prefix sharing and skipping `ablit` entries in disk session persistence), and `serve.cpp` isolates `official` vs `a4.0` flights (`kCmdAblit` / `kFlagAblit = 256`).
- **Live verified telemetry (4× DGX Spark ring, `2026-12-15`):**
  - **Byte-exact round-trip (`T=0.0`):** `official → a4.0 → official` produces byte-identical official outputs (`r1 == r3`), deterministic `a4.0` outputs (`r2 == r4`), identical coding accuracy, and verified divergence on refusal/policy prompts.
  - **Strict KV isolation:** Warm official prefix (`2048/2186` cached, `0.170 s` TTFT) yields **`0` cached** on `a4.0` cold (`0.374 s` TTFT), followed by `2048/2192` cached (`0.162 s` TTFT) on `a4.0` warm.
  - **Speed & switch cost (`c=1`, `T=0.0`):** `0 ms` overhead within a variant (`126.9–149.8 tok/s` official, `122.2–140.5 tok/s` `a4.0`, `~104–110 ms` TTFT); `~95–110 ms` one-time weight swap on variant switch.
  - **Concurrent mixed load (`c=8`: 4 official + 4 `a4.0` simultaneously):** `8/8` succeeded cleanly in `8.36 s` (`166.3 tok/s` aggregate, `0` errors).
  - **Setup:** Bake the overlay into `$DATA_DIR/ckpt-ablit-overlay-1214-a4.0` and sync it to the same path on all 4 ranks; `start.sh` auto-detects `overlay.index.json` and exposes both models via `/v1/models`.

## Quick Start & Reproducing the Benchmark

```bash
cp .env.example .env
# Edit .env (LISTEN_ADDR, DATA_DIR, SLOTS=64 BIG_SLOTS=0 KV_UNITS=112 WIDE_ROWS=256, ENABLE_VISION=1)
./build.sh -j 4
./prepare-weights.sh --official
./start.sh

# Run C++ & Rust verification tests
./ds41f-4xgx10-switchless/engine/build/server/buddy_test
./ds41f-4xgx10-switchless/engine/build/model/wave12_invariants_test
./ds41f-4xgx10-switchless/engine/build/server/spec_batch_test
(cd ds41f-4xgx10-switchless/frontend && cargo test --lib)
```
