# DeepSeek-V4.1-Flash-1214 on 4× NVIDIA DGX Spark

![Four Spark ring topology](assets/banner.png)

<!-- balanced badges start -->
![Balanced 64 clients](https://img.shields.io/badge/Balanced%2064%20clients-1%2C266.5%20tok%2Fs-16a34a?style=flat-square)
![Balanced 128K cold](https://img.shields.io/badge/Balanced%20128K%20cold-22%2C058%20tok%2Fs-2563eb?style=flat-square)
![Balanced 128K warm](https://img.shields.io/badge/Balanced%20128K%20warm-131.2%20ms%20TTFT-0891b2?style=flat-square)
![Balanced HumanEval](https://img.shields.io/badge/Balanced%20HumanEval-158%20of%20164-7c3aed?style=flat-square)
<!-- balanced badges end -->

Production recipe for running **[`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** locally on **4× NVIDIA DGX Spark** (GB10 `sm_121a`, 512 GiB unified memory, TP=4 over a switchless 2×200G ConnectX-7 hairpin ring).

Start with **`PROFILE=balanced`** for everyday coding and concurrent requests. Choose **`PROFILE=lossless`** when you need reproducible token scores across batch sizes. Both profiles support long conversations, file rewrites, multimodal input and a standalone Anthropic `/v1/messages` bridge for Claude Code.

[Quick start](#hardware--quick-start) · [Serving profiles](#serving-profiles) · [Full recipe](docs/RECIPE-1214.md) · [Benchmark results](results/1214/)

The engine builds on Patrick Moorhead’s [Pico v2](https://github.com/Picom-code/pico-dgx-ds4), forked from Andy Shu’s [dsgx10](https://github.com/blaesus/dsgx10). See [acknowledgments](#acknowledgments--who-built-what) for the kernel, networking and frontend contributions.

---

## Balanced and Lossless benchmarks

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

[Full measurements, methods and raw data](results/1214/README.md) · [Single-client chart](assets/c1.png) · [16-client chart](assets/c16.png)

![Profile overview and hardware configuration](docs/assets/01-overview-specs.png)

### Concurrent coding and long documents

The concurrency sweep cycles through three coding prompts with a unique prefix per client. The separate 16-task run tests a different prompt for every client. The document test measures cold prefill and three follow-ups for each length.

![Aggregate throughput for 2 to 64 clients](docs/assets/02-decode-c1-to-c32.png)

![Cold prefill and warm first-token latency up to 752,668 tokens](docs/assets/03-prefill-256k-kv-cache.png)

### Evaluation scores

Both profiles ran 164 HumanEval tasks with thinking off, [35 recall checks and 40 JSON and tool prompts](results/1214/README.md#recall-and-structured-output). AIME, GPQA Diamond, MATH and IFEval come from [earlier high-effort evaluations](results/1214/README.md#archived-reasoning-evaluations). The chart uses strict MATH grading and prompt-level loose IFEval accuracy.

![HumanEval and four archived reasoning evaluations](docs/assets/04-quality-effort-ab.png)

## Long-document follow-ups

For prompts of at least 64 KiB, the frontend checks the most recent idle conversation first when looking for a shared prefix. Once the prompt reaches 16,384 tokens, each rank can use its CPU to index repeated text while the GPU processes the prompt. The engine checks every token ID before using the index.

The table shows **median time to finish a two-token answer** over eight follow-ups per document on four Sparks. Each profile is compared with its own previous build (`2f37904`).

| Cached document | Balanced | Lossless |
| --- | ---: | ---: |
| Code, 294,945 tokens | 235.2 → 224.9 ms (−4.4%) | 238.0 → 230.8 ms (−3.1%) |
| Prose, 344,100 tokens | 217.9 → 194.2 ms (−10.9%) | 218.6 → 196.3 ms (−10.2%) |

Most of the savings came **after the first token**. Cold starts varied, and the 57K-token lossless test took 1 ms longer. Across the full comparison, each profile matched its baseline on all 40 responses and all top-three log probabilities for 648 generated tokens.

Both profiles enable `DSGB10_COPY_OVERLAP=16384` by default. The background build can use one extra index in host memory per rank. See the [setup and reproduction steps](docs/RECIPE-1214.md#long-prompts-and-copy-index-preparation-2026-12-31) and [timing summary](results/1214/long-prompt-overlap.json).

## Concurrent prompts and predicted edits

These earlier tests measured separate changes to batching and speculative decoding.

- For **two simultaneous Python rewrites without `prediction`**, combined throughput rose **73–96% on balanced** and **26–27% on lossless**. Both profiles returned the requested Python files. Balanced changed the top-three log probabilities on all 12 scored rewrite prefixes. Lossless preserved every measured score. Ordinary two-client throughput stayed within 1% in the pooled runs. [Paired rewrite results](results/1214/paired-rewrites.json) · [Test setup](docs/RECIPE-1214.md#paired-rewrites-and-long-document-follow-ups-2026-12-31)
- Enabling **paired OpenAI `prediction` requests** increased lossless rewrite throughput by 22–25%. In a separate test of 32 cold requests at eight clients, balanced reduced mean time to first token from 1,106 to 794 ms. [Burst results](results/1214/prefill-and-edit-bursts.json) · [Test setup](docs/RECIPE-1214.md#concurrent-prompts-and-edits-2026-12-31)
- For **long-context speculative decoding**, the recipe keeps the existing `--spec-row-ms` table. A refit based on 8,668 verification steps predicted GPU time more accurately but did not improve solo decode throughput. [Controlled comparison](docs/RECIPE-1214.md#balanced-speculative-verification-cost-test-2026-12-31)

## Earlier acceptance and parity checks

<details>
<summary>Build verification, vision tests and lossless parity</summary>

The figures below describe earlier builds and workloads. See the [current profile comparison](#balanced-and-lossless-benchmarks) for the latest sweep.

Full log in [`results/1214/acceptance-and-perf-v14-pr24.md`](results/1214/acceptance-and-perf-v14-pr24.md):

- **`smoke.sh`** (`DeepSeek-V4.1-Flash-1214` & dual `DeepSeek-V4.1-Flash-1214-a4.0`): **3/3 PASS** each (`132–134 eff tok/s` Thinking OFF, Thinking ON, tool calling).
- **`wave12_gate.py`**: **6/6 PASS** (models endpoint, `0` CJK leaks across `3,674` chars at `T=1.0, p=1.0`, `CERT=2` bit-exact fixed-seed determinism, non-empty thinking reserve, parallel tool calling with `0` DSML leaks, strict JSON schema).
- **Protocol & prefix reuse**: `validate.py` (text, thinking, tools, image, `21.9K` needle in `1.7s`), `toolcheck.py`, `end_of_turn.py` (`0/48` cut), `prompt_reuse.py` (`33K` prompt `2.8s` cold → `0.4s` at `99%` hit).
- **Concurrent streaming smoothness & heavy-batch admission (`DSGB10_PREFILL_INTERLEAVE=1` + `MIN_ROWS=8192`, `v1.5` Tier 2):** steady `C=4` **`22.5 ms` p50 / `41.1 ms` p95 / `44.7 ms` p99 / `51.7 ms` max** gap (`0` gaps `>100ms`); `C=4` during `3×32K` cold prefill bombs **`274.4 ms` max freeze** (`221.1 ms` p99, `0` gaps `>500ms`); `10`-turn `35K→40K` multi-turn loop **`31.24s`** (`0.110s` median Turn 2–10 TTFT); `17K` manuscript `14`-slot parallel fan-out **`0.99s` med / `1.00s` p95 TTFT**; and heavy sustained disjoint `2.4K→1,024t` concurrency scaling to **`433.9 tok/s` at `C=32`** (`75.5s` wall) and **`547.0 tok/s` at `C=64`** (`119.8s` wall, `65,536` output tokens, `44.4s` p95 TTFT, `0` errors) + pure cold `16K / 64K / 128K / 256K` prefill at **`1.27s (12.9K) / 4.47s (14.6K) / 8.83s (14.8K) / 18.02s (14.5K tok/s)`** (`12/12` needles, `128K` warm reuse `0.248s`). Raw telemetry: [`results/1214/deep-bench-v2-balanced.json`](results/1214/deep-bench-v2-balanced.json).
- **GPU deadlock & `spark-attic` VMM:** PR #24 (`indexer.cu` deferred `pdl_trigger()` past grid barrier), `SESSION_MARGIN_GIB=6` with Vision, and live **`spark-attic v0.1.9`** across all 4 headless Sparks lending **`2,044 MiB/rank` (`+8.0 GiB` cluster-wide)** into `dsgb10_rank` (`12.00 GiB/rank` session store, `11.25 GiB/rank` kept between requests — **`+21.4%` warm GPU KV** while maintaining `9–12 GiB` idle `MemAvailable`).
- **Vision sidecar (PR #18 + EXIF + span cache + JPEG recovery)**: `dsgx10-vision` warms up at startup (`11.6s`), caches encoded ViT spans in a `1,024 MiB` host-RAM LRU (`--cache-mb 1024`), normalizes EXIF orientation (`2..8`), recovers truncated JPEGs in isolation, and supports up to `200` images / `80K` rows (`0.259–0.342s` E2E).
- **Reliability, BOS-spine guard, lossless decode & smoothness (`v1.5`–`v1.6`):** `DSGB10_NON_BOS_GUARD=1` (22 BOS-sink experts masked for `pos > 0` across 19 layers, lifting `HumanEval-164` to **`160/164` `97.56%`** and `MATH-500 L5` to **`133/134` `99.25%`** exact), lossless decode & collective kernels (`HC_RES_EARLY`, `ROUTER_PRE2`, `MOE_UP_PRED`, `DOWN_RG32`, SMEM XOR, `gemv_fp8_r16_mt2` + `TARGET_MT2=227`, `c3` post-arrival L2PF `p4=16`, SM-balanced `T=7` `DOWN_GEOM=1,1,1` `STACK:0`, 40-CTA fused FFN RS+AG+HC `AR_FUSE_RS=2`, short-context attention & indexer GEMV elision `ATTN_ELIDE=127`, `DRAFT_AR_BULK=32,0`), streaming smoothness & early verified publish (`DSGB10_PAUSE_DRAIN=1`, `DSGB10_TOKENS_BURST=1`, `DSGB10_PF_DUE_FIRST=1`, `DSGB10_SSE_URGENT_PREFIX=1`, `DSGB10_SSE_AUTH_HOLDBACK=1`, `DSGB10_VERIFIED_PUBLISH=2`, `DSGB10_DSPARK_SKIP_ZERO=1`, steady `C=4` **`p99 43.8 ms / max 48.9 ms / 0 >100 ms`**), 52-byte 4-rank `RankConfig` startup handshake & `v1.5.2` session-store margin auto-relaxation, PR #17 fast peer-death detection (`peers_model` `75,958` states / `22/22` mutants killed, `~0.4s` dead-rank exit vs `120s` watchdog), `--max-tokens 262144` default, and **`70/70`** Rust `cargo test --lib` passing. Verified live `v1.6` lift: `C=1..32` Think ON `+1.6–7.1%` (`C=1` `120.0`, `C=4` `196.6`, `C=16` `410.6`, `C=32` `617.4` with `-21%` TTFT), `C=64` burst **`925.9 tok/s`**, `bench.py` code `C=1` **`147.4 tok/s`** / `distinct 16` **`477.9 tok/s`** / `copies 16` **`570.6 tok/s`**, `256K` cold **`15,763 tok/s`** (`0.171s` warm).
- **Bonelli Waves 1E–4 Lossless Ratchet & `0d00e7b` Verification:** Integrated lockless ConnectX-7 Thread-Domain RDMA (`ibv_alloc_td` + `924B` inline) & 64-bit packed GPU doorbells, exact `PF_IDX_PRUNE=2` lazy-chord `1M` indexer (plus self-zeroing `k_topk_from_hist_ov` fix), slice-pipelined `PF_AG_SLICES=2` prefill + `ScratchArena` (`DSGB10_PF_SCRATCH=1`), `attn_wide_kernel` (4B HW `e2m1x8`), `WIDE_CERT=1` + `k_cert_bf16x_dense64` (**`DSGB10_CERT_CHECK=1`: `0 / 7,536` mismatches** vs exact `gemm_bf16x_head`), Tensor-Core `markov_wide_kernel` + `-345 MiB/rank` `Draft::enable_batch` cleanup, 3-anchor `CopySam` (`COPY_SELF=1`), async Engram RowCache prefetch, lock-free 2-phase frontend `SessionTable`, **`80/80`** Rust unit tests PASS, and Blackwell SASS audit (`0 LOCAL`, `0/2,869` odd-UR LDGSTS, `0` TMA hazards, `52/52` occupancy ceilings PASS, `-98.3%` hot `STACK` `36,776 B → 608 B`).
- **Mia `v1.7` Lossless Ports, DSML Hardening & `37b342b` Verification:** Ported Mia `v1.7` strictly lossless TP=4 wins (`RouterSort4` adapted from `knapcio/ds41-fast` MIT, single-wave 46-CTA `k_moe_down_rg_compact64` with fixed `Params::E`, generalized `k_allreduce_hc_rs` across FP32/BF16 `R=1..64`), `k_allreduce_hc_wide` Warp 0 vs 31 race fix, `state_unspill()` snapshot-first page exchange, `k_moe_down_g` bounds guard, `LoopGuard::check_in_tool()` + incomplete-tool abort error, plus pre-relicense MIT `bc8e1af` DSML JSON/StreamParser recovery, 1-shot KV-cached premature-EOS retry, and underflow/overflow-safe FP32 norm bounds in `k_ub_chord`. Verified **`83/83`** Rust unit tests PASS, **`compute-sanitizer --tool memcheck` 0 errors**, **`0 / 327,680` mismatches** for `compact64` & **0-bit exact** `RouterSort4`, **`wave12_gate.py` 6/6 PASS**, and live solo 64-row CopySam at **`491.2 tok/s` (`0` restarts)**.
- **Memory Reclamation (`+5.1 GiB/rank`), Sparse Multi-Turn Vision (`25×` warm TTFT) & Fleet Resilience (Mia PRs #70/#71/#76):** Ported multi-group weight arenas (`WeightFile::drop`) + `ScaleCode::raw` compact overflow table across all 19 decode/wide/FP8/FP4 MoE kernels (freeing **`4.03 GiB`** MoE raw scales/router/mHC + **`0.44 GiB`** gathered attention + **`75 MiB`** raw head + lazy CUDA VMM Engram buffers + shared DSpark `rope_plain`, raising idle `MemAvailable` from `7.7–10.2 GiB` to **`14.6–17.9 GiB`/rank** with full `12.00 GiB` session store and **`a4.0`** overlay intact), `0-ULP` sparse prefix-cached multi-turn Vision (`kFlagImagesSparse=512`, 256-bit presence mask for `kMaxImages=200`, `ablit` session isolation, `DoneReason::NeedImages` fallback — cutting live 30-image TTFT from **`3,619 ms` cold → `142.4 ms` warm (`0 ms` encoder, `0` rows sent)** and `30+1` warm to **`278.1 ms`** (`0.9 ms` broadcast for 1 span)), `dsfront` glibc `M_MMAP_THRESHOLD` leak fix, RDMA peer-drop `leave()` + `service.sh` box-away recovery + PR #76 ring-lock fix, and per-rank `memwatch.h` (`10/10` unit tests). Verified **24/24 MoE kernel paths 0-bit exact** with `s1=s2=s3=nullptr` and **0 `compute-sanitizer` errors**, **`86/86` Rust tests PASS**, and live `688K`-token 11-image + `64`-way concurrent burst with `0` warnings/restarts.
- **Pure-Lossless `0-ULP` Wave C/D/E Upgrades (Page-Sort, `lmhead_g16` + Direct Winner, `DRAFT_VOCAB`, Decode/Prefill Kernels & Cold Vision):**
  - **Boot-wide 2 MiB physical page-kind sorting (`dsw::sorted_malloc`, `knapcio/ds41-fast` MIT):** Sorts weights, `PLayer` (3.5 GiB), `ScaleCode` (579 MiB), `lmhead_g16` (186 MiB), `w.gate_x` (121.5 MiB), `code_head`, and KV pools across all 4 ranks at **`248–254 GB/s`** (`~0.0%` wrong vs mixed `225–230 GB/s`).
  - **Certified 4-bit two-plane LM head (`lmhead_g16`, `DSGB10_CERT_G16_MAXR=48`) + Direct Certified Winner (`DSGB10_CERT_DIRECT=1`):** `0-ULP` (`0 / 258,560` dot diffs, `360/360` rows + empty/mixed ranks PASS), `1.36×–1.64×` faster than FP8 coarse (`0.427 ms` @ `R=1..8`), skips clearing/scanning `R×32,320` logits, and shrinks the LM-head RoCE collective from `4,496 B` → `32–80 B` inline.
  - **In-place Draft Vocabulary Pruning (`DSGB10_DRAFT_VOCAB=1`, `0.00 MB` extra weight RAM) + DSpark Comm Fusion:** Rank 0 keeps `22,016/32,320` (`31.9%` fewer rows) with dynamic full-vocab fallback inside CUDA graphs (`0 / 161,600` bit diffs), paired with single-kernel PDL `RingComm::all_gather` (18→6 launches) and 1-CTA PDL `RingComm::argmax2` with piggybacked `cf_rec` (`32 B` inline CX-7, deleting 1 full RoCE collective/step).
  - **`c=1`, Wide Decode & Prefill `0-ULP` Kernels:** Lossless `kBF16X` 12-bit router gate (`-35.74 MB/step`), 48-CTA persistent `k_gemv_fp8_norm_p` for `R=2..8` `wqa+wkv` & `wq_b+ix`, early `pdl_launch_dependents()` in `k_router_topk_384`, `DSGB10_AR_FUSE_RS=26` (`MINR=5`) + `early_res`, per-expert `red.async` W1/W3→W2 overlap (`DSGB10_MOE_REDASYNC=6`), 2-strip FFN AR overlap for `moe_rows128` (`DSGB10_WIDE_MOE_RG_MAXR=128`, `DSGB10_WIDE_RG_PIPE=2`) + `wide_moe_bm` cliff fix (`R <= 128 ? 16 : 64`), single-weight-read `BM=192` `gemm_fp8_p`, native multimodal paired prefill + async Engram Half 1 prefetch, 48-CTA 4-stage K64 `k_moe_up_96x192_pipe` (`DSGB10_PF_W1W3_PIPE=1`, `+3.5–5.4%` on real weights), SWA boundary-only 256-row AG (`-93.8%` wire) + local FP4 `compressor_emit` AG (`-97.8%` wire, slashing `agA` to `0.2 ms` / `0.08%`), prior-chunk SB bounds cache (`1.1 MiB`), and 128-col DMR band auto-fallback (`DSGB10_PF_DMR_BAND128`).
  - **Cold & Warm Vision (`+81–88%` cold, `58.8×` first request, `25.4×` warm) + Mia PRs `#78/#79`:** Persistent TorchInductor cache, compiled `_FastViTBody` (`dynamic=True`) + thread-local `torch.set_default_device("cuda")` fix (`0` runtime recompiles), single-pass PIL/EXIF `ThreadPoolExecutor`, and batched `Aligner` (`VISION_BATCH=4`).
  - **Full Verification Gate (100% PASS):** `compute-sanitizer --tool memcheck` **0 errors** across all 6 new kernel test suites (`test_lmhead_direct`, `test_waved_c1`, `test_moe_wavec`, `test_attn_idx_wavec`, `test_dmr_band128`, `draft_vocab_tests`), `test_lmhead_g16` + `test_prefill_wavec` + core C++ unit tests PASS, **`94/94` Rust tests PASS** (`92` lib + `2` bin, incl. `RUSTSEC-2026-0650` stack-overflow guard, `BigBody` semaphore, and `LoopGuard` `</think>` recovery), **`40/40` Vision container tests PASS**, `wave12_gate.py` **6/6 PASS**, `smoke.sh` **3/3 PASS** (official + `a4.0`), and live 6-check gate (greedy math, thinking ON, sampled `T=0.6` Gumbel `cert_direct`, CJK dynamic fallback, tool calling, Vision + `a4.0`) **6/6 PASS**.
  - **Security, Frontend Hardening & `v1.10` Pure-Lossless Engine Port (Pure MIT):** Bumped `dsfront` `serde_json` to `1.0.157` (`RUSTSEC-2026-0650` single-request stack-overflow DoS fix), added `BigBody` `>1 MiB` parse semaphore (`<=2` concurrent + `malloc_trim(0)`), ported `LoopGuard` `</think>` reasoning-loop recovery (eliminates empty-content loop stops, lifting `PROFILE=lossless` AIME 2025 to **`30/30` `100%`** and AIME 25+26 to **`59/60` `98.33%`**), raised TCP accept backlog `128 → 1024`, added idle-ring TCP keep-alive (`10s` idle / `4×5s`), SSH stop keep-alive timeout, API-key-off-CLI in `smoke.sh`, CUDA 13.0+ **`D2DBatch` (`cudaMemcpyBatchAsync`)** across all 7 KV-state save/load/snap/restore paths, `DSGB10_UNFUSED_R5=1` (`R=5..8` exact unfused RMSNorm + GEMV), `e2m1x8_expand` + 16-bit combined scale loads in MoE decode/prefill, `score_kernel_r1` / `hc_partial_kernel` / `k_moe_up_96x192` (`32/160`) occupancy tuning, `BM<=64` stage unrolling, `GemvCfg{1,1,8}`/`{1,2,8}` draft/cert heads, **`kGumbelMlpP95V20`** (`DSGB10_GUMBEL_V20=1`) refitted Gumbel confidence MLP for `T>=0.8, top_p<1`, `DSGB10_PF_NO_DOUT=1` (`+1 GiB/rank` free RAM) + `DSGB10_PF_DOWN16_GCB=5` + `DSGB10_DRAFT_DYN=4` + `DSGB10_PF_IDX_HIST=1`, **strictly `0-ULP` packed short-prompt prefill** (`DSGB10_BATCH_PREFILL_PACKED_ONLY=1` refusing `kCmdBatchTf` fallback, `DSGB10_PF_WOB_RS` extended to `M <= 512` across both `attention_p` & `attention_p_batch`, `q_rows_small(M)` 2-aligned small-M RDMA + contiguous `spec_prefill_accept` coalescing, and per-request `bos_rows` `NON_BOS_GUARD` fix in `ffn_p`), and verified **CUDA 13.5 (`V13.5.79`, `sm_121a` PTX ISA 9.5)** auto-detection & builds + optional `DSGB10_GREEN_CTX`.
- **Anthropic bridge (`93eddc6`):** `anthropiccheck.py` + chunked POST **7/7 PASS**, adaptive `budget_tokens` effort mapping keeping Claude Code `--effort high` (`budget_tokens=31999`) at `reasoning_effort="high"` (`xhigh` reserved for `> 32768` or explicit `xhigh`), and zero bridge errors across 14+ hours of live agentic sessions.

### `PROFILE=lossless` — Strictly `0-ULP` Batch-Invariant (`DSGB10_BATCH_EXACT=1`)

For strict deterministic reproducibility where every concurrent batch (`c=1..32+`) matches solo `c=1` **bit-for-bit (`0-ULP`)** with pure BF16/FP8 prefill and zero expert pruning (`OEA` off, `NON_BOS_GUARD=0` default for unmodified official weights, `BATCH_PREFILL=512,2` packed-only), **`PROFILE=lossless`** unlocks our full pure-lossless (`0-ULP`) engine stack: **`DSGB10_TOP8=1`** (`pick_top8` across all 4 ranks' top-2 = 8 candidates inside fused `k_ring_argmax2_cf` with `0` extra RDMA bytes), **unified 1-pass `Draft::accept_wide` for all `R>=2`** + 4 batch L2 prefetch sites, **0-ULP batch direct certified `lmhead_g16` (`R=1..64`) + `ops::sample_cert_direct`** (zero logits DRAM write/read, graph-conditional fallback for `top_p<1`/`top_k`/logprobs), refitted smooth convex `kBatchCostUsV7[1..16]`, single-weight-read `G=5..8` exact-wide kernels (`M=65..128`), `DSGB10_WIDE=128` + `WIDE_RG_PIPE=2` exact-FP32 RS, `AR_FUSE_RS=187` (`MINR=4`), `MOE_REDASYNC=4`, `DRAFT_FP4=79`, `PF_WOA_FP8=1`, `SOLO_LAMBDA_SCALE=0.88`, and `--prefill-rows 8192` paired prefill:

| Workload (`PROFILE=lossless`, `DSGB10_BATCH_EXACT=1`) | Measured Result | Notes / Comparison |
| :--- | :---: | :--- |
| **Strict `0-ULP` Parity (All 4 Branches) & `D2DBatch` KV** | **`unique=1/N PASS`** (`c=2/32` `T=0` direct `g16`; `c=16` `T=1,p=1` `TOP8`; `c=16` `T=1,p=.95` fallback) | CUDA 13.5 (`V13.5.79`); `D2DBatch` KV hit `4023/4038`; `compute-sanitizer` **0 errors** & **`0 / 624,640` bit diffs** on `G=5..8`; `wave12_gate.py` **6/6 PASS**; `smoke.sh` **3/3 PASS** (`134.3` eff tok/s) |

</details>

---

## Serving Profiles

Set `PROFILE` in `.env` or override it for one launch with `PROFILE=lossless ./start.sh`.

| Profile | Decode and routing | When to use it |
| --- | --- | --- |
| **`balanced`** (default) | FP8 with adaptive expert routing (`OEA=4,12,9`) | Everyday coding and concurrent serving. Batch composition can affect token scores. |
| **`lossless`** | FP8, exact batch verification and no expert pruning | Reproducibility checks and workloads that require stable token scores across batch sizes. |
| [`fast-quality`](docs/FAST-QUALITY.md) | MXFP4 with selective expert pruning and constrained draft acceptance | Testing the Wave 11 speed and quality trade-offs. |
| **`max-speed`** | MXFP4 with `OEA=2,24,9` | Maximum synthetic throughput when approximate decoding is acceptable. |

The current launcher packs up to 2,048 new text tokens per request on balanced and 512 on lossless. Paired rewrites can use up to 64 shared verification rows on balanced and 16 on lossless.

---

## Hardware & Quick Start

### Requirements
- **4× NVIDIA DGX Spark** (GB10 `sm_121a`, 128 GiB unified RAM each, CUDA 13.0+).
- **4× 200G QSFP112 DAC/AOC cables** wired in a switchless ring across both ConnectX-7 domains (`rank 0 f0 ↔ rank 1 f1`, `1 f0 ↔ 2 f1`, `2 f0 ↔ 3 f1`, `3 f0 ↔ 0 f1`) — no switch required.
- Passwordless SSH (`BatchMode=yes`) from rank 0 to ranks 1–3; ~200 GiB free NVMe on rank 0 and ~110 GiB on ranks 1–3.

### 1. Clone & Configure (on Rank 0)

```bash
git clone https://github.com/CyberZenSec/DeepSeek-V4.1-Flash-1214-4x-DGX-Spark.git
cd DeepSeek-V4.1-Flash-1214-4x-DGX-Spark

cp .env.example .env
cp fleet.conf.example fleet.conf
```

Edit `fleet.conf` with your 4 hostnames, SSH targets, and ring IPs. `.env` defaults to `PROFILE=balanced`, `MODEL_REPO=deepseek-ai/DeepSeek-V4.1-Flash-1214`, `SLOTS=64`, `KV_UNITS=144`, `WIDE_ROWS=384`.

### 2. Build Engine, Frontend & Hairpin Tagger

```bash
./build.sh                  # Add --with-vision to build the multimodal vision sidecar
```

### 3. Download, Convert & Distribute Weights

```bash
# Official DeepSeek-V4.1-Flash-1214:
./prepare-weights.sh --official

# Or official + Blackfrost a4.0 sparse FP8 overlay (enables simultaneous dual-model serving with 0 extra VRAM):
./prepare-weights.sh --abliterated
```

Converts `rank0.dsw`–`rank3.dsw` (`72.38 GiB/rank`), packs Engram shards (`engram-l1`/`l14`), generates `$HOME/api-key` if missing, and distributes shards to ranks 1–3 over the 200G ring.

### 4. Enable ConnectX-7 Hardware ASIC Hairpin (Recommended)

```bash
bash networking/generate-hairpin-conf.sh ./fleet.conf
# Copy networking/{setup-nic-hairpin.sh,hairpin.conf,cx7_tx_tag} to ~/dsgb10/ on all 4 Sparks, then on each Spark:
sudo bash ~/dsgb10/setup-nic-hairpin.sh up
sudo bash ~/dsgb10/setup-nic-hairpin.sh status
```

*(Prefer CPU-relay without NIC changes? Set `USE_HAIRPIN=0` in `.env`.)*

### 5. Optional: Reclaim +8.0 GiB Display Carveout with `spark-attic` (Headless Sparks)

On headless DGX Sparks (driver `580.178.04`+, kernel `7.0.0-1025-nvidia`+), [`bertholomus/spark-attic`](https://github.com/bertholomus/spark-attic) (`v0.1.9`) lends `+2,044 MiB/rank` (`+8.0 GiB` cluster-wide) via CUDA VMM directly into `dsgb10_rank`'s warm KV session store (`9.27 → 11.25 GiB/rank` kept between requests, `12.00 GiB/rank` total):

```bash
# On each of the 4 Sparks (download + verify the release tarball from bertholomus/spark-attic):
sudo bash install.sh --from spark-attic-0.1.9-aarch64.tar.gz

# Allow your non-root serving user (e.g. $USER) to connect to /run/spark-attic/attic.sock:
sudo mkdir -p /etc/systemd/system/attic.service.d
printf '[Service]\nExecStart=\nExecStart=/usr/local/sbin/atticd --socket-group %s\n' "$USER" | \
  sudo tee /etc/systemd/system/attic.service.d/group.conf >/dev/null
sudo chgrp "$USER" /etc/spark-attic /etc/spark-attic/key
sudo chmod 0750 /etc/spark-attic && sudo chmod 0640 /etc/spark-attic/key
sudo systemctl daemon-reload && sudo systemctl restart attic
```

`start.sh` ships with `ATTIC=auto` (fail-closed when `atticd` is not installed).

### 6. Start & Verify

```bash
# Enable multimodal Vision (optional — requires ./build.sh --with-vision):
#   set ENABLE_VISION=1 in .env (auto-reserves SESSION_MARGIN_GIB=6 and warms up dsgx10-vision on port 18950)
./start.sh
./status.sh
./smoke.sh
```

- **OpenAI endpoint:** `http://<RANK0_IP>:8888/v1` (Bearer token in `$HOME/api-key`)
- **Served models:** `DeepSeek-V4.1-Flash-1214` (and `DeepSeek-V4.1-Flash-1214-a4.0` when the Blackfrost overlay is present on all 4 ranks)
- **Controls:** `./status.sh`, `./stop.sh` (`./stop.sh --forget` to clear kept KV sessions)

---

## Using with Claude Code (Anthropic `/v1/messages` Bridge)

A standalone Anthropic Messages API bridge is included in **[`tools/anthropic_bridge.py`](tools/anthropic_bridge.py)** (streaming `thinking_delta`, parallel `tool_use`, `[Tool Error]` + interleaved thinking preservation, `256K` `max_tokens`, Vision images, `cache_read_input_tokens`, and dual-model routing):

```bash
pip install fastapi uvicorn httpx
UPSTREAM_URL=http://127.0.0.1:8888/v1/chat/completions UPSTREAM_KEY="$(cat ~/api-key)" python3 tools/anthropic_bridge.py

# Launch Claude Code against the local bridge:
ANTHROPIC_BASE_URL=http://127.0.0.1:18899 \
ANTHROPIC_AUTH_TOKEN=local \
ANTHROPIC_API_KEY="" \
ANTHROPIC_MODEL=DeepSeek-V4.1-Flash-1214 \
CLAUDE_CODE_MAX_OUTPUT_TOKENS=262144 \
CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 \
claude --effort high
```

---

## Repository Map

| Path | Purpose |
| :--- | :--- |
| `.env.example`, `fleet.conf.example` | Cluster, `PROFILE=balanced`, `SLOTS=64` / `KV_UNITS=144`, and 4-Spark ring templates |
| `build.sh`, `prepare-weights.sh` | Build engine/frontend/hairpin; download, convert (`--official` / `--abliterated`), and distribute shards |
| `start.sh`, `stop.sh`, `status.sh`, `smoke.sh` | Cluster lifecycle, health/RAM/hairpin status, and live smoke test |
| `vision-enc.sh`, `vision.Dockerfile` | Multimodal image & video encoder sidecar (`dsgx10-vision:v2`, startup warm-up, 200 images / 80K rows) |
| `tools/anthropic_bridge.py`, `tools/bench/` | Claude Code bridge, [profile sweep](tools/bench/refresh.py), [HumanEval](tools/bench/humaneval.py), [vision](tools/bench/vision_refresh.py), [long follow-ups](tools/bench/warm_suffix.py), [concurrent requests](tools/bench/prefill_burst.py) and [speculative decoding](tools/bench/spec_row_ab.py) |
| `networking/` | ConnectX-7 hardware ASIC hairpin kit (`cx7_tx_tag.c`, `generate-hairpin-conf.sh`, `setup-nic-hairpin.sh`) |
| `ds41f-4xgx10-switchless/` | C++/CUDA/Rust inference engine (`dsgb10_rank`, `dsfront`, `wave12_gate.py`, vision encoder) |
| `docs/`, `results/1214/` | [`RECIPE-1214.md`](docs/RECIPE-1214.md), [`HAIRPIN.md`](docs/HAIRPIN.md), [`TUNING.md`](docs/TUNING.md), graphics (`docs/assets/`), and raw `1214` benchmark/acceptance artifacts |

---

## Acknowledgments & Who Built What

First and foremost, huge thanks to **Patrick Moorhead (`@Picom-code`)** for **[`pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4) (Pico v2)** — and to every open-source author and DGX Spark community contributor whose work makes this stack possible (full lineage & commit-level attribution in **[`CREDITS.md`](CREDITS.md)** and **[`NOTICE`](NOTICE)**, MIT License):

| Contributor / Project | Layer & Key Contributions |
| :--- | :--- |
| **[Patrick Moorhead (`@Picom-code`) — `Picom-code/pico-dgx-ds4` (Pico v2)](https://github.com/Picom-code/pico-dgx-ds4)** | **Primary engine foundation (Pico v2):** 1M context, multi-user batching, copy drafts, `DSGB10_OEA`, `DSGB10_CF_MLP`, `DSGB10_CERT`, `DSGB10_END_EARLY`, Gumbel-coupled drafts, multimodal vision/video integration, and the community PR ecosystem (`#2`, `#9`, `#11`, `#13`–`#19`, `#21`, `#25`, `#26`, `#32`, `#34`, `#37`). |
| **[Andy Shu (`@blaesus`) — `blaesus/dsgx10`](https://github.com/blaesus/dsgx10)** | **Original GB10 engine:** From-scratch C++/CUDA/Rust inference engine (`dsgb10_rank` + `dsfront`), 4× ConnectX-7 RoCEv2 ring runtime, `sm_121a` MXFP4/FP8 kernels, Engram NVMe tables, and DSpark speculative decoding core. |
| **[DeepSeek AI](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** | **Model & drafter:** `DeepSeek-V4.1-Flash-1214` native FP8/FP4 weights, 3-block DSpark MTP drafter, Engram tables, and `1214` `_Prompt` chat encoding. |
| **[Michael De Blok (`@michaeldeblok`) / Bonelli Systems — `DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark`](https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark)** | **Wave 12 & Waves 1E–4 lossless prefill/comm/kernels & hardware hairpin:** `16–17.6K tok/s` DP=4 prefill (`ATTN32=3`, `WOA_FP8=1`, `PF_IDX_PRUNE=2`, `PF_AG_SLICES=2`), lockless CX7 TD RDMA + 64-bit GPU doorbells + hardware ASIC hairpin kit (`networking/`, `DSGB10_RING_DIRECT=3`), `WIDE_CERT=1` + `k_cert_bf16x_dense64`, `attn_wide_kernel`, Tensor-Core `markov_wide`, 3-anchor `CopySam`, async Engram prefetch, lock-free `SessionTable`, Bugs #1/#2/#7/#11b/#14C/#15, and SASS/evolution/swarm tools. |
| **[Mia's AI Lab — `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks)** | **`1214` reliability, decode kernels, memory reclamation & vision (`v1.3`–`v1.10`, PRs `#70`–`#87`):** Gentle `OEA=4,12,9` validation, PR #37 Engram `IORING_REGISTER_IOWQ_AFF` wiring (`3.6–4.4×` lower concurrent TTFT), `serve.cpp` spin-wait fix (`537b29f`), nested `function.namespace` fix, `v1.4`–`v1.6` streaming smoothness (`Frame::Submit` outside mutex, `TCP_NODELAY`, adaptive SSE jitter buffer, DSML truncation hardening, `SESSION_MARGIN_GIB` auto-relaxation, `PAUSE_DRAIN`, `TOKENS_BURST`, `PF_DUE_FIRST`, `SSE_URGENT_PREFIX`, `SSE_AUTH_HOLDBACK`, `VERIFIED_PUBLISH=2`, `DSGB10_SSE_ZERO_TRACE`), native `spark-attic` VMM engine integration, **`v1.5`–`v1.10` lossless decode & collective kernels** (`HC_RES_EARLY`, `ROUTER_PRE2`, `MOE_UP_PRED`, `DOWN_RG32`, `DOWN_RG64` 46-CTA `compact64`, `RouterSort4`, generalized `k_allreduce_hc_rs`, SMEM XOR, `gemv_fp8_r16_mt2` + `TARGET_MT2=227`, `c3` post-arrival L2PF `p4=16`, `DOWN_GEOM=1,1,1`, `ATTN_ELIDE=127`, `DSGB10_DSPARK_SKIP_ZERO`, `DRAFT_AR_BULK`, `SOLO_NET`, `BATCH_ALLOC_V7`, `DSGB10_TOP8` / `pick_top8` 8-candidate Gumbel draft acceptance, `D2DBatch` `cudaMemcpyBatchAsync`, `kGumbelMlpP95V20`, `DSGB10_UNFUSED_R5`, 52-byte `RankConfig`), `v1.7`–`v1.10` reliability & security fixes, PRs `#70/#71/#76` (`ScaleCode::raw` +4.5 GiB/rank freed, sparse multi-turn Vision, `memwatch.h`, RDMA `leave()`), **PRs `#78/#79`** vision/video frontend & docs, `DSGB10_NON_BOS_GUARD`, PR #17/#18/#19, `MAX_TOKENS=262144`, and `tools/validate/`. |
| **[`knapcio` — `knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast)** | **Pure-lossless GB10 (`sm_121a`) systems & kernels (MIT):** Boot-wide 2 MiB physical page-kind sorting (`250+ GB/s` across all 4 ranks), certified 4-bit two-plane LM head (`lmhead_g16`, `0-ULP`), in-place `DSGB10_DRAFT_VOCAB=1` pruning (`0 MB` extra weight RAM, dynamic full-vocab fallback), persistent 48-CTA 4-stage `k_moe_up_96x192_pipe`, per-expert `red.async` W1/W3→W2 MoE overlap, and `RouterSort4`. |
| **[Blackfrost AI — `Blackfrost-AI/Ablagent`](https://github.com/Blackfrost-AI/Ablagent/tree/main/recipes/deepseek-v4.1-flash-1214-a4.0)** | **Optional abliterated overlay:** `deepseek-v4.1-flash-1214-a4.0` native FP8 DWM `wo_b` L14–39 sparse overlay (`0` extra VRAM in dual-model mode). |
| **Community PR & Tooling Authors** | **`@reopenpilot`** (PR #24 `index_dense_kernel` PDL deadlock fix), **`@bertholomus`** ([`spark-attic`](https://github.com/bertholomus/spark-attic) `+2 GiB/rank` CUDA VMM lender), **`@Muwahhidun`** (PR #21 cached-image continuation interleaving), **`@cawilliamson`** (PR #37 `io-wq` affinity), **`@njs-io`** (`537b29f` spin-wait fix), **`@habituallyidle`** (PR #18/#19), **`@imadcat`**, **`@thkempka`**, **`@grisetio`**, **`@ajclark`**, **`@meanaverage`**, **`@piresbruno`**, **`@nickharris808`** (`certhead`), and **`drowzeys`** ("Keys"). |
| **This Repo (`@CyberZenSec`)** | **Integration, `PROFILE=balanced`/`lossless` tuning & pure-lossless (`0-ULP`) Wave C/D/E engineering:** `PROFILE=balanced` default (`DEC_FP4=0` + `WIDE_FP4=0` + `OEA=4,12,9` / `FQ_RENORM=0` / `THINK_OEA=4,12` + `NON_BOS_GUARD=1` + Bonelli W1E–W4, Mia `v1.7`–`v1.10` & `knapcio/ds41-fast` lossless integration + `ScratchArena` + `spark-attic v0.1.9`), **`PROFILE=lossless` (`DSGB10_BATCH_EXACT=1`) `0-ULP` acceleration** (`DSGB10_TOP8=1` inside fused `k_ring_argmax2_cf` with `0` extra wire bytes, unified 1-pass `Draft::accept_wide(R>=2)` + 4 batch L2PF sites, graph-conditional 0-ULP batch direct certified `lmhead_g16` `R=1..64` + `ops::sample_cert_direct`, refitted smooth convex `kBatchCostUsV7[1..16]`, opt-in `%globaltimer` phase profiler, single-weight-read `G=5..8` exact-wide kernels for `M=65..128`, 2-pass `0-ULP` `lmhead_g16` for `R=65..128`, `WIDE=128` + `WIDE_RG_PIPE=2`, `AR_FUSE_RS=187` `MINR=4`, `MOE_REDASYNC=4`, `DRAFT_FP4=79`, `PF_WOA_FP8=1`, `--prefill-rows 8192` paired BF16/FP8 prefill; `102.7` `×1` → **`361.5` (`366.3` pk) `×16`** Think ON prose, **`629.7`** `c32`, **`679.6`** `c64`, **`15.98K`** `16K` / **`15.15K`** `128K` / **`14.88K`** `256K` cold, **`161/164` `98.17%`** HumanEval ON & **`159/164` @ `336.8 tok/s`** HumanEval OFF), compiled cold Vision (`+81–88%`, `129–133 ms/img`, `58.8×` first-req, 0 recompiles), native multimodal paired prefill + async Engram Half 1 prefetch (`64K+2img` `19.37K tok/s`), `lmhead_g16_finish_direct` (`32–80 B` inline RoCE), DSpark PDL `all_gather`/`argmax2` fusion, `kBF16X` 12-bit router gate, persistent `wq_b+ix`, 2-strip `moe_rows128` FFN AR overlap + `wide_moe_bm` cliff fix, `BM=192` `gemm_fp8_p`, SWA boundary-only + local FP4 compressor AG (`agA 0.2 ms`), simultaneous dual-model `1214` + `a4.0` serving, 16 KB CUDA CJK logit mask, `1214` `_Prompt` protection, standalone [`tools/anthropic_bridge.py`](tools/anthropic_bridge.py), and [benchmarking both profiles](results/1214/README.md). |
