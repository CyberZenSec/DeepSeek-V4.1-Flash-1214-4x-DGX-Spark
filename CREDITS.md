# Credits & Lineage

This repository combines and builds directly on several open-source projects and community breakthroughs for **DeepSeek-V4.1-Flash** on **NVIDIA DGX Spark (GB10)**. Please credit the upstream authors when reusing this fork, scripts, patches, or benchmark numbers.

## Core Inference Engine Lineage

### Patrick Moorhead (`@Picom-code`) — `pico-dgx-ds4` (Pico v2)
- Repository: https://github.com/Picom-code/pico-dgx-ds4 (MIT)
- **Primary foundation of this stack.** Forked `blaesus/dsgx10` and engineered Pico v2: 1M context window, 16-user multi-stream batching, copy drafts, `DSGB10_OEA`, `DSGB10_CF_MLP`, `DSGB10_CERT`, `DSGB10_END_EARLY`, Gumbel-coupled drafts, L2 prefetch planning, multimodal image/video encoder integration, and the community PR ecosystem.

### Andy Shu (`blaesus`) — `dsgx10` (Original Engine)
- Repository: https://github.com/blaesus/dsgx10 (MIT)
- Built the from-scratch C++/CUDA/Rust inference engine (`dsgb10_rank` + `dsfront`), switchless 4× ConnectX-7 RoCEv2 ring runtime, GB10 `sm_121a` MXFP4/FP8 kernels, Engram NVMe tables, and DSpark speculative decoding engine that Pico builds upon.

## Model & Checkpoint Authors

### DeepSeek AI — `DeepSeek-V4.1-Flash-1017`
- Model: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017 (MIT)
- Model weights, architecture, top-512 sparse attention, Engram tables, 3-block DSpark MTP speculative drafter, and reference encoding (`encoding-1017`).

### drowzeys ("Keys") — Abliterated `wo_b` L10–35 Overlay
- Model overlay: https://huggingface.co/drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated
- GitHub: https://github.com/drowzeys/
- Created the `wo_b_l10_35_1017.safetensors` overlay supported by `./prepare-weights.sh --abliterated` and pioneered DSpark concurrency/abliteration tooling across the DGX Spark community.

## DGX Spark Recipe & Community Inspiration

### MiaAI-Lab
- Repository: https://github.com/MiaAI-Lab/DeepSeek-v4-Flash-DSpark-2x-DGX-Spark (MIT)
- Inspired this repository's clean operator recipe layout, reproducible scripts, and transparent benchmark reporting, plus `sparkDash` tooling for DGX Spark.
- **Thanks also to the broader DGX Spark DeepSeek-V4 community contributors:** `@reopenpilot` (PR #24 `index_dense_kernel` PDL deadlock fix), `@bertholomus` ([`bertholomus/spark-attic`](https://github.com/bertholomus/spark-attic) display-carveout CUDA VMM lender), `@Muwahhidun` (PR #21 cached-image continuation interleaving), `@luciusbono` (Vision EXIF orientation normalization `15a6170`), `@Suoriks` (PR #13 truncated-JPEG recovery), **Tony D (`tonyd2wild`)**, **Rafael Caricio**, **Fraser Price**, **@u1tra_instinct**, and **Anemll**.

## Hardware & Systems Tooling

### NVIDIA
- NVIDIA DGX Spark (GB10 `sm_121a` Blackwell unified-memory workstation), CUDA 13 native NVFP4/FP8 MMA instructions, ConnectX-7 `mlx5dv` RDMA-TX flow steering & `tc flower skip_sw` hardware ASIC hairpin offloads, and `nvcr.io/nvidia/pytorch:26.07-py3`.

## Wave 12 Prefill/LM-Head & Hairpin Kit (`spark-max`)

### Michael De Blok (`@michaeldeblok`) / Bonelli Systems (`bonellisystems`)
- Repository: https://github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark (MIT)
- **11 `spark-max` engine commits (`7734aab`..`2d77627`):**
  - Rank-0 page-cache eviction restoring the full `12.00 GiB`/rank RAM session store (`262fccd`)
  - DP=4 row-sharded prefill attention, L2 GEMM swizzle, and prefill profiler (`dcf7804`)
  - Overlapped DP shared expert, L2-resident BF16/FP32 atomic MoE strip combine, BF16 reduce-scatter (`904ba7b`)
  - Zero-spill 32-head fused DP sparse attention (`8a290d5`)
  - `CERT` + `RELAX_P` coexistence and low-temp `RELAX_MAXT` (`968bfc2`)
  - `DSGB10_RING_DIRECT=3` direct opposite-rank RDMA for hardware-hairpinned rings (`5791985`)
  - `RELAX_TGAP`, 1-part mHC boundary, and dynamic decode MoE tail pruning (`309c79f`)
  - Blackwell 488-TFLOPS NVFP4 sparse prefill QK (`ATTN32=3`) & wide core-only MoE pruning (`5e69b38`)
  - Fused MXFP8 attention output + 244-TFLOPS FP8 `wo_a` (`WOA_FP8=1`), singleton-aware solo MoE pruning, and `kMaxP=24` OEA (`ebbf1bc`)
  - Device-side 2,048-token trigram + 32-token bigram anti-repetition guard (`DSGB10_RELAX_NOREP=2048`) in `k_sample` (`2d77627`)
- **ConnectX-7 Hardware ASIC Hairpin Kit (`networking/`):** `cx7_tx_tag.c` RDMA-TX `0x88b5` tagger, auto-discovering `generate-hairpin-conf.sh`, `setup-nic-hairpin.sh`, and `cx7-hairpin.service`.
- **4-Spark DSpark Self-Distillation & Gate Recalibration (`training/`, `cfmlp_wave3.bin`):** Parallel FP8-STE input-bridge drafter distillation pipeline and Wave-3 confidence MLP (`Val BCE 0.592 → 0.371`).
- **5-Section 0K–1M Benchmark Suite (`bench/`, `results/`):** End-to-end speed/goodput, 0K–1M prefill/decode, Thinking ON/OFF, RULER 16K–256K, exact GPU LM-head KL/perplexity, JSON/tool adherence, and 8K+ degeneration verification.
- **Wave 1E–4 Lossless `1214` Ratchet Upgrades ([`bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark`](https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark)):** Lockless ConnectX-7 Thread-Domain `ibv_alloc_td` + `ibv_create_qp_ex` (`912/924B` inline), 64-bit packed GPU doorbells, `FastDiv`/`uint4` collectives, 2-hop pipelined `bcast_host`, exact branch-and-bound lazy-chord `1M` prefill indexer (`PF_IDX_PRUNE=2`), slice-pipelined `bndA -> agF` prefill (`PF_AG_SLICES=2`), 1-barrier 3-stage `attn_p32_nvf4`, `k_moe_up_128r_fp4` / `k_moe_down_reg_fp4_bf16`, `attn_wide_kernel` (`4B e2m1x8` HW dequant), 512-thread wide SMEM indexer, `WIDE_CERT` + `k_cert_bf16x_dense64` LM head, dead BF16 `y` elimination, Evolved G04 exact-FP8 GEMVs & `moe_pol_ef()` L2 protection, Tensor-Core `markov_wide_kernel` + `k_gemm_mxf4_k128_f32_p` + `-345 MiB/rank` `Draft::enable_batch` cleanup, single-row `STACK:0` `k_sample`, 3-anchor `CopySam` (`DSGB10_COPY_SAM=1`, `COPY_SELF=1`), CED `Session::tail_snap`, async Engram RowCache prefetch + `O(1)` demand promotion + `k+1/k+2` lookahead sensor, lock-free 2-phase frontend `SessionTable`, Bugs #1/#2/#7/#11b/#14C/#15 fixes, and verification tools (`check_sass_and_spills_w2.py`, `evolve_kernels_gb10.py`, `torture_swarm_10k_w2.py`).

## DeepSeek-V4.1-Flash-1214 & `PROFILE=balanced` Credits

### DeepSeek AI — `DeepSeek-V4.1-Flash-1214`
- Model: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214 (MIT)
- Updated `1214` checkpoint weights, DSpark MTP drafter, and `1214` `_Prompt` control-token & grounding encoding.

### Mia's AI Lab (`MiaAI-Lab`) — `DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks` (`v1.3`–`v1.10` & PRs `#70`–`#87`)
- Repository: https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks (MIT)
- Validated gentle `OEA=4,12,9` across 298 paired `c=16` tasks, surfaced & integrated upstream **PR #37** (`IORING_REGISTER_IOWQ_AFF` Engram `io-wq` affinity — cutting concurrent `c=8..32` TTFT by `3.6–4.4×` here), `serve.cpp` `rot_` spin-wait fix (`537b29f`), nested `function.namespace` fix, `v1.4`–`v1.6` streaming smoothness (`Frame::Submit` outside mutex, `TCP_NODELAY`, adaptive SSE jitter buffer, DSML truncation hardening, `PREFILL_INTERLEAVE_ROWS=1088`, `SESSION_MARGIN_GIB` auto-relaxation, `PAUSE_DRAIN`, `TOKENS_BURST`, `PF_DUE_FIRST`, `SSE_URGENT_PREFIX`, `SSE_AUTH_HOLDBACK`, `VERIFIED_PUBLISH=2`, `DSGB10_SSE_ZERO_TRACE`), native `spark-attic` CUDA VMM integration (`f0702f0`), `v1.5`–`v1.10` lossless decode & collective kernels (`HC_RES_EARLY`, `ROUTER_PRE2`, `MOE_UP_PRED`, `DOWN_RG32`, `DOWN_RG64` 46-CTA `k_moe_down_rg_compact64`, `RouterSort4` adapted from `knapcio/ds41-fast` MIT, generalized `k_allreduce_hc_rs` across FP32/BF16 `R=1..64`, SMEM XOR, `gemv_fp8_r16_mt2` + `TARGET_MT2=227`, `c3` post-arrival L2PF `p4=16`, SM-balanced `T=7` `DOWN_GEOM=1,1,1` `STACK:0`, short-context attention & upstream indexer GEMV elision `ATTN_ELIDE=127`, `DSGB10_DSPARK_SKIP_ZERO`, `DRAFT_AR_BULK=32,0`, `SOLO_NET`, `BATCH_ALLOC_V7`, `DSGB10_TOP8` / `pick_top8` 8-candidate Gumbel draft acceptance across all 4 ranks' top-2, `D2DBatch` `cudaMemcpyBatchAsync`, `DSGB10_UNFUSED_R5`, `kGumbelMlpP95V20`, 52-byte 4-rank `RankConfig` startup handshake), `v1.7`–`v1.10` reliability & security fixes (`LoopGuard::check_in_tool()` + incomplete-tool abort error, `k_allreduce_hc_wide` Warp 0 vs 31 race fix, `state_unspill()` snapshot-first page exchange, `k_moe_down_g` bounds guard), `DSGB10_NON_BOS_GUARD` (based on `sgl-project/sglang#58929` by `@yudian0504`), PR #17 fast peer-death detection (`peers.h`, `peers_model`, `peers_mutants.py`), PR #18 vision startup warm-up, PR #19 `PlanGuard` + `sse_pace_ms` clamp, **PR #78/#79** multimodal vision/video frontend & `docs/vision.md` improvements, `MAX_TOKENS=262144`, and the `tools/validate/` suite (`smoothness.py`, `validate.py`, `toolcheck.py`, `prompt_reuse.py`, `end_of_turn.py`, `anthropiccheck.py`).

### `knapcio` — `knapcio/ds41-fast` (MIT)
- Repository: https://github.com/knapcio/ds41-fast (MIT)
- Pure-lossless GB10 (`sm_121a`) systems & kernel breakthroughs adapted for TP=4 in this stack:
  - **Boot-wide 2 MiB physical page-kind sorting (`ds41_page_sort`, `ds41_sort_memory`):** Sorts physical 2 MiB allocations across weights, `PLayer`, `ScaleCode`, `lmhead_g16`, `w.gate_x`, `code_head`, and KV pools, lifting all 4 DGX Spark ranks from mixed `225–230 GB/s` to `248–254 GB/s` (`~0.0%` wrong).
  - **Certified 4-bit two-plane LM head (`lmhead_g16`, `DSGB10_CERT_G16`):** Exact `0-ULP` coarse-to-fine LM head (`1.36×–1.64×` faster than FP8 coarse at `R=1..32`).
  - **In-place Draft Vocabulary Pruning (`DSGB10_DRAFT_VOCAB=1`):** Reorders `head4`, `head4_l3`, and `markov8` in place (`0.00 MB` extra weight RAM, `31.9%` fewer rows on Rank 0) with dynamic full-vocab fallback inside CUDA graphs.
  - **Persistent 48-CTA 4-stage K64 prefill MoE up (`k_moe_up_96x192_pipe`, `DSGB10_PF_W1W3_PIPE=1`):** `+3.5% to +5.4%` speedup on real DeepSeek weights (`0-bit` exact).
  - **Per-expert `red.async` W1/W3→W2 MoE overlap (`DSGB10_MOE_REDASYNC`):** Hides W2 launch/reduction behind W1/W3 for `M ≥ 6` (`0-ULP` exact).
  - **`RouterSort4`:** 4-way bitonic MoE router sort (`0-bit` exact).

### Blackfrost AI — `Ablagent` (`deepseek-v4.1-flash-1214-a4.0`)
- Repository: https://github.com/Blackfrost-AI/Ablagent
- Recipe: https://github.com/Blackfrost-AI/Ablagent/tree/main/recipes/deepseek-v4.1-flash-1214-a4.0
- Native FP8 DWM (`α = 4.0`, zero SFT) `layers.14..39.attn.wo_b` sparse overlay & `hard32` direction bank used by `./prepare-weights.sh --abliterated` and simultaneous dual-model serving (`DeepSeek-V4.1-Flash-1214` + `DeepSeek-V4.1-Flash-1214-a4.0`).

### Upstream Community PR Contributors (`Picom-code/pico-dgx-ds4` & `MiaAI-Lab`)
- Thank you to **`@christopherowen`** (Mia PR #70: multi-group weight arenas freeing `4.5 GiB/rank` of coded MoE raw scales via `ScaleCode::raw` + gathered attention/router/mHC/raw head, lazy CUDA VMM Engram buffers, shared DSpark `rope_plain`, `dsfront` glibc `M_MMAP_THRESHOLD` leak fix, RDMA peer-drop `leave()` + `service.sh` box-away recovery, and per-rank `memwatch.h`), **`@aleka07`** (Mia PR #46 `ScratchArena` prefill scratch reuse `DSGB10_PF_SCRATCH=1`, Mia PR #71 sparse prefix-cached multi-turn Vision — adapted here with `kFlagImagesSparse=512`, 256-bit presence mask for `kMaxImages=200`, and `ablit` namespace isolation — and Mia PR #81 `LoopGuard` `</think>` reasoning-loop recovery), **`@csillag`** (Mia PRs #83–#87: `serde_json 1.0.157` `RUSTSEC-2026-0650` DoS fix, `BigBody` large-request parse concurrency cap + `malloc_trim(0)`, idle-ring TCP keep-alive in `ring.cpp`, SSH stop keep-alive timeout in `service.sh`/`ringlock.sh`, and keeping API keys off command lines in smoke tests), **`@coderb`** (Mia PR #76 dead-supervisor ring lock release in `service.sh`), **`@cawilliamson`** (PR #37 Engram `io-wq` affinity), **`@njs-io`** (`serve.cpp` spin-wait fix `537b29f`), **`@cryptobandit-builds`** (Picom PR #55 opt-in `--engram-prefault`), **`@habituallyidle`**, **`@imadcat`**, **`@thkempka`**, **`@grisetio`**, **`@ajclark`**, **`@meanaverage`**, **`@piresbruno`**, **`@nickharris808`** (`certhead`), and all `pico-dgx-ds4` PR authors (`#2`, `#9`, `#11`, `#13`, `#14`, `#15`, `#16`, `#17`, `#18`, `#19`, `#21`, `#25`, `#26`, `#32`, `#34`, `#55`).

### CyberZenSec (`@CyberZenSec`) — Standalone `1214` `PROFILE=balanced` Recipe
- Repository: https://github.com/CyberZenSec/DeepSeek-V4.1-Flash-1214-4x-DGX-Spark (MIT)
- **`PROFILE=balanced` default** (exact FP8 decode `DEC_FP4=0` + exact FP8 wide `WIDE_FP4=0` + `OEA=4,12,9` / `FQ_RENORM=0` / `THINK_OEA=4,12` + `NON_BOS_GUARD=1` + Bonelli Waves 1E–4, Mia `v1.7`–`v1.9` & `knapcio/ds41-fast` lossless integration + `ScratchArena` `PF_SCRATCH=1` + calibrated exact-FP8 `--spec-row-ms` + `--top-p 0.95` + PR #37 + PR #24 / PR #21 + live `spark-attic v0.1.9` `+8.0 GiB` VMM), simultaneous dual-model `1214` + `a4.0` engine serving (`0` extra VRAM, isolated KV), 16 KB CUDA CJK logit mask (`0` Han leaks), `1214` `_Prompt` special-span protection, monotonic `EFFORT_LEVELS`, `200`-image Vision scaling, standalone `tools/anthropic_bridge.py` (`<system-reminder>` interleaved thinking fix + `budget_tokens=31999 → high`, submitted upstream as PR #22; opt-in `DSGB10_FQ_RENORM` submitted upstream as PR #23), upstream `k_topk_from_hist_ov` self-zeroing fix ([Bonelli Issue #1](https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark/issues/1)), `k_moe_down_rg_compact64` `Params::E` initialization fix (`37b342b`), and **pure-lossless (0-ULP / 0-bit) Wave C/D/E engineering**:
  - **Cold & Warm Vision (`+81–88%` cold, `58.8×` first request, `25.4×` warm):** Persistent TorchInductor cache, `_FastViTBody` `torch.compile(dynamic=True)` + thread-local `torch.set_default_device("cuda")` fix (0 runtime recompiles), single-pass PIL/EXIF `ThreadPoolExecutor`, and batched `Aligner` (`VISION_BATCH=4`).
  - **Native Multimodal Paired Prefill + Async Engram Half 1 Prefetch:** Added `img_runs` embed injection & VL router bias to `prefill_paired` and fixed `serve.cpp` `max_chunk` Engram prefetch (`+14.3%` L0–19 / `+11.8%` engine on `64K+2img` → `19,374 / 18,955 tok/s`).
  - **Direct Certified Winner Path (`lmhead_g16_finish_direct`, `DSGB10_CERT_DIRECT=1`):** Skips clearing/scanning `R×32,320` logits and shrinks the LM-head RoCE collective from `4,496 B` → `32–80 B` inline (`0-ULP` across 360/360 rows).
  - **DSpark Comm Fusion & Pure-Lossless Decode/Prefill Kernels:** Single-kernel PDL `RingComm::all_gather` (18→6 launches) + 1-CTA PDL `RingComm::argmax2` with piggybacked `cf_rec` (`32 B` inline), lossless `kBF16X` 12-bit router gate (`-35.74 MB/step`), 48-CTA persistent `k_gemv_fp8_norm_p` for `R=2..8` `wqa+wkv` & `wq_b+ix`, early `pdl_launch_dependents()` in `k_router_topk_384`, 2-strip FFN AR overlap for `moe_rows128` (`DSGB10_WIDE_MOE_RG_MAXR=128`, `DSGB10_WIDE_RG_PIPE=2`) + `wide_moe_bm` cliff fix (`R <= 128 ? 16 : 64`), single-weight-read `BM=192` `gemm_fp8_p`, SWA boundary-only 256-row AG (`-93.8%` wire) + local `compressor_emit` in-place FP4 AG (`-97.8%` wire, `agA` `0.2 ms` / `0.08%`), prior-chunk SB bounds cache (`1.1 MiB`), and 128-col DMR band auto-fallback (`DSGB10_PF_DMR_BAND128`).
  - **Strictly `0-ULP` Batch-Invariant `PROFILE=lossless` (`DSGB10_BATCH_EXACT=1`) Acceleration, `lmhead_g16` `top_p`/`top_k` Fix (`307ea72`), `DSGB10_TOP8` Fused Comm, Unified `accept_wide`, Batch Direct `lmhead_g16` & `v1.10` / CUDA 13.5 Integration:** Added single-weight-read `G=5..8` (`M=65..128`) exact-wide kernels (`gemv_fp8_rows`, `gemv_bf16_rows`, `gemv_woa_rows`; `0 / 624,640` bit diffs & `0` `compute-sanitizer` errors), 2-pass `0-ULP` `lmhead_g16` for `R=65..128`, fixed `k_cert_g16_rows` `top_p < 1.0`/`top_k > 0` full-logit fallback, ported `DSGB10_TOP8=1` (`pick_top8` from `MiaAI-Lab` MIT) directly into fused `k_ring_argmax2` / `k_ring_argmax2_cf` with `0` extra RDMA wire bytes (preserving inline `cf_rec` fusion), unified 1-pass `Draft::accept_wide` for all `R>=2` + 4 batch L2 prefetch sites, engineered graph-conditional 0-ULP batch direct certified `lmhead_g16` (`R=1..64`) + `ops::sample_cert_direct` (`head = 0.52–0.76 ms`, zero logits DRAM write/read), refitted smooth convex `kBatchCostUsV7[1..16]` to live CUDA 13.5 latencies + added opt-in zero-overhead `%globaltimer` phase profiler (`DSGB10_PHASE_PROF=1`), defaulted `NON_BOS_GUARD=0` in `PROFILE=lossless` (unmodified official weights, overridable) + fixed per-request `bos_rows` in packed `ffn_p`, ported MIT `v1.10` lossless optimizations (`MiaAI-Lab` `a8a18b1`/`84fbfc6`/`ee9a071`: `D2DBatch` `cudaMemcpyBatchAsync`, `DSGB10_UNFUSED_R5=1`, `e2m1x8_expand` + 16-bit combined scale loads, `score_kernel_r1` / `hc_partial_kernel` / `k_moe_up_96x192` `32/160` tuning, `BM<=64` stage unrolling, `GemvCfg{1,1,8}`/`{1,2,8}` draft/cert heads, `kGumbelMlpP95V20`, `q_rows_small(M)` 2-aligned small-M RDMA + contiguous `spec_prefill_accept` coalescing, `DSGB10_PF_WOB_RS <= 512`, `DSGB10_BATCH_PREFILL_PACKED_ONLY=1`, `DSGB10_PF_NO_DOUT=1` / `DSGB10_PF_DOWN16_GCB=5` / `DSGB10_PF_IDX_HIST=1` / `DSGB10_PF_WOA_FP8=1`, `AR_FUSE_RS=187` `MINR=4`, `MOE_REDASYNC=4`, `DRAFT_FP4=79`, CUDA 13.5 `V13.5.79` builds + optional `DSGB10_GREEN_CTX`), `knapcio/ds41-fast` PR `#132`-inspired `1024` TCP listen backlog, and `MiaAI-Lab` PRs `#81` & `#83–#87` (`LoopGuard` `</think>` recovery, `serde_json 1.0.157` `RUSTSEC-2026-0650`, `BigBody` semaphore, idle-ring TCP keep-alive, SSH stop keep-alive) — lifting `PROFILE=lossless` to **`166.2 tok/s`** `c=1` code peak, **`102.7 tok/s`** (`103.4` pk) `×1` → **`361.5 tok/s`** (`366.3` pk, `335 ms` TTFT) `×16` Think ON prose, **`389.8–409.1 tok/s`** `distinct 16`, **`629.7 tok/s`** `copies 32`, **`679.6 tok/s`** `copies 64`, **`15.98K`** `16K` / **`15.41K`** `64K` / **`15.15K`** `128K` / **`14.88K`** `256K` warm-clock cold BF16/FP8 prefill, and **`59/60` (`98.33%`, `30/30` AIME 2025)** AIME 25+26 @ `287.1 tok/s`, **`91.50%` p-loose / `90.39%` p-strict** IFEval @ `307.4 tok/s`, **`176/198` (`88.89%`)** GPQA-Diamond @ `310.9 tok/s`, **`161/164` (`98.17%`)** HumanEval-164 Think ON @ `292.8 tok/s`, **`159/164` (`96.95%`)** HumanEval-164 Think OFF @ **`336.8 tok/s`** (re-verified bit-identical on final build), **`129/134` strict / `132/134` exact** MATH-500 L5 @ `332.2 tok/s`, plus unthrottled 10-task TB4.1 (`278/300` `92.7%` micro, `0` timeouts).
  - **End-to-end live verification** across **AIME 25+26 (`60/60` `100.0%`)**, **GPQA-Diamond (`182/198` `91.92%`)**, **MATH-500 Level 5 (`133/134` `99.25%` exact @ `360.0 tok/s` balanced; `131/134` @ `331.3 tok/s` lossless)**, **HumanEval-164 (`161/164` `98.17%` lossless / `160/164` `97.56%` balanced)**, **IFEval (`541` official Google verifier)**, **Terminal-Bench 4.1 (`60%` union / `50%` single / `kv-live-surgery 12.42×`)**, `c=1..64` (**`1,310–1,332.5 tok/s`** `copies 64`, **`962–976 tok/s`** `copies 32`, **`530–543 tok/s`** `distinct 16`, **`164.3 tok/s`** `c=1` code / **`88.7–91.7 tok/s`** `c=1` chat), **`19.95K tok/s`** L0–19 (`19.4K` TTFT) `128K` cold prefill, **`19.37K tok/s`** `64K+2img`, and **`129–133 ms/img`** cold Vision.

## Licenses

- All upstream `dsgx10` / `pico-dgx-ds4` code and all `spark-max` engine additions, recipe scripts, networking tools, training scripts, and docs in this repository are **MIT licensed** ([LICENSE](LICENSE)).
- Third-party material inherited from `dsgx10` is detailed in [NOTICE](NOTICE).
- Model weights, Docker base images, and CUDA toolkits remain governed by their respective upstream licenses.
