# DeepSeek-V4.1-Flash-1214 Production Recipe (4× NVIDIA DGX Spark)

This repository packages the validated **DeepSeek-V4.1-Flash-1214** stack on a 4× NVIDIA DGX Spark (GB10 `sm_121a`, 128 GiB unified each, TP=4, switchless 2×200G ConnectX-7 hairpin) ring, built first on **Patrick Moorhead's [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4) (Pico v2)** (over Andy Shu's `blaesus/dsgx10`), together with Bonelli Systems Wave 12 & Waves 1E–4 lossless upgrades (`0d00e7b` + pre-relicense MIT `bc8e1af`), `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks` `v1.4`–`v1.9` & PRs `#70`–`#79` lossless TP=4, memory reclamation, sparse Vision & frontend upgrades, `knapcio/ds41-fast` (MIT) pure-lossless GB10 breakthroughs (boot-wide 2 MiB page-sort, `lmhead_g16`, `DRAFT_VOCAB=1`, `k_moe_up_96x192_pipe`, `red.async` MoE, `RouterSort4`), pure-lossless (`0-ULP`) Wave C/D/E decode/prefill/multimodal/Vision upgrades, and live `bertholomus/spark-attic v0.1.9` (`+8.0 GiB` cluster VMM).

![Architecture & Specs Overview](assets/01-overview-specs.png)

## Selected Production Configuration

```bash
PROFILE=balanced
MODEL_REPO=deepseek-ai/DeepSeek-V4.1-Flash-1214
MODEL_NAME=DeepSeek-V4.1-Flash-1214
SLOTS=64
BIG_SLOTS=0
KV_UNITS=144
SESSION_GIB=14
WIDE_ROWS=384
ENABLE_VISION=1
PICO_FRONT_EXTRA="--thinking --effort 25 --max-image-rows 80000 --max-image-rows-in-flight 80000 --max-body-mb 128"
MS_SET="HOST_WFE=7"
```

> **Why `PROFILE=balanced` is the default:** Combines exact FP8 low-concurrency decode (`DEC_FP4=0`, `DEC_GATE=0`) and exact FP8 wide (`WIDE_FP4=0`) with gentle **`OEA=4,12,9`** (keeps top-4 experts exact, `THINK_OEA=4,12`, `FQ_RENORM=0`), CUDA 13.5 **`21.0K` raw (`21.8K` adj) tok/s** cold prefill, fused `TOP8=1` + 1-pass `accept_wide` + batch direct `lmhead_g16 (R<=64)` + `AR_FUSE_RS=187`/`MINR=4` + `MOE_REDASYNC=4` + `GATE_SEP=1` + `DRAFT_FP4=79` + packed `BATCH_PREFILL=2048,2` (`MAXLEN=2048`, `MINTOK=8`), exact-FP8 `--spec-row-ms` + `cfmlp_1214_w1g.bin` confidence gate, `--top-p 0.95` default sampling, and **PR #37 Engram `iowq_affinity`** (which cut `c=8..32` TTFT by **3.6–4.4×**). Delivers **`60/60` (`100.0%`) AIME 25+26**, **`182/198` (`91.92%`) GPQA-Diamond**, **`160/164` (`97.56%`) HumanEval-164 at `c=16`** (**`403.0 tok/s`** refreshed), **`130/134` (`97.01%` strict / `133/134` `99.25%` exact) MATH-500 Level 5 at `c=16` (`360.0 tok/s`, `0/134` length cuts)**, and **`90.39%` IFEval (`541`)** while scaling to **`1,361.0 tok/s` at `c=64`**. Set `PROFILE=lossless` for strict `0-ULP` batch-invariant (`c=1 == c=32`) reproducibility (`OEA=off`), or `PROFILE=max-speed` for maximum raw synthetic throughput.

### Model, Quantization & Memory Footprint
- **Checkpoint:** `deepseek-ai/DeepSeek-V4.1-Flash-1214` (40 layers, 384 routed MoE experts + 1 shared, top-6 active, 64 attention heads, 4 KV-source layers `[2, 8, 14, 20]` with 2× compression + 128-tok SWA + TopK-512 sparse indexer, 2 Engram layers `[1, 14]`, 3-layer DSpark MTP block drafter, 32-layer Vision encoder).
- **Quants & Weights (`PROFILE=balanced`):** Native **FP4 MoE** (`32×32` `ue8m0` scales) + **FP8** (`ue8m0`) attention/dense + **BF16** norms/router/LM-head — **`72.38 GiB/rank` (`289.5 GiB` cluster)**, running exact FP8 decode (`DEC_FP4=0`, `DEC_GATE=0`) and exact FP8 wide (`WIDE_FP4=0`), `DRAFT_FP4=79` (100% lossless verify), `CERT=2` bit-exact LM-head, exact-FP8 `--spec-row-ms` (`19.94..44.84`), `--top-p 0.95`, and gentle `OEA=4,12,9` (`FQ_RENORM=0`, `THINK_EXACT=3`, `THINK_OEA=4,12`, inactive below nine rows, which multiple drafts can exceed even with two clients). **Zero solo MoE pruning** and **exact draft verification** at all temperatures.
- **Context, Dynamic Buddy KV Pool (PR #15), Memory Reclamation (PR #70) & `spark-attic v0.1.9`:** `1,048,576` (**1M**) max context/session (YaRN 16×); **`144` × 64K dynamic buddy KV units = `9.44M` active GPU tokens** (up to **9 concurrent 1M-context sessions**) shared across `64` logical slots + **`14.00 GiB/rank` (`56.0 GiB` cluster, `13.12 GiB/rank` kept between requests, including `+2,044 MiB/rank` / `+8.0 GiB` cluster `spark-attic v0.1.9` CUDA VMM)** + **`32 GiB/rank` (`128 GiB` cluster) persistent NVMe spill**. Enabled by `ScaleCode::raw` + 5-group weight arenas freeing **`+4.5+ GiB/rank`** (`4.03 GiB` MoE scales/router/mHC + `0.44 GiB` gathered attention + `75 MiB` head + lazy VMM Engram + shared `rope_plain`), verified live with **`11.6–13.5 GiB/rank` idle `MemAvailable`** (`14.6–17.1 GiB/rank` at `KV_UNITS=112` / `SESSION_GIB=12`) and `125` kept sessions (`2.09M` positions / `4.72 GiB`) restored in `25.2 ms`.

## Long prompts and copy index preparation (2026-12-31)

Balanced and lossless now start building the prompt's copy index while the GPU processes the prompt. Previously, the first decode step waited for that CPU work. The launcher sets `DSGB10_COPY_OVERLAP=16384` on both profiles. Each rank can run one background build using a private token snapshot and CPU 18 on the Spark. This costs up to one extra host index per rank. An append keeps its incremental index. If a worker is busy, the engine can still build an index synchronously. The engine checks the slot, length and every token ID before accepting a prepared index. Sampling, verification windows, routing and the speculative cost table are unchanged. Set `--setenv DSGB10_COPY_OVERLAP=0` via `PICO_EXTRA` to disable overlap.

The frontend compares long common prefixes in 16 KiB blocks. For prompts of at least 64 KiB it tries the most recent idle session first, then checks the remaining candidates for longer matches. A longer match still wins even if busy. In a separate 262,151-token test on rank 0 with 64 branches, median time holding the session table for a reservation fell from 0.187–0.228 ms to 0.043 ms. Single-session measurements stayed within 0.043–0.045 ms. These are component timings.

### Matched four-Spark results

Each test changed the final question eight times after a cold prime. The table gives median client wall time for a two-token reply. The last column measures the interval from receipt of the first token to stream completion, calculated per request before taking the median. Both builds reused the same number of cached tokens. The baseline was `2f37904`. The candidate used an isolated frontend table to prevent restored histories from matching old questions. The short cases include run-to-run noise. A low-priority frontend test build also overlapped part of the lossless trial. These measurements do not establish a sustained decode throughput gain.

| Profile | Document | Prompt tokens | Total ms before → after | After first token, ms before → after |
| --- | --- | ---: | ---: | ---: |
| Balanced | Code | 49,185 | 206.4 → 203.2 | 43.5 → 40.7 |
| Balanced | Prose | 57,380 | 170.5 → 164.8 | 44.0 → 40.0 |
| Balanced | Code | 294,945 | 235.2 → 224.9 | 50.1 → 42.5 |
| Balanced | Prose | 344,100 | 217.9 → 194.2 | 65.3 → 42.2 |
| Lossless | Code | 49,185 | 206.8 → 203.5 | 40.6 → 40.0 |
| Lossless | Prose | 57,380 | 171.8 → 172.8 | 43.1 → 41.4 |
| Lossless | Code | 294,945 | 238.0 → 230.8 | 51.2 → 42.2 |
| Lossless | Prose | 344,100 | 218.6 → 196.3 | 65.5 → 41.5 |

The first balanced cold primes at 49K, 57K and 295K were 9–16% slower than the reference. A second pass with fresh session IDs and zero cached tokens was within 1.7% of the reference at all four sizes. A warm storage cache may help a later pass. The first-token timings do not show a consistent improvement. The lossless 57K warm median increased by 1 ms.

All 40 outputs and top-three log-probability traces per profile matched, covering 648 generated tokens each. This includes four primes, 32 warm lookups, two 160-token file rewrite prefixes and two 128-token code generations. Each updated profile passed 32 independent ticket lookups and the six Wave 12 checks. These checks cover the tested prompts and schedules.

See [measurements](../results/1214/long-prompt-overlap.json). Run the following commands on an idle ring with a fresh engine cache and fresh frontend table per build. Reuse the same run ID across isolated builds, 6772 for balanced and 6773 for lossless. Use the updated benchmark scripts on both builds. Compare `digest`, `scores`, `prompt`, `cached` and `output` for every request.

```bash
python3 tools/bench/warm_suffix.py --run 6772 --lines 4096,24576 --rounds 8 --logprobs
python3 tools/bench/prefill_burst.py --clients 1 --edit --no-prediction --sizes 1800 --rounds 2 --tokens 160 --seed 51708 --logprobs
python3 tools/bench/prefill_burst.py --clients 1 --sizes 17000 --rounds 2 --tokens 128 --seed 51009 --logprobs
cd ds41f-4xgx10-switchless/frontend
cargo run --release --example long_prefix -- ~/dsgb10/ckpt-official/tokenizer.json
```

## Paired rewrites and long document follow-ups (2026-12-31)

Two greedy requests can now use their own prompts as draft sources without supplying OpenAI `prediction`. Both must start with 24 to 8,192 tokens of history and request at least 48 more tokens each. The engine offers a shared verification step only when each output matches at least 24 consecutive tokens in its own history. Repetition in the new output alone cannot qualify. If either match disappears, the pair returns to ordinary speculation. Each token is still verified. Each client draws drafts only from its own session.

Both profiles set `DSGB10_COPY_PREDICTION_PAIRS=1` and `DSGB10_COPY_PROMPT_PAIRS=8192`. They also support pairs with two explicit predictions. A single explicit prediction in a pair, a batch starting with more than two requests, and solo decoding keep the previous behavior. Rebuild the rank binary and frontend before using the launcher. Both profiles passed 32 ticket lookups at eight clients and all six Wave 12 checks. Set `DSGB10_COPY_PROMPT_PAIRS=0` to disable implicit pairs. Set `DSGB10_COPY_SHARED=0` to disable all paired copies.

Combined output tokens per second include prefill. Times are means for both files to finish over three paired bursts per case. Every complete file contained the requested edit and matched the reference response bytes.

| Profile | Routes per file | Prediction | Before (tok/s) | Updated (tok/s) | Change | Time for both |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Balanced | 32 | No | 256.0 | 442.5 | +72.9% | 2.930 → 1.695 s |
| Balanced | 64 | No | 271.7 | 533.9 | +96.5% | 5.351 → 2.724 s |
| Balanced | 32 | Yes | 251.1 | 429.4 | +71.0% | 2.987 → 1.747 s |
| Lossless | 32 | No | 230.3 | 291.7 | +26.7% | 3.257 → 2.571 s |
| Lossless | 64 | No | 228.6 | 288.4 | +26.1% | 6.360 → 5.042 s |
| Lossless | 32 | Yes | 290.9 | 290.2 | -0.2% | 2.578 → 2.584 s |

Lossless keeps the 16-row cap. All 66 response hashes matched the old build. All 48 top-three log-probability traces also matched across 6,272 tokens. An initial 3.0% drop on ordinary requests reversed to a 1.6% gain with fresh prompts and the order reversed. Pooling the two samples gives 133.5 → 134.1 tok/s. Lossless already supported explicit predictions.

Balanced uses up to 64 shared verification rows. All 42 responses matched the old build byte for byte. **All 12 scored edit traces changed** with the wider verification step. Balanced uses approximate expert routing, so other outputs can change too. The eight ordinary and four mixed-control traces matched. Ordinary throughput measured 141.6 → 141.1 tok/s. These gains apply to concurrent rewrites with long unchanged spans.

For edits near the end of a long user or system message, the frontend can reuse token IDs up to a verified piece boundary inside the old prompt. It searches at most 1,024 bytes back and falls back to the last special-token boundary. It can also tokenize single-line English prose in parallel. The prompt cache hit counts were unchanged.

We measured median time to first token over six changes to the final question in each cached document. All 24 follow-ups per profile returned the right ticket and matched the baseline output. Small timing differences can reflect run-to-run variation.

| Document | Prompt tokens | Cached tokens | Balanced (ms) | Lossless (ms) |
| --- | ---: | ---: | ---: | ---: |
| Code | 49,185 | 48,992 | 161.4 → 162.1 | 167.8 → 165.1 |
| Prose | 57,380 | 57,188 | 127.6 → 126.4 | 129.8 → 125.9 |
| Code | 147,489 | 147,296 | 172.0 → 170.8 | 179.5 → 172.8 |
| Prose | 172,068 | 171,876 | 146.2 → 138.6 | 143.1 → 138.2 |

[Measurements](../results/1214/paired-rewrites.json) compare the complete changes against `a465fd9` on four Sparks. Use the same seeds on each fresh engine and discard bursts with `clean=false`. The two clients edit different Python routing tables. Full rewrites change one timeout and preserve the rest of the file. Scored edits stop after 224 tokens and test prefixes. The ordinary control uses two code-writing requests. The mixed control pairs an edit with a code-writing request. Use a different four-digit run ID for each warm test and exclude trial zero.

```bash
B=tools/bench/prefill_burst.py
python3 "$B" --clients 2 --edit --no-prediction --sizes 32 --tokens 512 --seed 12010
python3 "$B" --clients 2 --edit --no-prediction --sizes 64 --tokens 850 --seed 12020
python3 "$B" --clients 2 --edit --sizes 32 --tokens 512 --seed 12030
python3 "$B" --clients 2 --mixed --no-prediction --sizes 32 --tokens 128 --seed 12040 --logprobs --rounds 2
python3 "$B" --clients 2 --sizes 300,1400 --tokens 96 --seed 12050 --logprobs --rounds 2
python3 "$B" --clients 2 --edit --no-prediction --sizes 24,48,96 --tokens 224 --seed 12060 --logprobs --rounds 2
# Reverse-order lossless control
python3 "$B" --clients 2 --sizes 300,1400 --tokens 96 --seed 15350 --logprobs --rounds 6
python3 tools/bench/warm_suffix.py --run 5504
```

## Concurrent prompts and edits (2026-12-31)

Balanced can process up to 2,048 new text tokens per request in a packed batch. Rebuild the engine and frontend before using the updated launcher. Solo requests keep the normal snapshot interval. Packed medium prompts save their end state and skip the interior snapshot, so a later edit inside the prompt may require replaying more tokens. Image and loop requests retain their existing paths.

On four Sparks, eight simultaneous cold requests with 1,148 or 1,578 input tokens and a 32-token reply cap gave the following means over four bursts (32 requests, same prompts and seeds).

| Balanced, eight clients | Previous | Initial trial | Installed |
| --- | ---: | ---: | ---: |
| Time to first token | 1,106 ms | 625 ms | 794 ms |
| Slowest first token in each burst | 2,166 ms | 802 ms | 1,009 ms |
| Time until all streams finished | 2,589 ms | 1,325 ms | 1,523 ms |

The installed version cut first-token latency by 28% on the matched prompts. On another 48 fresh prompts it averaged 630 ms. Warm follow-ups adding 1,100 words averaged 574 ms, down from 1,053 ms in a separate baseline run with different seeds. Follow-ups reused the cache on both sides of the 2,048-token limit. These timings describe short simultaneous requests.

Balanced reroutes experts based on batch composition. In the initial trial 16 of 32 greedy prefixes matched the previous schedule byte for byte. In the installed run 14 of 32 matched. All 32 independent ticket lookups passed on each updated build. The historical decode rates below were measured separately.

Lossless keeps its packed-only 512-token limit. Trying the larger balanced limit on lossless changed four of 40 outputs and 36 of 40 top-three log-probability traces against serial references.

The first lossless update allowed two simultaneous requests that both supply a nonempty OpenAI `prediction` to share up to 16 verification rows (`DSGB10_COPY_SHARED=16`, `DSGB10_COPY_PREDICTION_PAIRS=1`). Each token still passes through the model. This requires the updated engine, which implements the restriction to pairs. The wider 64-row experiment changed token probabilities, so it was discarded. This first version left ordinary and mixed batches, larger groups and solo requests unchanged.

The edit benchmark changes one timeout value near the top of each distinct Python routing table. It sends the old source as the prediction. Rates include prefill and use the sum of completion tokens divided by the sum of burst wall times, three bursts per case.

| Lossless predicted edits | Previous | Updated | Mean time for both files |
| --- | ---: | ---: | ---: |
| Two clients, 32 routes per file | 232.8 tok/s | 284.3 tok/s | 3.221 → 2.638 s |
| Two clients, 64 routes per file | 235.7 tok/s | 294.2 tok/s | 6.170 → 4.942 s |

All 12 paired files matched the intended edit and the baseline response bytes. The four-client control was essentially unchanged at 312.8 vs 312.0 tok/s. The 12 longer scored edits (24, 48 or 96 routes) matched the stock batch's top-three scores and text for all 240 generated tokens per request. The mixed control paired one predicted edit with one regular generation. Across all scored tests, 76 of 76 responses matched the reference text and top-three log probabilities for 6,176 tokens. For ordinary eight-client bursts, all 72 unscored outputs matched. The tests cover these prompts and schedules only.

Both profiles also reuse spare capacity when extending the copy index and search backwards for the latest reusable tokenizer boundary while holding the session lock. The end-to-end measurements include these changes.

See [burst measurements](../results/1214/prefill-and-edit-bursts.json) and [the benchmark](../tools/bench/prefill_burst.py). To repeat the comparison, use an idle endpoint on rank 0, start each version with a fresh engine cache, and use the same seeds for matched cold prompts. Use a fresh seed range for each multi-turn run. Discard runs marked `clean=false`.

```bash
B=tools/bench/prefill_burst.py
python3 "$B" --clients 8 --sizes 1120,1550 --tokens 32 --rounds 2 --seed 4001
python3 "$B" --clients 8 --sizes 1120,1550 --tokens 32 --rounds 3 --seed 9401 --warm 1100
python3 "$B" --clients 8 --sizes 650,1060,1450,1950 --tokens 20 --rounds 1 --seed 7171 --recall
python3 "$B" --edit --clients 2 --sizes 32 --tokens 512 --seed 6920
python3 "$B" --edit --clients 2 --sizes 64 --tokens 850 --seed 7801
python3 "$B" --edit --clients 2 --sizes 24,48,96 --tokens 240 --rounds 2 --seed 7701 --logprobs
python3 "$B" --mixed --clients 2 --sizes 32 --tokens 96 --seed 8101 --logprobs
```

## Balanced speculative verification cost test (2026-12-31)

**Keep the current `--spec-row-ms` table.** A table fitted to 8,668 timed verification steps predicted GPU time more closely on separate live traffic, but it did not improve solo decode throughput. In the 5,748-step check on prompts above 90,000 tokens, the count-weighted absolute error against the eight observed row means fell from 2.13 to 0.09 ms. The net gate uses differences between costs and estimates tokens per millisecond from the same table. Uniform scaling largely cancels out.

| Verification rows | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original ms | 16.50 | 19.50 | 22.40 | 24.80 | 27.20 | 29.50 | 32.00 | 35.20 |
| Candidate ms | 18.05 | 21.39 | 24.44 | 27.30 | 29.99 | 32.28 | 34.71 | 36.88 |

The [benchmark](../tools/bench/spec_row_ab.py) ran the original, candidate, candidate and original tables in that order on the same engine binary. Each pass used six tasks per prefix length, one client, greedy decoding, thinking off and 224 output tokens. The harness primed each synthetic archive prefix and timed the 223 tokens after first content. It excluded and repeated one request that overlapped other traffic.

| Approximate context | Original tok/s | Candidate tok/s | Change |
| --- | ---: | ---: | ---: |
| 1K | 111.93 | 112.17 | +0.22% |
| 32K | 109.79 | 108.71 | −0.98% |
| 52K | 107.67 | 107.22 | −0.41% |
| 96K | 105.69 | 105.28 | −0.39% |
| 32K–96K pooled | 107.69 | 107.05 | −0.59% |

The initial pass reused different prefix lengths and gave different output on two of 24 prompts, including one long prompt. The final two passes matched cached token counts and output bytes on all 24. On those 18 long requests the candidate ran 0.16% slower. Both needed 1,480 verification steps. The candidate verified about 2.53 drafts per step against 2.50 and accepted about 1.70 for both. These small differences do not establish a repeatable speedup. This test covers solo balanced requests and synthetic contexts through 98,304 archive words.

To repeat, run `python3 tools/bench/spec_row_ab.py > A1.jsonl` on idle rank 0. Restart balanced with `PICO_EXTRA="--spec-row-ms 18.05,21.39,24.44,27.3,29.99,32.28,34.71,36.88"` for the two candidate passes, saving B1.jsonl and B2.jsonl. Restore the original launch flags for A2.jsonl. Use `python3 tools/bench/spec_row_ab.py --compare A1.jsonl B1.jsonl B2.jsonl A2.jsonl` to compare. The [recorded results](../results/1214/spec-row-ms-balanced.json) include the per-request hashes, timings and cache counts in pass order. The intervals reflect variation across sampled prompts and exclude restart effects.

## Live Concurrency Decode Scaling (`c=1` → `c=64`)

![Decode Scaling c=1 to c=64](assets/02-decode-c1-to-c32.png)

Measured live on the refreshed CUDA 13.5 **`PROFILE=balanced`** stack (`DEC_FP4=0`, `WIDE_FP4=0`, `OEA=4,12,9`, `FQ_RENORM=0`, `TOP8=1`, `CERT_G16_MAXR=64`, `AR_FUSE_RS=187`/`MINR=4`, `MOE_REDASYNC=4`, `GATE_SEP=1`, `DRAFT_FP4=79`, `BATCH_PREFILL=1024,2` `MINTOK=8`, `--ring-cap 16777216`, PR #37 Engram `iowq_affinity`):

| Concurrency | Aggregate (`PROFILE=balanced`) | Per User | Mean / Med TTFT | Notes |
|---:|---:|---:|---:|---:|
| **`c=1`** | `94–119 tok/s` *(pk **`114.9`** `T=1.0` prose)* | `94–125 /u` *(Claude Code: `110–169`, `265` on `COPY=1`)* | `0.146–0.159 s` | `T=1.0` prose & `T=0.6` coding |
| **`c=2`** | **`140–155 tok/s`** *(`144.5` pk `T=1.0` prose)* | `72–81 /u` | **`0.158 s`** | Packed `1024,2` (`-28%` TTFT) |
| **`c=4`** | **`204–217 tok/s`** *(`206.2` pk `T=1.0` prose)* | `53–60 /u` | **`0.192 s`** | **`2.23×` lower TTFT** vs unpacked |
| **`c=8`** | **`296–342 tok/s`** | `38–50 /u` | **`0.222 s`** | `T=1.0` prose (`296.4`) → `T=0.6` coding (`342`) |
| **`c=16`** | **`426–555 tok/s`** *(`432.1` pk `T=1.0` prose)* | `28–40 /u` | **`0.319 s`** | **`403.0 tok/s`** on `HumanEval-164 OFF` (`36.2s`) |
| **`c=32`** | **`601–691 tok/s`** | `20–28 /u` | **`0.468 s`** | `600.8` `T=1.0` prose → `691` `T=0.6` coding |
| **`c=64`** | **`855.5–870 tok/s`** *(Think OFF `copies 64`: **`1,361.0 tok/s`**)* | **`14.1–21.3 /u`** | **`0.660 s`** *(OFF: **`24.1 s` / `32.8K` tok**)* | **`64/64 ok` (`+28.0%` vs `fba3dc1`, `-33%` TTFT)** |

Single-user & idle `bench.py` (refreshed CUDA 13.5 `PROFILE=balanced`, `0-ULP` decode/draft upgrades): **`163.2–164.3 tok/s`** `c=1` code median (new peak **`174.3`**), **`90.1 tok/s`** `c=1` chat median (peak **`107.1`**), **`537.5–543.3 tok/s`** `distinct 16`, **`960.6–976.1 tok/s`** `copies 32`, **`1,361.0 tok/s`** `copies 64` (new record, `24.1 s` wall), **`491.2 tok/s`** solo 64-row CopySam (`M=64`, `41.75` accepted/step on `k_moe_down_rg_compact64`).

## Long-Context Prefill (`16K` → `735K`), Cold/Warm Vision & Dynamic Buddy KV Pool

![Long-Context Prefill 16K to 735K & KV Cache](assets/03-prefill-256k-kv-cache.png)

Measured live on refreshed CUDA 13.5 `PROFILE=balanced` (0% cache hit on cold runs):

| Target Context / Workload | Cold / Warm Mode | Latency / TTFT | Verified Speed |
|---:|---|---:|---:|
| **`~16K` (`17,267` tok)** | Cold (`0%` cache) | **`0.972–1.002 s`** | **`17,231–17,759` raw / `19,714–20,192` adj tok/s** |
| **`~64K` (`71,456` tok)** | Cold (`0%` cache) | **`3.400–3.426 s`** | **`20,857–21,013` raw / `21,595–21,824` adj tok/s** |
| **`~64K + 2 images` (multimodal)** | Cold (`0%` cache, native paired prefill) | **`~3.5 s`** | **`19,374 tok/s`** L0–19 / **`18,955`** eng (`+14.3%` / `+11.8%`) |
| **`~128K` (`143,885` tok)** | Cold (`0%` cache) | **`6.853–6.913 s`** | **`20,815–20,997` raw / `21,202–21,362` adj tok/s** (`21,365` L0–19) |
| **`~128K` Warm (`99.91%` hit)** | Warm (`143,758` cached) | **`0.164 s`** (`0.147s` eng) | **`42.1× faster` (`877K eff`)** |
| **`~256K` (`288,764` tok)** | Cold (`0%` cache) | **`14.021–14.045 s`** | **`20,560–20,595` raw / `20,733–20,782` adj tok/s** (`20,807` L0–19) |
| **`~390K` Cold / Warm (`99.9997%`)** | Cold / Warm | **`23.170 s` / `0.055 s`** | **`16,829` / `7.06M eff` (`421×`)** |
| **`~735K` + `32` Images** | Cold (`0%` cache, live) | **`47.32 s`** (`47.24s` eng) | **`15,561+ tok/s`** |
| **Cold Vision `1× / 10× / 30× 1024×768`** | Cold (compiled `_FastViTBody`, `0` recompiles) | **`129.3 ms` / `130.4 ms/img` / `132.8 ms/img`** | **`58.8×` first / `+80.7–88.9%` cold** |
| **Warm Vision `1× / 30×` cached** | Sparse prefix / LRU span cache | **`9.6 ms`** (`1×`) / **`142.4 ms`** (`30×`, `0 ms` ViT) | **`25.4×` warm** |

## Quality, Standardized Benchmarks & Calibration A/B Results

![Quality & Standardized Benchmarks](assets/04-quality-effort-ab.png)

Summary of our verified quality & calibration passes on **`37b342b` + `93eddc6`** (raw artifacts in [`results/1214/`](../results/1214/) and [`results/1214/eval-and-perf-37b342b.json`](../results/1214/eval-and-perf-37b342b.json)):
- **Full 5-Suite Reasoning & Coding Verification (`0d00e7b`, `c=16`, `T=0`, `effort=high`, `0` restarts):**
  - **AIME 2025 + AIME 2026 (`60`):** **`60/60` (`100.00%`)** — `30/30` + `30/30` (`204.7 tok/s`, `0` misses, `0` cuts)
  - **GPQA-Diamond (`198` PhD MCQs):** **`182/198` (`91.92%`)** (`330.5 tok/s`, `0/198` length cuts)
  - **MATH-500 Level 5 (`134`):** **`130/134` (`97.01%`) strict `math-verify`** · **`133/134` (`99.25%`) exact** (**`360.0 tok/s`**, `0/134` cuts, `NON_BOS_GUARD=1`)
  - **HumanEval-164 (`164`):** **`160/164` (`97.56%`)** Think ON (`292.7 tok/s`) & Think OFF (**`403.0 tok/s`** refreshed CUDA 13.5 tuned build, `36.15 s` wall, up from `337.2 tok/s`)
  - **IFEval (`541`, official Google Research verifier):** **`90.39%` p-loose / `89.09%` p-strict / `91.01%` i-loose** (`305.6 tok/s`, `0/541` cuts; first `64` prompts: `96.88%` p-strict / `98.02%` i-strict)
  - **`DSGB10_CERT_CHECK=1` (`WIDE_CERT=1`):** **`0 / 7,536` mismatches** vs exact `gemm_bf16x_head` (`max |coarse-exact|/bound = 0.0595`), **`wave12_gate.py` 6/6 PASS** (`0` CJK leaks, `0` DSML leaks).
- **Exact-FP8 `--spec-row-ms` (`#1b`) + `--top-p 0.95` (`#2`):** Recalibrating `--spec-row-ms` (from `250K+` live `DEC_FP4=0` GPU steps) and switching `dsfront` default `--top-p` from `1.0 → 0.95` lifted live Claude Code agentic decode (`rank.0.log`, `prompt ≥ 10K`) by **`+8.2%`** (`57.0 → 61.7 tok/s`) and `c=1..16` Think ON throughput by `+6%`.
- **Default `--effort 25` for OpenAI chat + monotonic `EFFORT_LEVELS` (`13dfb9b`):** Sweeping `chat/0`, `10`, `15`, `25`, `35`, `50` showed a trained-anchor U-curve where `effort=25` cuts thinking tokens by **40.4%** (`1,925 → 1,146`) and mean coding wall time by **29.0%** (`19.60s → 13.91s`) while preserving coding pass@1. `server.rs` maps strictly monotonic anchors: `none=0`, `minimal=1`, **`low=25`**, **`medium=50`**, **`high=75`**, **`xhigh=90`**, `ultra=95`, `max=100` (Claude Code passes explicit `high` = `75`).
- **`cfmlp_1214` empirical audit:** Testing a bespoke `1214` gate on `9,847` live exact-FP8 anchors confirmed shipped `cfmlp_wave12.bin` already beats it on sampled `T>0, p=0.95` (`0.3795` vs `0.3824` BCE, `99.01` vs `98.85 tok/s`) and trails by only `0.5%` on greedy, so `cfmlp_wave12.bin` stays the default.

## Strictly `0-ULP` Batch-Invariant Profile (`PROFILE=lossless`, `DSGB10_BATCH_EXACT=1`)

When strict `c=1 == c=N` bit-for-bit reproducibility and pure BF16/FP8 prefill are required (`OEA` off, `NON_BOS_GUARD=0` default for unmodified official weights, `DSGB10_BATCH_EXACT=1`, `DSGB10_BATCH_PREFILL=512,2` packed-only), **`PROFILE=lossless`** applies our full pure-lossless (`0-ULP`) engine stack without breaking batch invariance:

- **Fused `DSGB10_TOP8=1` (`pick_top8`) + Unified 1-Pass `Draft::accept_wide(R>=2)` + Batch L2PF:** Stores all 4 ranks' `Cand2` (`8` candidates) directly inside `reduce_cand2_ranks` in fused `k_ring_argmax2` / `k_ring_argmax2_cf` with **0 extra wire bytes** (keeping inline `cf_rec` fusion intact), runs a single-pass `accept_wide` across all `R >= 2` (`0.10–0.14 ms` at `S=2..8`, `0.34 ms` at `S=16`), and adds 4 L2 weight prefetch sites (`0..3` + `prefetch_join`) to `draft_batch` / `draft_batch_wide`.
- **0-ULP Batch Direct Certified `lmhead_g16` (`R=1..64`) + `ops::sample_cert_direct`:** Per-body `cudaGraphConditionalHandle` routes `T=0` and `T>0, top_p>=1.0` (no `top_k`/logprobs) through `cert_head_wide(R, direct=true)` + `ops::sample_cert_direct` (`head = 0.52–0.76 ms`, zero logits DRAM write/read), falling back cleanly to `forward_head_only(R)` + `ops::sample` when `top_p<1`/`top_k`/logprobs are requested.
- **Refitted Smooth Convex `kBatchCostUsV7[1..16]` + Opt-in `%globaltimer` Phase Profiler (`DSGB10_PHASE_PROF=1`):** Refitted to live CUDA 13.5 step latencies (eliminating non-convex `R=3/6/7/8/11/12` bumps in `S=2`/`S=4` draft allocation), paired with zero-overhead opt-in phase timing (`0` graph nodes when unset).
- **Single-weight-read `G=5..8` (`M=65..128`) exact-wide kernels** (`gemv_fp8_rows`, `gemv_bf16_rows`, `gemv_woa_rows`, single-buffered `KU=1` for `G>=5`, zero-spill `kBF16` / `STACK: 0..16`, `LOCAL: 0`; verified `0 / 624,640` bit diffs vs `M=1` and **0 `compute-sanitizer` errors** across `M=65, 80, 96, 112, 128`) + **2-pass `0-ULP` `lmhead_g16` for `R=65..128`**.
- **Exact-FP32 wide overlap, `v1.10` lossless kernels, `kGumbelMlpP95V20`, `0-ULP` packed short-prompt prefill & CUDA 13.5 `D2DBatch`:** `DSGB10_WIDE=128`, `WIDE_RG_PIPE=2` (exact FP32 RS), `AR_FUSE_RS=187` (`MINR=4`), `MOE_REDASYNC=4`, `DRAFT_FP4=79` (FP8 `main_proj` + MXFP4 solo/batch dense & `head4_l3`), `GATE_SEP=1`, `SOLO_LAMBDA_SCALE=0.88`, `PF_WOA_FP8=1`, `DSGB10_UNFUSED_R5=1` (`R=5..8` exact unfused RMSNorm + GEMV), `cudaMemcpyBatchAsync` (`D2DBatch`) across all 7 KV-state paths, `e2m1x8_expand` + 16-bit combined scale loads, `kGumbelMlpP95V20` (`DSGB10_GUMBEL_V20=1`), `DSGB10_PF_NO_DOUT=1` (`+1 GiB/rank` free RAM), `DSGB10_PF_DOWN16_GCB=5`, `DSGB10_PF_IDX_HIST=1`, **strictly `0-ULP` packed short-prompt prefill** (`DSGB10_BATCH_PREFILL_PACKED_ONLY=1`, `DSGB10_PF_WOB_RS <= 512`, `q_rows_small(M)` 2-aligned RDMA + contiguous `spec_prefill_accept` coalescing, per-request `bos_rows` `NON_BOS_GUARD` fix in `ffn_p`), verified **CUDA 13.5 (`V13.5.79`, `sm_121a`)** builds + `dsfront` hardening (`serde_json 1.0.157` `RUSTSEC-2026-0650`, `BigBody` parse semaphore, `LoopGuard` `</think>` recovery, TCP listen backlog `1024`, idle-ring TCP keep-alive, SSH stop keep-alive).

| Metric (`PROFILE=lossless`, `DSGB10_BATCH_EXACT=1`) | Verified Live Result | Notes / Artifacts |
| :--- | :---: | :--- |
| **Strict `0-ULP` Parity (All 4 Branches) & `D2DBatch` KV** | **`unique=1/N PASS`** (`c=2/32` `T=0` direct `g16`; `c=16` `T=1,p=1` `TOP8`; `c=16` `T=1,p=.95` fallback) | CUDA 13.5 (`V13.5.79`) build; `D2DBatch` KV hit `4023/4038`, `wave12_gate.py` **6/6 PASS**, `smoke.sh` **3/3 PASS** (`134.3` eff tok/s), `compute-sanitizer` **0 errors** |
| **Decode (`T=0.0`, Think OFF, `bench.py`)** | `c=1` code **`151.5–161.7`** (**`166.2`** pk) · `c=1` chat **`89.1`** (`99.9–104.3` pk)<br>`distinct 16` **`389.8–409.1 tok/s`**<br>`copies 32` **`629.7`** · `copies 64` **`679.6 tok/s`** | New `0-ULP` records: **`+43–50%`** `d16` vs prior (`272.2`); **`+47.7%` / `+58.0%`** on `c32/c64` (`426.3` / `430.1`) |
| **Decode (`T=1.0, top_p=1.0`, Think ON, `400` max prose)** | **`×1: 102.7`** (`103.4` pk, `50ms` TTFT) · **`×2: 140.7–147.7`** (`144ms`)<br>**`×4: 197.8–207.1`** (`168ms`) · **`×8: 266.7–269.9`** (`216ms`)<br>**`×16: 361.5`** (**`366.3`** pk, `24.3/str`, **`335 ms` TTFT**) | `DSGB10_TOP8=1` + 1-pass `accept_wide(R>=2)` + batch direct `lmhead_g16` + refitted `kBatchCostUsV7` + packed `0-ULP` prefill (`5.6×` lower `×16` burst TTFT) |
| **Cold Prefill (Pure BF16/FP8 + `PF_WOA_FP8=1`, `0%` KV)** | `4K` **`14.87K`** (`352ms`) · `8K` **`14.50–15.47K`** (`609–641ms`) · `16K` **`15.98K`** (`1.10s`, `14.88K` raw)<br>`32K` **`15.31K`** (`2.22s`) · `64K` **`15.41K`** (`4.33s`, `15.14K` raw)<br>`128K` **`15.15K`** (`8.73s`, `15.02K` raw) · `256K` **`14.88K`** (`17.69s`, `14.81K` raw) | Warm GPU clock overhead-subtracted tok/s & raw TTFT (`--prefill-rows 8192`, `PF_PAIRED=1`, `PF_W1W3_PIPE=1`, `PF_IDX_HIST=1`, `PF_NO_DOUT=1` `+1 GiB` free VRAM → `9–12 GiB` idle free) |
| **AIME 2025 + AIME 2026 (`60`, `c=16`, `T=0.0`, `effort=high`)** | **`59 / 60` (`98.33%`) @ `287.1 tok/s`** *(`30/30` AIME 2025 · `29/30` AIME 2026)* | `0` cuts, `0` empty stops (`LoopGuard` `</think>` recovery recovered `AIME25 #29` → **`100%` AIME 2025**) · [`aime-2025-2026-lossless-c16.json`](../results/1214/aime-2025-2026-lossless-c16.json) |
| **IFEval (`541`, Google verifier, `c=16`, `T=0.0`, `effort=high`)** | **`91.50%` p-loose · `90.39%` p-strict** (`91.60%` 4-avg) @ **`307.4 tok/s`** | Beats `balanced` across all 4 metrics (`+1.47 pts` 4-avg), `0` cuts · [`ifeval-541-lossless-c16.json`](../results/1214/ifeval-541-lossless-c16.json) |
| **GPQA-Diamond (`198`, `c=16`, `T=0.0`, `effort=high`)** | **`176 / 198` (`88.89%`) @ `310.9 tok/s`** | `0` cuts, `0` `pred=None` empty stops (`307ea72`) · [`gpqa-diamond-lossless-c16.json`](../results/1214/gpqa-diamond-lossless-c16.json) |
| **HumanEval-164 (Think ON, `c=16`, `T=0.0`, `effort=high`)** | **`161 / 164` (`98.17%`) @ `292.8 tok/s`** | `0` cuts; matches `balanced` (`292.7 tok/s`) · [`humaneval-164-lossless-thinkon-c16.json`](../results/1214/humaneval-164-lossless-thinkon-c16.json) |
| **HumanEval-164 (Think OFF, `c=16`, `T=0.0`, `512` max)** | **`159 / 164` (`96.95%`) @ `336.8 tok/s`** | Bit-identical re-verification on final CUDA 13.5 build; matches `balanced` throughput (`337.2 tok/s`) · [`humaneval-164-lossless-thinkoff-c16.json`](../results/1214/humaneval-164-lossless-thinkoff-c16.json) |
| **MATH-500 Level 5 (`134`, `c=16`, `T=0.0`, `effort=high`)** | **`129 / 134` (`96.27%`) strict** · **`132 / 134` (`98.51%`) exact** @ **`332.2 tok/s`** | `0` cuts (`307ea72`; only 1 genuine math miss) · [`math500-l5-lossless-c16.json`](../results/1214/math500-l5-lossless-c16.json) |

## Included Patches & Community PRs

### Engine & Runtime
- **PR #15 (Dynamic buddy KV unit pool `--kv-units` + `ops::reset_unit_state`):** `112`-unit (`7.34M`-token) binary buddy pool shared across `64` logical slots, eliminating the 5-session cap for `>64K..1M` agents (verified live with **8 concurrent ~100K-token sessions / 797K total prompt tokens in 50.6s at 15.8K tok/s**) and lifting rank-0 free VRAM from `1.85 → 4.39 GiB` (`buddy_test: ALL PASS`).
- **PR #17 (`1M` warm batched prefill + `DSGB10_BATCH_MIN_MS`):** Extends `batch_prefill_packed` warm prefix batching from `16K` to full `1M` context.
- **PR #9 + `DSGB10_PREFILL_INTERLEAVE_MIN_ROWS=8192` (`DSGB10_PREFILL_INTERLEAVE=1`):** Interleaves `1` requested (+ `1` `PAUSE_DRAIN`-drained) decode step between `1,088`-row chunks only on large prefills (`≥ 8,192` new tokens), keeping `3×32K` bomb freeze at **`274.4 ms`** while letting short/medium `2.4K` cold bursts admit un-chopped (`C=32: 433.9 tok/s`, `C=64: 547.0 tok/s`, `44.4s` p95 TTFT).
- **PR #26 (`fast-quality` profile + `guard_seed` + exact JSON)** · **PR #32** (OEA PDL race fix) · **PR #16** (fork collision fix) · **PR #14** (Engram pad alignment) · **PR #25** (race-free `compressor_emit`) · **PR #18** (`1024`/`2048` early KV snapshots) · **PR #13** (`HOST_WFE=7` ~2% idle CPU).
- **16 KB CUDA `__constant__` CJK Logit Bitmask (`engine/model/cjk_ban_mask.h`):** Masks `36,008` Han/CJK/mojibake tokens across `sample.cu`, `CERT=2`, and `dspark.cu` (auto-enabled on non-Han prompts, auto-unlocked on Han prompts, overridable via `allow_cjk`).
- **NAS-safe `evict_cache.py` (`0b2d8d9`):** Removes global `os.sync()` so `systemctl restart` never blocks on unrelated NAS writeback.
- **MiaAI-Lab `v1.4` & community PR upgrades integrated (`PROFILE=balanced`):**
  - **PR #24 (`@reopenpilot`):** Defers `pdl_trigger()` past the grid spin barrier in `engine/attn/indexer.cu` (`index_dense_kernel`), eliminating a GB10 PDL deadlock.
  - **Native `spark-attic` VMM (`@bertholomus` / `f0702f0`):** Fail-closed display-carveout lender (`ATTIC=auto`) adding `+2,044 MiB/rank` (`+8.0 GiB` cluster) warm GPU KV on headless Sparks.
  - **PR #37 (`@cawilliamson`, `IORING_REGISTER_IOWQ_AFF`):** Pins Engram's `io-wq` kernel workers off pinned engine CPUs, cutting concurrent `c=8..32` TTFT by **3.6–4.4×** (`c=8` `0.89s → 0.25s`, `c=16` `1.51s → 0.39s`, `c=32` `2.77s → 0.63s`).
  - **Streaming smoothness (`35d0b77` / `d5c3add` / `99a8e88` / PR #21 `@Muwahhidun` / `v1.5` Tier 2 `caba885`+`64cc0ca`+`db1e92a`):** Adaptive `PREFILL_INTERLEAVE_ROWS=1088`, cached-image continuation interleaving (`!clear_imgs`), `Frame::Submit` outside mutex, `TCP_NODELAY`, Round 3 adaptive SSE jitter buffer, DSML truncation hardening, `SESSION_MARGIN_GIB=6` with Vision, plus `DSGB10_PAUSE_DRAIN=1` (productively drains queued steps on `kCtlPauseHi`, `discarded=0`), `DSGB10_TOKENS_BURST=1`, `DSGB10_PF_DUE_FIRST=1`, `DSGB10_SSE_URGENT_PREFIX=1`, and `DSGB10_SSE_AUTH_HOLDBACK=1` — cutting `C=4` max stall during `20K` cold prefill from **`438.8 ms` → `234.3 ms` (`-46.6%`)** and steady `C=4` p50 from `24.4 → 22.8 ms`.
  - **PR #18 & PR #19 (`@habituallyidle`):** Startup Vision warm-up (`0.317s` warm image E2E) and `SessionTable::unplan()` / `PlanGuard` disconnect cleanup.
  - **Commit `537b29f` (`@njs-io`), gentle `OEA=4,12,9` + `FQ_RENORM=0` + `THINK_OEA=4,12`, and nested `function.namespace` fix.**
  - **PR #70 / #71 / #76 (`149fb37` — Memory reclamation, sparse multi-turn Vision & fleet resilience):** `ScaleCode::raw` compact overflow table + 5-group weight arenas freeing `4.5+ GiB/rank` (`24/24` MoE kernel paths verified **0-bit exact**, `0` `compute-sanitizer` errors), lazy CUDA VMM Engram + shared `rope_plain`, sparse prefix-cached multi-turn Vision (`kFlagImagesSparse=512`, 256-bit mask for `200` images, `ablit` isolation, `NeedImages` fallback — cutting 30-image warm TTFT **`25.4×`** from `3,619 ms → 142.4 ms` with `0 ms` ViT), glibc `M_MMAP_THRESHOLD` leak fix, RDMA peer-drop `leave()`, `service.sh` lock-fd + away-box recovery, and per-rank `memwatch.h` (`10/10` unit tests).
  - **Pure-Lossless `0-ULP` Wave C/D/E Upgrades (`knapcio/ds41-fast` MIT + Mia PRs `#78/#79` + custom GB10 kernels):** Boot-wide 2 MiB physical page-kind sorting (`dsw::sorted_malloc`, all 4 ranks `248–254 GB/s` / `~0.0%` wrong), certified 4-bit two-plane LM head (`lmhead_g16`, `DSGB10_CERT_G16_MAXR=48`) + direct winner path (`lmhead_g16_finish_direct`, `32–80 B` inline RoCE, `0-ULP` 360/360 rows), in-place `DSGB10_DRAFT_VOCAB=1` (`0.00 MB` extra weight RAM, dynamic full-vocab fallback) + DSpark PDL `all_gather`/`argmax2` fusion, lossless `kBF16X` 12-bit router gate (`-35.74 MB/step`), 48-CTA persistent `k_gemv_fp8_norm_p` for `R=2..8` `wqa+wkv` & `wq_b+ix`, early `pdl_launch_dependents()` in `k_router_topk_384`, `DSGB10_AR_FUSE_RS=26` (`MINR=5`) + `early_res`, per-expert `red.async` W1/W3→W2 MoE overlap (`DSGB10_MOE_REDASYNC=6`), 2-strip FFN AR overlap for `moe_rows128` (`DSGB10_WIDE_MOE_RG_MAXR=128`, `DSGB10_WIDE_RG_PIPE=2`) + `wide_moe_bm` cliff fix (`R <= 128 ? 16 : 64`), single-weight-read `BM=192` `gemm_fp8_p`, native multimodal paired prefill + async Engram Half 1 prefetch, 48-CTA 4-stage K64 `k_moe_up_96x192_pipe` (`DSGB10_PF_W1W3_PIPE=1`), SWA boundary-only 256-row AG (`-93.8%` wire) + local FP4 `compressor_emit` AG (`-97.8%` wire, `agA` `0.2 ms`), prior-chunk SB bounds cache (`1.1 MiB`), 128-col DMR band auto-fallback, and compiled `_FastViTBody` + persistent Inductor cache (`+81–88%` cold Vision, `129–133 ms/img`, 0 recompiles). Verified **0 `compute-sanitizer` errors** across all 6 new kernel test suites, **`90/90` Rust tests**, **`40/40` Vision tests**, **`6/6` `wave12_gate.py`**, and **`3/3` `smoke.sh`**.

### Frontend (`dsfront`) & Vision
- **PR #19 (Prompt/stream disconnect cancel):** Aborts in-flight prefill/decode immediately on client disconnect (`42,176`-token cold prompt cancelled in `555 ms` / `0` decode tokens).
- **1214 `_Prompt` special-span protection & `StreamParser` control-token marking (`62063ea`):** Literal `<think>`, `</think>`, `<｜DSML｜...>` in code/diffs round-trip untouched via plain BPE (`68/68` `cargo test --lib` passing, including `sse_pace_ms` clamp).
- **Monotonic `EFFORT_LEVELS` (`13dfb9b`):** `none=0, minimal=1, low=25, medium=50, high=75, xhigh=90, ultra=95, max=100`.
- **PR #11** (incremental DSML tool streaming) · **PR #2** (dual Prometheus `/metrics`) · **PR #21** (`LoopGuard` 512 threshold) · **PR #34** (`--max-tokens 0` follows full 1M context) · **Vision sidecar** (`kMaxImages=200`, `80K` image rows, `dsgx10-vision:v2` on `1214`, PR #18 startup warm-up, `1,024 MiB` host-RAM LRU span cache `--cache-mb 1024`, EXIF orientation `15a6170`, PR #13 truncated-JPEG recovery, `19/19` unit tests + `4/4` live E2E PASS).

## Optional Abliterated Variant (`Blackfrost-AI/Ablagent` `deepseek-v4.1-flash-1214-a4.0`)

`prepare-weights.sh --abliterated` (or `MODEL_VARIANT=abliterated` in `.env`) integrates the hash-locked **[`Blackfrost-AI/Ablagent` `deepseek-v4.1-flash-1214-a4.0`](https://github.com/Blackfrost-AI/Ablagent/tree/main/recipes/deepseek-v4.1-flash-1214-a4.0)** native FP8 DWM (`α = 4.0`, zero SFT) recipe directly into the 4× DGX Spark weight conversion pipeline:
- **CPU-only sparse overlay (`~1.1 GB`, no GPU or `275 GB` shard copy required):** Sparse-clones the `~1 MB` recipe pack (including the bundled `801 KB` fresh-`1214` `hard32` direction bank), runs `scripts/verify_package.py`, builds the `26` patched `layer-00014..00039-wo-b.safetensors` files via `blackfrost_engine.build_fp8_overlay`, and verifies `0` shrunk scales and `0` non-target edits via `blackfrost_engine.verify_fp8_overlay`.
- **100% protected-payload preservation:** Only the `52` `layers.14..39.attn.wo_b` + `.scale` tensors are redirected in `ckpt-ablit/model.safetensors.index.json`; all `L0–L13` weights, all `384` routed MXFP4 experts, Engram tables, Vision encoder, and all `2,401` DSpark MTP tensors remain byte-identical to upstream `DeepSeek-V4.1-Flash-1214`.
- **Requirements:** `pip install numpy safetensors` on rank 0 before running `./prepare-weights.sh --abliterated` (remove existing `~/dsgb10/weights/rank*.dsw` first if switching from `official`).

### Simultaneous Dual-Model Serving (`DeepSeek-V4.1-Flash-1214` + `DeepSeek-V4.1-Flash-1214-a4.0`)

Instead of choosing only one checkpoint, this repo supports serving **both** official `DeepSeek-V4.1-Flash-1214` and Blackfrost `a4.0` **concurrently inside a single `dsgb10_rank` ring**:
- **How it works (`DSGB10_ABLIT_OVERLAY` + `dsfront --ablit-alias a4.0`):** Each rank loads the `26` `L14..L39` `attn.wo_b` + `.scale` overlay tensors into L1-tiled host-RAM banks alongside the official `wo_b` bank (`520.5 MiB` host RAM/rank, **`0` extra steady-state GPU VRAM**). On a variant transition, `Model::set_ablit()` swaps those `26` matrices in-place inside the existing writable weight arena, refreshes `wob_4`/`sob_4` and `prefill` shards (`prefill_refresh_wob`), and leaves all captured CUDA graphs, `DSpark` drafting, `COPY=1`, and `WIDE_FP4=0/15` untouched.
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
# Edit .env (LISTEN_ADDR, DATA_DIR, SLOTS=64 BIG_SLOTS=0 KV_UNITS=144 WIDE_ROWS=384, ENABLE_VISION=1)
./build.sh -j 4
./prepare-weights.sh --official
./start.sh

# Run C++ & Rust verification tests
./ds41f-4xgx10-switchless/engine/build/server/buddy_test
./ds41f-4xgx10-switchless/engine/build/model/wave12_invariants_test
./ds41f-4xgx10-switchless/engine/build/server/spec_batch_test
(cd ds41f-4xgx10-switchless/frontend && cargo test --lib)
```
