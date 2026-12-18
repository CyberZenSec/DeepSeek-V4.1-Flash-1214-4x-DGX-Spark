# DeepSeek-V4.1-Flash-1214 on 4× NVIDIA DGX Spark

<p align="center">
  <img src="https://img.shields.io/badge/model-DeepSeek--V4.1--Flash--1214-0f172a?style=flat-square&labelColor=000000" alt="Model">
  <img src="https://img.shields.io/badge/hardware-4x%20NVIDIA%20DGX%20Spark%20(GB10)-76b900?style=flat-square&labelColor=000000" alt="Hardware">
  <img src="https://img.shields.io/badge/decode%20@%20c=64-870--929%20tok/s%20(exact%20FP8)-16a34a?style=flat-square&labelColor=000000" alt="Decode">
  <img src="https://img.shields.io/badge/prefill-16.1K%20cold%20%7C%200.25s%20warm%20@%20308K-2563eb?style=flat-square&labelColor=000000" alt="Prefill">
  <img src="https://img.shields.io/badge/KV%20pool-7.34M%20GPU%20tok%20(64%20slots)-7c3aed?style=flat-square&labelColor=000000" alt="KV Pool">
  <img src="https://img.shields.io/badge/TB4.1-60%25%20(6/10%20union%20%7C%205/10%20single%20%7C%2095.7%25%20micro)-10b981?style=flat-square&labelColor=000000" alt="Quality">
  <img src="https://img.shields.io/badge/license-MIT-f59e0b?style=flat-square&labelColor=000000" alt="License">
</p>

Production recipe for running **[`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** locally on **4× NVIDIA DGX Spark** (GB10 `sm_121a`, 512 GiB unified memory, TP=4 over a switchless 2×200G ConnectX-7 hairpin ring).

Built first and foremost on **Patrick Moorhead's [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4) (Pico v2)** (forked from Andy Shu's [`blaesus/dsgx10`](https://github.com/blaesus/dsgx10)), integrating exact-FP8 decode, Wave 12 prefill/LM-head kernels, `MiaAI-Lab` concurrency & reliability upgrades (`OEA=4,12,9`, PR #37 Engram `iowq_affinity`, PR #18 vision warm-up, PR #19 `PlanGuard` disconnect cleanup), simultaneous dual-model serving (`1214` + Blackfrost `a4.0`), `200`-image Vision support, and a standalone Anthropic `/v1/messages` bridge for Claude Code.

> **Deep dive:** [`docs/RECIPE-1214.md`](docs/RECIPE-1214.md) · **Latest live verification:** [`results/1214/acceptance-and-perf-v14-pr24.md`](results/1214/acceptance-and-perf-v14-pr24.md) · **Raw artifacts:** [`results/1214/`](results/1214/)

![DeepSeek-V4.1-Flash-1214 Architecture & Specs](docs/assets/01-overview-specs.png)

---

## Measured Results (`PROFILE=balanced`)

All numbers below were measured directly on our live 4× DGX Spark ring running `DeepSeek-V4.1-Flash-1214` with the default **`PROFILE=balanced`** configuration (`DEC_FP4=0`, `WIDE_FP4=0`, `OEA=4,12,9`, `THINK_OEA=4,12`, `FQ_RENORM=0`, `CERT=2`, exact-FP8 `--spec-row-ms`, `--top-p 0.95`, `SLOTS=64`, `KV_UNITS=112`, `MAX_CTX=1048576`).

### 1. Quality — Terminal-Bench 4.1, HumanEval-164 & MATH-500 Level 5

![Quality, Terminal-Bench 4.1 & Performance Summary](docs/assets/04-quality-effort-ab.png)

| Benchmark | Setup | Score | Notes |
| :--- | :--- | :---: | :--- |
| **Terminal-Bench 4.1** *(10-task CPU-only slice)* | Claude Code, `effort=high` (`e75`), `256K` `max_tokens` | **`60.0%`** union (`6/10`) · **`50.0%`** best single run (`5/10`) | **`83.2%`** macro · **`287/300` (`95.7%`)** micro (`0` timeouts, `44.8m` avg, `99.05%` KV hit). Post-`v1.4` + PR #24 re-validation (`T=1.0`): `3/10` (`76.3%` macro, `281/300` `93.7%` micro, `98.96%` KV hit; `vf2` `59/60` & `kv-live-surgery` `5/6`) |
| **DeepSeek-V4.1-Flash-1214 Official** *(reference)* | Official full suite (Claude Code) | `61.1%` | Reference full-suite score (`DeepSeek-V4.1-Flash-1017`: `38.9%`) |
| **HumanEval-164** | `c=16`, `T=0.0`, thinking OFF | **`160 / 164` (`97.56%`)** | **`128/128`** on first 128 tasks with `NON_BOS_GUARD=1` (`159–160/164` across `c=16` runs, `337–358.6 tok/s`) |
| **MATH-500 Level 5** | `c=16`, `T=0.0`, thinking ON (`effort=high`, `8K` max) | **`131 / 134` (`97.76%`)** *(**`132–133 / 134` `98.51–99.25%`** exact\*)* | **`355.5–358.2 tok/s`** (`0/134` length cuts; `v1.5` Tier 2 `NON_BOS_GUARD=1`: `130/134` strict `math_verify`, **`133/134` `99.25%`** mathematically exact — only 1 branch-convention mismatch across all 134 Level-5 tasks; \*formatting-only `\boxed{}` variants: `3<\lambda\le 4` vs `(3,4]`, prose-wrapped `\frac{2}{3}`, `\\[4pt]` vector spacing) |

### 2. Decode Concurrency Scaling (`c=1` → `c=64`)

![Decode Scaling c=1 to c=64](docs/assets/02-decode-c1-to-c32.png)

Measured across 64 dynamic buddy slots (`SLOTS=64`, `KV_UNITS=112`, coding prompts with thinking ON at `T=0.6`, plus thinking OFF at `c=64`):

| Concurrency | Aggregate Decode | Per-User | Median TTFT | vs `PROFILE=lossless` |
| :---: | :---: | :---: | :---: | :---: |
| **`c=1`** | `104–119 tok/s` | `109–125 /u` *(Claude Code: `110–169`, `265` on `COPY=1`)* | `0.15 s` | `+19%` |
| **`c=2`** | **`148–155 tok/s`** | `79–81 /u` | `0.34 s` | — |
| **`c=4`** | `215–217 tok/s` | `59–60 /u` | `0.39 s` | `+22%` |
| **`c=8`** | `312–342 tok/s` | `49–50 /u` | `0.25 s` | `+37%` (`3.6×` lower TTFT) |
| **`c=16`** | `487–555 tok/s` | `36–40 /u` | `0.39 s` | `+66%` (`3.9×` lower TTFT) |
| **`c=32`** | `663–691 tok/s` | `27–28 /u` | `0.63 s` | `+47%` (`4.4×` lower TTFT) |
| **`c=64` (Think ON, `T=0.6`)** | **`856–870 tok/s`** | `15.7 /u` (`13.6` min) | **`0.98 s`** (`1.15 s` max) | `64/64` succeeded (`16,384` tok in `20.1–20.3s`) |
| **`c=64` (Think OFF, `T=0.0`)** | **`921–929 tok/s`** | `16.4–17.7 /u` (`14.5` min) | **`0.88 s`** (`0.89 s` max) | `64/64` succeeded (`16,384` tok in `18.6–18.8s`) |

- **`tools/bench/bench.py`** (`T=0.0`, thinking OFF, 512 output tokens): **`146.3–150.1 tok/s`** `c=1` code median (peak `153.6`), **`78.7 tok/s`** `c=1` chat median, **`465–477 tok/s`** `distinct 16`.
- **Live Claude Code agentic decode (`rank.0.log`, `200K+` steps, `prompt ≥ 10K`):** **`61.7 tok/s`** sustained at `n=3` concurrent (`48.0 ms/step`, `70.0%` draft acceptance, **`+8.2%`** over `1017` `--spec-row-ms` + `--top-p 1.0`).

### 3. Long-Context Prefill & Dynamic Buddy KV Pool (`9.6K` → `308K`)

![Prefill & Dynamic Buddy KV Pool](docs/assets/03-prefill-256k-kv-cache.png)

| Context | Mode | TTFT | Effective Speed |
| :---: | :---: | :---: | :---: |
| **`9.6K`** | Cold (`0%` cache) | `0.74 s` | `13.0K tok/s` |
| **`38.5K`** | Cold (`0%` cache) | `2.48 s` | `15.5K tok/s` |
| **`77.0K`** | Cold (`0%` cache) | `4.78 s` | **`16.1K tok/s`** |
| **`154K`** | Cold (`0%` cache) | `10.3 s` | `14.9K tok/s` |
| **`308K`** | Cold (`0%` cache) | `19.4 s` | `15.9K tok/s` |
| **`256K`** | Warm (`99.95%` cached) | **`0.169 s`** | **`1.49M eff tok/s` (`93.7×` faster)** |
| **`308K`** | Warm (`99.7%` cached) | **`0.252 s`** | **`1.22M eff tok/s` (`77×` faster)** |

- **KV capacity:** `112` × `64K` dynamic buddy KV units = **`7.34M` active GPU KV tokens** shared across **`64` logical slots** (`1,048,576` max context per session) + **`12.00 GiB/rank` (`48.0 GiB` cluster, `11.25 GiB/rank` kept between requests) warm GPU session store** (including **`+2.00 GiB/rank` / `+8.0 GiB` cluster** via `spark-attic v0.1.9` VMM) + **`32 GiB/rank` (`128 GiB` cluster) persistent NVMe spill**.

### 4. Live Acceptance Verification

Full log in [`results/1214/acceptance-and-perf-v14-pr24.md`](results/1214/acceptance-and-perf-v14-pr24.md):

- **`smoke.sh`** (`DeepSeek-V4.1-Flash-1214` & dual `DeepSeek-V4.1-Flash-1214-a4.0`): **3/3 PASS** each (`132–134 eff tok/s` Thinking OFF, Thinking ON, tool calling).
- **`wave12_gate.py`**: **6/6 PASS** (models endpoint, `0` CJK leaks across `3,674` chars at `T=1.0, p=1.0`, `CERT=2` bit-exact fixed-seed determinism, non-empty thinking reserve, parallel tool calling with `0` DSML leaks, strict JSON schema).
- **Protocol & prefix reuse**: `validate.py` (text, thinking, tools, image, `21.9K` needle in `1.7s`), `toolcheck.py`, `end_of_turn.py` (`0/48` cut), `prompt_reuse.py` (`33K` prompt `2.8s` cold → `0.4s` at `99%` hit).
- **Concurrent streaming smoothness & heavy-batch admission (`DSGB10_PREFILL_INTERLEAVE=1` + `MIN_ROWS=8192`, `v1.5` Tier 2):** steady `C=4` **`22.5 ms` p50 / `41.1 ms` p95 / `44.7 ms` p99 / `51.7 ms` max** gap (`0` gaps `>100ms`); `C=4` during `3×32K` cold prefill bombs **`274.4 ms` max freeze** (`221.1 ms` p99, `0` gaps `>500ms`); `10`-turn `35K→40K` multi-turn loop **`31.24s`** (`0.110s` median Turn 2–10 TTFT); `17K` manuscript `14`-slot parallel fan-out **`0.99s` med / `1.00s` p95 TTFT**; and heavy sustained disjoint `2.4K→1,024t` concurrency scaling to **`433.9 tok/s` at `C=32`** (`75.5s` wall) and **`547.0 tok/s` at `C=64`** (`119.8s` wall, `65,536` output tokens, `44.4s` p95 TTFT, `0` errors) + pure cold `16K / 64K / 128K / 256K` prefill at **`1.27s (12.9K) / 4.47s (14.6K) / 8.83s (14.8K) / 18.02s (14.5K tok/s)`** (`12/12` needles, `128K` warm reuse `0.248s`). Raw telemetry: [`results/1214/deep-bench-v2-balanced.json`](results/1214/deep-bench-v2-balanced.json).
- **GPU deadlock & `spark-attic` VMM:** PR #24 (`indexer.cu` deferred `pdl_trigger()` past grid barrier), `SESSION_MARGIN_GIB=6` with Vision, and live **`spark-attic v0.1.9`** across all 4 headless Sparks lending **`2,044 MiB/rank` (`+8.0 GiB` cluster-wide)** into `dsgb10_rank` (`12.00 GiB/rank` session store, `11.25 GiB/rank` kept between requests — **`+21.4%` warm GPU KV** while maintaining `9–12 GiB` idle `MemAvailable`).
- **Vision sidecar (PR #18 + EXIF + span cache + JPEG recovery)**: `dsgx10-vision` warms up at startup (`11.6s`), caches encoded ViT spans in a `1,024 MiB` host-RAM LRU (`--cache-mb 1024`), normalizes EXIF orientation (`2..8`), recovers truncated JPEGs in isolation, and supports up to `200` images / `80K` rows (`0.259–0.342s` E2E).
- **Reliability, BOS-spine guard, lossless decode & smoothness (`v1.5`–`v1.6`):** `DSGB10_NON_BOS_GUARD=1` (22 BOS-sink experts masked for `pos > 0` across 19 layers, lifting `HumanEval-164` to **`160/164` `97.56%`** and `MATH-500 L5` to **`133/134` `99.25%`** exact), lossless decode & collective kernels (`HC_RES_EARLY`, `ROUTER_PRE2`, `MOE_UP_PRED`, `DOWN_RG32`, SMEM XOR, `gemv_fp8_r16_mt2` + `TARGET_MT2=227`, `c3` post-arrival L2PF `p4=16`, SM-balanced `T=7` `DOWN_GEOM=1,1,1` `STACK:0`, 40-CTA fused FFN RS+AG+HC `AR_FUSE_RS=2`, short-context attention & indexer GEMV elision `ATTN_ELIDE=127`, `DRAFT_AR_BULK=32,0`), streaming smoothness & early verified publish (`DSGB10_PAUSE_DRAIN=1`, `DSGB10_TOKENS_BURST=1`, `DSGB10_PF_DUE_FIRST=1`, `DSGB10_SSE_URGENT_PREFIX=1`, `DSGB10_SSE_AUTH_HOLDBACK=1`, `DSGB10_VERIFIED_PUBLISH=2`, `DSGB10_DSPARK_SKIP_ZERO=1`, steady `C=4` **`p99 43.8 ms / max 48.9 ms / 0 >100 ms`**), 52-byte 4-rank `RankConfig` startup handshake & `v1.5.2` session-store margin auto-relaxation, PR #17 fast peer-death detection (`peers_model` `75,958` states / `22/22` mutants killed, `~0.4s` dead-rank exit vs `120s` watchdog), `--max-tokens 262144` default, and **`70/70`** Rust `cargo test --lib` passing. Verified live `v1.6` lift: `C=1..32` Think ON `+1.6–7.1%` (`C=1` `120.0`, `C=4` `196.6`, `C=16` `410.6`, `C=32` `617.4` with `-21%` TTFT), `C=64` burst **`925.9 tok/s`**, `bench.py` code `C=1` **`147.4 tok/s`** / `distinct 16` **`477.9 tok/s`** / `copies 16` **`570.6 tok/s`**, `256K` cold **`15,763 tok/s`** (`0.171s` warm).
- **Anthropic bridge**: `anthropiccheck.py` + chunked POST **7/7 PASS** (`message`, `count_tokens`, streaming `tool_use`, `tool_result`, `stop_sequences`, `400 invalid_request_error`, `Transfer-Encoding: chunked`) + live Claude Code CLI smoke.

---

## Serving Profiles

Set `PROFILE` in `.env` (or override per launch: `PROFILE=lossless ./start.sh`):

| Profile | Decode / Wide Precision | Expert Routing (`OEA`) | When to Use |
| :--- | :--- | :--- | :--- |
| **`balanced`** *(default)* | Exact FP8 (`DEC_FP4=0`, `WIDE_FP4=0`) | `OEA=4,12,9` · `THINK_OEA=4,12` · `FQ_RENORM=0` | Best quality + speed for daily coding, Claude Code, and `c=1..64` serving |
| **`lossless`** | Exact FP8 (`DEC_FP4=0`, `WIDE_FP4=0`) | Off | Strict `0.0000` KL bit-exact batch-vs-solo reproducibility |
| **`max-speed`** | MXFP4 decode (`DEC_FP4=15`) | `OEA=2,24,9` | Maximum synthetic throughput when exact FP8 is not required |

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

Edit `fleet.conf` with your 4 hostnames, SSH targets, and ring IPs. `.env` defaults to `PROFILE=balanced`, `MODEL_REPO=deepseek-ai/DeepSeek-V4.1-Flash-1214`, `SLOTS=64`, `KV_UNITS=112`, `WIDE_ROWS=256`.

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
| `.env.example`, `fleet.conf.example` | Cluster, `PROFILE=balanced`, `SLOTS=64` / `KV_UNITS=112`, and 4-Spark ring templates |
| `build.sh`, `prepare-weights.sh` | Build engine/frontend/hairpin; download, convert (`--official` / `--abliterated`), and distribute shards |
| `start.sh`, `stop.sh`, `status.sh`, `smoke.sh` | Cluster lifecycle, health/RAM/hairpin status, and live smoke test |
| `vision-enc.sh`, `vision.Dockerfile` | Multimodal image & video encoder sidecar (`dsgx10-vision:v2`, startup warm-up, 200 images / 80K rows) |
| `tools/anthropic_bridge.py`, `tools/bench/` | Standalone Anthropic `/v1/messages` bridge for Claude Code and decode/throughput bench scripts |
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
| **[Michael De Blok (`@michaeldeblok`) / Bonelli Systems — `DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark`](https://github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark)** | **Wave 12 prefill/LM-head & hardware hairpin:** `16K tok/s` DP=4 FP4/FP8 prefill kernels (`ATTN32=3`, `WOA_FP8=1`), `CERT=2` Cauchy-Schwarz pruning, `FQ_RENORM=0` / `fast-quality` OEA work, rank-0 page-cache eviction, and the ConnectX-7 hardware ASIC hairpin kit (`networking/`, `DSGB10_RING_DIRECT=3`). |
| **[Mia's AI Lab — `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks)** | **`1214` reliability, decode kernels & smoothness (`v1.3`–`v1.6`):** Gentle `OEA=4,12,9` validation, PR #37 Engram `IORING_REGISTER_IOWQ_AFF` wiring (`3.6–4.4×` lower concurrent TTFT), `serve.cpp` spin-wait fix (`537b29f`), nested `function.namespace` fix, `v1.4`–`v1.6` streaming smoothness (`Frame::Submit` outside mutex, `TCP_NODELAY`, adaptive SSE jitter buffer, DSML truncation hardening, `SESSION_MARGIN_GIB` auto-relaxation, `PAUSE_DRAIN`, `TOKENS_BURST`, `PF_DUE_FIRST`, `SSE_URGENT_PREFIX`, `SSE_AUTH_HOLDBACK`, `VERIFIED_PUBLISH=2`, `DSGB10_SSE_ZERO_TRACE`), native `spark-attic` VMM engine integration, **`v1.5`–`v1.6` lossless decode & collective kernels** (`HC_RES_EARLY`, `ROUTER_PRE2`, `MOE_UP_PRED`, `DOWN_RG32`, SMEM XOR, `gemv_fp8_r16_mt2` + `TARGET_MT2=227`, `c3` post-arrival L2PF `p4=16`, `DOWN_GEOM=1,1,1` `T=7` `STACK:0`, 40-CTA `AR_FUSE_RS=2`, `ATTN_ELIDE=127` short-ctx attention & indexer GEMV elision, `DSGB10_DSPARK_SKIP_ZERO`, `DRAFT_AR_BULK`, `SOLO_NET`, `BATCH_ALLOC_V7`, 52-byte `RankConfig` handshake), `DSGB10_NON_BOS_GUARD` (from `sglang#58929` by `@yudian0504`), PR #17 fast peer-death detection, PR #18 vision warm-up, PR #19 `PlanGuard` + `sse_pace_ms` clamp, `MAX_TOKENS=262144`, and `tools/validate/` (`smoothness.py`, `validate.py`, `anthropiccheck.py`). |
| **[Blackfrost AI — `Blackfrost-AI/Ablagent`](https://github.com/Blackfrost-AI/Ablagent/tree/main/recipes/deepseek-v4.1-flash-1214-a4.0)** | **Optional abliterated overlay:** `deepseek-v4.1-flash-1214-a4.0` native FP8 DWM `wo_b` L14–39 sparse overlay (`0` extra VRAM in dual-model mode). |
| **Community PR & Tooling Authors** | **`@reopenpilot`** (PR #24 `index_dense_kernel` PDL deadlock fix), **`@bertholomus`** ([`spark-attic`](https://github.com/bertholomus/spark-attic) `+2 GiB/rank` CUDA VMM lender), **`@Muwahhidun`** (PR #21 cached-image continuation interleaving), **`@cawilliamson`** (PR #37 `io-wq` affinity), **`@njs-io`** (`537b29f` spin-wait fix), **`@habituallyidle`** (PR #18/#19), **`@imadcat`**, **`@thkempka`**, **`@grisetio`**, **`@ajclark`**, **`@meanaverage`**, **`@piresbruno`**, **`@nickharris808`** (`certhead`), and **`drowzeys`** ("Keys"). |
| **This Repo (`@CyberZenSec`)** | **Integration, `PROFILE=balanced` tuning & agentic verification:** `PROFILE=balanced` default (`DEC_FP4=0` + `WIDE_FP4=0` + `OEA=4,12,9` / `FQ_RENORM=0` + `THINK_OEA=4,12` + Wave 12 prefill + exact-FP8 `--spec-row-ms` + `--top-p 0.95`), simultaneous dual-model `1214` + `a4.0` serving, 16 KB CUDA CJK logit mask (`0` Han leaks), `1214` `_Prompt` protection & monotonic `EFFORT_LEVELS`, `200`-image Vision scaling, standalone [`tools/anthropic_bridge.py`](tools/anthropic_bridge.py) (interleaved thinking `<system-reminder>` fix), and full Terminal-Bench 4.1 + HumanEval-164 + MATH-500 Level 5 + `c=1..64` validation. |
