# DeepSeek-V4.1-Flash-1214 — Terminal-Bench 4.1 Master Comparison (63 Trials)

- **Hardware:** 4× NVIDIA DGX Spark ring (`Pico v2`, `1M` ctx, `12.00 GiB` RAM KV snapshot store/rank)
- **Dataset:** `terminal-bench/terminal-bench-cpu-only`, fixed 10-task slice (`60` full-slice trials + `3` lossless A/B trials)
- **Reference Graphic:** `61.1%` on full 74-task Terminal-Bench 4.1 (`Claude Code`, uncapped timeouts, exact FP8)

## Summary Table (All 6 Full 10-Task Configurations)

| Configuration | Full Pass | Timeouts | Macro Sub-Test % | Micro Sub-Test % | Avg Time | KV Cache | Total Input |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Claude Code e75 · lossless + 256K** | **3/10** | 0/10 | **74.1%** | 89.7% | 47.0m | 99.3% | 117.1M |
| **Claude Code e75 · max-speed + 32K** | **3/10** | 1/10 | **57.4%** | 87.0% | 48.8m | 99.3% | 127.7M |
| **OpenCode e25 · max-speed + 32K** | **2/10** | 0/10 | **66.7%** | 85.3% | 23.7m | 98.4% | 26.1M |
| **OpenCode e50 · max-speed + 32K** | **0/10** | 4/10 | **46.8%** | 82.3% | 24.8m | 98.7% | 37.6M |
| **OpenCode e75 · max-speed + 32K** | **1/10** | 3/10 | **53.0%** | 87.0% | 39.3m | 99.1% | 56.6M |
| **OpenCode e100 · max-speed + 32K** | **1/10** | 6/10 | **37.3%** | 80.0% | 41.7m | 98.6% | 40.5M |

## Per-Task Matrix (Claude Code `lossless+256K` vs `max-speed+32K` vs OpenCode `e25`)

| Task | **Claude `lossless+256K`** | Claude `max-speed+32K` | OpenCode `e25` | Ever Passed? |
|---|---|---|---|---|
| `biped-contact-dynamics` | `3/3` **PASS** · 102m | `0/3` *(TO)* · 90m | `3/3` **PASS** · 42m | **YES** |
| `foodstuff-beta-activity` | `10/13` · 32m | `11/13` · 30m | `11/13` · 13m | no |
| `formal-crypto` | `12/19` · 43m | `1/19` · 36m | `1/19` · 19m | no |
| `gsea-proteomics` | `10/16` · 15m | `10/16` · 10m | `10/16` · 9m | no |
| `ks-solver-cpp` | `1/2` · 42m | `1/2` · 39m | `1/2` · 35m | no |
| `kv-live-surgery` | `6/6` **PASS** · 86m | `6/6` **PASS** · 89m | `5/6` · 26m | **YES** |
| `nextjs-performance` | `4/7` · 10m | `5/7` · 16m | `3/7` · 9m | **YES** |
| `react-lead-form` | `167/167` **PASS** · 16m | `167/167` **PASS** · 14m | `159/167` · 7m | **YES** |
| `vf2-speedup-networkx` | `53/60` · 59m | `60/60` **PASS** · 81m | `60/60` **PASS** · 40m | **YES** |
| `vllm-deepseek-streaming` | `3/7` · 66m | `0/7` · 83m | `3/7` · 37m | no |

## Headline Findings

1. **`Claude Code e75 · lossless + 256K` is our cleanest, highest-quality single run overall:** **`74.1%` macro sub-test score** (`+16.7 pts` over `max-speed+32K` Claude Code's `57.4%` and beating every OpenCode run), **`3/10` (`30%`)** full passes (`biped-contact-dynamics`, `kv-live-surgery`, `react-lead-form`), **`0` exceptions, `0` timeouts, `0` thinking-reserve cutoffs**, and **`99.3%` KV cache hit rate** across `117.1M` input tokens (`3h 08m` wall clock at `-n 3`).
2. **Exact FP8 + `256K` + fixed bridge eliminated the worst failure modes:** `biped-contact-dynamics` flipped from `0/3` timeout → **`3/3` PASS** (`102m`), `formal-crypto` jumped **`1/19` → `12/19`**, `vllm-deepseek-streaming` jumped **`0/7` → `3/7`**, and `kv-live-surgery` + `react-lead-form` passed **2/2** times on Claude Code.
3. **Why single-shot is `30%` while union is `50%`:** On this hard 10-task slice, **`5/10` tasks (`50%`)** pass under `T=1.0` (`best-of-runs` macro sub-tests **`80.3%`**), with single-shot `T=1.0` variance flipping `vf2` (`60/60` vs `53/60`) and `nextjs` (`7/7` vs `4/7`). The other 5 tasks consistently solve `43%–85%` of unit tests across every harness/profile — pointing to slice hardness rather than any remaining ring bug.
