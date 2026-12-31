# DeepSeek V4.1 Flash 1214 on four DGX Sparks

[Serving recipe](../../docs/RECIPE-1214.md) · [Chart data](../../assets/numbers.json) · [Chart generator](../../tools/make_art.py)

The two profiles ran separately on the same four GB10s with TP=4, 64 slots, 144 KV units and vision enabled. The [serving code](../../docs/RECIPE-1214.md#long-prompts-and-copy-index-preparation-2026-12-31) includes the long-prompt changes from `caf2797`. The timing sweep checked for competing requests and used a different seed per profile to avoid reusing previous prompts. Treat these as workload samples. For controlled comparisons, see the [matched tests below](#matched-tests).

## Generation and edits

The refresh used temperature zero and disabled thinking. Time to first token (TTFT) ends at the first nonempty streamed content. Solo decode is the median of nine requests per category, excluding the first token and prompt processing. Concurrent rows report total generated tokens divided by the longest request time in a synchronized burst, including prompt processing. TTFT is the median across requests.

Each concurrent client count uses a single burst cycling through three coding prompts with unique prefixes and a 512-token cap. The distinct burst uses 16 different prompts. Edit rows combine three two-client bursts per file size, dividing total output tokens by the sum of burst durations. Each request changes `TIMEOUT` from 30 to 45 without a prediction. The runner compares the entire file after stripping outer whitespace.

<!-- tables start -->
| Workload | Balanced tok/s | Lossless tok/s | Balanced TTFT | Lossless TTFT |
| --- | ---: | ---: | ---: | ---: |
| Solo chat | 89.9 | 88.8 | 95.9 ms | 94.5 ms |
| Solo code | 160.3 | 156.7 | 95.3 ms | 99.3 ms |
| 2 clients | 221.6 | 185.8 | 115.6 ms | 125.3 ms |
| 4 clients | 290.8 | 256.1 | 138.0 ms | 135.7 ms |
| 8 clients | 467.4 | 351.2 | 162.0 ms | 168.9 ms |
| 16 clients | 637.6 | 462.2 | 199.6 ms | 201.8 ms |
| 32 clients | 909.4 | 611.2 | 300.7 ms | 220.2 ms |
| 64 clients | 1,266.5 | 671.7 | 373.3 ms | 450.4 ms |
| 16 distinct tasks | 526.6 | 395.9 | 246.1 ms | 263.9 ms |
| 2 edits · 32 rows | 406.0 | 282.3 | 215.6 ms | 238.9 ms |
| 2 edits · 64 rows | 520.5 | 292.0 | 248.1 ms | 309.4 ms |

### Long documents

Each cell lists **Balanced / Lossless**. Cold throughput includes the full wait for the first token. Warm times are medians of three follow-ups with different tickets.

| Prompt tokens | Cold tok/s | Cold TTFT (s) | Warm TTFT (ms) | Warm finish (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 16,408 | 20,433 / 10,697 | 0.803 / 1.534 | 118.7 / 118.6 | 157.9 / 158.4 |
| 32,788 | 21,518 / 14,497 | 1.524 / 2.262 | 119.2 / 128.8 | 166.4 / 167.6 |
| 65,562 | 21,901 / 14,796 | 2.994 / 4.431 | 125.7 / 125.2 | 175.2 / 165.0 |
| 131,096 | 22,058 / 14,844 | 5.943 / 8.832 | 131.2 / 132.4 | 172.6 / 172.4 |
| 262,164 | 21,597 / 14,732 | 12.139 / 17.796 | 144.1 / 144.8 | 187.1 / 185.5 |
| 524,314 | 20,558 / 14,272 | 25.504 / 36.738 | 162.5 / 162.2 | 203.5 / 203.1 |
| 752,668 | 19,783 / 13,907 | 38.047 / 54.120 | 174.2 / 181.5 | 216.3 / 230.6 |

### Vision and coding accuracy

Image timings include the trip from the benchmark client to the ring and back. Each profile identified the correct color on all six requests and returned all 12 edited files and 28 tickets as requested.

| Profile | New image TTFT | Reused image TTFT | HumanEval pass@1 | Generation tok/s |
| --- | ---: | ---: | ---: | ---: |
| Balanced | 348.4 ms | 159.6 ms | 158/164 (96.34%) | 474.0 |
| Lossless | 348.6 ms | 167.4 ms | 159/164 (96.95%) | 338.6 |
<!-- tables end -->

The document sweep uses one generated prose prefix per size and asks for a two-token ticket at the end. Prompt lengths come from API usage. Cold rows require zero cached tokens. Warm rows require a cache hit. Finish time includes the final streaming event.

Vision uses three new 1024 × 768 PNGs, each followed by a second request with the same image and a changed text suffix. The table reports the median of three trials per condition. It measures the full serving path from a separate client, including networking. The model and vision service are already running.

HumanEval uses one completion per Python task, 16 clients and a 512-token limit. Generation throughput includes the entire client request window and excludes local grading. The reports list the failed task IDs. The runner checks a known solution before grading generated code in separate offline Linux namespaces with CPU, memory and wall-time limits.

## Recall and structured output

The [local benchmark](../../bench/full_bench.py) uses the same five seeded documents on both profiles. Each document tests four named keys, variable tracking, counting and a two-hop question about a city and year. These are local probes inspired by RULER. The structured tests use five JSON prompts and five simulated tool calls per setting. The grader extracts JSON and checks selected fields, including the requested function and its arguments. No tools execute.

<!-- checks start -->
| Workload | [Balanced](checks-balanced.json) | [Lossless](checks-lossless.json) |
| --- | ---: | ---: |
| Recall · ~16K | 7/7 | 7/7 |
| Recall · ~32K | 6/7 | 6/7 |
| Recall · ~64K | 6/7 | 6/7 |
| Recall · ~128K | 7/7 | 6/7 |
| Recall · ~256K | 7/7 | 7/7 |
| JSON and tools · short · thinking off | 9/10 | 10/10 |
| JSON and tools · short · thinking on | 10/10 | 10/10 |
| JSON and tools · long · thinking off | 9/10 | 9/10 |
| JSON and tools · long · thinking on | 10/10 | 10/10 |
<!-- checks end -->

The second recall question had different cache reuse across profiles. These rows measure accuracy only. The long-document latency table uses a separate sweep that verifies cache state before accepting each measurement.

The separate [serving checks](../../ds41f-4xgx10-switchless/tools/wave12_gate.py) cover model discovery, sampled English output, fixed-seed determinism, thinking reserve, parallel tools and strict JSON. See the [Balanced log](gate-balanced.txt) and [Lossless log](gate-lossless.txt).

## Source measurements

| Profile | Decode, edits and documents | Vision | HumanEval |
| --- | --- | --- | --- |
| Balanced | [Raw requests](refresh-balanced.json) | [Images](vision-refresh-balanced.json) | [Scores](humaneval-refresh-balanced.json) |
| Lossless | [Raw requests](refresh-lossless.json) | [Images](vision-refresh-lossless.json) | [Scores](humaneval-refresh-lossless.json) |

![Solo decode rates and ranges](../../assets/c1.png)

![Repeated and distinct prompts at 16 clients](../../assets/c16.png)

## Archived reasoning evaluations

These high-effort evaluations predate the refresh. Each score links to the original run. MATH uses strict grading throughout. IFEval uses prompt-level loose accuracy.

<!-- archive start -->
| Archived suite | Balanced | Lossless |
| --- | ---: | ---: |
| AIME 2025 + 2026 | [100.00%](aime-2025-2026-0d00e7b-c16.json) | [98.33%](aime-2025-2026-lossless-c16.json) |
| GPQA Diamond | [91.92%](gpqa-diamond-0d00e7b-c16.json) | [88.89%](gpqa-diamond-lossless-c16.json) |
| MATH-500 L5 · strict | [97.01%](math500-l5-0d00e7b-c16.json) | [96.27%](math500-l5-lossless-c16.json) |
| IFEval · prompt loose | [90.39%](ifeval-541-0d00e7b-c16.json) | [91.50%](ifeval-541-lossless-c16.json) |
<!-- archive end -->

## Matched tests

- [Long prompt indexing and prefix lookup](long-prompt-overlap.json)
- [Concurrent file rewrites](paired-rewrites.json)
- [Prompt batching and predicted edits](prefill-and-edit-bursts.json)
- [Balanced speculative cost table](spec-row-ms-balanced.json)

## Reproduce

Start the selected profile using the [recipe](../../docs/RECIPE-1214.md) and wait for an idle endpoint. The `--profile` argument labels the output. It does not switch the server. Run the text sweep on rank 0, and the vision and coding tests from a Linux client with the same API key. Supply a local copy of the original HumanEval dataset in uncompressed JSONL format. Vision and chart rendering require `rsvg-convert`. Code grading requires Bubblewrap, `prlimit` and a working isolated Python installation under `/usr`.

```bash
profile=balanced     # repeat with lossless on the corresponding server
seed=83711           # use 83712 for lossless, or choose fresh seeds on a populated cache
out=$(mktemp -d)
export DSGB10_KEY_FILE="$HOME/api-key"
python3 tools/bench/refresh.py --profile "$profile" --seed "$seed" --out "$out/refresh-$profile.json"
python3 bench/full_bench.py --profile "$profile" --sections ruler,structured --out "$out/checks-$profile.json"
python3 ds41f-4xgx10-switchless/tools/wave12_gate.py > "$out/gate-$profile.txt"

# On the benchmark client, set profile and DSGB10_KEY_FILE as above.
# Set URL to the rank 0 base URL and DATASET to the JSONL file.
out=$(mktemp -d)
python3 tools/bench/vision_refresh.py --url "$URL" --profile "$profile" --out "$out/vision-refresh-$profile.json"
python3 tools/bench/humaneval.py "$DATASET" --url "$URL" --profile "$profile" --out "$out/humaneval-refresh-$profile.json"
```

Collect the five files per profile from both hosts and review all ten files before replacing the corresponding results here. From the repository root, run `python3 tools/make_art.py` to rebuild the tables, badges, chart data and seven PNGs. Install Adwaita Sans to match the published typography.
