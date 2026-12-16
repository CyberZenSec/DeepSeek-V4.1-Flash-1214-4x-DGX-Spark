#!/usr/bin/env python3
"""Generate a diverse on-policy corpus from the live abliterated Pico v2 server at 16-way concurrency.
Produces ~480 diverse prompts (90% train / 10% val, zero overlap with bench_t / quality / hard_quality / full_bench)
covering prose, chat, coding, math, reasoning (Thinking ON & OFF), and structured JSON/tool tasks.
"""
import concurrent.futures
import json
import os
import random
import sys
import time
import urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8888/v1/chat/completions"
OUT = os.path.expanduser(sys.argv[2] if len(sys.argv) > 2 else "~/dspark-train/corpus.jsonl")
CONC = int(sys.argv[3]) if len(sys.argv) > 3 else 16
MODEL = os.environ.get("DSGB10_MODEL", "DeepSeek-V4.1-Flash-1017")
KEY = open(os.path.expanduser(os.environ.get("DSGB10_KEY_FILE", "~/api-key"))).read().strip()

os.makedirs(os.path.dirname(OUT), exist_ok=True)

# Rich combinatorial prompt generators with zero overlap with standard bench prompts
PROSE_TOPICS = [
    "the history of submarine telegraph cables and how they reshaped global finance",
    "why airplanes can fly inverted despite cambered airfoils",
    "how modern mechanical watch escapements regulate time without electronics",
    "the ecology of hydrothermal vents and chemosynthetic ecosystems",
    "how suspension bridges handle wind resonance and thermal expansion",
    "the evolution of double-entry bookkeeping in Renaissance Venice",
    "why fermented foods preserve nutrients and develop complex flavors",
    "how GPS satellites compensate for both special and general relativity",
    "the geology of Iceland's volcanic rifts and geothermal heating networks",
    "how classical violins achieve acoustic projection from spruce and maple",
    "the logistics of supplying Antarctic research stations through polar winter",
    "how lithium-ion battery degradation happens at the electrode interface",
    "the architectural engineering behind Gothic flying buttresses",
    "how honeybees use the waggle dance and polarized sunlight to navigate",
    "the design tradeoffs of nuclear submarines versus diesel-electric boats",
    "how ocean thermohaline circulation influences European climate",
    "the history of standardized shipping containers and port cranes",
    "how human circadian rhythms respond to blue light and melanopsin",
    "the chemistry of Portland cement hydration and Roman marine concrete",
    "how deep-sea fiber optic repeaters amplify signals using erbium-doped fiber",
    "the economics of coffee supply chains from smallholder farms to roasters",
    "how migratory birds sense Earth's magnetic field",
    "the craft and thermodynamics of sourdough bread baking",
    "how modern air traffic control separates flights across oceanic airspace",
    "the history of cartographic projections from Mercator to Equal Earth",
    "how mRNA vaccines instruct cells without altering nuclear DNA",
    "the physics of musical harmony, overtones, and equal temperament tuning",
    "how medieval guilds trained apprentices and enforced craft quality",
    "the engineering behind high-speed rail pantographs and catenary tension",
    "how coral reefs build calcium carbonate structures and respond to warming",
    "the origins of the printing press in both East Asia and Mainz",
    "how adaptive optics telescopes cancel atmospheric turbulence in real time",
    "the biology of tardigrade cryptobiosis under extreme desiccation",
    "how central banks use open market operations and interest rate corridors",
    "the design of modern wind turbine blades and pitch control",
    "how ancient Polynesian wayfinders navigated thousands of miles by swells",
    "the science of soil microbiomes and mycorrhizal fungal networks",
    "how semiconductor photolithography uses extreme ultraviolet mirrors",
    "the history of public sanitation and modern municipal water treatment",
    "how glaciers carve fjords, moraines, and U-shaped valleys",
]

PROSE_STYLES = [
    "Write a clear, detailed multi-paragraph explanation of {t}. Include concrete examples and practical implications.",
    "Explain {t} to a curious engineer who knows physics and systems thinking but is new to this domain. Be thorough.",
    "Compare the historical evolution and modern state of {t}, highlighting three major breakthroughs and remaining challenges.",
    "Write an engaging long-form magazine essay exploring {t}, weaving together technical mechanics and human stories.",
    "Give a structured guide to {t}: core principles, common misconceptions, real-world failure modes, and future outlook.",
]

CREATIVE_SEEDS = [
    "a cartographer mapping an archipelago whose islands shift slightly after every storm",
    "two retired clockmakers competing to restore a silent astronomical clock in Prague",
    "an archival botanist discovering pressed seeds from an extinct mountain orchid",
    "a night-shift freight dispatcher noticing an unscheduled train appearing on the telemetry board",
    "a radio astronomer in the Atacama Desert troubleshooting an interference pattern",
    "a coastal salvage diver recovering an intact brass astrolabe from a 17th-century wreck",
    "a translator working on diplomatic cables during an unusually tense winter summit",
    "an apprentice glassblower trying to reproduce a lost cobalt-blue formula",
    "a mountaineering meteorologist issuing a difficult storm call from base camp",
    "a museum conservator X-raying a portrait and finding an older cityscape underneath",
    "a ferry captain navigating dense harbor fog with a brand-new radar officer",
    "a piano tuner visiting an abandoned concert hall before its demolition",
    "a desert hydrologist tracing an ancient qanat tunnel network",
    "a small-town newspaper editor deciding whether to print a leaked municipal audit",
    "a deep-space telemetry engineer waiting out a 42-minute light-delay reboot",
    "a violin luthier choosing wood from a storm-felled Alpine spruce",
    "a bridge inspector climbing a fog-wrapped suspension tower at dawn",
    "an urban beekeeper noticing unusual pollen colors on a skyscraper rooftop",
    "a train dining-car chef improvising dinner during a blizzard stopover",
    "a linguist documenting the last speakers of a maritime whistled language",
]

CODE_TASKS = [
    ("Python", "an async token-bucket rate limiter supporting per-key burst limits, Redis-style expiry, and unit tests"),
    ("Python", "a B-tree index in pure Python supporting insert, search, range scan, and node splitting with invariant checks"),
    ("Python", "a streaming JSONL parser and schema validator with detailed line/column error reporting"),
    ("Python", "a deterministic discrete-event simulator for a multi-queue hospital emergency department"),
    ("Python", "a topological scheduler with cycle detection, critical-path calculation, and parallel worker pool execution"),
    ("Python", "an incremental Myers diff algorithm outputting unified diff hunks with context lines"),
    ("Python", "a lock-free-style ring buffer emulator and structured binary WAL (write-ahead log) with CRC32 recovery"),
    ("Python", "a mini expression compiler: lexer, Pratt parser, AST optimizer, and stack-VM evaluator"),
    ("Python", "a hierarchical timing wheel scheduler with O(1) timer insertion and cancellation"),
    ("Python", "a bloom filter + counting bloom filter with false-positive rate sizing and serialization"),
    ("Rust", "a zero-copy HTTP/1.1 request parser handling chunked transfer encoding, headers, and malformed input tests"),
    ("Rust", "a thread-safe bounded MPMC channel or work-stealing deque with clean shutdown semantics"),
    ("Rust", "a persistent copy-on-write radix tree for fast prefix lookup and longest-prefix routing"),
    ("Rust", "a streaming LZ77 compressor and decompressor with sliding window and round-trip property tests"),
    ("Rust", "a finite-state regex engine supporting literals, '.', '*', '+', '?', grouping, and alternation via Thompson NFA"),
    ("Rust", "a slab allocator with generational indices preventing use-after-free bugs, plus unit tests"),
    ("Rust", "a Raft log replication state machine (append entries, consistency check, commit index advancement)"),
    ("Rust", "a command-line argument parser macro-free builder supporting subcommands, flags, env fallback, and help formatting"),
    ("TypeScript", "a reactive signal/computed dependency graph with glitch-free topological propagation and cleanup"),
    ("TypeScript", "a virtualized table layout engine supporting variable row heights, binary search scroll mapping, and overscan"),
    ("TypeScript", "a typed SQL query builder generating parameterized queries with compile-time column validation"),
    ("TypeScript", "a resilient WebSocket client with exponential backoff jitter, heartbeat ping/pong, and message queue replay"),
    ("TypeScript", "a CRDT text sequence (RGA/LSEQ-style) supporting concurrent inserts, deletes, and tombstones"),
    ("TypeScript", "a finite state machine workflow runner with guards, actions, timeout transitions, and event history"),
    ("C++", "a cache-friendly SwissTable-inspired open-addressing hash map with Robin Hood probing and benchmarks"),
    ("C++", "a lock-free single-producer single-consumer ring buffer using C++20 atomics with acquire/release ordering"),
    ("C++", "a small-buffer-optimized move-only function wrapper with alignment guarantees and static assertions"),
    ("C++", "a thread pool with task priorities, futures, and graceful drain on destruction"),
    ("C++", "a fast arena allocator with scoped rewind checkpoints and custom STL allocator adapter"),
    ("C++", "a SIMD-friendly radix sort for 64-bit unsigned keys with fallback and verification harness"),
    ("Go", "a consistent hashing ring with virtual nodes, bounded load balancing, and minimal key movement tests"),
    ("Go", "a concurrent web crawler with per-host politeness delays, context cancellation, and deduplication"),
    ("Go", "a Raft-lite leader election heartbeat simulator over in-memory channels with partition injection"),
    ("Go", "an adaptive circuit breaker middleware with sliding-window failure rates and half-open probes"),
    ("SQL", "a PostgreSQL schema and complex CTE/window-function analytics queries for double-entry ledger reconciliation, cohort retention, and anomaly detection"),
    ("SQL", "a time-series query suite using gap-filling, rolling percentiles, sessionization, and materialized rollup tables"),
    ("CUDA", "a warp-level parallel prefix sum (inclusive scan) and block-wide histogram kernel with shared memory bank-conflict avoidance"),
    ("CUDA", "a tiled matrix transpose and fused RMSNorm + SiLU kernel explaining coalescing, occupancy, and vector loads"),
    ("Bash", "a hardened production backup and rotation script with flock locking, checksum manifests, dry-run mode, and trap cleanup"),
    ("Python", "a complete debugging postmortem and fixed implementation for a subtle asyncio deadlock + memory leak in a streaming proxy"),
]

MATH_REASONING_PROMPTS = [
    "Prove that there are infinitely many primes congruent to 3 mod 4, then determine all integer solutions to x^2 + 1 = 2y^2 for 1 <= y <= 100.",
    "A fair 6-sided die is rolled repeatedly until the sum of the last two rolls equals 7. Compute the expected number of rolls using a Markov chain.",
    "Given an undirected weighted graph with negative edges but no negative cycles, explain why Dijkstra fails, derive Bellman-Ford's correctness invariant, and analyze Johnson's reweighting trick.",
    "Solve the recurrence a_n = 5 a_{n-1} - 6 a_{n-2} + 2^n with a_0 = 1, a_1 = 4. Verify your closed form for n = 0, 1, 2, 3, 4.",
    "A cylindrical tank of radius 2 m and length 6 m lies horizontally and is filled to depth 1.5 m. Compute the exact liquid volume and approximate it to 4 decimal places.",
    "In a tournament of 16 players ranked 1..16 where higher-ranked always beats lower-ranked except player 16 beats player 1, analyze the probability that player 1 wins under a uniformly random bracket.",
    "Derive the closed-form optimal Kelly fraction for a binary bet with win probability p, net win odds b, and loss fraction 1. Analyze sensitivity when p is overestimated by 5%.",
    "Find the number of binary strings of length 12 that contain no three consecutive 1s, using both a recurrence relation and a state-machine matrix.",
    "Two trains start 420 km apart and travel toward each other at 70 km/h and 80 km/h while a drone flies back and forth at 120 km/h until they meet, pausing 30 seconds at each turnaround. Estimate how many round trips occur before the gap is under 1 km.",
    "Prove the AM-GM inequality for n variables using Cauchy's forward-backward induction, then apply it to minimize x^2 + y^2 + 16/(xy) for x, y > 0.",
    "Explain why gradient descent with momentum can oscillate on ill-conditioned quadratics, derive the optimal heavy-ball parameters for condition number kappa, and contrast with Nesterov acceleration.",
    "A factory has 3 machines producing 25%, 35%, and 40% of bolts with defect rates 2%, 3%, and 1.5%. Given two independent bolts from the same unknown machine are both defective, compute the posterior probability for each machine.",
    "Evaluate the integral from 0 to infinity of x^3 / (e^x - 1) dx using series expansion and the Riemann zeta function.",
    "Consider a cache of capacity C with LRU replacement under an independent reference model. Derive Che's characteristic time approximation and explain why it is surprisingly accurate.",
    "A grid is 6x6. How many lattice paths go from (0,0) to (6,6) moving only right/up while never crossing above the diagonal y = x + 1? Show every step.",
    "Analyze the time and space complexity of KMP string matching, construct the exact prefix table for 'abacababa', and trace matching against 'abacababacaba'.",
    "Suppose X and Y are independent standard normal variables. Find the distribution of X/Y, E[max(X, Y)], and P(X^2 + Y^2 > 4).",
    "Design an O(n log n) algorithm to count inversions in an array AND maintain dynamic point updates with a Fenwick tree; prove correctness.",
    "A water-jug puzzle has capacities 11L, 7L, and 4L with the 11L jug full. Find a minimum-move sequence to measure exactly 6L.",
    "Explain the difference between linearizability, sequential consistency, and causal consistency with concrete multi-client read/write histories that separate all three.",
    "Compute the eigenvalues, eigenvectors, and matrix exponential e^{At} for A = [[3, -2], [1, 0]], and verify det(e^{At}) = e^{tr(A)t}.",
    "In an M/M/1 queue with arrival rate lambda=8/min and service rate mu=10/min, compute utilization, mean queue length, mean wait time, and P(wait > 1 min). How does adding a second identical server (M/M/2) change mean wait?",
    "Show how dynamic programming with bitmasks solves TSP in O(n^2 2^n), write out the exact DP transition, and compare with Christofides' 1.5-approximation for metric TSP.",
    "A polygon has vertices (0,0), (4,1), (6,5), (2,7), (-1,4). Compute its exact area via the shoelace formula, its centroid, and verify convexity via cross products.",
    "Explain how RoPE (Rotary Position Embeddings) encodes relative positions in dot-product attention, prove that <R_m q, R_n k> depends only on (m - n), and explain why YaRN scales low frequencies differently from high frequencies.",
    "Derive the exact memory bandwidth roofline for FP4 vs FP8 vs BF16 matrix-vector multiply on an accelerator with 273 GB/s DRAM bandwidth and 244 TFLOPS FP8 compute. Compute the arithmetic intensity ridge point for each precision.",
    "A cryptographic hash outputs 64 bits. Using the birthday approximation, estimate the number of messages needed for 1%, 50%, and 99% collision probability.",
    "Solve the differential equation y'' + 4y' + 13y = 26 cos(t) with y(0) = 0, y'(0) = 1. Check both homogeneous and particular parts.",
    "Compare B+ trees and LSM trees on write amplification, read amplification, space amplification, and range scan latency across NVMe workloads.",
    "Given n intervals [l_i, r_i], derive optimal greedy algorithms for (a) maximum non-overlapping intervals, (b) minimum meeting rooms, and (c) minimum points piercing all intervals, proving optimality of each.",
]

JSON_TOOL_TASKS = [
    "Extract a structured incident report JSON object (fields: incident_id, severity, root_cause, affected_services[], timeline[{ts,event}], action_items[{owner,task,due_days}]) from a realistic multi-service database failover outage you synthesize, followed by a brief executive summary.",
    "Generate an OpenAPI 3.1 JSON specification for a distributed job queue API (submit, status, cancel, list, dead-letter replay) with strict schema definitions, error codes, and pagination cursors.",
    "Produce a valid JSON migration plan converting a monolithic e-commerce PostgreSQL database into 4 bounded contexts (orders, inventory, billing, catalog) with dual-write phases, rollback triggers, and verification SQL checks.",
    "Output a JSON array of 10 synthetic software vulnerability triage records (cve_like_id, component, cvss_vector, exploitability, patch_strategy, regression_risk, verification_steps[]) covering memory safety, auth bypass, SQLi, SSRF, and supply-chain issues.",
    "Simulate a multi-step agent tool-calling trace in structured JSON for debugging a Kubernetes CrashLoopBackOff pod: include tool calls (kubectl_logs, describe_pod, check_metrics, inspect_configmap), mock tool outputs, diagnosis, and final remediation patch.",
    "Create a JSON schema (Draft 2020-12) and 3 valid example documents for a scientific laboratory experiment tracking system supporting nested protocols, reagent lot numbers, instrument calibrations, and statistical results.",
    "Build a structured JSON architecture decision record (ADR) catalog containing 6 ADRs for designing a real-time financial risk engine (language choice, messaging bus, storage engine, failover topology, idempotency, observability).",
    "Output a JSON dataset of 12 realistic supply-chain disruption scenarios (region, commodity, lead_time_delta_days, cost_impact_pct, mitigation_options[], supplier_alternatives[]) with consistent numeric constraints.",
    "Simulate a structured tool-use conversation in JSON where a travel assistant coordinates flights, rail connections, hotel check-in windows, and visa constraints across Tokyo, Kyoto, and Seoul, handling one flight cancellation.",
    "Generate a JSON DAG workflow definition for an ML training & evaluation pipeline (ingest, dedup, tokenize, pretrain, eval_suite, quantize, canary_deploy) with resource specs, retry policies, and gating thresholds.",
]

def build_prompts():
    rng = random.Random(20261127)
    items = []
    idx = 0

    # 1. Prose / Explanations (140 OFF + 55 ON)
    prose_all = []
    for t in PROSE_TOPICS:
        for s in PROSE_STYLES:
            prose_all.append(s.format(t=t))
    rng.shuffle(prose_all)
    for i, p in enumerate(prose_all[:175]):
        thinking = i >= 125
        temp = 0.0 if (i % 10) < 7 else 0.2
        items.append(("prose", thinking, temp, p))

    # 2. Creative Writing (20 OFF + 5 ON)
    for i, seed in enumerate(CREATIVE_SEEDS):
        thinking = i >= 16
        temp = 0.2 if i % 2 == 0 else 0.0
        p = f"Write a rich, atmospheric short story (~600-800 words) about {seed}. Focus on sensory detail, character motivation, and a satisfying ending."
        items.append(("creative", thinking, temp, p))
        if i < 5:
            p2 = f"Write a gripping opening chapter and scene outline for a novel featuring {seed}, including realistic dialogue."
            items.append(("creative", False, 0.2, p2))

    # 3. Coding (90 OFF + 40 ON)
    code_angles = [
        "Implement {task} in {lang}. Write clean, idiomatic, production-ready code with full type annotations/error handling, edge-case coverage, and a comprehensive test suite.",
        "Design and implement {task} in {lang}. First explain the architecture and complexity tradeoffs concisely, then provide the complete runnable implementation and tests.",
        "Write an optimized, well-documented {lang} implementation of {task}, followed by a walkthrough of subtle concurrency/memory edge cases and how to benchmark it.",
    ]
    code_all = []
    for lang, task in CODE_TASKS:
        for ang in code_angles:
            code_all.append(ang.format(lang=lang, task=task))
    rng.shuffle(code_all)
    for i, p in enumerate(code_all[:120]):
        thinking = i >= 85
        temp = 0.0 if (i % 10) < 8 else 0.2
        items.append(("code", thinking, temp, p))

    # 4. Math & Reasoning (35 OFF + 55 ON)
    for i, p in enumerate(MATH_REASONING_PROMPTS):
        items.append(("math", False, 0.0, p))
        items.append(("math", True, 0.0, p + " Show every intermediate derivation step carefully and double-check your final result."))
    for i, p in enumerate(MATH_REASONING_PROMPTS[:25]):
        items.append(("math", True, 0.2, p + " Explain any edge cases or alternative proof methods."))

    # 5. JSON / Tool calling (30 OFF + 15 ON)
    for rep in range(3):
        for i, p in enumerate(JSON_TOOL_TASKS):
            thinking = (rep == 2) or (rep == 1 and i >= 5)
            temp = 0.0 if rep < 2 else 0.2
            tag = ["", " Make every field realistic and internally consistent.", " Include thorough validation rules and edge-case examples."][rep]
            items.append(("json", thinking, temp, p + tag))

    # 6. Longer-context technical synthesis (25 prompts with ~1200-2000 word input context)
    for i in range(25):
        t1 = PROSE_TOPICS[i % len(PROSE_TOPICS)]
        t2 = PROSE_TOPICS[(i * 7 + 3) % len(PROSE_TOPICS)]
        ctx_blocks = []
        for b in range(6):
            ctx_blocks.append(
                f"[Section {b+1} — System Note #{i*10+b}]\n"
                f"Subsystem {chr(65+b)} coordinates telemetry, buffering, and fault isolation across distributed nodes. "
                f"During peak load window {200+b*37}ms, p99 latency reached {12.4 + b*3.1:.1f}ms while throughput held at {410 + b*28} ops/s. "
                f"Engineering review noted strong analogies to {t1 if b % 2 == 0 else t2}, specifically regarding feedback stability, "
                f"bottleneck migration under backpressure, and headroom preservation across failure domains.\n"
            )
        p = (
            "Read the following technical briefing notes carefully and write a comprehensive engineering synthesis:\n\n"
            + "\n".join(ctx_blocks)
            + f"\nSynthesize the key reliability risks, quantify the latency/throughput trend across Sections 1-6, "
            f"and propose a prioritized 5-step optimization plan linking concepts from {t1} and {t2}."
        )
        items.append(("long_tech", i >= 18, 0.0, p))

    rng.shuffle(items)
    records = []
    n_val = max(40, len(items) // 10)
    for idx, (cat, thinking, temp, prompt) in enumerate(items):
        split = "val" if idx < n_val else "train"
        records.append({
            "id": idx,
            "split": split,
            "category": cat,
            "thinking": thinking,
            "temp": temp,
            "prompt": prompt,
        })
    return records

def call_one(rec):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": rec["prompt"]}],
        "max_tokens": 1536 if rec["thinking"] else 900,
        "temperature": rec["temp"],
        "chat_template_kwargs": {"thinking": rec["thinking"]},
    }
    req = urllib.request.Request(
        URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=240) as resp:
        d = json.loads(resp.read())
    dt = time.perf_counter() - t0
    msg = d["choices"][0]["message"]
    u = d.get("usage", {})
    return {
        **rec,
        "reasoning_content": msg.get("reasoning_content") or "",
        "content": msg.get("content") or "",
        "finish_reason": d["choices"][0].get("finish_reason", ""),
        "prompt_tokens": int(u.get("prompt_tokens", 0)),
        "completion_tokens": int(u.get("completion_tokens", 0)),
        "wall_s": round(dt, 3),
    }

def main():
    records = build_prompts()
    done_ids = set()
    if os.path.exists(OUT):
        with open(OUT, "r") as f:
            for line in f:
                try:
                    done_ids.add(json.loads(line)["id"])
                except Exception:
                    pass
    todo = [r for r in records if r["id"] not in done_ids]
    print(f"Corpus generator: total={len(records)}, already_done={len(done_ids)}, todo={len(todo)}, conc={CONC}", flush=True)
    if not todo:
        print("All done!", flush=True)
        return

    t_start = time.perf_counter()
    tot_ptok = 0
    tot_ctok = 0
    ok = 0
    err = 0
    with open(OUT, "a", buffering=1) as out_f:
        with concurrent.futures.ThreadPoolExecutor(max_workers=CONC) as ex:
            futs = {ex.submit(call_one, r): r for r in todo}
            for fut in concurrent.futures.as_completed(futs):
                r = futs[fut]
                try:
                    res = fut.result()
                    out_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                    ok += 1
                    tot_ptok += res["prompt_tokens"]
                    tot_ctok += res["completion_tokens"]
                    if ok % 20 == 0 or ok == len(todo):
                        el = time.perf_counter() - t_start
                        print(f"[{ok}/{len(todo)}] err={err} ctok={tot_ctok} ptok={tot_ptok} total_tok={tot_ctok+tot_ptok} "
                              f"gen_rate={tot_ctok/el:.1f} tok/s elapsed={el:.1f}s", flush=True)
                except Exception as e:
                    err += 1
                    print(f"ERR id={r['id']} cat={r['category']}: {e}", flush=True)
    el = time.perf_counter() - t_start
    print(f"CORPUS_DONE ok={ok} err={err} ptok={tot_ptok} ctok={tot_ctok} total={tot_ptok+tot_ctok} in {el:.1f}s ({tot_ctok/max(el,1e-3):.1f} gen tok/s)", flush=True)

if __name__ == "__main__":
    main()
