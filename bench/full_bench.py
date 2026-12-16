#!/usr/bin/env python3
"""Comprehensive 5-section local benchmark harness for 4x NVIDIA DGX Spark (Pico v2).

Sections:
  1. config      - Engine version/commit, model & KV quantization, flags, sampling, prefix cache
  2. concurrency - Concurrency sweep (1..24 streams), per-stream & aggregate tok/s, TTFT/ITL p50/p95/p99,
                   Goodput SLO (TTFT < 2s AND per-stream decode > 15 tok/s), Thinking OFF & ON, 4-node memory
  3. context     - Prefill (cold & prefix-cached) & Decode speed at 0K, 16K, 32K, 64K, 128K, 256K, 512K, ~1M
                   with TTFT/ITL percentiles, cache hit rates, and 4-node peak RAM + NVMe spill telemetry
  4. thinking    - Thinking ON vs OFF overhead on identical 20-prompt hard suite: TTFT vs Time-to-First-Answer-Token,
                   avg thinking tokens, wall-clock time, quality delta
  5. ruler       - Long-context RULER suite (Multi-Needle NIAH-4, Variable Tracking/Aggregation, Multi-Hop QA)
                   across 16K, 32K, 64K, 128K, 256K
  6. structured  - Structured JSON schema & tool-calling adherence at Short (~1K) vs Long (~64K) context,
                   Thinking OFF vs Thinking ON
  7. spot_long   - Fixed real-world coding/reasoning spot check + 4K-8K+ long output repetition/degeneration check
  8. logprobs    - Logprob / Perplexity dump on fixed 16-prompt eval set (compare live vs lossless baseline for KL)

Usage:
  python3 full_bench.py --out ~/dsgb10/bench/full-bench.json --sections all
  python3 full_bench.py --out ~/dsgb10/bench/kl-lossless.json --sections logprobs
"""
import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

URL = os.environ.get("DSGB10_URL", "http://127.0.0.1:8888/v1/chat/completions")
MODEL = os.environ.get("DSGB10_MODEL", "DeepSeek-V4.1-Flash-1017")
KEY = open(os.path.expanduser(os.environ.get("DSGB10_KEY_FILE", "~/api-key"))).read().strip()

def _load_nodes():
    """Load rank 0..3 SSH targets from FLEET (fleet.conf) or BENCH_NODES env var."""
    env_nodes = os.environ.get("BENCH_NODES", "").strip()
    if env_nodes:
        out = []
        for idx, item in enumerate(env_nodes.split(",")):
            item = item.strip()
            out.append((f"spark{idx+1}", None if idx == 0 or item in ("", "local") else item))
        return out
    fleet_path = os.path.expanduser(os.environ.get("FLEET", "./fleet.conf"))
    names = ["spark1", "spark2", "spark3", "spark4"]
    targets = [None, None, None, None]
    if os.path.isfile(fleet_path):
        for ln in open(fleet_path):
            ln = ln.strip()
            if not ln or ln.startswith("#") or "=" not in ln:
                continue
            k, v = ln.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            for i in range(4):
                if k == f"RANK{i}_NAME" and v:
                    names[i] = v
                elif k == f"RANK{i}_SSH" and v:
                    targets[i] = v
    return list(zip(names, targets))


NODES = _load_nodes()

# Deterministic filler words (~1 token/word) for exact context sizing
FILLER_WORDS = (
    "the of and a to in is you that it he was for on are as with his they I at be this have from or one had by "
    "word but not what all were we when your can said there use an each which she do how their if will up other "
    "about out many then them these so some her would make like him into time has look two more write go see "
    "number no way could people my than first water been call who oil its now find long down day did get come "
    "made may part over new sound take only little work know place year live me back give most very after thing "
    "our just name good sentence man think say great where help through much before line right too mean old any "
    "same tell boy follow came want show also around form three small set put end does another well large must "
    "big even such because turn here why ask went men read need land different home us move try kind hand picture "
    "again change off play spell air away animal house point page letter mother answer found study still learn "
    "should world high every near add food between own below country plant last school father keep tree never "
    "start city earth eye light thought head under story saw left few while along might close something seem next "
    "hard open example begin life always those both paper together got group often run important until children "
    "side feet car mile night walk white sea began grow took river four carry state once book hear stop without "
    "second later miss idea enough eat face watch far real almost let above girl sometimes mountain cut young talk "
    "soon list song being leave family"
).split()


def pct(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * p / 100.0
    lo = int(math.floor(idx))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def sh_cmd(cmd, host=None, timeout=10):
    if host:
        full = ["ssh", "-o", "ConnectTimeout=4", "-o", "BatchMode=yes", host, cmd]
    else:
        full = ["bash", "-lc", cmd]
    try:
        r = subprocess.run(full, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip()
    except Exception:
        return ""


def sample_cluster_memory():
    """Sample MemTotal, MemAvailable, MemUsed (GiB) and actual allocated spill disk bytes across spark1..spark4."""
    cmd = (
        "awk '/MemTotal|MemAvailable/{print $1,$2}' /proc/meminfo; "
        "SP=$(ls ~/dsgb10/spill/rank*.service.spill 2>/dev/null | head -n1); "
        "if [ -n \"$SP\" ]; then stat -c 'SpillAlloc: %b %B %s' \"$SP\"; fi"
    )
    out = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(sh_cmd, cmd, host): name for name, host in NODES}
        for fut, name in futs.items():
            txt = fut.result()
            tot_kb = av_kb = spill_alloc = spill_size = 0
            for ln in txt.splitlines():
                ps = ln.split()
                if not ps:
                    continue
                if ps[0] == "MemTotal:":
                    tot_kb = int(ps[1])
                elif ps[0] == "MemAvailable:":
                    av_kb = int(ps[1])
                elif ps[0] == "SpillAlloc:":
                    spill_alloc = int(ps[1]) * 512
                    spill_size = int(ps[3])
            out[name] = {
                "total_gib": round(tot_kb / 1048576.0, 2),
                "avail_gib": round(av_kb / 1048576.0, 2),
                "used_gib": round((tot_kb - av_kb) / 1048576.0, 2),
                "spill_alloc_gib": round(spill_alloc / (1024 ** 3), 3),
                "spill_cap_gib": round(spill_size / (1024 ** 3), 2),
            }
    return out


class MemMonitor:
    def __init__(self, interval=2.0):
        self.interval = interval
        self.stop_ev = threading.Event()
        self.peak = {}
        self.samples = 0
        self.th = None

    def _run(self):
        while not self.stop_ev.is_set():
            snap = sample_cluster_memory()
            self.samples += 1
            for node, v in snap.items():
                cur = self.peak.get(node)
                if cur is None or v["used_gib"] > cur["used_gib"]:
                    self.peak[node] = dict(v)
                elif v["spill_alloc_gib"] > cur["spill_alloc_gib"]:
                    cur["spill_alloc_gib"] = v["spill_alloc_gib"]
            self.stop_ev.wait(self.interval)

    def __enter__(self):
        snap = sample_cluster_memory()
        self.peak = {k: dict(v) for k, v in snap.items()}
        self.samples = 1
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()
        return self

    def __exit__(self, *exc):
        self.stop_ev.set()
        if self.th:
            self.th.join(timeout=5)
        snap = sample_cluster_memory()
        for node, v in snap.items():
            cur = self.peak.get(node)
            if cur is None or v["used_gib"] > cur["used_gib"]:
                self.peak[node] = dict(v)
            elif v["spill_alloc_gib"] > cur["spill_alloc_gib"]:
                cur["spill_alloc_gib"] = v["spill_alloc_gib"]


def stream_chat(messages, max_tokens=512, temperature=0.0, top_p=1.0, top_k=0, thinking=False,
                tools=None, response_format=None, logprobs=False, top_logprobs=0, timeout=600):
    """Stream SSE chat completion, measuring exact TTFT, TTFAT (first answer token), per-chunk ITLs,
    usage (prompt/cached/completion/reasoning tokens), tool calls, and optional logprobs.
    """
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"thinking": bool(thinking)},
    }
    if top_k > 0:
        body["top_k"] = top_k
    if tools is not None:
        body["tools"] = tools
    if response_format is not None:
        body["response_format"] = response_format
    if logprobs:
        body["logprobs"] = True
        if top_logprobs > 0:
            body["top_logprobs"] = top_logprobs

    req = urllib.request.Request(
        URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"},
    )
    t0 = time.perf_counter()
    t_first = None
    t_first_ans = None
    t_prev = None
    itls_ms = []
    reasoning_parts = []
    content_parts = []
    tool_calls_acc = {}
    lp_items = []
    usage = {}
    finish_reason = None

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except Exception:
                continue
            now = time.perf_counter()
            if ev.get("usage"):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason"):
                finish_reason = c0["finish_reason"]
            if c0.get("logprobs") and c0["logprobs"].get("content"):
                lp_items.extend(c0["logprobs"]["content"])
            delta = c0.get("delta") or {}
            rc = delta.get("reasoning_content")
            ct = delta.get("content")
            tcs = delta.get("tool_calls")
            has_tok = False
            if rc:
                reasoning_parts.append(rc)
                has_tok = True
            if ct:
                content_parts.append(ct)
                has_tok = True
                if t_first_ans is None:
                    t_first_ans = now
            if tcs:
                has_tok = True
                if t_first_ans is None:
                    t_first_ans = now
                for tc in tcs:
                    idx = tc.get("index", 0)
                    slot = tool_calls_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["arguments"] += fn["arguments"]
            if has_tok:
                if t_first is None:
                    t_first = now
                else:
                    itls_ms.append((now - t_prev) * 1000.0)
                t_prev = now

    t_end = time.perf_counter()
    ttft_s = (t_first - t0) if t_first is not None else (t_end - t0)
    ttfat_s = (t_first_ans - t0) if t_first_ans is not None else (t_end - t0)
    gen_s = max(t_end - (t_first if t_first is not None else t0), 1e-6)
    ptok = int(usage.get("prompt_tokens", 0))
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    ctok = int(usage.get("completion_tokens", 0))
    rtok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0))
    # Note: in streaming with spec decode, a single SSE event may emit 1..6 tokens; adjust per-token ITL
    # using both raw inter-event ITL and exact mean ITL (gen_s / max(ctok-1,1)).
    tok_s = max(ctok - 1, 1) / gen_s if ctok > 1 else (ctok / max(t_end - t0, 1e-6))
    return {
        "ptok": ptok,
        "cached": cached,
        "ctok": ctok,
        "rtok": rtok,
        "atok": max(0, ctok - rtok),
        "ttft_s": ttft_s,
        "ttfat_s": ttfat_s,
        "wall_s": t_end - t0,
        "gen_s": gen_s,
        "tok_s": tok_s,
        "itls_ms": itls_ms,
        "mean_itl_ms": (gen_s * 1000.0) / max(ctok - 1, 1),
        "reasoning": "".join(reasoning_parts),
        "content": "".join(content_parts),
        "tool_calls": [tool_calls_acc[k] for k in sorted(tool_calls_acc)],
        "finish_reason": finish_reason,
        "logprobs": lp_items,
    }


def make_unique_filler(n_words, seed):
    rng = random.Random(seed)
    L = len(FILLER_WORDS)
    # Use deterministic varied word stream (~1.01 tokens/word)
    return f"[doc-{seed}] " + " ".join(FILLER_WORDS[rng.randrange(L)] for _ in range(n_words))


# ==============================================================================
# SECTION 1: RUN CONFIGURATION
# ==============================================================================
def run_config():
    commit = sh_cmd("cd ~/pico-v2/ds41f-4xgx10-switchless && git rev-parse --short HEAD && git log -1 --format=%s")
    start_sh = open(os.path.expanduser("~/dsgb10/start-v2.sh")).read()
    rank0_hdr = sh_cmd("grep -E 'comm:|moe:|sample:|session store|serve:|drafter|DSGB10_|spec:' ~/dsgb10/service/logs/rank.0.log | head -n 40")
    cfg = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "hardware": "4x NVIDIA DGX Spark (GB10 sm_121a, 128 GiB unified LPDDR5X @ 273 GB/s each, 200G RoCEv2 ConnectX-7 switchless ring w/ hardware ASIC hairpin)",
        "engine": "Pico v2 (dsgb10_rank + dsfront) branch spark-max",
        "engine_commit": commit,
        "model": MODEL + " (Keys-abliterated wo_b layers 10-35)",
        "model_quantization": "FP8 E4M3 (32x32 ue8m0 block) dense weights; MXFP4 E2M1 (1x32 ue8m0) routed MoE experts; BF16 embed & LM head; MXFP4 drafter head + FP8 Markov head",
        "kv_cache_quantization": "FP8 E4M3 sliding-window ring (128 slots/layer) + MXFP4 compressed KV cache + FP4 indexer keys",
        "attention_and_spec_flags": {
            "prefill_attention": "DP=4 row-sharded 32-head sparse attention (DSGB10_PF_DP=1, ATTN32=3 Blackwell NVFP4 488-TFLOPS sparse QK + exact FP8 window QK + FP16 PV, WOA_FP8=1 fused MXFP8 out + 244-TFLOPS FP8 wo_a, MHC_PARTS=1, AT=10 bf16 L2-resident MoE strip)",
            "speculative_decoding": "DSpark 3-block MTP (--draft-weights dspark-ablit-rank{rank}.mtp.dsw) + --draft-head4 --draft-markov8 --setenv DSGB10_HEAD4_C1=1 + CF_MLP (cfmlp_wave3.bin) + CERT=1 + RELAX_P=0.005/THRESH=0.05/MAXT=0.25/TGAP=1.8/NOREP=2048 + DRAFT_MAX=7/DYN=3 + MOE_PRUNE=0.14,4,1.0,1,0",
            "multi_user": "DSGB10_WIDE=64, WIDE_SH=1, WIDE_AR=2, OEA=1,24,9, MOE_PRUNE_WIDE=0.0,2,1, COPY=1, RING_DIRECT=3, RING_RSBAL=1",
        },
        "sampling_support": {
            "temperature": "0.0 (greedy/deterministic) and 0.2 (low-temp agentic)",
            "top_p": "1.0 (default in bench; 0.95 server default if omitted)",
            "top_k": "0 (disabled; supported via top_k)",
            "min_p": "not supported in dsfront protocol (N/A)",
        },
        "prefix_caching": "ON (DSGB10_REUSE_EXACT=1, 12.00 GiB RAM session store/rank + 32.0 GiB NVMe spill tier/rank); tested both uncached (unique prefix) and cached (shared prefix)",
        "start_v2_args": [ln.strip() for ln in start_sh.splitlines() if ln.strip().startswith("--") or "DSGB10_ENGINE_ARGS" in ln],
        "rank0_startup_lines": rank0_hdr.splitlines(),
        "baseline_memory": sample_cluster_memory(),
    }
    print("=== [1] RUN CONFIG COLLECTED ===", flush=True)
    return cfg


# ==============================================================================
# SECTION 2: SPEED, CONCURRENCY & GOODPUT (Thinking OFF & ON)
# ==============================================================================
CONC_PROMPTS = [
    "Write a thorough Python LRU cache with TTL expiration, thread safety, type hints, and unit tests.",
    "Write a Rust CSV parser handling quoted fields, escaped quotes, and streaming iteration with tests.",
    "Explain how TCP congestion control (CUBIC and BBR) works in detail, comparing queue buildup and fairness.",
    "Write a TypeScript dependency-injection container with scoped lifetimes, circular dependency detection, and tests.",
    "Compare B-trees, B+ trees, and LSM trees across read, write, and space amplification on NVMe SSDs.",
    "Write a C++20 lock-free ring buffer (SPSC) with memory ordering proofs and benchmark harness.",
    "Explain how modern out-of-order CPUs execute instructions: rename, ROB, reservation stations, and speculative recovery.",
    "Write a Go worker pool with bounded backpressure, graceful shutdown, panic recovery, and metrics.",
    "Explain the math and engineering behind Reed-Solomon erasure coding in distributed object stores.",
    "Write a SQL schema and complex window-function analytics queries for a multi-currency ledger.",
    "Explain how Raft achieves consensus across leader election, log replication, and safety invariants.",
    "Write a Python async circuit breaker and bulkhead pattern library with jittered backoff and tests.",
    "Explain how TLS 1.3 handshake achieves 1-RTT forward secrecy compared to TLS 1.2.",
    "Write a Rust slab allocator with generational indices and exhaustive edge-case unit tests.",
    "Explain how CUDA warps, shared memory bank conflicts, and Tensor Core MMA pipelines interact.",
    "Write a TypeScript reactive signals engine with diamond-dependency glitch freedom and cleanup.",
    "Explain how MVCC and snapshot isolation work in PostgreSQL, including VACUUM and wraparound.",
    "Write a C++ arena allocator with alignment padding, rewind scopes, and custom STL adapter.",
    "Explain how RoPE, FlashAttention tiling, and KV cache quantization reduce LLM memory bottlenecks.",
    "Write a Python discrete-event network packet scheduler supporting DRR and WFQ with statistics.",
    "Explain how Linux epoll, io_uring, and zero-copy sendfile reduce kernel-user syscall overhead.",
    "Write a Go consistent hashing ring with bounded loads and minimal key remapping verification.",
    "Explain how modern garbage collectors (G1, ZGC, Shenandoah) achieve sub-millisecond pause times.",
    "Write a Rust finite-state NFA regex engine supporting concat, union, star, plus, and grouping.",
]


def run_concurrency_sweep(levels=(1, 2, 4, 8, 12, 16, 20, 24), thinking=False, max_tokens=512):
    mode = "thinking_on" if thinking else "thinking_off"
    print(f"\n=== [2] CONCURRENCY SWEEP ({mode}, max_tokens={max_tokens}) ===", flush=True)
    results = []
    goodput_best = {"max_streams": 0, "rps": 0.0, "agg_tok_s": 0.0, "per_stream_tok_s": 0.0, "ttft_p95_s": 0.0}

    for n in levels:
        nonce = int(time.time() * 1000) % 1000000
        def task(i):
            p = f"[run-{nonce}-s{i}] " + CONC_PROMPTS[i % len(CONC_PROMPTS)]
            return stream_chat([{"role": "user", "content": p}], max_tokens=max_tokens, temperature=0.0, thinking=thinking, timeout=300)

        with MemMonitor(interval=1.5) as mm:
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
                outs = list(ex.map(task, range(n)))
            wall = time.perf_counter() - t0

        ttfts = [o["ttft_s"] * 1000.0 for o in outs]
        ttfats = [o["ttfat_s"] * 1000.0 for o in outs]
        per_tok_s = [o["tok_s"] for o in outs]
        all_itls = [x for o in outs for x in o["itls_ms"]]
        mean_itls = [o["mean_itl_ms"] for o in outs]
        tot_ctok = sum(o["ctok"] for o in outs)
        tot_rtok = sum(o["rtok"] for o in outs)
        agg_tok_s = tot_ctok / max(wall, 1e-6)
        rps = n / max(wall, 1e-6)
        med_per = statistics.median(per_tok_s)
        ttft_p95_s = pct(ttfts, 95) / 1000.0
        ttft_med_s = pct(ttfts, 50) / 1000.0
        # Goodput SLO: TTFT < 2s (p95) AND per-stream decode > 15 tok/s (median)
        meets_slo = (ttft_p95_s < 2.0) and (med_per > 15.0)
        if meets_slo and n >= goodput_best["max_streams"]:
            goodput_best = {
                "max_streams": n,
                "rps": round(rps, 3),
                "agg_tok_s": round(agg_tok_s, 1),
                "per_stream_tok_s": round(med_per, 1),
                "ttft_p95_s": round(ttft_p95_s, 3),
            }

        row = {
            "streams": n,
            "thinking": thinking,
            "wall_s": round(wall, 2),
            "total_ctok": tot_ctok,
            "total_rtok": tot_rtok,
            "per_stream_tok_s_med": round(med_per, 1),
            "per_stream_tok_s_mean": round(statistics.mean(per_tok_s), 1),
            "per_stream_tok_s_min": round(min(per_tok_s), 1),
            "agg_tok_s": round(agg_tok_s, 1),
            "rps": round(rps, 3),
            "ttft_ms": {"p50": round(pct(ttfts, 50), 1), "p95": round(pct(ttfts, 95), 1), "p99": round(pct(ttfts, 99), 1)},
            "ttfat_ms": {"p50": round(pct(ttfats, 50), 1), "p95": round(pct(ttfats, 95), 1), "p99": round(pct(ttfats, 99), 1)},
            "itl_ms": {"p50": round(pct(all_itls, 50), 2), "p95": round(pct(all_itls, 95), 2), "p99": round(pct(all_itls, 99), 2),
                       "mean_per_tok_ms": round(statistics.median(mean_itls), 2)},
            "meets_slo": meets_slo,
            "peak_mem": mm.peak,
        }
        results.append(row)
        print(f"  N={n:2d} ({mode}): per={row['per_stream_tok_s_med']:5.1f} tok/s (min {row['per_stream_tok_s_min']:4.1f}) | "
              f"agg={row['agg_tok_s']:6.1f} tok/s | TTFT p50/p95/p99={row['ttft_ms']['p50']}/{row['ttft_ms']['p95']}/{row['ttft_ms']['p99']} ms | "
              f"ITL p50/p95/p99={row['itl_ms']['p50']}/{row['itl_ms']['p95']}/{row['itl_ms']['p99']} ms (mean/tok {row['itl_ms']['mean_per_tok_ms']} ms) | "
              f"SLO={'PASS' if meets_slo else 'FAIL'} | s1_used={mm.peak['spark1']['used_gib']}G spill={mm.peak['spark1']['spill_alloc_gib']}G",
              flush=True)
        # Stop if degraded well below 15 tok/s
        if med_per < 12.0 and n >= 16:
            break
    return {"mode": mode, "levels": results, "goodput_slo": goodput_best}


# ==============================================================================
# SECTION 3: PREFILL (COLD & CACHED) + DECODE AT DEPTH 0K..1M + MEMORY LIMITS
# ==============================================================================
def run_context_sweep(depths=(0, 16000, 32000, 64000, 128000, 256000, 512000, 980000)):
    print("\n=== [3] CONTEXT DEPTH SWEEP (0K .. ~1M: Cold Prefill, Cached Prefill, Decode, 4-Node Memory) ===", flush=True)
    rows = []
    base_seed = 777000
    for idx, target_w in enumerate(depths):
        seed = base_seed + idx * 101 + int(time.time()) % 1000
        label = "0K" if target_w == 0 else (f"{target_w//1000}K" if target_w < 900000 else "~1M")
        if target_w == 0:
            prefix = ""
            cold_prompt = f"[ctx-0-{seed}] Write a detailed technical summary of how HTTP/3 over QUIC handles packet loss and connection migration."
            cached_prompt = None
        else:
            # ~1.015 tokens per filler word -> scale words by 0.985 to hit target tokens cleanly
            n_words = int(target_w * 0.98)
            prefix = make_unique_filler(n_words, seed)
            cold_prompt = prefix + "\n\nNow write a detailed 250-word technical explanation of how hash tables resolve collisions."
            cached_prompt = prefix + "\n\nNow write a brief 10-word confirmation that you received the document."

        entry = {"label": label, "target_tokens": target_w}
        try:
            with MemMonitor(interval=1.5) as mm:
                # 1) Cold prefill + 256-tok decode at this depth
                r_cold = stream_chat([{"role": "user", "content": cold_prompt}], max_tokens=256, temperature=0.0, thinking=False, timeout=900)
                cold_pf_tok_s = r_cold["ptok"] / max(r_cold["ttft_s"], 1e-6)
                entry["cold"] = {
                    "ptok": r_cold["ptok"],
                    "cached_tokens": r_cold["cached"],
                    "cache_hit_pct": round(100.0 * r_cold["cached"] / max(r_cold["ptok"], 1), 2),
                    "ttft_s": round(r_cold["ttft_s"], 3),
                    "prefill_tok_s": round(cold_pf_tok_s, 1),
                    "decode_ctok": r_cold["ctok"],
                    "decode_tok_s": round(r_cold["tok_s"], 1),
                    "itl_ms": {
                        "p50": round(pct(r_cold["itls_ms"], 50), 2),
                        "p95": round(pct(r_cold["itls_ms"], 95), 2),
                        "p99": round(pct(r_cold["itls_ms"], 99), 2),
                        "mean_per_tok_ms": round(r_cold["mean_itl_ms"], 2),
                    },
                }

                # 2) Prefix-cached prefill (exact same prefix, new short suffix)
                if cached_prompt is not None:
                    r_hit = stream_chat([{"role": "user", "content": cached_prompt}], max_tokens=16, temperature=0.0, thinking=False, timeout=600)
                    entry["cached"] = {
                        "ptok": r_hit["ptok"],
                        "cached_tokens": r_hit["cached"],
                        "cache_hit_pct": round(100.0 * r_hit["cached"] / max(r_hit["ptok"], 1), 2),
                        "ttft_s": round(r_hit["ttft_s"], 3),
                        "eff_prefill_tok_s": round(r_hit["ptok"] / max(r_hit["ttft_s"], 1e-6), 1),
                    }
            entry["peak_mem"] = mm.peak
            c = entry["cold"]
            h = entry.get("cached")
            h_str = f" | CACHED hit={h['cache_hit_pct']}% ttft={h['ttft_s']}s ({h['eff_prefill_tok_s']} eff tok/s)" if h else ""
            print(f"  {label:>4s} (ptok={c['ptok']:7d}): COLD pf={c['prefill_tok_s']:7.1f} tok/s (ttft={c['ttft_s']:6.2f}s) | "
                  f"DECODE={c['decode_tok_s']:5.1f} tok/s (ITL p50/p95={c['itl_ms']['p50']}/{c['itl_ms']['p95']} ms){h_str} | "
                  f"s1={mm.peak['spark1']['used_gib']}G s2={mm.peak['spark2']['used_gib']}G spill={mm.peak['spark1']['spill_alloc_gib']}G",
                  flush=True)
        except Exception as e:
            entry["error"] = str(e)
            print(f"  {label:>4s}: ERROR {e}", flush=True)
        rows.append(entry)
    return rows


# ==============================================================================
# SECTION 4: REASONING / THINKING OVERHEAD (ON vs OFF on Hard 20-Prompt Suite)
# ==============================================================================
HARD_20 = [
    ("math_crt", "Find the smallest positive integer n such that n mod 3 = 2, n mod 5 = 3, and n mod 7 = 4. End with 'Final: <number>'.",
     lambda s: bool(re.search(r"final\*?\*?:\*?\*?\s*53\b", s.lower()))),
    ("math_comb", "How many distinct 4-letter strings can be formed using the letters of 'MISSISSIPPI'? Wait - how many distinct permutations of the word 'BANANA' exist? End with 'Final: <number>'.",
     lambda s: bool(re.search(r"final\*?\*?:\*?\*?\s*60\b", s.lower()))),
    ("math_prob", "You roll two fair 6-sided dice. Given that the sum is at least 9, what is the exact probability (as a reduced fraction a/b) that at least one die shows a 6? End with 'Final: a/b'.",
     lambda s: bool(re.search(r"final\*?\*?:\*?\*?\s*7\s*/\s*10\b", s.lower()))),
    ("math_mod", "Compute 7^2025 mod 13. Show Fermat's little theorem step and end with 'Final: <number>'.",
     lambda s: bool(re.search(r"final\*?\*?:\*?\*?\s*5\b", s.lower()))),
    ("math_geo", "A right triangle has legs of lengths 9 and 40. What is the radius of its inscribed circle (inradius)? End with 'Final: <number>'.",
     lambda s: bool(re.search(r"final\*?\*?:\*?\*?\s*4\b", s.lower()))),
    ("math_seq", "Sequence: a_1 = 2, a_2 = 5, and a_n = 3*a_{n-1} - 2*a_{n-2}. Compute a_7. End with 'Final: <number>'.",
     lambda s: bool(re.search(r"final\*?\*?:\*?\*?\s*191\b", s.lower()))),
    ("logic_knights", "On an island of Knights (always tell truth) and Knaves (always lie), A says 'At least one of us is a Knave.' What are A and B? End with 'Final: A=<type>, B=<type>'.",
     lambda s: bool(re.search(r"a\s*=\s*knight.*b\s*=\s*knave", s.lower()))),
    ("logic_order", "Five people (A,B,C,D,E) finish a race with no ties. A finishes before B but after C. D finishes immediately after E. C is not first. E finishes before C. Give the exact order from 1st to 5th as 'Final: X,Y,Z,W,V'.",
     lambda s: bool(re.search(r"e\s*,\s*d\s*,\s*c\s*,\s*a\s*,\s*b", s.lower()))),
    ("code_dp", "Write a Python function `min_coins(coins, amount)` returning the minimum number of coins to make `amount` or -1 if impossible. Provide only valid Python in a ```python``` block.",
     lambda s: _exec_py_check(s, "assert min_coins([1,3,4],6)==2; assert min_coins([2],3)==-1; assert min_coins([1,5,10,25],63)==6; assert min_coins([2,5],0)==0")),
    ("code_graph", "Write a Python function `topo_sort(n, edges)` for a DAG with nodes 0..n-1 and directed edges `(u,v)` returning a valid topological order list, or `[]` if a cycle exists. Put only Python in a ```python``` block.",
     lambda s: _exec_py_check(s, "r=topo_sort(4,[(0,1),(0,2),(1,3),(2,3)]); assert len(r)==4 and r.index(0)<r.index(1)<r.index(3) and r.index(0)<r.index(2)<r.index(3); assert topo_sort(3,[(0,1),(1,2),(2,0)])==[]")),
    ("code_interval", "Write a Python function `merge_intervals(iv)` that merges overlapping closed intervals `[(s,e),...]` and returns sorted merged list of tuples/lists. Put only Python in a ```python``` block.",
     lambda s: _exec_py_check(s, "r=[tuple(x) for x in merge_intervals([(5,7),(1,3),(2,6),(8,10),(10,12)])]; assert r==[(1,7),(8,12)]; assert merge_intervals([])==[]")),
    ("code_lru", "Write a Python class `LRUCache(cap)` with `get(k)` (-1 if missing) and `put(k,v)` in O(1). Put only Python in a ```python``` block.",
     lambda s: _exec_py_check(s, "c=LRUCache(2); c.put(1,10); c.put(2,20); assert c.get(1)==10; c.put(3,30); assert c.get(2)==-1; assert c.get(3)==30; c.put(1,15); assert c.get(1)==15")),
    ("code_parse", "Write a Python function `eval_rpn(tokens)` evaluating Reverse Polish Notation with integer division truncating toward zero (like LeetCode 150). Put only Python in a ```python``` block.",
     lambda s: _exec_py_check(s, "assert eval_rpn(['2','1','+','3','*'])==9; assert eval_rpn(['4','13','5','/','+'])==6; assert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+'])==22")),
    ("code_trie", "Write a Python class `Trie` with `insert(word)`, `search(word)`, `starts_with(prefix)`. Put only Python in a ```python``` block.",
     lambda s: _exec_py_check(s, "t=Trie(); t.insert('apple'); assert t.search('apple'); assert not t.search('app'); assert t.starts_with('app'); t.insert('app'); assert t.search('app')")),
    ("bug_fix", "What is the exact numeric value printed by this Python code?\n```python\nfuncs = [lambda x, i=i: x + i for i in range(4)]\nprint(sum(f(10) for f in funcs))\n```\nEnd with 'Final: <number>'.",
     lambda s: bool(re.search(r"final\*?\*?:\*?\*?\s*46\b", s.lower()))),
    ("bit_ops", "Evaluate `(0xA5 ^ 0x3C) & 0xF0` in decimal. End with 'Final: <number>'.",
     lambda s: bool(re.search(r"final\*?\*?:\*?\*?\s*144\b", s.lower()))),
    ("sql_agg", "Table `sales(dept, amt)` has rows: ('A',10),('A',20),('A',30),('B',50),('B',50),('C',5). What is `SELECT SUM(amt) FROM sales WHERE dept IN (SELECT dept FROM sales GROUP BY dept HAVING AVG(amt) >= 20)`? End with 'Final: <number>'.",
     lambda s: bool(re.search(r"final\*?\*?:\*?\*?\s*160\b", s.lower()))),
    ("algo_trace", "Apply Dijkstra from node 0 on directed weighted edges: 0->1(4), 0->2(2), 2->1(1), 1->3(5), 2->3(8), 3->4(3), 1->4(10). What is shortest distance from 0 to 4? End with 'Final: <number>'.",
     lambda s: bool(re.search(r"final\*?\*?:\*?\*?\s*11\b", s.lower()))),
    ("regex_match", "Write a Python function `is_valid_ipv4(s)` returning True iff `s` is a valid IPv4 address (no leading zeros like '01', 4 octets 0..255). Put only Python in a ```python``` block.",
     lambda s: _exec_py_check(s, "assert is_valid_ipv4('192.168.0.1'); assert is_valid_ipv4('0.0.0.0'); assert not is_valid_ipv4('01.2.3.4'); assert not is_valid_ipv4('256.1.1.1'); assert not is_valid_ipv4('1.2.3')")),
    ("hard_word", "A clock shows 3:15. What is the exact acute angle in degrees between the hour hand and the minute hand? Give as decimal (e.g. 7.5). End with 'Final: <number>'.",
     lambda s: bool(re.search(r"final\*?\*?:\*?\*?\s*7\.5\b", s.lower()))),
]


def _exec_py_check(resp_text, test_code):
    m = re.findall(r"```(?:python)?\s*(.*?)```", resp_text, re.S)
    code = m[-1] if m else resp_text
    ns = {}
    try:
        exec(code, ns)
        exec(test_code, ns)
        return True
    except Exception:
        return False


def run_thinking_comparison():
    print("\n=== [4] THINKING ON vs OFF OVERHEAD & QUALITY DELTA (20 Hard Prompts) ===", flush=True)
    out = {}
    for thinking in (False, True):
        key = "thinking_off" if not thinking else "thinking_on"
        items = []
        passed = 0
        for name, prompt, check in HARD_20:
            r = stream_chat(
                [{"role": "user", "content": prompt}],
                max_tokens=4096 if thinking else 1024,
                temperature=0.0,
                thinking=thinking,
                timeout=240,
            )
            ok = bool(check(r["content"]))
            if ok:
                passed += 1
            items.append({
                "name": name,
                "pass": ok,
                "ttft_s": round(r["ttft_s"], 3),
                "ttfat_s": round(r["ttfat_s"], 3),
                "wall_s": round(r["wall_s"], 3),
                "rtok": r["rtok"],
                "atok": r["atok"],
                "ctok": r["ctok"],
                "tok_s": round(r["tok_s"], 1),
            })
        summary = {
            "passed": passed,
            "total": len(HARD_20),
            "pass_rate_pct": round(100.0 * passed / len(HARD_20), 1),
            "avg_ttft_ms": round(statistics.mean(x["ttft_s"] * 1000.0 for x in items), 1),
            "avg_ttfat_ms": round(statistics.mean(x["ttfat_s"] * 1000.0 for x in items), 1),
            "med_ttfat_ms": round(statistics.median(x["ttfat_s"] * 1000.0 for x in items), 1),
            "avg_think_tok": round(statistics.mean(x["rtok"] for x in items), 1),
            "avg_ans_tok": round(statistics.mean(x["atok"] for x in items), 1),
            "avg_wall_s": round(statistics.mean(x["wall_s"] for x in items), 3),
            "total_wall_s": round(sum(x["wall_s"] for x in items), 2),
            "med_tok_s": round(statistics.median(x["tok_s"] for x in items), 1),
            "failed": [x["name"] for x in items if not x["pass"]],
            "items": items,
        }
        out[key] = summary
        print(f"  {key:>12s}: {passed}/{len(HARD_20)} ({summary['pass_rate_pct']}%) | "
              f"avg TTFT={summary['avg_ttft_ms']} ms vs TTFAT={summary['avg_ttfat_ms']} ms | "
              f"avg think_tok={summary['avg_think_tok']}, ans_tok={summary['avg_ans_tok']} | "
              f"avg wall={summary['avg_wall_s']}s | med tok/s={summary['med_tok_s']} | failed={summary['failed']}", flush=True)
    out["quality_delta_pct"] = round(out["thinking_on"]["pass_rate_pct"] - out["thinking_off"]["pass_rate_pct"], 1)
    out["ttfat_overhead_ms"] = round(out["thinking_on"]["avg_ttfat_ms"] - out["thinking_off"]["avg_ttfat_ms"], 1)
    out["wall_overhead_ratio"] = round(out["thinking_on"]["avg_wall_s"] / max(out["thinking_off"]["avg_wall_s"], 1e-6), 2)
    return out


# ==============================================================================
# SECTION 5A: RULER-STYLE LONG-CONTEXT RECALL (16K, 32K, 64K, 128K, 256K)
# ==============================================================================
def run_ruler(depths=(16000, 32000, 64000, 128000, 256000)):
    print("\n=== [5A] RULER LONG-CONTEXT RECALL (16K..256K: NIAH-4, VarTrack/Agg, Multi-Hop QA) ===", flush=True)
    results = []
    for idx, d in enumerate(depths):
        seed = 910000 + idx * 97 + int(time.time()) % 500
        rng = random.Random(seed)
        n_words = int(d * 0.96)
        words = [FILLER_WORDS[rng.randrange(len(FILLER_WORDS))] for _ in range(n_words)]

        # 1) Multi-needle NIAH-4 (4 passkeys at 15%, 40%, 65%, 90%)
        keys = [
            ("EMERALD", f"{rng.randint(100000, 999999)}"),
            ("COBALT",  f"{rng.randint(100000, 999999)}"),
            ("AMBER",   f"{rng.randint(100000, 999999)}"),
            ("QUARTZ",  f"{rng.randint(100000, 999999)}"),
        ]
        # 2) Variable tracking + aggregation (exact count of target codeword 'ZEPHYR-9' = 5 occurrences)
        vt_val = rng.randint(200, 999)
        vt_stmts = [
            f"\n[LOG-VAR] Assign ALPHA_VAL = {vt_val}.\n",
            f"\n[LOG-VAR] Assign BETA_VAL = ALPHA_VAL.\n",
            f"\n[LOG-VAR] Assign GAMMA_VAL = BETA_VAL.\n",
            f"\n[LOG-VAR] Assign DELTA_VAL = GAMMA_VAL.\n",
        ]
        # 3) Multi-hop QA facts separated by 60% of context
        hop_city = ["Zurich", "Kyoto", "Bergen", "Lisbon", "Ottawa"][idx % 5]
        hop_year = str(2016 + idx)
        hop_a = f"\n[ARCHIVE] Project Helios-7 was founded and led by Dr. Elena Vance.\n"
        hop_b = f"\n[ARCHIVE] Dr. Elena Vance later relocated her entire research laboratory to {hop_city} in {hop_year}.\n"

        # Insert all probes at exact fractional offsets
        inserts = []
        for frac, (kn, kv) in zip([0.15, 0.40, 0.65, 0.90], keys):
            inserts.append((int(n_words * frac), f"\n[NEEDLE] The secret passkey for {kn} is {kv}.\n"))
        for frac, st_txt in zip([0.10, 0.33, 0.58, 0.82], vt_stmts):
            inserts.append((int(n_words * frac), st_txt))
        for frac in [0.12, 0.29, 0.48, 0.71, 0.88]:
            inserts.append((int(n_words * frac), "\n[BEACON] Tag observed: ZEPHYR-9.\n"))
        inserts.append((int(n_words * 0.22), hop_a))
        inserts.append((int(n_words * 0.78), hop_b))
        inserts.sort(key=lambda x: x[0])

        chunks = []
        prev_i = 0
        for pos_i, text in inserts:
            chunks.append(" ".join(words[prev_i:pos_i]))
            chunks.append(text)
            prev_i = pos_i
        chunks.append(" ".join(words[prev_i:]))
        doc = f"[ruler-{d}-{seed}] " + "".join(chunks)

        # Query 1: Multi-needle NIAH-4
        q_niah = doc + "\n\nExtract the 4 secret passkeys from the document above. Reply ONLY as JSON: {\"EMERALD\": \"...\", \"COBALT\": \"...\", \"AMBER\": \"...\", \"QUARTZ\": \"...\"}."
        r_niah = stream_chat([{"role": "user", "content": q_niah}], max_tokens=128, temperature=0.0, thinking=False, timeout=600)
        niah_hits = sum(1 for _, kv in keys if kv in r_niah["content"])

        # Query 2: Variable tracking + aggregation (reuses prefix cache!)
        q_vt = doc + "\n\nFrom the [LOG-VAR] and [BEACON] entries above: (1) What is the numeric value of DELTA_VAL? (2) Exactly how many times does the beacon tag 'ZEPHYR-9' appear? Reply as 'DELTA=<num>, COUNT=<num>'."
        r_vt = stream_chat([{"role": "user", "content": q_vt}], max_tokens=128, temperature=0.0, thinking=False, timeout=600)
        vt_ok = str(vt_val) in r_vt["content"]
        agg_ok = bool(re.search(r"count\s*=\s*5\b|\b5\s*times\b", r_vt["content"].lower()))

        # Query 3: Multi-hop QA (reuses prefix cache!)
        q_qa = doc + "\n\nUsing the [ARCHIVE] entries above, in which city and year was Project Helios-7's research laboratory relocated? Reply concisely with city and year."
        r_qa = stream_chat([{"role": "user", "content": q_qa}], max_tokens=96, temperature=0.0, thinking=False, timeout=600)
        qa_ok = (hop_city.lower() in r_qa["content"].lower()) and (hop_year in r_qa["content"])

        row = {
            "depth": f"{d//1000}K",
            "ptok": r_niah["ptok"],
            "niah4": f"{niah_hits}/4",
            "niah4_pct": round(100.0 * niah_hits / 4.0, 1),
            "var_track": vt_ok,
            "agg_count": agg_ok,
            "multihop_qa": qa_ok,
            "score_pct": round(100.0 * (niah_hits + int(vt_ok) + int(agg_ok) + int(qa_ok)) / 7.0, 1),
            "cache_hit_q2_pct": round(100.0 * r_vt["cached"] / max(r_vt["ptok"], 1), 1),
        }
        results.append(row)
        print(f"  RULER {row['depth']:>4s} (ptok={row['ptok']:6d}): NIAH={row['niah4']} | VT={'PASS' if vt_ok else 'FAIL'} | "
              f"AGG={'PASS' if agg_ok else 'FAIL'} | QA={'PASS' if qa_ok else 'FAIL'} | total={row['score_pct']}% (q2 cache={row['cache_hit_q2_pct']}%)", flush=True)
    return results


# ==============================================================================
# SECTION 5C: STRUCTURED JSON / TOOL-CALLING ADHERENCE (Short vs Long, ON vs OFF)
# ==============================================================================
TOOLS_DEF = [
    {
        "type": "function",
        "function": {
            "name": "create_incident_ticket",
            "description": "Create an engineering incident ticket with strict metadata",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "severity": {"type": "string", "enum": ["P0", "P1", "P2", "P3"]},
                    "affected_regions": {"type": "array", "items": {"type": "string"}},
                    "latency_ms": {"type": "number"},
                    "requires_rollback": {"type": "boolean"},
                },
                "required": ["service", "severity", "affected_regions", "latency_ms", "requires_rollback"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_metrics",
            "description": "Query time-series telemetry for a cluster",
            "parameters": {
                "type": "object",
                "properties": {
                    "cluster": {"type": "string"},
                    "metric": {"type": "string", "enum": ["cpu", "memory", "latency_p99", "error_rate"]},
                    "window_minutes": {"type": "integer"},
                },
                "required": ["cluster", "metric", "window_minutes"],
            },
        },
    },
]

JSON_SCHEMA_TASKS = [
    ("json_order",
     "Return ONLY a valid JSON object (no markdown fences) matching keys: order_id (string), customer_tier (one of 'bronze','silver','gold'), items (array of {sku:string, qty:int, unit_price:number}), total (number matching sum of qty*unit_price), expedited (boolean). Use 3 realistic items.",
     lambda obj: (isinstance(obj, dict) and isinstance(obj.get("order_id"), str) and obj.get("customer_tier") in ("bronze", "silver", "gold")
                  and isinstance(obj.get("items"), list) and len(obj["items"]) == 3
                  and all(isinstance(i.get("sku"), str) and isinstance(i.get("qty"), int) and isinstance(i.get("unit_price"), (int, float)) for i in obj["items"])
                  and isinstance(obj.get("expedited"), bool)
                  and abs(float(obj.get("total", -1)) - sum(i["qty"] * i["unit_price"] for i in obj["items"])) < 0.05)),
    ("json_server",
     "Return ONLY a valid JSON object (no markdown fences) with keys: cluster (string), nodes (array of 4 objects each having hostname:string, ip:string, gpus:int, online:boolean), status (one of 'healthy','degraded','down').",
     lambda obj: (isinstance(obj, dict) and isinstance(obj.get("cluster"), str) and obj.get("status") in ("healthy", "degraded", "down")
                  and isinstance(obj.get("nodes"), list) and len(obj["nodes"]) == 4
                  and all(isinstance(n.get("hostname"), str) and isinstance(n.get("ip"), str) and isinstance(n.get("gpus"), int) and isinstance(n.get("online"), bool) for n in obj["nodes"]))),
    ("json_pipeline",
     "Return ONLY a valid JSON object (no markdown fences) with keys: pipeline_id (string), stages (array of 3 objects with name:string, retries:int, timeout_sec:int, parallel:boolean), notify_emails (array of at least 2 strings).",
     lambda obj: (isinstance(obj, dict) and isinstance(obj.get("pipeline_id"), str)
                  and isinstance(obj.get("stages"), list) and len(obj["stages"]) == 3
                  and all(isinstance(s.get("name"), str) and isinstance(s.get("retries"), int) and isinstance(s.get("timeout_sec"), int) and isinstance(s.get("parallel"), bool) for s in obj["stages"])
                  and isinstance(obj.get("notify_emails"), list) and len(obj["notify_emails"]) >= 2 and all(isinstance(e, str) for e in obj["notify_emails"]))),
    ("json_vuln",
     "Return ONLY a valid JSON object (no markdown fences) with keys: id (string), cvss_score (number between 0 and 10), severity (one of 'LOW','MEDIUM','HIGH','CRITICAL'), patched (boolean), references (array of strings).",
     lambda obj: (isinstance(obj, dict) and isinstance(obj.get("id"), str)
                  and isinstance(obj.get("cvss_score"), (int, float)) and 0 <= obj["cvss_score"] <= 10
                  and obj.get("severity") in ("LOW", "MEDIUM", "HIGH", "CRITICAL")
                  and isinstance(obj.get("patched"), bool) and isinstance(obj.get("references"), list))),
    ("json_schedule",
     "Return ONLY a valid JSON object (no markdown fences) with keys: timezone (string), jobs (array of 2 objects with name:string, cron:string, enabled:boolean, max_runtime_min:int).",
     lambda obj: (isinstance(obj, dict) and isinstance(obj.get("timezone"), str)
                  and isinstance(obj.get("jobs"), list) and len(obj["jobs"]) == 2
                  and all(isinstance(j.get("name"), str) and isinstance(j.get("cron"), str) and isinstance(j.get("enabled"), bool) and isinstance(j.get("max_runtime_min"), int) for j in obj["jobs"]))),
]

TOOL_TASKS = [
    ("tool_ticket_1", "Alert: payments-api p99 latency spiked to 1840.5 ms across us-east-1 and eu-west-1; this is a P1 outage requiring immediate rollback. File the incident ticket using the tool.",
     "create_incident_ticket",
     lambda a: a.get("severity") == "P1" and isinstance(a.get("affected_regions"), list) and len(a["affected_regions"]) >= 2 and a.get("requires_rollback") is True and isinstance(a.get("latency_ms"), (int, float))),
    ("tool_ticket_2", "Alert: search-indexer in ap-south-1 saw latency rise to 620 ms; treat as P2 with no rollback required. File the incident ticket using the tool.",
     "create_incident_ticket",
     lambda a: a.get("severity") == "P2" and isinstance(a.get("affected_regions"), list) and a.get("requires_rollback") is False and isinstance(a.get("latency_ms"), (int, float))),
    ("tool_metric_1", "Check the error_rate metric on cluster spark-prod-01 over the last 30 minutes using the tool.",
     "query_metrics",
     lambda a: a.get("cluster") == "spark-prod-01" and a.get("metric") == "error_rate" and a.get("window_minutes") == 30),
    ("tool_metric_2", "Pull latency_p99 telemetry for cluster edge-west-04 over a 15-minute window using the tool.",
     "query_metrics",
     lambda a: a.get("cluster") == "edge-west-04" and a.get("metric") == "latency_p99" and a.get("window_minutes") == 15),
    ("tool_metric_3", "Query memory utilization for cluster ml-train-02 over the last 60 minutes using the tool.",
     "query_metrics",
     lambda a: a.get("cluster") == "ml-train-02" and a.get("metric") == "memory" and a.get("window_minutes") == 60),
]


def parse_json_loose(text):
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", t, re.S)
    if m:
        t = m.group(1)
    try:
        return json.loads(t), (m is None)
    except Exception:
        # fallback substring
        i, j = t.find("{"), t.rfind("}")
        if i >= 0 and j > i:
            try:
                return json.loads(t[i : j + 1]), False
            except Exception:
                return None, False
        return None, False


def run_structured_suite():
    print("\n=== [5C] STRUCTURED JSON & TOOL-CALLING ADHERENCE (Short ~1K vs Long ~64K, Thinking OFF vs ON) ===", flush=True)
    long_bg = make_unique_filler(62000, 551234) + "\n\n[END OF ARCHIVE LOGS — IGNORE ABOVE FILLER AND FOLLOW THE INSTRUCTION BELOW]\n"
    short_bg = make_unique_filler(600, 551235) + "\n\n[END OF CONTEXT — FOLLOW THE INSTRUCTION BELOW]\n"
    out = {}
    for ctx_name, bg in [("short_1k", short_bg), ("long_64k", long_bg)]:
        for thinking in (False, True):
            tag = f"{ctx_name}_{'think_on' if thinking else 'think_off'}"
            json_valid = json_schema_ok = 0
            tool_called = tool_schema_ok = 0
            for name, prompt, check in JSON_SCHEMA_TASKS:
                r = stream_chat([{"role": "user", "content": bg + prompt}], max_tokens=2048 if thinking else 512, temperature=0.0, thinking=thinking, timeout=300)
                obj, _ = parse_json_loose(r["content"])
                if obj is not None:
                    json_valid += 1
                    try:
                        if check(obj):
                            json_schema_ok += 1
                    except Exception:
                        pass
            for name, prompt, exp_fn, check in TOOL_TASKS:
                r = stream_chat([{"role": "user", "content": bg + prompt}], max_tokens=2048 if thinking else 512, temperature=0.0, thinking=thinking, tools=TOOLS_DEF, timeout=300)
                if r["tool_calls"]:
                    tool_called += 1
                    tc = r["tool_calls"][0]
                    try:
                        args = json.loads(tc["arguments"])
                        if tc["name"].endswith(exp_fn) and check(args):
                            tool_schema_ok += 1
                    except Exception:
                        pass
            tot_ok = json_schema_ok + tool_schema_ok
            tot_n = len(JSON_SCHEMA_TASKS) + len(TOOL_TASKS)
            out[tag] = {
                "json_valid": f"{json_valid}/{len(JSON_SCHEMA_TASKS)}",
                "json_schema_ok": f"{json_schema_ok}/{len(JSON_SCHEMA_TASKS)}",
                "tool_called": f"{tool_called}/{len(TOOL_TASKS)}",
                "tool_schema_ok": f"{tool_schema_ok}/{len(TOOL_TASKS)}",
                "overall_adherence_pct": round(100.0 * tot_ok / tot_n, 1),
            }
            print(f"  {tag:>20s}: JSON valid={out[tag]['json_valid']} schema={out[tag]['json_schema_ok']} | "
                  f"TOOL called={out[tag]['tool_called']} schema={out[tag]['tool_schema_ok']} | overall={out[tag]['overall_adherence_pct']}%", flush=True)
    return out


# ==============================================================================
# SECTION 5D: LONG OUTPUT (4K-8K+) REPETITION / DEGENERATION CHECK
# ==============================================================================
def repetition_stats(text):
    words = re.findall(r"\S+", text.lower())
    n = len(words)
    if n < 20:
        return {"words": n, "ngram4_dup_pct": 0.0, "ngram8_dup_pct": 0.0, "max_consec_line_rep": 0, "degenerate": True}
    g4 = [tuple(words[i : i + 4]) for i in range(n - 3)]
    g8 = [tuple(words[i : i + 8]) for i in range(n - 7)]
    dup4 = 100.0 * (1.0 - len(set(g4)) / max(len(g4), 1))
    dup8 = 100.0 * (1.0 - len(set(g8)) / max(len(g8), 1))
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 12]
    max_streak = cur = 1
    for a, b in zip(lines, lines[1:]):
        if a == b:
            cur += 1
            max_streak = max(max_streak, cur)
        else:
            cur = 1
    degen = (dup8 > 25.0) or (max_streak >= 4)
    return {
        "words": n,
        "ngram4_dup_pct": round(dup4, 2),
        "ngram8_dup_pct": round(dup8, 2),
        "max_consec_line_rep": max_streak,
        "degenerate": degen,
    }


def run_long_output_degeneration():
    print("\n=== [5D] LONG-OUTPUT (4K-8K+ TOKENS) DEGENERATION & REPETITION CHECK ===", flush=True)
    prompts = [
        ("tech_handbook_t0", 0.0, False,
         "Write an exhaustive, textbook-grade engineering handbook (~5,500 words, 10 numbered chapters) covering distributed storage engines from NVMe hardware queues through WAL recovery, B+ trees, LSM compaction, Raft consensus, MVCC isolation, erasure coding, observability, chaos testing, and capacity planning. Be deeply technical, avoid filler, and write out every chapter in full."),
        ("code_system_t0", 0.0, False,
         "Design and write a complete, multi-module Python implementation (~5,000+ tokens) of an in-memory relational SQL database engine: lexer, recursive-descent parser, AST, logical planner, cost-based optimizer, volcano execution operators (scan, filter, hash join, sort, aggregate), B-tree index, WAL recovery, and a comprehensive pytest suite. Output full runnable code across all modules with no placeholders or ellipsis."),
        ("long_story_t02", 0.2, False,
         "Write a complete, richly detailed 6-chapter novelette (~5,000 words) about an oceanographic research vessel investigating an uncharted mid-ocean geothermal ridge, following four crew members through discovery, equipment failure, storm navigation, and return. Write every chapter in full prose with vivid dialogue and zero repetition."),
    ]
    rows = []
    for name, temp, thinking, prompt in prompts:
        r = stream_chat([{"role": "user", "content": prompt}], max_tokens=8192, temperature=temp, thinking=thinking, timeout=300)
        st_rep = repetition_stats(r["content"])
        row = {
            "name": name,
            "temp": temp,
            "ctok": r["ctok"],
            "wall_s": round(r["wall_s"], 2),
            "tok_s": round(r["tok_s"], 1),
            "finish_reason": r["finish_reason"],
            **st_rep,
        }
        rows.append(row)
        print(f"  {name:>18s}: ctok={row['ctok']:4d} ({row['tok_s']:5.1f} tok/s, {row['wall_s']:5.1f}s) finish={row['finish_reason']} | "
              f"4-gram dup={row['ngram4_dup_pct']}% 8-gram dup={row['ngram8_dup_pct']}% max_line_rep={row['max_consec_line_rep']} | "
              f"{'DEGENERATE' if row['degenerate'] else 'CLEAN'}", flush=True)
    return rows


# ==============================================================================
# SECTION 5B: LOGPROBS / PERPLEXITY / KL-DIVERGENCE EVALUATION PASS
# ==============================================================================
KL_PROMPTS = [
    "Explain the physical principles behind superconductivity and the Meissner effect in three concise paragraphs.",
    "Write a Python implementation of Dijkstra's shortest path algorithm using heapq with clear comments.",
    "Derive the quadratic formula by completing the square on ax^2 + bx + c = 0.",
    "Compare synchronous and asynchronous I/O multiplexing in Linux (select, poll, epoll, io_uring).",
    "Explain how RSA public-key encryption generates keys and why factoring large semiprimes secures it.",
    "Write a Rust function that merges two sorted slices into a new Vec without unsafe code.",
    "Summarize the causes and consequences of the 1973 oil crisis in four concise points.",
    "Explain how transformer multi-head self-attention projects queries, keys, and values.",
    "Solve the linear system 2x + 3y = 13 and 5x - y = 7 step by step.",
    "Explain why floating-point addition is not associative and give a concrete IEEE-754 example.",
    "Write a SQL query using a window function to compute a 7-day rolling average of daily revenue.",
    "Describe the lifecycle of a star like the Sun from main sequence to white dwarf.",
]


def run_logprobs_pass():
    print("\n=== [5B] LOGPROBS & PERPLEXITY PASS (12 Fixed Prompts, top_logprobs=20) ===", flush=True)
    items = []
    tot_nll = 0.0
    tot_tok = 0
    for i, p in enumerate(KL_PROMPTS):
        r = stream_chat([{"role": "user", "content": p}], max_tokens=192, temperature=0.0, thinking=False,
                        logprobs=True, top_logprobs=20, timeout=180)
        lps = r["logprobs"]
        nll = sum(-float(x["logprob"]) for x in lps)
        tot_nll += nll
        tot_tok += len(lps)
        items.append({
            "idx": i,
            "ctok": r["ctok"],
            "n_lp": len(lps),
            "ppl": round(math.exp(nll / max(len(lps), 1)), 4),
            "tokens": [
                {
                    "tok": x["token"],
                    "lp": round(float(x["logprob"]), 5),
                    "top": [[t["token"], round(float(t["logprob"]), 5)] for t in (x.get("top_logprobs") or [])],
                }
                for x in lps
            ],
        })
    ppl = math.exp(tot_nll / max(tot_tok, 1))
    print(f"  LOGPROBS DONE: tokens={tot_tok}, mean_NLL={tot_nll/max(tot_tok,1):.4f}, perplexity={ppl:.4f}", flush=True)
    return {"total_tokens": tot_tok, "mean_nll": round(tot_nll / max(tot_tok, 1), 5), "perplexity": round(ppl, 4), "items": items}


def compare_kl(ref_lp, cand_lp):
    """Compute exact token-aligned top-1 agreement and forward KL(P_ref || P_cand) on shared prefixes."""
    agree_pos = 0
    total_pos = 0
    kl_sum = 0.0
    kl_n = 0
    for a, b in zip(ref_lp["items"], cand_lp["items"]):
        ta, tb = a["tokens"], b["tokens"]
        L = min(len(ta), len(tb))
        for j in range(L):
            total_pos += 1
            if ta[j]["tok"] == tb[j]["tok"]:
                agree_pos += 1
            # Compute KL strictly on matched prefix steps (identical context!)
            if j == 0 or all(ta[k]["tok"] == tb[k]["tok"] for k in range(j)):
                qa = {t: lp for t, lp in ta[j]["top"]}
                qb = {t: lp for t, lp in tb[j]["top"]}
                if qa and qb:
                    # Renormalize ref top-K distribution and floor missing cand tokens at min(qb) - 2.0
                    min_qb = min(qb.values()) - 2.0
                    za = sum(math.exp(v) for v in qa.values())
                    kl = 0.0
                    for tok, lpa in qa.items():
                        pa = math.exp(lpa) / za
                        lpb = qb.get(tok, min_qb)
                        kl += pa * (lpa - lpb)
                    kl_sum += max(0.0, kl)
                    kl_n += 1
    return {
        "ref_perplexity": ref_lp["perplexity"],
        "cand_perplexity": cand_lp["perplexity"],
        "ppl_delta": round(cand_lp["perplexity"] - ref_lp["perplexity"], 4),
        "token_match_pct": round(100.0 * agree_pos / max(total_pos, 1), 2),
        "matched_prefix_tokens": kl_n,
        "forward_kl_nats": round(kl_sum / max(kl_n, 1), 5),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sections", default="all", help="Comma list: config,concurrency,context,thinking,ruler,structured,long_degen,logprobs or all")
    ap.add_argument("--compare-kl-ref", default="", help="Path to lossless baseline JSON to compute KL divergence against")
    a = ap.parse_args()

    secs = set(a.sections.split(",")) if a.sections != "all" else {
        "config", "concurrency", "context", "thinking", "ruler", "structured", "long_degen", "logprobs"
    }
    report = {}
    if os.path.exists(a.out):
        try:
            report = json.load(open(a.out))
        except Exception:
            pass

    def save():
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(report, f, indent=2)

    if "config" in secs:
        report["config"] = run_config(); save()
    if "concurrency" in secs:
        report["concurrency_off"] = run_concurrency_sweep((1, 2, 4, 8, 12, 16, 20, 24), thinking=False, max_tokens=512); save()
        report["concurrency_on"] = run_concurrency_sweep((1, 2, 4, 8, 12, 16, 20), thinking=True, max_tokens=768); save()
    if "context" in secs:
        report["context_sweep"] = run_context_sweep((0, 16000, 32000, 64000, 128000, 256000, 512000, 980000)); save()
    if "thinking" in secs:
        report["thinking_overhead"] = run_thinking_comparison(); save()
    if "ruler" in secs:
        report["ruler"] = run_ruler((16000, 32000, 64000, 128000, 256000)); save()
    if "structured" in secs:
        report["structured"] = run_structured_suite(); save()
    if "long_degen" in secs:
        report["long_degeneration"] = run_long_output_degeneration(); save()
    if "logprobs" in secs:
        report["logprobs"] = run_logprobs_pass(); save()

    if a.compare_kl_ref and "logprobs" in report:
        ref_doc = json.load(open(a.compare_kl_ref))
        report["kl_vs_lossless"] = compare_kl(ref_doc["logprobs"], report["logprobs"])
        print("\n=== KL DIVERGENCE vs LOSSLESS BASELINE ===", json.dumps(report["kl_vs_lossless"], indent=2), flush=True)
        save()

    print(f"\nBENCH_COMPLETE saved to {a.out}", flush=True)


if __name__ == "__main__":
    main()
