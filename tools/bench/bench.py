#!/usr/bin/env python3
"""Quick checks using the same prompts as refresh.py. Streams an OpenAI-compatible /v1/chat/completions.

  bench.py URL c1 [RUNS]        one user: RUNS chat + RUNS code requests (default 9), medians
  bench.py URL distinct N       N users at once, a different coding prompt each (N <= 16)
  bench.py URL copies N         N users at once, 3 prompts repeated

512 output tokens per request, temperature 0, thinking off. Each prompt gets a random prefix so
the prefix cache cannot help. The API key is read from $DSGB10_KEY, or from the file named by
$DSGB10_KEY_FILE. Run it with no other traffic on the endpoint. Chat medians of one build
swing by about +-3 tok/s between runs, so compare builds with many runs.
"""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import argparse
import json
import os
import random
import statistics
import time
import urllib.request

CHAT = ["Explain how a refrigerator works, in plain language, with a few paragraphs.",
        "Write a short story about a lighthouse keeper who finds a message in a bottle.",
        "Compare the Roman and Han empires: government, economy, military, legacy."]
CODE = ["Write a Python LRU cache class with get/put, type hints, docstrings and unit tests.",
        "Write a Rust function that parses a CSV line with quoted fields, plus tests.",
        "Implement Dijkstra's algorithm in TypeScript with a binary heap, with comments.",
        "Write a Go HTTP server with graceful shutdown, a /health route and middleware for request logging.",
        "Implement a thread-safe bounded blocking queue in Java with put/take and timeouts.",
        "Write a C function that reverses a singly linked list in place, plus a small test harness.",
        "Write a SQL schema for a library system (books, members, loans) with indexes and three example queries.",
        "Implement a trie in C++ with insert, search, prefix count and delete.",
        "Write a bash script that rotates log files older than 7 days and compresses them with gzip.",
        "Write a React component in TSX for a paginated, sortable table with a search box.",
        "Implement the A* pathfinding algorithm in Python on a 2D grid with obstacles.",
        "Write a Kotlin data class and repository for a todo app using coroutines and Flow.",
        "Implement a token-bucket rate limiter in Rust that is safe across threads.",
        "Write a Python asyncio web scraper that fetches 50 URLs with a concurrency limit of 5 and retries.",
        "Implement a Swift struct for a matrix with addition, multiplication and transpose, plus tests.",
        "Write a Haskell function for run-length encoding and decoding of strings with QuickCheck properties."]


def request(prompt, max_tokens=512, *, url, model, key):
    body = {"model": model, "messages": [{"role": "user", "content": f"[{random.random():.8f}] " + prompt}],
            "max_tokens": max_tokens, "temperature": 0.0, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"thinking": False}}
    head = {"Content-Type": "application/json"}
    if key:
        head["Authorization"] = "Bearer " + key
    r = urllib.request.Request(url, json.dumps(body).encode(), head)
    t0 = time.monotonic()
    first = usage = None
    with urllib.request.urlopen(r, timeout=900) as resp:
        for line in resp:
            line = line.strip()
            if not line.startswith(b"data:") or line.endswith(b"[DONE]"):
                continue
            d = json.loads(line[5:])
            usage = d.get("usage") or usage
            for c in d.get("choices", []):
                if c.get("delta", {}).get("content") or c.get("delta", {}).get("reasoning_content"):
                    first = first or time.monotonic()
    t1 = time.monotonic()
    if first is None or not usage:
        raise RuntimeError("Incomplete stream or missing token usage")
    toks = usage["completion_tokens"]
    return toks, (toks - 1) / max(1e-6, t1 - first)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("url")
    parser.add_argument("mode", choices=["c1", "copies", "distinct"])
    parser.add_argument("count", nargs="?", default=9, type=int)
    args = parser.parse_args()
    if args.count < 1 or (args.mode == "distinct" and args.count > len(CODE)):
        parser.error("Use a positive count and at most 16 distinct clients")
    key_file = os.environ.get("DSGB10_KEY_FILE")
    key = os.environ.get("DSGB10_KEY") or (Path(key_file).expanduser().read_text().strip() if key_file else "")
    model = os.environ.get("DSGB10_MODEL", "DeepSeek-V4.1-Flash-1214")
    req = partial(request, url=args.url, model=model, key=key)
    req("hi", 8)
    if args.mode == "c1":
        for kind, prompts in (("chat", CHAT), ("code", CODE[:3])):
            v = [round(req(prompts[i % 3])[1], 1) for i in range(args.count)]
            print(f"{kind} 1 user: median {statistics.median(v):.1f} tok/s  {v}", flush=True)
    else:
        prompts = CODE if args.mode == "distinct" else CODE[:3]
        with ThreadPoolExecutor(args.count) as pool:
            t0 = time.monotonic()
            res = list(pool.map(req, (prompts[i % len(prompts)] for i in range(args.count))))
            wall = time.monotonic() - t0
        tokens = sum(n for n, _ in res)
        print(f"{args.mode} {args.count} users: {tokens / wall:.1f} tok/s total  ({tokens} tokens in {wall:.1f} s)", flush=True)
