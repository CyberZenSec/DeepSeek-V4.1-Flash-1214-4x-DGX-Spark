#!/usr/bin/env python3
"""Measure cold prompts, warm continuations, or file edits with or without a prediction.

Run on rank 0 with no other traffic. Records timings and hashes, never credentials or response text.
Use the same seed across fresh engines for cold comparisons. Use fresh seeds for
multi-turn timing to avoid stale saved frontend histories matching a later turn.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import threading
import time
import urllib.request


def metrics(url):
    with urllib.request.urlopen(url + "/metrics", timeout=5) as r:
        return {k: int(float(v)) for k, v in (line.split() for line in r.read().decode().splitlines()
                if line.startswith(("tensorfold:requests_running ", "tensorfold:requests_waiting ",
                                    "tensorfold:request_success_total ")))}


def submit(args, headers, messages, barrier, prediction=None):
    body = dict(model=args.model, messages=messages, temperature=0, max_tokens=args.tokens,
                stream=True, stream_options={"include_usage": True}, chat_template_kwargs={"thinking": False})
    if prediction is not None:
        body["prediction"] = {"type": "content", "content": prediction}
    if args.logprobs:
        body.update(logprobs=True, top_logprobs=3)
    req = urllib.request.Request(args.url + "/v1/chat/completions", json.dumps(body).encode(), headers)
    barrier.wait(timeout=10)
    start = time.perf_counter()
    first, usage, parts, scores = None, None, [], []
    with urllib.request.urlopen(req, timeout=180) as r:
        for line in r:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                break
            data = json.loads(line[5:])
            usage = data.get("usage") or usage
            for c in data.get("choices", []):
                scores.extend((c.get("logprobs") or {}).get("content") or [])
                s = c.get("delta", {}).get("content")
                if s:
                    first = first or time.perf_counter()
                    parts.append(s)
    end = time.perf_counter()
    if not usage or not first:
        raise RuntimeError("Incomplete stream")
    text = "".join(parts)
    extra = {}
    if args.logprobs:
        if len(scores) != usage["completion_tokens"]:
            raise RuntimeError(f"Logprobs missing for some tokens ({len(scores)})")
        extra["scores"] = hashlib.sha256(json.dumps(scores, sort_keys=True).encode()).hexdigest()
    return text, dict(**extra, prompt=usage["prompt_tokens"], cached=usage["prompt_tokens_details"]["cached_tokens"],
                      output=usage["completion_tokens"], digest=hashlib.sha256(text.encode()).hexdigest(),
                      first_ms=round(1000*(first-start), 2), total_ms=round(1000*(end-start), 2))


def prompt(seed, length, index):
    label = f"{seed}-{length}-{index}"
    rng = random.Random(label)
    words = "blue red green white gold map river park sun moon land north south road rail city".split()
    body = " ".join(rng.choices(words, k=length))
    return [{"role": "user", "content": f"{label} Archive notes: {body}\n"
             f"Write a Python function to count the {words[index % len(words)]} words. Include tests."}]


def edit_prompt(seed, length, index):
    label = f"{seed}-{length}-{index}"
    rng = random.Random(label)
    lines = [f"# Build {label}", "TIMEOUT = 30", "ROUTES = {"]
    for port in rng.sample(range(1024, 65535), length):
        lines.append(f'    "node_{rng.randrange(100000, 1000000)}": {port},')
    source = "\n".join(lines + ["}"])
    task = "Change TIMEOUT from 30 to 45. Return the entire Python file verbatim except for this one edit. No Markdown or explanation."
    return [{"role": "user", "content": task + "\n\n" + source}], source, source.replace("TIMEOUT = 30", "TIMEOUT = 45")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8888")
    ap.add_argument("--model", default=os.getenv("DSGB10_MODEL", "DeepSeek-V4.1-Flash-1214"))
    ap.add_argument("--key-file", default=os.getenv("DSGB10_KEY_FILE", "~/api-key"))
    ap.add_argument("--sizes", default="680,1400,1900")
    ap.add_argument("--clients", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=48)
    ap.add_argument("--seed", type=int, default=1214)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--logprobs", action="store_true")
    ap.add_argument("--serial", action="store_true", help="send the same set one by one for parity checks")
    ap.add_argument("--edit", action="store_true", help="rewrite Python routing tables (--sizes in rows)")
    ap.add_argument("--no-prediction", action="store_true", help="omit prediction from --edit or --mixed requests")
    ap.add_argument("--mixed", action="store_true", help="pair one edit with a regular prompt (--clients 2)")
    ap.add_argument("--recall", action="store_true", help="check retrieval of a distinct ticket number per prompt")
    ap.add_argument("--warm", type=int, default=0, help="words in a follow-up turn per request")
    args = ap.parse_args()
    if min(args.clients, args.rounds, args.tokens) <= 0 or args.warm < 0:
        ap.error("clients, rounds and tokens must be positive and warm must be non-negative")
    sizes = [int(n) for n in args.sizes.split(",")]
    if min(sizes) < 1 or ((args.edit or args.mixed) and max(sizes) > 64511):
        ap.error("sizes must be positive and edits can have up to 64511 rows")
    if args.mixed:
        if args.clients != 2 or args.edit:
            ap.error("Use --mixed with --clients 2 in place of --edit")
        args.edit = True
    if args.no_prediction and not args.edit:
        ap.error("--no-prediction requires --edit or --mixed")
    if args.edit and (args.recall or args.warm):
        ap.error("Use --edit by itself")
    if args.recall and args.warm:
        ap.error("Use --recall for cold bursts only")
    key = Path(args.key_file).expanduser().read_text().strip()
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
    workers = 1 if args.serial else args.clients
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for trial in range(args.rounds):
            for size in sizes:
                if args.edit:
                    edits = [edit_prompt(args.seed+trial, size, i) for i in range(args.clients)]
                    if args.mixed:
                        edits[1] = (prompt(args.seed+trial, 380, 1), None, None)
                    messages, predictions, expected = zip(*edits)
                    if args.no_prediction:
                        predictions = [None] * args.clients
                else:
                    messages = [prompt(args.seed+trial, size, i) for i in range(args.clients)]
                    predictions = [None] * args.clients
                    expected = []
                if args.recall:
                    for i, m in enumerate(messages):
                        words = m[0]["content"].split("Write a Python")[0].split()
                        ticket = str(random.Random(size*31+i+trial).randrange(10000000, 99999999))
                        expected.append(ticket)
                        words.insert(6+i*(size//args.clients), f"The only ticket number is {ticket}.")
                        m[0]["content"] = " ".join(words) + "\nReturn only the ticket number."
                for turn in range(2 if args.warm else 1):
                    before = metrics(args.url)
                    if before["tensorfold:requests_running"] or before["tensorfold:requests_waiting"]:
                        raise RuntimeError("Endpoint busy")
                    barrier = threading.Barrier(workers)
                    jobs = [pool.submit(submit, args, headers, m, barrier, pred)
                            for m, pred in zip(messages, predictions)]
                    results = [j.result() for j in jobs]
                    if args.recall and [text.strip() for text, _ in results] != expected:
                        raise RuntimeError("Incorrect ticket number")
                    if args.edit:
                        for (text, row), target in zip(results, expected):
                            if target is None:
                                continue
                            row["correct"] = text.rstrip() == target
                            row["prefix"] = target.startswith(text.rstrip())
                    after = metrics(args.url)
                    rows = [r for _, r in results]
                    clean = (after["tensorfold:request_success_total"] - before["tensorfold:request_success_total"]
                             == args.clients and not after["tensorfold:requests_running"]
                             and not after["tensorfold:requests_waiting"])
                    if any((r["cached"] > 0) != bool(turn) for r in rows):
                        clean = False
                    size_field = {"rows" if args.edit else "words": size}
                    print(json.dumps(dict(seed=args.seed+trial, **size_field, clients=workers, turn=turn,
                                          clean=clean, mean_first_ms=round(statistics.mean(r["first_ms"] for r in rows), 2),
                                          last_ms=max(r["total_ms"] for r in rows), requests=rows)), flush=True)
                    if args.warm and not turn:
                        for i, (answer, _) in enumerate(results):
                            messages[i].append({"role": "assistant", "content": answer})
                            messages[i].extend(prompt(100000+args.seed+trial, args.warm, i))


if __name__ == "__main__":
    main()
