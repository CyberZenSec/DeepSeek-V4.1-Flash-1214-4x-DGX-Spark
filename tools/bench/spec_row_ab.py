#!/usr/bin/env python3
"""Run one arm of a solo --spec-row-ms A/B/B/A on rank 0.

Prime each context in every pass. Keep the model, prompts, sampling,
and flags fixed except for the last --spec-row-ms. Each block primes one
common prefix. Only decode after the first streamed content is timed.
No generated text, credentials or unrelated request details are saved.
Redirect each run to JSONL and use --compare A1.jsonl B1.jsonl B2.jsonl A2.jsonl
to check the matched cases, throughput and paired prompt uncertainty.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import threading
import time

from prefill_burst import metrics, submit

TASKS = (
    ("prose", "Write a 600-word explanation of why clocks on different computers drift. Give practical examples."),
    ("code", "Implement a bounded LRU cache in Python with TTL expiry, injectable monotonic time, and six unit tests. Include all code."),
    ("math", "Explain the birthday paradox with a step-by-step derivation and estimates for groups of 12, 23, 35, 50, and 75 people. Include a Python simulation."),
    ("review", "Write a detailed engineering review of a job queue with at-least-once delivery, focusing on lost acknowledgments and retry storms. Provide a migration plan."),
    ("json", "Return only a JSON array of 24 distinct fictional hiking routes with name, terrain, difficulty, region, distance_km and a one-sentence description each."),
    ("sql", "Design a PostgreSQL schema and report query for a bicycle repair shop. Include sample data, realistic time-series reports and indexes. Explain your choices."),
)


def read_steps(log, offset, prompt):
    # Only associate unambiguous solo requests with the client's measurement.
    for _ in range(30):
        with log.open("rb") as f:
            f.seek(offset)
            text = f.read().decode(errors="replace")
        sessions = re.findall(r"serve: req (\d+) session \w+: prompt (\d+),", text)
        if sessions:
            break
        time.sleep(.02)
    if len(sessions) != 1 or int(sessions[0][1]) != prompt or "serve: batch of " in text:
        return None
    match = re.search(rf"serve: req {sessions[0][0]} drafts: (\d+) verify steps, ([\d.]+) drafts verified and ([\d.]+) accepted per step, .*?GPU ms by rows:(.*)", text)
    if not match:
        return None
    gpu = re.findall(r"(\d+): ([\d.]+) \((\d+)\)", match[4])
    return dict(steps=int(match[1]), verified=float(match[2]), accepted=float(match[3]),
                gpu=[[int(i), float(ms), int(n)] for i, ms, n in gpu])


def measure(args, headers, content, prime):
    for attempt in range(4):
        deadline = time.monotonic() + 1800
        while True:
            before = metrics(args.url)
            if not (before["tensorfold:requests_running"] or before["tensorfold:requests_waiting"]):
                break
            if time.monotonic() > deadline:
                raise RuntimeError("Endpoint busy")
            time.sleep(1)
        offset = args.log.stat().st_size
        _, row = submit(args, headers, [{"role": "user", "content": content}], threading.Barrier(1))
        stats = {} if prime else read_steps(args.log, offset, row["prompt"])
        after = metrics(args.url)
        if (stats is not None and not after["tensorfold:requests_running"] and not after["tensorfold:requests_waiting"]
                and after["tensorfold:request_success_total"] - before["tensorfold:request_success_total"] == 1):
            return dict(row, **stats, retries=attempt)
        time.sleep(.5)
    raise RuntimeError("Unable to isolate a single request")


def compare(paths):
    """Compare matched requests using pooled decode times, without rounding per-request rates."""
    arms = []
    for path in paths:
        data = [json.loads(line) for line in path.read_text().splitlines()]
        arm = {(r["size"], r["task"]): r for r in data}
        if not arm or len(arm) != len(data) or len({r["table"] for r in data}) != 1:
            raise ValueError(f"Empty, duplicate or mixed arm in {path}")
        arms.append(arm)
    a, b, repeat, c = arms
    if not a.keys() == b.keys() == repeat.keys() == c.keys():
        raise ValueError("Mismatched workloads")
    for k in a:
        if len({(d[k]["binary"], d[k]["prompt"], d[k]["seed"], d[k]["output"]) for d in arms}) != 1:
            raise ValueError(f"Unmatched binary, seed or token count for {k}")
        if (a[k]["table"] != c[k]["table"] or b[k]["table"] != repeat[k]["table"]
                or a[k]["table"] == b[k]["table"]):
            raise ValueError("Expected A/B/B/A table order")

    def delta(keys):
        first, trial, second, last = [sum(d[k]["decode_ms"] for k in keys) for d in arms]
        return 100 * ((first + last) / (trial + second) - 1)

    groups = {str(n): [k for k in a if k[0] == n] for n in sorted({k[0] for k in a})}
    groups["long"] = [k for k in a if k[0] >= 32768]
    for label, keys in groups.items():
        if not keys:
            continue
        same = [k for k in keys if len({d[k]["digest"] for d in arms}) == 1]
        tokens = sum(a[k]["output"] - 1 for k in keys)
        rates = [round(1000 * tokens / sum(d[k]["decode_ms"] for k in keys), 3) for d in arms]
        rng = random.Random(9021)
        draws = sorted(delta(rng.choices(keys, k=len(keys))) for _ in range(10000))
        # On a restart the frontend can recover a different prefix. Repeat
        # the comparison on the last two passes with matching cache and text.
        strict = [k for k in keys if repeat[k]["cached"] == c[k]["cached"]
                  and repeat[k]["digest"] == c[k]["digest"]]
        strict_pct = None
        if strict:
            strict_pct = round(100 * (sum(c[k]["decode_ms"] for k in strict)
                                      / sum(repeat[k]["decode_ms"] for k in strict) - 1), 3)
        print(json.dumps(dict(size=label, cases=len(keys), tok_s=rates, change_pct=round(delta(keys), 3),
                              paired_interval_pct=[round(draws[i], 2) for i in (249, 9749)],
                              cache_text_matches=len(strict), final_pair_matched_pct=strict_pct,
                              identical=len(same), identical_only_pct=round(delta(same), 3) if same else None)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8888")
    ap.add_argument("--key-file", default=os.getenv("DSGB10_KEY_FILE", "~/api-key"))
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--sizes", default="1024,32768,53248,98304")
    ap.add_argument("--tokens", type=int, default=224)
    ap.add_argument("--seed", type=int, default=93297)
    ap.add_argument("--service", type=Path, default=Path.home() / "dsgb10/service")
    ap.add_argument("--compare", nargs=4, type=Path, metavar=("A1", "B1", "B2", "A2"))
    args = ap.parse_args()
    if args.compare:
        return compare(args.compare)
    if args.tokens < 2:
        ap.error("Decode timing needs at least two tokens")
    args.logprobs = False
    args.log = args.service / "logs/rank.0.log"
    settings = (args.service / "run/settings").read_text()
    table = re.findall(r"--spec-row-ms ([\d.,]+)", settings)[-1]
    binary = hashlib.sha256((args.service / "bin/dsgb10_rank").read_bytes()).hexdigest()
    key = Path(args.key_file).expanduser().read_text().strip()
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
    limit = args.tokens
    for size in map(int, args.sizes.split(",")):
        rng = random.Random(args.seed + size)
        words = "blue red green white gold map river park sun moon land north south road rail city".split()
        prefix = (f"Archive {args.seed}-{size}. Ignore the following archive when answering the final question.\n"
                  + " ".join(rng.choices(words, k=size)) + "\nEnd of archive.\n")
        args.tokens = 8
        measure(args, headers, prefix + "Say hello.", True)
        args.tokens = limit
        for task, question in TASKS:
            row = measure(args, headers, prefix + question, False)
            if row["output"] != limit:
                raise RuntimeError(f"{task} ended early after {row['output']} tokens")
            row["decode_ms"] = round(row["total_ms"] - row["first_ms"], 2)
            print(json.dumps(dict(size=size, task=task, seed=args.seed, table=table, binary=binary, **row)), flush=True)


if __name__ == "__main__":
    main()
