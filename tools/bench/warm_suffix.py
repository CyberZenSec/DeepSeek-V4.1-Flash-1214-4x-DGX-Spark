#!/usr/bin/env python3
"""Measure first-token latency when only the last question in a large user message changes.

Use a different four-digit --run per pass so a previous saved session cannot
supply the entire prompt. Everything after the run identifier is deterministic.
"""
import argparse
import json
import os
from pathlib import Path
import random
import threading
import time

from prefill_burst import metrics, submit


def document(lines, kind):
    rng = random.Random(123456)
    if kind == "code":
        return "".join(f'ports["node_{i:06d}"] = {rng.randrange(1024, 65536)}\n' for i in range(lines))
    words = "blue red green white gold map river park sun moon land north south road rail city".split()
    return " ".join(rng.choices(words, k=lines * 14))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8888")
    ap.add_argument("--key-file", default=os.getenv("DSGB10_KEY_FILE", "~/api-key"))
    ap.add_argument("--model", default=os.getenv("DSGB10_MODEL", "DeepSeek-V4.1-Flash-1214"))
    ap.add_argument("--run", type=int, required=True)
    ap.add_argument("--lines", default="4096,12288")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--logprobs", action="store_true", help="hash top-three log probabilities for parity checks")
    ap.add_argument("--kinds", default="code,prose")
    args = ap.parse_args()
    if not 1000 <= args.run <= 9999 or not 1 <= args.rounds <= 20:
        ap.error("use a four-digit run number and 1 to 20 rounds")
    kinds = args.kinds.split(",")
    sizes = list(map(int, args.lines.split(",")))
    if not set(kinds) <= {"code", "prose"} or min(sizes) <= 0:
        ap.error("use code or prose and positive sizes")
    # The six-digit ticket is two tokens. Stop before the unscored EOS in parity runs.
    args.tokens = 2 if args.logprobs else 12
    key = Path(args.key_file).expanduser().read_text().strip()
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
    for lines in sizes:
        for kind in kinds:
            prefix = f"Document {args.run}-{lines}-{kind}\n" + document(lines, kind) + "\nEnd of file.\n"
            for trial in range(args.rounds + 1):
                ticket = str(735810 + trial)
                task = f"{chr(65+trial)}. Return only the following ticket number, with no explanation: {ticket}"
                msg = [{"role": "user", "content": prefix + task}]
                for retry in range(4):
                    while True:
                        before = metrics(args.url)
                        if not before["tensorfold:requests_running"] and not before["tensorfold:requests_waiting"]:
                            break
                        time.sleep(1)
                    answer, row = submit(args, headers, msg, threading.Barrier(1))
                    after = metrics(args.url)
                    if (after["tensorfold:request_success_total"] == before["tensorfold:request_success_total"] + 1
                            and not after["tensorfold:requests_running"] and not after["tensorfold:requests_waiting"]):
                        break
                else:
                    raise RuntimeError("Endpoint busy")
                if bool(row["cached"]) != bool(trial):
                    raise RuntimeError("Unexpected cache state. Use a fresh run ID on an idle endpoint.")
                if answer.strip() != ticket:
                    raise RuntimeError("Incorrect retrieval")
                print(json.dumps(dict(run=args.run, kind=kind, lines=lines, trial=trial, retries=retry, **row)), flush=True)


if __name__ == "__main__":
    main()
