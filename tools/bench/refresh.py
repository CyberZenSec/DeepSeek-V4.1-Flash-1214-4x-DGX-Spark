#!/usr/bin/env python3
"""Record one profile on an idle ring. Run once per profile with a fresh seed."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import json
import os
from pathlib import Path
import threading
import time

from bench import CHAT, CODE
from prefill_burst import edit_prompt, metrics, submit
from warm_suffix import document


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--profile', required=True, choices=['balanced', 'lossless'])
    ap.add_argument('--seed', required=True, type=int)
    ap.add_argument('--model', default=os.getenv('DSGB10_MODEL', 'DeepSeek-V4.1-Flash-1214'))
    ap.add_argument('--url', default='http://127.0.0.1:8888')
    ap.add_argument('--key-file', default=os.getenv('DSGB10_KEY_FILE', '~/api-key'))
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    args.logprobs = False
    key = Path(args.key_file).expanduser().read_text().strip()
    headers = {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key}
    result = dict(profile=args.profile, model=args.model, seed=args.seed,
                  start_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  temperature=0, thinking=False, runs=[])
    args.out.touch(exist_ok=False)

    def burst(kind, prompts, limit, expected=None, warm=False):
        args.tokens = limit
        count = len(prompts)
        barrier = threading.Barrier(count)
        with ThreadPoolExecutor(count) as pool:
            deadline = time.monotonic() + 600
            while True:
                before = metrics(args.url)
                if not any(before['tensorfold:requests_' + k] for k in ('running', 'waiting')):
                    break
                if time.monotonic() > deadline:
                    raise RuntimeError('Ring busy')
                time.sleep(2)
            jobs = [pool.submit(submit, args, headers, [{'role': 'user', 'content': p}], barrier)
                    for p in prompts]
            replies, rows = zip(*(j.result() for j in jobs))
        after = metrics(args.url)
        if (after['tensorfold:request_success_total'] - before['tensorfold:request_success_total'] != count
                or any(after['tensorfold:requests_' + k] for k in ('running', 'waiting'))
                or any(bool(r['cached']) != warm for r in rows)):
            raise RuntimeError(f'{kind}: contaminated burst or unexpected cache state')
        if expected and [s.strip() for s in replies] != expected:
            raise RuntimeError(f'{kind}: output mismatch')
        entry = dict(kind=kind, clients=count, limit=limit, requests=rows)
        result['runs'].append(entry)
        args.out.write_text(json.dumps(result, indent=2)+'\n')
        print(kind, count, rows[0]['prompt'], rows[0]['first_ms'], flush=True)

    burst('warmup', [f'{args.seed} Say hello'], 8)
    for kind, prompts in [('chat', CHAT), ('code', CODE[:3])]:
        for i in range(9):
            burst(kind, [f'[{args.seed}-{kind}-{i}] '+prompts[i % 3]], 512)
    for n in [2, 4, 8, 16, 32, 64]:
        burst('copies', [f'[{args.seed}-{n}-{i}] '+CODE[i % 3] for i in range(n)], 512)
    burst('distinct', [f'[{args.seed}-d-{i}] '+p for i, p in enumerate(CODE)], 512)
    for n in [32, 64]:
        for i in range(3):
            edits = [edit_prompt(args.seed+i, n, j) for j in range(2)]
            burst(f'edit{n}', [e[0][0]['content'] for e in edits], 850, [e[2] for e in edits])
    for k in [16, 32, 64, 128, 256, 512, 735]:
        text = f'{args.seed} {k}K\n'+document(k*1024//14, 'prose')+'\n'
        for turn in range(4):
            ticket = str(817316+turn)
            prompt = text+f'{chr(65+turn)}. Return only the following ticket number, with no explanation: {ticket}'
            burst('warm' if turn else 'cold', [prompt], 2, [ticket], bool(turn))
    result['finish_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    args.out.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
