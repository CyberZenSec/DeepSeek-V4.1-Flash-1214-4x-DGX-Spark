#!/usr/bin/env python3
"""Run the 164 HumanEval tasks with thinking off. Requires Linux, bwrap and prlimit."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import time
import urllib.request

from prefill_burst import metrics


def grade(problem, answer):
    block = re.search(r"```(?:python)?\s*\n(.*?)```", answer, re.S)
    code = block[1] if block else answer
    signature = f"def {problem['entry_point']}("
    prompt = problem['prompt']
    if signature in code:
        prompt = prompt.partition(signature)[0]
    script = f"{prompt}{code}\n\n{problem['test']}\ncheck({problem['entry_point']})\n"
    command = [
        'bwrap', '--unshare-all', '--new-session', '--die-with-parent', '--clearenv',
        '--ro-bind', '/usr', '/usr', '--symlink', 'usr/lib', '/lib', '--symlink', 'usr/lib', '/lib64',
        '--dev', '/dev', '--tmpfs', '/tmp', '--chdir', '/tmp',
        '/usr/bin/prlimit', '--cpu=3', '--as=536870912', '--nproc=16', '--fsize=1048576',
        '--', '/usr/bin/python3', '-IS', '-',
    ]
    try:
        proc = subprocess.run(command, input=script.encode(), env={'PATH': '/usr/bin'},
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
        return proc.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dataset', type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--profile', required=True, choices=['balanced', 'lossless'])
    ap.add_argument('--url', default='http://127.0.0.1:8888')
    ap.add_argument('--model', default='DeepSeek-V4.1-Flash-1214')
    ap.add_argument('--key-file', default=os.getenv('DSGB10_KEY_FILE', '~/api-key'))
    args = ap.parse_args()
    tasks = [json.loads(row) for row in args.dataset.read_text().splitlines() if row.strip()]
    if len(tasks) != 164 or len({t['task_id'] for t in tasks}) != 164:
        ap.error('Expected 164 distinct problems')
    if not grade(tasks[0], tasks[0]['canonical_solution']):
        raise RuntimeError('Sandbox failed its positive control')
    key = os.getenv('DSGB10_KEY') or Path(args.key_file).expanduser().read_text().strip()

    def request(t):
        body = dict(model=args.model, temperature=0, max_tokens=512, reasoning_effort='none',
                    chat_template_kwargs={'thinking': False},
                    messages=[dict(role='system', content='Complete the Python function cleanly. Output only Python code in a single ```python code block.'),
                              dict(role='user', content=f"Complete the following Python function:\n\n```python\n{t['prompt']}```")])
        req = urllib.request.Request(args.url+'/v1/chat/completions', json.dumps(body).encode(),
                                    {'Content-Type': 'application/json', 'Authorization': 'Bearer '+key})
        with urllib.request.urlopen(req, timeout=180) as response:
            data = json.load(response)
        return data['choices'][0]['message']['content'], data['usage']['completion_tokens']

    before = metrics(args.url)
    if before['tensorfold:requests_running'] or before['tensorfold:requests_waiting']:
        raise RuntimeError('Endpoint busy')
    start = time.monotonic()
    with ThreadPoolExecutor(16) as pool:
        replies = list(pool.map(request, tasks))
    elapsed = time.monotonic() - start
    after = metrics(args.url)
    if (after['tensorfold:request_success_total'] - before['tensorfold:request_success_total'] != len(tasks)
            or after['tensorfold:requests_running'] or after['tensorfold:requests_waiting']):
        raise RuntimeError('Concurrent traffic during measurement')
    failed = [t['task_id'] for t, (code, _) in zip(tasks, replies) if not grade(t, code)]
    passed = len(tasks)-len(failed)
    tokens = sum(n for _, n in replies)
    report = dict(profile=args.profile, model=args.model, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  concurrency=16, temperature=0, thinking=False, max_tokens=512, passed=passed, total=len(tasks),
                  pass_at_1_pct=round(100*passed/len(tasks), 2), total_completion_tokens=tokens,
                  total_wall_s=round(elapsed, 3), aggregate_tok_s=round(tokens/elapsed, 1), failed_tasks=failed)
    with args.out.open('x') as out:
        print(json.dumps(report, indent=2), file=out)
    print(report)


if __name__ == '__main__':
    main()
