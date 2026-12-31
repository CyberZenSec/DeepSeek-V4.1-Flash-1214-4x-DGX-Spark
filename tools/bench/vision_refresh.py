#!/usr/bin/env python3
"""Measure end-to-end first-token latency for new and reused 1024×768 image inputs."""
import argparse
import base64
import datetime
import json
import os
from pathlib import Path
import subprocess
import threading

from prefill_burst import metrics, submit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', required=True, choices=['balanced', 'lossless'])
    parser.add_argument('--model', default='DeepSeek-V4.1-Flash-1214')
    parser.add_argument('--url', default='http://127.0.0.1:8888')
    parser.add_argument('--key-file', default=os.getenv('DSGB10_KEY_FILE', '~/api-key'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Output already exists')
    args.tokens, args.logprobs = 8, False
    key = os.getenv('DSGB10_KEY') or Path(args.key_file).expanduser().read_text().strip()
    headers = {'Content-Type': 'application/json', 'Authorization': 'Bearer '+key}
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    result = dict(profile=args.profile, model=args.model, utc=stamp, runs=[])
    before = metrics(args.url)
    if before['tensorfold:requests_running'] or before['tensorfold:requests_waiting']:
        raise RuntimeError('Endpoint busy')
    for color in ['red', 'blue', 'green']:
        svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="768">
        <rect width="1024" height="768" fill="{color}"/>
        <text x="10" y="748" font-size="18">{stamp}</text></svg>"""
        png = subprocess.check_output(['rsvg-convert'], input=svg.encode())
        uri = 'data:image/png;base64,' + base64.b64encode(png).decode()
        for i in range(2):
            content = [{'type': 'image_url', 'image_url': {'url': uri}},
                       {'type': 'text', 'text': f'Trial {i}. Name the background color. Reply with one word only.'}]
            reply, row = submit(args, headers, [{'role': 'user', 'content': content}], threading.Barrier(1))
            if reply.strip().lower().rstrip('.') != color:
                raise RuntimeError('Color check failed')
            result['runs'].append(dict(color=color, reused=bool(i), **row))
            print(color, i, row['first_ms'], row['cached'], flush=True)
    after = metrics(args.url)
    if (after['tensorfold:request_success_total'] - before['tensorfold:request_success_total'] != 6
            or after['tensorfold:requests_running'] or after['tensorfold:requests_waiting']):
        raise RuntimeError('Concurrent traffic during measurement')
    with args.out.open('x') as out:
        print(json.dumps(result, indent=2), file=out)


if __name__ == '__main__':
    main()
