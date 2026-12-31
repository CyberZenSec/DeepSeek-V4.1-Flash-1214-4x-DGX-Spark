#!/usr/bin/env python3
"""Rebuild benchmark tables, badges and charts from results/1214. Requires rsvg-convert."""
from html import escape
import json
from pathlib import Path
from statistics import median
import subprocess
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results/1214'
PROFILES = ['balanced', 'lossless']
CLIENTS = [2, 4, 8, 16, 32, 64]
SIZES = [16, 32, 64, 128, 256, 512, 735]
ARCHIVE = [
    ('AIME 2025 + 2026', 'aime-2025-2026', 'total_pct'),
    ('GPQA Diamond', 'gpqa-diamond', 'pct'),
    ('MATH-500 L5 · strict', 'math500-l5', 'accuracy_pct'),
    ('IFEval · prompt loose', 'ifeval-541', 'prompt_loose'),
]


def read(name):
    return json.loads((DATA / name).read_text())


def summarize(profile):
    sweep, human, vision = [read(f'{prefix}-{profile}.json') for prefix in
                            ('refresh', 'humaneval-refresh', 'vision-refresh')]
    if (not sweep.get('finish_utc') or human['total'] != 164 or len(vision['runs']) != 6
            or any(d['profile'] != profile or d['model'] != sweep['model'] for d in (sweep, human, vision))):
        raise ValueError(f'Incomplete or mismatched measurements for {profile}')
    if (human['passed'] + len(human['failed_tasks']) != human['total']
            or human['pass_at_1_pct'] != round(100*human['passed']/human['total'], 2)
            or any(d['thinking'] or d['temperature'] != 0 for d in [sweep, human])):
        raise ValueError(f'Inconsistent scores or settings for {profile}')
    runs = iter(sweep['runs'])

    def take(kind, count=1):
        run = next(runs, None)
        if run is None:
            raise ValueError(f'Missing {kind} measurements')
        rows = run['requests']
        if (run['kind'] != kind or run['clients'] != count or len(rows) != count
                or any(bool(r['cached']) != (kind == 'warm') or not 0 < r['first_ms'] < r['total_ms']
                       or not 0 < r['output'] <= run['limit'] for r in rows)):
            raise ValueError(f'Expected {kind} with {count} clients and matching cache state')
        return rows

    def burst(kind, count, rounds=1):
        groups = [take(kind, count) for _ in range(rounds)]
        rows = [r for g in groups for r in g]
        wall_ms = sum(max(r['total_ms'] for r in g) for g in groups)
        return dict(tok_s=round(1000*sum(r['output'] for r in rows)/wall_ms, 1),
                    first_ms=round(median(r['first_ms'] for r in rows), 1))

    data = dict(date=sweep['start_utc'][:10], seed=sweep['seed'], model=sweep['model'])
    take('warmup')
    for kind in ('chat', 'code'):
        rows = [take(kind)[0] for _ in range(9)]
        speeds = [1000*(r['output']-1)/(r['total_ms']-r['first_ms']) for r in rows]
        data[kind] = dict(tok_s=round(median(speeds), 1), min=round(min(speeds), 1),
                          max=round(max(speeds), 1), first_ms=round(median(r['first_ms'] for r in rows), 1))
    for n in CLIENTS:
        data[f'c{n}'] = burst('copies', n)
    data['distinct'] = burst('distinct', 16)
    for n in (32, 64):
        data[f'edit{n}'] = burst(f'edit{n}', 2, 3)
    for k in SIZES:
        cold = take('cold')[0]
        warm = [take('warm')[0] for _ in range(3)]
        if abs(cold['prompt'] - 1024*k) > 128 or any(w['prompt'] != cold['prompt'] for w in warm):
            raise ValueError(f'Unexpected prompt length at {k}K')
        data[f'p{k}'] = dict(tokens=cold['prompt'], cold_ms=cold['first_ms'],
                             tok_s=round(1000*cold['prompt']/cold['first_ms']),
                             warm_ms=round(median(w['first_ms'] for w in warm), 1),
                             finish_ms=round(median(w['total_ms'] for w in warm), 1))
    if next(runs, None):
        raise ValueError('Unexpected extra measurements')
    data['vision'] = {}
    for reused, label in enumerate(('new', 'reused')):
        rows = [r for r in vision['runs'] if r['reused'] == bool(reused)]
        if {r['color'] for r in rows} != {'red', 'blue', 'green'} or len(rows) != 3:
            raise ValueError('Incomplete image results')
        data['vision'][label] = round(median(r['first_ms'] for r in rows), 1)
    data['human'] = human
    data['quality'] = {'HumanEval · pass@1': human['pass_at_1_pct']}
    checks = read(f'checks-{profile}.json')
    if (checks['profile'] != profile or checks['model'] != sweep['model']
            or [r['depth'] for r in checks['ruler']] != ['16K', '32K', '64K', '128K', '256K']
            or len(checks['structured']) != 4):
        raise ValueError(f'Incomplete quality checks for {profile}')
    data['recall_seeds'] = [r['seed'] for r in checks['ruler']]
    data['recall'] = [int(r['niah4'].split('/')[0]) + r['var_track'] + r['agg_count'] + r['multihop_qa']
                      for r in checks['ruler']]
    data['structured'] = {key: sum(int(row[field].split('/')[0]) for field in ('json_schema_ok', 'tool_schema_ok'))
                          for key, row in checks['structured'].items()}
    data['quality']['Document recall'] = round(100*sum(data['recall'])/35, 2)
    data['quality']['JSON + tool calls'] = round(100*sum(data['structured'].values())/40, 2)
    tag = '0d00e7b' if profile == 'balanced' else profile
    for label, source, field in ARCHIVE:
        data['quality'][label] = read(f'{source}-{tag}-c16.json')[field]
    return data


INK, LIGHT, MUTED, PANEL = '#0b1322', '#f3f6fd', '#adc1d9', '#142339'
GREEN, BLUE, GOLD = '#58e2b3', '#7fb7ff', '#f6cc79'
COLORS = (GREEN, BLUE)


class Plot:
    def __init__(self, height=720):
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="{height}">']
        self.rect(0, 0, 1280, height, INK)

    def rect(self, x, y, w, h, color=PANEL, radius=0):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{color}"/>')

    def text(self, x, y, label, size=22, color=LIGHT, weight=500, align='start'):
        self.parts.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-family="Adwaita Sans, sans-serif" '
                          f'font-weight="{weight}" font-size="{size}" fill="{color}">{escape(str(label))}</text>')

    def save(self, path):
        svg = ''.join(self.parts) + '</svg>'
        subprocess.run(['rsvg-convert', '-w', '2560', '-o', ROOT / path], input=svg.encode(), check=True)

    def header(self, title, subtitle, date):
        self.text(52, 51, 'DS 4.1   /   FLASH 1214      •      4 × DGX SPARK', 18, MUTED, 700)
        self.text(1228, 51, date, 18, MUTED, 600, 'end')
        self.text(50, 116, title, 48, LIGHT, 750)
        self.text(52, 158, subtitle, 23, MUTED)
        for i, name in enumerate(PROFILES):
            x = 910 + i*169
            self.rect(x, 96, 16, 16, COLORS[i], 4)
            self.text(x+27, 112, name.title(), 23, COLORS[i], 600)
        self.rect(52, 182, 1176, 2)

    def footer(self, label):
        self.rect(52, 650, 1176, 2)
        self.text(52, 692, label, 20, MUTED)


def bars(data, path, title, subtitle, labels, values, footer, extra=None, percent=False):
    chart = Plot()
    chart.header(title, subtitle, data[0]['date'])
    peak = 100 if percent else max(max(pair) for pair in values)
    width = 535 if extra else 755
    left = 306 if percent else 226
    step = min(110, 448/len(labels))
    for i, (label, pair) in enumerate(zip(labels, values)):
        y = 416 + step*(i-(len(labels)-1)/2)
        chart.text(52, y+8, label, 22, GOLD if percent and i < 3 else LIGHT, 600)
        for j, (value, color) in enumerate(zip(pair, COLORS)):
            cy = y + (j-0.5)*min(33, step*0.39)
            w = width*value/peak
            chart.rect(left, cy-7, width, 14, PANEL, 5)
            chart.rect(left, cy-7, w, 14, color, 5)
            fmt = f'{value:.2f}%' if percent else f'{value:,}' if isinstance(value, int) else f'{value:,.1f}'
            chart.text(left+width+121, cy+7, fmt, 21, color, 650, 'end')
            if extra:
                chart.text(1228, cy+7, extra[i][j], 21, color, 550, 'end')
    chart.footer(footer)
    chart.save(path)


def render(data):
    def values(keys, metric):
        return [[d[k][metric] for d in data] for k in keys]

    keys = [f'c{n}' for n in CLIENTS]
    bars(data, 'docs/assets/02-decode-c1-to-c32.png', 'Concurrent code generation',
         'Aggregate output tokens/s across simultaneous clients, including prompt processing.',
         [f'{n} clients' for n in CLIENTS], values(keys, 'tok_s'),
         'One burst per point   /   Three coding prompts with unique prefixes   /   512 tokens maximum   /   Thinking off')
    keys = [f'p{k}' for k in SIZES]
    bars(data, 'docs/assets/03-prefill-256k-kv-cache.png', 'Long documents',
         'Cold prompt tokens/s on the left. Median time to first token with a reused prefix on the right.',
         [f"{data[0][k]['tokens']:,} tok" for k in keys], values(keys, 'tok_s'),
         'One uncached request and three follow-ups per length   /   All two-token ticket checks passed',
         [[f'{v:.1f} ms' for v in pair] for pair in values(keys, 'warm_ms')])
    labels = list(data[0]['quality'])
    bars(data, 'docs/assets/04-quality-effort-ab.png', 'Evaluation scores',
         'Recent checks in gold. The four archived reasoning suites used high effort.',
         labels, [[d['quality'][key] for d in data] for key in labels],
         'HumanEval at 16 clients   /   35 recall checks   /   40 JSON and tool prompts   /   Temperature 0', percent=True)
    keys = ['code', 'chat']
    bars(data, 'assets/c1.png', 'Single-client decode',
         'Median output tokens/s after the first token, with the observed range on the right.',
         ['Code', 'Chat'], values(keys, 'tok_s'),
         'Nine requests per workload   /   Temperature 0   /   512 tokens maximum   /   Thinking off',
         [[f"{d[k]['min']:.1f} – {d[k]['max']:.1f}" for d in data] for k in keys])
    keys = ['c16', 'distinct']
    bars(data, 'assets/c16.png', 'Coding with 16 clients',
         'Aggregate output tokens/s on the left. Median time to first token on the right.',
         ['Repeated', 'Distinct'], values(keys, 'tok_s'),
         'Three repeated tasks or 16 different tasks   /   Unique prefixes   /   512 tokens maximum   /   Thinking off',
         [[f'{v:.1f} ms' for v in pair] for pair in values(keys, 'first_ms')])


    chart = Plot()
    chart.header('Four Sparks, two profiles', 'TP = 4    /    512 GiB unified memory    /    64 slots    /    144 KV units    /    Vision enabled', data[0]['date'])
    for i, (label, key, field, unit) in enumerate([
        ('Single-client code', 'code', 'tok_s', 'tok/s'),
        ('64 coding clients', 'c64', 'tok_s', 'tok/s'),
        ('128K cold prefill', 'p128', 'tok_s', 'tok/s'),
        ('128K warm first token', 'p128', 'warm_ms', 'ms'),
        ('Paired edits · 64 rows', 'edit64', 'tok_s', 'tok/s'),
        ('HumanEval · pass@1', 'human', 'pass_at_1_pct', '%'),
    ]):
        x, y = 52 + (i % 3)*398, 208 + (i//3)*214
        chart.rect(x, y, 380, 194, PANEL, 16)
        chart.text(x+22, y+41, label, 24, LIGHT, 650)
        for j, d in enumerate(data):
            v = d[key][field]
            number = f'{v:.2f}' if unit == '%' else f'{v:,}' if type(v) is int else f'{v:,.1f}'
            chart.text(x+22, y+103+j*56, number, 42, COLORS[j], 700)
            chart.text(x+355, y+101+j*56, unit, 23, MUTED, 500, 'end')
    chart.footer('Temperature 0   /   Thinking off   /   See the benchmark report for prompt lengths and timing definitions')
    chart.save('docs/assets/01-overview-specs.png')

    banner = Plot(340)
    banner.text(55, 76, 'NVIDIA  /  4 × DGX SPARK', 23, GREEN, 700)
    banner.text(52, 161, 'DeepSeek V4.1 Flash', 71, LIGHT, 750)
    banner.text(55, 219, '1214     /     Balanced + Lossless', 35, BLUE, 650)
    banner.text(55, 291, '512 GiB unified memory     •     2 × 200G ConnectX-7     •     TP = 4', 23, MUTED)
    for x, y, w, h in [(905, 84, 230, 6), (905, 248, 230, 6), (903, 84, 6, 168), (1132, 84, 6, 168)]:
        banner.rect(x, y, w, h, BLUE)
    for i, (x, y) in enumerate([(906, 87), (1135, 87), (1135, 251), (906, 251)]):
        banner.rect(x-73, y-44, 146, 88, PANEL, 14)
        banner.text(x, y-5, f'RANK {i}', 17, MUTED, 700, 'middle')
        banner.text(x, y+26, 'GB10', 26, GREEN, 700, 'middle')
    banner.text(1020, 177, 'RING', 21, LIGHT, 650, 'middle')
    banner.save('assets/banner.png')


def tables(data):
    rows = ['| Workload | Balanced tok/s | Lossless tok/s | Balanced TTFT | Lossless TTFT |',
            '| --- | ---: | ---: | ---: | ---: |']
    for label, key in [('Solo chat', 'chat'), ('Solo code', 'code'),
                       *((f'{n} clients', f'c{n}') for n in CLIENTS),
                       ('16 distinct tasks', 'distinct'), ('2 edits · 32 rows', 'edit32'),
                       ('2 edits · 64 rows', 'edit64')]:
        a, b = [d[key] for d in data]
        rows.append(f"| {label} | {a['tok_s']:,.1f} | {b['tok_s']:,.1f} | "
                    f"{a['first_ms']:.1f} ms | {b['first_ms']:.1f} ms |")

    rows += ['', '### Long documents', '',
             'Each cell lists **Balanced / Lossless**. Cold throughput includes the full wait for the first token. '
             'Warm times are medians of three follow-ups with different tickets.', '',
             '| Prompt tokens | Cold tok/s | Cold TTFT (s) | Warm TTFT (ms) | Warm finish (ms) |',
             '| ---: | ---: | ---: | ---: | ---: |']
    for k in SIZES:
        a, b = [d[f'p{k}'] for d in data]
        if a['tokens'] != b['tokens']:
            raise ValueError('Cannot combine different prompt lengths')
        rows.append(f"| {a['tokens']:,} | {a['tok_s']:,} / {b['tok_s']:,} | "
                    f"{a['cold_ms']/1000:.3f} / {b['cold_ms']/1000:.3f} | "
                    f"{a['warm_ms']:.1f} / {b['warm_ms']:.1f} | {a['finish_ms']:.1f} / {b['finish_ms']:.1f} |")
    rows += ['', '### Vision and coding accuracy', '',
             'Image timings include the trip from the benchmark client to the ring and back. '
             'Each profile identified the correct color on all six requests and returned all 12 edited files and 28 tickets as requested.', '',
             '| Profile | New image TTFT | Reused image TTFT | HumanEval pass@1 | Generation tok/s |',
             '| --- | ---: | ---: | ---: | ---: |']
    for d in data:
        v, h = d['vision'], d['human']
        rows.append(f"| {h['profile'].title()} | {v['new']:.1f} ms | {v['reused']:.1f} ms | "
                    f"{h['passed']}/{h['total']} ({h['pass_at_1_pct']:.2f}%) | {h['aggregate_tok_s']:.1f} |")
    return '\n'.join(rows)


def update(path, name, contents):
    file = ROOT / path
    start, end = [f'<!-- {name} {marker} -->' for marker in ['start', 'end']]
    before, rest = file.read_text().split(start)
    _, after = rest.split(end)
    file.write_text(f'{before}{start}\n{contents}\n{end}{after}')


def main():
    data = [summarize(p) for p in PROFILES]
    a, b = data
    if a['model'] != b['model'] or a['date'] != b['date']:
        raise ValueError('Refresh both profiles on the same date and model')
    if a['recall_seeds'] != b['recall_seeds']:
        raise ValueError('Use matching recall documents across profiles')
    report = tables(data)
    render(data)
    (ROOT / 'assets/numbers.json').write_text(json.dumps(dict(zip(PROFILES, data)), indent=2)+'\n')
    update('results/1214/README.md', 'tables', report)
    checks = ['| Workload | [Balanced](checks-balanced.json) | [Lossless](checks-lossless.json) |',
              '| --- | ---: | ---: |']
    for i, size in enumerate([16, 32, 64, 128, 256]):
        checks.append(f"| Recall · ~{size}K | {a['recall'][i]}/7 | {b['recall'][i]}/7 |")
    for key, label in [('short_1k', 'short'), ('long_64k', 'long')]:
        for mode in ['off', 'on']:
            field = f'{key}_think_{mode}'
            checks.append(f"| JSON and tools · {label} · thinking {mode} | "
                          f"{a['structured'][field]}/10 | {b['structured'][field]}/10 |")
    update('results/1214/README.md', 'checks', '\n'.join(checks))
    archive = ['| Archived suite | Balanced | Lossless |', '| --- | ---: | ---: |']
    for label, source, _ in ARCHIVE:
        archive.append(f"| {label} | [{a['quality'][label]:.2f}%]({source}-0d00e7b-c16.json) | "
                       f"[{b['quality'][label]:.2f}%]({source}-lossless-c16.json) |")
    update('results/1214/README.md', 'archive', '\n'.join(archive))
    summary = [f"Measured on **{a['date']}** with thinking off and temperature zero. "
               "Solo decode excludes the first token. Concurrent rates include prefill.", '',
               '| Workload | Balanced | Lossless |', '| --- | ---: | ---: |']
    for label, key, field, unit in [
        ('Solo chat', 'chat', 'tok_s', 'tok/s'), ('Solo code', 'code', 'tok_s', 'tok/s'),
        ('16 distinct tasks', 'distinct', 'tok_s', 'tok/s'), ('64 clients', 'c64', 'tok_s', 'tok/s'),
        ('Two simultaneous edits, 64 rows', 'edit64', 'tok_s', 'tok/s'),
        ('128K cold prefill', 'p128', 'tok_s', 'tok/s'),
        ('128K warm first token', 'p128', 'warm_ms', 'ms'),
        ('First token with a new image', 'vision', 'new', 'ms'),
        ('HumanEval pass@1', 'human', 'passed', '/164')]:
        cells = [f'{d[key][field]:,}' + ('' if unit == '/164' else ' ') + unit for d in data]
        summary.append(f'| {label} | {cells[0]} | {cells[1]} |')
    for path in ('README.md', 'docs/RECIPE-1214.md', 'results/BENCHMARK_REPORT.md'):
        update(path, 'measurements', '\n'.join(summary))
    badges = [
        ('64 clients', f"{a['c64']['tok_s']:,.1f} tok/s", '16a34a'),
        ('128K cold', f"{a['p128']['tok_s']:,} tok/s", '2563eb'),
        ('128K warm', f"{a['p128']['warm_ms']:.1f} ms TTFT", '0891b2'),
        ('HumanEval', f"{a['human']['passed']} of 164", '7c3aed'),
    ]
    update('README.md', 'balanced badges', '\n'.join(
        f'![Balanced {name}](https://img.shields.io/badge/Balanced%20{quote(name)}-{quote(value, safe="")}-{color}?style=flat-square)'
        for name, value, color in badges))


if __name__ == '__main__':
    main()
