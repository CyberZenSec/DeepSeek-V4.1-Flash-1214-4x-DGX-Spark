#!/usr/bin/env python3
"""Lightweight OpenAI trace recorder & importer for Pico v2 Nighttime Dreaming.

Can run either:
  1. As an opt-in transparent logging proxy (`--serve --port 8890 --upstream http://127.0.0.1:8888`)
  2. As an offline JSONL importer (`--import-file <path>`)
All recorded prompts/outputs are privacy-scrubbed before touching disk.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from scrub import scrub_obj, scrub_text


def default_trace_path(traces_dir: Path) -> Path:
    traces_dir.mkdir(parents=True, exist_ok=True)
    day = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    return traces_dir / f"traces_{day}.jsonl"


def append_trace(traces_dir: Path, record: dict) -> Path:
    path = default_trace_path(traces_dir)
    clean = scrub_obj(record)
    clean.setdefault("ts", dt.datetime.now(dt.timezone.utc).isoformat())
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(clean, ensure_ascii=False) + "\n")
    return path


def load_recent_traces(traces_dir: Path, max_items: int = 500, days: int = 7) -> list[dict]:
    if not traces_dir.is_dir():
        return []
    cutoff = time.time() - days * 86400
    rows: list[dict] = []
    for p in sorted(traces_dir.glob("traces_*.jsonl"), reverse=True):
        if p.stat().st_mtime < cutoff and len(rows) > 0:
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except Exception:
                    continue
                if len(rows) >= max_items:
                    return rows
    return rows


def extract_prefix_key(messages: list[dict]) -> tuple[str, str]:
    sys_parts = [m.get("content", "") for m in messages if m.get("role") == "system" and isinstance(m.get("content"), str)]
    prefix = "\n".join(sys_parts).strip()
    if not prefix and messages:
        c0 = messages[0].get("content", "")
        if isinstance(c0, str) and len(c0) >= 256:
            prefix = c0[:2048]
    h = hashlib.sha256(prefix.encode("utf-8")).hexdigest()[:16] if prefix else ""
    return h, scrub_text(prefix[:4096])


def run_proxy(listen_host: str, listen_port: int, upstream: str, traces_dir: Path) -> None:
    lock = threading.Lock()
    upstream = upstream.rstrip("/")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _forward(self, method: str):
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else b""
            headers = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "content-length")}
            req = urllib.request.Request(upstream + self.path, data=body if body else None, headers=headers, method=method)
            t0 = time.monotonic()
            try:
                with urllib.request.urlopen(req, timeout=600) as resp:
                    raw = resp.read()
                    status = resp.status
                    ctype = resp.headers.get("Content-Type", "application/json")
            except urllib.error.HTTPError as e:
                raw = e.read()
                status = e.code
                ctype = e.headers.get("Content-Type", "application/json")
            dt_ms = round((time.monotonic() - t0) * 1000.0, 1)
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

            if status == 200 and self.path.startswith("/v1/chat/completions") and body:
                try:
                    req_j = json.loads(body)
                    if not req_j.get("stream"):
                        res_j = json.loads(raw)
                        msg = (res_j.get("choices") or [{}])[0].get("message") or {}
                        fin = (res_j.get("choices") or [{}])[0].get("finish_reason")
                        usage = res_j.get("usage") or {}
                        phash, ptxt = extract_prefix_key(req_j.get("messages") or [])
                        rec = {
                            "model": req_j.get("model"),
                            "messages": req_j.get("messages") or [],
                            "response": msg.get("content") or "",
                            "reasoning": msg.get("reasoning_content") or "",
                            "tool_calls": msg.get("tool_calls") or [],
                            "finish_reason": fin,
                            "usage": usage,
                            "latency_ms": dt_ms,
                            "prefix_hash": phash,
                            "prefix_text": ptxt,
                            "verified_ok": fin in ("stop", "tool_calls") and bool(msg.get("content") or msg.get("tool_calls")),
                        }
                        with lock:
                            append_trace(traces_dir, rec)
                except Exception:
                    pass

        def do_GET(self):
            self._forward("GET")

        def do_POST(self):
            self._forward("POST")

    srv = ThreadingHTTPServer((listen_host, listen_port), Handler)
    print(f"pico-dream trace proxy listening on http://{listen_host}:{listen_port} -> {upstream} (dir={traces_dir})", flush=True)
    srv.serve_forever()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces-dir", default=os.path.expanduser("~/dsgb10/dreaming/traces"))
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8890)
    ap.add_argument("--upstream", default="http://127.0.0.1:8888")
    ap.add_argument("--import-file", default="")
    args = ap.parse_args()
    tdir = Path(os.path.expanduser(args.traces_dir))
    if args.import_file:
        n = 0
        with open(args.import_file, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    append_trace(tdir, json.loads(line))
                    n += 1
        print(f"Imported {n} scrubbed traces into {tdir}")
    elif args.serve:
        run_proxy(args.host, args.port, args.upstream, tdir)


if __name__ == "__main__":
    main()
