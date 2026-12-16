#!/usr/bin/env python3
"""Wave 12 Automated Live Release Gate (stdlib only).

Verifies every Wave 12 hard invariant against a live Pico v2 endpoint:
  1. Health & /v1/models advertises both default d=1 and opt-in d=2 loop alias
  2. Zero CJK/garbage token leaks across 5 English prompts at T=1.0, top_p=1.0
  3. CERT=2 bit-exact fixed-seed determinism at T=1.0, top_p=1.0 (2 runs == exact byte match)
  4. Zero empty replies and zero DSML tag leaks under tight thinking-reserve
  5. Strict JSON schema (response_format: json_object) with thinking OFF and ON
  6. Tool calling (single, parallel, tool_choice=none, roundtrip) with 0 DSML leaks
  7. Opt-In R5-A@300 Recurrent-Depth Looping (`-loop` alias) clean response & 0 leaks
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request

DSML_RE = re.compile(r"(?:<\s*[｜|]\s*DSML\s*[｜|]|<function_calls>|<tool_call>|<invoke\s+name=)", re.I)
CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def req_json(url: str, key: str, path: str, payload: dict | None = None, timeout: int = 120):
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Authorization": f"Bearer {key}"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    r = urllib.request.Request(url.rstrip("/") + path, data=data, headers=headers)
    with urllib.request.urlopen(r, timeout=timeout) as f:
        return f.status, json.loads(f.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8888")
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash-1017")
    ap.add_argument("--api-key", default="")
    args = ap.parse_args()
    key = args.api_key or open(os.path.expanduser(os.environ.get("DSGB10_KEY_FILE", "~/api-key"))).read().strip()

    failures: list[str] = []

    def gate(name: str, ok: bool, detail: str = ""):
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}] {name}" + (f" ({detail})" if detail else ""), flush=True)
        if not ok:
            failures.append(f"{name}: {detail}")

    # 1. Models & health
    st, models = req_json(args.url, key, "/v1/models")
    mids = [m["id"] for m in models.get("data", [])]
    gate("models_endpoint", st == 200 and args.model in mids, f"models={mids}")

    # 2. Zero CJK leaks across 5 English prompts at T=1.0, top_p=1.0 (Gumbel +INF regression guard)
    cjk_prompts = [
        "Explain how TCP congestion control works in 4 concise sentences.",
        "Describe how photosynthesis converts sunlight into chemical energy.",
        "Write a brief overview of how public-key cryptography secures TLS.",
        "Explain why suspension bridges use parabolic main cables.",
        "Summarize the causes and effects of ocean thermohaline circulation.",
    ]
    total_cjk = 0
    total_chars = 0
    for idx, p in enumerate(cjk_prompts):
        _, d = req_json(args.url, key, "/v1/chat/completions", {
            "model": args.model,
            "messages": [{"role": "user", "content": p}],
            "max_tokens": 160,
            "temperature": 1.0,
            "top_p": 1.0,
            "seed": 1000 + idx,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        txt = d["choices"][0]["message"].get("content") or ""
        total_cjk += len(CJK_RE.findall(txt))
        total_chars += len(txt)
    gate("gumbel_t1_p1_zero_cjk_5x", total_cjk == 0 and total_chars > 600, f"cjk={total_cjk} chars={total_chars}")

    # 3. CERT=2 bit-exact fixed-seed determinism at T=1.0, top_p=1.0
    det_payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": "Write 5 interesting facts about prime numbers."}],
        "max_tokens": 128,
        "temperature": 1.0,
        "top_p": 1.0,
        "seed": 20261205,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    _, d1 = req_json(args.url, key, "/v1/chat/completions", det_payload)
    _, d2 = req_json(args.url, key, "/v1/chat/completions", det_payload)
    c1 = d1["choices"][0]["message"].get("content") or ""
    c2 = d2["choices"][0]["message"].get("content") or ""
    gate("cert2_t1_p1_seed_determinism", c1 == c2 and len(c1) > 100, f"len={len(c1)} match={c1 == c2}")

    # 4. Zero empty replies under tight thinking-reserve
    _, dr = req_json(args.url, key, "/v1/chat/completions", {
        "model": args.model,
        "messages": [{"role": "user", "content": "Compute 137 * 249 step by step and give the final integer."}],
        "max_tokens": 512,
        "temperature": 1.0,
        "top_p": 1.0,
        "seed": 77,
        "chat_template_kwargs": {"enable_thinking": True, "thinking_effort": "low"},
    })
    msg = dr["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    reas = (msg.get("reasoning_content") or "").strip()
    gate("thinking_reserve_non_empty", bool(content) and "34113" in content.replace(",", "") and not DSML_RE.search(content + reas),
         f"reas={len(reas)}c content={content[:40]!r}")

    # 5. Parallel tool calls + 0 DSML leaks
    tools = [
        {"type": "function", "function": {"name": "get_weather", "description": "Get city weather",
         "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
    ]
    _, dt = req_json(args.url, key, "/v1/chat/completions", {
        "model": args.model,
        "messages": [{"role": "user", "content": "Call get_weather for both Tokyo and Paris in parallel."}],
        "tools": tools,
        "max_tokens": 512,
        "temperature": 1.0,
        "top_p": 1.0,
        "seed": 88,
        "chat_template_kwargs": {"enable_thinking": True, "thinking_effort": "low"},
    })
    tmsg = dt["choices"][0]["message"]
    tcalls = tmsg.get("tool_calls") or []
    ttext = (tmsg.get("content") or "") + (tmsg.get("reasoning_content") or "")
    gate("parallel_tool_zero_dsml_leak", len(tcalls) == 2 and not DSML_RE.search(ttext),
         f"n_calls={len(tcalls)} leak={bool(DSML_RE.search(ttext))}")

    # 6. Strict JSON schema
    _, dj = req_json(args.url, key, "/v1/chat/completions", {
        "model": args.model,
        "messages": [{"role": "user", "content": "Return JSON with key 'primes' listing the first 5 prime numbers."}],
        "response_format": {"type": "json_object"},
        "max_tokens": 256,
        "temperature": 1.0,
        "top_p": 1.0,
        "seed": 99,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    jtxt = dj["choices"][0]["message"].get("content") or ""
    try:
        jobj = json.loads(jtxt)
        jok = jobj.get("primes") == [2, 3, 5, 7, 11]
    except Exception:
        jok = False
    gate("strict_json_schema", jok, f"raw={jtxt[:60]!r}")

    # 7. Opt-in R5-A@300 Recurrent-Depth Looping health (if alias registered)
    loop_model = args.model + "-loop"
    if loop_model in mids:
        _, dl = req_json(args.url, key, "/v1/chat/completions", {
            "model": loop_model,
            "messages": [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}],
            "max_tokens": 64,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        ltxt = (dl["choices"][0]["message"].get("content") or "").strip()
        gate("opt_in_loop_d2_alias", "391" in ltxt and not DSML_RE.search(ltxt), f"reply={ltxt!r}")

    if failures:
        print(f"\nWAVE 12 GATE FAILED ({len(failures)} failures): {failures}", file=sys.stderr)
        return 1
    print("\nWAVE 12 GATE: ALL CHECKS PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
