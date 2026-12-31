#!/bin/bash
# Live smoke test: /health, Thinking OFF decode speed, Thinking ON reasoning split, and tool calling.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
[ -f "$ROOT/.env" ] && source "$ROOT/.env"

URL="${DSGB10_URL:-http://127.0.0.1:${LISTEN_PORT:-8888}/v1/chat/completions}"
MODEL="${MODEL_NAME:-DeepSeek-V4.1-Flash-1214}"
KEY_FILE="${API_KEY_FILE:-$HOME/api-key}"

# Pass the key file path rather than the secret itself so the key never appears in /proc/<pid>/cmdline.
python3 - "$URL" "$MODEL" "$KEY_FILE" <<'PY'
import json, pathlib, sys, time, urllib.request

url, model, key_file = sys.argv[1], sys.argv[2], sys.argv[3]
key = pathlib.Path(key_file).read_text().strip()
hdr = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}

def post(body):
    t0 = time.perf_counter()
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=hdr)
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode())
    dt = time.perf_counter() - t0
    return data, dt

# 1. Thinking OFF code generation
d1, dt1 = post({
    "model": model, "temperature": 0.0, "max_tokens": 256,
    "chat_template_kwargs": {"thinking": False},
    "messages": [{"role": "user", "content": "Write a concise Python LRU cache class with O(1) get and put."}],
})
u1 = d1.get("usage", {})
print(f"[1/3] Thinking OFF PASS | {u1.get('completion_tokens', 0)} tok in {dt1:.2f}s ({u1.get('completion_tokens', 0)/max(dt1,1e-6):.1f} eff tok/s)")

# 2. Thinking ON reasoning check
d2, dt2 = post({
    "model": model, "temperature": 0.0, "max_tokens": 512,
    "chat_template_kwargs": {"thinking": True},
    "messages": [{"role": "user", "content": "What is 17^3 mod 100? Reply with only the integer."}],
})
m2 = d2["choices"][0]["message"]
rc2 = m2.get("reasoning_content") or ""
c2 = (m2.get("content") or "").strip()
assert "13" in c2, f"Unexpected answer: {c2!r}"
print(f"[2/3] Thinking ON  PASS | think_chars={len(rc2)} answer={c2!r} ({dt2:.2f}s)")

# 3. Tool calling check
d3, dt3 = post({
    "model": model, "temperature": 0.0, "max_tokens": 256,
    "chat_template_kwargs": {"thinking": False},
    "tools": [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "units": {"type": "string", "enum": ["c", "f"]}},
                "required": ["city"],
            },
        },
    }],
    "messages": [{"role": "user", "content": "Check the weather in Austin in fahrenheit."}],
})
tcs = d3["choices"][0]["message"].get("tool_calls") or []
assert len(tcs) >= 1 and tcs[0]["function"]["name"] == "get_weather", f"Bad tool_calls: {tcs!r}"
args = json.loads(tcs[0]["function"]["arguments"])
assert "austin" in args.get("city", "").lower(), f"Bad args: {args!r}"
print(f"[3/3] Tool Calling PASS | call={tcs[0]['function']['name']}({args}) ({dt3:.2f}s)")
print("ALL SMOKE CHECKS PASSED")
PY
