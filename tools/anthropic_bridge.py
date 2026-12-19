#!/usr/bin/env python3
"""Standalone Anthropic /v1/messages -> OpenAI /v1/chat/completions streaming bridge for dsfront.

Lets Claude Code (and any Anthropic Messages API client) talk directly to
DeepSeek-V4.1-Flash-1214 (and optional simultaneous DeepSeek-V4.1-Flash-1214-a4.0)
served by dsfront on port 8888 with:
  - Interleaved thinking (thinking_delta + signature_delta)
  - Parallel tool_use streaming (input_json_delta)
  - Preserved tool errors ([Tool Error]) and merged trailing text so dsfront keeps
    interleaved reasoning_content across tool turns
  - 256K max_tokens lifting for standard agentic caps (>= 16K) to prevent premature
    --thinking-reserve cutoffs
  - Base64 & URL image passthrough for the native Vision sidecar
  - KV cache hit reporting (cache_read_input_tokens)
  - Automatic routing of *a4*/*ablit* models to DeepSeek-V4.1-Flash-1214-a4.0 and
    *fast*/*haiku* background calls to non-thinking fast mode

Requirements:
    pip install fastapi uvicorn httpx

Usage:
    UPSTREAM_URL=http://127.0.0.1:8888/v1/chat/completions \
    UPSTREAM_KEY=$(cat ~/api-key) \
    python3 tools/anthropic_bridge.py

    # Then launch Claude Code against the bridge:
    ANTHROPIC_BASE_URL=http://127.0.0.1:18899 \
    ANTHROPIC_AUTH_TOKEN=local \
    ANTHROPIC_API_KEY="" \
    ANTHROPIC_MODEL=DeepSeek-V4.1-Flash-1214 \
    CLAUDE_CODE_MAX_OUTPUT_TOKENS=262144 \
    CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 \
    claude --effort high
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from contextlib import asynccontextmanager
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

UPSTREAM_URL = os.getenv("UPSTREAM_URL", "http://127.0.0.1:8888/v1/chat/completions")
UPSTREAM_KEY = os.getenv("UPSTREAM_KEY", os.getenv("OPENAI_API_KEY", ""))
UPSTREAM_MODEL = os.getenv("UPSTREAM_MODEL", "DeepSeek-V4.1-Flash-1214")
ABLIT_MODEL = os.getenv("ABLIT_MODEL", "DeepSeek-V4.1-Flash-1214-a4.0")
DEFAULT_EFFORT = os.getenv("BRIDGE_DEFAULT_EFFORT", "high")
MAX_OUTPUT_TOKENS = int(os.getenv("BRIDGE_MAX_OUTPUT_TOKENS", "262144"))
BRIDGE_HOST = os.getenv("BRIDGE_HOST", "127.0.0.1")
BRIDGE_PORT = int(os.getenv("BRIDGE_PORT", "18899"))
LOG_REQUESTS = os.getenv("BRIDGE_LOG", "1") == "1"

# Optional thinking-mode temperature clamp (off by default; A/B showed clamping T=1.0->0.6 + verify prompt
# did not beat native Claude Code defaults on TB4.1). Set BRIDGE_THINK_TEMP=0.6 to opt in.
_THINK_TEMP_RAW = os.getenv("BRIDGE_THINK_TEMP", "").strip().lower()
THINK_TEMP: float | None = None if _THINK_TEMP_RAW in ("", "none", "off") else float(_THINK_TEMP_RAW)
_THINK_TOP_P_RAW = os.getenv("BRIDGE_THINK_TOP_P", "").strip().lower()
THINK_TOP_P: float | None = None if _THINK_TOP_P_RAW in ("", "none", "off") else float(_THINK_TOP_P_RAW)
UPSTREAM_RETRIES = max(0, int(os.getenv("BRIDGE_UPSTREAM_RETRIES", "3")))
VERIFY_PROMPT_ENABLED = os.getenv("BRIDGE_VERIFY_PROMPT", "0") == "1"

_VERIFY_ADDENDUM = (
    "\n\n[Completion Verification Discipline]\n"
    "Before giving your final answer on an engineering or scientific task, independently verify every "
    "requirement and edge case against the actual deliverables rather than trusting a single smoke check:\n"
    "1. Numerical/scientific code: verify formulas, units, and error tolerances against first principles "
    "and test convergence (e.g., refine step size/grid resolution and confirm the error is well below the target).\n"
    "2. Web/frontend/performance tasks: verify real rendered behavior, lazy bundle loading, async timing, "
    "and public API contracts end-to-end.\n"
    "3. Parsers/streaming/protocols: test split-token/chunked boundaries, buffering, and error paths.\n"
    "4. Re-read every item in the user's specification and fix any unmet constraint before stopping."
)
_RETRY_STATUSES = {429, 502, 503, 504}

client: httpx.AsyncClient | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global client
    client = httpx.AsyncClient(
        timeout=httpx.Timeout(connect=15.0, read=1800.0, write=60.0, pool=60.0),
        limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
    )
    try:
        yield
    finally:
        await client.aclose()


app = FastAPI(title="DeepSeek-V4.1-Flash-1214 Anthropic Bridge", lifespan=lifespan)


def _extract_images(content: Any) -> list[dict[str, Any]]:
    """Extract Anthropic image blocks into OpenAI image_url parts (works for user & tool_result lists)."""
    out: list[dict[str, Any]] = []
    if not isinstance(content, list):
        return out
    for b in content:
        if not isinstance(b, dict) or b.get("type") != "image":
            continue
        src = b.get("source") or {}
        if src.get("type") == "base64":
            mt = src.get("media_type", "image/png")
            out.append({"type": "image_url", "image_url": {"url": f"data:{mt};base64,{src.get('data', '')}"}})
        elif src.get("type") == "url" and src.get("url"):
            out.append({"type": "image_url", "image_url": {"url": src["url"]}})
    return out


def _estimate_tokens(body: dict[str, Any]) -> int:
    """Estimate prompt token count from semantic text/tools/images (avoiding raw JSON-key 1.5-2x inflation)."""
    chars = 0
    images = 0

    def _walk(val: Any) -> None:
        nonlocal chars, images
        if val is None:
            return
        if isinstance(val, str):
            chars += len(val)
        elif isinstance(val, list):
            for item in val:
                _walk(item)
        elif isinstance(val, dict):
            btype = val.get("type")
            if btype == "image":
                images += 1
            elif btype == "text":
                chars += len(str(val.get("text") or ""))
            elif btype == "thinking":
                chars += len(str(val.get("thinking") or ""))
            elif btype == "tool_use":
                chars += len(str(val.get("name") or "")) + len(json.dumps(val.get("input") or {}, separators=(",", ":")))
            elif btype == "tool_result":
                _walk(val.get("content"))
            else:
                for k, v in val.items():
                    if k not in ("type", "cache_control", "signature", "tool_use_id", "id"):
                        _walk(v)

    _walk(body.get("system"))
    for msg in body.get("messages") or []:
        _walk(msg.get("content"))
        chars += 12  # role/framing overhead
    for t in body.get("tools") or []:
        if isinstance(t, dict) and t.get("name"):
            chars += len(str(t.get("name", ""))) + len(str(t.get("description", "")))
            if t.get("input_schema"):
                chars += len(json.dumps(t["input_schema"], separators=(",", ":")))
    # +28 fixed DeepSeek 1017 chat-template framing tokens (BOS, effort/thinking preamble, assistant header)
    return max(1, 28 + int(chars / 3.8) + images * 1024)


def _effort_from_budget(budget_tokens: int) -> str:
    if budget_tokens <= 2048:
        return "low"
    if budget_tokens <= 8192:
        return "medium"
    if budget_tokens <= 32768:
        return "high"
    return "xhigh"


def _text_of(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for b in content:
            if isinstance(b, str):
                parts.append(b)
            elif isinstance(b, dict):
                t = b.get("type")
                if t == "text":
                    parts.append(b.get("text", ""))
                elif t == "thinking":
                    parts.append(b.get("thinking", ""))
                elif t == "image":
                    parts.append("[image attached]")
                elif "text" in b:
                    parts.append(str(b["text"]))
                else:
                    parts.append(json.dumps(b))
        return "\n".join(p for p in parts if p)
    return str(content)


def resolve_target(req_model: str) -> tuple[str, bool]:
    low = (req_model or "").strip().lower()
    if any(tok in low for tok in ("a4", "ablit")):
        return ABLIT_MODEL, False
    if "fast" in low or "haiku" in low:
        return UPSTREAM_MODEL, True
    return UPSTREAM_MODEL, False


def translate_request(body: dict[str, Any], upstream_model: str, *, fast_default: bool = False) -> dict[str, Any]:
    oai_msgs: list[dict[str, Any]] = []
    sys_val = body.get("system")
    if sys_val:
        sys_txt = _text_of(sys_val)
        if sys_txt:
            oai_msgs.append({"role": "system", "content": sys_txt})

    for msg in body.get("messages") or []:
        role = msg.get("role", "user")
        content = msg.get("content")
        if role == "user":
            if isinstance(content, str):
                oai_msgs.append({"role": "user", "content": content})
            elif isinstance(content, list):
                tool_results: list[dict[str, Any]] = []
                user_texts: list[Any] = []
                for b in content:
                    if not isinstance(b, dict):
                        user_texts.append(str(b))
                        continue
                    btype = b.get("type")
                    if btype == "tool_result":
                        tr_raw = b.get("content")
                        tr_txt = _text_of(tr_raw)
                        tr_imgs = _extract_images(tr_raw)
                        if b.get("is_error"):
                            tr_txt = f"[Tool Error]\n{tr_txt}" if tr_txt else "[Tool Error] (empty)"
                        tool_results.append({
                            "role": "tool",
                            "tool_call_id": b.get("tool_use_id", ""),
                            "content": tr_txt if tr_txt else "(empty)",
                        })
                        if tr_imgs:
                            user_texts.extend(tr_imgs)
                    elif btype == "text":
                        user_texts.append(b.get("text", ""))
                    elif btype == "image":
                        src = b.get("source") or {}
                        if src.get("type") == "base64":
                            mt = src.get("media_type", "image/png")
                            user_texts.append({
                                "type": "image_url",
                                "image_url": {"url": f"data:{mt};base64,{src.get('data', '')}"},
                            })
                        elif src.get("type") == "url" and src.get("url"):
                            user_texts.append({
                                "type": "image_url",
                                "image_url": {"url": src["url"]},
                            })
                if tool_results and user_texts and all(isinstance(x, str) for x in user_texts):
                    # Keep trailing reminders attached to the last tool result so dsfront
                    # does not treat it as a new user turn and drop interleaved reasoning_content.
                    joined = "\n".join(x for x in user_texts if x)
                    if joined:
                        tool_results[-1]["content"] = f"{tool_results[-1]['content']}\n\n{joined}"
                    oai_msgs.extend(tool_results)
                else:
                    oai_msgs.extend(tool_results)
                    if user_texts:
                        if all(isinstance(x, str) for x in user_texts):
                            joined = "\n".join(x for x in user_texts if x)
                            if joined or not tool_results:
                                oai_msgs.append({"role": "user", "content": joined})
                        else:
                            parts = [
                                ({"type": "text", "text": x} if isinstance(x, str) else x)
                                for x in user_texts
                            ]
                            oai_msgs.append({"role": "user", "content": parts})
        elif role == "assistant":
            if isinstance(content, str):
                oai_msgs.append({"role": "assistant", "content": content})
            elif isinstance(content, list):
                think_parts: list[str] = []
                text_parts: list[str] = []
                tool_calls: list[dict[str, Any]] = []
                for b in content:
                    if not isinstance(b, dict):
                        text_parts.append(str(b))
                        continue
                    btype = b.get("type")
                    if btype == "thinking":
                        t = b.get("thinking", "")
                        if t:
                            think_parts.append(t)
                    elif btype == "text":
                        t = b.get("text", "")
                        if t:
                            text_parts.append(t)
                    elif btype == "tool_use":
                        inp = b.get("input")
                        args = json.dumps(inp if inp is not None else {}, separators=(",", ":"))
                        tool_calls.append({
                            "id": b.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                            "type": "function",
                            "function": {
                                "name": b.get("name", ""),
                                "arguments": args,
                            },
                        })
                m: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts) if text_parts else None}
                if think_parts:
                    m["reasoning_content"] = "\n".join(think_parts)
                if tool_calls:
                    m["tool_calls"] = tool_calls
                if m["content"] is None and not tool_calls:
                    m["content"] = ""
                oai_msgs.append(m)

    oai_tools: list[dict[str, Any]] = []
    for t in body.get("tools") or []:
        if not isinstance(t, dict) or not t.get("name"):
            continue
        if "input_schema" not in t and t.get("type"):
            continue
        oai_tools.append({
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
            },
        })

    raw_max = int(body.get("max_tokens") or MAX_OUTPUT_TOKENS)
    eff_max = MAX_OUTPUT_TOKENS if raw_max >= 16384 else raw_max
    oai: dict[str, Any] = {
        "model": upstream_model,
        "messages": oai_msgs,
        "max_tokens": min(eff_max, MAX_OUTPUT_TOKENS),
        "stream": bool(body.get("stream", False)),
    }
    if oai["stream"]:
        oai["stream_options"] = {"include_usage": True}
    if oai_tools:
        oai["tools"] = oai_tools
        tc = body.get("tool_choice")
        if isinstance(tc, dict):
            tt = tc.get("type")
            if tt == "auto":
                oai["tool_choice"] = "auto"
            elif tt == "any":
                oai["tool_choice"] = "required"
            elif tt == "none":
                oai["tool_choice"] = "none"
            elif tt == "tool" and tc.get("name"):
                oai["tool_choice"] = {"type": "function", "function": {"name": tc["name"]}}
    if body.get("temperature") is not None:
        oai["temperature"] = body["temperature"]
    if body.get("top_p") is not None:
        oai["top_p"] = body["top_p"]
    if body.get("stop_sequences"):
        oai["stop"] = body["stop_sequences"]

    effort = (body.get("output_config") or {}).get("effort") or body.get("effort")
    thinking = body.get("thinking")
    if isinstance(thinking, dict) and thinking.get("type") == "disabled":
        oai["reasoning_effort"] = "none"
        oai["chat_template_kwargs"] = {"thinking": False}
    elif effort:
        oai["reasoning_effort"] = str(effort).lower()
    elif isinstance(thinking, dict) and thinking.get("type") == "enabled" and isinstance(thinking.get("budget_tokens"), int) and thinking["budget_tokens"] > 0:
        oai["reasoning_effort"] = _effort_from_budget(thinking["budget_tokens"])
    elif fast_default and not (isinstance(thinking, dict) and thinking.get("type") in ("enabled", "adaptive")):
        oai["reasoning_effort"] = "none"
        oai["chat_template_kwargs"] = {"thinking": False}
    elif DEFAULT_EFFORT:
        oai["reasoning_effort"] = DEFAULT_EFFORT

    # Clamp Anthropic's mandatory thinking temperature=1.0 -> calibrated DeepSeek reasoning temperature (0.6).
    is_thinking = oai.get("reasoning_effort") not in (None, "", "none")
    if is_thinking:
        if THINK_TEMP is not None:
            cur_t = oai.get("temperature")
            if cur_t is None or float(cur_t) >= 0.99:
                oai["temperature"] = THINK_TEMP
        if THINK_TOP_P is not None and oai.get("top_p") is None:
            oai["top_p"] = THINK_TOP_P

    # Append static verification discipline once on agentic (tool-bearing) sessions; stays 100% KV-cached.
    if VERIFY_PROMPT_ENABLED and oai_tools and is_thinking:
        if oai_msgs and oai_msgs[0].get("role") == "system":
            if "[Completion Verification Discipline]" not in str(oai_msgs[0].get("content") or ""):
                oai_msgs[0]["content"] = str(oai_msgs[0]["content"]) + _VERIFY_ADDENDUM
        else:
            oai_msgs.insert(0, {"role": "system", "content": _VERIFY_ADDENDUM.lstrip()})

    return oai


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"


@app.get("/health")
async def health():
    return {
        "ok": True,
        "upstream": UPSTREAM_URL,
        "model": UPSTREAM_MODEL,
        "ablit_model": ABLIT_MODEL,
        "default_effort": DEFAULT_EFFORT,
        "think_temp": THINK_TEMP,
        "think_top_p": THINK_TOP_P,
        "verify_prompt": VERIFY_PROMPT_ENABLED,
        "upstream_retries": UPSTREAM_RETRIES,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
    }


@app.post("/v1/messages/count_tokens")
async def count_tokens(request: Request):
    try:
        body = await request.json()
        if isinstance(body, dict):
            return JSONResponse({"input_tokens": _estimate_tokens(body)})
    except Exception:
        pass
    raw = await request.body()
    return JSONResponse({"input_tokens": max(1, len(raw) // 4)})


@app.post("/v1/messages")
async def messages(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            {"type": "error", "error": {"type": "invalid_request_error", "message": "Request body must be JSON"}},
            status_code=400,
        )
    if not isinstance(body, dict):
        return JSONResponse(
            {"type": "error", "error": {"type": "invalid_request_error", "message": "Request body must be a JSON object"}},
            status_code=400,
        )
    msgs_raw = body.get("messages")
    if not isinstance(msgs_raw, list) or len(msgs_raw) == 0:
        return JSONResponse(
            {"type": "error", "error": {"type": "invalid_request_error", "message": "messages: field required and must be a non-empty list"}},
            status_code=400,
        )
    if "max_tokens" not in body or not isinstance(body.get("max_tokens"), int) or body["max_tokens"] <= 0:
        return JSONResponse(
            {"type": "error", "error": {"type": "invalid_request_error", "message": "max_tokens: positive integer required"}},
            status_code=400,
        )

    req_model = str(body.get("model") or UPSTREAM_MODEL)
    upstream_model, fast_default = resolve_target(req_model)
    oai = translate_request(body, upstream_model, fast_default=fast_default)
    headers = {"Content-Type": "application/json"}
    if UPSTREAM_KEY:
        headers["Authorization"] = f"Bearer {UPSTREAM_KEY}"

    if LOG_REQUESTS:
        print(
            f"[bridge] model={req_model} -> {oai['model']} msgs={len(oai['messages'])} "
            f"tools={len(oai.get('tools', []))} effort={oai.get('reasoning_effort')} "
            f"temp={oai.get('temperature')} top_p={oai.get('top_p')} stream={oai['stream']}",
            flush=True,
        )

    msg_id = f"msg_{uuid.uuid4().hex[:24]}"
    assert client is not None

    if not oai["stream"]:
        r: httpx.Response | None = None
        last_exc: Exception | None = None
        for attempt in range(UPSTREAM_RETRIES + 1):
            try:
                r = await client.post(UPSTREAM_URL, json=oai, headers=headers)
                if r.status_code not in _RETRY_STATUSES or attempt == UPSTREAM_RETRIES:
                    break
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last_exc = exc
                if attempt == UPSTREAM_RETRIES:
                    return JSONResponse(
                        {"type": "error", "error": {"type": "api_error", "message": f"upstream transport error: {exc}"}},
                        status_code=502,
                    )
            await asyncio.sleep(0.5 * (2 ** attempt))
        if r is None:
            return JSONResponse(
                {"type": "error", "error": {"type": "api_error", "message": f"upstream failed: {last_exc}"}},
                status_code=502,
            )
        if r.status_code != 200:
            return JSONResponse(
                {"type": "error", "error": {"type": "api_error", "message": r.text}},
                status_code=r.status_code,
            )
        d = r.json()
        ch = (d.get("choices") or [{}])[0]
        m = ch.get("message") or {}
        blocks: list[dict[str, Any]] = []
        if m.get("reasoning_content"):
            blocks.append({"type": "thinking", "thinking": m["reasoning_content"], "signature": "ds41f"})
        if m.get("content"):
            blocks.append({"type": "text", "text": m["content"]})
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            try:
                inp = json.loads(fn.get("arguments") or "{}")
            except Exception:
                inp = {}
            blocks.append({
                "type": "tool_use",
                "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:16]}",
                "name": fn.get("name", ""),
                "input": inp,
            })
        fr = ch.get("finish_reason")
        stop_seqs = body.get("stop_sequences") or []
        matched_stop = ch.get("matched_stop")
        if fr == "tool_calls" or m.get("tool_calls"):
            sr, ss = "tool_use", None
        elif fr == "length":
            sr, ss = "max_tokens", None
        elif stop_seqs and (
            matched_stop in stop_seqs
            or fr == "stop_sequence"
            or (fr == "stop" and isinstance(m.get("content"), str) and not m.get("content", "").endswith((".", "!", "?")))
        ):
            sr, ss = "stop_sequence", (matched_stop if matched_stop in stop_seqs else stop_seqs[0])
        else:
            sr, ss = "end_turn", None
        u = d.get("usage") or {}
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        ptok = u.get("prompt_tokens", 0)
        return JSONResponse({
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": req_model,
            "content": blocks,
            "stop_reason": sr,
            "stop_sequence": ss,
            "usage": {
                "input_tokens": max(0, ptok - cached),
                "cache_read_input_tokens": cached,
                "cache_creation_input_tokens": 0,
                "output_tokens": u.get("completion_tokens", 0),
            },
        })

    async def event_stream():
        resp_cm = None
        resp = None
        for attempt in range(UPSTREAM_RETRIES + 1):
            try:
                cm = client.stream("POST", UPSTREAM_URL, json=oai, headers=headers)
                r = await cm.__aenter__()
                if r.status_code in _RETRY_STATUSES and attempt < UPSTREAM_RETRIES:
                    await r.aread()
                    await cm.__aexit__(None, None, None)
                    await asyncio.sleep(0.5 * (2 ** attempt))
                    continue
                resp_cm, resp = cm, r
                break
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                if attempt == UPSTREAM_RETRIES:
                    yield _sse(
                        "error",
                        {"type": "error", "error": {"type": "api_error", "message": f"upstream transport error: {exc}"}},
                    )
                    return
                await asyncio.sleep(0.5 * (2 ** attempt))
        assert resp_cm is not None and resp is not None
        try:
            if resp.status_code != 200:
                err_txt = (await resp.aread()).decode("utf-8", errors="replace")
                yield _sse(
                    "error",
                    {"type": "error", "error": {"type": "api_error", "message": f"upstream {resp.status_code}: {err_txt}"}},
                )
                return

            yield _sse("message_start", {
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": req_model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": 0,
                        "cache_read_input_tokens": 0,
                        "cache_creation_input_tokens": 0,
                        "output_tokens": 0,
                    },
                },
            })

            block_idx = -1
            active_kind: str | None = None
            tool_blocks: dict[int, int] = {}
            saw_tool = False
            finish_reason: str | None = None
            matched_stop: Any = None
            text_tail = ""
            usage: dict[str, Any] = {}

            def close_active() -> list[str]:
                nonlocal active_kind
                out: list[str] = []
                if active_kind is not None:
                    if active_kind == "thinking":
                        out.append(_sse("content_block_delta", {
                            "type": "content_block_delta",
                            "index": block_idx,
                            "delta": {"type": "signature_delta", "signature": "ds41f"},
                        }))
                    out.append(_sse("content_block_stop", {"type": "content_block_stop", "index": block_idx}))
                    active_kind = None
                return out

            async for line in resp.aiter_lines():
                if not line or not line.startswith("data: "):
                    continue
                payload_str = line[6:].strip()
                if payload_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload_str)
                except Exception:
                    continue
                if chunk.get("usage"):
                    usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                if c0.get("matched_stop") is not None:
                    matched_stop = c0["matched_stop"]
                delta = c0.get("delta") or {}

                rc = delta.get("reasoning_content")
                if rc:
                    if active_kind != "thinking":
                        for s in close_active():
                            yield s
                        block_idx += 1
                        active_kind = "thinking"
                        yield _sse("content_block_start", {
                            "type": "content_block_start",
                            "index": block_idx,
                            "content_block": {"type": "thinking", "thinking": ""},
                        })
                    yield _sse("content_block_delta", {
                        "type": "content_block_delta",
                        "index": block_idx,
                        "delta": {"type": "thinking_delta", "thinking": rc},
                    })

                ct = delta.get("content")
                if ct:
                    text_tail = (text_tail + ct)[-64:]
                    if active_kind != "text":
                        for s in close_active():
                            yield s
                        block_idx += 1
                        active_kind = "text"
                        yield _sse("content_block_start", {
                            "type": "content_block_start",
                            "index": block_idx,
                            "content_block": {"type": "text", "text": ""},
                        })
                    yield _sse("content_block_delta", {
                        "type": "content_block_delta",
                        "index": block_idx,
                        "delta": {"type": "text_delta", "text": ct},
                    })

                tcs = delta.get("tool_calls") or []
                for tc in tcs:
                    saw_tool = True
                    t_idx = tc.get("index", 0)
                    fn = tc.get("function") or {}
                    if t_idx not in tool_blocks:
                        for s in close_active():
                            yield s
                        block_idx += 1
                        tool_blocks[t_idx] = block_idx
                        active_kind = "tool"
                        yield _sse("content_block_start", {
                            "type": "content_block_start",
                            "index": block_idx,
                            "content_block": {
                                "type": "tool_use",
                                "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:16]}",
                                "name": fn.get("name", ""),
                                "input": {},
                            },
                        })
                    args_delta = fn.get("arguments")
                    if args_delta:
                        yield _sse("content_block_delta", {
                            "type": "content_block_delta",
                            "index": tool_blocks[t_idx],
                            "delta": {"type": "input_json_delta", "partial_json": args_delta},
                        })

            for s in close_active():
                yield s

            stop_seqs = body.get("stop_sequences") or []
            if saw_tool or finish_reason == "tool_calls":
                sr, ss = "tool_use", None
            elif finish_reason == "length":
                sr, ss = "max_tokens", None
            elif stop_seqs and (
                matched_stop in stop_seqs
                or finish_reason == "stop_sequence"
                or (finish_reason == "stop" and text_tail and not text_tail.rstrip().endswith((".", "!", "?")))
            ):
                sr, ss = "stop_sequence", (matched_stop if matched_stop in stop_seqs else stop_seqs[0])
            else:
                sr, ss = "end_turn", None
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            ptok = usage.get("prompt_tokens", 0)
            ctok = usage.get("completion_tokens", 0)
            yield _sse("message_delta", {
                "type": "message_delta",
                "delta": {"stop_reason": sr, "stop_sequence": ss},
                "usage": {
                    "input_tokens": max(0, ptok - cached),
                    "cache_read_input_tokens": cached,
                    "cache_creation_input_tokens": 0,
                    "output_tokens": ctok,
                },
            })
            yield _sse("message_stop", {"type": "message_stop"})
        finally:
            await resp_cm.__aexit__(None, None, None)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


if __name__ == "__main__":
    uvicorn.run(app, host=BRIDGE_HOST, port=BRIDGE_PORT, log_level="warning")
