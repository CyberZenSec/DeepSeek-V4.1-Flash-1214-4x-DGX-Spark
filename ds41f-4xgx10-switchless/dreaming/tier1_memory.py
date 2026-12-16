#!/usr/bin/env python3
"""Tier 1 Nighttime Dreaming: Sleep-Time Memory Consolidation & KV Prefix Pre-Warming.

ZERO downtime, 0% model weight risk.
- Consolidates daily scrubbed traces into deduplicated episodic memories & facts.
- Extracts top recurring system/repo prefixes and pre-warms the KV cache on the live endpoint.
"""
from __future__ import annotations

import collections
import datetime as dt
import hashlib
import json
import os
import urllib.request
from pathlib import Path

from scrub import scrub_text
from trace_collector import load_recent_traces


def _call_chat(url: str, api_key: str, model: str, messages: list[dict], max_tokens: int = 512, thinking: bool = False) -> str:
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"thinking": thinking},
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        d = json.loads(resp.read())
    return ((d.get("choices") or [{}])[0].get("message") or {}).get("content") or ""


def _prewarm_prefix(url: str, api_key: str, model: str, prefix_text: str) -> bool:
    try:
        _call_chat(
            url,
            api_key,
            model,
            [{"role": "system", "content": prefix_text}, {"role": "user", "content": "ok"}],
            max_tokens=1,
            thinking=False,
        )
        return True
    except Exception:
        return False


def run_tier1(cfg: dict, *, dry_run: bool = False) -> dict:
    paths = cfg["paths"]
    ep = cfg["endpoint"]
    t1 = cfg.get("tier1_memory", {})

    traces_dir = Path(os.path.expanduser(paths["traces_dir"]))
    mem_dir = Path(os.path.expanduser(paths["memory_dir"]))
    mem_dir.mkdir(parents=True, exist_ok=True)
    key_path = Path(os.path.expanduser(paths["api_key_file"]))
    api_key = key_path.read_text().strip() if key_path.exists() else "local"

    traces = load_recent_traces(traces_dir, max_items=int(t1.get("max_daily_traces", 500)), days=7)
    episodes_path = mem_dir / "episodes.jsonl"
    facts_path = mem_dir / "consolidated_facts.md"
    prefixes_path = mem_dir / "warm_prefixes.json"

    seen_hashes: set[str] = set()
    if episodes_path.exists():
        for line in episodes_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                seen_hashes.add(json.loads(line).get("hash", ""))
            except Exception:
                pass

    new_episodes = []
    prefix_counts: collections.Counter[str] = collections.Counter()
    prefix_texts: dict[str, str] = {}

    for tr in traces:
        msgs = tr.get("messages") or []
        user_txt = " ".join(m.get("content", "") for m in msgs if m.get("role") == "user" and isinstance(m.get("content"), str)).strip()
        resp_txt = str(tr.get("response") or "").strip()
        if tr.get("prefix_hash") and tr.get("prefix_text"):
            prefix_counts[tr["prefix_hash"]] += 1
            prefix_texts[tr["prefix_hash"]] = tr["prefix_text"]
        if not user_txt or not resp_txt:
            continue
        h = hashlib.sha256((user_txt[:512] + "|" + resp_txt[:512]).encode("utf-8")).hexdigest()[:16]
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        new_episodes.append({
            "ts": tr.get("ts") or dt.datetime.now(dt.timezone.utc).isoformat(),
            "hash": h,
            "verified_ok": bool(tr.get("verified_ok", True)),
            "prompt_preview": scrub_text(user_txt[:300]),
            "response_preview": scrub_text(resp_txt[:400]),
            "n_tools": len(tr.get("tool_calls") or []),
        })

    distilled_summary = ""
    if new_episodes and not dry_run:
        sample_block = "\n".join(
            f"- User: {e['prompt_preview'][:180]} => Outcome: {e['response_preview'][:220]}"
            for e in new_episodes[:24]
        )
        try:
            distilled_summary = scrub_text(_call_chat(
                ep["url"],
                api_key,
                ep["model"],
                [
                    {"role": "system", "content": "You consolidate daily agent/user interactions into concise, reusable, factual engineering notes (no PII, no secrets). Output at most 8 crisp bullet points."},
                    {"role": "user", "content": f"Distill durable technical facts, preferences, and recurring patterns from these recent sessions:\n\n{sample_block}"},
                ],
                max_tokens=384,
                thinking=False,
            )).strip()
        except Exception as exc:
            distilled_summary = f"(LLM consolidation skipped: {exc})"

    if not dry_run and new_episodes:
        with open(episodes_path, "a", encoding="utf-8") as f:
            for e in new_episodes:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        if distilled_summary:
            stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            with open(facts_path, "a", encoding="utf-8") as f:
                f.write(f"\n## Consolidated Memory ({stamp})\n{distilled_summary}\n")

    top_k = int(t1.get("prewarm_top_prefixes", 8))
    top_prefixes = [{"hash": h, "count": c, "text": prefix_texts[h]} for h, c in prefix_counts.most_common(top_k)]
    warmed = 0
    if not dry_run:
        prefixes_path.write_text(json.dumps(top_prefixes, indent=2), encoding="utf-8")
        for item in top_prefixes:
            if _prewarm_prefix(ep["url"], api_key, ep["model"], item["text"]):
                warmed += 1

    return {
        "tier": 1,
        "status": "ok",
        "downtime_s": 0.0,
        "traces_scanned": len(traces),
        "new_episodes": len(new_episodes),
        "total_episodes": len(seen_hashes),
        "distilled_facts_chars": len(distilled_summary),
        "prefixes_identified": len(top_prefixes),
        "prefixes_prewarmed": warmed,
        "dry_run": dry_run,
    }
