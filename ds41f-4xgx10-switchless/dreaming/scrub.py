#!/usr/bin/env python3
"""Privacy and secret scrubber for Pico v2 Nighttime Dreaming traces & memories."""
from __future__ import annotations

import re

_PATTERNS = [
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{8,}"), r"\1<REDACTED_TOKEN>"),
    (re.compile(r'(?i)(api[_-]?key["\'\s:=]+)[A-Za-z0-9._\-]{8,}'), r"\1<REDACTED_KEY>"),
    (re.compile(r"\bsk-[A-Za-z0-9]{16,}\b"), "<REDACTED_OPENAI_KEY>"),
    (re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"), "<REDACTED_HF_TOKEN>"),
    (re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"), "<REDACTED_GH_TOKEN>"),
    (re.compile(r"\b(?:10|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b"), "<LAN_IP>"),
    (re.compile(r'/(?:home|Users)/[^/\s"\']+'), "/home/<USER>"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "<EMAIL>"),
]


def scrub_text(text: str) -> str:
    if not text:
        return text
    out = text
    for pat, repl in _PATTERNS:
        out = pat.sub(repl, out)
    return out


def scrub_obj(obj):
    if isinstance(obj, str):
        return scrub_text(obj)
    if isinstance(obj, list):
        return [scrub_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: scrub_obj(v) for k, v in obj.items()}
    return obj
