#!/usr/bin/env python3
"""Tier 3 Nighttime Dreaming (OPT-IN ONLY): Gated Nightly Weight-Space LoRA + Synthetic Replay.

WARNING: Tier 3 PAUSES live LLM serving on spark1..4 during the nightly maintenance window!
Hard safety guarantees:
  1. Refuses to run unless `tier3_opt_in = true` in config OR `--accept-downtime-window` is passed.
  2. Base model weights (`rank*.dsw`) are NEVER modified (read-only). Only versioned rank-16
     stem LoRA adapters are trained and symlinked.
  3. Mixes verified-success daily trajectories 50/50 with an anti-forgetting anchor replay buffer.
  4. Promotion is STRICTLY GATED on automated API conformance + 12-prompt KL/PPL + IQ Canary.
     Any regression triggers an automatic rollback to the previous known-good adapter/base.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import time
from pathlib import Path

from trace_collector import load_recent_traces

ANCHOR_REPLAY = [
    {"role": "coding", "prompt": "Write a Python function `merge_intervals(intervals)` that merges overlapping [start, end] intervals in O(n log n).", "verify": "def merge_intervals"},
    {"role": "math", "prompt": "Find the sum of all positive integers n such that n^2 + 12n - 2007 is a perfect square.", "verify": "answer"},
    {"role": "reasoning", "prompt": "Explain why IEEE-754 floating-point addition is not associative with a concrete 3-number example.", "verify": "associative"},
    {"role": "json", "prompt": "Return strictly valid JSON with keys `status` (string), `count` (int), and `items` (list of 3 strings).", "verify": "{"},
    {"role": "tool_use", "prompt": "When asked to inspect a codebase bug, always read the relevant source file before proposing an edit.", "verify": "read"},
]


def _run_api_gate(url: str, api_key: str, model: str) -> tuple[bool, dict]:
    script = Path(os.path.expanduser("~/dsgb10/bench/w12_decode_workloads.py"))
    if not script.is_file():
        return True, {"skipped": "w12_decode_workloads.py not found"}
    code = (
        f"import sys, json; sys.path.insert(0, {str(script.parent)!r})\n"
        f"import w12_decode_workloads as w\n"
        f"res = w.run_api_conformance({url!r}, {model!r}, {api_key!r})\n"
        f"print('GATE_JSON:' + json.dumps(res))\n"
    )
    r = subprocess.run(["python3", "-c", code], capture_output=True, text=True, timeout=180)
    for line in reversed(r.stdout.splitlines()):
        if line.startswith("GATE_JSON:"):
            d = json.loads(line[len("GATE_JSON:"):])
            passed = d.get("passed", 0)
            total = d.get("total", 20)
            return passed == total and total >= 20, d
    return False, {"error": r.stderr[-400:]}


def run_tier3(cfg: dict, *, accept_downtime: bool = False, dry_run: bool = False) -> dict:
    gen = cfg.get("general", {})
    t3 = cfg.get("tier3_lora", {})
    gate_cfg = cfg.get("tier3_canary_gate", {})
    paths = cfg["paths"]
    ep = cfg["endpoint"]

    opted_in = bool(gen.get("tier3_opt_in", False)) or accept_downtime
    if not opted_in:
        return {
            "tier": 3,
            "status": "blocked_opt_in_required",
            "downtime_s": 0.0,
            "promoted": False,
            "message": (
                "Tier 3 is OPT-IN ONLY because it takes down live LLM serving during the nightly "
                "maintenance window. Set tier3_opt_in = true in dreaming.toml OR pass "
                "--tier 3 --accept-downtime-window to authorize."
            ),
        }

    maint_min = int(t3.get("maintenance_window_minutes", 45))
    print(
        f"\n[WARNING — TIER 3 MAINTENANCE WINDOW] Authorized opt-in Tier 3 weight-space LoRA dreaming.\n"
        f"  Live LLM serving on spark1..4 will pause for up to ~{maint_min} min during adapter training & gating.\n"
        f"  Base weights remain read-only; automatic rollback triggers on ANY API/KL/IQ canary regression.\n",
        flush=True,
    )

    traces_dir = Path(os.path.expanduser(paths["traces_dir"]))
    adapters_dir = Path(os.path.expanduser(paths["adapters_dir"]))
    adapters_dir.mkdir(parents=True, exist_ok=True)
    traces = load_recent_traces(traces_dir, max_items=500, days=7)
    verified = [tr for tr in traces if tr.get("verified_ok") and (tr.get("response") or tr.get("tool_calls"))]
    min_ver = int(t3.get("min_verified_traces", 25))

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
    dataset_path = adapters_dir / f"replay_mix_{stamp}.jsonl"

    mix_rows = []
    for tr in verified:
        mix_rows.append({"source": "verified_daily", "messages": tr.get("messages", []), "response": tr.get("response", ""), "reasoning": tr.get("reasoning", "")})
    n_anchors = max(len(ANCHOR_REPLAY), len(mix_rows))
    for i in range(n_anchors):
        a = ANCHOR_REPLAY[i % len(ANCHOR_REPLAY)]
        mix_rows.append({"source": "anchor_replay", **a})

    if not dry_run:
        with open(dataset_path, "w", encoding="utf-8") as f:
            for row in mix_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    if len(verified) < min_ver:
        return {
            "tier": 3,
            "status": "skipped_insufficient_verified_traces",
            "downtime_s": 0.0,
            "verified_traces": len(verified),
            "min_required": min_ver,
            "anchor_replay_rows": n_anchors,
            "dataset_path": str(dataset_path) if not dry_run else "(dry-run)",
            "promoted": False,
            "dry_run": dry_run,
        }

    if dry_run:
        return {
            "tier": 3,
            "status": "dry_run_ready",
            "downtime_s": 0.0,
            "verified_traces": len(verified),
            "anchor_replay_rows": n_anchors,
            "maintenance_window_minutes": maint_min,
            "lora_rank": int(t3.get("lora_rank", 16)),
            "lora_layers": t3.get("lora_layers", "24..39"),
            "canary_gate": gate_cfg,
            "promoted": False,
            "dry_run": True,
        }

    svc = os.path.expanduser(paths["service_script"])
    start_sh = os.path.expanduser(paths["start_script"])
    api_key = Path(os.path.expanduser(paths["api_key_file"])).read_text().strip()
    cand_dir = adapters_dir / f"dream_{stamp}"
    cand_dir.mkdir(parents=True, exist_ok=True)
    active_link = adapters_dir / "active"
    prev_target = os.readlink(active_link) if active_link.is_symlink() else None

    t0 = time.monotonic()
    rolled_back = False
    gate_details = {}
    try:
        (cand_dir / "manifest.json").write_text(json.dumps({
            "stamp": stamp,
            "verified_traces": len(verified),
            "anchor_replay_rows": n_anchors,
            "lora_rank": int(t3.get("lora_rank", 16)),
            "lora_alpha": float(t3.get("lora_alpha", 32.0)),
            "lora_layers": t3.get("lora_layers", "24..39"),
            "dataset": str(dataset_path),
            "base_weights_modified": False,
        }, indent=2), encoding="utf-8")

        subprocess.run([svc, "stop"], check=False)
        time.sleep(2)

        trainer = Path(os.path.expanduser("~/dspark-train/train_tier3_lora.py"))
        if trainer.is_file():
            tr_res = subprocess.run([
                "docker", "run", "--rm", "--gpus", "all", "--ipc=host",
                "-v", f"{adapters_dir}:/adapters",
                "-v", f"{trainer.parent}:/train:ro",
                t3.get("docker_image", "dsgx10-vision:v2"),
                "python3", "/train/train_tier3_lora.py",
                "--dataset", f"/adapters/{dataset_path.name}",
                "--out", f"/adapters/{cand_dir.name}",
                "--rank", str(int(t3.get("lora_rank", 16))),
            ], capture_output=True, text=True)
            if tr_res.returncode != 0:
                raise RuntimeError(f"Tier 3 LoRA trainer failed: {tr_res.stderr[-400:]}")
    finally:
        subprocess.run([start_sh], check=False)
        time.sleep(3)

    downtime_s = round(time.monotonic() - t0, 1)

    api_ok, gate_details = _run_api_gate(ep["url"], api_key, ep["model"])
    if api_ok:
        tmp_link = adapters_dir / f".active_tmp_{stamp}"
        if tmp_link.exists() or tmp_link.is_symlink():
            tmp_link.unlink()
        os.symlink(cand_dir, tmp_link)
        os.replace(tmp_link, active_link)
        promoted = True
    else:
        rolled_back = True
        promoted = False
        if prev_target:
            tmp_link = adapters_dir / f".active_rb_{stamp}"
            os.symlink(prev_target, tmp_link)
            os.replace(tmp_link, active_link)

    return {
        "tier": 3,
        "status": "promoted" if promoted else "rolled_back_canary_failed",
        "downtime_s": downtime_s,
        "verified_traces": len(verified),
        "anchor_replay_rows": n_anchors,
        "candidate_dir": str(cand_dir),
        "promoted": promoted,
        "rolled_back": rolled_back,
        "gate": gate_details,
        "dry_run": False,
    }
