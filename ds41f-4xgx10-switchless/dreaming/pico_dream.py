#!/usr/bin/env python3
"""pico-dream: Unified Nighttime Dreaming CLI for Pico v2 (4x DGX Spark).

Tiers:
  Tier 1: Sleep-time memory & context consolidation + KV prefix pre-warming (zero downtime)
  Tier 2: [DEFAULT] Tier 1 + lossless nightly drafter / CF-MLP specialization (zero downtime)
  Tier 3: [OPT-IN] Tier 1 + Tier 2 + gated nightly weight-space LoRA (pauses LLM during
          maintenance window; requires tier3_opt_in=true or --accept-downtime-window;
          strictly gated on API + KL + IQ Canary with automatic rollback).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tier1_memory import run_tier1  # noqa: E402
from tier2_drafter import run_tier2  # noqa: E402
from tier3_lora import run_tier3  # noqa: E402

DEFAULT_CFG_PATH = Path(os.path.expanduser("~/dsgb10/dreaming.toml"))
EXAMPLE_CFG_PATH = Path(__file__).resolve().parent / "dreaming.toml.example"


def load_config(path: Path) -> dict:
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(EXAMPLE_CFG_PATH, path)
    with open(path, "rb") as f:
        return tomllib.load(f)


def write_report(cfg: dict, results: list[dict], effective_tier: int) -> Path:
    rdir = Path(os.path.expanduser(cfg["paths"]["reports_dir"]))
    rdir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    jpath = rdir / f"dream_{stamp}.json"
    mpath = rdir / f"dream_{stamp}.md"
    payload = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "effective_tier": effective_tier,
        "default_tier": int(cfg.get("general", {}).get("tier", 2)),
        "tier3_opt_in": bool(cfg.get("general", {}).get("tier3_opt_in", False)),
        "results": results,
    }
    jpath.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    lines = [
        f"# Pico v2 Nighttime Dream Report ({stamp} UTC)",
        f"- **Active Tier:** `Tier {effective_tier}` (Config default: `Tier {payload['default_tier']}`, Tier 3 opt-in: `{payload['tier3_opt_in']}`)",
        "",
        "| Tier | Component | Status | Downtime | Promoted | Details |",
        "|---:|---|---|---:|---|---|",
    ]
    names = {1: "Memory Consolidation + KV Pre-Warm", 2: "Lossless CF-MLP / Drafter Specialization", 3: "Gated Weight-Space LoRA (Opt-In)"}
    for r in results:
        t = r.get("tier", 0)
        det = ", ".join(f"{k}={v}" for k, v in r.items() if k not in ("tier", "status", "downtime_s", "promoted", "gate"))
        lines.append(f"| **Tier {t}** | {names.get(t, '?')} | `{r.get('status')}` | `{r.get('downtime_s', 0.0)}s` | `{r.get('promoted', False)}` | {det[:120]} |")
    mpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return mpath


def cmd_status(cfg: dict) -> int:
    gen = cfg.get("general", {})
    paths = cfg["paths"]
    mem_dir = Path(os.path.expanduser(paths["memory_dir"]))
    rdir = Path(os.path.expanduser(paths["reports_dir"]))
    cf = Path(os.path.expanduser(paths["cfmlp_active"]))
    act_lora = Path(os.path.expanduser(paths["adapters_dir"])) / "active"
    n_ep = sum(1 for _ in open(mem_dir / "episodes.jsonl")) if (mem_dir / "episodes.jsonl").is_file() else 0
    reports = sorted(rdir.glob("dream_*.md")) if rdir.is_dir() else []
    print("=== Pico v2 Nighttime Dreaming Status ===")
    print(f"  Default Tier       : Tier {gen.get('tier', 2)} (Tier 2 = Memory + Lossless Drafter, zero downtime)")
    print(f"  Tier 3 Opt-In      : {gen.get('tier3_opt_in', False)} (takes down LLM during maintenance window when enabled)")
    print(f"  Nightly Schedule   : {gen.get('schedule_time', '02:30')} (idle >= {gen.get('idle_min_seconds', 300)}s)")
    print(f"  Consolidated Mem   : {n_ep} episodes ({mem_dir})")
    print(f"  Active CF-MLP      : {cf} ({'present' if cf.is_file() else 'missing'})")
    print(f"  Active Tier 3 LoRA : {os.readlink(act_lora) if act_lora.is_symlink() else 'none (pure base model)'}")
    print(f"  Last Dream Report  : {reports[-1] if reports else 'none yet'}")
    return 0


def cmd_rollback(cfg: dict) -> int:
    state_dir = Path(os.path.expanduser(cfg["paths"]["state_dir"]))
    cf_active = Path(os.path.expanduser(cfg["paths"]["cfmlp_active"]))
    prevs = sorted((state_dir / "drafter").glob("cfmlp_prev_*.bin")) if (state_dir / "drafter").is_dir() else []
    if prevs:
        shutil.copy2(prevs[-1], cf_active)
        print(f"Restored CF-MLP from {prevs[-1]} -> {cf_active}")
    act_lora = Path(os.path.expanduser(cfg["paths"]["adapters_dir"])) / "active"
    if act_lora.is_symlink():
        act_lora.unlink()
        print("Removed active Tier 3 LoRA symlink (reverted to clean base model)")
    return 0


def cmd_install_schedule(cfg: dict) -> int:
    src_dir = Path(__file__).resolve().parent / "systemd"
    dst_dir = Path(os.path.expanduser("~/.config/systemd/user"))
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("pico-dream.service", "pico-dream.timer"):
        shutil.copy2(src_dir / fn, dst_dir / fn)
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
    print(f"Installed systemd user units to {dst_dir}. Enable with:")
    print("  systemctl --user enable --now pico-dream.timer")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="pico-dream", description="Pico v2 Nighttime Dreaming (Tiers 1+2+3, default Tier 2)")
    ap.add_argument("--config", default=str(DEFAULT_CFG_PATH))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("rollback")
    sub.add_parser("install-schedule")
    p_run = sub.add_parser("run")
    p_run.add_argument("--tier", type=int, choices=(1, 2, 3), default=None, help="Override configured tier (default: 2)")
    p_run.add_argument("--accept-downtime-window", action="store_true", help="Explicitly opt into Tier 3 maintenance downtime window")
    p_run.add_argument("--dry-run", action="store_true", help="Validate pipeline without mutating active state or stopping service")

    args = ap.parse_args()
    cfg = load_config(Path(os.path.expanduser(args.config)))
    if args.cmd == "status":
        return cmd_status(cfg)
    if args.cmd == "rollback":
        return cmd_rollback(cfg)
    if args.cmd == "install-schedule":
        return cmd_install_schedule(cfg)

    tier = args.tier if args.tier is not None else int(cfg.get("general", {}).get("tier", 2))
    results = []
    if tier >= 1:
        r1 = run_tier1(cfg, dry_run=args.dry_run)
        results.append(r1)
        print("[Tier 1]", json.dumps(r1), flush=True)
    if tier >= 2:
        r2 = run_tier2(cfg, dry_run=args.dry_run)
        results.append(r2)
        print("[Tier 2]", json.dumps(r2), flush=True)
    if tier >= 3:
        r3 = run_tier3(cfg, accept_downtime=args.accept_downtime_window, dry_run=args.dry_run)
        results.append(r3)
        print("[Tier 3]", json.dumps(r3), flush=True)
    rpt = write_report(cfg, results, tier)
    print(f"Dream report written to {rpt}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
