#!/usr/bin/env python3
"""rsi_runner.py — Minimal, Strictly-Gated Recursive Self-Improvement (RSI) MVP
for 4x NVIDIA DGX Spark DeepSeek-V4.1-Flash-1214 (PROFILE=balanced).

Implements one clean, auditable experiment lifecycle:
  hypothesize -> isolate git branch -> Gate 0 (build/unit, zero downtime)
  -> idle guard (requests_running == 0 & requests_waiting == 0)
  -> atomic last_good snapshot -> deploy + 90s health watchdog
  -> Gate 1 (smoke + a4.0 + wave12_gate 6/6 + smoothness + EOT + c1/c16 bench)
  -> Gate 2 (optional HumanEval-164 >= 160/164 quality gate for winners)
  -> keep or automatic rollback -> structured JSONL ledger.

All host/path settings come from CLI flags or environment variables (no hardcoded
LAN IPs, user home paths, or secrets).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LEDGER = Path(os.path.expanduser(os.environ.get("RSI_LEDGER", "~/dsgb10/rsi/ledger.jsonl")))
DEFAULT_BASELINE = Path(os.path.expanduser(os.environ.get("RSI_BASELINE", "~/dsgb10/rsi/baseline.json")))


# ---------------------------------------------------------------------------
# Pure helpers (unit-testable, zero side effects)
# ---------------------------------------------------------------------------

ROW_ENTRY_RE = re.compile(r"(\d+):\s*([0-9]+(?:\.[0-9]+)?)\s*\((\d+)\)")
SPEC_ROW_MS_RE = re.compile(r'("--spec-row-ms"\s+")([0-9.,]+)(")')


def parse_gpu_row_ms(log_text: str, max_row: int = 8) -> dict[str, Any]:
    """Aggregate weighted mean GPU ms per verify row R=1..max_row from rank.0.log.

    Reads lines matching `serve: req N drafts: ... GPU ms by rows: R: ms (count) ...`.
    Linearly interpolates any missing interior rows and enforces monotonic non-decreasing ms.
    """
    weighted_sum: dict[int, float] = {}
    counts: dict[int, int] = {}
    matched_lines = 0
    for line in log_text.splitlines():
        if "drafts:" not in line or "GPU ms by rows:" not in line:
            continue
        if "serve: batch of" in line:
            continue
        tail = line.split("GPU ms by rows:", 1)[1].strip()
        if not tail:
            continue
        found = False
        for m in ROW_ENTRY_RE.finditer(tail):
            r = int(m.group(1))
            ms = float(m.group(2))
            n = int(m.group(3))
            if 1 <= r <= max_row and n > 0 and ms > 0:
                weighted_sum[r] = weighted_sum.get(r, 0.0) + ms * n
                counts[r] = counts.get(r, 0) + n
                found = True
        if found:
            matched_lines += 1

    raw_means: dict[int, float] = {
        r: weighted_sum[r] / counts[r] for r in sorted(counts) if counts[r] > 0
    }
    if not raw_means or 1 not in raw_means:
        raise ValueError(f"Insufficient GPU ms by rows telemetry (matched {matched_lines} lines, rows={sorted(raw_means)})")

    curve: list[float] = []
    known = sorted(raw_means)
    for r in range(1, max_row + 1):
        if r in raw_means:
            val = raw_means[r]
        else:
            lo = [k for k in known if k < r]
            hi = [k for k in known if k > r]
            if lo and hi:
                k0, k1 = lo[-1], hi[0]
                t = (r - k0) / (k1 - k0)
                val = raw_means[k0] + t * (raw_means[k1] - raw_means[k0])
            elif len(lo) >= 2:
                k0, k1 = lo[-2], lo[-1]
                slope = (raw_means[k1] - raw_means[k0]) / (k1 - k0)
                val = raw_means[k1] + slope * (r - k1)
            else:
                val = raw_means[lo[-1]]
        if curve and val < curve[-1]:
            val = curve[-1]
        curve.append(round(val, 2))

    return {
        "matched_lines": matched_lines,
        "total_samples": sum(counts.values()),
        "counts": {str(k): counts[k] for k in sorted(counts)},
        "raw_means": {str(k): round(raw_means[k], 2) for k in sorted(raw_means)},
        "curve": curve,
        "spec_row_ms": ",".join(f"{v:.2f}" for v in curve),
    }


BALANCED_BLOCK_RE = re.compile(r"(^\s*balanced\)\s*\n.*?^\s*;;\s*$)", re.M | re.S)


def extract_current_spec_row_ms(start_sh_text: str) -> str:
    bm = BALANCED_BLOCK_RE.search(start_sh_text)
    if not bm:
        raise ValueError("Could not find balanced) profile block in start.sh")
    m = SPEC_ROW_MS_RE.search(bm.group(1))
    if not m:
        raise ValueError("Could not find --spec-row-ms inside balanced) block in start.sh")
    return m.group(2)


def replace_spec_row_ms(start_sh_text: str, new_curve: str) -> str:
    bm = BALANCED_BLOCK_RE.search(start_sh_text)
    if not bm:
        raise ValueError("Could not find balanced) profile block in start.sh")
    block = bm.group(1)
    new_block, n = SPEC_ROW_MS_RE.subn(rf"\g<1>{new_curve}\g<3>", block, count=1)
    if n != 1:
        raise ValueError("Failed to replace --spec-row-ms inside balanced) block in start.sh")
    return start_sh_text[: bm.start(1)] + new_block + start_sh_text[bm.end(1) :]


def score_runtime(base: dict[str, Any], cand: dict[str, Any], min_gain: float = 1.010) -> dict[str, Any]:
    """Compute single-scalar composite score S_rt and verify all hard vetoes."""
    vetoes: list[str] = []

    if not cand.get("health_ok"):
        vetoes.append("health_failed")
    if cand.get("session_store_gib", 0.0) < 11.5:
        vetoes.append(f"spark_attic_low:{cand.get('session_store_gib')}")
    if not cand.get("smoke_ok"):
        vetoes.append("smoke_failed")
    if not cand.get("ablit_ok"):
        vetoes.append("ablit_failed")
    if not cand.get("wave12_ok"):
        vetoes.append("wave12_gate_failed")
    if not cand.get("eot_ok"):
        vetoes.append("end_of_turn_failed")

    sm = cand.get("smoothness") or {}
    if sm.get("steady_p50_ms", 999.0) > 24.5:
        vetoes.append(f"steady_p50_high:{sm.get('steady_p50_ms')}")
    if sm.get("steady_gt100", 999) > 0:
        vetoes.append(f"steady_gt100:{sm.get('steady_gt100')}")
    if sm.get("prefill_gt500", 999) > 0:
        vetoes.append(f"prefill_gt500:{sm.get('prefill_gt500')}")
    if sm.get("prefill_max_ms", 999.0) > 265.0:
        vetoes.append(f"prefill_max_high:{sm.get('prefill_max_ms')}")

    b_c1 = float(base["bench"]["c1_mean_tok_s"])
    c_c1 = float(cand["bench"]["c1_mean_tok_s"])
    b_c16 = float(base["bench"]["c16_decode_tok_s"])
    c_c16 = float(cand["bench"]["c16_decode_tok_s"])
    b_sm = float(base["smoothness"]["steady_p50_ms"])
    c_sm = float(sm.get("steady_p50_ms", 999.0))

    r_c1 = c_c1 / max(b_c1, 1e-6)
    r_c16 = c_c16 / max(b_c16, 1e-6)
    # Use cache-invariant steady_p50_ms in scalar (prefill_max_ms stays a hard veto <= 265ms)
    r_sm = min(1.10, b_sm / max(c_sm, 1e-6))

    if r_c1 < 0.98:
        vetoes.append(f"c1_regression:{(r_c1 - 1) * 100:+.2f}%")
    if r_c16 < 0.98:
        vetoes.append(f"c16_regression:{(r_c16 - 1) * 100:+.2f}%")

    scalar = 0.50 * r_c1 + 0.35 * r_c16 + 0.15 * r_sm
    passed = (len(vetoes) == 0) and (scalar >= min_gain)

    return {
        "scalar": round(scalar, 4),
        "min_gain": min_gain,
        "ratios": {
            "c1_mean": round(r_c1, 4),
            "c16_decode": round(r_c16, 4),
            "steady_p50_inv": round(r_sm, 4),
        },
        "vetoes": vetoes,
        "gate1_pass": passed,
    }


# ---------------------------------------------------------------------------
# Shell / SSH / HTTP transport helpers
# ---------------------------------------------------------------------------

def shell_path(p: str) -> str:
    """Safely quote a remote/local shell path while preserving leading `~/` expansion."""
    if p == "~":
        return '"$HOME"'
    if p.startswith("~/"):
        return '"$HOME"/' + shlex.quote(p[2:])
    return shlex.quote(p)


class Target:
    def __init__(self, ssh_host: str | None, remote_repo: str, url: str, key_file: str | None, api_key: str | None):
        self.ssh_host = ssh_host
        self.remote_repo = remote_repo
        self.url = url.rstrip("/")
        self.key_file = key_file
        self._api_key = api_key

    def run_remote(self, script: str, timeout: int = 300, check: bool = True) -> subprocess.CompletedProcess:
        if self.ssh_host:
            cmd = ["ssh", "-o", "BatchMode=yes", self.ssh_host, "bash", "-s"]
        else:
            cmd = ["bash", "-s"]
        res = subprocess.run(cmd, input=script, text=True, capture_output=True, timeout=timeout)
        if check and res.returncode != 0:
            raise RuntimeError(f"Remote command failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout[-1200:]}\nSTDERR:\n{res.stderr[-1200:]}")
        return res

    def rsync_to_remote(self, local_paths: list[Path], remote_rel_dir: str) -> None:
        if not self.ssh_host:
            return
        dest = f"{self.ssh_host}:{self.remote_repo}/{remote_rel_dir}".rstrip("/") + "/"
        cmd = ["rsync", "-av"] + [str(p) for p in local_paths] + [dest]
        res = subprocess.run(cmd, text=True, capture_output=True, timeout=60)
        if res.returncode != 0:
            raise RuntimeError(f"rsync failed: {res.stderr}")

    def api_key(self) -> str:
        if self._api_key:
            return self._api_key
        if self.key_file and not self.ssh_host:
            self._api_key = Path(os.path.expanduser(self.key_file)).read_text().strip()
            return self._api_key
        kf = self.key_file or ""
        script = f"""
set -e
cd {shell_path(self.remote_repo)}
set -a; [ -f .env ] && source .env; set +a
cat "${{1:-$API_KEY_FILE}}"
"""
        if kf:
            script = f"cat {shell_path(kf)}"
        self._api_key = self.run_remote(script, timeout=15).stdout.strip()
        return self._api_key

    def metrics_running_waiting(self) -> tuple[int, int]:
        with urllib.request.urlopen(self.url + "/metrics", timeout=10) as resp:
            text = resp.read().decode("utf-8", errors="replace")
        running = waiting = -1
        for line in text.splitlines():
            if line.startswith("tensorfold:requests_running "):
                running = int(float(line.split()[1]))
            elif line.startswith("tensorfold:requests_waiting "):
                waiting = int(float(line.split()[1]))
        if running < 0 or waiting < 0:
            raise RuntimeError("Could not parse tensorfold:requests_{running,waiting} from /metrics")
        return running, waiting

    def health_ok(self) -> bool:
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=5) as resp:
                return resp.status == 200
        except Exception:
            return False


def wait_for_idle(target: Target, required_idle_s: int, max_wait_s: int) -> bool:
    """Require requests_running == 0 AND requests_waiting == 0 continuously for required_idle_s."""
    t0 = time.monotonic()
    idle_since: float | None = None
    while time.monotonic() - t0 <= max_wait_s:
        try:
            running, waiting = target.metrics_running_waiting()
        except Exception as e:
            print(f"[idle-guard] metrics unreachable: {e}", flush=True)
            return False
        now = time.monotonic()
        if running == 0 and waiting == 0:
            if idle_since is None:
                idle_since = now
            held = now - idle_since
            if held >= required_idle_s:
                print(f"[idle-guard] PASS: cluster continuously idle for {held:.1f}s (running=0, waiting=0)", flush=True)
                return True
        else:
            if idle_since is not None:
                print(f"[idle-guard] traffic detected (running={running}, waiting={waiting}); resetting idle timer", flush=True)
            idle_since = None
        time.sleep(min(5, max(1, required_idle_s)))
    print(f"[idle-guard] ABORT: cluster did not stay idle for {required_idle_s}s within {max_wait_s}s", flush=True)
    return False


# ---------------------------------------------------------------------------
# Gate 0 / Snapshot / Deploy / Rollback / Gate 1 / Gate 2
# ---------------------------------------------------------------------------

def snapshot_last_good(target: Target) -> None:
    script = f"""
set -e
SNAP="$HOME/dsgb10/rsi/last_good"
mkdir -p "$SNAP"
cd {shell_path(target.remote_repo)}
cp -a start.sh "$SNAP/start.sh"
[ -f .env ] && cp -a .env "$SNAP/.env"
cp -a ds41f-4xgx10-switchless/engine/build/server/dsgb10_rank "$SNAP/dsgb10_rank"
cp -a ds41f-4xgx10-switchless/frontend/target/release/dsfront "$SNAP/dsfront"
date -u +"%Y-%m-%dT%H:%M:%SZ" > "$SNAP/timestamp.txt"
echo "Snapshot saved to $SNAP"
"""
    out = target.run_remote(script, timeout=60).stdout.strip()
    print(f"[snapshot] {out}", flush=True)


def restart_and_wait_health(target: Target, watchdog_s: int = 120) -> bool:
    script = f"""
set -e
RUNNING=$(curl -s http://127.0.0.1:8888/metrics | awk '/^tensorfold:requests_running /{{print $2}}')
WAITING=$(curl -s http://127.0.0.1:8888/metrics | awk '/^tensorfold:requests_waiting /{{print $2}}')
if [ "${{RUNNING:-0}}" != "0" ] || [ "${{WAITING:-0}}" != "0" ]; then
  echo "ABORT_BUSY running=$RUNNING waiting=$WAITING"
  exit 42
fi
cd {shell_path(target.remote_repo)}
./stop.sh
sleep 2
./start.sh
"""
    res = target.run_remote(script, timeout=max(watchdog_s, 150), check=False)
    if res.returncode != 0:
        print(f"[restart] FAILED rc={res.returncode}: {res.stdout[-400:]} {res.stderr[-400:]}", flush=True)
        return False
    deadline = time.monotonic() + watchdog_s
    while time.monotonic() < deadline:
        if target.health_ok():
            print("[restart] /health 200 OK", flush=True)
            return True
        time.sleep(2)
    print(f"[restart] /health watchdog expired ({watchdog_s}s)", flush=True)
    return False


def rollback_last_good(target: Target, wait_idle_s: int = 5, max_wait_s: int = 600) -> bool:
    print("[rollback] Waiting for cluster idle before restoring ~/dsgb10/rsi/last_good/...", flush=True)
    if target.health_ok():
        if not wait_for_idle(target, required_idle_s=wait_idle_s, max_wait_s=max_wait_s):
            print("[rollback] ABORT: active traffic prevented safe rollback; run `rsi_runner.py rollback` when idle", flush=True)
            return False
    print("[rollback] Restoring ~/dsgb10/rsi/last_good/ and restarting ring...", flush=True)
    script = f"""
set -e
SNAP="$HOME/dsgb10/rsi/last_good"
test -f "$SNAP/start.sh"
RUNNING=$(curl -s http://127.0.0.1:8888/metrics 2>/dev/null | awk '/^tensorfold:requests_running /{{print $2}}')
WAITING=$(curl -s http://127.0.0.1:8888/metrics 2>/dev/null | awk '/^tensorfold:requests_waiting /{{print $2}}')
if [ "${{RUNNING:-0}}" != "0" ] || [ "${{WAITING:-0}}" != "0" ]; then
  echo "ABORT_BUSY_ROLLBACK running=$RUNNING waiting=$WAITING"
  exit 42
fi
cd {shell_path(target.remote_repo)}
cp -a "$SNAP/start.sh" start.sh
[ -f "$SNAP/.env" ] && cp -a "$SNAP/.env" .env
cp -a "$SNAP/dsgb10_rank" ds41f-4xgx10-switchless/engine/build/server/dsgb10_rank
cp -a "$SNAP/dsfront" ds41f-4xgx10-switchless/frontend/target/release/dsfront
./stop.sh
sleep 2
./start.sh
"""
    res = target.run_remote(script, timeout=180, check=False)
    ok = res.returncode == 0 and target.health_ok()
    print(f"[rollback] {'SUCCESS' if ok else 'FAILED'} (rc={res.returncode})", flush=True)
    return ok


def run_gate0_offline(target: Target, build_engine: bool = False, build_frontend: bool = False) -> bool:
    print("[Gate 0] Validating syntax and offline unit tests (zero downtime)...", flush=True)
    subprocess.run(["bash", "-n", str(REPO_ROOT / "start.sh")], check=True)
    if not build_engine and not build_frontend:
        print("[Gate 0] PASS (config-only change; start.sh syntax OK)", flush=True)
        return True
    cmds = [f"set -e", 'export PATH="$HOME/.cargo/bin:$PATH"', f"cd {shell_path(target.remote_repo)}/ds41f-4xgx10-switchless"]
    if build_engine:
        cmds += [
            "cmake --build engine/build -j 8 --target dsgb10_rank buddy_test wave12_invariants_test spec_batch_test",
            "./engine/build/server/buddy_test",
            "./engine/build/model/wave12_invariants_test",
            "./engine/build/model/spec_batch_test",
        ]
    if build_frontend:
        cmds += ["cd frontend", "cargo test --lib", "cargo build --release"]
    target.run_remote("\n".join(cmds), timeout=300, check=True)
    print("[Gate 0] PASS (build + C++/Rust tests OK)", flush=True)
    return True


def run_gate1_live(
    target: Target,
    smoothness_script: Path,
    eot_script: Path,
    decode_reps: int = 2,
    c16_reps: int = 2,
) -> dict[str, Any]:
    """Run full Gate 1: health, spark-attic, smoke, a4.0, wave12_gate, smoothness, EOT, decode c1 + c16."""
    print("[Gate 1] Running live smoke, wave12_gate, smoothness, EOT, and c1/c16 bench...", flush=True)
    running, waiting = target.metrics_running_waiting()
    if running > 0 or waiting > 0:
        raise RuntimeError(f"aborted_external_traffic_before_gate1 (running={running}, waiting={waiting})")
    key = target.api_key()
    out: dict[str, Any] = {"timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    out["health_ok"] = target.health_ok()

    # 1. Check rank.0.log session store / spark-attic + smoke + a4.0 + wave12_gate + decode + multistream
    remote_script = f"""
set -e
cd {shell_path(target.remote_repo)}
set -a; [ -f .env ] && source .env; set +a
KEY=$(cat "$API_KEY_FILE")

echo "===ATTIC==="
grep -E "session store: [0-9]" ~/dsgb10/service/logs/rank.0.log | tail -n 1 || true

echo "===SMOKE==="
./smoke.sh

echo "===ABLIT==="
curl -sf http://127.0.0.1:8888/v1/chat/completions \
  -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{{"model":"DeepSeek-V4.1-Flash-1214-a4.0","messages":[{{"role":"user","content":"Reply with exactly: OK-ABLIT"}}],"max_tokens":32,"temperature":0}}' \
  | python3 -c 'import sys,json; print(json.load(sys.stdin)["choices"][0]["message"]["content"])'

echo "===WAVE12==="
WAVE12_RC=0
python3 ds41f-4xgx10-switchless/tools/wave12_gate.py --url http://127.0.0.1:8888 --model DeepSeek-V4.1-Flash-1214 --api-key "$KEY" || WAVE12_RC=$?

if [ "$WAVE12_RC" -eq 0 ]; then
echo "===DECODE==="
python3 ds41f-4xgx10-switchless/bench/bench.py --url http://127.0.0.1:8888/v1 --key-file "$API_KEY_FILE" --model DeepSeek-V4.1-Flash-1214 --modes decode --reps {decode_reps}

echo "===C16==="
python3 ds41f-4xgx10-switchless/bench/multistream.py --url http://127.0.0.1:8888/v1 --key-file "$API_KEY_FILE" --model DeepSeek-V4.1-Flash-1214 --streams 16 --max-tokens 256 --reps {c16_reps}
else
echo "===DECODE==="
echo "===C16==="
fi
"""
    raw = target.run_remote(remote_script, timeout=480, check=True).stdout

    m_attic = re.search(r"session store:\s*([0-9.]+)\s*GiB", raw)
    out["session_store_gib"] = float(m_attic.group(1)) if m_attic else 0.0
    out["smoke_ok"] = "ALL SMOKE CHECKS PASSED" in raw
    out["ablit_ok"] = "OK-ABLIT" in raw.split("===ABLIT===", 1)[1].split("===WAVE12===", 1)[0]
    out["wave12_ok"] = "WAVE 12 GATE: ALL CHECKS PASSED!" in raw

    # Parse decode reps
    dec_block = raw.split("===DECODE===", 1)[1].split("===C16===", 1)[0]
    by_prompt: dict[str, list[float]] = {}
    for m in re.finditer(r"decode\s+(\w+)\s+rep\d+:.*decode=([0-9.]+)\s+tok/s", dec_block):
        by_prompt.setdefault(m.group(1), []).append(float(m.group(2)))
    per_prompt = {k: round(statistics.mean(v), 2) for k, v in by_prompt.items()}
    c1_mean = round(statistics.mean(per_prompt.values()), 2) if per_prompt else 0.0

    # Parse multistream c=16 reps
    c16_block = raw.split("===C16===", 1)[1]
    c16_vals = [float(m.group(1)) for m in re.finditer(r"from the first token,\s*([0-9.]+)\s*tok/s", c16_block)]
    c16_decode = round(statistics.mean(c16_vals), 2) if c16_vals else 0.0

    out["bench"] = {
        "c1_per_prompt": per_prompt,
        "c1_mean_tok_s": c1_mean,
        "c16_runs": c16_vals,
        "c16_decode_tok_s": c16_decode,
    }

    # 2. Smoothness & EOT from local host (skip on wave12 fast-fail)
    if not out["wave12_ok"]:
        out["smoothness"] = {}
        out["eot_ok"] = False
        return out

    env = dict(os.environ, API_URL=target.url, API_KEY=key, MODEL="DeepSeek-V4.1-Flash-1214")
    sm_res = subprocess.run([sys.executable, str(smoothness_script), target.url], env=env, text=True, capture_output=True, timeout=240, check=True)
    sm_out = sm_res.stdout
    m1 = re.search(r"1\.\s+Steady C=4.*gap p50=\s*([0-9.]+).*max=\s*([0-9.]+)ms.*>100ms:\s*(\d+)", sm_out)
    m2 = re.search(r"2\.\s+C=4 decode during prefills.*gap p50=\s*([0-9.]+).*max=\s*([0-9.]+)ms.*>500ms:\s*(\d+)", sm_out)
    m3 = re.search(r"3\.\s+Tool-call streaming.*tt_first_tool=\s*([0-9.]+)ms", sm_out)
    out["smoothness"] = {
        "steady_p50_ms": float(m1.group(1)) if m1 else 999.0,
        "steady_max_ms": float(m1.group(2)) if m1 else 999.0,
        "steady_gt100": int(m1.group(3)) if m1 else 999,
        "prefill_p50_ms": float(m2.group(1)) if m2 else 999.0,
        "prefill_max_ms": float(m2.group(2)) if m2 else 999.0,
        "prefill_gt500": int(m2.group(3)) if m2 else 999,
        "tt_first_tool_ms": float(m3.group(1)) if m3 else 999.0,
    }

    eot_res = subprocess.run([sys.executable, str(eot_script)], env=env, text=True, capture_output=True, timeout=180, check=True)
    out["eot_ok"] = "cut by max_tokens 0/48" in eot_res.stdout
    return out


def run_gate2_humaneval(target: Target, humaneval_script: Path, min_pass: int = 160) -> dict[str, Any]:
    print(f"[Gate 2] Running HumanEval-164 (c=16, T=0, require >= {min_pass}/164)...", flush=True)
    key = target.api_key()
    out_json = Path("/tmp/rsi_humaneval_gate2.json")
    env = dict(
        os.environ,
        API_URL=target.url + "/v1/chat/completions",
        API_KEY=key,
        MODEL="DeepSeek-V4.1-Flash-1214",
        CONCURRENCY="16",
        OUT_PATH=str(out_json),
    )
    res = subprocess.run([sys.executable, str(humaneval_script)], env=env, text=True, capture_output=True, timeout=300)
    if res.returncode != 0:
        return {"ok": False, "error": res.stderr[-400:]}
    data = json.loads(out_json.read_text())
    passed = int(data.get("passed", 0))
    total = int(data.get("total", 164))
    return {
        "ok": passed >= min_pass,
        "passed": passed,
        "total": total,
        "aggregate_tok_s": data.get("aggregate_tok_s"),
    }


def append_ledger(ledger_path: Path, entry: dict[str, Any]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


# ---------------------------------------------------------------------------
# Git branch helpers
# ---------------------------------------------------------------------------

def git(*args: str, check: bool = True) -> str:
    res = subprocess.run(["git", "-C", str(REPO_ROOT), *args], text=True, capture_output=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {res.stderr}")
    return res.stdout.strip()


# ---------------------------------------------------------------------------
# CLI Commands
# ---------------------------------------------------------------------------

def cmd_calibrate_curve(args: argparse.Namespace, target: Target) -> int:
    log_text = target.run_remote("cat ~/dsgb10/service/logs/rank.0.log", timeout=30).stdout
    cal = parse_gpu_row_ms(log_text)
    current = extract_current_spec_row_ms((REPO_ROOT / "start.sh").read_text())
    cal["current_spec_row_ms"] = current
    print(json.dumps(cal, indent=2))
    return 0


def cmd_baseline(args: argparse.Namespace, target: Target) -> int:
    res = run_gate1_live(
        target,
        smoothness_script=Path(args.smoothness_script),
        eot_script=Path(args.eot_script),
        decode_reps=args.decode_reps,
        c16_reps=args.c16_reps,
    )
    res["git_sha"] = git("rev-parse", "--short", "HEAD")
    res["spec_row_ms"] = extract_current_spec_row_ms((REPO_ROOT / "start.sh").read_text())
    bpath = Path(args.baseline)
    bpath.parent.mkdir(parents=True, exist_ok=True)
    bpath.write_text(json.dumps(res, indent=2) + "\n")
    append_ledger(Path(args.ledger), {"kind": "baseline", **res})
    print(f"[baseline] Saved to {bpath}")
    print(json.dumps(res, indent=2))
    return 0


def cmd_run_experiment(args: argparse.Namespace, target: Target) -> int:
    bpath = Path(args.baseline)
    if not bpath.is_file():
        print(f"ERROR: Baseline file {bpath} missing. Run `baseline` first.", file=sys.stderr)
        return 2
    base = json.loads(bpath.read_text())

    if git("status", "--porcelain"):
        print("ERROR: Local repo has uncommitted changes; commit or stash before running RSI experiment.", file=sys.stderr)
        return 2

    orig_branch = git("rev-parse", "--abbrev-ref", "HEAD")
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M")
    exp_branch = f"rsi/{args.name}-{stamp}"
    ledger_path = Path(args.ledger)

    # 1. Hypothesize candidate change
    hypothesis: dict[str, Any] = {"name": args.name, "branch": exp_branch}
    if args.auto_spec_row_ms:
        log_text = target.run_remote("cat ~/dsgb10/service/logs/rank.0.log", timeout=30).stdout
        cal = parse_gpu_row_ms(log_text)
        start_path = REPO_ROOT / "start.sh"
        old_curve = extract_current_spec_row_ms(start_path.read_text())
        new_curve = cal["spec_row_ms"]
        hypothesis.update({
            "kind": "spec_row_ms_recalibration",
            "old_spec_row_ms": old_curve,
            "new_spec_row_ms": new_curve,
            "samples": cal["total_samples"],
            "counts": cal["counts"],
        })
        if old_curve == new_curve:
            print("[rsi] Curve already matches live telemetry; nothing to test.")
            return 0
    else:
        print("ERROR: Specify --auto-spec-row-ms (MVP track 2A).", file=sys.stderr)
        return 2

    # 2. Isolate on dedicated branch
    git("checkout", "-b", exp_branch)
    promoted = False
    rolled_back = False
    cand_gate1: dict[str, Any] = {}
    score: dict[str, Any] = {}
    gate2: dict[str, Any] = {}
    error_msg = ""

    try:
        start_path = REPO_ROOT / "start.sh"
        start_path.write_text(replace_spec_row_ms(start_path.read_text(), hypothesis["new_spec_row_ms"]))
        git("add", "start.sh")
        git("commit", "-m", f"rsi({args.name}): recalibrate --spec-row-ms to {hypothesis['new_spec_row_ms']}")

        # 3. Gate 0 (offline)
        run_gate0_offline(target, build_engine=False, build_frontend=False)

        # 4. Idle guard
        if not wait_for_idle(target, required_idle_s=args.idle_seconds, max_wait_s=args.max_idle_wait):
            raise RuntimeError("Idle guard aborted: cluster busy")

        # 5. Atomic snapshot of known-good binaries & config
        snapshot_last_good(target)

        # 6. Deploy candidate & restart with health watchdog
        target.rsync_to_remote([start_path], "")
        if not restart_and_wait_health(target, watchdog_s=120):
            raise RuntimeError("Candidate restart or /health watchdog failed")

        # 7. Gate 1
        cand_gate1 = run_gate1_live(
            target,
            smoothness_script=Path(args.smoothness_script),
            eot_script=Path(args.eot_script),
            decode_reps=args.decode_reps,
            c16_reps=args.c16_reps,
        )
        score = score_runtime(base, cand_gate1, min_gain=args.min_gain)
        print("[Gate 1 Score]", json.dumps(score, indent=2), flush=True)

        if not score["gate1_pass"]:
            raise RuntimeError(f"Gate 1 did not promote (scalar={score['scalar']}, vetoes={score['vetoes']})")

        # 8. Gate 2 (Quality gate for winners)
        if args.run_gate2:
            gate2 = run_gate2_humaneval(
                target,
                humaneval_script=Path(args.humaneval_script),
                min_pass=160,
            )
            print("[Gate 2 HumanEval-164]", json.dumps(gate2, indent=2), flush=True)
            if not gate2.get("ok"):
                raise RuntimeError(f"Gate 2 HumanEval failed: {gate2}")

        promoted = True
        print(f"[rsi] PROMOTED on branch {exp_branch} (scalar={score['scalar']})", flush=True)

    except Exception as exc:
        error_msg = str(exc)
        print(f"[rsi] REVERTING: {error_msg}", flush=True)
        rolled_back = rollback_last_good(target)
        git("checkout", orig_branch)
        if not args.keep_branch:
            git("branch", "-D", exp_branch, check=False)

    entry = {
        "kind": "experiment",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "hypothesis": hypothesis,
        "promoted": promoted,
        "rolled_back": rolled_back,
        "error": error_msg,
        "score": score,
        "gate1": cand_gate1,
        "gate2": gate2,
    }
    append_ledger(ledger_path, entry)
    print(f"[rsi] Ledger updated: {ledger_path}")
    return 0 if promoted else 1


def autopsy_tb4(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Synthesize failure modes across Terminal-Bench 4.1 summary JSONs to rank Track 1 RSI targets."""
    by_task: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        job = run.get("job", "unknown")
        for t in run.get("tasks") or []:
            by_task.setdefault(t["task"], []).append({"job": job, **t})

    ranked = []
    for task, entries in by_task.items():
        best_pct = max(float(e.get("pct", 0.0)) for e in entries)
        ever_passed = any(float(e.get("reward", 0.0)) >= 1.0 for e in entries)
        any_timeout = any(e.get("exc") == "AgentTimeoutError" or float(e.get("wall_m", 0.0)) >= 115.0 for e in entries)
        avg_wall = round(statistics.mean(float(e.get("wall_m", 0.0)) for e in entries), 1)
        avg_out = round(statistics.mean(int(e.get("out_tok", 0)) for e in entries))
        latest = entries[-1]
        missing = int(latest.get("total", 0)) - int(latest.get("passed", 0))
        if ever_passed and not any_timeout and best_pct >= 100.0:
            category = "passing_stable"
            priority = 0.0
        elif any_timeout:
            category = "timeout_or_budget_burn"
            priority = 95.0 + (100.0 - best_pct) * 0.5
        elif best_pct >= 75.0:
            category = "near_miss_high_leverage"
            priority = 80.0 + (100.0 - best_pct)
        else:
            category = "deep_logic_or_harness_gap"
            priority = 50.0 + (100.0 - best_pct) * 0.5
        ranked.append({
            "task": task,
            "category": category,
            "priority": round(priority, 1),
            "ever_passed": ever_passed,
            "any_timeout": any_timeout,
            "best_pct": best_pct,
            "latest_passed": f"{latest.get('passed', 0)}/{latest.get('total', 0)}",
            "missing_subtests": missing,
            "avg_wall_m": avg_wall,
            "avg_out_tok": avg_out,
        })
    ranked.sort(key=lambda x: (-x["priority"], x["missing_subtests"]))
    return {
        "n_runs": len(runs),
        "n_tasks": len(ranked),
        "top_targets": [r for r in ranked if r["priority"] > 0][:5],
        "all_tasks": ranked,
    }


def score_agentic(
    base: dict[str, Any],
    cand: dict[str, Any],
    anthropic_ok: bool,
    toolcheck_ok: bool,
    min_gain_pts: float = 3.0,
) -> dict[str, Any]:
    """Track 1 (Agentic / Bridge RSI) scalar + zero-regression veto gate (zero engine downtime)."""
    vetoes: list[str] = []
    if not anthropic_ok:
        vetoes.append("anthropiccheck_failed")
    if not toolcheck_ok:
        vetoes.append("toolcheck_failed")

    base_pass = {t["task"] for t in (base.get("tasks") or []) if float(t.get("reward", 0.0)) >= 1.0}
    cand_map = {t["task"]: t for t in (cand.get("tasks") or [])}
    regressed = [
        task for task in sorted(base_pass)
        if task in cand_map and float(cand_map[task].get("reward", 0.0)) < 1.0
    ]
    if regressed:
        vetoes.append(f"task_regressions:{','.join(regressed)}")

    def _s(r: dict[str, Any]) -> float:
        return float(r.get("macro_pct", 0.0)) + 5.0 * float(r.get("full_pass", 0)) - 0.1 * float(r.get("avg_wall_m", 0.0))

    s_base = round(_s(base), 2)
    s_cand = round(_s(cand), 2)
    delta = round(s_cand - s_base, 2)
    return {
        "base_scalar": s_base,
        "cand_scalar": s_cand,
        "delta_pts": delta,
        "min_gain_pts": min_gain_pts,
        "vetoes": vetoes,
        "promote": (len(vetoes) == 0) and (delta >= min_gain_pts),
    }


def cmd_autopsy_tb4(args: argparse.Namespace, _target: Target | None) -> int:
    runs = [json.loads(Path(p).read_text()) for p in args.files]
    report = autopsy_tb4(runs)
    print(json.dumps(report, indent=2))
    return 0


def cmd_eval_agentic(args: argparse.Namespace, target: Target) -> int:
    """Run zero-downtime Track 1 bridge/harness gates + score a TB4.1 candidate JSON against baseline."""
    key = target.api_key()
    env = dict(os.environ, API_URL=target.url, API_KEY=key, MODEL="DeepSeek-V4.1-Flash-1214")
    anth_ok = True
    if args.anthropic_script and Path(args.anthropic_script).is_file():
        r = subprocess.run([sys.executable, args.anthropic_script], env=env, text=True, capture_output=True, timeout=180)
        anth_ok = (r.returncode == 0)
    tool_ok = True
    if args.toolcheck_script and Path(args.toolcheck_script).is_file():
        r = subprocess.run([sys.executable, args.toolcheck_script], env=env, text=True, capture_output=True, timeout=120)
        tool_ok = (r.returncode == 0 and "OK:" in r.stdout)

    base = json.loads(Path(args.base_tb4).read_text())
    cand = json.loads(Path(args.cand_tb4).read_text())
    sc = score_agentic(base, cand, anthropic_ok=anth_ok, toolcheck_ok=tool_ok, min_gain_pts=args.min_gain_pts)
    entry = {
        "kind": "agentic_eval",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "name": args.name,
        "anthropic_ok": anth_ok,
        "toolcheck_ok": tool_ok,
        "score": sc,
        "promoted": sc["promote"],
    }
    append_ledger(Path(args.ledger), entry)
    print(json.dumps(entry, indent=2))
    return 0 if sc["promote"] else 1


def cmd_rollback(args: argparse.Namespace, target: Target) -> int:
    return 0 if rollback_last_good(target) else 1


def cmd_status(args: argparse.Namespace, target: Target) -> int:
    lpath = Path(args.ledger)
    if not lpath.is_file():
        print(f"No ledger yet at {lpath}")
        return 0
    lines = [json.loads(l) for l in lpath.read_text().splitlines() if l.strip()]
    for e in lines[-10:]:
        if e.get("kind") == "baseline":
            b = e.get("bench", {})
            s = e.get("smoothness", {})
            print(f"[baseline {e['timestamp_utc']}] c1_mean={b.get('c1_mean_tok_s')} c16={b.get('c16_decode_tok_s')} 20k_max={s.get('prefill_max_ms')}ms")
        else:
            sc = e.get("score", {})
            print(f"[exp {e['timestamp_utc']}] {e.get('hypothesis',{}).get('name')} promoted={e.get('promoted')} rolled_back={e.get('rolled_back')} scalar={sc.get('scalar')} vetoes={sc.get('vetoes')}")
    return 0


def cmd_selftest(_args: argparse.Namespace, _target: Target | None) -> int:
    sample_log = """
serve: req 10 drafts: 52 verify steps, 2.35 drafts; GPU ms by rows: 1: 19.00 (2) 2: 22.00 (10) 3: 25.00 (10) 4: 28.00 (10) 5: 30.00 (5) 6: 33.00 (10) 8: 39.00 (10)
serve: batch of 4: 4 steps; GPU ms by rows: 8: 99.99 (100)
"""
    cal = parse_gpu_row_ms(sample_log)
    assert cal["curve"] == [19.0, 22.0, 25.0, 28.0, 30.0, 33.0, 36.0, 39.0], cal
    fake_start = (
        '  max-speed)\n    ARGS+=("--spec-row-ms" "15.39,18.55,21.76,24.63,27.67,30.54,33.44,36.33")\n    ;;\n'
        '  balanced)\n    ARGS+=("--spec-row-ms" "19.94,22.97,26.20,29.49,34.34,37.73,42.51,44.84")\n    ;;\n'
    )
    assert extract_current_spec_row_ms(fake_start).startswith("19.94")
    s = replace_spec_row_ms(fake_start, cal["spec_row_ms"])
    assert "15.39,18.55" in s, "max-speed block must not be modified"
    assert extract_current_spec_row_ms(s) == cal["spec_row_ms"]
    base = {"bench": {"c1_mean_tok_s": 110.0, "c16_decode_tok_s": 335.0}, "smoothness": {"steady_p50_ms": 23.0, "prefill_max_ms": 235.0}}
    good = {
        "health_ok": True, "session_store_gib": 11.96, "smoke_ok": True, "ablit_ok": True,
        "wave12_ok": True, "eot_ok": True,
        "bench": {"c1_mean_tok_s": 113.0, "c16_decode_tok_s": 340.0},
        "smoothness": {"steady_p50_ms": 22.5, "steady_gt100": 0, "prefill_gt500": 0, "prefill_max_ms": 230.0},
    }
    sc = score_runtime(base, good, min_gain=1.01)
    assert sc["gate1_pass"], sc
    bad = dict(good, wave12_ok=False)
    assert not score_runtime(base, bad, min_gain=1.01)["gate1_pass"]
    tb_base = {"job": "b", "macro_pct": 80.0, "full_pass": 1, "avg_wall_m": 50.0, "tasks": [{"task": "t1", "reward": 1.0, "pct": 100.0, "passed": 6, "total": 6, "wall_m": 50.0, "out_tok": 10000}, {"task": "t2", "reward": 0.0, "pct": 85.0, "passed": 51, "total": 60, "wall_m": 50.0, "out_tok": 50000}]}
    tb_cand = {"job": "c", "macro_pct": 90.0, "full_pass": 2, "avg_wall_m": 45.0, "tasks": [{"task": "t1", "reward": 1.0, "pct": 100.0, "passed": 6, "total": 6, "wall_m": 45.0, "out_tok": 9000}, {"task": "t2", "reward": 1.0, "pct": 100.0, "passed": 60, "total": 60, "wall_m": 45.0, "out_tok": 40000}]}
    ag = score_agentic(tb_base, tb_cand, anthropic_ok=True, toolcheck_ok=True, min_gain_pts=3.0)
    assert ag["promote"] and ag["delta_pts"] > 10.0, ag
    aut = autopsy_tb4([tb_base])
    assert aut["top_targets"][0]["task"] == "t2", aut
    print("rsi_runner selftest: ALL PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Strictly-gated RSI runner MVP for 4x DGX Spark DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--ssh-host", default=os.environ.get("RSI_SSH_HOST", ""), help="Optional SSH host (e.g. user@spark1); empty = local")
    ap.add_argument("--remote-repo", default=os.environ.get("RSI_REMOTE_REPO", "~/projects/pico-ds41f"))
    ap.add_argument("--url", default=os.environ.get("RSI_URL", "http://127.0.0.1:8888"))
    ap.add_argument("--key-file", default=os.environ.get("RSI_KEY_FILE", ""))
    ap.add_argument("--api-key", default=os.environ.get("RSI_API_KEY", ""))
    ap.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    ap.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    ap.add_argument("--smoothness-script", default=os.environ.get("RSI_SMOOTHNESS_SCRIPT", "tools/validate/smoothness.py"))
    ap.add_argument("--eot-script", default=os.environ.get("RSI_EOT_SCRIPT", "tools/validate/end_of_turn.py"))
    ap.add_argument("--humaneval-script", default=os.environ.get("RSI_HUMANEVAL_SCRIPT", ""))
    ap.add_argument("--humaneval-jsonl", default=os.environ.get("RSI_HUMANEVAL_JSONL", ""))

    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    sub.add_parser("calibrate-curve")
    sub.add_parser("rollback")
    sub.add_parser("status")

    p_base = sub.add_parser("baseline")
    p_base.add_argument("--decode-reps", type=int, default=2)
    p_base.add_argument("--c16-reps", type=int, default=2)

    p_exp = sub.add_parser("run-experiment")
    p_exp.add_argument("--name", required=True)
    p_exp.add_argument("--auto-spec-row-ms", action="store_true")
    p_exp.add_argument("--idle-seconds", type=int, default=300)
    p_exp.add_argument("--max-idle-wait", type=int, default=900)
    p_exp.add_argument("--min-gain", type=float, default=1.010)
    p_exp.add_argument("--decode-reps", type=int, default=2)
    p_exp.add_argument("--c16-reps", type=int, default=2)
    p_exp.add_argument("--run-gate2", action="store_true")
    p_exp.add_argument("--keep-branch", action="store_true")

    p_aut = sub.add_parser("autopsy-tb4", help="Rank TB4.1 failure targets for Track 1 Agentic RSI")
    p_aut.add_argument("files", nargs="+", help="One or more TB4.1 result JSON files")

    p_ag = sub.add_parser("eval-agentic", help="Score a Track 1 Agentic/Bridge candidate (zero engine downtime)")
    p_ag.add_argument("--name", required=True)
    p_ag.add_argument("--base-tb4", required=True)
    p_ag.add_argument("--cand-tb4", required=True)
    p_ag.add_argument("--anthropic-script", default=os.environ.get("RSI_ANTHROPIC_SCRIPT", ""))
    p_ag.add_argument("--toolcheck-script", default=os.environ.get("RSI_TOOLCHECK_SCRIPT", ""))
    p_ag.add_argument("--min-gain-pts", type=float, default=3.0)

    args = ap.parse_args()
    if args.cmd == "selftest":
        return cmd_selftest(args, None)
    if args.cmd == "autopsy-tb4":
        return cmd_autopsy_tb4(args, None)

    target = Target(
        ssh_host=args.ssh_host or None,
        remote_repo=args.remote_repo,
        url=args.url,
        key_file=args.key_file or None,
        api_key=args.api_key or None,
    )
    dispatch = {
        "calibrate-curve": cmd_calibrate_curve,
        "baseline": cmd_baseline,
        "run-experiment": cmd_run_experiment,
        "eval-agentic": cmd_eval_agentic,
        "rollback": cmd_rollback,
        "status": cmd_status,
    }
    return dispatch[args.cmd](args, target)


if __name__ == "__main__":
    raise SystemExit(main())
