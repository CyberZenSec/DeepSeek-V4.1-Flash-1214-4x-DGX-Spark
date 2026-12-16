#!/usr/bin/env python3
"""Tier 2 Nighttime Dreaming (DEFAULT): Lossless Nightly Drafter & CF-MLP Specialization.

ZERO downtime, 0% model weight risk, 100% output-lossless (0.00000 nats KL).
Trains a fresh 15->64->5 residual Confidence MLP (1384 float32 words, exact match to
engine/dspark/dspark.cu) from DSGB10_STEP_LOG acceptance traces and promotes it across
spark1..4 ONLY when held-out Val BCE strictly improves over the active CF-MLP.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import random
import shutil
import struct
import subprocess
from pathlib import Path


def load_cfmlp_bin(path: Path) -> dict:
    raw = path.read_bytes()
    if len(raw) != 1384 * 4:
        raise ValueError(f"{path}: expected {1384*4} bytes, got {len(raw)}")
    w = list(struct.unpack("<1384f", raw))
    o = 0

    def take(n):
        nonlocal o
        v = w[o : o + n]
        o += n
        return v

    return {
        "mu": take(15),
        "sd": take(15),
        "w1": [take(15) for _ in range(64)],
        "b1": take(64),
        "w2": [take(64) for _ in range(5)],
        "b2": take(5),
        "a": take(5),
    }


def save_cfmlp_bin(path: Path, W: dict) -> None:
    words: list[float] = []
    words.extend(W["mu"])
    words.extend(W["sd"])
    for row in W["w1"]:
        words.extend(row)
    words.extend(W["b1"])
    for row in W["w2"]:
        words.extend(row)
    words.extend(W["b2"])
    words.extend(W["a"])
    assert len(words) == 1384
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<1384f", *words))


def eval_cfmlp_pure(W: dict, X: list[list[float]], Y: list[list[float]], M: list[list[float]]) -> float:
    loss = 0.0
    tot = 0.0
    mu, sd, w1, b1, w2, b2, a_v = W["mu"], W["sd"], W["w1"], W["b1"], W["w2"], W["b2"], W["a"]
    for x, y, m in zip(X, Y, M):
        xn = [(x[k] - mu[k]) / sd[k] for k in range(15)]
        h = []
        for i in range(64):
            s = b1[i]
            wi = w1[i]
            for k in range(15):
                s += wi[k] * xn[k]
            h.append(s if s > 0.0 else 0.0)
        for j in range(5):
            if m[j] == 0.0:
                continue
            q = a_v[j] * x[j] + b2[j]
            wj = w2[j]
            for i in range(64):
                if h[i] > 0.0:
                    q += wj[i] * h[i]
            lae = q + math.log1p(math.exp(-q)) if q > 0.0 else math.log1p(math.exp(q))
            loss += lae - y[j] * q
            tot += 1.0
    return loss / max(tot, 1.0)


def parse_step_log(step_log_path: Path):
    reqs: list[list[dict]] = []
    if not step_log_path.is_file():
        return [], [], [], []
    with open(step_log_path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if "req" in r:
                reqs.append([])
            elif reqs:
                reqs[-1].append(r)
    X, Y, M, RQ = [], [], [], []
    for qi, st in enumerate(reqs):
        for a, b in zip(st[:-1], st[1:]):
            if "cf" not in a or len(a["cf"]) < 15:
                continue
            k_ver = b["R"] - 1
            if k_ver <= 0 or b["in"][1 : 1 + k_ver] != a["d"][:k_ver]:
                continue
            acc = b["n"] - 1
            y = [0.0] * 5
            m = [0.0] * 5
            for j in range(min(k_ver, 5)):
                if j < acc:
                    y[j] = 1.0
                    m[j] = 1.0
                elif j == acc:
                    m[j] = 1.0
            X.append([float(v) for v in a["cf"][:15]])
            Y.append(y)
            M.append(m)
            RQ.append(qi)
    return X, Y, M, RQ


def _train_cfmlp_pure_python(Xt, Yt, Mt, Xv, Yv, Mv, epochs: int = 16) -> dict:
    n = len(Xt)
    mu = [sum(row[k] for row in Xt) / n for k in range(15)]
    sd = [math.sqrt(sum((row[k] - mu[k]) ** 2 for row in Xt) / n) + 1e-6 for k in range(15)]
    rng = random.Random(42)
    scale1 = math.sqrt(2.0 / 15.0) * 0.5
    w1 = [[rng.gauss(0.0, scale1) for _ in range(15)] for _ in range(64)]
    b1 = [0.0] * 64
    w2 = [[0.0] * 64 for _ in range(5)]
    b2 = [0.0] * 5
    a_v = [1.0] * 5

    Xtn = [[(row[k] - mu[k]) / sd[k] for k in range(15)] for row in Xt]
    idxs = list(range(n))
    best_val = 999.0
    best_W = None
    lr = 0.015
    wd = 1e-4

    step_cap = min(n, 3000)
    bs = 128
    for ep in range(epochs):
        rng.shuffle(idxs)
        ep_lr = lr * (0.5 * (1.0 + math.cos(math.pi * ep / max(epochs, 1))))
        for s0 in range(0, step_cap, bs):
            batch = idxs[s0 : s0 + bs]
            gw1 = [[0.0] * 15 for _ in range(64)]
            gb1 = [0.0] * 64
            gw2 = [[0.0] * 64 for _ in range(5)]
            gb2 = [0.0] * 5
            ga = [0.0] * 5
            cnt = 0.0
            for idx in batch:
                xn = Xtn[idx]
                xr = Xt[idx]
                yr = Yt[idx]
                mr = Mt[idx]
                h = [0.0] * 64
                for i in range(64):
                    s = b1[i]
                    wi = w1[i]
                    for k in range(15):
                        s += wi[k] * xn[k]
                    if s > 0.0:
                        h[i] = s
                dh = [0.0] * 64
                for j in range(5):
                    if mr[j] == 0.0:
                        continue
                    q = a_v[j] * xr[j] + b2[j]
                    wj = w2[j]
                    for i in range(64):
                        if h[i] > 0.0:
                            q += wj[i] * h[i]
                    p = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, q))))
                    dq = p - yr[j]
                    ga[j] += dq * xr[j]
                    gb2[j] += dq
                    for i in range(64):
                        if h[i] > 0.0:
                            gw2[j][i] += dq * h[i]
                            dh[i] += dq * wj[i]
                    cnt += 1.0
                for i in range(64):
                    if h[i] > 0.0 and dh[i] != 0.0:
                        gb1[i] += dh[i]
                        gwi = gw1[i]
                        di = dh[i]
                        for k in range(15):
                            gwi[k] += di * xn[k]
            if cnt <= 0.0:
                continue
            inv = ep_lr / cnt
            for j in range(5):
                a_v[j] -= inv * ga[j]
                b2[j] -= inv * gb2[j]
                for i in range(64):
                    w2[j][i] = w2[j][i] * (1.0 - ep_lr * wd) - inv * gw2[j][i]
            for i in range(64):
                b1[i] -= inv * gb1[i]
                for k in range(15):
                    w1[i][k] = w1[i][k] * (1.0 - ep_lr * wd) - inv * gw1[i][k]
        cand = {
            "mu": list(mu), "sd": list(sd),
            "w1": [list(r) for r in w1], "b1": list(b1),
            "w2": [list(r) for r in w2], "b2": list(b2), "a": list(a_v),
        }
        vl = eval_cfmlp_pure(cand, Xv, Yv, Mv)
        if vl < best_val:
            best_val = vl
            best_W = cand
    return best_W


def run_tier2(cfg: dict, *, dry_run: bool = False) -> dict:
    paths = cfg["paths"]
    t2 = cfg.get("tier2_drafter", {})
    ep = cfg["endpoint"]

    step_log = Path(os.path.expanduser(t2.get("step_log_path", "~/dspark-train/step_log_w12.jsonl")))
    active_bin = Path(os.path.expanduser(paths["cfmlp_active"]))
    state_dir = Path(os.path.expanduser(paths["state_dir"])) / "drafter"
    state_dir.mkdir(parents=True, exist_ok=True)

    X, Y, M, RQ = parse_step_log(step_log)
    if len(X) < 100:
        return {
            "tier": 2,
            "status": "skipped_insufficient_traces",
            "downtime_s": 0.0,
            "anchors": len(X),
            "promoted": False,
            "dry_run": dry_run,
        }

    n_req = max(max(RQ) + 1, 1)
    cut = max(1, int(n_req * 0.85))
    Xt = [x for x, q in zip(X, RQ) if q < cut]
    Yt = [y for y, q in zip(Y, RQ) if q < cut]
    Mt = [m for m, q in zip(M, RQ) if q < cut]
    Xv = [x for x, q in zip(X, RQ) if q >= cut]
    Yv = [y for y, q in zip(Y, RQ) if q >= cut]
    Mv = [m for m, q in zip(M, RQ) if q >= cut]
    if not Xv:
        Xv, Yv, Mv = Xt[-200:], Yt[-200:], Mt[-200:]

    old_bce = eval_cfmlp_pure(load_cfmlp_bin(active_bin), Xv, Yv, Mv) if active_bin.is_file() else 999.0
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
    cand_bin = state_dir / f"cfmlp_dream_{stamp}.bin"

    trained_via = "pure_python"
    W_cand = None
    laya_py = Path(os.path.expanduser("~/laya-serve/venv/bin/python"))
    train_script = Path(os.path.expanduser("~/dspark-train/train_cfmlp.py"))
    if laya_py.is_file() and train_script.is_file():
        r = subprocess.run([str(laya_py), str(train_script), str(step_log), str(cand_bin), str(active_bin)], capture_output=True, text=True)
        if r.returncode == 0 and cand_bin.is_file():
            W_cand = load_cfmlp_bin(cand_bin)
            trained_via = "torch_host"
    if W_cand is None:
        W_cand = _train_cfmlp_pure_python(Xt, Yt, Mt, Xv, Yv, Mv, epochs=min(int(t2.get("train_epochs", 16)), 16))
        save_cfmlp_bin(cand_bin, W_cand)

    new_bce = eval_cfmlp_pure(W_cand, Xv, Yv, Mv)
    gain = old_bce - new_bce
    min_gain = float(t2.get("min_val_bce_improvement", 0.002))
    promoted = False

    if gain >= min_gain and not dry_run:
        backup = state_dir / f"cfmlp_prev_{stamp}.bin"
        if active_bin.is_file():
            shutil.copy2(active_bin, backup)
        shutil.copy2(cand_bin, active_bin)
        for w in ep.get("workers", []):
            subprocess.run(["scp", "-q", str(active_bin), f"{w}:{active_bin}"], check=False)
        promoted = True

    return {
        "tier": 2,
        "status": "promoted" if promoted else "kept_active",
        "downtime_s": 0.0,
        "kl_delta_nats": 0.0,
        "anchors": len(X),
        "val_anchors": len(Xv),
        "old_val_bce": round(old_bce, 4),
        "cand_val_bce": round(new_bce, 4),
        "bce_improvement": round(gain, 4),
        "trained_via": trained_via,
        "candidate_bin": str(cand_bin),
        "promoted": promoted,
        "dry_run": dry_run,
    }
