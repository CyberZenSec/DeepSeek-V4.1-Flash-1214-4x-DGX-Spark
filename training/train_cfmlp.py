#!/usr/bin/env python3
"""Recalibrate DSGB10_CF_MLP (15 -> 64 -> 5 residual confidence MLP) from DSGB10_STEP_LOG JSONL
specifically for the live Wave 3 (RELAX_P + MOE_PRUNE + DSpark) acceptance distribution.
Exact float32 layout matching engine/dspark/dspark.cu lines 571-581:
  mu[15], sd[15], w1[64*15], b1[64], w2[5*64], b2[5], a[5] = 1384 float32 words (5536 bytes).
"""
import json
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F

LOG_PATH = os.path.expanduser(sys.argv[1])
OUT_BIN = os.path.expanduser(sys.argv[2])
SHIPPED_BIN = os.path.expanduser(sys.argv[3] if len(sys.argv) > 3 else "~/cfmlp_cml.bin")

def load_bin(path):
    w = np.fromfile(path, dtype=np.float32)
    assert len(w) == 1384, f"Expected 1384 floats, got {len(w)}"
    o = 0
    def take(n):
        nonlocal o
        v = w[o : o + n]; o += n; return v
    return {
        "mu": take(15), "sd": take(15),
        "w1": take(64 * 15).reshape(64, 15), "b1": take(64),
        "w2": take(5 * 64).reshape(5, 64), "b2": take(5), "a": take(5),
    }

def eval_bin(W, X, Y, M):
    c = X[:, :5]
    h = np.maximum(((X - W["mu"]) / W["sd"]) @ W["w1"].T + W["b1"], 0.0)
    q = W["a"] * c + h @ W["w2"].T + W["b2"]
    bce = float((M * (np.logaddexp(0.0, q) - Y * q)).sum() / max(M.sum(), 1.0))
    return bce, q

def main():
    reqs = []
    with open(LOG_PATH, "r") as f:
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
                    y[j] = 1.0; m[j] = 1.0
                elif j == acc:
                    m[j] = 1.0
            X.append(a["cf"][:15]); Y.append(y); M.append(m); RQ.append(qi)

    X = np.array(X, np.float32); Y = np.array(Y, np.float32); M = np.array(M, np.float32); RQ = np.array(RQ)
    print(f"Loaded {len(reqs)} reqs, {len(X)} anchors, {int(M.sum())} labelled depth rows", flush=True)
    print("  labelled per depth:", M.sum(0).astype(int).tolist(),
          "hit rate per depth:", (Y.sum(0) / np.maximum(M.sum(0), 1)).round(4).tolist(), flush=True)

    # Split 85% train / 15% val by request id
    n_req = max(int(RQ.max()) + 1, 1)
    cut = int(n_req * 0.85)
    tr = RQ < cut
    va = ~tr
    Xt, Yt, Mt = X[tr], Y[tr], M[tr]
    Xv, Yv, Mv = X[va], Y[va], M[va]

    # Compare baseline shipped cfmlp_cml.bin on val
    if os.path.exists(SHIPPED_BIN):
        W0 = load_bin(SHIPPED_BIN)
        bce0, _ = eval_bin(W0, Xv, Yv, Mv)
        bce_raw = float((Mv * (np.logaddexp(0.0, Xv[:, :5]) - Yv * Xv[:, :5])).sum() / max(Mv.sum(), 1.0))
        print(f"Val BCE: raw_shipped_head={bce_raw:.4f}, old_cfmlp_cml={bce0:.4f}", flush=True)

    mu = Xt.mean(0).astype(np.float32)
    sd = (Xt.std(0) + 1e-6).astype(np.float32)

    torch.manual_seed(42)
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = torch.nn.Linear(15, 64)
            self.l2 = torch.nn.Linear(64, 5)
            self.a = torch.nn.Parameter(torch.ones(5))
            torch.nn.init.zeros_(self.l2.weight)
            torch.nn.init.zeros_(self.l2.bias)
        def forward(self, x, c):
            return self.a * c + self.l2(torch.relu(self.l1(x)))

    net = Net()
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.02)
    Xtn = torch.from_numpy((Xt - mu) / sd)
    Ct, Yt_, Mt_ = torch.from_numpy(Xt[:, :5]), torch.from_numpy(Yt), torch.from_numpy(Mt)
    Xvn = torch.from_numpy((Xv - mu) / sd)
    Cv, Yv_, Mv_ = torch.from_numpy(Xv[:, :5]), torch.from_numpy(Yv), torch.from_numpy(Mv)

    def bce_loss(x, c, y, m):
        return (F.binary_cross_entropy_with_logits(net(x, c), y, reduction="none") * m).sum() / m.sum().clamp_min(1.0)

    best = (99.0, None)
    bs = 1024
    epochs = 25
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4e-3, total_steps=epochs * max(1, (len(Xt) + bs - 1) // bs))
    for ep in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), bs):
            b = perm[i : i + bs]
            l = bce_loss(Xtn[b], Ct[b], Yt_[b], Mt_[b])
            opt.zero_grad(); l.backward(); opt.step(); sched.step()
        with torch.no_grad():
            vl = bce_loss(Xvn, Cv, Yv_, Mv_).item()
        if vl < best[0]:
            best = (vl, {k: v.clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[1])
    sdct = net.state_dict()
    words = np.concatenate([
        mu.astype(np.float32),
        sd.astype(np.float32),
        sdct["l1.weight"].numpy().astype(np.float32).reshape(-1),
        sdct["l1.bias"].numpy().astype(np.float32).reshape(-1),
        sdct["l2.weight"].numpy().astype(np.float32).reshape(-1),
        sdct["l2.bias"].numpy().astype(np.float32).reshape(-1),
        sdct["a"].numpy().astype(np.float32).reshape(-1),
    ])
    assert len(words) == 1384, f"Expected 1384 words, got {len(words)}"
    words.tofile(OUT_BIN)
    W1 = load_bin(OUT_BIN)
    bce1, _ = eval_bin(W1, Xv, Yv, Mv)
    print(f"Saved {OUT_BIN} ({len(words)*4} bytes) | Val BCE new_cfmlp_wave3={bce1:.4f}", flush=True)

if __name__ == "__main__":
    main()
