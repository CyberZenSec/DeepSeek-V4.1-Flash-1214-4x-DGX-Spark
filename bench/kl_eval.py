#!/usr/bin/env python3
"""Exact Perplexity & KL-Divergence evaluator using Pico's built-in DSGB10_STEP_LOG + DSGB10_FORCE_NTOP=20.

Usage:
  python3 kl_eval.py collect <url> <out_responses_json>   # Sends 12 fixed prompts (engine logs exact top-20 to STEP_LOG)
  python3 kl_eval.py compare <lossless_step_log.jsonl> <wave3_step_log.jsonl> <out_json>
"""
import json
import math
import os
import sys
import urllib.request

KL_PROMPTS = [
    "Explain the physical principles behind superconductivity and the Meissner effect in three concise paragraphs.",
    "Write a Python implementation of Dijkstra's shortest path algorithm using heapq with clear comments.",
    "Derive the quadratic formula by completing the square on ax^2 + bx + c = 0.",
    "Compare synchronous and asynchronous I/O multiplexing in Linux (select, poll, epoll, io_uring).",
    "Explain how RSA public-key encryption generates keys and why factoring large semiprimes secures it.",
    "Write a Rust function that merges two sorted slices into a new Vec without unsafe code.",
    "Summarize the causes and consequences of the 1973 oil crisis in four concise points.",
    "Explain how transformer multi-head self-attention projects queries, keys, and values.",
    "Solve the linear system 2x + 3y = 13 and 5x - y = 7 step by step.",
    "Explain why floating-point addition is not associative and give a concrete IEEE-754 example.",
    "Write a SQL query using a window function to compute a 7-day rolling average of daily revenue.",
    "Describe the lifecycle of a star like the Sun from main sequence to white dwarf.",
]

def collect(url, out_json):
    key = open(os.path.expanduser(os.environ.get("DSGB10_KEY_FILE", "~/api-key"))).read().strip()
    model = os.environ.get("DSGB10_MODEL", "DeepSeek-V4.1-Flash-1017")
    res = []
    for i, p in enumerate(KL_PROMPTS):
        body = {
            "model": model,
            "messages": [{"role": "user", "content": p}],
            "max_tokens": 192,
            "temperature": 0.0,
            "chat_template_kwargs": {"thinking": False},
        }
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        with urllib.request.urlopen(req, timeout=180) as r:
            d = json.loads(r.read())
        res.append({"idx": i, "content": d["choices"][0]["message"]["content"], "usage": d["usage"]})
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(f"KL_COLLECT_DONE {len(res)} prompts -> {out_json}", flush=True)


def parse_step_log(path):
    """Reconstruct accepted token stream per request: list of [(pos, token, logprob, top_ids, top_lps), ...]."""
    reqs = []
    with open(path, "r") as f:
        for ln in f:
            try:
                r = json.loads(ln)
            except Exception:
                continue
            if "req" in r:
                reqs.append([])
            elif reqs:
                n_acc = int(r["n"])
                p0 = int(r["p"])
                outs = r["out"]
                lps = r["lp"]
                tis = r.get("ti") or []
                tls = r.get("tl") or []
                for j in range(min(n_acc, len(outs))):
                    reqs[-1].append({
                        "pos": p0 + j,
                        "tok": int(outs[j]),
                        "lp": float(lps[j]),
                        "ti": tis[j] if j < len(tis) else [],
                        "tl": tls[j] if j < len(tls) else [],
                    })
    return reqs


def compare(ref_log, cand_log, out_json):
    ref_reqs = parse_step_log(ref_log)
    cand_reqs = parse_step_log(cand_log)
    n_req = min(len(ref_reqs), len(cand_reqs))
    assert n_req > 0, f"Empty step logs: ref={len(ref_reqs)} cand={len(cand_reqs)}"

    ref_nll = cand_nll = 0.0
    ref_tok = cand_tok = 0
    agree_all = tot_all = 0
    kl_matched_sum = 0.0
    kl_matched_n = 0
    kl_first_sum = 0.0
    kl_first_n = 0
    prefix_match_lens = []

    for ri in range(n_req):
        ra, rb = ref_reqs[ri], cand_reqs[ri]
        ref_nll += sum(-x["lp"] for x in ra)
        ref_tok += len(ra)
        cand_nll += sum(-x["lp"] for x in rb)
        cand_tok += len(rb)

        L = min(len(ra), len(rb))
        still_matched = True
        pm = 0
        for j in range(L):
            tot_all += 1
            same_tok = (ra[j]["tok"] == rb[j]["tok"])
            if same_tok:
                agree_all += 1
            if still_matched:
                # Identical prefix context at position j -> exact KL(P_ref || P_cand) over top-20!
                qa = dict(zip(ra[j]["ti"], ra[j]["tl"]))
                qb = dict(zip(rb[j]["ti"], rb[j]["tl"]))
                if qa and qb:
                    min_qb = min(qb.values()) - 1.5
                    # Renormalize ref top-20 distribution
                    za = sum(math.exp(v) for v in qa.values())
                    kl = 0.0
                    for tok, lpa in qa.items():
                        pa = math.exp(lpa) / za
                        lpb = qb.get(tok, min_qb)
                        kl += pa * (lpa - lpb)
                    kl = max(0.0, kl)
                    kl_matched_sum += kl
                    kl_matched_n += 1
                    if j == 0:
                        kl_first_sum += kl
                        kl_first_n += 1
                if same_tok:
                    pm += 1
                else:
                    still_matched = False
        prefix_match_lens.append(pm)

    ref_ppl = math.exp(ref_nll / max(ref_tok, 1))
    cand_ppl = math.exp(cand_nll / max(cand_tok, 1))
    res = {
        "n_prompts": n_req,
        "lossless_tokens": ref_tok,
        "wave3_tokens": cand_tok,
        "lossless_mean_nll": round(ref_nll / max(ref_tok, 1), 5),
        "wave3_mean_nll": round(cand_nll / max(cand_tok, 1), 5),
        "lossless_perplexity": round(ref_ppl, 4),
        "wave3_perplexity": round(cand_ppl, 4),
        "perplexity_delta": round(cand_ppl - ref_ppl, 4),
        "perplexity_rel_pct": round(100.0 * (cand_ppl - ref_ppl) / max(ref_ppl, 1e-6), 2),
        "matched_prefix_kl_nats": round(kl_matched_sum / max(kl_matched_n, 1), 5),
        "matched_prefix_tokens": kl_matched_n,
        "prefill_first_tok_kl_nats": round(kl_first_sum / max(kl_first_n, 1), 5),
        "exact_prefix_match_mean_tok": round(sum(prefix_match_lens) / max(len(prefix_match_lens), 1), 1),
        "exact_prefix_match_per_prompt": prefix_match_lens,
        "position_token_agree_pct": round(100.0 * agree_all / max(tot_all, 1), 2),
    }
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        raise SystemExit("Usage: kl_eval.py collect|compare ...")
