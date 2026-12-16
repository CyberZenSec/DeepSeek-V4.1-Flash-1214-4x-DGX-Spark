#!/usr/bin/env python3
"""Feed corpus.jsonl sequences into Pico v2 started with DSGB10_FEAT_DUMP=<dir> DSGB10_FEAT_RANK=0
so prefill.cu writes c*.bin (tokens, main_hidden[L37..39], yraw[L39]) for every full sequence.
Records manifest.json mapping each sequence's metadata (split, category, thinking, prompt_tokens)
to its dumped chunk files.
"""
import glob
import json
import os
import struct
import sys
import time
import urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8888/v1/chat/completions"
CORPUS = os.path.expanduser(sys.argv[2] if len(sys.argv) > 2 else "~/dspark-train/corpus.jsonl")
FEAT_DIR = os.path.expanduser(sys.argv[3] if len(sys.argv) > 3 else "~/dspark-train/feats")
MODEL = os.environ.get("DSGB10_MODEL", "DeepSeek-V4.1-Flash-1017")
KEY = open(os.path.expanduser(os.environ.get("DSGB10_KEY_FILE", "~/api-key"))).read().strip()

def post(body):
    req = urllib.request.Request(
        URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())

def chunk_info(path):
    with open(path, "rb") as f:
        hdr = struct.unpack("<8i", f.read(32))
    assert hdr[0] == 0x44465432, f"Bad magic in {path}: {hex(hdr[0])}"
    return {"file": os.path.basename(path), "a": hdr[1], "M": hdr[2], "rq": hdr[3]}

def main():
    os.makedirs(FEAT_DIR, exist_ok=True)
    existing = sorted(glob.glob(os.path.join(FEAT_DIR, "c*.bin")))
    if existing:
        print(f"ERROR: {FEAT_DIR} already has {len(existing)} c*.bin files; clean it first!", flush=True)
        sys.exit(2)

    records = []
    with open(CORPUS, "r") as f:
        for line in f:
            r = json.loads(line)
            if r.get("completion_tokens", 0) >= 64:
                records.append(r)

    print(f"Dumping features for {len(records)} sequences into {FEAT_DIR} ...", flush=True)
    seen = set()
    manifest = []
    tot_tok = 0
    t0 = time.perf_counter()

    for idx, r in enumerate(records):
        # Build [user, assistant] so dsfront renders the exact 1017 template including
        # reasoning_content (after_last_user=True so drop_thinking keeps reasoning_content!).
        asst = {"role": "assistant", "content": r["content"]}
        if r["thinking"] and r.get("reasoning_content"):
            asst["reasoning_content"] = r["reasoning_content"]
        msgs = [
            {"role": "user", "content": r["prompt"]},
            asst,
        ]
        body = {
            "model": MODEL,
            "messages": msgs,
            "max_tokens": 1,
            "temperature": 0.0,
            "chat_template_kwargs": {"thinking": bool(r["thinking"])},
        }
        try:
            resp = post(body)
        except Exception as e:
            print(f"ERR seq id={r['id']}: {e}", flush=True)
            continue

        now_files = sorted(glob.glob(os.path.join(FEAT_DIR, "c*.bin")))
        new_files = [p for p in now_files if p not in seen]
        for p in new_files:
            seen.add(p)

        chunks = [chunk_info(p) for p in new_files]
        if not chunks or chunks[0]["a"] != 0:
            print(f"WARN seq id={r['id']}: unexpected chunks={chunks}", flush=True)
            continue

        seq_len = sum(c["M"] for c in chunks)
        tot_tok += seq_len
        manifest.append({
            "id": r["id"],
            "split": r["split"],
            "category": r["category"],
            "thinking": bool(r["thinking"]),
            "prompt_tokens": int(r["prompt_tokens"]),
            "completion_tokens": int(r["completion_tokens"]),
            "seq_len": seq_len,
            "chunks": chunks,
        })
        if (idx + 1) % 25 == 0 or (idx + 1) == len(records):
            el = time.perf_counter() - t0
            print(f"[{idx+1}/{len(records)}] seqs={len(manifest)} tok={tot_tok} "
                  f"rate={tot_tok/max(el,1e-3):.0f} tok/s elapsed={el:.1f}s", flush=True)

    man_path = os.path.join(FEAT_DIR, "manifest.json")
    with open(man_path, "w") as f:
        json.dump(manifest, f, indent=2)
    el = time.perf_counter() - t0
    print(f"DUMP_DONE seqs={len(manifest)} total_tokens={tot_tok} in {el:.1f}s ({tot_tok/max(el,1e-3):.0f} tok/s)", flush=True)

if __name__ == "__main__":
    main()
