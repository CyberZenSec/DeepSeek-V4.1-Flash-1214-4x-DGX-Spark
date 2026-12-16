#!/bin/bash
# Download DeepSeek-V4.1-Flash-1214 (official or Blackfrost-AI/Ablagent native FP8 DWM a4.0
# wo_b L14-39 overlay; legacy 1017 Keys wo_b L10-35 supported when MODEL_REPO contains 1017),
# convert into per-rank .dsw files, pack Engram tables, and distribute across all 4 DGX Sparks.
#
# Usage (from rank 0 after ./build.sh):
#   ./prepare-weights.sh [--official | --abliterated] [--skip-distribute]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
SRC="$ROOT/ds41f-4xgx10-switchless"
[ -f "$ROOT/.env" ] && source "$ROOT/.env"

VARIANT="${MODEL_VARIANT:-official}"
SKIP_DISTRIBUTE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --official) VARIANT="official"; shift ;;
    --abliterated) VARIANT="abliterated"; shift ;;
    --skip-distribute) SKIP_DISTRIBUTE=1; shift ;;
    *) echo "Usage: $0 [--official | --abliterated] [--skip-distribute]"; exit 2 ;;
  esac
done

DATA_DIR="${DATA_DIR:-$HOME/dsgb10}"
FLEET_CONF="${FLEET_CONF:-$ROOT/fleet.conf}"
if [ ! -f "$FLEET_CONF" ]; then
  echo "ERROR: $FLEET_CONF not found. Copy fleet.conf.example -> fleet.conf first."
  exit 1
fi
# shellcheck disable=SC1090
source "$FLEET_CONF"

test -x "$SRC/engine/build/weights/dsw_convert" || { echo "Run ./build.sh first"; exit 1; }
test -x "$SRC/engine/build/engram/engram_pack" || { echo "Run ./build.sh first"; exit 1; }

HF_BIN="$(command -v hf || command -v huggingface-cli || true)"
if [ -z "$HF_BIN" ]; then
  echo "ERROR: Install huggingface_hub CLI first: pip install -U huggingface_hub"
  exit 1
fi

OFFICIAL_DIR="$DATA_DIR/ckpt-official"
mkdir -p "$DATA_DIR/weights" "$DATA_DIR/engram-src" "$DATA_DIR/engram" \
         "$DATA_DIR/spill" "$DATA_DIR/logs" "$DATA_DIR/service" "$DATA_DIR/bin"

MODEL_REPO="${MODEL_REPO:-deepseek-ai/DeepSeek-V4.1-Flash-1214}"
echo "=== [1/4] Downloading $MODEL_REPO ==="
if [ "$(basename "$HF_BIN")" = "hf" ]; then
  "$HF_BIN" download "$MODEL_REPO" --local-dir "$OFFICIAL_DIR"
else
  "$HF_BIN" download "$MODEL_REPO" --local-dir "$OFFICIAL_DIR"
fi

CKPT_FOR_CONVERT="$OFFICIAL_DIR"
if [ "$VARIANT" = "abliterated" ]; then
  VIEW="$DATA_DIR/ckpt-ablit"
  rm -rf "$VIEW"
  mkdir -p "$VIEW"

  if [[ "$MODEL_REPO" == *"1017"* ]]; then
    echo "=== [1b/4] Downloading legacy 1017 Keys abliterated wo_b L10-35 overlay ==="
    ABLIT_DL="$DATA_DIR/ckpt-ablit-overlay-1017"
    mkdir -p "$ABLIT_DL"
    "$HF_BIN" download drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated \
      wo_b_l10_35_1017.safetensors --local-dir "$ABLIT_DL"

    find "$OFFICIAL_DIR" -mindepth 1 -maxdepth 1 -printf '%f\n' | while read -r name; do
      [ "$name" = "model.safetensors.index.json" ] && continue
      ln -sfn "$OFFICIAL_DIR/$name" "$VIEW/$name"
    done
    ln -sfn "$ABLIT_DL/wo_b_l10_35_1017.safetensors" "$VIEW/wo_b_l10_35_1017.safetensors"

    python3 - "$OFFICIAL_DIR/model.safetensors.index.json" "$VIEW/model.safetensors.index.json" <<'PY'
import json, sys
src, dst = sys.argv[1], sys.argv[2]
idx = json.load(open(src))
wm = idx["weight_map"]
changed = 0
for key in list(wm):
    parts = key.split(".")
    if len(parts) >= 4 and parts[0] == "layers" and parts[2] == "attn" and parts[3] == "wo_b":
        layer = int(parts[1])
        if 10 <= layer <= 35:
            wm[key] = "wo_b_l10_35_1017.safetensors"
            changed += 1
if changed != 52:
    raise SystemExit(f"Expected 52 wo_b redirects, got {changed}")
json.dump(idx, open(dst, "w"))
print(f"Created 1017 abliterated overlay index ({changed} wo_b L10-35 redirects)")
PY
  else
    echo "=== [1b/4] Building Blackfrost-AI/Ablagent 1214 native FP8 DWM overlay (L14-L39 wo_b, alpha=4.0, CPU-only) ==="
    ABLAGENT_REPO="${ABLAGENT_REPO:-https://github.com/Blackfrost-AI/Ablagent.git}"
    ABLAGENT_RECIPE="${ABLAGENT_RECIPE:-recipes/deepseek-v4.1-flash-1214-a4.0}"
    ABLAGENT_DIR="$DATA_DIR/ablagent-1214-a4.0"
    OVERLAY_DIR="$DATA_DIR/ckpt-ablit-overlay-1214-a4.0"
    WORK_DIR="$DATA_DIR/work-ablit-1214-a4.0"
    mkdir -p "$WORK_DIR"

    if [ ! -d "$ABLAGENT_DIR/$ABLAGENT_RECIPE" ]; then
      rm -rf "$ABLAGENT_DIR"
      git clone --depth 1 --filter=blob:none --sparse "$ABLAGENT_REPO" "$ABLAGENT_DIR"
      git -C "$ABLAGENT_DIR" sparse-checkout set "$ABLAGENT_RECIPE"
    fi

    PACK_DIR="$ABLAGENT_DIR/$ABLAGENT_RECIPE"
    (cd "$PACK_DIR" && python3 scripts/verify_package.py)

    python3 - "$PACK_DIR/DWM_RECIPE/run-config.json" "$OFFICIAL_DIR" \
      "$PACK_DIR/DWM_RECIPE/direction-bank/fresh-1214-hard32-direction-bank-l0-l39.npz" \
      "$OVERLAY_DIR" "$WORK_DIR/run-config.local.json" <<'PY'
import json, sys
from pathlib import Path
cfg_in, src_model, bank_path, overlay_dir, cfg_out = sys.argv[1:6]
cfg = json.loads(Path(cfg_in).read_text())
cfg["source"]["path"] = str(Path(src_model).resolve())
cfg["direction_bank"]["path"] = str(Path(bank_path).resolve())
cfg["output"]["path"] = str(Path(overlay_dir).resolve())
Path(cfg_out).write_text(json.dumps(cfg, indent=2) + "\n")
PY

    if [ ! -f "$OVERLAY_DIR/overlay.index.json" ]; then
      PYTHONPATH="$PACK_DIR/DWM_RECIPE/scripts" python3 -m blackfrost_engine.build_fp8_overlay \
        --run-config "$WORK_DIR/run-config.local.json"
    fi
    PYTHONPATH="$PACK_DIR/DWM_RECIPE/scripts" python3 -m blackfrost_engine.verify_fp8_overlay \
      --source "$OFFICIAL_DIR" \
      --overlay "$OVERLAY_DIR" \
      --output "$OVERLAY_DIR/verification.json"

    find "$OFFICIAL_DIR" -mindepth 1 -maxdepth 1 -printf '%f\n' | while read -r name; do
      [ "$name" = "model.safetensors.index.json" ] && continue
      ln -sfn "$OFFICIAL_DIR/$name" "$VIEW/$name"
    done
    for sf in "$OVERLAY_DIR"/layer-*-wo-b.safetensors; do
      ln -sfn "$sf" "$VIEW/$(basename "$sf")"
    done

    python3 - "$OFFICIAL_DIR/model.safetensors.index.json" "$OVERLAY_DIR/overlay.index.json" "$VIEW/model.safetensors.index.json" <<'PY'
import json, sys
src, ovl, dst = sys.argv[1:4]
idx = json.load(open(src))
ovl_wm = json.load(open(ovl))["weight_map"]
wm = idx["weight_map"]
changed = 0
for key, fname in ovl_wm.items():
    if key not in wm:
        raise SystemExit(f"Overlay tensor {key} missing from base index")
    wm[key] = fname
    changed += 1
if changed != 52:
    raise SystemExit(f"Expected 52 wo_b L14-39 redirects, got {changed}")
json.dump(idx, open(dst, "w"))
print(f"Created 1214 Blackfrost a4.0 overlay index ({changed} wo_b L14-39 redirects; MoE/Vision/Engram/DSpark untouched)")
PY
  fi
  CKPT_FOR_CONVERT="$VIEW"
fi

echo "=== [2/4] Converting per-rank weights (rank0..rank3.dsw, ~72 GiB each) ==="
for r in 0 1 2 3; do
  dest="$DATA_DIR/weights/rank${r}.dsw"
  if [ -f "$dest" ] && [ "$(stat -c %s "$dest")" -gt 70000000000 ]; then
    echo "SKIP rank $r ($dest already present)"
    continue
  fi
  "$SRC/engine/build/weights/dsw_convert" --ckpt "$CKPT_FOR_CONVERT" --rank "$r" --out "$dest" --threads 4 --mem-gib 8
done

echo "=== [3/4] Packing Engram tables & installing confidence gates locally ==="
for r in 0 1 2 3; do
  if [ ! -f "$DATA_DIR/engram-src/engram-l1-r${r}of4.bin" ] || [ ! -f "$DATA_DIR/engram-src/engram-l14-r${r}of4.bin" ]; then
    "$SRC/engine/build/engram/engram_pack" "$OFFICIAL_DIR" "$DATA_DIR/engram-src" "$r"
  fi
done
if [ ! -f "$DATA_DIR/engram-src/engram_hashmap.bin" ]; then
  python3 "$SRC/engine/engram/py/make_hashmap_stdlib.py" "$OFFICIAL_DIR" "$DATA_DIR/engram-src/engram_hashmap.bin"
fi

ln -sfn "$DATA_DIR/engram-src/engram-l1-r0of4.bin" "$DATA_DIR/engram/engram-l1-r0of4.bin"
ln -sfn "$DATA_DIR/engram-src/engram-l14-r0of4.bin" "$DATA_DIR/engram/engram-l14-r0of4.bin"
ln -sfn "$DATA_DIR/engram-src/engram_hashmap.bin" "$DATA_DIR/engram/engram_hashmap.bin"
[ -f "$ROOT/cfmlp_wave12.bin" ] && cp -f "$ROOT/cfmlp_wave12.bin" "$HOME/cfmlp_wave12.bin"
[ -f "$ROOT/cfmlp_wave3.bin" ] && cp -f "$ROOT/cfmlp_wave3.bin" "$HOME/cfmlp_wave3.bin"
cp -f "$SRC/tools/stack4/cfmlp_cml.bin" "$HOME/cfmlp_cml.bin"

if [ ! -s "${API_KEY_FILE:-$HOME/api-key}" ]; then
  python3 -c 'import secrets; print("sk-pico-" + secrets.token_hex(24))' > "${API_KEY_FILE:-$HOME/api-key}"
  chmod 600 "${API_KEY_FILE:-$HOME/api-key}"
  echo "Generated API key at ${API_KEY_FILE:-$HOME/api-key}"
fi

if [ "$SKIP_DISTRIBUTE" -eq 1 ]; then
  echo "Skipping distribution (--skip-distribute)."
  exit 0
fi

echo "=== [4/4] Distributing rank shards, Engram tables, and CF_MLP gates to ranks 1..3 ==="
copy_rank() {
  local r="$1" ssh_target="$2" ring_ip="$3"
  local user_part=""
  [[ "$ssh_target" == *"@"* ]] && user_part="${ssh_target%@*}@"
  local xfer="$ssh_target"
  if [ -n "$ring_ip" ] && ssh -n -o BatchMode=yes -o ConnectTimeout=5 "${user_part}${ring_ip}" true >/dev/null 2>&1; then
    xfer="${user_part}${ring_ip}"
  fi
  echo "Copying rank $r -> $xfer"
  ssh -n -o BatchMode=yes "$xfer" "mkdir -p ~/dsgb10/weights ~/dsgb10/engram ~/dsgb10/spill ~/dsgb10/logs ~/dsgb10/service ~/dsgb10/bin"
  scp -o BatchMode=yes "$DATA_DIR/weights/rank${r}.dsw" "${xfer}:~/dsgb10/weights/rank${r}.dsw"
  scp -o BatchMode=yes \
    "$DATA_DIR/engram-src/engram-l1-r${r}of4.bin" \
    "$DATA_DIR/engram-src/engram-l14-r${r}of4.bin" \
    "$DATA_DIR/engram-src/engram_hashmap.bin" \
    "${xfer}:~/dsgb10/engram/"
  for gate in "$HOME/cfmlp_wave12.bin" "$HOME/cfmlp_wave3.bin" "$HOME/cfmlp_cml.bin"; do
    [ -f "$gate" ] && scp -o BatchMode=yes "$gate" "${xfer}:~/"
  done
}

copy_rank 1 "$RANK1_SSH" "$RANK1_PREV_IP0"
copy_rank 2 "$RANK2_SSH" "$RANK2_PREV_IP0"
copy_rank 3 "$RANK3_SSH" "$RANK3_NEXT_IP0"

echo "=== Weight preparation & distribution complete ==="
