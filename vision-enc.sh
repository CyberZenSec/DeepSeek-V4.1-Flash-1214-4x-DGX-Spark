#!/bin/bash
# Optional image & video encoder sidecar beside Pico v2. Text serving does not require this.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
[ -f "$ROOT/.env" ] && source "$ROOT/.env"

DATA_DIR="${DATA_DIR:-$HOME/dsgb10}"
MODEL_VARIANT="${MODEL_VARIANT:-official}"
VISION_PORT="${VISION_PORT:-18950}"
VISION_IMAGE="${VISION_IMAGE:-dsgx10-vision:v2}"
VISION_CACHE_MB="${VISION_CACHE_MB:-1024}"

# Resolve symlinks cleanly inside container by mounting ~/.cache/huggingface at its canonical path
CKPT_REAL="$(readlink -f "$DATA_DIR/ckpt-official")"
[ "$MODEL_VARIANT" = "abliterated" ] && [ -d "$DATA_DIR/ckpt-ablit" ] && CKPT_REAL="$(readlink -f "$DATA_DIR/ckpt-ablit")"
if [[ "$CKPT_REAL" == "$HOME/.cache/huggingface/"* ]]; then
  CONTAINER_MODEL="/root/.cache/huggingface/${CKPT_REAL#$HOME/.cache/huggingface/}"
else
  CONTAINER_MODEL="/model"
fi

if docker ps --format "{{.Names}}" | grep -qx dsgx10-vision; then
  echo "dsgx10-vision already running"
  exit 0
fi

mkdir -p "$HOME/.cache/torch_inductor"
docker rm -f dsgx10-vision >/dev/null 2>&1 || true
docker run -d --name dsgx10-vision --restart unless-stopped --gpus all --net=host --memory=6g \
  -e VISION_PRELOAD=1 \
  -v "$CKPT_REAL:/model:ro" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface:ro" \
  -v "$HOME/.cache/torch_inductor:/tmp/torchinductor_root" \
  -v "$ROOT/ds41f-4xgx10-switchless/tools/vision:/app:ro" \
  --entrypoint python3 \
  "$VISION_IMAGE" \
  /app/vision_encoder.py --host 127.0.0.1 --port "$VISION_PORT" --model "$CONTAINER_MODEL" --max-images 200 --max-rows 80000 --cache-mb "$VISION_CACHE_MB"

for _ in $(seq 1 90); do
  if docker logs dsgx10-vision 2>&1 | grep -q "listening on "; then
    docker logs dsgx10-vision 2>&1 | grep -E "loaded |warm-up:|listening on "
    echo "dsgx10-vision ready on 127.0.0.1:$VISION_PORT"
    exit 0
  fi
  if ! docker ps --format "{{.Names}}" | grep -qx dsgx10-vision; then
    docker logs dsgx10-vision 2>&1 | tail -n 40
    exit 1
  fi
  sleep 2
done
echo "Timed out waiting for dsgx10-vision"
exit 1
