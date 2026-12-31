#!/bin/bash
# Build Pico v2 (spark-max) C++/CUDA engine, Rust OpenAI front end, ConnectX-7 TX tagger,
# and optionally the vision encoder Docker image.
#
# Usage (on rank 0):
#   ./build.sh [--with-vision] [--jobs N]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
SRC="$ROOT/ds41f-4xgx10-switchless"
WITH_VISION=0
JOBS="${JOBS:-4}"

while [ $# -gt 0 ]; do
  case "$1" in
    --with-vision) WITH_VISION=1; shift ;;
    --jobs|-j) JOBS="$2"; shift 2 ;;
    *) echo "Usage: $0 [--with-vision] [--jobs N]"; exit 2 ;;
  esac
done

if [ -z "${CUDA_HOME:-}" ]; then
  if [ -x /usr/local/cuda-13.5/bin/nvcc ]; then
    CUDA_HOME=/usr/local/cuda-13.5
  elif [ -x /usr/local/cuda/bin/nvcc ]; then
    CUDA_HOME=/usr/local/cuda
  else
    CUDA_HOME=/usr/local/cuda-13.0
  fi
fi
export CUDA_HOME
export PATH="$HOME/.cargo/bin:$CUDA_HOME/bin:$PATH"

if ! command -v nvcc >/dev/null 2>&1; then
  echo "ERROR: nvcc not found (expected CUDA 13.0+ for sm_121a GB10). Set CUDA_HOME."
  exit 1
fi

if ! command -v cargo >/dev/null 2>&1; then
  echo "Installing Rust toolchain via rustup..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
  # shellcheck disable=SC1091
  . "$HOME/.cargo/env"
fi

echo "=== [1/3] Building C++/CUDA engine (dsgb10_rank, dsw_convert, engram_pack, ring_test) ==="
echo "NVCC: $(nvcc --version | tail -n 1)"
cmake -S "$SRC/engine" -B "$SRC/engine/build"
cmake --build "$SRC/engine/build" -j"$JOBS"

echo "=== [2/3] Building Rust OpenAI front end (dsfront) ==="
echo "Cargo: $(cargo --version)"
(cd "$SRC/frontend" && cargo build --release -j"$JOBS")

echo "=== [3/3] Building ConnectX-7 RDMA-TX hardware tagger (networking/cx7_tx_tag) ==="
if gcc -O2 -Wall "$ROOT/networking/cx7_tx_tag.c" -o "$ROOT/networking/cx7_tx_tag" -libverbs -lmlx5; then
  echo "Built networking/cx7_tx_tag"
else
  echo "WARNING: could not build cx7_tx_tag (install libibverbs-dev libmlx5-dev if using USE_HAIRPIN=1)"
fi

if [ "$WITH_VISION" -eq 1 ]; then
  echo "=== [Optional] Building vision encoder Docker image (dsgx10-vision:v2) ==="
  docker build -f "$ROOT/vision.Dockerfile" -t dsgx10-vision:v2 "$ROOT"
fi

test -x "$SRC/engine/build/server/dsgb10_rank"
test -x "$SRC/engine/build/weights/dsw_convert"
test -x "$SRC/engine/build/engram/engram_pack"
test -x "$SRC/frontend/target/release/dsfront"

echo "=== Build complete ==="
echo "  Engine : $SRC/engine/build/server/dsgb10_rank"
echo "  Front  : $SRC/frontend/target/release/dsfront"
echo "  Tagger : $ROOT/networking/cx7_tx_tag"
