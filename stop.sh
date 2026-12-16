#!/bin/bash
# Stop Pico v2 across all 4 DGX Sparks (optionally pass --forget to clear kept KV sessions).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
[ -f "$ROOT/.env" ] && source "$ROOT/.env"

export FLEET="${FLEET_CONF:-$ROOT/fleet.conf}"
cd "$ROOT/ds41f-4xgx10-switchless"
engine/server/service.sh stop "$@"

if docker ps --format '{{.Names}}' 2>/dev/null | grep -qx dsgx10-vision; then
  docker rm -f dsgx10-vision >/dev/null 2>&1 || true
  echo "Stopped dsgx10-vision sidecar"
fi
