#!/bin/bash
# Show Pico v2 cluster health, service status, 4-node unified RAM, and ConnectX-7 hairpin stats.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
[ -f "$ROOT/.env" ] && source "$ROOT/.env"

export FLEET="${FLEET_CONF:-$ROOT/fleet.conf}"
LISTEN_PORT="${LISTEN_PORT:-8888}"
API_KEY_FILE="${API_KEY_FILE:-$HOME/api-key}"

echo "=== Service Status ==="
(cd "$ROOT/ds41f-4xgx10-switchless" && engine/server/service.sh status) || true

echo "=== HTTP /health ==="
curl -sS -m 5 "http://127.0.0.1:${LISTEN_PORT}/health" || echo "UNREACHABLE"
echo ""

if [ -s "$API_KEY_FILE" ]; then
  echo "=== HTTP /v1/models ==="
  curl -sS -m 5 -H "Authorization: Bearer $(cat "$API_KEY_FILE")" "http://127.0.0.1:${LISTEN_PORT}/v1/models" || true
  echo ""
fi

if [ -f "$FLEET" ]; then
  # shellcheck disable=SC1090
  source "$FLEET"
  echo "=== 4-Node Unified Memory ==="
  for entry in "rank0:" "rank1:$RANK1_SSH" "rank2:$RANK2_SSH" "rank3:$RANK3_SSH"; do
    lbl="${entry%%:*}"
    tgt="${entry#*:}"
    cmd="awk '/MemTotal/{t=\$2}/MemAvailable/{a=\$2}END{printf \"used=%.2f / %.2f GiB (avail %.2f GiB)\\n\", (t-a)/1048576, t/1048576, a/1048576}' /proc/meminfo"
    printf "  %-6s: " "$lbl"
    if [ -z "$tgt" ]; then bash -lc "$cmd"; else ssh -o BatchMode=yes -o ConnectTimeout=5 "$tgt" "$cmd" 2>/dev/null || echo "unreachable"; fi
  done
fi

if [ -f "$ROOT/networking/setup-nic-hairpin.sh" ] && [ -f "$ROOT/networking/hairpin.conf" ]; then
  echo "=== Local ConnectX-7 Hairpin (rank 0) ==="
  bash "$ROOT/networking/setup-nic-hairpin.sh" status 2>/dev/null || true
fi
