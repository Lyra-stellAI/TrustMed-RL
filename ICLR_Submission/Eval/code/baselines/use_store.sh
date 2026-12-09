#!/usr/bin/env bash
# =============================================================================
# Use the ALWAYS-ON storage box as the search server -- from the harness host
# (Windows Git Bash or Linux) or from a GPU box. Prints the SEARCH_URL to export.
# =============================================================================
# The storage box (Vast 48853264, /workspace/store/local_corpus, md5-verified
# against the Google Drive tar) runs medical_search.server on its loopback
# :8130 (bash /workspace/store/serve_store.sh start). This script:
#   1. starts that server if it is not running (ssh into the store),
#   2. keeps an ssh -L tunnel localhost:$LOCAL_PORT -> store:8130 alive in a
#      RECONNECT LOOP (a dropped tunnel mid-arm = silent "search failed"
#      observations, which bias the arm),
#   3. waits for /health, then REFUSES unless /health.serve_contract matches
#      search_contract.json -- the search used by every eval arm must be
#      exactly the search used by GiGPO (Amber 2026-08-27).
#
#   source <(bash baselines/use_store.sh)            # exports SEARCH_URL
#   bash baselines/use_store.sh stop                 # tear the tunnel loop down
#   bash baselines/use_store.sh status
#
# Needs: this host's ssh key in the store's authorized_keys (vastai attach ssh).
# STORE_SSH defaults to the Vast proxy; the direct port (STORE_SSH="-p 17136
# root@<public-ip>") is the same server, lower latency, no proxy bandwidth cap.
# Capacity (measured 2026-08-27, 2 effective cores): p50 1.1 s, 1.7 q/s at
# 8-concurrent -- fine for <= ~4 concurrent eval arms, NOT for RL cluster steps.
# =============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STORE_SSH="${STORE_SSH:--p 13264 root@ssh3.vast.ai}"
LOCAL_PORT="${LOCAL_PORT:-8131}"
CONTRACT="${SEARCH_CONTRACT:-$HERE/search_contract.json}"
SSH_OPTS="-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20"
URL="http://127.0.0.1:${LOCAL_PORT}"
STATE_DIR="${USE_STORE_STATE:-/tmp/use_store_${LOCAL_PORT}}"   # /tmp exists on Git Bash and Linux alike
PID_FILE="$STATE_DIR/tunnel_loop.pid"
PY="${PYTHON:-python}"; command -v "$PY" >/dev/null 2>&1 || PY=python3

cmd="${1:-up}"
case "$cmd" in
  stop)
    if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
      kill "$(cat "$PID_FILE")" 2>/dev/null || true
      # the loop's current ssh child dies with the loop on Linux; on Windows
      # Git Bash kill it by port ownership
      pkill -f "ssh .* -L ${LOCAL_PORT}:127.0.0.1:8130" 2>/dev/null || true
      rm -f "$PID_FILE"; echo "tunnel loop stopped" >&2
    else
      echo "no tunnel loop running" >&2
    fi
    exit 0 ;;
  status)
    curl -sf -m 5 "$URL/health" >/dev/null 2>&1 && echo "up: $URL" || echo "down: $URL"
    [[ -f "$PID_FILE" ]] && echo "loop pid $(cat "$PID_FILE")" || true
    exit 0 ;;
  up) ;;
  *) echo "usage: use_store.sh [up|stop|status]" >&2; exit 64 ;;
esac

# 1. server on the store (idempotent: serve_store.sh exits 0 if already up)
ssh $SSH_OPTS $STORE_SSH 'bash /workspace/store/serve_store.sh start' >&2

# 2. tunnel, kept alive by a reconnect loop (only if nothing answers locally)
if ! curl -sf -m 5 "$URL/health" >/dev/null 2>&1; then
  mkdir -p "$STATE_DIR"
  nohup bash -c "while true; do ssh $SSH_OPTS -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
      -o ExitOnForwardFailure=yes -N -L ${LOCAL_PORT}:127.0.0.1:8130 $STORE_SSH; \
      echo \"\$(date -u +%FT%TZ) tunnel exited rc=\$?; reconnecting in 5s\" >> '$STATE_DIR/tunnel.log'; sleep 5; done" \
      >/dev/null 2>&1 &
  echo $! > "$PID_FILE"
  echo "tunnel loop pid $(cat "$PID_FILE"): localhost:${LOCAL_PORT} -> store:8130 (log $STATE_DIR/tunnel.log)" >&2
fi

# 3. health gate (server cold start = MedCPT load + index mmap, ~2 min)
for i in $(seq 1 90); do
  if curl -sf -m 5 "$URL/health" | grep -q '"status":"ok"'; then
    break
  fi
  [[ $i -eq 90 ]] && { echo "FATAL store search server not healthy at $URL after 450s" >&2; exit 1; }
  sleep 5
done

# 4. the contract gate: exactly the GiGPO search, or nothing
if ! "$PY" "$HERE/search_contract.py" check --url "$URL" --contract "$CONTRACT" >&2; then
  echo "FATAL store search server does not serve $CONTRACT -- restart it under the" >&2
  echo "      contract's serve_env (serve_store.sh) before running any arm" >&2
  exit 1
fi
echo "store search ready + on contract at $URL" >&2
echo "export SEARCH_URL=$URL"
