#!/usr/bin/env bash
# early_model.sh -- on the box of this folder, start vLLM as soon as the checkpoint and its venv are there (the
# corpus pull of box_all_cov.sh goes on beside it; that script skips the vLLM start when one is already serving),
# open the tunnel, and wait until the model answers at 127.0.0.1:18100. Search stays down until the corpus is in.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; BOX="$HERE/../.box"
read -r IP PORT < "$BOX/box_addr.txt" || { echo "no box address on file"; exit 1; }
SSHO=(-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$BOX/known_hosts" -o ConnectTimeout=15 -o ServerAliveInterval=30 -i "$HOME/.ssh/id_ed25519")
rsh() { ssh "${SSHO[@]}" -p "$PORT" "root@$IP" "$@" 2>/dev/null | grep -v 'Welcome to vast\|Have fun'; }
t0=$(date +%s); say() { echo "[early +$(( $(date +%s) - t0 ))s] $*"; }
started=""
for i in $(seq 1 120); do
  s=$(rsh "grep -c WEIGHTS_OK /workspace/logs/weights.log 2>/dev/null || true; grep -q '^vllm ' /workspace/logs/venvs.log 2>/dev/null && echo venv || echo novenv; pgrep -f '[v]llm serve' >/dev/null && echo serving || echo idle" | tr '\n' ' ')
  case "$s" in
    *serving*) say "vLLM is already starting or serving"; started=1; break ;;
    "1 venv idle "*)
      say "weights and venv ready: starting vLLM"
      rsh "bash /workspace/scripts/box_setup_cov.sh vllm > /workspace/logs/early_vllm.log 2>&1; tail -n 2 /workspace/logs/early_vllm.log"
      started=1; break ;;
  esac
  [ $(( i % 6 )) -eq 0 ] && say "waiting: [$s] weights $(rsh "du -sh /workspace/ckpts 2>/dev/null | cut -f1") corpus $(rsh "du -sh /workspace/corpus 2>/dev/null | cut -f1")"
  sleep 30
done
[ -n "$started" ] || { say "FAILED: weights or venv not ready after 60 min"; exit 1; }
KEY=$(tr -d '\r\n' < "$BOX/vllm_key.txt")
python "$HERE/box.py" tunnel 2>&1 | tail -n 1
for i in $(seq 1 90); do
  code=$(curl -s -o /dev/null -m 6 -w '%{http_code}' -H "Authorization: Bearer $KEY" http://127.0.0.1:18100/v1/models 2>/dev/null || true)
  if [ "$code" = 200 ]; then say "MODEL READY at http://127.0.0.1:18100/v1"; exit 0; fi
  if [ $(( i % 6 )) -eq 0 ]; then
    say "model http $code; vllm log: $(rsh "tail -n 1 /workspace/logs/vllm_*.log 2>/dev/null | cut -c1-160")"
    rsh "pgrep -f '[v]llm serve' >/dev/null || echo GONE" | grep -q GONE && { say "FAILED: vLLM exited: $(rsh "tail -n 5 /workspace/logs/vllm_*.log | cut -c1-300")"; exit 1; }
  fi
  sleep 10
done
say "FAILED: the model did not answer within 15 min"; exit 1
