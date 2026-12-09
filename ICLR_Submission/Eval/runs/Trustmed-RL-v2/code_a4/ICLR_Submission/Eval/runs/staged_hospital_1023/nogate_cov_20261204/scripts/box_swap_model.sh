#!/usr/bin/env bash
# box_swap_model.sh <serve script in /workspace/scripts> <served model name> -- runs ON the box of
# nogate_cov_20261204 (sent and called by scripts/two_runs.sh).
#
# Stops the vLLM that is serving, starts the given serve script the way `box_setup_cov.sh vllm` starts serve_cov.sh
# (same key file, same CUDA_HOME, same folder for its log), and waits until /v1/models lists the wanted name and
# nothing else. The search server is not touched. Nothing is downloaded here.
# Last line: "SWAP_OK <name> ..." or "SWAP_FAILED <why>".
set -u
W=/workspace; LOG=$W/logs
SERVE=${1:?serve script, e.g. serve_nocov.sh}; WANT=${2:?served model name}
t0=$(date +%s)
[ -s /root/.vllm_key ] || { echo "SWAP_FAILED /root/.vllm_key missing"; exit 1; }
[ -f "$W/scripts/$SERVE" ] || { echo "SWAP_FAILED no $W/scripts/$SERVE"; exit 1; }
KEY=$(tr -d '\r\n' < /root/.vllm_key)
listed() {   # $1 = id | root: that field of every model /v1/models lists, on one line (empty: no answer)
  curl -s -m 5 -H "Authorization: Bearer $KEY" http://127.0.0.1:8000/v1/models 2>/dev/null | "$W/dlenv/bin/python" -c "
import sys, json
try:
    print(' '.join(str(m.get('$1')) for m in json.load(sys.stdin).get('data', [])))
except Exception:
    pass" 2>/dev/null
}
if [ "$(listed id)" = "$WANT" ]; then echo "SWAP_OK $WANT was served already (from $(listed root))"; exit 0; fi
echo "serving now: '$(listed id)' (from '$(listed root)'); stopping it"
pkill -f '[v]llm serve' 2>/dev/null
for i in $(seq 1 30); do
  pgrep -f '[v]llm serve' >/dev/null || break
  sleep 2
done
pkill -9 -f '[v]llm serve' 2>/dev/null
pkill -9 -f '[v]llm027/bin' 2>/dev/null          # a worker process the server left behind would keep the card's memory
sleep 2
if pgrep -f '[v]llm serve' >/dev/null; then echo "SWAP_FAILED the vLLM that was serving does not stop"; exit 1; fi
used=""
for i in $(seq 1 30); do        # the card gives its memory back a moment after the process is gone
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -dc '0-9')
  [ -n "$used" ] && [ "$used" -lt 2000 ] && break
  sleep 2
done
echo "old server gone after $(( $(date +%s) - t0 ))s; GPU memory in use: ${used:-?} MiB; starting $SERVE"
VLLM_API_KEY="$KEY"; export VLLM_API_KEY
if [ -z "${CUDA_HOME:-}" ]; then
  c=$(ls -d "$W"/vllm027/lib/python3*/site-packages/nvidia/cu13 2>/dev/null | head -1)
  if [ -n "$c" ]; then export CUDA_HOME="$c"; export PATH="$c/bin:$PATH"; fi
fi
cd "$LOG" || { echo "SWAP_FAILED no $LOG"; exit 1; }
setsid nohup bash "$W/scripts/$SERVE" > "$LOG/${SERVE%.sh}.out" 2>&1 < /dev/null &
echo $! > "$LOG/vllm.pid"
for i in $(seq 1 240); do
  got=$(listed id)
  if [ "$got" = "$WANT" ]; then echo "SWAP_OK $WANT served from $(listed root) after $(( $(date +%s) - t0 ))s"; exit 0; fi
  if [ "$i" -gt 6 ] && ! pgrep -f '[v]llm serve' >/dev/null; then
    echo "SWAP_FAILED vLLM exited: $(tail -n 4 "$LOG/${SERVE%.sh}.out" "$LOG/vllm_$WANT.log" 2>/dev/null | tr '\n' ' ' | cut -c1-500)"; exit 1
  fi
  sleep 5
done
echo "SWAP_FAILED $WANT is not served after 20 min (/v1/models lists: '$(listed id)')"; exit 1
