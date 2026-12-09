#!/usr/bin/env bash
# box_all.sh -- runs ON a rented GPU box: base, then the weights and the vLLM venv side by side, then vLLM, and
# waits until it serves. One line in /workspace/logs/ready.txt says how it ended: "READY <seconds>" or "FAILED <why>".
# Needs /workspace/scripts/{box_gpu.sh,serve_nocov.sh} (runs/staged_course_1023/scripts, runs/ablation_nocov_nopb/scripts)
# and /root/.vllm_key. No OpenAI key is used on, or sent to, the box.
#   setsid nohup bash /workspace/scripts/box_all.sh > /workspace/logs/box_all.out 2>&1 < /dev/null &
set -u
W=/workspace; LOG=$W/logs; S=$W/scripts
mkdir -p "$LOG"; rm -f "$LOG/ready.txt"
t0=$(date +%s)
say() { echo "[all $(date -u +%FT%TZ) +$(( $(date +%s) - t0 ))s] $*"; }
end() { echo "$*" > "$LOG/ready.txt"; say "$*"; }
bash "$S/box_gpu.sh" base > "$LOG/base.log" 2>&1 || { end "FAILED base: $(tail -n 1 "$LOG/base.log")"; exit 1; }
say "base ok: $(grep -E '^cores|MiB' "$LOG/base.log" | tr '\n' ' ')"
bash "$S/box_gpu.sh" weights > "$LOG/weights.log" 2>&1 & pw=$!
bash "$S/box_gpu.sh" venv > "$LOG/venv_vllm.log" 2>&1 & pv=$!
wait $pw; rw=$?; say "weights rc=$rw: $(tail -n 1 "$LOG/weights.log")"
wait $pv; rv=$?; say "venv rc=$rv: $(tail -n 2 "$LOG/venv_vllm.log" | tr '\n' ' ')"
if [ $rw -ne 0 ] || [ $rv -ne 0 ]; then end "FAILED weights=$rw venv=$rv"; exit 1; fi
bash "$S/box_gpu.sh" vllm > "$LOG/box_all_vllm.log" 2>&1 || { end "FAILED vllm start: $(tail -n 1 "$LOG/box_all_vllm.log")"; exit 1; }
KEY=$(tr -d '\r\n' < /root/.vllm_key)
for i in $(seq 1 240); do
  code=$(curl -s -o /dev/null -m 5 -w '%{http_code}' -H "Authorization: Bearer $KEY" http://127.0.0.1:8000/v1/models 2>/dev/null || true)
  if [ "$code" = 200 ]; then end "READY $(( $(date +%s) - t0 ))s"; exit 0; fi
  if ! pgrep -f "vllm serve" > /dev/null; then end "FAILED vllm exited: $(tail -n 3 "$LOG"/vllm_*.log 2>/dev/null | tr '\n' ' ' | cut -c1-400)"; exit 1; fi
  sleep 5
done
end "FAILED vllm not serving after 1200 s"; exit 1
