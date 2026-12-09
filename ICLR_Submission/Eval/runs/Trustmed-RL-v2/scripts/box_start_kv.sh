#!/usr/bin/env bash
# box_start_kv.sh -- runs ON THE BOX right after `box.py up` (sent over ssh: ssh ... 'bash -s' < box_start_kv.sh):
# every GPU serves the model with the larger KV cache from the start, so that no replica is restarted under a run.
#
# `box.py up` brings up ONE vLLM, on GPU 0, with the serve line of /workspace/scripts/serve_cov.sh
# (--max-num-batched-tokens 32768: KV cache 46,976 tokens on a 32 GB card). Measured on 2026-12-07 (box_more_kv.sh):
# with --max-num-batched-tokens 8192 the KV cache is 77,024 tokens and a replica runs ~28 requests instead of ~15.
# This script writes that line for every GPU (the sed of box_more_kv.sh, word for word), starts the GPUs that serve
# nothing side by side, and replaces a replica that serves with the other line (GPU 0 after `up`: nothing is asking
# it yet). The model, its weights, its precision, the picture settings, the context length and every sampling setting
# of a request are those of serve_cov.sh. Then: scripts/box_lb.sh start (the balancer over all of them).
# Safe to run again: a replica that already serves with the line is left alone. Last line: KV_START <k> of <n> answer
set -u
W=/workspace; LOG=$W/logs
TOK=${TOK:-8192}; UTIL=0.92
[ -s /root/.vllm_key ] || { echo "KV_START_FAILED no /root/.vllm_key"; exit 1; }
VLLM_API_KEY="$(tr -d '\r\n' < /root/.vllm_key)"; export VLLM_API_KEY     # the serve scripts need it in their environment
[ -f "$W/scripts/serve_cov.sh" ] || { echo "KV_START_FAILED no $W/scripts/serve_cov.sh"; exit 1; }
N=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
say() { echo "[kv $(date -u +%FT%TZ)] $*"; }
up() { [ "$(curl -s -o /dev/null -m 4 -w '%{http_code}' -H "Authorization: Bearer $VLLM_API_KEY" "http://127.0.0.1:$1/v1/models" 2>/dev/null)" = 200 ]; }
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" | tr -d ' '; }
pid_of() { pgrep -f "vllm serve .*--port $1 " | head -1; }
serves_tok() {   # is the replica on port $1 running with the wanted line? (its command line is read, never printed)
  local p; p=$(pid_of "$1")
  [ -n "$p" ] && tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -q -- "--max-num-batched-tokens $TOK "
}
stop_replica() {   # $1 gpu, $2 port: TERM, wait for the card, then KILL the server and the children it had
  local api kids="" k
  api=$(pid_of "$2")
  if [ -n "$api" ]; then kids=$(pgrep -P "$api" | tr '\n' ' '); kill -TERM "$api" 2>/dev/null; fi
  for k in $(seq 1 30); do [ "$(used "$1")" -lt 2500 ] && break; sleep 2; done
  # shellcheck disable=SC2086
  [ -n "$api" ] && kill -KILL "$api" $kids 2>/dev/null
  for k in $(seq 1 30); do [ "$(used "$1")" -lt 2500 ] && [ -z "$(pid_of "$2")" ] && return 0; sleep 2; done
  say "GPU $1 still holds $(used "$1") MiB"; return 1
}
mkdir -p "$LOG"
for i in $(seq $(( N - 1 )) -1 0); do
  port=$(( 8000 + i )); new=$W/scripts/serve_kv_gpu$i.sh
  sed -e "s/^export CUDA_VISIBLE_DEVICES=\"0\"/export CUDA_VISIBLE_DEVICES=\"$i\"/" -e "s/ --port 8000 / --port $port /" \
      -e "s/ --gpu-memory-utilization 0.92 / --gpu-memory-utilization $UTIL /" \
      -e "s/ --max-num-batched-tokens 32768 / --max-num-batched-tokens $TOK /" \
      -e "s/> \(vllm_[^ ]*\)\.log 2>&1/> \1_gpu${i}_kv.log 2>\&1/" "$W/scripts/serve_cov.sh" > "$new"
  if ! grep -q "CUDA_VISIBLE_DEVICES=\"$i\"" "$new" || ! grep -q -- "--port $port .*--gpu-memory-utilization $UTIL .*--max-num-batched-tokens $TOK .*_gpu${i}_kv.log" "$new"; then
    say "the serve line of GPU $i was not written as meant: nothing is started"; echo "KV_START_FAILED serve line"; exit 1
  fi
  if serves_tok "$port"; then say "GPU $i: already serves with $TOK"; continue; fi
  if [ -n "$(pid_of "$port")" ]; then
    say "GPU $i: the replica with the other line is stopped"
    stop_replica "$i" "$port" || { echo "KV_START_FAILED GPU $i was not freed"; exit 1; }
  fi
  ( cd "$LOG" && setsid nohup bash "$new" > "$LOG/serve_kv_gpu$i.out" 2>&1 < /dev/null & )
  say "GPU $i: started on port $port with $TOK"
  sleep 2
done
t=0; ok=0
while [ $t -lt 540 ]; do
  ok=0; for i in $(seq 0 $(( N - 1 ))); do up $(( 8000 + i )) && ok=$(( ok + 1 )); done
  [ "$ok" = "$N" ] && break
  sleep 6; t=$(( t + 6 ))
done
for i in $(seq 0 $(( N - 1 ))); do
  f=$(ls -t "$LOG"/vllm_*_gpu${i}_kv.log 2>/dev/null | head -1)
  kv=""; [ -n "$f" ] && kv=$(grep -o 'GPU KV cache size: [0-9,]*' "$f" | tail -1)
  if up $(( 8000 + i )); then say "GPU $i: answers; ${kv:-KV cache size not in the log yet}"; else say "GPU $i: NO ANSWER; $(tail -n 1 "$LOG/serve_kv_gpu$i.out" 2>/dev/null | cut -c1-140)"; fi
done
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ';'; echo
echo "KV_START $ok of $N answer after ${t}s"
