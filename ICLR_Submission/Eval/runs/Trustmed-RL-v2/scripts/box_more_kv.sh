#!/usr/bin/env bash
# box_more_kv.sh -- runs ON THE BOX, in the background: one replica after the other is restarted with more room for
# requests in flight (the KV cache), while the others keep serving.  ORDER="2 1 0" (default: every GPU, last first)
#
# Why (measured 2026-12-07, 4 x RTX 5090 of 32 GB, run testset_2706): with the serve line of serve_cov.sh a replica
# keeps 6.45 GiB for the KV cache = 46,976 tokens, because vLLM sets aside the working memory of ONE engine step of
# --max-num-batched-tokens 32768 tokens (4.46 GiB). In the workup phase a prompt is ~7,000 tokens: ~15 requests ran
# on a GPU while 40-70 waited, and one request in seven was pushed out of the cache and computed again.
# What changes, per replica:
#   --max-num-batched-tokens 32768 -> 8192    the working memory set aside falls to 1.08 GiB; a prompt longer than
#                                             8192 tokens is read in several steps
# What does NOT change: --gpu-memory-utilization stays 0.92. Under load a replica holds up to 2.5 GiB more than that
# share (GPU 0 stood at 32,150 of 32,607 MiB), so a larger share runs a card out of memory.
# The model, its weights, its precision (bfloat16), the picture settings, the context length and every sampling
# setting of a request stay as they are: what a request is answered with comes from the same distribution.
# A replica that does not come up with the new line within 6 minutes is started again with the line it had, and the
# script ends there.
set -u
W=/workspace; LOG=$W/logs
TOK=${TOK:-8192}; ORDER=${ORDER:-3 2 1 0}; UTIL=0.92
VLLM_API_KEY="$(tr -d '\r\n' < /root/.vllm_key)"; export VLLM_API_KEY     # the serve scripts need it in their environment
say() { echo "[kv $(date -u +%FT%TZ)] $*"; }
up() { [ "$(curl -s -o /dev/null -m 4 -w '%{http_code}' -H "Authorization: Bearer $VLLM_API_KEY" "http://127.0.0.1:$1/v1/models" 2>/dev/null)" = 200 ]; }
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" | tr -d ' '; }
stop_replica() {   # $1 gpu, $2 port: the API server AND its engine process, until the card is free.
  # Two traps, both met on 2026-12-07:
  #  - KILL to the API server alone leaves its engine process holding the card (GPU 3, 16:55 EST);
  #  - TERM alone frees the card, but the API server stays alive waiting for its open requests, which nothing answers
  #    any more: nginx counts them as load (least_conn sends the live requests elsewhere) and every launcher waits the
  #    client's 900 s before it asks again (105 requests on GPUs 2, 1 and 0, 17:12-17:28 EST).
  # So: TERM, wait for the card, then KILL the server and the children it had. The KILL makes nginx answer the open
  # requests 502 at once, and the launcher's own retry asks again within seconds.
  # (This version of the function was written after the restarts of that day and has not been run.)
  local api kids="" k
  api=$(pgrep -f "vllm serve .*--port $2 " | head -1)
  if [ -n "$api" ]; then kids=$(pgrep -P "$api" | tr '\n' ' '); kill -TERM "$api" 2>/dev/null; fi
  for k in $(seq 1 30); do [ "$(used "$1")" -lt 2500 ] && break; sleep 2; done
  # shellcheck disable=SC2086
  [ -n "$api" ] && kill -KILL "$api" $kids 2>/dev/null
  for k in $(seq 1 30); do [ "$(used "$1")" -lt 2500 ] && return 0; sleep 2; done
  say "GPU $1 still holds $(used "$1") MiB"; return 1
}
start_and_wait() {   # $1 serve script, $2 port, $3 seconds
  ( cd "$LOG" && setsid nohup bash "$1" > "$LOG/$(basename "$1" .sh).out" 2>&1 < /dev/null & )
  local t=0
  while [ $t -lt "$3" ]; do
    up "$2" && return 0
    sleep 4; t=$(( t + 4 ))
    [ $t -gt 40 ] && ! pgrep -f "vllm serve .*--port $2 " > /dev/null && return 1
  done
  return 1
}
for i in $ORDER; do
  port=$(( 8000 + i ))
  old=$W/scripts/serve_cov_gpu$i.sh; [ "$i" = 0 ] && old=$W/scripts/serve_cov.sh
  new=$W/scripts/serve_kv_gpu$i.sh
  if grep -q -- "--max-num-batched-tokens $TOK " "/proc/$(pgrep -f "vllm serve .*--port $port " | head -1)/cmdline" 2>/dev/null \
     || tr '\0' ' ' < "/proc/$(pgrep -f "vllm serve .*--port $port " | head -1)/cmdline" 2>/dev/null | grep -q -- "--max-num-batched-tokens $TOK "; then
    say "GPU $i: already serves with $TOK"; continue
  fi
  sed -e "s/^export CUDA_VISIBLE_DEVICES=\"0\"/export CUDA_VISIBLE_DEVICES=\"$i\"/" -e "s/ --port 8000 / --port $port /" \
      -e "s/ --gpu-memory-utilization 0.92 / --gpu-memory-utilization $UTIL /" \
      -e "s/ --max-num-batched-tokens 32768 / --max-num-batched-tokens $TOK /" \
      -e "s/> \(vllm_[^ ]*\)\.log 2>&1/> \1_gpu${i}_kv.log 2>\&1/" "$W/scripts/serve_cov.sh" > "$new"
  if ! grep -q "CUDA_VISIBLE_DEVICES=\"$i\"" "$new" || ! grep -q -- "--port $port .*--gpu-memory-utilization $UTIL .*--max-num-batched-tokens $TOK .*_gpu${i}_kv.log" "$new"; then
    say "the serve line of GPU $i was not written as meant: nothing is restarted"; exit 1
  fi
  say "GPU $i: stopping the replica on port $port"
  if ! stop_replica "$i" "$port"; then say "GPU $i: its memory was not freed; nothing more is restarted"; exit 1; fi
  if start_and_wait "$new" "$port" 360; then
    kvlog=$(ls "$LOG"/vllm_*_gpu${i}_kv.log | head -1)
    say "GPU $i: answers again; $(grep -o 'GPU KV cache size: [0-9,]*' "$kvlog" | tail -1) (was 46,976)"
  else
    say "GPU $i: did NOT come up with the new line ($(tail -n 1 "$LOG/$(basename "$new" .sh).out" 2>/dev/null | cut -c1-160)): starting the line it had"
    stop_replica "$i" "$port"
    if start_and_wait "$old" "$port" 480; then say "GPU $i: answers again with the line it had"; else say "GPU $i: DOWN"; fi
    break
  fi
done
say "DONE: $(for i in 0 1 2 3; do up $(( 8000 + i )) && printf 'gpu%s:yes ' "$i" || printf 'gpu%s:NO ' "$i"; done)"
