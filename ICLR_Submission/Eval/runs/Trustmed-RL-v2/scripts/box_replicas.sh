#!/usr/bin/env bash
# box_replicas.sh -- runs ON THE BOX (scripts/box_lb.sh sends it over ssh): the same model on every other GPU, and one
# balancer in front of all of them.
#
# The box's own setup serves ONE vLLM, on GPU 0 at port 8000 (/workspace/scripts/serve_cov.sh). A box with several
# GPUs (Amber 2026-12-07 13:18 EST: "rent a faster gpu to finish the experiment in two hour") gets
#   GPU i -> port 800i   the serve line of serve_cov.sh, word for word, with the GPU, the port and the log name changed
#   127.0.0.1:9000       nginx, least_conn over the ports: a request goes to the replica with the fewest in flight
# The model, its weights and every serve setting are those of GPU 0, so which replica answers changes nothing but the
# speed. Safe to run again: what answers is left alone; the last lines say what answers now.
set -u
W=/workspace; LOG=$W/logs; LB=$W/lb
[ -s /root/.vllm_key ] || { echo "REPLICAS_FAILED no /root/.vllm_key"; exit 1; }
VLLM_API_KEY="$(tr -d '\r\n' < /root/.vllm_key)"; export VLLM_API_KEY
[ -f "$W/scripts/serve_cov.sh" ] || { echo "REPLICAS_FAILED no $W/scripts/serve_cov.sh"; exit 1; }
N=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
up() { [ "$(curl -s -o /dev/null -m 4 -w '%{http_code}' -H "Authorization: Bearer $VLLM_API_KEY" "http://127.0.0.1:$1/v1/models" 2>/dev/null)" = 200 ]; }
mkdir -p "$LB" "$LOG"
for i in $(seq 1 $(( N - 1 ))); do
  port=$(( 8000 + i )); s=$W/scripts/serve_cov_gpu$i.sh
  if up "$port"; then continue; fi
  if pgrep -f "vllm serve .*--port $port " > /dev/null; then echo "GPU $i: loading"; continue; fi
  sed -e "s/^export CUDA_VISIBLE_DEVICES=\"0\"/export CUDA_VISIBLE_DEVICES=\"$i\"/" -e "s/ --port 8000 / --port $port /" \
      -e "s/> \(vllm_[^ ]*\)\.log 2>&1/> \1_gpu$i.log 2>\&1/" "$W/scripts/serve_cov.sh" > "$s"
  if [ "$(diff "$W/scripts/serve_cov.sh" "$s" | grep -c '^>')" != 2 ] || ! grep -q "CUDA_VISIBLE_DEVICES=\"$i\"" "$s" || ! grep -q -- "--port $port .*_gpu$i.log" "$s"; then
    echo "REPLICAS_FAILED the serve line of GPU $i was not written as meant:"; diff "$W/scripts/serve_cov.sh" "$s" | cut -c1-200; exit 1
  fi
  ( cd "$LOG" && setsid nohup bash "$s" > "$LOG/serve_cov_gpu$i.out" 2>&1 < /dev/null & )
  echo "GPU $i: started on port $port"
  sleep 2
done
if ! command -v nginx > /dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq > "$LOG/lb_apt.log" 2>&1
  apt-get install -y -qq --no-install-recommends nginx-light >> "$LOG/lb_apt.log" 2>&1 || apt-get install -y -qq nginx >> "$LOG/lb_apt.log" 2>&1
  service nginx stop > /dev/null 2>&1; pkill -f "nginx: master process /usr/sbin/nginx$" 2>/dev/null   # the packaged site on port 80 is not wanted
fi
command -v nginx > /dev/null 2>&1 || { echo "REPLICAS_FAILED nginx could not be installed:"; tail -n 4 "$LOG/lb_apt.log" | cut -c1-200; exit 1; }
{
  echo "user root;"
  echo "worker_processes 4;"
  echo "pid $LB/nginx.pid;"
  echo "error_log $LOG/lb_error.log warn;"
  echo "events { worker_connections 4096; }"
  echo "http {"
  echo "  client_body_temp_path $LB/body; proxy_temp_path $LB/proxy; fastcgi_temp_path $LB/fcgi; uwsgi_temp_path $LB/uwsgi; scgi_temp_path $LB/scgi;"
  echo "  log_format up '\$time_iso8601 \$upstream_addr \$status \$request_time \$request_length';"
  echo "  access_log $LOG/lb_access.log up;"
  echo "  upstream doctors {"
  echo "    least_conn;"
  for i in $(seq 0 $(( N - 1 ))); do echo "    server 127.0.0.1:$(( 8000 + i )) max_fails=0;"; done
  echo "    keepalive 128;"
  echo "  }"
  echo "  server {"
  echo "    listen 127.0.0.1:9000;"
  echo "    client_max_body_size 256m; client_body_buffer_size 32m;"
  echo "    proxy_connect_timeout 15s; proxy_send_timeout 3600s; proxy_read_timeout 3600s; send_timeout 3600s;"
  echo "    location / { proxy_pass http://doctors; proxy_http_version 1.1; proxy_set_header Connection \"\"; proxy_set_header Host \$host; proxy_buffering off; }"
  echo "  }"
  echo "}"
} > "$LB/nginx.conf.new"
if ! cmp -s "$LB/nginx.conf.new" "$LB/nginx.conf" 2>/dev/null || ! [ -s "$LB/nginx.pid" ] || ! kill -0 "$(cat "$LB/nginx.pid")" 2>/dev/null; then
  mv "$LB/nginx.conf.new" "$LB/nginx.conf"
  nginx -t -c "$LB/nginx.conf" > "$LOG/lb_test.log" 2>&1 || { echo "REPLICAS_FAILED nginx refuses its settings:"; cut -c1-200 "$LOG/lb_test.log"; exit 1; }
  # nginx keeps what it was started with: with the ssh session's output still open in it, the session would never end
  if [ -s "$LB/nginx.pid" ] && kill -0 "$(cat "$LB/nginx.pid")" 2>/dev/null; then nginx -c "$LB/nginx.conf" -s reload > "$LOG/lb_start.log" 2>&1 < /dev/null
  else setsid nginx -c "$LB/nginx.conf" > "$LOG/lb_start.log" 2>&1 < /dev/null; fi
  sleep 1
fi
ok=0; line=""
for i in $(seq 0 $(( N - 1 ))); do if up $(( 8000 + i )); then ok=$(( ok + 1 )); line="$line gpu$i:yes"; else line="$line gpu$i:no"; fi; done
lb=no; up 9000 && lb=yes
echo "REPLICAS $ok of $N answer ($line ); balancer at 127.0.0.1:9000: $lb"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tr '\n' ';'; echo
for i in $(seq 1 $(( N - 1 ))); do f=$(ls "$LOG"/vllm_*_gpu$i.log 2>/dev/null | head -1); [ -n "$f" ] && ! up $(( 8000 + i )) && echo "gpu$i: $(tail -n 1 "$f" | cut -c1-160)"; done
[ -s "$LOG/lb_access.log" ] && echo "requests by replica: $(awk '{c[$2]++} END {for (k in c) printf "%s=%d ", k, c[k]}' "$LOG/lb_access.log")"
exit 0
