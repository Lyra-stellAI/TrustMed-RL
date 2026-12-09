#!/usr/bin/env bash
# box_lb.sh [start|tunnel|status] -- the box's other GPUs and the balancer, from this PC.
#
#   start    sends box_replicas.sh to the box and runs it there (the model on every GPU, nginx at the box's port 9000),
#            then opens the tunnel; run it again to see how far the replicas are (a replica takes ~3 minutes to load)
#   tunnel   127.0.0.1:18101 here -> the balancer on the box (opened again when it has closed)
#   status   does the balancer answer here?
# The doctor's address for a run is then VLLM_URL=http://127.0.0.1:18101/v1 (run.env). The tunnel of scripts/box.sh
# (127.0.0.1:18100 -> the first GPU alone, 127.0.0.1:18130 -> search) stays as it is.
# The box is the one on file in BOX_DIR (address, host key, vLLM key): nothing of it is kept in this folder.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
BOX_DIR=${BOX_DIR:-/d/Trustmed-RL/ICLR_Submission/Eval/runs/staged_hospital_1023/nogate_cov_20261204/.box}
PORT_LB=${PORT_LB:-18101}
read -r IP PORT < "$BOX_DIR/box_addr.txt" 2>/dev/null || { echo "no box address on file in $BOX_DIR"; exit 1; }
SSHO=(-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$BOX_DIR/known_hosts" -o ConnectTimeout=15 -o ServerAliveInterval=30 -i "${SSH_KEY:-$HOME/.ssh/id_ed25519}")
answers() { [ "$(curl -s -o /dev/null -m 6 -w '%{http_code}' -H "Authorization: Bearer $(tr -d '\r\n' < "$BOX_DIR/vllm_key.txt")" "http://127.0.0.1:$PORT_LB/v1/models" 2>/dev/null)" = 200 ]; }
tunnel() {
  answers && { echo "balancer answers at http://127.0.0.1:$PORT_LB/v1"; return 0; }
  if [ -s "$BOX_DIR/lb_tunnel.pid" ]; then
    wp=$(cat "$BOX_DIR/lb_tunnel.pid")
    tasklist //FI "PID eq $wp" //FO CSV //NH 2>/dev/null | grep -qi '"ssh.exe"' && taskkill //F //PID "$wp" > /dev/null 2>&1
    rm -f "$BOX_DIR/lb_tunnel.pid"
  fi
  ssh -N "${SSHO[@]}" -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes -L "127.0.0.1:$PORT_LB:127.0.0.1:9000" \
      -p "$PORT" "root@$IP" < /dev/null >> "$BOX_DIR/lb_tunnel.log" 2>&1 &
  mp=$!; sleep 1
  cat "/proc/$mp/winpid" > "$BOX_DIR/lb_tunnel.pid" 2>/dev/null || echo "$mp" > "$BOX_DIR/lb_tunnel.pid"
  for i in 1 2 3 4 5 6 7 8 9 10; do answers && { echo "balancer answers at http://127.0.0.1:$PORT_LB/v1"; return 0; }; sleep 2; done
  echo "the tunnel to the balancer is open (pid $(cat "$BOX_DIR/lb_tunnel.pid")) but nothing answers yet"; return 1
}
case "${1:-status}" in
start)
  ssh "${SSHO[@]}" -p "$PORT" "root@$IP" 'bash -s' < "$HERE/box_replicas.sh" 2>&1 | grep -v "^Welcome to vast\|^Have fun" | cut -c1-300
  tunnel ;;
tunnel) tunnel ;;
status) if answers; then echo "balancer answers at http://127.0.0.1:$PORT_LB/v1"; else echo "no answer at http://127.0.0.1:$PORT_LB/v1"; exit 1; fi ;;
*) echo "box_lb.sh start|tunnel|status"; exit 2 ;;
esac
