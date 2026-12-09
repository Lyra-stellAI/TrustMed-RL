#!/usr/bin/env bash
# box.sh -- the rented GPU box that serves the doctor model (GiGPO nocov 8B, vLLM), driven from this machine.
# Run it with Git Bash. From PowerShell or cmd, `bash` is the WSL launcher: use `python scripts/box.py <command>`,
# which finds Git Bash by itself; from the notebook: st.box("<command>").
#
#   box.sh status     the instance, its price, the account credit, and whether the model answers here
#   box.sh up         start the stopped instance, restart vLLM on it, open the tunnel   (~3-5 min, billed per hour)
#                     When the GPU of the stopped instance is rented to someone else, vast.ai only QUEUES the start:
#                     it would then start, and bill, whenever that GPU is free again. `up` waits BOX_WAIT_MIN
#                     minutes (default 3) for it and then cancels the request.
#   box.sh tunnel     open the tunnel again (127.0.0.1:18000 on this machine -> vLLM on the box)
#   box.sh stop       stop the instance: GPU billing ends, its disk keeps billing at the storage rate
#   box.sh offer      what a new box would cost right now: the offer `rent` would take. Rents nothing.
#   box.sh rent       rent a new box: shows the offer and its price and asks first (`rent yes`: no question). Seconds.
#   box.sh setup      set the rented box up from nothing (weights, vLLM), wait until it serves, open the tunnel.
#                     ~15 min. Safe to run again: it goes on from wherever the box is.
#   box.sh new        rent, then setup (`new yes`: no question)
#   box.sh destroy    delete the instance and its disk for good (asks you to type the instance id);
#                     `destroy <id>` for an instance other than the one on file
#
# State lives in ../.box/: instance.txt (id), box_addr.txt (ip port), vllm_key.txt (the key of this box's vLLM,
# random, made here), known_hosts, tunnel.pid, tunnel.log; old_<id>/ holds the files of an instance that `rent`
# replaced. No OpenAI key is sent to, or used on, the box.
# The notebook reads ../.box/vllm_key.txt and talks to http://127.0.0.1:18000/v1.
set -u
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
RUNS="$(cd "$ROOT/.." && pwd)"
BOX="$ROOT/.box"; mkdir -p "$BOX"
PORT_LOCAL="${PORT_LOCAL:-18000}"
ARM=qwen3-vl-8b-gigpo-seed2-v7-nocov-s256
KH="$BOX/known_hosts"; KEYF="$BOX/vllm_key.txt"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"
# The offer `rent` takes: the cheapest that matches. The setup (image, vLLM 0.27.1 wheels, CUDA_HOME) has been run on
# RTX PRO 4500 only, so that card is asked for. Without the card name the cheapest matches on 2026-11-30 were a
# Tesla V100 (too old for these wheels) and a GB10 (an ARM machine). Another card: OFFER_QUERY='...' box.sh rent
Q="${OFFER_QUERY:-gpu_name=RTX_PRO_4500 cpu_ram>=48 gpu_ram>=30 num_gpus=1 reliability>0.98 inet_down>=400 inet_down_cost<=0.006 disk_space>=70 cuda_max_good>=13.0 dph_total<=0.5 rentable=true verified=true}"
cmd="${1:-status}"
arg2="${2:-}"
ONFILE="$(cat "$BOX/instance.txt" 2>/dev/null || true)"
case "$cmd" in offer|rent|new|setup) ID="$ONFILE" ;; *) ID="${arg2:-$ONFILE}" ;; esac
t0=$(date +%s); say() { echo "[box +$(( $(date +%s) - t0 ))s] $*"; }
command -v vastai >/dev/null 2>&1 || { echo "vastai (the vast.ai command line) is not on PATH: pip install vastai, then vastai set api-key <key>"; exit 2; }

inst() {   # "<actual status> <intended status> <ip> <ssh port> <$/h running> <$/h stopped> <gpu>"
  vastai show instances --raw 2>/dev/null | python -c "
import sys, json
for i in json.load(sys.stdin):
    if str(i['id']) == '$ID':
        p = (i.get('ports') or {}).get('22/tcp') or [{}]
        print(i.get('actual_status') or 'none', i.get('intended_status') or 'none', i.get('public_ipaddr') or '-',
              p[0].get('HostPort') or '-', round(i.get('dph_total') or 0, 4), round(i.get('storage_total_cost') or 0, 4),
              (i.get('gpu_name') or '-').replace(' ', '_'))
" 2>/dev/null
}
credit() { vastai show user --raw 2>/dev/null | python -c "import sys, json; print(round(json.load(sys.stdin).get('credit') or 0, 4))" 2>/dev/null; }
addr() { read -r IP PORT < "$BOX/box_addr.txt" 2>/dev/null || { IP=""; PORT=""; }; }
sshopts() { SSHO=(-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$KH" -o ConnectTimeout=15 -o ServerAliveInterval=30 -i "$SSH_KEY"); }
rsh() { ssh "${SSHO[@]}" -p "$PORT" "root@$IP" "$@"; }
answers() {   # does the model answer through the tunnel?
  [ -s "$KEYF" ] || return 1
  code=$(curl -s -o /dev/null -m 6 -w '%{http_code}' -H "Authorization: Bearer $(tr -d '\r\n' < "$KEYF")" "http://127.0.0.1:$PORT_LOCAL/v1/models" 2>/dev/null || true)
  [ "$code" = 200 ]
}
tunnel_down() {   # tunnel.pid holds the WINDOWS pid of the ssh process (an MSYS pid means nothing to taskkill)
  if [ -s "$BOX/tunnel.pid" ]; then
    wp=$(cat "$BOX/tunnel.pid")
    if command -v tasklist >/dev/null 2>&1; then
      tasklist //FI "PID eq $wp" //FO CSV //NH 2>/dev/null | grep -qi '"ssh.exe"' && taskkill //F //PID "$wp" >/dev/null 2>&1
    else
      kill "$wp" 2>/dev/null
    fi
    rm -f "$BOX/tunnel.pid"
  fi
}
tunnel_up() {
  addr; sshopts
  [ -n "$IP" ] || { say "no address on file: bash box.sh up"; return 1; }
  answers && { say "tunnel already open: 127.0.0.1:$PORT_LOCAL answers"; return 0; }
  tunnel_down
  ssh -N "${SSHO[@]}" -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes \
      -L "127.0.0.1:$PORT_LOCAL:127.0.0.1:8000" -p "$PORT" "root@$IP" < /dev/null >> "$BOX/tunnel.log" 2>&1 &
  mp=$!; sleep 1
  cat "/proc/$mp/winpid" > "$BOX/tunnel.pid" 2>/dev/null || echo "$mp" > "$BOX/tunnel.pid"
  for i in $(seq 1 20); do answers && { say "tunnel open: http://127.0.0.1:$PORT_LOCAL/v1 answers (model $ARM)"; return 0; }; sleep 2; done
  say "tunnel started (pid $(cat "$BOX/tunnel.pid")) but the model does not answer yet; see $BOX/tunnel.log"; return 1
}
wait_running() {   # $1: how many looks, one every ~12 s (default 75 = 15 min); until the instance runs and has an ssh port; writes box_addr.txt
  local looks=${1:-75} i status ip port
  for i in $(seq 1 "$looks"); do
    set -- $(inst); status=${1:-none}; ip=${3:--}; port=${4:--}
    [ $(( i % 6 )) -eq 1 ] && say "instance $ID: ${status} ${ip}:${port}"
    if [ "$status" = running ] && [ "$port" != - ] && [ "$ip" != - ]; then echo "$ip $port" > "$BOX/box_addr.txt"; say "running at $ip:$port"; return 0; fi
    sleep 10
  done
  return 1
}
wait_ssh() { addr; sshopts; for i in $(seq 1 40); do rsh true 2>/dev/null && { say "ssh ok"; return 0; }; sleep 8; done; say "FAILED: ssh never connected"; return 1; }
wait_model() {   # on the box: until vLLM answers, or its process is gone
  for i in $(seq 1 150); do
    r=$(rsh "code=\$(curl -s -o /dev/null -m 5 -w '%{http_code}' -H \"Authorization: Bearer \$(tr -d '\r\n' < /root/.vllm_key)\" http://127.0.0.1:8000/v1/models); pgrep -f '[v]llm serve' >/dev/null && alive=1 || alive=0; echo \$code \$alive" 2>/dev/null)
    set -- $r
    [ "${1:-}" = 200 ] && { say "vLLM serves"; return 0; }
    [ "${2:-1}" = 0 ] && [ "$i" -gt 3 ] && { say "FAILED: vLLM exited: $(rsh "tail -n 3 /workspace/logs/vllm_*.log 2>/dev/null | tr '\n' ' ' | cut -c1-400")"; return 1; }
    [ $(( i % 6 )) -eq 0 ] && say "loading the model: $(rsh "tail -n 1 /workspace/logs/vllm_*.log 2>/dev/null | cut -c1-160")"
    sleep 5
  done
  say "FAILED: vLLM not serving after 12 min"; return 1
}
pick_offer() {   # the cheapest offer that matches $Q, said in one line; sets offer price gpu gb down ram. Rents nothing.
  local pick
  pick=$(vastai search offers "$Q" -o dph_total --raw 2>/dev/null | python -c "
import sys, json
o = json.load(sys.stdin)
if o:
    x = o[0]; print(x['id'], round(x['dph_total'], 4), (x.get('gpu_name') or '-').replace(' ', '_'), int(x.get('gpu_ram') or 0) // 1024, round(x.get('inet_down_cost') or 0, 4), int((x.get('cpu_ram') or 0) / 1024))
")
  read -r offer price gpu gb down ram <<< "$pick"
  [ -n "${ram:-}" ] || { echo "no offer matches: $Q"; echo "(the setup has been run on RTX PRO 4500 only; another card: OFFER_QUERY='...' box.sh rent)"; return 1; }
  echo "cheapest matching offer: $gpu, $gb GB, $ram GB of RAM, \$$price/h (plus \$$down per GB downloaded: ~18 GB of weights). Credit: \$$(credit)."
}
rent() {   # $1 = yes: rent without the question. Leaves the new id in instance.txt and a new key in vllm_key.txt.
  local confirm="${1:-}" old="$ONFILE" cur="" offer price gpu gb down ram answer out
  [ -f "$SSH_KEY.pub" ] || { echo "no $SSH_KEY.pub"; return 1; }
  if [ -n "$old" ]; then
    cur=$(ID="$old"; inst); cur="${cur%% *}"
    case "$cur" in running|loading|scheduling|created)
      echo "instance $old is $cur on this account already. Nothing rented. box.sh setup goes on with it; box.sh stop or box.sh destroy ends it."; return 1 ;;
    esac
  fi
  pick_offer || return 1
  echo "Setting it up takes ~15 min; it bills per hour from the moment it starts until you stop or destroy it."
  if [ "$confirm" != yes ]; then
    read -r -p "Rent it? [y/N] " answer || answer=""
    answer="${answer%$'\r'}"
    [ "$answer" = y ] || { echo "nothing rented (without the question: box.sh rent yes)"; return 1; }
  fi
  out=$(vastai create instance "$offer" --image vastai/base-image:cuda-12.8.1-auto --disk 60 --ssh --direct --label doctor-box --raw 2>/dev/null)
  ID=$(printf '%s' "$out" | python -c "import sys, json; print(json.load(sys.stdin).get('new_contract') or '')" 2>/dev/null)   # the reply also holds an instance key: never printed or stored
  if [ -z "$ID" ]; then
    ID="$old"
    echo "the instance was not created: $(printf '%s' "$out" | python -c "
import sys, json
try:
    d = json.load(sys.stdin); print(d.get('msg') or d.get('error') or 'no reason given')
except Exception:
    print('no readable reply from vast.ai (the offer may have just been taken: run it again)')
" 2>/dev/null)"
    return 1
  fi
  if [ -n "$old" ] && [ "$old" != "$ID" ]; then      # the files of the instance this one replaces
    tunnel_down
    mkdir -p "$BOX/old_$old"
    for f in instance.txt box_addr.txt known_hosts vllm_key.txt; do [ -f "$BOX/$f" ] && mv -f "$BOX/$f" "$BOX/old_$old/$f"; done
    [ "$cur" != "" ] && echo "note: the earlier instance $old is still on the account and its disk bills until it is destroyed: box.sh destroy $old"
  fi
  echo "$ID" > "$BOX/instance.txt"; rm -f "$BOX/known_hosts" "$BOX/box_addr.txt"
  vastai attach ssh "$ID" "$(cut -d' ' -f1,2 "$SSH_KEY.pub")" >/dev/null 2>&1      # key type and key only: the comment field is not sent
  python -c "import secrets; print(secrets.token_hex(24))" > "$KEYF"
  echo "rented: instance $ID ($gpu, \$$price/h). It bills from the moment it runs. Next: box.sh setup"
}
setup_box() {   # the instance on file, from wherever it is, to a served model and an open tunnel
  local where r=""
  [ -n "$ID" ] || { echo "no instance on file: box.sh rent"; return 1; }
  [ -s "$KEYF" ] || python -c "import secrets; print(secrets.token_hex(24))" > "$KEYF"
  wait_running || { say "FAILED: instance $ID is not running after 15 min. It exists and bills once it runs: box.sh stop, or box.sh destroy"; return 1; }
  wait_ssh || { say "instance $ID is running and billed: box.sh stop, or box.sh destroy"; return 1; }
  # [v]llm, [b]ox_all: a pattern that does not match the command line of the shell that carries it
  where=$(rsh "if pgrep -f '[v]llm serve' >/dev/null && grep -q '^READY' /workspace/logs/ready.txt 2>/dev/null; then echo serving; elif pgrep -f '[b]ox_all.sh' >/dev/null; then echo setting_up; else echo fresh; fi" 2>/dev/null)
  case "$where" in
    serving) say "the box serves already" ;;
    setting_up) say "the setup is under way on the box: waiting for it" ;;
    fresh)
      rsh "mkdir -p /workspace/scripts /workspace/logs && touch /root/.no_auto_tmux"
      scp "${SSHO[@]}" -P "$PORT" -q "$RUNS/staged_course_1023/scripts/box_gpu.sh" "$RUNS/ablation_nocov_nopb/scripts/serve_nocov.sh" \
          "$HERE/box_all.sh" "root@$IP:/workspace/scripts/" || { say "FAILED: scp"; return 1; }
      rsh "umask 077; cat > /root/.vllm_key" < "$KEYF"
      rsh "sed -i 's/\r\$//' /workspace/scripts/*.sh; setsid nohup bash /workspace/scripts/box_all.sh > /workspace/logs/box_all.out 2>&1 < /dev/null & echo started"
      sleep 5 ;;
    *) say "FAILED: the box did not say where its setup is (ssh). Run box.sh setup again."; return 1 ;;
  esac
  for i in $(seq 1 120); do
    r=$(rsh "cat /workspace/logs/ready.txt 2>/dev/null" 2>/dev/null); [ -n "$r" ] && break
    [ $(( i % 8 )) -eq 0 ] && say "setting up: $(rsh "tail -n 1 /workspace/logs/box_all.out 2>/dev/null; du -sh /workspace/ckpts 2>/dev/null | cut -f1" 2>/dev/null | tr '\n' ' ' | cut -c1-200)"
    sleep 15
  done
  say "box says: ${r:-nothing after 30 min}"
  case "$r" in
    READY*) tunnel_up && say "READY. Stop it when you are done: box.sh stop" ;;
    *) rsh "tail -n 5 /workspace/logs/box_all.out"; return 1 ;;
  esac
}

case "$cmd" in
status)
  [ -n "$ID" ] || { echo "no instance on file ($BOX/instance.txt): box.sh rent"; exit 1; }
  set -- $(inst)
  [ $# -ge 6 ] || { echo "instance $ID: not found on this vast.ai account (destroyed?)"; echo "credit: \$$(credit)"; exit 1; }
  echo "instance $ID ($7): $1 (wanted: $2)   address $3:$4"
  echo "price: \$$5/h while running, \$$6/h while stopped (its disk)   account credit: \$$(credit)"
  if answers; then echo "model: answers at http://127.0.0.1:$PORT_LOCAL/v1 ($ARM)"; else echo "model: no answer at http://127.0.0.1:$PORT_LOCAL/v1 (instance stopped, vLLM not up, or tunnel closed)"; fi
  ;;
up)
  [ -n "$ID" ] || { echo "no instance on file: box.sh rent"; exit 1; }
  [ -s "$KEYF" ] || { echo "no $KEYF: this box's vLLM key is gone; box.sh setup makes a new one"; exit 1; }
  set -- $(inst); [ $# -ge 6 ] || { echo "instance $ID not found on this account"; exit 1; }
  say "instance $ID is $1; \$$5/h while running; credit \$$(credit)"
  looks=75
  if [ "$1" != running ]; then
    reply=$(vastai start instance "$ID" 2>&1 | head -n 2); echo "$reply"
    case "$reply" in *unavailable*|*queued*)
      mins="${BOX_WAIT_MIN:-3}"; looks=$(( mins * 5 ))
      say "the GPU of this stopped instance is rented to someone else right now; vast.ai has queued the start. Waiting $mins min for it." ;;
    esac
  fi
  if ! wait_running "$looks"; then
    vastai stop instance "$ID" 2>&1 | head -n 1     # a queued start would begin, and bill, whenever the GPU is free again
    say "NOT STARTED: instance $ID did not come up, and the start request is cancelled: only its disk is billed."
    say "Try again later (BOX_WAIT_MIN=30 box.sh up waits longer), or rent another machine: box.sh new"
    exit 1
  fi
  wait_ssh || exit 1
  if rsh "pgrep -f '[v]llm serve' >/dev/null"; then say "vLLM already running on the box"
  else
    rsh "umask 077; cat > /root/.vllm_key" < "$KEYF"
    rsh "mkdir -p /workspace/logs && bash /workspace/scripts/box_gpu.sh vllm" 2>&1 | tail -n 2
  fi
  wait_model || exit 1
  tunnel_up || exit 1
  say "READY. Stop it when you are done: box.sh stop"
  ;;
tunnel) tunnel_up ;;
stop)
  [ -n "$ID" ] || { echo "no instance on file"; exit 1; }
  [ "$ID" = "$ONFILE" ] && tunnel_down
  vastai stop instance "$ID" 2>&1 | head -n 2
  set -- $(inst); echo "instance $ID: ${1:-?} (wanted: ${2:-?}); its disk now bills \$${6:-?}/h until you destroy it   credit \$$(credit)"
  ;;
destroy)
  [ -n "$ID" ] || { echo "no instance on file"; exit 1; }
  echo "This deletes instance $ID and its disk (the 17.5 GB checkpoint and the vLLM install on it). It cannot be undone;"
  echo "a new box takes ~15 min to set up (box.sh new)."
  read -r -p "Type the instance id to confirm: " typed
  typed="${typed%$'\r'}"
  [ "$typed" = "$ID" ] || { echo "not confirmed; nothing done"; exit 1; }
  [ "$ID" = "$ONFILE" ] && tunnel_down
  vastai destroy instance "$ID" -y 2>&1 | head -n 2
  if [ "$ID" = "$ONFILE" ]; then rm -f "$BOX/instance.txt" "$BOX/box_addr.txt" "$BOX/known_hosts"; fi
  rm -rf "$BOX/old_$ID"
  echo "credit \$$(credit)"
  ;;
offer) pick_offer ;;
rent) rent "$arg2" ;;
setup) setup_box ;;
new) rent "$arg2" && setup_box ;;
*) sed -n '2,19p' "$0"; exit 2 ;;
esac
