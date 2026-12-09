#!/usr/bin/env bash
# box.sh -- the rented box of nogate_cov_20261204: the GiGPO doctor WITH coverage (8B, vLLM) and the search server with
# the paper's corpora, on one machine, driven from this one. It is a second box: it shares nothing with ../../.box
# (the nocov box of the notebooks, 127.0.0.1:18000), which this script never reads or writes.
# Run it with Git Bash. From PowerShell or cmd, `bash` is the WSL launcher: use `python scripts/box.py <command>`.
#
#   box.sh status     the instance, its price, the account credit, whether the model and the search answer here
#   box.sh offer      what a new box would cost right now: the offer `rent` would take. Rents nothing.
#   box.sh rent       rent it: shows the offer and its price and asks first (`rent yes`: no question). Seconds.
#   box.sh setup      set the rented box up from nothing (corpus ~125 GB, weights 17.5 GB, two venvs, both servers),
#                     wait until both answer, open the tunnel. ~25-35 min. Safe to run again: it goes on from
#                     wherever the box is.
#   box.sh up         start the stopped instance, restart both servers, open the tunnel
#   box.sh tunnel     open the tunnel again (127.0.0.1:18100 -> vLLM, 127.0.0.1:18130 -> search)
#   box.sh stop       stop the instance: GPU billing ends, its disk keeps billing at the storage rate
#   box.sh destroy    delete the instance and its disk for good (asks you to type the instance id)
#
# State lives in ../.box/: instance.txt (id), box_addr.txt (ip port), vllm_key.txt (the key of this box's vLLM,
# random, made here), known_hosts, tunnel.pid, tunnel.log.
# What goes to the box: the search package (ICLR_Submission/GRPO/search), three setup scripts, the vLLM key, and the
# Hugging Face READ token of the root .env (statpearls / textbooks are a private dataset); the box deletes the
# token when the pull has ended. No OpenAI key is sent to, or used on, the box.
set -u
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"                         # nogate_cov_20261204
REPO="$(cd "$ROOT/../../../../.." && pwd)"             # the repository root (holds .env)
BOX="$ROOT/.box"; mkdir -p "$BOX"
PORT_LOCAL="${PORT_LOCAL:-18100}"                      # vLLM here
PORT_SEARCH="${PORT_SEARCH:-18130}"                    # the search server here
ARM=qwen3-vl-8b-gigpo-seed2-v7-s256
DISK="${DISK:-230}"                                    # GB: corpus ~125, weights 17.5, two venvs ~15, room to spare
HOURS="${HOURS:-4}"                                    # how long the box is expected to run, for choosing the offer
KH="$BOX/known_hosts"; KEYF="$BOX/vllm_key.txt"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"
# Cards of the generation the setup (image, vLLM 0.27.1 wheels, CUDA_HOME) has run on (RTX PRO 4500 / PRO 6000), with
# the RAM the search server needs beside vLLM. Another card: OFFER_QUERY='...' box.sh rent
Q="${OFFER_QUERY:-gpu_name in [RTX_PRO_5000,RTX_5090,RTX_PRO_6000,RTX_PRO_4500] gpu_ram>=30 num_gpus=1 cpu_ram>=100 cpu_cores_effective>=12 disk_space>=$(( DISK + 10 )) reliability>0.99 inet_down>=800 inet_down_cost<=0.004 cuda_max_good>=13.0 dph_total<=1.0 rentable=true verified=true}"
cmd="${1:-status}"
arg2="${2:-}"
ONFILE="$(cat "$BOX/instance.txt" 2>/dev/null || true)"
case "$cmd" in offer|rent|setup) ID="$ONFILE" ;; *) ID="${arg2:-$ONFILE}" ;; esac
t0=$(date +%s); say() { echo "[box +$(( $(date +%s) - t0 ))s] $*"; }
command -v vastai >/dev/null 2>&1 || export PATH="$PATH:/c/Users/Amber/miniconda3/Scripts:/c/Users/Amber/miniconda3"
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
search_answers() { case "$(curl -s -m 6 "http://127.0.0.1:$PORT_SEARCH/health" 2>/dev/null | head -c 400)" in *'"status"'*) return 0 ;; *) return 1 ;; esac; }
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
  [ -n "$IP" ] || { say "no address on file: box.sh up"; return 1; }
  answers && search_answers && { say "tunnel already open: model at 127.0.0.1:$PORT_LOCAL and search at 127.0.0.1:$PORT_SEARCH answer"; return 0; }
  tunnel_down
  ssh -N "${SSHO[@]}" -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes \
      -L "127.0.0.1:$PORT_LOCAL:127.0.0.1:8000" -L "127.0.0.1:$PORT_SEARCH:127.0.0.1:8130" -p "$PORT" "root@$IP" < /dev/null >> "$BOX/tunnel.log" 2>&1 &
  mp=$!; sleep 1
  cat "/proc/$mp/winpid" > "$BOX/tunnel.pid" 2>/dev/null || echo "$mp" > "$BOX/tunnel.pid"
  for i in $(seq 1 20); do
    answers && search_answers && { say "tunnel open: http://127.0.0.1:$PORT_LOCAL/v1 (model $ARM) and http://127.0.0.1:$PORT_SEARCH (search) answer"; return 0; }
    sleep 2
  done
  say "tunnel started (pid $(cat "$BOX/tunnel.pid")) but not both answer yet (model: $(answers && echo yes || echo no), search: $(search_answers && echo yes || echo no)); see $BOX/tunnel.log"; return 1
}
wait_running() {   # $1: how many looks, one every ~12 s (default 75 = 15 min); writes box_addr.txt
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
wait_ready() {   # until /workspace/logs/ready.txt holds a line; $1 = looks of 15 s
  local r="" i
  for i in $(seq 1 "${1:-200}"); do
    r=$(rsh "cat /workspace/logs/ready.txt 2>/dev/null" 2>/dev/null); [ -n "$r" ] && break
    [ $(( i % 8 )) -eq 0 ] && say "setting up: $(rsh "tail -n 1 /workspace/logs/box_all.out 2>/dev/null | cut -c1-150; echo ' | corpus' \$(du -sh /workspace/corpus 2>/dev/null | cut -f1) '| weights' \$(du -sh /workspace/ckpts 2>/dev/null | cut -f1)" 2>/dev/null | tr '\n' ' ' | cut -c1-260)"
    sleep 15
  done
  say "box says: ${r:-nothing yet}"
  case "$r" in READY*) return 0 ;; *) rsh "tail -n 6 /workspace/logs/box_all.out" 2>/dev/null; return 1 ;; esac
}
hf_token() {   # the Hugging Face read token of the root .env that opens the private corpus dataset; never printed
  local name tok code
  for name in HF_TOKEN HF_TOKEN_RL; do
    tok=$(grep -E "^$name=" "$REPO/.env" 2>/dev/null | head -n 1 | cut -d= -f2- | tr -d '\r\n"'"'"' ')
    [ -n "$tok" ] || continue
    code=$(curl -s -o /dev/null -m 20 -w '%{http_code}' -H "Authorization: Bearer $tok" "https://huggingface.co/api/datasets/Lyra-stellAI/trustmed-local-corpus-2026-07" 2>/dev/null || true)
    if [ "$code" = 200 ]; then HFTOK="$tok"; HFNAME="$name"; return 0; fi
  done
  HFTOK=""; return 1
}
pick_offer() {   # the offer that matches $Q with the lowest cost over $HOURS hours (rent + the ~145 GB it downloads). Rents nothing.
  local pick
  pick=$(vastai search offers "$Q" --storage "$DISK" -o dph_total --raw 2>/dev/null | python -c "
import sys, json
o = json.load(sys.stdin)
if o:
    cost = lambda x: x['dph_total'] * $HOURS + (x.get('inet_down_cost') or 0) * 145
    x = min(o, key=cost)
    print(x['id'], round(x['dph_total'], 4), (x.get('gpu_name') or '-').replace(' ', '_'), int(x.get('gpu_ram') or 0) // 1024, round(x.get('inet_down_cost') or 0, 4), int((x.get('cpu_ram') or 0) / 1024), int(x.get('inet_down') or 0), round(cost(x), 2), (x.get('geolocation') or '-').replace(' ', '_'))
")
  read -r offer price gpu gb down ram mbps total where <<< "$pick"
  [ -n "${where:-}" ] || { echo "no offer matches: $Q"; return 1; }
  echo "offer $offer: $gpu $gb GB, $ram GB of RAM, $mbps Mbit/s down, $where: \$$price/h with a $DISK GB disk, plus \$$down per GB downloaded (~145 GB)."
  echo "About \$$total for $HOURS hours, setup included. Credit: \$$(credit)."
}
rent() {   # $1 = yes: rent without the question. Leaves the new id in instance.txt and a new key in vllm_key.txt.
  local confirm="${1:-}" cur="" offer price gpu gb down ram mbps total where answer out
  [ -f "$SSH_KEY.pub" ] || { echo "no $SSH_KEY.pub"; return 1; }
  if [ -n "$ONFILE" ]; then
    cur=$(ID="$ONFILE"; inst); cur="${cur%% *}"
    [ -n "$cur" ] && { echo "instance $ONFILE is on file for this run and is ${cur} on the account. Nothing rented. box.sh setup goes on with it; box.sh stop or box.sh destroy ends it."; return 1; }
  fi
  pick_offer || return 1
  echo "Setting it up takes ~25-35 min; it bills per hour from the moment it starts until you stop or destroy it."
  if [ "$confirm" != yes ]; then
    read -r -p "Rent it? [y/N] " answer || answer=""
    answer="${answer%$'\r'}"
    [ "$answer" = y ] || { echo "nothing rented (without the question: box.sh rent yes)"; return 1; }
  fi
  out=$(vastai create instance "$offer" --image vastai/base-image:cuda-12.8.1-auto --disk "$DISK" --ssh --direct --label doctor-cov-box --raw 2>/dev/null)
  ID=$(printf '%s' "$out" | python -c "import sys, json; print(json.load(sys.stdin).get('new_contract') or '')" 2>/dev/null)   # the reply also holds an instance key: never printed or stored
  if [ -z "$ID" ]; then
    echo "the instance was not created: $(printf '%s' "$out" | python -c "
import sys, json
try:
    d = json.load(sys.stdin); print(d.get('msg') or d.get('error') or 'no reason given')
except Exception:
    print('no readable reply from vast.ai (the offer may have just been taken: run it again)')
" 2>/dev/null)"
    return 1
  fi
  echo "$ID" > "$BOX/instance.txt"; rm -f "$BOX/known_hosts" "$BOX/box_addr.txt"
  vastai attach ssh "$ID" "$(cut -d' ' -f1,2 "$SSH_KEY.pub")" >/dev/null 2>&1      # key type and key only: the comment field is not sent
  python -c "import secrets; print(secrets.token_hex(24))" > "$KEYF"
  echo "rented: instance $ID ($gpu, \$$price/h). It bills from the moment it runs. Next: box.sh setup"
}
setup_box() {   # the instance on file, from wherever it is, to a served model, a served search and an open tunnel
  local where
  [ -n "$ID" ] || { echo "no instance on file: box.sh rent"; return 1; }
  [ -s "$KEYF" ] || python -c "import secrets; print(secrets.token_hex(24))" > "$KEYF"
  wait_running || { say "FAILED: instance $ID is not running after 15 min. It exists and bills once it runs: box.sh stop, or box.sh destroy"; return 1; }
  wait_ssh || { say "instance $ID is running and billed: box.sh stop, or box.sh destroy"; return 1; }
  # [v]llm, [b]ox_all: a pattern that does not match the command line of the shell that carries it
  where=$(rsh "if pgrep -f '[v]llm serve' >/dev/null && pgrep -f '[m]edical_search.server' >/dev/null && grep -q '^READY' /workspace/logs/ready.txt 2>/dev/null; then echo serving; elif pgrep -f '[b]ox_all_cov.sh' >/dev/null; then echo setting_up; else echo fresh; fi" 2>/dev/null)
  case "$where" in
    serving) say "the box serves already" ;;
    setting_up) say "the setup is under way on the box: waiting for it" ;;
    fresh)
      rsh "mkdir -p /workspace/scripts /workspace/logs && touch /root/.no_auto_tmux"
      scp "${SSHO[@]}" -P "$PORT" -q "$HERE/box_setup_cov.sh" "$HERE/serve_cov.sh" "$HERE/box_all_cov.sh" "$HERE/box_weights_named.sh" "$HERE/box_corpus_fast.sh" "root@$IP:/workspace/scripts/" || { say "FAILED: scp"; return 1; }
      tar -C "$REPO/ICLR_Submission/GRPO" --exclude=__pycache__ --exclude=.pytest_cache -czf - search | rsh "tar -C /workspace -xzf -" || { say "FAILED: sending the search package"; return 1; }
      rsh "umask 077; cat > /root/.vllm_key" < "$KEYF"
      if rsh "grep -q CORPUS_STAGE_DONE /workspace/logs/corpus.log 2>/dev/null"; then say "corpus already on the box"
      else
        hf_token || { say "FAILED: neither HF_TOKEN nor HF_TOKEN_RL of $REPO/.env opens the private corpus dataset"; return 1; }
        printf '%s' "$HFTOK" | rsh "umask 077; cat > /root/.hf_tok"; HFTOK=""
        say "Hugging Face read token ($HFNAME) sent for the corpus pull; the box deletes it afterwards"
      fi
      rsh "sed -i 's/\r\$//' /workspace/scripts/*.sh /workspace/search/*.sh /workspace/search/*.md5; setsid nohup bash /workspace/scripts/box_all_cov.sh > /workspace/logs/box_all.out 2>&1 < /dev/null & echo started"
      sleep 5 ;;
    *) say "FAILED: the box did not say where its setup is (ssh). Run box.sh setup again."; return 1 ;;
  esac
  wait_ready 240 || return 1
  tunnel_up && say "READY. Stop it when you are done: box.sh stop"
}

case "$cmd" in
status)
  [ -n "$ID" ] || { echo "no instance on file ($BOX/instance.txt): box.sh rent"; exit 1; }
  set -- $(inst)
  [ $# -ge 6 ] || { echo "instance $ID: not found on this vast.ai account (destroyed?)"; echo "credit: \$$(credit)"; exit 1; }
  echo "instance $ID ($7): $1 (wanted: $2)   address $3:$4"
  echo "price: \$$5/h while running, \$$6/h while stopped (its disk)   account credit: \$$(credit)"
  if answers; then echo "model: answers at http://127.0.0.1:$PORT_LOCAL/v1 ($ARM)"; else echo "model: no answer at http://127.0.0.1:$PORT_LOCAL/v1 (instance stopped, vLLM not up, or tunnel closed)"; fi
  if search_answers; then echo "search: answers at http://127.0.0.1:$PORT_SEARCH"; else echo "search: no answer at http://127.0.0.1:$PORT_SEARCH"; fi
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
    exit 1
  fi
  wait_ssh || exit 1
  rsh "umask 077; cat > /root/.vllm_key" < "$KEYF"
  rsh "setsid nohup bash /workspace/scripts/box_all_cov.sh > /workspace/logs/box_all.out 2>&1 < /dev/null & echo started"
  sleep 5
  wait_ready 160 || exit 1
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
  echo "This deletes instance $ID and its disk (the corpus, the checkpoint and both installs on it). It cannot be undone;"
  echo "a new box takes ~25-35 min to set up."
  read -r -p "Type the instance id to confirm: " typed
  typed="${typed%$'\r'}"
  [ "$typed" = "$ID" ] || { echo "not confirmed; nothing done"; exit 1; }
  [ "$ID" = "$ONFILE" ] && tunnel_down
  vastai destroy instance "$ID" -y 2>&1 | head -n 2
  if [ "$ID" = "$ONFILE" ]; then rm -f "$BOX/instance.txt" "$BOX/box_addr.txt" "$BOX/known_hosts"; fi
  echo "credit \$$(credit)"
  ;;
offer) pick_offer ;;
rent) rent "$arg2" ;;
setup) setup_box ;;
*) sed -n '2,22p' "$0"; exit 2 ;;
esac
