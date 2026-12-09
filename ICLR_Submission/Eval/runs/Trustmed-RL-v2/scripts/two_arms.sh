#!/usr/bin/env bash
# two_arms.sh NAME_A NAME_B -- ONE start of a box for TWO runs of this folder, side by side; then the box is stopped.
#
# Amber 2026-12-09 16:30 EST: "跑这100例，A4开和关" -- the same cases twice, with and without the decision model
# (runs/a4_on_100, runs/a4_off_100). The two runs ask the same doctor endpoint at the same time, so the load is the
# same for both; each has its own driver (scripts/run_shards.sh NAME, started with KEEP_BOX=1: neither stops the box
# under the other), its own shards, its own scoring loop.
#
#   1. a stopped instance of the box folder is started (box.py up). With several GPUs: every GPU is made to serve with
#      the 8192 line (scripts/box_start_kv.sh, sent to the box) and the balancer is put in front (scripts/box_lb.sh
#      start; the runs ask 127.0.0.1:18101). With one GPU: the box as `box.py up` leaves it, the runs ask
#      127.0.0.1:18100 (VLLM_URL of both run.env is written so, with the words of ONE_GPU_SET).
#   2. both drivers are started: each checks its first cases, runs its list, scores while it runs
#   3. the box is stopped as soon as both drivers have ended their episodes ("driver rc=" in logs/driver.log, or the
#      driver's process is gone), and in any case BOX_MIN minutes (default 60) after its start; the drivers' last
#      scoring rounds, which need no box, are waited for after that
# Nothing is rented and nothing is destroyed here. A box that is already running is somebody's: it is left alone. A
# start that does not come (the GPU of the stopped instance is rented to someone else) is withdrawn.
#   BOXES="old_64048193 new_64186945"   state folders under <box folder>/.box/ (instance.txt, box_addr.txt, known_hosts,
#                vllm_key.txt), tried in turn until one comes up; its state of today is written back there at the end.
#                Without it: the instance on file in .box/ alone.
#   WAIT_MAX_MIN=<n>   when no box comes up (their GPUs are rented to someone else), they are asked again every
#                WAIT_PAUSE_S seconds (default 180) for up to n minutes (default 0: one round). Waiting costs nothing.
#                To end the waiting: create runs/NAME_A/stop_waiting
#   TRY_MIN=<n>  how long a queued start of one box is waited for before it is withdrawn (default 3)
#   RESTORE=fast_64633971   the state folder put back on file in .box/ at the end (the box the folder is left with)
#   ONE_GPU_SET="WORKERS=6 MAX_MIN=130"   VAR=value words written into both run.env when the box has ONE GPU
#   BOX_MIN=<n>  BOX_MIN_ONE=<n>   the limit of step 3, for a box with several GPUs / with one GPU (default: BOX_MIN)
#   CODE=<a code snapshot of this folder>   as for run_shards.sh (code_a4 for runs with the A4 decision model)
#   REHEARSE=1   no box, no model, no API call: both drivers with DRY=1 (scripted doctor, canned patient), each with
#                its own stand-in search port. Use folders named _dry_*: never a result.
# Log: runs/NAME_A/logs/two_arms.log; each driver: runs/NAME/logs/driver.log, driver.out
set -u
V2="$(cd "$(dirname "$0")/.." && pwd)"
OLD=${OLD:-/d/Trustmed-RL/ICLR_Submission/Eval/runs/staged_hospital_1023/nogate_cov_20261204}
BOX_DIR=$OLD/.box
PY=/c/Users/Amber/miniconda3/python.exe
A=${1:?the folder of the first run under runs/}; B=${2:?the folder of the second run under runs/}
export CODE=${CODE:-$V2/code}
BOX_MIN=${BOX_MIN:-60}
BOXES=${BOXES:-}; RESTORE=${RESTORE:-}; ONE_GPU_SET=${ONE_GPU_SET:-}
DOCTOR=${MODEL:-qwen3-vl-8b-gigpo-seed2-v7-s256}
REH=${REHEARSE:-}
STATE=(instance.txt box_addr.txt known_hosts vllm_key.txt)
export PYTHONIOENCODING=utf-8
unset KEEP_BOX DRY DRY_PORT SMOKE_ONLY LIMIT_CASES
[ "$A" != "$B" ] || { echo "two different runs"; exit 4; }
for n in "$A" "$B"; do
  [ -f "$V2/runs/$n/run.env" ] || { echo "no runs/$n/run.env"; exit 4; }
  mkdir -p "$V2/runs/$n/logs"
  # a driver log of an earlier start would be read as this start's ("driver rc=")
  [ -f "$V2/runs/$n/logs/driver.log" ] && mv "$V2/runs/$n/logs/driver.log" "$V2/runs/$n/logs/driver.before_$(date +%m%d_%H%M%S).log"
done
for c in $BOXES $RESTORE; do for f in "${STATE[@]}"; do [ -s "$BOX_DIR/$c/$f" ] || { echo "no $BOX_DIR/$c/$f"; exit 4; }; done; done
LOG=$V2/runs/$A/logs/two_arms.log
say() { echo "[two_arms $(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
box() { "$PY" "$OLD/scripts/box.py" "$@"; }
hide() { grep -v "^Welcome to vast\|^Have fun" | grep -vi 'api[-_ ]\{0,1\}key' | cut -c1-300; }   # never a key in a log of this folder
set_env() {   # $1 run, $2 VAR=value: written into its run.env (before its driver starts, never after)
  local f=$V2/runs/$1/run.env k=${2%%=*}
  if grep -q "^$k=" "$f"; then sed -i "s|^$k=.*|$2|" "$f"; else echo "$2" >> "$f"; fi
}
stop_box() {   # asked again until vast.ai shows the instance as wanted stopped
  local i s
  for i in 1 2 3 4 5 6; do
    box stop 2>&1 | tail -n 1 | hide | tee -a "$LOG"
    s=$(box status 2>&1 | head -n 1)
    case "$s" in *"(wanted: stopped)"*) return 0 ;; esac
    say "the box does not show as stopped (${s:0:120}): asked again in 30 s"; sleep 30
  done
  say "THE BOX COULD NOT BE STOPPED FROM HERE: python scripts/box.py stop"; return 1
}
UP=""; USED=""; TIMER=""; T0=$(date +%s)
finish() {
  if [ -n "$UP" ]; then
    say "ending: stopping the box"; stop_box
    say "the box was up $(( ($(date +%s) - T0) / 60 )) min"
  fi
  case "$TIMER" in ''|*[!0-9]*) ;; *) taskkill //PID "$TIMER" //T //F > /dev/null 2>&1 ;; esac      # before another box is put on file
  if [ -n "$USED" ]; then      # the state of the box that ran, with its address of today, back into its folder
    for f in "${STATE[@]}"; do cp -p "$BOX_DIR/$f" "$BOX_DIR/$USED/$f" 2>/dev/null; done
  fi
  if [ -n "$RESTORE" ] && [ -z "$REH" ]; then
    for f in "${STATE[@]}"; do cp -p "$BOX_DIR/$RESTORE/$f" "$BOX_DIR/$f"; done
    say "on file in .box/ again: $RESTORE (instance $(tr -d '\r\n ' < "$BOX_DIR/instance.txt"))"
  fi
}
trap finish EXIT

say "two runs side by side on one start of a box: $A and $B; code $(basename "$CODE")${REH:+   [REHEARSAL: no box, scripted doctor, canned patient]}"
if [ -z "$REH" ]; then
  cands=($BOXES); [ ${#cands[@]} -gt 0 ] || cands=("")
  t_end=$(( $(date +%s) + ${WAIT_MAX_MIN:-0} * 60 )); round=0
  uplog=$BOX_DIR/up_two_arms.log
  rm -f "$V2/runs/$A/stop_waiting"
  while :; do
    round=$(( round + 1 )); loud=""; [ $(( round % 5 )) -eq 1 ] && loud=1       # rounds 1, 6, 11, ... are written to the log
    for c in "${cands[@]}"; do
      if [ -f "$V2/runs/$A/stop_waiting" ]; then say "runs/$A/stop_waiting is there: no more tries (round $round)"; exit 7; fi
      if [ -n "$c" ]; then for f in "${STATE[@]}"; do cp -p "$BOX_DIR/$c/$f" "$BOX_DIR/$f"; done; fi
      s=$(box status 2>&1 | head -n 1)
      case "$s" in
        *"(wanted: stopped)"*) ;;
        *) [ -n "$loud" ] && say "round $round, box ${c:-on file}: not a stopped instance (${s:0:100}): left alone"; continue ;;
      esac
      UP=${c:-on_file}; USED=$c; T0=$(date +%s)
      if BOX_WAIT_MIN=${TRY_MIN:-3} box up > "$uplog" 2>&1; then
        tail -n 2 "$uplog" | hide | tee -a "$LOG"; break
      fi
      [ -n "$loud" ] && say "round $round, box ${c:-on file}: $(tail -n 1 "$uplog" | hide | cut -c1-150)"
      box stop > /dev/null 2>&1          # whatever state the failed start left it in
      UP=""; USED=""
    done
    [ -n "$UP" ] && break
    [ "$(date +%s)" -ge "$t_end" ] && break
    [ -n "$loud" ] && say "round $round: no box came up; they are asked again every ${WAIT_PAUSE_S:-180}s until $(date -u -d "@$t_end" +%H:%MZ) (to end the waiting: create runs/$A/stop_waiting)"
    sleep "${WAIT_PAUSE_S:-180}"
  done
  [ -n "$UP" ] || { say "NO BOX CAME UP in $round round(s) (tried: ${BOXES:-the one on file}): nothing is run"; exit 6; }
  say "the box is up ($UP) after $(( $(date +%s) - T0 ))s, round $round: $(box status 2>&1 | head -n 2 | tr '\n' ' ' | cut -c1-230)"
  read -r IP PORT < "$BOX_DIR/box_addr.txt" || { say "no box address on file"; exit 6; }
  SSHO=(-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$BOX_DIR/known_hosts" -o ConnectTimeout=15 -o ServerAliveInterval=30 -i "${SSH_KEY:-$HOME/.ssh/id_ed25519}")
  NG=$(ssh "${SSHO[@]}" -p "$PORT" "root@$IP" "nvidia-smi --query-gpu=index --format=csv,noheader | wc -l" 2>/dev/null | tr -d '\r ' | tail -n 1)
  case "$NG" in ''|*[!0-9]*|0) say "THE GPUS OF THE BOX COULD NOT BE COUNTED ('$NG'): nothing is run"; exit 6 ;; esac
  [ "$NG" -eq 1 ] && BOX_MIN=${BOX_MIN_ONE:-$BOX_MIN}
  # a timer of its own process tree: the box on file is stopped BOX_MIN + 15 minutes from now even if this script and
  # its session are gone by then (box_idle_stop.sh of the box folder); ended by PID when this script ends
  TIMER=$(powershell.exe -NoProfile -NonInteractive -Command "\$p = Start-Process -FilePath 'C:\Program Files\Git\bin\bash.exe' -ArgumentList '$(cygpath -m "$OLD")/scripts/box_idle_stop.sh','$(( BOX_MIN + 15 ))' -WindowStyle Hidden -PassThru; \$p.Id" 2>/dev/null | tr -d '\r\n ')
  say "$NG GPU(s); the box is stopped at the latest $BOX_MIN min after its start here, and by a timer of its own (pid ${TIMER:-NONE}) at +$(( BOX_MIN + 15 )) min"
  if [ "$NG" -gt 1 ]; then
    say "$NG GPUs: every GPU is given the 8192 serve line, then the balancer"
    ok=""
    for try in 1 2; do
      kv=$(ssh "${SSHO[@]}" -p "$PORT" "root@$IP" 'bash -s' < "$V2/scripts/box_start_kv.sh" 2>&1 | hide | tee -a "$LOG" | tail -n 1)
      # "KV_START <k> of <n> answer after <t>s"
      set -- $kv
      if [ "${1:-}" = KV_START ] && [ "${2:-0}" = "${4:-x}" ] && [ "${2:-0}" -ge 1 ] 2>/dev/null; then ok=1; break; fi
      say "not every GPU answers (try $try: ${kv:0:120})"; sleep 20
    done
    [ -n "$ok" ] || { say "NOT EVERY GPU SERVES THE MODEL: nothing is run"; exit 6; }
    ok=""
    for try in 1 2 3 4; do
      lb=$(bash "$V2/scripts/box_lb.sh" start 2>&1 | hide | tee -a "$LOG" | tail -n 1)
      case "$lb" in "balancer answers"*) ok=1; break ;; esac
      sleep 10
    done
    [ -n "$ok" ] || { say "THE BALANCER DOES NOT ANSWER HERE: nothing is run"; exit 6; }
    for n in "$A" "$B"; do set_env "$n" "VLLM_URL=http://127.0.0.1:18101/v1"; done
  else
    for n in "$A" "$B"; do for pair in "VLLM_URL=http://127.0.0.1:18100/v1" $ONE_GPU_SET; do set_env "$n" "$pair"; done; done
    say "one GPU: no balancer; written into both run.env: VLLM_URL=http://127.0.0.1:18100/v1 $ONE_GPU_SET"
  fi
  served=$(curl -s -m 10 -H "Authorization: Bearer $(tr -d '\r\n' < "$BOX_DIR/vllm_key.txt")" http://127.0.0.1:18100/v1/models 2>/dev/null | "$PY" -c "
import sys, json
try:
    print(' '.join(m['id'] for m in json.load(sys.stdin).get('data', [])))
except Exception:
    pass" 2>/dev/null | tr -d '\r')
  say "served by the box, as seen from here: '$served'"
  case " $served " in *" $DOCTOR "*) ;; *) say "NOT THE DOCTOR OF THESE RUNS ($DOCTOR): nothing is run"; exit 6 ;; esac
  say "ready after $(( $(date +%s) - T0 ))s: the two drivers are started"
fi

PIDS=(); port=18731
for n in "$A" "$B"; do
  if [ -n "$REH" ]; then
    DRY=1 DRY_PORT=$port bash "$V2/scripts/run_shards.sh" "$n" > "$V2/runs/$n/logs/driver.out" 2>&1 &
  else
    KEEP_BOX=1 bash "$V2/scripts/run_shards.sh" "$n" > "$V2/runs/$n/logs/driver.out" 2>&1 &
  fi
  PIDS+=($!); port=$(( port + 1 ))
  say "driver of $n started (pid $!)"
  sleep 15            # the two do not load their modules, or open a closed tunnel, in the same second
done
box_done() {   # $1 run, $2 pid of its driver: has it no more use for the box?
  grep -q 'driver rc=' "$V2/runs/$1/logs/driver.log" 2>/dev/null && return 0
  kill -0 "$2" 2>/dev/null && return 1
  return 0
}
last() { tail -n 1 "$V2/runs/$1/logs/driver.log" 2>/dev/null | cut -c1-150; }
tick=0
while :; do
  da=0; db=0
  box_done "$A" "${PIDS[0]}" && da=1
  box_done "$B" "${PIDS[1]}" && db=1
  [ $da = 1 ] && [ $db = 1 ] && break
  if [ -z "$REH" ] && [ $(( $(date +%s) - T0 )) -ge $(( BOX_MIN * 60 )) ]; then
    say "THE BOX HAS BEEN UP $BOX_MIN MIN: it is stopped now, whatever the drivers hold (episodes ended: $A $da, $B $db)"
    break
  fi
  tick=$(( tick + 1 ))
  [ $(( tick % 8 )) -eq 0 ] && say "$A: $(last "$A") || $B: $(last "$B")"
  sleep 15
done
if [ -n "$UP" ]; then
  say "both drivers have ended their episodes: stopping the box"
  stop_box && UP=""
  say "the box was up $(( ($(date +%s) - T0) / 60 )) min"
fi
say "waiting for the last scoring rounds of the two drivers"
wait "${PIDS[@]}" 2>/dev/null
for n in "$A" "$B"; do
  say "$n: $(grep -h 'COMPLETE\|INCOMPLETE\|CHECK FAILED\|STOPPED BEFORE' "$V2/runs/$n/logs/driver.log" 2>/dev/null | tail -n 1 | cut -c1-200)"
  [ -f "$V2/runs/$n/reports/final.txt" ] && sed -n '1,3p' "$V2/runs/$n/reports/final.txt" | cut -c1-140 | tee -a "$LOG"
done
say "TWO ARMS DONE"
