#!/usr/bin/env bash
# two_runs.sh COV_NAME NOCOV_NAME [REF ...] -- ONE start of a box of this folder for TWO runs; then the box is stopped.
#
# Amber 2026-12-06 03:50 EST: "用上一轮的设置跑 non-coverage 这100例。再用新的skip设置+自适应prompt+提高reponse token到
# 5000 token， 改成3个体检系统， 跑cov 200例 ... 跑完300例后stop instance然后总结results"
#
#   COV_NAME    a folder under runs/ (settings: the VAR=value lines of runs/COV_NAME/run.env, as scripts/single_100.sh
#               reads them). Run FIRST, with the doctor the box serves when it comes up: the with-coverage weights
#               (scripts/serve_cov.sh).
#   NOCOV_NAME  a folder under runs/. Run SECOND, with the NO-COVERAGE weights: while the first run goes on, the box
#               downloads them (scripts/box_weights_nocov.sh, every file checked by sha256). When the first run's last
#               episode is on file the served model is swapped (scripts/box_swap_model.sh) and the name /v1/models
#               lists is read from HERE, through the tunnel, before the second run starts. Its run.env names the
#               model (MODEL=<served name>); a request with another name is refused by the server.
#   REF         runs to compare each of the two with when it is scored (scripts/prompt_compare.py)
#   N=<cases> in a run.env is the size of that run (default 100); STEP=<n>: a scoring round every n episodes.
# Box: the two stopped instances of this folder are tried in turn (state in .box/old_64048193 and .box/new_64186945,
# as scripts/wait_either_box.sh), the faster one first; a start that does not come is withdrawn. Nothing is rented and
# nothing is destroyed here. The box is stopped by testset_run.sh when the second run's last episode is on file, here
# again until vast.ai shows it stopped, and in any case once BUDGET dollars (default 1.90) of box time are spent.
# To end the waiting for a GPU: create runs/COV_NAME/stop_waiting
# REHEARSE=1: a rehearsal of this script — no box, no model, no API call (DRY=1 of testset_run.sh: the scripted
# doctor and the canned patient). Use folders named _test_*: never a result.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PY=/c/Users/Amber/miniconda3/python.exe
BOX=$HERE/.box
A=${1:?the folder of the with-coverage run under runs/}; B=${2:?the folder of the no-coverage run under runs/}; shift 2
REFS=("$@")
DA=$HERE/runs/$A; DB=$HERE/runs/$B; LOG=$DA/two_runs.log
REH=${REHEARSE:-}
NOCOV_SERVE=serve_nocov.sh
for d in "$DA" "$DB"; do [ -f "$d/run.env" ] || { echo "no $d/run.env"; exit 4; }; done
mkdir -p "$DA/logs" "$DB/logs"
export MAX_CATEGORIES=3 N=100 WORKERS=${WORKERS:-32} SMOKE_N=${SMOKE_N:-8} MAX_HOURS=${MAX_HOURS:-3} STEP=${STEP:-50} JUDGE_MODE=live
export PYTHONIOENCODING=utf-8
unset KEEP_BOX DRY
CANDS=(old_64048193 new_64186945)
UP=""
say() { echo "[two $(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
mapfile -t RA < <(grep -v '^[[:space:]]*\(#\|$\)' "$DA/run.env" | tr -d '\r')
mapfile -t RB < <(grep -v '^[[:space:]]*\(#\|$\)' "$DB/run.env" | tr -d '\r')
MODEL_B=$(printf '%s\n' "${RB[@]}" | sed -n 's/^MODEL=//p' | tail -n 1)
[ -n "$MODEL_B" ] || { echo "runs/$B/run.env names no MODEL=<served name of the no-coverage weights>"; exit 4; }
if printf '%s\n' "${RA[@]}" | grep -q '^MODEL='; then echo "runs/$A/run.env names a MODEL: the first run is the box's own doctor"; exit 4; fi

stop_box() {   # `box.py stop`, asked again until vast.ai shows the instance as wanted stopped
  local i s
  if [ -n "$REH" ]; then say "(rehearsal: no box to stop)"; return 0; fi
  for i in 1 2 3 4 5 6; do
    "$PY" "$HERE/scripts/box.py" stop 2>&1 | tail -n 1 | tee -a "$LOG"
    s=$("$PY" "$HERE/scripts/box.py" status 2>&1 | head -n 1)
    case "$s" in *"(wanted: stopped)"*) return 0 ;; esac
    say "the box does not show as stopped (${s:0:120}): asked again in 30 s"
    sleep 30
  done
  say "THE BOX COULD NOT BE STOPPED FROM HERE: python scripts/box.py stop"
  return 1
}
TOKEN="$$-$(date +%s)"; echo "$TOKEN" > "$DA/running"
finish() {
  rm -f "$DA/running"
  say "ending: stopping the box"
  stop_box
  if [ -n "$UP" ]; then for f in instance.txt box_addr.txt known_hosts vllm_key.txt; do cp -p "$BOX/$f" "$BOX/$UP/$f" 2>/dev/null; done; fi   # its address of today
  say "TWO RUNS DONE"
}
trap finish EXIT

for d in "$DA" "$DB"; do      # a driver log of an earlier start would be read as this start's ("driver rc=")
  [ -f "$d/logs/driver.log" ] && mv "$d/logs/driver.log" "$d/logs/driver.before_$(date +%m%d_%H%M%S).log"
done
say "two runs on one start of a box: $A (with coverage) then $B ($MODEL_B)${REH:+   [REHEARSAL: no box, scripted doctor, canned patient]}"
if [ -z "$REH" ]; then
  t_end=$(( $(date +%s) + ${WAIT_MAX_MIN:-240} * 60 )); round=0
  rm -f "$DA/stop_waiting"
  while [ -z "$UP" ] && [ "$(date +%s)" -lt "$t_end" ]; do
    round=$(( round + 1 ))
    for c in "${CANDS[@]}"; do
      if [ -f "$DA/stop_waiting" ]; then say "runs/$A/stop_waiting is there: no more tries"; exit 7; fi
      for f in instance.txt box_addr.txt known_hosts vllm_key.txt; do
        cp -p "$BOX/$c/$f" "$BOX/$f" || { say "no $BOX/$c/$f: stopping here"; exit 4; }
      done
      id=$(tr -d '\r\n ' < "$BOX/instance.txt")
      [ $(( round % 5 )) -eq 1 ] && say "round $round: asking for instance $id ($c)"
      if BOX_WAIT_MIN=${TRY_MIN:-3} "$PY" "$HERE/scripts/box.py" up > "$DA/box_up.log" 2>&1; then UP=$c; break; fi
      echo "   $c: $(tail -n 1 "$DA/box_up.log" | cut -c1-200)" >> "$LOG"
      "$PY" "$HERE/scripts/box.py" stop > /dev/null 2>&1          # whatever state the failed start left it in
    done
    [ -z "$UP" ] && sleep "${WAIT_PAUSE_S:-120}"
  done
  [ -n "$UP" ] || { say "NO GPU in ${WAIT_MAX_MIN:-240} minutes ($round rounds): nothing was run; both boxes are stopped"; exit 6; }
  status=$("$PY" "$HERE/scripts/box.py" status 2>&1 | head -n 2 | tr '\n' ' ' | cut -c1-260)
  say "the box is up ($UP): $status"
  price=$(printf '%s' "$status" | sed -n 's/.*price: \$\([0-9.]*\)\/h while running.*/\1/p')
  LIMIT_MIN=$("$PY" -c "
import sys
try:
    p = float(sys.argv[1])
    print(max(60, min(280, int(60 * float(sys.argv[2]) / p))))
except Exception:
    print(140)" "${price:-x}" "${BUDGET:-1.90}" | tr -d '\r\n ')
  case "$LIMIT_MIN" in ''|*[!0-9]*) LIMIT_MIN=140 ;; esac
  ( end=$(( $(date +%s) + LIMIT_MIN * 60 ))
    while [ "$(date +%s)" -lt "$end" ]; do
      sleep 30
      [ "$(cat "$DA/running" 2>/dev/null)" = "$TOKEN" ] || exit 0
    done
    say "TIME LIMIT: $LIMIT_MIN minutes since the box came up. The box is stopped now; what is running ends without it"
    stop_box ) &
  say "the box is stopped at the latest $LIMIT_MIN minutes from now (\$${BUDGET:-1.90} of box time at \$${price:-?}/h)"
  read -r IP PORT < "$BOX/box_addr.txt"
  SSHO=(-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$BOX/known_hosts" -o ConnectTimeout=15 -o ServerAliveInterval=30 -i "${SSH_KEY:-$HOME/.ssh/id_ed25519}")
  rsh() { ssh "${SSHO[@]}" -p "$PORT" "root@$IP" "$@"; }
  KEY=$(tr -d '\r\n' < "$BOX/vllm_key.txt")
  served() {   # the model names /v1/models lists, read from here through the tunnel
    curl -s -m 8 -H "Authorization: Bearer $KEY" http://127.0.0.1:18100/v1/models 2>/dev/null | "$PY" -c "
import sys, json
try:
    print(' '.join(m['id'] for m in json.load(sys.stdin).get('data', [])))
except Exception:
    pass" 2>/dev/null | tr -d '\r'
  }
  say "served now, as seen from here: '$(served)'"
  if scp "${SSHO[@]}" -P "$PORT" -q "$HERE/scripts/box_weights_nocov.sh" "$HERE/scripts/$NOCOV_SERVE" "$HERE/scripts/box_swap_model.sh" "root@$IP:/workspace/scripts/"; then
    r=$(rsh "sed -i 's/\r\$//' /workspace/scripts/box_weights_nocov.sh /workspace/scripts/$NOCOV_SERVE /workspace/scripts/box_swap_model.sh; setsid nohup bash /workspace/scripts/box_weights_nocov.sh > /workspace/logs/weights_nocov.log 2>&1 < /dev/null & echo started" 2>&1 | tail -n 1)
    say "the no-coverage weights are being downloaded on the box beside the first run: $r"
  else
    say "the scripts of the second run could not be sent to the box (scp): it is tried again after the first run"
  fi
fi

# ---- run 1: with coverage ------------------------------------------------------------------------------------------
rm -f "$DA/logs/testset_rc"
say "RUN 1 of 2: $A (${RA[*]})"
( env "${RA[@]}" TS_NAME="$A" KEEP_BOX=1 ${REH:+DRY=1} bash "$HERE/scripts/testset_run.sh" > "$DA/testset_stdout.log" 2>&1
  echo $? > "$DA/logs/testset_rc" ) &
until [ -f "$DA/logs/testset_rc" ] || grep -q 'driver rc=\|STOPPED BEFORE THE RUN\|CHECK FAILED' "$DA/logs/driver.log" 2>/dev/null; do sleep 20; done
if ! grep -q 'driver rc=' "$DA/logs/driver.log" 2>/dev/null; then
  say "RUN 1 DID NOT GET PAST ITS CHECK: $(grep 'STOPPED BEFORE THE RUN\|CHECK FAILED' "$DA/logs/driver.log" | tail -n 1 | cut -c1-200). Nothing more is run."
  exit 5
fi
say "run 1, episodes: $(grep -o 'COMPLETE: [0-9]* episodes\|INCOMPLETE: [0-9]* of [0-9]* episodes' "$DA/logs/driver.log" | tail -n 1); its last scoring round goes on here beside run 2"

# ---- the box's model: with coverage -> no coverage -----------------------------------------------------------------
if [ -z "$REH" ]; then
  w=""
  for i in $(seq 1 160); do          # the download and its check began beside run 1: up to 40 more minutes
    w=$(rsh "if grep -q '^WEIGHTS_OK' /workspace/logs/weights_nocov.log 2>/dev/null; then echo ok; elif pgrep -f '[b]ox_weights_nocov.sh' >/dev/null; then echo running; else echo failed; fi" 2>/dev/null | tr -d '\r' | tail -n 1)
    if [ "$w" = failed ] && [ "$i" -le 2 ]; then     # never started (the scp above failed), or it failed: once more
      scp "${SSHO[@]}" -P "$PORT" -q "$HERE/scripts/box_weights_nocov.sh" "$HERE/scripts/$NOCOV_SERVE" "$HERE/scripts/box_swap_model.sh" "root@$IP:/workspace/scripts/"
      rsh "sed -i 's/\r\$//' /workspace/scripts/box_weights_nocov.sh /workspace/scripts/$NOCOV_SERVE /workspace/scripts/box_swap_model.sh; setsid nohup bash /workspace/scripts/box_weights_nocov.sh > /workspace/logs/weights_nocov.log 2>&1 < /dev/null & echo started" > /dev/null 2>&1
      say "the weights were not there and no download was running: started (again)"
      sleep 20; continue
    fi
    case "$w" in ok|failed) break ;; esac
    sleep 15
  done
  say "no-coverage weights on the box: ${w:-no answer}: $(rsh "tail -n 1 /workspace/logs/weights_nocov.log" 2>/dev/null | tr -d '\r' | cut -c1-220)"
  [ "$w" = ok ] || { say "THE NO-COVERAGE WEIGHTS ARE NOT ON THE BOX: run 2 is not started"; exit 8; }
  r=$(rsh "bash /workspace/scripts/box_swap_model.sh $NOCOV_SERVE $MODEL_B" 2>&1 | tr -d '\r' | tee -a "$DB/swap.log" | tail -n 1)
  say "swap: ${r:0:300}"
  case "$r" in SWAP_OK*) ;; *) say "THE MODEL WAS NOT SWAPPED: run 2 is not started"; exit 8 ;; esac
  got=""
  for i in 1 2 3 4 5 6; do
    got=$(served); [ "$got" = "$MODEL_B" ] && break
    "$PY" "$HERE/scripts/box.py" tunnel > /dev/null 2>&1; sleep 5
  done
  [ "$got" = "$MODEL_B" ] || { say "through the tunnel /v1/models lists '$got', not $MODEL_B: run 2 is not started"; exit 8; }
  say "served now, as seen from here: '$got'"
fi

# ---- run 2: no coverage; testset_run.sh stops the box when its last episode is on file ------------------------------
say "RUN 2 of 2: $B (${RB[*]})"
env "${RB[@]}" TS_NAME="$B" ${REH:+DRY=1} bash "$HERE/scripts/testset_run.sh" > "$DB/testset_stdout.log" 2>&1
rb=$?
say "RUN 2 ended rc=$rb: $(grep -o 'COMPLETE: [0-9]* episodes\|INCOMPLETE: [0-9]* of [0-9]* episodes' "$DB/logs/driver.log" 2>/dev/null | tail -n 1)"
stop_box
for i in $(seq 1 180); do [ -f "$DA/logs/testset_rc" ] && break; sleep 10; done      # run 1's last scoring round
ra=$(cat "$DA/logs/testset_rc" 2>/dev/null || echo "?")
say "RUN 1 ended rc=$ra"
for name in "$A" "$B"; do
  d=$HERE/runs/$name
  if [ -f "$d/reports/final.txt" ]; then
    say "$name: $(sed -n '3p' "$d/reports/final.txt" | tr -s ' ' | cut -c1-140)"
    for ref in "${REFS[@]}"; do
      "$PY" -B "$HERE/scripts/prompt_compare.py" "$name" "$ref" --xlsx "$d/reports/compare_with_$ref.xlsx" > "$d/reports/compare_with_$ref.txt" 2>&1
      say "COMPARE $name against $ref (rc=$?): $d/reports/compare_with_$ref.txt"
    done
    "$PY" -B "$HERE/scripts/repeat_orders.py" "$name" --xlsx "$d/reports/repeated_orders.xlsx" > "$d/reports/repeated_orders.txt" 2>&1
    say "repeated orders of $name (rc=$?): $d/reports/repeated_orders.txt"
  else
    say "no score on file for $name"
  fi
done
[ "$ra" = 0 ] && [ "$rb" = 0 ]
