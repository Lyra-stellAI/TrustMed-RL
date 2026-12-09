#!/usr/bin/env bash
# take_over.sh NAME MORE_MIN -- goes on with a run whose driver (run_shards.sh) has been ended before its time limit,
# so that the launcher processes already running finish the case list and the box is stopped only then.
#
# Why a file of its own: run_shards.sh fixes its time limit (MAX_MIN of run.env) when it starts and stops the box when
# it reaches it, and a script that is running is never edited. The tidy form -- a switch of run_shards.sh that skips
# its first kill_run -- is for a moment when no run is using that file.
#
# Use (Windows):
#   1. end the MAIN process of the old driver, and only it: the bash process of `run_shards.sh NAME` whose parent is
#      not itself a run_shards.sh process (taskkill /PID <pid> /F, without /T). A forced end skips its EXIT trap: the
#      box stays up, and its launchers and its scoring loop go on.
#   2. bash scripts/take_over.sh NAME MORE_MIN
# It does what the driver's loop did: merges the shards every 30 s, writes the progress line to logs/driver.log, opens
# the tunnels again when the model stops answering, starts a shard again whose launcher has ended with cases left, ends
# everything MORE_MIN minutes from now, stops the box (KEEP_BOX=1: not), and writes "driver rc=" -- the line the
# scoring loop of the old driver waits for before its last round.
# Which shard has a launcher is read from the process list, not from the s<i>.alive files (those are removed by
# children of the old driver, which may have gone with it).
# The limit can be moved while this script runs: logs/take_over_until.txt holds the second (epoch) at which everything
# is ended; it is written at the start from MORE_MIN and read again every round. A value that is not a number later
# than the start is ignored.
# DRY=1: for a rehearsal started with DRY=1 (scripted doctor, no box, no judge).
set -u
V2="$(cd "$(dirname "$0")/.." && pwd)"
CODE=${CODE:-$V2/code}
NOGATE=$CODE/ICLR_Submission/Eval/runs/staged_hospital_1023/nogate_cov_20261204
export EVAL_DIR="$(cygpath -m "$CODE/ICLR_Submission/Eval")"
OLD=${OLD:-/d/Trustmed-RL/ICLR_Submission/Eval/runs/staged_hospital_1023/nogate_cov_20261204}
PY=/c/Users/Amber/miniconda3/python.exe
NAME=${1:?the folder of the run under runs/}
MORE_MIN=${2:?minutes from now after which everything is ended and the box is stopped}
RUN=$V2/runs/$NAME; RUNW=$(cygpath -m "$RUN")
[ -f "$RUN/run.env" ] && [ -f "$RUN/shards/ids_all.txt" ] || { echo "no run to take over in $RUN"; exit 4; }
mapfile -t R < <(grep -v '^[[:space:]]*\(#\|$\)' "$RUN/run.env" | tr -d '\r')
conf() { local v; v=$(printf '%s\n' "${R[@]}" | sed -n "s/^$1=//p" | tail -n 1); echo "${v:-$2}"; }
export ARM_ID=${ARM_ID:-trustmed-rl-qwen3-vl-8b-nocheck-search}
K=$(conf SHARDS 6); WORKERS=$(conf WORKERS 40); RUN_ARM=$(conf RUN_ARM decision)
IFS=, read -r -a KEYS <<< "$(conf KEY_NAMES OPENAI_API_KEY2)"
SEARCH=${SEARCH:-http://127.0.0.1:18130}
DRY=${DRY:-}
[ -n "$DRY" ] && SEARCH=http://127.0.0.1:${DRY_PORT:-18731}
LOGD=$RUN/logs; SH=$RUN/shards
LOG=$LOGD/driver.log
export PYTHONIOENCODING=utf-8
T0=$(date +%s)
say() { echo "[shards $(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
cnt() { if [ -f "$SH/s$1/trajectories.jsonl" ]; then wc -l < "$SH/s$1/trajectories.jsonl" | tr -d ' '; else echo 0; fi; }
total() { local t=0 i; for i in $(seq 0 $(( K - 1 ))); do t=$(( t + $(cnt "$i") )); done; echo "$t"; }
need() { grep -c . "$SH/s$1.ids"; }
DOCTOR_URL=$(conf VLLM_URL http://127.0.0.1:18100/v1)
if [ -z "$DRY" ]; then VLLM_API_KEY=$(tr -d '\r\n' < "$OLD/.box/vllm_key.txt" 2>/dev/null); export VLLM_API_KEY; fi
model_ok() { [ -n "$DRY" ] || [ "$(curl -s -o /dev/null -m 8 -w '%{http_code}' -H "Authorization: Bearer $VLLM_API_KEY" "$DOCTOR_URL/models" 2>/dev/null)" = 200 ]; }
tunnels() {
  "$PY" "$OLD/scripts/box.py" tunnel 2>&1 | tail -n 1 | tee -a "$LOG"
  case "$DOCTOR_URL" in *:18101/*) bash "$V2/scripts/box_lb.sh" tunnel 2>&1 | tail -n 1 | tee -a "$LOG" ;; esac
}
# The shards that have a launcher process now, as "ok 0 3 5"; without the leading "ok" the list could not be read
# (then nothing is started in that round: two launchers on one shard would run its cases twice).
alive_shards() {
  powershell.exe -NoProfile -NonInteractive -Command "\$p = Get-CimInstance Win32_Process | Where-Object { \$_.Name -eq 'python.exe' -and \$_.CommandLine -match 'nogate_run' -and \$_.CommandLine -match 'runs/$NAME/shards' }; 'ok'; \$p | ForEach-Object { [regex]::Match(\$_.CommandLine, 'runs/$NAME/shards/s(\d+)').Groups[1].Value }" 2>/dev/null | tr -d '\r' | tr '\n' ' '
}
kill_run() {
  powershell.exe -NoProfile -NonInteractive -Command "Get-CimInstance Win32_Process | Where-Object { \$_.Name -eq 'python.exe' -and \$_.CommandLine -match 'nogate_run' -and \$_.CommandLine -match 'runs/$NAME/shards' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }" > /dev/null 2>&1
  sleep 3; rm -f "$SH"/s*.alive
}
stop_box() {
  [ -n "$DRY" ] && { say "(rehearsal: the box is not touched)"; return 0; }
  local i s
  for i in 1 2 3 4 5 6; do
    "$PY" "$OLD/scripts/box.py" stop 2>&1 | tail -n 1 | tee -a "$LOG"
    s=$("$PY" "$OLD/scripts/box.py" status 2>&1 | head -n 1)
    case "$s" in *"(wanted: stopped)"*) return 0 ;; esac
    say "the box does not show as stopped (${s:0:120}): asked again in 30 s"; sleep 30
  done
  say "THE BOX COULD NOT BE STOPPED FROM HERE: python scripts/box.py stop"; return 1
}
launch() {   # as in run_shards.sh: $1 shard, $2 how many more cases, $3 at a time, $4 log name
  local i=$1 key=${KEYS[$(( $1 % ${#KEYS[@]} ))]} more=()
  [ -n "$DRY" ] && more=(STANDIN=1 STANDIN_PATIENT=1 STANDIN_NO_FINAL=1)
  echo "$$" > "$SH/s$i.alive"
  env "${R[@]}" "${more[@]}" PASS=0 SEARCH_URL="$SEARCH" OUT_DIR="$RUNW/shards/s$i" PMCIDS_FILE="$RUNW/shards/s$i.ids" \
    PATIENT_KEY_NAME="$key" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    bash "$NOGATE/scripts/run_nogate.sh" "$RUN_ARM" shard "$2" "$3" > "$LOGD/$4" 2>&1
  echo "$?" > "$SH/s$i.rc"; rm -f "$SH/s$i.alive"
}
finish() { if [ -n "${KEEP_BOX:-}" ]; then say "the box is left running (KEEP_BOX)"; else say "stopping the box"; stop_box; fi; }
N=$(grep -c . "$SH/ids_all.txt")
UNTIL=$LOGD/take_over_until.txt
end=$(( T0 + MORE_MIN * 60 )); echo "$end" > "$UNTIL"
a=$(alive_shards)
say "taken over: $NAME, $(total) of $N on file, launchers alive on shards: ${a#ok }; limit $MORE_MIN min from now ($(date -d "@$end" +%H:%M:%S) local time; $UNTIL)${DRY:+   [REHEARSAL]}"
trap finish EXIT
declare -a tries started
for i in $(seq 0 $(( K - 1 ))); do tries[$i]=0; started[$i]=0; done
bad=0; since=$T0; prev_total=$(total); rc=1; tick=0
while :; do
  sleep 30; tick=$(( tick + 1 ))
  a=" $(alive_shards) "
  now=$(date +%s); n=$(total)
  merged=$("$PY" -B "$V2/scripts/merge_shards.py" "$RUNW" "$ARM_ID" 2>> "$LOGD/merge.err" | tail -n 1)
  if [ "$n" != "$prev_total" ]; then prev_total=$n; since=$now; fi
  [ $(( tick % 4 )) -eq 0 ] && say "$n of $N on file (merged ${merged:-?}); taken over $(( (now - T0) / 60 )) min ago; shards: $(for i in $(seq 0 $(( K - 1 ))); do printf '%s/%s%s ' "$(cnt "$i")" "$(need "$i")" "$(case "$a" in *" $i "*) echo '' ;; *) echo '!' ;; esac)"; done)"
  if [ "$n" -ge "$N" ]; then rc=0; break; fi
  left=0
  case "$a" in
    *" ok "*)
      for i in $(seq 0 $(( K - 1 ))); do
        c=$(cnt "$i"); w=$(need "$i")
        [ "$c" -lt "$w" ] || continue
        case "$a" in *" $i "*) left=1; continue ;; esac                    # its launcher is running
        if [ $(( now - ${started[$i]} )) -lt 150 ]; then left=1; continue; fi   # started a moment ago: not yet in the list
        if [ $(( now - T0 )) -lt 60 ]; then left=1; continue; fi
        if [ "${tries[$i]}" -ge 4 ]; then continue; fi
        tries[$i]=$(( ${tries[$i]} + 1 )); started[$i]=$now; left=1
        say "shard $i: no launcher and $c of $w on file: started again (take ${tries[$i]})"
        launch "$i" "$(( w - c ))" "$WORKERS" "s${i}_take${tries[$i]}.log" &
        sleep 4
      done
      [ $left = 0 ] && { say "no shard can go on: ending at $n of $N"; break; } ;;
    *) say "the process list could not be read this round: nothing is started" ;;
  esac
  if model_ok; then bad=0; else bad=$(( bad + 1 )); fi
  if [ $bad -ge 3 ]; then say "the model has not answered here for over a minute: opening the tunnels again"; tunnels; bad=0; fi
  if [ $(( now - since )) -ge 1200 ]; then say "no new episode for 20 minutes ($n on file): ending the launchers; they are started again"; kill_run; since=$now; fi
  u=$(tr -dc '0-9' < "$UNTIL" 2>/dev/null)
  if [ -n "$u" ] && [ "$u" -gt "$T0" ] && [ "$u" != "$end" ]; then end=$u; say "the limit was moved: everything is ended at $(date -d "@$end" +%H:%M:%S) local time"; fi
  if [ "$now" -ge "$end" ]; then say "time limit reached ($(date -d "@$end" +%H:%M:%S) local time; $n of $N on file): ending the run"; kill_run; break; fi
done
"$PY" -B "$V2/scripts/merge_shards.py" "$RUNW" "$ARM_ID" > /dev/null 2>> "$LOGD/merge.err"
n=$(total)
if [ $rc -eq 0 ]; then say "COMPLETE: $n episodes in $RUN"; else say "INCOMPLETE: $n of $N episodes in $RUN"; fi
trap - EXIT
finish
mark=$LOGD/.driver_ended; : > "$mark"
say "driver rc=$rc"
if [ -z "$DRY" ]; then
  say "waiting for the judge and the score of the last episodes (the scoring loop of the first driver; at most 45 min)"
  for i in $(seq 1 270); do [ "$RUN/reports/final.txt" -nt "$mark" ] && break; sleep 10; done
  tail -n 3 "$LOGD/score_loop.log" | tee -a "$LOG"
  [ "$RUN/reports/final.txt" -nt "$mark" ] && cat "$RUN/reports/final.txt" | tee -a "$LOG"
fi
say "all done rc=$rc"
exit $rc
