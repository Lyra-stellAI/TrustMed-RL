#!/usr/bin/env bash
# single_100.sh NAME [REF ...] -- ONE run of 100 cases on one start of the box; the box is stopped when it ends.
#
#   NAME   a folder under runs/. Its settings are the VAR=value lines of runs/NAME/run.env, handed to
#          scripts/testset_run.sh (RUN_ARM, PROMPT, PROMPT_LATER, ALL_STAGES, LAUNCHER, FROZEN_WORDING, ...).
#   REF    runs to compare NAME with on the same cases when it is scored (scripts/prompt_compare.py), e.g.
#          first_later_100_rsi testset_1023
# Steps: `box.py up` (the stopped instance of .box/instance.txt; when its GPU is rented to someone else the start is
# withdrawn after BOX_WAIT_MIN minutes, default 10, and nothing runs) -> testset_run.sh: the first 8 cases as a
# check, then the rest, scored live beside the run; it stops the box as soon as the last episode is on file ->
# the comparisons and the list of repeated orders -> the box is asked to stop again until vast.ai shows it stopped.
# LIMIT_MIN (default 150) after the start the box is stopped whatever is still running.
# Every run: the first 100 cases of data/staged_profiles.jsonl, 3 categories an order, search on, patient gpt-6-luna
# live, judge gpt-5-mini rubric v2 asked live. The cases are frozen test cases: a prompt or a setting chosen by
# these numbers is tuned on the test set.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PY=/c/Users/Amber/miniconda3/python.exe
NAME=${1:?the folder of the run under runs/ (settings: runs/NAME/run.env)}; shift
REFS=("$@")
D=$HERE/runs/$NAME; LOG=$D/single.log
[ -f "$D/run.env" ] || { echo "no $D/run.env"; exit 4; }
export MAX_CATEGORIES=3 N=${N:-100} WORKERS=${WORKERS:-32} SMOKE_N=8 MAX_HOURS=2 STEP=1000 JUDGE_MODE=live
export PYTHONIOENCODING=utf-8
unset KEEP_BOX                      # testset_run.sh stops the box itself when the last episode is on file
LIMIT_MIN=${LIMIT_MIN:-150}
say() { echo "[single $(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
stop_box() {   # `box.py stop`, asked again until vast.ai shows the instance as wanted stopped
  local i s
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
TOKEN="$$-$(date +%s)"; echo "$TOKEN" > "$D/running"       # this run is alive (read by its time limit below)
finish() {
  rm -f "$D/running"
  say "the run ends: stopping the box"
  stop_box
  say "SINGLE DONE"
}
trap finish EXIT
( end=$(( $(date +%s) + LIMIT_MIN * 60 ))
  while [ "$(date +%s)" -lt "$end" ]; do
    sleep 30
    [ "$(cat "$D/running" 2>/dev/null)" = "$TOKEN" ] || exit 0
  done
  say "TIME LIMIT: $LIMIT_MIN minutes since the start. The box is stopped now; what is running ends without it"
  stop_box ) &

mapfile -t R < <(grep -v '^[[:space:]]*\(#\|$\)' "$D/run.env" | tr -d '\r')
say "one run of $N cases, $WORKERS at a time: $NAME (${R[*]}); the box is stopped at the latest $LIMIT_MIN minutes from now"
BOX_WAIT_MIN=${BOX_WAIT_MIN:-10} "$PY" "$HERE/scripts/box.py" up > "$D/box_up.log" 2>&1
rc=$?
tail -n 2 "$D/box_up.log" | cut -c1-200 | tee -a "$LOG"
if [ $rc -ne 0 ]; then say "THE BOX DID NOT COME UP (rc=$rc): nothing was run"; exit 6; fi
say "the box is up: RUN $NAME starts"
env "${R[@]}" TS_NAME="$NAME" bash "$HERE/scripts/testset_run.sh"
rc=$?
say "RUN $NAME ended rc=$rc"
if [ -f "$D/reports/final.txt" ]; then
  for ref in "${REFS[@]}"; do
    "$PY" -B "$HERE/scripts/prompt_compare.py" "$NAME" "$ref" --xlsx "$D/reports/compare_with_$ref.xlsx" \
      > "$D/reports/compare_with_$ref.txt" 2>&1
    say "COMPARE $NAME against $ref (rc=$?): $D/reports/compare_with_$ref.txt"
    sed -n '1,9p' "$D/reports/compare_with_$ref.txt" | tee -a "$LOG"
  done
  "$PY" -B "$HERE/scripts/repeat_orders.py" "$NAME" --xlsx "$D/reports/repeated_orders.xlsx" > "$D/reports/repeated_orders.txt" 2>&1
  say "repeated orders (rc=$?): $D/reports/repeated_orders.txt"
else
  say "no score on file for $NAME: nothing to compare"
fi
exit $rc
