#!/usr/bin/env bash
# chain_100.sh -- three runs of 100 cases on ONE start of the box; the box is stopped when this script ends.
#
# Amber 2026-12-04 18:26 EST: "try 100 examples with first turn + second turn onward prompt"; 18:46 EST: "if the
# results of 100 cases are good, then test 100 caes with medium decison model. Then test 100 cases with etiology
# results need to be seperated ordered (AFTER AGENT ORDER AN INITIAL RESULTS that is before procedure or
# intervention, then environment will send the message to agent about the intervention done which will show up in
# agnet prompt, then agent can use that information to order for example CT - post-treatment)".
#
#   run 1  runs/first_later_100          the two prompt files (first workup turn / turn 2 onward), the doctor's own orders
#   gate   "good" = Acc of run 1 not below the pass of that morning (one-text prompt, cap 2) on the same 100 cases,
#          and at least 95 of the 100 scored (scripts/prompt_compare.py --gate). This is MY reading of "good". When
#          it is not met the box stays up 20 minutes for a word to go on (the file runs/chain_100/go), then the
#          chain ends.
#   run 2  runs/first_later_100_rsi      run 1 + medium_rsi.pt names the items of every order and examination
#   run 3  runs/first_later_100_course   run 1 + after an initial result the environment says which procedure or
#          treatment came next, and the later result is ordered apart as `<category> — post-treatment`
#          (course_notice.py). Its settings are read from runs/chain_100/run3.env when the chain gets there
#          (VAR=value lines for the driver: PROMPT, PROMPT_LATER, LAUNCHER); no such file: run 3 is not run.
# Every run: the first 100 cases of data/staged_profiles.jsonl, 3 categories an order, search on, patient gpt-6-luna
# live, judge gpt-5-mini rubric v2 asked LIVE (the gate needs the score at once; through the Batch API a round took
# 3 to 31 minutes that morning, with the box billing meanwhile).
# The cases are frozen test cases: a prompt chosen by these numbers is tuned on the test set.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PY=/c/Users/Amber/miniconda3/python.exe
CH=$HERE/runs/chain_100; mkdir -p "$CH"
LOG=$CH/chain.log
FIRST=$HERE/runs/first_later_100/prompts/first_turn.txt
LATER=$HERE/runs/first_later_100/prompts/turn2_onward.txt
export MAX_CATEGORIES=3 N=100 WORKERS=${WORKERS:-32} SMOKE_N=8 MAX_HOURS=2 STEP=1000 JUDGE_MODE=live KEEP_BOX=1
export PYTHONIOENCODING=utf-8
# The chain may begin at night, whenever the GPU of the stopped box comes free, with nobody here. So the box has a
# limit of its own: LIMIT_MIN after the chain began it is stopped, whatever is still running (a judge that does not
# answer keeps the driver waiting up to 8 hours, and the box is not needed for that).
LIMIT_MIN=${CHAIN_LIMIT_MIN:-180}
say() { echo "[chain $(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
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
TOKEN="$$-$(date +%s)"; echo "$TOKEN" > "$CH/running"      # this chain is alive (read by its time limit below)
finish() {
  rm -f "$CH/running"
  say "the chain ends: stopping the box"
  stop_box
  say "CHAIN DONE"
}
trap finish EXIT
one() {   # $1 = folder under runs/; then VAR=value ... for the driver
  local name=$1 rc; shift
  say "RUN $name starts: $*"
  env "$@" TS_NAME="$name" bash "$HERE/scripts/testset_run.sh"
  rc=$?
  say "RUN $name ended rc=$rc"
  return $rc
}
compare() {   # $1 = new, $2 = old, then more flags of prompt_compare.py
  local new=$1 old=$2 rc; shift 2
  "$PY" -B "$HERE/scripts/prompt_compare.py" "$new" "$old" --xlsx "$HERE/runs/$new/reports/compare_with_$old.xlsx" "$@" \
    > "$HERE/runs/$new/reports/compare_with_$old.txt" 2>&1
  rc=$?
  say "COMPARE $new against $old (rc=$rc): $HERE/runs/$new/reports/compare_with_$old.txt"
  sed -n '1,9p' "$HERE/runs/$new/reports/compare_with_$old.txt" | tee -a "$LOG"
  return $rc
}

rm -f "$CH/go" "$CH/stop" "$CH/deadline"
( end=$(( $(date +%s) + LIMIT_MIN * 60 ))                  # the time limit of the whole chain, beside it
  while [ "$(date +%s)" -lt "$end" ]; do
    sleep 30
    [ "$(cat "$CH/running" 2>/dev/null)" = "$TOKEN" ] || exit 0      # this chain has ended: nothing to guard
  done
  : > "$CH/deadline"
  say "TIME LIMIT: $LIMIT_MIN minutes since the chain began. The box is stopped now; what is running ends without it"
  stop_box ) &
past_limit() { [ -f "$CH/deadline" ] || return 1; say "the time limit has passed: the chain ends here"; }
say "chain of three runs, $N cases each, $WORKERS at a time; the box is stopped at the latest $LIMIT_MIN minutes from now"
one first_later_100 PROMPT="$FIRST" PROMPT_LATER="$LATER" RUN_ARM=own
rc=$?
if [ $rc -eq 2 ] || [ $rc -eq 3 ]; then say "run 1: the servers or the check failed (rc=$rc): the chain stops here"; exit 1; fi
[ $rc -ne 0 ] && say "run 1 is incomplete (rc=$rc): the gate decides (at least 95 of $N scored)"
compare first_later_100 testset_1023 --gate --expect "$N"
g=$?
if [ $g -ne 0 ]; then
  say "GATE NOT PASSED (rc=$g): run 1 is below the old prompt on the same cases, or not fully scored. The box stays up 20 minutes; the chain goes on only if $CH/go appears"
  for i in $(seq 1 80); do
    { [ -f "$CH/go" ] || [ -f "$CH/stop" ] || [ -f "$CH/deadline" ]; } && break
    sleep 15
  done
  if [ ! -f "$CH/go" ]; then say "no word to go on: the chain ends after run 1"; exit 3; fi
  say "go given: the chain goes on"
else
  say "GATE PASSED: on to run 2"
fi

past_limit && exit 5
one first_later_100_rsi PROMPT="$FIRST" PROMPT_LATER="$LATER" RUN_ARM=decision
rc=$?
if [ $rc -eq 2 ] || [ $rc -eq 3 ]; then say "run 2: the servers or the check failed (rc=$rc): the chain stops here"; exit 1; fi
compare first_later_100_rsi first_later_100
compare first_later_100_rsi testset_1023

if [ ! -f "$CH/run3.env" ]; then
  say "run 3 is not set up (no $CH/run3.env): the chain ends after run 2"
  exit 4
fi
past_limit && exit 5
mapfile -t R3 < <(grep -v '^[[:space:]]*\(#\|$\)' "$CH/run3.env" | tr -d '\r')
one first_later_100_course RUN_ARM=own "${R3[@]}"
rc=$?
if [ $rc -eq 2 ] || [ $rc -eq 3 ]; then say "run 3: the servers or the check failed (rc=$rc)"; exit 1; fi
compare first_later_100_course first_later_100
compare first_later_100_course testset_1023
say "all three runs are on file"
exit 0
