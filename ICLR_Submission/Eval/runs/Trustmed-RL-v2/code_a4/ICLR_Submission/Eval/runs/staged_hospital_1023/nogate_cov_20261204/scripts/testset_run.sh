#!/usr/bin/env bash
# testset_run.sh -- one pass of the staged test set through the no-check environment, then the box is stopped.
#
# Amber 2026-12-04 07:09 EST: "用新的prompt（ no check + search）+ https://huggingface.co/Trustmed-RL/TrustMed-RL-Qwen3-VL-8B
# + gpt-5-mini v2 prompt judge + gpt-6-luna 重新跑test set，一个pass。gpt-5-mini用batch api"; 07:10: "跑完之后停instance".
#   cases     the 1,023 staged patients of this run root (data/staged_profiles.jsonl): the paper's test articles that
#             have a phase-tree record; the other test cases have no record this environment can run
#   doctor    the weights of Trustmed-RL/TrustMed-RL-Qwen3-VL-8B@c5f29ccd, served on the box of this folder under the
#             name qwen3-vl-8b-gigpo-seed2-v7-s256 (the same 16 files as that checkpoint's step 256, byte for byte)
#   arm       `own` of run_nogate.sh: no integrity check, search on, the doctor's orders run as written, the doctor's
#             own interview (nothing replayed), patient gpt-6-luna called live; pass 0 (seed 20260814)
#   judge     beside the run and after it, from this PC: scripts/testset_score_loop.sh (gpt-5-mini, rubric v2, Batch API)
# Steps: both servers answer -> the first SMOKE_N cases as a check -> the rest, taken up again until every case is on
# file (the launcher skips what is there; an episode whose model call failed six times is not written and is run
# again) -> `box.py stop` -> wait for the last scoring round. The box is never left running without a limit:
#   the servers do not answer at the start, or the check fails   box_idle_stop.sh gives 20 minutes, then stops it
#   no new episode for 25 minutes                                the try is ended and the run taken up again
#   two tries in a row add nothing, or MAX_HOURS (default 5) pass the run is given up and the box stopped
# Output: runs/testset_1023/<ARM_ID>/pass0/clean/ (the layout baselines/judge_pairs.py and score_arm.py read).
# DRY=1 (with TS_NAME=<another folder>, N=<a few>): a rehearsal of this script with the scripted doctor and the canned
# patient -- no model, no search, no API call, the box neither needed nor stopped, the judge only priced. Never a result.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PY=/c/Users/Amber/miniconda3/python.exe
export ARM_ID=${ARM_ID:-trustmed-rl-qwen3-vl-8b-nocheck-search}
export TS_NAME=${TS_NAME:-testset_1023}
DRY=${DRY:-}
SUB=$TS_NAME/$ARM_ID/pass0/clean
OUT=$HERE/runs/$SUB
LOGD=$HERE/runs/$TS_NAME/logs
N=${N:-1023}; WORKERS=${WORKERS:-32}; SMOKE_N=${SMOKE_N:-8}; MAX_HOURS=${MAX_HOURS:-5}
SEARCH=${SEARCH:-http://127.0.0.1:18130}
# Switches added 2026-12-04 18:50 EST for runs of 100 cases chained on one start of the box (scripts/chain_100.sh):
#   RUN_ARM=own|decision   the arm of run_nogate.sh (default own)
#   JUDGE_MODE=batch|live  how gpt-5-mini is asked (default batch, as Amber said for the pass; live: no queue)
#   KEEP_BOX=1             the box is NOT stopped when the run ends: whoever chained the runs stops it
#   and, read by run_nogate.sh: PROMPT, PROMPT_LATER, LAUNCHER, MAX_CATEGORIES
RUN_ARM=${RUN_ARM:-own}; JUDGE_MODE=${JUDGE_MODE:-batch}
mkdir -p "$OUT" "$LOGD"
LOG=$LOGD/driver.log
T_START=$(date +%s)
say() { echo "[testset $(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
count() { if [ -f "$OUT/trajectories.jsonl" ]; then wc -l < "$OUT/trajectories.jsonl" | tr -d ' '; else echo 0; fi; }
KEY=$(tr -d '\r\n' < "$HERE/.box/vllm_key.txt" 2>/dev/null)
model_ok() { [ -n "$DRY" ] || [ "$(curl -s -o /dev/null -m 8 -w '%{http_code}' -H "Authorization: Bearer $KEY" http://127.0.0.1:18100/v1/models 2>/dev/null)" = 200 ]; }
search_ok() { [ -n "$DRY" ] && return 0; case "$(curl -s -m 8 "$SEARCH/health" 2>/dev/null | head -c 400)" in *'"status"'*) return 0 ;; *) return 1 ;; esac; }
ensure_up() {
  local i
  for i in 1 2 3; do
    model_ok && search_ok && return 0
    say "model or search does not answer here: opening the tunnel again (try $i)"
    "$PY" "$HERE/scripts/box.py" tunnel 2>&1 | tail -n 1 | tee -a "$LOG"
    sleep 8
  done
  model_ok && search_ok
}
kill_run() {   # the launcher process of THIS output folder (a Windows process: taskkill, not kill)
  powershell.exe -NoProfile -NonInteractive -Command "Get-CimInstance Win32_Process | Where-Object { \$_.Name -eq 'python.exe' -and \$_.CommandLine -match 'nogate_run' -and \$_.CommandLine -match '$TS_NAME/$ARM_ID' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }" > /dev/null 2>&1
}
watch() {   # beside a run: the tunnel, a run that stands still, the time limit
  local bad=0 last since now n
  last=$(count); since=$(date +%s)
  while sleep 45; do
    now=$(date +%s); n=$(count)
    if [ "$n" != "$last" ]; then last=$n; since=$now; fi
    if model_ok; then bad=0; else bad=$(( bad + 1 )); fi
    if [ $bad -ge 3 ]; then
      say "the model has not answered here for over two minutes: opening the tunnel again"
      "$PY" "$HERE/scripts/box.py" tunnel 2>&1 | tail -n 1 >> "$LOG"
      bad=0
    fi
    if [ $(( now - since )) -ge 1500 ]; then
      say "no new episode for 25 minutes ($n on file): ending this try"
      kill_run; since=$now
    fi
    if [ $(( now - T_START )) -ge $(( MAX_HOURS * 3600 )) ]; then
      say "time limit of $MAX_HOURS h reached ($n on file): ending the run"
      : > "$LOGD/deadline"; kill_run; return
    fi
  done
}
run_part() {   # $1 = how many more cases, $2 = at a time, $3 = log name
  if [ -n "$DRY" ]; then
    PASS=0 STANDIN=1 STANDIN_PATIENT=1 bash "$HERE/scripts/run_nogate.sh" "$RUN_ARM" "$SUB" "$1" "$2" > "$LOGD/$3" 2>&1
  else
    PASS=0 SEARCH_URL="$SEARCH" bash "$HERE/scripts/run_nogate.sh" "$RUN_ARM" "$SUB" "$1" "$2" > "$LOGD/$3" 2>&1
  fi
}
failed_in() { grep -c ' failed$\| failed after ' "$LOGD/$1" 2>/dev/null || true; }
stop_box() {
  if [ -n "$DRY" ]; then say "(rehearsal: the box is not touched)"; return 0; fi
  "$PY" "$HERE/scripts/box.py" stop 2>&1 | tee -a "$LOG"
}
grace() {   # something is wrong before the run proper: 20 minutes for someone to look, then the box is stopped
  if [ -n "$DRY" ]; then say "(rehearsal: no box to stop)"; return 0; fi
  say "the box is left up for 20 minutes (box_idle_stop.sh), then stopped"
  bash "$HERE/scripts/box_idle_stop.sh" 20 >> "$LOG" 2>&1
}

rm -f "$LOGD/deadline"
say "start: $TS_NAME, $ARM_ID, arm $RUN_ARM, judge $JUDGE_MODE, $N cases, $WORKERS at a time, search $SEARCH; on file already: $(count)${DRY:+   [REHEARSAL: scripted doctor, canned patient]}"
if ! ensure_up; then
  say "STOPPED BEFORE THE RUN: the model or the search server does not answer (python scripts/box.py status)"
  grace
  exit 2
fi

if [ "$(count)" -lt "$SMOKE_N" ]; then
  t=$(date +%s)
  run_part "$SMOKE_N" "$SMOKE_N" smoke.log
  n=$(count)
  say "check: $n of the first $SMOKE_N cases on file after $(( $(date +%s) - t ))s; failed episodes in the log: $(failed_in smoke.log)"
  grep -o 'INFO PMC[^ ]* done.*' "$LOGD/smoke.log" | cut -c6-170 | tee -a "$LOG"
  if [ "$n" -lt $(( SMOKE_N - 1 )) ]; then
    say "CHECK FAILED: fewer than $(( SMOKE_N - 1 )) of $SMOKE_N episodes ended. Last lines of the log:"
    tail -n 6 "$LOGD/smoke.log" | cut -c1-300 | tee -a "$LOG"
    grace
    exit 3
  fi
fi

watch & wpid=$!
# scoring beside the run (gpt-5-mini rubric v2 through the Batch API), round after round: reports/latest.txt
bash "$HERE/scripts/testset_score_loop.sh" "$JUDGE_MODE" > "$LOGD/score_loop.log" 2>&1 & spid=$!
t0=$(date +%s); prev=-1; stuck=0
for try in 1 2 3 4 5 6 7 8; do
  n=$(count)
  [ "$n" -ge "$N" ] && break
  if [ -f "$LOGD/deadline" ]; then say "the time limit ended the run at $n of $N"; break; fi
  if [ "$n" = "$prev" ]; then stuck=$(( stuck + 1 )); else stuck=0; fi
  if [ $stuck -ge 2 ]; then say "two tries in a row added nothing: giving up at $n of $N"; break; fi
  if ! ensure_up; then say "the model or the search server stays silent: giving up at $n of $N"; break; fi
  prev=$n
  say "run, try $try: $n of $N on file"
  run_part "$(( N - n ))" "$WORKERS" "run_try$try.log"      # the launcher's limit counts cases not yet on file
  say "run, try $try ended: $(count) of $N on file; failed episodes in its log: $(failed_in "run_try$try.log"); $(( $(date +%s) - t0 ))s since the run began"
done
kill $wpid 2>/dev/null

n=$(count)
if [ "$n" -ge "$N" ]; then say "COMPLETE: $n episodes in $OUT"; rc=0
else say "INCOMPLETE: $n of $N episodes in $OUT"; rc=1; fi
if [ -n "${KEEP_BOX:-}" ]; then
  say "the box is left running (KEEP_BOX): the chain that started this run stops it"
else
  say "stopping the box (Amber 07:10 EST: 跑完之后停instance)"
  stop_box
fi
say "driver rc=$rc"
say "waiting for the judge and the score of the last episodes (from this PC; the box is no longer needed)"
wait $spid
tail -n 3 "$LOGD/score_loop.log" | tee -a "$LOG"
[ -f "$HERE/runs/$TS_NAME/reports/final.txt" ] && cat "$HERE/runs/$TS_NAME/reports/final.txt" | tee -a "$LOG"
say "all done rc=$rc"
exit $rc
