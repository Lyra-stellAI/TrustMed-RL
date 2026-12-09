#!/usr/bin/env bash
# testset_score_loop.sh [batch|live]  -- scores the test-set pass WHILE it runs, round after round, until it has ended.
#
# Amber 2026-11-15: "你可以边跑变打分" -- interim numbers in the paper's columns during a run, not only after it.
# A round = scripts/testset_score.sh (snapshot copy -> gpt-5-mini rubric v2 through the Batch API -> ontology floor ->
# score) + scripts/testset_table.py. A round starts when STEP (default 150) more episodes are on file than the last
# round saw, and once more when the driver has ended (logs/driver.log: "driver rc="). A pair is judged once: the
# verdict cache carries over, so every round pays only for the new answers.
#   runs/testset_1023/reports/interim_<k>.txt   the table of round k        reports/latest.txt   the newest one
#   runs/testset_1023/reports/final.txt + testset_1023.xlsx                  after the last round
set -u
MODE=${1:-batch}
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PY=/c/Users/Amber/miniconda3/python.exe
ARM=${ARM_ID:-trustmed-rl-qwen3-vl-8b-nocheck-search}
export TS_NAME=${TS_NAME:-testset_1023}          # another folder under runs/: a rehearsal, never the result
TS=$HERE/runs/$TS_NAME
TRAJ=$TS/$ARM/pass0/clean/trajectories.jsonl
REP=$TS/reports; LOGD=$TS/logs
STEP=${STEP:-150}
mkdir -p "$REP" "$LOGD"
say() { echo "[score $(date -u +%FT%TZ)] $*"; }
count() { if [ -f "$TRAJ" ]; then wc -l < "$TRAJ" | tr -d ' '; else echo 0; fi; }
ended() { grep -q 'driver rc=' "$LOGD/driver.log" 2>/dev/null; }
[ -f "$TS/data/score_split.parquet" ] || "$PY" -B "$HERE/scripts/make_testset_scoring.py" --ts-name "$TS_NAME" || exit 2
t_end=$(( $(date +%s) + ${SCORE_HOURS:-8} * 3600 ))     # SCORE_HOURS: longer than the run may take (MAX_HOURS) + its last round
last=0; k=0
while [ "$(date +%s)" -lt "$t_end" ]; do
  n=$(count); fin=""; ended && fin=1
  if [ $(( n - last )) -ge "$STEP" ] || { [ -n "$fin" ] && [ "$n" -gt "$last" ]; }; then
    k=$(( k + 1 ))
    say "round $k: $n episodes on file${fin:+ (the run has ended)}"
    bash "$HERE/scripts/testset_score.sh" "$MODE" "$ARM" > "$LOGD/score_round$k.log" 2>&1
    got=$(grep -o 'snapshot: [0-9]*' "$LOGD/score_round$k.log" | grep -o '[0-9]*$' | tail -n 1)
    if grep -q '^=== done' "$LOGD/score_round$k.log" && [ -n "$got" ]; then
      last=$got
      "$PY" -B "$HERE/scripts/testset_table.py" --ts-name "$TS_NAME" > "$REP/interim_$k.txt" 2>&1
      cp "$REP/interim_$k.txt" "$REP/latest.txt"
      say "round $k scored $got episodes: $(sed -n '3p' "$REP/interim_$k.txt" | tr -s ' ' | cut -c1-120)"
    else
      say "round $k did not finish (see $LOGD/score_round$k.log); it is tried again"
      sleep 60
    fi
    continue
  fi
  if [ -n "$fin" ] && [ "$last" -ge "$n" ]; then break; fi
  sleep 30
done
if [ "$last" -gt 0 ]; then
  "$PY" -B "$HERE/scripts/testset_table.py" --ts-name "$TS_NAME" --xlsx "$REP/$TS_NAME.xlsx" > "$REP/final.txt" 2>&1
  say "final table: $REP/final.txt ($last episodes)"
else
  say "nothing was scored"
fi
