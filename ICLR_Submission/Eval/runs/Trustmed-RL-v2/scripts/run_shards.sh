#!/usr/bin/env bash
# run_shards.sh NAME -- every case of runs/NAME through the environment, in several launcher processes side by side,
# scored while it runs; the box is stopped when the last episode is on file.
#
# Amber 2026-12-07 13:18 EST: "rent a faster gpu to finish the experiment in two hour, use multiple openai api key to
# increase the parallelism". One launcher process is one Python interpreter: beyond a few dozen episodes at a time it
# is this PC, not the GPU, that sets the pace. So the case list is dealt out to SHARDS processes (case k goes to shard
# k mod SHARDS: every shard starts with cases of the earlier runs), each with WORKERS episodes at a time and with its
# own OpenAI key for the patient (KEY_NAMES, taken in turn); all of them ask the same doctor endpoint (the box's
# balancer over its GPUs) and the same search server.
#
#   runs/NAME/run.env     VAR=value lines: the switches of the launcher (RUN_ARM, DECISION_CKPT, PROMPT, PROMPT_LATER,
#                         PROFILES, CATALOG, STRICT_AFTER, ...; see scripts/run_nogate.sh) and of this script:
#                           SHARDS=6  WORKERS=40  SMOKE_N=8  MAX_MIN=240  STEP=300  JUDGE_MODE=live
#                           KEY_NAMES=OPENAI_API_KEY2,OPENAI_API_KEY4,OPENAI_API_KEY5   (names of variables of the root .env)
#   runs/NAME/shards/sK/  what shard K wrote;  runs/NAME/<ARM_ID>/pass0/clean/  all of them as one run (merge_shards.py)
#   runs/NAME/logs/driver.log, sK_try<t>.log, score_loop.log;  runs/NAME/reports/latest.txt, final.txt
#
# Steps: the model and the search answer here -> the first SMOKE_N cases of shard 0 as a check (scripts/check_strict.py
# must pass; SMOKE_ONLY=1 ends here and leaves the box up) -> all shards; one that ends with cases left is started
# again (the launcher skips what is on file) -> the box is stopped -> the last scoring round.
# The box is never left running without a limit: MAX_MIN minutes after the start everything is ended and it is stopped.
# DRY=1: a rehearsal with the scripted doctor and the canned patient (no model, no API call, no box, no judge).
# KEEP_BOX=1: the box is not stopped at the end.
set -u
V2="$(cd "$(dirname "$0")/.." && pwd)"
# The code the run executes: code/ of this folder, a copy of the repository's modules in the repository's layout
# (scripts/snapshot_code.py), so that the run reads one version of the code whatever is edited elsewhere meanwhile.
CODE=${CODE:-$V2/code}
NOGATE=$CODE/ICLR_Submission/Eval/runs/staged_hospital_1023/nogate_cov_20261204
export EVAL_DIR="$(cygpath -m "$CODE/ICLR_Submission/Eval")"
# The box (its address, its keys, start / stop / tunnel) and the scoring loop stay where they are in the repository:
# the box's state holds secrets, which are not kept in this folder.
OLD=${OLD:-/d/Trustmed-RL/ICLR_Submission/Eval/runs/staged_hospital_1023/nogate_cov_20261204}
PY=/c/Users/Amber/miniconda3/python.exe
[ -f "$NOGATE/nogate_run.py" ] || { echo "no code in $CODE: python -B scripts/snapshot_code.py"; exit 4; }
NAME=${1:?the folder of the run under runs/ (settings: runs/NAME/run.env)}
RUN=$V2/runs/$NAME; RUNW=$(cygpath -m "$RUN")
[ -f "$RUN/run.env" ] || { echo "no $RUN/run.env (python scripts/new_run.py $NAME)"; exit 4; }
mapfile -t R < <(grep -v '^[[:space:]]*\(#\|$\)' "$RUN/run.env" | tr -d '\r')
conf() { local v; v=$(printf '%s\n' "${R[@]}" | sed -n "s/^$1=//p" | tail -n 1); echo "${v:-$2}"; }
export ARM_ID=${ARM_ID:-trustmed-rl-qwen3-vl-8b-nocheck-search}
K=$(conf SHARDS 6); WORKERS=$(conf WORKERS 40); SMOKE_N=$(conf SMOKE_N 8); MAX_MIN=$(conf MAX_MIN 240)
STEP=$(conf STEP 300); JUDGE_MODE=$(conf JUDGE_MODE live); RUN_ARM=$(conf RUN_ARM decision)
IFS=, read -r -a KEYS <<< "$(conf KEY_NAMES OPENAI_API_KEY2)"
PROFILES=$(conf PROFILES "")
SEARCH=${SEARCH:-http://127.0.0.1:18130}
DRY=${DRY:-}
LOGD=$RUN/logs; SH=$RUN/shards
mkdir -p "$LOGD" "$SH"
LOG=$LOGD/driver.log
export PYTHONIOENCODING=utf-8
T0=$(date +%s)
say() { echo "[shards $(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
cnt() { if [ -f "$SH/s$1/trajectories.jsonl" ]; then wc -l < "$SH/s$1/trajectories.jsonl" | tr -d ' '; else echo 0; fi; }
total() { local t=0 i; for i in $(seq 0 $(( K - 1 ))); do t=$(( t + $(cnt "$i") )); done; echo "$t"; }
# The doctor's address: VLLM_URL of run.env. http://127.0.0.1:18100/v1 is the box's first GPU alone (the tunnel of
# box.py); http://127.0.0.1:18101/v1 is the balancer over all its GPUs (scripts/box_lb.sh start).
DOCTOR_URL=$(conf VLLM_URL http://127.0.0.1:18100/v1)
if [ -z "$DRY" ]; then VLLM_API_KEY=$(tr -d '\r\n' < "$OLD/.box/vllm_key.txt" 2>/dev/null); export VLLM_API_KEY; fi
model_ok() { [ -n "$DRY" ] || [ "$(curl -s -o /dev/null -m 8 -w '%{http_code}' -H "Authorization: Bearer $VLLM_API_KEY" "$DOCTOR_URL/models" 2>/dev/null)" = 200 ]; }
search_ok() { case "$(curl -s -m 8 "$SEARCH/health" 2>/dev/null | head -c 400)" in *'"status"'*) return 0 ;; *) return 1 ;; esac; }
tunnels() {
  "$PY" "$OLD/scripts/box.py" tunnel 2>&1 | tail -n 1 | tee -a "$LOG"
  case "$DOCTOR_URL" in *:18101/*) bash "$V2/scripts/box_lb.sh" tunnel 2>&1 | tail -n 1 | tee -a "$LOG" ;; esac
}
ensure_up() {
  local i
  [ -n "$DRY" ] && return 0
  for i in 1 2 3; do
    model_ok && search_ok && return 0
    say "model or search does not answer here: opening the tunnels again (try $i)"
    tunnels
    sleep 8
  done
  model_ok && search_ok
}
kill_run() {   # the launcher processes of THIS run (Windows processes: taskkill, not kill)
  powershell.exe -NoProfile -NonInteractive -Command "Get-CimInstance Win32_Process | Where-Object { \$_.Name -eq 'python.exe' -and \$_.CommandLine -match 'nogate_run' -and \$_.CommandLine -match 'runs/$NAME/shards' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }" > /dev/null 2>&1
  sleep 3; rm -f "$SH"/s*.alive
}
stop_box() {   # asked again until vast.ai shows the instance as wanted stopped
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
launch() {   # $1 shard, $2 how many more cases, $3 at a time, $4 log name; runs in the foreground of its caller
  local i=$1 key=${KEYS[$(( $1 % ${#KEYS[@]} ))]} more=()
  [ -n "$DRY" ] && more=(STANDIN=1 STANDIN_PATIENT=1 STANDIN_NO_FINAL=1)
  echo "$$" > "$SH/s$i.alive"
  env "${R[@]}" "${more[@]}" PASS=0 SEARCH_URL="$SEARCH" OUT_DIR="$RUNW/shards/s$i" PMCIDS_FILE="$RUNW/shards/s$i.ids" \
    PATIENT_KEY_NAME="$key" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    bash "$NOGATE/scripts/run_nogate.sh" "$RUN_ARM" shard "$2" "$3" > "$LOGD/$4" 2>&1
  echo "$?" > "$SH/s$i.rc"; rm -f "$SH/s$i.alive"
}
finish() {
  if [ -n "$DRY" ] && [ -n "${standin_pid:-}" ]; then taskkill //PID "$standin_pid" //T //F > /dev/null 2>&1; fi
  [ -n "${SMOKE_ONLY:-}" ] && return 0
  if [ -n "${KEEP_BOX:-}" ]; then say "the box is left running (KEEP_BOX)"; else say "stopping the box"; stop_box; fi
}
if [ -n "$DRY" ]; then   # a rehearsal asks a stand-in search server on this PC, never the box
  SEARCH=http://127.0.0.1:${DRY_PORT:-18731}
  "$PY" "$NOGATE/scripts/standin_search.py" "${DRY_PORT:-18731}" > "$LOGD/standin_search.log" 2>&1 &
  for i in 1 2 3 4 5 6 7 8 9 10; do search_ok && break; sleep 1; done
  standin_pid=$(netstat -ano | grep "127.0.0.1:${DRY_PORT:-18731} " | grep LISTENING | awk '{print $NF}' | head -1)
fi
kill_run                    # one driver a run: launchers left by an earlier driver of this run are ended first

# the case list, dealt out
[ -f "$SH/ids_all.txt" ] || "$PY" -B - "$(cygpath -m "${PROFILES:?PROFILES= in run.env}")" "$RUNW/shards" "$K" <<'PY' || exit 5
import json, sys
src, out, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
ids = []
with open(src, encoding="utf-8") as f:
    for line in f:
        if line.strip():
            ids.append(json.loads(line)["pmcid"])
open(out + "/ids_all.txt", "w", encoding="utf-8", newline="\n").write("\n".join(ids) + "\n")
for i in range(k):
    open(f"{out}/s{i}.ids", "w", encoding="utf-8", newline="\n").write("\n".join(ids[i::k]) + "\n")
print(len(ids), "cases dealt out to", k, "shards")
PY
N=$(grep -c . "$SH/ids_all.txt")
[ -n "${LIMIT_CASES:-}" ] && N=$LIMIT_CASES            # a rehearsal: only this many cases (the first of each shard)
need() { local n; n=$(grep -c . "$SH/s$1.ids"); if [ -n "${LIMIT_CASES:-}" ]; then local q=$(( (LIMIT_CASES + K - 1 - $1) / K )); [ "$q" -lt "$n" ] && n=$q; fi; echo "$n"; }

say "start: $NAME, arm $RUN_ARM, $N cases in $K shards x $WORKERS at a time, keys ${KEYS[*]}, judge $JUDGE_MODE, limit $MAX_MIN min; on file already: $(total)${DRY:+   [REHEARSAL: scripted doctor, canned patient]}"
if ! ensure_up; then say "STOPPED BEFORE THE RUN: the model or the search server does not answer (python scripts/box.py status)"; exit 2; fi
trap finish EXIT

if [ "$(cnt 0)" -lt "$SMOKE_N" ] && [ "$(total)" -lt "$SMOKE_N" ]; then
  t=$(date +%s)
  launch 0 "$SMOKE_N" "$SMOKE_N" smoke.log
  n=$(cnt 0)
  say "check: $n of the first $SMOKE_N cases on file after $(( $(date +%s) - t ))s"
  grep -o 'INFO PMC[^ ]* done.*' "$LOGD/smoke.log" | cut -c6-170 | tee -a "$LOG"
  if [ "$n" -lt $(( SMOKE_N - 1 )) ]; then
    say "CHECK FAILED: fewer than $(( SMOKE_N - 1 )) of $SMOKE_N episodes ended. Last lines of the log:"
    tail -n 6 "$LOGD/smoke.log" | cut -c1-300 | tee -a "$LOG"; exit 3
  fi
  "$PY" -B "$NOGATE/scripts/check_strict.py" "$RUNW/shards/s0" > "$LOGD/smoke_check.txt" 2>&1; crc=$?
  tail -n 3 "$LOGD/smoke_check.txt" | cut -c1-200 | tee -a "$LOG"
  if [ $crc -ne 0 ]; then say "CHECK FAILED: scripts/check_strict.py (logs/smoke_check.txt)"; exit 3; fi
fi
if [ -n "${SMOKE_ONLY:-}" ]; then say "SMOKE_ONLY: the check is done; the box is left as it is"; exit 0; fi

if [ -z "$DRY" ]; then
  # the scoring loop of the repository reads this run's folder through TS_DIR (drive D: takes no junction)
  TS_DIR="$RUNW" TS_NAME=$NAME STEP=$STEP SCORE_HOURS=$(( MAX_MIN / 60 + 3 )) bash "$OLD/scripts/testset_score_loop.sh" "$JUDGE_MODE" > "$LOGD/score_loop.log" 2>&1 &
  spid=$!
fi
declare -a tries last_n idle
for i in $(seq 0 $(( K - 1 ))); do tries[$i]=0; last_n[$i]=-1; idle[$i]=0; done
bad=0; since=$(date +%s); prev_total=$(total); rc=1; tick=0
while :; do
  for i in $(seq 0 $(( K - 1 ))); do
    c=$(cnt "$i"); w=$(need "$i")
    if [ "$c" -lt "$w" ] && [ ! -f "$SH/s$i.alive" ] && [ "${idle[$i]}" -lt 2 ] && [ "${tries[$i]}" -lt 8 ]; then
      if [ "$c" = "${last_n[$i]}" ]; then idle[$i]=$(( ${idle[$i]} + 1 )); else idle[$i]=0; fi
      if [ "${idle[$i]}" -ge 2 ]; then say "shard $i: two tries in a row added nothing: given up at $c of $w"; continue; fi
      last_n[$i]=$c; tries[$i]=$(( ${tries[$i]} + 1 ))
      say "shard $i, try ${tries[$i]}: $c of $w on file"
      launch "$i" "$(( w - c ))" "$WORKERS" "s${i}_try${tries[$i]}.log" &
      sleep 4          # the processes do not all load the decision model in the same second
    fi
  done
  sleep 30; tick=$(( tick + 1 ))
  # who is alive is looked at BEFORE the count: a shard that ends between the two looks has its last episodes counted
  alive=$(ls "$SH"/s*.alive 2>/dev/null | wc -l | tr -d ' ')
  now=$(date +%s); n=$(total)
  merged=$("$PY" -B "$V2/scripts/merge_shards.py" "$RUNW" "$ARM_ID" 2>> "$LOGD/merge.err" | tail -n 1)
  if [ "$n" != "$prev_total" ]; then prev_total=$n; since=$now; fi
  [ $(( tick % 4 )) -eq 0 ] && say "$n of $N on file (merged ${merged:-?}); $(( (now - T0) / 60 )) min; shards: $(for i in $(seq 0 $(( K - 1 ))); do printf '%s/%s%s ' "$(cnt "$i")" "$(need "$i")" "$([ -f "$SH/s$i.alive" ] && echo '' || echo '!')"; done)"
  if [ "$n" -ge "$N" ]; then rc=0; break; fi
  if [ "$alive" = 0 ]; then
    left=0; for i in $(seq 0 $(( K - 1 ))); do [ "$(cnt "$i")" -lt "$(need "$i")" ] && [ "${idle[$i]}" -lt 2 ] && [ "${tries[$i]}" -lt 8 ] && left=1; done
    [ $left = 0 ] && { say "no shard can go on: ending at $n of $N"; break; }
  fi
  if model_ok; then bad=0; else bad=$(( bad + 1 )); fi
  if [ $bad -ge 3 ]; then say "the model has not answered here for over a minute: opening the tunnels again"; tunnels; bad=0; fi
  if [ $(( now - since )) -ge 1200 ]; then say "no new episode for 20 minutes ($n on file): ending the launchers; they are started again"; kill_run; since=$now; fi
  if [ $(( now - T0 )) -ge $(( MAX_MIN * 60 )) ]; then say "time limit of $MAX_MIN min reached ($n of $N on file): ending the run"; kill_run; break; fi
done
"$PY" -B "$V2/scripts/merge_shards.py" "$RUNW" "$ARM_ID" > /dev/null 2>> "$LOGD/merge.err"
n=$(total)
if [ $rc -eq 0 ]; then say "COMPLETE: $n episodes in $RUN"; else say "INCOMPLETE: $n of $N episodes in $RUN"; fi
trap - EXIT
finish
say "driver rc=$rc"
if [ -z "$DRY" ]; then
  say "waiting for the judge and the score of the last episodes (from this PC; the box is no longer needed)"
  wait "$spid"
  tail -n 3 "$LOGD/score_loop.log" | tee -a "$LOG"
  [ -f "$RUN/reports/final.txt" ] && cat "$RUN/reports/final.txt" | tee -a "$LOG"
fi
say "all done rc=$rc"
exit $rc
