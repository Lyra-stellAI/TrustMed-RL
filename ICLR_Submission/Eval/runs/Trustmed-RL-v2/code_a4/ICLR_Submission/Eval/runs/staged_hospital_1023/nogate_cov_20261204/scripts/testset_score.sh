#!/usr/bin/env bash
# testset_score.sh [batch|live] [arm]  -- judge + score whatever of the test-set pass is on file, on a COPY.
#
# The paper's protocol v2-primary, as runs/staged_course_1023/scripts/score_snapshot.sh runs it: gpt-5-mini under
# rubric v2 (one sample per distinct (target, answer) pair) + the mandatory ontology floor, then score_arm.py.
# The judge goes through the OpenAI Batch API by default (Amber 2026-12-04 07:09 EST: "gpt-5-mini用batch api";
# half price, and the step waits until the batch has come back); `live` asks the same judge without the queue.
#   1. snapshot: every complete record of runs/testset_1023/<arm>/pass0/clean (first one per case) -> _snap/
#      (`judge_pairs.py apply` rewrites trajectories.jsonl: it only ever sees the copy; the run's own file is
#      never touched, so this is safe while the run is still writing)
#   2. inside _snap: collect -> judge -> ontology -> apply -> status -> score (per_case_v2.parquet)
#   3. the verdict cache is copied back, so no pair is paid for twice
# Then: python scripts/testset_table.py
# Scoring target: orpha_name of the staged profile (diagnosis where blank), see make_testset_scoring.py.
set -u
MODE=${1:-batch}
ARM=${2:-trustmed-rl-qwen3-vl-8b-nocheck-search}
HERE=/d/Trustmed-RL/ICLR_Submission/Eval/runs/staged_hospital_1023/nogate_cov_20261204
HEREW=D:/Trustmed-RL/ICLR_Submission/Eval/runs/staged_hospital_1023/nogate_cov_20261204
TS_NAME=${TS_NAME:-testset_1023}                 # another folder under runs/: a test of this script, never the result
TS=$HERE/runs/$TS_NAME; TSW=$HEREW/runs/$TS_NAME
SNAP=$TS/_snap; SNAPW=$TSW/_snap
PY=/c/Users/Amber/miniconda3/python.exe
case "$MODE" in batch|live) ;; *) echo "mode must be batch or live, not $MODE"; exit 2 ;; esac
[ -f "$TS/data/score_split.parquet" ] && [ -f "$TS/model_matrix.json" ] || { echo "no scoring inputs: python scripts/make_testset_scoring.py [--ts-name $TS_NAME]"; exit 2; }
N=$("$PY" -c "import pandas as pd; print(len(pd.read_parquet(r'$TSW/data/score_split.parquet')))")
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
export OPENAI_API_KEY=$(grep -E "^OPENAI_API_KEY2=" /d/Trustmed-RL/.env | head -1 | cut -d= -f2- | tr -d '\r"'"'")
export TRUSTMED_ONTOLOGY_DB=D:/TrustMed-RL/ICLR_Submission/GRPO/reward/ontology_local.db

SEG=$ARM/pass0/clean
[ -s "$TS/$SEG/trajectories.jsonl" ] || { echo "nothing on file yet: $TS/$SEG/trajectories.jsonl"; exit 1; }
rm -rf "$SNAP/$ARM" "$SNAP/judge_cache"
mkdir -p "$SNAP/$SEG/state"
"$PY" - "$TSW/$SEG/trajectories.jsonl" "$SNAPW/$SEG/trajectories.jsonl" <<'PY' || exit 1
import json, sys
seen, kept, bad = set(), 0, 0
with open(sys.argv[1], encoding="utf-8") as f, open(sys.argv[2], "w", encoding="utf-8", newline="\n") as out:
    for line in f:
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:           # the record the runner is writing right now
            bad += 1
            continue
        key = (rec["meta"]["pmcid"], rec["meta"].get("rollout_idx", 0))
        if key in seen:
            continue
        seen.add(key)
        out.write(line if line.endswith("\n") else line + "\n")
        kept += 1
print(f"snapshot: {kept} complete records ({bad} partial line(s) skipped)")
PY
for f in arm.json run_manifest.json summary.json launcher.json; do [ -f "$TS/$SEG/$f" ] && cp "$TS/$SEG/$f" "$SNAP/$SEG/$f"; done
[ -f "$TS/$SEG/state/usage.jsonl" ] && cp "$TS/$SEG/state/usage.jsonl" "$SNAP/$SEG/state/usage.jsonl"
cp "$TS/model_matrix.json" "$SNAP/model_matrix.json"
[ -d "$TS/judge_cache" ] && cp -r "$TS/judge_cache" "$SNAP/judge_cache"

cd /d/Trustmed-RL/ICLR_Submission/Eval/code || exit 1
COMMON="--runs $SNAPW --matrix $SNAPW/model_matrix.json --split $TSW/data/score_split.parquet --profiles $TSW/data/score_profiles.parquet --expect-cases $N --arms $ARM"
echo "=== collect";  "$PY" baselines/judge_pairs.py collect $COMMON 2>&1 | tail -8
echo "=== judge ($MODE) $(date -u +%FT%TZ)"
# JUDGE_DRY=1: the judge step only prices what it would ask (a rehearsal: nothing is sent, the pairs stay unjudged)
"$PY" baselines/judge_pairs.py judge $COMMON --judges gpt-5-mini-v2 --mode "$MODE" ${JUDGE_DRY:+--dry-run} 2>&1 | grep -v "HTTP Request" | tail -24
echo "=== judge ended $(date -u +%FT%TZ)"
# whatever came back is kept, also when a later step fails
mkdir -p "$TS/judge_cache" && cp -r "$SNAP/judge_cache/." "$TS/judge_cache/"
echo "=== ontology"; "$PY" baselines/judge_pairs.py ontology $COMMON 2>&1 | tail -4
echo "=== apply";    "$PY" baselines/judge_pairs.py apply $COMMON --protocol v2-primary 2>&1 | tail -4
echo "=== status";   "$PY" baselines/judge_pairs.py status $COMMON --protocol v2-primary 2>&1 | tail -10
echo "=== score";    "$PY" baselines/score_arm.py --arm $ARM --runs $SNAPW --matrix $SNAPW/model_matrix.json --split $TSW/data/score_split.parquet --profiles $TSW/data/score_profiles.parquet --manifest D:/TrustMed-RL/ICLR_Submission/Eval/runs/baselines_v2bank/data/mismatch_manifest.json --expect-cases $N --protocol v2-primary --allow-partial 2>&1 | tail -6
cp -r "$SNAP/judge_cache/." "$TS/judge_cache/"
echo "=== done: $(wc -l < "$SNAP/$SEG/trajectories.jsonl" | tr -d ' ') episodes scored in $SNAPW/$ARM"
