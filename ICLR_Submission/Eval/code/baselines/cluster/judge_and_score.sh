#!/usr/bin/env bash
# =============================================================================
# Judge + score + tables for every finished arm: gpt-4.1-mini under rubric v2 + the mandatory ontology floor
# (judging protocol `v2-41mini`, common.PROTOCOLS; Amber 2026-09-12: "rubric v2, gpt4.1mini as judge + ontology").
# =============================================================================
#   bash judge_and_score.sh                       # live judging (immediate; ~$0.0004 / unique (gold, pred) pair)
#   MODE=batch bash judge_and_score.sh            # OpenAI batch API: half price, up to 24 h; re-run to collect
#   REFERENCE=qwen3-vl-32b-instruct ARMS=medgemma-27b-it,lingshu-32b bash judge_and_score.sh
#
# Needs: Eval/runs/baselines/<arm>/pass*/<segment>/trajectories.jsonl (from run_arms.sh, any number of nodes
# merged side by side), the ontology db (TRUSTMED_ONTOLOGY_DB), OPENAI_API_KEY. No GPU. Pairs are judged
# once per unique (gold, prediction) across every arm / pass / segment and cached under runs/baselines/judge_cache/.
# =============================================================================
set -euo pipefail
WORKSPACE="${WORKSPACE:-/workspace}"
CODE="${CODE:-$WORKSPACE/TrustMed-RL}"
VENV="${VENV:-$WORKSPACE/vllm027}"
PROTOCOL="${PROTOCOL:-v2-41mini}"
JUDGES="${JUDGES:-gpt-4.1-mini-v2}"
MODE="${MODE:-live}"
REFERENCE="${REFERENCE:-qwen3-vl-32b-instruct}"
ARMS="${ARMS:-}"                                 # comma list; empty = every enabled arm with runs
export TRUSTMED_ONTOLOGY_DB="${TRUSTMED_ONTOLOGY_DB:-$CODE/Eval/code/ontology_local.db}"
[ -f "$WORKSPACE/.baseline_env" ] && { set -a; . "$WORKSPACE/.baseline_env"; set +a; }
: "${OPENAI_API_KEY:?OPENAI_API_KEY (the judge)}"
[ -f "$TRUSTMED_ONTOLOGY_DB" ] || { echo "ontology db missing: $TRUSTMED_ONTOLOGY_DB (setup_node.sh step 3)"; exit 2; }
export PATH="$VENV/bin:$PATH"
cd "$CODE/Eval/code"
A=${ARMS:+--arms "$ARMS"}

python baselines/judge_pairs.py collect $A
python baselines/judge_pairs.py judge $A --judges "$JUDGES" --mode "$MODE" --dry-run       # the cost estimate
python baselines/judge_pairs.py judge $A --judges "$JUDGES" --mode "$MODE"
python baselines/judge_pairs.py ontology $A
python baselines/judge_pairs.py apply $A --protocol "$PROTOCOL"
python baselines/judge_pairs.py status $A --protocol "$PROTOCOL"
python baselines/score_arm.py --all --protocol "$PROTOCOL"
python baselines/make_tables.py --reference "$REFERENCE" --protocol "$PROTOCOL" ${ARMS:+--arms "$ARMS"} \
    --out "$CODE/Eval/runs/baselines/tables_${PROTOCOL}"
echo "tables: $CODE/Eval/runs/baselines/tables_${PROTOCOL}/"
