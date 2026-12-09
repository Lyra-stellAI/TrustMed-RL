#!/usr/bin/env bash
# run_gigpo_luna.sh <level: hospital|pair> <out-subdir> <limit> <workers> [case id ...]
#
# The GiGPO nocov checkpoint (qwen3-vl-8b-gigpo-seed2-v7-nocov-s256, served by vLLM on a rented GPU box and reached
# through an ssh tunnel) as the doctor of the staged environment, with gpt-6-luna as the simulated patient.
#   hospital  the two-level order over the hospital order list (default: the coarse list of this run root;
#             CATALOG=<json> for another, e.g. D:/Trustmed-RL/ICLR_Submission/Eval/code/hospital_catalog.json = v4)
#   pair      the category is the order, as the checkpoint was trained (profiles of runs/staged_course_1023)
# Decode as in runs/staged_course_1023/scripts/run_gigpo.sh: temperature 0.7, seed 20260814 + PASS, noop + terse.
# Search is off unless SEARCH_URL is set (the menu then has no search action).
# Goes through scripts/run_luna.py: the patient-temperature bridge, dialogue.jsonl, order_audit.jsonl.
# Keys: OPENAI_API_KEY2 of the root .env stays on this host; VLLM_API_KEY must be exported (the box's own key).
set -u
EVAL=D:/Trustmed-RL/ICLR_Submission/Eval
ROOT=$EVAL/runs/staged_hospital_1023
LEVEL=${1:?level: hospital|pair}; SUB=${2:?out subdir}; LIMIT=${3:?limit}; WORKERS=${4:?workers}; shift 4
ARM=${ARM:-qwen3-vl-8b-gigpo-seed2-v7-nocov-s256}
VLLM=${VLLM_URL:-http://127.0.0.1:18000/v1}
PATIENT=${PATIENT_MODEL:-gpt-6-luna}
PY=/c/Users/Amber/miniconda3/python.exe
key() { grep -E "^$1=" /d/Trustmed-RL/.env | head -1 | cut -d= -f2- | tr -d '\r"'"'"; }
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 TRUSTMED_PANEL_DIR=D:/TrustMed-RL/ICLR_Submission/Image
export OPENAI_API_KEY="$(key OPENAI_API_KEY2)"
: "${VLLM_API_KEY:?export VLLM_API_KEY first (the key this box serves under)}"
export DOCTOR_API_KEY=$VLLM_API_KEY
unset OPENAI_API_KEY_POOL TRUSTMED_DOCTOR_BATCH
SEED=$((20260814 + ${PASS:-0}))
case "$LEVEL" in
  hospital) PROFILES=$ROOT/data/staged_profiles.jsonl
            LARGS=(--order-level hospital --test-catalog "${CATALOG:-$ROOT/data/hospital_catalog_coarse.json}") ;;
  pair)     PROFILES=$EVAL/runs/staged_course_1023/data/staged_profiles.jsonl
            LARGS=(--order-level pair) ;;
  *) echo "level must be hospital or pair, not $LEVEL"; exit 2 ;;
esac
OUTDIR=${OUT_DIR:-$ROOT/$SUB}      # OUT_DIR=<dir> sends a dry run outside the run root
SARGS=(); [ -n "${SEARCH_URL:-}" ] && SARGS=(--search-url "$SEARCH_URL")
PARGS=(); [ $# -gt 0 ] && PARGS=(--pmcids "$@")
cd /d/Trustmed-RL/ICLR_Submission/Eval/code || exit 1
echo "[$(date -u +%FT%TZ)] $ARM level=$LEVEL -> $OUTDIR limit=$LIMIT workers=$WORKERS seed=$SEED patient=$PATIENT search=${SEARCH_URL:-off} cases=${*:-all}"
"$PY" -B "$ROOT/scripts/run_luna.py" "${LARGS[@]}" --baseline --doctor-model "$ARM" --doctor-base-url "$VLLM" \
  --patient-model "$PATIENT" --profiles "$PROFILES" --out "$OUTDIR" --limit "$LIMIT" --workers "$WORKERS" \
  --doctor-seed "$SEED" --patient-seed "$SEED" "${SARGS[@]}" --rule-violation noop --refusal-text terse "${PARGS[@]}"
rc=$?
echo "[$(date -u +%FT%TZ)] exit rc=$rc"
exit $rc
