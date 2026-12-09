#!/usr/bin/env bash
# run_nogate.sh <arm: own|decision> <out-subdir> <limit> <workers> [case id ...]
#
# The GiGPO checkpoint WITH coverage (qwen3-vl-8b-gigpo-seed2-v7-s256, the paper's "Full" row; served by vLLM on the
# rented box of this folder and reached through the ssh tunnel of scripts/box.sh, port 18100) as the doctor of the
# category environment with no integrity check (../nogate_run.py), gpt-6-luna as the patient.
#   own       the doctor's order is run as written
#   decision  the order-tools decision model names the items of every order and examination (../decision.py)
# Decode as in scripts/run_gigpo_luna.sh of the run root: temperature 0.7, seed 20260814 + PASS, noop + terse.
# Switches (environment variables):
#   SEARCH_URL=http://127.0.0.1:18130   the search server (unset: the prompt has no search action)
#   BATCH=1                             patient requests through the OpenAI Batch API (WAVE_IDLE, WAVE_POLL seconds)
#   REPLAY=<run dir>                    interviews answered from that run's dialogue.jsonl; REPLAY_STRICT=1: or fail
#   NO_IMAGES=1                         a returned picture is not attached to the next prompt
#   KEEP_GATE=1                         the control: the integrity gate stays (same order, same prompt)
#   DECISION_CKPT=<file.pt>             arm decision: the order-set checkpoint that names the items (default: the
#                                       one decision.py names, medium_rsi.pt since 2026-12-04 05:42 EST)
#   ALL_STAGES=<all|tests|examinations|names>   what returns every stage of the case at its first order (the results
#                                       after a treatment or procedure together with the first ones). all: every
#                                       test category AND every examination system (the examinations since
#                                       2026-12-06 22:00 EST); tests: the test categories only, which is what `all`
#                                       did in every run before that; or a comma list of L1/L2 / examination names
#   MAX_CATEGORIES=<n>                  categories one order_tests action may name (default 3; the test-set pass of
#                                       2026-12-04, runs/testset_1023, was run with 2). The prompt's {{ max_categories }}
#                                       follows it.
#   PROMPT=<file>                       the workup prompt (default: prompts/Initial_Workup_PROMPT_search.txt)
#   PROMPT_LATER=<file>                 the workup prompt of turn 2 onward as a file of its own; PROMPT is then the
#                                       first workup turn only (Amber 2026-12-04 18:26 EST: "first turn + second turn
#                                       onward prompt")
#   LAUNCHER=<file.py in this folder>   another launcher than nogate_run.py (nogate_run_course.py: the same
#                                       environment + the notice of a procedure or treatment, see course_notice.py)
#   STANDIN=1                           scripted doctor, no GPU (a test of the launcher, never a result)
#   OUT_DIR=<dir>  MODEL=<served name>  VLLM_URL=<url>  PATIENT_MODEL=<name>  PASS=<n>
# Keys: OPENAI_API_KEY2 of the root .env stays on this host; the box's own key is read from ../.box/vllm_key.txt.
set -u
# EVAL_DIR=<an Eval folder>: a COPY of the code is run in place of this tree (Eval/runs/Trustmed-RL-v2/code mirrors the
# repository, so that every module finds its neighbours: its launcher is <EVAL_DIR>/runs/staged_hospital_1023/
# nogate_cov_20261204/nogate_run.py). ENV_FILE=<file>: where the OpenAI keys are read (default: the root .env).
EVAL=${EVAL_DIR:-D:/Trustmed-RL/ICLR_Submission/Eval}
ENV_FILE=${ENV_FILE:-/d/Trustmed-RL/.env}
ROOT=$EVAL/runs/staged_hospital_1023
HERE=$ROOT/nogate_cov_20261204
ARM=${1:?arm: own|decision}; SUB=${2:?out subdir}; LIMIT=${3:?limit}; WORKERS=${4:?workers}; shift 4
MODEL=${MODEL:-qwen3-vl-8b-gigpo-seed2-v7-s256}
VLLM=${VLLM_URL:-http://127.0.0.1:18100/v1}
PATIENT=${PATIENT_MODEL:-gpt-6-luna}
PY=/c/Users/Amber/miniconda3/python.exe
key() { grep -E "^$1=" "$ENV_FILE" | head -1 | cut -d= -f2- | tr -d '\r"'"'"; }
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 TRUSTMED_PANEL_DIR=D:/TrustMed-RL/ICLR_Submission/Image
# PATIENT_KEY_NAME=<name of a variable of the root .env>: the OpenAI key of THIS launcher process (the patient). Default
# OPENAI_API_KEY2. Several launchers side by side on different cases can each take another key (Amber 2026-12-07
# 13:18 EST: "use multiple openai api key to increase the parallelism"); OPENAI_API_KEY_POOL stays refused by the
# launcher (it routes requests around its seam). The name is logged, never the key.
PATIENT_KEY_NAME=${PATIENT_KEY_NAME:-OPENAI_API_KEY2}
export OPENAI_API_KEY="$(key "$PATIENT_KEY_NAME")"
[ -n "$OPENAI_API_KEY" ] || [ -n "${STANDIN_PATIENT:-}" ] || { echo "no $PATIENT_KEY_NAME in $ENV_FILE"; exit 2; }
if [ -z "${VLLM_API_KEY:-}" ] && [ -f "$HERE/.box/vllm_key.txt" ]; then
  VLLM_API_KEY=$(tr -d '\r\n' < "$HERE/.box/vllm_key.txt")
fi
if [ -z "${STANDIN:-}" ]; then : "${VLLM_API_KEY:?no box key: scripts/box.py setup first (or export VLLM_API_KEY)}"; fi
export DOCTOR_API_KEY=${VLLM_API_KEY:-EMPTY}
unset OPENAI_API_KEY_POOL TRUSTMED_DOCTOR_BATCH
SEED=$((20260814 + ${PASS:-0}))
MAXCAT=${MAX_CATEGORIES:-3}        # categories one order may name; 2 until 2026-12-04 11:48 EST (Amber: "increase max categories to 3 categories")
OUTDIR=${OUT_DIR:-$HERE/runs/$SUB}
OWN=(--arm "$ARM")
[ -n "${BATCH:-}" ] && OWN+=(--patient-batch --wave-idle "${WAVE_IDLE:-30}" --wave-poll "${WAVE_POLL:-20}")
[ -n "${REPLAY:-}" ] && OWN+=(--replay "$REPLAY")
[ -n "${REPLAY_STRICT:-}" ] && OWN+=(--replay-strict)
[ -n "${NO_IMAGES:-}" ] && OWN+=(--no-images)
[ -n "${KEEP_GATE:-}" ] && OWN+=(--keep-gate)
[ -n "${STANDIN:-}" ] && OWN+=(--standin)
[ -n "${STANDIN_PATIENT:-}" ] && OWN+=(--standin-patient)   # with STANDIN=1: no API call at all (a dry run of the environment)
[ -n "${PROMPT:-}" ] && OWN+=(--prompt "$PROMPT")
[ -n "${PROMPT_LATER:-}" ] && OWN+=(--prompt-later "$PROMPT_LATER")
[ -n "${DECISION_CKPT:-}" ] && OWN+=(--decision-checkpoint "$DECISION_CKPT")
# EXAM_CAP=<n>: examination systems in one physical_examination action — the decision model's list, the doctor's own
# list and {{ max_exams }} of the prompt (default 3, Amber 2026-12-06 02:06 EST; 4: every run before that, where
# the number was the decision model's alone and the environment took the frozen 4)
[ -n "${EXAM_CAP:-}" ] && OWN+=(--exam-cap "$EXAM_CAP")
[ -n "${SKIP_ADVISORY:-}" ] && OWN+=(--skip-advisory)   # a guard model's Skip does not stop the order (runs before 2026-12-05 23:25 EST)
# After a binding Skip the doctor is told the outcome and "Carefully reevaluate ..." (nogate_run.REEVALUATE), and its
# next answers of that turn may be REEVALUATE_MAX_TOKENS long (default 8000; every other answer: 4000).
# NO_REEVALUATE=1: the message of 2026-12-06 01:08 EST ("... Respond with <reasoning> and one <action>."), no longer answer.
[ -n "${NO_REEVALUATE:-}" ] && OWN+=(--no-reevaluate)
[ -n "${REEVALUATE_MAX_TOKENS:-}" ] && OWN+=("--reevaluate-max-tokens=$REEVALUATE_MAX_TOKENS")
# DOCTOR_MAX_TOKENS=<n>: the token limit of EVERY answer of the doctor, every phase (default: the frozen 4000)
[ -n "${DOCTOR_MAX_TOKENS:-}" ] && OWN+=("--doctor-max-tokens=$DOCTOR_MAX_TOKENS")
# OVER_WORKUP_AFTER=<n>: the prompt field over_workup is true once the decision model has answered Skip n times in the
# episode (default 2; 0: from the first workup turn; -1: never). Read only by a prompt file that names the field
# (prompts/sp_consult_82_adaptive.*).
[ -n "${OVER_WORKUP_AFTER:-}" ] && OWN+=("--over-workup-after=$OVER_WORKUP_AFTER")
# STRICT_AFTER=<n>: strict mode is on once n of the doctor's orders or examinations IN A ROW were answered Skip by the
# decision model or returned no result (every item not available), until one returns a result: the prompt fields
# strict / strict_text (prompts/sp_consult_82_strict.*), the strict text after a Skip, answers up to
# REEVALUATE_MAX_TOKENS. Default 2 (Amber 2026-12-07 10:55 EST: "连续两次有skip或者全部order的tests或者exams显示not
# available就用更严格的prompt和更长的reasoning"). STRICT_AFTER=0: every run before that (REEVALUATE after every
# binding Skip, no strict mode). STRICT_STICKY=1: once reached, strict mode stays for the rest of the episode.
# The doctor's prompt holds no L3 in the decision arm (Amber 2026-12-07 12:58 EST: "医生收到的prompt里面不应该有L3。 L3是指
# 给decision model"): each category with its description; the decision model keeps its own menu with the L3 names.
# DOCTOR_SEES_L3=1: the menu with "L3 tests: ..." under each category, as the launcher wrote it for a day before that.
[ -n "${DOCTOR_SEES_L3:-}" ] && OWN+=(--doctor-sees-l3)
[ -n "${STRICT_AFTER:-}" ] && OWN+=("--strict-after=$STRICT_AFTER")
[ -n "${STRICT_STICKY:-}" ] && OWN+=(--strict-sticky)
[ -n "${ALL_STAGES:-}" ] && OWN+=(--all-stages "$ALL_STAGES")
# FROZEN_WORDING=1: an unavailable item is said as the frozen code says it, "Not available in record." (every run
# before 2026-12-05 04:04 EST). Default since then, in every arm: "This test is not available." (na_wording.py)
[ -n "${FROZEN_WORDING:-}" ] && OWN+=(--frozen-wording)
# FROZEN_LIST_READING=1: a comma list is read by the frozen reader, which keeps the longer name alone when two names
# stand next to each other and one holds every word of the other (Imaging/Ultrasonography beside Imaging/Doppler and
# vascular ultrasonography) — every run before 2026-12-06 19:00 EST. Default since then, in every arm: every name
# written is read (list_reading.py)
[ -n "${FROZEN_LIST_READING:-}" ] && OWN+=(--frozen-list-reading)
# FROZEN_NAMES=1: a name that is no category of the list (Imaging/CT, Imaging/Ultrasound) is read by the frozen rules
# alone, which carry out Imaging/CT as CT angiography and do not read Imaging/Ultrasound. Default since 2026-12-06
# 22:00 EST, in every arm: it is first looked up among the tests of the order list (list_reading.py, rule 2)
[ -n "${FROZEN_NAMES:-}" ] && OWN+=(--frozen-names)
SARGS=(); [ -n "${SEARCH_URL:-}" ] && SARGS=(--search-url "$SEARCH_URL")
PARGS=(); [ $# -gt 0 ] && PARGS=(--pmcids "$@")
# PMCIDS_FILE=<file>: the cases of this launcher, one id a line (run_baseline's --pmcids-file): how a shard of a long
# list is handed over without a giant command line
[ -n "${PMCIDS_FILE:-}" ] && PARGS+=(--pmcids-file "$PMCIDS_FILE")
# PROFILES=<staged_profiles.jsonl>  CATALOG=<hospital_catalog_coarse.json>: another set of cases with ITS catalogue
# (the two belong together: the catalogue says which order returns which record of those cases). Default: the 1,023
# patients of this run root. The whole test set, 2,706 patients: Eval/runs/Trustmed-RL-v2/data/test_2706/ (built by
# scripts/build_testset_data.py there; its first 1,023 rows and their catalogue entries are these, unchanged).
PROFILES=${PROFILES:-$ROOT/data/staged_profiles.jsonl}
CATALOG=${CATALOG:-$ROOT/data/hospital_catalog_coarse.json}
[ -f "$PROFILES" ] && [ -f "$CATALOG" ] || { echo "no such PROFILES / CATALOG: $PROFILES | $CATALOG"; exit 2; }
cd "$EVAL/code" || exit 1
echo "[$(date -u +%FT%TZ)] $MODEL arm=$ARM -> $OUTDIR limit=$LIMIT workers=$WORKERS seed=$SEED max_categories=$MAXCAT patient=$PATIENT key=$PATIENT_KEY_NAME batch=${BATCH:-off} search=${SEARCH_URL:-off} replay=${REPLAY:-off} standin=${STANDIN:-off} profiles=$(basename "$(dirname "$PROFILES")")/$(basename "$PROFILES") cases=${*:-${PMCIDS_FILE:-all}}"
"$PY" -B "$HERE/${LAUNCHER:-nogate_run.py}" "${OWN[@]}" --order-level hospital --test-catalog "$CATALOG" \
  --max-categories "$MAXCAT" --baseline --doctor-model "$MODEL" --doctor-base-url "$VLLM" \
  --patient-model "$PATIENT" --profiles "$PROFILES" --out "$OUTDIR" --limit "$LIMIT" \
  --workers "$WORKERS" --doctor-seed "$SEED" --patient-seed "$SEED" "${SARGS[@]}" --rule-violation noop \
  --refusal-text terse "${PARGS[@]}"
rc=$?
echo "[$(date -u +%FT%TZ)] exit rc=$rc"
exit $rc
