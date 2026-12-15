#!/usr/bin/env bash
# Run from the patched verl-agent checkout. --check validates the clinical data locally.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export GRPO_HOME="${GRPO_HOME:-$here}"   # the training code is in this folder (launch/, core/, tools/, reward/, search/)
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --check ) ]]; then
  echo "Usage: WORKUP_ANCHOR=v8|v9 HISTORY_ARM=<arm> PROMPT_MODE=fixed|adaptive bash GiGPO_v2/train.sh [--check]" >&2
  exit 2
fi
export ALGO=gigpo INTEGRITY_CHECK=0 RULE_VIOLATION=format_only
export FORFEIT_PENALTY=-0.01 LR="${LR:-1e-6}" SEED_IDX="${SEED_IDX:-1}"
requested_workup="${WORKUP_ANCHOR:-}"
requested_history="${HISTORY_ARM:-}"
case "${ANCHOR_MODE:-}" in
  v8_nocheck|v9_evidence_set|v[89]_history_*) requested_workup="${requested_workup:-${ANCHOR_MODE%%_*}}" ;;
esac
if [[ "${ANCHOR_MODE:-}" == v[89]_history_* ]]; then requested_history="${requested_history:-${ANCHOR_MODE#*_history_}}"; fi
workup="${requested_workup:-v8}"
history_arm="$requested_history"
case "$workup" in
  v8) export ANCHOR_MODE=v8_nocheck ;;
  v9) export ANCHOR_MODE=v9_evidence_set; history_arm="${history_arm:-exact_only}" ;;
  *) echo "WORKUP_ANCHOR must be v8 or v9" >&2; exit 2 ;;
esac
case "$history_arm" in
  '') ;;
  grpo) export ALGO=grpo ;;
  exact_only|overlap_2_of_3|overlap_1_of_2|count_budget|count_only) export ANCHOR_MODE="${workup}_history_$history_arm" ;;
  *) echo "Unknown history arm $history_arm" >&2; exit 2 ;;
esac
arm_suffix="${history_arm:+_history_$history_arm}"
if [[ "$workup" == v9 ]]; then arm_suffix="_v9${arm_suffix}"; fi
if [[ -n "${PROMPT_MODE:-}" && "$PROMPT_MODE" != fixed && "$PROMPT_MODE" != adaptive ]]; then
  echo "PROMPT_MODE must be fixed or adaptive" >&2
  exit 2
fi
# Leave PROMPT_MODE unset on resume so case_environment.sh can inherit the saved mode.
fresh_prompt_mode="${PROMPT_MODE:-adaptive}"
default_tag="gigpo_v2_${fresh_prompt_mode}${arm_suffix}_seed${SEED_IDX}"
if [[ -z "${RUN_DIR:-}" && ( -n "${RUN_TAG:-}" || -z "${RESUME_FROM:-}" ) ]]; then
  export RUN_DIR="/workspace/runs/${RUN_TAG:-$default_tag}"
fi
if [[ -n "${PROMPT_MODE:-}" || ( -z "${RESUME_FROM:-}" && ! -f "${RUN_DIR:-}/launch_knobs.json" ) ]]; then
  export CASE_ENVIRONMENT="gigpo_v2_${fresh_prompt_mode}"
fi
[[ -z "${TRAIN_CONFIG:-}" ]] || source "$TRAIN_CONFIG"
source "$GRPO_HOME/launch/case_environment.sh"
case "$CASE_ENVIRONMENT" in
  gigpo_v2_fixed|gigpo_v2_adaptive) ;;
  *) echo "This checkpoint uses $CASE_ENVIRONMENT. GiGPO 2.0 requires its own training run." >&2; exit 1 ;;
esac
if [[ -f "$case_knobs" ]]; then
  saved_arm="$(python3 -c 'import json,sys; k=json.load(open(sys.argv[1])); print(k.get("ALGO") or "gigpo", k.get("ANCHOR_MODE") or "v8_nocheck")' "$case_knobs")"
  read -r ALGO ANCHOR_MODE <<< "$saved_arm"
  case "$ANCHOR_MODE" in v9_*) saved_workup=v9 ;; *) saved_workup=v8 ;; esac
  saved_history=""
  if [[ "$ALGO" == grpo ]]; then saved_history=grpo
  elif [[ "$ANCHOR_MODE" == *_history_* ]]; then saved_history="${ANCHOR_MODE#*_history_}"; fi
  if [[ ( -n "$requested_workup" && "$workup" != "$saved_workup" ) ||
        ( -n "$requested_history" && "$history_arm" != "$saved_history" ) ]]; then
    echo "$case_knobs records $saved_arm, requested WORKUP_ANCHOR=${requested_workup:-inherit} HISTORY_ARM=${requested_history:-inherit}" >&2; exit 1
  fi
  export RUN_DIR="${RUN_DIR:-$(dirname "$case_knobs")}"
  export RUN_TAG="${RUN_TAG:-$(basename "$RUN_DIR")}"
fi
export RUN_TAG="${RUN_TAG:-gigpo_v2_${CASE_ENVIRONMENT#gigpo_v2_}${arm_suffix}_seed${SEED_IDX}}"
export RUN_DIR="${RUN_DIR:-/workspace/runs/$RUN_TAG}"
if [[ "$ANCHOR_MODE" == v[89]_history_* ]]; then
  python3 "$GRPO_HOME/core/history_anchor_ablation.py" --check-fork "$PWD"
fi
if [[ "${1:-}" == --check ]]; then
  if [[ -n "${FORK_DIR:-}" || -f "$PWD/verl/trainer/main_ppo.py" ]]; then
    python3 "$GRPO_HOME/core/verl_integration/patch_fork.py" --fork "${FORK_DIR:-$PWD}" --verify-installed
  fi
  python3 "$GRPO_HOME/tools/prepare_a4_training.py" --verify-launch
  echo "GiGPO 2.0  algorithm=$ALGO  environment=$CASE_ENVIRONMENT  anchor=$ANCHOR_MODE  reward=v$KEY_EVIDENCE_VERSION  lr=$LR  patient=$PATIENT_MODEL  max_items_per_action=$MAX_ITEMS_PER_ACTION  penalize_unavailable_orders=$PENALIZE_UNAVAILABLE_ORDERS"
  exit 0
fi
exec bash "$GRPO_HOME/launch/run_full256.sh"
