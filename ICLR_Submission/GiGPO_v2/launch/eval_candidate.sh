#!/usr/bin/env bash
# =============================================================================
# Val-B (held-out) evaluation of one retained checkpoint of a fixed-budget run:
#   <RUN_DIR>/retained/global_step_<N>/ (merged bf16, launch/retain_checkpoints.py) is evaluated as is;
#   a bare fp32 copy (<RUN_DIR>/retained/global_step_<N>/actor) is merged first
#   validate the merged policy ONCE on VAL_POOL_B (trainer.val_only) into <RUN_DIR>/valB/global_step_<N>/
#   step 0 = the SFT policy itself (no merge; SFT_CKPT evaluated as is)
#
#   SFT_CKPT=/workspace/ckpts/sft8b IMAGES_DIR=... PANEL_ASSETS_DIR=... SEARCH_URL=... \
#     bash launch/eval_candidate.sh /workspace/runs/gigpo8b_full640_seed1 260
# Then: python tools/val_metrics.py --run-dir <RUN_DIR>/valB/global_step_<N>
# =============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GRPO_HOME="${GRPO_HOME:-$(dirname "$HERE")}"
D="$GRPO_HOME/data"
RUN="${1:?usage: eval_candidate.sh <RUN_DIR> <GLOBAL_STEP|0>}"
STEP="${2:?usage: eval_candidate.sh <RUN_DIR> <GLOBAL_STEP|0>}"
GEN="${3:-${RUN_GENERATION:-0}}"                 # generation of the weights under evaluation (a rolled-back step is re-evaluated under a new one)
export SFT_CKPT="${SFT_CKPT:?set SFT_CKPT (the SFT policy; step 0 evaluates it directly)}"

if [[ "$STEP" != "0" ]]; then
  RET="$RUN/retained/global_step_$STEP"
  MERGED="$RUN/merged_hf_global_step_${STEP}_g$GEN"
  if [[ -f "$RET/config.json" ]]; then
    CAND="$RET"
  elif [[ -d "$RET/actor" ]]; then
    [[ -f "$MERGED/config.json" ]] || STEP_DIR="$RET" OUT="$MERGED" bash "$HERE/merge_ckpt.sh" "$RUN"
    CAND="$MERGED"
  elif [[ -d "$RUN/ckpt/global_step_$STEP/actor" ]]; then          # the trainer's own fp32 save (last MAX_KEEP)
    [[ -f "$MERGED/config.json" ]] || STEP_DIR="$RUN/ckpt/global_step_$STEP" OUT="$MERGED" bash "$HERE/merge_ckpt.sh" "$RUN"
    CAND="$MERGED"
  else
    echo "FATAL no weights for step $STEP: neither retained/ nor ckpt/ has it"; exit 1
  fi
else
  CAND="$SFT_CKPT"
fi

# The evaluation runs under the CONTRACT the run trained with (order cap, reward contract, anchor
# scheme, evidence policy, schedule, data manifests): launch/inherit_knobs.py reads the run's
# launch_knobs.json and exports/unsets those knobs, overriding the calling shell. A run without
# the file (pre-2026-08 layouts) needs ALLOW_NO_KNOBS=1 and then inherits the caller's environment
# as before. (plan 2026-09-07 section 3 / review F5: val-B once scored V4-trained policies under
# V3 pricing when invoked standalone.)
if [[ -f "$RUN/launch_knobs.json" ]]; then
  KNOB_EXPORTS="$(python3 "$HERE/inherit_knobs.py" "$RUN/launch_knobs.json")" || { echo "FATAL contract knobs could not be inherited from $RUN/launch_knobs.json"; exit 1; }
  eval "$KNOB_EXPORTS"
  echo "[eval_candidate] contract inherited from $RUN/launch_knobs.json:"; printf '  %s\n' $KNOB_EXPORTS
elif [[ "${ALLOW_NO_KNOBS:-0}" == "1" ]]; then
  echo "WARN no launch_knobs.json under $RUN; evaluating under the caller's environment (ALLOW_NO_KNOBS=1)"
  export INTEGRITY_CHECK="${INTEGRITY_CHECK:-1}"               # a run without the file predates the switch: it played WITH the check
else
  echo "FATAL no launch_knobs.json under $RUN: refuse to evaluate under guessed contract knobs (ALLOW_NO_KNOBS=1 to override)"; exit 1
fi
export ALGO="${ALGO:-gigpo}" SEED_IDX="${SEED_IDX:-1}"
export SFT_CKPT="$CAND"                                        # the policy under evaluation
# The pools follow the run's INTEGRITY_CHECK (inherited above): a run without the integrity check is
# evaluated on the pools without corrupt rows, which is also all its curriculum and validation rows accept.
if [[ "${CASE_ENVIRONMENT:-legacy}" != legacy ]]; then
  export POOL="${POOL:-$A4_DATA/train.jsonl}"
  export VAL_POOL="${CONFIRM_POOL:-${VAL_POOL_B:-$A4_DATA/val_extended.jsonl}}"
elif [[ "${INTEGRITY_CHECK:-0}" == "0" ]]; then
  export POOL="${POOL:-$D/rl_train_nocheck.jsonl}"
  export VAL_POOL="${CONFIRM_POOL:-${VAL_POOL_B:-$D/rl_val_extended_nocheck.jsonl}}"
else
  export POOL="${POOL:-$D/rl_train.jsonl}"         # dataloader needs a (small) train plan; never trained (v4: serving rule v2, 2026-08-30)
  export VAL_POOL="${CONFIRM_POOL:-${VAL_POOL_B:-$D/rl_val_extended.jsonl}}"   # evaluate on val-B (CONFIRM_POOL from the supervisor)
fi
export VAL_POOL_B=""                                           # not a training launch: no val-A/val-B disjointness check against itself
export SCHEDULE="${SCHEDULE:-$D/schedule_long_v3.json}"   # inherited from launch_knobs.json above whenever the run has one; eval_budgets frozen 10/20/3 unchanged
export DONOR_LIST="${DONOR_LIST:-$D/donors_v3.jsonl}" DONOR_LIST_VAL="${DONOR_LIST_VAL:-$D/donors_val_v3.jsonl}" PACK_MANIFEST="${PACK_MANIFEST:-$D/pack_manifest.json}"
# Rows per val batch. With the check: 96, as every gated confirmation pass (480 rows). Without it the
# size follows THIS pool's row count (310 rows -> 62) and is resolved here, as a number: a size pinned
# for the training launch's val-A reaches this script through the supervisor's environment and need
# not divide val-B, and an empty value would be filled in again by a central config that says
# VAL_TASKS="${VAL_TASKS:-60}" (TRAIN_CONFIG is read below and once more by run_rl.sh).
if [[ "${INTEGRITY_CHECK:-0}" == "1" ]]; then
  VAL_TASKS="${VAL_TASKS:-96}"
else
  VAL_B_ROWS="$(grep -c . "$VAL_POOL")"
  if [[ -z "${VAL_TASKS:-}" ]] || (( VAL_B_ROWS % VAL_TASKS != 0 )); then
    [[ -n "${VAL_TASKS:-}" ]] && echo "WARN VAL_TASKS=$VAL_TASKS does not divide the $VAL_B_ROWS rows of $VAL_POOL; using the pool's own batch"
    VAL_TASKS="$(python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); from val_rows import val_batch_size; print(val_batch_size(int(sys.argv[2])))' "$GRPO_HOME/core/verl_integration" "$VAL_B_ROWS")" \
      || { echo "FATAL $VAL_POOL: no validation batch for its $VAL_B_ROWS rows (error above); trim the pool (tools/pool_no_check.py --val) or pin VAL_TASKS"; exit 1; }
  fi
fi
export VAL_ONLY=1 VAL_TASKS BATCH_TASKS="${BATCH_TASKS:-8}" GROUP_N="${GROUP_N:-9}" NGPU="${NGPU:-4}"
export PPO_MICRO="${PPO_MICRO:-3}" REF_DTYPE="${REF_DTYPE:-bf16}" GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.40}"
export PANEL_POLICY="${PANEL_POLICY:-crops_only}" POST_BASELINE="${POST_BASELINE:-true}"
# 2026-09-12: val-B is scored by the SAME judge as the run it evaluates, so this entry point has to
# read the same central config the training wrappers do -- it did not, and a TRAIN_CONFIG that moved
# the judge moved it for training only.
[[ -n "${TRAIN_CONFIG:-}" ]] && source "$TRAIN_CONFIG"
# The judge default lives in ONE place, run_rl.sh; this only marks the knobs for export so an
# explicit value reaches the trainer. Restating the default here is how a wrapper silently ends
# up judging with a different model than the config says (2026-09-12 cleanup).
export JUDGE JUDGES
export SEARCH_URL="${SEARCH_URL:?set SEARCH_URL}"
export RUN_TAG="valB_global_step_${STEP}_g$GEN"
export RUN_DIR="$RUN/valB/global_step_${STEP}_g$GEN"
export RETAIN=0 RESUME_MODE=disable RUN_GENERATION="$GEN"
[[ -e "$RUN_DIR/episodes" ]] && { echo "FATAL val-B records already exist for step $STEP: $RUN_DIR"; exit 1; }
exec bash "$HERE/run_rl.sh"
