#!/usr/bin/env bash
# Run the four anchor arms for one matched seed from the patched verl-agent checkout.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export GRPO_HOME="${GRPO_HOME:-$here}"   # the training code is in this folder
if [[ "${SEED_IDX:-2}" != 2 ]]; then
  echo "This four-arm study uses TrustMed-RL seed 2. Set SEED_IDX=2." >&2
  exit 2
fi
export SEED_IDX=2 NGPU="${NGPU:-4}" SFT_CKPT="${SFT_CKPT:-/workspace/ckpts/sft8b_seed2}"
source "$GRPO_HOME/launch/seed.sh"
if [[ -n "${RESUME_FROM:-}" ]]; then
  echo "RESUME_FROM selects one checkpoint. Use train.sh for that arm, or run the matrix with each arm's own automatic resume." >&2
  exit 2
fi

export PATIENT_MODEL=gpt-6-luna PROMPT_MODE=adaptive DX_ADV_SCALE=1.2 LR=1e-6 GAMMA=0.99 STEP_ADV_W=1.0
export GIGPO_MODE=mean_std_norm GIGPO_STD_FLOOR=0.125 FILTER_GROUPS=False
export BATCH_TASKS=16 GROUP_N=9 TOTAL_STEPS=256 TEST_FREQ=32 SAVE_FREQ=32 PLATEAU_FROM=256
export GIGPO_V2_SCHEDULE_SUFFIX=_C1_sampler_off

root="${RUN_DIR:-/workspace/runs}"
prefix="${RUN_TAG:-gigpo_v2_anchor_2x2_${PROMPT_MODE}}"
for workup in v8 v9; do
  for history in exact_only overlap_2_of_3; do
    tag="${prefix}_${workup}_${history}_seed${SEED_IDX}"
    echo "WORKUP_ANCHOR=$workup HISTORY_ARM=$history PROMPT_MODE=$PROMPT_MODE DX_ADV_SCALE=$DX_ADV_SCALE STEP_ADV_W=$STEP_ADV_W SEED_IDX=$SEED_IDX MASTER_SEED=$MASTER_SEED NGPU=$NGPU SFT_CKPT=$SFT_CKPT RUN_DIR=$root/$tag"
    WORKUP_ANCHOR="$workup" HISTORY_ARM="$history" RUN_TAG="$tag" RUN_DIR="$root/$tag" \
      bash "$here/train.sh" "$@"
  done
done
