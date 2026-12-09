#!/usr/bin/env bash
# =============================================================================
# Full GiGPO/GRPO run: 256 steps, 16 tasks x 9 rollouts per step (ppo mini 144),
# validation on val-A every TEST_FREQ steps, keep-best-3 + last.
#
# Stopping rule (pre-registered): plateau = PATIENCE consecutive val-A scores at
# or below best + CI half-width, counted only at P4-trained evals (step >
# PLATEAU_FROM) -> a confirmation pass on val-B for best vs current -> stop with
# the better one, or continue. A behavioural collapse (non-finite update, entropy
# floor, update backstop, val forfeit/abstention, workup-share floor) triggers a
# val-B diagnostic and a terminal stop on the accepted best. MAX_USD caps spend.
#
#   SFT_CKPT=/workspace/ckpts/sft8b RUN_DIR=/workspace/runs/gigpo8b_full256_seed1 \
#   IMAGES_DIR=/workspace/mounts/RareArena_images PANEL_ASSETS_DIR=/workspace/mounts/Image \
#   SEARCH_URL=http://127.0.0.1:8131 BOX_USD_PER_H=16.8 MAX_USD=1200 PPO_MICRO=3 \
#   bash launch/run_full256.sh
#
# SUPERVISED=1 (default) hands over to launch/full_run_supervisor.py, which
# relaunches this wrapper with SUPERVISED=0 and RESUME_FROM / RUN_GENERATION / LR
# as the rule dictates. Run from the verl-agent clone root; run_rl.sh asserts the
# fork patch markers.
# =============================================================================
set -euo pipefail
# Config precedence: explicit env > TRAIN_CONFIG > configs/full256.env > script defaults.
[[ -n "${TRAIN_CONFIG:-}" ]] && source "$TRAIN_CONFIG"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GRPO_HOME="${GRPO_HOME:-$(dirname "$HERE")}"
D="$GRPO_HOME/data"

export ALGO="${ALGO:-gigpo}" SEED_IDX="${SEED_IDX:-1}"
export RUN_TAG="${RUN_TAG:-gigpo8b_full256_seed${SEED_IDX}}"
export RUN_DIR="${RUN_DIR:-/workspace/runs/$RUN_TAG}"
source "$HERE/case_environment.sh"
# Data contract and reward board: configs/full256.env is the single source. A value
# set there but not exported here never reaches run_rl.sh.
source "$HERE/configs/full256.env"
export POOL VAL_POOL VAL_POOL_B SCHEDULE DONOR_LIST DONOR_LIST_VAL PACK_MANIFEST ANCHOR_MODE FALSE_MISMATCH FALSE_OOK ZERO_WORKUP_WRONG FORMAT_FAILURE WAVED_DX DX_ADV_SCALE BLIND_CAP_MODE
export INTEGRITY_CHECK                              # the config picked the pools by it; run_rl.sh must see the same value
export FLAG_HALT_SHARE MAX_PROMPT_LEN
export GIGPO_MODE GIGPO_STD_FLOOR STEP_ADV_W
export DELIVER_MODE MAX_BATCHES_PER_ORDER
export CONCLUDE_MODE="${CONCLUDE_MODE:-}"           # the CONCLUDE phase itself is mandatory; this only picks the
                                                    # forfeit-on-conclude behaviour. Empty = run_rl.sh default (conclude_retry)

# Steps, batch and cadence (pre-registered).
export TOTAL_STEPS="${TOTAL_STEPS:-256}" BATCH_TASKS="${BATCH_TASKS:-16}" GROUP_N="${GROUP_N:-9}"   # ppo mini = 144
export TEST_FREQ="${TEST_FREQ:-32}" SAVE_FREQ="${SAVE_FREQ:-32}" MAX_KEEP="${MAX_KEEP:-2}" VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-True}"
(( MAX_KEEP >= 2 )) || { echo "FATAL MAX_KEEP must be >= 2: a rollback needs the previous fp32 save"; exit 1; }
# Rows per val batch = concurrent val envs. With the check: 96, the batch of every gated run (192- and
# 480-row pools). Without it the pools lose their corrupt rows (120 / 310 rows), so the size is left
# empty and run_rl.sh derives it from the pool it validates on (120 -> 60, 310 -> 62).
if [[ "$INTEGRITY_CHECK" == "1" ]]; then
  export VAL_TASKS="${VAL_TASKS:-96}"
else
  export VAL_TASKS="${VAL_TASKS:-}"
fi
export RETAIN="${RETAIN:-1}" KEEP_BEST="${KEEP_BEST:-3}"        # merged bf16 kept under $RUN_DIR/retained/
export METRIC="${METRIC:-composite}"                            # selection metric for supervisor + retention

# Supervisor rule (pre-registered; written to $RUN_DIR/supervisor.json).
export PLATEAU_FROM="${PLATEAU_FROM:-152}" PATIENCE="${PATIENCE:-3}"   # P4 starts at 152: evals 160/192/224 -> earliest confirm 224
# There are no reference-KL stop lines. KL_WARN only stamps an informational event.
for _dead in KL_HARD KL_MAX KL_JUMP_BASE KL_JUMP_DELTA PPO_KL_MAX CLIPFRAC_MAX ENTROPY_DROP; do
  [[ -n "${!_dead:-}" ]] && echo "WARN: $_dead=${!_dead} is ignored (no reference-KL stop lines)" >&2
done
export KL_WARN="${KL_WARN:-0.20}"
export PPO_KL_HARD="${PPO_KL_HARD:-0.05}" CLIPFRAC_HARD="${CLIPFRAC_HARD:-0.30}"
export ENTROPY_MIN="${ENTROPY_MIN:-0.3}" FORFEIT_MAX="${FORFEIT_MAX:-0.5}" ABSTAIN_MAX="${ABSTAIN_MAX:-0.5}"
# Workup-share rail: val-A share of episodes that entered the workup, against the
# step-0 (SFT) baseline. Warn below x0.85 for WORKUP_SHARE_PATIENCE consecutive
# evals; collapse below x0.70, or below WORKUP_SHARE_ABS_MIN absolute.
export WORKUP_SHARE_WARN_REL="${WORKUP_SHARE_WARN_REL:-0.85}" WORKUP_SHARE_COLLAPSE_REL="${WORKUP_SHARE_COLLAPSE_REL:-0.70}"
export WORKUP_SHARE_ABS_MIN="${WORKUP_SHARE_ABS_MIN:-0.50}" WORKUP_SHARE_PATIENCE="${WORKUP_SHARE_PATIENCE:-2}"
export MAX_COLLAPSES="${MAX_COLLAPSES:-0}"          # >= 1 restores rollback + LR x 0.5 instead of a terminal stop
export BOX_USD_PER_H="${BOX_USD_PER_H:-0}" MAX_USD="${MAX_USD:-0}"  # $ cap = elapsed hours x $/h
python3 -c "import sys, math; a=float(sys.argv[1]); b=float(sys.argv[2]); sys.exit(0 if math.isfinite(a) and math.isfinite(b) and a > 0 and b > 0 else 1)" "$BOX_USD_PER_H" "$MAX_USD" \
  || { echo "FATAL BOX_USD_PER_H and MAX_USD must be positive numbers (the $ cap is part of the pre-registered rule)"; exit 1; }
export RESUME_MODE="${RESUME_MODE:-disable}"

# Trainer knobs. PPO_MICRO must divide 144/NGPU (4 GPUs: 1 2 3 4 6 9 12 18 36;
# 8 GPUs: 1 2 3 6 9 18); pick the largest that survives the one-step smoke.
export PPO_MICRO="${PPO_MICRO:-3}" NGPU="${NGPU:-4}" FILTER_GROUPS="${FILTER_GROUPS:-False}" MAX_GEN_BATCHES="${MAX_GEN_BATCHES:-1}"
export ENTROPY_COEFF="${ENTROPY_COEFF:-0.0}" REF_DTYPE="${REF_DTYPE:-bf16}" GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.40}"
export LR="${LR:-1e-6}" KL_COEF="${KL_COEF:-0.01}"

# Evidence surface, reward and search (frozen contract).
export PANEL_POLICY="${PANEL_POLICY:-crops_only}" POST_BASELINE="${POST_BASELINE:-true}"
# The judge default lives in exactly one place, run_rl.sh. Marking the knobs for
# export here (without a default) is what keeps this wrapper from silently judging
# with a different model than the config declares.
export JUDGE JUDGES COVERAGE_FLOOR="${COVERAGE_FLOOR:-0.10}"
export SEARCH_URL="${SEARCH_URL:?set SEARCH_URL (search must never be off)}"
if [[ "${SUPERVISED:-1}" == "1" ]]; then
  [[ -e "$RUN_DIR/ckpt" ]] && { echo "FATAL RUN_DIR already used: $RUN_DIR (fresh run dirs only)"; exit 1; }
  export SUPERVISED=0
  # Live per-step monitor: behaviour (asks / workup / gates / forfeits / abstention /
  # mismatch / coverage), credit (A, A^E, A^S on legal vs forfeit rows, split by phase)
  # and trainer metrics, one block per closed step -> $RUN_DIR/live_monitor.log and
  # $RUN_DIR/monitor_steps.jsonl. LIVE_MONITOR=0 to skip.
  if [[ "${LIVE_MONITOR:-1}" == "1" ]]; then
    mkdir -p "$RUN_DIR"
    nohup python3 "$HERE/live_monitor.py" --run-dir "$RUN_DIR" --interval "${MONITOR_INTERVAL:-60}"       ${FORK_DIR:+--fork "$FORK_DIR"} > "$RUN_DIR/live_monitor.log" 2>&1 &
    echo "live monitor pid $! -> $RUN_DIR/live_monitor.log"
  fi
  exec python3 "$HERE/full_run_supervisor.py" --run-dir "$RUN_DIR" --launcher "$HERE/run_full256.sh" \
    --val-pool "$VAL_POOL" --val-pool-b "$VAL_POOL_B" --test-freq "$TEST_FREQ" --plateau-from "$PLATEAU_FROM" \
    --patience "$PATIENCE" --max-steps "$TOTAL_STEPS" --lr "$LR" --kl-warn "$KL_WARN" \
    --ppo-kl-hard "$PPO_KL_HARD" \
    --clipfrac-hard "$CLIPFRAC_HARD" --max-collapses "$MAX_COLLAPSES" --entropy-min "$ENTROPY_MIN" \
    --forfeit-max "$FORFEIT_MAX" --abstain-max "$ABSTAIN_MAX" --box-usd-per-h "$BOX_USD_PER_H" --max-usd "$MAX_USD" \
    --workup-share-warn-rel "$WORKUP_SHARE_WARN_REL" --workup-share-collapse-rel "$WORKUP_SHARE_COLLAPSE_REL" \
    --workup-share-abs-min "$WORKUP_SHARE_ABS_MIN" --workup-share-patience "$WORKUP_SHARE_PATIENCE" \
    --max-keep "$MAX_KEEP" --sft-ckpt "$SFT_CKPT" --metric "$METRIC"
fi
if [[ -e "$RUN_DIR/ckpt" && "${ALLOW_USED_RUN_DIR:-0}" != "1" ]]; then echo "FATAL RUN_DIR already used: $RUN_DIR"; exit 1; fi
exec bash "$HERE/run_rl.sh"
