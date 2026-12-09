#!/usr/bin/env bash
# Box 52489306 (2x H100 SXM, Amber 2026-09-24 17:53 EDT "rent 51293645"): the two arms the earlier boxes did not finish --
# HealthGPT-Pro-27B (vLLM never came up on 51290019) with passes 0,1,2 on both segments, and MedVLThinker-7B mm_anatomy only
# (its modality passes are done; the anatomy run crashed on a U+2029 before the newline-only fix).
#   setsid nohup bash h100_gate_replay_fill.sh > /workspace/gate_replay/plan.log 2>&1 < /dev/null &
set -uo pipefail
WS=/workspace/gate_replay
CODE=$WS/TrustMed-RL
export HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=1
set -a; . /workspace/.baseline_env; set +a
export PY=/workspace/vllm027/bin/python VENV=/workspace/vllm027 HULU_VENV=/workspace/vllm-hulu
export RUNS=$CODE/Eval/runs/baselines_v2bank OUT_ROOT=$CODE/Eval/runs/baselines_v4bank
export MATRIX=$WS/model_matrix_v4replay_box.json BANK_DIR=$RUNS/corruption/integrity_gate_v4
export FROZEN=$CODE/Eval/runs/baselines/frozen_inputs PANEL_DIR=/workspace/images
export PORT=18000 GPUS=0,1 WORKERS=${WORKERS:-48} REMOVE_AFTER=1
RUN=$CODE/Eval/code/baselines/cluster/run_gate_replay_v4.sh
log() { echo "[plan $(date -u +%FT%TZ)] $*"; }
log "free: $(df -h /workspace | tail -1 | awk '{print $4}')"
log "=== healthgpt-pro-27b passes 0,1,2"
ARMS=healthgpt-pro-27b PASSES=0,1,2 SEGMENTS=mm_modality,mm_anatomy bash "$RUN" || log "healthgpt-pro-27b: replay FAILED (continuing)"
log "=== medvlthinker-7b-rl-m23k passes 0,1,2 mm_anatomy"
ARMS=medvlthinker-7b-rl-m23k PASSES=0,1,2 SEGMENTS=mm_anatomy bash "$RUN" || log "medvlthinker-7b-rl-m23k: replay FAILED (continuing)"
"$PY" "$CODE/Eval/code/baselines/replay_gate_summary.py" --root "$OUT_ROOT" | tail -20
log "PLAN DONE"
log "ALL DONE"
