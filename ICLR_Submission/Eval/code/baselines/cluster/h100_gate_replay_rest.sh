#!/usr/bin/env bash
# Box 51290019: gate-only replay against donor bank v4 for the remaining table arms (Amber 2026-09-23 23:06 EDT
# "先replay一下别的模型。去掉hulu"): small arms first (3 passes), then the 27-32B arms (pass 1 only, as in the table).
# HealthGPT (3 passes) and the GPT arms are already done; hulu-med-32b dropped; llava-med-v1.5-7b-pad has no weights.
#   setsid nohup bash h100_gate_replay_rest.sh > /workspace/gate_replay/plan.log 2>&1 < /dev/null &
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

# disk hygiene: nothing from earlier arms may stay in the HF cache (one 32B model needs ~65 GB)
for d in /workspace/hf/hub/models--lintw--HealthGPT-Pro-27B /workspace/hf/hub/models--andyjoecn--* /workspace/ckpts/*/global_step_*; do
  [ -e "$d" ] && { rm -rf "$d"; log "removed $d"; }
done
log "free: $(df -h /workspace | tail -1 | awk '{print $4}')"

replay() {   # <arm_id> <passes>
  log "=== $1 passes $2 (free: $(df -h /workspace | tail -1 | awk '{print $4}'))"
  ARMS="$1" PASSES="$2" bash "$RUN" || log "$1: replay FAILED (continuing)"
}
for A in qwen3-vl-8b-instruct qwen3-vl-2b-instruct qwen3-vl-2b-sft-seed1 huatuogpt-vision-7b-qwen2.5vl medvlthinker-7b-rl-m23k; do
  replay "$A" 0,1,2
done
for A in qwen3-vl-32b-instruct lingshu-32b medvlthinker-32b-rl-m23k qoq-med-vl-32b medgemma-27b-it; do
  replay "$A" 1
done
"$PY" "$CODE/Eval/code/baselines/replay_gate_summary.py" --root "$OUT_ROOT" | tail -50
log "PLAN DONE"
log "ALL DONE"
