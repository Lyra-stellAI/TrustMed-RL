#!/usr/bin/env bash
# Box 51290019: gate-only replay against donor bank v4 for the three GRPO arms (Amber 2026-09-23 20:48 EDT "grpo也要跑"),
# passes 0,1,2 each. Same mechanics as h100_gate_replay_gigpo3.sh.
#   setsid nohup bash h100_gate_replay_grpo3.sh > /workspace/gate_replay/plan.log 2>&1 < /dev/null &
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

prefetch() {   # <repo> <local_path>: the step dir of an RL repo
  "$PY" - "$1" "$2" <<'PY'
import os, sys
from huggingface_hub import snapshot_download
repo, lp = sys.argv[1], sys.argv[2]
step, parent = os.path.basename(lp), os.path.dirname(lp)
if not os.path.isfile(os.path.join(lp, "config.json")):
    snapshot_download(repo, allow_patterns=[f"{step}/*"], local_dir=parent, max_workers=16)
if not os.path.isfile(os.path.join(lp, "config.json")):
    snapshot_download(repo, local_dir=lp, max_workers=16)
print("ckpt ready:", os.path.isfile(os.path.join(lp, "config.json")), lp, flush=True)
PY
}

replay_arm() {   # <arm_id> <hf_repo> <local_path>
  local ARM=$1 REPO=$2 LP=$3
  log "=== $ARM passes 0,1,2 (free: $(df -h /workspace | tail -1 | awk '{print $4}'))"
  prefetch "$REPO" "$LP" || { log "$ARM: prefetch FAILED"; return 1; }
  [ -f "$LP/config.json" ] || { log "$ARM: no config.json under $LP"; return 1; }
  ARMS="$ARM" PASSES="0,1,2" bash "$RUN" || log "$ARM: replay FAILED (continuing)"
  rm -rf "$LP"; log "$ARM: removed $LP"
}

replay_arm qwen3-vl-8b-grpo-seed1-v7-s256 andyjoecn/TrustMed-RL-grpo-seed1-v7-Qwen3VL-8B /workspace/ckpts/grpo_seed1_v7/global_step_256
replay_arm qwen3-vl-8b-grpo-seed2-v7-s256 andyjoecn/TrustMed-RL-grpo-seed2-v7-Qwen3VL-8B /workspace/ckpts/grpo_seed2_v7/global_step_256
replay_arm qwen3-vl-8b-grpo-seed3-v7-s256 andyjoecn/TrustMed-RL-grpo-seed3-v7-Qwen3VL-8B /workspace/ckpts/grpo_seed3_v7/global_step_256
# SFT arms (Amber 20:49 EDT "sft也要replay"): root-weight public repos, served straight from the HF cache and removed after
for ARM in qwen3-vl-8b-sft-seed1 qwen3-vl-8b-sft-seed2 qwen3-vl-8b-sft-seed3; do
  log "=== $ARM passes 0,1,2 (free: $(df -h /workspace | tail -1 | awk '{print $4}'))"
  ARMS="$ARM" PASSES="0,1,2" bash "$RUN" || log "$ARM: replay FAILED (continuing)"
done
"$PY" "$CODE/Eval/code/baselines/replay_gate_summary.py" --root "$OUT_ROOT" | tail -40
log "PLAN DONE"
log "ALL DONE"
