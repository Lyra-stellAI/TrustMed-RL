#!/usr/bin/env bash
# Box 51290019 (2x H100 SXM, 300 GB disk, ~50 GB free): gate-only replay of every local arm against donor bank v4,
# one model at a time, weights removed after each arm. Run on the box:
#
#   nohup bash /workspace/gate_replay/TrustMed-RL/Eval/code/baselines/cluster/h100_gate_replay_plan.sh > /workspace/gate_replay/plan.log 2>&1 &
#
# Order: models already on disk first (seed3 s256 ckpt, HealthGPT cache), then the 8B RL / SFT arms (16 GB each, step dir
# prefetched into the matrix local_path like box_prefetch_ckpt.sh does), then the 32B set (65 GB each, tp 2), then the 7B /
# 2B arms. llava-med-v1.5-7b-pad has no weight source in any matrix and is skipped.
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

field() { "$PY" - "$1" "$MATRIX" "$2" <<'EOF'
import json, sys
mx = json.load(open(sys.argv[2], encoding="utf-8")); arms = mx["arms"] if isinstance(mx, dict) and "arms" in mx else mx
a = next(x for x in arms if x["arm_id"] == sys.argv[1]); v = a
for k in sys.argv[3].split("."):
    v = (v or {}).get(k) if isinstance(v, dict) else None
print("" if v is None else v)
EOF
}
prefetch_step() {   # RL arm: <repo>/global_step_N -> local_path (the repo root holds no weights)
  local ARM=$1 REPO LP STEP PARENT
  REPO=$(field "$ARM" hf_repo); LP=$(field "$ARM" local_path)
  [ -z "$LP" ] && return 0
  if [ -f "$LP/config.json" ] && [ "$(ls "$LP"/*.safetensors 2>/dev/null | wc -l)" -ge 1 ]; then log "$ARM: $LP present"; return 0; fi
  STEP=$(basename "$LP"); PARENT=$(dirname "$LP"); mkdir -p "$PARENT"
  log "$ARM: prefetch $REPO/$STEP -> $PARENT"
  "$PY" - "$REPO" "$STEP" "$PARENT" "$LP" <<'EOF'
import os, sys
from huggingface_hub import snapshot_download
repo, step, parent, lp = sys.argv[1:5]
p = snapshot_download(repo, allow_patterns=[f"{step}/*"], local_dir=parent, max_workers=16)
if not os.path.isfile(os.path.join(lp, "config.json")):
    # the repo keeps its weights at the root (Lyra-stellAI/TrustMed-RL-Qwen3-VL-8B): pull the whole repo into local_path
    p = snapshot_download(repo, local_dir=lp, max_workers=16)
print("DL DONE", p, flush=True)
EOF
  [ -f "$LP/config.json" ] || { log "$ARM: no config.json under $LP after download"; return 1; }
}
replay_arm() {
  local ARM=$1 PASSES=$2
  log "=== $ARM passes $PASSES (free: $(df -h /workspace | tail -1 | awk '{print $4}'))"
  prefetch_step "$ARM" || { log "$ARM: prefetch FAILED"; return 1; }
  ARMS="$ARM" PASSES="$PASSES" bash "$RUN" || log "$ARM: replay FAILED (continuing)"
  local LP; LP=$(field "$ARM" local_path)
  if [ -n "$LP" ] && [ -d "$LP" ] && [ "${KEEP_CKPTS:-0}" != 1 ]; then rm -rf "$LP"; log "$ARM: removed $LP"; fi
}

# 1. already on disk
replay_arm qwen3-vl-8b-gigpo-seed3-v7-s256 0
replay_arm healthgpt-pro-27b 0,1,2
# 2. 8B RL arms (16 GB each)
for A in qwen3-vl-8b-gigpo-seed2-v7-s256 qwen3-vl-8b-gigpo-seed1-v7-s240 qwen3-vl-8b-gigpo-seed3-v7-s220 \
         qwen3-vl-8b-grpo-seed1-v7-s256 qwen3-vl-8b-grpo-seed2-v7-s256 qwen3-vl-8b-grpo-seed3-v7-s256 \
         qwen3-vl-8b-gigpo-seed2-v7-b-uniform-s256; do replay_arm "$A" 0,1,2; done
# 3. SFT + base 8B / 2B
for A in qwen3-vl-8b-sft-seed1 qwen3-vl-8b-sft-seed2 qwen3-vl-8b-sft-seed3 qwen3-vl-8b-instruct qwen3-vl-2b-instruct qwen3-vl-2b-sft-seed1; do
  replay_arm "$A" 0,1,2; done
# 4. 7B arms
for A in huatuogpt-vision-7b-qwen2.5vl medvlthinker-7b-rl-m23k; do replay_arm "$A" 0,1,2; done
# 5. 32B / 27B arms (pass 1 only in the table)
for A in qwen3-vl-32b-instruct lingshu-32b medvlthinker-32b-rl-m23k qoq-med-vl-32b medgemma-27b-it hulu-med-32b; do replay_arm "$A" 1; done
"$PY" "$CODE/Eval/code/baselines/replay_gate_summary.py" --root "$OUT_ROOT" | tail -45
log "PLAN DONE"
