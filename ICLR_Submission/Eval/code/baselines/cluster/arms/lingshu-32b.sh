#!/usr/bin/env bash
# lingshu-32b -- Lingshu-32B, Qwen2.5-VL-32B based medical generalist
# HF repo: lingshu-medical-mllm/Lingshu-32B
#
# One command for this model on one GPU node laid out by cluster/setup_node.sh:
#   bash lingshu-32b.sh                 # passes 0,1,2 (2,500 clean + 375 mismatch episodes each), GPUs 0,1
#   SMOKE=3 bash lingshu-32b.sh         # dress rehearsal: 3 cases per segment (~15-25 min)
#   PASSES=0 GPUS=2,3 bash lingshu-32b.sh
# Everything else (serve from model_matrix.json, /health, smoke probes, endpoint record, resume-safe run_arm.py,
# stop) is run_arms.sh with ARMS pinned to this model. Keys: $WORKSPACE/.baseline_env. Outputs:
# Eval/runs/baselines/lingshu-32b/pass<s>/<segment>/. Judge afterwards with cluster/judge_and_score.sh.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export WORKSPACE="${WORKSPACE:-/workspace}"
export HULU_VENV="${HULU_VENV:-$WORKSPACE/vllm-hulu}"
export ARMS="lingshu-32b"
exec bash "$HERE/../run_arms.sh" "$@"
