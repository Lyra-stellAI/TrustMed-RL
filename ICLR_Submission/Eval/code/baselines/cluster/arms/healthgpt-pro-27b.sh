#!/usr/bin/env bash
# healthgpt-pro-27b -- HealthGPT-Pro-27B (Qwen3.6-27B based); served with enable_thinking=false
# HF repo: lintw/HealthGPT-Pro-27B
#
# One command for this model on one GPU node laid out by cluster/setup_node.sh:
#   bash healthgpt-pro-27b.sh                 # passes 0,1,2 (2,500 clean + 375 mismatch episodes each), GPUs 0,1
#   SMOKE=3 bash healthgpt-pro-27b.sh         # dress rehearsal: 3 cases per segment (~15-25 min)
#   PASSES=0 GPUS=2,3 bash healthgpt-pro-27b.sh
# Everything else (serve from model_matrix.json, /health, smoke probes, endpoint record, resume-safe run_arm.py,
# stop) is run_arms.sh with ARMS pinned to this model. Keys: $WORKSPACE/.baseline_env. Outputs:
# Eval/runs/baselines/healthgpt-pro-27b/pass<s>/<segment>/. Judge afterwards with cluster/judge_and_score.sh.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export WORKSPACE="${WORKSPACE:-/workspace}"
export HULU_VENV="${HULU_VENV:-$WORKSPACE/vllm-hulu}"
export ARMS="healthgpt-pro-27b"
exec bash "$HERE/../run_arms.sh" "$@"
