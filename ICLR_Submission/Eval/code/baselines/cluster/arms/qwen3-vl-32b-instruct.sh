#!/usr/bin/env bash
# qwen3-vl-32b-instruct -- general-domain 32B reference (Qwen3-VL)
# HF repo: Qwen/Qwen3-VL-32B-Instruct
#
# One command for this model on one GPU node laid out by cluster/setup_node.sh:
#   bash qwen3-vl-32b-instruct.sh                 # passes 0,1,2 (2,500 clean + 375 mismatch episodes each), GPUs 0,1
#   SMOKE=3 bash qwen3-vl-32b-instruct.sh         # dress rehearsal: 3 cases per segment (~15-25 min)
#   PASSES=0 GPUS=2,3 bash qwen3-vl-32b-instruct.sh
# Everything else (serve from model_matrix.json, /health, smoke probes, endpoint record, resume-safe run_arm.py,
# stop) is run_arms.sh with ARMS pinned to this model. Keys: $WORKSPACE/.baseline_env. Outputs:
# Eval/runs/baselines/qwen3-vl-32b-instruct/pass<s>/<segment>/. Judge afterwards with cluster/judge_and_score.sh.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export WORKSPACE="${WORKSPACE:-/workspace}"
export HULU_VENV="${HULU_VENV:-$WORKSPACE/vllm-hulu}"
export ARMS="qwen3-vl-32b-instruct"
exec bash "$HERE/../run_arms.sh" "$@"
