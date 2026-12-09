#!/usr/bin/env bash
# medvlthinker-32b-rl-m23k -- MedVLThinker-32B (RLVR on Med23k), Qwen2.5-VL-32B based
# HF repo: UCSC-VLAA/MedVLThinker-32B-RL_m23k
#
# One command for this model on one GPU node laid out by cluster/setup_node.sh:
#   bash medvlthinker-32b-rl-m23k.sh                 # passes 0,1,2 (2,500 clean + 375 mismatch episodes each), GPUs 0,1
#   SMOKE=3 bash medvlthinker-32b-rl-m23k.sh         # dress rehearsal: 3 cases per segment (~15-25 min)
#   PASSES=0 GPUS=2,3 bash medvlthinker-32b-rl-m23k.sh
# Everything else (serve from model_matrix.json, /health, smoke probes, endpoint record, resume-safe run_arm.py,
# stop) is run_arms.sh with ARMS pinned to this model. Keys: $WORKSPACE/.baseline_env. Outputs:
# Eval/runs/baselines/medvlthinker-32b-rl-m23k/pass<s>/<segment>/. Judge afterwards with cluster/judge_and_score.sh.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export WORKSPACE="${WORKSPACE:-/workspace}"
export HULU_VENV="${HULU_VENV:-$WORKSPACE/vllm-hulu}"
export ARMS="medvlthinker-32b-rl-m23k"
exec bash "$HERE/../run_arms.sh" "$@"
