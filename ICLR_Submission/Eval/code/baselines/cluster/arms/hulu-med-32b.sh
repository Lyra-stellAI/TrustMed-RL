#!/usr/bin/env bash
# hulu-med-32b -- Hulu-Med-32B, custom architecture: needs the authors' vLLM fork venv (install_hulu_venv.sh) -- this script builds it if missing
# HF repo: ZJU-AI4H/Hulu-Med-32B
#
# One command for this model on one GPU node laid out by cluster/setup_node.sh:
#   bash hulu-med-32b.sh                 # passes 0,1,2 (2,500 clean + 375 mismatch episodes each), GPUs 0,1
#   SMOKE=3 bash hulu-med-32b.sh         # dress rehearsal: 3 cases per segment (~15-25 min)
#   PASSES=0 GPUS=2,3 bash hulu-med-32b.sh
# Everything else (serve from model_matrix.json, /health, smoke probes, endpoint record, resume-safe run_arm.py,
# stop) is run_arms.sh with ARMS pinned to this model. Keys: $WORKSPACE/.baseline_env. Outputs:
# Eval/runs/baselines/hulu-med-32b/pass<s>/<segment>/. Judge afterwards with cluster/judge_and_score.sh.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export WORKSPACE="${WORKSPACE:-/workspace}"
export HULU_VENV="${HULU_VENV:-$WORKSPACE/vllm-hulu}"

# the authors' vLLM fork in its own venv (stock vLLM has no HulumedQwen2ForCausalLM)
[ -x "$HULU_VENV/bin/vllm" ] || bash "$HERE/../install_hulu_venv.sh"
export ARMS="hulu-med-32b"
exec bash "$HERE/../run_arms.sh" "$@"
