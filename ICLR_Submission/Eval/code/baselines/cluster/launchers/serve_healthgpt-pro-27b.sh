#!/usr/bin/env bash
# healthgpt-pro-27b: lintw/HealthGPT-Pro-27B
# Rendered by `serve.py render --arm healthgpt-pro-27b --gpus 0,1 --venv /workspace/vllm027 --hf-home /workspace/hf`
# (2026-09-12, the layout of cluster/setup_node.sh). A reference copy: run_arms.sh re-renders from the
# matrix at run time, so edit model_matrix.json, not this file. Runs from /workspace with
# VLLM_API_KEY exported (`set -a; . /workspace/.baseline_env; set +a`).
# healthgpt-pro-27b — rendered by baselines/serve.py; edit the matrix, not this file
set -euo pipefail
: "${VLLM_API_KEY:?export VLLM_API_KEY first (same value the host keeps in its .env)}"
export HF_HOME="${HF_HOME:-/workspace/hf}"
export HF_HUB_ENABLE_HF_TRANSFER=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export PATH="/workspace/vllm027/bin:$PATH"
if [ -z "${CUDA_HOME:-}" ] && [ ! -d /usr/local/cuda ]; then
  CUDA_HOME=$( (ls -d /workspace/vllm027/lib/python3*/site-packages/nvidia/cu13 /workspace/vllm027/lib/python3*/site-packages/nvidia/cu12 /workspace/vllm027/lib/python3*/site-packages/nvidia/cuda_nvcc 2>/dev/null || true) | head -1)
  if [ -n "$CUDA_HOME" ]; then export CUDA_HOME; export PATH="$CUDA_HOME/bin:$PATH"; fi
fi
export CUDA_VISIBLE_DEVICES="0,1"
exec vllm serve lintw/HealthGPT-Pro-27B --served-model-name healthgpt-pro-27b --host 0.0.0.0 --port 8000 --api-key $VLLM_API_KEY --dtype bfloat16 --tensor-parallel-size 2 --max-model-len 32768 --max-num-seqs 96 --gpu-memory-utilization 0.92 --seed 0 --enable-prefix-caching --limit-mm-per-prompt '{"image":8}' --mm-processor-kwargs '{"max_pixels":1003520}' --default-chat-template-kwargs '{"enable_thinking":false}' --max-num-batched-tokens 16384 > vllm_healthgpt-pro-27b.log 2>&1
