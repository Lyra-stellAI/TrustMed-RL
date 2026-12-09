#!/usr/bin/env bash
# qwen3-vl-8b-gigpo-seed2-v7-s256 — made by make_box_scripts.py from runs/ablation_nocov_nopb/scripts/serve_nocov.sh (same serve line)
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
export CUDA_VISIBLE_DEVICES="0"
exec vllm serve /workspace/ckpts/gigpo_seed2_v7_cov/global_step_256 --served-model-name qwen3-vl-8b-gigpo-seed2-v7-s256 --host 0.0.0.0 --port 8000 --api-key $VLLM_API_KEY --dtype bfloat16 --tensor-parallel-size 1 --max-model-len 32768 --max-num-seqs 256 --gpu-memory-utilization 0.92 --seed 0 --enable-prefix-caching --limit-mm-per-prompt '{"image":8}' --mm-processor-kwargs '{"max_pixels":1003520}' --max-num-batched-tokens 32768 > vllm_qwen3-vl-8b-gigpo-seed2-v7-s256.log 2>&1
