#!/usr/bin/env bash
# Box 51290019 (2026-09-24 23:3x UTC): HealthGPT-Pro-27B tp2, legacy 20-turn passes 1+2 on MedQA + NEJM.
# Root cause of the three earlier tp2 failures ("NCCL error: unhandled cuda error"): NCCL 2.29 tries NVLink SHARP
# multicast and gets "CUDA error 401 'the operation cannot be performed in the present state'" in this container
# (nccl_smoke.log, transport/nvls.cc:287). NCCL_NVLS_ENABLE=0 turns that off.
set -uo pipefail
export HF_HOME=/workspace/hf NCCL_NVLS_ENABLE=0 NCCL_DEBUG=WARN WORKERS=160
cd /workspace/upload
echo "[$(date +%T)] HealthGPT tp2 with NCCL_NVLS_ENABLE=0"
OOD_OUT=/workspace/runs_ood_legacy bash run_arms2.sh big healthgpt-pro-27b lintw/HealthGPT-Pro-27B 3 1 1 \
  --default-chat-template-kwargs '{"enable_thinking": false}' --max-num-batched-tokens 16384 --max-num-seqs 192
echo "[$(date +%T)] HEALTHGPT2_DONE"
