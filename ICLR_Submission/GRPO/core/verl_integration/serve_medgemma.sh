#!/usr/bin/env bash
# MedGemma-27B for the judge-in-the-loop panel (docs/judge-in-the-loop-v1.plan.md).
# One OpenAI-compatible vLLM endpoint, served under the SAME model name the
# panel requests (panel_judge.PANEL["medgemma-27b"]["model"]) -- the eval
# harness 404'd for weeks on "MedGemma-27B" vs the served id, so the name is
# pinned here and checked by the env preflight.
#
#   bash serve_medgemma.sh            # foreground; Ctrl-C stops it
#   MEDGEMMA_PORT=8001 bash serve_medgemma.sh
#
# Temperature is pinned at serve time (the panel's OpenAI-compatible call does
# not send one for the local judge); max_model_len covers the rubric + a long
# answer + the JSON reply with room to spare.
set -euo pipefail

MODEL="${MEDGEMMA_MODEL:-google/medgemma-27b-text-it}"
PORT="${MEDGEMMA_PORT:-8001}"
GPU_UTIL="${MEDGEMMA_GPU_UTIL:-0.90}"
MAX_LEN="${MEDGEMMA_MAX_LEN:-4096}"
DTYPE="${MEDGEMMA_DTYPE:-bfloat16}"          # 27B bf16 needs ~54 GB; set
                                            # MEDGEMMA_QUANT=bitsandbytes on a 5090
EXTRA=()
if [[ -n "${MEDGEMMA_QUANT:-}" ]]; then EXTRA+=(--quantization "$MEDGEMMA_QUANT"); fi

exec vllm serve "$MODEL" \
  --served-model-name "$MODEL" \
  --port "$PORT" \
  --dtype "$DTYPE" \
  --max-model-len "$MAX_LEN" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --override-generation-config '{"temperature": 0.0}' \
  "${EXTRA[@]}"
