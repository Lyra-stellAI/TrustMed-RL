#!/usr/bin/env bash
# =============================================================================
# Hulu-Med's own vLLM (the authors' fork) in its own venv -- the one arm stock vLLM cannot serve.
# =============================================================================
# ZJU-AI4H/Hulu-Med-32B is architecture `HulumedQwen2ForCausalLM` (Qwen2.5-32B decoder + the authors' patch-based
# vision encoder, trust_remote_code). vllm-project/vllm has no implementation; the authors publish a fork
# (github.com/jiangsongtao/vllm, snapshot of 2025-11-27, torch 2.9 / flashinfer 0.5.2) that registers
# `hulumed_qwen2` / `hulumed_qwen3`. It cannot share the 0.27.1 venv (different torch), so it gets its own:
#
#   bash install_hulu_venv.sh                # -> $WORKSPACE/vllm-hulu ; run_arms.sh uses it for hulu-med-32b only
#   HULU_VENV=/path bash install_hulu_venv.sh
#
# VLLM_USE_PRECOMPILED=1 downloads the matching prebuilt CUDA kernels instead of compiling (~10 min vs hours);
# if the wheel for the fork's base commit is gone, drop the variable and let it build (needs nvcc, ~1-2 h).
# Verify: the last line prints the registered architectures and must contain HulumedQwen2ForCausalLM.
# STATUS 2026-09-12: written from the fork's README + registry; not yet exercised on a box (the rented boxes were
# stopped before this step). First run: SMOKE=3 ARMS=hulu-med-32b bash run_arms.sh.
# =============================================================================
set -euo pipefail
WORKSPACE="${WORKSPACE:-/workspace}"
HULU_VENV="${HULU_VENV:-$WORKSPACE/vllm-hulu}"
PY="${PY:-python3}"
FORK="${FORK:-git+https://github.com/jiangsongtao/vllm.git}"
if [ ! -x "$HULU_VENV/bin/python" ]; then
  "$PY" -m venv "$HULU_VENV"
  "$HULU_VENV/bin/pip" install -q --upgrade pip
fi
export VLLM_USE_PRECOMPILED="${VLLM_USE_PRECOMPILED:-1}"
"$HULU_VENV/bin/pip" install "$FORK"
"$HULU_VENV/bin/pip" install -q decord imageio ffmpeg hf_transfer "huggingface_hub<1.0" openai   # ffmpeg: the modeling file imports it (measured 2026-09-12)
"$HULU_VENV/bin/python" - <<'PYEOF'
import vllm, torch
from vllm.model_executor.models.registry import ModelRegistry
archs = ModelRegistry.get_supported_archs()
print("vllm", vllm.__version__, "torch", torch.__version__, "cuda", torch.cuda.is_available())
print("hulumed registered:", [a for a in archs if "ulumed" in a])
assert any("Hulumed" in a for a in archs), "the fork did not register HulumedQwen2ForCausalLM"
PYEOF
echo "OK: $HULU_VENV"
