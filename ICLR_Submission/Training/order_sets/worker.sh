#!/usr/bin/env bash
set -uo pipefail
cd /workspace/order_sets || exit 1
export HF_HOME=/workspace/order_sets/hf
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DOWNLOAD_TIMEOUT=180
export TOKENIZERS_PARALLELISM=false
mkdir -p models
python -m pip install -q --disable-pip-version-check 'transformers==5.4.0' 'accelerate>=1.10,<2' >install.log 2>&1 || { tail -12 install.log; exit 2; }
python -u -c 'import torch,transformers; print(torch.__version__,torch.cuda.get_device_name(),transformers.__version__); assert torch.cuda.is_available()' || exit 3
for arm in "$@"; do
  echo "Starting $arm"
  baseline_args=()
  if [ -f "baseline/$arm.pt" ]; then baseline_args=(--baseline-checkpoint "baseline/$arm.pt"); fi
  if [ -f data/tool_catalog.json ]; then
    python -u tool_selector.py fit --arm "$arm" --data data --out models >"$arm.log" 2>&1
  else
    python -u experiment.py fit --arm "$arm" --data data --out models "${baseline_args[@]}" >"$arm.log" 2>&1
  fi
  rc=$?
  echo "$arm $rc" >> statuses
  if [ "$rc" -ne 0 ]; then tail -14 "$arm.log"; fi
done
