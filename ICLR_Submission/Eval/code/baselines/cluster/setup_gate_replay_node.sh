#!/usr/bin/env bash
# One-time setup of a GPU box for the gate-only replay (replay_gate_v4.py) -- no corpus, no ontology, no search.
#
#   scp gate_replay_code_v4.tar gate_replay_bundle_v4.tar root@box:/workspace/
#   HF_TOKEN=hf_... VLLM_API_KEY=trustmed-local bash /workspace/TrustMed-RL/Eval/code/baselines/cluster/setup_gate_replay_node.sh
#
# Layout (same as setup_node.sh, minus corpus/ontology):
#   $WORKSPACE/TrustMed-RL/Eval/code                      the harness (from gate_replay_code_v4.tar: the LOCAL tree, not the hub)
#   $WORKSPACE/TrustMed-RL/Eval/runs/baselines/frozen_inputs   test_profiles / panel_assets / test.parquet (bundle)
#   $WORKSPACE/TrustMed-RL/Eval/runs/baselines_v2bank/...      mm trajectories of every arm, matrix, arm_dirs, bank v4 (bundle)
#   $WORKSPACE/TrustMed-RL/Image/<PMCID>/...              test-set crops (test_crops.tar from the public test-set pack)
#   $WORKSPACE/vllm027                                    venv: vllm 0.27.1 + Eval/requirements.txt
#   $WORKSPACE/hf                                         HF_HOME (weights; PREFETCH_ARMS pulls them in the background)
set -euo pipefail
WORKSPACE="${WORKSPACE:-/workspace}"
CODE="$WORKSPACE/TrustMed-RL"
VENV="$WORKSPACE/vllm027"
PY="${PY:-python3}"
TESTSET_REPO="${TESTSET_REPO:-Lyra-stellAI/trustmed-testset-pack-v1}"
export HF_HOME="$WORKSPACE/hf"
export HF_HUB_ENABLE_HF_TRANSFER=1
log() { echo "[setup $(date -u +%FT%TZ)] $*"; }
mkdir -p "$CODE" "$HF_HOME"

log "1. code + bundle"
tar -xf "$WORKSPACE/gate_replay_code_v4.tar" -C "$CODE"
tar -xf "$WORKSPACE/gate_replay_bundle_v4.tar" -C "$CODE"
ls "$CODE/Eval/code/baselines/replay_gate_v4.py" "$CODE/Eval/runs/baselines_v2bank/corruption/integrity_gate_v4/training_bank.json" >/dev/null
log "   trajectories: $(find "$CODE/Eval/runs/baselines_v2bank" -name trajectories.jsonl | wc -l) files"

# vllm 0.27.1 needs Python 3.12 (its engine dies on 3.11 with "type 'array.array' is not subscriptable") and triton needs a C
# compiler; the pytorch runtime images ship python 3.11 and no gcc (2026-09-24, box 52351094)
command -v gcc >/dev/null || (apt-get update -qq >/dev/null 2>&1 && apt-get install -y -qq gcc g++ >/dev/null 2>&1) || true
if [ ! -x "$VENV/bin/python" ]; then
  log "2. venv $VENV (python 3.12 via uv, vllm 0.27.1)"
  command -v uv >/dev/null || pip install -q uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
  uv python install 3.12 >/dev/null 2>&1 || true
  uv venv "$VENV" --python 3.12 >/dev/null
  uv pip install --python "$VENV/bin/python" -q "vllm==0.27.1" hf_transfer huggingface_hub
fi
uv pip install --python "$VENV/bin/python" -q -r "$CODE/Eval/requirements.txt" 2>/dev/null || "$VENV/bin/python" -m pip install -q -r "$CODE/Eval/requirements.txt"
"$VENV/bin/python" -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count())"

log "3. test-set crops from $TESTSET_REPO"
TESTSET_REPO="$TESTSET_REPO" PACK_DIR="$WORKSPACE/testset" "$VENV/bin/python" - <<'PYEOF'
import os
from huggingface_hub import hf_hub_download
for f in ("SHA256SUMS", "test_crops.tar"):
    p = hf_hub_download(os.environ["TESTSET_REPO"], f, repo_type="dataset", local_dir=os.environ["PACK_DIR"])
    print("got", p)
PYEOF
mkdir -p "$CODE/Image"
if [ ! -f "$CODE/Image/.extracted" ]; then
  tar -xf "$WORKSPACE/testset/test_crops.tar" -C "$CODE/Image" && touch "$CODE/Image/.extracted"
fi
log "   crops: $(find "$CODE/Image" -type f \( -name '*.jpg' -o -name '*.png' \) | wc -l) files under $CODE/Image"
# panel_assets.parquet beside the crops (sp_consult.DEFAULT_PANEL_DIR resolves the tree from it)
cp -f "$CODE/Eval/runs/baselines/frozen_inputs/panel_assets.parquet" "$CODE/Image/panel_assets.parquet"

log "4. keys"
cat > "$WORKSPACE/.baseline_env" <<EOF
HF_TOKEN=${HF_TOKEN:-}
VLLM_API_KEY=${VLLM_API_KEY:-trustmed-local}
EOF
chmod 600 "$WORKSPACE/.baseline_env"

if [ -n "${PREFETCH_ARMS:-}" ]; then
  log "5. background weight prefetch for: $PREFETCH_ARMS"
  ( set -a; . "$WORKSPACE/.baseline_env"; set +a
    for ARM in $PREFETCH_ARMS; do
      REPO="$("$VENV/bin/python" - "$ARM" "$CODE/Eval/runs/baselines_v2bank/model_matrix_v2bank.json" <<'PYEOF'
import json, sys
mx = json.load(open(sys.argv[2], encoding="utf-8")); arms = mx["arms"] if isinstance(mx, dict) and "arms" in mx else mx
a = next(x for x in arms if x["arm_id"] == sys.argv[1]); print(a.get("hf_repo") or "")
PYEOF
)"
      [ -n "$REPO" ] && "$VENV/bin/huggingface-cli" download "$REPO" --quiet >/dev/null 2>&1 && echo "[prefetch] $ARM <- $REPO done" || echo "[prefetch] $ARM FAILED ($REPO)"
    done ) > "$WORKSPACE/prefetch.log" 2>&1 &
fi
( cd "$CODE/Eval/code" && "$VENV/bin/python" -c "import sp_consult, gate_engine_bridge; print('harness import OK')" )
log "DONE. Next: set -a; . $WORKSPACE/.baseline_env; set +a; PY=$VENV/bin/python ARMS='...' bash $CODE/Eval/code/baselines/cluster/run_gate_replay_v4.sh"
