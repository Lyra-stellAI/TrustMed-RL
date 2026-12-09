#!/usr/bin/env bash
# =============================================================================
# One-time setup of a GPU node for the test-set baseline arms (Eval/code/baselines).
# =============================================================================
# Lays the node out exactly like the submission tree, so every harness default resolves with no flags:
#
#   $WORKSPACE/TrustMed-RL/                 git clone of the hub (sparse: GRPO + Eval)
#       Eval/code/                          the harness (run_arm.py, serve.py, judge_pairs.py, ...)
#       Eval/runs/baselines/frozen_inputs/  panel_assets.parquet (+ shas)      <- test-set pack
#       Eval/runs/baselines/mismatch_manifest.json                             <- test-set pack
#       split/test.parquet, test_profiles.parquet, test_pmcids.FROZEN.txt      <- test-set pack
#       Image/<PMCID>/...                   the 15,624 test-set crops           <- test-set pack (test_crops.tar)
#       Eval/code/ontology_local.db         the ontology floor (843 MB)         <- HF pack Lyra-stellAI/trustmed-full-pack-v4
#   $WORKSPACE/corpus/local_corpus/         the frozen search corpus (~122 GB)  <- GRPO/search/pull_prebuilt.sh (HF)
#   $WORKSPACE/vllm027/                     python venv: vllm 0.27.1 + the harness requirements
#   $WORKSPACE/hf/                          HF_HOME (model weights)
#   $WORKSPACE/.baseline_env                keys (you write it; never committed): OPENAI_API_KEY, HF_TOKEN, VLLM_API_KEY
#
#   GH_TOKEN=... HF_TOKEN=... bash setup_node.sh            (from anywhere; idempotent, re-run after a failure)
#   (HF_TOKEN: only the gated google/medgemma-27b-it needs it -- the pack, corpus and ontology datasets are public)
# Knobs: WORKSPACE (/workspace) GH_REPO GH_BRANCH (main) PY (python3) SKIP_CORPUS=1 SKIP_VENV=1 SKIP_PACK=1
# Disk: ~135 GB (corpus 122 + crops 1 + venv 8 + db 1) + the model weights you serve (55-67 GB each, one at a time).
# =============================================================================
set -euo pipefail
WORKSPACE="${WORKSPACE:-/workspace}"
GH_REPO="${GH_REPO:-Trustmed-RL/TrustMed-RL}"
GH_BRANCH="${GH_BRANCH:-main}"
PY="${PY:-python3}"
TESTSET_REPO="${TESTSET_REPO:-Lyra-stellAI/trustmed-testset-pack-v1}"
PACK_REPO="${PACK_REPO:-Lyra-stellAI/trustmed-full-pack-v4}"
CODE="$WORKSPACE/TrustMed-RL"
VENV="$WORKSPACE/vllm027"
export HF_HOME="$WORKSPACE/hf"
log() { echo "[setup $(date -u +%FT%TZ)] $*"; }
mkdir -p "$WORKSPACE" "$HF_HOME"

# ---- 1. code -------------------------------------------------------------------------------------
if [ ! -d "$CODE/.git" ]; then
  log "1. clone $GH_REPO ($GH_BRANCH), sparse GRPO + Eval"
  URL="https://github.com/$GH_REPO.git"
  [ -n "${GH_TOKEN:-}" ] && URL="https://x-access-token:${GH_TOKEN}@github.com/$GH_REPO.git"
  git clone -q --filter=blob:none --no-checkout "$URL" "$CODE"
  git -C "$CODE" sparse-checkout set GRPO Eval
  git -C "$CODE" checkout -q "$GH_BRANCH"
  [ -n "${GH_TOKEN:-}" ] && git -C "$CODE" remote set-url origin "https://github.com/$GH_REPO.git"   # token out of .git/config
else
  log "1. code present: $(git -C "$CODE" rev-parse --short HEAD) (git pull to update)"
fi

# ---- 2. python env: vllm 0.27.1 + harness deps ---------------------------------------------------
if [ "${SKIP_VENV:-0}" != 1 ]; then
  if [ ! -x "$VENV/bin/python" ]; then
    log "2. venv $VENV (vllm 0.27.1)"
    "$PY" -m venv "$VENV"
    "$VENV/bin/pip" install -q --upgrade pip
    "$VENV/bin/pip" install -q "vllm==0.27.1" hf_transfer "huggingface_hub[cli]"
  fi
  log "2. harness requirements (Eval/requirements.txt)"
  "$VENV/bin/pip" install -q -r "$CODE/Eval/requirements.txt"
  "$VENV/bin/python" -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
fi
PYV="$VENV/bin/python"

# ---- 3. test-set pack + ontology db from HF ------------------------------------------------------
if [ "${SKIP_PACK:-0}" != 1 ]; then
  log "3. test-set pack $TESTSET_REPO"
  export HF_HUB_ENABLE_HF_TRANSFER=1
  TESTSET_REPO="$TESTSET_REPO" PACK_DIR="$WORKSPACE/testset" "$PYV" - <<'PYEOF'
import os
from huggingface_hub import snapshot_download
p = snapshot_download(os.environ["TESTSET_REPO"], repo_type="dataset", local_dir=os.environ["PACK_DIR"], max_workers=8)
print("pack at", p)
PYEOF
  ( cd "$WORKSPACE/testset" && sha256sum -c --quiet SHA256SUMS ) && log "   pack sha256 OK"
  mkdir -p "$CODE/split" "$CODE/Eval/runs/baselines/frozen_inputs" "$CODE/Image"
  cp "$WORKSPACE"/testset/split/* "$CODE/split/"
  cp "$WORKSPACE"/testset/frozen_inputs/* "$CODE/Eval/runs/baselines/frozen_inputs/"
  cp "$WORKSPACE"/testset/mismatch_manifest.json* "$CODE/Eval/runs/baselines/"
  if [ ! -f "$CODE/Image/.extracted" ]; then
    tar -xf "$WORKSPACE/testset/test_crops.tar" -C "$CODE/Image" && touch "$CODE/Image/.extracted"
  fi
  log "   crops: $(find "$CODE/Image" -type f -name '*.jpg' -o -type f -name '*.png' | wc -l) files under $CODE/Image"
  log "3. ontology db from $PACK_REPO"
  PACK_REPO="$PACK_REPO" OUT="$CODE/Eval/code" "$PYV" - <<'PYEOF'
import os, hashlib
from huggingface_hub import hf_hub_download
out = os.environ["OUT"]
p = hf_hub_download(os.environ["PACK_REPO"], "ontology_local.db", repo_type="dataset", local_dir=out)
h = hashlib.sha256()
with open(p, "rb") as f:
    for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
print("ontology_local.db", os.path.getsize(p) // 2**20, "MB sha256", h.hexdigest()[:16], "at", p)
PYEOF
fi

# ---- 4. search corpus (frozen contract) ----------------------------------------------------------
if [ "${SKIP_CORPUS:-0}" != 1 ]; then
  log "4. search corpus -> $WORKSPACE/corpus/local_corpus (pubmed + statpearls + textbooks, ~122 GB)"
  MEDICAL_SEARCH_LOCAL_ROOT="$WORKSPACE/corpus/local_corpus" SOURCES=pubmed,statpearls,textbooks PY="$PYV" \
    bash "$CODE/GRPO/search/pull_prebuilt.sh"
fi

# ---- 5. keys file + offline smoke ----------------------------------------------------------------
if [ ! -f "$WORKSPACE/.baseline_env" ]; then
  cat > "$WORKSPACE/.baseline_env" <<'EOF'
# keys for the baseline arms -- sourced by run_arms.sh; never commit this file
OPENAI_API_KEY=sk-...        # patient simulator (gpt-4.1-mini) + the gpt-4.1-mini judge
HF_TOKEN=hf_...              # only the gated google/medgemma-27b-it (pack, corpus, ontology datasets are public)
VLLM_API_KEY=trustmed-local  # any string; the vllm server and the harness share it
EOF
  chmod 600 "$WORKSPACE/.baseline_env"
  log "5. WROTE $WORKSPACE/.baseline_env -- fill in the three keys"
fi
( cd "$CODE/Eval/code" && "$PYV" tests/test_package_smoke.py ) && log "5. harness offline smoke OK"
log "DONE. Next: fill $WORKSPACE/.baseline_env, then  bash $CODE/Eval/code/baselines/cluster/run_arms.sh"
