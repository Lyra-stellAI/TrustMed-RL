#!/usr/bin/env bash
# =============================================================================
# RL box setup — SELF-CONTAINED GRPO folder edition (verl-agent fork env)
# =============================================================================
# Assumes the GRPO folder was copied to the box (any path) and, next to it or
# via env, the external data mounts. Run:
#
#   bash <GRPO>/core/verl_integration/setup_rl_box.sh
#
# External requirements (NOT in the folder):
#   - GRPO/reward/ontology_local.db   (843MB; build with reward/build_ontology_db.py
#     or copy from the archive) — or set TRUSTMED_ONTOLOGY_DB
#   - IMAGES_DIR (RareArena figure tree) + PANEL_ASSETS_DIR (crop tree)
#   - OPENAI_API_KEY (judge + patient sim), HF token if pulling the SFT model
# Known landmines this script already handles: gcc for triton JIT; brotli vs
# openai's vendored httpx2; never two pips at once; CR-stripped keys; gai.conf
# IPv4 preference is left to the operator (broken-IPv6 hosts).
set -euo pipefail

FORK_SHA=20bd331bdbc9026a5668e11362178e10ab7400c8
FORK_DIR="${FORK_DIR:-/workspace/verl-agent}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GRPO_HOME="${GRPO_HOME:-$(dirname "$(dirname "$HERE")")}"   # <GRPO>/core/verl_integration -> <GRPO>

echo "=== 0. compiler for triton JIT ==="
which gcc >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq gcc g++)

echo "=== 1. clone fork @ ${FORK_SHA:0:7} ==="
if [[ ! -d "$FORK_DIR/.git" ]]; then
  git clone https://github.com/langfengQ/verl-agent.git "$FORK_DIR"
fi
git -C "$FORK_DIR" checkout "$FORK_SHA"
# flash-attn: arch-dispatched (2026-09-01; codex gpt-5.6-sol review folded 2026-09-01).
# Blackwell (B200/B300) gets its own path; A100/H100/H200 keep the ORIGINAL install
# lines verbatim (finding 6: --only-binary would silently change legacy resolution),
# with the cp-matched 2.8.3 wheel appended as a LAST fallback only.
CC_MAJOR=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | cut -d. -f1)
PYTAG="cp$(python3 -c 'import sys; print("%d%d" % sys.version_info[:2])')"
if [[ "${CC_MAJOR:-9}" -ge 10 ]]; then
  # B200 (sm_100) / B300 (sm_103 via same-major cubin compat): flash-attn's setup.py keys
  # on FLASH_ATTENTION_FORCE_BUILD + FLASH_ATTN_CUDA_ARCHS (NOT TORCH_CUDA_ARCH_LIST) and
  # otherwise downloads its prebuilt sm80/90 wheel (codex finding 1). Force the source
  # build, sm100+sm120 only. cu128's nvcc has no sm_103 target -- B300 runs the generic
  # sm100 cubins (NVIDIA same-major compatibility); native 103 needs a cu129+ image.
  ( export FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTN_CUDA_ARCHS="100;120" MAX_JOBS="$(nproc)"
    pip install -q flash-attn==2.8.3 --no-build-isolation --no-cache-dir ) || {
    # fallback (finding 2): the fork imports flash_attn.bert_padding at actor import
    # regardless of use_remove_padding, so flash-attn MUST be importable -- install the
    # sm80/90 wheel (bert_padding is pure torch; its FA kernels stay unused) and run with
    # REMOVE_PADDING=False.
    pip install -q "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-${PYTAG}-${PYTAG}-linux_x86_64.whl" || true
    echo "WARN flash-attn sm100 build failed; sm80/90 wheel installed for importability -- LAUNCH WITH REMOVE_PADDING=False"
  }
else
  # A100/H100/H200: ORIGINAL lines verbatim (may source-build on wheel-miss images -- if
  # nvcc appears here, kill the pip and rerun; see launch/BLACKWELL.md ops note), then the
  # interpreter-matched 2.8.3 wheel as last resort (the artifact all working boxes use).
  pip install -q flash-attn==2.7.4.post1 --no-build-isolation --no-cache-dir ||     pip install -q "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl" ||     pip install -q "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-${PYTAG}-${PYTAG}-linux_x86_64.whl" ||     echo "WARN flash-attn install failed; set REMOVE_PADDING=False"
fi
pip install -q -e "$FORK_DIR"
# vllm + the trainer's small deps (2026-09-12, fresh-box gaps 2-3 in docs/2026-09-12-github-bootstrap-gaps.md): the
# image is no longer assumed to ship vllm -- 0.11.0 is the pin every 2026-09 box ran on (torch 2.8.0+cu128 stays);
# `cachetools` is imported by verl/workers/rollout/async_server.py; huggingface_hub is held below 1.0 (transformers'
# requirement, and 1.x renamed the CLI to `hf`); hf_transfer serves the bootstrap's downloads.
python3 -c "import vllm" 2>/dev/null || pip install -q "vllm==0.11.0"
pip install -q openai==1.109.1 pandas pyarrow pillow python-dotenv "huggingface_hub>=0.34,<1.0" hf_transfer cachetools
# search service deps (search is mandatory): API server + BM25 backend + medcpt reranker leg
pip install -q fastapi uvicorn numba bm25s PyStemmer faiss-cpu 2>/dev/null || pip install -q fastapi uvicorn numba bm25s faiss-cpu
pip uninstall -q -y brotli 2>/dev/null || true   # openai vendored httpx2 vs C-brotli process() kwargs

echo "=== 3. apply sp_consult PATCHES to the fork ==="
python3 "$HERE/patch_fork.py" --fork "$FORK_DIR"
# GiGPO correctness + telemetry + validation patches (P11/P12b/P13/P14a/P8b/P10/P17): idempotent,
# anchor-checked; run_rl.sh refuses to start without their markers
python3 "$HERE/patch_fork_extra.py" --fork "$FORK_DIR"
python3 "$HERE/patch_fork_extra.py" --fork "$FORK_DIR" --check

echo "=== 4. provenance ==="
{
  date -u +"date: %Y-%m-%dT%H:%M:%SZ"; hostname
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  python3 -c "import torch, transformers, vllm; print('torch', torch.__version__, '| transformers', transformers.__version__, '| vllm', vllm.__version__)"
  git -C "$FORK_DIR" rev-parse HEAD
} | tee "$GRPO_HOME/run_env.txt"

echo "=== 5. no-network suites (from the folder itself) ==="
cd "$GRPO_HOME/core"
export SP_CONSULT_HOME="$GRPO_HOME/core"
export TRUSTMED_EVAL_DIR="${TRUSTMED_EVAL_DIR:-$GRPO_HOME/reward}"
export TRUSTMED_ONTOLOGY_DB="${TRUSTMED_ONTOLOGY_DB:-$GRPO_HOME/reward/ontology_local.db}"
[[ -f "$TRUSTMED_ONTOLOGY_DB" ]] || echo "WARN ontology_local.db missing at $TRUSTMED_ONTOLOGY_DB — place it before launching"
# codex P2: suite failures must FAIL setup — no || true masking
python3 tests/test_live_panel.py 2>&1 | tail -2
python3 tests/test_judge_loop_wiring.py 2>&1 | tail -2

echo "=== 6. search corpus (HF prebuilt pull; search is MANDATORY) ==="
# Pulls the frozen contract trio (pubmed,statpearls,textbooks) from the two HF repos
# into MEDICAL_SEARCH_LOCAL_ROOT -- NO index rebuild (search/pull_prebuilt.sh, md5-verified).
# Idempotent (skips if already staged); SKIP_CORPUS_PULL=1 to stage/mount it yourself;
# statpearls/textbooks are PRIVATE -> needs HF_TOKEN_RL (or HF_TOKEN) with read access.
export MEDICAL_SEARCH_LOCAL_ROOT="${MEDICAL_SEARCH_LOCAL_ROOT:-/workspace/corpus/local_corpus}"
CORPUS_SOURCES="${CORPUS_SOURCES:-pubmed,statpearls,textbooks,wikipedia}"   # wikipedia is disk-only, not served
_have_corpus=1
for cs in ${CORPUS_SOURCES//,/ }; do [[ -f "$MEDICAL_SEARCH_LOCAL_ROOT/$cs/manifest.json" ]] || _have_corpus=0; done
_have_token=0
if [[ -n "${HF_TOKEN:-}${HF_TOKEN_RL:-}" ]] || python3 -c "import sys; from huggingface_hub import get_token; sys.exit(0 if get_token() else 1)" 2>/dev/null; then _have_token=1; fi
if [[ "${SKIP_CORPUS_PULL:-0}" == "1" ]]; then
  echo "SKIP_CORPUS_PULL=1 -- staging left to the operator ($MEDICAL_SEARCH_LOCAL_ROOT)"
elif [[ "$_have_corpus" == "1" ]]; then
  echo "corpus already staged at $MEDICAL_SEARCH_LOCAL_ROOT ($CORPUS_SOURCES) -- skipping pull"
elif [[ "$_have_token" == "0" ]]; then
  echo "WARN corpus absent and no HF token (HF_TOKEN_RL/HF_TOKEN) -- statpearls/textbooks are private; stage before launch:"
  echo "     HF_TOKEN_RL=hf_... SOURCES=$CORPUS_SOURCES MEDICAL_SEARCH_LOCAL_ROOT=$MEDICAL_SEARCH_LOCAL_ROOT bash $GRPO_HOME/search/pull_prebuilt.sh"
else
  SOURCES="$CORPUS_SOURCES" MEDICAL_SEARCH_LOCAL_ROOT="$MEDICAL_SEARCH_LOCAL_ROOT" bash "$GRPO_HOME/search/pull_prebuilt.sh"
fi

echo "=== setup complete -- next: serve the corpus, then run anchor_ablation.sh --check ==="
echo "    MEDICAL_SEARCH_LOCAL_ROOT=$MEDICAL_SEARCH_LOCAL_ROOT SOURCES=pubmed_local,statpearls_local,textbooks_local,wikipedia_local bash $GRPO_HOME/search/serve_search.sh &"
