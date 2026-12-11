#!/usr/bin/env bash
# =============================================================================
# Serve the staged local medical corpus for RL rollouts (co-located, :8130).
# =============================================================================
# The RL launcher's SEARCH_URL points here. Sources ending "_local" register
# the on-disk corpus AND skip the NCBI client lock (no live NCBI leg), so the
# server answers entirely from the BM25/FAISS index built by stage_corpus.sh.
#
#   CORPUS=textbooks bash serve_search.sh                    # single corpus
#   bash serve_search.sh                                      # every database: PubMed, StatPearls, textbooks, Wikipedia
#   SOURCES=pubmed_local,statpearls_local,textbooks_local bash serve_search.sh    # the paper's three (search_contract.json)
#
# Defaults == search_contract_4src.json, the contract of a GiGPO 2.0 run (2026-12-10: GiGPO searches every
# database). It is the paper's contract (search_contract.json, 2026-08-27) with Wikipedia added: reranker none,
# rule rewriter, BM25 numba, CPU encoders. run_rl.sh refuses a server whose /health.serve_contract differs from the
# run's contract; `python3 search_contract.py check --url http://127.0.0.1:8130 --contract search_contract_4src.json`
# tells you.
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MS_REPO="${MS_REPO:-$HERE}"   # vendored: package + scripts live right here
PORT="${PORT:-8130}"
HOST="${HOST:-127.0.0.1}"
CORPUS="${CORPUS:-}"                                # set = a single-corpus SMOKE server (off-contract)
SOURCES="${SOURCES:-${CORPUS:+${CORPUS}_local}}"   # comma list of *_local names
SOURCES="${SOURCES:-pubmed_local,statpearls_local,textbooks_local,wikipedia_local}"   # every database (search_contract_4src.json)
export MEDICAL_SEARCH_LOCAL_ROOT="${MEDICAL_SEARCH_LOCAL_ROOT:-$MS_REPO/Dataset/local_corpus}"
export MEDICAL_SEARCH_RERANKER="${MEDICAL_SEARCH_RERANKER:-none}"     # contract: none (determinism verified for it; medcpt/bge = off-contract)
export MEDICAL_SEARCH_REWRITER="${MEDICAL_SEARCH_REWRITER:-rule}"     # v6 arm-S query rewrite (rule|llm)
export MEDICAL_SEARCH_BM25_BACKEND="${MEDICAL_SEARCH_BM25_BACKEND:-numba}"   # contract: pinned (cross-backend scores differ in low bits)
# contract: the MedCPT query encoder runs on CPU (GPU floats differ box to box);
# SEARCH_GPU=1 opts a NON-paper server back onto the GPU (reranker batching needs it).
[[ "${SEARCH_GPU:-0}" == "1" ]] || export CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
# Cross-encoder reranker (medcpt/bge) runs on ONE GPU-owning worker thread that
# dynamically batches (query,doc) pairs across concurrent requests -- no forward
# lock, VRAM bounded by RERANK_MAX_BATCH. ~2.3x throughput vs the old lock at 32+
# concurrency (measured on an A100). Raise RERANK_MAX_BATCH on big GPUs.
export RERANK_MAX_BATCH="${RERANK_MAX_BATCH:-64}"        # pairs per GPU forward (A100: 64-128)
export RERANK_BATCH_WAIT_MS="${RERANK_BATCH_WAIT_MS:-5}" # coalesce window (ms)
FANOUT="${FANOUT:-16}"
# WORKERS>1 = uvicorn processes, each a full model+batcher replica -> the way to
# use MULTIPLE GPUs on an 8-GPU node (pin one per worker via CUDA_VISIBLE_DEVICES).
WORKERS="${WORKERS:-1}"

# fail fast if the corpus was never staged
for s in ${SOURCES//,/ }; do
  c="${s%_local}"
  [[ -f "$MEDICAL_SEARCH_LOCAL_ROOT/$c/manifest.json" ]] || {
    echo "FATAL corpus '$c' not staged at $MEDICAL_SEARCH_LOCAL_ROOT/$c (run stage_corpus.sh CORPUS=$c)"; exit 1; }
done

echo "=== serving $SOURCES on $HOST:$PORT (reranker=$MEDICAL_SEARCH_RERANKER rewriter=$MEDICAL_SEARCH_REWRITER bm25=$MEDICAL_SEARCH_BM25_BACKEND cuda=${CUDA_VISIBLE_DEVICES-unset}, root=$MEDICAL_SEARCH_LOCAL_ROOT) ==="
echo "=== contract: $HERE/search_contract.json -- verify: python3 $HERE/search_contract.py check --url http://$HOST:$PORT ==="
cd "$MS_REPO"
exec python3 -m medical_search.server \
  --host "$HOST" --port "$PORT" \
  --sources "$SOURCES" \
  --fanout-workers "$FANOUT" \
  --workers "$WORKERS"
