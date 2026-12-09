#!/usr/bin/env bash
# =============================================================================
# Serve the staged local medical corpus for RL rollouts (co-located, :8130).
# =============================================================================
# The RL launcher's SEARCH_URL points here. Sources ending "_local" register
# the on-disk corpus AND skip the NCBI client lock (no live NCBI leg), so the
# server answers entirely from the BM25/FAISS index built by stage_corpus.sh.
#
#   CORPUS=textbooks bash serve_search.sh                    # single corpus
#   SOURCES=pubmed_local,statpearls_local,textbooks_local bash serve_search.sh
# =============================================================================
set -euo pipefail

MS_REPO="${MS_REPO:-/workspace/TrustMed-RL/medical_search}"
PORT="${PORT:-8130}"
HOST="${HOST:-127.0.0.1}"
CORPUS="${CORPUS:-textbooks}"
SOURCES="${SOURCES:-${CORPUS}_local}"          # comma list of *_local names
export MEDICAL_SEARCH_LOCAL_ROOT="${MEDICAL_SEARCH_LOCAL_ROOT:-$MS_REPO/Dataset/local_corpus}"
export MEDICAL_SEARCH_RERANKER="${MEDICAL_SEARCH_RERANKER:-medcpt}"   # best single retriever (MIRAGE); "none" = BM25 only, no encoder
export MEDICAL_SEARCH_REWRITER="${MEDICAL_SEARCH_REWRITER:-rule}"     # v6 arm-S query rewrite (rule|llm)
FANOUT="${FANOUT:-16}"
WORKERS="${WORKERS:-1}"

# fail fast if the corpus was never staged
for s in ${SOURCES//,/ }; do
  c="${s%_local}"
  [[ -f "$MEDICAL_SEARCH_LOCAL_ROOT/$c/manifest.json" ]] || {
    echo "FATAL corpus '$c' not staged at $MEDICAL_SEARCH_LOCAL_ROOT/$c (run stage_corpus.sh CORPUS=$c)"; exit 1; }
done

echo "=== serving $SOURCES on $HOST:$PORT (reranker=$MEDICAL_SEARCH_RERANKER, root=$MEDICAL_SEARCH_LOCAL_ROOT) ==="
cd "$MS_REPO"
exec python3 -m medical_search.server \
  --host "$HOST" --port "$PORT" \
  --sources "$SOURCES" \
  --fanout-workers "$FANOUT" \
  --workers "$WORKERS"
