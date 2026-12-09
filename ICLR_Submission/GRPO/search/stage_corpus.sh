#!/usr/bin/env bash
# =============================================================================
# Stage a local medical corpus onto the RL box + build its BM25 index.
# =============================================================================
# The corpus (MedRAG/MedCorp: PubMed ~65GB, Wikipedia ~43GB, Textbooks 212MB,
# StatPearls build-locally) is the archive kept on Google Drive. This
# stages it into MEDICAL_SEARCH_LOCAL_ROOT (default <repo>/Dataset/local_corpus)
# and builds the BM25 index the server serves.
#
# SOURCE modes:
#   drive  (default) : rclone from a Google Drive remote (service-account auth).
#                      Store the corpus as SHARD files, not one 65GB blob, so
#                      rclone parallelises/resumes and Drive's per-file
#                      throttling does not serialise the pull.
#   hf               : pull MedRAG textbooks/wikipedia straight from HuggingFace
#                      (scripts/corpus_download_medrag.py). Good for a first
#                      validation before the Drive archive exists.
#
# Cheapest end-to-end validation: CORPUS=textbooks (212MB) — proves the whole
# stage -> index -> serve -> retrieve path before pulling PubMed.
#
#   CORPUS=textbooks SOURCE=hf bash stage_corpus.sh
#   CORPUS=pubmed SOURCE=drive GDRIVE_REMOTE=gdrive:trustmed/local_corpus bash stage_corpus.sh
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MS_REPO="${MS_REPO:-$HERE}"   # vendored: package + scripts live right here
CORPUS="${CORPUS:-textbooks}"                 # textbooks | wikipedia | pubmed | statpearls
SOURCE="${SOURCE:-drive}"                     # drive | hf
export MEDICAL_SEARCH_LOCAL_ROOT="${MEDICAL_SEARCH_LOCAL_ROOT:-$MS_REPO/Dataset/local_corpus}"
SHARDS="${SHARDS:-1}"                          # BM25 index shards (pubmed: 4)
CORPUS_DIR="$MEDICAL_SEARCH_LOCAL_ROOT/$CORPUS"

echo "=== staging '$CORPUS' via $SOURCE -> $CORPUS_DIR ==="
mkdir -p "$MEDICAL_SEARCH_LOCAL_ROOT"

case "$SOURCE" in
  drive)
    : "${GDRIVE_REMOTE:?set GDRIVE_REMOTE, e.g. gdrive:trustmed/local_corpus (rclone remote path)}"
    command -v rclone >/dev/null || { echo "FATAL rclone not installed (apt-get install rclone / rclone config)"; exit 1; }
    # Service-account auth (headless, dodges per-user quota): rclone config a
    # remote whose token is a service account shared on the Drive folder.
    rclone copy "$GDRIVE_REMOTE/$CORPUS" "$CORPUS_DIR" \
      --drive-chunk-size 256M --transfers 8 --checkers 16 \
      --drive-acknowledge-abuse --progress
    ;;
  hf)
    case "$CORPUS" in
      textbooks|wikipedia)
        python3 "$MS_REPO/scripts/corpus_download_medrag.py" \
          --corpus "$CORPUS" --root "$MEDICAL_SEARCH_LOCAL_ROOT" ;;
      pubmed)
        python3 "$MS_REPO/scripts/corpus_build_pubmed_baseline.py" --root "$MEDICAL_SEARCH_LOCAL_ROOT" ;;
      statpearls)
        python3 "$MS_REPO/scripts/corpus_build_statpearls.py" --root "$MEDICAL_SEARCH_LOCAL_ROOT" ;;
      *) echo "FATAL unknown CORPUS=$CORPUS"; exit 2 ;;
    esac
    ;;
  *) echo "FATAL SOURCE must be drive|hf"; exit 2 ;;
esac

[[ -f "$CORPUS_DIR/manifest.json" ]] || { echo "FATAL $CORPUS_DIR has no manifest.json after staging"; exit 1; }

# PREBUILT guard: a staged corpus that already carries its bm25s index (pull_prebuilt.sh,
# the Drive tar, the HF repos) must NOT be rebuilt -- that is 40-95 min for pubmed and it
# overwrites the verified index. FORCE_BM25=1 forces a rebuild.
if [[ "${FORCE_BM25:-0}" != "1" && ( -f "$CORPUS_DIR/bm25s/params.index.json" || -f "$CORPUS_DIR/bm25s/shard_0/params.index.json" ) ]]; then
  echo "=== BM25 index already present under $CORPUS_DIR/bm25s -- skipping rebuild (FORCE_BM25=1 to force) ==="
else
  echo "=== building BM25 index ($SHARDS shard(s)) ==="
  python3 "$MS_REPO/scripts/index_build_bm25.py" --corpus "$CORPUS" --shards "$SHARDS"
fi

echo "=== staged. serve with:  CORPUS=$CORPUS bash serve_search.sh ==="
