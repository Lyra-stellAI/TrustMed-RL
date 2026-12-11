#!/usr/bin/env bash
# =============================================================================
# Pull the PREBUILT serving corpus from the two Hugging Face repos. NO index rebuild.
# =============================================================================
#   public  Lyra-stellAI/trustmed-medical-retrieval-2026-07 : pubmed/ + wikipedia/
#   private Lyra-stellAI/trustmed-local-corpus-2026-07      : statpearls/ + textbooks/
#                                                            (needs HF_TOKEN with read access)
#
# Every file is the artifact that was md5/sha256-verified against the Google Drive
# tar on 2026-08-27 (corpus_prebuilt.md5, next to this script): docs.arrow, pmids,
# has_vec, embeds_fp16, faiss_*.index, bm25s/, manifest.json. The server only
# mmaps/loads them -- there is nothing to rebuild. Do NOT run stage_corpus.sh on
# this copy (it rebuilds BM25; ~40-95 min for pubmed, and it overwrites the
# verified index -- stage_corpus.sh now guards against that, but skip it anyway).
#
# Token (statpearls/textbooks are in the PRIVATE repo): the pull/teammate token
# HF_TOKEN_RL is used by default; an explicit HF_TOKEN overrides it; otherwise a
# stored `hf auth login` is used. pubmed/wikipedia are public and need no token.
#   HF_TOKEN_RL=hf_... bash pull_prebuilt.sh                      # teammate pull token (all four sources)
#   SOURCES=pubmed,statpearls,textbooks bash pull_prebuilt.sh    # the frozen 3-source set
#   MEDICAL_SEARCH_LOCAL_ROOT=/workspace/corpus/local_corpus bash pull_prebuilt.sh   # destination
#
# Measured 2026-08-27 on a 9 Gbps A100 host: 120-160 MiB/s -> pubmed+wikipedia
# (119 GiB) ~12 min; statpearls+textbooks (3 GiB) ~20 s. Then serve:
#   MEDICAL_SEARCH_LOCAL_ROOT=<root> SOURCES=pubmed_local,statpearls_local,textbooks_local bash serve_search.sh
# =============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${MEDICAL_SEARCH_LOCAL_ROOT:-/workspace/corpus/local_corpus}"
SOURCES="${SOURCES:-pubmed,statpearls,textbooks,wikipedia}"
WORKERS="${HF_WORKERS:-16}"
PUBLIC_REPO="${PUBLIC_REPO:-Lyra-stellAI/trustmed-medical-retrieval-2026-07}"
PRIVATE_REPO="${PRIVATE_REPO:-Lyra-stellAI/trustmed-local-corpus-2026-07}"
VERIFY="${VERIFY:-1}"
PY="${PYTHON:-python3}"

# Token resolution: explicit HF_TOKEN wins; else the teammate/pull token HF_TOKEN_RL;
# else whatever `hf auth login` stored. Exported so huggingface_hub picks it up.
export HF_TOKEN="${HF_TOKEN:-${HF_TOKEN_RL:-}}"

need_private=0
for s in ${SOURCES//,/ }; do
  case "$s" in
    pubmed|wikipedia) ;;
    statpearls|textbooks) need_private=1 ;;
    *) echo "FATAL unknown source '$s' (want: pubmed|statpearls|textbooks|wikipedia)"; exit 2 ;;
  esac
done

# hf_transfer (2026-09-11): huggingface_hub's default python downloader tops out well below a rented
# box's NIC; the Rust one saturates it, and the corpus alone is 49.5 GB (the image pack is 3.3 GB).
# Best-effort by design: if the wheel will not install or will not import, the download still runs on
# the python path. HF_TRANSFER=0 opts out.
enable_hf_transfer() {
  [[ "${HF_TRANSFER:-1}" == "0" ]] && { echo "hf_transfer disabled (HF_TRANSFER=0)"; return 0; }
  "$PY" -c "import hf_transfer" 2>/dev/null || "$PY" -m pip install -q -U hf_transfer 2>/dev/null || true
  if "$PY" -c "import hf_transfer" 2>/dev/null; then
    export HF_HUB_ENABLE_HF_TRANSFER=1
    echo "hf_transfer on"
  else
    export HF_HUB_ENABLE_HF_TRANSFER=0
    echo "hf_transfer unavailable -- falling back to the python downloader"
  fi
}

"$PY" -c "import huggingface_hub" 2>/dev/null || "$PY" -m pip install -q -U huggingface_hub
enable_hf_transfer

# statpearls/textbooks are in the PRIVATE repo -> a read token must be present
if [[ $need_private -eq 1 && -z "${HF_TOKEN:-}" ]] && \
   ! "$PY" -c "import sys; from huggingface_hub import get_token; sys.exit(0 if get_token() else 1)" 2>/dev/null; then
  echo "FATAL statpearls/textbooks live in the PRIVATE repo $PRIVATE_REPO --"
  echo "      set HF_TOKEN_RL (or HF_TOKEN) with read access, or run 'hf auth login' first."
  exit 1
fi

if [[ $need_private -eq 1 ]]; then
  PRIVATE_REPO="$PRIVATE_REPO" "$PY" - <<'PYEOF' || exit 3
import os
import sys
from huggingface_hub import HfApi
repo = os.environ["PRIVATE_REPO"]
try:
    HfApi().dataset_info(repo)
except Exception as error:
    sys.exit(f"Cannot read {repo} with the configured HF_TOKEN ({type(error).__name__})")
PYEOF
fi

mkdir -p "$ROOT"
echo "=== pulling [$SOURCES] -> $ROOT (workers=$WORKERS) ==="
SOURCES="$SOURCES" ROOT="$ROOT" WORKERS="$WORKERS" \
PUBLIC_REPO="$PUBLIC_REPO" PRIVATE_REPO="$PRIVATE_REPO" "$PY" - <<'PYEOF'
import os, time
from huggingface_hub import snapshot_download
root, workers = os.environ["ROOT"], int(os.environ["WORKERS"])
repo_of = {"pubmed": os.environ["PUBLIC_REPO"],     "wikipedia": os.environ["PUBLIC_REPO"],
           "statpearls": os.environ["PRIVATE_REPO"], "textbooks": os.environ["PRIVATE_REPO"]}
plan = {}
for s in os.environ["SOURCES"].split(","):
    plan.setdefault(repo_of[s], []).append(s + "/**")
for repo, patterns in plan.items():
    t = time.time()
    snapshot_download(repo, repo_type="dataset", allow_patterns=patterns,
                      local_dir=root, max_workers=workers)
    print("  %s: %s done in %.0fs" % (repo, patterns, time.time() - t), flush=True)
PYEOF

# hf snapshot leaves a .cache/ of download metadata -- not corpus, drop it
rm -rf "$ROOT/.cache"

for s in ${SOURCES//,/ }; do
  [[ -f "$ROOT/$s/manifest.json" ]] || { echo "FATAL $ROOT/$s/manifest.json missing after pull"; exit 1; }
done

if [[ "$VERIFY" == "1" ]]; then
  echo "=== md5 verify against $HERE/corpus_prebuilt.md5 ==="
  pat="$(echo "$SOURCES" | tr ',' '|')"
  if ( cd "$ROOT" && grep -E "  [.]/($pat)/" "$HERE/corpus_prebuilt.md5" \
         | md5sum -c --quiet --ignore-missing ); then
    echo "CORPUS_OK ($SOURCES verified against the Drive-verified md5 list)"
  else
    echo "FATAL md5 mismatch -- do NOT serve this copy"; exit 1
  fi
fi

local_sources="$(echo "$SOURCES" | tr ',' '\n' | sed 's/$/_local/' | paste -sd, -)"
echo "=== ready. serve with:"
echo "    MEDICAL_SEARCH_LOCAL_ROOT=$ROOT SOURCES=$local_sources bash $HERE/serve_search.sh"
