#!/usr/bin/env bash
# =============================================================================
# Put the ALWAYS-ON storage box's search server ON THE CONTRACT, and prove it.
# =============================================================================
# The store (Vast 48853264) serves /workspace/store/local_corpus through the
# vendored package at /workspace/store/search (venv /workspace/store/venv;
# control script /workspace/store/serve_store.sh start|stop|status, which
# sources the venv, exports the serve env and runs search/serve_search.sh on
# loopback :8130). This script, run from the repo on the harness host:
#
#   bash search/deploy_store.sh deploy    # 1. ship GRPO/search (package + scripts + contract + serve_search.sh)
#                                         # 2. set the contract's serve env in serve_store.sh
#                                         # 3. restart the server, wait for /health, print serve_contract
#   bash search/deploy_store.sh verify    # contract check + smoke + 10x8 determinism (rewrite:true)
#                                         #   through a local reconnecting tunnel (use_store.sh)
#
# Contract (search_contract.json): sources pubmed_local,statpearls_local,textbooks_local;
# reranker none; rewriter rule; BM25 numba; MedCPT query encoder on CPU
# (CUDA_VISIBLE_DEVICES=""); OPENBLAS 1 / OMP 4 threads. The store's 3060 is
# then unused by search -- by design: GPU floats are not identical box to box,
# and the trainer boxes serve the same contract on CPU.
#
# Rollback: the previous package/scripts stay on the box as
# medical_search.pre_contract_<ts> / scripts.pre_contract_<ts>, and
# serve_store.sh.pre_contract is the previous control script.
#
# Needs: this host's ssh key in the store's authorized_keys; tar + ssh (no
# rsync needed); python (Windows) or python3, stdlib only, for the checks.
# =============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STORE_SSH="${STORE_SSH:--p 13264 root@ssh3.vast.ai}"
SSH_OPTS="-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20"
REMOTE_SEARCH="${REMOTE_SEARCH:-/workspace/store/search}"
REMOTE_CTL="${REMOTE_CTL:-/workspace/store/serve_store.sh}"
LOCAL_PORT="${LOCAL_PORT:-8131}"
PY="${PYTHON:-python}"; command -v "$PY" >/dev/null 2>&1 || PY=python3

cmd="${1:-}"
case "$cmd" in
  deploy)
    echo "== 1. ship GRPO/search -> store:$REMOTE_SEARCH (package, scripts, contract, probes)" >&2
    # LF-only copy: the package digest folds CRLF, but bash scripts on the box must be LF
    tmp="$(mktemp -d)"
    cp -r "$HERE/medical_search" "$HERE/scripts" "$tmp/"
    cp "$HERE/search_contract.json" "$HERE/search_contract.py" "$HERE/smoke_search.py" "$HERE/serve_search.sh" "$tmp/"
    find "$tmp" -name __pycache__ -type d -prune -exec rm -rf {} +
    find "$tmp" -type f \( -name "*.py" -o -name "*.sh" -o -name "*.json" -o -name "*.md" \) -exec sed -i 's/\r$//' {} +
    # tar over ssh (no rsync on the Windows harness host). The package and
    # scripts dirs are moved aside (not merged): stale modules of an older
    # vendoring must not linger beside the new ones and shift the digest.
    tar czf - -C "$tmp" medical_search scripts search_contract.json search_contract.py smoke_search.py serve_search.sh \
      | ssh $SSH_OPTS $STORE_SSH 'set -e; R='"$REMOTE_SEARCH"'; mkdir -p "$R"; ts=$(date -u +%Y%m%dT%H%M%SZ)
          for d in medical_search scripts; do [ -d "$R/$d" ] && mv "$R/$d" "$R/$d.pre_contract_$ts"; done
          tar xzf - -C "$R"; echo "shipped: $(find "$R/medical_search" -name "*.py" | wc -l) py files (previous kept as *.pre_contract_$ts)"'
    rm -rf "$tmp"

    echo "== 2. serve env in $REMOTE_CTL (backup kept as .pre_contract)" >&2
    # serve_store.sh exports MEDICAL_SEARCH_RERANKER/REWRITER/SOURCES defaults, then runs
    # search/serve_search.sh, whose own defaults ARE the contract -- so the explicit
    # reranker default is flipped and the CPU/BM25 pins are added for the record.
    ssh $SSH_OPTS $STORE_SSH 'set -e; F='"$REMOTE_CTL"'
      cp -n "$F" "$F.pre_contract" || true
      sed -i -E "s/^export MEDICAL_SEARCH_RERANKER=.*/export MEDICAL_SEARCH_RERANKER=\"\${MEDICAL_SEARCH_RERANKER:-none}\"   # search contract 2026-08-27/" "$F"
      sed -i -E "s/^export MEDICAL_SEARCH_REWRITER=.*/export MEDICAL_SEARCH_REWRITER=\"\${MEDICAL_SEARCH_REWRITER:-rule}\"/" "$F"
      grep -q "^export CUDA_VISIBLE_DEVICES=" "$F" || sed -i "/^export MEDICAL_SEARCH_REWRITER=/a export CUDA_VISIBLE_DEVICES=\"\"   # search contract 2026-08-27: encoders on CPU" "$F"
      grep -q "^export MEDICAL_SEARCH_BM25_BACKEND=" "$F" || sed -i "/^export MEDICAL_SEARCH_REWRITER=/a export MEDICAL_SEARCH_BM25_BACKEND=numba   # search contract 2026-08-27" "$F"
      echo "--- serve_store.sh env lines now:"
      grep -nE "^export (MEDICAL_SEARCH|CUDA_VISIBLE|OPENBLAS|OMP_|NUMBA_|SOURCES|FANOUT)" "$F"'
    echo "   NOTE: SOURCES must read pubmed_local,statpearls_local,textbooks_local (it did on 2026-08-27)" >&2

    echo "== 3. restart + health" >&2
    ssh $SSH_OPTS $STORE_SSH "bash $REMOTE_CTL stop || true; sleep 3; bash $REMOTE_CTL start"
    for i in $(seq 1 90); do
      if ssh $SSH_OPTS $STORE_SSH 'curl -sf -m 5 http://127.0.0.1:8130/health' 2>/dev/null | grep -q '"status":"ok"'; then break; fi
      [[ $i -eq 90 ]] && { echo "FATAL store server not healthy after 450s (see /workspace/store/serve.log)" >&2; exit 1; }
      sleep 5
    done
    ssh $SSH_OPTS $STORE_SSH 'curl -s -m 10 http://127.0.0.1:8130/health' \
      | "$PY" -c 'import json,sys; h=json.load(sys.stdin); print(json.dumps(h.get("serve_contract"), indent=1))'
    echo "deployed; now: bash search/deploy_store.sh verify" >&2 ;;

  verify)
    echo "== tunnel + contract gate (use_store.sh)" >&2
    eval "$(LOCAL_PORT=$LOCAL_PORT STORE_SSH="$STORE_SSH" SEARCH_CONTRACT="$HERE/search_contract.json" bash "$HERE/use_store.sh")"
    echo "== smoke_search.py" >&2
    "$PY" "$HERE/smoke_search.py" --url "$SEARCH_URL"
    echo "== determinism: 10 queries x 8 repeats, rewrite:true (the policy's request shape)" >&2
    "$PY" "$HERE/scripts/determinism_check.py" --url "$SEARCH_URL" --n 10 --repeats 8 \
        --queries-file "${QUERIES_FILE:-$HERE/../data/search_probe_queries.jsonl}"
    echo "VERIFIED: $SEARCH_URL serves the contract, deterministically" >&2 ;;

  *) echo "usage: deploy_store.sh deploy|verify" >&2; exit 64 ;;
esac
