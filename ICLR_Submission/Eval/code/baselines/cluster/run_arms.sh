#!/usr/bin/env bash
# =============================================================================
# Run the test-set baseline arms on ONE GPU node, one arm after another (serve -> smoke -> run -> stop).
# =============================================================================
#   bash run_arms.sh                                    # the six 30B-class arms, passes 0,1,2, GPUs 0,1
#   ARMS="medgemma-27b-it lingshu-32b" PASSES=0 bash run_arms.sh
#   SMOKE=3 bash run_arms.sh                            # dress rehearsal: 3 cases per segment per arm (~15 min/arm)
#   GPUS=0,1,2,3 TP=4 bash run_arms.sh                  # a 4-GPU node: tensor-parallel 4 (more KV cache = more concurrency)
#
# Per arm: render the vllm launcher from model_matrix.json (serve.py), start it, wait for /health, run the
# text / image / long-context smoke probes, register the endpoint, run every pass (2,500 clean cases + 375
# mismatch episodes per pass, resume-safe: re-running skips finished episodes), stop vllm, optionally drop
# the weights (CLEAN_WEIGHTS=1) so the next 67 GB model fits. Weights are the ONLY thing this script deletes:
# the corpus, the test-set pack / crops, the split files and the ontology db stay (Amber 2026-09-12).
#
# Requires setup_node.sh's layout. Keys come from $WORKSPACE/.baseline_env. Logs: $WORKSPACE/runs/logs/.
# Two nodes can split the ARMS list; the outputs (Eval/runs/baselines/<arm>/pass<s>/<segment>/) are merged by
# copying the arm directories side by side before judge_and_score.sh.
# =============================================================================
set -euo pipefail
WORKSPACE="${WORKSPACE:-/workspace}"
CODE="${CODE:-$WORKSPACE/TrustMed-RL}"
VENV="${VENV:-$WORKSPACE/vllm027}"
HULU_VENV="${HULU_VENV:-$WORKSPACE/vllm-hulu}"          # Hulu-Med's own vLLM fork (see README.md, section Hulu-Med)
ARMS="${ARMS:-medgemma-27b-it lingshu-32b qwen3-vl-32b-instruct medvlthinker-32b-rl-m23k healthgpt-pro-27b hulu-med-32b}"
PASSES="${PASSES:-0,1,2}"
GPUS="${GPUS:-0,1}"
TP="${TP:-}"                                             # empty = the matrix's tp (2 for every 27-32B arm)
PORT="${PORT:-8000}"
SEARCH_URL="${SEARCH_URL:-http://127.0.0.1:8130}"
SMOKE="${SMOKE:-}"                                       # N = --smoke N (dress rehearsal)
CLEAN_WEIGHTS="${CLEAN_WEIGHTS:-0}"
GPU_DESC="${GPU_DESC:-$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/^NVIDIA //') x$(echo "$GPUS" | tr ',' '\n' | wc -l)}"
export HF_HOME="${HF_HOME:-$WORKSPACE/hf}" HF_HUB_ENABLE_HF_TRANSFER=1
export TRUSTMED_ONTOLOGY_DB="${TRUSTMED_ONTOLOGY_DB:-$CODE/Eval/code/ontology_local.db}"
export TRUSTMED_PANEL_DIR="${TRUSTMED_PANEL_DIR:-$CODE/Image}"
LOGS="$WORKSPACE/runs/logs"; mkdir -p "$LOGS"
log() { echo "[arms $(date -u +%FT%TZ)] $*" | tee -a "$LOGS/run_arms.log"; }

set -a; . "$WORKSPACE/.baseline_env"; set +a
: "${OPENAI_API_KEY:?fill $WORKSPACE/.baseline_env}" "${VLLM_API_KEY:?fill $WORKSPACE/.baseline_env}"
export PATH="$VENV/bin:$PATH"
cd "$CODE/Eval/code"

# ---- search server (the frozen contract) on this node ---------------------------------------------
if ! curl -sf -m 5 "$SEARCH_URL/health" >/dev/null 2>&1; then
  log "search server not up at $SEARCH_URL -> starting GRPO/search/serve_search.sh"
  ( cd "$CODE/GRPO/search" && MEDICAL_SEARCH_LOCAL_ROOT="$WORKSPACE/corpus/local_corpus" PORT="${SEARCH_URL##*:}" \
      nohup bash serve_search.sh > "$LOGS/serve_search.log" 2>&1 < /dev/null & )
  for i in $(seq 1 180); do curl -sf -m 5 "$SEARCH_URL/health" >/dev/null 2>&1 && break; sleep 5; done
fi
python baselines/search_contract.py check --url "$SEARCH_URL"     # refuses a server off the GiGPO contract

stop_vllm() {
  if [ -f "$LOGS/vllm.pid" ]; then
    local pid; pid=$(cat "$LOGS/vllm.pid")
    kill "$pid" 2>/dev/null || true
    for i in $(seq 1 60); do kill -0 "$pid" 2>/dev/null || break; sleep 2; done
    kill -9 "$pid" 2>/dev/null || true; rm -f "$LOGS/vllm.pid"
  fi
  # tensor-parallel workers are separate processes: wait until the GPUs are free
  for i in $(seq 1 60); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ "${used:-0}" -lt 2000 ] && break; sleep 5
  done
}
trap stop_vllm EXIT

for ARM in $ARMS; do
  log "===== $ARM: passes $PASSES on GPUs $GPUS ($GPU_DESC)"
  venv="$VENV"; [ "$ARM" = "hulu-med-32b" ] && venv="$HULU_VENV"
  [ -x "$venv/bin/vllm" ] || { log "no vllm in $venv -- skipping $ARM (Hulu-Med needs its fork venv: README.md)"; continue; }
  stop_vllm
  python baselines/serve.py render --arm "$ARM" --gpus "$GPUS" ${TP:+--tp "$TP"} --port "$PORT" --venv "$venv" \
      --hf-home "$HF_HOME" --out "$WORKSPACE/serve_$ARM.sh"
  ( cd "$WORKSPACE" && nohup bash "serve_$ARM.sh" > "$LOGS/serve_$ARM.out" 2>&1 < /dev/null & echo $! > "$LOGS/vllm.pid" )
  python baselines/serve.py wait --arm "$ARM" --base-url "http://127.0.0.1:$PORT/v1" --timeout 3600
  python baselines/serve.py smoke --arm "$ARM" --base-url "http://127.0.0.1:$PORT/v1" > "$LOGS/smoke_$ARM.json" \
      || { log "SMOKE FAILED for $ARM (see $LOGS/smoke_$ARM.json) -- arm skipped"; stop_vllm; continue; }
  python baselines/serve.py endpoint --arm "$ARM" --base-url "http://127.0.0.1:$PORT/v1" --gpu "$GPU_DESC" > /dev/null
  python baselines/run_arm.py --arm "$ARM" --passes "$PASSES" --search-url "$SEARCH_URL" --yes ${SMOKE:+--smoke "$SMOKE"} \
      2>&1 | tee -a "$LOGS/run_$ARM.log" || log "run_arm exit $? for $ARM (re-run resumes)"
  stop_vllm
  if [ "$CLEAN_WEIGHTS" = 1 ]; then
    repo=$(python - "$ARM" <<'PYEOF'
import sys, common as C
print(C.get_arm(C.load_matrix(), sys.argv[1])["hf_repo"])
PYEOF
)
    rm -rf "$HF_HOME/hub/models--${repo//\//--}" && log "weights of $repo removed"
  fi
  log "===== $ARM done"
done
log "ALL DONE: $ARMS. Next: baselines/cluster/judge_and_score.sh (any machine holding Eval/runs/baselines + the keys)"
