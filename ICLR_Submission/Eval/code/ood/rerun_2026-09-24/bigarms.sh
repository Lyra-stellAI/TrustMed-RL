#!/usr/bin/env bash
# Box chain (2026-09-25, Amber 20:55 EDT "finish three passes on all of these models"): 20-turn (legacy) passes 1+2 on
# MedQA + NEJM for the arms that only have pass0. Order: the RL pair first (tp1 each), then the big arms one at a time
# (tp2), each downloaded just before its run and deleted after it (disk is tight). Idempotent per arm: an arm whose
# pass2 NEJM file is complete (101 lines) is skipped. Env: ARMS="a b c" to restrict, SKIP_PAIR=1 to skip the RL pair.
#   nohup bash bigarms.sh > /workspace/replay_logs_bigarms.log 2>&1 &
set -uo pipefail
CODE=/workspace/gate_replay/TrustMed-RL
VENV=/workspace/vllm027
UP=/workspace/upload
export HF_HOME=/workspace/hf NCCL_NVLS_ENABLE=0 NCCL_DEBUG=WARN
export OOD_OUT=/workspace/runs_ood_legacy
LOGS=/workspace/replay_logs; mkdir -p $LOGS /workspace/ckpt $OOD_OUT
log(){ echo "[$(date +%T)] $*"; }
cp ~/.cache/huggingface/token $HF_HOME/token 2>/dev/null; chmod 600 $HF_HOME/token 2>/dev/null
export HF_TOKEN="$(cat $HF_HOME/token)"

done_arm(){ # done_arm <arm>: both passes complete on both corpora
  [ "$(wc -l < $OOD_OUT/nejm/$1/pass2/trajectories.jsonl 2>/dev/null || echo 0)" -ge 101 ] &&
  [ "$(wc -l < $OOD_OUT/medqa/$1/pass2/trajectories.jsonl 2>/dev/null || echo 0)" -ge 214 ]
}

# ---- 0. search corpus (resumable pull) + server on :8130 -------------------------------------------------------------
log "0. corpus + search"
for s in pubmed statpearls textbooks; do [ -f /workspace/corpus/local_corpus/$s/manifest.json ] || NEED=1; done
if [ "${NEED:-0}" = 1 ]; then
  PYTHON=$VENV/bin/python HF_WORKERS=16 SOURCES=pubmed,statpearls,textbooks MEDICAL_SEARCH_LOCAL_ROOT=/workspace/corpus/local_corpus \
    bash $CODE/GRPO/search/pull_prebuilt.sh > $LOGS/corpus_pull.log 2>&1 || { log "corpus pull FAILED"; tail -5 $LOGS/corpus_pull.log; exit 1; }
fi
ls /workspace/corpus/local_corpus/
$VENV/bin/python -c "import faiss, bm25s, numba, fastapi, uvicorn" 2>/dev/null || $VENV/bin/pip install -q faiss-cpu bm25s numba fastapi uvicorn sentence-transformers >> $LOGS/pip_search.log 2>&1
if ! curl -sf http://127.0.0.1:8130/health >/dev/null 2>&1; then
  ( cd $CODE/GRPO/search && PATH=$VENV/bin:$PATH MEDICAL_SEARCH_LOCAL_ROOT=/workspace/corpus/local_corpus \
    SOURCES=pubmed_local,statpearls_local,textbooks_local CUDA_VISIBLE_DEVICES="" setsid nohup bash serve_search.sh \
    > $LOGS/search_server.log 2>&1 < /dev/null & )
  for i in $(seq 1 90); do curl -sf http://127.0.0.1:8130/health >/dev/null 2>&1 && break; sleep 10; done
fi
( cd $CODE/GRPO/search && $VENV/bin/python search_contract.py check --url http://127.0.0.1:8130 ) || { log "CONTRACT CHECK FAILED"; exit 1; }
rm -rf $HF_HOME/hub/datasets--Lyra-stellAI--trustmed-medical-retrieval-2026-07 2>/dev/null   # the pull's cache copy, not needed after staging
df -h /workspace | tail -1

dl(){ # dl <repo> <subdir|''> <dest>
  local repo=$1 sub=$2 dest=$3
  [ -f $dest/config.json ] && { log "   have $dest"; return 0; }
  if [ -n "$sub" ]; then
    $VENV/bin/hf download "$repo" --include "$sub/*" --local-dir "$dest.stage" > $LOGS/dl_$(basename $dest).log 2>&1 && mv "$dest.stage/$sub" "$dest" && rm -rf "$dest.stage"
  else
    $VENV/bin/hf download "$repo" --local-dir "$dest" > $LOGS/dl_$(basename $dest).log 2>&1
  fi
  [ -f $dest/config.json ] && { log "   ok $dest"; return 0; } || { log "   FAILED $dest"; tail -2 $LOGS/dl_$(basename $dest).log; return 1; }
}

# ---- 1. the RL pair, 20-turn passes 1+2 ---------------------------------------------------------------------------
GA=qwen3-vl-8b-gigpo-seed1-v7-s240; GB=qwen3-vl-8b-grpo-seed2-v7-s256
if [ "${SKIP_PAIR:-0}" != 1 ] && ! { done_arm $GA && done_arm $GB; }; then
  log "1. RL pair (legacy20, passes 1+2)"
  dl andyjoecn/TrustMed-RL-gigpo-seed1-v7-Qwen3VL-8B global_step_240 /workspace/ckpt/gigpo_s1_s240 &
  dl andyjoecn/TrustMed-RL-grpo-seed2-v7-Qwen3VL-8B global_step_256 /workspace/ckpt/grpo_s2_s256 &
  wait
  cd $UP && OOD_LEGACY_PAIR=1 WORKERS=96 bash run_arms2.sh pair $GA /workspace/ckpt/gigpo_s1_s240 $GB /workspace/ckpt/grpo_s2_s256 3 1
  rm -rf /workspace/ckpt/gigpo_s1_s240 /workspace/ckpt/grpo_s2_s256
fi

# ---- 2. big arms one at a time (tp2): arm|repo|workers|extra vllm args -------------------------------------------------
BIG=(
  "qwen3-vl-32b-instruct|Qwen/Qwen3-VL-32B-Instruct|128|--max-num-seqs 128 --max-num-batched-tokens 16384"
  "medvlthinker-32b-rl-m23k|UCSC-VLAA/MedVLThinker-32B-RL_m23k|96|--max-num-seqs 96 --max-num-batched-tokens 16384"
  "qoq-med-vl-32b|ddvd233/QoQ-Med-VL-32B|96|--max-num-seqs 128 --max-num-batched-tokens 16384"
  "lingshu-32b|lingshu-medical-mllm/Lingshu-32B|160|--max-num-seqs 192 --max-num-batched-tokens 16384"
  "medgemma-27b-it|google/medgemma-27b-it|96|--max-num-seqs 96 --max-num-batched-tokens 16384"
)
for spec in "${BIG[@]}"; do
  IFS='|' read -r arm repo workers extra <<< "$spec"
  if [ -n "${ARMS:-}" ] && ! grep -qw "$arm" <<< "$ARMS"; then continue; fi
  if done_arm "$arm"; then log "skip $arm (done)"; continue; fi
  log "2. $arm"
  df -h /workspace | tail -1
  dl "$repo" "" /workspace/ckpt/$arm || continue
  cd $UP && WORKERS=$workers bash run_arms2.sh big "$arm" /workspace/ckpt/$arm 3 1 1 $extra
  rm -rf /workspace/ckpt/$arm
  log "   $arm finished; weights deleted"
done
log "BIGARMS_DONE"
