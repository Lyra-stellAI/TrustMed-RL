#!/usr/bin/env bash
# Box-side setup for the MedQA + NEJM rerun (2026-09-24). Run as root on a 2x H100 box that already has
# /workspace/vllm027 (vLLM 0.27.1) and /workspace/gate_replay/TrustMed-RL (code tree). Idempotent.
#   bash deploy_box.sh            # everything: code, .env, profiles, images, corpus, search server, checkpoints
set -uo pipefail
CODE=/workspace/gate_replay/TrustMed-RL
UP=/workspace/upload                     # what the host scp'd: eval_code.tgz search_pkg.tgz nejm_images.tgz env.txt hf_token.txt
VENV=/workspace/vllm027
PY=$VENV/bin/python
export HF_HOME=/workspace/hf
mkdir -p /workspace/ckpt /workspace/replay_logs /workspace/runs_ood_wk /workspace/corpus
log(){ echo "[$(date +%T)] $*"; }

# 1. code: Eval/code (patched runner) + GRPO/search (server package) + profiles
log "1. code"
tar -xzf $UP/eval_code.tgz -C $CODE/Eval/            # -> Eval/code/...
tar -xzf $UP/search_pkg.tgz -C $CODE/                # -> GRPO/search/...
tar -xzf $UP/search_local_corpus.tgz -C $CODE/       # -> GRPO/search/medical_search/local_corpus/ (missed twice on 09-24: server dies with ModuleNotFoundError)
mkdir -p $CODE/Eval/data/ood $CODE/Eval/images_ood
cp $UP/medqa_profiles.jsonl $UP/nejm_profiles.jsonl $CODE/Eval/data/ood/
tar -xzf $UP/nejm_images.tgz -C $CODE/Eval/images_ood/   # -> images_ood/nejm/*
n=$(find $CODE/Eval/images_ood/nejm -type f | wc -l); log "   nejm figures: $n"
# the host worktree is CRLF (git ls-files --eol: i/lf w/crlf); bash chokes on \r, so strip it from everything we run
grep -rl $'\r' $CODE/Eval/code --include='*.sh' --include='*.py' 2>/dev/null | xargs -r sed -i 's/\r$//'
sed -i 's/\r$//' $UP/env.txt $UP/hf_token.txt $UP/*.sh 2>/dev/null

# 2. secrets: .env at the bundle root (run_arm.sh reads $ROOT/.env), HF token
cp $UP/env.txt $CODE/Eval/.env
mkdir -p ~/.cache/huggingface && cp $UP/hf_token.txt ~/.cache/huggingface/token && chmod 600 ~/.cache/huggingface/token
export HF_TOKEN="$(cat ~/.cache/huggingface/token)"

# 3. search corpus (prebuilt, 3 sources) + server deps
log "3. corpus"
if [ ! -f /workspace/corpus/local_corpus/pubmed/manifest.json ]; then
  PYTHON=$PY HF_WORKERS=16 SOURCES=pubmed,statpearls,textbooks MEDICAL_SEARCH_LOCAL_ROOT=/workspace/corpus/local_corpus \
    bash $CODE/GRPO/search/pull_prebuilt.sh > /workspace/replay_logs/corpus_pull.log 2>&1 || { log "corpus pull FAILED"; tail -5 /workspace/replay_logs/corpus_pull.log; }
fi
ls /workspace/corpus/local_corpus/ 2>/dev/null
$PY -c "import faiss, bm25s, numba" 2>/dev/null || { log "   installing search deps"; $VENV/bin/pip install -q faiss-cpu bm25s numba fastapi uvicorn sentence-transformers >> /workspace/replay_logs/pip_search.log 2>&1; }

# 4. search server on :8130 (contract-checked)
log "4. search server"
if ! curl -sf http://127.0.0.1:8130/health >/dev/null 2>&1; then
  cd $CODE/GRPO/search && PATH=$VENV/bin:$PATH MEDICAL_SEARCH_LOCAL_ROOT=/workspace/corpus/local_corpus \
    SOURCES=pubmed_local,statpearls_local,textbooks_local CUDA_VISIBLE_DEVICES="" setsid nohup bash serve_search.sh \
    > /workspace/replay_logs/search_server.log 2>&1 < /dev/null &
  for i in $(seq 1 90); do curl -sf http://127.0.0.1:8130/health >/dev/null 2>&1 && break; sleep 10; done
fi
curl -sf http://127.0.0.1:8130/health | head -c 300; echo
cd $CODE/GRPO/search && $PY search_contract.py check --url http://127.0.0.1:8130 && log "   contract OK" || log "   CONTRACT CHECK FAILED"

# 5. checkpoints (the two RL arms of the rerun + the arms that need extra passes come later)
log "5. checkpoints"
dl(){ # dl <repo> <subdir|''> <dest>
  local repo=$1 sub=$2 dest=$3
  [ -f $dest/config.json ] && { log "   have $dest"; return; }
  if [ -n "$sub" ]; then
    $VENV/bin/hf download "$repo" --include "$sub/*" --local-dir "$dest.stage" > /workspace/replay_logs/dl_$(basename $dest).log 2>&1 && mv "$dest.stage/$sub" "$dest" && rm -rf "$dest.stage"
  else
    $VENV/bin/hf download "$repo" --local-dir "$dest" > /workspace/replay_logs/dl_$(basename $dest).log 2>&1
  fi
  [ -f $dest/config.json ] && log "   ok $dest" || log "   FAILED $dest"
}
cp ~/.cache/huggingface/token $HF_HOME/token 2>/dev/null   # hf reads $HF_HOME/token when HF_HOME is set (private repos)
DL_PIDS=()
if [ "${RL_CKPTS:-1}" = "1" ]; then
  dl andyjoecn/TrustMed-RL-gigpo-seed1-v7-Qwen3VL-8B global_step_240 /workspace/ckpt/gigpo_s1_s240 & DL_PIDS+=($!)
  dl andyjoecn/TrustMed-RL-grpo-seed2-v7-Qwen3VL-8B global_step_256 /workspace/ckpt/grpo_s2_s256 & DL_PIDS+=($!)
fi
for spec in ${EXTRA_CKPTS:-}; do            # EXTRA_CKPTS="repo|subdir|dest repo||dest ..."
  IFS='|' read -r repo sub dest <<< "$spec"; dl "$repo" "$sub" "$dest" & DL_PIDS+=($!)
done
[ ${#DL_PIDS[@]} -gt 0 ] && wait "${DL_PIDS[@]}"     # NOT a bare `wait`: that also waits on the search server job (hung 22:40 UTC)
log "deploy done"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
