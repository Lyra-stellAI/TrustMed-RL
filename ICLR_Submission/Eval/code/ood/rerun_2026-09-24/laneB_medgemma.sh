#!/usr/bin/env bash
# Box 52540164 (Amber 05:10 EDT: "separate the task to this"): MedGemma-27B-it 20-turn pass 2 only (box A does pass 1).
# The box has /workspace/vllm312 (python 3.12, vLLM 0.27.1) but no code tree / corpus. Steps: code + data, runner deps,
# corpus pull + search server (bigarms.sh step 0 with no arms), MedGemma download, pass 2, done.
#   nohup bash /workspace/upload/laneB_medgemma.sh > /workspace/laneB.log 2>&1 &
set -uo pipefail
export VENV=/workspace/vllm312 HF_HOME=/workspace/hf NCCL_NVLS_ENABLE=0 NCCL_DEBUG=WARN
UP=/workspace/upload
LOGS=/workspace/replay_logs; mkdir -p $LOGS
log(){ echo "[$(date +%T)] $*"; }
cd $UP
sed -i 's/\r$//' *.sh env.txt hf_token.txt
sed -i "s#^VENV=/workspace/vllm027#VENV=${VENV}#" run_arms.sh bigarms.sh bootstrap_new.sh deploy_box.sh
cp run_arms.sh run_arms2.sh
log "1. code + data (bootstrap_new.sh, no handover)"
NO_HANDOVER=1 bash bootstrap_new.sh || { log "bootstrap FAILED"; exit 1; }
log "2. runner + search deps into $VENV"
export PATH=/opt/conda/bin:$HOME/.local/bin:$PATH      # uv venv: no pip inside, use uv
uv pip install --python $VENV/bin/python python-dotenv pandas openai requests tqdm hf_transfer "huggingface_hub[cli]" \
  faiss-cpu bm25s numba fastapi uvicorn sentence-transformers >> $LOGS/pip_laneB.log 2>&1 || log "   uv pip returned non-zero (see pip_laneB.log)"
$VENV/bin/python -c "import dotenv, pandas, openai, faiss, bm25s, numba, fastapi, uvicorn; print('deps ok')" || { log "deps missing"; exit 1; }
log "3. corpus + search server (bigarms step 0)"
SKIP_PAIR=1 ARMS=none bash bigarms.sh || { log "corpus/search FAILED"; exit 1; }
log "4. MedGemma download"
export HF_TOKEN="$(cat $HF_HOME/token)"
[ -f /workspace/ckpt/medgemma-27b-it/config.json ] || $VENV/bin/hf download google/medgemma-27b-it --local-dir /workspace/ckpt/medgemma-27b-it > $LOGS/dl_medgemma.log 2>&1
[ -f /workspace/ckpt/medgemma-27b-it/config.json ] || { log "MedGemma download FAILED"; tail -3 $LOGS/dl_medgemma.log; exit 1; }
log "5. MedGemma pass 2 (legacy20)"
OOD_OUT=/workspace/runs_ood_legacy WORKERS=96 bash run_arms2.sh big medgemma-27b-it /workspace/ckpt/medgemma-27b-it 3 2 1 \
  --max-num-seqs 96 --max-num-batched-tokens 16384
log "LANEB_DONE"
