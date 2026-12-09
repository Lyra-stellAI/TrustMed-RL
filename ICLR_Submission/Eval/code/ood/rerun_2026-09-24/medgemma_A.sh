#!/usr/bin/env bash
# Box 52351094: after the detached Lingshu run finishes (BIG_DONE lingshu-32b in replay_logs_laneA3.log), download
# MedGemma-27B-it and run its 20-turn pass 1 ONLY (box 52540164 runs pass 2). Then delete the Lingshu weights.
#   nohup bash /workspace/upload/medgemma_A.sh > /workspace/replay_logs_medgemmaA.log 2>&1 &
set -uo pipefail
export HF_HOME=/workspace/hf NCCL_NVLS_ENABLE=0 NCCL_DEBUG=WARN
VENV=/workspace/vllm027; LOGS=/workspace/replay_logs
log(){ echo "[$(date +%T)] $*"; }
export HF_TOKEN="$(cat $HF_HOME/token)"
log "downloading MedGemma while Lingshu finishes"
[ -f /workspace/ckpt/medgemma-27b-it/config.json ] || $VENV/bin/hf download google/medgemma-27b-it --local-dir /workspace/ckpt/medgemma-27b-it > $LOGS/dl_medgemma.log 2>&1
[ -f /workspace/ckpt/medgemma-27b-it/config.json ] && log "   ok medgemma" || { log "MedGemma download FAILED"; tail -3 $LOGS/dl_medgemma.log; exit 1; }
log "waiting for Lingshu"
while ! grep -q "BIG_DONE lingshu-32b" /workspace/replay_logs_laneA3.log 2>/dev/null; do sleep 30; done
rm -rf /workspace/ckpt/lingshu-32b
for i in $(seq 1 30); do used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}'); [ "$used" -lt 1500 ] && break; sleep 5; done
log "MedGemma pass 1 (legacy20)"
cd /workspace/upload && OOD_OUT=/workspace/runs_ood_legacy WORKERS=96 bash run_arms2.sh big medgemma-27b-it /workspace/ckpt/medgemma-27b-it 2 1 1 \
  --max-num-seqs 96 --max-num-batched-tokens 16384
log "MEDGEMMA_A_DONE"
