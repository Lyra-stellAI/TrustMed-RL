#!/usr/bin/env bash
# Box 51290019 (2026-09-24): HealthGPT-Pro-27B legacy (20-turn) passes 1+2 on MedQA + NEJM, tp2, after the 2B-SFT arm
# finishes (or at the cutoff). The first attempt at 23:11 UTC died with "NCCL error: unhandled cuda error" because the RL
# pair's vLLM workers were still releasing the GPUs; this waits for both GPUs to be empty and retries once with P2P off.
set -uo pipefail
export HF_HOME=/workspace/hf
LOGS=/workspace/replay_logs
CUTOFF="${CUTOFF:-23:50}"                 # UTC HH:MM: stop waiting for the 2B-SFT arm at this time
log(){ echo "[$(date +%T)] $*"; }

log "waiting for the 2B-SFT arm (cutoff $CUTOFF UTC)"
while pgrep -f "[r]un_arm.sh qwen3-vl-2b-sft-seed1" >/dev/null; do
  [ "$(date -u +%H:%M)" \> "$CUTOFF" ] && { log "cutoff reached, stopping the 2B-SFT arm"; break; }
  sleep 30
done
pkill -f "[r]un_arm.sh qwen3-vl-2b-sft-seed1"; pkill -f "[r]un_ood.py --dataset [a-z]* --doctor-model qwen3-vl-2b"
pkill -f "[v]llm serve /workspace/ckpt/qwen3vl_2b"; sleep 5; pkill -9 -f "[v]llm serve /workspace/ckpt/qwen3vl_2b" 2>/dev/null
for i in $(seq 1 30); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}')
  [ "${used:-1}" -lt 1500 ] && break; sleep 5
done
log "GPUs free (used=${used:-?} MiB); serving HealthGPT tp2"
cd /workspace/upload
export WORKERS=160
serve_try(){ # $1 = extra env assignment string
  env $1 OOD_OUT=/workspace/runs_ood_legacy bash run_arms2.sh big healthgpt-pro-27b lintw/HealthGPT-Pro-27B 3 1 1 \
    --default-chat-template-kwargs '{"enable_thinking": false}' --max-num-batched-tokens 16384 --max-num-seqs 192
}
serve_try "NCCL_DEBUG=WARN"
if ! grep -q "BIG_DONE" $LOGS/../replay_logs_B_healthgpt.log 2>/dev/null && ! ls /workspace/runs_ood_legacy/nejm/healthgpt-pro-27b/pass2/trajectories.jsonl >/dev/null 2>&1; then
  if grep -q "NCCL error\|Engine core initialization failed" $LOGS/vllm_healthgpt-pro-27b_8000.log 2>/dev/null; then
    log "vLLM init failed; retrying with NCCL_P2P_DISABLE=1"
    pkill -f "[v]llm serve"; sleep 10
    serve_try "NCCL_P2P_DISABLE=1 NCCL_DEBUG=WARN"
  fi
fi
log "HEALTHGPT_CHAIN_DONE"
