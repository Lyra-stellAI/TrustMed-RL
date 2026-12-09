#!/usr/bin/env bash
# Box-side follow-on for box 51290019 (2026-09-24): after the RL pair (new contract) finishes, run the legacy-contract
# extra passes (pass1 + pass2) for the baselines that lack them, largest value first:
#   1. healthgpt-pro-27b  (tp2, already in the HF cache at /workspace/hf)      -> /workspace/runs_ood_legacy
#   2. qwen3-vl-2b-instruct + qwen3-vl-2b-sft-seed1 as a tp1 pair              -> /workspace/runs_ood_legacy
# Downloads the two 2B checkpoints while the RL pair is still running. Log: /workspace/replay_logs_B_followon.log
set -uo pipefail
export HF_HOME=/workspace/hf
VENV=/workspace/vllm027
LOGS=/workspace/replay_logs
PAIR_LOG=/workspace/replay_logs_B_pair.log
log(){ echo "[$(date +%T)] $*"; }

dl(){ # dl <repo> <dest>
  local repo=$1 dest=$2
  [ -f $dest/config.json ] && { log "have $dest"; return; }
  $VENV/bin/hf download "$repo" --local-dir "$dest" > $LOGS/dl_$(basename $dest).log 2>&1
  [ -f $dest/config.json ] && log "ok $dest" || { log "FAILED $dest"; tail -3 $LOGS/dl_$(basename $dest).log; }
}
log "downloading the 2B checkpoints"
dl Qwen/Qwen3-VL-2B-Instruct /workspace/ckpt/qwen3vl_2b &
dl Lyra-stellAI/TrustMed-Qwen3-VL-2B-SFT-seed1 /workspace/ckpt/qwen3vl_2b_sft_s1 &
wait
df -h /workspace | tail -1

log "waiting for PAIR_DONE in $PAIR_LOG"
while ! grep -q PAIR_DONE $PAIR_LOG 2>/dev/null; do sleep 30; done
log "RL pair done; starting HealthGPT legacy passes 1+2 (tp2)"
cd /workspace/upload
OOD_OUT=/workspace/runs_ood_legacy bash run_arms2.sh bighealthgpt-pro-27b lintw/HealthGPT-Pro-27B 3 1 1 \
  --default-chat-template-kwargs '{"enable_thinking": false}' --max-num-batched-tokens 16384
log "HealthGPT done; starting the 2B pair legacy passes 1+2"
OOD_LEGACY_PAIR=1 OOD_OUT=/workspace/runs_ood_legacy bash run_arms2.sh pairqwen3-vl-2b-instruct /workspace/ckpt/qwen3vl_2b \
  qwen3-vl-2b-sft-seed1 /workspace/ckpt/qwen3vl_2b_sft_s1 3 1
log "FOLLOWON_DONE"
