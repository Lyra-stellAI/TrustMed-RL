#!/usr/bin/env bash
# Box-side: serve one arm per GPU (tp1) or one arm on both GPUs (tp2) and run MedQA + NEJM passes through it.
#   bash run_arms.sh pair  <armA> <ckptA> <armB> <ckptB> <passes> [pass_start]      # two tp1 arms in parallel (new contract)
#   bash run_arms.sh big   <arm>  <ckpt>  <passes> <pass_start> [legacy20=1] [extra vllm args...]   # one tp2 arm
# Env: OOD_OUT (default /workspace/runs_ood_wk for the new contract, /workspace/runs_ood_legacy for legacy),
#      SEARCH_URL (default http://127.0.0.1:8130), WORKERS (default 96).
set -uo pipefail
CODE=/workspace/gate_replay/TrustMed-RL/Eval/code
VENV=/workspace/vllm027
export VLLM_API_KEY=ood-local DOCTOR_API_KEY=ood-local HF_HOME=/workspace/hf
export SEARCH_URL="${SEARCH_URL:-http://127.0.0.1:8130}"
export PYTHON=$VENV/bin/python
LOGS=/workspace/replay_logs; mkdir -p $LOGS
log(){ echo "[$(date +%T)] $*"; }
FLAGS=(--host 0.0.0.0 --api-key ood-local --dtype bfloat16 --max-model-len 32768 --enable-prefix-caching
       --limit-mm-per-prompt '{"image":8}' --mm-processor-kwargs '{"max_pixels":1003520}')

serve(){ # serve <arm> <ckpt> <port> <gpus> <tp> [extra...]
  local arm=$1 ckpt=$2 port=$3 gpus=$4 tp=$5; shift 5
  CUDA_VISIBLE_DEVICES=$gpus VLLM_ATTENTION_BACKEND=FLASH_ATTN VLLM_USE_FLASHINFER_SAMPLER=0 setsid nohup $VENV/bin/vllm serve "$ckpt" \
    --served-model-name "$arm" --port "$port" --tensor-parallel-size "$tp" --max-num-seqs 96 --gpu-memory-utilization 0.92 \
    "${FLAGS[@]}" "$@" > $LOGS/vllm_${arm}_$port.log 2>&1 < /dev/null &
  echo $! > $LOGS/vllm_${arm}_$port.pid
  for i in $(seq 1 120); do curl -sf "http://127.0.0.1:$port/v1/models" -H "Authorization: Bearer ood-local" >/dev/null 2>&1 && return 0; kill -0 $(cat $LOGS/vllm_${arm}_$port.pid) 2>/dev/null || { log "vLLM died: $arm"; tail -5 $LOGS/vllm_${arm}_$port.log; return 1; }; sleep 10; done
  log "vLLM not ready after 20 min: $arm"; return 1
}
runarm(){ # runarm <arm> <port> <passes> <pass_start> <out> <legacy>
  local arm=$1 port=$2 passes=$3 start=$4 out=$5 legacy=$6
  OOD_OUT=$out OOD_DATASETS="medqa nejm" PASS_START=$start OOD_LEGACY20=$legacy SEARCH_URL=$SEARCH_URL PYTHON=$PYTHON \
    bash $CODE/ood/run_arm.sh "$arm" "http://127.0.0.1:$port/v1" "$passes" "${WORKERS:-96}" > $LOGS/run_${arm}.log 2>&1
  log "run done: $arm (exit $?)"; tail -3 $LOGS/run_${arm}.log
}
stop(){ pkill -f "vllm serve" 2>/dev/null; sleep 8; }

mode=$1; shift
case "$mode" in
  pair)
    armA=$1 ckA=$2 armB=$3 ckB=$4 passes=$5 start=${6:-0}
    legacy="${OOD_LEGACY_PAIR:-0}"                      # OOD_LEGACY_PAIR=1 -> 20-turn contract (baseline extra passes)
    out="${OOD_OUT:-/workspace/runs_ood_wk}"
    log "serving $armA on GPU0:8000 and $armB on GPU1:8001 (legacy20=$legacy)"
    serve "$armA" "$ckA" 8000 0 1 & pA=$!; serve "$armB" "$ckB" 8001 1 1 & pB=$!; wait $pA; okA=$?; wait $pB; okB=$?
    [ $okA -eq 0 ] && runarm "$armA" 8000 "$passes" "$start" "$out" "$legacy" & rA=$!
    [ $okB -eq 0 ] && runarm "$armB" 8001 "$passes" "$start" "$out" "$legacy" & rB=$!
    wait; stop; log "PAIR_DONE $armA $armB" ;;
  big)
    arm=$1 ck=$2 passes=$3 start=$4 legacy=${5:-1}; shift 5
    out="${OOD_OUT:-/workspace/runs_ood_legacy}"
    log "serving $arm tp2 on :8000 (legacy20=$legacy)"
    serve "$arm" "$ck" 8000 0,1 2 "$@" || exit 1
    runarm "$arm" 8000 "$passes" "$start" "$out" "$legacy"
    stop; log "BIG_DONE $arm" ;;
  *) echo "usage: run_arms.sh pair|big ..."; exit 2 ;;
esac
