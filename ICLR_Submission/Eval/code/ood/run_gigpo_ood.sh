#!/usr/bin/env bash
# Serve a merged HF checkpoint with vLLM, then run the OOD corpora through it
# (default medqa + nejm; OOD_DATASETS="medqa nejm mtmeddialog" adds MTMedDialog).
# Defaults to the v6b step-32 GiGPO policy (public repo).
#
#   bash ood/run_gigpo_ood.sh                      # download + serve + 3 passes x 2 corpora
#   bash ood/run_gigpo_ood.sh --serve-only         # just bring the model up
#   bash ood/run_gigpo_ood.sh --run-only           # model already served on $PORT
#
# Switching arms is environment variables only; this file does not change:
#   HF_CKPT=Lyra-stellAI/<repo> CKPT_SUBDIR=<folder> ARM=<arm-id> bash ood/run_gigpo_ood.sh
#   CKPT_SUBDIR='' means the weights sit at the repo root (the SFT layout).
#
# The serve flags are the ones baselines/serve.py renders for the 8B arms of
# the main table (bf16, 32k context, prefix caching, 8 images per prompt,
# Qwen-VL pixel cap) -- the decode stack has to be identical across arms or
# the OOD table is not comparable with the main one.
set -uo pipefail

HF_CKPT="${HF_CKPT:-Lyra-stellAI/TrustMed-GiGPO-8B-first32-v6b-seed1}"
CKPT_SUBDIR="${CKPT_SUBDIR:-merged}"
ARM="${ARM:-TrustMed-GiGPO-8B-v6b-step32}"
LOCAL_DIR="${LOCAL_DIR:-$HOME/ckpt/$ARM}"
PORT="${PORT:-8000}"
TP="${TP:-$(python3 -c 'import torch;print(torch.cuda.device_count() or 1)' 2>/dev/null || echo 1)}"
PASSES="${PASSES:-3}"
WORKERS="${WORKERS:-24}"
DATASETS="${OOD_DATASETS:-medqa nejm}"
STATE_DIR="${STATE_DIR:-$HOME/ood_serve}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # .../code/ood
CODE="$(dirname "$HERE")"
ROOT="$(dirname "$CODE")"

MODE="all"
case "${1-}" in
  --serve-only) MODE=serve ;;
  --run-only)   MODE=run ;;
  "")           ;;
  *) echo "unknown argument: $1 (only --serve-only / --run-only)" >&2; exit 2 ;;
esac

# The standardized patient is gpt-4.1-mini, exactly as in the main table.
if [ "$MODE" != "serve" ] && [ -z "${OPENAI_API_KEY-}" ] && [ ! -f "$ROOT/.env" ]; then
  echo "ERROR: OPENAI_API_KEY is unset; the standardized patient cannot run." >&2
  exit 2
fi
export VLLM_API_KEY="${VLLM_API_KEY:-ood-local}"
export DOCTOR_API_KEY="${DOCTOR_API_KEY:-$VLLM_API_KEY}"

# ---------------------------------------------------------------- corpora
if [ "$MODE" != "serve" ]; then
  for DS in $DATASETS; do
    [ -f "$ROOT/data/ood/${DS}_profiles.jsonl" ] || {
      echo "Missing $ROOT/data/ood/${DS}_profiles.jsonl (ships with the package)." >&2; exit 2; }
  done
  IMAGES="${OOD_IMAGES:-$ROOT/images_ood/nejm}"
  N=$(find "$IMAGES" -type f 2>/dev/null | wc -l)
  if [[ " $DATASETS " == *" nejm "* ]] && [ "$N" -lt 101 ]; then
    echo "NEJM figures: $N under $IMAGES (need 101). Fetch first:" >&2
    echo "  cd $CODE && python ood/fetch_nejm_images.py --profiles ../data/ood/nejm_profiles.jsonl --images-dir $IMAGES" >&2
    exit 2
  fi
fi

# ---------------------------------------------------------------- serve
if [ "$MODE" != "run" ]; then
  mkdir -p "$STATE_DIR"
  if curl -sf "http://127.0.0.1:$PORT/v1/models" -H "Authorization: Bearer $VLLM_API_KEY" >/dev/null 2>&1; then
    echo "vLLM is already listening on port $PORT; skipping serve."
  else
    if [ ! -d "$LOCAL_DIR" ]; then
      # empty CKPT_SUBDIR = weights at the repo root; set = pull just that folder
      echo "downloading $HF_CKPT${CKPT_SUBDIR:+/$CKPT_SUBDIR} -> $LOCAL_DIR"
      if [ -n "$CKPT_SUBDIR" ]; then
        hf download "$HF_CKPT" --include "$CKPT_SUBDIR/*" \
          --local-dir "$LOCAL_DIR.staging" || exit 1
        mv "$LOCAL_DIR.staging/$CKPT_SUBDIR" "$LOCAL_DIR"
        rm -rf "$LOCAL_DIR.staging"
      else
        hf download "$HF_CKPT" --local-dir "$LOCAL_DIR.staging" || exit 1
        mv "$LOCAL_DIR.staging" "$LOCAL_DIR"
      fi
    fi
    [ -f "$LOCAL_DIR/config.json" ] || {
      echo "ERROR: no config.json under $LOCAL_DIR -- not a directly servable merged model." >&2
      exit 2; }

    echo "serving $LOCAL_DIR as arm '$ARM' on port $PORT, tensor-parallel $TP"
    VLLM_ATTENTION_BACKEND=FLASH_ATTN VLLM_USE_FLASHINFER_SAMPLER=0 setsid nohup vllm serve "$LOCAL_DIR" \
      --served-model-name "$ARM" --host 0.0.0.0 --port "$PORT" \
      --api-key "$VLLM_API_KEY" --tensor-parallel-size "$TP" \
      --dtype bfloat16 --max-model-len 32768 --max-num-seqs 64 \
      --gpu-memory-utilization 0.92 --enable-prefix-caching \
      --limit-mm-per-prompt '{"image":8}' \
      --mm-processor-kwargs '{"max_pixels":1003520}' \
      > "$STATE_DIR/$ARM.log" 2>&1 < /dev/null &
    echo $! > "$STATE_DIR/$ARM.pid"

    echo -n "waiting for the model"
    for _ in $(seq 1 120); do          # an 8B bf16 cold start takes 2-5 minutes
      if curl -sf "http://127.0.0.1:$PORT/v1/models" \
           -H "Authorization: Bearer $VLLM_API_KEY" >/dev/null 2>&1; then
        echo " -> up"; break
      fi
      if ! kill -0 "$(cat "$STATE_DIR/$ARM.pid")" 2>/dev/null; then
        echo; echo "vLLM exited; tail of its log:" >&2
        tail -20 "$STATE_DIR/$ARM.log" >&2; exit 1
      fi
      echo -n .; sleep 10
    done
    curl -sf "http://127.0.0.1:$PORT/v1/models" \
      -H "Authorization: Bearer $VLLM_API_KEY" >/dev/null 2>&1 || {
      echo "still not ready after 20 minutes; tail of its log:" >&2
      tail -20 "$STATE_DIR/$ARM.log" >&2; exit 1; }
  fi
  [ "$MODE" = "serve" ] && { echo "served: $ARM at http://127.0.0.1:$PORT/v1"; exit 0; }
fi

# ---------------------------------------------------------------- run
echo
echo "arm=$ARM  corpora=$DATASETS  passes=$PASSES  workers=$WORKERS"
echo "search=${SEARCH_URL:-<off -- must match every other arm and the main table>}"
echo
OOD_DATASETS="$DATASETS" bash "$HERE/run_arm.sh" "$ARM" "http://127.0.0.1:$PORT/v1" "$PASSES" "$WORKERS"

echo
echo "scoring (the whole runs_ood tree, protocol v2-41mini = gpt-4.1-mini-v2 + ontology floor):"
echo "  cd $CODE && python ood/score_ood.py --runs ../runs_ood --dry-run   # count + estimate"
echo "  cd $CODE && TRUSTMED_ONTOLOGY_DB=\$PWD/../ontology_local.db python ood/score_ood.py --runs ../runs_ood"
echo
echo "stop the server when done: kill \$(cat $STATE_DIR/$ARM.pid)"
