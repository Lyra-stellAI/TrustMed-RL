#!/usr/bin/env bash
# Re-run the two MISMATCH segments (mm_modality, mm_anatomy) of the test set for a list of arms against donor bank v4.
#
#   ARMS="qwen3-vl-8b-gigpo-seed2-v7-s256 healthgpt-pro-27b" PASSES=0,1,2 bash run_mm_v4.sh
#
# Same serve -> wait -> smoke -> endpoint -> run_arm -> stop loop as run_arms.sh, with the four things that loop does not
# pass: the v2bank model matrix, the v4 manifest, a NEW out-root (run_arm is resume-safe and would otherwise see the old
# 125/125 mm trajectories as done), and an explicit endpoint file. Clean segments are not re-run (a bank change does not
# touch them). API arms (gpt-4o, gpt-5) need no vLLM: run them with SERVE=0 on any machine with the keys.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE="$(cd "$HERE/.." && pwd)"          # Eval/code/baselines
EVAL="$(cd "$CODE/../.." && pwd)"       # Eval
V2ROOT="$EVAL/runs/baselines_v2bank"
OUT_ROOT="${OUT_ROOT:-$EVAL/runs/baselines_v4bank}"
MATRIX="${MATRIX:-$V2ROOT/model_matrix_v2bank.json}"
MANIFEST="${MANIFEST:-$V2ROOT/data/mismatch_manifest_v4.json}"
FROZEN="${FROZEN:-$EVAL/runs/baselines/frozen_inputs}"   # test.parquet / test_profiles.parquet / panel_assets.parquet
PROFILES="${PROFILES:-$FROZEN/test_profiles.parquet}"
SPLIT="${SPLIT:-$FROZEN/test.parquet}"
ENDPOINTS="${ENDPOINTS:-$EVAL/runs/baselines/endpoints}"
PASSES="${PASSES:-0,1,2}"
SEGMENTS="${SEGMENTS:-mm_modality,mm_anatomy}"
SERVE="${SERVE:-1}"
PORT="${PORT:-18000}"
GPUS="${GPUS:-0,1}"
TP="${TP:-1}"
SEARCH_URL="${SEARCH_URL:?set SEARCH_URL (the medical search service, never off)}"
PY="${PY:-python}"
: "${ARMS:?set ARMS='arm1 arm2 ...'}"

mkdir -p "$OUT_ROOT/logs" "$OUT_ROOT/data"
# the runner resolves a RELATIVE gate_bank_dir against <manifest dir>/.. : keep the manifest under <out-root>/data and the
# bank under <out-root>/corruption/integrity_gate_v4 (symlink or copy from the v2bank tree)
[ -f "$OUT_ROOT/data/mismatch_manifest_v4.json" ] || cp "$MANIFEST" "$OUT_ROOT/data/mismatch_manifest_v4.json"
[ -f "${MANIFEST%.json}.sha256" ] && cp -f "${MANIFEST%.json}.sha256" "$OUT_ROOT/data/mismatch_manifest_v4.sha256" || true   # run_arm checks <manifest>.with_suffix(.sha256)
if [ ! -d "$OUT_ROOT/corruption/integrity_gate_v4" ]; then
  mkdir -p "$OUT_ROOT/corruption"
  ln -s "$V2ROOT/corruption/integrity_gate_v4" "$OUT_ROOT/corruption/integrity_gate_v4" 2>/dev/null \
    || cp -r "$V2ROOT/corruption/integrity_gate_v4" "$OUT_ROOT/corruption/integrity_gate_v4"
fi
for f in test.parquet test_profiles.parquet panel_assets.parquet; do
  [ -f "$OUT_ROOT/data/$f" ] || ln -s "$FROZEN/$f" "$OUT_ROOT/data/$f" 2>/dev/null || cp "$FROZEN/$f" "$OUT_ROOT/data/$f"
done

stop_vllm() { pkill -f "vllm serve" 2>/dev/null || true; sleep 5; }

for ARM in $ARMS; do
  LOG="$OUT_ROOT/logs/$ARM.mm_v4.log"
  echo "[$(date -u +%FT%TZ)] arm $ARM passes $PASSES segments $SEGMENTS" | tee -a "$LOG"
  EP="$ENDPOINTS/$ARM.json"
  if [ "$SERVE" = "1" ]; then
    stop_vllm
    "$PY" "$CODE/serve.py" render --arm "$ARM" --matrix "$MATRIX" --port "$PORT" --gpus "$GPUS" --tp "$TP" > "$OUT_ROOT/logs/serve_$ARM.sh"
    nohup bash "$OUT_ROOT/logs/serve_$ARM.sh" > "$OUT_ROOT/logs/vllm_$ARM.log" 2>&1 &
    "$PY" "$CODE/serve.py" wait --arm "$ARM" --port "$PORT" --timeout 2400
    "$PY" "$CODE/serve.py" smoke --arm "$ARM" --matrix "$MATRIX" --port "$PORT"
    "$PY" "$CODE/serve.py" endpoint --arm "$ARM" --matrix "$MATRIX" --runs "$OUT_ROOT" --base-url "http://127.0.0.1:$PORT/v1" --gpu "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) x$(nvidia-smi -L | wc -l)"
    EP="$OUT_ROOT/endpoints/$ARM.json"
  fi
  "$PY" "$CODE/run_arm.py" --arm="$ARM" --passes "$PASSES" --segments "$SEGMENTS" \
      --matrix "$MATRIX" --manifest "$OUT_ROOT/data/mismatch_manifest_v4.json" --out-root "$OUT_ROOT" \
      --profiles "$OUT_ROOT/data/test_profiles.parquet" --split "$OUT_ROOT/data/test.parquet" \
      --endpoint "$EP" --search-url "$SEARCH_URL" --yes 2>&1 | tee -a "$LOG"
  [ "$SERVE" = "1" ] && stop_vllm
  echo "[$(date -u +%FT%TZ)] arm $ARM done" | tee -a "$LOG"
done
echo "ALL ARMS DONE: $ARMS"
