#!/usr/bin/env bash
# Gate-only replay against donor bank v4 for a list of locally served arms: serve -> wait -> smoke -> replay -> stop.
#
#   ARMS="qwen3-vl-8b-gigpo-seed2-v7-s256 healthgpt-pro-27b" bash run_gate_replay_v4.sh
#
# Needs on the box: Eval/code, Eval/runs/baselines/frozen_inputs (test_profiles.parquet, panel_assets.parquet), the crop
# tree (PANEL_DIR, default sp_consult.DEFAULT_PANEL_DIR), the historical mismatch trajectories under RUNS/<arm dir>/pass<k>/mm_*/,
# and the bank under BANK_DIR. No search service and no patient simulator: only the gate turn is re-run.
# Arm ids are MATRIX arm_ids; the trajectory folder is resolved through RUNS/arm_dirs.json like the scorer does.
# REMOVE_AFTER=1 deletes the arm's HF-cached weights when its replay is done (one model at a time on a small disk).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE="$(cd "$HERE/.." && pwd)"          # Eval/code/baselines
EVAL="$(cd "$CODE/../.." && pwd)"       # Eval
RUNS="${RUNS:-$EVAL/runs/baselines_v2bank}"
OUT_ROOT="${OUT_ROOT:-$EVAL/runs/baselines_v4bank}"
MATRIX="${MATRIX:-$RUNS/model_matrix_v2bank.json}"
BANK_DIR="${BANK_DIR:-$RUNS/corruption/integrity_gate_v4}"
FROZEN="${FROZEN:-$EVAL/runs/baselines/frozen_inputs}"
PASSES="${PASSES:-0,1,2}"
SEGMENTS="${SEGMENTS:-mm_modality,mm_anatomy}"
PORT="${PORT:-18000}"
GPUS="${GPUS:-0,1}"
WORKERS="${WORKERS:-48}"
VENV="${VENV:-}"                      # box-side virtualenv for vllm (bin/ first on PATH); HULU_VENV for hulu-med-32b
HULU_VENV="${HULU_VENV:-}"
PY="${PY:-python}"
PANEL_DIR="${PANEL_DIR:-}"
REMOVE_AFTER="${REMOVE_AFTER:-0}"
: "${ARMS:?set ARMS='arm1 arm2 ...'}"
mkdir -p "$OUT_ROOT/logs"

stop_vllm() { pkill -f "vllm serve" 2>/dev/null || true; sleep 8; }
arm_dir() { "$PY" - "$1" "$RUNS" <<'EOF'
import json, sys
from pathlib import Path
arm, runs = sys.argv[1], Path(sys.argv[2])
f = runs / "arm_dirs.json"
m = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
print(m.get(arm, arm))
EOF
}
arm_field() { "$PY" - "$1" "$MATRIX" "$2" <<'EOF'
import json, sys
arm, matrix, field = sys.argv[1], sys.argv[2], sys.argv[3]
mx = json.load(open(matrix, encoding="utf-8"))
arms = mx["arms"] if isinstance(mx, dict) and "arms" in mx else mx
a = next(x for x in arms if x["arm_id"] == arm)
v = a
for k in field.split("."):
    v = (v or {}).get(k) if isinstance(v, dict) else None
print(json.dumps(v) if isinstance(v, (dict, list)) else ("" if v is None else v))
EOF
}
remove_weights() {   # <hf_repo>: the repo dir plus the content-addressed blobs it points at (huggingface_hub >= 1.x layout)
  local REPO="$1" D="${HF_HOME:-$HOME/.cache/huggingface}/hub/models--${1//\//--}" n=0
  [ -d "$D" ] || { echo "no cache dir for $REPO"; return 0; }
  for l in "$D"/blobs/* "$D"/snapshots/*/*; do
    [ -L "$l" ] || continue
    t=$(readlink -f "$l"); case "$t" in "${HF_HOME:-$HOME/.cache/huggingface}"/hub/blobs/*) rm -f "$t" && n=$((n+1));; esac
  done
  rm -rf "$D" "${HF_HOME:-$HOME/.cache/huggingface}/hub/.locks/models--${1//\//--}"
  echo "removed $REPO ($n shared blobs)"
}

for ARM in $ARMS; do
  DIR="$(arm_dir "$ARM")"
  LOG="$OUT_ROOT/logs/$ARM.gate_replay.log"
  echo "[$(date -u +%FT%TZ)] arm $ARM (trajectories: $DIR) passes $PASSES" | tee -a "$LOG"
  stop_vllm
  TP="$(arm_field "$ARM" serve.tp)"; TP="${TP:-1}"
  venv="$VENV"; [ "$ARM" = "hulu-med-32b" ] && [ -n "$HULU_VENV" ] && venv="$HULU_VENV"
  RENDER=(--arm "$ARM" --matrix "$MATRIX" --port "$PORT" --gpus "$GPUS" --tp "$TP")
  [ -n "$venv" ] && RENDER+=(--venv "$venv")
  "$PY" "$CODE/serve.py" render "${RENDER[@]}" > "$OUT_ROOT/logs/serve_$ARM.sh"
  nohup bash "$OUT_ROOT/logs/serve_$ARM.sh" > "$OUT_ROOT/logs/vllm_$ARM.log" 2>&1 < /dev/null &
  "$PY" "$CODE/serve.py" wait --arm "$ARM" --matrix "$MATRIX" --base-url "http://127.0.0.1:$PORT/v1" --timeout 3600 || { echo "vLLM never became ready for $ARM" | tee -a "$LOG"; stop_vllm; continue; }
  "$PY" "$CODE/serve.py" smoke --arm "$ARM" --matrix "$MATRIX" --base-url "http://127.0.0.1:$PORT/v1" --panel-assets "$FROZEN/panel_assets.parquet" > "$OUT_ROOT/logs/smoke_$ARM.json" 2>>"$LOG" || echo "smoke failed for $ARM (continuing)" | tee -a "$LOG"
  EXTRA="$(arm_field "$ARM" client.extra_body)"
  ARGS=(--runs "$RUNS" --arm "$DIR" --passes "$PASSES" --segments "$SEGMENTS" --bank-dir "$BANK_DIR" --out-root "$OUT_ROOT"
        --profiles "$FROZEN/test_profiles.parquet" --panel-assets "$FROZEN/panel_assets.parquet"
        --doctor-model "$ARM" --doctor-base-url "http://127.0.0.1:$PORT/v1" --workers "$WORKERS")
  [ -n "$EXTRA" ] && ARGS+=(--doctor-extra-body "$EXTRA")
  [ -n "$PANEL_DIR" ] && ARGS+=(--panel-dir "$PANEL_DIR")
  DOCTOR_API_KEY="${VLLM_API_KEY:-EMPTY}" "$PY" -u "$CODE/replay_gate_v4.py" "${ARGS[@]}" 2>&1 | grep -v "^warning" | tee -a "$LOG"
  stop_vllm
  if [ "$REMOVE_AFTER" = "1" ]; then
    REPO="$(arm_field "$ARM" hf_repo)"
    [ -n "$REPO" ] && [ "${REPO#\$}" = "$REPO" ] && remove_weights "$REPO" | tee -a "$LOG"
  fi
  echo "[$(date -u +%FT%TZ)] arm $ARM done; disk: $(df -h "$OUT_ROOT" | tail -1 | awk '{print $4" free"}')" | tee -a "$LOG"
done
"$PY" "$CODE/replay_gate_summary.py" --root "$OUT_ROOT" | tail -40
echo "ALL ARMS DONE: $ARMS"
