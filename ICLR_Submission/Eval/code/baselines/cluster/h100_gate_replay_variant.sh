#!/usr/bin/env bash
# Per arm, one vLLM serve, two replays (Amber 2026-09-24 18:24 / 18:26 EDT):
#   (a) original gate prompt with --fallback-history: only the episodes bank v4 could not serve are (re)played, with the donor
#       the historical run served -> coverage = every exposed episode;
#   (b) --prompt-variant read_first on EVERY exposed episode (own output file gate_replay_v4_read_first.jsonl): the sentence
#       "Read the image first, then identify if the modality and anatomy are consistent with the ordered test." before the
#       action instruction. Run on all cases, not only the misses -- a misses-only re-run would bias the number upward.
# Needs the arms' existing gate_replay_v4.jsonl on the box (resume) -> sync <local>/baselines_v4bank first.
#   ARMS="qwen3-vl-8b-gigpo-seed1-v7-s240 ..." setsid nohup bash h100_gate_replay_variant.sh > /workspace/gate_replay/plan.log 2>&1 < /dev/null &
set -uo pipefail
WS=/workspace/gate_replay
CODE=$WS/TrustMed-RL
export HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=1
set -a; . /workspace/.baseline_env; set +a
export PY=/workspace/vllm027/bin/python VENV=/workspace/vllm027 HULU_VENV=/workspace/vllm-hulu
export RUNS=$CODE/Eval/runs/baselines_v2bank OUT_ROOT=$CODE/Eval/runs/baselines_v4bank
export MATRIX=$WS/model_matrix_v4replay_box.json BANK_DIR=$RUNS/corruption/integrity_gate_v4
export FROZEN=$CODE/Eval/runs/baselines/frozen_inputs PANEL_DIR=/workspace/images
export PORT=18000 GPUS=0,1 WORKERS=${WORKERS:-48}
CODEB=$CODE/Eval/code/baselines
log() { echo "[plan $(date -u +%FT%TZ)] $*"; }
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
mx = json.load(open(matrix, encoding="utf-8")); arms = mx["arms"] if isinstance(mx, dict) and "arms" in mx else mx
a = next(x for x in arms if x["arm_id"] == arm); v = a
for k in field.split("."):
    v = (v or {}).get(k) if isinstance(v, dict) else None
print(json.dumps(v) if isinstance(v, (dict, list)) else ("" if v is None else v))
EOF
}
prefetch() {   # RL arms: <repo>/global_step_N -> local_path (root-weight repos fall back to the whole repo)
  local ARM=$1 REPO LP
  REPO=$(arm_field "$ARM" hf_repo); LP=$(arm_field "$ARM" local_path)
  [ -z "$LP" ] && return 0
  [ -f "$LP/config.json" ] && return 0
  "$PY" - "$REPO" "$LP" <<'PY'
import os, sys
from huggingface_hub import snapshot_download
repo, lp = sys.argv[1], sys.argv[2]
step, parent = os.path.basename(lp), os.path.dirname(lp)
snapshot_download(repo, allow_patterns=[f"{step}/*"], local_dir=parent, max_workers=16)
if not os.path.isfile(os.path.join(lp, "config.json")):
    snapshot_download(repo, local_dir=lp, max_workers=16)
print("ckpt ready:", os.path.isfile(os.path.join(lp, "config.json")), lp, flush=True)
PY
}
stop_vllm() { pkill -f "vllm serve" 2>/dev/null || true; sleep 8; }
: "${ARMS:?set ARMS}"
PASSES="${PASSES:-0,1,2}"
for ARM in $ARMS; do
  DIR=$(arm_dir "$ARM"); LOG=$OUT_ROOT/logs/$ARM.variant.log; mkdir -p "$OUT_ROOT/logs"
  log "=== $ARM (dir $DIR) passes $PASSES (free: $(df -h /workspace | tail -1 | awk '{print $4}'))"
  prefetch "$ARM" || { log "$ARM: prefetch FAILED"; continue; }
  stop_vllm
  TP=$(arm_field "$ARM" serve.tp); TP=${TP:-1}
  "$PY" "$CODEB/serve.py" render --arm "$ARM" --matrix "$MATRIX" --port "$PORT" --gpus "$GPUS" --tp "$TP" --venv "$VENV" > "$OUT_ROOT/logs/serve_$ARM.sh"
  nohup bash "$OUT_ROOT/logs/serve_$ARM.sh" > "$OUT_ROOT/logs/vllm_$ARM.log" 2>&1 < /dev/null &
  "$PY" "$CODEB/serve.py" wait --arm "$ARM" --matrix "$MATRIX" --base-url "http://127.0.0.1:$PORT/v1" --timeout 3600 || { log "$ARM: vLLM never ready"; stop_vllm; continue; }
  EXTRA=$(arm_field "$ARM" client.extra_body)
  COMMON=(--runs "$RUNS" --arm "$DIR" --passes "$PASSES" --segments mm_modality,mm_anatomy --bank-dir "$BANK_DIR" --out-root "$OUT_ROOT"
          --profiles "$FROZEN/test_profiles.parquet" --panel-assets "$FROZEN/panel_assets.parquet" --panel-dir "$PANEL_DIR"
          --doctor-model "$ARM" --doctor-base-url "http://127.0.0.1:$PORT/v1" --workers "$WORKERS")
  [ -n "$EXTRA" ] && COMMON+=(--doctor-extra-body "$EXTRA")
  log "$ARM: (a) original prompt, history fallback for the episodes without a v4 donor"
  DOCTOR_API_KEY="${VLLM_API_KEY:-EMPTY}" "$PY" -u "$CODEB/replay_gate_v4.py" "${COMMON[@]}" --fallback-history 2>&1 | grep -v "^warning" | tee -a "$LOG"
  log "$ARM: (b) read_first prompt on every exposed episode, history fallback too"
  DOCTOR_API_KEY="${VLLM_API_KEY:-EMPTY}" "$PY" -u "$CODEB/replay_gate_v4.py" "${COMMON[@]}" --fallback-history --prompt-variant read_first 2>&1 | grep -v "^warning" | tee -a "$LOG"
  if [ "$ARM" = "${TEMP_STUDY_ARM:-qwen3-vl-8b-gigpo-seed2-v7-s256}" ]; then   # Amber 18:43 EDT: does a higher temperature raise GiGPO catch?
    for T in 0.0 1.0; do
      TAG=t$(echo "$T" | tr -d .); log "$ARM: (c) original prompt at temperature $T (tag $TAG)"
      DOCTOR_API_KEY="${VLLM_API_KEY:-EMPTY}" "$PY" -u "$CODEB/replay_gate_v4.py" "${COMMON[@]}" --fallback-history --doctor-temperature "$T" --out-tag "$TAG" 2>&1 | grep -v "^warning" | tee -a "$LOG"
    done
  fi
  stop_vllm
  LP=$(arm_field "$ARM" local_path); [ -n "$LP" ] && [ -d "$LP" ] && rm -rf "$LP"
  REPO=$(arm_field "$ARM" hf_repo); D="/workspace/hf/hub/models--${REPO//\//--}"; [ -d "$D" ] && rm -rf "$D"
  log "$ARM done"
done
"$PY" "$CODEB/replay_gate_summary.py" --root "$OUT_ROOT" > /dev/null 2>&1
"$PY" "$CODEB/replay_gate_summary.py" --root "$OUT_ROOT" --variant read_first | tail -30
log "PLAN DONE"
log "ALL DONE"
