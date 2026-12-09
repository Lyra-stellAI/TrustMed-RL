#!/usr/bin/env bash
# Identical-input gate transfer over a list of checkpoints (plan Eval/docs/plans/2026-09-25-gate-transfer-identical-inputs.plan.md).
# For each line of CKPTS (`label repo step subfolder|-`): prefetch the weights (the NEXT checkpoint downloads in the background
# while the current one is served), render + start one vLLM serve from a generated one-arm matrix, wait, replay the manifest,
# stop vLLM, remove the weights. Resumable: a checkpoint whose replay is complete is skipped (replay_gate_transfer.py resumes
# by row), and the driver appends DONE lines to $WS/transfer_done.txt.
#   CKPTS=$WS/ckpts_transfer_coarse.txt setsid nohup bash h100_gate_transfer.sh > $WS/transfer_plan.log 2>&1 < /dev/null &
# Box layout as h100_gate_replay_one.sh: $WS/TrustMed-RL/{Eval/code,Eval/runs/...}, crops at $PANEL_DIR, venv $VENV, env file
# ENV_FILE (VLLM_API_KEY, HF_TOKEN).
set -uo pipefail
WS="${WS:-/workspace/gate_transfer}"
CODE=$WS/TrustMed-RL
export HF_HOME="${HF_HOME:-/workspace/hf}" HF_HUB_ENABLE_HF_TRANSFER=1
set -a; . "${ENV_FILE:-/workspace/.baseline_env}"; set +a
export PY="${PY:-/workspace/vllm027/bin/python}" VENV="${VENV:-/workspace/vllm027}"
export RUNS=$CODE/Eval/runs/baselines_v2bank OUT_ROOT="${OUT_ROOT:-$CODE/Eval/runs/baselines_v4bank/transfer_v1}"
export MANIFEST="${MANIFEST:-$RUNS/data/gate_transfer_set_v1.json}" BANK_DIR=$RUNS/corruption/integrity_gate_v4
export FROZEN=$CODE/Eval/runs/baselines/frozen_inputs PANEL_DIR="${PANEL_DIR:-/workspace/images}"
export PORT="${PORT:-18000}" GPUS="${GPUS:-0}" WORKERS="${WORKERS:-32}" CKPT_ROOT="${CKPT_ROOT:-/workspace/ckpts}"
export REPLAY_EXTRA="${REPLAY_EXTRA:-}"
: "${CKPTS:?set CKPTS=<file with lines: label repo step subfolder|->}"
NGPU=$(( $(echo "$GPUS" | tr ',' '\n' | wc -l) ))
CODEB=$CODE/Eval/code/baselines
mkdir -p "$OUT_ROOT/logs" "$CKPT_ROOT"
log() { echo "[transfer $(date -u +%FT%TZ)] $*"; }
stop_vllm() { pkill -f "vllm serve" 2>/dev/null || true; sleep 8; }

local_path() {   # label repo subfolder -> where the weights live on the box ("" = serve the repo root through HF cache)
  local LABEL=$1 SUB=$3
  [ "$SUB" = "-" ] && { echo ""; return; }
  echo "$CKPT_ROOT/$LABEL/$SUB"
}
prefetch() {     # repo subfolder local_path
  local REPO=$1 SUB=$2 LP=$3
  if [ -z "$LP" ]; then
    "$PY" - "$REPO" <<'PY'
import sys
from huggingface_hub import snapshot_download
print("root repo ready:", snapshot_download(sys.argv[1], max_workers=16), flush=True)
PY
    return
  fi
  [ -f "$LP/config.json" ] && return 0
  "$PY" - "$REPO" "$SUB" "$LP" <<'PY'
import os, sys
from huggingface_hub import snapshot_download
repo, sub, lp = sys.argv[1], sys.argv[2], sys.argv[3]
snapshot_download(repo, allow_patterns=[f"{sub}/*"], local_dir=os.path.dirname(lp), max_workers=16)
print("ckpt ready:", os.path.isfile(os.path.join(lp, "config.json")), lp, flush=True)
PY
}
matrix_for() {   # arm_id repo local_path -> one-arm matrix json path
  local ARM=$1 REPO=$2 LP=$3 OUT=$OUT_ROOT/logs/matrix_$1.json
  "$PY" - "$ARM" "$REPO" "$LP" "$NGPU" "$OUT" <<'PY'
import json, sys
arm, repo, lp, ngpu, out = sys.argv[1], sys.argv[2], sys.argv[3] or None, int(sys.argv[4]), sys.argv[5]
entry = {"arm_id": arm, "display": arm, "group": "ours", "provider": "local-vllm", "model": None, "hf_repo": repo, "local_path": lp,
         "revision": None, "modality": "vision", "enabled": True,
         "serve": {"tp": 1, "dp": ngpu, "max_num_seqs": 256, "mm_processor_kwargs": {"max_pixels": 1003520},
                   "extra_args": ["--max-num-batched-tokens", "32768"]},
         "client": {"workers": 96}, "api": None}
json.dump({"arms": [entry]}, open(out, "w", encoding="utf-8"), indent=1)
print(out)
PY
}
complete_already() {   # label step -> 0 when every manifest call has an ok row
  "$PY" - "$MANIFEST" "$OUT_ROOT/$1/step_$2/gate_transfer.jsonl" <<'PY'
import json, sys
from pathlib import Path
man = json.load(open(sys.argv[1], encoding="utf-8"))
need = sum(1 + sum(len(ds) for ds in v["cells"].values()) for v in man["victims"])
p = Path(sys.argv[2]); done = 0
if p.is_file():
    for line in open(p, encoding="utf-8"):
        if line.strip() and json.loads(line).get("status") == "ok":
            done += 1
sys.exit(0 if done >= need else 1)
PY
}

mapfile -t LINES < <(grep -vE '^\s*(#|$)' "$CKPTS")
N=${#LINES[@]}
log "=== $N checkpoints from $CKPTS; GPUs $GPUS (dp $NGPU); manifest $MANIFEST"
PREFETCH_PID=""
for i in "${!LINES[@]}"; do
  read -r LABEL REPO STEP SUB <<<"${LINES[$i]}"
  LP=$(local_path "$LABEL" "$REPO" "$SUB")
  ARM="${LABEL}__step_${STEP}"
  if complete_already "$LABEL" "$STEP"; then log "$ARM already complete, skipped"; continue; fi
  # wait for this checkpoint's background prefetch (started during the previous checkpoint), else fetch now
  if [ -n "$PREFETCH_PID" ]; then wait "$PREFETCH_PID" || true; PREFETCH_PID=""; fi
  prefetch "$REPO" "$SUB" "$LP" || { log "$ARM: prefetch FAILED"; continue; }
  # start the NEXT checkpoint's download in the background
  if [ $((i + 1)) -lt "$N" ]; then
    read -r NLABEL NREPO NSTEP NSUB <<<"${LINES[$((i + 1))]}"
    NLP=$(local_path "$NLABEL" "$NREPO" "$NSUB")
    ( prefetch "$NREPO" "$NSUB" "$NLP" > "$OUT_ROOT/logs/prefetch_${NLABEL}__step_${NSTEP}.log" 2>&1 ) &
    PREFETCH_PID=$!
  fi
  stop_vllm
  MX=$(matrix_for "$ARM" "$REPO" "$LP")
  "$PY" "$CODEB/serve.py" render --arm "$ARM" --matrix "$MX" --port "$PORT" --gpus "$GPUS" --tp 1 --dp "$NGPU" --venv "$VENV" > "$OUT_ROOT/logs/serve_$ARM.sh"
  nohup bash "$OUT_ROOT/logs/serve_$ARM.sh" > "$OUT_ROOT/logs/vllm_$ARM.log" 2>&1 < /dev/null &
  "$PY" "$CODEB/serve.py" wait --arm "$ARM" --matrix "$MX" --base-url "http://127.0.0.1:$PORT/v1" --timeout 2400 \
    || { log "$ARM: vLLM never ready (see logs/vllm_$ARM.log)"; stop_vllm; continue; }
  log "$ARM: replay (free: $(df -h /workspace | tail -1 | awk '{print $4}'))"
  DOCTOR_API_KEY="${VLLM_API_KEY:-EMPTY}" "$PY" -u "$CODEB/replay_gate_transfer.py" --manifest "$MANIFEST" --bank-dir "$BANK_DIR" \
    --panel-dir "$PANEL_DIR" --profiles "$FROZEN/test_profiles.parquet" --panel-assets "$FROZEN/panel_assets.parquet" \
    --arm-label "$LABEL" --step "$STEP" --doctor-model "$ARM" --doctor-base-url "http://127.0.0.1:$PORT/v1" \
    --out-root "$OUT_ROOT" --workers "$WORKERS" $REPLAY_EXTRA 2>&1 | grep -v "^warning" | tee -a "$OUT_ROOT/logs/$ARM.replay.log"
  stop_vllm
  if complete_already "$LABEL" "$STEP"; then echo "$LABEL $STEP" >> "$WS/transfer_done.txt"; log "$ARM DONE"; else log "$ARM INCOMPLETE (re-run resumes)"; fi
  [ -n "$LP" ] && [ -d "$LP" ] && rm -rf "$LP"
  [ -z "$LP" ] && { D="$HF_HOME/hub/models--${REPO//\//--}"; [ -d "$D" ] && rm -rf "$D"; }
done
[ -n "$PREFETCH_PID" ] && wait "$PREFETCH_PID" || true
"$PY" "$CODEB/replay_gate_transfer_summary.py" --root "$OUT_ROOT" --manifest "$MANIFEST" --out-dir "$OUT_ROOT/tables" --tag v1 | tail -40
log "PLAN DONE"
