#!/usr/bin/env bash
# =============================================================================
# run_full256.sh plus a live telemetry mirror on the Hugging Face model repo this run pushes its
# checkpoints to. Same environment as run_full256.sh, plus:
#
#   HF_TELEMETRY_REPO=<your-hf-user>/<model repo>   required; the repo must already exist
#   HF_TOKEN=hf_...                                  write token of that account (or HF_TOKEN_WRITE)
#   HF_TELEMETRY_PATH=telemetry                      folder inside the repo
#   HF_TELEMETRY_TRIGGER=pushed                      pushed: after global_step_N lands in the repo
#                                                    saved:  after every local checkpoint save
#
#   HF_TELEMETRY_REPO=<user>/<repo> HF_TOKEN=hf_... SFT_CKPT=... RUN_DIR=/workspace/runs/<run> \
#   ... (everything run_full256.sh needs) ... bash launch/run_full256_hf.sh
#
# Checks the token and the repo first (a failure stops here, before anything trains), starts
# launch/hf_telemetry_sync.py in the background (log: $RUN_DIR/hf_telemetry_sync.log), then execs
# run_full256.sh unchanged. The watcher exits on its own after the supervisor writes final.json.
# A run that is already training: start the watcher by hand with the same arguments (see its --help).
# =============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${HF_TELEMETRY_REPO:?set HF_TELEMETRY_REPO=<hf-user>/<model repo> (the repo this run pushes checkpoints to)}"

# RUN_DIR resolved exactly as run_full256.sh resolves it
[[ -n "${TRAIN_CONFIG:-}" ]] && source "$TRAIN_CONFIG"
export SEED_IDX="${SEED_IDX:-1}"
export RUN_TAG="${RUN_TAG:-gigpo8b_full256_seed${SEED_IDX}}"
export RUN_DIR="${RUN_DIR:-/workspace/runs/$RUN_TAG}"
# run_full256.sh refuses a used RUN_DIR; refuse it before the watcher starts so none is left behind
if [[ "${SUPERVISED:-1}" == "1" && -e "$RUN_DIR/ckpt" ]]; then
  echo "FATAL RUN_DIR already used: $RUN_DIR (fresh run dirs only)"; exit 1
fi

SYNC=(python3 "$HERE/hf_telemetry_sync.py" --run-dir "$RUN_DIR" --repo "$HF_TELEMETRY_REPO"
      --path-in-repo "${HF_TELEMETRY_PATH:-telemetry}" --trigger "${HF_TELEMETRY_TRIGGER:-pushed}")
"${SYNC[@]}" --check || {
  echo "FATAL HF telemetry check failed (above): fix HF_TOKEN / HF_TELEMETRY_REPO, or launch run_full256.sh to train without the mirror"
  exit 1
}
mkdir -p "$RUN_DIR"
nohup "${SYNC[@]}" >> "$RUN_DIR/hf_telemetry_sync.log" 2>&1 &
echo "hf telemetry sync pid $! -> $RUN_DIR/hf_telemetry_sync.log"
exec bash "$HERE/run_full256.sh"
