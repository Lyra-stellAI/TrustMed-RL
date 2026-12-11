#!/usr/bin/env bash
# =============================================================================
# Save the checkpoint: FSDP shards -> merged HF model, verified, ready to pull.
# =============================================================================
# Run ON THE BOX after a run (and BEFORE destroying it — the 2026-08-26 GRPO
# smoke's weights died with the box because nothing did this).
#
#   bash merge_ckpt.sh /workspace/runs/smoke_grpo_seed1 [GLOBAL_STEP]
#
# - picks the latest ckpt/global_step_* unless GLOBAL_STEP is given
# - merges with the fork's scripts/model_merger.py (--backend fsdp); the HF
#   config/tokenizer ride inside the checkpoint dir (no --hf_model_path)
# - verifies the merged weights DIFFER from the SFT base ($SFT_CKPT) — the
#   "merger output == base weights" trap would otherwise ship an untrained model
# - prints the pull/push commands (scp home | HF push)
set -euo pipefail

RUN_DIR="${1:?usage: merge_ckpt.sh <RUN_DIR> [GLOBAL_STEP]}"
FORK="${FORK:-/workspace/verl-agent}"
SFT_CKPT="${SFT_CKPT:-/workspace/ckpts/sft2b}"

CKPT_ROOT="$RUN_DIR/ckpt"
# STEP_DIR=<dir holding actor/> merges that checkpoint directly (e.g. $RUN_DIR/best/global_step_N,
# the early-stop monitor's retained copy: model shards + huggingface/, no optimizer shards)
if [[ -n "${STEP_DIR:-}" ]]; then
  [[ -d "$STEP_DIR/actor" ]] || { echo "FATAL STEP_DIR has no actor/: $STEP_DIR"; exit 1; }
  OUT="${OUT:-$RUN_DIR/merged_hf_$(basename "$STEP_DIR")}"
else
[[ -d "$CKPT_ROOT" ]] || { echo "FATAL no ckpt/ under $RUN_DIR (was SAVE_FREQ 9999?)"; exit 1; }
if [[ -n "${2:-}" ]]; then
  STEP_DIR="$CKPT_ROOT/global_step_$2"
else
  STEP_DIR=$(ls -d "$CKPT_ROOT"/global_step_* 2>/dev/null | sort -t_ -k3 -n | tail -1)
fi
fi
[[ -d "$STEP_DIR/actor" ]] || { echo "FATAL no actor shards in $STEP_DIR"; exit 1; }
OUT="${OUT:-$RUN_DIR/merged_hf_$(basename "$STEP_DIR")}"

echo "=== merging $STEP_DIR/actor -> $OUT ==="
cd "$FORK"
python3 scripts/model_merger.py merge --backend fsdp \
  --local_dir "$STEP_DIR/actor" \
  --target_dir "$OUT"

echo "=== verify: merged weights differ from the SFT base ==="
python3 - "$OUT" "$SFT_CKPT" <<'PY'
import sys
from pathlib import Path
from safetensors import safe_open

merged_dir, base_dir = Path(sys.argv[1]), Path(sys.argv[2])
def first_shard(d):
    c = sorted(d.glob("*.safetensors"))
    if not c:
        raise SystemExit(f"no safetensors under {d}")
    return c[0]

mf, bf = first_shard(merged_dir), first_shard(base_dir)
with safe_open(str(mf), framework="pt") as m, safe_open(str(bf), framework="pt") as b:
    keys = [k for k in m.keys() if k in set(b.keys())][:8]
    if not keys:
        raise SystemExit("no overlapping tensor names — cannot verify")
    diff = 0.0
    for k in keys:
        diff += float((m.get_tensor(k) - b.get_tensor(k)).abs().mean())
print(f"mean |merged - base| over {len(keys)} tensors: {diff/len(keys):.3e}")
if diff == 0.0:
    raise SystemExit("FATAL: merged == base byte-for-byte — the trained deltas are MISSING")
print("OK: trained weights differ from the SFT base")
PY

du -sh "$OUT"
echo
echo "=== pull it off the box BEFORE destroy — one of: ==="
echo "  local:  scp -P <port> -r root@<host>:$OUT  D:/TrustMed-RL/models/"
echo "  HF:     python3 -c \"from huggingface_hub import HfApi; HfApi().upload_folder(folder_path='$OUT', repo_id='Lyra-stellAI/<name>', private=True)\""
