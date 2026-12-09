#!/usr/bin/env bash
# =============================================================================
# One-command ablation arm on top of run_full256_hf.sh (2026-09-18).
#
#   bash launch/run_ablation_arm.sh <arm>        arm = B | C1 | C3 | C2 | meannorm
#
# Same environment as a normal seed run (IMAGES_DIR, PANEL_ASSETS_DIR, SEARCH_URL, PPO_MICRO,
# BOX_USD_PER_H, MAX_USD, OPENAI_API_KEY) plus HF_TOKEN (write token of the account that owns the
# HF repos, HF_USER, default andyjoecn). Everything arm-specific is set here, nothing to remember:
#
#   B         dynamic (mastery-prioritized) sampler OFF, horizon schedule kept
#             SCHEDULE = data/schedule_full256_v6_B_uniform.json
#   C1        dynamic sampler ENTIRELY OFF (B + no retire / shelve / H ratchet / replay), horizon schedule kept
#             SCHEDULE = data/schedule_full256_v6_C1_sampler_off.json
#   C3        whole 2D curriculum OFF: caps 10/20/3 from step 1, uniform draws, no retire/shelve/replay
#             SCHEDULE = data/schedule_full256_v6_C3_flat_uniform.json
#   C2        horizon schedule OFF, sampler kept (optional arm)
#             SCHEDULE = data/schedule_full256_v6_C2_flat_plr.json
#   meannorm  F_norm = 1 (GiGPO w/o std): GIGPO_MODE=mean_norm, default schedule
#
# Defaults: SEED_IDX=2 with SFT_CKPT=/workspace/ckpts/sft8b_seed2 (the plain-SFT seed that pairs with
# the finished reference gigpo8b_full256_seed2_v7b), RUN_TAG=gigpo8b_full256_seed<S>_<V>_<arm>,
# HF_TELEMETRY_REPO=<HF_USER>/TrustMed-RL-gigpo-seed<S>-<V>-<arm>-Qwen3VL-8B, where <V> is v8 for an arm
# WITHOUT the integrity check (the default since 2026-12-07) and v7 with INTEGRITY_CHECK=1 (the arms that
# pair with that gated reference). The HF repo is CREATED
# here if it does not exist (public, like the other run repos), then run_full256_hf.sh starts the
# telemetry mirror (HF_TELEMETRY_TRIGGER defaults to "saved": mirror after every local checkpoint,
# independent of the weight pushes) and execs run_full256.sh. Every explicit env var still wins.
#
#   DRY_RUN=1 bash launch/run_ablation_arm.sh meannorm     prints the resolved knobs and exits
# =============================================================================
set -euo pipefail
ARM="${1:?usage: run_ablation_arm.sh <B|C1|C3|C2|meannorm>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GRPO_HOME="${GRPO_HOME:-$(dirname "$HERE")}"
D="$GRPO_HOME/data"

export SEED_IDX="${SEED_IDX:-2}"
if [[ -z "${SFT_CKPT:-}" ]]; then
  case "$SEED_IDX" in
    1) export SFT_CKPT=/workspace/ckpts/sft8b ;;
    *) export SFT_CKPT="/workspace/ckpts/sft8b_seed${SEED_IDX}" ;;
  esac
fi
export ALGO="${ALGO:-gigpo}"

case "$ARM" in
  B)        export SCHEDULE="${SCHEDULE:-$D/schedule_full256_v6_B_uniform.json}";      TAG=B_uniform;   HFTAG=B-uniform ;;
  C1)       export SCHEDULE="${SCHEDULE:-$D/schedule_full256_v6_C1_sampler_off.json}";  TAG=C1_sampler_off; HFTAG=C1-sampler-off ;;
  C3)       export SCHEDULE="${SCHEDULE:-$D/schedule_full256_v6_C3_flat_uniform.json}"; TAG=C3_flat;     HFTAG=C3-flat ;;
  C2)       export SCHEDULE="${SCHEDULE:-$D/schedule_full256_v6_C2_flat_plr.json}";     TAG=C2_flat_plr; HFTAG=C2-flat-plr ;;
  meannorm) export GIGPO_MODE=mean_norm;                                                TAG=meannorm;    HFTAG=meannorm ;;
  *) echo "unknown arm '$ARM' (B | C1 | C3 | C2 | meannorm)" >&2; exit 2 ;;
esac
if [[ -n "${SCHEDULE:-}" ]]; then
  [[ -f "$SCHEDULE" ]] || { echo "FATAL schedule not found: $SCHEDULE (re-sync GRPO/ from GitHub main)" >&2; exit 1; }
fi
export GIGPO_MODE="${GIGPO_MODE:-mean_std_norm}"
# The contract version in the default names follows the integrity check (launch/run_rl.sh section 1b):
# v7 = with the check (step anchor v7_phase_batch, the arms that pair with gigpo8b_full256_seed2_v7b),
# v8 = without it (step anchor v8_nocheck), which is what a launch gets since 2026-12-07 unless
# INTEGRITY_CHECK=1. An arm without the check therefore never lands in a gated arm's run dir or HF repo.
# Resolved the way the chain below resolves it: explicit env > TRAIN_CONFIG > 0.
IC="$( [[ -n "${TRAIN_CONFIG:-}" ]] && source "$TRAIN_CONFIG" >/dev/null 2>&1; echo "${INTEGRITY_CHECK:-0}" )"
[[ "$IC" == "1" ]] && CONTRACT_V=v7 || CONTRACT_V=v8
export RUN_TAG="${RUN_TAG:-gigpo8b_full256_seed${SEED_IDX}_${CONTRACT_V}_${TAG}}"
export RUN_DIR="${RUN_DIR:-/workspace/runs/$RUN_TAG}"
HF_USER="${HF_USER:-andyjoecn}"
export HF_TELEMETRY_REPO="${HF_TELEMETRY_REPO:-$HF_USER/TrustMed-RL-gigpo-seed${SEED_IDX}-${CONTRACT_V}-${HFTAG}-Qwen3VL-8B}"
export HF_TELEMETRY_TRIGGER="${HF_TELEMETRY_TRIGGER:-saved}"
export HF_TOKEN="${HF_TOKEN:-${HF_TOKEN_WRITE:-}}"

echo "[ablation] arm=$ARM seed=$SEED_IDX sft=$SFT_CKPT algo=$ALGO"
echo "[ablation] schedule=${SCHEDULE:-$D/schedule_full256_v6.json (default)} GIGPO_MODE=$GIGPO_MODE"
echo "[ablation] integrity check=$IC (contract $CONTRACT_V; INTEGRITY_CHECK=1 = the gated v7 arms)"
echo "[ablation] run_tag=$RUN_TAG run_dir=$RUN_DIR"
echo "[ablation] hf repo=$HF_TELEMETRY_REPO trigger=$HF_TELEMETRY_TRIGGER"
if [[ "${DRY_RUN:-0}" == "1" ]]; then echo "[ablation] DRY_RUN=1: stopping before the HF repo check and the launch"; exit 0; fi

[[ -n "$HF_TOKEN" ]] || { echo "FATAL HF_TOKEN (write token of $HF_USER) is required to create/mirror $HF_TELEMETRY_REPO" >&2; exit 1; }
[[ -e "$RUN_DIR/ckpt" ]] && { echo "FATAL RUN_DIR already used: $RUN_DIR (pick RUN_TAG=... for a fresh run)" >&2; exit 1; }
# create the HF model repo if it does not exist yet (public, same as the other TrustMed-RL run repos)
python3 - "$HF_TELEMETRY_REPO" <<'PY' || exit 1
import os, sys
from huggingface_hub import HfApi
repo = sys.argv[1]
api = HfApi(token=os.environ["HF_TOKEN"])
who = api.whoami()
owner = repo.split("/")[0]
names = {who.get("name")} | {o.get("name") for o in (who.get("orgs") or [])}
if owner not in names:
    sys.exit(f"FATAL HF_TOKEN belongs to {who.get('name')} (orgs {sorted(n for n in names if n)}), not to {owner}")
url = api.create_repo(repo, repo_type="model", exist_ok=True, private=False)
info = api.repo_info(repo, repo_type="model")
print(f"[ablation] HF repo ready: {url} (private={getattr(info, 'private', None)}, sha={(info.sha or '')[:8]})")
PY
exec bash "$HERE/run_full256_hf.sh"
