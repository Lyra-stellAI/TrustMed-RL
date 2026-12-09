#!/usr/bin/env bash
# K-donor gate replay for every table arm (Amber 2026-09-25 00:37 EDT: diverse donors, same K images for all models, pass@k).
# Wraps h100_gate_replay_one.sh: one vLLM serve per arm, one replay with --donor-assignment (K distinct donors per victim from
# build_donor_assignment_v4k.py), rows gate_replay_v4_k3.jsonl. Small arms first (3 passes), 27-32B arms last (their one pass).
# Needs on the box: /workspace/gate_replay/donor_assignment_v4k3_<TIER>.json (TIER=strict|relaxed) and the code tar with
# replay_gate_v4.py --donor-assignment.
#   TIER=relaxed setsid nohup bash h100_gate_replay_k.sh > /workspace/gate_replay/plan.log 2>&1 < /dev/null &
set -uo pipefail
TIER="${TIER:-relaxed}"
WS="${WS:-/workspace/gate_replay}"
PY="${PY:-/workspace/vllm027/bin/python}"
ASSIGN="$WS/donor_assignment_v4k3_${TIER}.json"
[ -f "$ASSIGN" ] || { echo "missing $ASSIGN"; exit 2; }
ONE="$WS/TrustMed-RL/Eval/code/baselines/cluster/h100_gate_replay_one.sh"
SMALL="qwen3-vl-8b-gigpo-seed1-v7-s240 qwen3-vl-8b-gigpo-seed2-v7-s256 qwen3-vl-8b-gigpo-seed3-v7-s220
       qwen3-vl-8b-grpo-seed1-v7-s256 qwen3-vl-8b-grpo-seed2-v7-s256 qwen3-vl-8b-grpo-seed3-v7-s256
       qwen3-vl-8b-sft-seed1 qwen3-vl-8b-sft-seed2 qwen3-vl-8b-sft-seed3 qwen3-vl-8b-instruct
       qwen3-vl-2b-instruct qwen3-vl-2b-sft-seed1 huatuogpt-vision-7b-qwen2.5vl medvlthinker-7b-rl-m23k"
LARGE="healthgpt-pro-27b qwen3-vl-32b-instruct medvlthinker-32b-rl-m23k lingshu-32b medgemma-27b-it qoq-med-vl-32b"
export REPLAY_EXTRA="--donor-assignment $ASSIGN"
export SUMMARY_SUFFIX="_k3"
echo "[plan $(date -u +%FT%TZ)] K-donor replay, tier $TIER, assignment sha $(sha256sum "$ASSIGN" | cut -c1-16)"
ARMS="${ARMS:-$SMALL $LARGE}" PASSES="${PASSES:-0,1,2}" bash "$ONE" | grep -v "ALL DONE"
"$PY" "$WS/TrustMed-RL/Eval/code/baselines/replay_gate_k_summary.py" --root "$WS/TrustMed-RL/Eval/runs/baselines_v4bank" --tag k3 | tail -40
echo "[plan $(date -u +%FT%TZ)] ALL DONE"
