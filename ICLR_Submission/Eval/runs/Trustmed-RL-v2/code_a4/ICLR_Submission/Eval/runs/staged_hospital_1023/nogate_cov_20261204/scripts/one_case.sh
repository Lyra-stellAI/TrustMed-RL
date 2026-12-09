#!/usr/bin/env bash
# one_case.sh <first pass> <last pass> [arm ...]     whole workups of ONE case, each arm on the same recorded interview
#
# The interview is replayed from a run on file (REPLAY_DIR: default the gpt-6-luna interview of 2026-11-29,
# smoke_luna_20261129/hospital_live), strictly: no patient call is made, so this costs GPU time only. A pass is one
# workup with its own decode seed (20260814 + pass). Arms (default: all four):
#   own       no integrity check, search on, the doctor's orders as written        <- the configuration asked for
#   decision  the same, the first order-tools model (decision_context.pt) names the items of each order
#   rsi       the same, medium_rsi.pt names them (Amber 2026-12-04 05:42 EST: "用这个模型选test"); rsi_nosearch: search off
#   rsi_ecgall  as rsi, and an order of the ECG category returns every ECG of the case at once, the ones recorded
#             after treatment included (Amber 2026-12-04 06:38 EST: "same + medium_rsi.pt picks tests
#             把post-treatment的心电图一起返"); own_ecgall: the same without the order-set model
#   nosearch  no integrity check, search off                                        <- control for the search action
#   gate      integrity check on, search off                                        <- control: the 12-02 environment
#   gate_search  integrity check on, search on (Amber 2026-12-04 06:01 EST: "You must turn search on": the control
#                for the check under the asked configuration; not in the default set)
#   decision_nosearch  no integrity check, search off, the decision model names the items (not in the default set)
#   nosearch_noimg / own_noimg  as nosearch / own, the picture of a returned study NOT shown to the doctor: the
#                      specialist's written reading is the only way to it (not in the default set)
# Output: ../runs/<SET>/<arm>_p<pass>/ (SET default one_case), logs in ../runs/<SET>/logs. At most JOBS (default 5)
# launcher processes at a time (each holds about 1 GB of this PC's memory).
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
FIRST=${1:?first pass}; LAST=${2:?last pass}; shift 2
ARMS=("$@"); [ ${#ARMS[@]} -gt 0 ] || ARMS=(own decision nosearch gate)
CASE=${CASE:-PMC3717428}
SET=${SET:-one_case}
REPLAY_DIR=${REPLAY_DIR:-$ROOT/smoke_luna_20261129/hospital_live}
SEARCH=${SEARCH:-http://127.0.0.1:18130}
JOBS=${JOBS:-5}
# the two order-set checkpoints that have named the items of an order in this folder (arm decision of run_nogate.sh)
FIRST_CKPT=D:/Trustmed-RL/analysis/order_tools_decision_context_20261204/models/decision_context.pt   # arms decision*
RSI_CKPT=D:/Trustmed-RL/analysis/order_tools_rlcd_rsi_20261204/models/medium_rsi.pt                   # arms rsi*
ECG="Physiologic/Cardiac rhythm testing"                                                              # arms *_ecgall
mkdir -p "$HERE/runs/$SET/logs"
one() {
  local arm=$1 p=$2 sub="$SET/$1_p$2" log="$HERE/runs/$SET/logs/$1_p$2.log"
  if [ -s "$HERE/runs/$sub/trajectories.jsonl" ]; then echo "$sub: already on file, kept"; return 0; fi
  case "$arm" in
    own)      PASS=$p REPLAY="$REPLAY_DIR" REPLAY_STRICT=1 SEARCH_URL="$SEARCH" bash "$HERE/scripts/run_nogate.sh" own "$sub" 1 1 "$CASE" ;;
    decision) PASS=$p REPLAY="$REPLAY_DIR" REPLAY_STRICT=1 SEARCH_URL="$SEARCH" DECISION_CKPT="$FIRST_CKPT" bash "$HERE/scripts/run_nogate.sh" decision "$sub" 1 1 "$CASE" ;;
    rsi)      PASS=$p REPLAY="$REPLAY_DIR" REPLAY_STRICT=1 SEARCH_URL="$SEARCH" DECISION_CKPT="$RSI_CKPT" bash "$HERE/scripts/run_nogate.sh" decision "$sub" 1 1 "$CASE" ;;
    rsi_nosearch) PASS=$p REPLAY="$REPLAY_DIR" REPLAY_STRICT=1 DECISION_CKPT="$RSI_CKPT" bash "$HERE/scripts/run_nogate.sh" decision "$sub" 1 1 "$CASE" ;;
    rsi_ecgall) PASS=$p REPLAY="$REPLAY_DIR" REPLAY_STRICT=1 SEARCH_URL="$SEARCH" DECISION_CKPT="$RSI_CKPT" ALL_STAGES="$ECG" bash "$HERE/scripts/run_nogate.sh" decision "$sub" 1 1 "$CASE" ;;
    own_ecgall) PASS=$p REPLAY="$REPLAY_DIR" REPLAY_STRICT=1 SEARCH_URL="$SEARCH" ALL_STAGES="$ECG" bash "$HERE/scripts/run_nogate.sh" own "$sub" 1 1 "$CASE" ;;
    nosearch) PASS=$p REPLAY="$REPLAY_DIR" REPLAY_STRICT=1 bash "$HERE/scripts/run_nogate.sh" own "$sub" 1 1 "$CASE" ;;
    decision_nosearch) PASS=$p REPLAY="$REPLAY_DIR" REPLAY_STRICT=1 DECISION_CKPT="$FIRST_CKPT" bash "$HERE/scripts/run_nogate.sh" decision "$sub" 1 1 "$CASE" ;;
    nosearch_noimg) PASS=$p REPLAY="$REPLAY_DIR" REPLAY_STRICT=1 NO_IMAGES=1 bash "$HERE/scripts/run_nogate.sh" own "$sub" 1 1 "$CASE" ;;
    own_noimg) PASS=$p REPLAY="$REPLAY_DIR" REPLAY_STRICT=1 NO_IMAGES=1 SEARCH_URL="$SEARCH" bash "$HERE/scripts/run_nogate.sh" own "$sub" 1 1 "$CASE" ;;
    gate)     PASS=$p REPLAY="$REPLAY_DIR" REPLAY_STRICT=1 KEEP_GATE=1 bash "$HERE/scripts/run_nogate.sh" own "$sub" 1 1 "$CASE" ;;
    gate_search) PASS=$p REPLAY="$REPLAY_DIR" REPLAY_STRICT=1 KEEP_GATE=1 SEARCH_URL="$SEARCH" bash "$HERE/scripts/run_nogate.sh" own "$sub" 1 1 "$CASE" ;;
    *) echo "unknown arm $arm"; return 2 ;;
  esac > "$log" 2>&1
  echo "$sub: $(grep -o 'INFO PMC[^ ]* done.*' "$log" | tail -1 | cut -c6-160) $(grep -o 'exit rc=[0-9]*' "$log" | tail -1)"
}
n=0
for p in $(seq "$FIRST" "$LAST"); do
  for arm in "${ARMS[@]}"; do
    one "$arm" "$p" &
    n=$((n + 1))
    if [ $((n % JOBS)) -eq 0 ]; then wait; fi
  done
done
wait
