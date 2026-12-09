#!/usr/bin/env bash
# wait_either_box.sh NAME [REF ...] -- scripts/single_100.sh NAME REF... on whichever of this folder's two stopped
# boxes gets its GPU back first.
#
# A stopped vast.ai instance keeps its disk, not its GPU: someone else may be renting it (2026-12-04 the GPU of
# 64048193 was gone for 5.5 hours; 2026-12-05 04:24 EST both boxes were taken at once). This tries the boxes in turn:
# the state of one (instance.txt, box_addr.txt, known_hosts, vllm_key.txt, kept in .box/new_64186945 and
# .box/old_64048193) is copied into .box/, single_100.sh asks for a start and withdraws it after TRY_MIN minutes
# (default 3) when the GPU does not come; then the other box; then WAIT_PAUSE_S seconds (default 120) and again, for
# at most WAIT_MAX_MIN minutes (default 480). The first box that starts runs NAME, and single_100.sh stops it.
# Nothing is rented here and nothing is destroyed. To end the waiting: create runs/NAME/stop_waiting
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
BOX=$HERE/.box
NAME=${1:?the folder of the run under runs/}
D=$HERE/runs/$NAME; LOG=$D/wait.log
MAX_MIN=${WAIT_MAX_MIN:-480}; PAUSE=${WAIT_PAUSE_S:-120}
CANDS=(new_64186945 old_64048193)
say() { echo "[wait $(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
end=$(( $(date +%s) + MAX_MIN * 60 ))
round=0
rm -f "$D/stop_waiting"
say "waiting for the GPU of either box (${CANDS[*]}), at most $MAX_MIN minutes; then: single_100.sh $*"
while [ "$(date +%s)" -lt "$end" ]; do
  round=$(( round + 1 ))
  for c in "${CANDS[@]}"; do
    if [ -f "$D/stop_waiting" ]; then say "runs/$NAME/stop_waiting is there: no more tries; both boxes are stopped"; exit 7; fi
    for f in instance.txt box_addr.txt known_hosts vllm_key.txt; do
      cp -p "$BOX/$c/$f" "$BOX/$f" || { say "no $BOX/$c/$f: stopping here"; exit 4; }
    done
    id=$(tr -d '\r\n ' < "$BOX/instance.txt")
    [ $(( round % 5 )) -eq 1 ] && say "round $round: asking for instance $id"
    BOX_WAIT_MIN=${TRY_MIN:-3} bash "$HERE/scripts/single_100.sh" "$@" >> "$D/single_stdout_wait.log" 2>&1
    rc=$?
    if [ $rc -ne 6 ]; then
      for f in instance.txt box_addr.txt known_hosts vllm_key.txt; do cp -p "$BOX/$f" "$BOX/$c/$f"; done   # its address of today
      say "instance $id came up in round $round: the run ended rc=$rc"
      exit $rc
    fi
  done
  sleep "$PAUSE"
done
say "NO GPU in $MAX_MIN minutes ($round rounds): nothing was run; both boxes are stopped"
exit 6
