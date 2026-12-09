#!/usr/bin/env bash
# box_idle_stop.sh [minutes, default 40]     stops this folder's rented box when nothing has used it for a while
#
# The box bills per hour while it runs. This waits <minutes>; from then on, as long as a run of this folder wrote a
# .jsonl under runs/ in the last 5 minutes, it waits 5 more; then `box.py stop` (the instance is stopped: its disk,
# with the corpus and the weights, is kept and billed at the stopped rate; nothing is destroyed).
# To cancel: kill this script. To use the box again afterwards: python scripts/box.py up
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
MIN=${1:-40}
end=$(( $(date +%s) + MIN * 60 ))
echo "[$(date -u +%FT%TZ)] the box is stopped at $(date -u -d "@$end" +%H:%MZ) unless a run is writing then"
while :; do
  now=$(date +%s)
  if [ "$now" -ge "$end" ]; then
    busy=$(find "$HERE/runs" -name '*.jsonl' -newermt "-5 minutes" 2>/dev/null | head -n 1)
    [ -z "$busy" ] && break
    end=$(( now + 300 ))
    echo "[$(date -u +%FT%TZ)] a run is writing ($busy): 5 more minutes"
  fi
  sleep 20
done
echo "[$(date -u +%FT%TZ)] nothing has run for 5 minutes: stopping the box"
/c/Users/Amber/miniconda3/python.exe "$HERE/scripts/box.py" stop
echo "[$(date -u +%FT%TZ)] box.py stop rc=$?"
