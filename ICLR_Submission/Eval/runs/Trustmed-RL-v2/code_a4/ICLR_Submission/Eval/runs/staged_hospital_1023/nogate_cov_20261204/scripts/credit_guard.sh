#!/usr/bin/env bash
# credit_guard.sh COV_NAME [RESERVE] -- runs beside scripts/two_runs.sh COV_NAME ... and ends with it.
#
# The two stopped disks of this folder bill about $0.13 an hour whatever happens, and an account at zero credit can lose
# its instances. So when the vast.ai credit falls under RESERVE dollars (default 0.45 = about 3.5 hours of that rent)
# the waiting for a GPU is ended (runs/COV_NAME/stop_waiting) and the box of .box/instance.txt is stopped, again at
# every look until two_runs.sh has ended (runs/COV_NAME/running is gone). Nothing is rented or destroyed here.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PY=/c/Users/Amber/miniconda3/python.exe
A=${1:?the folder of the first run under runs/}; RES=${2:-0.45}
DA=$HERE/runs/$A; LOG=$DA/two_runs.log
export PYTHONIOENCODING=utf-8
credit() { "$PY" "$HERE/scripts/box.py" status 2>/dev/null | sed -n 's/.*credit:\{0,1\} \$\([0-9.]*\).*/\1/p' | head -n 1; }
echo "[credit $(date -u +%FT%TZ)] watching the credit beside $A: \$$(credit) now, the box is stopped under \$$RES" | tee -a "$LOG"
while [ -f "$DA/running" ]; do
  c=$(credit)
  if [ -n "$c" ] && "$PY" -c "import sys; sys.exit(0 if float(sys.argv[1]) < float(sys.argv[2]) else 1)" "$c" "$RES"; then
    echo "[credit $(date -u +%FT%TZ)] CREDIT \$$c IS UNDER \$$RES: no more waiting for a GPU, the box is stopped" | tee -a "$LOG"
    touch "$DA/stop_waiting"
    "$PY" "$HERE/scripts/box.py" stop 2>&1 | tail -n 1 | tee -a "$LOG"
  fi
  for i in $(seq 1 12); do [ -f "$DA/running" ] || break; sleep 10; done
done
echo "[credit $(date -u +%FT%TZ)] two_runs.sh has ended: the credit is \$$(credit)" | tee -a "$LOG"
