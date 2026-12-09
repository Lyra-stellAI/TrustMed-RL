#!/usr/bin/env bash
# box_wait_free.sh [minutes, default 180] [seconds between looks, default 240] [command to run once the box serves]
#
# The stopped instance of this folder cannot start while its GPU is rented to someone else (2026-12-04: stopped
# at 07:00 EST by box_idle_stop.sh, taken minutes later). vast.ai offers to queue the start; a queued start would
# begin, and bill, whenever the GPU comes free -- also when nobody is here any more. So this never leaves a request
# queued: every look asks for the start and, if the answer is "queued", withdraws it at once. When a look finds the
# GPU free the instance starts, `box.py up` restarts both servers and opens the tunnel, and then the command given
# as the third argument is run (e.g. "bash scripts/testset_run.sh"). If `up` fails with the instance running, the box
# is left up for 20 minutes (box_idle_stop.sh) and then stopped.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PY=/c/Users/Amber/miniconda3/python.exe
ID=$(cat "$HERE/.box/instance.txt" 2>/dev/null)
MIN=${1:-180}; POLL=${2:-240}; THEN=${3:-}
[ -n "$ID" ] || { echo "no instance on file"; exit 2; }
command -v vastai >/dev/null 2>&1 || export PATH="$PATH:/c/Users/Amber/miniconda3/Scripts:/c/Users/Amber/miniconda3"
say() { echo "[wait $(date -u +%FT%TZ)] $*"; }
status() {   # the instance's actual status, or `none`
  vastai show instances --raw 2>/dev/null | "$PY" -c "
import sys, json
for i in json.load(sys.stdin):
    if str(i['id']) == '$ID':
        print(i.get('actual_status') or 'none')
" 2>/dev/null
}
end=$(( $(date +%s) + MIN * 60 )); n=0
say "instance $ID: a look every ${POLL}s until $(date -u -d "@$end" +%H:%MZ); no start request is left queued between looks"
while [ "$(date +%s)" -lt "$end" ]; do
  n=$(( n + 1 ))
  reply=$(vastai start instance "$ID" 2>&1 | head -n 2 | tr '\n' ' ')
  started=""
  case "$reply" in
    *unavailable*|*queued*) ;;
    *) for k in 1 2 3 4 5 6; do
         s=$(status)
         case "$s" in running|loading) started=1; break ;; esac
         sleep 10
       done ;;
  esac
  if [ -n "$started" ]; then
    say "look $n: the instance is starting ($reply)"
    if "$PY" "$HERE/scripts/box.py" up; then
      say "the box serves"
      if [ -n "$THEN" ]; then say "running: $THEN"; cd "$HERE" && exec bash -c "$THEN"; fi
      exit 0
    fi
    say "box.py up failed with the instance started: it is left up for 20 minutes, then stopped"
    bash "$HERE/scripts/box_idle_stop.sh" 20
    exit 1
  fi
  vastai stop instance "$ID" > /dev/null 2>&1          # withdraw the request: nothing stays queued
  [ $(( n % 5 )) -eq 1 ] && say "look $n: the GPU is still rented out (${reply:0:90}); request withdrawn"
  sleep "$POLL"
done
vastai stop instance "$ID" > /dev/null 2>&1
say "the GPU did not come free in $MIN minutes; no request is pending"
exit 1
