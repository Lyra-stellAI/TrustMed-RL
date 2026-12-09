#!/usr/bin/env bash
# box_corpus_finish.sh -- runs ON the box of nogate_cov_20261204, when the corpus pull has stalled.
#
# 2026-12-04: after ~100 GB the Hugging Face transfer of box_all_cov.sh dropped to 0-4 MiB/s (one stream; the box's
# own link still gave 105 MiB/s to another host), with one file missing: pubmed/docs.arrow (43.8 GB). 16 range
# requests side by side over plain HTTP gave 98 MiB/s. This script
#   1. stops that pull,
#   2. fetches pubmed/docs.arrow from the dataset Amber named that day ("use
#      https://huggingface.co/datasets/Trustmed-RL/trustmed-medical-retrieval": public, no token; the same commit
#      and the same 26 files, size and sha256, as the repo name the pull used) over 16 range requests,
#   3. fetches statpearls + textbooks from the private repo, one plain stream per file (/root/.hf_tok, deleted here),
#   4. checks every corpus file against the md5 list of the search package,
#   5. starts the search server (all four corpora) and waits for it.
# One line in /workspace/logs/ready.txt says how it ended: "READY <seconds>" or "FAILED <why>".
#   setsid nohup bash /workspace/scripts/box_corpus_finish.sh > /workspace/logs/corpus_finish.out 2>&1 < /dev/null &
set -u
W=/workspace; LOG=$W/logs; ROOT=$W/corpus/local_corpus; S=$W/search
REPO=Trustmed-RL/trustmed-medical-retrieval
REV=a89cc17cf2a084d294f16027423d3f9e84e2d989
BYTES=43768079226
PRIVATE=Lyra-stellAI/trustmed-local-corpus-2026-07
export HF_HUB_DISABLE_XET=1          # whatever the search server still fetches (its query encoder) comes over plain HTTP
t0=$(date +%s)
say() { echo "[finish $(date -u +%FT%TZ) +$(( $(date +%s) - t0 ))s] $*"; }
TOKF=/root/.hf_tok_finish            # a copy: the stage stopped below deletes /root/.hf_tok as it exits
end() { rm -f /root/.hf_tok "$TOKF" /root/.hf_hdr; echo "$*" > "$LOG/ready.txt"; say "$*"; }
rm -f "$LOG/ready.txt"
[ -s /root/.hf_tok ] || { end "FAILED /root/.hf_tok missing (the read token for statpearls + textbooks)"; exit 1; }
( umask 077; cp /root/.hf_tok "$TOKF" )

say "stopping the stalled pull"
pkill -f '[b]ox_all_cov.sh'; pkill -f '[b]ox_setup_cov.sh corpus'; pkill -f '[p]ull_prebuilt.sh'; pkill -f '[d]lenv/bin/python -'
sleep 3
rm -rf "$ROOT/.cache"
command -v aria2c >/dev/null 2>&1 || { say "installing aria2"; apt-get update -qq >/dev/null 2>&1; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq aria2 >/dev/null 2>&1; }
command -v aria2c >/dev/null 2>&1 || { end "FAILED aria2 did not install"; exit 1; }

# 3. the two private sources, beside the big file
(
  umask 077
  printf 'Authorization: Bearer %s\n' "$(tr -d '\r\n' < "$TOKF")" > /root/.hf_hdr
  HF_TOKEN="$(tr -d '\r\n' < "$TOKF")" PRIVATE=$PRIVATE "$W/dlenv/bin/python" - > /tmp/private.list <<'PY'
import os
from huggingface_hub import HfApi
info = HfApi().dataset_info(os.environ["PRIVATE"], token=os.environ["HF_TOKEN"])
for s in info.siblings:
    if s.rfilename.startswith(("statpearls/", "textbooks/")):
        print(info.sha, s.rfilename)
PY
  n=$(wc -l < /tmp/private.list)
  [ "$n" -gt 0 ] || { echo "PRIVATE_FAILED no file listed"; exit 1; }
  while read -r rev path; do
    mkdir -p "$ROOT/$(dirname "$path")"
    echo "https://huggingface.co/datasets/$PRIVATE/resolve/$rev/$path $ROOT/$path"
  done < /tmp/private.list | xargs -P 12 -n 2 sh -c 'curl -sS -L --fail --retry 5 --retry-delay 3 -H @/root/.hf_hdr -o "$1" "$0" || echo "CURL_FAILED $0"'
  rm -f /root/.hf_hdr /root/.hf_tok "$TOKF"
  echo "PRIVATE_DONE $n files"
) > "$LOG/corpus_private.log" 2>&1 &
pp=$!

# 2. the one missing public file
say "pubmed/docs.arrow from $REPO@${REV:0:12} over 16 range requests"
cd "$ROOT/pubmed" || { end "FAILED no pubmed directory under $ROOT"; exit 1; }
rm -f docs.arrow docs.arrow.aria2
aria2c -x16 -s16 -k 32M --file-allocation=none --allow-overwrite=true --auto-file-renaming=false \
  --max-tries=0 --retry-wait=2 --timeout=30 --connect-timeout=15 --console-log-level=warn --summary-interval=30 \
  -d "$ROOT/pubmed" -o docs.arrow "https://huggingface.co/datasets/$REPO/resolve/$REV/pubmed/docs.arrow" > "$LOG/corpus_docs_arrow.log" 2>&1
rc=$?
got=$(stat -c %s docs.arrow 2>/dev/null || echo 0)
say "aria2 rc=$rc, docs.arrow $got bytes (the dataset lists $BYTES)"
if [ $rc -ne 0 ] || [ "$got" != "$BYTES" ]; then end "FAILED docs.arrow (aria2 rc=$rc, $got of $BYTES bytes)"; exit 1; fi
wait $pp
say "private sources: $(tail -n 1 "$LOG/corpus_private.log" | cut -c1-200)"
if grep -q 'CURL_FAILED\|PRIVATE_FAILED' "$LOG/corpus_private.log" || ! grep -q PRIVATE_DONE "$LOG/corpus_private.log"; then
  end "FAILED private corpus: $(grep -m 1 'FAILED\|rror' "$LOG/corpus_private.log" | cut -c1-200)"; exit 1; fi

# 4. the md5 list of the search package, as pull_prebuilt.sh checks it (a listed file that is absent is named, not failed)
say "md5 of every corpus file against $S/corpus_prebuilt.md5"
cd "$ROOT" || exit 1
grep -E "  [.]/(pubmed|statpearls|textbooks|wikipedia)/" "$S/corpus_prebuilt.md5" > /tmp/md5.all
: > /tmp/md5.have; : > /tmp/md5.absent
while read -r sum path; do if [ -f "$path" ]; then echo "$sum  $path" >> /tmp/md5.have; else echo "$path" >> /tmp/md5.absent; fi; done < /tmp/md5.all
rm -f /tmp/md5part.*; split -l 1 /tmp/md5.have /tmp/md5part.
if ls /tmp/md5part.* | xargs -P 8 -n 1 md5sum -c --quiet > "$LOG/corpus_md5.log" 2>&1; then
  say "CORPUS_OK: $(wc -l < /tmp/md5.have) files match; listed and absent: $(tr '\n' ' ' < /tmp/md5.absent)"
else end "FAILED md5: $(grep -m 3 -i 'FAILED\|No such' "$LOG/corpus_md5.log" | tr '\n' ' ' | cut -c1-300)"; exit 1; fi
for s in pubmed statpearls textbooks wikipedia; do
  [ -f "$ROOT/$s/manifest.json" ] || { end "FAILED $s/manifest.json missing"; exit 1; }
done
echo "[box $(date -u +%FT%TZ)] CORPUS_STAGE_DONE (box_corpus_finish.sh)" >> "$LOG/corpus.log"
du -sh "$ROOT"/* | sed 's/^/   /'

# 5. the search server
if ! pgrep -f '[m]edical_search.server' >/dev/null; then
  bash "$W/scripts/box_setup_cov.sh" search > "$LOG/box_all_search.log" 2>&1 || { end "FAILED search start: $(tail -n 1 "$LOG/box_all_search.log")"; exit 1; }
fi
for i in $(seq 1 240); do
  case "$(curl -s -m 5 http://127.0.0.1:8130/health 2>/dev/null | head -c 400)" in *'"status"'*) end "READY $(( $(date +%s) - t0 ))s"; exit 0 ;; esac
  if [ "$i" -gt 6 ] && ! pgrep -f '[m]edical_search.server' >/dev/null; then
    end "FAILED search exited: $(tail -n 3 "$LOG/serve_search.log" 2>/dev/null | tr '\n' ' ' | cut -c1-400)"; exit 1; fi
  [ $(( i % 12 )) -eq 0 ] && say "waiting for the search server: $(tail -n 1 "$LOG/serve_search.log" 2>/dev/null | cut -c1-160)"
  sleep 5
done
end "FAILED search not serving after 20 min"; exit 1
