#!/usr/bin/env bash
# box_corpus_fast.sh -- runs ON the box of nogate_cov_20261204, as the corpus step of box_all_cov.sh.
#
# The four search corpora over plain HTTP range requests instead of the Hugging Face transfer client. On 2026-12-04
# that client fell to 0-4 MiB/s after ~100 GB (see box_corpus_finish.sh), while 16 range requests on one file
# gave 55-98 MiB/s. Same files and the same check as scripts/box_setup_cov.sh corpus:
#   pubmed + wikipedia      Trustmed-RL/trustmed-medical-retrieval (public; Amber 2026-12-04 05:42 EST), commit REV:
#                           aria2c, 16 connections per file, 3 files at a time
#   statpearls + textbooks  Lyra-stellAI/trustmed-local-corpus-2026-07 (private; read token in /root/.hf_tok, which
#                           box_all_cov.sh deletes when this step has ended): curl, 12 files at a time
#   then every file against the md5 list of the search package (corpus_prebuilt.md5), as pull_prebuilt.sh does.
# Exit 0, and the line CORPUS_STAGE_DONE, only when every listed file is there with its listed size and md5.
# Safe to run again: finished files are kept, unfinished ones go on from where they stopped.
set -u
W=/workspace; LOG=$W/logs; ROOT=$W/corpus/local_corpus; S=$W/search
REPO=Trustmed-RL/trustmed-medical-retrieval
REV=a89cc17cf2a084d294f16027423d3f9e84e2d989
PRIVATE=Lyra-stellAI/trustmed-local-corpus-2026-07
export HF_HUB_DISABLE_XET=1
t0=$(date +%s)
say() { echo "[corpus $(date -u +%FT%TZ) +$(( $(date +%s) - t0 ))s] $*"; }
[ -s /root/.hf_tok ] || { say "FAILED /root/.hf_tok missing (the read token for statpearls + textbooks)"; exit 1; }
mkdir -p "$ROOT" "$LOG"
command -v aria2c >/dev/null 2>&1 || { say "installing aria2"; apt-get update -qq >/dev/null 2>&1; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq aria2 >/dev/null 2>&1; }
command -v aria2c >/dev/null 2>&1 || { say "FAILED aria2 did not install"; exit 1; }

# 1. what to fetch: the public files with their sizes, the private files with the commit they are read at
HF_TOKEN="$(tr -d '\r\n' < /root/.hf_tok)" REPO=$REPO REV=$REV PRIVATE=$PRIVATE ROOT=$ROOT "$W/dlenv/bin/python" - <<'PY' || { say "FAILED listing the two datasets"; exit 1; }
import os
from huggingface_hub import HfApi
api = HfApi()
repo, rev, private, root = (os.environ[k] for k in ("REPO", "REV", "PRIVATE", "ROOT"))
pub = api.dataset_info(repo, revision=rev, files_metadata=True)
rows = [(s.rfilename, s.size) for s in pub.siblings if s.rfilename.startswith(("pubmed/", "wikipedia/"))]
with open("/tmp/public.aria2", "w") as f, open("/tmp/public.sizes", "w") as g:
    for path, size in sorted(rows, key=lambda r: -(r[1] or 0)):
        f.write("https://huggingface.co/datasets/%s/resolve/%s/%s\n  dir=%s\n  out=%s\n"
                % (repo, rev, path, os.path.join(root, os.path.dirname(path)), os.path.basename(path)))
        g.write("%d %s\n" % (size if size is not None else -1, path))
prv = api.dataset_info(private, token=os.environ["HF_TOKEN"])
n = 0
with open("/tmp/private.list", "w") as f:
    for s in prv.siblings:
        if s.rfilename.startswith(("statpearls/", "textbooks/")):
            f.write("%s %s\n" % (prv.sha, s.rfilename))
            n += 1
print("public: %d files, %.1f GB at %s | private: %d files at %s" % (len(rows), sum(r[1] or 0 for r in rows) / 1e9, rev[:12], n, prv.sha[:12]))
if not rows or not n:
    raise SystemExit(1)
PY

# 2. the two private sources, beside the public pull
(
  umask 077
  printf 'Authorization: Bearer %s\n' "$(tr -d '\r\n' < /root/.hf_tok)" > /root/.hf_hdr
  while read -r rev path; do
    mkdir -p "$ROOT/$(dirname "$path")"
    echo "https://huggingface.co/datasets/$PRIVATE/resolve/$rev/$path $ROOT/$path"
  done < /tmp/private.list | xargs -P 12 -n 2 sh -c 'curl -sS -L --fail --retry 5 --retry-delay 3 -H @/root/.hf_hdr -o "$1" "$0" || echo "CURL_FAILED $0"'
  rm -f /root/.hf_hdr
  echo "PRIVATE_DONE $(wc -l < /tmp/private.list) files"
) > "$LOG/corpus_private.log" 2>&1 &
pp=$!

# 3. the public sources: up to three tries, each goes on from the control files of the one before
rc=1
for try in 1 2 3; do
  say "public pull, try $try: $(wc -l < /tmp/public.sizes) files from $REPO@${REV:0:12}"
  aria2c -i /tmp/public.aria2 -j 3 -x16 -s16 -k 32M --file-allocation=none --continue=true --auto-file-renaming=false \
    --max-tries=20 --retry-wait=3 --timeout=30 --connect-timeout=15 --console-log-level=warn --summary-interval=60 \
    >> "$LOG/corpus_aria2.log" 2>&1
  rc=$?
  say "aria2 rc=$rc; on disk: $(du -sh "$ROOT" 2>/dev/null | cut -f1)"
  [ $rc -eq 0 ] && break
  sleep 10
done
bad=0
while read -r size path; do
  got=$(stat -c %s "$ROOT/$path" 2>/dev/null || echo 0)
  if [ "$got" != "$size" ]; then say "SIZE $path: $got of $size bytes"; bad=$(( bad + 1 )); fi
done < /tmp/public.sizes
wait $pp
rm -f /root/.hf_hdr
say "private sources: $(tail -n 1 "$LOG/corpus_private.log" | cut -c1-200)"
if grep -q 'CURL_FAILED' "$LOG/corpus_private.log" || ! grep -q PRIVATE_DONE "$LOG/corpus_private.log"; then
  say "FAILED private corpus: $(grep -m 1 'FAILED\|rror' "$LOG/corpus_private.log" | cut -c1-200)"; exit 1; fi
if [ $rc -ne 0 ] || [ $bad -ne 0 ]; then say "FAILED public corpus: aria2 rc=$rc, $bad file(s) with the wrong size"; exit 1; fi

# 4. the md5 list of the search package, as pull_prebuilt.sh checks it (a listed file that is absent is named, not failed)
say "md5 of every corpus file against $S/corpus_prebuilt.md5"
cd "$ROOT" || exit 1
grep -E "  [.]/(pubmed|statpearls|textbooks|wikipedia)/" "$S/corpus_prebuilt.md5" > /tmp/md5.all
: > /tmp/md5.have; : > /tmp/md5.absent
while read -r sum path; do if [ -f "$path" ]; then echo "$sum  $path" >> /tmp/md5.have; else echo "$path" >> /tmp/md5.absent; fi; done < /tmp/md5.all
rm -f /tmp/md5part.*; split -l 1 /tmp/md5.have /tmp/md5part.
if ls /tmp/md5part.* | xargs -P 8 -n 1 md5sum -c --quiet > "$LOG/corpus_md5.log" 2>&1; then
  say "CORPUS_OK: $(wc -l < /tmp/md5.have) files match; listed and absent: $(tr '\n' ' ' < /tmp/md5.absent)"
else say "FAILED md5: $(grep -m 3 -i 'FAILED\|No such' "$LOG/corpus_md5.log" | tr '\n' ' ' | cut -c1-300)"; exit 1; fi
for s in pubmed statpearls textbooks wikipedia; do
  [ -f "$ROOT/$s/manifest.json" ] || { say "FAILED $s/manifest.json missing"; exit 1; }
done
du -sh "$ROOT"/* | sed 's/^/   /'
say "CORPUS_STAGE_DONE (box_corpus_fast.sh)"
