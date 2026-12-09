#!/usr/bin/env bash
# =============================================================================
# archive_run.sh — save EVERYTHING a run must leave behind, verify it, and gate the box destroy.
# =============================================================================
# The list of what to save lives in tools/archive_manifest.py (tiers A/B/C), not in this script.
#
#   bash launch/archive_run.sh <RUN_DIR> live      # tier A only; safe while the trainer runs (supervisor calls
#                                                  # this after every eval): tarball -> HF + manifest
#   bash launch/archive_run.sh <RUN_DIR> final     # after the trainer exits: reports + tier A + tier B (retained
#                                                  # merged weights) -> HF, tier C (actor shards of best+last, incl.
#                                                  # optimizer) -> ARCHIVE_SSH storage host if set; verify all; write
#                                                  # archive/ARCHIVE_OK only when every copy verifies
#   bash launch/archive_run.sh <RUN_DIR> gate      # exit 0 + "SAFE TO DESTROY" only if a verified final archive
#                                                  # exists and nothing under the run changed since
#
# Env: HF_ARCHIVE_REPO (default andyjoecn/TrustMed-RL-<run tag>), HF_TOKEN / HF_TOKEN_WRITE (write access),
#      ARCHIVE_SSH ("-p PORT root@host", storage host for tier C; unset = tier C skipped, LOUDLY),
#      ARCHIVE_DIR (remote root, default /workspace/archive), SHARD_STEPS (default: best + last saved step)
# Rules baked in (2026-08-28 incident, 2026-09-08 audit): the source is never the only copy; HF LFS sha256
# and remote sha256 are checked against the local manifest before ARCHIVE_OK exists; `gate` is the only
# thing a destroy command should trust.
set -uo pipefail
RUN_DIR="${1:?usage: archive_run.sh <RUN_DIR> live|final|gate}"
MODE="${2:-final}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GRPO_HOME="$(dirname "$HERE")"
A="$RUN_DIR/archive"; mkdir -p "$A"
TAG="$(basename "$RUN_DIR")"
HF_REPO="${HF_ARCHIVE_REPO:-andyjoecn/TrustMed-RL-${TAG}}"
export HF_TOKEN="${HF_TOKEN_WRITE:-${HF_TOKEN:-}}"
log() { echo "[archive $(date -u +%T)] $*" | tee -a "$A/archive.log"; }
PY=python3; command -v python3 >/dev/null 2>&1 || PY=python

trainer_running() { pgrep -f "verl.trainer.main_ppo" >/dev/null 2>&1; }

# ---------------------------------------------------------------- gate
if [[ "$MODE" == "gate" ]]; then
  if [[ ! -f "$A/ARCHIVE_OK" ]]; then echo "DO NOT DESTROY: no verified final archive ($A/ARCHIVE_OK missing)"; exit 2; fi
  if trainer_running; then echo "DO NOT DESTROY: trainer still running"; exit 2; fi
  # anything written after the archive? (append-only ledgers grow only while training; a later eval or merge would)
  newer=$(find "$RUN_DIR" -type f -newer "$A/ARCHIVE_OK" ! -path "$A/*" ! -name "*.log" 2>/dev/null | head -5)
  if [[ -n "$newer" ]]; then echo "DO NOT DESTROY: files changed after the archive:"; echo "$newer"; exit 2; fi
  if ! $PY "$GRPO_HOME/tools/archive_manifest.py" verify --manifest "$A/manifest.json" --root "$RUN_DIR" >/dev/null; then
    echo "DO NOT DESTROY: local files no longer match the archived manifest"; exit 2; fi
  echo "SAFE TO DESTROY: $(cat "$A/ARCHIVE_OK")"; exit 0
fi

# ---------------------------------------------------------------- live (tier A, while training)
if [[ "$MODE" == "live" ]]; then
  [[ -n "$HF_TOKEN" ]] || { log "live: no HF token -- skipped"; exit 0; }
  $PY "$GRPO_HOME/tools/archive_manifest.py" build --run-dir "$RUN_DIR" --tier a --out "$A/manifest_live.json" --no-sha >>"$A/archive.log" 2>&1 || { log "live: manifest build failed"; exit 1; }
  ( cd "$RUN_DIR" && tar czf "$A/tierA_live.tgz" -T <($PY -c "import json,sys; [print(e['path']) for e in json.load(open(sys.argv[1]))['files']]" "$A/manifest_live.json") ) 2>>"$A/archive.log" \
    || { log "live: tar failed"; exit 1; }
  HF_REPO="$HF_REPO" A="$A" $PY - <<'PY' >>"$A/archive.log" 2>&1 || { log "live: HF upload failed (kept locally at $A/tierA_live.tgz)"; exit 1; }
import os
from huggingface_hub import HfApi
api = HfApi(); repo = os.environ["HF_REPO"]
api.create_repo(repo, private=True, exist_ok=True)
api.upload_file(path_or_fileobj=os.path.join(os.environ["A"], "tierA_live.tgz"), path_in_repo="archive/tierA_live.tgz", repo_id=repo,
                commit_message="live tier-A snapshot (ledgers + telemetry)")
api.upload_file(path_or_fileobj=os.path.join(os.environ["A"], "manifest_live.json"), path_in_repo="archive/manifest_live.json", repo_id=repo)
print("LIVE_OK")
PY
  log "live: tier A snapshot -> $HF_REPO/archive/tierA_live.tgz ($(du -h "$A/tierA_live.tgz" | cut -f1))"
  exit 0
fi

# ---------------------------------------------------------------- final
[[ "$MODE" == "final" ]] || { echo "unknown mode $MODE"; exit 64; }
if trainer_running && [[ "${ARCHIVE_FORCE:-0}" != "1" ]]; then log "final: trainer still running -- refusing (ARCHIVE_FORCE=1 to override)"; exit 2; fi
rm -f "$A/ARCHIVE_OK"

# 1. reports that only exist if someone runs them
ALGO="$($PY -c "import json,sys; print((json.load(open(sys.argv[1])).get('ALGO') or 'gigpo'))" "$RUN_DIR/launch_knobs.json" 2>/dev/null || echo gigpo)"
( cd "$HERE" && $PY reward_health.py --run "$RUN_DIR" --algo "$ALGO" > "$A/reward_health.txt" 2>&1; echo "exit=$?" >> "$A/reward_health.txt" ) || true
( cd "$HERE" && $PY analyze_run.py --run "$RUN_DIR" > "$A/analyze_run.txt" 2>&1 ) || true
( cd "$HERE" && $PY live_monitor.py --run-dir "$RUN_DIR" --once --no-phase > "$A/monitor_summary.txt" 2>&1 ) || true
[[ -f "$GRPO_HOME/run_env.txt" && ! -f "$RUN_DIR/run_env.txt" ]] && cp "$GRPO_HOME/run_env.txt" "$RUN_DIR/run_env.txt"

# 2. which actor shards are tier C: best (supervisor final.json / retained.json) + last saved
LAST=$(ls -d "$RUN_DIR"/ckpt/global_step_* 2>/dev/null | sed 's/.*global_step_//' | sort -n | tail -1)
BEST=$($PY - "$RUN_DIR" <<'PY' 2>/dev/null
import json, sys, os
r = sys.argv[1]
for f, k in (("final.json", "final_step"), ("supervisor.json", "best_step")):
    p = os.path.join(r, f)
    if os.path.exists(p):
        v = json.load(open(p)).get(k)
        if v: print(v); break
PY
)
SHARD_STEPS="${SHARD_STEPS:-$(echo "$BEST $LAST" | tr ' ' '\n' | grep -v '^$' | sort -nu | tr '\n' ',' | sed 's/,$//')}"
log "final: run $TAG | algo $ALGO | HF $HF_REPO | tier C steps: ${SHARD_STEPS:-none} | storage: ${ARCHIVE_SSH:-UNSET}"

# 3. manifest (tier A+B always; +C when a storage host is configured)
TIER=ab; [[ -n "${ARCHIVE_SSH:-}" && -n "$SHARD_STEPS" ]] && TIER=abc
$PY "$GRPO_HOME/tools/archive_manifest.py" build --run-dir "$RUN_DIR" --tier "$TIER" --shard-steps "${SHARD_STEPS:-}" --out "$A/manifest.json" | tee -a "$A/archive.log" \
  || { log "manifest build failed"; exit 1; }

# 4. tier A tarball + tier B folders -> HF
[[ -n "$HF_TOKEN" ]] || { log "FATAL no HF token (HF_TOKEN_WRITE / HF_TOKEN): the primary durable copy cannot be made"; exit 1; }
( cd "$RUN_DIR" && tar czf "$A/tierA.tgz" -T <($PY -c "import json,sys; [print(e['path']) for e in json.load(open(sys.argv[1]))['files'] if not e['path'].startswith(('retained/global_step_','ckpt/global_step_'))]" "$A/manifest.json") ) \
  || { log "tier A tar failed"; exit 1; }
HF_REPO="$HF_REPO" A="$A" RUN_DIR="$RUN_DIR" TAG="$TAG" $PY - <<'PY' 2>&1 | tee -a "$A/archive.log" | tail -3
import os, glob
from huggingface_hub import HfApi
api = HfApi(); repo = os.environ["HF_REPO"]; A = os.environ["A"]; R = os.environ["RUN_DIR"]
api.create_repo(repo, private=True, exist_ok=True)
api.upload_file(path_or_fileobj=os.path.join(A, "tierA.tgz"), path_in_repo="archive/tierA.tgz", repo_id=repo, commit_message=f"{os.environ['TAG']}: tier A ledgers + telemetry")
api.upload_file(path_or_fileobj=os.path.join(A, "manifest.json"), path_in_repo="archive/manifest.json", repo_id=repo)
for d in sorted(glob.glob(os.path.join(R, "retained", "global_step_*"))):
    if os.path.exists(os.path.join(d, "config.json")):
        api.upload_folder(folder_path=d, repo_id=repo, path_in_repo=os.path.basename(d), commit_message=f"merged bf16 weights {os.path.basename(d)}")
        print("uploaded", os.path.basename(d))
print("HF_PUSH_OK")
PY
grep -q HF_PUSH_OK "$A/archive.log" || { log "HF push FAILED -- nothing destroyed, retry later"; exit 1; }

# 5. verify HF: the tarball's sha256 + every retained weight file (LFS sha256) against the manifest
$PY - "$A" "$HF_REPO" "$RUN_DIR" <<'PY' 2>&1 | tee -a "$A/archive.log" | tail -2
import sys, json, hashlib, os
A, repo, R = sys.argv[1:4]
from huggingface_hub import HfApi
info = HfApi().model_info(repo, files_metadata=True)
remote = {s.rfilename: (s.lfs.sha256 if s.lfs else None, s.size) for s in info.siblings}
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()
bad = []
t = os.path.join(A, "tierA.tgz")
rs = remote.get("archive/tierA.tgz")
if not rs or rs[1] != os.path.getsize(t) or (rs[0] and rs[0] != sha(t)): bad.append("archive/tierA.tgz")
m = json.load(open(os.path.join(A, "manifest.json")))
for e in m["files"]:
    if e["path"].startswith("retained/global_step_"):
        key = e["path"][len("retained/"):]
        r2 = remote.get(key)
        if not r2 or r2[1] != e["size"] or (r2[0] and e["sha256"] and r2[0] != e["sha256"]): bad.append(key)
print("HF_VERIFY_FAIL " + " ".join(bad[:10]) if bad else "HF_VERIFY_OK")
PY
grep -q HF_VERIFY_OK "$A/archive.log" || { log "HF verify FAILED -- nothing destroyed"; exit 1; }

# 6. tier C: actor shards (incl. optimizer) -> storage host, then remote sha256 check
if [[ "$TIER" == "abc" ]]; then
  ARCH_HOST="${ARCHIVE_SSH##* }"                                        # "-p 17136 root@host" -> root@host
  ARCH_PORT="$(echo "$ARCHIVE_SSH" | sed -n 's/.*-p *\([0-9][0-9]*\).*//p')"; ARCH_PORT="${ARCH_PORT:-22}"
  SSHC="ssh -p $ARCH_PORT -o BatchMode=yes -o StrictHostKeyChecking=accept-new"
  DEST="${ARCHIVE_DIR:-/workspace/archive}/$TAG"
  $SSHC "$ARCH_HOST" "mkdir -p $DEST/ckpt" || { log "tier C: storage host unreachable ($ARCH_HOST:$ARCH_PORT)"; exit 1; }
  for s in ${SHARD_STEPS//,/ }; do
    src="$RUN_DIR/ckpt/global_step_$s"
    [[ -d "$src" ]] || { log "tier C: no ckpt/global_step_$s -- skipped"; continue; }
    rsync -a --info=progress2 -e "$SSHC" "$src/" "$ARCH_HOST:$DEST/ckpt/global_step_$s/" 2>>"$A/archive.log"       || { log "tier C: rsync global_step_$s FAILED"; exit 1; }
  done
  # remote verification against the manifest's tier-C entries (sha256sum -c format: "<sha>  <path>")
  $PY -c "import json,sys; m=json.load(open(sys.argv[1])); [print(e['sha256'], '', e['path']) for e in m['files'] if e['path'].startswith('ckpt/global_step_')]" "$A/manifest.json" > "$A/tierC.sha256"
  rsync -a -e "$SSHC" "$A/tierC.sha256" "$ARCH_HOST:$DEST/tierC.sha256" || { log "tier C: could not ship the checksum list"; exit 1; }
  if $SSHC "$ARCH_HOST" "cd $DEST && sha256sum -c --quiet tierC.sha256"; then log "tier C verified on $ARCH_HOST:$DEST"; else log "tier C sha256 MISMATCH on storage host -- nothing destroyed"; exit 1; fi
else
  log "tier C (actor shards incl. optimizer) NOT archived: ARCHIVE_SSH unset -- a true resume of this run will be impossible after the box is destroyed"
fi

echo "$(date -u +%FT%TZ) tier=$TIER hf=$HF_REPO shards=${SHARD_STEPS:-none} storage=${ARCHIVE_SSH:-none}" > "$A/ARCHIVE_OK"
log "ARCHIVE_OK written: $(cat "$A/ARCHIVE_OK")"
