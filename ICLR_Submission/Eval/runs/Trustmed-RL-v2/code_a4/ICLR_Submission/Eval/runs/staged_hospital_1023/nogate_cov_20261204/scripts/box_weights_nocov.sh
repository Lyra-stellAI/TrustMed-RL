#!/usr/bin/env bash
# box_weights_nocov.sh -- runs ON the box of nogate_cov_20261204 (sent and started by scripts/two_runs.sh).
#
# The NO-COVERAGE doctor: global_step_256 of andyjoecn/TrustMed-RL-gigpo-seed2-v7-nocov-Qwen3VL-8B at the commit the
# ablation run used (runs/ablation_nocov_nopb, 2026-11-15), into /workspace/ckpts/gigpo_seed2_v7_nocov -- where
# serve_nocov.sh serves from. Every LFS file is checked against the sha256 Hugging Face lists for it. This is the
# weights step of runs/ablation_nocov_nopb/scripts/box_setup.sh. The repository is public: no token is used.
# Last line: "WEIGHTS_OK ..." or "WEIGHTS_BAD ..." (two_runs.sh reads it).
set -euo pipefail
W=/workspace
export HF_HOME=$W/hf HF_XET_HIGH_PERFORMANCE=1 HF_HUB_ENABLE_HF_TRANSFER=1
REPO=andyjoecn/TrustMed-RL-gigpo-seed2-v7-nocov-Qwen3VL-8B
REV=a45422e28e62d59a61a99d9fc82a57b875c66bc1
STEP=global_step_256
CKPT=$W/ckpts/gigpo_seed2_v7_nocov
free=$(df -BG --output=avail "$W" | tail -n 1 | tr -dc '0-9')
have=0      # (no folder yet: `du` fails, and under `set -e -o pipefail` the script would end here without a word)
if [ -d "$CKPT" ]; then have=$(du -s -BG "$CKPT" | cut -f1 | tr -dc '0-9'); fi
echo "free on $W: ${free} GB; already in $CKPT: ${have:-0} GB"
if [ "$(( ${free:-0} + ${have:-0} ))" -lt 25 ]; then echo "WEIGHTS_BAD only ${free} GB free on $W (the checkpoint is 17.5 GB)"; exit 1; fi
mkdir -p "$CKPT"
REPO=$REPO REV=$REV STEP=$STEP CKPT=$CKPT "$W/dlenv/bin/python" - <<'PY'
import hashlib, os, sys, time
from huggingface_hub import HfApi, snapshot_download
repo, rev, step, dst = (os.environ[k] for k in ("REPO", "REV", "STEP", "CKPT"))
t = time.time()
snapshot_download(repo, revision=rev, allow_patterns=[step + "/*"], local_dir=dst, max_workers=16)
print("downloaded in %.0fs" % (time.time() - t), flush=True)
info = HfApi().model_info(repo, revision=rev, files_metadata=True)
bad = n = tot = 0
for s in info.siblings:
    if not s.rfilename.startswith(step + "/"):
        continue
    n += 1
    p = os.path.join(dst, s.rfilename)
    if not os.path.isfile(p):
        print("MISSING", s.rfilename); bad += 1; continue
    size = os.path.getsize(p); tot += size
    if s.size is not None and size != s.size:
        print("SIZE MISMATCH", s.rfilename, size, s.size); bad += 1; continue
    lfs = s.lfs
    if lfs:
        want = lfs["sha256"] if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""):
                h.update(b)
        if want and h.hexdigest() != want:
            print("SHA256 MISMATCH", s.rfilename); bad += 1
        else:
            print("sha256 ok", s.rfilename, h.hexdigest())
print("%s %d files %.2f GB %s@%s %s" % ("WEIGHTS_OK" if not bad and n else "WEIGHTS_BAD", n, tot / 1e9, repo, rev, step))
sys.exit(1 if bad or not n else 0)
PY
