#!/usr/bin/env bash
# box_weights_named.sh -- runs ON the box of nogate_cov_20261204, as the weights step of box_all_cov.sh.
#
# The doctor's weights from the repository Amber named on 2026-12-04 07:09 EST
# ("https://huggingface.co/Trustmed-RL/TrustMed-RL-Qwen3-VL-8B"), commit REV, every LFS file checked against the
# sha256 Hugging Face lists for it. They land where serve_cov.sh serves from, so the serve line does not change.
# That repository holds the same 16 files, byte for byte, as global_step_256 of
# andyjoecn/TrustMed-RL-gigpo-seed2-v7-Qwen3VL-8B@e820cc8c (the paper's GiGPO row with coverage; compared by size and
# sha256 / git blob id on 2026-12-04), which is why the folder and the served name keep their names.
# Last line: "WEIGHTS_OK ..." or "WEIGHTS_BAD ..." (early_model.sh and box_all_cov.sh read it).
set -euo pipefail
W=/workspace
export HF_HOME=$W/hf HF_XET_HIGH_PERFORMANCE=1 HF_HUB_ENABLE_HF_TRANSFER=1
REPO=Trustmed-RL/TrustMed-RL-Qwen3-VL-8B
REV=c5f29ccd0a876edd484dfb8b936f7debe1433135
DST=$W/ckpts/gigpo_seed2_v7_cov/global_step_256
mkdir -p "$DST"
REPO=$REPO REV=$REV DST=$DST "$W/dlenv/bin/python" - <<'PY'
import hashlib, os, sys, time
from huggingface_hub import HfApi, snapshot_download
repo, rev, dst = (os.environ[k] for k in ("REPO", "REV", "DST"))
t = time.time()
snapshot_download(repo, revision=rev, local_dir=dst, max_workers=16)
print("downloaded in %.0fs" % (time.time() - t), flush=True)
info = HfApi().model_info(repo, revision=rev, files_metadata=True)
bad = n = tot = 0
for s in info.siblings:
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
print("%s %d files %.2f GB %s@%s" % ("WEIGHTS_OK" if not bad and n else "WEIGHTS_BAD", n, tot / 1e9, repo, rev))
sys.exit(1 if bad or not n else 0)
PY
