#!/usr/bin/env python
"""snapshot_code_a4.py [--refresh] -- code_a4/: the code of the runs made with the A4 decision model.

code/ (the copy the run testset_2706 was made with, 2026-12-07 15:21 EST) cannot serve an A4 checkpoint: the modules
of the semantic model import ICLR_Submission/Training/order_agent/train.py, which code/ does not hold, and its
Training/order_sets is older than the released A4 model. code/ is the record of what testset_2706 executed and is
left as it is. code_a4/ holds, in the repository's layout (see snapshot_code.py):

    every file of code/ outside Training/order_sets      the same bytes: the launcher, the environment, the order list,
                                                         the judge and the scorer are those of testset_2706
    ICLR_Submission/Training/order_sets/                 the repository's state of now (the patterns of snapshot_code.py)
    ICLR_Submission/Training/order_agent/                order_agent.py and train.py, the two modules of that folder
                                                         the semantic model imports

MANIFEST.json: for every file its path, sha256, size and where it was taken from ("code/" or "repository"; for a file
of order_sets also whether it differs from the one in code/). The decision model's weights are not in here:
models/A4_seed41_bce_brier.pt (scripts/build_a4_seed41.py).
Run a driver with it:  CODE=/d/.../Trustmed-RL-v2/code_a4 bash scripts/run_shards.sh NAME
Without --refresh an existing code_a4/ is only checked against its manifest.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import snapshot_code as S

V2, REPO = S.V2, S.REPO
BASE, DST = V2 / "code", V2 / "code_a4"
FRESH = "ICLR_Submission/Training/order_sets"
ADD = ["ICLR_Submission/Training/order_agent/order_agent.py", "ICLR_Submission/Training/order_agent/train.py"]
# Two files of the launcher are the repository's of 2026-12-08 03:20 EST, not code/'s: with a model whose menu is
# embedded in its checkpoint (A4) the doctor's prompt took its 82 category descriptions from that menu, L3 names
# included. decision.py now gives the doctor the hospital's clinical catalogue under every model (`doctor_catalog`),
# and nogate_run.py reads it there. For the explicit-Skip model of testset_2706 nothing changes.
LAUNCHER = ["ICLR_Submission/Eval/runs/staged_hospital_1023/nogate_cov_20261204/decision.py",
            "ICLR_Submission/Eval/runs/staged_hospital_1023/nogate_cov_20261204/nogate_run.py"]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    manifest = DST / "MANIFEST.json"
    if manifest.is_file() and "--refresh" not in sys.argv:
        rows = json.loads(manifest.read_text(encoding="utf-8"))["files"]
        broken = [r["path"] for r in rows if not (DST / r["path"]).is_file() or sha((DST / r["path"]).read_bytes()) != r["sha256"]]
        moved = [r["path"] for r in rows if r["from"] == "repository" and (REPO / r["path"]).is_file()
                 and sha((REPO / r["path"]).read_bytes()) != r["sha256"]]
        print(f"code_a4/ holds {len(rows)} files; copies that are not what the manifest says: {len(broken)}; "
              f"changed in the repository since: {len(moved)}")
        for rel in broken[:40]:
            print("   COPY DAMAGED:", rel)
        for rel in moved[:40]:
            print("   repository changed:", rel)
        return 1 if broken else 0
    old = {r["path"]: r for r in json.loads((BASE / "MANIFEST.json").read_text(encoding="utf-8"))["files"]}
    rows, leaks = [], []

    def put(rel: str, data: bytes, origin: str, **more) -> None:
        if not rel.endswith(".pt") and S.KEYLIKE.search(data):
            leaks.append(rel)
            return
        dst = DST / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        rows.append({"path": rel, "sha256": sha(data), "bytes": len(data), "from": origin, **more})

    for rel, r in old.items():
        if rel.startswith(FRESH + "/") or rel in LAUNCHER:
            continue
        data = (BASE / rel).read_bytes()
        if sha(data) != r["sha256"]:
            raise SystemExit(f"code/ is not what its manifest says: {rel}")
        put(rel, data, "code/")
    patterns = next(p for folder, p in S.SETS if folder == FRESH)
    fresh = sorted({p.relative_to(REPO).as_posix() for pattern in patterns for p in (REPO / FRESH).glob(pattern)
                    if p.is_file() and not S.SKIP.search(p.relative_to(REPO).as_posix()) and p.stat().st_size <= S.MAX_BYTES})
    for rel in [*fresh, *ADD, *LAUNCHER]:
        src = REPO / rel
        data = src.read_bytes()
        before = old.get(rel)
        put(rel, data, "repository",
            source_modified=time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(src.stat().st_mtime)),
            against_code="new" if before is None else "same" if before["sha256"] == sha(data) else "changed")
    if leaks:
        raise SystemExit("a key-like string stands in: " + ", ".join(leaks))
    keep = {r["path"] for r in rows} | {"MANIFEST.json"}
    for p in sorted(DST.rglob("*")):
        if p.is_file() and p.relative_to(DST).as_posix() not in keep and "__pycache__" not in p.parts:
            p.unlink()
    manifest.write_text(json.dumps({"copied": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "repository": str(REPO),
                                    "base": "code/ of " + json.loads((BASE / "MANIFEST.json").read_text(encoding="utf-8"))["copied"],
                                    "layout": "code_a4/<path in the repository>", "files": rows}, indent=1), encoding="utf-8")
    n_base = sum(1 for r in rows if r["from"] == "code/")
    sets = [r for r in rows if r["path"].startswith(FRESH + "/")]
    print(f"{len(rows)} files, {sum(r['bytes'] for r in rows) / 1e6:.1f} MB -> {DST}")
    print(f"   {n_base} from code/ unchanged; {len(sets)} of Training/order_sets from the repository "
          f"({sum(1 for r in sets if r['against_code'] == 'changed')} changed since code/, {sum(1 for r in sets if r['against_code'] == 'new')} new); "
          f"{len(ADD)} of Training/order_agent")
    for r in sets:
        if r["against_code"] != "same":
            print(f"      {r['against_code']:<8} {r['source_modified']}  {r['path'].split('/')[-1]}")
    gone = sorted(rel for rel in old if rel.startswith(FRESH + "/") and rel not in {r["path"] for r in rows})
    if gone:
        print("   in code/ but no longer in the repository:", gone)
    return 0


if __name__ == "__main__":
    sys.exit(main())
