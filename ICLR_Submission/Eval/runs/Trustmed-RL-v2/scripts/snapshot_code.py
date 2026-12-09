#!/usr/bin/env python
"""snapshot_code.py [--refresh] -- the code of the experiment, copied into code/ as it stands in the repository now.

Why a copy: the launcher, the environment and the decision model's inference code live in four places of the
repository that other work keeps editing (on 2026-12-07 alone: Eval/runs/.../nogate_run.py, decision.py and
Training/order_sets/experiment.py, hours before this run). A run of several hours that restarts its processes must
read ONE version of the code from its first episode to its last, and the folder asked for (Amber 2026-12-07 13:14
EST: "Put the prompt and complete end-to-end code in this folder") has to hold everything the run executes.

How: code/ MIRRORS the repository layout. Every module finds its neighbours by its own place
(`Path(__file__).parents[n]`), so in a mirror every such path lands inside code/ and not one line of a copied file
is changed: each is the same bytes as its source (code/MANIFEST.json: path, sha256, size, time of the source).

    code/ICLR_Submission/Eval/code/                       the frozen consultation loop, the staged environment, the
                                                          order list, the judge and the scorer (baselines/)
    code/ICLR_Submission/Eval/runs/staged_hospital_1023/  nogate_cov_20261204/ (the launcher nogate_run.py, decision.py,
                                                          list_reading.py, na_wording.py, scripts/), notebooks/
                                                          (category_only.py, stepper.py), scripts/, data/ (the order list)
    code/ICLR_Submission/Training/order_sets/             the decision model's inference code and its small tables
    code/artifacts/..., code/analysis/...                 the reviewed test names and the decision model's weights

Without --refresh an existing code/ is only compared with the repository (what differs is listed, nothing is
written): the copy a run was made with is not replaced under it. Nothing secret is copied (no .env, no .box); the
copied text files are searched for key-like strings and the script stops if one is found.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from pathlib import Path

V2 = Path(__file__).resolve().parents[1]
REPO = V2.parents[3]
DST = V2 / "code"
SH = "ICLR_Submission/Eval/runs/staged_hospital_1023"
SETS = [  # (folder of the repository, name patterns): the files of that folder itself, not of its subfolders
    ("ICLR_Submission/Eval/code", ("*.py",)),
    ("ICLR_Submission/Eval/code/osce_taxonomy", ("*.py", "*.json", "*.csv", "*.tsv", "*.txt", "*.yaml", "*.yml")),
    ("ICLR_Submission/Eval/code/baselines", ("*.py", "*.json", "*.sh")),
    (f"{SH}/nogate_cov_20261204", ("*.py",)),
    (f"{SH}/nogate_cov_20261204/scripts", ("*.py", "*.sh")),
    (f"{SH}/notebooks", ("*.py",)),
    (f"{SH}/scripts", ("*.py", "*.sh")),
    ("ICLR_Submission/Training/order_sets", ("*.py", "*.json", "*.tsv", "*.csv")),
]
FILES = [
    f"{SH}/data/coarse_list.csv",
    f"{SH}/data/coarse_readings.csv",
    "artifacts/hospital_order_catalog_v6_20261124/targeted_review_02_20261125/L1_L2_L3_names_only.csv",
    "analysis/order_tools_action_skip_rsi_ab_20261206/medium_full_explicit_skip_rsi_off_cap3.pt",
]
SKIP = re.compile(r"(^|/)(test_[^/]*\.py|[^/]*_test\.py|conftest\.py)$")
MAX_BYTES = 8_000_000
KEYLIKE = re.compile(rb"sk-[A-Za-z0-9_\-]{24,}|hf_[A-Za-z0-9]{30,}|OPENAI_API_KEY\d*\s*=\s*[\"']?sk-")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wanted() -> list[str]:
    out: list[str] = []
    for folder, patterns in SETS:
        src = REPO / folder
        if not src.is_dir():
            raise SystemExit(f"no such folder: {src}")
        for pattern in patterns:
            for p in sorted(src.glob(pattern)):
                rel = p.relative_to(REPO).as_posix()
                if p.is_file() and not SKIP.search(rel) and p.stat().st_size <= MAX_BYTES:
                    out.append(rel)
    for rel in FILES:
        if not (REPO / rel).is_file():
            raise SystemExit(f"no such file: {REPO / rel}")
        out.append(rel)
    return sorted(dict.fromkeys(out))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="replace an existing code/ by the repository's state of now")
    a = ap.parse_args()
    files = wanted()
    manifest_file = DST / "MANIFEST.json"
    if manifest_file.is_file() and not a.refresh:
        old = {r["path"]: r["sha256"] for r in json.loads(manifest_file.read_text(encoding="utf-8"))["files"]}
        changed = [rel for rel in files if rel in old and sha(REPO / rel) != old[rel]]
        broken = [rel for rel in old if not (DST / rel).is_file() or sha(DST / rel) != old[rel]]
        new = [rel for rel in files if rel not in old]
        print(f"code/ holds {len(old)} files. Changed in the repository since the copy: {len(changed)}; "
              f"not in the copy: {len(new)}; copies that are not what the manifest says: {len(broken)}")
        for rel in changed[:40]:
            print("   repository changed:", rel)
        for rel in broken[:40]:
            print("   COPY DAMAGED:", rel)
        return 1 if broken else 0
    leaks = []
    rows = []
    for rel in files:
        src, dst = REPO / rel, DST / rel
        data = src.read_bytes()
        if src.suffix != ".pt" and KEYLIKE.search(data):
            leaks.append(rel)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        st = src.stat()
        rows.append({"path": rel, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
                     "source_modified": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(st.st_mtime))})
    if leaks:
        shutil.rmtree(DST, ignore_errors=True)
        raise SystemExit("a key-like string stands in: " + ", ".join(leaks) + " -- nothing was kept")
    if a.refresh:
        keep = {r["path"] for r in rows} | {"MANIFEST.json"}
        for p in sorted(DST.rglob("*")):
            if p.is_file() and p.relative_to(DST).as_posix() not in keep and "__pycache__" not in p.parts:
                p.unlink()
    manifest_file.write_text(json.dumps(
        {"copied": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "repository": str(REPO), "layout": "code/<path in the repository>",
         "files": rows}, indent=1), encoding="utf-8")
    by = {}
    for r in rows:
        key = "/".join(r["path"].split("/")[:-1])
        by[key] = by.get(key, 0) + 1
    print(f"{len(rows)} files, {sum(r['bytes'] for r in rows) / 1e6:.1f} MB -> {DST}")
    for key, n in sorted(by.items()):
        print(f"   {n:4d}  {key}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
