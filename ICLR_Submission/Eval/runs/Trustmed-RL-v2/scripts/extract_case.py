#!/usr/bin/env python
"""extract_case.py RUN_CLEAN_DIR PMCID OUT_DIR -- the lines of ONE case out of a run folder, as a small run folder.

A run of the whole test set writes a dialogue.jsonl of several GB (every prompt of every turn); the scripts that show
one episode (code/.../scripts/show_episode.py, check_strict.py --show) read a run folder whole. This copies the lines
of the one case, file by file, reading line by line, so those scripts can be pointed at OUT_DIR:

    python -B scripts/extract_case.py runs/testset_2706/<arm>/pass0/clean PMC3062229 runs/testset_2706/reports/case_PMC3062229
    python -B code/ICLR_Submission/Eval/runs/staged_hospital_1023/nogate_cov_20261204/scripts/show_episode.py \
        runs/testset_2706/reports/case_PMC3062229 PMC3062229 --out runs/testset_2706/reports/case_PMC3062229/episode.md
"""
import json
import shutil
import sys
from pathlib import Path

src, case, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
needle = '"' + case + '"'
for name in ("trajectories.jsonl", "dialogue.jsonl", "order_entry.jsonl", "order_audit.jsonl"):
    p = src / name
    if not p.is_file():
        continue
    n = 0
    with p.open(encoding="utf-8") as f, (out / name).open("w", encoding="utf-8", newline="\n") as g:
        for line in f:                                   # the file object: never splitlines (U+2028 in JSON strings)
            if needle not in line:
                continue
            try:
                r = json.loads(line)
            except ValueError:                           # a last line still being written
                continue
            if r.get("pmcid") == case or (r.get("meta") or {}).get("pmcid") == case:
                g.write(line if line.endswith("\n") else line + "\n")
                n += 1
    print(f"{name}: {n} lines")
for name in ("launcher.json", "arm.json"):
    if (src / name).is_file():
        shutil.copyfile(src / name, out / name)
