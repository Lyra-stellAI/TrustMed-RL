#!/usr/bin/env python
"""course_notices.py RUN_DIR --against OTHER_RUN_DIR -- how often the results a doctor was given carried a
"[Case course ...]" notice (course_notice.py: what the treating team did between two results, shown because every
stage of the record is released together), in two runs of the same patients, and Acc with and without one.

Why: the trees extracted by gpt-6.2-sol hold the later stages (intervention, response to treatment) that the trees
converted from the old format mostly lack, so a result can now arrive with a line that names the treatment given.
Reads <arm>/pass0/clean/trajectories.jsonl of both runs and reports/compare_zh.xlsx of RUN_DIR (compare_rerun.py);
nothing is judged, no model is called. Frozen test cases: counting only. A split by notice is a description, not
a cause: cases with a notice are also the cases with more records.

    python -B scripts/course_notices.py runs/testset_1519_sol_a4 --against runs/testset_2706
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ARM = "trustmed-rl-qwen3-vl-8b-nocheck-search"
MARK = "[Case course"


def notices(run: Path, keep: set) -> dict:
    out = {}
    with (run / ARM / "pass0" / "clean" / "trajectories.jsonl").open(encoding="utf-8") as f:   # never splitlines (U+2028)
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            case = (rec.get("meta") or {}).get("pmcid")
            if case not in keep:
                continue
            n = 0
            for t in rec.get("turns") or []:
                for k, v in t.items():
                    if isinstance(v, str) and k not in ("think",):
                        n += v.count(MARK)
            out[case] = n
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--against", type=Path, required=True)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    run, other = a.run.resolve(), a.against.resolve()
    c = pd.read_excel(run / "reports" / "compare_zh.xlsx", sheet_name="逐例").set_index("病例")
    keep = set(c.index)
    new, old = notices(run, keep), notices(other, keep)
    c["本次 notice 数"] = pd.Series(new).reindex(c.index).fillna(0).astype(int)
    c["上一次 notice 数"] = pd.Series(old).reindex(c.index).fillna(0).astype(int)
    rows = []
    for name, col, acc in (("本次", "本次 notice 数", "本次 Acc"), ("上一次", "上一次 notice 数", "上一次 Acc")):
        w, wo = c[c[col] > 0], c[c[col] == 0]
        rows.append({"行": name, "病人数": len(c), "收到过 notice 的病人数": len(w), "这些病人里判对的": int(w[acc].sum()),
                     "这些病人的 Acc %": round(100 * w[acc].mean(), 1) if len(w) else None,
                     "没收到 notice 的病人数": len(wo), "那些病人里判对的": int(wo[acc].sum()),
                     "那些病人的 Acc %": round(100 * wo[acc].mean(), 1) if len(wo) else None,
                     "每例 notice 数": round(c[col].mean(), 2)})
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(t.to_string(index=False))
    # the same patients split by whether THIS run showed them a notice: what the other run scored on them
    w, wo = c[c["本次 notice 数"] > 0], c[c["本次 notice 数"] == 0]
    for label, d in (("本次收到过 notice 的病人", w), ("本次没收到 notice 的病人", wo)):
        if len(d):
            print(f"{label}: {len(d)} 人；本次判对 {int(d['本次 Acc'].sum())}（{100 * d['本次 Acc'].mean():.1f}%），"
                  f"上一次判对 {int(d['上一次 Acc'].sum())}（{100 * d['上一次 Acc'].mean():.1f}%）")
    out = run / "reports" / "course_notices.xlsx"
    with pd.ExcelWriter(out) as xw:
        t.to_excel(xw, sheet_name="汇总", index=False)
        c.reset_index()[["病例", "难度", "本次 Acc", "上一次 Acc", "四种情况", "本次 notice 数", "上一次 notice 数"]].to_excel(xw, sheet_name="逐例", index=False)
    print("written:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
