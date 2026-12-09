#!/usr/bin/env python
"""build_testset_data.py -- the WHOLE frozen test set as cases of the staged hospital environment.

Amber 2026-12-07 10:31 EST: "run the entire 2500K test cases"; 13:02 EST: "所有 phase-tree 病例都在逐患者总表
profiles_per_patient.jsonl (ICLR_Submission/standardized/profiles_per_patient.jsonl)。 每行一个患者，树在
profile.Case_Profile。" Until that day the environment held 1,023 patients (920 of the 2,500 test articles).

    python -B scripts/build_testset_data.py            (about 3 minutes; no model, no API call)

Reads   ICLR_Submission/standardized/profiles_per_patient.jsonl   one patient a line, the tree in profile.Case_Profile
        ICLR_Submission/split/test_pmcids.FROZEN.txt              the 2,500 test articles
        ICLR_Submission/split/test.parquet                        difficulty / specialty / stratum of each article
        Eval/runs/staged_hospital_1023/data/                      the order list (coarse_list.csv), the names read by
                                                                  hand (coarse_readings.csv), and the 1,023 cases and
                                                                  the catalogue every earlier run was made on
Writes  data/test_2706/profiles_per_patient.jsonl    the test patients' rows: the 1,023 of the earlier runs first, in
                                                     their order (so `--limit 100` is the same 100 cases as before),
                                                     then the others in the order of the table
        data/test_2706/hospital_catalog_coarse.json  which order of the hospital list returns which record
        data/test_2706/staged_profiles.jsonl         the cases as the environment reads them
        data/test_2706/score_split.parquet, score_profiles.parquet    what the judge and the scorer read
        data/test_2706/build_report.json             the counts printed here

Two rules keep the 1,023 earlier cases EXACTLY what every earlier run saw:
  * their rows of staged_profiles.jsonl are copied from the earlier file (the freshly adapted rows are compared
    with them and the number that differ is reported);
  * a record name the earlier catalogue already holds keeps its entry (hospital_catalog.py places a record no
    order returns by statistics over all profiles, so a fresh build over 2,706 patients could move some).
The new patients' record names were never read by hand (hospital_readings.csv covers the 1,023): more of their
records are reachable only through one category's "Other test in this category". The report says how many.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import sys
from pathlib import Path

V2 = Path(__file__).resolve().parents[1]                       # Eval/runs/Trustmed-RL-v2
SUBMISSION = V2.parents[2]                                     # ICLR_Submission
OLD = SUBMISSION / "Eval" / "runs" / "staged_hospital_1023" / "data"
OUT = V2 / "data" / "test_2706"


def rows(path: Path):
    with path.open(encoding="utf-8") as f:                     # never str.splitlines(): a profile may hold U+2028
        for line in f:
            if line.strip():
                yield json.loads(line)


def run(code: Path, *args: str) -> None:
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1",
               TRUSTMED_PANEL_DIR=str(SUBMISSION / "Image"))
    print("  $", " ".join(str(a) for a in args)[:300], flush=True)
    done = subprocess.run([sys.executable, "-B", *map(str, args)], cwd=code, env=env)
    if done.returncode:
        raise SystemExit(f"failed (rc {done.returncode}): {args[0]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", type=Path, default=SUBMISSION / "Eval" / "code",
                    help="the folder of staged_consult.py and hospital_catalog.py")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    report: dict = {}

    # 1. the test patients' rows
    test = [x.strip() for x in (SUBMISSION / "split" / "test_pmcids.FROZEN.txt").open(encoding="utf-8") if x.strip()]
    old_rows = list(rows(OLD / "staged_profiles.jsonl"))
    old_ids = [r["pmcid"] for r in old_rows]
    by_id, order, tset = {}, [], set(test)
    for r in rows(SUBMISSION / "standardized" / "profiles_per_patient.jsonl"):
        if r["pmcid"] in tset:
            by_id[r["case_id"]] = r
            order.append(r["case_id"])
    missing = [i for i in old_ids if i not in by_id]
    if missing:
        raise SystemExit(f"{len(missing)} of the 1,023 earlier cases are not in the table (first: {missing[:3]})")
    new_ids = [i for i in order if i not in set(old_ids)]
    ids = old_ids + new_ids
    raw = OUT / "profiles_per_patient.jsonl"
    with raw.open("w", encoding="utf-8", newline="\n") as f:
        for i in ids:
            f.write(json.dumps(by_id[i], ensure_ascii=False) + "\n")
    articles = {by_id[i]["pmcid"] for i in ids}
    report["patients"] = {"all": len(ids), "of the earlier runs": len(old_ids), "new": len(new_ids),
                          "articles": len(articles), "test articles without a row": len(set(test) - articles)}
    print(f"1. {len(ids)} test patients of {len(articles)} articles ({len(old_ids)} of the earlier runs, {len(new_ids)} new) -> {raw}")

    # 2. the catalogue over all of them, then the earlier entries put back
    fresh = OUT / "hospital_catalog_coarse.fresh.json"
    print("2. the catalogue (hospital_catalog.py over all rows)")
    run(a.code, a.code / "hospital_catalog.py", "--list", OLD / "coarse_list.csv", "--readings", OLD / "coarse_readings.csv",
        "--profiles", raw, "--out", fresh)
    new_cat = json.loads(fresh.read_text(encoding="utf-8"))
    old_cat = json.loads((OLD / "hospital_catalog_coarse.json").read_text(encoding="utf-8"))
    if new_cat["pairs"] != old_cat["pairs"] or new_cat["schema"] != old_cat["schema"]:
        raise SystemExit("the order list or the catalogue schema is not that of the earlier catalogue")
    moved = {part: sum(1 for k, v in old_cat[part].items() if new_cat[part].get(k) != v) for part in ("records", "analytes")}
    gone = {part: sum(1 for k in old_cat[part] if k not in new_cat[part]) for part in ("records", "analytes")}
    added = {part: sum(1 for k in new_cat[part] if k not in old_cat[part]) for part in ("records", "analytes")}
    merged = {"schema": new_cat["schema"], "pairs": new_cat["pairs"],
              "records": {**new_cat["records"], **old_cat["records"]},
              "analytes": {**new_cat["analytes"], **old_cat["analytes"]}}
    cat = OUT / "hospital_catalog_coarse.json"
    cat.write_text(json.dumps(merged, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    report["catalogue"] = {"entries of the earlier catalogue": {k: len(old_cat[k]) for k in ("records", "analytes")},
                           "of them a fresh build would change (kept as they were)": moved,
                           "of them not in a fresh build (kept)": gone, "new entries": added,
                           "entries now": {k: len(merged[k]) for k in ("records", "analytes")}}
    print("   ", json.dumps(report["catalogue"]))

    # 3. the cases as the environment reads them
    dumped = OUT / "staged_profiles.fresh.jsonl"
    print("3. the cases (staged_consult.py --order-level hospital --dump-profiles)")
    run(a.code, a.code / "staged_consult.py", "--order-level", "hospital", "--test-catalog", cat,
        "--dump-profiles", dumped, "--profiles", raw)
    fresh_rows = {r["pmcid"]: r for r in rows(dumped)}
    if list(fresh_rows) != ids:
        raise SystemExit("the adapted rows are not the test patients in their order")
    differ = [r["pmcid"] for r in old_rows if fresh_rows[r["pmcid"]] != r]
    staged = OUT / "staged_profiles.jsonl"
    final = old_rows + [fresh_rows[i] for i in new_ids]
    with staged.open("w", encoding="utf-8", newline="\n") as f:
        for r in final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    sections = ("Laboratory_Test_Results", "Physiologic_Test_Results", "Imaging_Results", "Pathology_Results")

    def stats(part):
        n = max(len(part), 1)
        tests = [sum(len(r.get(s) or ()) for s in sections) for r in part]
        return {"cases": len(part), "test records a case": round(sum(tests) / n, 2),
                "cases with no test record": sum(1 for t in tests if not t),
                "pictures a case": round(sum(len(r.get("images") or ()) for r in part) / n, 2),
                "examination findings a case": round(sum(sum(len(v) for v in (r.get("Physical_Examination_Findings") or {}).values()) for r in part) / n, 2),
                "stages a case": round(sum(len(r["staged"]["stages"]) for r in part) / n, 2),
                "gold source": dict(collections.Counter(r["staged"]["gold_source"] for r in part)),
                "no diagnosis": sum(1 for r in part if not str(r.get("diagnosis") or "").strip())}
    report["cases"] = {"earlier rows a fresh adaptation would change (kept as they were)": len(differ),
                       "first of them": differ[:5],
                       "of the earlier runs": stats(final[:len(old_ids)]), "new": stats(final[len(old_ids):])}
    print("   ", json.dumps(report["cases"]))

    # 4. what the judge and the scorer read (as runs/staged_course_1023/scripts/make_scoring_inputs.py)
    import pandas as pd
    frozen = pd.read_parquet(SUBMISSION / "split" / "test.parquet",
                             columns=["pmcid", "difficulty", "primary_specialty", "spectrum_stratum"]).set_index("pmcid")
    out, fallback = [], []
    for r in final:
        src = r["source_pmcid"]
        if src not in frozen.index:
            raise SystemExit(f"{r['pmcid']}: article {src} is not in the frozen test split")
        target = str(r.get("orpha_name") or "").strip()
        if not target:
            target = str(r["diagnosis"]).strip()
            fallback.append(r["pmcid"])
        tier = str(frozen.loc[src, "difficulty"])
        out.append({"pmcid": r["pmcid"], "source_pmcid": src, "orpha_name": target, "diagnosis": str(r["diagnosis"]).strip(),
                    "difficulty": "frozen_unsolvable" if tier == "unsolvable" else tier,
                    "primary_specialty": str(frozen.loc[src, "primary_specialty"]),
                    "spectrum_stratum": str(frozen.loc[src, "spectrum_stratum"]),
                    "mismatch_eligible": False, "gold_source": r["staged"]["gold_source"]})
    df = pd.DataFrame(out)
    blank = df[df["orpha_name"].str.len() == 0]["pmcid"].tolist()
    if not df["pmcid"].is_unique or blank:
        raise SystemExit(f"scoring target missing or case ids repeated (no target: {blank[:5]})")
    df.to_parquet(OUT / "score_split.parquet", index=False)
    df[["pmcid", "orpha_name", "diagnosis"]].to_parquet(OUT / "score_profiles.parquet", index=False)
    old_split = pd.read_parquet(SUBMISSION / "Eval" / "runs" / "staged_course_1023" / "data" / "score_split.parquet").set_index("pmcid")
    same = sum(1 for _, r in df.iloc[:len(old_ids)].iterrows() if old_split.loc[r["pmcid"], "orpha_name"] == r["orpha_name"])
    report["scoring"] = {"cases": len(df), "target is the diagnosis (no Orphanet name)": len(fallback),
                         "earlier cases with the same target as before": same,
                         "difficulty": df["difficulty"].value_counts().to_dict(),
                         "difficulty of the new cases": df.iloc[len(old_ids):]["difficulty"].value_counts().to_dict()}
    print("4.", json.dumps(report["scoring"]))
    (OUT / "build_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"done -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
