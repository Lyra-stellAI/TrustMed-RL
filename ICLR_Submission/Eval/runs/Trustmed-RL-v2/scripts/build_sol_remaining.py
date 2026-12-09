#!/usr/bin/env python
"""build_sol_remaining.py -- the test set with a gpt-6.2-sol tree for EVERY patient.

Amber 2026-12-07 23:21 EST: "Extracted all 1,430 remaining test articles with gpt-6.2-sol Batch. The frozen test set
now has 2,500 of 2,500 articles covered. The new export contains 1,519 patient cases matched to their benchmark IDs.
Patient cases JSONL (artifacts/extraction_v2_sol_test_remaining_20261207/test_cases.jsonl) ... 再1519重新跑一下"

Until then 1,519 of the 2,706 test patients had a tree converted from the old extraction format (`model` empty in
ICLR_Submission/standardized/profiles_per_patient.jsonl); the run runs/testset_2706 was made on those.

    python -B scripts/build_sol_remaining.py            (about 4 minutes; no model, no API call)

Reads   artifacts/extraction_v2_sol_test_remaining_20261207/test_cases.jsonl   the 1,519 patients; `benchmark_case_id`
                                                     is the case id of data/test_2706 (checked: the same 1,519 ids)
        data/test_2706/                              the set of runs/testset_2706
        Eval/runs/staged_hospital_1023/data/         the order list (coarse_list.csv), the names read by hand
Writes  data/test_2706_sol/                          all 2,706 patients, in the order of data/test_2706
        data/test_1519_sol/                          the 1,519 patients whose tree is new, in that order (the cases of the rerun)
        each: staged_profiles.jsonl, hospital_catalog_coarse.json, score_split.parquet, score_profiles.parquet, build_report.json

Three rules keep the rerun comparable with runs/testset_2706:
  * the 1,187 patients that already had a gpt-6.2-sol tree keep their rows of staged_profiles.jsonl as they were;
  * every entry of the catalogue of data/test_2706 keeps its place (hospital_catalog.py places a record no order
    returns by statistics over all profiles); record names that are new with this extraction are added;
  * the scoring targets (score_split.parquet, score_profiles.parquet) are those of data/test_2706, row for row: what a
    case is scored against is the benchmark's label and does not change with the extraction.
"""
from __future__ import annotations

import collections
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

V2 = Path(__file__).resolve().parents[1]                       # Eval/runs/Trustmed-RL-v2
SUBMISSION = V2.parents[2]                                     # ICLR_Submission
ROOT = SUBMISSION.parent
EXPORT = ROOT / "artifacts" / "extraction_v2_sol_test_remaining_20261207" / "test_cases.jsonl"
BASE = V2 / "data" / "test_2706"
LISTS = SUBMISSION / "Eval" / "runs" / "staged_hospital_1023" / "data"
ALL, PART = V2 / "data" / "test_2706_sol", V2 / "data" / "test_1519_sol"
CODE = SUBMISSION / "Eval" / "code"
SECTIONS = ("Laboratory_Test_Results", "Physiologic_Test_Results", "Imaging_Results", "Pathology_Results")


def rows(path: Path):
    with path.open(encoding="utf-8") as f:                     # never str.splitlines(): a profile may hold U+2028
        for line in f:
            if line.strip():
                yield json.loads(line)


def write(path: Path, items) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in items:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run(*args) -> None:
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", TRUSTMED_PANEL_DIR=str(SUBMISSION / "Image"))
    print("  $", " ".join(str(a) for a in args)[:300], flush=True)
    done = subprocess.run([sys.executable, "-B", *map(str, args)], cwd=CODE, env=env)
    if done.returncode:
        raise SystemExit(f"failed (rc {done.returncode}): {args[0]}")


def stats(part) -> dict:
    n = max(len(part), 1)
    tests = [sum(len(r.get(s) or ()) for s in SECTIONS) for r in part]
    return {"cases": len(part), "test records a case": round(sum(tests) / n, 2),
            "cases with no test record": sum(1 for t in tests if not t),
            "pictures a case": round(sum(len(r.get("images") or ()) for r in part) / n, 2),
            "examination findings a case": round(sum(sum(len(v) for v in (r.get("Physical_Examination_Findings") or {}).values()) for r in part) / n, 2),
            "stages a case": round(sum(len(r["staged"]["stages"]) for r in part) / n, 2),
            "gold source": dict(collections.Counter(r["staged"]["gold_source"] for r in part)),
            "no diagnosis": sum(1 for r in part if not str(r.get("diagnosis") or "").strip())}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    import pandas as pd
    ALL.mkdir(parents=True, exist_ok=True)
    PART.mkdir(parents=True, exist_ok=True)
    report: dict = {"export": str(EXPORT.relative_to(ROOT)).replace("\\", "/")}

    # 1. the per-patient rows: the 1,519 from the export under their benchmark id, the others as they were
    base_rows = {r["case_id"]: r for r in rows(BASE / "profiles_per_patient.jsonl")}
    ids = list(base_rows)
    fresh_tree = {}
    for r in rows(EXPORT):
        b = r["benchmark_case_id"]
        if b in fresh_tree:
            raise SystemExit(f"benchmark id twice in the export: {b}")
        if b not in base_rows or base_rows[b].get("model"):
            raise SystemExit(f"{b}: not one of the patients without a gpt-6.2-sol tree")
        if base_rows[b]["pmcid"] != r["pmcid"]:
            raise SystemExit(f"{b}: article {r['pmcid']} in the export, {base_rows[b]['pmcid']} in the set")
        fresh_tree[b] = dict(r, case_id=b, export_case_id=r["case_id"])
    want = [i for i in ids if not base_rows[i].get("model")]
    if set(want) != set(fresh_tree):
        raise SystemExit(f"the export does not hold exactly the patients without a tree: {len(set(want) - set(fresh_tree))} missing")
    raw = ALL / "profiles_per_patient.jsonl"
    write(raw, (fresh_tree.get(i) or base_rows[i] for i in ids))
    report["patients"] = {"all": len(ids), "tree new with this extraction": len(want), "tree as before": len(ids) - len(want),
                          "of the new: case id in the export differs from the benchmark id": sum(1 for r in fresh_tree.values() if r["export_case_id"] != r["case_id"]),
                          "of the new: how the patient was matched": dict(collections.Counter(str(r.get("patient_match")) for r in fresh_tree.values()).most_common(6)),
                          "of the new: extraction": dict(collections.Counter(str(r.get("extraction_method")) for r in fresh_tree.values()))}
    print(f"1. {len(ids)} patients: {len(want)} with a new tree, {len(ids) - len(want)} as before -> {raw}")

    # 2. the catalogue over all of them; every entry of the set of runs/testset_2706 keeps its place
    fresh = ALL / "hospital_catalog_coarse.fresh.json"
    print("2. the catalogue (hospital_catalog.py over all rows)")
    run(CODE / "hospital_catalog.py", "--list", LISTS / "coarse_list.csv", "--readings", LISTS / "coarse_readings.csv",
        "--profiles", raw, "--out", fresh)
    new_cat = json.loads(fresh.read_text(encoding="utf-8"))
    old_cat = json.loads((BASE / "hospital_catalog_coarse.json").read_text(encoding="utf-8"))
    if new_cat["pairs"] != old_cat["pairs"] or new_cat["schema"] != old_cat["schema"]:
        raise SystemExit("the order list or the catalogue schema is not that of data/test_2706")
    merged = {"schema": new_cat["schema"], "pairs": new_cat["pairs"],
              "records": {**new_cat["records"], **old_cat["records"]}, "analytes": {**new_cat["analytes"], **old_cat["analytes"]}}
    cat = ALL / "hospital_catalog_coarse.json"
    cat.write_text(json.dumps(merged, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    report["catalogue"] = {"entries of data/test_2706 (all kept)": {k: len(old_cat[k]) for k in ("records", "analytes")},
                           "of them a fresh build would place elsewhere": {k: sum(1 for x, v in old_cat[k].items() if x in new_cat[k] and new_cat[k][x] != v) for k in ("records", "analytes")},
                           "new entries": {k: sum(1 for x in new_cat[k] if x not in old_cat[k]) for k in ("records", "analytes")},
                           "entries now": {k: len(merged[k]) for k in ("records", "analytes")}}
    print("   ", json.dumps(report["catalogue"]))

    # 3. the cases as the environment reads them
    dumped = ALL / "staged_profiles.fresh.jsonl"
    print("3. the cases (staged_consult.py --order-level hospital --dump-profiles)")
    run(CODE / "staged_consult.py", "--order-level", "hospital", "--test-catalog", cat, "--dump-profiles", dumped, "--profiles", raw)
    adapted = {r["pmcid"]: r for r in rows(dumped)}
    if list(adapted) != ids:
        raise SystemExit("the adapted rows are not the test patients in their order")
    before = {r["pmcid"]: r for r in rows(BASE / "staged_profiles.jsonl")}
    kept = [i for i in ids if i not in fresh_tree]
    final = [adapted[i] if i in fresh_tree else before[i] for i in ids]
    write(ALL / "staged_profiles.jsonl", final)
    part = [adapted[i] for i in want]
    write(PART / "staged_profiles.jsonl", part)
    shutil.copyfile(cat, PART / "hospital_catalog_coarse.json")
    no_opening = [r["pmcid"] for r in part if not json.dumps(r.get("OSCE_Examination") or {}, ensure_ascii=False).strip("{} ")]
    report["cases"] = {"rows kept as they were": len(kept),
                       "of them a fresh adaptation would change": sum(1 for i in kept if adapted[i] != before[i]),
                       "the 1,519 with the new tree": stats(part),
                       "the same 1,519 as runs/testset_2706 had them (converted from the old format)": stats([before[i] for i in want]),
                       "the 1,187 kept": stats([before[i] for i in kept]),
                       "new rows with an empty OSCE_Examination": no_opening}
    print("   ", json.dumps(report["cases"], ensure_ascii=False))

    # 4. what the judge and the scorer read: the targets of data/test_2706, row for row
    split = pd.read_parquet(BASE / "score_split.parquet")
    prof = pd.read_parquet(BASE / "score_profiles.parquet")
    if list(split["pmcid"]) != ids or list(prof["pmcid"]) != ids:
        raise SystemExit("the scoring files of data/test_2706 are not in the order of its cases")
    src_now = {r["pmcid"]: r["source_pmcid"] for r in final}
    moved = [p for p, s in zip(split["pmcid"], split["source_pmcid"]) if src_now[p] != s]
    if moved:
        raise SystemExit(f"{len(moved)} cases changed their article (first: {moved[:3]})")
    split.to_parquet(ALL / "score_split.parquet", index=False)
    prof.to_parquet(ALL / "score_profiles.parquet", index=False)
    split[split["pmcid"].isin(set(want))].to_parquet(PART / "score_split.parquet", index=False)
    prof[prof["pmcid"].isin(set(want))].to_parquet(PART / "score_profiles.parquet", index=False)
    target = dict(zip(split["pmcid"], split["orpha_name"]))
    other_name = [(i, target[i], str(adapted[i].get("orpha_name") or "")) for i in want if str(adapted[i].get("orpha_name") or "").strip() != str(target[i]).strip()]
    other_dx = [i for i, d in zip(prof["pmcid"], prof["diagnosis"]) if i in fresh_tree and str(adapted[i].get("diagnosis") or "").strip() != str(d).strip()]
    report["scoring"] = {"cases": len(split), "targets": "those of data/test_2706, unchanged",
                         "new rows whose own Orphanet name differs from the target (the target is used)": len(other_name),
                         "first of them (case, target, name in the new row)": other_name[:5],
                         "new rows whose own diagnosis text differs from the one the judge reads (the earlier one is used)": len(other_dx),
                         "difficulty of the 1,519": split[split["pmcid"].isin(set(want))]["difficulty"].value_counts().to_dict()}
    print("4.", json.dumps(report["scoring"], ensure_ascii=False))
    for d in (ALL, PART):
        (d / "build_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"done -> {ALL}  and  {PART} ({len(part)} cases)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
