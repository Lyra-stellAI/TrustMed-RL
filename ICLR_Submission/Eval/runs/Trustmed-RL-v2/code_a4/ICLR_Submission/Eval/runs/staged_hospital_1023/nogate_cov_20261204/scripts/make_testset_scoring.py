#!/usr/bin/env python
"""make_testset_scoring.py -- scoring inputs of runs/testset_1023, in the shape baselines/judge_pairs.py and
baselines/score_arm.py read (the paper's judge + score pipeline, protocol v2-primary).

    runs/testset_1023/data/score_split.parquet     copied from runs/staged_course_1023/data (made there by
    runs/testset_1023/data/score_profiles.parquet  scripts/make_scoring_inputs.py), after checking that this run
                                                   root's 1,023 cases are the same ids with the same scoring target
    runs/testset_1023/model_matrix.json            the one arm of this run

Scoring target = `orpha_name` of the staged profile, `diagnosis` where that is blank: what every table of the paper
gives the judge. The frozen label "unsolvable" belongs to the OLD profile of the article; here it is kept as
`frozen_unsolvable` and the case is scored as a diagnosis case (no out-of-knowledge credit), as in staged_course_1023.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent.parent                    # nogate_cov_20261204
ROOT = HERE.parent                                               # staged_hospital_1023
RUNS = ROOT.parent                                               # Eval/runs
CODE = RUNS.parent / "code"
ARM_ID = "trustmed-rl-qwen3-vl-8b-nocheck-search"
HF_REPO = "Trustmed-RL/TrustMed-RL-Qwen3-VL-8B"
HF_REV = "c5f29ccd0a876edd484dfb8b936f7debe1433135"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ts-name", default="testset_1023", help="folder under runs/ (another name: a test)")
    TS = HERE / "runs" / ap.parse_args().ts_name
    rows = [json.loads(line) for line in (ROOT / "data" / "staged_profiles.jsonl").open(encoding="utf-8") if line.strip()]
    src = RUNS / "staged_course_1023" / "data"
    split = pd.read_parquet(src / "score_split.parquet").set_index("pmcid")
    if set(split.index) != {r["pmcid"] for r in rows}:
        raise SystemExit("the cases of this run root are not the cases of staged_course_1023/data/score_split.parquet")
    wrong = [r["pmcid"] for r in rows
             if split.loc[r["pmcid"], "orpha_name"] != (str(r.get("orpha_name") or "").strip() or str(r["diagnosis"]).strip())]
    if wrong:
        raise SystemExit(f"{len(wrong)} scoring target(s) differ from staged_course_1023 (first: {wrong[:3]})")
    (TS / "data").mkdir(parents=True, exist_ok=True)
    for name in ("score_split.parquet", "score_profiles.parquet"):
        shutil.copyfile(src / name, TS / "data" / name)

    base = json.loads((CODE / "baselines" / "model_matrix.json").read_text(encoding="utf-8"))
    arm = next(a for a in base["arms"] if a["arm_id"] == "trustmed-rl-qwen3-vl-8b")
    arm = dict(arm, arm_id=ARM_ID, enabled=True, hf_repo=HF_REPO, revision=HF_REV,
               display="TrustMed-RL Qwen3-VL-8B, staged hospital environment: no integrity check, search on",
               notes="2026-12-04 (Amber 07:09 EST): one pass on the 1,023 staged patients through nogate_run.py (category "
                     "order over the coarse hospital list, no integrity gate, the user's workup prompt with the search "
                     "block, four search corpora), the doctor's orders run as written, patient gpt-6-luna live, decode "
                     "temperature 0.7 seed 20260814. Weights: " + HF_REPO + "@" + HF_REV[:12] + ", served as "
                     "qwen3-vl-8b-gigpo-seed2-v7-s256 (the same files as step 256 of that checkpoint). The bank's row of "
                     "the same weights (frozen environment, old profiles): baselines_v2bank/qwen3-vl-8b-gigpo-seed2-v7.")
    matrix = {"schema": base.get("schema"), "notes": "nogate_cov_20261204/runs/" + TS.name,
              "defaults": base.get("defaults"), "arms": [arm]}
    (TS / "model_matrix.json").write_text(json.dumps(matrix, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(split)} cases, {split['source_pmcid'].nunique()} articles -> {TS / 'data'}")
    print("difficulty:", split["difficulty"].value_counts().to_dict())
    print("arm:", ARM_ID)
    return 0


if __name__ == "__main__":
    sys.exit(main())
