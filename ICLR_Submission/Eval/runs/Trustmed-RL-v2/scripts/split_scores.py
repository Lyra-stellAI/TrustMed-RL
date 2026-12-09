#!/usr/bin/env python
"""split_scores.py RUN_DIR [--xlsx FILE] -- the scored cases of a run of the whole test set, in two groups:
the 1,023 cases the earlier runs had (the first 1,023 lines of shards/ids_all.txt), and the cases that are new.

Per group: this run, the bank's pass 0 of the same weights on the same articles (frozen environment, integrity check
on: Eval/runs/baselines_v2bank/qwen3-vl-8b-gigpo-seed2-v7), the difference by article, and what an episode did.
The columns are those of scripts/testset_table.py of the repository:
    Acc      dx_acc_lenient_vote, no diagnosis = 0        Strict   dx_acc_strict_vote, no diagnosis = 0
    Dx       a diagnosis was given                        Wrong dx a diagnosis was given and it is wrong
Reads the scored copy the scoring round leaves in RUN_DIR/_snap/<arm>/per_case_v2.parquet (baselines/score_arm.py,
protocol v2-primary); it judges nothing and calls no model. Every case here is a frozen test case: scoring only.

    python -B scripts/split_scores.py runs/testset_2706 --xlsx runs/testset_2706/reports/earlier_and_new.xlsx
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ARM = "trustmed-rl-qwen3-vl-8b-nocheck-search"
N_EARLIER = 1023
EPISODE_COLS = ["asks", "workup_turns", "orders", "pe", "consults", "searches", "invalid_turns"]


def scored(pc: pd.DataFrame) -> pd.DataFrame:
    pc = pc[(pc["segment"] == "clean") & (pc["pass"] == 0)].copy()
    pc["acc"] = pc["dx_acc_lenient_vote"].fillna(0.0)
    pc["strict"] = pc["dx_acc_strict_vote"].fillna(0.0)
    pc["dx"] = pc["is_dx"].astype(float)
    pc["wrong_dx"] = ((pc["is_dx"] == 1) & (pc["acc"] == 0)).astype(float)
    return pc


def ci(values: np.ndarray, signed: bool = False) -> str:
    if len(values) < 30:
        return ""
    rng = np.random.default_rng(20260814)
    means = rng.choice(values, size=(2000, len(values)), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return f"[{100 * lo:+.1f}, {100 * hi:+.1f}]" if signed else f"[{100 * lo:.1f}, {100 * hi:.1f}]"


def build(run: Path):
    """(the scored cases of the run with `group` and `source_pmcid`, the bank's pass 0 or None, the table, the case ids)."""
    pc = scored(pd.read_parquet(run / "_snap" / ARM / "per_case_v2.parquet"))
    split = pd.read_parquet(run / "data" / "score_split.parquet").set_index("pmcid")
    pc["source_pmcid"] = pc["pmcid"].map(split["source_pmcid"])
    ids = [x.strip() for x in open(run / "shards" / "ids_all.txt", encoding="utf-8") if x.strip()]
    earlier = set(ids[:N_EARLIER])
    pc["group"] = pc["pmcid"].map(lambda x: "earlier 1,023 cases" if x in earlier else "new cases")
    # RUN_DIR = Eval/runs/Trustmed-RL-v2/runs/<name>: the bank lies in Eval/runs
    bank_file = run.parents[2] / "baselines_v2bank" / "qwen3-vl-8b-gigpo-seed2-v7" / "per_case_v2.parquet"
    bank = scored(pd.read_parquet(bank_file)) if bank_file.is_file() else None
    out = []
    for g in ("earlier 1,023 cases", "new cases", "all scored"):
        d = pc if g == "all scored" else pc[pc["group"] == g]
        if not len(d):
            continue
        of = N_EARLIER if g.startswith("earlier") else len(ids) - N_EARLIER if g.startswith("new") else len(ids)
        r = {"group": g, "row": "this run", "n": len(d), "of": of, "Acc": round(100 * d["acc"].mean(), 1),
             "Strict": round(100 * d["strict"].mean(), 1), "Dx": round(100 * d["dx"].mean(), 1),
             "Wrong dx": round(100 * d["wrong_dx"].mean(), 1), "Acc 95% CI": ci(d["acc"].to_numpy())}
        r.update({c: round(d[c].mean(), 2) for c in EPISODE_COLS if c in d})
        out.append(r)
        if bank is None:
            continue
        arts = set(d["source_pmcid"])
        b = bank[bank["pmcid"].isin(arts)]
        rb = {"group": g, "row": "bank pass 0, same articles", "n": len(b), "of": len(arts), "Acc": round(100 * b["acc"].mean(), 1),
              "Strict": round(100 * b["strict"].mean(), 1), "Dx": round(100 * b["dx"].mean(), 1),
              "Wrong dx": round(100 * b["wrong_dx"].mean(), 1), "Acc 95% CI": ci(b["acc"].to_numpy())}
        rb.update({c: round(b[c].mean(), 2) for c in EPISODE_COLS if c in b})
        out.append(rb)
        one = d.groupby("source_pmcid")["acc"].mean()
        bi = b.set_index("pmcid")["acc"]
        both = one.index.intersection(bi.index)
        diff = (one.loc[both] - bi.loc[both]).to_numpy()
        one_s = d.groupby("source_pmcid")["strict"].mean()
        bs = b.set_index("pmcid")["strict"]
        out.append({"group": g, "row": "this run minus bank, by article", "n": len(both), "of": len(arts),
                    "Acc": round(100 * diff.mean(), 1) if len(diff) else None,
                    "Strict": round(100 * (one_s.loc[both] - bs.loc[both]).mean(), 1) if len(both) else None,
                    "Acc 95% CI": ci(diff, signed=True)})
    return pc, bank, pd.DataFrame(out), ids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--xlsx", type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    pc, bank, table, ids = build(a.run.resolve())
    print(f"{len(pc)} scored episodes of {len(ids)} cases; not judged yet: {int(pc['unjudged'].fillna(0).sum())}"
          + ("" if bank is not None else "   (no bank file: Eval/runs/baselines_v2bank/qwen3-vl-8b-gigpo-seed2-v7/per_case_v2.parquet)"))
    pd.set_option("display.width", 260, "display.max_columns", 40)
    print(table.fillna("").to_string(index=False))
    if a.xlsx:
        a.xlsx.parent.mkdir(parents=True, exist_ok=True)
        with pd.ExcelWriter(a.xlsx) as xw:
            table.to_excel(xw, sheet_name="汇总", index=False)
            cols = ["pmcid", "source_pmcid", "group", "difficulty", "outcome_kind", "is_dx", "acc", "strict"] + [c for c in EPISODE_COLS if c in pc]
            pc[[c for c in cols if c in pc]].sort_values(["group", "pmcid"]).to_excel(xw, sheet_name="逐例", index=False)
        print(f"written: {a.xlsx}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
