#!/usr/bin/env python
"""testset_table.py [--arm ARM] [--no-orders] [--xlsx FILE] -- the test-set pass in the paper's columns.

Reads the scored copy that scripts/testset_score.sh leaves in runs/testset_1023/_snap (protocol v2-primary:
gpt-5-mini under rubric v2 + the ontology floor; scoring target = orpha_name of the staged profile).

    Acc          1{F + C = m}   (dx_acc_lenient_vote)      every finished case in the denominator, no diagnosis = 0,
    Acc strict   1{F = m}       (dx_acc_strict_vote)       no out-of-knowledge credit (as staged_course_1023/table.py)
    Dx           the episode committed a diagnosis
    Wrong dx     committed a diagnosis AND Acc = 0

Reference row: the bank's run of the SAME weights (baselines_v2bank/qwen3-vl-8b-gigpo-seed2-v7: frozen environment
with the integrity check, the old profile of each article, patient gpt-4.1-mini) on the articles of the finished
cases, pass 0 and the three passes pooled. Another environment and another record of the same article: context,
not a paired ablation. The same holds for the test-ordering block (scripts/report.py counts): there the record
behind the menu differs, so "with result" is not comparable; "Not available" is what the doctor asked for in vain.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import report                                                   # noqa: E402

BANK = report.RUNS / "baselines_v2bank" / "qwen3-vl-8b-gigpo-seed2-v7"
ARM = "trustmed-rl-qwen3-vl-8b-nocheck-search"
TIERS = ("easy", "medium", "hard", "frozen_unsolvable")


def pct(x) -> str:
    return "  nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * float(x):5.1f}"


def ci(values: np.ndarray, n_boot: int = 2000, seed: int = 20260814) -> str:
    if len(values) < 30:
        return ""
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return f"[{100 * lo:.1f}, {100 * hi:.1f}]"


def scored(pc: pd.DataFrame) -> pd.DataFrame:
    pc = pc[pc["segment"] == "clean"].copy()
    pc["acc"] = pc["dx_acc_lenient_vote"].fillna(0.0)
    pc["strict"] = pc["dx_acc_strict_vote"].fillna(0.0)
    pc["dx"] = pc["is_dx"].astype(float)
    pc["wrong_dx"] = ((pc["is_dx"] == 1) & (pc["acc"] == 0)).astype(float)
    return pc


def orders_of(run: Path, keep) -> list[dict]:
    """report.py's per-episode counts for the records of `run` whose case passes `keep`."""
    said = report.mismatches(run)
    return [report.episode(rec, said) for rec in report.records(run) if keep(rec["meta"]["pmcid"])]


def order_row(eps: list[dict]) -> dict:
    m = {k: report.mean([e[k] for e in eps]) for k in report.COLS}
    ran = sum(e["ran"] for e in eps)
    m["empty_share"] = sum(e["empty"] for e in eps) / ran if ran else float("nan")
    m["pe_empty_share"] = (sum(e["pe_empty"] for e in eps) / sum(e["pe_ran"] for e in eps)) if sum(e["pe_ran"] for e in eps) else float("nan")
    m["n"] = len(eps)
    m["zero_empty"] = report.mean([float(e["empty"] == 0) for e in eps])
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default=ARM)
    ap.add_argument("--root", default="_snap")
    ap.add_argument("--ts-name", default="testset_1023", help="folder under runs/ (another name: a test)")
    ap.add_argument("--no-orders", action="store_true", help="skip the test-ordering block (it reads the bank's three passes)")
    ap.add_argument("--xlsx", type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    TS = HERE.parent / "runs" / a.ts_name
    arm_dir = TS / a.root / a.arm
    split = pd.read_parquet(TS / "data" / "score_split.parquet").set_index("pmcid")
    pc = scored(pd.read_parquet(arm_dir / "per_case_v2.parquet"))
    pc = pc[pc["pass"] == 0]
    pc["difficulty"] = pc["pmcid"].map(split["difficulty"])
    pc["source_pmcid"] = pc["pmcid"].map(split["source_pmcid"])
    n, total = len(pc), len(split)
    partial = "" if n == total else f"  (PARTIAL: {n} of {total} cases)"
    print(f"arm {a.arm} | pass 0 | {n} episodes{partial} | diagnoses not judged yet: {int(pc['unjudged'].fillna(0).sum())}")
    head = f"{'set':44s} {'n':>5s}  {'Acc':>5s}  {'Strict':>6s}  {'Dx':>5s}  {'Wrong dx':>8s}   Acc 95% CI"
    print(head)
    table = []

    def row(label: str, d: pd.DataFrame, note: str = "") -> None:
        if len(d):
            print(f"{label:44s} {len(d):5d}  {pct(d['acc'].mean())}  {pct(d['strict'].mean()):>6s}  {pct(d['dx'].mean())}  "
                  f"{pct(d['wrong_dx'].mean()):>8s}   {ci(d['acc'].to_numpy())} {note}")
            table.append({"set": label.strip(), "n": len(d), "Acc": round(100 * d["acc"].mean(), 1),
                          "Acc strict": round(100 * d["strict"].mean(), 1), "Dx": round(100 * d["dx"].mean(), 1),
                          "Wrong dx": round(100 * d["wrong_dx"].mean(), 1), "Acc 95% CI": ci(d["acc"].to_numpy()), "note": note})

    row("this run: all finished", pc)
    row("  solvable (easy + medium + hard)", pc[pc["difficulty"].isin(TIERS[:3])])
    for tier in TIERS:
        row(f"  frozen tier: {tier}", pc[pc["difficulty"] == tier])

    arts = set(pc["source_pmcid"])
    if (BANK / "per_case_v2.parquet").is_file():
        ref = scored(pd.read_parquet(BANK / "per_case_v2.parquet"))
        ref = ref[ref["pmcid"].isin(arts)]
        ref["difficulty"] = ref["difficulty"].replace({"unsolvable": "frozen_unsolvable"})
        r0 = ref[ref["pass"] == 0]
        print()
        row("bank, same weights, frozen env: pass 0", r0, f"(the {len(arts)} articles of the finished cases)")
        row("  solvable (easy + medium + hard)", r0[r0["difficulty"].isin(TIERS[:3])])
        for tier in TIERS:
            row(f"  frozen tier: {tier}", r0[r0["difficulty"] == tier])
        row("bank, same weights: three passes pooled", ref)
        one = pc.groupby("source_pmcid")["acc"].mean()
        r0i = r0.set_index("pmcid")["acc"]
        both = one.index.intersection(r0i.index)
        d = (one.loc[both] - r0i.loc[both]).to_numpy()
        rng = np.random.default_rng(20260814)
        bs = rng.choice(d, size=(2000, len(d)), replace=True).mean(axis=1) if len(d) >= 30 else np.array([np.nan])
        print(f"{'this run minus bank pass 0, by article':44s} {len(both):5d}  {100 * d.mean():+5.1f} points of Acc"
              + (f"   95% CI [{100 * np.percentile(bs, 2.5):+.1f}, {100 * np.percentile(bs, 97.5):+.1f}]" if len(d) >= 30 else "")
              + "   (article mean over its patients)")
        table.append({"set": "this run minus bank pass 0, by article", "n": len(both), "Acc": round(100 * d.mean(), 1), "note": "points of Acc"})

    f = arm_dir / "pass0" / "clean" / "trajectories.jsonl"
    order_rows = []
    if f.is_file() and not a.no_orders:
        mine = orders_of(f.parent, lambda p: True)
        rows = [("this run (no check + search)", order_row(mine))]
        for i, run in enumerate(report.BANK):
            if (run / "trajectories.jsonl").is_file():
                rows.append((f"bank pass {i} (frozen env, check on)", order_row(orders_of(run, lambda p: p in arts))))
        print()
        print("test ordering, per episode (categories; `empty` = Not available in the record)")
        print(f"{'':36s} {'n':>5s} {'turns':>6s} {'orders':>6s} {'run':>6s} {'result':>6s} {'empty':>6s} {'empty %':>7s} {'0 empty':>7s} "
              f"{'exam':>5s} {'ex.empty':>8s} {'search':>6s} {'consult':>7s}")
        for label, m in rows:
            print(f"{label:36s} {m['n']:5d} {m['turns']:6.2f} {m['orders']:6.2f} {m['ran']:6.2f} {m['new']:6.2f} {m['empty']:6.2f} "
                  f"{pct(m['empty_share']):>7s} {pct(m['zero_empty']):>7s} {m['pe_ran']:5.2f} {m['pe_empty']:8.2f} {m['search']:6.2f} {m['consult']:7.2f}")
            order_rows.append({"arm": label, "episodes": m["n"], "workup turns": round(m["turns"], 2), "order turns": round(m["orders"], 2),
                               "categories run": round(m["ran"], 2), "with result": round(m["new"], 2),
                               "Not available": round(m["empty"], 2), "Not available, % of run": round(100 * m["empty_share"], 1),
                               "episodes with no empty order, %": round(100 * m["zero_empty"], 1),
                               "exam systems run": round(m["pe_ran"], 2), "exam systems empty": round(m["pe_empty"], 2),
                               "searches": round(m["search"], 2), "specialist consults": round(m["consult"], 2),
                               "named again": round(m["again"], 2), "over the limit": round(m["over"], 2), "not on the list": round(m["unk"], 2)})
        finals = collections.Counter(e["final"] for e in mine)
        print(f"outcomes of this run: {dict(finals.most_common())}")
    for col in ("doctor_cost_usd", "patient_cost_usd"):
        if col in pc.columns:
            print(f"{col:30s}{pc[col].fillna(0).sum():8.2f} total   {pc[col].fillna(0).mean():.4f} / episode")
    if a.xlsx:
        a.xlsx.parent.mkdir(parents=True, exist_ok=True)
        cols = ["pmcid", "source_pmcid", "difficulty", "outcome_kind", "is_dx", "acc", "strict", "dx_t_reward_median", "unjudged",
                "asks", "workup_turns", "orders", "pe", "consults", "searches"]
        with pd.ExcelWriter(a.xlsx) as xw:
            pd.DataFrame(table).to_excel(xw, sheet_name="准确率", index=False)
            if order_rows:
                pd.DataFrame(order_rows).to_excel(xw, sheet_name="开检查情况", index=False)
            per = pc[[c for c in cols if c in pc.columns]].copy()
            finals = {}
            with f.open(encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        rec = json.loads(line)
                        finals[rec["meta"]["pmcid"]] = (rec.get("metrics") or {}).get("final_answer") or ""
            per.insert(3, "标准答案（评分用）", per["pmcid"].map(split["orpha_name"]))
            per.insert(4, "模型的最终回答", per["pmcid"].map(finals))
            per.to_excel(xw, sheet_name="逐例", index=False)
        print(f"\n{a.xlsx}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
