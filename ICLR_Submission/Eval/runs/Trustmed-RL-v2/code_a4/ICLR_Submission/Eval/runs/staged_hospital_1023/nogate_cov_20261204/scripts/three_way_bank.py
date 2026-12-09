"""three_way_bank.py [RUN [OTHER_RUN ...]] [--xlsx FILE] — runs of this folder beside two runs of the UNCHANGED sp_consult
environment (Amber 2026-12-06 03:21 EST: "我们之前的100例和没做任何改动的sp_consult 以及non-coverage的相比，
哪个表现更好？"):

    RUN, OTHER_RUN  runs/<name> of this folder, the scored snapshot _snap/, one pass each; an OTHER_RUN is cut to the
                    cases of RUN (default RUN: sp_consult_82_guard_100)
    full            baselines_v2bank/qwen3-vl-8b-gigpo-seed2-v7: the SAME weights (GiGPO with the coverage floor) in the
                    frozen environment, integrity check on, three passes
    no coverage     ablation_nocov_nopb/qwen3-vl-8b-gigpo-seed2-v7-nocov-s256: the ablation trained without the
                    coverage floor, frozen environment, three passes — run only on the 1,430 test cases without
                    post-baseline findings (clean segment, four search corpora)

All are scored by the same protocol (v2-primary: gpt-5-mini rubric v2 + ontology floor; per_case_v2.parquet, clean
segment); Acc / Strict / Dx as scripts/testset_table.py counts them (no diagnosis = wrong, no out-of-knowledge credit).
The bank has one row per ARTICLE; a case of this folder (a patient) is put beside its article, and a run's score of an
article is the mean over its patients. Differences are paired by article, 95% CI by bootstrap over articles.

The no-coverage run and the staged cases of this folder do not overlap (the staged cases all have post-baseline
findings), so that model is shown on ITS cases beside the full model on the same cases: another case set, not a rank
against the runs of this folder.

Not the same experiment on the other axes — runs of this folder: staged environment by category (82), no integrity
check, patient gpt-6-luna, this folder's search corpus; the two others: the frozen environment and menu, patient
gpt-4.1-mini. Frozen test cases: scoring and description only.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import report                    # noqa: E402
import testset_table as T        # noqa: E402

FULL = T.BANK
NOCOV = report.RUNS / "ablation_nocov_nopb" / "qwen3-vl-8b-gigpo-seed2-v7-nocov-s256"
COLS = ("acc", "strict", "dx")
FULL_0 = "原版 sp_consult，有 coverage（同权重）：pass 0"
FULL_3 = "原版 sp_consult，有 coverage（同权重）：3 个 pass 平均"
NOCOV_0 = "原版 sp_consult，无 coverage：pass 0"
NOCOV_3 = "原版 sp_consult，无 coverage：3 个 pass 平均"


def boot(d: np.ndarray, n: int = 2000, seed: int = 20260814) -> tuple[float, float]:
    if len(d) < 30:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bs = rng.choice(d, size=(n, len(d)), replace=True).mean(axis=1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def by_unit(pc: pd.DataFrame, key: str = "pmcid") -> pd.DataFrame:
    """One row per article (or case): the mean of its rows (passes, or patients) for Acc / Strict / Dx."""
    return pc.groupby(key)[list(COLS)].mean()


def our_run(name: str, arm: str) -> pd.DataFrame:
    pc = T.scored(pd.read_parquet(HERE.parent / "runs" / name / "_snap" / arm / "per_case_v2.parquet"))
    return pc[pc["pass"] == 0].drop_duplicates("pmcid").copy()


def stats(d: pd.DataFrame) -> dict:
    lo, hi = boot(d["acc"].to_numpy())
    return {"n": len(d), "Acc %": round(100 * d["acc"].mean(), 1), "Strict %": round(100 * d["strict"].mean(), 1),
            "Dx %": round(100 * d["dx"].mean(), 1), "Acc 95% CI": "" if np.isnan(lo) else f"[{100 * lo:.1f}, {100 * hi:.1f}]"}


def paired(x: pd.DataFrame, y: pd.DataFrame, col: str) -> tuple[int, float, str]:
    both = x.index.intersection(y.index)
    d = (x.loc[both, col] - y.loc[both, col]).to_numpy()
    lo, hi = boot(d)
    return len(both), 100 * float(d.mean()), "" if np.isnan(lo) else f"[{100 * lo:+.1f}, {100 * hi:+.1f}]"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", default="sp_consult_82_guard_100")
    ap.add_argument("more", nargs="*", help="other runs of this folder, cut to the cases of RUN")
    ap.add_argument("--arm", default=T.ARM)
    ap.add_argument("--xlsx", type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    ts = HERE.parent / "runs" / a.run
    split = pd.read_parquet(ts / "data" / "score_split.parquet").set_index("pmcid")
    mine = our_run(a.run, a.arm)
    cases = list(mine["pmcid"])
    ours = {a.run: mine}
    for r in a.more:
        d = our_run(r, a.arm)
        d = d[d["pmcid"].isin(cases)].copy()
        if set(d["pmcid"]) != set(cases):
            print(f"NOTE {r}: holds {len(d)} of the {len(cases)} cases of {a.run}")
        ours[r] = d
    for d in ours.values():
        d["article"] = d["pmcid"].map(split["source_pmcid"])
    arts = sorted(set(mine["article"]))
    full_all = T.scored(pd.read_parquet(FULL / "per_case_v2.parquet"))
    nocov_all = T.scored(pd.read_parquet(NOCOV / "per_case_v2.parquet"))
    full = full_all[full_all["pmcid"].isin(arts)]
    nocov = nocov_all[nocov_all["pmcid"].isin(arts)]
    in_full, in_nocov = sorted(set(full["pmcid"])), sorted(set(nocov["pmcid"]))
    staged_arts = set(split["source_pmcid"])
    print(f"run {a.run}: {len(mine)} cases, {len(arts)} articles; in the bank (full): {len(in_full)}; in the no-coverage run "
          f"(1,430 cases without post-baseline findings): {len(in_nocov)}")
    print(f"all staged cases of this folder: {len(split)} cases, {len(staged_arts)} articles; in the no-coverage run: "
          f"{len(staged_arts & set(nocov_all['pmcid']))}")

    bank = {FULL_0: by_unit(full[full["pass"] == 0]), FULL_3: by_unit(full)}
    if in_nocov:
        bank[NOCOV_0], bank[NOCOV_3] = by_unit(nocov[nocov["pass"] == 0]), by_unit(nocov)
    summary = []

    def show(label: str, unit: str, s: dict) -> None:
        print(f"{label:58s} {s['n']:5d} {unit:4s} {s['Acc %']:6.1f} {s['Strict %']:6.1f} {s['Dx %']:6.1f}   {s['Acc 95% CI']}")
        summary.append({"配置": label, "单位": unit, "数量": s["n"], "Acc %": s["Acc %"], "Strict %": s["Strict %"],
                        "Dx %": s["Dx %"], "Acc 95% CI": s["Acc 95% CI"]})

    print(f"\nthe same {len(cases)} cases ({len(arts)} articles)")
    print(f"{'':58s} {'n':>5s} {'unit':4s} {'Acc':>6s} {'Strict':>6s} {'Dx':>6s}   Acc 95% CI")
    for name, d in ours.items():
        show(f"本环境：{name}", "病例", stats(d))
    for name, d in bank.items():
        show(name, "文章", stats(d))
    if not in_nocov:
        print("THE NO-COVERAGE RUN HOLDS NONE OF THESE ARTICLES (see the block below for its own cases)")

    print("\npaired by article (a run's article mean over its patients, minus the bank's), points")
    diffs = []
    for name, d in ours.items():
        x = by_unit(d, "article")
        for ref, y in bank.items():
            row = {"配置": f"本环境：{name}", "减去": ref}
            for col in ("acc", "strict"):
                n, m, ci = paired(x, y, col)
                row.update({"文章数": n, f"{col} 差（分）": round(m, 1), f"{col} 95% CI": ci})
            diffs.append(row)
            print(f"   {name:28s} minus {ref:36s} n {row['文章数']:3d}  Acc {row['acc 差（分）']:+6.1f} {row['acc 95% CI']:16s} "
                  f"Strict {row['strict 差（分）']:+6.1f} {row['strict 95% CI']}")

    tier = mine.drop_duplicates("article").set_index("article")["pmcid"].map(split["difficulty"])
    x = by_unit(mine, "article")
    print(f"\nby tier, {a.run} against the full model in the unchanged environment, by article (Acc % / Strict %)")
    tiers = []
    for t in T.TIERS:
        keep = [k for k in in_full if tier.get(k) == t]
        if not keep:
            continue
        row = {"难度": t, "文章数": len(keep),
               f"本环境：{a.run}": f"{100 * x.loc[keep, 'acc'].mean():.1f} / {100 * x.loc[keep, 'strict'].mean():.1f}"}
        for ref in (FULL_0, FULL_3):
            row[ref] = f"{100 * bank[ref].loc[keep, 'acc'].mean():.1f} / {100 * bank[ref].loc[keep, 'strict'].mean():.1f}"
        tiers.append(row)
        print("   " + "  ".join(f"{k}: {v}" for k, v in row.items()))

    # the no-coverage model on ITS cases, beside the full model on the same cases (three passes each)
    own = set(nocov_all["pmcid"])
    f_own, f_rest = full_all[full_all["pmcid"].isin(own)], full_all[~full_all["pmcid"].isin(own)]
    norm = {"frozen_unsolvable": "unsolvable"}
    n_t, f_t = nocov_all["difficulty"].replace(norm), f_own["difficulty"].replace(norm)
    print(f"\nthe no-coverage model on its own {len(own)} cases (no post-baseline findings), beside the full model on the same "
          f"cases; unchanged environment, three passes each")
    print(f"{'':12s} {'cases':>5s}   {'no coverage: Acc Strict Dx':28s} {'full: Acc Strict Dx':24s} no coverage minus full, Acc")
    own_rows = []
    for lab, sel in (("全部", None), ("solvable", ("easy", "medium", "hard")), ("easy", ("easy",)), ("medium", ("medium",)),
                     ("hard", ("hard",)), ("unsolvable", ("unsolvable",))):
        nd = nocov_all if sel is None else nocov_all[n_t.isin(sel)]
        fd = f_own if sel is None else f_own[f_t.isin(sel)]
        n, m, ci = paired(by_unit(nd), by_unit(fd), "acc")
        own_rows.append({"病例集（无 post-baseline findings 的 1,430 例）": lab, "病例数": n,
                         "无 coverage Acc %": round(100 * nd["acc"].mean(), 1), "无 coverage Strict %": round(100 * nd["strict"].mean(), 1),
                         "无 coverage Dx %": round(100 * nd["dx"].mean(), 1),
                         "有 coverage Acc %": round(100 * fd["acc"].mean(), 1), "有 coverage Strict %": round(100 * fd["strict"].mean(), 1),
                         "有 coverage Dx %": round(100 * fd["dx"].mean(), 1), "Acc 差（分）": round(m, 2), "95% CI": ci})
        r = own_rows[-1]
        print(f"{lab:12s} {n:5d}   {r['无 coverage Acc %']:6.1f} {r['无 coverage Strict %']:6.1f} {r['无 coverage Dx %']:6.1f}"
              f"{'':9s} {r['有 coverage Acc %']:6.1f} {r['有 coverage Strict %']:6.1f} {r['有 coverage Dx %']:6.1f}{'':5s} {m:+.2f} {ci}")
    print(f"the full model on the other {f_rest['pmcid'].nunique()} test cases (the pool the staged cases come from), three passes: "
          f"Acc {100 * f_rest['acc'].mean():.1f}  Strict {100 * f_rest['strict'].mean():.1f}  Dx {100 * f_rest['dx'].mean():.1f}")

    rows = []
    f_p = {p: full[full["pass"] == p].drop_duplicates("pmcid").set_index("pmcid") for p in (0, 1, 2)}
    by_case = {name: d.set_index("pmcid") for name, d in ours.items()}
    for p in sorted(cases):
        art = split.loc[p, "source_pmcid"]
        row = {"病例": p, "文章": art, "难度": split.loc[p, "difficulty"], "标准答案（评分用）": split.loc[p, "orpha_name"]}
        for name, d in by_case.items():
            row[f"{name}·对（宽松）"] = int(d.loc[p, "acc"]) if p in d.index else None
            row[f"{name}·对（严格）"] = int(d.loc[p, "strict"]) if p in d.index else None
        for col, tag in (("acc", "宽松"), ("strict", "严格")):
            got = [int(f_p[k].loc[art, col]) if art in f_p[k].index else None for k in (0, 1, 2)]
            row[f"原版sp_consult·有coverage·三个pass对（{tag}）"] = " / ".join("—" if g is None else str(g) for g in got)
            row[f"原版sp_consult·有coverage·对的pass数（{tag}）"] = None if all(g is None for g in got) else sum(g or 0 for g in got)
        row["无coverage那轮有这篇文章"] = "是" if art in own else "否"
        rows.append(row)
    out = a.xlsx or ts / "reports" / "three_way_bank.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        pd.DataFrame(summary).to_excel(xw, sheet_name="汇总（同一批病例）", index=False)
        pd.DataFrame(diffs).to_excel(xw, sheet_name="按文章配对的差", index=False)
        pd.DataFrame(tiers).to_excel(xw, sheet_name="按难度", index=False)
        pd.DataFrame(own_rows).to_excel(xw, sheet_name="无coverage（另一批病例）", index=False)
        pd.DataFrame(rows).to_excel(xw, sheet_name="逐例", index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "B2"
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
                ws.column_dimensions[col[0].column_letter].width = min(max(10, int(width * 1.3) + 2), 60)
    print(f"\n{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
