#!/usr/bin/env python
"""Merge the physicians' exported reasoning-review CSVs into one table and a summary.

Usage:
  python merge_reasoning_scores.py A.csv B.csv --split split_assignment.csv \
      [--per-case per_case_v2m.parquet] [--out DIR]

Writes <out>/reasoning_scores_merged.csv and <out>/summary.md.
Scores: c1_findings / c2_evidence / c3_grounding in 1..5 or "na"; overall in yes / partly / no.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCORES = ["c1_findings", "c2_evidence", "c3_grounding"]
LABELS = {"c1_findings": "C1 findings", "c2_evidence": "C2 evidence use", "c3_grounding": "C3 grounding"}
OVERALL = ["yes", "partly", "no"]
REQUIRED = ["case_id", "pmcid", "packet", "annotator", *SCORES, "overall", "tags", "note", "timestamp"]
PER_CASE_COLS = ["pmcid", "j_gpt41mini_v2_t_reward", "dx_strict_match", "dx_acc_lenient_vote",
                 "asks", "workup_turns", "total_turns", "searches", "consults", "invalid_turns"]


def read_export(fp: Path) -> pd.DataFrame:
    df = pd.read_csv(fp, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        sys.exit(f"{fp}: missing columns {missing}")
    for s in SCORES:
        raw = df[s].str.strip().str.lower()
        df[s + "_na"] = raw.eq("na")
        df[s] = pd.to_numeric(raw.where(~df[s + "_na"], ""), errors="coerce")
        bad = df.loc[df[s].notna() & ~df[s].isin([1, 2, 3, 4, 5]), s]
        if len(bad):
            sys.exit(f"{fp}: {s} has values outside 1-5: {sorted(bad.unique())}")
        unparsed = raw[(raw != "") & ~df[s + "_na"] & df[s].isna()]
        if len(unparsed):
            sys.exit(f"{fp}: {s} has unparseable values: {sorted(unparsed.unique())}")
    ov = df["overall"].str.strip().str.lower()
    bad = ov[(ov != "") & ~ov.isin(OVERALL)]
    if len(bad):
        sys.exit(f"{fp}: overall has values outside {OVERALL}: {sorted(bad.unique())}")
    df["overall"] = ov.where(ov != "", np.nan)
    df["tags"] = df["tags"].str.strip()
    na_cols = [s + "_na" for s in SCORES]
    answered = df[SCORES].notna() | df[na_cols].to_numpy()
    has_note = df["note"].str.strip() != ""
    needs_note = df[na_cols].any(axis=1) | df["tags"].str.split(";").apply(lambda t: "other" in [x.strip() for x in t])
    df["rated"] = answered.any(axis=1) | df["overall"].notna()
    df["complete"] = answered.all(axis=1) & df["overall"].notna() & (~needs_note | has_note)
    df["source_file"] = fp.name
    if "build_id" in df.columns:
        bids = sorted(set(df["build_id"].str.strip()) - {""})
        if len(bids) > 1:
            sys.exit(f"{fp}: rows carry different build ids {bids}")
    return df


def mean_std(x: pd.Series) -> str:
    x = x.dropna()
    if len(x) == 0:
        return "–"
    if len(x) == 1:
        return f"{x.iloc[0]:.2f} (n=1)"
    return f"{x.mean():.2f} ± {x.std(ddof=1):.2f} (n={len(x)})"


def share_ge4(x: pd.Series) -> str:
    x = x.dropna()
    return "–" if len(x) == 0 else f"{100 * (x >= 4).mean():.0f} %"


def collapsed(x: pd.Series) -> str:
    x = x.dropna()
    if len(x) == 0:
        return "–"
    return f"{100 * (x <= 2).mean():.0f} / {100 * (x == 3).mean():.0f} / {100 * (x >= 4).mean():.0f} %"


def block(df: pd.DataFrame, title: str) -> list[str]:
    out = [f"### {title}", "",
           f"cases {len(df)} · rated {int(df['rated'].sum())} · complete {int(df['complete'].sum())}", "",
           "| criterion | fail (1–2) / borderline (3) / pass (4–5) | mean ± std (n scored) | 1 / 2 / 3 / 4 / 5 | cannot judge |",
           "|---|---|---|---|---|"]
    for s in SCORES:
        dist = " / ".join(str(int((df[s] == v).sum())) for v in (1, 2, 3, 4, 5))
        out.append(f"| {LABELS[s]} | {collapsed(df[s])} | {mean_std(df[s])} | {dist} | {int(df[s + '_na'].sum())} |")
    ov = df["overall"].value_counts()
    n_ov = int(df["overall"].notna().sum())
    out += ["", "Overall verdict (diagnosis reached for the right reasons): "
            + ", ".join(f"{k} {int(ov.get(k, 0))} ({100 * ov.get(k, 0) / n_ov:.0f} %)" if n_ov else f"{k} 0" for k in OVERALL), ""]
    tags = df["tags"].str.split(";").explode().str.strip()
    tags = tags[tags != ""]
    if len(tags):
        out += ["Reason tags: " + ", ".join(f"{k} {v}" for k, v in tags.value_counts().items()), ""]
    return out


def by_group(df: pd.DataFrame, col: str, title: str) -> list[str]:
    if col not in df.columns:
        return []
    out = [f"### {title}", "", "| " + col + " | n | " + " | ".join(LABELS[s] for s in SCORES) + " | overall yes |", "|---|---|" + "---|" * len(SCORES) + "---|"]
    for g, sub in df.groupby(col, dropna=False):
        yes = sub["overall"].dropna()
        ys = f"{100 * (yes == 'yes').mean():.0f} % (n={len(yes)})" if len(yes) else "–"
        out.append(f"| {g} | {len(sub)} | " + " | ".join(mean_std(sub[s]) for s in SCORES) + f" | {ys} |")
    return out + [""]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exports", nargs="+", type=Path, help="exported CSVs (one per physician)")
    ap.add_argument("--split", type=Path, required=True, help="split_assignment.csv")
    ap.add_argument("--per-case", type=Path, default=None, help="per_case_v2m.parquet of the arm (optional)")
    ap.add_argument("--out", type=Path, default=Path("."))
    args = ap.parse_args()

    parts = [read_export(fp) for fp in args.exports]
    df = pd.concat(parts, ignore_index=True)
    dup = df[df.duplicated("case_id", keep=False)]
    if len(dup):
        sys.exit(f"duplicate case_id across exports: {sorted(dup['case_id'].unique())[:10]} ...")

    split = pd.read_csv(args.split, encoding="utf-8-sig", dtype=str)
    unknown = set(df["case_id"]) - set(split["case_id"])
    if unknown:
        sys.exit(f"case_ids not in split_assignment: {sorted(unknown)[:10]}")
    df = df.merge(split[["case_id", "tier", "judge_verdict", "specialty", "n_images", "n_turns"]], on="case_id", how="left")
    sp = split.set_index("case_id")
    mism = df[df["pmcid"] != df["case_id"].map(sp["pmcid"])]
    if len(mism):
        sys.exit(f"pmcid mismatch vs split_assignment for {sorted(mism['case_id'])[:10]}")
    pmis = df[df["packet"] != df["case_id"].map(sp["packet"])]
    if len(pmis):
        sys.exit(f"packet mismatch vs split_assignment for {sorted(pmis['case_id'])[:10]}")

    if args.per_case is not None:
        pc = pd.read_parquet(args.per_case)
        pc = pc[(pc["segment"] == "clean") & (pc["pass"] == 0)].drop_duplicates("pmcid")
        keep = [c for c in PER_CASE_COLS if c in pc.columns]
        df = df.merge(pc[keep].rename(columns={c: "judge_" + c for c in keep if c != "pmcid"}), on="pmcid", how="left")

    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "reasoning_scores_merged.csv", index=False, encoding="utf-8-sig")

    lines = ["# Physician reasoning review — merged scores", "",
             "Sources: " + ", ".join(f"`{p.name}`" for p in args.exports), "",
             "Scores 1 (worst) – 5 (best); std = sample std (ddof 1); `cannot judge` answers are excluded from means.", ""]
    lines += block(df, "Pooled (both physicians)")
    for pk, sub in df.groupby("packet"):
        who = ", ".join(sorted(x for x in sub["annotator"].unique() if x))
        lines += block(sub, f"Packet {pk} ({who or 'unnamed'})")
    lines += by_group(df, "judge_verdict", "By LLM-judge grade of the final diagnosis (hidden from raters)")
    lines += by_group(df, "tier", "By case tier (hidden from raters)")
    rated = df[df["rated"]]
    if len(rated) >= 5:
        corr = rated[SCORES].corr(method="spearman")
        lines += ["### Spearman correlation between criteria (pooled)", "",
                  "| | " + " | ".join(LABELS[s] for s in SCORES) + " |", "|---|" + "---|" * len(SCORES)]
        for s in SCORES:
            lines.append(f"| {LABELS[s]} | " + " | ".join(f"{corr.loc[s, t]:.2f}" for t in SCORES) + " |")
        lines.append("")
    if "overall" in df and "judge_verdict" in df:
        ct = pd.crosstab(df["judge_verdict"], df["overall"].fillna("(blank)"))
        lines += ["### Overall verdict × LLM-judge grade", "",
                  "| judge grade | " + " | ".join(str(c) for c in ct.columns) + " |", "|---|" + "---|" * len(ct.columns)]
        for idx, row in ct.iterrows():
            lines.append(f"| {idx} | " + " | ".join(str(int(v)) for v in row) + " |")
        lines.append("")
    (args.out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"merged {len(df)} rows -> {args.out / 'reasoning_scores_merged.csv'}; rated {int(df['rated'].sum())}, complete {int(df['complete'].sum())}")


if __name__ == "__main__":
    main()
