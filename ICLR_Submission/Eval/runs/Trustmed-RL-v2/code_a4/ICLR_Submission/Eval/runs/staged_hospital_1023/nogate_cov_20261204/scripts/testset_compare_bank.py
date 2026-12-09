"""testset_compare_bank.py [--ts-name testset_1023] [--xlsx FILE]

Case by case: the test-set pass of this folder (no check + search, scripts/testset_run.sh) beside the bank's pass 0 of
the SAME weights in the frozen environment (baselines_v2bank/qwen3-vl-8b-gigpo-seed2-v7). One row per case, Chinese
headings (Amber 2026-11: "给我一个具体的list" -- the rows, not only the counts).

The bank has one row per ARTICLE (its profiles merge the patients of an article); a case id like PMC3667310_P2 is put
beside its article's bank row and marked. Scores of both sides: protocol v2-primary (gpt-5-mini rubric v2 + ontology
floor), `per_case_v2.parquet`; no diagnosis counts as wrong. Reads the scored snapshot runs/<ts-name>/_snap, never the
run's own files; scoring only (frozen test cases).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import report  # noqa: E402
import testset_table as T  # noqa: E402


def answers(run: Path, keep) -> tuple[dict, dict]:
    """{case: final answer text}, {case: report.py's counts} for the records of `run` whose case passes `keep`."""
    said = report.mismatches(run)
    ans, eps = {}, {}
    for rec in report.records(run):
        p = rec["meta"]["pmcid"]
        if p in ans or not keep(p):
            continue
        fin = rec.get("final") or {}
        ans[p] = fin.get("diagnosis") or f"（未给诊断：{fin.get('kind')}）"
        eps[p] = report.episode(rec, said)
    return ans, eps


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ts-name", default="testset_1023")
    ap.add_argument("--arm", default=T.ARM)
    ap.add_argument("--xlsx", default=None)
    a = ap.parse_args()
    ts = HERE.parent / "runs" / a.ts_name
    arm_dir = ts / "_snap" / a.arm
    split = pd.read_parquet(ts / "data" / "score_split.parquet").set_index("pmcid")
    pc = T.scored(pd.read_parquet(arm_dir / "per_case_v2.parquet")).drop_duplicates("pmcid").set_index("pmcid")
    bank = T.scored(pd.read_parquet(T.BANK / "per_case_v2.parquet"))
    bank = bank[bank["pass"] == 0].drop_duplicates("pmcid").set_index("pmcid")
    art = {p: str(split.loc[p, "source_pmcid"]) if "source_pmcid" in split.columns else p.split("_")[0] for p in pc.index}
    arts = set(art.values())
    mine_ans, mine_eps = answers(arm_dir / "pass0" / "clean", lambda p: True)
    bank_ans, bank_eps = answers(report.BANK[0], lambda p: p in arts)

    rows = []
    for p in pc.index:
        b = art[p]
        has = b in bank.index
        me, be = mine_eps.get(p, {}), bank_eps.get(b, {})
        t_ok = float(pc.loc[p, "acc"]); b_ok = float(bank.loc[b, "acc"]) if has else float("nan")
        if not has:
            cmp_ = "bank 无此文章"
        elif t_ok and b_ok:
            cmp_ = "都对"
        elif b_ok:
            cmp_ = "bank对·本次错"
        elif t_ok:
            cmp_ = "本次对·bank错"
        else:
            cmp_ = "都错"
        rows.append({
            "病例": p, "文章": b, "难度": split.loc[p, "difficulty"], "标准答案（评分用）": split.loc[p, "orpha_name"],
            "本次回答（no check + search）": mine_ans.get(p), "本次·对（宽松）": int(t_ok), "本次·对（严格）": int(pc.loc[p, "strict"]),
            "bank回答（同权重，旧环境 pass 0）": bank_ans.get(b), "bank·对（宽松）": int(b_ok) if has else None,
            "bank·对（严格）": int(bank.loc[b, "strict"]) if has else None, "对比": cmp_,
            "本次·问诊轮数": int(pc.loc[p, "asks"]), "bank·问诊轮数": int(bank.loc[b, "asks"]) if has else None,
            "本次·workup轮数": int(pc.loc[p, "workup_turns"]), "bank·workup轮数": int(bank.loc[b, "workup_turns"]) if has else None,
            "本次·执行项数（category）": me.get("ran"), "本次·有结果": me.get("new"), "本次·Not available": me.get("empty"),
            "bank·执行项数（test）": be.get("ran"), "bank·有结果": be.get("new"), "bank·Not available": be.get("empty"),
            "本次·search": me.get("search"), "本次·consult": me.get("consult"),
            "bank·search": be.get("search"), "bank·consult": be.get("consult"),
            "备注": "bank 行按文章对应（该文章在本环境拆成多个病人）" if p != b else "",
        })
    d = pd.DataFrame(rows)
    order = {"bank对·本次错": 0, "本次对·bank错": 1, "都对": 2, "都错": 3, "bank 无此文章": 4}
    d = d.sort_values(["对比", "病例"], key=lambda s: s.map(order) if s.name == "对比" else s).reset_index(drop=True)

    n = len(d)
    summ = [{"项目": "病例数", "数值": n},
            {"项目": "本次 Acc（宽松）%", "数值": round(100 * d["本次·对（宽松）"].mean(), 1)},
            {"项目": "bank Acc（宽松）%，按病例对应到文章", "数值": round(100 * d["bank·对（宽松）"].mean(), 1)}]
    for k in ("都对", "bank对·本次错", "本次对·bank错", "都错"):
        summ.append({"项目": k, "数值": int((d["对比"] == k).sum())})
    for name, col in (("workup轮数", "workup轮数"), ("有结果", "有结果"), ("Not available", "Not available")):
        summ.append({"项目": f"每例 {name}：本次", "数值": round(d[f"本次·{col}"].mean(), 2)})
        summ.append({"项目": f"每例 {name}：bank", "数值": round(d[f"bank·{col}"].mean(), 2)})
    by = []
    for lab, lo, hi in (("0 项有结果", 0, 0), ("1 项", 1, 1), ("2 项", 2, 2), ("3 项", 3, 3), ("4 项及以上", 4, 999)):
        m = d["本次·有结果"].between(lo, hi)
        by.append({"本次拿到结果的 category 数": lab, "病例数": int(m.sum()),
                   "本次 Acc %": round(100 * d.loc[m, "本次·对（宽松）"].mean(), 1) if m.any() else None,
                   "给出诊断 %": round(100 * (~d.loc[m, "本次回答（no check + search）"].astype(str).str.startswith("（未给诊断")).mean(), 1) if m.any() else None,
                   "每例 workup 轮数": round(d.loc[m, "本次·workup轮数"].mean(), 2) if m.any() else None})
    out = Path(a.xlsx) if a.xlsx else ts / "reports" / f"{a.ts_name}_vs_bank.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        pd.DataFrame(summ).to_excel(xw, sheet_name="汇总", index=False)
        pd.DataFrame(by).to_excel(xw, sheet_name="按拿到的结果数", index=False)
        d.to_excel(xw, sheet_name="逐例对比", index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "B2"
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
                ws.column_dimensions[col[0].column_letter].width = min(max(10, int(width * 1.3) + 2), 60)
    for r in summ:
        print(f"{r['项目']}\t{r['数值']}")
    print(pd.DataFrame(by).to_string(index=False))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
