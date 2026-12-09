#!/usr/bin/env python
"""compare_rerun.py RUN_DIR --against OTHER_RUN_DIR [--out FILE] -- the same patients in two runs, side by side.

Written for the rerun of 2026-12-08: the 1,519 test patients whose case tree had been converted from the old
extraction format were run again on their gpt-6.2-sol tree with the decision model A4 (RUN_DIR =
runs/testset_1519_sol_a4), against what the run of the whole test set had given for the same patients
(OTHER_RUN_DIR = runs/testset_2706: converted trees, decision model medium_full_explicit_skip_rsi_off_cap3.pt).
Only patients scored in RUN_DIR are compared; the third row is the bank's pass 0 on the same articles.

It only puts together what the runs left (nothing is judged, no model is called):
    _snap/<arm>/per_case_v2.parquet              the scoring round (Acc, Strict, Dx, what an episode did)
    reports/<run name>.xlsx, sheet 逐例           the gold answer and the model's final answer
    reports/monitor/episodes.csv                 monitor.py: test categories run, with / without a result
    <arm>/pass0/clean/order_entry.jsonl          one row a call of the decision model
    <arm>/pass0/clean/trajectories.jsonl         Skip answers and strict prompts of an episode
A file that is missing leaves its columns out. Every case is a frozen test case: scoring and counting only.

    python -B scripts/compare_rerun.py runs/testset_1519_sol_a4 --against runs/testset_2706
        ->  runs/testset_1519_sol_a4/reports/compare_zh.xlsx
"""
import argparse
import collections
import json
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import split_scores as S  # noqa: E402

NEW = "本次（gpt-6.2-sol 病例树 + decision model A4）"
OLD = "上一次（旧格式转换的病例树 + 带 Skip 的 decision model）"
BANK = "bank 第 0 遍（论文的冻结环境 sp_consult，同一批文章，每篇文章一例）"
KINDS = ["两次都对", "只有本次对", "只有上一次对", "两次都错"]
TIERS = ["easy", "medium", "hard", "frozen_unsolvable"]
LABELS = [
    ("本次", "runs/testset_1519_sol_a4：病例树换成 gpt-6.2-sol 新抽取的（data/test_1519_sol），decision model 换成 "
             "models/A4_seed41_bce_brier.pt（A4 · seed 41 · BCE＋0.5×Brier，test 阈值 0.5，体检阈值 0.6218）。其余设置与上一次相同。"),
    ("上一次", "runs/testset_2706 里同一批病人的结果：病例树是从旧抽取格式转换来的，decision model 是 "
               "medium_full_explicit_skip_rsi_off_cap3.pt（可以回答 Skip）。"),
    ("bank", "同一份医生权重以前在论文的冻结环境（sp_consult，integrity check 开，病人模型 gpt-4.1-mini，旧格式病例）里跑的结果，"
             "每篇文章一例，共三遍；这里取第 0 遍，按文章对齐。"),
    ("Acc", "判分模型 gpt-5-mini（rubric v2，实时调用）判定最终诊断与标准答案相符，宽松口径。没有给出诊断的病例记 0。"),
    ("Strict", "同一个判分，严格口径：诊断的具体程度也要与标准答案一致。"),
    ("Dx", "这一例给出了最终诊断（final_diagnosis），而不是放弃。"),
    ("decision model", "只在医生的 action 是 order_tests 或 physical_examination 时被调用，在 82 个 test 类别 + 21 个体检系统里选出要执行的（最多 3 个）。"),
    ("A4 没有可执行的类别", "两种情况：A4 对医生这次 action 的所有类别打分都低于阈值；或者过阈值的类别这个病例都已经开过。"
                            "A4 没有 Skip 这个输出，这时环境执行医生自己写的开单（最多 3 个类别）。"
                            "上一次的 decision model 在这种情况下回答 Skip，医生的这次开单不执行。分开的数字见 reports/selection_compare.txt。"),
    ("有结果 / not available", "一个被执行的 test 类别：病例记录里有对应结果就返回给医生（有结果）；没有就返回 “This test is not available.”。"),
    ("难度（easy / medium / hard / frozen_unsolvable）", "测试集自带的分层，按论文的冻结环境定的；frozen_unsolvable = 在冻结环境里被判为拿不到关键证据的病例。"),
    ("四种情况", "同一个病人在两次里各自是否判对（Acc）：两次都对 / 只有本次对 / 只有上一次对 / 两次都错。"),
]


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided sign test on the patients right in one run only."""
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def answers(run: Path) -> pd.DataFrame | None:
    book = run / "reports" / f"{run.name}.xlsx"
    if not book.is_file():
        return None
    t = pd.read_excel(book, sheet_name="逐例")
    return t.drop_duplicates("pmcid").set_index("pmcid")


def monitor(run: Path) -> pd.DataFrame | None:
    p = run / "reports" / "monitor" / "episodes.csv"
    return pd.read_csv(p).drop_duplicates("case").set_index("case") if p.is_file() else None


def episode_metrics(run: Path) -> dict:
    out = {}
    p = run / S.ARM / "pass0" / "clean" / "trajectories.jsonl"
    if p.is_file():
        with p.open(encoding="utf-8") as f:                              # the file object: never splitlines (U+2028)
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    m = rec.get("metrics") or {}
                    out[(rec.get("meta") or {}).get("pmcid")] = (m.get("decision_skips"), m.get("strict_prompts"))
    return out


def decision_rows(run: Path, keep: set):
    """Per case and in all: calls of the decision model, whose list was run, errors."""
    p = run / S.ARM / "pass0" / "clean" / "order_entry.jsonl"
    files = [p] if p.is_file() else sorted((run / "shards").glob("s*/order_entry.jsonl"))
    per = collections.defaultdict(lambda: collections.Counter())
    tot, names, acts = collections.Counter(), collections.Counter(), collections.Counter()
    for q in files:
        with q.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                case = r.get("pmcid")
                if case not in keep:
                    continue
                k = str(r.get("kept"))
                act = str(r.get("action") or r.get("verb") or "")[:40]   # the verb; `doctor_action` is the whole action text
                per[case]["calls"] += 1
                per[case][k] += 1
                tot["calls"] += 1
                tot[k] += 1
                tot["errors"] += 1 if r.get("error") else 0
                tot["skip"] += 1 if r.get("skip") else 0
                acts[(act, k)] += 1
                if isinstance(r.get("names"), list):
                    names[len(r["names"])] += 1
    return per, tot, names, acts


def row(label, n, acc, strict, dx, extra=None):
    r = {"行": label, "病人数": n, "判对的病人数（Acc）": int(acc.sum()), "Acc %": round(100 * acc.mean(), 1),
         "判对的病人数（Strict）": int(strict.sum()), "Strict %": round(100 * strict.mean(), 1),
         "给出诊断的病人数": int(dx.sum()), "Dx %": round(100 * dx.mean(), 1)}
    r.update(extra or {})
    return r


def per_episode(pc, mon, ids):
    out = {}
    for src, dst in (("asks", "每例问诊数"), ("workup_turns", "每例 workup 回合"), ("invalid_turns", "每例丢失回合")):
        if src in pc:
            out[dst] = round(pc[src].mean(), 2)
    if mon is not None:
        m = mon.reindex(ids)
        for src, dst in (("tests_ordered", "每例执行的 test 类别"), ("tests_available", "每例有结果的 test 类别"),
                         ("tests_unavailable", "每例 not available 的 test 类别")):
            if src in m:
                out[dst] = round(m[src].mean(), 2)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--against", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250, "display.max_columns", 40)
    run, other = a.run.resolve(), a.against.resolve()
    out = a.out or run / "reports" / "compare_zh.xlsx"
    pc, bank, _, ids = S.build(run)
    pc = pc.drop_duplicates("pmcid").set_index("pmcid", drop=False)
    old = S.scored(pd.read_parquet(other / "_snap" / S.ARM / "per_case_v2.parquet")).drop_duplicates("pmcid").set_index("pmcid", drop=False)
    both = [x for x in ids if x in pc.index and x in old.index]
    print(f"cases of the run: {len(ids)}; scored here: {len(pc)}; of them also scored in {other.name}: {len(both)}; "
          f"not judged yet here: {int(pc['unjudged'].fillna(0).sum()) if 'unjudged' in pc else 0}")
    n, o = pc.loc[both], old.loc[both]
    mon_n, mon_o = monitor(run), monitor(other)
    rows = [row(NEW, len(n), n["acc"], n["strict"], n["dx"], per_episode(n, mon_n, both)),
            row(OLD, len(o), o["acc"], o["strict"], o["dx"], per_episode(o, mon_o, both))]
    if bank is not None:
        b = bank[bank["pmcid"].isin(set(n["source_pmcid"]))]
        if len(b):
            rb = row(BANK, len(b), b["acc"], b["strict"], b["dx"],
                     {dst: round(b[src].mean(), 2) for src, dst in (("asks", "每例问诊数"), ("workup_turns", "每例 workup 回合"),
                                                                     ("invalid_turns", "每例丢失回合")) if src in b})
            rows.append(rb)                                              # its count is a count of articles
    summary = pd.DataFrame(rows)
    print(summary.to_string(index=False))

    x, y = n["acc"].to_numpy() == 1, o["acc"].to_numpy() == 1
    kind = pd.Series(["两次都对" if p and q else "只有本次对" if p else "只有上一次对" if q else "两次都错" for p, q in zip(x, y)], index=both)
    tier = n["difficulty"].fillna("（无）") if "difficulty" in n else pd.Series("（无）", index=both)
    fw = pd.crosstab(tier, kind).reindex(columns=KINDS, fill_value=0)
    fw = fw.reindex([t for t in TIERS if t in fw.index] + [t for t in fw.index if t not in TIERS])
    fw.loc["全部"] = fw.sum()
    fw.insert(0, "病人数", fw.sum(axis=1))
    fw["本次判对"] = fw["两次都对"] + fw["只有本次对"]
    fw["上一次判对"] = fw["两次都对"] + fw["只有上一次对"]
    fw["本次多对的病人数"] = fw["只有本次对"] - fw["只有上一次对"]
    fw["本次 Acc %"] = (100 * fw["本次判对"] / fw["病人数"]).round(1)
    fw["上一次 Acc %"] = (100 * fw["上一次判对"] / fw["病人数"]).round(1)
    fw = fw.reset_index().rename(columns={"difficulty": "难度", "index": "难度", "row_0": "难度"})
    fw.columns = ["难度"] + list(fw.columns[1:])
    print(fw.to_string(index=False))
    bb, cc = int((kind == "只有本次对").sum()), int((kind == "只有上一次对").sum())
    p = mcnemar(bb, cc)
    sentence = (f"只有本次对的病人 {bb} 个，只有上一次对的病人 {cc} 个；如果两次其实一样好，出现这样大或更大差距的概率是 "
                f"{p:.4f}" + ("（小于 0.0001）" if p < 0.0001 else "") + "（精确符号检验，双侧）。")
    print(sentence)

    per, tot, names, acts = decision_rows(run, set(both))
    dm = None
    if tot["calls"]:
        dm_rows = [("decision model 被调用的次数", tot["calls"]),
                   ("其中 A4 给出了至少一个类别（执行 A4 的列表）", tot["entry"]),
                   ("其中 A4 没有可执行的类别：没有类别过阈值，或选中的都已开过（执行医生自己的开单）", tot["doctor"]),
                   ("其中 Skip", tot["skip"]), ("调用报错的次数", tot["errors"])]
        dm_rows += [(f"A4 的可执行列表里有 {k} 个类别的次数", v) for k, v in sorted(names.items())]
        dm_rows += [(f"医生的 action = {act}：{'执行 A4 的列表' if k == 'entry' else '执行医生自己的开单' if k == 'doctor' else k}", v)
                    for (act, k), v in sorted(acts.items())]
        dm = pd.DataFrame(dm_rows, columns=["项目", "次数"])
        print(dm.to_string(index=False))

    ans_n, ans_o = answers(run), answers(other)
    met_n, met_o = episode_metrics(run), episode_metrics(other)
    cases = pd.DataFrame({"病例": both, "文章": n["source_pmcid"].to_numpy(), "难度": tier.to_numpy()})
    if ans_n is not None and "标准答案（评分用）" in ans_n:
        cases["标准答案（评分用）"] = [ans_n["标准答案（评分用）"].get(c) for c in both]
    if ans_n is not None and "模型的最终回答" in ans_n:
        cases["本次的最终回答"] = [ans_n["模型的最终回答"].get(c) for c in both]
    if ans_o is not None and "模型的最终回答" in ans_o:
        cases["上一次的最终回答"] = [ans_o["模型的最终回答"].get(c) for c in both]
    cases["本次 Acc"], cases["上一次 Acc"] = x.astype(int), y.astype(int)
    cases["四种情况"] = kind.to_numpy()
    cases["本次 Strict"], cases["上一次 Strict"] = n["strict"].astype(int).to_numpy(), o["strict"].astype(int).to_numpy()
    cases["本次结局"], cases["上一次结局"] = n["outcome_kind"].to_numpy(), o["outcome_kind"].to_numpy()
    if bank is not None:
        cases["bank 同一文章 Acc"] = n["source_pmcid"].map(bank.drop_duplicates("pmcid").set_index("pmcid")["acc"]).to_numpy()
    for src, dst in (("workup_turns", "workup 回合"), ("asks", "问诊数"), ("invalid_turns", "丢失回合")):
        if src in n:
            cases[f"本次 {dst}"], cases[f"上一次 {dst}"] = n[src].to_numpy(), o[src].to_numpy()
    for name, mon in (("本次", mon_n), ("上一次", mon_o)):
        if mon is not None:
            m = mon.reindex(both)
            for src, dst in (("tests_ordered", "执行的 test 类别"), ("tests_available", "有结果的 test 类别"),
                             ("tests_unavailable", "not available 的 test 类别"), ("test_record_coverage_pct", "拿到的 test 记录 %")):
                if src in m:
                    cases[f"{name} {dst}"] = m[src].to_numpy()
    cases["本次 decision model 调用"] = [per[c]["calls"] for c in both]
    cases["本次 执行 A4 的列表"] = [per[c]["entry"] for c in both]
    cases["本次 执行医生自己的开单"] = [per[c]["doctor"] for c in both]
    cases["上一次 decision model 答 Skip"] = [met_o.get(c, (None, None))[0] for c in both]
    cases["本次 strict prompt 次数"] = [met_n.get(c, (None, None))[1] for c in both]
    cases["上一次 strict prompt 次数"] = [met_o.get(c, (None, None))[1] for c in both]

    with pd.ExcelWriter(out) as xw:
        summary.to_excel(xw, sheet_name="汇总", index=False)
        fw.to_excel(xw, sheet_name="四种情况（按难度）", index=False)
        pd.DataFrame([{"说明": sentence}]).to_excel(xw, sheet_name="四种情况（按难度）", index=False, startrow=len(fw) + 2)
        if dm is not None:
            dm.to_excel(xw, sheet_name="decision model（本次）", index=False)
        cases.to_excel(xw, sheet_name="逐例", index=False)
        pd.DataFrame(LABELS, columns=["标签", "含义"]).to_excel(xw, sheet_name="标签说明", index=False)
        for ws in xw.book.worksheets:                                    # readable widths; nothing else is styled
            for col in ws.columns:
                width = max((len(str(c.value)) for c in col[:60] if c.value is not None), default=8)
                ws.column_dimensions[col[0].column_letter].width = min(60, max(10, int(width * 1.6)))
            ws.freeze_panes = "A2"
    for name, d in (("strict prompts a case, here", [v[1] for c, v in met_n.items() if c in set(both) and v[1] is not None]),
                    ("strict prompts a case, other run", [v[1] for c, v in met_o.items() if c in set(both) and v[1] is not None]),
                    ("Skip answers a case, other run", [v[0] for c, v in met_o.items() if c in set(both) and v[0] is not None])):
        if d:
            print(f"{name}: mean {sum(d) / len(d):.2f}; cases with at least one: {sum(1 for v in d if v)} of {len(d)}")
    print("written:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
