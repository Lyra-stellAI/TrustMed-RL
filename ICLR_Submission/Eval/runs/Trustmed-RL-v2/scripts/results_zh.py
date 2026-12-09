#!/usr/bin/env python
"""results_zh.py RUN_DIR [--out FILE] -- one workbook with Chinese headings for a finished, scored run of the whole
test set: the table by group, the table by difficulty tier, every case as a row, strict mode, and each label defined.

It only puts together what the other scripts left in RUN_DIR (nothing is judged, no model is called):
    _snap/<arm>/per_case_v2.parquet        the scoring round            (Acc, Strict, Dx, what an episode did)
    reports/<run name>.xlsx, sheet 逐例     the repository's table       (the gold answer and the model's final answer)
    reports/monitor/episodes.csv           monitor.py                   (tests and examinations run, with / without result)
    <arm>/pass0/clean/trajectories.jsonl   the run                      (Skip answers of the decision model, strict prompts)
    reports/strict_check.txt               strict_by_shard.py           (strict mode, added up)
    reports/strict_answers.json            strict_answers.py            (answers in strict mode against plain mode)
A file that is missing leaves its columns or its sheet out. Every case is a frozen test case: scoring and counting only.

    python -B scripts/results_zh.py runs/testset_2706          ->  runs/testset_2706/reports/results_zh.xlsx
"""
import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import split_scores as S  # noqa: E402

TIERS = [("easy", "easy"), ("medium", "medium"), ("hard", "hard"), ("frozen_unsolvable", "frozen_unsolvable（冻结环境里判为拿不到关键证据）")]
ROW_ZH = {"this run": "本次", "bank pass 0, same articles": "bank 第 0 遍（同一批文章）",
          "this run minus bank, by article": "本次 − bank（按文章，百分点）"}
COL_ZH = {"group": "组", "row": "行", "n": "例数", "of": "应有", "Acc": "Acc %", "Strict": "Strict %", "Dx": "Dx %",
          "Wrong dx": "诊断错误 %", "Acc 95% CI": "Acc 95% CI", "asks": "每例问诊数", "workup_turns": "每例 workup 回合",
          "orders": "每例开单回合", "pe": "每例体检回合", "consults": "每例 consult", "searches": "每例 search",
          "invalid_turns": "每例丢失回合"}
CHECK_ZH = {
    "doctor workup requests": "医生 workup 请求总数（含同一回合被拒后的重答）",
    "workup prompts": "workup 回合的第一份 prompt 数",
    "workup prompts in strict mode (expected)": "其中按规则应为 strict 的",
    "workup prompts with the strict text": "其中实际带 strict 文字的",
    "requests in strict mode": "strict 模式下发出的请求数（token 上限 8000）",
    "requests with token limit 8000": "token 上限为 8000 的请求数",
    "requests with token limit 5000": "token 上限为 5000 的请求数",
    "orders or examinations carried out": "被执行的开单 / 体检回合数",
    "... with no result": "其中全部 not available 的",
    "Skip refusals seen in requests": "医生收到的 Skip 拒绝句数",
    "... worded with the plain line": "其中用普通措辞的",
    "... worded with the strict text": "其中用 strict 文字的",
    "episodes": "病例数",
    "episodes with a strict prompt": "至少收到一次 strict prompt 的病例数",
    "longest run of empty attempts, summed": "各例“连续落空次数”最大值之和",
}
GROUP_ZH = {"plain": "普通模式，全部回答", "plain, first answer of the turn": "普通模式，回合的第一个回答",
            "plain, after a refusal in the turn": "普通模式，同一回合被拒后的重答",
            "strict": "strict 模式，全部回答", "strict, first answer of the turn": "strict 模式，回合的第一个回答",
            "strict, after a refusal in the turn": "strict 模式，同一回合被拒后的重答"}
LABELS = [
    ("Acc", "判分模型 gpt-5-mini（rubric v2，实时调用）判定最终诊断与标准答案相符，宽松口径（lenient）。没有给出诊断的病例记 0。"),
    ("Strict", "同一个判分，严格口径：诊断的具体程度也要与标准答案一致。没有给出诊断的病例记 0。"),
    ("Dx", "这一例给出了最终诊断（final_diagnosis），而不是放弃（abstention）。"),
    ("诊断错误", "给出了诊断，但判为与标准答案不符。"),
    ("bank", "同一份医生权重以前在冻结环境（sp_consult，integrity check 开）里跑的结果，每篇文章一例，共三遍；这里取第 0 遍，按文章对齐。"),
    ("之前跑过的病例 / 新病例", "之前跑过的 = 12-04 起各次实验用的 1,023 例（shards/ids_all.txt 的前 1,023 行）；新病例 = 今天才补进测试集的病例。"),
    ("数据来源", "这一例的病例树是谁抽的：逐患者总表 profiles_per_patient.jsonl 里 model = gpt-6.2-sol 的行是 phase tree 抽取；"
                 "model 为空的行是从旧抽取格式转换来的（后续阶段少，记录名没有人工读过）。"),
    ("decision model", "文件 medium_full_explicit_skip_rsi_off_cap3.pt。只在医生的 action 是 order_tests 或 physical_examination 时被调用；"
                       "它在 82 个 test 类别 + 21 个体检系统里最多选 3 个去执行，或者回答 Skip。"),
    ("Skip", "decision model 判定这一次开单 / 体检不执行。医生收到一句拒绝并在同一回合重新回答（一个回合最多 3 个回答）。"),
    ("丢失回合", "一个回合里医生的 3 个回答都被拒绝（Skip、重复开单、格式错误等），这一回合没有执行任何 action。"),
    ("strict 模式", "连续 2 次落空（被 Skip，或执行后每一项都是 “This test is not available.”）之后，医生的 prompt 换成更严格的版本，"
                   "回答上限从 5,000 提到 8,000 tokens；一旦某次开单 / 体检拿到结果就回到普通模式。"),
    ("not available", "这一项被执行了，但病例记录里这个类别没有结果，环境返回 “This test is not available.”。"),
    ("有结果", "这一项被执行，并且病例记录里有对应结果返回给医生。"),
    ("难度分层（easy / medium / hard / frozen_unsolvable）", "测试集自带的分层，按冻结环境定的；frozen_unsolvable = 在冻结环境里被判为拿不到关键证据的病例。"),
]


def pct(x) -> float:
    return round(100 * float(x), 1)


def tiers(pc: pd.DataFrame, bank, ids) -> pd.DataFrame:
    rows = []
    n_new = len(ids) - S.N_EARLIER
    names = {"earlier 1,023 cases": f"之前跑过的 {S.N_EARLIER:,} 例", "new cases": f"新病例 {n_new:,} 例", "all": f"全部 {len(ids):,} 例"}
    for g in ("earlier 1,023 cases", "new cases", "all"):
        d = pc if g == "all" else pc[pc["group"] == g]
        for key, zh in TIERS + [("solvable", "easy + medium + hard 合计")]:
            t = d[d["difficulty"].isin(["easy", "medium", "hard"])] if key == "solvable" else d[d["difficulty"] == key]
            if not len(t):
                continue
            r = {"组": names[g], "难度": zh, "本次 例数": len(t), "本次 Acc %": pct(t["acc"].mean()), "本次 Strict %": pct(t["strict"].mean()),
                 "本次 Dx %": pct(t["dx"].mean())}
            if bank is not None:
                b = bank[bank["pmcid"].isin(set(t["source_pmcid"]))]
                if len(b):
                    r.update({"bank 文章数": len(b), "bank Acc %": pct(b["acc"].mean()), "bank Strict %": pct(b["strict"].mean()),
                              "bank Dx %": pct(b["dx"].mean())})
            rows.append(r)
    return pd.DataFrame(rows)


SOL = "phase tree（gpt-6.2-sol 抽取）"
LEGACY = "旧抽取格式转换（没有 gpt-6.2-sol 的树）"


def sources(run: Path) -> dict:
    """case id -> where its tree came from: the `model` of its row of the per-patient table the data were built from."""
    out = {}
    for p in (run / "data" / "profiles_per_patient.jsonl", Path(__file__).resolve().parents[1] / "data" / "test_2706" / "profiles_per_patient.jsonl"):
        if not p.is_file():
            continue
        with p.open(encoding="utf-8") as f:                          # the file object: never splitlines (U+2028)
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    out[r["case_id"]] = SOL if r.get("model") else LEGACY
        break
    return out


def by_source(pc: pd.DataFrame, bank) -> pd.DataFrame:
    rows = []
    cuts = [("全部", s, pc[pc["来源"] == s]) for s in (SOL, LEGACY)]
    cuts += [(g, s, pc[(pc["group"] == key) & (pc["来源"] == s)]) for key, g in (("earlier 1,023 cases", "之前跑过"), ("new cases", "新病例")) for s in (SOL, LEGACY)]
    for g, s, d in cuts:
        if not len(d):
            continue
        r = {"组": g, "数据来源": s, "本次 例数": len(d), "本次 Acc %": pct(d["acc"].mean()), "本次 Strict %": pct(d["strict"].mean()),
             "本次 Dx %": pct(d["dx"].mean())}
        if bank is not None:
            b = bank[bank["pmcid"].isin(set(d["source_pmcid"]))]
            one, bi = d.groupby("source_pmcid")["acc"].mean(), b.set_index("pmcid")["acc"]
            both = one.index.intersection(bi.index)
            diff = (one.loc[both] - bi.loc[both]).to_numpy()
            if len(b):
                r.update({"bank 文章数": len(b), "bank Acc %": pct(b["acc"].mean()), "bank Strict %": pct(b["strict"].mean()),
                          "bank Dx %": pct(b["dx"].mean()), "本次 − bank（按文章，百分点）": round(100 * diff.mean(), 1),
                          "差值 95% CI": S.ci(diff, signed=True)})
        rows.append(r)
    return pd.DataFrame(rows)


def per_case(run: Path, pc: pd.DataFrame, bank, ids) -> pd.DataFrame:
    d = pd.DataFrame({"病例": pc["pmcid"], "文章": pc["source_pmcid"],
                      "组": pc["group"].map({"earlier 1,023 cases": "之前跑过", "new cases": "新病例"}),
                      "数据来源": pc["来源"], "难度": pc["difficulty"]})
    book = run / "reports" / f"{run.name}.xlsx"
    if book.is_file():
        t = pd.read_excel(book, sheet_name="逐例").set_index("pmcid")
        for src, dst in (("标准答案（评分用）", "标准答案（评分用）"), ("模型的最终回答", "模型的最终回答")):
            if src in t:
                d[dst] = pc["pmcid"].map(t[src]).to_numpy()
    d["结局"] = pc["outcome_kind"].to_numpy()
    d["给出诊断"] = pc["is_dx"].astype(int).to_numpy()
    d["Acc"] = pc["acc"].astype(int).to_numpy()
    d["Strict"] = pc["strict"].astype(int).to_numpy()
    if bank is not None:
        d["bank 同一文章 Acc"] = pc["source_pmcid"].map(bank.set_index("pmcid")["acc"]).to_numpy()
        d["本次与 bank 对比"] = [("" if pd.isna(y) else "都对" if x and y == 1 else "只有本次对" if x else "只有 bank 对" if y == 1 else "都错")
                             for x, y in zip(d["Acc"], d["bank 同一文章 Acc"])]
    for src, dst in (("asks", "问诊数"), ("workup_turns", "workup 回合"), ("orders", "开单回合"), ("pe", "体检回合"),
                     ("consults", "consult"), ("searches", "search"), ("invalid_turns", "丢失回合")):
        if src in pc:
            d[dst] = pc[src].to_numpy()
    met = {}
    traj = run / S.ARM / "pass0" / "clean" / "trajectories.jsonl"
    if traj.is_file():
        with traj.open(encoding="utf-8") as f:                       # the file object: never splitlines (U+2028)
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                m = rec.get("metrics") or {}
                met[(rec.get("meta") or {}).get("pmcid")] = (m.get("decision_skips"), m.get("strict_prompts"), m.get("strict_prompt_from"))
        for i, name in enumerate(("decision model 答 Skip 次数", "strict prompt 次数", "首次 strict 的 workup 回合")):
            d[name] = [met.get(p, (None, None, None))[i] for p in pc["pmcid"]]
    mon = run / "reports" / "monitor" / "episodes.csv"
    if mon.is_file():
        e = pd.read_csv(mon).drop_duplicates("case").set_index("case")
        for src, dst in (("tests_ordered", "执行的 test 类别数"), ("tests_available", "test 有结果"), ("tests_unavailable", "test not available"),
                         ("exams_ordered", "执行的体检系统数"), ("exams_available", "体检有结果"), ("exams_unavailable", "体检 not available"),
                         ("test_record_coverage_pct", "拿到的 test 记录 %"), ("facts_obtained_pct", "问诊拿到的 fact %"),
                         ("workup_words_mean", "workup 回答平均词数")):
            if src in e:
                d[dst] = pc["pmcid"].map(e[src]).to_numpy()
    return d.sort_values(["组", "病例"]).reset_index(drop=True)


def four_way(cases: pd.DataFrame):
    """Per patient: this run right or wrong, beside the bank's result on that patient's article."""
    if "本次与 bank 对比" not in cases:
        return None
    kinds = ["都对", "只有本次对", "只有 bank 对", "都错"]
    c = cases[cases["本次与 bank 对比"] != ""]
    t = c.groupby(["组", "数据来源", "本次与 bank 对比"]).size().unstack(fill_value=0).reindex(columns=kinds, fill_value=0)
    t.loc[("全部", "全部"), :] = c["本次与 bank 对比"].value_counts().reindex(kinds, fill_value=0)
    t = t.astype(int)
    t.insert(0, "病人数", t.sum(axis=1))
    t["本次判对的病人数"] = t["都对"] + t["只有本次对"]
    t["bank 在这些病人的文章上判对的次数"] = t["都对"] + t["只有 bank 对"]
    t["本次多对的病人数（只有本次对 − 只有 bank 对）"] = t["只有本次对"] - t["只有 bank 对"]
    return t.reset_index()


def strict_sheets(run: Path):
    a = b = None
    chk = run / "reports" / "strict_check.txt"
    if chk.is_file():
        rows, on = [], False
        with chk.open(encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if line.startswith("all shards added up"):
                    on = True
                    continue
                m = re.match(r"^ {3}(.+?)\s{2,}(\d+)$", line) if on else None
                if m:
                    k = m.group(1).strip()
                    rows.append({"项目": CHECK_ZH.get(k, k), "原文（check_strict.py）": k, "数量": int(m.group(2))})
                    continue
                m = re.match(r"^ {3}(\S.*?)\s+answers\s+(\d+)\s+decision model asked\s+(\d+)$", line)
                if m:
                    rows.append({"项目": f"医生回答的 action = {m.group(1)}", "原文（check_strict.py）": "answers / decision model asked",
                                 "数量": int(m.group(2)), "其中 decision model 被调用": int(m.group(3))})
        a = pd.DataFrame(rows) if rows else None
    ans = run / "reports" / "strict_answers.json"
    if ans.is_file():
        j = json.loads(ans.read_text(encoding="utf-8"))
        rows = []
        for k, v in j.items():
            r = {"组": GROUP_ZH.get(k, k), "回答数": v["answers"], "整段回答平均词数": v["words_mean"], "中位数": v["words_median"],
                 "90 分位": v["words_p90"], "reasoning 平均词数": v["reasoning_words_mean"], "reasoning 中位数": v["reasoning_words_median"]}
            r.update({f"选 {x} %": y for x, y in v["action_share_pct"].items()})
            rows.append(r)
        b = pd.DataFrame(rows)
    return a, b


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    run = a.run.resolve()
    out = a.out or run / "reports" / "results_zh.xlsx"
    pc, bank, table, ids = S.build(run)
    n_new = len(ids) - S.N_EARLIER
    g_zh = {"earlier 1,023 cases": f"之前跑过的 {S.N_EARLIER:,} 例", "new cases": f"新病例 {n_new:,} 例", "all scored": f"全部 {len(ids):,} 例"}
    summary = table.assign(group=table["group"].map(g_zh), row=table["row"].map(ROW_ZH)).rename(columns=COL_ZH)
    pc["来源"] = pc["pmcid"].map(sources(run))
    cases = per_case(run, pc, bank, ids)
    chk, ans = strict_sheets(run)
    src = by_source(pc, bank)
    print(src.to_string(index=False))
    with pd.ExcelWriter(out) as xw:
        summary.to_excel(xw, sheet_name="汇总", index=False)
        src.to_excel(xw, sheet_name="按数据来源", index=False)
        fw = four_way(cases)
        if fw is not None:
            print(fw.to_string(index=False))
            fw.to_excel(xw, sheet_name="四种情况（按病人）", index=False)
        tiers(pc, bank, ids).to_excel(xw, sheet_name="按难度", index=False)
        cases.to_excel(xw, sheet_name="逐例", index=False)
        if chk is not None:
            chk.to_excel(xw, sheet_name="strict 与 decision model", index=False)
        if ans is not None:
            ans.to_excel(xw, sheet_name="strict 模式的回答", index=False)
        pd.DataFrame(LABELS, columns=["标签", "含义"]).to_excel(xw, sheet_name="标签说明", index=False)
        for ws in xw.book.worksheets:                                  # readable widths; nothing else is styled
            for col in ws.columns:
                width = max((len(str(c.value)) for c in col[:60] if c.value is not None), default=8)
                ws.column_dimensions[col[0].column_letter].width = min(60, max(10, int(width * 1.6)))
            ws.freeze_panes = "A2"
    print(f"{len(cases)} cases, sheets: 汇总, 按数据来源, 按难度, 逐例" + (", strict 与 decision model" if chk is not None else "")
          + (", strict 模式的回答" if ans is not None else "") + ", 标签说明")
    print("written:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
