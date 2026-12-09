#!/usr/bin/env python
"""prompt_compare.py NEW [OLD] [--xlsx FILE] -- one run against another ON THE SAME CASES (two prompts, one environment).

    python scripts/prompt_compare.py first_later_100                 # against the 1,023-case pass, on the 100 cases
    python scripts/prompt_compare.py first_later_100 testset_1023 --xlsx runs/first_later_100/reports/compare.xlsx

NEW and OLD are folders under runs/ made by testset_run.sh (default OLD: testset_1023, the pass of 2026-12-04 with
the one-text prompt `used_4c878e69` and at most 2 categories per order). Only cases finished in BOTH runs are
compared. Reads, per run:
  <run>/reports/monitor/{episodes,turns,invalid_actions}.csv   scripts/monitor.py (written here if missing)
  <run>/_snap/<arm>/per_case_v2.parquet                        scripts/testset_score.sh (accuracy; skipped if missing)
Nothing is judged or called here. The cases are frozen test cases: a prompt chosen by these numbers is tuned on the
test set.
"""
from __future__ import annotations

import argparse
import collections
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
ARM = "trustmed-rl-qwen3-vl-8b-nocheck-search"
MEANS = [  # column of episodes.csv, label, Chinese label
    ("workup_turns", "workup turns", "检查阶段轮数"),
    ("order_turns", "order_tests turns", "开检查的轮数"),
    ("tests_named", "test categories named", "写出的检查类别"),
    ("tests_ordered", "test categories run", "实际执行的检查类别"),
    ("tests_available", "  with a result", "  有结果"),
    ("tests_unavailable", "  Not available in record", "  病历里没有"),
    ("exam_turns", "physical_examination turns", "体格检查的轮数"),
    ("exams_ordered", "body systems examined", "检查的身体系统"),
    ("exams_available", "  with a finding", "  有记录"),
    ("exams_unavailable", "  Not available in record", "  病历里没有"),
    ("unavailable_records", "Not available, tests + exams", "没有结果（检查+体检）"),
    ("searches", "searches", "检索次数"),
    ("consults", "specialist consults", "会诊次数"),
    ("results_unread", "returned studies never read", "返回但未读的影像"),
    ("invalid_actions", "refused answers (invalid actions)", "被拒绝的回答"),
    ("lost_turns", "lost turns", "作废的轮"),
    ("items_dropped", "items dropped from a list", "列表中被去掉的项"),
    ("tests_dropped_not_on_menu", "  test names not in the catalogue", "  目录里没有的检查名"),
    ("test_coverage_pct", "test categories of the record obtained, %", "病历中检查类别的获取率 %"),
    ("exam_coverage_pct", "body systems of the record obtained, %", "病历中体检系统的获取率 %"),
    ("test_record_coverage_pct", "test records obtained, %", "检查记录获取率 %"),
    ("facts_obtained_pct", "interview facts obtained, %", "问诊获得的事实 %"),
    ("workup_words_mean", "words per workup answer", "检查阶段每次回答词数"),
]


def monitor_dir(ts: str) -> Path:
    out = HERE / "runs" / ts / "reports" / "monitor"
    run = HERE / "runs" / ts / ARM / "pass0" / "clean"
    traj = run / "trajectories.jsonl"
    if not traj.is_file():
        raise SystemExit(f"no episodes on file: {traj}")
    stale = not (out / "episodes.csv").is_file() or (out / "episodes.csv").stat().st_mtime < traj.stat().st_mtime
    if stale:
        subprocess.run([sys.executable, "-B", str(HERE / "scripts" / "monitor.py"), str(run), "--out", str(out)],
                       check=True, stdout=subprocess.DEVNULL)
    return out


def load(ts: str) -> dict:
    mon = monitor_dir(ts)
    ep = pd.read_csv(mon / "episodes.csv", encoding="utf-8-sig").drop_duplicates("case").set_index("case")
    staged = {}                                    # the environment's own stage counters (not in episodes.csv)
    with (HERE / "runs" / ts / ARM / "pass0" / "clean" / "trajectories.jsonl").open(encoding="utf-8") as f:
        for row in f:
            if row.strip():
                rec = json.loads(row)
                staged.setdefault(rec["meta"]["pmcid"], {k: rec.get("metrics", {}).get(k) or 0 for k in
                                                         ("later_stages_on_record", "later_stages_released", "course_events_reported")})
    ep = ep.join(pd.DataFrame.from_dict(staged, orient="index"))
    turns = pd.read_csv(mon / "turns.csv", encoding="utf-8-sig")
    bad = pd.read_csv(mon / "invalid_actions.csv", encoding="utf-8-sig")
    pc_file = HERE / "runs" / ts / "_snap" / ARM / "per_case_v2.parquet"
    pc = None
    if pc_file.is_file():
        pc = pd.read_parquet(pc_file)
        pc = pc[pc["segment"] == "clean"].drop_duplicates("pmcid").set_index("pmcid")
        pc = pd.DataFrame({"acc": pc["dx_acc_lenient_vote"].fillna(0.0), "strict": pc["dx_acc_strict_vote"].fillna(0.0),
                           "dx": pc["is_dx"].astype(float)})
    return {"ts": ts, "ep": ep, "turns": turns, "bad": bad, "pc": pc}


def first_actions(turns: pd.DataFrame, cases) -> pd.DataFrame:
    w = turns[(turns["phase"] == "workup") & turns["case"].isin(cases)].sort_values(["case", "turn"])
    return w.groupby("case", sort=False).first()


def off_menu_names(bad: pd.DataFrame, cases) -> collections.Counter:
    names = collections.Counter()
    b = bad[bad["case"].isin(cases) & (bad["phase"] == "workup")]
    for _, r in b[(b["kind"] == "item_dropped") & (b["type"] == "not_on_menu")].iterrows():
        names[str(r["detail"]).strip()] += 1
    return names


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("new")
    ap.add_argument("old", nargs="?", default="testset_1023")
    ap.add_argument("--xlsx", type=Path)
    ap.add_argument("--gate", action="store_true",
                    help="exit 0 when NEW is not below OLD in Acc on the same cases and at least 95 in 100 of the cases "
                         "NEW was to run are scored; 3 when not; 4 when one of the two runs is not scored")
    ap.add_argument("--expect", type=int, default=0, help="--gate: how many cases NEW was to run")
    a = ap.parse_args()
    verdict = 4
    new, old = load(a.new), load(a.old)
    cases = [c for c in new["ep"].index if c in old["ep"].index]
    n = len(cases)
    print(f"{a.new} against {a.old}: {n} cases finished in both ({len(new['ep'])} in {a.new}, {len(old['ep'])} in {a.old})")
    print("frozen test cases: a prompt chosen by these numbers is tuned on the test set\n")
    N, O = new["ep"].loc[cases], old["ep"].loc[cases]
    rows = []

    def line(label, zh, o, v, unit=""):
        rows.append({"指标": zh, "metric": label.strip(), f"旧 prompt ({a.old})": o, f"新 prompt ({a.new})": v,
                     "差 (新 - 旧)": None if o is None or v is None else round(v - o, 2)})
        fo = "     -" if o is None else f"{o:6.2f}"
        fv = "     -" if v is None else f"{v:6.2f}"
        d = "" if o is None or v is None else f"{v - o:+7.2f}"
        print(f"  {label:44s} {fo} {fv} {d} {unit}")

    print(f"  {'per episode (mean)':44s} {'old':>6s} {'new':>6s} {'new-old':>7s}")
    if new["pc"] is not None and old["pc"] is not None:
        both = [c for c in cases if c in new["pc"].index and c in old["pc"].index]
        pn, po = new["pc"].loc[both], old["pc"].loc[both]
        for col, label, zh in (("acc", "Acc, %", "Acc（准确率）%"), ("strict", "Acc strict, %", "Strict %"), ("dx", "Dx (committed a diagnosis), %", "给出诊断 %")):
            line(f"{label} (n={len(both)})", zh, 100 * po[col].mean(), 100 * pn[col].mean())
        rr = int(((po.acc == 1) & (pn.acc == 1)).sum()); ro = int(((po.acc == 1) & (pn.acc == 0)).sum())
        rn = int(((po.acc == 0) & (pn.acc == 1)).sum()); ww = int(((po.acc == 0) & (pn.acc == 0)).sum())
        d = (pn.acc - po.acc).to_numpy()
        boot = np.random.default_rng(20260814).choice(d, size=(4000, len(d)), replace=True).mean(axis=1) if len(d) else np.array([0.0])
        lo, hi = np.percentile(100 * boot, [2.5, 97.5])
        verdict = 0 if pn.acc.mean() >= po.acc.mean() and len(both) >= 0.95 * a.expect else 3
        print(f"    Acc case by case: both right {rr}, old only {ro}, new only {rn}, both wrong {ww}; "
              f"difference {100 * d.mean():+.1f} points, 95% CI [{lo:.1f}, {hi:.1f}]")
        rows.append({"指标": "逐例对比 Acc", "metric": "case by case", f"旧 prompt ({a.old})": f"只有旧对 {ro}",
                     f"新 prompt ({a.new})": f"只有新对 {rn}", "差 (新 - 旧)": f"都对 {rr} / 都错 {ww}; CI [{lo:.1f}, {hi:.1f}]"})
    else:
        print("  (accuracy: not scored yet in one of the runs)")
    for col, label, zh in MEANS:
        if col in N.columns and col in O.columns:
            line(label, zh, float(O[col].mean()), float(N[col].mean()))
    for key, label, zh in (("later_stages_on_record", "later results on record (after the first)", "病历中的后续结果（阶段）"),
                           ("later_stages_released", "  of them read", "  其中被读到"),
                           ("course_events_reported", "procedures / treatments reported to the doctor", "告知医生的操作/治疗")):
        if key in N.columns and key in O.columns:
            line(label, zh, float(O[key].mean()), float(N[key].mean()))
    for label, zh, num, den in (("share of ordered test categories Not available, %", "已执行检查中没有结果的比例 %", "tests_unavailable", "tests_ordered"),
                                ("share of examined systems Not available, %", "已做体检中没有记录的比例 %", "exams_unavailable", "exams_ordered")):
        line(label, zh, 100 * O[num].sum() / max(1, O[den].sum()), 100 * N[num].sum() / max(1, N[den].sum()))
    for label, zh, f in (("episodes with no examination, %", "没有做体检的病例 %", lambda E: 100 * (E["exams_ordered"] == 0).mean()),
                         ("episodes with no test result, %", "没有任何检查结果的病例 %", lambda E: 100 * (E["tests_available"] == 0).mean()),
                         ("episodes that used all 20 workup turns, %", "用满20轮的病例 %", lambda E: 100 * (E["workup_turns"] >= 20).mean())):
        line(label, zh, float(f(O)), float(f(N)))

    fo, fn = first_actions(old["turns"], cases), first_actions(new["turns"], cases)
    print("\n  first workup action, % of cases")
    firsts = []
    for verb in sorted(set(fo["verb"].fillna("invalid")) | set(fn["verb"].fillna("invalid"))):
        o = 100 * (fo["verb"].fillna("invalid") == verb).mean(); v = 100 * (fn["verb"].fillna("invalid") == verb).mean()
        print(f"    {verb:30s} {o:6.1f} {v:6.1f}")
        firsts.append({"第一步动作": verb, f"旧 prompt ({a.old}) %": round(o, 1), f"新 prompt ({a.new}) %": round(v, 1)})
    pe = fn[fn["verb"] == "physical_examination"]["action"].fillna("").str.lower()
    if len(pe):
        print(f"    of the {len(pe)} new first examinations: name vital signs {100 * pe.str.contains('vital signs').mean():.0f}%, "
              f"general {100 * pe.str.contains('general').mean():.0f}%")

    def kinds(R):
        b = R["bad"]
        return collections.Counter(b[b["case"].isin(cases) & (b["kind"] == "refused_answer")]["type"])
    ko, kn = kinds(old), kinds(new)
    print("\n  refused answers by type (times)")
    invalid = []
    for t in sorted(set(ko) | set(kn), key=lambda t: -(ko[t] + kn[t])):
        print(f"    {t:30s} {ko[t]:6d} {kn[t]:6d}")
        invalid.append({"被拒绝的类型": t, f"旧 prompt ({a.old})": ko[t], f"新 prompt ({a.new})": kn[t]})
    mo, mn = off_menu_names(old["bad"], cases), off_menu_names(new["bad"], cases)
    print("\n  names in an order that the catalogue does not hold (item dropped), times")
    names = []
    for t in sorted(set(mo) | set(mn), key=lambda t: -(mn[t] * 1000 + mo[t]))[:25]:
        print(f"    {t[:44]:44s} {mo[t]:6d} {mn[t]:6d}")
        names.append({"目录里没有的名字": t, f"旧 prompt ({a.old})": mo[t], f"新 prompt ({a.new})": mn[t]})

    if a.xlsx:
        keep = ["final_answer", "workup_turns", "order_turns", "tests_ordered", "tests_available", "tests_unavailable",
                "exams_ordered", "exams_available", "searches", "consults", "invalid_actions"]
        zh = {"final_answer": "模型诊断", "workup_turns": "检查轮数", "order_turns": "开检查轮数", "tests_ordered": "执行类别",
              "tests_available": "有结果", "tests_unavailable": "没有结果", "exams_ordered": "体检系统", "exams_available": "体检有记录",
              "searches": "检索", "consults": "会诊", "invalid_actions": "被拒绝的回答"}
        per = pd.DataFrame(index=cases)
        per.index.name = "病例"
        split = HERE / "runs" / a.new / "data" / "score_split.parquet"
        if split.is_file():
            s = pd.read_parquet(split).set_index("pmcid")
            per["标准答案 (orpha_name)"] = s.loc[cases, "orpha_name"].values
            per["难度"] = s.loc[cases, "difficulty"].values
        for tag, R, E in (("旧", old, O), ("新", new, N)):
            if R["pc"] is not None:
                per[f"{tag}: Acc"] = [R["pc"]["acc"].get(c, np.nan) for c in cases]
            for col in keep:
                per[f"{tag}: {zh[col]}"] = E[col].values
        a.xlsx.parent.mkdir(parents=True, exist_ok=True)
        with pd.ExcelWriter(a.xlsx) as xl:
            pd.DataFrame(rows).to_excel(xl, sheet_name="汇总", index=False)
            pd.DataFrame(firsts).to_excel(xl, sheet_name="第一步动作", index=False)
            pd.DataFrame(invalid).to_excel(xl, sheet_name="被拒绝的回答", index=False)
            pd.DataFrame(names).to_excel(xl, sheet_name="目录里没有的名字", index=False)
            per.to_excel(xl, sheet_name="逐例")
        print(f"\nxlsx: {a.xlsx}")
    if a.gate:
        word = {0: "good", 3: "NOT good", 4: "not scored"}[verdict]
        print(f"\nGATE: {word} (good = Acc of {a.new} not below Acc of {a.old} on the same cases, "
              f"and at least 95 in 100 of the {a.expect} cases scored)")
        return verdict
    return 0


if __name__ == "__main__":
    sys.exit(main())
