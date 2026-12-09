"""OOD 论文表 —— LaTeX / Markdown / CSV，和主流程 `make_tables.py` 同款格式。

    python ood/make_tables_ood.py                          # 所有跑过的 arm，protocol v2-41mini
    python ood/make_tables_ood.py --arms qwen3-vl-8b-instruct --protocol v2-primary

`--protocol`（baselines/common.PROTOCOLS）决定读哪组字段：轨迹里的
`fused_t_reward<sfx>` 与主表的 `scores<sfx>.json`。一张表只能有一个 protocol。

产出 runs_ood/tables/<name>.{tex,md,csv}：

  table_ood_main        每个 arm × 每个数据集：fused [95% CI]、pass@0.85、
                        dx-rate、条件准确率、行为列、n、passes
  table_ood_vs_indist   同一个 arm 在主数据集(solvable) / MedQA / NEJM 上并排，
                        这是"我们的方法迁移得如何"那张图的数据
  captions.json         每张表的说明文字，含必须写明的口径
  provenance.json       每个数字 -> 它来自哪个 trajectories.jsonl

口径（和主表 scores.json 完全一致，不然两张表不能并排看）：
  * 分母是全部 episode，弃权的 fused 计 0 —— 不是只在 dx 上取均值；
  * 置信区间是**按病例聚类**的 bootstrap（`paired_stats.case_ci`），不是按
    episode —— 同一病例的 3 个 pass 不是独立样本；
  * 主数据集只取 solvable（剔除 375 例 difficulty==unsolvable）；OOD 两个语料
    每一例都是 solvable，不需要剔除。

不做的事：不出星号。显著性检验要跨 arm 配对，而 OOD 现在只有 base 一行；等
SFT 那几行跑完再加 `--reference` 才有意义。宁可没有星号，也不要一个没做检验
却看起来像做过的表。
"""

from __future__ import annotations

import argparse, csv, io, json, sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
ROOT = CODE.parent
BASE = ROOT.parent
for p in (str(CODE), str(CODE / "baselines"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import paired_stats as S      # noqa: E402  主流程同一个 bootstrap
import common as C            # noqa: E402  baselines/common.py: PROTOCOLS

N_BOOT, BOOT_SEED = 10000, 20260814
DEFAULT_PROTOCOL = "v2-41mini"


class Table:
    def __init__(self, name: str, columns: list[str]):
        self.name, self.columns, self.rows = name, columns, []
        self.provenance: dict[str, dict] = {}

    def add(self, key: str, cells: dict[str, tuple[str, str | None]]):
        self.rows.append((key, {c: cells.get(c, ("", None))[0] for c in self.columns}))
        for c, (_t, prov) in cells.items():
            if prov:
                self.provenance[f"{key}/{c}"] = prov

    def to_markdown(self) -> str:
        out = ["| " + " | ".join(self.columns) + " |",
               "|" + "|".join("---" for _ in self.columns) + "|"]
        for _, r in self.rows:
            out.append("| " + " | ".join(r[c] for c in self.columns) + " |")
        return "\n".join(out) + "\n"

    def to_csv(self) -> str:
        buf = io.StringIO(); w = csv.writer(buf, lineterminator="\n")
        w.writerow(self.columns)
        for _, r in self.rows:
            w.writerow([r[c] for c in self.columns])
        return buf.getvalue()

    def to_tex(self, caption: str, label: str) -> str:
        esc = lambda s: (str(s).replace("\\", r"\textbackslash{}").replace("&", r"\&")
                         .replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")
                         .replace("|", r"\textbar{}"))
        align = "l" + "r" * (len(self.columns) - 1)
        L = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\begin{tabular}{" + align + "}", r"\toprule",
             " & ".join(esc(c) for c in self.columns) + r" \\", r"\midrule"]
        for _, r in self.rows:
            L.append(" & ".join(esc(r[c]) for c in self.columns) + r" \\")
        L += [r"\bottomrule", r"\end{tabular}",
              r"\caption{" + esc(caption) + "}", r"\label{tab:" + label + "}",
              r"\end{table}", ""]
        return "\n".join(L)


def episodes_df(files: list[Path], keep: set[str] | None = None,
                sfx: str = "") -> pd.DataFrame:
    rows = []
    for i, f in enumerate(files):
        for line in f.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            pm = r["meta"]["pmcid"]
            if keep and pm not in keep:
                continue
            m = r["metrics"]
            kind = str(m.get("outcome_kind") or "")
            v = m.get(f"fused_t_reward{sfx}")
            # score_arm's per-episode `score`: a judged dx = its fused t_reward, a
            # non-dx outcome = 0, an unjudged dx = NaN (metric() drops it)
            fused = (float(v) if v is not None else float("nan")) if kind == "dx" else 0.0
            by = m.get("actions_by_verb") or {}
            rows.append(dict(
                pmcid=pm, **{"pass": i},
                fused=fused, p85=(1.0 if fused >= 0.85 else 0.0) if fused == fused else float("nan"),
                dx=1.0 if kind == "dx" else 0.0,
                turns=m.get("asks_used", 0) + m.get("workup_turns", 0),
                orders=by.get("order_tests", 0) + by.get("physical_examination", 0),
                search=1.0 if by.get("search", 0) else 0.0,
                invalid=m.get("invalid_turns", 0),
                recall=m.get("fact_recall", 0.0),
                # the case's picture reached the doctor; NaN on a case without
                # one (metric() drops it, so MedQA / MTMedDialog print "—")
                figure=((1.0 if (m.get("assets_injected") or 0) > 0 else 0.0)
                        if (m.get("records_expected") or 0) > 0 else float("nan"))))
    return pd.DataFrame(rows)


def metric(df: pd.DataFrame, col: str) -> dict | None:
    """逐病例取均值 -> 聚类 bootstrap。和 score_arm.metric 同实现。"""
    if df is None or df.empty or col not in df.columns:
        return None
    sub = df[["pmcid", "pass", col]].dropna(subset=[col])
    if sub.empty:
        return None
    cm = sub.groupby("pmcid")[col].mean()
    ci = S.case_ci(cm.to_numpy(dtype=float), n_boot=N_BOOT, seed=BOOT_SEED)
    if ci is None:
        return None
    pp = sub.groupby("pass")[col].mean()
    out = {"mean": round(ci["mean"], 4), "ci_lo": round(ci["ci_lo"], 4),
           "ci_hi": round(ci["ci_hi"], 4), "n_cases": int(ci["n_cases"]),
           "n_episodes": int(len(sub)),
           "per_pass": {int(p): round(float(v), 4) for p, v in pp.items()}}
    if len(pp) >= 2:
        out["pass_std"] = round(float(pp.std(ddof=0)), 4)
    return out


def ci_pct(m, digits=1):
    if not m:
        return "—"
    return f"{m['mean']*100:.{digits}f} [{m['ci_lo']*100:.{digits}f}, {m['ci_hi']*100:.{digits}f}]"


def pct(m, digits=1):
    return "—" if not m else f"{m['mean']*100:.{digits}f}"


def num(m, digits=1):
    return "—" if not m else f"{m['mean']:.{digits}f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs-ood", type=Path, default=BASE / "runs_ood")
    ap.add_argument("--runs", type=Path, default=BASE / "runs")
    ap.add_argument("--arms", default=None, help="逗号分隔；默认所有跑过的")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--protocol", choices=tuple(C.PROTOCOLS), default=DEFAULT_PROTOCOL,
                   help="judging protocol every row was scored under (fields suffix)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    proto = C.protocol(a.protocol)
    sfx = proto["suffix"]

    arms = ([x.strip() for x in a.arms.split(",")] if a.arms else
            sorted({p.parent.name for ds in ("medqa", "nejm", "mtmeddialog")
                    for p in (a.runs_ood / ds).glob("*/pass0")} ))
    if not arms:
        print("runs_ood 下没有找到任何 arm", file=sys.stderr)
        return 1

    df_split = pd.read_parquet(ROOT / "data" / "test.parquet")
    solvable = set(df_split.loc[df_split["difficulty"] != "unsolvable", "pmcid"])

    # 分母只能包含**有 gold 的病例**。gold 来自 profiles 文件：一个不在
    # profiles 里的 episode 无法被评分，把它留在分母里就等于给它记 0 分。
    # NEJM 的 19 道非诊断题已经在转换阶段从 profiles 里删掉了（转换器默认行为，
    # `--keep-all-nejm` 可还原），所以这里不需要任何专门的过滤开关 —— 数据变了，
    # 表自动跟着变。旧轨迹文件里仍然含那 19 例，正是这条规则把它们挡在外面。
    gold_ids = {}
    for ds in ("medqa", "nejm", "mtmeddialog"):
        pf = ROOT / "data" / "ood" / f"{ds}_profiles.jsonl"
        if pf.is_file():
            gold_ids[ds] = {json.loads(l)["pmcid"]
                            for l in pf.open(encoding="utf-8") if l.strip()}
            print(f"{ds}: profiles 有 gold 的病例 {len(gold_ids[ds])} 例")

    # ---- rubric 一致性闸门 -------------------------------------------------
    # OOD 和主表分别在两个时点打分。rubric 若在两者之间改过，两行就不是同一把
    # 尺子量的 —— 而这在表面上完全看不出来，数字照样并排。把它变成显式的警告，
    # 并写进 provenance 和 caption。
    rubric_warn = None
    _sj = next((a.runs / x / f"scores{sfx}.json" for x in arms
                if (a.runs / x / f"scores{sfx}.json").is_file()), None)
    _rew = CODE / "judge_adapter.py"       # the rubric text (v2 addendum) lives here
    if _sj and _rew.is_file():
        import datetime
        _ts = json.loads(_sj.read_text(encoding="utf-8")).get("generated_ts", "")
        _mt = datetime.datetime.fromtimestamp(_rew.stat().st_mtime,
                                              datetime.timezone.utc)
        try:
            _dt = datetime.datetime.fromisoformat(_ts.replace("Z", "+00:00"))
        except Exception:
            _dt = None
        if _dt and _mt > _dt:
            rubric_warn = (
                f"主表 scores{sfx}.json 生成于 {_ts}，judge_adapter.py 修改于 "
                f"{_mt.isoformat(timespec='seconds')} —— 主表那一行是旧 rubric，"
                f"OOD 各行是重打分后的新 rubric，两者不可并排比较。"
                f"要么用旧 rubric 重打 OOD，要么用新 rubric 重打主表。")
            print("\n" + "!" * 74, file=sys.stderr)
            print("RUBRIC 不一致: " + rubric_warn, file=sys.stderr)
            print("!" * 74 + "\n", file=sys.stderr)

    COLS = ["Arm", "Dataset", "Fused [95% CI]", "pass@0.85 %",
            "dx-rate %", "Fused|dx %", "pass@0.85|dx %", "Turns", "Orders",
            "Figure seen %", "Search %", "Invalid/ep", "Fact recall %", "n cases", "Passes"]
    t_main = Table("table_ood_main", COLS)
    t_cmp = Table("table_ood_vs_indist", COLS)
    prov_all, data = {}, {}

    def row(tbl, arm, label, files, keep=None):
        files = [f for f in files if f.is_file()]
        if len(files) < 1:
            return None
        d = episodes_df(files, keep, sfx)
        if d.empty:
            return None
        M = {k: metric(d, k) for k in
             ("fused", "p85", "dx", "turns", "orders", "figure", "search",
              "invalid", "recall")}
        src = str(files[0].parent.parent)
        dxr = M["dx"]["mean"] if M["dx"] else 0.0
        cells = {
            "Arm": (arm, None), "Dataset": (label, None),
            "Fused [95% CI]": (ci_pct(M["fused"]), {"src": src, "metric": "fused"}),
            "pass@0.85 %": (pct(M["p85"]), {"src": src}),
            "dx-rate %": (pct(M["dx"]), {"src": src}),
            "Fused|dx %": (f"{M['fused']['mean']/dxr*100:.1f}" if dxr else "—", {"src": src}),
            "pass@0.85|dx %": (f"{M['p85']['mean']/dxr*100:.1f}" if dxr else "—", {"src": src}),
            "Turns": (num(M["turns"]), {"src": src}),
            "Orders": (num(M["orders"]), {"src": src}),
            "Figure seen %": (pct(M["figure"]), {"src": src}),
            "Search %": (pct(M["search"]), {"src": src}),
            "Invalid/ep": (num(M["invalid"], 2), {"src": src}),
            "Fact recall %": (pct(M["recall"]), {"src": src}),
            "n cases": (str(M["fused"]["n_cases"]), None),
            "Passes": (str(len(files)), None),
        }
        tbl.add(f"{arm}/{label}", cells)
        data.setdefault(arm, {})[label] = {k: v for k, v in M.items() if v}
        prov_all.update(tbl.provenance)
        return M

    DS_LABELS = (("medqa", "AgentClinic MedQA"), ("nejm", "AgentClinic NEJM"),
                 ("mtmeddialog", "MTMedDialog (no workup surface)"))
    for arm in arms:
        for ds, lab in DS_LABELS:
            row(t_main, arm, lab,
                [a.runs_ood / ds / arm / f"pass{i}" / "trajectories.jsonl"
                 for i in range(a.passes)],
                keep=gold_ids.get(ds))
        # 对照表：主数据集 solvable 一行 + 两个 OOD
        row(t_cmp, arm, "TrustMed (solvable)",
            [a.runs / arm / f"pass{i}" / "clean" / "trajectories.jsonl"
             for i in range(a.passes)], solvable)
        for ds, lab in DS_LABELS:
            row(t_cmp, arm, lab,
                [a.runs_ood / ds / arm / f"pass{i}" / "trajectories.jsonl"
                 for i in range(a.passes)],
                keep=gold_ids.get(ds))

    caps = {
     "table_ood_main":
        "Out-of-distribution evaluation on AgentClinic MedQA (214 cases) and NEJM "
        "(101 of 120 cases; 19 excluded because the question asks for something "
        "other than a diagnosis -- a drug, a vector, a treatment, the name of a "
        "sign, an anatomical site, a laboratory test, an activity, or a risk "
        "factor -- and this environment answers only with a diagnosis. The "
        "exclusion is defined by the question stem, is shipped with the data as "
        "`answerable_as_diagnosis`, is identical for every arm, and is lifted by "
        "the converter's --keep-all-nejm), same frozen environment (conclude "
        "phase, rule_violation=noop, refusal_text=terse), integrity gate "
        "disabled (neither corpus carries corruption labels) and NO abstention "
        "action (neither corpus carries an unsolvable label). Fused score is the "
        f"ontology-floored t_reward under protocol {proto['name']} "
        f"({', '.join(proto['judges'])}, rubric {proto['rubric']}) averaged over "
        "ALL episodes, an unjudged or synthesized terminal scored 0; CIs are "
        "case-level cluster bootstrap over 3 passes. Figure seen % = share of "
        "the episodes on figure-bearing cases (every NEJM case; no MedQA or "
        "MTMedDialog case has one) in which the doctor's workup actually "
        "returned the case's picture: the environment serves a figure only when "
        "the study it hangs off is ordered, so an arm that never orders it is "
        "scored on the text alone.",
     "table_ood_vs_indist":
        "The same arm on the in-distribution solvable split (2,125 cases, 375 "
        "unsolvable-by-design cases excluded) and on the two out-of-distribution "
        "corpora. Identical metric definitions and identical bootstrap. NEJM's "
        "lower scores are partly a property of the corpus: 62 of its 120 cases "
        "carry no physical-examination findings at all (0.5 records/case vs 7.9 "
        "for MedQA), so the examination action returns nothing on most cases.",
    }

    out = a.out or a.runs_ood / "tables"
    out.mkdir(parents=True, exist_ok=True)
    if rubric_warn:
        caps["table_ood_vs_indist"] += (
            " WARNING -- the in-distribution row and the OOD rows were scored "
            "under different rubric versions and are NOT directly comparable; "
            "see provenance.json.")
    for t in (t_main, t_cmp):
        (out / f"{t.name}.md").write_text(t.to_markdown(), encoding="utf-8")
        (out / f"{t.name}.csv").write_text(t.to_csv(), encoding="utf-8")
        (out / f"{t.name}.tex").write_text(
            t.to_tex(caps[t.name], t.name.replace("_", "-")), encoding="utf-8")
        print(f"\n### {t.name}\n")
        print(t.to_markdown())
    (out / "captions.json").write_text(json.dumps(caps, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    (out / "provenance.json").write_text(
        json.dumps({"protocol": proto["name"], "judges": list(proto["judges"]),
                    "rubric": proto["rubric"], "fields_suffix": sfx,
                    "n_boot": N_BOOT, "boot_seed": BOOT_SEED,
                    "rubric_mismatch_warning": rubric_warn,
                    "cells": prov_all}, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(data, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    print(f"-> {out}/  (md, csv, tex, captions.json, provenance.json, metrics.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
