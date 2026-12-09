"""skip_probabilities.py RUN [--arm ARM] [--xlsx FILE] -- the calibrated probability of EVERY option of the decision
model, for each answer of the doctor that the model answered with Skip while the doctor's own list held a result.

Amber 2026-12-06 18:25 EST: "我想要看到的是decision model skip的时候且医生开单里至少一个有结果的时候每一个选项的
calibrated probability".

THE ROWS are those of doctor_hit_orders.py (sheet "2 其中 decision model Skip"): an answer of the doctor with an
order or an examination, its own list holds at least one name with a result, the decision model answered Skip.

THE NUMBERS. order_entry.jsonl of a run keeps the five highest scores only. Here the decision model
(archived_medium_guard.pt, on this PC's CPU, no API) is run again on the very state of each answer — the opening
statement, the turns of the episode before that answer (trajectories.jsonl), the doctor's reasoning of that answer
(dialogue.jsonl) — through the code of the run (decision.Chooser.state, then what GuardOrderAgent.choose does):
    calibrated probability   RefinedOrderAgent.probabilities: sigmoid(slope * margin + intercept), the affine
                             calibration of the checkpoint; one number per option (82 test categories + 21
                             examination systems), whatever was ordered before
    已开过 (on the ledger)    the option was accepted by the environment in an earlier turn: the guard sets its
                             probability to 0 before the threshold is applied (ledger_mask)
    Skip                     no option that is not on the ledger reaches its threshold
Every row of order_entry.jsonl is recomputed first and compared with what the run logged (five highest, Skip, the
selected scores, the sizes of the state): the table is written only from a model that reproduces the log.
The cases are frozen test cases: listing only, nothing is tuned on it.
"""
from __future__ import annotations

import argparse
import collections
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
for _p in (HERE, HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import doctor_hit_orders as DH    # noqa: E402  (build: the rows, and what they were made from)
import selection_compare as SC    # noqa: E402
import skipped_tests as K         # noqa: E402  (pct)
import testset_table as T         # noqa: E402

TAGS = re.compile(r"</?(?:think|thinking|reasoning)>", re.I)        # nogate_run.TAGS
PROB, LEDGER = "calibrated probability", "之前已开过（guard 屏蔽，按 0 算）"
SHEETS = ("说明与汇总", "1 医生开的每一项", "2 每个选项（一行一次回答）", "3 每个选项（一行一个选项）")
YES, NO = "是", ""
HELD, GOT, TRIED = "有结果（还没拿完）", "之前已拿完", "之前开过，没有记录"      # sheet 3: what the case holds under an option


def reasoning_of(S, raw: str) -> str:
    """The doctor's reasoning of an answer, as nogate_run.decide hands it to the decision model."""
    m = S.ACTION_RE.search(raw or "")
    think = S.THINK_RE.search(raw or "")
    return think.group(1).strip() if think else TAGS.sub("", (raw or "")[:m.start() if m else None]).strip()


def close(a: dict, b: dict, tol: float = 2e-4) -> bool:
    return set(a) == set(b) and all(abs(float(a[k]) - float(b[k])) <= tol for k in a)


def chooser_of_the_run(decision, said: dict, argv: list[str]):
    """decision.Chooser as the run had it, and a word on which form that is.

    Since the afternoon of 2026-12-06 decision.Chooser hands the model the hospital's clinical catalogue
    (clinical_catalog.use_clinical_catalog: new tool vectors from the category descriptions and every L3 name); a run
    made with it says so in launcher.json (decision_model.catalog_sha256). A run made before that — every run up to
    runs/sp_consult_82_adaptive_200 — served the checkpoint with its own tool list and vectors, which gives other
    probabilities: for such a run the same object is built here without the catalogue (experiment.py calls this
    form --checkpoint-catalog)."""
    path = Path(said["checkpoint"])
    if said.get("catalog_sha256"):
        ch = decision.Chooser(path, descriptions_only="--category-descriptions-only" in argv)
        if ch.catalog_sha256 != said["catalog_sha256"]:
            sys.exit("skip_probabilities: the clinical catalogue is not the one of the run "
                     f"({ch.catalog_sha256[:12]} now, {said['catalog_sha256'][:12]} then)")
        return ch, "the hospital's clinical catalogue, as in the run"
    import hashlib
    import threading
    if str(decision.ORDER_SETS) not in sys.path:
        sys.path.append(str(decision.ORDER_SETS))
    import torch
    import context_inputs
    from experiment import OrderSetAgent
    torch.set_num_threads(2)
    ch = object.__new__(decision.Chooser)
    ch.checkpoint, ch.catalog = path, None
    ch.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    ch.agent = OrderSetAgent(path, "cpu")                   # the checkpoint's own menu and tool vectors
    ch.policy = ch.agent.tool_policy
    ch.scorer = getattr(ch.policy, "intent", ch.policy)
    ch.guarded = ch.scorer is not ch.policy
    holder = getattr(ch.scorer, "context", None) or getattr(getattr(ch.scorer, "encoder", None), "clinical", None)
    cfg = ch.scorer.cfg
    ch.cut, ch.actions = float(cfg["threshold"]), list(cfg["actions"])
    ch.tests = [x for x in ch.actions if not x.startswith(decision.PE)]
    ch.exams = [x[len(decision.PE):] for x in ch.actions if x.startswith(decision.PE)]
    ch._by_lower = {x.lower(): x for x in ch.actions}
    ch._snapshots, ch._clinical, ch._lock = context_inputs.snapshots, holder.clean, threading.Lock()
    return ch, "the checkpoint's own tool list (no clinical catalogue), as in the run"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--arm", default=T.ARM)
    ap.add_argument("--xlsx", type=Path)
    ap.add_argument("--show", nargs=3, metavar=("PMCID", "TURN", "ANSWER"), help="print one answer whole")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    B = DH.build(a.run, a.arm)
    S, traj, launcher = B["rd"].S, B["traj"], B["launcher"]
    said = launcher.get("decision_model") or {}

    import decision
    ch, form = chooser_of_the_run(decision, said, launcher["argv"])
    same_model = {"sha256": ch.sha256 == said.get("sha256"), "threshold": ch.cut == said.get("threshold"),
                  "tools": len(ch.actions) == said.get("tools")}
    print(f"decision model: {Path(said['checkpoint']).name}, served with {form}; same as the run's: {same_model}")
    if not all(same_model.values()):
        sys.exit("skip_probabilities: this is not the checkpoint of the run")
    if not ch.guarded:
        sys.exit("skip_probabilities: the run's decision model has no Skip answer (not a guard model)")
    from skip_order_model import ledger_mask, serving_state
    guard, options = ch.policy, list(ch.actions)
    cuts = [float(x) for x in guard.thresholds.tolist()]
    print(f"options: {len(options)} ({len(ch.tests)} test categories, {len(ch.exams)} examination systems); "
          f"thresholds: {sorted(set(round(c, 6) for c in cuts))}")

    def probabilities(opening, turns, reasoning):
        row = ch.state(opening, turns, reasoning)
        row.pop("_stray")
        with ch._lock:
            row, guard.mapper = serving_state(row, guard.intent.catalog, guard.mapper)
            blocked = ledger_mask([row], guard.actions)[0]
            p = guard.intent.probabilities(row)
        return [float(x) for x in p.tolist()], [bool(x) for x in blocked.tolist()]

    # --- every row of order_entry.jsonl again, against the log ----------------------------------------------------
    check, bad, held = collections.Counter(), [], {}
    for e, j in B["matched"]:
        case, step = e["pmcid"], int(e["step"])
        r = B["by_turn"][(case, step)][j]
        reasoning = reasoning_of(S, r.get("doctor_raw") or r["raw"])
        before = [t for t in traj[case]["turns"] if int(t["turn"]) < step]
        opening = (traj[case].get("opening") or {}).get("answer")
        got = ch.choose(opening, before, reasoning)
        p, blocked = probabilities(opening, before, reasoning)
        open_p = {o: (0.0 if b else x) for o, x, b in zip(options, p, blocked)}
        top5 = {k: round(v, 4) for k, v in sorted(open_p.items(), key=lambda kv: -kv[1])[:5]}
        ok = {"five highest": close(got["top"], e.get("top") or {}), "Skip": got["skip"] == e.get("skip"),
              "selected scores": close(got["scores"], e.get("selected") or {}),
              "state sizes": (got["n_ledger"], got["n_history"], got["n_workup"]) ==
                             (e.get("n_ledger"), e.get("n_history"), e.get("n_workup")),
              "this script's numbers = the entry's": close(top5, got["top"])
                             and got["skip"] == (not any(v >= c for v, c in zip(open_p.values(), cuts)))}
        check["answers recomputed"] += 1
        for k, v in ok.items():
            check[f"same as the log: {k}"] += bool(v)
        if not all(ok.values()):
            bad.append((case, step, j + 1, [k for k, v in ok.items() if not v], e.get("top"), got["top"]))
        held[(case, step, j + 1)] = (p, blocked)
    print("; ".join(f"{k}: {v}" for k, v in check.items()))
    print(f"answers that do not reproduce the log: {len(bad)}")
    for x in bad[:5]:
        print("   ", x)
    if bad:
        sys.exit("skip_probabilities: the recomputed model does not reproduce the run's log; nothing written")

    # --- the Skip answers whose own list held a result -----------------------------------------------------------
    rows = sorted((r for r in B["out"] if r["decision model 的回答"] == DH.SKIP),
                  key=lambda r: (r["pmcid"], r["回合"], r["第几次回答"]))
    low = {o.lower(): o for o in options}
    per_item, wide, long_, marks = [], [], [], {}
    for n, r in enumerate(rows):
        case, step, k = r["pmcid"], int(r["回合"]), int(r["第几次回答"])
        p, blocked = held[(case, step, k)]
        prob = dict(zip(options, p))
        on_ledger = {o for o, b in zip(options, blocked) if b}
        rank = {o: i + 1 for i, (o, _) in enumerate(sorted(prob.items(), key=lambda kv: -kv[1]))}
        free = sorted(((o, x) for o, x in prob.items() if o not in on_ledger), key=lambda kv: -kv[1])
        shut = sorted(((o, x) for o, x in prob.items() if o in on_ledger), key=lambda kv: -kv[1])
        mine = {}                                               # option -> what the doctor's name is at this answer
        for kd, nm, label in r["_list"]:
            o = low.get((nm if kd == "test" else SC.PE + nm).lower())
            if o:
                mine[o] = label
        head = {"pmcid": case, "回合": step, "第几次回答": k, "类型": r["类型"], "医生写的 action": r["医生写的 action"]}
        for kd, nm, label in r["_list"]:
            o = low.get((nm if kd == "test" else SC.PE + nm).lower())
            per_item.append({**head, "医生开的这一项": nm, "这一项此时": label,
                             PROB: round(prob[o], 4) if o else None, LEDGER: YES if o in on_ledger else NO,
                             "阈值": round(cuts[options.index(o)], 4) if o else None,
                             "离阈值还差": round(cuts[options.index(o)] - prob[o], 4) if o else None,
                             f"在 {len(options)} 个选项里排第几": rank.get(o),
                             "这次回答里没开过的选项中最高的": free[0][0] if free else "",
                             "其 " + PROB: round(free[0][1], 4) if free else None,
                             "本回合结局": r["本回合结局"], "医生有结果的项后来": r["医生有结果的项后来"]})
        for nm in r["_off"]:
            per_item.append({**head, "医生开的这一项": nm, "这一项此时": "不在 menu（decision model 没有这个选项）",
                             "本回合结局": r["本回合结局"], "医生有结果的项后来": r["医生有结果的项后来"]})
        wide.append({**head, "医生单里有结果的项": r["医生单里有结果的项"],
                     "医生开的项（" + PROB + "）": "; ".join(
                         f"{o} {prob[o]:.3f} [{label}{'，已开过' if o in on_ledger else ''}]" for o, label in mine.items()),
                     "没开过的选项中最高的": free[0][0] if free else "", "其概率": round(free[0][1], 4) if free else None,
                     "没开过的选项中最高的 5 个": "; ".join(f"{o} {x:.3f}" for o, x in free[:5]),
                     "已开过被屏蔽的选项数": len(shut),
                     "已开过的选项中达到阈值的": "; ".join(f"{o} {x:.3f}" for o, x in shut if x >= cuts[options.index(o)]),
                     "阈值": round(cuts[0], 4) if len(set(cuts)) == 1 else "各选项不同",
                     **{o: round(prob[o], 4) for o in options}})
        marks[n] = (mine, on_ledger)
        for o in options:
            kind, name = ("exam", o[len(SC.PE):]) if o.startswith(SC.PE) else ("test", o)
            st = B["state"](case, step, kind, name)
            on_record = ("test:" if kind == "test" else "pe:") + name.lower() in B["have"].get(case, ())
            long_.append({"pmcid": case, "回合": step, "第几次回答": k, "选项": o, "类别": "体检" if kind == "exam" else "test",
                          PROB: round(prob[o], 4), LEDGER: YES if o in on_ledger else NO,
                          "阈值": round(cuts[options.index(o)], 4), f"在 {len(options)} 个选项里排第几": rank[o],
                          "医生这次开了这一项": YES if o in mine else NO,
                          "病历里这一项": HELD if st == SC.RIGHT else DH.MISS if st == SC.NONE else GOT if on_record else TRIED})
    per_item, wide, long_ = pd.DataFrame(per_item), pd.DataFrame(wide), pd.DataFrame(long_)
    print(f"\nSkip answers whose own list held a result: {len(wide)} in {wide.groupby(['pmcid', '回合']).ngroups} turns of "
          f"{wide['pmcid'].nunique()} cases; rows per item of the doctor: {len(per_item)}; rows per option: {len(long_)}")

    # --- tables -------------------------------------------------------------------------------------------------
    cut = cuts[0]
    hit = per_item[per_item["这一项此时"] == DH.HIT].copy()

    def bins(g: pd.DataFrame, unit: str) -> pd.DataFrame:
        x, led = g[PROB].astype(float), g[LEDGER] == YES
        parts = [("之前已开过（被屏蔽）", led), ("没开过：低于 0.01", ~led & (x < 0.01)), ("没开过：0.01 到 0.10", ~led & (x >= 0.01) & (x < 0.10)),
                 ("没开过：0.10 到 0.30", ~led & (x >= 0.10) & (x < 0.30)),
                 (f"没开过：0.30 到阈值 {cut:.4f}", ~led & (x >= 0.30) & (x < cut)), ("没开过：达到阈值", ~led & (x >= cut))]
        t = pd.DataFrame([{PROB: k, unit: int(m.sum()), "占比 %": K.pct(int(m.sum()), len(g))} for k, m in parts])
        t.loc[len(t)] = ["合计", len(g), 100.0 if len(g) else None]
        return t
    tables = {"医生单里有结果的项（每次回答每项一行）：decision model 给它的 calibrated probability": bins(hit, "项次")}
    # one row an answer: the result-holding name with the highest probability that is not on the ledger, else any
    best = (hit.assign(_led=(hit[LEDGER] == YES)).sort_values(["_led", PROB], ascending=[True, False])
            .drop_duplicates(["pmcid", "回合", "第几次回答"]))
    tables["同上，每次回答只算概率最高的那一项（没开过的优先）"] = bins(best, "回答数")
    led_hit = hit[hit[LEDGER] == YES]
    x = led_hit[PROB].astype(float)
    tables["其中之前已开过的项：屏蔽前的 calibrated probability"] = pd.DataFrame(
        [{PROB: k, "项次": int(m.sum()), "占比 %": K.pct(int(m.sum()), len(led_hit))} for k, m in
         [("低于 0.10", x < 0.10), ("0.10 到 0.30", (x >= 0.10) & (x < 0.30)), (f"0.30 到阈值 {cut:.4f}", (x >= 0.30) & (x < cut)),
          ("达到阈值（不屏蔽就会被选中）", x >= cut)]])
    top_free = wide["其概率"].astype(float)
    any_shut = wide["已开过的选项中达到阈值的"] != ""
    tables["每次 Skip 回答：没开过的选项里最高的 calibrated probability"] = pd.DataFrame(
        [{PROB: k, "回答数": int(m.sum()), "占比 %": K.pct(int(m.sum()), len(wide))} for k, m in
         [("低于 0.10", top_free < 0.10), ("0.10 到 0.30", (top_free >= 0.10) & (top_free < 0.30)),
          ("0.30 到 0.40", (top_free >= 0.30) & (top_free < 0.40)), (f"0.40 到阈值 {cut:.4f}", (top_free >= 0.40) & (top_free < cut))]])
    tables["每次 Skip 回答：为什么是 Skip"] = pd.DataFrame(
        [{"情况": "屏蔽前就没有任何选项达到阈值", "回答数": int((~any_shut).sum()), "占比 %": K.pct(int((~any_shut).sum()), len(wide))},
         {"情况": "有选项达到阈值，但都是之前开过的（被屏蔽）", "回答数": int(any_shut.sum()), "占比 %": K.pct(int(any_shut.sum()), len(wide))}])
    for k, v in tables.items():
        print(f"\n--- {k}")
        with pd.option_context("display.width", 220, "display.max_columns", 20, "display.max_colwidth", 70):
            print(v.to_string(index=False))
    doc_all = per_item[per_item[PROB].notna()]
    print(f"\nitems of the doctor in these answers: {len(per_item)} ({len(doc_all)} are options of the model; "
          f"with a result {len(hit)}, of them on the ledger {len(led_hit)})")

    if a.show:
        case, step, k = a.show[0], int(a.show[1]), int(a.show[2])
        g = long_[(long_["pmcid"] == case) & (long_["回合"] == step) & (long_["第几次回答"] == k)].sort_values(PROB, ascending=False)
        with pd.option_context("display.width", 220, "display.max_columns", 20, "display.max_colwidth", 60):
            print(f"\n=== {case} turn {step} answer {k}: every option with {PROB} >= 0.005, the doctor's items, the ledger")
            print(g[(g[PROB] >= 0.005) | (g["医生这次开了这一项"] == YES) | (g[LEDGER] == YES)].drop(columns=["pmcid", "回合", "第几次回答"]).to_string(index=False))

    if a.xlsx:
        note = B["note"]
        words = pd.DataFrame([
            ["一行（sheet 1）", "一次被 Skip 的回答里，医生写的单上的一项。回答的范围和 doctor_hit_orders.xlsx 的 sheet 2 相同："
                             f"医生开了 test 或体检，自己的单里至少一项有结果，decision model 回答 Skip（{len(wide)} 次回答）。"],
            ["一行（sheet 2）", f"一次被 Skip 的回答；后面 {len(options)} 列是 decision model 的每一个选项"
                             f"（{len(ch.tests)} 个 test 类别 + {len(ch.exams)} 个体检系统）在这次回答的 {PROB}。"],
            ["一行（sheet 3）", "一次回答里的一个选项（sheet 2 的长表形式，可以按选项、按是否开过、按病历里有没有结果筛选）。"],
            [PROB, "decision model（archived_medium_guard.pt）给这个选项的概率：sigmoid(slope × margin + intercept)，"
                   "slope 和 intercept 是 checkpoint 自带的 affine 校准。它读的是医生这次回答的 reasoning、病史和之前的结果，不读医生写的单。"
                   "每个选项各算各的，加起来不等于 1。"],
            [LEDGER, "这个类别 / 体检系统在之前的回合已经被环境受理过（不管有没有返回结果）。guard 在比较阈值之前把它的概率当作 0，"
                     "所以它不可能被选中。表里显示的是屏蔽之前的概率。"],
            ["阈值", f"{cut:.4f}（test 和体检相同）。没开过的选项里没有任何一个达到阈值，就是 Skip。" if len(set(cuts)) == 1
                    else "各选项的阈值见 sheet 3。没开过的选项里没有任何一个达到阈值，就是 Skip。"],
            [DH.HIT, "病历在这个类别 / 体检系统下有记录，而且之前的回合还没有拿完（同 doctor_hit_orders.xlsx）。"],
            [DH.DONE + "（sheet 1）", "这一项在之前的回合开过，病历里没有更多内容可拿（包括当时就返回 not available 的）。"
                                    f"sheet 3 把它分成两种：{GOT} / {TRIED}。"],
            ["颜色（sheet 2）", "黄：医生这次开了这一项，而且有结果。橙：同上，但这一项之前开过（被屏蔽）。蓝：医生这次开了这一项，没有结果。"
                             "灰：之前开过（被屏蔽）。红字加粗：概率达到阈值。"],
            ["这些数怎么来的", "run 的日志只存了最高 5 个分数。这里用同一个 checkpoint 在这台电脑的 CPU 上重新算了一遍（不调用 API）："
                         "输入是每次回答当时的状态（开场陈述、这次回答之前的全部回合、医生这次的 reasoning）。"
                         f"先把 order_entry.jsonl 的全部 {check['answers recomputed']} 次回答都重算，和日志逐项比对"
                         f"（最高 5 个分数、是否 Skip、选中项的分数、状态大小）：{check['same as the log: five highest']} 次完全一致，"
                         "没有不一致的才写这张表。"],
            ["数据", f"{a.run}，{len(traj)} 个 frozen test cases，pass 0。只是列出和计数，没有据此调任何设置。"],
        ], columns=["词", "意思"])
        fill = {"hit": "FFF2A8", "hit_led": "F8B26A", "mine": "CFE2F3", "led": "D9D9D9"}
        from openpyxl.styles import Font, PatternFill
        with pd.ExcelWriter(a.xlsx, engine="openpyxl") as xw:
            words.to_excel(xw, sheet_name=SHEETS[0], index=False)
            start = len(words) + 3
            for k, v in tables.items():
                pd.DataFrame([[k]]).to_excel(xw, sheet_name=SHEETS[0], index=False, header=False, startrow=start)
                v.to_excel(xw, sheet_name=SHEETS[0], index=False, startrow=start + 1)
                start += len(v) + 4
            per_item.to_excel(xw, sheet_name=SHEETS[1], index=False)
            wide.to_excel(xw, sheet_name=SHEETS[2], index=False)
            long_.to_excel(xw, sheet_name=SHEETS[3], index=False)
            for ws in xw.book.worksheets:
                if ws.title != SHEETS[0]:
                    ws.freeze_panes = "D2"
                    ws.auto_filter.ref = ws.dimensions
                for col in ws.columns:
                    width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
                    ws.column_dimensions[col[0].column_letter].width = min(max(10, int(width * 1.2) + 2), 60)
            ws = xw.book[SHEETS[2]]
            first = list(wide.columns).index(options[0]) + 1                      # 1-based column of the first option
            ws.freeze_panes = ws.cell(row=2, column=6)
            paint = {key: PatternFill("solid", start_color=v, end_color=v) for key, v in fill.items()}
            red = Font(bold=True, color="C00000")
            for n in range(len(wide)):
                mine, on_ledger = marks[n]
                for i, o in enumerate(options):
                    c = ws.cell(row=n + 2, column=first + i)
                    c.number_format = "0.000"
                    key = None
                    if o in mine:
                        key = ("hit_led" if o in on_ledger else "hit") if mine[o] == DH.HIT else "mine"
                    elif o in on_ledger:
                        key = "led"
                    if key:
                        c.fill = paint[key]
                    if isinstance(c.value, (int, float)) and c.value >= cuts[i]:
                        c.font = red
            from openpyxl.styles import Alignment
            for i in range(len(options)):
                c = ws.cell(row=1, column=first + i)
                c.alignment = Alignment(wrap_text=True, vertical="top")
                ws.column_dimensions[c.column_letter].width = 16
            ws.row_dimensions[1].height = 62
        print(f"\n{a.xlsx}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
