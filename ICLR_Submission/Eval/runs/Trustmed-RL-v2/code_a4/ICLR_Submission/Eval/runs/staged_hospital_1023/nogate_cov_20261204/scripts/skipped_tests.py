"""skipped_tests.py RUN [--xlsx FILE] -- the orders a binding Skip refused: did the case hold a result for them?

Amber 2026-12-06 14:42 EST: "被decision model skip的测试里，有多少是有结果的？"

A Skip of the decision model refuses the doctor's order (nogate_run.NoGateEnv.validate) when that order still held
something to run; an order of repeats alone is refused before that, for what it repeats, and is no Skip refusal.
Every refused order is read here as the environment would have read it (selection_compare.Reader: the run's own
reader, the run's limits per action), and each name it would have run is looked up in the case:
   result          the case holds a record under the category / system, and it had not been run in an earlier turn
   not available   the case holds nothing under it
A name run in an earlier turn, or off the menu, would not have been run: it is not counted.
The same order is often written two or three times in one turn, so the counts are given three ways: per refused
answer, per turn (a name once a turn), per case (a name once a case, with what became of it afterwards).
selection_compare.py checks this reading against every executed order of the run (99% of the names read alike).
No model is called. The cases are frozen test cases: counting only.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import selection_compare as SC   # noqa: E402  (Reader, staged_key, rows, RIGHT / NONE / CLOSED)
import testset_table as T        # noqa: E402

LISTS = ("order_tests", "physical_examination")
KIND = {"test": "test 类别", "exam": "体检系统"}


def pct(a, b) -> float | None:
    return round(100.0 * a / b, 1) if b else None


def stages(traj: dict) -> tuple[dict, dict, dict]:
    """(closed_at, got_turns, turn_verb) of the episodes, from the environment's stage reports.
    closed_at: the turn that closed a name (nothing more on record under it). got_turns: every turn in which a
    name returned something new -- an examination system may be staged (stage 1 of 2, not closed: more remains).
    turn_verb: the verb of every workup turn (`invalid`: the turn was lost)."""
    closed_at, got_turns, turn_verb = collections.defaultdict(dict), collections.defaultdict(dict), {}
    for case, rec in traj.items():
        reached: dict = {}
        for t in rec.get("turns") or []:
            if t.get("phase") == "workup":
                turn_verb[(case, int(t["turn"]))] = t.get("verb")
            if t.get("verb") in LISTS and isinstance(t.get("staged"), dict):
                for item, s in t["staged"].items():
                    if not isinstance(s, dict):
                        continue
                    key = SC.staged_key(t["verb"], item)
                    if s.get("closed"):
                        closed_at[case].setdefault(key, int(t["turn"]))
                    stage = int(s.get("stage") or 0)
                    if stage > reached.get(key, 0):
                        reached[key] = stage
                        got_turns[case].setdefault(key, []).append(int(t["turn"]))
    return closed_at, got_turns, turn_verb


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--arm", default=T.ARM)
    ap.add_argument("--xlsx", type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    clean = HERE.parent / "runs" / a.run / a.arm / "pass0" / "clean"
    launcher = json.loads((clean / "launcher.json").read_text(encoding="utf-8"))
    traj = {}
    for r in SC.rows(clean / "trajectories.jsonl"):
        traj.setdefault(r["meta"]["pmcid"], r)
    have = {r["pmcid"]: set(r.get("items_with_records") or []) for r in SC.rows(clean / "order_audit.jsonl")}
    rd = SC.Reader(launcher, next(iter(traj.values())).get("budgets") or {})
    cap = {"order_tests": rd.cap["order_tests"],
           "physical_examination": min(int(launcher.get("exam_cap") or 99), rd.cap["physical_examination"])}
    closed_at, got_turns, turn_verb = stages(traj)

    def got_from(case: str, key: tuple, turn: int):
        """The first turn, from `turn` on, in which the name returned something new (None: never)."""
        return next((x for x in got_turns[case].get(key, []) if x >= turn), None)

    def state(case: str, step: int, kind: str, name: str) -> str:
        if closed_at[case].get((kind, name.lower()), SC.NEVER) < step:
            return SC.CLOSED
        return SC.RIGHT if ("test:" if kind == "test" else "pe:") + name.lower() in have.get(case, ()) else SC.NONE

    answers, others = [], collections.Counter()
    for r in SC.rows(clean / "order_entry.jsonl"):
        if r["pmcid"] not in traj or r.get("error"):
            others["rows left out (no trajectory or a model error)"] += 1
            continue
        case, step, verb = r["pmcid"], int(r["step"]), r["verb"]
        names, off, _ = rd.read(r["doctor_action"])
        D = [(kd, nm, state(case, step, kd, nm)) for kd, nm in names]
        run_list = [x for x in D if x[2] in (SC.RIGHT, SC.NONE)][:cap[verb]]
        skip = bool(r.get("skip"))
        others["answers with an order or an examination"] += 1
        others["the decision model answered Skip"] += skip
        if skip and not run_list:
            others["Skip, and the doctor's list held nothing to run (refused as a repeat or off the menu, no Skip refusal)"] += 1
        if not run_list:
            continue
        answers.append({"pmcid": case, "回合": step, "verb": verb, "skip": skip, "binding": bool(r.get("skip_binding")),
                        "doctor 写的 action": r["doctor_action"], "run": run_list,
                        "会执行的项数": len(run_list), "其中病历里有结果": sum(s == SC.RIGHT for *_, s in run_list),
                        "其中 not available": sum(s == SC.NONE for *_, s in run_list),
                        "会执行的项（判定）": "; ".join(f"{nm} [{'有结果' if s == SC.RIGHT else 'not available'}]" for _, nm, s in run_list),
                        "decision model 最高分": "; ".join(f"{k} {v:.2f}" for k, v in list((r.get("top") or {}).items())[:3])})
    d = pd.DataFrame(answers)
    ref = d[d["skip"] & d["binding"]].copy()                     # the answers a binding Skip refused
    passed = d[~d["skip"]]
    print(f"{a.run}: {len(traj)} cases; " + "; ".join(f"{k}: {v}" for k, v in others.items()))
    print(f"limits per action as read: {cap}")
    print(f"answers refused by a binding Skip (the list held something to run): {len(ref)} "
          f"(tests {int((ref['verb'] == 'order_tests').sum())}, examinations {int((ref['verb'] == 'physical_examination').sum())})")

    # --- per refused answer, per turn, per case -----------------------------------------------------------------
    flat = [{"pmcid": r["pmcid"], "回合": r["回合"], "kind": kd, "name": nm, "state": s}
            for r in answers if r["skip"] and r["binding"] for kd, nm, s in r["run"]]
    f = pd.DataFrame(flat)
    f["key"] = f["name"].str.lower()
    per_turn = f.drop_duplicates(["pmcid", "回合", "kind", "key"])
    first = f.sort_values("回合").drop_duplicates(["pmcid", "kind", "key"]).copy()   # a name once a case: its first Skip
    times = f.drop_duplicates(["pmcid", "回合", "kind", "key"]).groupby(["pmcid", "kind", "key"]).size()
    first["被 Skip 的回合数"] = [int(times[(p, k, n)]) for p, k, n in zip(first["pmcid"], first["kind"], first["key"])]

    def later(row) -> str:
        if row["state"] != SC.RIGHT:
            return ""
        got = got_from(row["pmcid"], (row["kind"], row["key"]), row["回合"])
        if got is None:
            return "整个 episode 没拿到"
        return "同一回合稍后被放行，拿到" if got == row["回合"] else "之后的回合拿到"
    first["之后有没有拿到"] = first.apply(later, axis=1)
    first["拿到的回合"] = [got_from(p, (k, n), s) if st == SC.RIGHT else None
                      for p, k, n, s, st in zip(first["pmcid"], first["kind"], first["key"], first["回合"], first["state"])]

    levels = []
    for label, g in (("每次被拒的回答算一次（同一张单重交会重复计）", f), ("同一回合里同一项只算一次", per_turn),
                     ("同一病例里同一项只算一次", first)):
        for kd, gg in (("合计", g), ("test 类别", g[g["kind"] == "test"]), ("体检系统", g[g["kind"] == "exam"])):
            n, hit = len(gg), int((gg["state"] == SC.RIGHT).sum())
            levels.append({"计数方式": label, "类型": kd, "被 Skip 挡住的项": n, "病历里有结果": hit,
                           "not available": n - hit, "有结果 %": pct(hit, n)})
    levels = pd.DataFrame(levels)

    by_answer = []
    for label, g in (("被 Skip 拒掉的回答", ref), ("　其中开 test", ref[ref["verb"] == "order_tests"]),
                     ("　其中体检", ref[ref["verb"] == "physical_examination"]),
                     ("对照：decision model 没有 Skip 的回答（doctor 自己的 list 若照写执行）", passed)):
        n, hit = len(g), int((g["其中病历里有结果"] > 0).sum())
        by_answer.append({"组": label, "回答数": n, "doctor 的 list 至少一项有结果": hit, "全部 not available": n - hit,
                          "至少一项有结果 %": pct(hit, n)})
    by_answer = pd.DataFrame(by_answer)

    turns = ref.groupby(["pmcid", "回合"]).agg(被拒次数=("verb", "size"), 有结果=("其中病历里有结果", "max")).reset_index()
    turns["回合结局"] = [("回合丢失" if turn_verb.get((p, s)) == "invalid" else
                      "后面的回答被放行并执行" if turn_verb.get((p, s)) in LISTS else
                      {"search": "改为 search", "consult_specialist": "改为 consult"}.get(turn_verb.get((p, s)), "给出诊断"))
                     for p, s in zip(turns["pmcid"], turns["回合"])]
    by_turn = turns.assign(hit=turns["有结果"] > 0).groupby("回合结局")["hit"].agg(回合数="size", 被挡的单里有结果="sum").reset_index()
    by_turn.loc[len(by_turn)] = ["合计", len(turns), int((turns["有结果"] > 0).sum())]
    by_turn["%"] = [pct(h, n) for h, n in zip(by_turn["被挡的单里有结果"], by_turn["回合数"])]

    held = first[first["state"] == SC.RIGHT]
    fate = held.groupby(["之后有没有拿到"]).size().rename("项数").reset_index()
    fate["占有结果的项 %"] = [pct(x, len(held)) for x in fate["项数"]]
    cases_hit = held["pmcid"].nunique()
    cases_lost = held[held["之后有没有拿到"] == "整个 episode 没拿到"]["pmcid"].nunique()

    tables = {"被 Skip 挡住的项：病历里有没有结果": levels, "按回答": by_answer, "按回合（至少一次 Skip 拒绝）": by_turn,
              "有结果却被 Skip 挡过的项（每例每项一次）：之后有没有拿到": fate}
    for k, v in tables.items():
        print(f"\n--- {k}")
        with pd.option_context("display.width", 220, "display.max_columns", 20, "display.max_colwidth", 70):
            print(v.to_string(index=False))
    print(f"\ncases with a Skip refusal: {ref['pmcid'].nunique()}; cases where a Skip stood before a name that held a result: "
          f"{cases_hit}; cases that never got such a name in the episode: {cases_lost}")
    top = held[held["之后有没有拿到"] == "整个 episode 没拿到"]["name"].value_counts().head(12)
    print("names that held a result, were refused by Skip and never obtained (cases):", top.to_dict())

    if a.xlsx:
        item_sheet = first.assign(类型=first["kind"].map(KIND), 病历里=first["state"].map({SC.RIGHT: "有结果", SC.NONE: "not available"}))
        item_sheet = item_sheet[["pmcid", "类型", "name", "病历里", "回合", "被 Skip 的回合数", "之后有没有拿到", "拿到的回合"]].rename(
            columns={"name": "项", "回合": "第一次被 Skip 的回合"}).sort_values(["pmcid", "第一次被 Skip 的回合"])
        ans_sheet = ref.drop(columns=["run", "skip", "binding"]).sort_values(["pmcid", "回合"])
        with pd.ExcelWriter(a.xlsx, engine="openpyxl") as xw:
            start = 0
            for k, v in tables.items():
                pd.DataFrame([[k]]).to_excel(xw, sheet_name="汇总", index=False, header=False, startrow=start)
                v.to_excel(xw, sheet_name="汇总", index=False, startrow=start + 1)
                start += len(v) + 4
            item_sheet.to_excel(xw, sheet_name="被 Skip 挡住的项（每例每项一行）", index=False)
            ans_sheet.to_excel(xw, sheet_name="每次被 Skip 拒掉的回答", index=False)
            for ws in xw.book.worksheets:
                if ws.title != "汇总":
                    ws.freeze_panes = "C2"
                for col in ws.columns:
                    width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
                    ws.column_dimensions[col[0].column_letter].width = min(max(10, int(width * 1.2) + 2), 60)
        print(f"\n{a.xlsx}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
