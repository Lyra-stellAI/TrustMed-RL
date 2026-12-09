#!/usr/bin/env python
"""decision_outcomes.py RUN_DIR [--against OTHER_RUN_DIR] -- at every answer of the doctor that carries an order
(order_tests) or an examination (physical_examination): whose list went to the environment (the decision model's, or
the doctor's own), was it carried out, and what did the environment return for it.

Asked 2026-12-08 09:00 EST ("decision model准确率与实际开单率是多少").

Where the numbers come from, no model call and no environment run:
  one answer            one row of <arm>/pass0/clean/order_entry.jsonl (= one call of the decision model): `kept` says
                        whose list went on (entry = the decision model's, doctor = the doctor's own), `selected` what
                        the model scored over its threshold, `names` its list as run (already used categories dropped,
                        the cap applied), `skip` a Skip answer
  carried out or not    the turn of trajectories.jsonl with the same case and step that holds a stage report
                        (turns[].staged); the last answer of a turn is the one that was carried out (the earlier
                        ones were refused and the doctor answered again)
  what came back        the stage report of each item: a result (stage >= 1); "This test is not available." (the case
                        holds nothing under it: of == 0); or the case holds something under it and nothing new came
                        back. This is the environment's own account, not a reading of the case record
                        (scripts/selection_compare.py of the code copy does the reading, and compares the doctor's
                        names with the model's at the same answer).
With --against the same counts are made for the same patients in the other run.

    python -B scripts/decision_outcomes.py runs/testset_1519_sol_a4 --against runs/testset_2706

Frozen test cases: counting only; nothing may be tuned on these numbers.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

ARM = "trustmed-rl-qwen3-vl-8b-nocheck-search"
VERBS = ("order_tests", "physical_examination")
PE = "Physical examination/"                             # the decision model's name of an examination system
WHO =("model", "doctor", "skip", "none")
WHO_ZH = {"model": "decision model 的列表", "doctor": "医生自己的开单", "skip": "decision model 回答 Skip（没有执行）",
          "none": "没有执行（医生的开单被环境拒绝，同一回合内重新回答）"}
VERB_ZH = {"order_tests": "order_tests", "physical_examination": "physical_examination", "all": "两种动作合计"}


def lines(path: Path):
    with open(path, encoding="utf-8") as f:              # the file object: a record may hold U+2028
        for line in f:
            if line.strip():
                yield json.loads(line)


def carried_out(clean: Path, keep):
    """(case, step) -> (verb, stage report) of every turn that ran an order or an examination; the cases read."""
    done, cases = {}, set()
    for rec in lines(clean / "trajectories.jsonl"):
        case = (rec.get("meta") or {}).get("pmcid")
        if keep is not None and case not in keep:
            continue
        cases.add(case)
        for t in rec.get("turns") or []:
            if t.get("verb") in VERBS and isinstance(t.get("staged"), dict):
                done[(case, str(t.get("turn")))] = (t["verb"], t["staged"])
    return done, cases


def tally(clean: Path, done: dict, keep: set):
    groups = collections.defaultdict(list)
    first = None
    for r in lines(clean / "order_entry.jsonl"):
        first = first or sorted(r)
        if r.get("pmcid") in keep:
            groups[(r["pmcid"], str(r.get("step")))].append(r)
    T = collections.defaultdict(collections.Counter)
    for (case, step), group in groups.items():
        for k, r in enumerate(group):
            verb = r.get("verb") if r.get("verb") in VERBS else r.get("action")
            if verb not in VERBS:
                T["?", "none"]["answers"] += 1
                continue
            turn = done.get((case, step))
            ran = bool(turn is not None and k == len(group) - 1 and turn[0] == verb)
            skip = bool(r.get("skip")) and r.get("skip_binding", True) is not False
            who = "skip" if skip else ("model" if r.get("kept") == "entry" else "doctor") if ran else "none"
            c = T[verb, who]
            c["answers"] += 1
            if not (r.get("names") or []) and not skip:      # the model had no list to run at this answer
                # what it scored over its threshold for THIS kind of action (an examination system selected at an
                # order of tests is no part of the order, and the other way round)
                mine = [m for m in (r.get("selected") or {}) if m.startswith(PE) == (verb == "physical_examination")]
                c["no list: nothing over the threshold" if not mine else "no list: only used"] += 1
            if who in ("model", "doctor"):
                items = [s for s in turn[1].values() if isinstance(s, dict)]
                got = [int(s.get("stage") or 0) >= 1 for s in items]
                c["items"] += len(items)
                c["items result"] += sum(got)
                c["items not available"] += sum(1 for s, g in zip(items, got) if not g and int(s.get("of") or 0) == 0)
                c["items nothing new"] += sum(1 for s, g in zip(items, got) if not g and int(s.get("of") or 0) > 0)
                c["orders with a result"] += any(got)
    return T, first


def table(label: str, T: dict) -> list[dict]:
    out = []
    for verb in (*VERBS, "all"):
        total = sum(c["answers"] for (v, _), c in T.items() if verb in (v, "all") and v != "?")
        for who in WHO:
            c = collections.Counter()
            for (v, w), x in T.items():
                if w == who and verb in (v, "all") and v != "?":
                    c.update(x)
            if not c["answers"]:
                continue
            ran = who in ("model", "doctor")
            out.append({
                "实验": label, "动作": VERB_ZH[verb], "环境实际执行的是": WHO_ZH[who], "回答次数": c["answers"],
                "占该动作全部回答 %": round(100 * c["answers"] / total, 1) if total else None,
                "其中至少返回一个结果的次数": c["orders with a result"] if ran else None,
                "至少返回一个结果 %": round(100 * c["orders with a result"] / c["answers"], 1) if ran else None,
                "执行的类别数": c["items"] if ran else None,
                "返回结果的类别数": c["items result"] if ran else None,
                "返回结果的类别 %": round(100 * c["items result"] / c["items"], 1) if ran and c["items"] else None,
                "not available 的类别数": c["items not available"] if ran else None,
                "记录里有、但没有新内容的类别数": c["items nothing new"] if ran else None,
                "decision model 没有列表：这类动作没有类别过阈值": c["no list: nothing over the threshold"] or None,
                "decision model 没有列表：选中的类别都已开过": c["no list: only used"] or None})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("--against", type=Path, default=None)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    import pandas as pd
    pd.set_option("display.width", 320, "display.max_columns", 40, "display.max_colwidth", 60)

    run = a.run.resolve()
    clean = run / ARM / "pass0" / "clean"
    done, cases = carried_out(clean, None)
    T, keys = tally(clean, done, cases)
    rows = table(f"本次 {run.name}", T)
    print(f"{run.name}: {len(cases)} patients, {sum(c['answers'] for c in T.values())} answers with an order or an "
          f"examination, {len(done)} turns carried out; fields of a row: {keys}", flush=True)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    if a.against is not None:
        other = a.against.resolve()
        oclean = other / ARM / "pass0" / "clean"
        odone, ocases = carried_out(oclean, cases)
        OT, okeys = tally(oclean, odone, cases)
        more = table(f"上一次 {other.name}（同一批病人）", OT)
        print(f"\n{other.name}, the same patients: {len(ocases)} found, {sum(c['answers'] for c in OT.values())} answers, "
              f"{len(odone)} turns carried out; fields of a row: {okeys}", flush=True)
        print(pd.DataFrame(more).to_string(index=False), flush=True)
        rows += more
    out = run / "reports" / "decision_outcomes.xlsx"
    notes = [("一次回答", "医生写出 order_tests 或 physical_examination 的一次回答，也就是 decision model 被调用一次。"
                          "同一回合里被环境拒绝的回答会重新作答，所以回答次数多于回合数。"),
             ("decision model 的列表", "decision model 对这次回答选中、还没开过的类别（最多 3 个）。有这样的列表时，环境执行它。"),
             ("医生自己的开单", "decision model 没有可执行的列表时（没有类别过阈值，或选中的都已开过），环境执行医生自己写的开单。"),
             ("没有执行", "环境拒绝了这次回答（开过的类别、不在菜单上的名字等），没有任何检查被执行。"),
             ("至少返回一个结果", "这次被执行的类别里，至少一个返回了病例记录里的结果。"),
             ("not available", "被执行的类别在这个病例的记录里没有内容，环境回答 “This test is not available.”"),
             ("记录里有、但没有新内容", "病例记录在这个类别下有内容，但这次执行没有返回新的内容（已经给过）。"),
             ("数据来源", "环境自己的执行记录（trajectories.jsonl 的 turns[].staged），不是对病例记录的推断。冻结测试病例：只做计数。")]
    with pd.ExcelWriter(out) as xw:
        pd.DataFrame(rows).to_excel(xw, sheet_name="谁的开单被执行、返回了什么", index=False)
        pd.DataFrame(notes, columns=["标签", "含义"]).to_excel(xw, sheet_name="标签说明", index=False)
    print("\nwritten:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
