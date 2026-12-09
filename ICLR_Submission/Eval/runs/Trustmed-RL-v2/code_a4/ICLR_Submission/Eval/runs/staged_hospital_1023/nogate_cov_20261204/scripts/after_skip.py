"""after_skip.py RUN [--xlsx FILE] -- what became of every answer the doctor gave after the message of a binding Skip.

Amber 2026-12-06 13:30 EST: "Skip 提示语之后的 971 次回答, 多少次是重新选择测试之后得到了结果？"

HOW A WORKUP TURN GOES (nogate_run.py, decision arm, Skip binding)
  One workup turn allows the doctor three answers. An order of tests or an examination goes to the decision model
  (archived_medium_guard.pt). When it answers Skip, nothing is run: the doctor is told "No tests were ordered on this
  attempt. Carefully reevaluate ..." and answers again in the same turn. Three refused answers = the turn is lost
  ("No action taken"), it is counted against the 20 turns and brings nothing.

This script follows each answer to its end:
  refused again     the next message of the same turn says why (Skip again, a test ordered before, ...), or it was the
                    third answer and the turn was lost
  run               the turn of trajectories.jsonl holds what the environment ran and what came back; "with a result" =
                    at least one item of the list returned a result (scripts/monitor.py: item_result == available)
An answer "after the Skip message" is one whose turn already holds a Skip message (efficiency.py counts the same way).
No model is called. The cases are frozen test cases: counting only.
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
sys.path.insert(0, str(HERE))
import efficiency as E           # noqa: E402  (rows, run_dir, live_dir, SKIP_OUTCOME, ACTION, PASSAGE)
import monitor as M              # noqa: E402  (item_result, refusal_type)
import testset_table as T        # noqa: E402

ORDERS = ("order_tests", "physical_examination")
EXAM = "physical examination/"


def brief(text, n: int = 220) -> str:
    s = " ".join(str(text or "").split())
    return s if len(s) <= n else s[:n] + " ..."


def asked(action: str, verb: str, catalog: list[str]) -> frozenset:
    """The catalogue names the doctor wrote in an order (the decision model, not this list, decides what is run)."""
    body = action.split(":", 1)[1].lower() if ":" in action else ""
    if verb == "physical_examination":
        pool = [c[len(EXAM):] for c in catalog if c.lower().startswith(EXAM)]
    else:
        pool = [c for c in catalog if not c.lower().startswith(EXAM)]
    found = set()
    for name in sorted(pool, key=len, reverse=True):               # the longest name first: no name inside another
        if name.lower() in body:
            found.add(name)
            body = body.replace(name.lower(), " ")
    return frozenset(found)


def load(name: str, arm: str):
    snap, snap_run = E.run_dir(name, arm)
    live = E.live_dir(name, arm)
    turns, cases = {}, []
    for rec in E.rows(snap_run / "trajectories.jsonl"):
        p = rec["meta"]["pmcid"]
        if p in cases:
            continue
        cases.append(p)
        for t in rec.get("turns") or []:
            if t.get("phase") == "workup":
                turns[(p, int(t["turn"]))] = t
    catalog: set[str] = set()
    for r in E.rows(live / "order_entry.jsonl"):
        catalog.update((r.get("top") or {}).keys())
    by_turn = collections.defaultdict(list)
    for r in E.rows(live / "dialogue.jsonl"):
        if r.get("agent") != "doctor" or r.get("phase") != "workup" or not isinstance(r.get("raw"), str):
            continue
        if r["pmcid"] in cases:
            by_turn[(r["pmcid"], int(r["step"]))].append(r)
    return cases, turns, sorted(catalog), by_turn


def follow(cases, turns, catalog, by_turn) -> tuple[pd.DataFrame, list[str]]:
    """One row per workup answer of the doctor."""
    out, odd = [], []
    for (p, step), lst in by_turn.items():
        lst.sort(key=lambda r: (int(r.get("n_messages") or 1), float(r.get("ts") or 0)))
        if [int(r.get("n_messages") or 1) for r in lst] != [1 + 2 * i for i in range(len(lst))]:
            odd.append(f"{p} turn {step}: messages per answer {[r.get('n_messages') for r in lst]}")
        t = turns.get((p, step))
        prev = None
        for i, r in enumerate(lst):
            raw = r.get("doctor_raw") or r["raw"]
            m = E.ACTION.search(raw)
            action = " ".join(m.group(1).split()) if m else ""
            verb = re.split(r"[:(\s]", action, maxsplit=1)[0].lower() if m else "no_action"
            users = [str(x.get("text") or "") for x in (r.get("messages") or [])[1:] if x.get("role") == "user"]
            row = {
                "pmcid": p, "回合": step, "第几次回答": i + 1, "本回合回答数": len(lst), "verb": verb,
                "医生的 action": brief(action, 300), "词数": len(raw.split()),
                "Skip 提示语之后": any(E.SKIP_OUTCOME.match(x) for x in users),
                "紧接在 Skip 提示语之后": bool(users) and bool(E.SKIP_OUTCOME.match(users[-1])),
                "asked": asked(action, verb, catalog) if verb in ORDERS else frozenset(),
                "执行的项": "", "执行项数": 0, "有结果的项数": 0, "not available 项数": 0, "重复项数": 0, "返回内容": "",
            }
            if prev is not None and verb in ORDERS and prev["verb"] == verb:
                a, b = row["asked"], prev["asked"]
                same = (a == b and len(a) > 0) or row["医生的 action"].lower() == prev["医生的 action"].lower()
                row["与上一次被拒的 list 相比"] = ("同一个 list" if same else
                                          "部分不同" if a & b else "完全不同" if a and b else "无法比较")
            elif prev is not None:
                row["与上一次被拒的 list 相比"] = "上一次是别的 action" if verb in ORDERS else ""
            else:
                row["与上一次被拒的 list 相比"] = ""
            if i < len(lst) - 1:                                   # refused: the next answer's last message says why
                fb = str(((lst[i + 1].get("messages") or [{}])[-1]).get("text", ""))
                why = "decision_skip" if E.SKIP_OUTCOME.match(fb) else M.refusal_type(fb.removeprefix("Rejected:").strip())[0]
                row.update({"结局": "被拒", "被拒原因": why, "大类": "被拒：decision model 再次 Skip" if why == "decision_skip" else "被拒：其他规则"})
            elif t is None:
                row.update({"结局": "trajectory 里没有这个回合", "被拒原因": "", "大类": "?"})
                odd.append(f"{p} turn {step}: no workup turn in the trajectory")
            elif t.get("verb") == "invalid":                        # the third refusal: the turn is lost
                reason = str(t.get("error") or "") + " " + str(t.get("observation") or "")
                why = "decision_skip" if E.SKIP_OUTCOME.search(reason) else M.refusal_type(reason)[0]
                row.update({"结局": "被拒（回合丢失）", "被拒原因": why,
                            "大类": "被拒：decision model 再次 Skip" if why == "decision_skip" else "被拒：其他规则"})
            else:
                tv, obs = t.get("verb"), str(t.get("observation") or "")
                if tv != verb:
                    odd.append(f"{p} turn {step}: the answer says {verb}, the trajectory {tv}")
                row["被拒原因"] = ""
                if tv in ORDERS:
                    staged, payload = t.get("staged"), t.get("payload")
                    names = list(staged) if staged else [str(x) for x in (payload or [])]
                    got = [M.item_result(item, staged, obs) for item in names]
                    row.update({
                        "执行的项": "; ".join(f"{n} [{'not available' if h == 'unavailable' else h}]" for n, h in zip(names, got)),
                        "执行项数": len(got), "有结果的项数": got.count("available"),
                        "not available 项数": got.count("unavailable"), "重复项数": got.count("again"),
                        "返回内容": brief(obs, 400),
                        "结局": "执行", "大类": "执行：至少一项有结果" if got.count("available") else "执行：全部没有结果"})
                elif tv == "search":
                    hit = bool(E.PASSAGE.search(obs))
                    row.update({"结局": "search", "大类": "search：返回文献" if hit else "search：没有文献", "返回内容": brief(obs, 400)})
                elif tv == "consult_specialist":
                    hit = bool(re.search(r"^- ", obs, re.M))
                    row.update({"结局": "consult", "大类": "consult：返回解读" if hit else "consult：没有解读", "返回内容": brief(obs, 400)})
                else:
                    row.update({"结局": "给出诊断", "大类": "给出诊断", "返回内容": brief(t.get("payload"), 300)})
            out.append(row)
            prev = row
    d = pd.DataFrame(out)
    d["asked"] = d["asked"].map(lambda s: "; ".join(sorted(s)))
    return d, odd


def per_turn(d: pd.DataFrame) -> pd.DataFrame:
    """One row per workup turn in which the decision model's Skip refused at least one answer."""
    out = []
    for (p, step), g in d.groupby(["pmcid", "回合"], sort=False):
        g = g.sort_values("第几次回答")
        skips = int((g["被拒原因"] == "decision_skip").sum())
        if not skips:
            continue
        last = g.iloc[-1]
        row = {"pmcid": p, "回合": step, "回答数": len(g), "被 Skip 拒的回答数": skips,
               "回合结局": "回合丢失（三次回答都被拒）" if last["结局"].startswith("被拒") else last["大类"]}
        for k in (1, 2, 3):
            a = g[g["第几次回答"] == k]
            row[f"第 {k} 次回答"] = a["医生的 action"].iloc[0] if len(a) else ""
            row[f"第 {k} 次的结局"] = ((a["被拒原因"].iloc[0] and "被拒：" + a["被拒原因"].iloc[0]) or a["大类"].iloc[0]) if len(a) else ""
        row.update({"执行的项": last["执行的项"], "有结果的项数": last["有结果的项数"], "返回内容": last["返回内容"]})
        out.append(row)
    return pd.DataFrame(out)


def count(d: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    c = d.groupby(by, dropna=False).size().rename("次数").reset_index()
    c["占比 %"] = (100.0 * c["次数"] / len(d)).round(1) if len(d) else 0.0
    return c.sort_values("次数", ascending=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--arm", default=T.ARM)
    ap.add_argument("--xlsx", type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cases, turns, catalog, by_turn = load(a.run, a.arm)
    d, odd = follow(cases, turns, catalog, by_turn)
    after = d[d["Skip 提示语之后"]]
    print(f"{a.run}: {len(cases)} cases, {len(by_turn)} workup turns with a doctor answer, {len(d)} workup answers, "
          f"catalogue names {len(catalog)}")
    print(f"refused answers by reason (all workup answers): {d[d['被拒原因'] != '']['被拒原因'].value_counts().to_dict()}")
    print(f"things to look at: {len(odd)}")
    for x in odd[:12]:
        print("   ", x)
    print(f"\n=== answers after the Skip message: {len(after)} "
          f"(right after it: {int(after['紧接在 Skip 提示语之后'].sum())}; 2nd answer {int((after['第几次回答'] == 2).sum())}, "
          f"3rd answer {int((after['第几次回答'] == 3).sum())})")
    tables = {}
    tables["Skip 后回答：做了什么"] = count(after, ["verb"])
    tables["Skip 后回答：结局"] = count(after, ["大类"])
    tables["Skip 后回答：verb × 结局"] = count(after, ["verb", "大类"])
    re_order = after[after["verb"].isin(ORDERS)]
    tables["Skip 后再开单：结局"] = count(re_order, ["大类"])
    tables["Skip 后再开单：被拒原因"] = count(re_order[re_order["被拒原因"] != ""], ["被拒原因"])
    tables["Skip 后再开单：list 有没有换 × 结局"] = count(re_order, ["与上一次被拒的 list 相比", "大类"])
    tables["Skip 后再开单：第几次回答 × 结局"] = count(re_order, ["第几次回答", "大类"])
    ran = re_order[re_order["结局"] == "执行"]
    first = d[(d["第几次回答"] == 1) & d["verb"].isin(ORDERS) & (d["结局"] == "执行")]
    all_run = d[d["verb"].isin(ORDERS) & (d["结局"] == "执行")]
    cmp_rows = []
    for label, g in (("Skip 提示语之后执行的开单 / 体检", ran), ("第一次回答就执行的开单 / 体检", first),
                     ("全部执行的开单 / 体检", all_run)):
        n = len(g)
        cmp_rows.append({"组": label, "执行次数": n, "至少一项有结果": int((g["有结果的项数"] > 0).sum()),
                         "至少一项有结果 %": round(100.0 * float((g["有结果的项数"] > 0).mean()), 1) if n else None,
                         "执行项数": int(g["执行项数"].sum()), "有结果的项数": int(g["有结果的项数"].sum()),
                         "not available 项数": int(g["not available 项数"].sum()),
                         "not available %": round(100.0 * g["not available 项数"].sum() / g["执行项数"].sum(), 1) if n else None})
    tables["对照：Skip 后执行 vs 第一次就执行"] = pd.DataFrame(cmp_rows)
    pt = per_turn(d)
    tables["至少一次 Skip 的回合：结局"] = count(pt, ["回合结局"])
    for k, v in tables.items():
        print(f"\n--- {k}")
        with pd.option_context("display.width", 220, "display.max_columns", 20, "display.max_colwidth", 60):
            print(v.to_string(index=False))
    n = len(after)
    got = int((ran["有结果的项数"] > 0).sum())
    print(f"\nANSWER: of {n} answers after the Skip message, {len(re_order)} ordered tests or an examination again; "
          f"{len(ran)} of them were run; {got} returned at least one result "
          f"({100.0 * got / n:.1f}% of {n}, {100.0 * got / max(1, len(re_order)):.1f}% of the re-orders, "
          f"{100.0 * got / max(1, len(ran)):.1f}% of those run).")
    if a.xlsx:
        with pd.ExcelWriter(a.xlsx, engine="openpyxl") as xw:
            start = 0
            for k, v in tables.items():
                pd.DataFrame([[k]]).to_excel(xw, sheet_name="汇总", index=False, header=False, startrow=start)
                v.to_excel(xw, sheet_name="汇总", index=False, startrow=start + 1)
                start += len(v) + 4
            pt.to_excel(xw, sheet_name="每个回合（至少一次 Skip）", index=False)
            after.drop(columns=["Skip 提示语之后"]).to_excel(xw, sheet_name="每次回答（Skip 提示语后）", index=False)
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
