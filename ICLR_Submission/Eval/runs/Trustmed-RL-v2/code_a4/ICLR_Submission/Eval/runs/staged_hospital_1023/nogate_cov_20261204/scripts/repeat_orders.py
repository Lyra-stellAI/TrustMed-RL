"""repeat_orders.py RUN_NAME [--xlsx FILE] — the orders the environment refused because the category (or body system)
had been ordered already: what had that item returned the first time, and what did the doctor write when asking again.

Reads runs/<RUN_NAME>/<arm>/pass0/clean/trajectories.jsonl and dialogue.jsonl. No model, no scoring.
An item is "ordered again" when the environment answers "<item>: already ordered, skipped" (the whole answer is
refused when nothing else in it can run; otherwise the item is dropped and the rest of the order runs).
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
ARM = "trustmed-rl-qwen3-vl-8b-nocheck-search"
SKIP = re.compile(r"([^:;]+?): already ordered, skipped")


def rows_of(path: Path):
    if not path.is_file():
        return
    with open(path, encoding="utf-8") as f:          # the file object: a record may hold U+2028
        for line in f:
            if line.strip():
                yield json.loads(line)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--xlsx", type=Path, default=None)
    a = ap.parse_args()
    run = HERE / "runs" / a.run / ARM / "pass0" / "clean"
    recs = list(rows_of(run / "trajectories.jsonl"))
    # per case: item -> (workup turn of the first order, what it returned)
    first: dict[str, dict[str, tuple[int, str]]] = collections.defaultdict(dict)
    for rec in recs:
        case, k = rec["meta"]["pmcid"], 0
        for t in rec["turns"]:
            if t.get("phase") != "workup":
                continue
            k += 1
            for item, st in (t.get("staged") or {}).items():
                if item in first[case]:
                    continue
                of = (st or {}).get("of", 0)
                first[case][item] = (k, "Not available in record" if not of else
                                     "a result, nothing later on record" if (st or {}).get("closed") else
                                     "a result, a later one on record")
    # dialogue.jsonl holds one row per answer of the doctor. An answer was refused when the NEXT request of the same
    # step ends with a message "Rejected: <reason>" (as scripts/monitor.py reads it); the refused answer is the row before.
    out = []
    before: dict[tuple, str] = {}
    for d in rows_of(run / "dialogue.jsonl"):
        if d.get("agent") != "doctor" or "raw" not in d:
            continue
        key = (d["pmcid"], d.get("step"))
        why = str(((d.get("messages") or [{}])[-1]).get("text", ""))
        if d.get("phase") == "workup" and int(d.get("n_messages") or 1) > 1 and why.startswith("Rejected:"):
            raw = before.get(key, "")
            action = re.search(r"<action>(.*?)</action>", raw, re.S | re.I)
            think = re.sub(r"\s+", " ", re.sub(r"</?reasoning>", " ", re.sub(r"<action>.*", "", raw, flags=re.S | re.I))).strip()
            for n in SKIP.findall(why[len("Rejected:"):]):
                n = re.sub(r"^\s*nothing to execute:\s*", "", n).strip()
                turn0, got = first[d["pmcid"]].get(n, (None, "not found among the earlier orders"))
                out.append({"case": d["pmcid"], "step": d.get("step"), "item": n, "first_turn": turn0, "returned": got,
                            "whole_answer_refused": "nothing to execute" in why,
                            "action": (action.group(1).strip() if action else "")[:300], "reasoning": think[-600:]})
        before[key] = d.get("doctor_raw") or d.get("raw") or ""
    # an item dropped from an order whose other items ran: the note in the result of that turn
    for rec in recs:
        case = rec["meta"]["pmcid"]
        for t in rec["turns"]:
            if t.get("phase") != "workup" or t.get("verb") not in ("order_tests", "physical_examination"):
                continue
            for n in re.findall(r"^\[(.+?): already (?:ordered|examined)", str(t.get("observation") or ""), re.M):
                turn0, got = first[case].get(n.strip(), (None, "not found among the earlier orders"))
                out.append({"case": case, "step": t.get("turn"), "item": n.strip(), "first_turn": turn0, "returned": got,
                            "whole_answer_refused": False, "action": f"{t.get('verb')}: {', '.join(map(str, t.get('payload') or []))}"[:300],
                            "reasoning": re.sub(r"\s+", " ", str(t.get("think") or ""))[-600:]})
    if not out:
        print("no item was ordered again")
        return 0
    n_cases = len({r["case"] for r in out})
    print(f"{a.run}: {len(out)} times an item was ordered again, in {n_cases} of {len(recs)} cases")
    by = collections.Counter(r["returned"] for r in out)
    for k, v in by.most_common():
        print(f"  the first order had returned: {k:38s} {v:4d}  ({100 * v / len(out):.0f}%)")
    print("  whole answer refused (nothing else in it could run):", sum(r["whole_answer_refused"] for r in out))
    top = collections.Counter(r["item"] for r in out)
    print("  item                                              times   first order: Not available / a result")
    for item, v in top.most_common(12):
        na = sum(1 for r in out if r["item"] == item and r["returned"].startswith("Not available"))
        print(f"  {item:50s}{v:5d}   {na} / {v - na}")
    if a.xlsx:
        import pandas as pd
        df = pd.DataFrame(out).rename(columns={
            "case": "病例", "step": "步", "item": "重复开的项目", "first_turn": "第一次开在第几个workup turn",
            "returned": "第一次返回了什么", "whole_answer_refused": "整条回答被拒", "action": "模型这次写的action",
            "reasoning": "模型这次的reasoning（结尾600字符）"})
        summ = pd.DataFrame([{"重复开的项目": i, "次数": v,
                              "第一次是Not available": sum(1 for r in out if r["item"] == i and r["returned"].startswith("Not available")),
                              "第一次有结果": sum(1 for r in out if r["item"] == i and not r["returned"].startswith("Not available"))}
                             for i, v in top.most_common()])
        a.xlsx.parent.mkdir(parents=True, exist_ok=True)
        with pd.ExcelWriter(a.xlsx) as w:
            summ.to_excel(w, sheet_name="按项目汇总", index=False)
            df.to_excel(w, sheet_name="逐条", index=False)
        print("xlsx:", a.xlsx)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
