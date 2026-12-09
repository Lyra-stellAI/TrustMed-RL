"""report.py LABEL=RUN_DIR[,RUN_DIR...] ... [--cases FILE|a,b] [--xlsx OUT] [--list] [--cats] -- what was ordered, and what came back.

    python report.py own=runs/own_p0,runs/own_p1 decision=runs/decision_p0 bank=BANK

No model is called. One row per arm: means per episode, over every trajectories.jsonl under the run directories
given for it. `BANK` stands for the three bank passes of the same checkpoint in the FROZEN environment
(runs/baselines_v2bank/qwen3-vl-8b-gigpo-seed2-v7/pass{0,1,2}/clean) — another environment (whole record at once,
74 categories, 4 per order, integrity gate, gpt-4.1-mini patient): a reference, not a paired control.
--cases keeps only these case ids (default: the cases of the first arm, so every arm is read on the same cases).
--list adds one row per episode; --cats adds, per arm, every category ordered with how it ended.

Columns, per episode (test categories; the same words as cat_workup_20261202/report.py):
  turns   workup turns used, the final one included
  orders  turns that ran an order of tests
  ran     categories the environment executed
  new     returned a result                                  <- "available"
  empty   "Not available in record."                         <- the record holds nothing under the category
  again   a used category named again (skipped), or one whose results had all been returned
  over    named beyond the limit of one order, not executed
  unk     named but not on the order list, not executed
  pe ran / new / empty   the same three for examination systems
  search  literature searches made      consult  specialist readings      gate  integrity-check turns
  mism    answers that abstained for a mismatch (refused where there is no gate; a gate verdict counts too)
  retry   workup answers the environment refused and had written again (0 where the run kept no dialogue: the bank)
  lost    turns in which nothing was executed (every answer refused)
  final   how the episode ended
--trace prints every episode turn by turn: what was ordered and how each item ended.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import statistics
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parents[3]                      # Eval/runs
BANK = [RUNS / "baselines_v2bank" / "qwen3-vl-8b-gigpo-seed2-v7" / f"pass{i}" / "clean" for i in range(3)]
COLS = ("turns", "orders", "ran", "new", "empty", "again", "over", "unk", "pe_ran", "pe_new", "pe_empty", "search",
        "consult", "gate", "mism", "retry", "lost")
ACTION = re.compile(r"<action>(.*?)</action>", re.S | re.I)
MISMATCH = re.compile(r"\s*(?:abstention\s*[:：]\s*)?mismatch(?!\w)", re.I)
OVER = re.compile(r"at most \d+ (?:test categories )?per action: (.+?) not taken")
SKIPPED = re.compile(r"^\[?(.+?): already (?:ordered|examined)", re.M)
UNKNOWN = re.compile(r"^\[?(.+?): not on the menu, skipped", re.M)
ZH = {"new": "有结果", "empty": "记录中没有", "again": "重复（无新结果）", "over": "超出每单上限，未执行",
      "unk": "不在检查目录中，未执行", "?": "未识别"}
WORD = {"new": "RESULT", "empty": "not available", "again": "again, nothing new", "?": "?"}


def records(run: Path):
    path = run / "trajectories.jsonl"
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as fh:
        for line in fh:                                          # the file object: never splitlines (U+2028)
            if line.strip():
                yield json.loads(line)


def mismatches(run: Path) -> tuple[dict[str, int], dict[str, int]] | None:
    """From the run's dialogue, per case: the doctor's workup answers that abstained for a mismatch (refused where
    there is no gate), and the workup answers the environment refused and had written again (a second answer for
    the same step)."""
    path = run / "dialogue.jsonl"
    if not path.is_file():
        return None
    out: dict[str, int] = collections.Counter()
    answers: dict[tuple, int] = collections.Counter()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("agent") == "doctor" and r.get("phase") == "workup":
                answers[(r["pmcid"], r.get("step"))] += 1
                m = ACTION.search(r.get("doctor_raw") or r.get("raw") or "")
                if m and MISMATCH.match(m.group(1)):
                    out[r["pmcid"]] += 1
    again: dict[str, int] = collections.Counter()
    for (case, _), n in answers.items():
        again[case] += n - 1
    return out, again


def outcome(item: str, staged: dict | None, text: str) -> str:
    """new / empty / again for one executed item: from the environment's own stage report when the record has
    one (the staged environment), from the result lines otherwise (the frozen environment)."""
    if staged and item in staged:
        s = staged[item]
        return "new" if int(s.get("stage") or 0) >= 1 else ("empty" if int(s.get("of") or 0) == 0 else "again")
    name = re.escape(item)
    if re.search(rf"^{name}: Not available in (?:the )?record\.?\s*$", text, re.M | re.I):
        return "empty"
    if re.search(rf"^\[?{name}: already", text, re.M | re.I):
        return "again"
    return "new" if re.search(rf"^{name}(?: — |: )", text, re.M | re.I) else "?"


def episode(rec: dict, said: tuple[dict[str, int], dict[str, int]] | None = None) -> dict:
    c = collections.Counter()
    items: list[tuple[int, str, str, str]] = []                  # (workup turn, verb, item, how it ended)
    steps: list[tuple[int | str, str]] = []                      # (workup turn, what happened in it), for --trace
    for t in rec["turns"]:
        verb = t.get("verb")
        if t.get("phase") == "history" or verb == "begin_workup":
            continue
        if verb == "gate_verdict":
            c["gate"] += 1
            steps.append(("", f"(integrity check: {t.get('payload')})"))
            continue
        c["turns"] += 1
        text, staged = str(t.get("observation") or ""), t.get("staged")
        notes = "\n".join(map(str, t.get("notes") or [])) or "\n".join(re.findall(r"^\[(.*)\]$", text, re.M))
        if verb in ("order_tests", "physical_examination"):
            pe = verb == "physical_examination"
            pre = "pe_" if pe else ""
            ran = list(staged) if staged else [str(x) for x in (t.get("payload") or [])]
            if not pe:
                c["orders"] += 1
            said_now = []
            for it in ran:
                what = outcome(it, staged, text)
                c[pre + "ran"] += 1
                c[pre + what if what != "?" else "unread"] += 1
                items.append((c["turns"], verb, it, what))
                said_now.append(f"{it} [{WORD[what]}]")
            aside = []
            for key, found, label in (("again", SKIPPED.findall(notes), "named again, skipped"),
                                      ("over", OVER.findall(notes), "over the limit, not run"),
                                      ("unk", UNKNOWN.findall(notes), "not on the order list, not run")):
                for it in found:
                    c[pre + key] += 1                            # the pe_ ones are kept off the table
                    items.append((c["turns"], verb, it, key))
                if found:
                    aside.append(f"{label}: " + ", ".join(found))
            steps.append((c["turns"], f"{verb}: " + (", ".join(said_now) or "(nothing run)") +
                          ("".join(f"\n{'':<9}{{{a}}}" for a in aside))))
        else:
            if verb == "search":
                c["search"] += 1
            elif verb == "consult_specialist":
                c["consult"] += 1
            elif verb == "invalid":
                c["lost"] += 1
            body = t.get("payload")
            body = ", ".join(map(str, body)) if isinstance(body, list) else ("" if body is None else str(body))
            steps.append((c["turns"], "(answer refused: turn lost)" if verb == "invalid" else f"{verb}: {body}".rstrip(": ")))
    f = rec.get("final") or {}
    kind = f.get("kind") or "?"
    if kind == "defer_to_human":
        kind = "abstain: " + ("mismatch" if "mismatch" in str(f.get("reason")) else str(f.get("reason"))[:24])
    case = rec["meta"]["pmcid"]
    # with the run's dialogue on file: every answer that abstained for a mismatch; without: did it end on one
    c["mism"] = said[0].get(case, 0) if said is not None else int(kind == "abstain: mismatch")
    if said is not None and f.get("gate") and kind == "abstain: mismatch":
        c["mism"] += 1                                           # a gate verdict is no workup answer
    c["retry"] = said[1].get(case, 0) if said is not None else 0
    return {"case": case, **{k: c[k] for k in COLS}, "unread": c["unread"], "final": kind,
            "diagnosis": f.get("diagnosis") or "", "items": items, "steps": steps}


def mean(xs: list[float]) -> float:
    return statistics.fmean(xs) if xs else float("nan")


def by_category(eps: list[tuple[str, dict]]) -> list[tuple[str, collections.Counter]]:
    tab: dict[str, collections.Counter] = {}
    for _, e in eps:
        for _, verb, item, what in e["items"]:
            name = item if verb == "order_tests" else f"physical examination: {item}"
            tab.setdefault(name, collections.Counter())[what] += 1
    return sorted(tab.items(), key=lambda kv: (-sum(kv[1].values()), kv[0]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+", help="LABEL=RUN_DIR[,RUN_DIR...]; RUN_DIR `BANK` = the three bank passes")
    ap.add_argument("--cases")
    ap.add_argument("--xlsx", type=Path)
    ap.add_argument("--list", action="store_true", help="also one row per episode")
    ap.add_argument("--cats", action="store_true", help="also, per arm, every category ordered and how it ended")
    ap.add_argument("--trace", action="store_true", help="also every episode turn by turn")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    arms: dict[str, list[tuple[str, dict]]] = {}
    keep: set[str] | None = None
    if a.cases:
        p = Path(a.cases)
        keep = set(p.read_text(encoding="utf-8").split()) if p.is_file() else set(a.cases.split(","))
    for spec in a.arms:
        label, _, dirs = spec.partition("=")
        runs = []
        for d in dirs.split(","):
            runs += BANK if d == "BANK" else [Path(d)]
        eps = []
        for run in runs:
            said = mismatches(run)
            eps += [(run.parent.name + "/" + run.name if run in BANK else run.name, episode(r, said))
                    for r in records(run)]
        if keep is None:
            keep = {e["case"] for _, e in eps}
        arms[label] = [(run, e) for run, e in eps if e["case"] in keep]
    head = f"{'arm':<16}{'n':>4} " + "".join(f"{c.replace('_', ' '):>9}" for c in COLS) + "  final"
    print(head)
    print("-" * len(head))
    for label, eps in arms.items():
        rows = [e for _, e in eps]
        finals = collections.Counter(e["final"] for e in rows)
        print(f"{label:<16}{len(rows):>4} " + "".join(f"{mean([e[c] for e in rows]):>9.2f}" for c in COLS) +
              "  " + ", ".join(f"{k} {v}" for k, v in finals.most_common()))
        unread = sum(e["unread"] for e in rows)
        if unread:
            print(f"{'':<16}     ({unread} executed item(s) whose result line was not recognised: counted in ran only)")
    if a.list:
        for label, eps in arms.items():
            print(f"\n{label}")
            for run, e in eps:
                print(f"  {run:<22}{e['case']:<12}" + "".join(f"{e[c]:>7}" for c in COLS) + f"  {e['final']}: {e['diagnosis'][:60]}")
    if a.cats:
        for label, eps in arms.items():
            print(f"\n{label}: categories named in {len(eps)} episode(s)   [new / empty / again / over-limit / not on list]")
            for name, k in by_category(eps):
                print(f"  {name:<58}{k['new']:>5}{k['empty']:>7}{k['again']:>7}{k['over']:>7}{k['unk']:>7}")
    if a.trace:
        for label, eps in arms.items():
            for run, e in eps:
                print(f"\n{label} | {run} | {e['case']}")
                for n, what in e["steps"]:
                    print(f"  {n!s:>3}  {what}")
    if a.xlsx:
        from openpyxl import Workbook
        wb = Workbook()
        names = {"turns": "检查阶段轮数", "orders": "下检查单的次数", "ran": "执行的检查类别数", "new": "有结果的类别数",
                 "empty": "记录中没有的类别数", "again": "重复下单的类别数", "over": "超出每单上限未执行",
                 "unk": "不在检查目录中未执行", "pe_ran": "体格检查项数",
                 "pe_new": "体检有结果", "pe_empty": "体检记录中没有", "search": "文献检索次数", "consult": "专科会诊次数",
                 "gate": "完整性检查轮数", "mism": "以“不匹配”弃权的次数", "retry": "被拒后重写的回答数", "lost": "无效轮数"}
        ws = wb.active
        ws.title = "各组平均"
        ws.append(["组别", "运行次数"] + [names[c] for c in COLS])
        for label, eps in arms.items():
            rows = [e for _, e in eps]
            ws.append([label, len(rows)] + [round(mean([e[c] for e in rows]), 2) for c in COLS])
        ws = wb.create_sheet("每次运行")
        ws.append(["组别", "运行", "病例"] + [names[c] for c in COLS] + ["结局", "诊断"])
        for label, eps in arms.items():
            for run, e in eps:
                ws.append([label, run, e["case"]] + [e[c] for c in COLS] + [e["final"], e["diagnosis"]])
        ws = wb.create_sheet("逐条下单")
        ws.append(["组别", "运行", "病例", "检查阶段第几轮", "动作", "类别 / 体检项", "结果"])
        for label, eps in arms.items():
            for run, e in eps:
                for turn, verb, item, what in e["items"]:
                    ws.append([label, run, e["case"], turn, verb, item, ZH[what]])
        ws = wb.create_sheet("逐轮过程")
        ws.append(["组别", "运行", "病例", "检查阶段第几轮", "这一轮做了什么（每项后面是结果）"])
        for label, eps in arms.items():
            for run, e in eps:
                for n, what in e["steps"]:
                    ws.append([label, run, e["case"], n, re.sub(r"\n\s+", "  ", what)])
        ws = wb.create_sheet("按类别汇总")
        ws.append(["组别", "类别 / 体检项", "被点名次数", "有结果", "记录中没有", "重复（无新结果）", "超出每单上限，未执行",
                   "不在检查目录中，未执行"])
        for label, eps in arms.items():
            for name, k in by_category(eps):
                ws.append([label, name, sum(k.values()), k["new"], k["empty"], k["again"], k["over"], k["unk"]])
        for sheet in wb.worksheets:
            for col in sheet.columns:
                sheet.column_dimensions[col[0].column_letter].width = min(60, max(10, max(len(str(c.value or "")) for c in col) + 2))
        a.xlsx.parent.mkdir(parents=True, exist_ok=True)
        wb.save(a.xlsx)
        print(f"\n{a.xlsx}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
