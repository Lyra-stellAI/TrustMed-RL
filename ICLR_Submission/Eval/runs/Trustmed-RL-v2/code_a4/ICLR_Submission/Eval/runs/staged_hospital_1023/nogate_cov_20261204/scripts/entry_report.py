"""entry_report.py LABEL=RUN_DIR[,RUN_DIR...] ... [--also RUN_DIR,...] [--list] -- what the order-set model changed.

    python entry_report.py rsi=runs/one_case/rsi_nosearch_p0,runs/one_case/rsi_nosearch_p1 --also runs/one_case/nosearch_p0

For runs of `nogate_run.py --arm decision` (order_entry.jsonl: one row per order of tests or examination the doctor
wrote): how often the model's list replaced the doctor's, and what became of the items — the doctor's items the
model left out, and the items the model ordered that the doctor had not written. No model is called.

Whether the record holds anything under a category is read off the runs themselves: a category holds data when
some run of that case (the arms given, plus --also) got a result for it, is empty when every run of it returned
"Not available in record.", and is "never run" otherwise. So the split is exact only for categories some run
executed.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report                                                   # noqa: E402

DASH = re.compile(r"\s+[—–-]\s+")


def rows(run: Path):
    path = run / "order_entry.jsonl"
    if path.is_file():
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)


def wrote(action: str) -> list[str]:
    """The names in the doctor's own action, each without the description after its dash."""
    body = action.split(":", 1)[1] if ":" in action else ""
    return [DASH.split(x.strip())[0].strip() for x in re.split(r"[,;]", body) if x.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+", help="LABEL=RUN_DIR[,RUN_DIR...]")
    ap.add_argument("--also", default="", help="more run directories, read only for what the record holds")
    ap.add_argument("--list", action="store_true", help="one line per order")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    arms = {s.partition("=")[0]: [Path(d) for d in s.partition("=")[2].split(",") if d] for s in a.arms}
    every = [d for ds in arms.values() for d in ds] + [Path(d) for d in a.also.split(",") if d]
    seen, got = collections.Counter(), collections.Counter()    # (case, verb, item lower) -> runs of it / with a result
    for run in every:
        for rec in report.records(run):
            e = report.episode(rec)
            for _, verb, item, what in e["items"]:
                if what in ("new", "empty"):
                    seen[(e["case"], verb, item.lower())] += 1
                    got[(e["case"], verb, item.lower())] += what == "new"

    def holds(case, verb, item) -> str:
        key = (case, verb, item.lower())
        return "holds data" if got[key] else ("empty in record" if seen[key] else "never run or not on the list")

    kinds = ("holds data", "empty in record", "never run or not on the list")
    for label, runs in arms.items():
        n = collections.Counter()
        left, added = collections.Counter(), collections.Counter()
        lines = []
        for run in runs:
            for r in rows(run):
                n["orders"] += 1
                n[r["kept"]] += 1
                n["errors"] += bool(r.get("error"))
                mine = wrote(str(r.get("doctor_action") or ""))
                n["doctor_items"] += len(mine)
                if r["kept"] != "entry":
                    lines.append((run.name, r, mine, [], []))
                    continue
                names = list(r.get("names") or [])
                n["model_items"] += len(names)
                low = {x.lower() for x in mine}
                out = [x for x in mine if x.lower() not in {y.lower() for y in names}]
                new = [x for x in names if x.lower() not in low]
                n["same"] += not out and not new
                for x in out:
                    left[holds(r["pmcid"], r["verb"], x)] += 1
                for x in new:
                    added[holds(r["pmcid"], r["verb"], x)] += 1
                lines.append((run.name, r, mine, out, new))
        print(f"\n{label}: {len(runs)} run(s), {n['orders']} orders and examinations written by the doctor")
        print(f"  the model's item list was run: {n['entry']} (same items as the doctor's in {n['same']}, different in "
              f"{n['entry'] - n['same']})   |  model ordered nothing of that kind, doctor's list run: {n['doctor']}"
              f"   |  errors: {n['errors']}")
        if n["entry"]:
            print(f"  in the replaced ones: the doctor had written {sum(len(m) for _, r, m, _, _ in lines if r['kept'] == 'entry')} "
                  f"items, the model ordered {n['model_items']} (after the limit of one order)")
        print("  doctor's items the model left out:   " + ", ".join(f"{k} {left[k]}" for k in kinds))
        print("  items the model added on its own:    " + ", ".join(f"{k} {added[k]}" for k in kinds))
        # every executed item, by whose list it came from (the model's, or the doctor's where the model ordered none)
        src = collections.Counter()
        for run in runs:
            whose = {(r["pmcid"], r["step"]): r["kept"] for r in rows(run)}
            for rec in report.records(run):
                for t in rec["turns"]:
                    if t.get("phase") == "history" or t.get("verb") not in ("order_tests", "physical_examination"):
                        continue
                    who = "model" if whose.get((rec["meta"]["pmcid"], t["turn"])) == "entry" else "doctor"
                    staged = t.get("staged") or {}
                    for it in staged:
                        src[(who, t["verb"], report.outcome(it, staged, str(t.get("observation") or "")))] += 1
        for verb, word in (("order_tests", "test categories run"), ("physical_examination", "examination systems run")):
            print(f"  {word + ':':<38}" + "   |   ".join(
                f"from the {who}'s list: with result {src[(who, verb, 'new')]}, not available {src[(who, verb, 'empty')]}"
                for who in ("model", "doctor")))
        if a.list:
            for run, r, mine, out, new in lines:
                top = ", ".join(f"{k.split('/')[-1][:22]} {v:.2f}" for k, v in list((r.get("top") or {}).items())[:3])
                print(f"    {run:<22} step {r['step']:<3} {r['verb'][:5]} {r['kept']:<6} doctor: {mine}")
                print(f"    {'':<22} {'':<8} model: {r.get('names')}   left out: {out}   added: {new}   [{top}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
