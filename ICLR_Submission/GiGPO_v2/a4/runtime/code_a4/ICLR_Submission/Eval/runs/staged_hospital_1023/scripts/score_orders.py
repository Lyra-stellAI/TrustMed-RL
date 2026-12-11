"""score_orders.py — did the doctor order what the case record holds? Offline; reads only what a run wrote.

    python score_orders.py <out dir> [<out dir> ...] [--json FILE] [--items]

An <out dir> is one written through scripts/run_luna.py: `trajectories.jsonl` (the frozen record) and
`order_audit.jsonl` (the launcher's per-episode audit). No model, no network, no episode is run.

WHAT IS COUNTED

Every item of a `physical_examination` or `order_tests` action that was executed carries its outcome in the
record (`turns[].staged[item]`, written by staged_consult.StagedEnv.execute):

    hit           stage >= 1                 the order returned something
    unavailable   of == 0                    the case record holds nothing under that order
    nothing new   of >= 1 and stage == 0     on record, but already returned (by a panel, by another order of the
                                             same study, or no later result is left)

An item the environment left out of an action is in `turns[].notes` and is counted apart, by reason:
not on the menu, not on the list, already used, no test chosen, over the cap. A category named in the first half
of a two-level order that is not on the menu (or is over the cap) never reaches the action: it is in
`turns[].test_listing[].unknown` / `.unlisted` and counted as `listing_not_on_menu` / `listing_over_cap`.
A whole action that was refused is a turn of verb `invalid` (`noop` = the rules refused it; otherwise a format
failure); the reasons its refusal gives are counted as `refused_<reason>`.

Three questions, at an order level where a category is named first and a test chosen inside it:

  category step   of the categories the doctor named in an order, how many hold, in this case, at least one
                  order that returns something
  test step       of the tests chosen inside such a category, how many were hits
  recall          of the case's record units (a record; at order level "hospital" one measured value of a
                  laboratory report), how many had been returned when the episode ended. A record dated before
                  the presentation is shown upfront with the history at no order: it is counted apart, never as
                  "not returned" and not in the denominator.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ITEM_SEP = ": "
EXAM_L1 = "Physical Examination"
OTHER = "Other test in this category"
OUTCOMES = ("hit", "unavailable", "nothing_new")
REASONS = (("not on the menu", "not_on_menu"), ("not on the list", "not_on_list"), ("already", "already_used"),
           ("no test chosen", "no_test_chosen"), ("at most", "over_cap"))


def outcome(report: dict | None) -> str:
    if not report:
        return "unreported"
    if report.get("answered_by"):
        return "answered_by_other"
    if int(report.get("stage") or 0) >= 1:
        return "hit"
    return "unavailable" if int(report.get("of") or 0) == 0 else "nothing_new"


def split_item(item: str) -> tuple[str, str | None]:
    pair, sep, test = item.partition(ITEM_SEP)
    return (pair, test) if sep and test else (item, None)


def note_reason(note: str) -> str:
    for needle, name in REASONS:
        if needle in note:
            return name
    return "other"


def live_categories(audit: dict) -> set[str]:
    """The test categories (lower case) under which this case holds at least one order that returns something."""
    out = set()
    for key in audit.get("items_with_records", ()):
        if key.startswith("test:"):
            out.add(split_item(key[5:])[0])
    return out


def score_episode(rec: dict, audit: dict | None) -> dict:
    level = rec.get("budgets", {}).get("order_level", "pair")
    two_level = level in ("test", "hospital")
    live = live_categories(audit) if audit else None
    tests = collections.Counter()
    exams = collections.Counter()
    left_out = collections.Counter()
    other = collections.Counter()
    cat = collections.Counter()
    in_right = collections.Counter()
    items: list[dict] = []
    refused = collections.Counter()
    listings = 0
    for t in rec["turns"]:
        verb = t["verb"]
        if verb == "invalid":
            if t.get("phase") != "history":
                refused["rule_refusal" if t.get("noop") else "format_failure"] += 1
                # a list of which nothing could be executed: the reasons are in the refusal itself
                for part in str(t.get("error") or "").split("; "):
                    if note_reason(part) != "other":
                        left_out["refused_" + note_reason(part)] += 1
            continue
        if verb not in ("order_tests", "physical_examination"):
            continue
        staged = t.get("staged") or {}
        named: dict[str, list[str]] = {}
        for shown in t.get("test_listing") or []:
            listings += 1
            for c in shown.get("categories", ()):
                named.setdefault(c, [])
            # named in the first half of the order and never listed: not a category of the menu, or over the cap
            left_out["listing_not_on_menu"] += len(shown.get("unknown") or ())
            left_out["listing_over_cap"] += len(shown.get("unlisted") or ())
        for item in t["payload"]:
            what = outcome(staged.get(item))
            is_exam = verb == "physical_examination" or item.startswith(EXAM_L1 + "/")
            (exams if is_exam else tests)[what] += 1
            pair, test = split_item(item)
            if not is_exam:
                named.setdefault(pair, []).append(what)
                if test == OTHER:
                    other[what] += 1
            items.append({"turn": t["turn"], "kind": "examination" if is_exam else "test", "item": item,
                          "outcome": what, "stage": (staged.get(item) or {}).get("stage"),
                          "of": (staged.get(item) or {}).get("of")})
        for note in t.get("notes") or []:
            left_out[note_reason(note)] += 1
            items.append({"turn": t["turn"], "kind": "left out", "item": note, "outcome": note_reason(note)})
        if verb == "order_tests" and live is not None:
            for pair, outs in named.items():
                if pair.startswith(EXAM_L1 + "/"):
                    continue
                right = pair.lower() in live
                cat["named"] += 1
                cat["right"] += right
                if right and two_level:
                    in_right["categories"] += 1
                    in_right["chosen"] += len(outs)
                    in_right["hit"] += sum(1 for o in outs if o == "hit")
                    in_right["with_a_hit"] += any(o == "hit" for o in outs)
    out = {"case": rec["meta"]["pmcid"], "order_level": level,
           "outcome": rec["metrics"].get("outcome"), "final": rec["metrics"].get("final_answer"),
           "workup_turns": rec["metrics"].get("workup_turns"),
           "test_items": dict(tests), "test_items_total": sum(tests.values()),
           "exam_items": dict(exams), "exam_items_total": sum(exams.values()),
           "left_out": dict(left_out), "refused_actions": dict(refused), "test_lists_shown": listings,
           "other_line": dict(other), "categories": dict(cat), "in_right_categories": dict(in_right),
           "items": items}
    if audit:
        recs = [r for r in audit["records"] if r["l1"] != "Physical_Examination"]
        asked = [r for r in recs if not r["prior"]]
        units = sum(r["units"] for r in asked)
        got = sum(min(len(r["returned"]), r["units"]) for r in asked)
        out["recall"] = {
            "test_records": len(recs), "shown_upfront": len(recs) - len(asked),
            "records_to_order": len(asked), "records_fully_returned": sum(1 for r in asked if len(r["returned"]) >= r["units"]),
            "records_partly_returned": sum(1 for r in asked if 0 < len(r["returned"]) < r["units"]),
            "units": units, "units_returned": got, "unit_recall": round(got / units, 4) if units else None}
        out["not_returned"] = [{"name": r["name"], "category": f'{r["l1"]}/{r["category"]}', "picture": r["picture"],
                                "units": r["units"], "returned": len(r["returned"]),
                                "orders": r["orders"] or [k.split(":", 1)[1] for k, _, _ in r["items"]]}
                               for r in asked if len(r["returned"]) < r["units"]]
        out["unlinked"] = len(audit.get("unlinked") or [])
    return out


def load(out_dir: Path) -> list[dict]:
    audits: dict[str, dict] = {}
    path = out_dir / "order_audit.jsonl"
    if path.is_file():
        for line in path.open(encoding="utf-8"):
            if line.strip():
                a = json.loads(line)
                if "records" in a:
                    audits[a["pmcid"]] = a                        # a resumed case: the last line wins
    scored = []
    for line in (out_dir / "trajectories.jsonl").open(encoding="utf-8"):
        if line.strip():
            rec = json.loads(line)
            scored.append(score_episode(rec, audits.get(rec["meta"]["pmcid"])))
    return scored


def pooled(scored: list[dict]) -> dict:
    n = len(scored)
    tests, exams, left, cat, inr, other, refused = (collections.Counter() for _ in range(7))
    units = got = 0
    for s in scored:
        tests.update(s["test_items"]); exams.update(s["exam_items"]); left.update(s["left_out"])
        cat.update(s["categories"]); inr.update(s["in_right_categories"]); other.update(s["other_line"])
        refused.update(s["refused_actions"])
        units += (s.get("recall") or {}).get("units", 0)
        got += (s.get("recall") or {}).get("units_returned", 0)

    def share(a: int, b: int):
        return round(a / b, 4) if b else None

    t, e = sum(tests.values()), sum(exams.values())
    return {"episodes": n,
            "test_items": dict(tests), "test_items_per_episode": round(t / n, 2) if n else None,
            "test_unavailable_share": share(tests["unavailable"], t), "test_hit_share": share(tests["hit"], t),
            "exam_items": dict(exams), "exam_items_per_episode": round(e / n, 2) if n else None,
            "exam_unavailable_share": share(exams["unavailable"], e),
            "all_items_unavailable_share": share(tests["unavailable"] + exams["unavailable"], t + e),
            "left_out": dict(left), "refused_actions": dict(refused), "other_line": dict(other),
            "categories_named": cat["named"], "right_category_share": share(cat["right"], cat["named"]),
            "tests_chosen_in_right_categories": inr["chosen"],
            "hit_share_in_right_categories": share(inr["hit"], inr["chosen"]),
            "right_categories_with_a_hit": share(inr["with_a_hit"], inr["categories"]),
            "units": units, "units_returned": got, "unit_recall": share(got, units)}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out_dirs", nargs="+", type=Path)
    p.add_argument("--json", type=Path, help="write {dir: {pooled, episodes}} here")
    p.add_argument("--items", action="store_true", help="print every ordered item of every episode")
    a = p.parse_args()
    result = {}
    for d in a.out_dirs:
        scored = load(d)
        result[str(d)] = {"pooled": pooled(scored), "episodes": scored}
        print(f"== {d}")
        for k, v in result[str(d)]["pooled"].items():
            print(f"   {k}: {v}")
        if a.items:
            for s in scored:
                print(f"   -- {s['case']} ({s['order_level']}) -> {s['outcome']}: {str(s['final'])[:90]}")
                for it in s["items"]:
                    tail = f" (stage {it['stage']} of {it['of']})" if it.get("of") is not None else ""
                    print(f"      turn {it['turn']:>2} {it['kind']:<11} {it['outcome']:<12} {it['item']}{tail}")
                for r in s.get("not_returned", []):
                    print(f"      NOT RETURNED {r['returned']}/{r['units']} {r['category']} | {r['name']} | by: {r['orders'][:4]}")
    if a.json:
        a.json.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        print("written", a.json)


if __name__ == "__main__":
    main()
