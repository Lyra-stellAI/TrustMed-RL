"""What the environment would return, order by order, over every case of this run root — offline, no episode run.

Each adapted profile is parsed exactly as an episode parses it at order level "hospital" (same catalogue, same
picture manifest), and the release plan is read: which orders return which record, how much one order returns,
what only the last line of a category returns, and how many order items a doctor needs for all of a case.

    python audit_orders.py            -> prints the summary, writes ../data/order_audit.json
    python audit_orders.py --catalog ../data/hospital_catalog_coarse.json --out ../data/order_audit_coarse.json
                                      -> the same over another catalogue (its .audit.json beside it)
"""
import argparse
import collections
import json
import statistics
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[2] / "code"
PROFILES = HERE.parent / "data" / "staged_profiles.jsonl"
IMAGES = HERE.parents[3] / "Image"
sys.stdout.reconfigure(encoding="utf-8")
sys.dont_write_bytecode = True
sys.path.insert(0, str(CODE))

import hospital_catalog as H    # noqa: E402
import sp_consult as S          # noqa: E402
import staged_consult as G      # noqa: E402

_p = argparse.ArgumentParser()
_p.add_argument("--catalog", type=Path, default=H.DEFAULT_PATH)
_p.add_argument("--out", type=Path, default=HERE.parent / "data" / "order_audit.json")
ARGS = _p.parse_args()
G.install(later_hint=True, order_level="hospital", catalog=ARGS.catalog)
catalog = H.load(ARGS.catalog)
_audit = ARGS.catalog.with_suffix(".audit.json")
GROUPS = set(json.loads(_audit.read_text(encoding="utf-8"))["list"].get("orders that name a group", ())
             if _audit.is_file() else ())          # the orders that return a record by the words of its name
cfg = S.Config(profiles=PROFILES, out=Path(tempfile.mkdtemp(prefix="audit_")), prompt_version=3, prompt_contract=3,
               menu_version=2, allow_defer=True, post_baseline=True, rule_violation="noop", refusal_text="terse",
               max_asks=10, max_workup_turns=20, max_searches=3, min_asks=0, min_workup_actions=0, corrupt_rate=0.0,
               panel_assets=IMAGES / "panel_assets.parquet", panel_assets_dir=IMAGES, panel_policy="crops_only")
TEST_L1 = {l1 for l1, _, _ in S.TEST_SECTIONS.values()}
EXAM = S.PE_VIRTUAL_L1 + "/"                    # a record read by hand as a finding of the physical examination
max_categories, max_tests = G.order_caps()

seen: dict = {}
_file = G.file_by_order


def _keep(ep, kept, cat):                       # the (profile item, record) pairs an episode is built from
    seen["kept"] = list(kept)
    return _file(ep, kept, cat)


G.file_by_order = _keep                         # ... for a record's name as the profile writes it (list_last_line.py)


def pair_of(label: str) -> str:
    return label.split(H.ITEM_SEP, 1)[0]


def bucket(n: int, top: int) -> str:
    return str(n) if n < top else f"{top}+"


n = collections.Counter()
reach = collections.Counter()
per_record = collections.Counter()              # orders that return one record
per_order = collections.Counter()               # records one order holds in one case (all its time points)
per_stage = collections.Counter()               # records one order returns at once (one time point)
last_line = collections.Counter()               # records one last-line order holds in one case
last_homes = collections.Counter()              # categories whose last line returns one such record
of_order: dict[str, collections.Counter] = {}   # order -> the names of the records it returns, counted
cases_of: dict[str, set] = {}                   # order -> the cases it returns a record in
last_names: dict[tuple, list] = {}              # (section, name) of a record only a last line returns -> its categories
exam_names: dict[tuple, list] = {}              # (section, name) of a record the examination returns -> the examinations
big: list[tuple] = []
need_items: list[int] = []
need_actions: list[int] = []
listed_share: list[float] = []
for row in G.load_profiles(PROFILES):
    ep = S.parse_profile(row, cfg)
    written = {r.rid: H._clean(item.get("test_name")) for item, r in seen["kept"]}
    tests = [r for r in ep.records if r.l1 in TEST_L1]
    n["cases"] += 1
    n["test records"] += len(tests)
    n["not returned by any order"] += len(ep.unlinked)
    n["reports returned line by line"] += len(ep.lines)
    n["lines of those reports"] += sum(len(v) for v in ep.lines.values())
    if not tests:
        n["cases without a test record"] += 1
        continue
    name = {r.rid: r.name for r in tests}
    by_listed = 0
    for r in tests:
        orders = ep.orders_of.get(r.rid, [])
        if not orders:
            continue
        only_last = all(o.endswith(H.OTHER) for o in orders)
        examined = all(o.startswith(EXAM) for o in orders)
        only_group = not only_last and not examined and all(o in GROUPS or o.endswith(H.OTHER) for o in orders)
        for o in orders:
            of_order.setdefault(o, collections.Counter())[written.get(r.rid) or r.name] += 1
            cases_of.setdefault(o, set()).add(ep.pmcid)
        if only_last:
            last_names.setdefault((r.l1, written.get(r.rid) or r.name),
                                  [0, list(dict.fromkeys(pair_of(o) for o in orders))])[0] += 1
        if examined:
            exam_names.setdefault((r.l1, written.get(r.rid) or r.name), [0, [o[len(EXAM):] for o in orders]])[0] += 1
        by_listed += not only_last              # an examination is asked for by name, like a listed order
        kind = "picture" if r.asset_path else "written report"
        reach[(kind, "only the last line of a category" if only_last else
               "the physical examination" if examined else
               "only an order that names a group" if only_group else "a listed order")] += 1
        if only_last:
            last_homes[bucket(len({pair_of(o) for o in orders}), 9)] += 1
        per_record[bucket(len(orders), 20)] += 1
        if r.asset_path:
            homes = {pair_of(o) for o in orders}
            n["pictures"] += 1
            n["pictures the gate is told the section of"] += only_last and len(homes) > 1
    listed_share.append(by_listed / len(tests))
    # what one order holds, and returns at once
    units = {}                                  # order key -> the (record, part) units it returns
    for key, held in ep.parts.items():
        if not key.startswith("test:"):
            continue
        units[key] = {(rid, part) for rid, parts in held.items() for part in parts}
        records = len(held)
        per_order[bucket(records, 6)] += 1
        is_last = key.endswith(H.OTHER.lower())
        if is_last:
            last_line[bucket(records, 6)] += 1
        for stage in ep.steps.get(key, ()):
            per_stage[bucket(len(stage), 6)] += 1
        if records >= 6:
            big.append((records, ep.pmcid, key[5:], sorted({name[rid] for rid in held if rid in name})[:6]))
    # the fewest order items that return every unit of the case (greedy), and the actions they take
    everything = set().union(*units.values()) if units else set()
    chosen: list[str] = []
    left = set(everything)
    while left:
        best = max(units, key=lambda k: (len(units[k] & left), -len(units[k])))
        chosen.append(best)
        left -= units[best]
    need_items.append(len(chosen))
    by_category = collections.Counter(pair_of(k) for k in chosen)
    slots = sum(-(-count // max_tests) for count in by_category.values())      # category slots, 3 tests each
    need_actions.append(-(-slots // max_categories))


def spread(values: list) -> dict:
    values = sorted(values)
    return {"median": statistics.median(values), "mean": round(statistics.fmean(values), 2),
            "p90": values[int(0.9 * (len(values) - 1))], "max": values[-1]}


out = {
    "catalog": catalog.sha, "profiles": str(PROFILES), "caps": {"categories": max_categories, "tests": max_tests},
    "counts": dict(n),
    "records by what returns them": {f"{a}: {b}": v for (a, b), v in sorted(reach.items())},
    "orders that return one record": dict(sorted(per_record.items(), key=lambda kv: int(kv[0].rstrip("+")))),
    "records one order holds in a case": dict(sorted(per_order.items())),
    "records one order returns at once": dict(sorted(per_stage.items())),
    "records one last-line order holds in a case": dict(sorted(last_line.items())),
    "categories whose last line returns a record only a last line returns": dict(sorted(last_homes.items())),
    "share of a case's records a listed order returns": spread(listed_share),
    "cases every record of which a listed order returns": sum(1 for x in listed_share if x == 1.0),
    "order items needed for all of a case": spread(need_items),
    "order actions needed for all of a case (one time point each)": spread(need_actions),
    "orders that hold 6 records or more in a case": [
        {"records": r, "case": c, "order": o, "some": s} for r, c, o, s in sorted(big, reverse=True)[:25]],
    # what every order returns over the cases (a last line too); every name of an order that names a group
    "by order": {o: {"records": sum(names.values()), "cases": len(cases_of[o]),
                     "names": dict(names.most_common(None if o in GROUPS else 4))}
                 for o, names in sorted(of_order.items())},
    "records only a last line returns": [
        {"section": l1, "name": name, "records": count, "categories": homes}
        for (l1, name), (count, homes) in sorted(last_names.items(), key=lambda kv: (-kv[1][0], kv[0]))],
    "records the physical examination returns": [
        {"section": l1, "name": name, "records": count, "examinations": exams}
        for (l1, name), (count, exams) in sorted(exam_names.items(), key=lambda kv: (-kv[1][0], kv[0]))],
}
ARGS.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
for key, value in out.items():
    if key not in ("orders that hold 6 records or more in a case", "by order", "records only a last line returns",
                   "records the physical examination returns"):
        print(f"{key}: {value}")
print(f"orders that hold 6 records or more in a case: {len(big)}; the largest:")
for r, c, o, s in sorted(big, reverse=True)[:12]:
    print(f"  {r:3d}  {c}  {o}  e.g. {s[:3]}")
