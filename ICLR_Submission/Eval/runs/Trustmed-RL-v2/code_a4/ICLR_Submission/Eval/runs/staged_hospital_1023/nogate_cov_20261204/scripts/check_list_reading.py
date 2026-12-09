#!/usr/bin/env python
"""check_list_reading.py [RUN ...] — every name of a list is read (../list_reading.py), checked against the frozen reader.

    python -B scripts/check_list_reading.py                              the reader alone, on the order list
    python -B scripts/check_list_reading.py sp_consult_82_adaptive_200   + every list of that run's doctor answers
    python -B scripts/check_list_reading.py all                          + every run of this folder

What is checked, on the order list of this folder (82 test categories, 21 examination systems):
  1. the defect is there in the frozen reader: two names written next to each other, of which one holds every word of
     the other, come back as the longer one alone;
  2. list_reading reads every ordered pair of exact names as those two names, in the order written, and every list
     of three in which such a pair stands next to each other as its three names;
  3. examination names: every ordered list of two and of three is read name by name, by both readers alike;
  4. a name of the examination vocabulary that itself holds commas is still one name, alone and inside a list;
  5. two names written without their group are both read too;
  6. with RUN: for every list a doctor answer of that run handed to the environment, list_reading reads what the
     frozen reader read, except where the frozen reader lost a name — those answers are counted and shown.
No model is called and nothing is run. Exit code 1 when a check fails.
"""
from __future__ import annotations

import collections
import itertools
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]              # nogate_cov_20261204
sys.dont_write_bytecode = True
for _p in (HERE, HERE / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import selection_compare as SC   # noqa: E402  (Reader: the frozen modules set up as in a run of this folder)

REFERENCE = "sp_consult_82_adaptive_200"                # any run of this folder: its launcher names the order list
SWALLOWED = [("Imaging/Ultrasonography", "Imaging/Doppler and vascular ultrasonography"),
             ("Diagnostic procedures/Diagnostic sampling", "Diagnostic procedures/Image-guided sampling")]
FAILED: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("  ok    " if ok else "  FAIL  ") + what)
    if not ok:
        FAILED.append(what)


def clean_dir(run: str) -> Path | None:
    return next(iter(sorted((HERE / "runs" / run).glob("*/pass0/clean"))), None)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    runs = sys.argv[1:]
    if runs == ["all"]:
        runs = sorted(p.name for p in (HERE / "runs").iterdir() if p.is_dir() and clean_dir(p.name))
    ref = clean_dir(REFERENCE)
    launcher = json.loads((ref / "launcher.json").read_text(encoding="utf-8"))
    rd = SC.Reader({**launcher, "list_reading": "frozen"}, next(SC.rows(ref / "trajectories.jsonl")).get("budgets") or {})
    S, menu = rd.S, rd.menu
    import list_reading as R
    frozen, fixed = R.frozen(S), R.split_items_ex
    pairs = list(S.test_pairs(menu))
    exams = list(S.PE_MENU_MAP)
    print(f"order list: {len(pairs)} test categories, {len(exams)} examination systems; reader {R.NAME}")

    print("1. the frozen reader loses a name")
    for short, long_ in SWALLOWED:
        for a, b in ((short, long_), (long_, short)):
            check(frozen(f"{a}, {b}", "order_tests", menu)[0] == [long_], f"frozen: `{a}, {b}` -> {long_} alone")

    print("2. list_reading: every ordered pair of exact names is those two names")
    wrong = [(a, b) for a, b in itertools.permutations(pairs, 2)
             if fixed(f"{a}, {b}", "order_tests", menu) != ([a, b], (), ())]
    check(not wrong, f"{len(pairs) * (len(pairs) - 1)} ordered pairs; read otherwise: {wrong[:4]}")
    same = sum(frozen(f"{a}, {b}", "order_tests", menu) == fixed(f"{a}, {b}", "order_tests", menu)
               for a, b in itertools.permutations(pairs, 2))
    check(same == len(pairs) * (len(pairs) - 1) - 2 * len(SWALLOWED),
          f"the two readers differ on {len(pairs) * (len(pairs) - 1) - same} ordered pairs (expected {2 * len(SWALLOWED)})")
    wrong3 = []
    for short, long_ in SWALLOWED:
        for c in pairs:
            if c in (short, long_):
                continue
            for order in itertools.permutations((short, long_, c)):
                if fixed(", ".join(order), "order_tests", menu) != (list(order), (), ()):
                    wrong3.append(order)
    check(not wrong3, f"lists of three holding such a pair, every order: read otherwise {len(wrong3)}")

    print("3. examination names")
    alone = {n: frozen(n, "physical_examination", menu)[0] for n in exams}
    diff = 0
    for k in (2, 3):
        for combo in itertools.permutations(exams, k):
            want = list(dict.fromkeys(x for n in combo for x in alone[n]))
            got = fixed(", ".join(combo), "physical_examination", menu)
            diff += got[0] != want or bool(got[2]) or got != frozen(", ".join(combo), "physical_examination", menu)
    check(diff == 0, f"ordered lists of two and three of the {len(exams)} names: not read name by name, or unlike the frozen reader: {diff}")

    print("4. a vocabulary name that holds commas stays one name")
    comma = [v for v in S.PE_VOCAB if "," in v]
    check(bool(comma), f"the examination vocabulary has such names: {comma}")
    for v in comma:
        one = frozen(v, "physical_examination", menu)
        check(len(one[0]) == 1 and fixed(v, "physical_examination", menu) == one, f"`{v}` -> {one[0]}")
        for text in (f"skin, {v}, abdomen", f"{v}, {comma[0] if v != comma[0] else comma[-1]}",
                     ", ".join(v.split(",")[:2])):
            check(fixed(text, "physical_examination", menu) == frozen(text, "physical_examination", menu),
                  f"`{text}` -> {fixed(text, 'physical_examination', menu)[0]} (as the frozen reader)")

    print("5. names written without their group")
    got = fixed("Ultrasonography, Doppler and vascular ultrasonography", "order_tests", menu)[0]
    check(got == list(SWALLOWED[0]), f"`Ultrasonography, Doppler and vascular ultrasonography` -> {got}")

    # --- 6. the lists of the logged runs --------------------------------------------------------------------------
    for run in runs:
        clean = clean_dir(run)
        if clean is None or not (clean / "dialogue.jsonl").exists():
            print(f"6. {run}: no dialogue.jsonl")
            continue
        n, lost, other = collections.Counter(), [], []
        with open(clean / "dialogue.jsonl", encoding="utf-8") as f:          # the file object: U+2028 inside a record
            for line in f:
                if '"agent": "doctor"' not in line or '"phase": "workup"' not in line:
                    continue
                r = json.loads(line)
                raw = r.get("raw")
                if r.get("agent") != "doctor" or r.get("phase") != "workup" or not isinstance(raw, str):
                    continue
                m = S.ACTION_RE.search(raw)
                body = m.group(1).strip() if m else ""
                head = re.match(r"\s*(order_tests|physical[_ ]examination)\s*[:：]\s*(.*)\Z", body, re.S | re.I)
                if not head:
                    continue
                verb = "order_tests" if head.group(1).lower() == "order_tests" else "physical_examination"
                payload = head.group(2)
                if verb == "order_tests":                                   # as category_only.parse_order hands it on
                    cut = rd.co.cut_descriptions(raw, menu)
                    payload = rd.G._order_payload(cut) or payload
                n["lists"] += 1
                a, b = frozen(payload, verb, menu), fixed(payload, verb, menu)
                if a == b:
                    continue
                n["read differently"] += 1
                gained = [x for x in b[0] if x not in a[0]]
                if gained and all(x in b[0] for x in a[0]) and a[2] == b[2]:
                    lost.append((r.get("pmcid"), r.get("step"), " ".join(body.split())[:160], gained,
                                 "the decision model's list" if r.get("doctor_raw") else "the doctor's own list"))
                else:
                    other.append((r.get("pmcid"), r.get("step"), " ".join(body.split())[:160], a, b))
        who = collections.Counter(x[4] for x in lost)
        names = collections.Counter(g for x in lost for g in x[3])
        print(f"6. {run}: {n['lists']} lists handed to the environment; the frozen reader lost a name in {len(lost)} "
              f"({dict(who)}; names lost: {dict(names)})")
        for x in lost[:6]:
            print(f"        {x[0]} turn {x[1]} [{x[4]}]: {x[2]}  -> lost {x[3]}")
        check(not other, f"{run}: lists read differently for any other reason: {len(other)} {other[:2]}")

    print(f"\n{'FAILED: ' + str(len(FAILED)) if FAILED else 'all checks passed'}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
