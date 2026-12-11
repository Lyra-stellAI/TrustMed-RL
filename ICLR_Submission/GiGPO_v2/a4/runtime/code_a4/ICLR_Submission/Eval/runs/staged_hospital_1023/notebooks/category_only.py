"""category_only.py — an order with its test level taken out: the L1/L2 category is what is ordered.

    import stepper as st
    import category_only as co

    co.setup("PMC3717428", max_categories=2)     # the hospital order list (82 categories), the category as the unit
    co.use_prompt(CATEGORY_PROMPT)               # the workup prompt, one whole text
    ses = st.Session.from_run(st.ROOT / "smoke_luna_20261129" / "hospital_live", "cat_1", interview_only=True)
    ses.step(full=True)                          # one turn; every other method of a session works as before

WHAT AN ORDER IS HERE. `order_tests: L1/L2, L1/L2` names categories of the hospital order list and nothing else.
For each one the environment returns what the case record holds under it: every result that some test on that
category's list returns. The first order of a category returns its earliest results, the same category ordered
again its next later ones — the environment's own stage rule. No test list is shown, no test prompt is sent, and
a turn is one answer of the doctor.

    order_tests: Laboratory/Hematology, Imaging/Radiography
      Laboratory/Hematology — Complete blood count: Hb 9.8 g/dL; WBC 14.2 ...
      Imaging/Radiography: Not available in record.

A test written after a category (`Imaging/Radiography: Chest radiograph`) orders that category; the doctor is told
so in the result (NAMED_TEST_NOTE). Categories beyond the limit are left out and named in the result.

HOW. Nothing under Eval/code and nothing in stepper.py is edited. `setup()` runs `stepper.setup(order_level=
"hospital")` — the launcher's own path, with the hospital order list — and then, in this process only:

    file_by_category   adds to each episode's release plan one item per category: the parts of the record its
                       tests return, staged by the environment's own `order_steps`
    CategoryEnv        the staged environment with its test catalogue put aside, so that a category is checked and
                       run by the frozen category path (the one order level "pair" runs); its cap is the notebook's
    parse_order        the frozen reading of an action, then: `L1/L2: test` is read as `L1/L2`
                       (and, with the switch NAME_BEFORE_DASH on, `L1/L2 — words` is read as `L1/L2` first)

Names of stepper.py this file calls — renaming one breaks it: setup, apply, check_names, stale, _need, CATEGORY_TEXT,
S, G, and Session as it is.

`stepper.teardown()` (and every new `stepper.setup()`) undoes all three. A session recorded here says
`order_level: "category"` in its meta, so it is never opened under the two-step order, nor the other way round.
"""
from __future__ import annotations

import copy
import dataclasses
import os
import re
from pathlib import Path
from typing import Any

import stepper as st

S, G = st.S, st.G
LEVEL = "category"                       # what a session's meta and a record's budgets say under this module
_MTIME = os.path.getmtime(__file__)      # this file as the kernel loaded it: stale()
_FROZEN: dict[str, Any] = {}             # what on() took the place of

# said in the result when the doctor wrote a test after a category; {category} is that category
NAMED_TEST_NOTE = "tests are not ordered one by one: the order is the whole category {category}"

# --- a switch, off as it stands here: `co.NAME_BEFORE_DASH = True` in the notebook turns it on, at any time.
# A catalogue line copied with its description — `Imaging/Echocardiography — Transthoracic echocardiography` — is
# read as its category `Imaging/Echocardiography` (off: refused, "not on the menu"). See cut_descriptions().
# Measured 12-02 on PMC3717428, 10 whole workups each way: names that are no category 5.9 -> 0.7 per workup,
# turns lost to refusals 1.2 -> 0.1 (runs/staged_hospital_1023/cat_workup_20261202).
NAME_BEFORE_DASH = False
# Said in the result for every category named beyond the limit of one order; {cap} and {category} are filled in.
OVER_LIMIT_NOTE = "at most {cap} test categories per action: {category} not taken"

# what a refused answer is told (the frozen loop says: "Rejected: {err}. Output your <reasoning> and one corrected
# <action> only."). The environment's own reason is kept; a line on what to do about it follows.
REJECT_TAIL = "Output your <reasoning> and one corrected <action> only."
REJECT_NO_REASONING = ("Rejected: your answer had no <reasoning> </reasoning> block, so nothing was done. Answer again in "
                       "two parts: first <reasoning>[your reasoning]</reasoning>, then the same single <action>.")
REJECT_HINTS = [   # (words in the refusal, what the doctor is told to do about it)
    ("not on the menu", "A category must be one of the L1/L2 pairs of the catalogue, written exactly as listed."),
    ("already ordered", "A category that is already used returns nothing new: do not repeat it."),
    ("already examined", "An examination category that is already used returns nothing new: do not repeat it."),
]
REWRITES = [       # (regular expression, replacement), applied to every message sent to the doctor, last of all
    # the line under "Already used": frozen wording "Later results on record (order again for the next): ..."
    (r"Later results on record \(order again for the next\): ",
     "Later results on record — not read yet; to read the next one, order the same item again exactly as written here: "),
]


def rejection_message(err: str) -> str:
    if "missing <reasoning>" in err:
        return REJECT_NO_REASONING
    head = f"Rejected: {err}." + (" Nothing was ordered." if "nothing to execute" in err else "")
    return " ".join([head] + [hint for words, hint in REJECT_HINTS if words in err] + [REJECT_TAIL])


# --- the release plan: one item per category ----------------------------------------------------------------------
def file_by_category(ep: Any, catalog: Any) -> list[str]:
    """Adds to the plan of an episode filed by the hospital order list one item per category — what the tests of
    that category return, taken together — and returns the keys added. The items of the single tests stay.

    `ep.parts[key]` says which parts of which record an order of `key` returns (a laboratory report is returned
    value by value); a category returns every part some test of its list returns. Its stages are the
    environment's own: the records by the stage the profile files them under, placed by `order_steps`."""
    done = getattr(ep, "by_category", None)
    if done is not None:
        return done
    if getattr(ep, "parts", None) is None or catalog is None:
        raise RuntimeError("the category order needs an episode filed by the hospital order list (order level hospital)")
    when = {r.rid: G.parse_timeline(item.get("timeline")) for item, r in zip(ep.source_items, ep.records)}
    rank = {r.rid: int(item.get("rank", 0)) for item, r in zip(ep.source_items, ep.records)}
    earlier = {rid for rid, w in when.items() if G.is_prior(w)}
    added = []
    for pair in catalog.pairs:
        held: dict[int, set] = {}
        for test in catalog.tests(pair):
            for rid, parts in ep.parts.get(G.order_item("order_tests", f"{pair}{G.ITEM_SEP}{test}"), {}).items():
                held.setdefault(rid, set()).update(parts)
        if not held:
            continue                      # nothing on record under this category: "Not available in record."
        by_rank: dict[int, list[int]] = {}
        for rid in sorted(held):          # record order, as the environment files an item
            by_rank.setdefault(0 if rid in earlier else rank[rid], []).append(rid)
        key = G.order_item("order_tests", pair)
        ep.parts[key] = {rid: sorted(held[rid]) for rid in sorted(held)}
        ep.steps[key] = G.order_steps(by_rank, when)
        added.append(key)
    ep.by_category = added
    return added


class CategoryEnv(G.StagedEnv):
    """The staged environment at order level "hospital", ordered by category: an `L1/L2` of the order list is an
    item, checked and run the way the frozen code checks and runs a category (order level "pair")."""

    def __init__(self, cfg, ep, swap_pool=()):
        super().__init__(cfg, ep, swap_pool)
        file_by_category(ep, self.catalog)
        self.order_list = self.catalog    # the hospital list, kept for whoever looks
        self.catalog = None               # no test catalogue: no list to show, no test to choose

    def prepare_list(self, verb: str, items: list[str], dropped: tuple[str, ...] = ()) -> tuple[list[str], list[str]]:
        """The frozen rule (run the admissible part of a list, say what was left out), with the notebook's cap on
        the categories of one order, and a word on every test that was written after a category."""
        if verb != "order_tests":
            return super().prepare_list(verb, items, dropped)
        menu = set(S.test_pairs(self.cfg.menu))
        named = [d for d in dropped if G.split_item(str(d))[1] and G.split_item(str(d))[0] in menu]
        kept: list[str] = []
        notes: list[str] = []
        for x in dict.fromkeys(items):
            ok, said = super().prepare_list(verb, [x])           # the frozen word on a repeat
            kept += ok
            notes += said
        cap = min(int(self.max_categories), int(self.cfg.max_items_per_action))
        notes += [OVER_LIMIT_NOTE.format(cap=cap, category=x) for x in kept[cap:]]
        notes += super().prepare_list(verb, [], tuple(d for d in dropped if d not in named))[1]
        notes += [f"{d}: " + NAMED_TEST_NOTE.format(category=G.split_item(str(d))[0]) for d in named]
        return kept[:cap], notes

    def validate(self, verb: str, payload: Any, phase: str, asks_used: int, must_end: bool, wk_used: int = 0,
                 dropped: tuple[str, ...] = ()) -> str | None:
        err = super().validate(verb, payload, phase, asks_used, must_end, wk_used, dropped=dropped)
        if err and verb == "order_tests" and err.startswith("give 1-"):      # the frozen count is its own cap
            return f"give 1-{self.max_categories} L1/L2 test pairs from the menu, e.g. Laboratory/Hematology"
        return err


_DASH = re.compile(r"\s*[—–]\s*|\s+-\s+")


def cut_descriptions(text: str, menu: int = 2) -> str:
    """NAME_BEFORE_DASH: in an order, `L1/L2 — words` -> `L1/L2`. Wherever a category of the list, written letter
    for letter, is followed by a dash, what follows is dropped up to the next `L1/` of the list (the next name) or
    the end of the action. Nothing is guessed: a name that is only close to a category is left as typed, and so is
    every action that is not an order. The frozen code reads the answer after that."""
    m = S.ACTION_RE.search(text)
    if not m or G._order_payload(text) is None:
        return text
    body = m.group(1)
    low = body.lower()
    pairs = sorted(S.test_pairs(menu), key=len, reverse=True)
    groups = {p.split("/")[0].lower() + "/" for p in pairs}
    cuts: list[tuple[int, int]] = []
    at = 0
    while at < len(low):
        name = next((p for p in pairs if low.startswith(p.lower(), at)), None)
        dash = _DASH.match(low, at + len(name)) if name else None
        if not dash:
            at += len(name) if name else 1
            continue
        end = min([j for g in groups if (j := low.find(g, dash.end())) >= 0] or [len(low)])
        cuts.append((dash.start(), end))
        at = end
    if not cuts:
        return text
    for a, b in reversed(cuts):
        body = body[:a] + (", " if body[b:].strip() else "") + body[b:]
    return text[:m.start(1)] + body + text[m.end(1):]


def parse_order(text: str, contract: int = 2, menu: int = 2):
    """The frozen reading of an action — then, in an order, anything written as `L1/L2: test` is its category.
    The tests written stay in `dropped`, so the environment says what became of them (CategoryEnv.prepare_list).
    With NAME_BEFORE_DASH, a description copied after a category is cut off first (cut_descriptions)."""
    if NAME_BEFORE_DASH:
        text = cut_descriptions(text, menu)
    pa = _FROZEN["parse"](text, contract, menu)
    if pa.error is not None or pa.verb != "order_tests":
        return pa
    pairs = set(S.test_pairs(menu))
    items: list[str] = []
    dropped: list[str] = []
    said: list[str] = []
    for x in pa.payload or []:
        pair, test = G.split_item(str(x))
        items.append(pair)
        if test:
            said.append(str(x))
    for d in pa.dropped:
        pair, test = G.split_item(str(d))
        if test and pair in pairs:                     # a test its list does not hold: the category still stands
            items.append(pair)
            said.append(str(d))
        else:
            dropped.append(d)
    if not said:
        return pa
    typed = (G._order_payload(text) or "").lower()

    def at(pair: str) -> int:                          # the categories in the order they were written
        i = typed.find(pair.lower())
        return i if i >= 0 else len(typed)
    return dataclasses.replace(pa, payload=sorted(dict.fromkeys(items), key=at), dropped=tuple(dropped) + tuple(said))


def _stamped(run):
    def run_episode(cfg, row, doctor, patient, *args, **kwargs):
        rec = run(cfg, row, doctor, patient, *args, **kwargs)
        # never tabled with the two-step records of the same order list
        rec.setdefault("budgets", {}).update(order_level=LEVEL, order_list="hospital")
        return rec
    return run_episode


# --- switching it on ------------------------------------------------------------------------------------------------
def on() -> None:
    """After `stepper.setup(order_level="hospital")`: make the category the unit of an order, in this process."""
    stt = st._need()
    if stt.get("order_level") == LEVEL:
        return
    if stt.get("order_level") != "hospital" or stt.get("catalog") is None:
        raise RuntimeError('the category order runs on the hospital order list: st.setup(case, order_level="hospital") first')
    if S.Env is not G.StagedEnv:
        raise RuntimeError(f"sp_consult.Env is {S.Env!r}, not the staged environment: something else replaced it")
    _FROZEN.update(parse=S.parse_doctor_ex)
    S.Env, S.parse_doctor_ex, S.run_episode = CategoryEnv, parse_order, _stamped(S.run_episode)
    stt["order_level"] = LEVEL


def setup(case: str, *, max_categories: int = 2, quiet: bool = False, **more) -> dict:
    """`stepper.setup` for one case on the hospital order list, then `on()`. `more` goes to stepper.setup
    (doctor_url=, seed=, ...; `search_url=st.search("up")` turns the search action on)."""
    for name in ("order_level", "max_tests"):
        if name in more:
            raise TypeError(f"{name} is not a setting of the category order")
    info = st.setup(case, order_level="hospital", max_categories=max_categories, quiet=True, **more)
    on()
    cap = st._need()["caps"][0]
    info.update({"order_level": f"{LEVEL} — an L1/L2 category of the hospital order list is what is ordered",
                 "an order": f"at most {cap} categor{'y' if cap == 1 else 'ies'}; each returns what the record holds "
                             "under it — no test list, no test prompt"})
    if not quiet:
        for k, v in info.items():
            print(f"{k:>16}: {v}")
    return info


def use_prompt(category_prompt: str, *, quiet: bool = False) -> str:
    """Put the workup prompt in force: one whole text (a Jinja template; the fields the environment fills in are
    `history_facts`, `workup_log`, `used_line`, `awaiting_line`, `remaining_workup_turns`, `first_workup_turn`,
    `max_categories`, and for the search action `searches_left` — 0 when the environment takes no search at this
    turn — and `searches_done`). Every other prompt is the code's own. Returns the hash of the wording in force."""
    if st._need().get("order_level") != LEVEL:
        raise RuntimeError("run co.setup(case) first")
    ns = {st.CATEGORY_TEXT: category_prompt, "rejection_message": rejection_message, "REWRITES": REWRITES}
    sha = st.apply(ns, quiet=True)
    bad = st.check_names(ns, quiet=True)
    if not quiet:
        cap = st._need()["caps"][0]
        print(f"prompt in force: {st.CATEGORY_TEXT} {len(category_prompt):,} chars (set {sha}) · an order: at most {cap} "
              "categories, each returned whole · no test prompt")
        if "max_tests" in category_prompt:
            print("  note: the prompt still uses max_tests — nothing is chosen per test at this level")
        if bad:
            print("check these names — the model is shown them as written:\n  " + "\n  ".join(bad))
        if stale():
            print(f"  note: {', '.join(stale())} changed on disk after this kernel loaded it — restart the kernel")
    return sha


def stale() -> list[str]:
    """The engine files that changed on disk after this kernel loaded them (stepper's own, and this one)."""
    out = list(st.stale())
    if os.path.getmtime(__file__) > _MTIME + 1:
        out.append(Path(__file__).name)
    return out


def on_record(show: bool = True) -> dict[str, list[list[str]]]:
    """What the record of the case holds, by category: {category: [the result names of its first order, of its
    second, ...]}. For you, not for the model: it is the answer to "would this category have returned anything"."""
    stt = st._need()
    if stt.get("order_level") != LEVEL:
        raise RuntimeError("run co.setup(case) first")
    ep = S.parse_profile(copy.deepcopy(stt["row"]), stt["cfg"])
    keys = set(file_by_category(ep, stt["catalog"]))
    out = {pair: [[ep.records[i].name for i in stage] for stage in ep.steps[key]]
           for pair in stt["catalog"].pairs if (key := G.order_item("order_tests", pair)) in keys}
    if show:
        print(f"{stt['case']}: {len(out)} of {len(stt['catalog'].pairs)} categories hold something")
        for pair, stages in out.items():
            for n, names in enumerate(stages, 1):
                print(f"  {pair}" + (f" (order {n})" if len(stages) > 1 else "") + ": " + "; ".join(names))
    return out
