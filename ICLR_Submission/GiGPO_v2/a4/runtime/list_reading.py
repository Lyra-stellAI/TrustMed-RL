"""list_reading.py — how the names of an order are read. THE ONE DEFINITION of the two rules below.

RULE 1 — EVERY NAME WRITTEN IN A LIST IS READ ("whole_names")
The defect (Amber 2026-12-06 18:23 EST, on the rows "选中了医生单里有结果的项，但环境没有执行它" of
runs/sp_consult_82_adaptive_200/reports/doctor_hit_orders.xlsx: "fix this first").
The frozen reader of a list (sp_consult.split_items_ex) splits `order_tests: A, B, C` at the commas and then tries to
put neighbouring pieces back together, longest first, because two names of the examination vocabulary hold commas
themselves ("Oral, Oropharyngeal, and Dental Examination"). It accepts the joined text whenever every word of it
lies in exactly one name of the list (resolve_item: "unique token-subset match"). So two whole names written next to
each other, of which one holds every word of the other, come back as the longer one alone:

    order_tests: Imaging/Ultrasonography, Imaging/Doppler and vascular ultrasonography
        -> Imaging/Doppler and vascular ultrasonography                       (Imaging/Ultrasonography is gone)
    order_tests: Diagnostic procedures/Diagnostic sampling, Diagnostic procedures/Image-guided sampling
        -> Diagnostic procedures/Image-guided sampling

in either order, with no word to the doctor (no "not taken" note: the name was never read). It does not matter who
wrote the list: the doctor, or the decision model whose names take the place of the doctor's.
The rule: split_items_ex below is the frozen function with one condition added to that re-merge (marked NEW):
pieces are joined into one name only if no piece is lost by it.

RULE 2 — A NAME THAT IS NOT ON THE LIST IS READ BY THE ORDER LIST ITSELF ("list_names" = rule 1 + rule 2)
The defect (Amber 2026-12-06 20:03 EST, on `order_tests: Laboratory/Endocrinology, Imaging/PET` read as
Imaging/Nuclear medicine: "fix env issue. why this happen?").
The doctor often does not copy a category name; it writes its own, from the group and a word of the category's
description: `Imaging/PET`, `Imaging/CT`, `Imaging/Ultrasound`, `Laboratory/Urinalysis`. The frozen reader
(sp_consult.resolve_test_item) reads such a name with rules made for ANOTHER list of categories (sp_consult's own
menu): a table of everyday names (L2_SYNONYMS: `pet` -> "nuclear medicine", `ct` -> "computed tomography"),
"every word of it lies in one name of the list", "a known second half under the wrong group", "a typo of a name".
On the 82 categories of the hospital order list, three things follow:
  a. right readings — `Imaging/PET` -> Imaging/Nuclear medicine: the list files every PET there;
  b. WRONG ones, carried out with no word to the doctor — `Imaging/CT` -> Imaging/CT angiography and venography
     (the only name of this list that holds the word "CT"; the list files a CT under Imaging/Computed tomography),
     `Imaging/PET/CT` -> Imaging/Computed tomography (the reader takes what follows the last slash: "CT"),
     `Imaging/Radiology` -> Physiologic/Audiology (a "typo"), `A; B` -> B alone (same last-slash rule);
  c. names not read at all (the doctor is told "not on the menu"), although the list holds a test of exactly that
     name: `Imaging/Ultrasound` (Ultrasound — Abdomen ... under Imaging/Ultrasonography), `Laboratory/Urinalysis`.
The rule, in this order, for a name of an order of tests that is not a category letter for letter (and is not an
examination written inside an order — those stay the frozen reader's):
  1. a category letter for letter followed by words in brackets -> that category (`Imaging/Nuclear medicine
     (PET/CT)`; after a dash category_only.cut_descriptions has done this since 2026-12-02);
  2. the name — less its group, and less what follows a dash or stands in brackets — is a test of the order list
     (a test name, or the words before its " — ": `CT`, `PET/CT`, `Ultrasound`, `Urinalysis`, `CT (brain)`)
     -> the ONE category that lists it;
  3. categories written letter for letter somewhere in it -> those (`Laboratory/Imaging/Computed tomography`);
  4. the frozen rules, on the name less its description — and never "a typo of" for the name of a consult
     specialist or of a group (`radiology` is not a misspelt `audiology`).
And in a list, `;` separates names as `,` does, and so does ` and ` before a group (`Imaging/Ultrasound and
Imaging/Magnetic resonance imaging`): the frozen reader kept the last of them alone.
Nothing here is taken from what a doctor wrote in a run: the names come from the order list in force
(hospital_catalog: Catalog.tests), the specialists from sp_consult.SPECIALISTS.

scripts/check_list_reading.py checks rule 1, scripts/check_name_reading.py rule 2, each against the frozen reader, on
the whole order list and on every order of the logged runs.

WHERE IT IS APPLIED: nogate_run.install(), by default, in every arm and variant of this folder (own, decision,
--all-stages, --keep-gate, course_notice.py). Flags of nogate_run.py (env of scripts/run_nogate.sh):
  --frozen-names (FROZEN_NAMES=1)                 rule 1 alone: a name not on the list is read by the frozen rules
  --frozen-list-reading (FROZEN_LIST_READING=1)   the frozen reader, as in every run before 2026-12-06 19:00 EST
launcher.json and a record's budgets say which (`list_reading`: "list_names", "whole_names" or "frozen"; a run
without the field was read frozen), and scripts/selection_compare.Reader reads a run's actions the way that run did.

NOT changed (not mine to edit; Amber's call): sp_consult.py under Eval/code — the environment of the paper's tables
and of the trained doctor — still reads the frozen way, and so does every run made with it; the notebooks.
"""
from __future__ import annotations

import re

NAME = "list_names"             # what launcher.json and budgets call the reading of this file (both rules)
WHOLE = "whole_names"           # rule 1 alone
MODES = ("frozen", WHOLE, NAME)
_FROZEN: dict = {}              # sp_consult.split_items_ex and .resolve_test_item as the frozen module defines them
_LIST: dict = {}                # the order list in force (serve) and the reading in force (use)
_DASH = re.compile(r"\s*[—–]\s*|\s+-\s+")           # category_only._DASH: what follows describes the name
_BRACKET = re.compile(r"\s*[(\[（【].*\Z", re.S)      # ... and so does what stands in brackets after it


def plain(text) -> str:
    """A name as its words (hospital_catalog.canon): case, punctuation and spacing tell no two names apart."""
    return " ".join(re.findall(r"[a-z0-9]+", str(text).lower()))


def frozen(S):
    """The frozen module's own split_items_ex (taken the first time, before use() binds the one below)."""
    if "split" not in _FROZEN:
        if S.split_items_ex is split_items_ex or S.resolve_test_item is resolve_test_item:
            raise RuntimeError("list_reading: sp_consult's readers were rebound before the frozen ones were kept")
        _FROZEN["split"], _FROZEN["resolve"] = S.split_items_ex, S.resolve_test_item
    return _FROZEN["split"]


def frozen_resolve(S):
    """The frozen module's own resolve_test_item."""
    frozen(S)
    return _FROZEN["resolve"]


def mode_of(value) -> str:
    """`list_reading` of a launcher.json or of a record's budgets -> the reading (a run without the field: frozen)."""
    return value if value in MODES else "frozen"


def serve(S, catalog, menu: int = 2) -> dict:
    """Takes the order list in force for rule 2: `catalog` is its hospital_catalog.Catalog (staged_consult._catalog()
    after install). Returns what was read off it."""
    pairs = list(S.test_pairs(menu))
    if catalog is None or not hasattr(catalog, "tests") or not pairs:
        raise ValueError("list_reading: rule 2 reads names by the hospital order list (--order-level hospital); "
                         "there is none in force")
    canon = {S._canon(p): p for p in pairs}
    groups = sorted({p.split("/")[0] for p in pairs}, key=len, reverse=True)
    words_of_names = {w for p in pairs for w in plain(p).split()}
    import hospital_catalog as H
    last = plain(H.OTHER)                                           # no test: the last line of every category
    held: dict[str, set] = {}
    for pair in pairs:
        for test in catalog.tests(pair):
            head = _DASH.split(test, 1)[0]
            said = {test, _BRACKET.sub("", test), head, _BRACKET.sub("", head)}
            # `Fluorescence in situ hybridization (FISH)`: the abbreviation it gives itself, unless that is a word
            # of a category name (`(CSF)` is no test: Laboratory/CSF and other body fluids is where a bare CSF goes)
            short = re.search(r"\(([A-Z][A-Za-z0-9-]{1,9})\)\s*\Z", head)
            if short and short.group(1).upper() == short.group(1) and plain(short.group(1)) not in words_of_names:
                said.add(short.group(1))
            for words in said:
                key = plain(words)
                if key and key != last:
                    held.setdefault(key, set()).add(pair)
    own = {plain(p) for p in pairs} | {plain(p.split("/", 1)[1]) for p in pairs}       # a category's own name: frozen
    by_name = {k: next(iter(v)) for k, v in held.items() if len(v) == 1 and k not in own}

    def spelled(name: str) -> str:
        return r"\s*/\s*".join(r"\s+".join(re.escape(w) for w in part.split()) for part in name.split("/"))
    alt = "|".join(re.escape(g) for g in groups)
    _LIST.update(
        menu=menu, pairs=pairs, canon=canon, by_name=by_name, groups=groups,
        ambiguous={k: sorted(v) for k, v in held.items() if len(v) > 1},
        # a category written letter for letter and standing by itself: nothing but punctuation follows it
        # (`Imaging/Computed tomography angiography and venography` is not Imaging/Computed tomography)
        scan=re.compile(r"(?<![A-Za-z0-9])(?:%s)(?=\s*(?:\Z|[,;:.()\[\]（）【】—–/]|-\s))"
                        % "|".join(spelled(p) for p in sorted(pairs, key=len, reverse=True)), re.I),
        group=re.compile(r"\s*(?:%s)\s*/\s*" % alt, re.I),
        sep=re.compile(r"\s*[,;；]\s*|\s+(?:and|&|\+)\s+(?=(?:%s)\s*/)" % alt, re.I),
        never={plain(s) for s in S.SPECIALISTS} | {plain(g) for g in groups})
    return _LIST


def use(S, on=True, catalog=None, menu: int = 2) -> str:
    """Binds a reading in the frozen module `S` (sp_consult) and returns its name. `on`: one of MODES, or True (the
    reading of this file, NAME) / False (the frozen reader). NAME needs the order list in force (`catalog`)."""
    mode = on if isinstance(on, str) else (NAME if on else "frozen")
    if mode not in MODES:
        raise ValueError(f"list_reading: no reading {mode!r} (one of {MODES})")
    split, resolve = frozen(S), frozen_resolve(S)
    if mode == NAME:
        serve(S, catalog, menu)
    S.split_items_ex = split if mode == "frozen" else split_items_ex
    S.resolve_test_item = resolve_test_item if mode == NAME else resolve
    _LIST.update(mode=mode, core=S)
    return mode


def _proper(item: str) -> str:
    """A written name less its description: what follows a dash, what stands in brackets."""
    text = _BRACKET.sub("", _DASH.split(item, 1)[0]).strip()
    return text or item


def _rest(text: str) -> str:
    """... and less the group it is written under (`Imaging/PET/CT` -> `PET/CT`)."""
    m = _LIST["group"].match(text)
    return text[m.end():] if m else text


def filed_under(text: str) -> str | None:
    """Rule 2.2: the one category of the order list that lists a test of this name; None when none or several do."""
    return _LIST["by_name"].get(plain(_rest(text)))


def resolve_test_item(item: str, menu: int) -> tuple[list[str], str | None]:
    """sp_consult.resolve_test_item — (categories, the rule that read them) of one name of an order of tests — with
    rule 2 of this file before the frozen rules."""
    S = _LIST.get("core")
    if S is None:
        import sp_consult as S
    real = frozen_resolve(S)
    names, tag = real(item, menu)
    L = _LIST
    if L.get("mode") != NAME or menu != L.get("menu"):
        return names, tag
    if S._canon(item) in L["canon"]:                               # a category as listed: the frozen reading
        return names, tag
    proper = _proper(item)

    def written(text: str) -> list[str]:                           # categories written letter for letter in it
        return list(dict.fromkeys(L["canon"][S._canon(m.group(0))] for m in L["scan"].finditer(text)))

    def and_after(first: str) -> list[str]:                        # ... in what follows the name: each is a name too
        return [first] + [c for c in written(item[len(proper):]) if c != first]     # (as cut_descriptions has it)
    hit = L["canon"].get(S._canon(proper))
    if hit:                                                        # 2.1 a category, then words about it
        return and_after(hit), "item_described"
    filed = filed_under(item)                                      # 2.2 a test of the list: the category that lists it
    if filed:
        return [filed], "item_list_test"
    filed = filed_under(proper)
    if filed:
        return and_after(filed), "item_list_test"
    if written(item):                                              # 2.3 categories written letter for letter in it
        return written(item), "item_within"
    # 2.4 the frozen rules, on the name itself: an examination written inside an order is theirs to read (the
    # frozen reader takes what follows the LAST slash, so `CT — Chest / Abdomen` or a description that ends in
    # `/abdomen` was an examination of the abdomen to it; the rules above have read those by now)
    if proper != item:
        names, tag = real(proper, menu)
    if names and tag == "item_fuzzy" and plain(_rest(proper)) in L["never"]:
        return [], None                                            # ... a specialist or a group is no typo of a category
    return names, tag


def split_items_ex(payload: str, verb: str, menu: int) -> tuple[list[str], tuple[str, ...], tuple[str, ...]]:
    """sp_consult.split_items_ex — (items, tags, dropped) of a list — in which the re-merge loses no name (rule 1)
    and, under rule 2, `;` and ` and ` before a group separate the names of an order of tests as `,` does."""
    S = _LIST.get("core")
    if S is None:
        import sp_consult as S
    exam = verb == "physical_examination"
    by_list = not exam and _LIST.get("mode") == NAME and menu == _LIST.get("menu")
    pieces = _LIST["sep"].split(payload) if by_list else payload.split(",")
    frags = [x.strip() for x in pieces if x and x.strip()]
    items: list[str] = []
    tags: list[str] = []
    dropped: list[str] = []
    resolve = S.resolve_pe_item if exam else (lambda it: S.resolve_test_item(it, menu))
    vocab = S.PE_VOCAB if exam else S.test_pairs(menu)
    alone: dict[int, tuple] = {}                           # piece -> what it reads as by itself

    def by_itself(k: int) -> tuple:
        if k not in alone:
            alone[k] = resolve(frags[k])
        return alone[k]

    i = 0
    while i < len(frags):
        merged = None
        for j in range(min(len(frags), i + 4), i + 1, -1):     # longest merge first (the frozen loop)
            text = ", ".join(frags[i:j])
            hit = S.resolve_item(text, vocab)
            if not hit:
                continue
            name = S.PE_SYNONYM.get(hit, hit) if exam else hit
            # NEW: unless the pieces together ARE that name, a piece that is another name by itself is not swallowed
            if S._canon(text) != S._canon(hit) and any(set(by_itself(k)[0]) - {name} for k in range(i, j)):
                continue
            merged, i = ([name], None), j
            break
        if merged is None:
            names, tag = by_itself(i)
            if names:
                merged, i = (names, tag), i + 1
        if merged is None:
            dropped.append(frags[i])
            i += 1
            continue
        names, tag = merged
        for n in names:
            if n not in items:
                items.append(n)
        if tag and tag not in tags:
            tags.append(tag)
    return items, tuple(tags), tuple(dropped)
