"""staged_consult — sp_consult with results released stage by stage, in case chronology, and the
procedures and treatments of the diagnostic course reported with the results that follow them.

    python staged_consult.py --profiles profiles_per_patient.jsonl --out runs/x [sp_consult flags]
    python staged_consult.py --baseline --doctor-model M --profiles ... --out ...   [run_baseline flags]

or, from any runner that drives sp_consult:

    import staged_consult
    staged_consult.install()          # then sp_consult.main() / run_episode exactly as usual

`sp_consult.py` is the frozen environment and is not edited. This module is the
refined environment built on it: it reads the phase-tree profiles, replaces the
release rule, and leaves the rest of the harness (interview, action parser,
menus, integrity gate, consult, search, budgets, record schema) as it is.

WHAT CHANGES

1. RELEASE FOLLOWS THE CASE CHRONOLOGY. sp_consult returns every record of an
   ordered category at once and refuses the category from then on. Here the
   records of one orderable item — an examination category or an L1/L2 test
   pair — are grouped by the stage of the case they were obtained in, and one
   order returns one stage:

       order_tests: Imaging/Computed Tomography   -> the CT of the initial workup
       order_tests: Imaging/Computed Tomography   -> the next later CT on record
       ...                                           until nothing later is left

   The first order of an item never returns more than its earliest stage. The
   item is closed ("already used", refused exactly as sp_consult refuses a
   repeat) once its last stage has been returned. A picture travels with its
   study: a later stage's image is attached, gated and read by the specialist
   only after that stage was ordered.

   Stages are the profile's own containers: `2_Initial_Dx` (always first),
   `4_Tx_Response`, and each phase of `5_Etiology_Dx`. Their order for one item
   is chronological: a later stage is placed by its earliest dated result
   (`T0+<duration>`); a stage with no dated result keeps its place after the
   stage before it. Container order alone is not the clock: 7 of the 1,023
   profiles of the 2026-11-21 extraction file a treatment-response result
   later in time than an etiology phase. Results inside one stage come
   together, each under its own date.

2. `6_Definitive_Plan` IS NEVER SERVED — medication, disposition and every
   follow-up result. The section is read for one thing: the names of its
   drugs, so that nothing which names one of them is reported (point 5). Also
   never served: the clinician's own reasoning (`Clinical_Assessment`,
   `Phase_Name`, `Final_Diagnosis`), `Gold_Answer`, every `source_text`, and
   the photographs attached to examination findings and to procedures (the
   examination path is text-only, as in sp_consult).

3. THE DOCTOR IS TOLD. The workup menu's rule sentence states the staged rule
   in place of "never repeat a category, pair", the workup rules gain a
   section on the course of the case, a returned name carries when the result
   was obtained ("... (4 days after presentation)"), and — unless `later_hint`
   is off — the workup prompt lists the items that still have a later result
   on record, marking those whose next result follows a procedure or
   treatment. With the hint off an item stays orderable until a repeat comes
   back "No later result in record.".

4. AN ORDER IS TWO-LEVEL (order level "test", the default). The doctor still
   names test categories — L1/L2 pairs, at most 3 per action — and is then
   shown, before the turn is spent, the tests that can be ordered under each
   of them: the normalized test names of the whole corpus (`order_catalog`:
   the osce_taxonomy concepts with their LOINC / SNOMED CT / DICOM codes, by
   anatomical site where a modality is ordered by site). The doctor answers
   with 1-3 tests per category, and only those are returned:

       order_tests: Imaging/Computed Tomography, Laboratory/Hematology
           <- Tests that can be ordered under the categories you named: ...
       order_tests: Imaging/Computed Tomography: CT of chest / lungs;
                    Laboratory/Hematology: Complete blood count

   The two answers are ONE workup action: one turn of the budget, one line of
   the workup log, one row of the record (`turns[].test_listing` keeps the
   first half). A category's list is the same for every case, so it says
   nothing about this one, and it is not replayed in later prompts. The
   release rule of point 1 then holds per test: every test of a category has
   its own stages, a category can be named again for its other tests, and a
   test the case does not hold comes back "Not available in record.". An
   order may name a test directly, without the list, when the doctor already
   knows its name. `--order-level pair` keeps the category as the unit of an
   order, as before.

   A test whose studies are of many sites — CT, MRI, radiography, ultrasound
   and a few more (`order_catalog`, rule 2) — is ordered by site, and the site
   is read from a study's name. Two kinds of name do not settle it, and one rule
   covers both: NO STUDY IS RETURNED UNDER A SITE ITS OWN NAME DOES NOT STATE.
   The integrity gate compares each picture with what was ordered, so a chest
   CT handed over as "CT of abdomen" would be a mismatch of the environment's
   own making.
   (a) A name that states several listed sites — "CT of the chest, abdomen,
       and pelvis" — is filed under each. The study answers an order of any of
       them and is returned once; an order of another of its sites is told
       which one it was returned under.
   (b) A name that states no listed site is filed under "CT of other or
       unspecified region". When such a name is the test and nothing more
       ("CT", "Contrast-enhanced CT scan"), an order of a site the case holds
       nothing under is answered with it — under that entry's name, and
       saying so: the doctor asked for a CT, the record holds one and does not
       say of what.

   `--order-level hospital` is the same two-level order over a hospital order
   list (`hospital_catalog`: the L1/L2/L3 list of the hospital order catalogue
   v4, its names untouched, plus one last line per category, "Other test in
   this category"). The menu's categories are that list's, and a record is not
   filed under one name of it: IT IS RETURNED BY EVERY ORDER THAT WOULD REPORT
   IT IN A HOSPITAL.
   (a) The same test, under either name the list has for it; a name the record
       leaves under-specified ("Troponin") by each order it may have been.
   (b) A panel returns its components, and a single test its own value and
       nothing else: a laboratory report with measured values and no picture
       is returned line by line, each value by the orders that report that
       analyte in the specimen of the report. "Sodium" on a report of sodium,
       potassium and chloride returns the sodium; the order that returns the
       last line still out returns the report whole.
   (c) An imaging or pathology order returns the studies of the region or site
       it names or contains ("CT — Chest / Abdomen / Pelvis" a chest CT). An
       order that holds only PART of a report that cannot be cut ("CT — Chest"
       on a CT of chest and abdomen) returns it whole all the same; a study
       that states no region is placed by its report, else returned by any
       order of that examination. Those links are a class of their own in the
       catalogue (`extra`), counted in its audit.
   (d) A record no order names is returned by the last line of a category.
   Which orders return which record is worked out once, offline, by
   `hospital_catalog.build`, for the profiles the run is on, and frozen in
   hospital_catalog.json; the environment only looks names up, and a record
   the catalogue was not built with is counted, not served
   (`metrics.unlinked_records`). The release rule of point 1 holds per order
   and per part: a value that went out with a panel is not returned again by
   its single test. "Not available in record." closes that order only.

   The rule about sites above is the test catalogue's. At this level an order
   of (c) returns a picture under a name that may claim more, or another part,
   than the study's own name states, so THE INTEGRITY GATE IS TOLD THE
   CATEGORY OF EACH ORDER — the gate prompt's own word, and what it is told at
   order level "pair" — never the test; the study's own name is on the gate's
   `Returned:` line. A picture the last line of several categories returns is
   named there by its section alone.

5. THE COURSE OF THE CASE IS REPORTED BY THE ENVIRONMENT. Between presentation
   and diagnosis the treating team drained, biopsied, operated and treated
   (`3_Intervention`), and the patient responded or did not
   (`4_Tx_Response.Clinical_Response`). A test repeated after such a step is
   evidence about the cause only to a doctor who knows what was done in
   between. The doctor does not order a procedure or a treatment — the record
   holds one course and no outcome of any other — so the environment reports
   them, with the results they precede:

       order_tests: Laboratory/Hematology   -> the count at presentation
       order_tests: Laboratory/Hematology   -> [Case course before the result
                                                below — Percutaneous drainage
                                                (5 days after presentation):
                                                Pus drained.]
                                               the count of day 10

   Each procedure or treatment is said once, above the first returned result
   the record places after it; the clinical response follows once a result
   comes after everything that was done. "After" is the stage order — section
   3 precedes the treatment response and the etiology phases — overruled by
   two exact dates; inside the initial stage only two exact dates place a
   result after a procedure (`_precedes`). An entry no ordered result follows
   is never shown, so the definitive treatment stays out, and five guards
   make that fail-closed: an entry that names a drug of the definitive plan,
   one whose name or date says "definitive", "adjuvant", "follow-up" and the
   like, one that took no sample and whose date note places it after the
   etiologic workup, a diagnostic study or the confirmation ("after
   etiologic imaging", "after diagnostic catheterisation"), one that took no
   sample and is chemotherapy, radiotherapy, a transplant or radical surgery
   by name (unless at presentation), and one dated after every dated result
   of the case are dropped by `adapt_row` and only counted
   (`staged.withheld`). A sentence of the response that names such a drug or
   treatment, states the clinician's reasoning or tells what came after the
   definitive treatment is dropped the same way. An entry dated before this
   presentation passes every guard: it is history (point 6).

   What the guards cannot see stays in: a treatment given after the diagnosis
   that carries no date and no such note is placed by its stage like any
   other, and is reported with the first later-stage result.

6. RECORDS FROM BEFORE THIS PRESENTATION ARE ON FILE. A result, an examination
   or a procedure dated before presentation (`T0-...`) is listed with the
   patient's history from the first interview turn on — "(records before this
   presentation) ..." — at no order and no turn: it is what the chart held
   when the patient walked in. It is the written report only; the picture of
   such a study still comes by ordering its test, where the record is
   returned with the first order whatever phase the profile files it under.

INPUT

Rows of the phase-tree extraction (`profiles_per_patient.jsonl`: `case_id`,
`pmcid`, `profile.Case_Profile`). `adapt_row` turns one into the flat layout
sp_consult parses — same sections, same fact shape — with a stage and a
timeline on every record, so classification, served names, panel crops and
corruption arming are done by the frozen code. Figure paths and categories
come from an image index (default: the frozen test profiles). A row of the old
flat schema is refused: it has no stages to release by.

Four things the phase-tree schema does differently are bridged around the
frozen parse, and only there: an examination that names its organ system but
no site is filed by the system; a test the name alone leaves unmapped is
classified with the profile's own test type; a study that cites several
panels — one report for all of them — is one record per picture actually
served, its report said once, with the article's figure labels ("FIG1A")
replaced by the IMG-n the doctor was handed; and a figure the crop registry
holds as one whole picture is served to the study that cites it — but only
when no other entry of the profile cites that figure, so a whole figure can
never carry a later stage, or a definitive-plan follow-up, into an earlier
order (`settle_pictures`).

OUTPUT

The episode id (`meta.pmcid`) is the row's `case_id`: the article's PMCID, or
`<PMCID>_P<k>` for one patient of a multi-patient article. The source article
(`meta.source_pmcid`) is what a search excludes. Every record carries
`meta.harness`, `budgets.staged_release` / `later_hint` / `order_level` /
`course_notes` / `prior_records` / `staged_rule_sha` (every sentence this
module puts before the doctor), per-order `turns[].staged` ({item: {stage,
of, closed}}; `answered_by` on a site that was answered with its test's
unsited entry), `turns[].course` on an order that reported a procedure,
treatment or the response ({events: [names], response}), and
`metrics.later_stages_on_record` / `later_stages_released` /
`course_events_on_record` / `course_events_reported` /
`clinical_response_reported` / `prior_records`; at order levels "test" and
"hospital" also `budgets.test_catalog` (the sha of the catalogue the level
orders from) with the two caps, `turns[].test_listing` and
`metrics.test_listings`; at "hospital" `metrics.unlinked_records` as well.

Gold is the patient's own: an article with several patients carries all their
diagnoses joined by "|", and `patient_gold` keeps the one of this patient
(`staged.gold_source` says where it came from).

score_records / run_eval join gold by `pmcid`, so score a staged run against
the adapted table, not the frozen one:

    python staged_consult.py --profiles profiles_per_patient.jsonl --dump-profiles staged_profiles.jsonl

Order level "hospital" reads rows that keep each measured value as a line of
its own (schema `staged_consult/profile/3`); a row adapted for another level
is refused. Dump them with the level named, after building the catalogue:

    python hospital_catalog.py
    python staged_consult.py --order-level hospital --profiles profiles_per_patient.jsonl --dump-profiles staged_profiles.jsonl

`install()` rebinds the pieces above inside sp_consult and `uninstall()` puts
every one of them back. Nothing is patched at import time.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import json
import logging
import re
import sys
import threading
from pathlib import Path
from typing import Any, Callable, NamedTuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import sp_consult as S  # noqa: E402
import order_catalog as C  # noqa: E402
import hospital_catalog as H  # noqa: E402

LOG = logging.getLogger("staged_consult")

HARNESS_TAG = "staged_consult/3"          # stamped on every record as meta.harness
PROFILE_SCHEMA = "staged_consult/profile/2"
# ... and of a row that also keeps each measured value of a laboratory test as a line of its own (`results`),
# which order level "hospital" returns one by one
PROFILE_SCHEMA_LINES = "staged_consult/profile/3"
DEFAULT_IMAGE_INDEX = HERE.parent.parent / "split" / "test_profiles.parquet"
# what one order_tests item is: a test inside its category, the category, or an order of the hospital order list
ORDER_LEVELS = ("test", "pair", "hospital")
TWO_LEVEL = ("test", "hospital")          # the levels where a category is named first and its list chosen from
ITEM_SEP = ": "                           # "Imaging/Computed Tomography: CT of chest / lungs"
MAX_CATEGORIES, MAX_TESTS = 3, 3          # per order: categories, and tests chosen inside each
MAX_LISTINGS = 2                          # test lists one turn may show before the answer is taken as it stands
_LOCAL = threading.local()                # this thread's episode: its env, and the lists its current turn showed

# the frozen functions this module calls through, taken before anything is rebound
_BASE_PARSE = S.parse_profile
_BASE_LOAD = S.load_profiles
_BASE_USED_LINE = S.render_used_line
_BASE_IMAGED = S.imaged_items
_BASE_NEW_DECK = S.new_deck
_BASE_RENDER_FACTS = S.render_facts

# --------------------------------------------------------------------------- #
# Timeline: "T0", "T0+P4D (hospital day 4)", "T0+ (after excision)", "T0-P2W", ""
# --------------------------------------------------------------------------- #


class When(NamedTuple):
    kind: str               # exact | after | before | none
    seconds: float | None   # signed offset from presentation when kind is "exact"
    span: str               # that offset in words ("4 days"); "" when there is none
    context: str            # the parenthesised note, cleaned


_TIMELINE = re.compile(r"^T0(?:\s*([+-])\s*(P[0-9A-Z.,]*)?)?\s*(?:\((.*)\))?\s*$", re.S)
_NUM = r"(\d+(?:[.,]\d+)?)"
_DURATION = re.compile(rf"P(?:{_NUM}Y)?(?:{_NUM}M)?(?:{_NUM}W)?(?:{_NUM}D)?(?:T(?:{_NUM}H)?(?:{_NUM}M)?(?:{_NUM}S)?)?")
_UNITS = (("year", 31557600.0), ("month", 2629800.0), ("week", 604800.0), ("day", 86400.0),
          ("hour", 3600.0), ("minute", 60.0), ("second", 1.0))
# a note is written as a sentence ("Hospital day 4") and served mid-phrase, so its capital goes — unless the
# word owns it
_CAPITALISED = frozenset("January February March April May June July August September October November December "
                         "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split())
# a clause that only says the interval was not given is the extraction talking, not the chart
_NO_INTERVAL =re.compile(r"\b(unreported|not reported|not specified|unspecified|not stated|unknown)\b", re.I)


def parse_timeline(text: Any) -> When:
    m = _TIMELINE.match(str(text or "").strip())
    if not m:
        return When("none", None, "", "")
    sign, duration, note = m.groups()
    note = "; ".join(c.strip() for c in (note or "").split(";")
                     if c.strip() and not _NO_INTERVAL.search(c)).rstrip(".")
    if note[:1].isupper() and note[1:2].islower() and note.split(None, 1)[0].strip(",.") not in _CAPITALISED:
        note = note[0].lower() + note[1:]
    if not sign:
        return When("exact", 0.0, "", note)
    d = _DURATION.fullmatch(duration or "")
    parts = [float(g.replace(",", ".")) if g else 0.0 for g in d.groups()] if d else []
    if not any(parts):
        return When("after" if sign == "+" else "before", None, "", note)
    seconds = sum(n * unit for n, (_, unit) in zip(parts, _UNITS))
    span = " ".join(f"{n:g} {name}{'' if n == 1 else 's'}" for n, (name, _) in zip(parts, _UNITS) if n)
    return When("exact", seconds if sign == "+" else -seconds, span, note)


def time_label(when: When, rank: int, step: int) -> str:
    """What a served name says about WHEN, or "" when there is nothing to say.

    A result the profile places off presentation always says so. Beyond that
    the initial stage is the baseline and stays untagged; a later stage carries
    its own note, and a later stage with neither date nor note is at least
    marked as not the first release ("later")."""
    if when.kind == "exact" and when.seconds:
        head = f"{when.span} {'after' if when.seconds > 0 else 'before'} presentation"
        return f"{head}; {when.context}" if when.context else head
    if when.kind == "before":
        return f"before presentation; {when.context}" if when.context else "before presentation"
    if when.kind == "after":
        return when.context or "after presentation"
    if rank == 0:
        return ""
    return when.context or ("later" if step else "")


# A finding names its pictures by the source article's figure labels ("FIG1A shows ...", "FIG3_TOP_LEFT").
_PANEL_TOKEN = re.compile(r"\bFIG\d+[\w-]*\b")
_PANEL_RANGE = re.compile(r"\b(FIG\d+)([A-Z])\s*[–—-]\s*([A-Z])\b")        # "FIG1A–C"


def _spell_range(m: re.Match) -> str:
    figure, first, last = m.group(1), ord(m.group(2)), ord(m.group(3))
    if not 0 < last - first < 8:
        return m.group(0)
    return ", ".join(f"{figure}{chr(c)}" for c in range(first, last + 1))


def panel_words(label: str) -> tuple[str, str]:
    """A figure label as (figure number, panel in words): FIG1A -> ("1", "A"); FIG3_TOP_LEFT -> ("3", "top left")."""
    number, tail = re.fullmatch(r"FIG(\d+)(.*)", label, re.S).groups()
    words = [w for w in re.split(r"[\W_]+", tail) if w]
    if len(words) == 1 and len(words[0]) <= 2:
        return number, words[0]
    return number, " ".join(w.lower() for w in words)


def plain_panel(label: str) -> str:
    """The label of a picture the doctor was not handed, in report words: "image 1A", "image 3 top left"."""
    number, panel = panel_words(label)
    return f"image {number}" + (panel if len(panel) <= 2 and panel.isalpha() else f" {panel}" if panel else "")


# --------------------------------------------------------------------------- #
# Phase-tree row -> the flat layout sp_consult parses, with stages
# --------------------------------------------------------------------------- #

# key prefix of a result list inside a stage container -> the flat section it belongs to
STAGE_SECTIONS = (("Lab_", "Laboratory_Test_Results"), ("Physiologic_Test_", "Physiologic_Test_Results"),
                  ("Imaging_", "Imaging_Results"), ("Pathology_", "Pathology_Results"))
_MEDIA_KEYS = ("image_id", "panel_id", "modality", "view", "stain", "magnification", "source_order")
_IMAGE_KEYS = ("image_id", "order", "label", "category", "local_path")


def _text(v: Any) -> str:
    """A scalar as one clean line; "" for the profile's ways of saying nothing."""
    if v is None or isinstance(v, (dict, list)):
        return ""
    s = " ".join((f"{v:g}" if isinstance(v, float) else str(v)).split())
    return "" if s.lower() in ("none", "null", "n/a") else s


def _dicts(v: Any) -> list[dict]:
    if isinstance(v, dict):
        return [v] if v else []
    return [x for x in v if isinstance(x, dict) and x] if isinstance(v, list) else []


def stages(case: dict):
    """(label, rank, container) for every stage whose results may be served.

    `3_Intervention` and `6_Definitive_Plan` are not on this list, and this is
    the only place a result is read from."""
    yield "initial", 0, case.get("2_Initial_Dx") or {}
    yield "tx_response", 1, case.get("4_Tx_Response") or {}
    for i, phase in enumerate(_dicts(case.get("5_Etiology_Dx"))):
        yield f"etiology_{i + 1}", 2 + i, phase


def _findings(entry: dict) -> str:
    """The report text of one test: the finding, then the measured values it does not already state.

    A laboratory `Finding` is usually the reading ("Leukocytosis with
    granulocyte predominance.") and the numbers live in `Results`; the old flat
    profiles had no such list, so the values join the text here."""
    finding, values = _in_words(_text(entry.get("Finding"))), []
    for analyte, value, line in _values(entry):
        if analyte.lower() in finding.lower() and re.search(rf"(?<![\w.]){re.escape(value)}(?![\w.])", finding):
            continue
        values.append(line)
    return " ".join(p for p in (finding, "Results: " + "; ".join(values) + "." if values else "") if p)


def _values(entry: dict) -> list[tuple[str, str, str]]:
    """(analyte, value, the value as one line) for every measured value of one test:
    ("Sodium", "128", "Sodium 128 mmol/L (reference 135-145)")."""
    out = []
    for res in _dicts(entry.get("Results")):
        analyte, value = _text(res.get("Analyte")), _text(res.get("Value"))
        if not (analyte and value):
            continue
        unit, ref = _text(res.get("Unit")), _text(res.get("Reference_Range"))
        out.append((analyte, value,
                    f"{analyte} {value}" + (f" {unit}" if unit else "") + (f" (reference {ref})" if ref else "")))
    return out


def _figure_users(node: Any, users: collections.Counter | None = None) -> collections.Counter:
    """How many entries of the WHOLE profile cite each figure — the sections that are never served and the
    examination findings included, because a figure shows what it shows whoever is asking."""
    users = collections.Counter() if users is None else users
    if isinstance(node, dict):
        users.update({m.get("image_id") for m in _dicts(node.get("media_evidence"))} - {None, ""})
        for key, value in node.items():
            if key != "media_evidence":
                _figure_users(value, users)
    elif isinstance(node, list):
        for value in node:
            _figure_users(value, users)
    return users


def _tests(case: dict, lines: bool = False) -> dict[str, list[dict]]:
    """The four flat test sections. One item per test, or per panel of a test
    that cites several: sp_consult attaches one picture per record.

    A pictured item also says how its report names the panel (`figure_label`)
    and whether its study is the only citation of the figure in the profile
    (`sole_study`) — what `settle_pictures` decides whole-figure serving by.

    With `lines`, an item whose test has measured values also keeps each of
    them as a line of its own (`results`: [{analyte, text}]) — every value,
    also one the sentence of the report already states — beside the report
    text, which is unchanged."""
    out: dict[str, list[dict]] = {section: [] for section in S.TEST_SECTIONS}
    users = _figure_users(case)
    study = 0
    for label, rank, box in stages(case):
        for key, entries in box.items():
            section = next((s for prefix, s in STAGE_SECTIONS if key.startswith(prefix)), None)
            if section is None:
                continue
            for e in _dicts(entries):
                media = _dicts(e.get("media_evidence"))
                findings = _findings(e)
                if not (findings or media):
                    continue
                study += 1
                item = {"test_name": _text(e.get("Test_Name")) or _text(e.get("Test_type")), "findings": findings,
                        "test_type": _text(e.get("Test_type")), "stage": label, "rank": rank,
                        "timeline": _text(e.get("Timeline")), "study": study}
                if e.get("test_id"):
                    item["test_id"] = e["test_id"]
                if e.get("event_id"):
                    item["event_id"] = e["event_id"]
                measured = [{"analyte": analyte, "text": line} for analyte, _, line in _values(e)] if lines else []
                if measured:
                    item["results"] = measured
                for m in media or [{}]:
                    picture = {k: m[k] for k in _MEDIA_KEYS if m.get(k) not in (None, "")}
                    if picture.get("image_id"):
                        picture["sole_study"] = users[picture["image_id"]] == 1
                        if "panel_id" in picture:
                            picture["figure_label"] = str(picture["panel_id"])
                    out[section].append({**item, **picture})
    return out


def _measure(v: Any) -> str:
    if not isinstance(v, dict):
        return _text(v)
    if "Systolic" in v or "Diastolic" in v:
        high, low = _text(v.get("Systolic")), _text(v.get("Diastolic"))
        value = f"{high}/{low}" if high and low else f"systolic {high}" if high else f"diastolic {low}" if low else ""
    else:
        value = _text(v.get("Value"))
    return f"{value} {_text(v.get('Unit'))}".strip() if value else ""


def _exam(initial: dict) -> dict[str, list[dict]]:
    """`Physical_Exam_Initial` as {section: [{location, findings}]}; every item is initial-stage."""
    pe = initial.get("Physical_Exam_Initial")
    pe = pe if isinstance(pe, dict) else {}
    out: dict[str, list[dict]] = {}
    vitals = pe.get("Vital_Signs") if isinstance(pe.get("Vital_Signs"), dict) else {}
    readings = [(k, v) for k, v in vitals.items() if k != "Anthropometrics"]
    if isinstance(vitals.get("Anthropometrics"), dict):
        readings += list(vitals["Anthropometrics"].items())
    for name, v in readings:
        value = _measure(v)
        if value:
            out.setdefault("Vital_Signs", []).append({"location": name.replace("_", " "), "findings": value,
                                                       "event_id": v.get("event_id") if isinstance(v, dict) else None})
    general = _text(pe.get("General_Appearance"))
    if general:
        out.setdefault("General", []).append({"location": "General appearance", "findings": general,
                                              "system": "General", "event_id": pe.get("event_id")})
    for f in _dicts(pe.get("Organ_System_Findings")):
        finding, system = _text(f.get("Finding")), _text(f.get("System")) or "Other"
        if finding:
            out.setdefault(system, []).append({"location": _text(f.get("Location")), "findings": finding,
                                               "system": system, "timeline": _text(f.get("Timeline")), "event_id": f.get("event_id")})
    return out


def _facts(entries: Any) -> list[dict]:
    """Patient-actor facts in sp_consult's shape. `source_text` — the article's own sentence — stays behind."""
    out = []
    for f in _dicts(entries):
        fact = {"fact_id": _text(f.get("fact_id")), "atomic_fact": _text(f.get("atomic_fact"))}
        if not (fact["fact_id"] and fact["atomic_fact"]):
            continue
        if _text(f.get("Duration")):
            fact["duration"] = _text(f.get("Duration"))
        when = parse_timeline(f.get("Timeline"))
        if when.kind == "exact" and (when.seconds or 0) < 0:
            fact["onset"] = f"{when.span} before presentation"
        out.append(fact)
    return out


def _interview(osce: dict) -> dict:
    actor = osce.get("Patient_Actor") or {}
    context, present = actor.get("0_Patient_Context") or {}, actor.get("1_Presentation") or {}
    pmh = context.get("PMH") or {}
    setting = _text((osce.get("Encounter_Context") or {}).get("Setting")).rstrip(".")
    return {
        "Objective_for_Doctor": _text(osce.get("Objective_for_Doctor")),
        "Encounter_Context": {"fact_id": "CTX-01", "atomic_fact": f"Encounter setting: {setting}."} if setting else {},
        "Patient_Actor": {
            "Demographics": _facts(context.get("Demographics")),
            "Chief_Complaint": _facts(present.get("Chief_Complaint")),
            "History_of_Present_Illness": _facts(present.get("History_of_Present_Illness")),
            "Denied_Symptoms": _facts(present.get("Denied_Symptoms")),
            "Past_Medical_History": _facts(pmh.get("Past_Medical_History")),
            # the flat schema has no allergy section; its allergies sit with the medications
            "Medication_History": _facts(pmh.get("Medication_History")) + _facts(context.get("Allergy_History")),
            "Surgical_or_Procedural_History": _facts(pmh.get("Surgical_or_Procedural_History")),
            "Family_History": _facts(context.get("Family_History")),
            "Social_History": _facts(context.get("Social_History")),
            "Review_of_Systems": _facts(present.get("Review_of_Systems")),
        },
    }


# --------------------------------------------------------------------------- #
# The course of the case: what was done on the way to the diagnosis
# --------------------------------------------------------------------------- #

# A procedure the profile itself places with the definitive treatment or the follow-up — said in its name or in
# the note of its date. The details are not read for this: "biopsy before definitive resection" is the workup.
_AFTER_DIAGNOSIS = re.compile(
    r"\b(follow-?up|adjuvant|maintenance|definitive|palliati\w+|rehabilitation|surveillance|"
    r"after (?:the )?(?:final )?diagnosis|post-?diagnos\w+|after discharge)\b", re.I)
# A date note that places an entry after the workup: after the etiologic evaluation, a diagnostic study, the
# confirmation, the staging or the pathology. "After the initial ..." and "after the first ..." are the workup.
_AFTER_WORKUP = re.compile(
    r"\b(?:after|following|post)\b(?![^;]*\b(?:initial|first|preliminary)\b)[^;]*"
    r"\b(?:etiolog\w*|diagnos\w+|confirm\w+|staging|patholog\w+|histo(?:patho)?log\w+)\b", re.I)
# Treatment of a tumour, or a transplant: given for a diagnosis already made. Said of an entry by its name.
_CANCER_THERAPY = re.compile(
    r"\b(chemotherap\w*|radiotherap\w*|chemoradi\w*|radiation(?: therapy)?|irradiation|brachytherap\w*|radiosurgery|"
    r"transplant\w*|radical)\b", re.I)
# a sentence of the clinical response that is the clinician's (or the authors') reading, not the patient's course
_REASONING = re.compile(
    r"\b(attribut\w+|diagnos\w+|consistent with|suggest\w+|confirm\w+|interpret\w+|suspect\w+|presum\w+|"
    r"conclu\w+|thought to|ruled out|authors?)\b", re.I)
# ... or that tells what came after the definitive treatment. A follow-up visit inside the workup ("no better at
# the first follow-up after the antifungal trial") is the course of the case and stays.
_DEFINITIVE_CARE = re.compile(
    r"\b(adjuvant|maintenance|definitive|palliati\w+|rehabilitation|surveillance|disease-free|recurrence-free|"
    r"(?:no|without)(?: new| further| evidence of| signs? of)? recurren\w+)\b", re.I)
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
_T0_TOKEN = re.compile(r"\bT0(?:\s*[+-]\s*(?:P[0-9A-Z.,]*[0-9A-Z])?)?(?!\w)")


def is_prior(when: When) -> bool:
    """Dated before this presentation: history, not a step of the workup."""
    return when.kind == "before" or (when.kind == "exact" and (when.seconds or 0) < 0)


def _in_words(text: str) -> str:
    """Timeline notation that slipped into free text ("T0+P2D"), as the doctor would read it."""
    def words(m: re.Match) -> str:
        when = parse_timeline(m.group(0).replace(" ", ""))
        if when.kind == "exact" and when.seconds:
            return f"{when.span} {'after' if when.seconds > 0 else 'before'} presentation"
        return {"after": "after presentation", "before": "before presentation"}.get(when.kind, "presentation")
    return _T0_TOKEN.sub(words, text) if "T0" in text else text


def _definitive_drugs(case: dict) -> list[re.Pattern]:
    """The drugs of the definitive plan as whole-word patterns. `6_Definitive_Plan` is read here and nowhere
    else, and only for this: to keep out of the course any entry that names one of them."""
    plan = case.get("6_Definitive_Plan")
    names = set()
    for m in _dicts(plan.get("Medication_Definitive") if isinstance(plan, dict) else None):
        for part in re.split(r"[/,;+]|\band\b|\bwith\b|\bplus\b", re.sub(r"\(.*?\)", " ", _text(m.get("Drug_Name"))),
                             flags=re.I):
            words = re.findall(r"[a-z0-9]+", part.lower())
            if len("".join(words)) >= 4:
                names.add(r"\W+".join(words))
    return [re.compile(rf"(?<![a-z0-9]){name}(?![a-z0-9])", re.I) for name in sorted(names)]


def _course(case: dict, last_dated: float | None) -> tuple[list[dict], str, dict]:
    """(the procedures and treatments the doctor may be told, the clinical response, what was withheld).

    `3_Intervention` holds what was done between presentation and diagnosis,
    `4_Tx_Response.Clinical_Response` how the patient did. Both are diagnostic
    input: a result obtained after a procedure or a treatment cannot be read
    without knowing what was done before it. The definitive treatment and the
    follow-up are not, and an entry is withheld — fail-closed, counted and not
    carried — when it
      names a drug of the definitive plan             (definitive_drug),
      says in its name or date that it is the definitive treatment or the
      follow-up                                       (follow_up),
      took no sample and is placed by the note of its date after the etiologic
      workup, a diagnostic study, the confirmation, the staging or the
      pathology: the treatment of a diagnosis already made. One that took a
      sample stays — the examination of the sample follows it
                                                      (after_workup),
      took no sample and is, by its name, chemotherapy, radiotherapy, a
      transplant or radical surgery — unless it is where the case starts, at
      presentation                                    (cancer_therapy),
      is dated after every dated result of the case: nothing the doctor can
      order is known to follow it                     (after_every_result).
    A sentence of the response that names such a drug or such a treatment,
    states the clinician's reasoning, or tells what came after the definitive
    treatment is dropped the same way (response_sentences).

    An entry dated BEFORE this presentation is none of that. It is history,
    whatever it was, and is kept: `parse_profile` lists it with the records
    the patient arrived with."""
    drugs = _definitive_drugs(case)
    withheld = {"definitive_drug": 0, "after_every_result": 0, "follow_up": 0, "after_workup": 0,
                "cancer_therapy": 0, "response_sentences": 0}

    def named(text: str) -> bool:
        return any(d.search(text) for d in drugs)

    course = []
    box = case.get("3_Intervention")
    for e in _dicts(box.get("Procedure") if isinstance(box, dict) else None):
        name, timeline = _text(e.get("Name")).rstrip(". "), _text(e.get("Timeline"))
        details, sample = _in_words(_text(e.get("Details"))), _text(e.get("Sample_Obtained")).rstrip(". ")
        if not name:
            continue
        when = parse_timeline(timeline)
        if is_prior(when):
            course.append({"name": name, "details": details, "sample": sample, "timeline": timeline})
        elif named(" ".join((name, details, sample, timeline))):
            withheld["definitive_drug"] += 1
        elif _AFTER_DIAGNOSIS.search(f"{name} {timeline}"):
            withheld["follow_up"] += 1
        elif not sample and _AFTER_WORKUP.search(when.context):
            withheld["after_workup"] += 1
        elif not sample and _CANCER_THERAPY.search(name) and not (when.kind == "exact" and not when.seconds):
            withheld["cancer_therapy"] += 1
        elif when.kind == "exact" and (when.seconds or 0) > 0 and (last_dated is None or when.seconds > last_dated):
            withheld["after_every_result"] += 1
        else:
            course.append({"name": name, "details": details, "sample": sample, "timeline": timeline})
    kept = []
    response = case.get("4_Tx_Response")
    response = _in_words(_text(response.get("Clinical_Response"))) if isinstance(response, dict) else ""
    for sentence in filter(None, (s.strip() for s in _SENTENCE.split(response))):
        if named(sentence) or _REASONING.search(sentence) or _DEFINITIVE_CARE.search(sentence) \
                or _CANCER_THERAPY.search(sentence):
            withheld["response_sentences"] += 1
        else:
            kept.append(sentence)
    return course, " ".join(kept), withheld


def course_text(event: dict) -> str:
    """One procedure or treatment as the doctor reads it: what, when, what was found or given, what was taken."""
    when = parse_timeline(event.get("timeline"))
    label = time_label(when, 1, 0) or ("at presentation" if when.kind == "exact" and not when.seconds else "")
    details, sample = _text(event.get("details")), _text(event.get("sample"))
    said = ([details if details[-1] in ".!?" else f"{details}."] if details else []) \
        + ([f"Sample obtained: {sample}."] if sample else [])
    return _text(event.get("name")) + (f" ({label})" if label else "") + (": " + " ".join(said) if said else "")


def _precedes(done: When, result: When, rank: int) -> bool:
    """Is a procedure on record BEFORE a result?

    Stage order is the clock: `3_Intervention` comes before the treatment
    response and the etiology phases, so a later-stage result follows it —
    unless both carry an exact date and the dates say otherwise. The initial
    stage is the baseline: one of its results follows a procedure only when
    both are exactly dated and the result is the later one."""
    dated_done = done.kind == "exact" and (done.seconds or 0) > 0
    dated_result = result.kind == "exact" and (result.seconds or 0) > 0
    if rank >= 1:
        return done.seconds <= result.seconds if dated_done and dated_result else True
    return done.kind == "exact" and dated_result and done.seconds <= result.seconds


def _words(text: Any) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(text or "").lower()))


def patient_gold(row: dict, profile: dict) -> tuple[str, str, str]:
    """(diagnosis, Orphanet name, where the diagnosis comes from) of THIS patient.

    A multi-patient article carries the diagnoses of all its patients, joined
    by "|": graded on that, a patient would be right with another patient's
    disease. The patient's own diagnosis is RareArena's for the case
    ("rarearena"); failing that the article's when it names one disease
    ("article"); failing that the profile's own answer ("patient"). Of several
    Orphanet names the one that says the patient's diagnosis is kept — at least
    half its words — and none when no name does, so the diagnosis is graded."""
    article, own = _text(row.get("gold_diagnosis_article")), _text(row.get("rarearena_diagnosis"))
    answer, orpha = _text(profile.get("Gold_Answer")), _text(row.get("orpha_name"))
    if own:
        diagnosis, source = own, "rarearena"
    elif article and "|" not in article:
        diagnosis, source = article, "article"
    elif answer:
        diagnosis, source = answer, "patient"
    else:
        diagnosis, source = article, "article"
    if "|" in orpha:
        said = _words(own or answer)
        ranked = sorted(((len(_words(name) & said) / max(1, len(_words(name))), -i, name.strip())
                         for i, name in enumerate(orpha.split("|")) if name.strip()), reverse=True)
        orpha = ranked[0][2] if ranked and ranked[0][0] >= 0.5 else ""
    return diagnosis, orpha, source


def adapt_row(row: dict, images: dict[str, dict] | None = None, lines: bool = False) -> dict:
    """One phase-tree row -> the flat row sp_consult.parse_profile reads, plus stages.

    `images` is {image_id: {local_path, category, ...}}; a figure it does not
    know is served as its written report only. A row that is already adapted
    passes through. `lines` keeps each measured value of a laboratory test as
    a line of its own beside the report (`_tests`), which is what order level
    "hospital" returns a single test by; such a row says so in its schema."""
    if "staged" in row:
        return row
    profile = S._j(row.get("profile"))
    case = profile.get("Case_Profile") if isinstance(profile, dict) else None
    if not isinstance(case, dict):
        raise ValueError(
            f"staged_consult needs phase-tree profiles (profile.Case_Profile); row {row.get('pmcid')!r} has none. "
            "A flat sp_consult profile has no stages to release by.")
    tests, exam = _tests(case, lines), _exam(case.get("2_Initial_Dx") or {})
    cited = sorted({it["image_id"] for items in tests.values() for it in items if it.get("image_id")})
    known = images or {}
    dated = [when.seconds for items in (*tests.values(), *exam.values()) for it in items
             if (when := parse_timeline(it.get("timeline"))).kind == "exact" and (when.seconds or 0) > 0]
    course, response, withheld = _course(case, max(dated) if dated else None)
    diagnosis, orpha, source = patient_gold(row, profile)
    return {
        "pmcid": str(row.get("case_id") or row["pmcid"]),
        "source_pmcid": str(row.get("pmcid") or row.get("case_id")),
        "diagnosis": diagnosis,
        "orpha_name": orpha,
        "gold_answer": _text(profile.get("Gold_Answer")),
        "OSCE_Examination": _interview(case.get("OSCE_Examination") or {}),
        "Physical_Examination_Findings": exam,
        **tests,
        "Post_Baseline_Findings": [],
        "images": [{k: known[i][k] for k in _IMAGE_KEYS if k in known[i]}
                   for i in cited if known.get(i, {}).get("local_path")],
        "staged": {"schema": PROFILE_SCHEMA_LINES if lines else PROFILE_SCHEMA,
                   "stages": [label for label, _, _ in stages(case)],
                   "course": course, "response": response, "withheld": withheld, "gold_source": source},
    }


_INDEX_CACHE: dict[str, dict[str, dict]] = {}
_INDEX_MISSING: set[str] = set()


def load_image_index(path: Path | str) -> dict[str, dict]:
    """{image_id: image} from a profile table with an `images` column (the frozen test profiles)."""
    key = str(Path(path).resolve())
    if key not in _INDEX_CACHE:
        if Path(path).suffix == ".parquet":
            import pandas as pd
            cells = pd.read_parquet(path, columns=["images"])["images"].tolist()
        else:
            cells = [r.get("images") for r in _BASE_LOAD(Path(path))]
        _INDEX_CACHE[key] = {im["image_id"]: im for cell in cells for im in _dicts(S._j(cell)) if im.get("image_id")}
    return _INDEX_CACHE[key]


def _image_index() -> dict[str, dict]:
    path = (_STATE or {}).get("image_index") or DEFAULT_IMAGE_INDEX
    if Path(path).is_file():
        return load_image_index(path)
    if str(path) not in _INDEX_MISSING:                    # said once per path, not once per episode
        _INDEX_MISSING.add(str(path))
        LOG.warning("image index %s not found: every study is served as its written report", path)
    return {}


def load_profiles(path: Path) -> list[dict]:
    """sp_consult.load_profiles for phase-tree rows: each row comes back adapted."""
    rows = _BASE_LOAD(Path(path))
    index = _image_index() if any("staged" not in r for r in rows) else {}
    return [adapt_row(r, index, lines=order_level() == "hospital") for r in rows]


def dump_profiles(rows: list[dict], path: Path | str) -> None:
    """Write adapted rows as .jsonl, or as .parquet with nested columns as JSON strings (the frozen table's shape)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        import pandas as pd
        pd.DataFrame([{k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                       for k, v in r.items()} for r in rows]).to_parquet(path, index=False)
    else:
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Episode: frozen parse, then the release plan
# --------------------------------------------------------------------------- #

_PE_ITEM = {category: name for name, categories in S.PE_MENU_MAP.items() for category in categories}
_NO_SITE = ("Unmapped site", "Unspecified site")
# organ-system names the frozen site rules have no word for
_SYSTEM_PANELS = {"integumentary": "Skin Examination", "musculoskeletal": "Musculoskeletal Examination",
                  "constitutional": "General Examination", "visual": "Eye Examination",
                  "hematologic": "Hematologic, Lymphatic, and Immunologic Examination",
                  "gynecologic": "Genitourinary Examination"}


class StagedEpisode(S.Episode):
    """A sp_consult Episode plus its release plan.

    steps        {item key: [[record id, ...], ...]} — the stages of one
                 orderable item, earliest first; one order releases one list.
                 At order level "test" a study whose name states several
                 listed sites is in the stages of each of them
    later_of     {record id: (item key, stage index)} for every record that is
                 not in the first stage of the item it is counted under
    stage_of     {record id: stage label} ("initial", "tx_response", "etiology_2")
    panel_assets {figure label: the asset id its picture is served under, or
                 None when the picture is withheld} — what a label in a report
                 is translated by
    source_pmcid the article this patient comes from (`pmcid` is the episode id)
    source_items the adapted profile item each record was parsed from, in record
                 order (stage, timeline, test type, study number) — for audits;
                 the environment itself never reads it
    order_level  "test" when a test inside its category is what is ordered,
                 "pair" when the category is, "hospital" when an order of the
                 hospital order list is
    test_of      {record id: the test's name on its category's list} at order
                 level "test"; {} otherwise
    tests_of     {record id: every name it is filed under} — `test_of` first
    unsited      the records of a test ordered by site whose name is the test
                 and nothing more ("CT"): what an order of a site the case
                 holds nothing under is answered with
    parts        order level "hospital": {item key: {record id: [part, ...]}}
                 — which parts of a record an order returns. A laboratory
                 report with measured values has one part per value; any other
                 record is one part. None at the other levels, where a record
                 is always one part
    lines        {record id: [the text of each part]} for the records that have
                 more than a single part to return
    orders_of    {record id: [every order that returns some part of it]}
    unlinked     the records the order list's catalogue was not built with:
                 nothing returns them, and a run counts them
    course       the procedures and treatments of the adapted row (`staged.course`)
    course_of    {record id: [index into `course`, ...]} — what the record
                 places before that result; a record nothing was done before
                 has no entry
    course_events the entries of `course` at least one result follows, i.e.
                 the ones that can ever be reported
    response     the clinical response; `response_of` the records it is
                 reported with — those that follow everything in `course_events`
    prior        what the record holds from BEFORE this presentation, earliest
                 first, as text: listed with the patient history from the
                 first turn on"""


def split_item(item: str) -> tuple[str, str | None]:
    """An order_tests item as (category pair, test); the test is None for a bare category."""
    pair, sep, test = item.partition(ITEM_SEP)
    return (pair, test) if sep and test else (item, None)


def record_item(r: S.Record, test: str | None = None) -> str | None:
    """The key of the orderable item a record is served under (None: not on any menu).
    `test` is the record's name on its category's list, when tests are what is ordered."""
    if r.l1 == "Physical_Examination":
        name = _PE_ITEM.get(r.category)
        return f"pe:{name}" if name else None
    return (f"test:{r.l1}/{r.category}" + (f"{ITEM_SEP}{test}" if test else "")).lower()


def order_item(verb: str, item: str) -> str:
    """The same key, from what the doctor typed. An examination ordered as
    `Physical Examination/<category>` inside order_tests is that examination."""
    if verb == "physical_examination":
        return f"pe:{item}".lower()
    l1, _, l2 = item.partition("/")
    return f"pe:{l2}".lower() if l1 == S.PE_VIRTUAL_L1 else f"test:{item}".lower()


def order_steps(by_rank: dict[int, list[int]], when: dict[int, When]) -> list[list[int]]:
    """The stage groups of ONE item, earliest first.

    The initial stage is first whatever its records say. A later stage sits at
    its earliest result dated after presentation; one without such a date sits
    with the stage before it. Only a positive offset counts as a date: in the
    later stages a bare `T0` is mostly "interval not reported", not "at
    presentation". Ties keep container order."""
    placed, clock = [], 0.0
    for rank in sorted(by_rank):
        if rank == 0:
            placed.append((float("-inf"), rank, by_rank[rank]))
            continue
        dated = [when[i].seconds for i in by_rank[rank] if when[i].kind == "exact" and (when[i].seconds or 0) > 0]
        if dated:
            clock = min(dated)
        placed.append((clock, rank, by_rank[rank]))
    return [rids for _, _, rids in sorted(placed, key=lambda p: p[:2])]


def _site(text: str | None) -> str:
    probe = S.normalise((text or "").strip())
    return S.apply_rules(S.PE_REGION, probe, _NO_SITE[0]) if probe else _NO_SITE[1]


def exam_category(system: str, location: str | None) -> str:
    """sp_consult.classify_pe, plus the organ system when the examined site says nothing.

    The frozen bridge places an examination by its SITE alone; the old profiles
    always named one. A phase-tree finding often names only its system
    ("Neurologic", no location), which the bridge files under General."""
    frozen = S.classify_pe(system, location)
    if S.PE_SECTION_FINE.get(S._sect_key(system)) == "Vital_Signs" or _site(location) not in _NO_SITE:
        return frozen
    site = _site(system)
    if site not in _NO_SITE:
        return S.PANEL74.get(S._OM.PE_SITE_TO_PANEL.get(site), S.PE_OTHER)
    return _SYSTEM_PANELS.get(S.normalise(system), frozen)


_LABELS_CACHE: dict[str, dict[str, list[str]]] = {}


def registry_labels(cfg: S.Config) -> dict[str, list[str]]:
    """{image_id: [panel label, ...]} of this run's crop manifest; {} when it has none."""
    if cfg.panel_assets is None:
        return {}
    key = str(Path(cfg.panel_assets).resolve())
    if key not in _LABELS_CACHE:
        index: dict[str, list[str]] = {}
        for image_id, panel_id in S.load_panel_assets(cfg.panel_assets)["map"]:
            index.setdefault(image_id, []).append(panel_id)
        _LABELS_CACHE[key] = index
    return _LABELS_CACHE[key]


def settle_pictures(flat: dict, cfg: S.Config) -> dict:
    """The adapted row, with every whole-figure picture settled against this run's crop registry.

    The extraction read an unsegmented figure whole, so a study that cites one
    carries no registry label — none at all, or a position of its own making
    (FIG3_TOP_LEFT) — and the frozen lookup would leave it without its picture.
    The registry holds such a figure as ONE row; that row is the picture.

    But a whole figure can show more than the study being served: a later
    stage, a follow-up filed under the definitive plan. So a figure is served
    whole only to a study that is its sole citation in the profile. Cited by
    anything else, the picture is withheld and the study comes back as its
    written report — also when no registry is configured and sp_consult would
    hand the whole plate to every study that names it. A panel with a crop of
    its own is untouched: a crop shows that panel and nothing else."""
    labels = registry_labels(cfg)
    out = dict(flat)
    for section in S.TEST_SECTIONS:
        items = []
        for item in S._as_list(S._j(flat.get(section)) or []):
            image_id = item.get("image_id")
            own = labels.get(image_id, []) if image_id else []
            crop = len(own) > 1 and str(item.get("panel_id")) in own
            if image_id and not crop:
                if not item.get("sole_study"):
                    item = {k: v for k, v in item.items() if k not in ("image_id", "panel_id")}
                elif len(own) == 1:
                    item = {**item, "panel_id": own[0]}
            items.append(item)
        out[section] = items
    return out


def imaged_items(row: dict, cfg: S.Config):
    """sp_consult.imaged_items over the settled row: the coverage audit counts what is actually served."""
    return _BASE_IMAGED(settle_pictures(row, cfg) if "staged" in row else row, cfg)


def _flat_items(flat: dict) -> list[tuple[str | None, dict]]:
    """(section, item) in the order sp_consult.parse_profile turns a flat row into records."""
    out: list[tuple[str | None, dict]] = []
    for items in (S._j(flat.get("Physical_Examination_Findings")) or {}).values():
        out += [(None, it) for it in S._as_list(items)]
    for section in S.TEST_SECTIONS:
        out += [(section, it) for it in S._as_list(S._j(flat.get(section)) or [])]
    return out


_TEST_L1 = frozenset(l1 for l1, _, _ in S.TEST_SECTIONS.values())


def file_by_order(ep: StagedEpisode, kept: list[tuple[dict, S.Record]], catalog: H.Catalog) -> dict[int, list[str]]:
    """Order level "hospital": {record id: the keys of the orders that return it}, the first being the one the
    record is counted under; sets `ep.parts`, `ep.lines`, `ep.orders_of` and `ep.unlinked`.

    A record is returned by every order that would report it (`hospital_catalog`).
    A laboratory report with measured values and no picture is returned line by
    line — each value by the orders that report that analyte — so a single test
    returns its own value and a panel the values of its components. Every other
    record is returned whole, by each order the catalogue links its name to."""
    ep.parts, ep.lines, ep.orders_of, ep.unlinked = {}, {}, {}, []
    filed: dict[int, list[str]] = {}
    for item, r in kept:
        if r.l1 not in _TEST_L1:
            key = record_item(r)
            filed[r.rid] = [key] if key else []
            if key:
                ep.parts.setdefault(key, {})[r.rid] = [0]
            continue
        said = (r.l1, item.get("test_name"), item.get("modality"), item.get("stain"), item.get("findings"))
        whole = catalog.orders(*said)
        measured = [] if r.l1 != "Laboratory" or r.asset_id or r.asset_path else _dicts(item.get("results"))
        if measured:
            units = [catalog.line_orders(said[0], said[1], line.get("analyte"), *said[2:]) or whole
                     for line in measured]
        else:
            units = [whole]
        if not whole or not all(units):
            ep.unlinked.append(r.rid)
            filed[r.rid] = []
            continue
        if len(units) > 1:
            ep.lines[r.rid] = [str(line.get("text") or "") for line in measured]
        ep.orders_of[r.rid] = list(dict.fromkeys(label for unit in units for label in unit))
        for part, unit in enumerate(units):
            for label in dict.fromkeys(unit):
                ep.parts.setdefault(order_item("order_tests", label), {}).setdefault(r.rid, []).append(part)
        filed[r.rid] = [order_item("order_tests", label) for label in ep.orders_of[r.rid]]
    return filed


def parse_profile(row: dict, cfg: S.Config, swap_pool: list | None = None, rng=None) -> StagedEpisode:
    """sp_consult.parse_profile, then the release plan."""
    catalog = _catalog()
    hospital = isinstance(catalog, H.Catalog)
    flat = settle_pictures(adapt_row(row, None if "staged" in row else _image_index(), lines=hospital), cfg)
    if hospital and (S._j(flat.get("staged")) or {}).get("schema") != PROFILE_SCHEMA_LINES:
        raise ValueError(
            f"{flat.get('pmcid')}: order level \"hospital\" returns a laboratory report value by value and this "
            f"row was adapted without its measured values (schema {PROFILE_SCHEMA_LINES} expected). Adapt the "
            "phase-tree profiles again: --order-level hospital --dump-profiles <file>.")
    base = _BASE_PARSE(flat, cfg, swap_pool, rng)
    items = _flat_items(flat)
    if len(items) != len(base.records):
        raise RuntimeError(f"{flat['pmcid']}: {len(base.records)} records parsed from {len(items)} profile items")

    studies: dict[Any, list[tuple[dict, S.Record]]] = {}
    for n, ((section, item), r) in enumerate(zip(items, base.records)):
        if section is None:
            if "system" in item:
                r.category = exam_category(item["system"], item.get("location"))
        else:
            unmapped = S.TEST_SECTIONS[section][2]["Unmapped"]
            if r.native_category == unmapped and item.get("test_type"):
                # the name alone did not place it; the profile's own test type usually does
                native = S.classify_test(section, f"{item.get('test_name', '')} {item['test_type']}",
                                         item.get("modality"))
                if native != unmapped:
                    r.native_category, r.category = native, S.served_pair(r.l1, native, cfg.menu)[1]
        studies.setdefault((section, item.get("study", n)), []).append((item, r))

    # a test that cites several panels arrived as one record per panel, all with the same report: keep one per
    # picture that can actually be served, or a single written report when none can
    kept: list[tuple[dict, S.Record]] = []
    for group in studies.values():
        shown, seen = [], set()
        for item, r in group:
            if r.asset_id and r.asset_id not in seen:
                seen.add(r.asset_id)
                shown.append((item, r))
        kept += shown or group[:1]

    fields = {f.name: getattr(base, f.name) for f in dataclasses.fields(S.Episode)}
    ep = StagedEpisode(**{**fields, "records": [r for _, r in kept]})       # record ids restamped here
    when = {r.rid: parse_timeline(item.get("timeline")) for item, r in kept}
    rank = {r.rid: int(item.get("rank", 0)) for item, r in kept}
    # a result dated before presentation is no stage of this workup, whatever phase the profile files it under:
    # it is listed with the history (`prior`) and comes with the first order of its item
    earlier = {rid for rid, w in when.items() if is_prior(w)}
    ep.order_level = "pair" if catalog is None else "hospital" if hospital else "test"
    ep.parts, ep.lines, ep.orders_of, ep.unlinked = None, {}, {}, []
    named = [] if catalog is None or hospital else [(item, r) for item, r in kept if r.l1 in C.RULES]
    ep.tests_of = {r.rid: catalog.name_tests(r.l1, r.category, item.get("test_name"), item.get("test_type"))
                   for item, r in named}
    ep.test_of = {rid: tests[0] for rid, tests in ep.tests_of.items()}
    ep.unsited = frozenset(r.rid for item, r in named
                           if catalog.unsited(r.l1, r.category, item.get("test_name"), item.get("test_type")))
    # every item key a record is served under, the one it is counted under first
    if hospital:
        filed = file_by_order(ep, kept, catalog)
    else:
        filed = {r.rid: [key for test in ep.tests_of.get(r.rid, [None]) if (key := record_item(r, test))]
                 for r in ep.records}
    groups: dict[str, dict[int, list[int]]] = {}
    for r in ep.records:
        for key in filed[r.rid]:
            groups.setdefault(key, {}).setdefault(0 if r.rid in earlier else rank[r.rid], []).append(r.rid)
    ep.steps = {key: order_steps(by_rank, when) for key, by_rank in groups.items()}
    counted = {r.rid: (filed[r.rid] or [None])[0] for r in ep.records}                 # one item per record
    ep.later_of = {rid: (key, step) for key, steps in ep.steps.items() for step, rids in enumerate(steps) if step
                   for rid in rids if counted[rid] == key}
    ep.stage_of = {r.rid: item.get("stage", "initial") for item, r in kept}
    ep.source_items = [item for item, _ in kept]
    ep.panel_assets = {}
    for (_, item), r in zip(items, base.records):          # every panel, the merged ones included
        if item.get("figure_label"):
            ep.panel_assets.setdefault(item["figure_label"], r.asset_id)
    ep.source_pmcid = str(flat.get("source_pmcid") or flat["pmcid"])
    for key, steps in ep.steps.items():
        for step, rids in enumerate(steps):
            for rid in rids:
                label = time_label(when[rid], rank[rid], step) if counted[rid] == key else ""     # said once
                if label:
                    ep.records[rid].name = f"{ep.records[rid].name} ({label})"

    # the course of the case: which procedures and treatments each result follows
    staged = S._j(flat.get("staged"))
    staged = staged if isinstance(staged, dict) else {}
    ep.course = _dicts(staged.get("course"))
    done = [parse_timeline(event.get("timeline")) for event in ep.course]
    ep.course_of = {}
    for r in ep.records:
        found = [] if r.rid in earlier else [i for i, at in enumerate(done)
                                             if not is_prior(at) and _precedes(at, when[r.rid], rank[r.rid])]
        if found:
            ep.course_of[r.rid] = found
    ep.course_events = sorted({i for found in ep.course_of.values() for i in found})
    ep.response = _text(staged.get("response"))
    ep.response_of = frozenset(
        r.rid for r in ep.records
        if ep.response and r.rid not in earlier and ep.course_of.get(r.rid, []) == ep.course_events
        and (rank[r.rid] >= 1 or ep.course_events))

    # ... and what the record holds from before this presentation, earliest first (undated last)
    def plain(text: str) -> str:                       # no picture has been handed over yet
        return _PANEL_TOKEN.sub(lambda m: plain_panel(m.group(0)), _PANEL_RANGE.sub(_spell_range, text))

    def age(at: When) -> float:
        return at.seconds if at.kind == "exact" else 0.0

    old = [(age(when[r.rid]), ("Examination, " if r.l1 == "Physical_Examination" else "")
            + f"{r.name}: {plain(r.findings or '(no findings text)')}") for r in ep.records if r.rid in earlier]
    old += [(age(at), plain(course_text(event))) for event, at in zip(ep.course, done) if is_prior(at)]
    ep.prior = list(dict.fromkeys(text for _, text in sorted(old, key=lambda entry: entry[0])))
    return ep


# --------------------------------------------------------------------------- #
# Environment: one stage per order
# --------------------------------------------------------------------------- #

NO_LATER_LINE = "No later result in record."
# order level "test", a test that is ordered by site (see point 4 of the module docstring)
SAME_STUDY_LINE = "Same study as {label}, already returned."
ANSWERED_LINE = ("Not available in record. The record holds a study of this kind that does not state its {what}; "
                 "it is returned as {label}.")

FROZEN_RULE = ('never repeat a category, pair, query, or consult already used; results come only from the case '
               'record and "Not available in record." is final;')
FROZEN_ORDER_LINE = ("<action>order_tests: 1-{max_items} test categories as L1/L2 pairs, e.g. order_tests: "
                     "Laboratory/Hematology, Imaging/Computed Tomography</action> — choose EXACT pairs from:")


_UNIT = {"pair": ("an examination category or test pair", "the same category or pair", "a category or pair"),
         "test": ("an examination category or of a test", "the same examination category or test",
                  "an examination category or test")}
_UNIT["hospital"] = _UNIT["test"]

RECORD_RULE = 'results come only from the case record and "Not available in record." is final;'
# order level "hospital": what an order returns, and that a test the record does not hold closes nothing else
HOSPITAL_RECORD_RULE = (
    'results come only from the case record: an order returns what that order reports — a panel the results of its '
    'components, a single test its own value, an imaging or pathology order the studies of the region or site it '
    'names — under the name the record gives the result; "Not available in record." is final for that test only: '
    'other tests of its category can still be ordered;')


def staged_rule(hint: bool, level: str = "pair") -> str:
    """The sentence that replaces FROZEN_RULE in the workup menu."""
    first, again, unit = _UNIT[level]
    head = ("results follow the case chronology — the record runs from presentation until the diagnosis was made, "
            "through the procedures and treatments carried out on the way, which you do not order: each is reported "
            f"to you with the first result obtained after it; the first order of {first} returns only its earliest "
            f"results, and ordering {again} again returns its next later results — typically those obtained after a "
            "procedure or treatment, with a note of what was done before it")
    tail = (f'; never repeat a query, a consult, or {unit} already used; '
            + (HOSPITAL_RECORD_RULE if level == "hospital" else RECORD_RULE))
    if hint:
        return head + f"; {unit} is already used once nothing later is on record" + tail
    return head + f', or "{NO_LATER_LINE}" once none is left, which closes it' + tail


# What the environment says about the course of the case, and where.
COURSE_LINE = "[Case course before the result below — {what}]"
RESPONSE_LINE = "[Case course before the result below — clinical response: {what}]"
AFTER_COURSE = "after a procedure or treatment"         # on an item whose next result follows one
PRIOR_SECTION = "records before this presentation"      # the heading of an earlier record among the history facts

# Appended to the frozen workup rules (full on the first workup turn, brief afterwards).
COURSE_RULES_FULL = """COURSE OF THE CASE (procedures and treatments)

The record follows the patient from presentation until the diagnosis was made.
The procedures and treatments carried out on the way were the treating team's:
you do not order them. Each is reported to you, as a bracketed "Case course"
note, with the first result obtained after it.

- A test that was repeated after a procedure or treatment holds a later result:
  order the same test again to get it. "Later results on record" lists the
  tests and examinations that hold one.
- Read the pair. What changed after the procedure or treatment — and what did
  not — is evidence about the cause: a response or a failure to respond, a
  finding that appears, persists or resolves.
- Results and procedures dated before this presentation are listed with the
  patient history as "records before this presentation": they are the baseline."""

COURSE_RULES_BRIEF = (' A test repeated after a procedure or treatment holds a later result: order the same test '
                      'again, and weigh the change against the "Case course" note returned with it.')


def prompt_sha(hint: bool, level: str) -> str:
    """Every sentence this module puts before the doctor, as one hash: two runs under different wording never
    share a table silently."""
    text = "\n".join((staged_rule(hint, level), COURSE_RULES_FULL, COURSE_RULES_BRIEF, COURSE_LINE, RESPONSE_LINE,
                      AFTER_COURSE, PRIOR_SECTION))
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def order_line(max_categories: int, max_tests: int,
               example: tuple[str, str] = ("Laboratory/Hematology", "Imaging/Computed Tomography")) -> str:
    """The order_tests line of the workup menu at order levels "test" and "hospital"; `example` is two
    categories of the menu the line is printed above."""
    return (f"<action>order_tests: 1-{max_categories} test categories as L1/L2 pairs, e.g. order_tests: "
            f"{example[0]}, {example[1]}</action> — you are then shown, at no cost, the tests "
            f"that can be ordered under each category you named and choose 1-{max_tests} of them per category: only "
            "the tests you choose are returned, and a category can be named again later for its other tests. Choose "
            "EXACT pairs from:")


def is_category(item: str) -> bool:
    """A test category named on its own — no test chosen inside it (an examination typed in an order is not one)."""
    return split_item(item)[1] is None and not item.startswith(S.PE_VIRTUAL_L1 + "/")


class StagedEnv(S.Env):
    """sp_consult.Env that returns one stage of an ordered item per order.

    `used` keeps its frozen meaning — the items the validator refuses — so the
    prompt's "Already used" line works as it is: an item enters it only when
    it is closed.

    At order levels "test" and "hospital" (`catalog` is set) an order_tests
    item is `L1/L2: test`, a test on the catalogue's list of that category.
    The category alone is never an item: it is what the doctor names to be
    shown the list (`ListingDoctor`), and what `validate` sends back when no
    test was chosen under it.

    What goes out is counted in PARTS of records. Everywhere but at order
    level "hospital" a record is one part; there a laboratory report with
    measured values has one part per value (`StagedEpisode.parts`), and an
    order returns the parts it reports."""

    def __init__(self, cfg: S.Config, ep: S.Episode, swap_pool: list = ()):
        if cfg.prompt_version < 3 or cfg.prompt_contract < 3:
            raise ValueError("staged_consult runs the live contract only: prompt_version 3, prompt_contract 3")
        super().__init__(cfg, ep, swap_pool)
        self.later_hint = later_hint()
        self.catalog = _catalog() if getattr(ep, "order_level", "pair") in TWO_LEVEL else None
        self.max_categories, self.max_tests = order_caps()
        self.staged_done: dict[str, int] = {}     # item key -> the stage it last returned (1-based)
        self.staged_label: dict[str, str] = {}    # item key -> the menu name it was last ordered under
        # record id -> the item it was FIRST returned under. (`released` is sp_consult's own: the records whose
        # written interpretation a consult has handed over.)
        self.staged_out: dict[int, str] = {}
        # (record id, part) -> the item that part was returned under: a part goes out once
        self.units_out: dict[tuple[int, int], str] = {}
        # this order: {item as served: (key, its stages, the stage returned, the records returned)}, the parts
        # each item returned, and {a site the case holds nothing under: the unsited entry of its test, returned
        # in its place}
        self._turn: dict[str, tuple[str, list[list[S.Record]], int, list[S.Record]]] = {}
        self._taken: dict[str, list[tuple[int, int]]] = {}
        self._answered: dict[str, str] = {}
        # the course of the case: the procedures and treatments already reported, and whether the response was
        self.course_shown: set[int] = set()
        self.response_shown = False
        session = getattr(_LOCAL, "session", None)
        if session is not None:                   # the doctor of this episode reads its lists off this env
            session.env = self

    def _exam_or_tests(self, verb: str, items: list[str],
                       match: Callable[[str], list[S.Record]]) -> tuple[str, list[dict], dict]:
        """Serve the NEXT stage of every ordered item: of the item's stages, the
        earliest that still holds something the item returns and that was not
        yet returned — that, of those records.

        A part of a record is returned once. Under an order level where every
        record is filed under one item that is simply stage after stage; a
        study filed under several sites, or returned by several orders, goes
        out with the first of them that is ordered, and a report returned line
        by line gives each order the lines it reports (`_portion`).
        `match` — every record of the item — is used only for an Episode that
        carries no plan, which is then one stage: the frozen behaviour."""
        self._turn, self._taken, self._answered = {}, {}, {}
        gone = set(self.units_out)                   # ... and what this very order has already handed out
        for item in dict.fromkeys(items):
            steps, only = self._stages(verb, item, match), None
            if not steps:
                entry = self._unsited_entry(verb, item, items, gone)
                if entry:
                    self._answered[item] = entry
                    self.used.add(f"{verb}:{item.lower()}")           # final, like any item the record does not hold
                    if entry in self._turn:
                        continue                                      # ... and already answering another site
                    item, steps, only = entry, self._stages(verb, entry, match), self.ep.unsited
            key = order_item(verb, item)
            fresh = [[(r, left) for r in stage
                      if (only is None or r.rid in only) and (left := self._left(key, r.rid, gone))] for stage in steps]
            k = next((i for i, stage in enumerate(fresh) if stage), len(steps))
            taken = fresh[k] if k < len(steps) else []
            self._taken[item] = [(r.rid, part) for r, left in taken for part in left]
            gone.update(self._taken[item])
            self._turn[item] = (key, steps, k, [self._portion(r, left, gone) for r, left in taken])
        # resolved once per order: the frozen loop asks for an item's records several times
        now = {item: out for item, (_, _, _, out) in self._turn.items()}
        return super()._exam_or_tests(verb, list(self._turn), lambda item: now[item])

    def _units(self, key: str, rid: int):
        """The parts of a record that an order of `key` returns: the record, as one part, unless the episode
        files its records part by part (order level "hospital")."""
        parts = getattr(self.ep, "parts", None)
        return (0,) if parts is None else parts.get(key, {}).get(rid, ())

    def _left(self, key: str, rid: int, gone: Any = None) -> list[int]:
        """... and those of them not yet returned."""
        gone = self.units_out if gone is None else gone
        return [part for part in self._units(key, rid) if (rid, part) not in gone]

    def _portion(self, r: S.Record, left: list[int], gone: set) -> S.Record:
        """What one order returns of a record: the record. Of a report that is returned line by line, the lines
        this order reports and nothing else — until the order that returns the last line still out, which
        returns the report whole, its sentence included."""
        lines = (getattr(self.ep, "lines", None) or {}).get(r.rid)
        if not lines or all((r.rid, part) in gone for part in range(len(lines))):
            return r
        return dataclasses.replace(r, findings="; ".join(lines[part] for part in left) + ".")

    def _stages(self, verb: str, item: str, match: Callable[[str], list[S.Record]]) -> list[list[S.Record]]:
        plan = getattr(self.ep, "steps", None)
        if plan is None:
            found = match(item)
            return [found] if found else []
        return [[self.ep.records[i] for i in rids] for rids in plan.get(order_item(verb, item), [])]

    def _unsited_entry(self, verb: str, item: str, items: list[str], gone: set[int]) -> str | None:
        """What an order of `item` is answered with when the case holds nothing under it (point 4b of the module
        docstring): the unsited entry of the same test — "CT of other or unspecified region" for "CT of
        abdomen" — while it holds a study, not yet returned, whose name states no site at all. None otherwise;
        also when that entry is itself ordered in this action."""
        plan = getattr(self.ep, "steps", None)
        if self.catalog is None or verb != "order_tests" or plan is None:
            return None
        pair, test = split_item(item)
        rest = self.catalog.rest_of(pair, test) if test else None
        entry = f"{pair}{ITEM_SEP}{rest}" if rest else None
        if not entry or entry in items:
            return None
        if entry in self._answered.values():
            return entry
        held = plan.get(order_item(verb, entry), ())
        return entry if any(i in self.ep.unsited and (i, 0) not in gone for rids in held for i in rids) else None

    def has_later(self, key: str) -> bool:
        """Does an item that has been ordered still hold something that was not returned?"""
        plan = getattr(self.ep, "steps", None) or {}
        return key in self.staged_label and any(self._left(key, i) for rids in plan.get(key, ()) for i in rids)

    def follows_course(self, key: str) -> bool:
        """Does the NEXT result of an ordered item follow a procedure or treatment that the results already
        returned for it came before? Says that something was done in between — not what."""
        course_of = getattr(self.ep, "course_of", None) or {}
        plan = (getattr(self.ep, "steps", None) or {}).get(key, ())
        back = {i for rids in plan for rid in rids if len(self._left(key, rid)) < len(self._units(key, rid))
                for i in course_of.get(rid, ())}
        ahead = next(([rid for rid in rids if self._left(key, rid)] for rids in plan
                      if any(self._left(key, rid) for rid in rids)), [])
        return any(i not in back for rid in ahead for i in course_of.get(rid, ()))

    def _course_notes(self, lines: list[str]) -> dict | None:
        """Report what was done before the results of this order: above the first result that follows it, every
        procedure or treatment not yet reported, then the clinical response once a result follows all of them.
        Each is said once in an episode. Returns what was reported, for the record; None when nothing was."""
        course_of = getattr(self.ep, "course_of", None)
        if course_of is None:
            return None
        events: list[str] = []
        answered = False
        for item, (_, _, _, out) in self._turn.items():
            for r in out:
                new = [i for i in course_of.get(r.rid, ()) if i not in self.course_shown]
                answer = r.rid in self.ep.response_of and not self.response_shown
                if not (new or answer):
                    continue
                notes = [COURSE_LINE.format(what=course_text(self.ep.course[i])) for i in new]
                if answer:
                    notes.append(RESPONSE_LINE.format(what=self.ep.response))
                # above its own line; above the item's first line when the frozen loop folded that record into
                # another line of the same study
                at = next((n for head in (f"{item} — {r.name}: ", f"{item} — ")
                           for n, line in enumerate(lines) if line.startswith(head)), len(lines))
                lines[at:at] = notes
                self.course_shown.update(new)
                self.response_shown = self.response_shown or answer
                events += [self.ep.course[i]["name"] for i in new]
                answered = answered or answer
        return {"events": events, "response": answered} if events or answered else None

    def validate(self, verb: str, payload: Any, phase: str, asks_used: int, must_end: bool, wk_used: int = 0,
                 dropped: tuple[str, ...] = ()) -> str | None:
        """The frozen validator. Its refusal of a closed item ends "never repeat
        a category"; here a repeat is how the next stage is ordered, so that
        clause says what closed the item instead. The head of the sentence —
        what the terse refusal and the malformed-action ledger key on — stays."""
        if self.catalog is not None and verb == "order_tests":
            err = self._validate_tests(payload or [], phase, asks_used, must_end, wk_used, dropped)
        else:
            err = super().validate(verb, payload, phase, asks_used, must_end, wk_used, dropped=dropped)
        if err:
            for clause in ("; never repeat a category", "; never repeat a pair"):
                err = err.replace(clause, "; nothing later is on record")
        return err

    def _validate_tests(self, payload: list[str], phase: str, asks_used: int, must_end: bool, wk_used: int,
                        dropped: tuple[str, ...]) -> str | None:
        """order_tests at order level "test": `L1/L2: test` items, at most
        `max_categories` categories and `max_tests` tests inside each."""
        pairs = list(dict.fromkeys(split_item(x)[0] for x in payload))
        # the frozen validator, one category at a time: every guard that is not a count stays its own — the
        # phase, the budget, an unknown pair, an examination already done
        for probe in [[p] for p in pairs] or [[]]:
            err = super().validate("order_tests", probe, phase, asks_used, must_end, wk_used, dropped=dropped)
            if err and dropped and ITEM_SEP in dropped[0] and err.startswith("unknown category"):
                return f"unknown test '{dropped[0]}'; use the exact names on the list of its category"
            if err and err.startswith("give 1-"):
                return f"give 1-{self.max_categories} L1/L2 test pairs from the menu, e.g. Laboratory/Hematology"
            if err:
                return err
        if len(pairs) > self.max_categories:
            return f"at most {self.max_categories} test categories per action"
        chosen: dict[str, list[str]] = {}
        for x in payload:
            pair, test = split_item(x)
            if test:
                chosen.setdefault(pair, []).append(test)
        bare = [x for x in payload if is_category(x)]          # a category is never an item: nothing is filed under it
        if bare:
            return (f"no test chosen under {bare}; choose 1-{self.max_tests} tests of each category from its list, "
                    "written as 'L1/L2: test, test'")
        unknown = [f"{pair}{ITEM_SEP}{t}" for pair, tests in chosen.items()
                   for t in tests if t not in self.catalog.tests(pair)]
        if unknown:
            return f"unknown tests {unknown}; use the exact names on the list of each category"
        over = [pair for pair, tests in chosen.items() if len(tests) > self.max_tests]
        if over:
            return f"at most {self.max_tests} tests per category ({', '.join(over)})"
        dup = [x for x in payload if f"order_tests:{x.lower()}" in self.used]
        if dup:
            return f"already ordered: {dup}; nothing later is on record" + self.ESCAPE
        return None

    def prepare_list(self, verb: str, items: list[str], dropped: tuple[str, ...] = ()) -> tuple[list[str], list[str]]:
        """The frozen rule (rule_violation=noop: run the admissible part of a
        list, say what was left out), with the counts of order level "test"."""
        if self.catalog is None or verb != "order_tests":
            return super().prepare_list(verb, items, dropped)
        notes: list[str] = []
        kept: list[str] = []
        per_pair: dict[str, int] = {}
        for x in dict.fromkeys(items):
            pair, test = split_item(x)
            exam = pair.startswith(S.PE_VIRTUAL_L1 + "/")
            if is_category(x):
                notes.append(f"{x}: no test chosen from its list, skipped")
            elif f"order_tests:{x.lower()}" in self.used or (
                    exam and f"physical_examination:{pair.partition('/')[2].lower()}" in self.used):
                notes.append(f"{x}: already {'examined' if exam else 'ordered'}, skipped")
            elif not exam and test not in self.catalog.tests(pair):
                notes.append(f"{x}: not on the list, skipped")
            elif pair not in per_pair and len(per_pair) >= self.max_categories:
                notes.append(f"at most {self.max_categories} test categories per action: {x} not taken")
            elif per_pair.get(pair, 0) >= self.max_tests:
                notes.append(f"at most {self.max_tests} tests per category: {x} not taken")
            else:
                per_pair[pair] = per_pair.get(pair, 0) + 1
                kept.append(x)
        for d in dropped:
            notes.append(f"{d}: not on the {'list' if ITEM_SEP in d else 'menu'}, skipped")
        return kept, notes

    def execute(self, verb: str, payload: Any) -> tuple[str, list[dict], dict]:
        self._turn, self._taken, self._answered = {}, {}, {}
        by_category = verb == "order_tests" and getattr(self.ep, "order_level", "") == "hospital"
        queued = len(self._dq()) if by_category else 0
        text, parts, extras = super().execute(verb, payload)
        if verb not in S.LIST_VERBS and verb != "consult_specialist":
            return text, parts, extras
        if by_category and "ordered_items" in extras:
            extras["ordered_items"] = self._gate_names(extras["ordered_items"])
            for batch in self._dq()[queued:]:                       # the pictures of this order checked later
                batch["ordered"] = list(extras["ordered_items"])
        lines = text.split("\n")
        if verb in S.LIST_VERBS:
            report = {}
            for item, (key, _, k, out) in self._turn.items():       # what went out, before any item is closed on it
                if out:
                    self.staged_done[key], self.staged_label[key] = k + 1, item
                    for r in out:
                        self.staged_out.setdefault(r.rid, item)
                    self.units_out.update((unit, item) for unit in self._taken[item])
            for item, (key, steps, k, out) in self._turn.items():
                if steps and not out:
                    # everything it returns of the studies filed under it has been returned: under this name —
                    # nothing later is left — or under another site, or another order, of the same study
                    under = list(dict.fromkeys(
                        self.units_out[r.rid, part] for stage in steps for r in stage
                        for part in self._units(key, r.rid) if (r.rid, part) in self.units_out))
                    said = NO_LATER_LINE if item in under or not under else SAME_STUDY_LINE.format(label=" and ".join(under))
                    lines = [f"{item}: {said}" if line == f"{item}: Not available in record." else line
                             for line in lines]
                # closed: nothing was on record, a repeat found nothing new, or the last stage just went out
                # and the doctor is told so (hint on)
                closed = not out or (self.later_hint
                                     and not any(self._left(key, r.rid) for stage in steps for r in stage))
                if not closed:
                    self._reopen(key, item)
                report[item] = {"stage": k + 1 if out else 0, "of": len(steps), "closed": closed}
            for item, entry in self._answered.items():              # each said just above what answers it, in order
                at = next((i for i, line in enumerate(lines) if line.startswith((f"{entry} — ", f"{entry}: "))),
                          len(lines))
                what = C.REST[entry.partition("/")[0]].split()[-1]                           # "region" | "site"
                lines.insert(at, f"{item}: " + ANSWERED_LINE.format(what=what, label=entry))
                report[item] = {"stage": 0, "of": 0, "closed": True, "answered_by": entry}
            if self.later_hint:
                # an item left open for its later results is closed once another site of the same study took them
                for key, label in self.staged_label.items():
                    if key.startswith("test:") and not self.has_later(key):
                        self.used.add(f"order_tests:{label.lower()}")
            extras["staged"] = report
            told = self._course_notes(lines)
            if told:
                extras["course"] = told
        # a study read from several pictures carries ONE report: say it once
        seen: set[str] = set()
        once = [line for line in lines if not line.strip() or not (line in seen or seen.add(line))]
        return self._name_panels("\n".join(once)), parts, extras

    def _gate_names(self, items: list[str]) -> list[str]:
        """What the integrity gate is told was ordered, at order level "hospital": the CATEGORY of every order —
        the gate prompt's own word, and what it is told at order level "pair" — never the test. An order returns
        a study under a name that may claim more than the study's own name states, or another part of it
        ("CT — Abdomen" a CT of chest and abdomen); the gate compares the picture with what it is told, and the
        study's own name is on its `Returned:` line. A picture the last line of several categories returns is of
        none of them by name: that order is named by its section."""
        orders_of = getattr(self.ep, "orders_of", None) or {}
        told = []
        for item in items:
            pair, test = split_item(item)
            pictures = [r for r in self._turn.get(item, ("", [], 0, []))[3] if r.asset_path]
            adrift = test == H.OTHER and any(
                len({split_item(label)[0] for label in orders_of.get(r.rid, ())}) > 1 for r in pictures)
            told.append(pair.partition("/")[0] if adrift else pair)
        return list(dict.fromkeys(told))

    def _reopen(self, key: str, item: str) -> None:
        if key.startswith("pe:"):
            self.used.discard(f"physical_examination:{key[3:]}")
            self.used.discard(f"order_tests:{S.PE_VIRTUAL_L1.lower()}/{key[3:]}")
        else:
            self.used.discard(f"order_tests:{item.lower()}")

    def _name_panels(self, text: str) -> str:
        """Figure labels in a report, as the doctor knows the pictures.

        A phase-tree finding is one report over all the panels of its study and
        names them by the source article's labels ("FIG1A shows ..., FIG1B marks
        ..."). A panel the doctor was handed becomes the IMG-n it was served as
        (with its panel when several share one picture); any other label becomes
        plain words ("image 1A"), so no report points at a figure of the article."""
        assets = getattr(self.ep, "panel_assets", None)
        if assets is None or "FIG" not in text:
            return text
        shared = collections.Counter(a for a in assets.values() if a)

        def name(m: re.Match) -> str:
            label = m.group(0)
            asset = assets.get(label)
            alias = self.asset_aliases.get(asset) if asset else None
            if not alias:
                return plain_panel(label)
            panel = panel_words(label)[1]
            return f"{alias} ({panel})" if shared[asset] > 1 and panel else alias
        return _PANEL_TOKEN.sub(name, _PANEL_RANGE.sub(_spell_range, text))

    def _search(self, query: str) -> tuple[str, list[dict], dict]:
        """The search excludes the SOURCE ARTICLE; the episode id of a split patient is not one."""
        ep, case_id = self.ep, self.ep.pmcid
        ep.pmcid = getattr(ep, "source_pmcid", None) or case_id
        try:
            return super()._search(query)
        finally:
            ep.pmcid = case_id


def render_used_line(env: Any) -> str:
    """sp_consult.render_used_line, plus the items that still hold a later result (hint on)."""
    line = _BASE_USED_LINE(env)
    if not (getattr(env, "staged_label", None) and getattr(env, "later_hint", False)):
        return line
    later = sorted(key for key in env.staged_label if env.has_later(key))

    def said(key: str, label: str) -> str:              # ... and which of them come after something was done
        return f"{label} ({AFTER_COURSE})" if env.follows_course(key) else label

    exams = [said(key, key[3:]) for key in later if key.startswith("pe:")]
    tests = [said(key, env.staged_label[key]) for key in later if key.startswith("test:")]
    parts = ([f"physical_examination: {', '.join(exams)}"] if exams else []) \
        + ([f"order_tests: {', '.join(tests)}"] if tests else [])
    return line + ("\nLater results on record (order again for the next): " + "; ".join(parts) if parts else "")


def new_deck(ep: Any = None) -> dict:
    """sp_consult.new_deck, plus what the record holds from before this presentation.

    Those records are on file when the patient walks in: no question and no
    order brings them. They ride beside the patient's facts, not among them —
    `known_facts` stays what the interview elicited, so fact recall is
    untouched."""
    deck = _BASE_NEW_DECK(ep)
    earlier = list(getattr(ep, "prior", None) or [])
    if earlier:
        deck["prior_records"] = earlier
    return deck


def render_facts(deck: dict) -> str:
    """sp_consult.render_facts, then the earlier records: in the interview's known facts, in the workup's patient
    history and in the concluding prompt alike."""
    text = _BASE_RENDER_FACTS(deck)
    earlier = [f"- ({PRIOR_SECTION}) {line}" for line in deck.get("prior_records", ())]
    return "\n".join(([text] if deck["known_facts"] else []) + earlier) if earlier else text


# --------------------------------------------------------------------------- #
# Order level "test": the category first, then the tests inside it
# --------------------------------------------------------------------------- #

_BASE_PARSE_DOCTOR = S.parse_doctor_ex


class Session:
    """What the doctor agent and the environment of ONE episode share. The frozen
    loop builds the environment itself and hands the agent nothing but
    messages, so the two meet here, on the thread the episode runs on."""

    def __init__(self) -> None:
        self.env: StagedEnv | None = None
        self.listings: dict[Any, list[dict]] = {}     # turn number -> the lists shown while that turn was decided


def listing_notes(env: StagedEnv, pair: str) -> dict[str, str]:
    """{test: what this doctor's own orders already settled about it} — closed, or served with a later result
    still on record (hint on). Only a test the doctor has ordered carries a note: a list never says what the
    record holds."""
    served = {label: key for key, label in env.staged_label.items()}
    notes: dict[str, str] = {}
    for test in env.catalog.tests(pair):
        item = f"{pair}{ITEM_SEP}{test}"
        if f"order_tests:{item.lower()}" in env.used:
            notes[test] = "already used"
        elif env.later_hint and item in served and env.has_later(served[item]):
            notes[test] = "a later result is on record" + (
                f", {AFTER_COURSE}" if env.follows_course(served[item]) else "")
    return notes


def render_listing(catalog: C.Catalog, pairs: list[str], notes: dict[str, dict[str, str]] | None = None,
                   max_categories: int = MAX_CATEGORIES, max_tests: int = MAX_TESTS,
                   unlisted: list[str] | tuple[str, ...] = (), unknown: list[str] | tuple[str, ...] = ()) -> str:
    """What a doctor is sent for naming test categories: the tests that can be ordered under each of them.

    The list of a category is the catalogue's and the same for every case;
    `notes` adds only what this doctor's earlier orders settled. A record keeps
    the arguments (`turns[].test_listing`), so the message can be re-rendered."""
    notes = notes or {}
    out = [f"Tests that can be ordered under the categor{'y' if len(pairs) == 1 else 'ies'} you named. The list of a "
           "category is the same for every patient: it does not say what this patient's record holds."]
    for pair in pairs:
        out.append("")
        out.append(pair)
        out += [f"  - {test}" + (f" ({notes[pair][test]})" if test in notes.get(pair, {}) else "")
                for test in catalog.tests(pair)]
    out.append("")
    if unlisted:
        out.append(f"Not listed (at most {max_categories} categories per action): {', '.join(unlisted)}.")
    if unknown:
        out.append(f"Not recognised: {', '.join(unknown)}.")
    out.append(f"Nothing has been ordered yet. Choose 1-{max_tests} tests per category, by their exact names; a "
               "category you no longer want can be left out. Answer as before, with your <reasoning> and one <action> "
               "that names every test you order, in this form:")
    out.append(f"<action>order_tests: {catalog.example}</action>")
    return "\n".join(out)


class ListingDoctor:
    """The doctor agent of one episode, plus the half-step that makes an order two-level.

    The frozen loop asks for one action per turn. When the answer names test
    categories, this asks once more inside the same turn — the tests that can
    be ordered under each category, then the doctor's choice among them — and
    hands the loop the choice. The loop never sees the exchange: nothing is charged for
    it, and a list does not enter the workup log every later prompt replays.
    A rejection the loop sends back is answered with the lists still in view."""

    def __init__(self, doctor: Any, cfg: S.Config, session: Session):
        self._doctor, self._cfg, self._session = doctor, cfg, session
        self._step: Any = None
        self._convo: list[dict] = []       # this turn's conversation as the model saw it, lists included
        self._listed: list[str] = []       # the categories this turn has listed
        self._rounds = 0

    def __getattr__(self, name: str) -> Any:               # model, name, usage_log, ...: the agent's own
        return getattr(self._doctor, name)

    def complete(self, messages: list[dict], pmcid: str, phase: str, step: int | None = None) -> str:
        env = self._session.env
        if phase != "workup" or env is None or env.catalog is None:
            return self._doctor.complete(messages, pmcid, phase, step=step)
        if len(messages) == 1 or step != self._step or not self._convo:
            self._step, self._convo, self._listed, self._rounds = step, list(messages), [], 0      # a new turn
        else:
            self._convo.append(messages[-1])               # the loop's rejection of the answer it was handed
        while True:
            raw = self._doctor.complete(self._convo, pmcid, phase, step=step)
            self._convo.append({"role": "assistant", "content": raw})
            listing = self._listing(raw, env, step) if self._rounds < MAX_LISTINGS else None
            if listing is None:
                return raw
            self._rounds += 1
            self._convo.append({"role": "user", "content": listing})

    def _listing(self, raw: str, env: StagedEnv, step: Any) -> str | None:
        """The lists this answer is owed; None unless it names a category whose tests were not yet shown —
        on its own, or with a test typed in words its list does not hold."""
        pa = S.parse_doctor_ex(raw, self._cfg.prompt_contract, menu=self._cfg.menu)
        if pa.error is not None or pa.verb != "order_tests":
            return None
        menu = S.test_pairs(self._cfg.menu)
        named = [x for x in pa.payload if is_category(x)] + [split_item(d)[0] for d in pa.dropped if ITEM_SEP in d]
        new = [x for x in dict.fromkeys(named) if x in menu and x not in self._listed]
        if not new:
            return None
        pairs, unlisted = new[:env.max_categories], new[env.max_categories:]
        self._listed += pairs
        notes = {pair: found for pair in pairs if (found := listing_notes(env, pair))}
        entry: dict[str, Any] = {"categories": pairs, "think": pa.think}
        entry.update({k: v for k, v in (("notes", notes), ("unlisted", unlisted), ("unknown", list(pa.dropped))) if v})
        if self._cfg.rl_mode:
            entry["raw"] = raw                             # the on-policy text of the first half, as for turns[].raw
        self._session.listings.setdefault(step, []).append(entry)
        return render_listing(env.catalog, pairs, notes, env.max_categories, env.max_tests, unlisted, pa.dropped)


def _order_payload(text: str) -> str | None:
    """What follows the verb of an order_tests action, as typed; None for any other spelling of the action."""
    m = S.ACTION_RE.search(text)
    if not m:
        return None
    body = re.sub(r"\s+", " ", m.group(1)).strip()
    head, colon, rest = body.partition(":")
    for verb, payload in ((head, rest if colon else None),) + (
            ((d.group("head"), d.group("rest")),) if (d := S.DASH_SEPARATOR_RE.match(body)) else ()):
        verb = verb.strip().lower().replace(" ", "_").replace("-", "_")
        if payload is not None and S.VERB_ALIASES.get(verb, verb) == "order_tests":
            return payload.strip()
    return None


def _listed(catalog: Any, pair: str, frags: list[str], at: int) -> tuple[str | None, int]:
    """(the listed name, how many comma fragments spell it) for the name that starts at `frags[at]`, longest
    first — a name of the hospital list may hold a comma ("Creatine kinase, total"); (None, 0) when the
    fragments spell no name of the category's list exactly."""
    for n in range(min(len(frags), at + 4), at, -1):
        hit = catalog.exact(pair, ", ".join(frags[at:n]))
        if hit:
            return hit, n - at
    return None, 0


def _as_category(frag: str, menu: int) -> bool:
    """Is a fragment with a slash written as a category — `L1/...` — and not as a test whose own name holds a
    slash ("CT — Chest / Abdomen")?"""
    head = C.canon(frag.partition("/")[0])
    return head in {C.canon(p.partition("/")[0]) for p in S.test_pairs(menu)} | {C.canon(S.PE_VIRTUAL_L1)}


def split_tests(payload: str, menu: int, catalog: Any) -> tuple[list[str], tuple[str, ...], tuple[str, ...]] | None:
    """A test-level order_tests payload -> (items, tags, dropped); None when no category in it opens a list of tests.

        Imaging/Computed Tomography: CT of chest / lungs, CT of abdomen; Laboratory/Hematology: Complete blood count

    A category opens a group at its colon; the names after it, up to the next
    category or semicolon, are read against that category's list and become
    `L1/L2: test` items. A category left with no test stands as the bare pair,
    which the validator sends back; a name that is on no list lands in
    `dropped`, exactly as an unknown category does in the frozen parser.

    The names of the hospital order list (`catalog.merges`) are the list's own
    and may hold the separators of this syntax — "Creatine kinase, total",
    "Lymphocyte subsets: CD4/CD8", "CT — Chest / Abdomen". There a name is
    first read whole, exactly as listed and across its own commas and colon,
    and a slash opens a category only where an L1 stands before it."""
    items: list[str] = []
    tags: list[str] = []
    dropped: list[str] = []
    opened = False
    merges = bool(getattr(catalog, "merges", False))

    def named(text: str) -> tuple[list[str], str | None]:
        return S.resolve_test_item(text, menu)

    for group in payload.split(";"):
        pair, filled = None, True                # the category whose tests are being read; has it been given one?
        frags = [f.strip() for f in group.split(",")]
        at = 0
        while at < len(frags):
            frag, here, at = frags[at], at, at + 1
            if not frag:
                continue
            if merges and pair:
                test, n = _listed(catalog, pair, frags, here)
                if test:
                    filled, at = True, here + n
                    items.append(f"{pair}{ITEM_SEP}{test}")
                    continue
            head, colon, tail = frag.partition(":")
            if colon:
                names, tag = named(head.strip())
                if len(names) != 1 or not is_category(names[0]):
                    names, tag = named(frag)             # `Physical examination: skin`, the frozen spelling
                    items += names
                    tags += [tag] if tag and names else []
                    dropped += [] if names else [frag]
                    continue
                if pair and not filled:
                    items.append(pair)
                pair, filled, opened = names[0], False, True
                tags += [tag] if tag else []
                frag = tail.strip()
                if not frag:
                    continue
                if merges:
                    test, n = _listed(catalog, pair, [frag] + frags[at:], 0)
                    if test:
                        filled, at = True, at + n - 1
                        items.append(f"{pair}{ITEM_SEP}{test}")
                        continue
            test = catalog.resolve(pair, frag) if pair else None
            if test:
                filled = True
                items.append(f"{pair}{ITEM_SEP}{test}")
                tags += ["test_spelling"] if C.canon(test) != C.canon(frag) else []
                continue
            # not a test of the open category: a category or an examination named on its own — inside a group
            # only when it is written as one, since the lenient resolver reads many test names as their category
            names, tag = named(frag) if pair is None or ("/" in frag and (not merges or _as_category(frag, menu))) \
                else ([], None)
            if names:
                if pair and not filled:
                    items.append(pair)
                pair, filled = None, True
                items += names
                tags += [tag] if tag else []
            elif pair:
                filled = True
                dropped.append(f"{pair}{ITEM_SEP}{frag}")
            else:
                dropped.append(frag)
        if pair and not filled:
            items.append(pair)
    if not opened:
        return None
    given = {split_item(x)[0] for x in items if split_item(x)[1]}
    items = [x for x in dict.fromkeys(items) if not (is_category(x) and x in given)]     # named again, bare: said once
    return items, tuple(dict.fromkeys(tags)), tuple(dropped)


def parse_doctor_ex(text: str, contract: int = 2, menu: int = 2) -> S.ParsedAction:
    """sp_consult.parse_doctor_ex, plus the test-level order of order level "test".

    An order that names categories only is the frozen parser's, untouched. One
    that opens a category with a colon is read by `split_tests`; the verb, the
    reasoning and the verb's own spelling tags stay the frozen parser's."""
    pa = _BASE_PARSE_DOCTOR(text, contract, menu)
    catalog = _catalog()
    if catalog is None or contract < 3 or pa.error is not None or pa.verb != "order_tests":
        return pa
    payload = _order_payload(text)
    found = split_tests(payload, menu, catalog) if payload and ":" in payload else None
    if found is None:
        return pa
    items, tags, dropped = found
    kept = tuple(t for t in pa.normalized if not t.startswith("item_") and t != "pe_in_order")
    return dataclasses.replace(pa, payload=items, normalized=kept + tuple(t for t in tags if t not in kept),
                               dropped=dropped)


# --------------------------------------------------------------------------- #
# install / uninstall
# --------------------------------------------------------------------------- #

_STATE: dict | None = None
# every name install() rebinds inside sp_consult, and uninstall() puts back
REBOUND = ("Env", "parse_profile", "load_profiles", "render_used_line", "imaged_items", "run_episode",
           "WORKUP_MENU_C3", "parse_doctor_ex", "new_deck", "render_facts", "WORKUP_RULES_FULL", "WORKUP_RULES_BRIEF",
           "test_pairs")


def later_hint() -> bool:
    """Does the current install tell the doctor which items hold later results? (True when not installed.)"""
    return True if _STATE is None else bool(_STATE["later_hint"])


def order_level() -> str:
    """What one order_tests item is under the current install ("pair" when not installed)."""
    return "pair" if _STATE is None else _STATE["order_level"]


def order_caps() -> tuple[int, int]:
    """(test categories per order, tests chosen inside each) at order levels "test" and "hospital"."""
    return (MAX_CATEGORIES, MAX_TESTS) if _STATE is None else (_STATE["max_categories"], _STATE["max_tests"])


def _catalog() -> C.Catalog | H.Catalog | None:
    """The catalogue of the current install — the test catalogue, or the hospital order list; None when the
    category is what is ordered."""
    return None if _STATE is None else _STATE["catalog"]


def installed() -> bool:
    return _STATE is not None


def _make_run_episode(original):
    def run_episode(cfg, row, doctor, patient, *args, **kwargs):
        """`run_episode`, with the environment named on the record: a staged
        trajectory repeats orders by design and must never be read, replayed or
        tabled as a frozen one. At order levels "test" and "hospital" the
        doctor is given the half-step that lists a category's tests, and each
        turn keeps the lists it was decided from."""
        level = order_level()
        session, outer = Session(), getattr(_LOCAL, "session", None)
        _LOCAL.session = session
        try:
            agent = ListingDoctor(doctor, cfg, session) if level in TWO_LEVEL else doctor
            rec = original(cfg, row, agent, patient, *args, **kwargs)
        finally:
            _LOCAL.session = outer
        # a later stage is counted where its records are counted: once, however many sites a study is filed under
        env = session.env
        ep = env.ep if env is not None and hasattr(env.ep, "later_of") else parse_profile(row, cfg)
        later = ep.later_of
        released = {later[rid] for rid in getattr(env, "staged_out", ()) if rid in later}
        rec.setdefault("meta", {}).update(
            harness=HARNESS_TAG, source_pmcid=str(row.get("source_pmcid") or row.get("pmcid")))
        rec.setdefault("budgets", {}).update(
            staged_release="stage", later_hint=later_hint(), order_level=level,
            course_notes=True, prior_records="upfront", staged_rule_sha=prompt_sha(later_hint(), level))
        rec.setdefault("metrics", {}).update(
            later_stages_on_record=len(set(later.values())), later_stages_released=len(released),
            course_events_on_record=len(ep.course_events),
            course_events_reported=len(getattr(env, "course_shown", ())),
            clinical_response_reported=bool(getattr(env, "response_shown", False)),
            prior_records=len(ep.prior))
        if level in TWO_LEVEL:
            for turn in rec.get("turns", []):
                if turn.get("turn") in session.listings:
                    turn["test_listing"] = session.listings[turn["turn"]]
            categories, tests = order_caps()
            rec["budgets"].update(test_catalog=_catalog().sha, max_test_categories=categories,
                                  max_tests_per_category=tests)
            rec["metrics"]["test_listings"] = sum(len(shown) for shown in session.listings.values())
        if level == "hospital":
            rec["metrics"]["unlinked_records"] = len(ep.unlinked)       # on record, and returned by no order
        return rec
    return run_episode


def install(later_hint: bool = True, image_index: Path | str | None = None, order_level: str = "test",
            catalog: Path | str | None = None, max_categories: int = MAX_CATEGORIES,
            max_tests: int = MAX_TESTS) -> dict:
    """Make sp_consult the staged environment. Refuses to double-install, and
    refuses when a frozen sentence it replaces is no longer where it expects it.

    order_level "test" (the default) makes an order two-level — categories,
    then 1-`max_tests` tests inside each of at most `max_categories` — over
    the test catalogue at `catalog` (default: order_catalog.json beside this
    module). "hospital" is the same two-level order over the hospital order
    list (default: hospital_catalog.json): the menu's categories become that
    list's, and an order returns what it reports. "pair" keeps the category
    as the unit of an order."""
    global _STATE
    if _STATE is not None:
        raise RuntimeError("staged_consult.install() called twice")
    if order_level not in ORDER_LEVELS:
        raise ValueError(f"order_level must be one of {ORDER_LEVELS}, not {order_level!r}")
    by_test, hospital = order_level in TWO_LEVEL, order_level == "hospital"
    if by_test and (int(max_categories) < 1 or int(max_tests) < 1):
        raise ValueError("an order needs at least one category and one test inside it")
    if FROZEN_RULE not in S.WORKUP_MENU_C3 or (by_test and FROZEN_ORDER_LINE not in S.WORKUP_MENU_C3):
        raise RuntimeError("staged_consult: the workup menu's repeat rule or its order_tests line no longer matches "
                           "sp_consult. The staged text replaces those sentences; refusing to install a half-applied "
                           "environment.")
    source = H if hospital else C
    state = {name: getattr(S, name) for name in REBOUND}
    state.update(later_hint=bool(later_hint), image_index=Path(image_index) if image_index else None,
                 order_level=order_level, catalog=source.load(catalog or source.DEFAULT_PATH) if by_test else None,
                 max_categories=int(max_categories), max_tests=int(max_tests))
    menu = state["WORKUP_MENU_C3"].replace(FROZEN_RULE, staged_rule(bool(later_hint), order_level))
    if hospital:
        menu = menu.replace(FROZEN_ORDER_LINE, order_line(int(max_categories), int(max_tests),
                                                          state["catalog"].example_pairs))
    elif by_test:
        menu = menu.replace(FROZEN_ORDER_LINE, order_line(int(max_categories), int(max_tests)))
    _STATE = state
    S.WORKUP_MENU_C3 = menu
    S.WORKUP_RULES_FULL = state["WORKUP_RULES_FULL"] + "\n\n" + COURSE_RULES_FULL
    S.WORKUP_RULES_BRIEF = state["WORKUP_RULES_BRIEF"] + COURSE_RULES_BRIEF
    S.Env, S.parse_profile, S.load_profiles = StagedEnv, parse_profile, load_profiles
    S.render_used_line, S.imaged_items = render_used_line, imaged_items
    S.new_deck, S.render_facts = new_deck, render_facts
    S.run_episode = _make_run_episode(state["run_episode"])
    if by_test:
        S.parse_doctor_ex = parse_doctor_ex
    if hospital:
        # the one table the frozen menu text, order parser and order validator all read their categories from
        pairs = state["catalog"].pairs
        S.test_pairs = lambda menu_version=2: pairs
    return dict(state)


def uninstall() -> None:
    """Undo `install()`: every rebound name gets its frozen object back."""
    global _STATE
    if _STATE is None:
        return
    for name in REBOUND:
        setattr(S, name, _STATE[name])
    _STATE = None


def main() -> None:
    """sp_consult's command line (or run_baseline's, with --baseline), plus the flags of this module's own."""
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--no-later-hint", dest="later_hint", action="store_false",
                   help="do not list the items that still hold a later result")
    p.add_argument("--image-index", type=Path, default=DEFAULT_IMAGE_INDEX,
                   help="profile table whose `images` column gives each figure's path and category")
    p.add_argument("--order-level", choices=ORDER_LEVELS, default="test",
                   help="what an order_tests item is: a test chosen inside its category (default), the category, "
                        "or an order of the hospital order list")
    p.add_argument("--test-catalog", type=Path, default=None,
                   help="the tests listed under each category: order_catalog.json at order level test (built by "
                        "order_catalog.py), hospital_catalog.json at order level hospital (hospital_catalog.py)")
    p.add_argument("--max-categories", type=int, default=MAX_CATEGORIES,
                   help="test categories one order may name (order levels test and hospital)")
    p.add_argument("--max-tests", type=int, default=MAX_TESTS,
                   help="tests one order may choose inside a category (order levels test and hospital)")
    p.add_argument("--dump-profiles", type=Path,
                   help="write the adapted profiles (.jsonl or .parquet) and exit, running no episodes")
    p.add_argument("--baseline", action="store_true",
                   help="hand the remaining flags to run_baseline.py (the frozen evaluation contract) "
                        "instead of sp_consult.py")
    own, rest = p.parse_known_args()
    if {"-h", "--help"} & set(rest):
        print("staged_consult flags (every flag of the runner below applies too):\n" + p.format_help())
    install(later_hint=own.later_hint, image_index=own.image_index, order_level=own.order_level,
            catalog=own.test_catalog, max_categories=own.max_categories, max_tests=own.max_tests)
    if own.dump_profiles:
        q = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        q.add_argument("--profiles", type=Path, required=True)
        rows = load_profiles(q.parse_known_args(rest)[0].profiles)
        dump_profiles(rows, own.dump_profiles)
        print(f"{len(rows)} profiles -> {own.dump_profiles}")
        return
    if own.baseline:
        import run_baseline
        raise SystemExit(run_baseline.main(rest))
    sys.argv = [sys.argv[0]] + rest
    S.main()


if __name__ == "__main__":
    main()
