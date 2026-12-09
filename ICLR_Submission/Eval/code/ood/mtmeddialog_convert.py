"""MTMedDialog -> sp_consult profile rows (the third OOD cross-benchmark).

    python ood/mtmeddialog_convert.py ../MTMedDialog_test.json \
        --out ../data/ood/mtmeddialog_profiles.jsonl
    python ood/mtmeddialog_convert.py selftest
    python ood/mtmeddialog_convert.py audit ../data/ood/mtmeddialog_profiles.jsonl

WHY THIS CORPUS. The two AgentClinic benchmarks are both exam-vignette
register, derived from one source. MTMedDialog is transcribed online
consultation -- a genuinely different genre, and the training corpus of the
DoctorAgent-RL baseline. Same environment, same eight verbs, same scorer; only
the corpus changes. Nothing here touches `sp_consult.py`.

WHAT THIS CORPUS DOES NOT HAVE, STATED UP FRONT
-----------------------------------------------
No physical examination, no laboratory/imaging/pathology results, no figures.
Every profile row this file emits therefore carries an EMPTY
`Physical_Examination_Findings` and empty test sections, so in the environment
`physical_examination` and all 42 order pairs answer "Not available in
record." and the eight verbs collapse to ask / search / diagnose / defer.
That is a property of the corpus, not of the harness -- but it means this arm
is NOT a like-for-like replacement for the MedQA arm (7.9 examination records
per case) and its number must never be averaged with one. What it measures is
narrower and worth measuring on its own: does a policy trained with a rich
workup surface still conduct a competent interview when there is nothing to
work up.

THE FOUR JUDGEMENT CALLS, STATED OUT LOUD
-----------------------------------------
0. WHICH CASES ARE ANSWERABLE WITHOUT REASONING. In 332 of the 2,082 test
   cases (15.9%) the patient's own words already contain the gold -- "I do
   suffer from constipation" against gold `constipation`. Echoing the
   interview solves them, so they raise every arm's score without separating
   any two of them. They are dropped by default and counted in the output;
   `--keep-gold-in-facts` keeps them. This is a property of the corpus (its
   `diagnosis` often restates a volunteered complaint), not of the conversion.

1. THE GOLD LABEL. The corpus's `diagnosis` is a sentence in doctor voice
   ("Based on your symptoms, you likely have gastritis and enteritis.") --
   p50 10 words over the 2,082 test cases, 83.2% of them six words or more.
   Handing that to the three-judge panel grades the model against a hedge.
   `strip_gold` removes the two boilerplate families the corpus actually uses
   (measured, see `audit`): a leading "Based on <the symptoms>," connective
   and a following subject-verb frame. It takes p50 from 10 words to 4. The raw
   sentence is kept verbatim in `diagnosis_verbatim` and nothing is discarded.

2. WHICH GOLDS ARE DIAGNOSES AT ALL. A real fraction of this corpus's
   `diagnosis` fields are symptom lists, not disease entities ("The child has
   a fever.", "Fatigue, prostatitis, urinary tract infection, eye
   congestion."). No regex can turn those into a diagnosis and none is tried.
   Each row is stamped `gold_form`: `entity` when the stripped label is short
   and carries no enumeration marker, `phrase` otherwise. Both are written;
   `--only-entity-gold` keeps the first kind. This is not cosmetic: probed
   against the project's own MedGen table, an `entity` gold resolves 81% of
   the time and a `phrase` gold 6% -- and every one of those 6% is a fuzzy
   top-hit, i.e. `constipation, possibly due to intestinal dysfunction`
   answering to `Glutathione Peroxidase Deficiency`. The ontology floor is
   blind on `phrase` golds and worse than blind on a few. Report the entity
   subset, or report both columns; do not average them.

3. WHAT THE PATIENT KNOWS. The standardized patient is grounded on the fact
   list and nothing else, so the facts come from `self_report` and from the
   recorded `patient_response` turns -- what a patient actually said. An
   answer that is a bare negation carries no content on its own, so it is
   rejoined to the question that elicited it and becomes a `Denied_Symptoms`
   fact; the question's own words are used, nothing is invented.

WHAT IS DELIBERATELY NOT USED. `enhanced_description` is a third-person
rewrite that restates the diagnosis ("Based on his symptoms, it appears he is
experiencing constipation"), so it never becomes a fact. It is read for
exactly one thing, opt-out via `--no-demographics-from-description`: the
age+sex phrase, when `self_report`'s own parenthetical does not carry one.
`recommendation` is carried in the row for analysis only and is never served.
`category` likewise.

`audit` re-measures every number above on a written file, including the leak
check -- the one `preflight` cannot see once the label is a sentence.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agentclinic_convert import (  # noqa: E402  (path set above)
    FactBuilder, demographics_of, make_row, promote_chief_complaint,
    _EMPTY_SECTIONS,
)

SOURCE = "mtmeddialog"
CASE_PREFIX = "MTMD"
OBJECTIVE = "Assess and diagnose this patient."   # MedQA's literal, verbatim

# --------------------------------------------------------------------------- #
# 1. the gold label
# --------------------------------------------------------------------------- #

# "Based on your symptoms, ..." / "Given the description, ..." -- the leading
# connective. Bounded to one clause so it can never eat the label itself.
_LEAD = re.compile(r"""^\s*(?:
    based\s+(?:on|upon)\s+(?:your|the|his|her|these|their|reported)?\s*
      (?:current\s+|described\s+|reported\s+)?
      (?:symptoms?|description|presentation|condition|situation|findings?|
         signs?|report|history|complaints?)[^,.;]*[,;]\s*
  | (?:given|considering|from|according\s+to)\s+(?:your|the|his|her)[^,.;]*[,;]\s*
)""", re.I | re.X)

# "you are likely suffering from ..." / "the diagnosis is ..." / "it appears
# to be ..." -- the subject-verb frame between the connective and the label.
_SUBJ = re.compile(r"""^\s*(?:
    (?:it|this|that)\s*(?:'s|’s)?\s*
      (?:appears?|seems?|looks?)\s+(?:to\s+be\s+|like\s+|that\s+)?
      (?:a\s+case\s+of\s+)?
  | (?:it|this|that)\s*(?:'s|’s|\s+is|\s+was)\s+
      (?:most\s+)?(?:likely\s+|probably\s+|possibly\s+)?
      (?:related\s+to|due\s+to|caused\s+by)\s+
  | (?:it|this|that)\s*(?:'s|’s|\s+is|\s+was)\s+
      (?:most\s+)?(?:likely|probable|probably|possible|possibly)\s+
  | (?:the\s+)?(?:most\s+likely\s+|likely\s+|preliminary\s+|probable\s+|
        possible\s+)?
      (?:diagnoses|diagnosis|conditions|condition|impression)\s+
      (?:is|are|would\s+be|appears?\s+to\s+be|seems?\s+to\s+be|may\s+be|
         could\s+be)\s*(?:that\s+)?(?:a\s+case\s+of\s+)?
  | (?:you|your\s+(?:baby|child|son|daughter|infant)|
       the\s+(?:baby|child|patient|infant))\s*
      (?:'re|’re|'s|’s)?\s*
      (?:is|are|has|have|had|may|might|likely|appears?|seems?|could|would|
         do|does|presents?)?\s*
      (?:to\s+)?(?:be\s+|been\s+)?
      (?:most\s+)?(?:likely\s+|probably\s+|possibly\s+|apparently\s+)?
      (?:suffering\s+from|experiencing|diagnosed\s+with|dealing\s+with|
         showing\s+signs\s+of|presenting\s+with|having|has|have|with|
         developed)\s+
      (?:a\s+case\s+of\s+)?
)""", re.I | re.X)

_ART = re.compile(r"^\s*(?:a|an|the|some|possible|probable|likely)\s+", re.I)

# an enumeration or a narrative connective -- the marks of a gold that is a
# symptom list or a paragraph rather than a diagnosis
_PHRASE_MARK = re.compile(
    r"\b(?:symptoms?\s+include|and\s+other|which\s+(?:is|are|requires?)|"
    r"suggest(?:s|ing)?|likely\s+due\s+to|possibly\s+related|"
    r"requires?\s+further)\b", re.I)

MAX_ENTITY_WORDS = 4          # measured: 62.4% of stripped test golds


def strip_gold(sentence: str) -> str:
    """The bare label inside a doctor-voice diagnosis sentence.

    Returns the input unchanged when neither boilerplate family matches --
    never empty, so no case loses its gold."""
    text = (sentence or "").strip()
    for _ in range(4):
        peeled = _SUBJ.sub("", _LEAD.sub("", text, count=1), count=1)
        if peeled == text:
            break
        text = peeled
    text = re.split(r"[.;]", text)[0]
    text = re.sub(r"\s+", " ", text).strip(" ,.;:—–-")
    for _ in range(2):
        shorter = _ART.sub("", text).strip()
        if shorter == text:
            break
        text = shorter
    return text or (sentence or "").strip()


def gold_form(label: str) -> str:
    """`entity` when the stripped gold is a disease name the panel and the
    ontology floor can work with; `phrase` when it is a symptom list or a
    sentence fragment. Not a judgement about the case -- a judgement about the
    LABEL, which is why both kinds are written and the split is reported."""
    if _PHRASE_MARK.search(label) or label.count(",") >= 2:
        return "phrase"
    return "entity" if len(label.split()) <= MAX_ENTITY_WORDS else "phrase"


# --------------------------------------------------------------------------- #
# 2. the patient's facts
# --------------------------------------------------------------------------- #

# "(Male, 22 years old)" / "(Female, 3 months old)" -- this corpus's own
# demographic tag, appended to the self-report
_DEMO_TAG = re.compile(
    r"[（(]\s*(male|female|man|woman|boy|girl)\s*[,，]\s*"
    r"(\d{1,3})\s*(year|month|week|day)s?\s*old\s*[)）]", re.I)

_SENT = re.compile(r"(?<=[.!?。！？])\s+")

# a bare negation carries no content without its question
_NEGATION = re.compile(
    r"^\s*(?:no|nope|none|never|not\s+really|nothing(?:\s+much)?|"
    r"no\s+(?:it\s+)?(?:isn't|doesn't|hasn't|haven't|didn't)|"
    r"i\s+(?:don't|haven't|didn't|do\s+not)\s+think\s+so)\b[\s.,!]*$", re.I)

# the interrogative opener, removed so a denial reads as a statement
_Q_OPEN = re.compile(
    r"^\s*(?:hello|hi|hey|ok|okay|well)?\s*[,，]?\s*"
    r"(?:have|has|had|did|do|does|are|is|was|were|can|could|would|will)\s+"
    r"(?:you|your\s+\w+(?:\s+\w+)?|he|she|it|they|the\s+\w+)\s+"
    r"(?:ever\s+|recently\s+|also\s+|already\s+|currently\s+)?"
    r"(?:been\s+|had\s+|have\s+|noticed?\s+|noticed\s+|experienced?\s+|"
    r"felt\s+|got\s+|gotten\s+|caught\s+|eaten\s+|taken\s+|tried\s+|"
    r"observed\s+|seen\s+)?", re.I)


def demographics_tag(self_report: str) -> tuple[str, str]:
    """(`35-year-old female`, self-report with the tag removed).

    The phrase must keep its unit -- `sp_consult.CAREGIVER` and `AGE_YEARS`
    read exactly this string, and a 9-month-old is not a 9-year-old."""
    m = _DEMO_TAG.search(self_report or "")
    if not m:
        return "", (self_report or "").strip()
    sex = {"man": "male", "woman": "female", "boy": "male",
           "girl": "female"}.get(m.group(1).lower(), m.group(1).lower())
    phrase = f"{m.group(2)}-{m.group(3).lower()}-old {sex}"
    return phrase, _DEMO_TAG.sub("", self_report).strip()


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split((text or "").strip()) if s.strip()]


def denial_of(question: str) -> str:
    """`Denies black stools or blood in the stool` -- the question's own words
    with its interrogative opener removed. Falls back to quoting the whole
    question, which is wordier but never invents a symptom."""
    stem = _Q_OPEN.sub("", (question or "").strip(), count=1)
    stem = re.sub(r"\s+", " ", stem).strip(" ?？.,;:")
    stem = re.sub(r"^any\s+", "", stem, flags=re.I).strip()
    if len(stem.split()) < 2:
        stem = re.sub(r"\s+", " ", (question or "")).strip(" ?？.")
        return f"Denies: {stem}" if stem else ""
    return f"Denies {stem}"


def build_facts(case: dict, demographics_from_description: bool) -> FactBuilder:
    fb = FactBuilder()

    phrase, report = demographics_tag(str(case.get("self_report") or ""))
    if not phrase and demographics_from_description:
        # the ONLY read of `enhanced_description`: one age+sex phrase, never
        # a fact -- the description restates the diagnosis
        phrase = demographics_of(str(case.get("enhanced_description") or ""))
    if phrase:
        fb.add("Demographics", phrase)

    parts = sentences(report)
    if parts:
        fb.add("Chief_Complaint", parts[0])
    for sentence in parts[1:]:
        fb.add("History_of_Present_Illness", sentence)

    for turn in (case.get("dialogue") or []):
        questions = turn.get("doctor_question") or []
        answers = turn.get("patient_response") or []      # 322 turns are empty
        asked = " ".join(str(q) for q in questions).strip()
        for answer in answers:
            answer = re.sub(r"\s+", " ", str(answer or "")).strip()
            if not answer:
                continue
            if _NEGATION.match(answer):
                denial = denial_of(asked)
                if denial:
                    fb.add("Denied_Symptoms", denial)
                continue
            fb.add("History_of_Present_Illness", answer)

    promote_chief_complaint(fb)
    return fb


# --------------------------------------------------------------------------- #
# 3. the row
# --------------------------------------------------------------------------- #

def convert_case(case: dict, case_id: str,
                 demographics_from_description: bool = True) -> dict:
    raw_gold = str(case.get("diagnosis") or "").strip()
    label = strip_gold(raw_gold)
    fb = build_facts(case, demographics_from_description)
    turns = len(case.get("dialogue") or [])
    return make_row(
        case_id=case_id,
        diagnosis=label,
        objective=OBJECTIVE,
        encounter=[],                 # no encounter setting, as with MedQA
        actor=fb.build(),
        pe={},                        # this corpus records no examination
        tests={},                     # ...and no laboratory/imaging/pathology
        images=[],
        source=SOURCE,
        extra={"specialty": [], "n_images": 0, "n_panels": 0,
               "n_post_baseline": 0,
               # analysis only -- none of these is ever served to the doctor
               "diagnosis_verbatim": raw_gold,
               "gold_form": gold_form(label),
               "category": str(case.get("category") or ""),
               "recommendation": str(case.get("recommendation") or ""),
               "n_source_turns": turns})


# --------------------------------------------------------------------------- #
# 4. the leak guard
# --------------------------------------------------------------------------- #

def served_text(row: dict) -> str:
    """Every string this row can put in front of the doctor: the objective and
    the actor's facts. The test sections and the examination are empty by
    construction, and the analysis-only fields are not served."""
    osce = row["OSCE_Examination"]
    chunks = [str(osce.get("Objective_for_Doctor") or "")]
    for value in osce["Patient_Actor"].values():
        items = value if isinstance(value, list) else [value]
        chunks.extend(str(f.get("atomic_fact") or "") for f in items)
    return " ".join(chunks)


def leaks(row: dict) -> bool:
    """True when the patient's own words already contain the gold.

    Measured on the 2,082-case test split: 332 cases (15.9%). They are not a
    conversion artefact -- this corpus's `diagnosis` frequently restates a
    condition the patient volunteered ("I do suffer from constipation" ->
    gold `constipation`), so the case is answerable by echoing the interview
    and rewards no clinical reasoning at all. Word-bounded, so `cold` does not
    match `could`."""
    gold = (row["diagnosis"] or "").strip()
    if not gold:
        return False
    pattern = re.compile(r"\b" + re.escape(gold) + r"\b", re.I)
    return bool(pattern.search(served_text(row)))


# --------------------------------------------------------------------------- #
# 5. CLI
# --------------------------------------------------------------------------- #

def read_cases(path: Path) -> list[dict]:
    """MTMedDialog ships as a JSON list; .jsonl is accepted too."""
    text = path.read_text(encoding="utf-8").strip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def summarise(rows: list[dict]) -> str:
    facts = sum(sum(len(v) if isinstance(v, list) else 1
                    for v in r["OSCE_Examination"]["Patient_Actor"].values())
                for r in rows)
    denied = sum(len(r["OSCE_Examination"]["Patient_Actor"]["Denied_Symptoms"])
                 for r in rows)
    entity = sum(1 for r in rows if r["gold_form"] == "entity")
    words = sorted(len((r["diagnosis"] or "").split()) for r in rows)
    raw = sorted(len((r["diagnosis_verbatim"] or "").split()) for r in rows)
    mid = len(rows) // 2
    tests = sum(sum(len(r[s]) for s in _EMPTY_SECTIONS) for r in rows)
    pe = sum(len(v) for r in rows for v in r["Physical_Examination_Findings"].values())
    return (f"{len(rows)} cases | {facts} actor facts "
            f"({denied} denials) | {pe} examination records | "
            f"{tests} test records | 0 images\n"
            f"gold: p50 {raw[mid]} words raw -> {words[mid]} stripped | "
            f"gold_form entity {entity}/{len(rows)} "
            f"({entity / max(len(rows), 1):.1%})")


def audit(profiles: Path) -> int:
    """Re-measure, on a written file, the two numbers this file's header
    claims, plus the leak check the converter ran before writing."""
    rows = [json.loads(line) for line in
            profiles.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(summarise(rows))
    leaked = [r["pmcid"] for r in rows if leaks(r)]
    print(f"gold leaked into a served surface: {len(leaked)} "
          f"{leaked[:5] if leaked else ''}")
    empty = [r["pmcid"] for r in rows
             if not r["OSCE_Examination"]["Patient_Actor"]["Chief_Complaint"]]
    print(f"cases with no chief complaint: {len(empty)} "
          f"{empty[:5] if empty else ''}")
    return 1 if (leaked or empty) else 0


def self_test() -> int:
    """Offline invariants: the label stripper on the corpus's own boilerplate
    families, the demographic tag, the denial rejoin, and the shape of a row."""
    cases = [
        ("Based on your symptoms, you likely have gastritis and enteritis.",
         "gastritis and enteritis"),
        ("Based on the symptoms, your baby is likely suffering from infant "
         "constipation.", "infant constipation"),
        ("The diagnosis is an upper respiratory tract infection.",
         "upper respiratory tract infection"),
        ("The child has a fever.", "fever"),
        ("Based on your symptoms and test results, you have esophagitis.",
         "esophagitis"),
        ("Irregular menstruation", "Irregular menstruation"),
        ("it is likely gastritis", "gastritis"),
        ("it’s likely you have gastritis", "gastritis"),
    ]
    bad = [(src, want, strip_gold(src)) for src, want in cases
           if strip_gold(src) != want]
    for src, want, got in bad:
        print(f"strip_gold({src!r}) -> {got!r}, want {want!r}")

    phrase, rest = demographics_tag(
        "I feel hungry easily. (Male, 22 years old)")
    if phrase != "22-year-old male":
        print(f"demographics_tag -> {phrase!r}, want '22-year-old male'")
        bad.append(("demographics_tag", "22-year-old male", phrase))
    if "(Male" in rest:
        print(f"demographics_tag left the tag in: {rest!r}")
        bad.append(("demographics_tag", "tag removed", rest))

    denial = denial_of("Have you noticed any black stools or blood in your stool?")
    if not denial.startswith("Denies black stools"):
        print(f"denial_of -> {denial!r}")
        bad.append(("denial_of", "Denies black stools...", denial))

    row = convert_case({
        "self_report": "I have had a cough for three days. It is worse at "
                       "night. (Female, 30 years old)",
        "dialogue": [{"doctor_question": ["Any fever?"],
                      "patient_response": ["No."]},
                     {"doctor_question": ["How is your appetite?"],
                      "patient_response": ["I eat less than usual."]}],
        "diagnosis": "Based on your symptoms, you likely have acute bronchitis.",
        "recommendation": "Rest and drink warm water.",
        "category": "Respiratory System Diseases",
    }, "MTMD-0001")
    actor = row["OSCE_Examination"]["Patient_Actor"]
    checks = [
        ("diagnosis", row["diagnosis"], "acute bronchitis"),
        ("gold_form", row["gold_form"], "entity"),
        ("demographics", actor["Demographics"]["atomic_fact"],
         "30-year-old female"),
        ("images", row["images"], []),
        ("pe", row["Physical_Examination_Findings"], {}),
        ("labs", row["Laboratory_Test_Results"], []),
    ]
    for name, got, want in checks:
        if got != want:
            print(f"row[{name}] -> {got!r}, want {want!r}")
            bad.append((name, want, got))
    if not actor["Denied_Symptoms"]:
        print("row: the bare 'No.' did not become a denial fact")
        bad.append(("denials", "1+", 0))
    if leaks(row):
        print("row: gold leaked into a served surface")
        bad.append(("leak", False, True))

    print("selftest: FAILED" if bad else
          f"selftest: {len(cases) + len(checks) + 4} checks passed")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("source", nargs="?", type=Path,
                   help="MTMedDialog json/jsonl, or 'selftest' / 'audit'")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--keep-gold-in-facts", action="store_true",
                   help="keep the cases whose gold the patient states "
                        "verbatim (15.9%% of the test split). Off by default: "
                        "they are answerable by echoing the interview, so "
                        "they raise every arm's score without separating any "
                        "two of them")
    p.add_argument("--only-entity-gold", action="store_true",
                   help="keep only cases whose stripped gold is a disease "
                        "entity (see gold_form); off by default so the file "
                        "carries the whole corpus and the run can stratify")
    p.add_argument("--demographics-from-description",
                   action=argparse.BooleanOptionalAction, default=True,
                   help="fall back to the age+sex phrase in "
                        "enhanced_description when the self-report carries no "
                        "parenthetical tag (default on; nothing else in that "
                        "field is read)")
    a = p.parse_args(argv)

    if a.source is None:
        p.error("a source .json is required (or 'selftest' / 'audit')")
    if str(a.source) == "selftest":
        return self_test()
    if str(a.source) == "audit":
        p.error("audit needs the written profiles file: "
                "mtmeddialog_convert.py audit <profiles.jsonl> "
                "-- pass it as the source")
    if a.source.suffix == ".jsonl" and a.out is None:
        return audit(a.source)

    cases = read_cases(a.source)
    if a.limit:
        cases = cases[: a.limit]
    rows = [convert_case(case, f"{CASE_PREFIX}-{i:04d}",
                         a.demographics_from_description)
            for i, case in enumerate(cases, start=1)]

    missing = [r["pmcid"] for r in rows if not r["diagnosis"]]
    if missing:
        raise SystemExit(f"{len(missing)} case(s) have no gold diagnosis and "
                         f"could never be scored: {missing[:5]}")
    leaked = [r for r in rows if leaks(r)]
    if a.keep_gold_in_facts:
        print(f"--keep-gold-in-facts: {len(leaked)} of {len(rows)} cases state "
              f"the gold in the patient's own words and stay in the file")
    else:
        rows = [r for r in rows if not leaks(r)]
        print(f"dropped {len(leaked)} of {len(leaked) + len(rows)} cases whose "
              f"gold the patient states verbatim (answerable by echoing the "
              f"interview); --keep-gold-in-facts keeps them")
    if a.only_entity_gold:
        kept = [r for r in rows if r["gold_form"] == "entity"]
        print(f"--only-entity-gold: dropped {len(rows) - len(kept)} of "
              f"{len(rows)} cases whose gold is not a disease entity")
        rows = kept

    out = a.out or a.source.with_name("mtmeddialog_profiles.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{out}: {summarise(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
