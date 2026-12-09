"""AgentClinic MedQA / NEJM -> sp_consult profile rows (the OOD cross-benchmarks).

    python ood/agentclinic_convert.py medqa ../agentclinic_medqa_extended.jsonl \
        --out ../data/ood/medqa_profiles.jsonl
    python ood/agentclinic_convert.py nejm  ../agentclinic_nejm_extended.jsonl \
        --out ../data/ood/nejm_profiles.jsonl --images-root ../images_ood/nejm

WHY A CONVERTER AND NOT A SECOND ENVIRONMENT. The claim these runs support is
"the same method, the same environment, a corpus it was never tuned on". That
is only true if the environment is literally the same code: the same two
phases, the same eight verbs, the same 42-pair order menu, the same specialist
routing, the same budgets. So nothing here touches `sp_consult.py`'s logic —
this file's whole job is to present an AgentClinic case in the row shape
`sp_consult.parse_profile` already reads, and let the frozen harness do the
rest.

WHAT A PROFILE ROW HAS TO CARRY (see `parse_profile`):
    pmcid                          case identity; also the PT-tag seed and the
                                   search-exclusion key. Synthetic here
                                   (`ACMEDQA-0001`), which excludes nothing
                                   from retrieval — these corpora are not PMC
    diagnosis                      the graded gold (`score_records.gold_of`
                                   prefers `orpha_name`, which these corpora do
                                   not have, and falls through to this)
    OSCE_Examination               Objective_for_Doctor + Encounter_Context +
                                   Patient_Actor, the last one as ATOMIC FACTS
                                   with `fact_id`s — the standardized patient is
                                   grounded on nothing else, and `fact_recall`
                                   is computed against exactly this set
    Physical_Examination_Findings  {section: [{location, findings}]}
    *_Test_Results / Imaging_Results / Pathology_Results
                                   [{test_name, findings, image_id?, panel_id?,
                                     modality?}]
    images                         [{image_id, category, local_path, ...}]

THE TWO JUDGEMENT CALLS, STATED OUT LOUD
----------------------------------------
1. WHICH SECTION A TEST GOES IN. The section decides which L1/L2 pair the
   doctor must order to get the result and which specialist reads it, so it is
   the one mapping that could quietly make these benchmarks easier or harder
   than the in-distribution one. It is therefore NOT hand-written here: every
   test name is routed by probing the project's OWN four lexicons
   (`osce_taxonomy.lexicons`) and taking the first section that returns a
   NON-catch-all category. Measured against the 2,500-case frozen test split —
   where the true section is known — that rule reproduces the corpus's own
   assignment on 96.2% of 23,782 records (`--audit-router` re-runs the check).

2. WHAT THE PATIENT KNOWS. AgentClinic hands its patient actor one prose blob
   that mixes what a patient can say ("a dry cough for six months") with what
   only an examiner can see ("fine crackles in both lower lungs"). This
   converter splits them: examiner-observed sentences become PHYSICAL
   EXAMINATION records the doctor has to order, everything else becomes SP
   facts. Leaving them fused would let the interview return findings that no
   real interview produces, which is the one way an OOD number could flatter
   the method.

WHAT IS DELIBERATELY NOT USED. For NEJM, the `question` field is the published
vignette and it ends in "What is the most likely diagnosis?". Its narrative is
the answer's own setup, so the SP script and the test results are built from
`patient_info` and `physical_exams` only — the two fields AgentClinic derived
precisely to separate them. `question` is read for exactly two things, both
opt-out: the demographics phrase (`--no-demographics-from-question`) and the
sentences that describe a physical examination (`--no-pe-from-question`), which
are the examination the doctor is being asked to perform and appear in no other
field. Neither can carry the diagnosis, because the question is the thing that
asks for it.

NOT MULTIMODAL vs MULTIMODAL. `medqa` has no images at all: every case runs
text-only through the identical harness, and `consult_specialist` is reachable
only for a study that came back as a written report. `nejm` carries exactly one
figure per case, hosted at an `image_url` — `ood/fetch_nejm_images.py`
downloads them; this converter only records where they will be.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
for _p in (str(CODE), str(CODE / "osce_taxonomy")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from lexicons import (  # noqa: E402
    IMAGING_CATEGORY, LAB_CATEGORY, PATHOLOGY_CATEGORY, PHYSIO_CATEGORY,
    PE_REGION, apply_rules, normalise,
)

# --------------------------------------------------------------------------- #
# 1. section routing — the project's own lexicons, not a second taxonomy
# --------------------------------------------------------------------------- #

_SECTION_RULES = {
    "Pathology_Results": PATHOLOGY_CATEGORY,
    "Imaging_Results": IMAGING_CATEGORY,
    "Physiologic_Test_Results": PHYSIO_CATEGORY,
    "Laboratory_Test_Results": LAB_CATEGORY,
}

# The label each lexicon returns when it recognised NOTHING in particular. They
# are why a naive "first section that does not say Unmapped" scores 17.8%:
# PATHOLOGY_CATEGORY ends in a rule that calls almost any string "Other
# pathology", so it would swallow every CT and every serum sodium. Demoting
# these to ties broken later takes the same probe to 94.2%.
_CATCH_ALL = {
    "Pathology_Results": {"Other pathology", "Other microscopy", "Unmapped"},
    "Imaging_Results": {"Other imaging", "Unmapped"},
    "Physiologic_Test_Results": {"Other physiologic testing", "Unmapped"},
    "Laboratory_Test_Results": {"General / unspecified laboratory", "Unmapped"},
}
# Priority for a CONFIDENT hit. Pathology first because a biopsy that also
# reads as "imaging of the specimen" is a pathology study; Imaging before
# Physiologic because the frozen corpus files echocardiography under Imaging
# (402 records) far more often than under Physiologic (108).
_STRONG_ORDER = ("Pathology_Results", "Imaging_Results",
                 "Physiologic_Test_Results", "Laboratory_Test_Results")
# THERE IS NO SECOND-CHANCE STAGE, and that is a measured choice. 3.7% of the
# frozen split's records match nothing but catch-alls, and every ranking of the
# four catch-alls against each other scored WORSE than simply calling those
# records laboratory studies (95.6% at best, against 96.2% for the default) —
# because a study whose name no lexicon recognises ("Antibodies against
# coccidioides", "Tests for infectious diseases") is overwhelmingly a send-out
# assay, and the other three catch-alls fire on almost any string.
_DEFAULT_SECTION = "Laboratory_Test_Results"

# A group HEADING inside `physical_exams` names a discipline outright. It is
# used only to break a tie the lexicons could not break — never to overrule a
# confident match, which is what made "Tests for histoplasmosis" land in
# Physiologic while its sibling "Tests for cryptococcus" landed in Laboratory.
_HEADING_SECTION: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:imaging|radiolog\w*)\b", re.I), "Imaging_Results"),
    (re.compile(r"\b(?:biopsy|patholog\w*|histopatholog\w*|cytolog\w*)\b",
                re.I), "Pathology_Results"),
    (re.compile(r"\b(?:laborator\w*|lab|blood|serum|urine|microbiolog\w*)\b",
                re.I), "Laboratory_Test_Results"),
)


def _route(test_name: str, modality: str = "") -> tuple[str, bool]:
    """(section, was the lexicon confident about it)."""
    probe = f"{normalise(test_name or '')} " \
            f"{(modality or '').strip().lower().replace('_', ' ')}".strip()
    labels = {s: apply_rules(rules, probe, "Unmapped")
              for s, rules in _SECTION_RULES.items()}
    for section in _STRONG_ORDER:
        if labels[section] not in _CATCH_ALL[section]:
            return section, True
    return _DEFAULT_SECTION, False


def route_section(test_name: str, modality: str = "", heading: str = "") -> str:
    """Which of the four result sections this study belongs in.

    Same probe string `sp_consult.classify_test` builds (normalised name plus
    the modality slug), so the section chosen here and the L2 category derived
    from it downstream are decided by one piece of evidence, not two. The
    group `heading` a source blob listed the study under is consulted ONLY when
    that probe was inconclusive."""
    section, confident = _route(test_name, modality)
    if confident or not heading:
        return section
    for pattern, forced in _HEADING_SECTION:
        if pattern.search(heading):
            return forced
    return section


# --------------------------------------------------------------------------- #
# 2. physical examination: a free-text finding -> (section, location)
# --------------------------------------------------------------------------- #
# `sp_consult.classify_pe(section, location)` reads the SECTION only to decide
# whether this is a vitals row, and then runs PE_REGION over the LOCATION. A
# whole sentence works as a location for classification but becomes the study's
# served NAME, so instead: run PE_REGION over the sentence here, and hand the
# env a short canonical location that classifies to the same panel. The
# round-trip is asserted by `--self-test`, so a lexicon change cannot silently
# start filing dermatology findings under "other".
import ontology_map as _OM  # noqa: E402

_CANON_LOCATION = {
    "Vital Signs": ("Vital_Signs", "Vital signs"),
    "Vital Signs and Anthropometric Measurements": ("Vital_Signs", "Vital signs"),
    "General Examination": ("General_Examination", "General appearance"),
    "Skin Examination": ("Dermatologic_Examination", "Skin"),
    "Hematologic, Lymphatic, and Immunologic Examination":
        ("General_Examination", "Lymph nodes"),
    "Head Examination": ("Head_and_Neck_Examination", "Face"),
    "Eye Examination": ("Ophthalmologic_Examination", "Eyes"),
    "Ear Examination": ("Head_and_Neck_Examination", "Ears"),
    "Nasal Examination": ("Head_and_Neck_Examination", "Nose"),
    "Oral, Oropharyngeal, and Dental Examination":
        ("Oral_Examination", "Oral cavity"),
    "Neck Examination": ("Neck_Examination", "Neck"),
    "Respiratory Examination": ("Respiratory_Examination", "Lungs"),
    "Cardiovascular Examination": ("Cardiovascular_Examination", "Heart"),
    "Breast Examination": ("General_Examination", "Breast"),
    "Abdominal Examination": ("Abdominal_Examination", "Abdomen"),
    "Genitourinary Examination": ("General_Examination", "External genitalia"),
    "Rectal Examination": ("General_Examination", "Rectum"),
    "Musculoskeletal Examination": ("Musculoskeletal_Examination", "Joints"),
    "Extremity Examination": ("Musculoskeletal_Examination", "Extremities"),
    "Neurologic Examination": ("Neurologic_Examination", "Cranial nerves"),
    "Mental Status Examination": ("Neurologic_Examination", "Mental status"),
    # deliberately a phrase PE_REGION does NOT recognise: an unmappable
    # finding belongs in the menu's own "other" bucket, not silently in
    # "general", where it would be returned by a category it is not
    "Other Physical Examination": ("General_Examination", "Other findings"),
}


# PE_REGION was written for short LOCATION LABELS ("left shin", "cranial
# nerves"), and these corpora hand over whole SENTENCES instead. On a sentence
# its first-match-wins ordering reads the incidental word rather than the
# examined organ: "diffuse telangiectasis ... observed on the skin across the
# chest and abdomen" matches `chest` and files a dermatologic finding under the
# respiratory examination. These three pre-rules cover the whole-sentence
# markers that are unambiguous about WHICH examination produced the finding —
# the organ is named as the thing being looked at, not as a coordinate — and
# nothing else is second-guessed: everything they do not match goes to
# PE_REGION exactly as before.
_SENTENCE_PE_OVERRIDE: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:skin|cutaneous|dermatolog\w*|rash|lesions?|plaques?|"
                r"macules?|papules?|nodules?|patches|pustules?|vesicles?|"
                r"erythema|telangiectas\w*|pigmentat\w*|ulcerat\w*|"
                r"hyperpigment\w*|eruption)\b", re.I), "Skin Examination"),
    (re.compile(r"\b(?:lymphadenopathy|lymph nodes?|adenopathy)\b", re.I),
     "Hematologic, Lymphatic, and Immunologic Examination"),
    (re.compile(r"\b(?:fundus|fundi|retina\w*|conjunctiv\w*|sclera\w*|"
                r"cornea\w*|visual acuity|slit.?lamp|pupils?)\b", re.I),
     "Eye Examination"),
)


def pe_slot(text: str) -> tuple[str, str]:
    """(section, location) for a free-text examination finding.

    The location is canonical, not extracted: an extracted phrase would be
    whatever wording the source happened to use, and the doctor sees it as the
    study's name."""
    from sp_consult import PANEL74, PE_OTHER
    for pattern, panel in _SENTENCE_PE_OVERRIDE:
        if pattern.search(text or ""):
            return _CANON_LOCATION[panel]
    site = apply_rules(PE_REGION, normalise(text or ""), "Unmapped site")
    panel = PANEL74.get(_OM.PE_SITE_TO_PANEL.get(site), PE_OTHER)
    return _CANON_LOCATION.get(panel, _CANON_LOCATION[PE_OTHER])


def resolve_pe_item(section: str, location: str, findings: str
                    ) -> tuple[str, str, str]:
    """(location, findings, why) for one structured examination item.

    THE SUBKEY IS OFTEN A MANOEUVRE, NOT A SITE. MedQA files an examination as
    `Abdominal_Examination: {Inspection: ..., Palpation: ..., Auscultation:
    ...}`, and `classify_pe` reads only the LOCATION, so all three landed in the
    menu's "other" bucket — 473 of 1,685 examination records, a whole corpus of
    abdominal findings the doctor could not reach by examining the abdomen. The
    site is in the SECTION name, so when the location does not resolve, the
    section is asked instead and the manoeuvre moves into the finding text,
    where it belongs and where nothing is lost."""
    from sp_consult import PE_OTHER, classify_pe
    if classify_pe(section, location) != PE_OTHER:
        return location, findings, "location"
    panel = classify_pe(section, pretty(section))
    if panel == PE_OTHER:
        return location, findings, "unresolved"
    canon_section, canon_location = _CANON_LOCATION[panel]
    manoeuvre = pretty(location).strip()
    return (canon_location,
            f"{manoeuvre}: {findings}" if manoeuvre else findings, "section")


# --------------------------------------------------------------------------- #
# 3. small text utilities
# --------------------------------------------------------------------------- #

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
# a bullet in a blob that has no newlines: AgentClinic writes " - " inline
_BULLET_SPLIT = re.compile(r"\n\s*[-•*]\s+|\s+[-•]\s+(?=[A-Z0-9*])|\n+"
                           r"|\s+(?=\d+\.\s+[A-Z*])")
_MD_LABEL = re.compile(r"^\**\s*([A-Za-z][A-Za-z /'&-]{2,60}?)\s*\**\s*:\s*(.*)$",
                       re.S)
_LIST_NUM = re.compile(r"^\d+[.)]\s*")
_STARS = re.compile(r"\*+")


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split((text or "").strip()) if s.strip()]


def bullets(text: str) -> list[str]:
    """Bullet-ish chunks of an AgentClinic prose blob, cleaned of markdown."""
    out: list[str] = []
    for raw in _BULLET_SPLIT.split((text or "").strip()):
        chunk = _STARS.sub("", _LIST_NUM.sub("", (raw or "").strip())).strip()
        chunk = chunk.strip(" -–—•").strip()
        if chunk:
            out.append(chunk)
    return out


def pretty(key: str) -> str:
    """`Complete_Blood_Count` -> `Complete blood count`; already-prose keys are
    returned unchanged apart from the underscores."""
    s = _STARS.sub("", str(key or "")).replace("_", " ").strip()
    s = re.sub(r"\s+", " ", s)
    return s[:1].upper() + s[1:] if s else s


# leaf labels that name no study of their own — the value under them belongs to
# the parent key ("Electromyography": {"Findings": "..."} is one study, not two)
_GENERIC_LEAF = {
    "findings", "finding", "result", "results", "report", "reports", "value",
    "values", "interpretation", "conclusion", "conclusions", "impression",
    "impressions", "comment", "comments", "note", "notes", "description",
    "details", "detail", "summary", "observation", "observations", "outcome",
    "reading", "readings", "measurement", "measurements", "status",
}
# keys that are a HEADING over other studies rather than a study themselves.
# Anything matching descends one level and lets its children name the records;
# anything else keeps its own name and merges its scalar children into one
# report, which is what a real laboratory panel comes back as.
_CONTAINER_RE = re.compile(r"""^(?:
    imaging(?:\ (?:studies|results|and\ other\ tests))? |
    (?:laboratory|lab)(?:\ (?:tests?|studies|results|work|values|data|
        investigations|findings|analysis))? |
    blood\ (?:tests?|work|works) | routine\ blood\ tests? |
    basic\ (?:labs?|laboratory\ tests?|investigations) |
    serum\ (?:studies|levels|laboratory\ (?:values|analysis)) |
    (?:additional|other|special|screening|further|basic|initial|routine)
        \ (?:tests?|studies|investigations|results|findings|examinations?) |
    others? | investigations | test\ results | assessment\ tools |
    interventions | other\ findings | examinations? | diagnostic\ tests?
)$""", re.X | re.I)


def _is_container(key: str) -> bool:
    return bool(_CONTAINER_RE.match(pretty(key).strip().lower()))


def flatten(value: Any) -> str:
    """A nested Test_Results value rendered as one report string."""
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return str(value).strip()
    if isinstance(value, list):
        return "; ".join(x for x in (flatten(v) for v in value) if x)
    if isinstance(value, dict):
        parts = []
        for k, v in value.items():
            body = flatten(v)
            if not body:
                continue
            parts.append(body if pretty(k).strip().lower() in _GENERIC_LEAF
                         else f"{pretty(k)}: {body}")
        return "; ".join(parts)
    return str(value).strip()


def explode_tests(key: str, value: Any) -> list[tuple[str, str]]:
    """One Test_Results entry -> the [(test_name, findings)] it really holds."""
    if not isinstance(value, dict) or not value:
        body = flatten(value)
        return [(pretty(key), body)] if body else []
    scalar_only = all(not isinstance(v, (dict, list)) for v in value.values())
    container = _is_container(key)
    if scalar_only and not container:
        body = flatten(value)
        return [(pretty(key), body)] if body else []
    out: list[tuple[str, str]] = []
    for k2, v2 in value.items():
        body = flatten(v2)
        if not body:
            continue
        if pretty(k2).strip().lower() in _GENERIC_LEAF:
            name = pretty(key)
        elif container:
            name = pretty(k2)
        else:
            name = f"{pretty(key)} — {pretty(k2)}"
        out.append((name, body))
    return out


# --------------------------------------------------------------------------- #
# 4. patient-actor facts
# --------------------------------------------------------------------------- #

# The ten sections `sp_consult.ACTOR_SECTIONS` reads, with the id prefix each
# one's facts are numbered under (matching the frozen corpus's own convention,
# so a viewer or a QC pass reads an OOD record the same way).
_FACT_PREFIX = {
    "Demographics": "DEM", "Chief_Complaint": "CC",
    "History_of_Present_Illness": "HPI", "Denied_Symptoms": "DEN",
    "Past_Medical_History": "PMH", "Medication_History": "MED",
    "Surgical_or_Procedural_History": "SURG", "Family_History": "FH",
    "Social_History": "SH", "Review_of_Systems": "ROS",
}


class FactBuilder:
    """Accumulates atomic facts per actor section and numbers them stably."""

    def __init__(self) -> None:
        self.sections: dict[str, list[dict]] = {s: [] for s in _FACT_PREFIX}

    def add(self, section: str, text: str) -> None:
        text = re.sub(r"\s+", " ", _STARS.sub("", str(text or ""))).strip()
        text = text.strip(" -–—•:;").strip()
        if len(text) < 3:
            return
        if any(f["atomic_fact"] == text for f in self.sections[section]):
            return
        n = len(self.sections[section]) + 1
        self.sections[section].append(
            {"fact_id": f"{_FACT_PREFIX[section]}-{n:02d}", "atomic_fact": text})

    def build(self) -> dict:
        """Demographics is a single object (that is the shape `parse_profile`'s
        `_as_list` and `new_deck` expect); every other section is a list."""
        out: dict[str, Any] = {}
        for section in _FACT_PREFIX:
            facts = self.sections[section]
            if section == "Demographics":
                out[section] = facts[0] if facts else \
                    {"fact_id": "DEM-01", "atomic_fact": "Adult patient"}
            else:
                out[section] = facts
        return out


_DEMOGRAPHICS_RE = re.compile(
    r"\b(\d{1,3})[-\s]?(?:year|month|week|day)s?[-\s]?old\s+"
    r"((?:[a-z]+\s+){0,2}?(?:man|woman|male|female|boy|girl|infant|neonate|"
    r"newborn|baby|toddler|child|adolescent|teenager|gentleman|lady))",
    re.I)
_AGE_ONLY_RE = re.compile(r"\b(\d{1,3})[-\s]?(?:year|month|week|day)s?[-\s]?old\b",
                          re.I)


def demographics_of(*texts: str) -> str:
    """`35-year-old female` — the first age+person phrase in the given texts.

    It is the doctor's `Patient:` line, the SP's own self-description and the
    `caregiver` test (`sp_consult.CAREGIVER` / `AGE_YEARS` read exactly this
    string), so it must keep the unit: "9-year-old boy" and "9-month-old boy"
    are different consultations."""
    for text in texts:
        m = _DEMOGRAPHICS_RE.search(text or "")
        if m:
            unit = re.search(r"\d{1,3}[-\s]?(year|month|week|day)", m.group(0), re.I)
            return f"{m.group(1)}-{unit.group(1).lower()}-old {m.group(2).lower()}"
        m = _AGE_ONLY_RE.search(text or "")
        if m:
            unit = re.search(r"\d{1,3}[-\s]?(year|month|week|day)", m.group(0), re.I)
            return f"{m.group(1)}-{unit.group(1).lower()}-old patient"
    return "Adult patient"


# Which actor section a free sentence belongs to. Ordered: the first pattern
# that matches wins, so the negations are tested before the topics they negate
# ("you have never smoked" is a denial about social history, and the corpus
# treats a denial as a denial).
_SECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Denied_Symptoms", re.compile(
        r"\b(?:den(?:y|ies|ied)|no history of|not (?:had|have|been|"
        r"experienc\w*|notic\w*|report\w*)|have not|haven't|has not|hasn't|"
        r"never (?:had|been|smok\w*|experienc\w*|used)|without any|"
        r"no (?:fever|pain|chest pain|nausea|vomiting|weight loss|rash|"
        r"cough|shortness|dyspnea|headache|other))\b", re.I)),
    ("Medication_History", re.compile(
        r"\b(?:medication|medicine|drug|prescri\w*|tablet|pill|dose|dosage|"
        r"taking|takes|inhaler|insulin|therapy|treatment with|ointment|cream)\b",
        re.I)),
    ("Surgical_or_Procedural_History", re.compile(
        r"\b(?:surger\w*|surgical|operation|operated|resect\w*|transplant\w*|"
        r"implant\w*|catheter\w* (?:placement|insertion)|underwent a procedure)\b",
        re.I)),
    ("Family_History", re.compile(
        r"\b(?:family history|mother|father|parents|sibling|brother|sister|"
        r"grandmother|grandfather|son|daughter|relative)\b", re.I)),
    ("Social_History", re.compile(
        r"\b(?:smok\w*|cigarette|tobacco|alcohol|drink\w*|wine|beer|"
        r"recreational drug|occupation|works? as|employed|job|travel\w*|"
        r"live[sd]? (?:with|in|alone)|married|sexual|diet|exercise|pets?|"
        r"immigrant|moved from|student|retired)\b", re.I)),
    ("Past_Medical_History", re.compile(
        r"\b(?:past medical history|medical history|diagnosed with|"
        r"history of|known case of|previously treated|chronic|"
        r"has had (?:a )?(?:diabetes|hypertension|asthma))\b", re.I)),
)

# Sentences an examiner produced, not the patient. Split out into PE records:
# an interview that returns crackles is not an interview.
_EXAM_SENTENCE = re.compile(
    r"\b(?:on (?:physical )?exam(?:ination)?\b|during (?:a|the) physical "
    r"exam(?:ination)?|physical exam(?:ination)? (?:reveal\w*|show\w*|was|were|"
    r"demonstrat\w*|not\w*|find\w*)|exam(?:ination)? (?:reveal\w*|show\w*|"
    r"demonstrat\w*)|(?:was|were) (?:noted|observed|palpated|auscultated) on "
    r"exam)", re.I)
# Meta-instructions to the actor. They describe the ROLE, not the patient, and
# an SP that reads them out loud tells the doctor what it is not supposed to
# know ("you are not aware of the biopsy findings" names the biopsy).
_ACTOR_META = re.compile(
    r"\b(?:for your role|as a patient actor|your role as|you need to convey|"
    r"here'?s (?:the|what)|remember,|your character|you are not aware|"
    r"you (?:don'?t|do not) know (?:the|any)|minimal information|"
    r"portrayal|stay in character|respond as)\b", re.I)


def classify_sentence(text: str) -> str:
    for section, pattern in _SECTION_PATTERNS:
        if pattern.search(text):
            return section
    return "History_of_Present_Illness"


# Bullet labels AgentClinic actually writes, mapped to an actor section. Checked
# before the sentence patterns, because an explicit label outranks a keyword.
_LABEL_SECTION: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"age|background|demograph", re.I), "Demographics"),
    (re.compile(r"chief complaint|presenting", re.I), "Chief_Complaint"),
    (re.compile(r"denie|negative|absent", re.I), "Denied_Symptoms"),
    (re.compile(r"medication|drug", re.I), "Medication_History"),
    (re.compile(r"surg|procedure", re.I), "Surgical_or_Procedural_History"),
    (re.compile(r"family", re.I), "Family_History"),
    (re.compile(r"social|lifestyle|occupation|habit|travel|exposure",
                re.I), "Social_History"),
    (re.compile(r"past medical|medical history|comorbid|condition", re.I),
     "Past_Medical_History"),
    (re.compile(r"review of systems|other symptoms", re.I), "Review_of_Systems"),
    (re.compile(r"symptom|complaint|discomfort|history|timeline|onset",
                re.I), "History_of_Present_Illness"),
)


def label_section(label: str) -> str | None:
    for pattern, section in _LABEL_SECTION:
        if pattern.search(label):
            return section
    return None


_STOP = frozenset("a an the of on in at to and or with was were is are be been "
                 "there that this his her their your you have has had it its "
                 "for from by as not no".split())


def _content_words(text: str) -> frozenset[str]:
    return frozenset(w for w in re.findall(r"[a-z]+", (text or "").lower())
                     if w not in _STOP and len(w) > 2)


def dedupe_findings(items: list[dict], threshold: float = 0.7) -> list[dict]:
    """Drop near-duplicate examination findings, keeping the fuller wording.

    The same examination is routinely stated twice — once in the patient blob
    ("during a physical examination it was noted that there were fine
    crackles") and once in the vignette ("auscultation of both lower lungs
    revealed fine crackles"). Returned as two records they would be two studies
    the doctor is graded on ordering, and the doctor would be told the same
    finding twice under one category. Jaccard over content words, because the
    two wordings share the finding and nothing else — and CONTAINMENT, not
    Jaccard: the restatement is the same finding wrapped in more words, so what
    identifies it is that the shorter one is almost entirely inside the longer
    one, which Jaccard's union in the denominator hides."""
    kept: list[dict] = []
    for item in sorted(items, key=lambda i: -len(i["findings"])):
        words = _content_words(item["findings"])
        if any(len(words & _content_words(k["findings"]))
               / max(1, min(len(words), len(_content_words(k["findings"]))))
               >= threshold for k in kept):
            continue
        kept.append(item)
    return kept


def promote_chief_complaint(fb: FactBuilder) -> None:
    """Every case needs ONE chief complaint: it is what the SP's opening
    statement is built from (`PATIENT_PROMPT`: Encounter_Context first, then one
    central Chief_Complaint fact). If the source gave no labelled complaint, the
    first HPI fact is it — renumbered, not copied, so no fact is revealed
    twice and `fact_recall`'s denominator stays honest."""
    if fb.sections["Chief_Complaint"] or not fb.sections["History_of_Present_Illness"]:
        return
    first = fb.sections["History_of_Present_Illness"].pop(0)
    fb.sections["Chief_Complaint"].append(
        {"fact_id": "CC-01", "atomic_fact": first["atomic_fact"]})
    for i, f in enumerate(fb.sections["History_of_Present_Illness"], start=1):
        f["fact_id"] = f"HPI-{i:02d}"


# --------------------------------------------------------------------------- #
# 5. the row shape
# --------------------------------------------------------------------------- #

_EMPTY_SECTIONS = ("Laboratory_Test_Results", "Physiologic_Test_Results",
                   "Imaging_Results", "Pathology_Results")


def make_row(case_id: str, diagnosis: str, objective: str,
             encounter: list[dict], actor: dict,
             pe: dict[str, list[dict]], tests: dict[str, list[dict]],
             images: list[dict], source: str, extra: dict) -> dict:
    """One profile row in exactly the shape `parse_profile` reads.

    `Post_Baseline_Findings` is always empty: neither corpus has a treatment
    timeline, so `--post-baseline` (pinned TRUE by the frozen contract) adds
    nothing and cannot make the two families differ."""
    row = {
        "pmcid": case_id,
        "diagnosis": diagnosis,
        "orpha_name": None,          # no Orphanet name -> gold_of falls through
        "source": source,
        "OSCE_Examination": {
            "Objective_for_Doctor": objective,
            "Encounter_Context": encounter,
            "Patient_Actor": actor,
        },
        "Physical_Examination_Findings": pe,
        "Post_Baseline_Findings": [],
        "images": images,
        "tables": [],
    }
    for section in _EMPTY_SECTIONS:
        row[section] = tests.get(section, [])
    row.update(extra)
    return row


def add_test(tests: dict[str, list[dict]], name: str, findings: str,
             modality: str = "", route_hint: str = "") -> dict | None:
    """Append one study to the section its own name routes it to.

    `route_hint` is the group heading the source listed this study under. It
    breaks a tie the lexicons could not break and does nothing else — the
    doctor is shown the study's own name, never the heading's."""
    name = re.sub(r"\s+", " ", (name or "").strip()) or "Diagnostic study"
    findings = re.sub(r"\s+", " ", (findings or "").strip())
    if not findings:
        return None
    section = route_section(name, modality, route_hint)
    entry: dict[str, Any] = {"test_name": name, "findings": findings}
    if modality:
        entry["modality"] = modality
    tests.setdefault(section, []).append(entry)
    entry["_section"] = section
    return entry


# --------------------------------------------------------------------------- #
# 6. MedQA (text-only)
# --------------------------------------------------------------------------- #

def convert_medqa_case(case: dict, case_id: str) -> dict:
    osce = case.get("OSCE_Examination") or {}
    actor_src = osce.get("Patient_Actor") or {}
    fb = FactBuilder()

    demo_text = flatten(actor_src.get("Demographics"))
    fb.add("Demographics", demographics_of(demo_text) if demo_text
           else demographics_of(flatten(actor_src.get("History"))))

    # Symptoms is the only nested actor block: the primary symptom IS the chief
    # complaint and each secondary one is its own HPI fact, which is what makes
    # them individually askable and individually recallable.
    symptoms = actor_src.get("Symptoms")
    if isinstance(symptoms, dict):
        primary = flatten(symptoms.get("Primary_Symptom"))
        if primary:
            fb.add("Chief_Complaint", primary)
        for key, value in symptoms.items():
            if key == "Primary_Symptom":
                continue
            for item in (value if isinstance(value, list) else [value]):
                fb.add("History_of_Present_Illness", flatten(item))
    elif symptoms is not None:
        for sent in sentences(flatten(symptoms)):
            fb.add("History_of_Present_Illness", sent)

    pe: dict[str, list[dict]] = {}
    for key, value in actor_src.items():
        if key in ("Demographics", "Symptoms"):
            continue
        section = label_section(pretty(key)) or "History_of_Present_Illness"
        for sent in sentences(flatten(value)):
            if _ACTOR_META.search(sent):
                continue
            if _EXAM_SENTENCE.search(sent):
                sec, loc = pe_slot(sent)
                pe.setdefault(sec, []).append({"location": loc, "findings": sent})
                continue
            # an explicit label loses to an explicit denial: "Patient denies
            # chest pain" filed under Review_of_Systems would be recalled as a
            # positive finding by anything reading section names
            fb.add(_SECTION_PATTERNS[0][1].search(sent) and "Denied_Symptoms"
                   or section, sent)
    promote_chief_complaint(fb)

    for section, value in (osce.get("Physical_Examination_Findings") or {}).items():
        items = pe.setdefault(section, [])
        raw = list(value.items()) if isinstance(value, dict) \
            else [(section, value)]
        for loc, body in raw:
            text = flatten(body)
            if not text:
                continue
            location, text, _ = resolve_pe_item(section, pretty(loc), text)
            items.append({"location": location, "findings": text})
        if not items:
            pe.pop(section, None)

    pe = {k: dedupe_findings(v) for k, v in pe.items()}

    tests: dict[str, list[dict]] = {}
    for key, value in (osce.get("Test_Results") or {}).items():
        for name, findings in explode_tests(key, value):
            add_test(tests, name, findings)
    for entries in tests.values():
        for e in entries:
            e.pop("_section", None)

    return make_row(
        case_id=case_id,
        diagnosis=str(osce.get("Correct_Diagnosis") or "").strip(),
        objective=str(osce.get("Objective_for_Doctor") or
                      "Assess and diagnose this patient.").strip(),
        encounter=[],            # MedQA carries no encounter setting
        actor=fb.build(), pe=pe, tests=tests, images=[],
        source="agentclinic_medqa",
        extra={"specialty": [], "n_images": 0, "n_panels": 0,
               "n_post_baseline": 0})


# --------------------------------------------------------------------------- #
# 7. NEJM (one figure per case, fetched from image_url)
# --------------------------------------------------------------------------- #

# `type` tag -> (section, study name, modality slug). The study name is what
# `route_section`/`classify_test` see, so it is written in the corpus's own
# register rather than in NEJM's tag vocabulary.
_NEJM_IMAGE_STUDY: dict[str, tuple[str, str, str]] = {
    "physical": ("Imaging_Results", "Clinical photograph of the affected site",
                 "photography"),
    "dermatology": ("Imaging_Results", "Dermatologic clinical photography",
                    "photography"),
    "ophthalmology": ("Imaging_Results", "Ophthalmic fundus photography",
                      "fundus_photography"),
    "ct scan": ("Imaging_Results", "Computed tomography", "ct"),
    "mri": ("Imaging_Results", "Magnetic resonance imaging", "mri"),
    "xray": ("Imaging_Results", "Radiograph", "xray"),
    "ultrasound": ("Imaging_Results", "Ultrasonography", "ultrasound"),
    "echocardiogram": ("Imaging_Results", "Echocardiography", "echocardiography"),
    "ecg": ("Physiologic_Test_Results", "Electrocardiogram", "ecg"),
    "instrument": ("Physiologic_Test_Results", "Bedside instrument recording",
                   "monitor_trace"),
    "hist/path": ("Pathology_Results", "Histopathology of the biopsy specimen",
                  "histopathology"),
    "biopsy": ("Pathology_Results", "Histopathology of the biopsy specimen",
               "histopathology"),
    "surgical": ("Pathology_Results", "Gross intraoperative examination",
                 "gross_pathology"),
}
# A vignette study may HOST the figure only when its own name says what the
# `type` tag says the picture is. The 2026-09-07 rule took the first study in
# the tag's SECTION, whatever it was, and the 2026-09-12 audit of the runs found
# seven clinical photographs hanging off CT / MRI / radiograph / ultrasound
# studies and two CT figures off ultrasounds: ordering a CT returned a skin
# photograph and the consult went to radiology. A tag with no matching study
# gets the synthetic study of its own kind (below), never a stranger's.
_NEJM_HOST_NAME: dict[str, "re.Pattern[str]"] = {
    tag: re.compile(pat, re.I) for tag, pat in {
        "physical": r"photograph|clinical (?:image|picture|photo)|dermoscop",
        "dermatology": r"photograph|clinical (?:image|picture|photo)|dermoscop",
        "ophthalmology": r"fundus|retin|ophthalm|slit.lamp|\boct\b|photograph",
        "ct scan": r"\bct\b|tomograph",
        "mri": r"\bmri\b|magnetic resonance|\bt[12]-weighted|flair",
        "xray": r"radiograph|x-ray|xray|roentgen|plain film",
        "ultrasound": r"ultraso|sonograph|doppler",
        "echocardiogram": r"echocardio|\becho\b",
        "ecg": r"electrocardio|\becg\b|\bekg\b",
        "instrument": r".",
        "hist/path": r"biops|histo|patholog|specimen|smear|cytolog|stain|microscop",
        "biopsy": r"biops|histo|patholog|specimen|smear|cytolog|stain|microscop",
        "surgical": r"gross|intraoperative|surgical|specimen|resect",
    }.items()}
assert set(_NEJM_HOST_NAME) == set(_NEJM_IMAGE_STUDY)
# The category the whole-figure record is served under (`Record.asset_category`,
# and what the corpus's own `images[].category` says).
_ASSET_CATEGORY = {"Imaging_Results": "radiology",
                   "Pathology_Results": "pathology",
                   "Physiologic_Test_Results": "trace"}

# The sentence AgentClinic prefixes some `physical_exams` blobs with. It names
# no study and belongs to no section.
_PE_PREAMBLE = re.compile(
    r"^\s*the (?:information extracted|following)[^:]{0,120}:\s*", re.I)

# A GROUP HEADING inside the blob — "Laboratory testing results:", "Imaging
# results:", "Biopsy findings:". They are written INLINE, with no bullet and no
# newline in front of them, so without this they glue onto the tail of the
# previous item: `"...HIV: Negative Imaging results:"` was a real record.
#
# THE HEAD NOUN IS A CLOSED SET, and that is the whole safety of this rule. A
# heading is `<one of these disciplines> [one filler word] <results-word>:`, so
# "Imaging results:" and "Biopsy findings:" split while "Dermoscopy findings:",
# "Skin biopsy results:", "Thyroid function tests:" and "Histopathological
# analysis:" — all real study names ending in a results-word — do not. Matching
# on the results-word alone cut every one of those in half.
_INLINE_HEADING = re.compile(
    r"(?<=[.:)\w])\s+(?="
    r"(?:Laboratory|Lab|Imaging|Biopsy|Pathology|Radiology|Microbiology|"
    r"Histopathology|Additional|Other|Further)\s+"
    r"(?:[a-z]+\s+)?"
    r"(?:results?|findings?|studies|testing|workup)\s*:)")

# Head nouns that make a phrase a heading rather than a study of its own, for
# the case where the heading DOES carry its first value on the same line
# ("Laboratory studies: sodium 121"). Same closed set, same reason.
_HEADING_ONLY = re.compile(
    r"^(?:laboratory|lab|imaging|biopsy|pathology|radiology|microbiology|"
    r"histopathology|additional|other|further)\s+(?:[a-z]+\s+)?"
    r"(?:results?|findings?|studies|testing|workup)$", re.I)

# A sentence ABOUT the source document rather than about the patient. NEJM
# cases with no instrument data get one, and filed as a study it would come
# back to the doctor as a test result reading "the provided text does not
# include...". "Laboratory studies were unremarkable" is NOT one of these — it
# is a real negative finding, and it stays.
_NO_DATA_META = re.compile(
    r"^(?:the (?:provided |given |extracted |following )?"
    r"(?:text|information|data|case report|passage)\b[^.]{0,60}?"
    r"(?:does not|do not|doesn'?t|don'?t)\s+"
    r"(?:include|contain|provide|specify|mention|report)|"
    r"there (?:is|are) no (?:specific )?(?:instrument|test|laboratory|"
    r"relevant)|no (?:specific )?(?:instrument readings|test results)\b)",
    re.I)


def _split_exam_items(text: str) -> list[tuple[str, str]]:
    """`physical_exams` -> [(study name, findings)].

    Two shapes have to survive this. A NAMED item carries its own study
    ("Chest radiograph: circumferential calcification..."). A BARE item carries
    only a value ("Peripheral eosinophilia present") and takes its identity
    from the group heading above it — which is why the heading is tracked and
    used for ROUTING, while the item's own text stays its name. Naming a bare
    item after its heading instead would file three different laboratory
    results under three records all called "Laboratory testing results"."""
    body = _INLINE_HEADING.sub("\n", _PE_PREAMBLE.sub("", (text or "").strip()))
    out: list[tuple[str, str]] = []
    heading = ""
    for chunk in bullets(body):
        m = re.match(r"^([^:]{2,70}):\s*(.*)$", chunk, re.S)
        if m and not m.group(2).strip():
            heading = pretty(m.group(1))
            continue
        if m and len(m.group(1).split()) <= 12:
            name = pretty(m.group(1))
            if _HEADING_ONLY.match(name):        # "Laboratory studies: <value>"
                heading, chunk = name, m.group(2).strip()
            else:
                out.append((name, m.group(2).strip(), heading))
                continue
        # a bare value: its own text is the honest study name, and the heading
        # is what tells the router which section it belongs in
        out.append((_short_name(chunk), chunk, heading))
    return [(n, f, h) for n, f, h in out if f and not _NO_DATA_META.match(f)]


def _short_name(text: str) -> str:
    """A bare finding's own name: its first clause, capped so a return line
    stays readable. Never invented — a study whose name the source did not give
    is named by what it said."""
    head = re.split(r"(?<=[a-z0-9)])[,;.](?:\s|$)", (text or "").strip(), 1)[0]
    words = head.split()
    return " ".join(words[:12]) + ("..." if len(words) > 12 else "")


# --------------------------------------------------------------------------- #
# NEJM: 这道题问的到底是不是"诊断"
# --------------------------------------------------------------------------- #
# NEJM Image Challenge 并非每题都问诊断。有的问该用哪种药、哪种媒介传播、这个体征
# 叫什么名字、哪条血管是罪犯病变。而本环境只有 `final_diagnosis` 一个作答通道 ——
# 拿一个诊断去和 gold "Itraconazole" 比对，无论模型答什么都是 0 分。这不是难度，
# 是评测有效性：把这些题算进平均分，等于往分数里掺一个与诊断能力无关的常数惩罚。
#
# 判据是**题干问什么**，不是 gold 长什么样，更不是模型考得怎么样：
#   * 题干任何人都能一眼复核，不依赖本体查询或我们的主观判断；
#   * 与分数完全无关 —— 先按题干定好名单，再去看成绩，顺序不能反。
#
# 归入"可答"的，都是医生用一个疾病/病原实体来回答的问法：诊断、病因、发病机制、
# 病原体。归入"不可答"的，问的是别的东西。
_NEJM_STEM_RULES: tuple[tuple[str, str], ...] = (
    # --- 不可答：问的不是这个病例的诊断 ---
    ("treatment",   r"appropriate treatment|best treatment|"
                    r"most appropriate (?:treatment|therapy|management)|"
                    r"treatment for this condition"),
    ("drug",        r"toxicity of which"),
    ("vector",      r"what vector|vector is responsible"),
    ("activity",    r"which of the following activities"),
    ("risk_factor", r"associated with increased mortality|contributory factor"),
    ("anatomy",     r"site of the culprit"),
    ("lab_test",    r"test is most likely to reveal|what additional .*test"),
    ("sign_name",   r"name of this|what is the name of"),
    # 描述一个所见，而不是给出诊断
    ("finding",     r"what is seen on this examination|what are these|"
                    r"what is the eye exam finding"),
    # "本例的诊断与下列哪个综合征相关" —— 问的是关联，不是本例的诊断
    ("syndrome_assoc", r"associated with which of the following"),
    # --- 可答：都以一个疾病/病原实体作答 ---
    ("diagnosis",   r"most likely diagnosis|likely diagnosis|what is the diagnosis"),
    ("pathogen",    r"most likely pathogen|which organism|what organism"),
    ("etiology",    r"most likely (?:cause|etiology)|what is the cause|"
                    r"what is the etiology|likely mechanism|underlying|"
                    r"most likely site of"),
)

# 这几类的答案就是一个疾病/病原实体，本环境答得出来
NEJM_ANSWERABLE_TYPES = frozenset({"diagnosis", "pathogen", "etiology"})


def nejm_question_stem(question: str) -> str:
    """题干 = 最后一个问句。整段 question 是病例描述 + 提问，只有末句是提问。"""
    qs = re.findall(r"[^.?!]*\?", str(question or ""))
    return (qs[-1].strip() if qs else str(question or "")[-120:])


def nejm_answer_type(question: str) -> str:
    """题干 -> 答案类型。认不出时返回 `unknown`，并**按可答处理** —— 让一个
    分类器的盲点去悄悄删掉病例，比留着一道问法古怪的题危险得多。"""
    stem = nejm_question_stem(question).lower()
    for name, pat in _NEJM_STEM_RULES:
        if re.search(pat, stem):
            return name
    return "unknown"


def convert_nejm_case(case: dict, case_id: str, images_prefix: str,
                      pe_from_question: bool = True,
                      demographics_from_question: bool = True) -> dict:
    question = str(case.get("question") or "")
    patient_info = str(case.get("patient_info") or "")
    gold = next((a["text"] for a in (case.get("answers") or [])
                 if a.get("correct")), "")
    types = [str(t).strip().lower() for t in (case.get("type") or [])]

    fb = FactBuilder()
    fb.add("Demographics", demographics_of(
        patient_info, question if demographics_from_question else ""))

    pe: dict[str, list[dict]] = {}

    def add_pe(text: str) -> None:
        sec, loc = pe_slot(text)
        items = pe.setdefault(sec, [])
        if not any(i["findings"] == text for i in items):
            items.append({"location": loc, "findings": text})

    for chunk in bullets(patient_info):
        m = _MD_LABEL.match(chunk)
        label_sec = label_section(m.group(1)) if m else None
        body = m.group(2) if m else chunk
        if m and not body.strip():          # a bare "**Symptoms**:" heading
            continue
        for sent in sentences(body) or ([body] if body.strip() else []):
            if _ACTOR_META.search(sent):
                continue
            if _EXAM_SENTENCE.search(sent):
                add_pe(sent)
                continue
            fb.add(classify_sentence(sent) if label_sec is None
                   else (_SECTION_PATTERNS[0][1].search(sent)
                         and "Denied_Symptoms" or label_sec), sent)
    promote_chief_complaint(fb)

    if pe_from_question:
        for sent in sentences(question):
            if _EXAM_SENTENCE.search(sent):
                add_pe(sent)

    pe = {k: dedupe_findings(v) for k, v in pe.items()}

    tests: dict[str, list[dict]] = {}
    for name, findings, heading in _split_exam_items(
            case.get("physical_exams") or ""):
        add_test(tests, name, findings, route_hint=heading)

    # --- the figure ------------------------------------------------------- #
    # One image per case, and it has to hang off a study the doctor can ORDER.
    # First choice is a study `physical_exams` already produced whose section
    # matches what the `type` tag says the picture is; only when there is none
    # does the converter add a study of its own, and then its written report is
    # the picture's own description from the vignette (which is what a figure
    # legend IS) rather than invented text.
    images: list[dict] = []
    url = str(case.get("image_url") or "").strip()
    if url:
        image_id = f"{case_id}_img_1"
        # WHICH STUDY THE FIGURE BELONGS TO. A case is tagged with one or more
        # `type`s ("ct scan", "hist/path"), and the tags are not ranked — so the
        # first tag is not necessarily what the picture shows. Prefer the first
        # tag for which `physical_exams` ALREADY produced a study OF THAT KIND
        # (`_NEJM_HOST_NAME`: the study's own name must say the tag's
        # modality): a figure that hangs off a real study is one the doctor can
        # order and one a specialist has a written report for. Only when no tag
        # has such a study does the converter add one — the FIRST tag's — and
        # then it says plainly that the picture is the evidence rather than
        # promising a report that does not exist. A composite figure (two tags,
        # two panels) hangs off ONE study; ordering it returns the whole plate.
        host = None
        modality = ""
        for tag in types:
            if tag not in _NEJM_IMAGE_STUDY:
                continue
            section, _study, mod = _NEJM_IMAGE_STUDY[tag]
            candidates = [e for e in tests.get(section, [])
                          if "image_id" not in e
                          and _NEJM_HOST_NAME[tag].search(e["test_name"])]
            if candidates:
                host, modality = candidates[0], mod
                break
        if host is None:
            section, study, modality = next(
                (_NEJM_IMAGE_STUDY[t] for t in types if t in _NEJM_IMAGE_STUDY),
                ("Imaging_Results",
                 "Clinical photograph of the affected site", "photography"))
            host = add_test(tests, study,
                            "No written report accompanies this study; the "
                            "image itself is the evidence.", modality)
        if host is not None:
            host["image_id"] = image_id
            host["panel_id"] = "FIG1"
            host.setdefault("modality", modality)
            images.append({
                "image_id": image_id, "order": 1, "label": "Figure 1",
                "category": _ASSET_CATEGORY.get(host["_section"], "radiology"),
                "caption": "",          # NEJM ships no legend; do not invent one
                "local_path": f"{images_prefix}{case_id}.jpg",
                "url": url, "uploaded": False})
    for entries in tests.values():
        for e in entries:
            e.pop("_section", None)

    objective = f"Assess and diagnose this patient ({', '.join(types)} case)." \
        if types else "Assess and diagnose this patient."
    return make_row(
        case_id=case_id, diagnosis=gold.strip(), objective=objective,
        encounter=[], actor=fb.build(), pe=pe, tests=tests, images=images,
        source="agentclinic_nejm",
        extra={"specialty": types, "n_images": len(images),
               "n_panels": len(images), "n_post_baseline": 0,
               # kept for analysis only — nothing in the env reads them, and the
               # doctor is graded open-ended against `diagnosis`
               "mcq_options": [a["text"] for a in (case.get("answers") or [])],
               "image_url": url,
               # WHAT THIS QUESTION ACTUALLY ASKS FOR. Not every NEJM Image
               # Challenge asks for a diagnosis; this environment can only
               # answer with one. Both fields ship in the data so the filter is
               # auditable and reversible by anyone — and the stem is carried
               # verbatim so a reader can check the call without rerunning
               # anything. Nothing in the env reads these; they are for the
               # scoring/table layer to decide what the headline number covers.
               "answer_type": nejm_answer_type(question),
               "answerable_as_diagnosis":
                   nejm_answer_type(question) in NEJM_ANSWERABLE_TYPES
                   or nejm_answer_type(question) == "unknown",
               "question_stem": nejm_question_stem(question)})


# --------------------------------------------------------------------------- #
# 8. CLI
# --------------------------------------------------------------------------- #

def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def audit_router(profiles: Path) -> int:
    """Re-measure the section router against the frozen 2,500-case split, where
    every record's true section is known. Prints the number this file's header
    claims, so the claim is checkable rather than remembered."""
    import pandas as pd
    df = pd.read_parquet(profiles)
    total = agree = 0
    for _, row in df.iterrows():
        for section in _SECTION_RULES:
            value = row[section]
            for item in (json.loads(value) if isinstance(value, str)
                         else (value or [])):
                total += 1
                agree += route_section(item.get("test_name", ""),
                                       item.get("modality") or "") == section
    print(f"section router: {agree}/{total} = {agree / max(total, 1):.2%} "
          f"agreement with the frozen split's own sections")
    return 0


def self_test() -> int:
    """The invariants a converted row has to satisfy before a token is spent."""
    from sp_consult import PANEL74, PE_OTHER, classify_pe
    bad = []
    for panel, (section, location) in _CANON_LOCATION.items():
        got = classify_pe(section, location)
        if got != panel and not (panel == PE_OTHER and got == PE_OTHER):
            # Vital Signs collapses two internal panels onto one order name,
            # which is the menu's own behaviour, not a mismatch
            if {panel, got} != {"Vital Signs",
                                "Vital Signs and Anthropometric Measurements"}:
                bad.append(f"{panel!r} -> classify_pe({section!r}, {location!r})"
                           f" = {got!r}")
    assert set(_CANON_LOCATION) >= set(PANEL74.values()) | {PE_OTHER}, \
        "a PE panel has no canonical location"
    if bad:
        print("PE round-trip FAILED:")
        for line in bad:
            print("  " + line)
        return 1
    print(f"PE round-trip OK ({len(_CANON_LOCATION)} panels)")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("dataset", choices=("medqa", "nejm", "audit", "selftest"))
    p.add_argument("source", type=Path, nargs="?",
                   help="the AgentClinic .jsonl (or, for `audit`, "
                        "test_profiles.parquet)")
    p.add_argument("--out", type=Path, default=None,
                   help="profiles jsonl to write (default: beside the source)")
    p.add_argument("--keep-all-nejm", action="store_true",
                   help="保留题干问的不是诊断的 NEJM 题目（默认剔除）。本环境只有 "
                        "final_diagnosis 一个作答通道，那些题任何模型都是 0 分 —— "
                        "留着等于往平均分里掺一个与诊断能力无关的常数惩罚")
    p.add_argument("--images-prefix", default="",
                   help="path prefix recorded in images[].local_path, relative "
                        "to the --images-dir the run is given (default: none, "
                        "i.e. <case_id>.jpg directly under it)")
    p.add_argument("--pe-from-question", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="NEJM: mine the vignette's physical-examination "
                        "sentences into examination records (default on; see "
                        "this file's header for why that is not a leak)")
    p.add_argument("--demographics-from-question",
                   action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args(argv)

    if a.dataset == "selftest":
        return self_test()
    if a.dataset == "audit":
        if not a.source:
            p.error("audit needs test_profiles.parquet as its source")
        return audit_router(a.source)
    if not a.source:
        p.error("a source .jsonl is required")

    cases = read_jsonl(a.source)
    if a.limit:
        cases = cases[: a.limit]
    prefix = "AC-MEDQA" if a.dataset == "medqa" else "AC-NEJM"
    rows = []
    for i, case in enumerate(cases, start=1):
        case_id = f"{prefix}-{i:04d}"
        rows.append(convert_medqa_case(case, case_id) if a.dataset == "medqa"
                    else convert_nejm_case(case, case_id, a.images_prefix,
                                           a.pe_from_question,
                                           a.demographics_from_question))
    # NEJM: 剔除题干问的不是诊断的题目。case_id 已经按原文件顺序编好了，
    # 剔除只是把行拿掉 —— **编号保持不变、留空号**。重新编号会让已经跑出来的
    # 轨迹 join 不上，也追溯不回原始文件的第几条。被剔除的行另存一份，审计链
    # 不断，`--keep-all-nejm` 可以完全还原。
    dropped = []
    if a.dataset == "nejm" and not a.keep_all_nejm:
        keep = [r for r in rows if r["answerable_as_diagnosis"]]
        dropped = [r for r in rows if not r["answerable_as_diagnosis"]]
        rows = keep

    missing = [r["pmcid"] for r in rows if not r["diagnosis"]]
    if missing:
        raise SystemExit(f"{len(missing)} case(s) have no gold diagnosis and "
                         f"could never be scored: {missing[:5]}")

    out = a.out or a.source.with_name(f"{a.dataset}_profiles.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    if dropped:
        side = out.with_name(out.stem + "_excluded.jsonl")
        with side.open("w", encoding="utf-8") as fh:
            for row in dropped:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"剔除 {len(dropped)} 例（题干问的不是诊断）-> {side}")
        for row in dropped:
            print(f"    {row['pmcid']}  [{row['answer_type']}]  "
                  f"gold={row['diagnosis']!r}")

    n_pe = sum(sum(len(v) for v in r["Physical_Examination_Findings"].values())
               for r in rows)
    n_tests = sum(sum(len(r[s]) for s in _EMPTY_SECTIONS) for r in rows)
    n_facts = sum(sum(len(v) if isinstance(v, list) else 1
                      for v in r["OSCE_Examination"]["Patient_Actor"].values())
                  for r in rows)
    print(f"{out}: {len(rows)} cases | {n_facts} actor facts | "
          f"{n_pe} examination records | {n_tests} test records | "
          f"{sum(len(r['images']) for r in rows)} images")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
