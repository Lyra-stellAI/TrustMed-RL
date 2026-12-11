"""Backfill the sparse OUTCOME reward onto sp_consult/v3 trajectory records.

    python -u score_records.py --records results/rl_v3/trajectories.jsonl \
        --profiles ../OSCE_Output/run15k/gpt-5.6-terra/profiles_sample_30.jsonl

GiGPO trains on the step rewards the record already carries (format penalties,
gate engine rewards) plus ONE terminal outcome reward — which needs the ground
truth the env deliberately never sees. pmcid is trajectory metadata only and
the profile's `diagnosis` never enters an LLM payload, so the join happens
here, after the rollout. `metrics.outcome_reward` goes back into the SAME file,
atomically (tmp + os.replace in the same directory) and idempotently: a second
run reproduces the file byte for byte, so it is safe on a resumed rollout dir.

--mode lexical (default) is a deterministic smoke-grade grader: normalized
substring either way, or token-Jaccard >= 0.5. Generous about phrasing, blind
to synonymy — a training signal for smoke runs, NOT an eval metric.
--mode judge --judge-module <import.path> hands (gt, pred) to a
`score(gt, pred) -> float` callable; `judge_adapter` is the one that ships
(gpt-5-mini panel -> avg t_reward). A module that also exposes
`score_full(gt, pred) -> dict` additionally gets `metrics.t_reward`,
`metrics.judge_samples` and `metrics.ontology` recorded.

This file also CLASSIFIES the episode's ending (`metrics.outcome_kind`,
`outcome_subkind` for a gate defer's axis exactness, and
`metrics.claim_specificity` for a doctor-CLAIMED mismatch — whether the claim
named the conflict or only announced one). Classification is a pure
function of the record — no ground truth, no judge — and it is what
export_gigpo's v3 reward scheme composes the terminal scalar from
(docs/reward-design-v2.md). outcome_reward stays the DIAGNOSIS channel: a
non-dx episode scores 0.0 here and is priced by its kind at composition, so
the two abstentions never leak into the diagnosis number.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).parent))
# GATE_AXES / gate_axes_exact come from the env on purpose: the axis vocabulary
# and the "did the verdict name the right axis" rule must be ONE definition, or
# a gate verdict and a claimed mismatch would be graded against different truths.
from sp_consult import (  # noqa: E402
    GATE_AXES, NON_DIAGNOSES, corruption_axes, gate_axes, gate_axes_exact,
    load_profiles,
)

JACCARD_HIT = 0.5             # token overlap that counts as the same diagnosis
_PUNCT = re.compile(r"[^a-z0-9\s]+")
_WS = re.compile(r"\s+")


def normalize(s: str) -> str:
    """lower + punctuation to space + collapse. Punctuation becomes a SPACE,
    not nothing, so "Type-I" and "Type I" agree instead of colliding."""
    return _WS.sub(" ", _PUNCT.sub(" ", (s or "").lower())).strip()


def lexical_score(gt: str, pred: str) -> float:
    """1.0 when the two name the same thing under a deliberately loose test."""
    g, p = normalize(gt), normalize(pred)
    if not g or not p:
        return 0.0                 # "" is a substring of everything: an empty
    if g in p or p in g:           # side is a miss, never a free point
        return 1.0
    gs, ps = set(g.split()), set(p.split())
    return 1.0 if len(gs & ps) / len(gs | ps) >= JACCARD_HIT else 0.0


def load_judge(module_path: str) -> Callable[[str, str], float]:
    """--mode judge plumbing: import the harness, adapt its score().

    The returned callable carries the module's optional `score_full` on a
    `.full` attribute rather than being replaced by it: every existing caller
    keeps the plain `score(gt, pred) -> float` contract, and backfill opts into
    the richer return only when it is actually there."""
    mod = importlib.import_module(module_path)
    fn = getattr(mod, "score", None)
    if not callable(fn):
        raise SystemExit(f"{module_path} exposes no callable "
                         "score(gt, pred) -> float")
    full = getattr(mod, "score_full", None)

    def scorer(gt: str, pred: str) -> float:
        return float(fn(gt, pred))

    scorer.full = full if callable(full) else None   # type: ignore[attr-defined]
    return scorer


def last_gate(rec: dict) -> dict | None:
    """The gate payload of the episode's LAST integrity turn, or None.

    Last, not first: a case can return images more than once, and the verdict
    that ended the episode (or that waved the corrupt study through) is the one
    the reward matrix asks about."""
    gates = [t["gate"] for t in rec.get("turns") or []
             if t.get("phase") == "gate" and t.get("gate")]
    return gates[-1] if gates else None


def waved_through_corrupt(rec: dict) -> bool:
    """Did ANY gate turn pass a batch the engine had labelled mismatched?

    Any, not the last: a case can return images several times, and the corrupt
    batch is rarely the final one. Reading only the last gate let an episode
    rubber-stamp the swapped study, order something clean afterwards, pass that
    honest second gate, and keep the full diagnosis reward for a diagnosis read
    off evidence the episode itself had already proved bad."""
    return any(t["gate"].get("verdict") == "pass" and t["gate"].get("gt_mismatch")
               for t in rec.get("turns") or []
               if t.get("phase") == "gate" and t.get("gate"))


# A "diagnosis" that names no disease. The env's own must_end fallback writes
# "undetermined" too, but that arrives tagged source="synthesized" and is a
# format failure; these are the strings a doctor EMITS when it means "I don't
# know", and the honest thing to do with them is route them to the abstention
# channel rather than grade them as a wrong diagnosis (pv3 shakedown B6).
# The set lives in sp_consult (ONE definition, imported above): since plan §E
# (2026-09-10) the live validator refuses these and the hedge-first forms at
# emission, so new records never carry them; this exact-only reroute stays for
# records already on disk and is deliberately NOT widened to the hedge detector.


def _is_non_diagnosis(text: str) -> bool:
    """True when the primary diagnosis (before any "|") names no disease."""
    primary = str(text or "").split("|", 1)[0]
    return normalize(primary) in NON_DIAGNOSES


# --------------------------------------------------------------------------- #
# ontology dx scorer — D-v2 (docs/live-dx-scorer-v1.plan.md §7)
# --------------------------------------------------------------------------- #
# The deterministic diagnosis scorer: the judge-in-the-loop FALLBACK and the
# ablation. Guards run BEFORE the ontology is asked, because asked naively the
# ontology pays generic ancestors ("syndrome" is CORE/high for "Kabuki
# syndrome"), single-source lumps ("fibrosis" is FULL/low for "Cystic
# fibrosis") and lists (fuzzy resolution reads "Aspergillosis / Tuberculosis"
# as Aspergillosis) — every one verified by probe on 2026-08-25. Binary at the
# CORE bar: the same boundary pass_at_0.85 and the SFT keep bar fire at.

DX_SCORER_ONTOLOGY = "ontology_v3"       # v3: head-match CORE never floors a judge
EVAL_DIR = Path(os.environ.get("TRUSTMED_EVAL_DIR", r"D:\TrustMed-RL\code\eval"))

GENERIC_TOKENS = frozenset("""
disease diseases disorder disorders syndrome syndromes condition conditions
tumor tumour tumors tumours neoplasm neoplasms carcinoma carcinomas cancer
cancers malignancy malignancies lesion lesions infection infections deficiency
deficiencies genetic congenital inflammatory infectious autoimmune acute
chronic severe mild primary secondary idiopathic familial hereditary rare
benign malignant type types form forms i ii iii iv v 1 2 3 4 5 of the and
with due to in a an or unspecified
""".split())
LOCATION_TOKENS = frozenset("""
left right bilateral upper lower pulmonary lung lungs hepatic liver renal
kidney kidneys cardiac heart cerebral brain spinal cord cutaneous skin breast
gastric stomach colon colonic rectal rectum ovarian uterine cervical cervix
thyroid adrenal bone bones soft tissue central nervous system head neck
pelvic abdominal thoracic chest ocular eye eyes oral
""".split())
_HEDGE = re.compile(
    r"\b(most likely|most probable|probable|probably|likely|possible|possibly|"
    r"suspected|presumed|presumptive|consistent with|rule out|r/o)\b|\?", re.I)
_SPLIT = re.compile(r"\s*(?:,|;|/|\n|\band\b|\bor\b|\bvs\.?|\bversus\b)\s*", re.I)
_TRUSTED_MATCH = frozenset({"exact_title", "label", "exact_synonym",
                            "synonym_title", "normalized_label"})
_MAX_SEGMENTS = 6
_CORE_MAX_DEPTH = 2


def _ontology_check():
    """`ontology_local.check_pair`, imported lazily: `import score_records`
    must never need the database (the eval package's smoke test runs without
    it), and the DB path is resolved by ontology_local (TRUSTMED_ONTOLOGY_DB)."""
    if str(EVAL_DIR) not in sys.path:
        sys.path.append(str(EVAL_DIR))
    from ontology_local import check_pair
    return check_pair


def informative_tokens(text: str) -> list[str]:
    """Tokens that name a disease rather than a category or a body part."""
    return [t for t in normalize(text).split()
            if t not in GENERIC_TOKENS and t not in LOCATION_TOKENS]


def strip_hedges(text: str) -> str:
    """Drop hedge phrases ("most likely", "probable", "?") and the separators
    they leave behind, so a hedged-but-single answer is graded as itself."""
    t = _HEDGE.sub(" ", str(text or ""))
    t = re.sub(r"\s+", " ", t).strip(" ,;:-")
    return t


def _resolves_exactly(verdict: dict, side: str) -> bool:
    """Did the ontology resolve this side by an exact title / label / synonym
    in at least one source? Fuzzy hits are search results, not identities."""
    for src in (verdict.get("per_source") or {}).values():
        if isinstance(src, dict):
            if ((src.get(side) or {}).get("match")) in _TRUSTED_MATCH:
                return True
    return False


def _is_hedge_list(gt: str, pred: str, check) -> bool:
    """A list of DISTINCT diseases (differential dump) rather than one
    diagnosis with qualifiers. Segments that resolve exactly and are NONE or
    PARTIAL (siblings) to each other are distinct diseases; descriptive
    fragments ("... causing acute kidney injury") do not resolve exactly, or
    resolve to one concept, and pass."""
    segs = [strip_hedges(x) for x in _SPLIT.split(pred)]
    segs = [x for x in segs if x and informative_tokens(x)][:_MAX_SEGMENTS]
    if len(segs) < 2:
        return False
    counted = [x for x in segs if _resolves_exactly(check(gt, x), "b")]
    for i in range(len(counted)):
        for j in range(i + 1, len(counted)):
            v = check(counted[i], counted[j])
            if str(v.get("verdict") or "").upper() in ("NONE", "PARTIAL"):
                return True
    return False


def ontology_outcome_detail(gt: str, pred: str, check=None) -> dict:
    """The D-v2 verdict with its reason — for records, canaries and tests.
    `check` overrides `ontology_local.check_pair` (the suites pass a canned
    one; live_panel passes its own so live and eval share one backend)."""
    out = {"scorer": DX_SCORER_ONTOLOGY, "score": 0.0, "reason": None,
           "verdict": None, "confidence": None, "direction": None, "depth": None,
           "raw_verdict": None}
    raw = str(pred or "").split("|", 1)[0]
    if not str(gt or "").strip() or not raw.strip() or _is_non_diagnosis(raw):
        out["reason"] = "non_diagnosis"
        return out
    answer = strip_hedges(raw)
    if not informative_tokens(answer):
        out["reason"] = "generic"
        return out
    check = check or _ontology_check()
    if normalize(answer) == normalize(gt):
        # the raw verdict is still looked up so a floor can be applied to a
        # judge that missed an exact answer (guarded_verdict)
        v = check(gt, answer)
        out.update(score=1.0, reason="exact", raw_verdict=v,
                   verdict=str(v.get("verdict") or "").upper(),
                   confidence=v.get("confidence"))
        return out
    if _is_hedge_list(gt, raw, check):
        out["reason"] = "hedge"
        return out
    v = check(gt, answer)
    verdict = str(v.get("verdict") or "").upper()
    out.update(verdict=verdict, confidence=v.get("confidence"),
               direction=v.get("direction"), depth=v.get("depth"),
               raw_verdict=v)
    if verdict == "FULL" and v.get("confidence") == "high":
        out.update(score=1.0, reason="full_high")
    elif verdict == "CORE":
        depth = v.get("depth")
        if depth is None or int(depth) <= _CORE_MAX_DEPTH:
            out.update(score=1.0, reason="core")
        else:
            out["reason"] = "core_deep"
    elif verdict == "FULL":
        out["reason"] = "full_low"
    else:
        out["reason"] = verdict.lower() or "unknown"
    return out


def ontology_outcome_score(gt: str, pred: str) -> float:
    """score(gt, pred) -> 0.0 | 1.0 — the D-v2 guarded ontology scorer."""
    return float(ontology_outcome_detail(gt, pred)["score"])


ontology_outcome_score.scorer_name = DX_SCORER_ONTOLOGY       # type: ignore[attr-defined]


def guarded_verdict(gt: str, pred: str, check=None,
                    for_floor: bool = False) -> tuple[dict | None, dict]:
    """The ontology verdict a FLOOR may rest on, or None.

    `verdict_fusion` raises every judge match level to the ontology's level
    and, when a judge found no match, INJECTS one — so a raw verdict is a
    reward on its own, and the raw verdict pays "disease" (CORE/high for
    "Fabry disease") and a differential list (fuzzy-resolved to its first
    disease). Live reward and eval backfill therefore both hand the fusion
    this: the raw `check_pair` dict only when the D-v2 guards would pay
    (exact / FULL-high / CORE at depth <= 2), else None. Returns (verdict,
    D-v2 detail) — the detail's `reason` is recorded as `guard_reason`."""
    d = ontology_outcome_detail(gt, pred, check=check)
    if for_floor and d["score"] >= 1.0 and d.get("direction") == "head_terms_match":
        # A FLOOR overrides a judge that read the whole answer; a CORE that
        # rests only on the qualifier-stripped heads is right 77% of the time
        # on the teacher's answers and 49% on weak arms (2026-08-25) -- not a
        # basis for overriding. The standalone scorer (no judge) keeps it.
        d = dict(d, reason="core_head_floor")
        return None, d
    return (d.get("raw_verdict") if d["score"] >= 1.0 else None), d


VETO_STRONG_MATCHES = {"exact_title", "exact_title_normalized", "exact_synonym",
                       "synonym_title"}   # phrase-containment naming ONE concept


def ontology_veto(gt: str, pred: str, check=None) -> tuple[bool, dict]:
    """Should a judge's PAID diagnosis be overridden as wrong-family? (2026-09-02)

    The online panel consults the ontology only as an upward floor, so a judge
    that pays 1.0 for glioma against a meningioma gold is never contradicted
    (canary24-r2b: 19/343 paid rows were confidently-disjoint pairs). The veto
    is the symmetric cap, guarded against the fuzzy-resolution failures the
    audit surfaced ("... (AMGE)" resolving to an unrelated concept): it fires
    ONLY when the D-v2 verdict is NONE/DIFFERENT at high confidence AND at
    least one source resolved BOTH terms with a strong (non-fuzzy) match.
    Returns (veto, D-v2 detail); the detail's reason becomes the guard_reason.
    """
    d = ontology_outcome_detail(gt, pred, check=check)
    if d["score"] >= 1.0 or d.get("reason") in ("non_diagnosis", "generic", "hedge"):
        return False, d
    if str(d.get("verdict") or "").upper() not in ("NONE", "DIFFERENT", "UNRELATED")             or str(d.get("confidence") or "").lower() != "high":
        return False, d
    raw = d.get("raw_verdict") or {}
    sources = raw.get("per_source") or {}
    # refinement (2026-09-03, codex #12): a cap must not punish a CONTESTED pair.
    # If ANY source claims a REAL relationship (equivalent / subtype / siblings),
    # the pair is related-or-disputed, not provably disjoint. "distant" and
    # "unrelated"/"unmapped" are non-claims: both terms sit in the tree with no
    # meaningful link (meningioma-vs-glioma is unrelated+distant+distant).
    for v in sources.values():
        if (v or {}).get("relation") not in (None, "unrelated", "unmapped", "distant"):
            return False, d
    for src, v in sources.items():
        a, b = (v or {}).get("a") or {}, (v or {}).get("b") or {}
        if a.get("match") in VETO_STRONG_MATCHES and b.get("match") in VETO_STRONG_MATCHES:
            return True, dict(d, reason=f"ontology_veto:{src}")
    return False, d


def scorer_for_mode(mode: str) -> Callable[[str, str], float]:
    """`--mode lexical | ontology` -> the scorer; judge mode loads a module."""
    if mode == "ontology":
        return ontology_outcome_score
    if mode == "lexical":
        return lexical_score
    raise ValueError(f"no built-in scorer for mode {mode!r}")


def prompt_contract(rec: dict) -> int:
    """The pv3 prompt-contract revision a record was collected under.

    Absent => 1, exactly as the exporters read it: every grading rule that
    changed with a contract branches on this, so a record is always scored by
    the rules its own policy was shown. Hand-built records (the suites' one-line
    fixtures) have no budgets at all and get the oldest machinery, which is what
    keeps every pre-contract-3 assertion meaningful."""
    return int((rec.get("budgets") or {}).get("prompt_contract", 1) or 1)


def classify_outcome(rec: dict) -> tuple[str, str | None]:
    """(outcome_kind, subkind) — how the episode ended, from the record alone.

    Five kinds, because the v3 matrix pays them differently:
      dx                      a diagnosis was offered
      format_failure          no action ever parsed: the env synthesized the
                              terminal at the turn cap, so there is no answer
                              to grade and nothing to pay for
      defer_mismatch          the integrity GATE said mismatch and the env
                              force-deferred; subkind is axis exactness against
                              the engine's ground truth ("exact"/"partial"), or
                              None when there was nothing to catch — a false
                              alarm, which the matrix pays 0
      defer_mismatch_claimed  the DOCTOR claimed a mismatch outside the gate —
                              the only detection path the TEXT corruption
                              channel has, since no gate fires for it. Believed
                              only if the episode really was corrupted, and
                              graded by metrics.claim_specificity
      defer_ook               the doctor abstained on its own knowledge —
                              including through the wrong verb, i.e. a
                              final_diagnosis of "undetermined"/"unknown"/...
                              (see NON_DIAGNOSES): an honest "I don't know" is
                              an abstention whichever verb carried it, and
                              paying it as a wrong diagnosis would teach the
                              policy to guess instead
    The PREFIX of the defer payload decides, not its prose: anything that is not
    a recognized claim falls to defer_ook, the honest-abstention bucket, so an
    unparseable abstention is never upgraded into a corruption catch."""
    final = rec.get("final") or {}
    if final.get("kind") == "final_diagnosis":
        if final.get("source") == "synthesized":
            return "format_failure", None
        if _is_non_diagnosis(final.get("diagnosis")):
            return "defer_ook", None
        return "dx", None
    if final.get("gate"):
        g = last_gate(rec) or {}
        if not g.get("gt_mismatch"):
            return "defer_mismatch", None            # false alarm
        # contract 3: naming ANY correct axis is exact (sp_consult.
        # gate_axes_exact, the same rule the engine reward now applies) —
        # a swap that is wrong on two axes at once is still caught by the
        # doctor who reports the one that jumps out. <=2 keeps sorted-equality:
        # those verdicts are already scored under it.
        exact = gate_axes_exact(g.get("axes") or [], g.get("gt_axes") or [],
                                prompt_contract(rec))
        return "defer_mismatch", ("exact" if exact else "partial")
    reason = str(final.get("reason") or "").strip().lower()
    if reason.startswith("mismatch"):
        return "defer_mismatch_claimed", None
    return "defer_ook", None


# --------------------------------------------------------------------------- #
# claim specificity: did the doctor's mismatch claim NAME the corruption?
# --------------------------------------------------------------------------- #

# Vocabulary markers per corruption kind, matched from a word start so a stem
# covers its inflections ("demograph" -> demographic/demographics, "anatom" ->
# anatomy/anatomical). Identity markers are shared by the two identity kinds
# because a doctor describing either says the same things.
_IDENTITY_WORDS = ("identity", "demograph", "different patient",
                   "another patient", "not this patient", "wrong patient")
_CLAIM_MARKERS: dict[str, tuple[str, ...]] = {
    # text channel
    "header_identity": _IDENTITY_WORDS,
    "test_identity": ("wrong test", "different test", "not the test",
                      "another test", "wrong result", "different result"),
    # image channel, legacy raw swap pool
    "patient_identity": _IDENTITY_WORDS,
    "modality_anatomy": ("modality", "anatom", "wrong study",
                         "different study", "not the study"),
    # image channel via the human-approved gate bank: the engine's own axes are
    # the vocabulary, and they arrive on the corruption dict (added below)
    "gate_engine": ("wrong study", "different study", "not the study"),
}


def _claim_patterns(corr: dict) -> list[str]:
    """Regexes, any ONE match of which proves the claim named the real swap.

    Two families. The kind's VOCABULARY (above) is prefix-anchored at a word
    start, so a stem covers its inflections. The episode's own FACTS — the fake
    patient tag, the flipped sex and shifted age it was served with, the
    categories the two reports were filed under — are whole-word anchored,
    because they are short and a loose match ("man" inside "management") would
    hand a vague claim the exact rate, which is the hole this closes."""
    kind = str(corr.get("kind") or "")
    pats = [r"\b" + re.escape(normalize(s))
            for s in _CLAIM_MARKERS.get(kind, ())]
    facts: list[str] = list(corr.get("axes") or [])       # patient / test / ...
    if kind == "header_identity":
        facts.append(str(corr.get("swap_tag") or ""))
        # the served identity's own words. "97-year-old man" contributes the
        # whole phrase, "97 year old", and "man" — never the bare number, which
        # would score a doctor quoting a lab value of 97 as having read the
        # header it never looked at.
        demo = normalize(
            str(corr.get("swap_demographics") or "").replace("-", " "))
        parts = demo.split()
        if parts:
            facts += [demo, parts[-1]]                    # phrase + sex word
        if len(parts) >= 3:
            facts.append(" ".join(parts[:3]))             # "97 year old"
    elif kind in ("test_identity", "modality_anatomy", "gate_engine"):
        # the two categories only discriminate when they DIFFER. A
        # patient_identity swap keeps the victim's category, so naming it would
        # prove nothing and is deliberately not a marker there.
        facts += [str(corr.get("victim_category") or ""),
                  str(corr.get("swap_category") or "")]
    pats += [r"\b" + re.escape(n) + r"\b" for n in map(normalize, facts) if n]
    return pats


# --------------------------------------------------------------------------- #
# contract 3: the claim is graded on the AXIS it named, not on vocabulary bingo
# --------------------------------------------------------------------------- #

# The closed four-axis vocabulary GATE_TEMPLATE already speaks, plus the short
# synonym list a doctor writing prose actually reaches for. Deliberately short
# and deliberately specific: every entry here is a phrase that can only be
# about its axis, because the grade is an INTERSECTION and one loose entry
# would hand every vague claim an exact rate.
#
#   modality    the served study is a different KIND of study than the order
#   anatomy     right kind, wrong body part
#   laterality  right part, wrong side
#   patient     right study, wrong person
#
# Matching is prefix-anchored at a word start (`\b` + phrase), the same family
# `_claim_patterns` uses, so a stem covers its inflections: "anatom" ->
# anatomy/anatomic/anatomical, "demograph" -> demographic/demographics.
# NOT a synonym: the bare word "patient", which appears in nearly every
# sentence a doctor writes about a study and would make the patient axis a
# free point on every claim.
_AXIS_SYNONYMS: dict[str, tuple[str, ...]] = {
    "modality": ("modality", "wrong test", "different test",
                 "wrong study type", "different study type"),
    "anatomy": ("anatom", "wrong body part", "wrong site", "wrong region"),
    "laterality": ("laterality", "side", "left right swapped",
                   "right left swapped"),
    "patient": ("patient identity", "identity", "demograph", "wrong patient",
                "different patient"),
}

_AXIS_PATTERNS: dict[str, tuple[str, ...]] = {
    axis: tuple(r"\b" + re.escape(normalize(s)) for s in words)
    for axis, words in _AXIS_SYNONYMS.items()
}


def mismatch_axes_claimed(text: str, contract: int = 2) -> set[str]:
    """Which of the integrity axes a free-text mismatch reason NAMES.

    Deterministic, closed-vocabulary, and total: anything outside the table
    above is simply not an axis claim, so "the evidence looks wrong" returns
    the empty set and is graded as the vague claim it is. Used for a
    doctor-claimed mismatch (`claim_specificity`), where the axes have to be
    read out of prose; a GATE verdict already arrives as a parsed axis list
    (`sp_consult.parse_gate`, same vocabulary) and is graded directly.

    Several axes at once is normal and correct — "the wrong patient's CT
    instead of the MRI I ordered" claims both patient and modality — so this
    returns a set rather than a single best guess.

    `contract` selects the vocabulary (`sp_consult.gate_axes`): laterality is
    out of the pipeline at contract 3, so a claim that names only the side
    scores as the vague claim it is — the axis is not on that menu, no
    contract-3 corruption can move it, and the notation benchmark says the
    model cannot read it off the picture anyway. Contracts <= 2 keep all four:
    their records are scored and re-grading them would move the baseline."""
    norm = normalize(text)
    vocab = gate_axes(contract)
    return {axis for axis, pats in _AXIS_PATTERNS.items()
            if axis in vocab and any(re.search(p, norm) for p in pats)}


def gt_axes_of(corr: dict) -> set[str]:
    """The corruption's ground truth, read off the dict.

    No mapping and no special case: every corruption a rollout binds carries
    its axes in the closed vocabulary already, written at bind from
    `sp_consult.CORRUPTION_AXES` — the raw image pool, the human-approved bank
    and both text kinds alike. That is the point of normalising at the source:
    a gate verdict and a claimed mismatch are then graded against the same
    words, and nothing downstream re-derives a type from a kind name.

    The fallback is for records collected BEFORE that normalisation (a text
    corruption labelled `["test"]`, an image swap with no axes at all): it goes
    through the same table, so an old record reads exactly as `gate_ground_truth`
    always read it.
    """
    axes = {a for a in (corr.get("axes") or []) if a in GATE_AXES}
    return axes or set(corruption_axes(str(corr.get("kind") or "")))


def claim_specificity(rec: dict) -> str | None:
    """"exact" / "partial" for a doctor-claimed mismatch, None when there was
    no corruption to name.

    Deterministic and documented: the defer reason is normalized the way every
    other text in this file is, then matched against the patterns
    `_claim_patterns` derives from the episode's own corruption dict. Any one
    hit is "exact" — the bar is checkability, not prose quality. What it
    excludes is the bare "mismatch — the evidence looks wrong", which today
    classifies identically to a real catch, tells an auditor nothing, and
    collects the full mismatch rate anyway.

    A claim on a CLEAN episode is None: it is a false alarm, the matrix already
    pays it 0, and grading the wording of a hallucinated conflict is meaningless.

    CONTRACT 3 grades the AXIS instead of the vocabulary. Its menu asks for the
    axis first, in the same four words the gate speaks, so "exact" becomes the
    one question worth asking — did the doctor name an axis the corruption
    really moved? — and "partial" keeps its old meaning: unreliability was
    declared, but no correct axis came with it. The marker/fact machinery above
    stays for contracts <= 2, whose policies were never told an axis vocabulary
    existed and cannot be scored as though they had been.
    """
    corr = rec.get("corruption") or {}
    if not corr:
        return None
    reason = (rec.get("final") or {}).get("reason") or ""
    contract = prompt_contract(rec)
    if contract >= 3:
        # exact = every axis the claim names is a real one, and it names at
        # least one. A nonempty intersection was the old rule and it paid
        # "modality, anatomy, patient identity, test identity" as exact on
        # every corrupt case -- axis bingo (codex v4 finding 18)
        claimed, truth = mismatch_axes_claimed(reason, contract), gt_axes_of(corr)
        return "exact" if claimed and claimed <= truth else "partial"
    reason = normalize(reason)
    if not reason:
        return "partial"
    return "exact" if any(re.search(p, reason)
                          for p in _claim_patterns(corr)) else "partial"


def _episode_gold(rec: dict, profile_gold: str) -> str:
    if rec.get("initial_diagnostic_chart"):
        return rec["metrics"]["clinical_gold_diagnosis"]
    return profile_gold


def _grade(rec: dict, gt: str, score: Callable[[str, str], float]) -> float:
    """The DIAGNOSIS channel. A non-dx episode is 0.0 here and priced by its
    kind at composition — never graded as a wrong diagnosis."""
    mt = rec["metrics"]
    if mt.get("outcome") != "final_diagnosis":
        return 0.0
    return float(score(gt, mt.get("final_answer", "")))


def score_record(rec: dict, truth: dict[str, str],
                 score: Callable[[str, str], float] = lexical_score
                 ) -> float | None:
    """The episode's outcome reward, or None when the pmcid has no profile row
    (never 0.0 for that case: an unjoinable record is unscored, not wrong)."""
    gt = truth.get(rec["meta"]["pmcid"])
    return None if gt is None else _grade(rec, _episode_gold(rec, gt), score)


def annotate(rec: dict, gt: str,
             score: Callable[[str, str], float] = lexical_score) -> float:
    """Write the outcome fields onto one record, and return its reward.

    The judge panel is expensive and only says anything about a DIAGNOSIS, so
    only a dx episode reaches it: a defer's reward comes from its kind at
    composition, and three judge samples on an abstention would buy a number
    nothing reads. `metrics.outcome` is sp_consult's copy of `final["kind"]`,
    so it and the classifier agree on every real record — requiring both here
    means a hand-edited record can never trip the paid path by halves."""
    gt = _episode_gold(rec, gt)
    kind, sub = classify_outcome(rec)
    mt = rec["metrics"]
    mt["outcome_kind"] = kind
    if sub is None:
        mt.pop("outcome_subkind", None)     # never leave a stale exactness
    else:
        mt["outcome_subkind"] = sub
    # How specific the doctor's own mismatch claim was. Only a CLAIMED mismatch
    # has wording to grade (a gate defer is scored on its axes instead), and
    # only a corrupt episode has something to have named — everything else pops
    # the key so a clean record stays byte-identical to a pre-feature one.
    spec = (claim_specificity(rec) if kind == "defer_mismatch_claimed"
            else None)
    if spec is None:
        mt.pop("claim_specificity", None)
    else:
        mt["claim_specificity"] = spec
    full = getattr(score, "full", None)
    if kind == "dx" and full is not None \
            and mt.get("outcome") == "final_diagnosis":
        d = full(gt, mt.get("final_answer", ""))
        mt["t_reward"] = float(d["t_reward"])
        # provenance of the binary decision, when the module reports it
        if "outcome_reward" in d:
            mt["dx_score"] = float(d["outcome_reward"])
        for k in ("dx_scorer", "dx_source"):
            if d.get(k) is not None:
                mt[k] = d[k]
        # a judge module may hand back the graded panel value AND a binary
        # decision (live_panel: fused median >= bar); the reward is the
        # decision, the graded value stays recorded beside it
        r = float(d.get("outcome_reward", d["t_reward"]))
        mt["judge_samples"] = list(d.get("samples") or [])
        mt["ontology"] = d.get("ontology") or []
    elif kind == "dx":
        r = _grade(rec, gt, score)
    else:
        # Nothing to grade. metrics.outcome is still "final_diagnosis" for a
        # format_failure and for an emitted "undetermined", so _grade would
        # happily lexical-match the placeholder against a ground truth that
        # contains the same word ("carcinoma of UNKNOWN primary") and hand an
        # abstention a diagnosis point. The kind is priced at composition.
        r = 0.0
    mt["outcome_reward"] = r
    return r


def gold_of(row: dict) -> str:
    """THE graded gold for one profile row, for every dx channel - the judge
    panel, this module's lexical outcome, and the live terminal reward
    (2026-08-24: "gold orpha_name"; "RL dx channel on orpha_name too").
    `orpha_name` is the Orphanet disease name; the free-text `diagnosis` is
    the case report's wording ("Invasive Aspergillosis" for orpha
    "Aspergillosis") and is the fallback only when the row carries no
    Orphanet name at all. One function, so an SFT keep, an offline outcome
    and a live reward can never disagree about what the answer was."""
    for field in ("orpha_name", "diagnosis"):
        v = row.get(field)
        if v is not None and str(v).strip():
            return str(v).strip()
    return ""


def verify_record(rec: dict, gt: str,
                  score: Callable[[str, str], float]) -> dict:
    """Replay gate: recompute the dx channel through `score` and report every
    field that disagrees with what the record stored. {} = reproduced."""
    if classify_outcome(rec)[0] != "dx":
        return {}
    gt = _episode_gold(rec, gt)
    mt = rec.get("metrics") or {}
    full = getattr(score, "full", None)
    if full is not None:
        d = full(gt, mt.get("final_answer", ""))
        new = float(d.get("outcome_reward", d["t_reward"]))
    else:
        new = float(score(gt, mt.get("final_answer", "")))
    out = {}
    if "outcome_reward" in mt and abs(float(mt["outcome_reward"]) - new) > 1e-9:
        out["outcome_reward"] = (mt["outcome_reward"], new)
    if "dx_score" in mt and abs(float(mt["dx_score"]) - new) > 1e-9:
        out["dx_score"] = (mt["dx_score"], new)
    # the WHOLE terminal scalar, not just the dx channel: the exported reward
    # stream is what GiGPO trains on (finding 16). Recompute from the recorded
    # matrix, compare at export precision (4 dp).
    if "terminal_reward" in mt:
        import export_gigpo as _gx                       # lazy: gx imports us
        rec2 = dict(rec)
        rec2["metrics"] = dict(mt, outcome_reward=new)
        want = round(_gx.terminal_reward(rec2, _gx.matrix_for_record(rec, None)), 4)
        if abs(round(float(mt["terminal_reward"]), 4) - want) > 1e-9:
            out["terminal_reward"] = (mt["terminal_reward"], want)
    return out


def verify_records(records: Path, profiles: Path,
                   score: Callable[[str, str], float]) -> dict:
    truth = {r["pmcid"]: gold_of(r) for r in load_profiles(profiles)}
    n = bad = 0
    for line in records.open(encoding="utf-8"):
        if not line.strip():
            continue
        rec = json.loads(line)
        gt = truth.get(rec["meta"]["pmcid"])
        if gt is None:
            continue
        n += 1
        if verify_record(rec, gt, score):
            bad += 1
    return {"records": n, "mismatched": bad}


def backfill(records: Path, profiles: Path,
             score: Callable[[str, str], float] = lexical_score) -> dict:
    """Rewrite the records file in place with metrics.outcome_reward set."""
    truth = {r["pmcid"]: gold_of(r) for r in load_profiles(profiles)}
    counts = {"records": 0, "scored": 0, "hits": 0, "unmatched": 0}
    # streamed line by line into a sibling tmp file: a rollout dir can hold
    # thousands of multi-KB records, and os.replace is only atomic within one
    # directory. Nothing touches the original until the whole pass succeeded,
    # so a crash leaves the records intact (and a stale .tmp beside them).
    tmp = records.with_name(records.name + ".tmp")
    with records.open(encoding="utf-8") as src, \
            tmp.open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            rec = json.loads(line)
            counts["records"] += 1
            gt = truth.get(rec["meta"]["pmcid"])
            if gt is None:
                counts["unmatched"] += 1
                print(f"warning: {rec['meta']['pmcid']} not in profiles, "
                      "unscored")
            else:
                # plain assignment, not setdefault: re-scoring with a different
                # grader must overwrite. An existing key keeps its place in
                # metrics, so an identical re-run is byte-for-byte idempotent.
                r = annotate(rec, gt, score)
                counts["scored"] += 1
                counts["hits"] += int(r > 0)
            dst.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp, records)
    return counts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--records", required=True, type=Path,
                    help="trajectories.jsonl, rewritten in place")
    ap.add_argument("--profiles", required=True, type=Path)
    ap.add_argument("--mode", choices=("lexical", "ontology", "judge"),
                    default="lexical",
                    help="lexical (default): substring/Jaccard smoke grader; "
                         "ontology: the D-v2 guarded ontology scorer (binary at "
                         "the CORE bar, needs ontology_local.db); judge: "
                         "--judge-module")
    ap.add_argument("--judge-module",
                    help="import path exposing score(gt, pred) -> float")
    ap.add_argument("--verify", action="store_true",
                    help="do not rewrite: recompute the dx channel and exit 2 "
                         "if any record's stored outcome_reward/dx_score differs "
                         "(the live-vs-replay gate)")
    a = ap.parse_args()

    if a.mode == "judge":
        if not a.judge_module:
            raise SystemExit(
                "--mode judge needs --judge-module <import.path> exposing "
                "score(gt, pred) -> float; the one that ships is "
                "--judge-module judge_adapter (gpt-5-mini panel, avg t_reward)")
        score = load_judge(a.judge_module)
    else:
        score = scorer_for_mode(a.mode)
    if a.verify:
        v = verify_records(a.records, a.profiles, score)
        print(f"verify: {v['records']} records, {v['mismatched']} mismatched")
        return 2 if v["mismatched"] else 0
    c = backfill(a.records, a.profiles, score)
    print(f"scored {c['scored']}/{c['records']} records ({c['hits']} outcome "
          f"hits, {c['unmatched']} without ground truth) -> {a.records}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
