"""
Fuse the deterministic ontology verdict into the LLM judges' scores, and pull
out every record where the two disagree.

Two independent things score the same (predicted, gold) pair:

  the judges   `diagnostic_eval_accuracy.py` -- three LLMs read both strings,
               pair up the conditions and grade each pairing full / core /
               partial. Semantic, expensive, and demonstrably variable: on the
               100-case grid the judge choice moves a score by ~0.07.
  the ontology `ontology_check.py` -- MedGen/UMLS + MONDO + ORDO reduced to one
               of FULL / CORE / PARTIAL / NONE / UNKNOWN by fixed rules.
               Deterministic, free, and silent on anything the three sources
               do not map (~half of real pairs come back UNKNOWN).

Neither is the truth. The ontology is right about *hierarchy* -- if MONDO says
the predicted disease is a subtype of the gold one, it is, and a judge that
scored that pair 0 was wrong. The judges are right about everything the
ontologies cannot see: sentence-length diagnoses, qualifiers, abbreviations,
and every term with no ontology mapping at all.

So the fusion is one-directional and deliberately timid:

  FLOOR, NEVER CEILING. The ontology can only raise a match level, never lower
  one. A judge full with an ontology NONE stays full -- "these three sources
  found no relation" is not evidence that a clinician-grade judge is wrong,
  it is usually evidence the pair was not mapped well. The disagreement is
  recorded (see none_conflict) rather than acted on.

  FULL IS NOT TRUSTED AT FACE VALUE. A single-source equivalence is UMLS
  synonym lumping -- C0263390 carries "Scleromyxedema", "lichen myxedematosus"
  and "papular mucinosis" as one concept -- so FULL/low floors at CORE and only
  a corroborated FULL/high floors at full. That is the whole reason
  ontology_floor exists instead of a straight WEIGHT lookup.

  ONLY SAME-DISEASE CLAIMS PAY. FULL and CORE assert that the two terms name
  the same disease (exactly, or one under the other). PARTIAL asserts only that
  they are SIBLINGS -- Cystic Fibrosis and Pulmonary agenesis share a parent --
  which is not what the judges' PARTIAL means and is not evidence of anything
  the prediction got right, so it moves no score. It stays a reportable
  disagreement; it is simply not paid for.

  UNKNOWN IS NOT A ZERO. No mapping means no opinion: the judges' numbers pass
  through byte-identical, and the record is not counted as a disagreement.

  A BLANK IS NOT A JUDGMENT. The results JSON manufactures an all-zero
  `_unreachable_detail` for every (record, judge) slot no judge answered. Those
  are never floored or injected into -- a fabricated 0.85 for an unjudged
  record is indistinguishable from a real one, which is the worst failure this
  module could have.

Scoring arithmetic is never reimplemented here. A fused detail is produced by
handing the raised match levels back to `score_judge_result`, the same function
that produced the original -- so every metric in a fused dict (t_reward, both
Jaccards, dice, the accuracies, the soft counts) stays internally consistent
with METRICS.md, and a fused record and an unfused one are directly comparable.

What the fusion adds to each detail dict:

  verdict_source  "judges" when nothing changed, "ontology_floor" when the
                  floor raised a level or injected a match.
  ontology        the verdict dict that was applied (or None), by reference.
  prefusion       the judge's own t_reward and level counts, kept because the
                  disagreement report has to show what the judges actually
                  said -- after fusion every judge looks like it agreed.

Then `build_disagreements` turns fused rows into judge_disagreement.json: the
audit queue, hard cases first. A "hard" disagreement is the shape that changes
a conclusion -- the ontology is sure and the judges saw nothing, or the judges
are sure and the ontology found no relation -- and is worth a human's time; a
"soft" one is a graded gap worth a skim.

Pure logic: no network, no API keys, no files. Import it and call it.
"""

from __future__ import annotations

import statistics

from diagnostic_eval_accuracy import score_judge_result
from ontology_check import WEIGHT

# The judge rubric's three match levels, ordered. A floor may only move a level
# up this ladder; "partial" is the bottom because an unmatched condition is not
# a level at all, it is an absence (see the injection path in fuse_detail).
ONTOLOGY_LEVEL_ORDER = {"full": 3, "core": 2, "partial": 1}

# How far the judges' median t_reward and the ontology's implied weight have to
# sit apart before the pair is worth a human's attention. 0.35 clears the
# adjacent-level gaps that are just rubric granularity (full 1.0 vs core 0.85,
# core 0.85 vs partial 0.50) and catches the ones that cross the rubric.
DISAGREEMENT_GAP = 0.35

# "The ontology is sure": FULL (1.0) or CORE (0.85), not PARTIAL.
SURE_ONTOLOGY_WEIGHT = 0.85

# "The judges saw nothing": below a single partial match on a 1-vs-1 pair.
UNSURE_JUDGE_T = 0.50

# "The judges are sure": at or above a single core match on a 1-vs-1 pair.
SURE_JUDGE_T = 0.85

# The panel this eval is designed around: gpt-4o, claude-sonnet-5, Baichuan-M2.
# A record judged by fewer than this was fused mid-run, while a judge was still
# processing, and its median is a thinner statistic than the report implies.
FULL_PANEL_JUDGES = 3


# ---------------------------------------------------------------------------
# The floor
# ---------------------------------------------------------------------------


def ontology_floor(verdict: dict | None) -> str | None:
    """An ontology_check verdict -> the lowest match level it justifies.

        FULL + high confidence      -> "full"   corroborated equivalence
        FULL + any other            -> "core"   one source's equivalence claim
                                                is UMLS lumping until a second
                                                source agrees -- trust it only
                                                as far as "right core disease"
        CORE                        -> "core"   a hierarchy relation exists
        PARTIAL / NONE / UNKNOWN    -> None     no floor at all

    PARTIAL buys nothing, and that is a deliberate reversal of the original
    spec. `ontology_check` returns PARTIAL when >=2 sources call the two terms
    SIBLINGS -- they hang off a common parent. The judge rubric's PARTIAL is a
    different claim entirely: "the prediction correctly identifies a meaningful
    component of the ground-truth diagnosis". Sharing an ontology parent is not
    a component relation, it is a different disease of the same family, so a
    PARTIAL floor pays 0.50 for predictions that are simply wrong. Measured on
    the live join: 267 records went from a judge-panel median of exactly 0.0 to
    0.50 or 0.85 -- `Cystic Fibrosis` vs `Pulmonary agenesis`, `Mucormycosis`
    vs `Aspergillosis`, `Takayasu arteritis` vs `Polyarteritis Nodosa`. The
    floor now only fires where the ontology makes a same-disease claim
    (equivalence, or a hierarchy edge), which is the only thing it is better at
    than the judges.

    A PARTIAL verdict is still an opinion, and still decisive: it keeps its
    0.50 weight in `classify_disagreement`, so ontology-PARTIAL against judges
    at 0.0 is still a reported soft disagreement. It just does not move a
    score.

    NONE and UNKNOWN also return None, for different reasons: UNKNOWN means the
    sources could not map the terms, NONE means they mapped and found no
    relation. Neither is grounds for lowering a judge, and this function only
    ever produces a floor, so both are simply "no opinion" here. The NONE case
    is picked up separately as an audit flag (see fuse_case's none_conflict).
    """
    if not verdict:
        return None
    name = str(verdict.get("verdict") or "").upper()
    if name == "FULL":
        return "full" if str(verdict.get("confidence") or "").lower() == "high" else "core"
    if name == "CORE":
        return "core"
    return None


# ---------------------------------------------------------------------------
# Fusing one judge's detail dict
# ---------------------------------------------------------------------------


def _match_levels(detail: dict) -> list[str]:
    """The graded match levels behind a detail dict, as a flat list.

    `score_judge_result` keeps them as full_count / core_count / partial_count,
    which is all the arithmetic ever needs -- the levels are interchangeable
    within a level, so a multiset is a faithful representation. Those counts
    are authoritative when present; a raw judge reply
    ({gt_count, pred_count, matches}) that was never scored is read from its
    `matches` list instead, so both shapes fuse identically."""
    if any(k in detail for k in ("full_count", "core_count", "partial_count")):
        return (["full"] * int(detail.get("full_count") or 0)
                + ["core"] * int(detail.get("core_count") or 0)
                + ["partial"] * int(detail.get("partial_count") or 0))
    matches = detail.get("matches")
    if not isinstance(matches, list):
        return []
    levels = [str((m or {}).get("level", "")).lower() for m in matches]
    # A level outside the rubric contributes to none of the scorer's counts, so
    # it is dropped here too rather than silently becoming a match.
    return [lv for lv in levels if lv in ONTOLOGY_LEVEL_ORDER]


def _is_blank(detail: dict, levels: list[str], gt: int, pred: int) -> bool:
    """Is this detail a judgment that found nothing, or no judgment at all?

    The two look identical in the counts and must not be treated alike.
    `_unreachable_detail` (diagnostic_eval_accuracy.py) manufactures an
    all-zero detail marked `scored_from: "unreachable"` for every
    (record, judge) slot no judge answered -- `write_results_json` fills the
    results file with them. Injecting a floor match into one of those invents a
    0.85 for a record nobody judged, which is worse than a missing number
    because it is indistinguishable from a real one.

    A judgment that genuinely found no match still counts conditions on at
    least one side, so the zero-vs-zero shape is the discriminator when the
    marker has been stripped."""
    return (str(detail.get("scored_from") or "").lower() == "unreachable"
            or (not levels and gt == 0 and pred == 0))


def _score(levels: list[str], gt: int, pred: int, detail: dict,
           reward_min: float, reward_max: float) -> dict:
    """Levels -> a full detail dict, through the eval's own scorer.

    The match weights come from the detail being fused, not from this module's
    defaults: rescoring a record under different weights than it was scored
    with would make the fused and unfused numbers incomparable."""
    return score_judge_result(
        {"gt_count": gt, "pred_count": pred,
         "matches": [{"level": lv} for lv in levels]},
        reward_min, reward_max,
        core_weight=float(detail.get("core_weight", 0.85)),
        partial_weight=float(detail.get("partial_weight", 0.50)),
        return_details=True,
    )


def _raise_matches(matches: list, floor: str, injected: bool) -> list:
    """Rewrite a `matches` list to the floor, for the callers that carry one.

    Provenance only -- the arithmetic runs off the counts. New dicts
    throughout: the input is never mutated."""
    rank = ONTOLOGY_LEVEL_ORDER[floor]
    out = []
    for m in matches:
        m = dict(m or {})
        if ONTOLOGY_LEVEL_ORDER.get(str(m.get("level", "")).lower(), 0) < rank:
            m["level"] = floor
            m["raised_by"] = "ontology_floor"
        out.append(m)
    if injected:
        out.append({"level": floor, "raised_by": "ontology_floor",
                    "injected": True})
    return out


def fuse_detail(judge_detail: dict, verdict: dict | None, *,
                reward_min: float = 0.0, reward_max: float = 1.0) -> dict:
    """One judge's detail dict + one ontology verdict -> a NEW detail dict.

    Three things can happen:

      1. the floor is None (verdict None, PARTIAL, NONE or UNKNOWN), or the
         detail is a blank rather than a judgment (see `_is_blank`), or every
         judged match already sits at or above the floor -- the input's metrics
         pass through untouched and `verdict_source` is "judges";
      2. a judged match sits below the floor -- it is raised, and every metric
         is recomputed by `score_judge_result` from the raised levels;
      3. the judge read the pair and found NO match while the floor is not
         None -- one match at the floor level is injected, with the original
         gt_count/pred_count floored at 1 each (a match needs one condition on
         each side to be scoreable).

    Never a downgrade, in any of the three: a judge full against an ontology
    NONE keeps its 1.0. The input dict is never mutated, and in case 1 the
    output carries its metrics byte-identically -- important because
    `_unreachable_detail`'s hand-written zeros are NOT what the scorer would
    produce for its zero counts, and must survive a no-op fusion unchanged.

    Every key of the input that the recompute does not overwrite (`scored_from`
    above all) is carried through. `ontology` holds the verdict dict itself, by
    reference and uncopied -- at three judges over ~75k records, copying the
    per-source evidence would cost more memory than the fusion.
    """
    floor = ontology_floor(verdict)
    levels = _match_levels(judge_detail)
    gt = int(judge_detail.get("gt_count") or 0)
    pred = int(judge_detail.get("pred_count") or 0)

    # The pre-fusion view. Already-scored details are used as they are; a raw
    # judge reply is scored here so that both shapes fuse to the same schema.
    base = judge_detail
    if "t_reward" not in judge_detail:
        base = dict(judge_detail)
        base.update(_score(levels, gt, pred, judge_detail, reward_min, reward_max))

    fused_levels, injected = levels, False
    if floor is not None and not _is_blank(judge_detail, levels, gt, pred):
        rank = ONTOLOGY_LEVEL_ORDER[floor]
        fused_levels = [lv if ONTOLOGY_LEVEL_ORDER.get(lv, 0) >= rank else floor
                        for lv in levels]
        if not levels:
            fused_levels, injected = [floor], True
            gt, pred = max(1, gt), max(1, pred)

    changed = injected or fused_levels != levels

    out = dict(base)
    if changed:
        out.update(_score(fused_levels, gt, pred, judge_detail,
                          reward_min, reward_max))
        if isinstance(judge_detail.get("matches"), list):
            out["matches"] = _raise_matches(judge_detail["matches"], floor, injected)

    out["verdict_source"] = "ontology_floor" if changed else "judges"
    out["ontology"] = verdict
    # What the judge said on its own, kept so the disagreement report can show
    # it: after fusion the fused counts agree with the ontology by
    # construction, which is exactly the thing an auditor must not be shown.
    out["prefusion"] = {
        "t_reward": float(base.get("t_reward") or 0.0),
        "full_count": levels.count("full"),
        "core_count": levels.count("core"),
        "partial_count": levels.count("partial"),
        "matched_count": len(levels),
        "gt_count": int(base.get("gt_count") or 0),
        "pred_count": int(base.get("pred_count") or 0),
    }
    return out


# ---------------------------------------------------------------------------
# Fusing one (pred, gold) pair across the judge panel
# ---------------------------------------------------------------------------


def _prefusion_t(fused: dict) -> float:
    """A fused detail's pre-floor t_reward, tolerating a hand-built one."""
    pre = fused.get("prefusion")
    if isinstance(pre, dict) and pre.get("t_reward") is not None:
        return float(pre["t_reward"])
    return float(fused.get("t_reward") or 0.0)


def fuse_case(judge_details: dict[str, dict], verdict: dict | None, *,
              reward_min: float = 0.0, reward_max: float = 1.0) -> dict:
    """Fuse every judge's detail for one pair, then aggregate to one number.

    The panel statistic is `statistics.median`, so an EVEN panel takes the mean
    of the middle two values. That is not a detail: on a four-judge panel a
    judge that is low but not lowest sits in the middle pair and drags the
    median down, where on three judges it would be outvoted. A panel of four
    with one habitually-generous or habitually-harsh judge therefore behaves
    differently from the same three without it, in both directions -- which is
    exactly what the two panel variants exist to measure.

    The panel statistic is the MEDIAN t_reward, not the mean
    `aggregate_case_scores` takes. Both are defensible; the median is used here
    because this number is the input to the disagreement classifier, and a
    single judge that failed to parse a reply (scored 0) should not be able to
    drag a 3-judge panel below the "judges saw nothing" bar on its own and
    manufacture a hard disagreement. Use `aggregate_case_scores` for reporting
    the panel's score; use this for deciding what a human should look at.

    Both medians are returned: the pre-fusion one is the judges' unaided
    opinion (what the classifier compares against the ontology) and the fused
    one is the score after the floor.

    `none_conflict` marks the pair the fusion deliberately does NOT act on: the
    ontology mapped both terms and found no relation between them, while the
    judges were confident. One of the two is wrong and the module cannot tell
    which, so nothing is rescored -- the pair is flagged for audit only.

    `n_judges` and `judges_present` record how deep the panel actually was.
    A median over one judge and a median over three are different statistics --
    "the judges saw nothing" means something quite different when there is one
    of them -- and a join run while a judge is still processing produces a
    payload otherwise shaped exactly like a complete one. Nothing here refuses
    a thin panel; it just becomes impossible to quote one as three.
    """
    if not judge_details:
        raise ValueError("fuse_case needs at least one judge detail")

    fused = {name: fuse_detail(detail, verdict, reward_min=reward_min,
                               reward_max=reward_max)
             for name, detail in judge_details.items()}

    prefusion = statistics.median([_prefusion_t(f) for f in fused.values()])
    median = statistics.median([float(f["t_reward"]) for f in fused.values()])
    source = ("ontology_floor"
              if any(f["verdict_source"] == "ontology_floor" for f in fused.values())
              else "judges")
    none_conflict = (verdict is not None
                     and str(verdict.get("verdict") or "").upper() == "NONE"
                     and prefusion >= SURE_JUDGE_T)

    return {"judges": fused,
            "median_t_reward": median,
            "median_t_reward_prefusion": prefusion,
            "verdict_source": source,
            "none_conflict": bool(none_conflict),
            "n_judges": len(fused),
            "judges_present": sorted(fused)}


# ---------------------------------------------------------------------------
# Judges vs ontology: who disagrees, and how badly
# ---------------------------------------------------------------------------


def classify_disagreement(median_t_prefusion: float,
                          verdict: dict | None) -> str | None:
    """Compare the judges' unaided median against the ontology's weight.

        None    no decisive verdict (None / UNKNOWN -- WEIGHT is None), or the
                two sit within DISAGREEMENT_GAP of each other
        "hard"  the two point at opposite conclusions:
                  * ontology FULL or CORE while the judges saw essentially
                    nothing (median below a single partial match), or
                  * ontology NONE while the judges were confident
                These are the rows that change a headline number.
        "soft"  any other gap of at least DISAGREEMENT_GAP -- a graded
                disagreement about how good a match is, not whether one exists

    The comparison is against WEIGHT from ontology_check, the same table that
    sets `implied_weight` on the verdict, so a verdict's weight and its
    disagreement classification can never drift apart.
    """
    if not verdict:
        return None
    weight = WEIGHT.get(str(verdict.get("verdict") or "").upper())
    if weight is None:            # UNKNOWN, or a verdict string we do not know
        return None

    median = float(median_t_prefusion)
    if abs(median - weight) < DISAGREEMENT_GAP:
        return None
    if (weight >= SURE_ONTOLOGY_WEIGHT and median < UNSURE_JUDGE_T) or \
            (weight == 0.0 and median >= SURE_JUDGE_T):
        return "hard"
    return "soft"


def _level_summary(fused_detail: dict) -> str:
    """What a judge actually graded, in one phrase: "1 core + 2 partial".

    Read from the pre-fusion counts -- the fused ones agree with the ontology
    by construction and would make every judge in the report look like it had
    agreed all along."""
    counts = fused_detail.get("prefusion") or fused_detail
    parts = [f"{int(counts.get(lv + '_count') or 0)} {lv}"
             for lv in ("full", "core", "partial")
             if int(counts.get(lv + "_count") or 0)]
    return " + ".join(parts) if parts else "no match"


def _evidence(verdict: dict | None) -> dict | None:
    """The auditable core of a verdict, without the per-source concept dumps.

    `per_source` carries the full MedGen/MONDO/ORDO lookups for both terms and
    is many times the size of everything else in the row; the report keeps what
    a reviewer reads -- which source said what, the flags the checker raised,
    and the direction/depth of any hierarchy relation. The complete verdict
    stays on the fused row for anyone who needs it.

    Two verdict shapes reach this module and both are read here: `check_pair`'s
    own dict, which is flat, and `ontology_runner.py`'s sweep line, which keeps
    verdict/confidence/weight at the top level and nests the rest of that dict
    under `evidence`. Everything else in this module reads only verdict and
    confidence, which sit at the top level in both."""
    if not verdict:
        return None
    nested = verdict.get("evidence")
    source = nested if isinstance(nested, dict) else verdict
    evidence = {"relations": source.get("relations"),
                "flags": list(source.get("flags") or []),
                "direction": source.get("direction"),
                "depth": source.get("depth")}
    if source.get("head_check"):
        # The verdict came from the qualifier-stripped head terms, not the full
        # strings -- material to anyone reading the row. Read from `source`,
        # not `verdict`: on a sweep line head_check is nested with the rest of
        # the evidence, and reading the top level raised KeyError on all 47
        # live pairs that carry one.
        evidence["head_check"] = source["head_check"]
    return evidence


def _panel_test(full_panel: int | list | set | tuple):
    """-> (is_full(judges_present, n_judges) -> bool, expected_n).

    `full_panel` is either a count or the expected judge NAMES. Names are the
    stronger test and the one to prefer: a run whose Baichuan endpoint came
    back under a different served name produces a checkpoint with four judge
    columns for three judges, and every row still counts three. Comparing the
    name set catches that; comparing the count cannot."""
    if isinstance(full_panel, (set, frozenset, list, tuple)):
        expected = {str(name) for name in full_panel}
        return (lambda present, n: set(present) == expected), len(expected)
    return (lambda present, n: n >= int(full_panel)), int(full_panel)


def build_disagreements(fused_rows: list[dict], *,
                        full_panel: int | list | set | tuple = FULL_PANEL_JUDGES,
                        strip_judge_verdicts: bool = True) -> dict:
    """Every record where the judges and the ontology disagree -> the
    judge_disagreement.json payload.

    Input rows are one per record:

        {"case_id", "pmcid", "sample_idx", "pred", "gold",
         "fusion": fuse_case(...), "ontology": verdict | None}

    Summary counts, all over the input rows:

        n_records           rows in
        n_records_full_panel rows judged by the whole panel. `full_panel` is
                            either a count (3 by design) or, better, the
                            expected judge NAMES -- see `_panel_test`.
                            Anything less is a partial join -- a judge still
                            processing, or one that died mid-leg -- and the
                            difference between the two numbers is how much of
                            this report is provisional
        n_ontology_decisive rows whose verdict has a weight (FULL/CORE/
                            PARTIAL/NONE) -- the denominator for any
                            "how often do they disagree" statement, since
                            UNKNOWN rows had no opinion to disagree with
        n_disagreements     = hard + soft
        none_conflicts      rows flagged by fuse_case, over ALL rows: a
                            none_conflict is an audit flag in its own right
                            and is counted whether or not the gap also made
                            the row a disagreement
        by_verdict          the DISAGREEMENTS broken down by ontology verdict,
                            not every decisive row -- "what are we fighting
                            about". All four keys always present.

    Every emitted row carries `n_judges`, `judges_present` and
    `partial_panel`, so a one-judge median can never be read as a panel
    verdict.

    Rows come out hard first, then by descending gap between the judges'
    pre-fusion median and the ontology weight, so reading top-down is reading
    in order of how much a wrong call would cost. Ties break on case_id and
    sample_idx to keep the file stable across runs.

    `strip_judge_verdicts` (on by default) drops the per-judge `ontology`
    back-reference from the INPUT rows as they are read. `fuse_case` hangs the
    whole verdict off every judge by reference, so dumping fused rows
    serialises `per_source` -- the bulk of a verdict -- once per judge per
    record: ~700 MB over 74,975 rows against ~279 MB with one copy. The row's
    own `ontology` is untouched, so nothing is lost; pass False to keep the
    duplicates. This payload never carried them either way.
    """
    panel_is_full, _expected_n = _panel_test(full_panel)
    summary = {"n_records": len(fused_rows), "n_records_full_panel": 0,
               "n_ontology_decisive": 0,
               "n_disagreements": 0, "hard": 0, "soft": 0, "none_conflicts": 0,
               "by_verdict": {"FULL": 0, "CORE": 0, "PARTIAL": 0, "NONE": 0}}
    rows: list[dict] = []

    for row in fused_rows:
        fusion = row.get("fusion") or {}
        judges = fusion.get("judges") or {}
        verdict = row.get("ontology")
        name = str((verdict or {}).get("verdict") or "").upper()
        weight = WEIGHT.get(name) if verdict else None

        n_judges = int(fusion.get("n_judges", len(judges)))
        judges_present = list(fusion.get("judges_present") or sorted(judges))
        is_full = panel_is_full(judges_present, n_judges)
        if is_full:
            summary["n_records_full_panel"] += 1
        if verdict is not None and weight is not None:
            summary["n_ontology_decisive"] += 1
        if fusion.get("none_conflict"):
            summary["none_conflicts"] += 1

        # Read everything needed off the judges first, then drop their copy of
        # the verdict -- every row, not just the ones that end up reported,
        # since it is the full fused dump that pays for the duplication.
        per_judge = {judge: {"level_summary": _level_summary(detail),
                             "t_reward": _prefusion_t(detail)}
                     for judge, detail in judges.items()}
        if strip_judge_verdicts:
            for detail in judges.values():
                detail.pop("ontology", None)

        prefusion = float(fusion.get("median_t_reward_prefusion") or 0.0)
        kind = classify_disagreement(prefusion, verdict)
        if kind is None:
            continue

        summary[kind] += 1
        if name in summary["by_verdict"]:
            summary["by_verdict"][name] += 1
        rows.append({
            "case_id": row.get("case_id"),
            "pmcid": row.get("pmcid"),
            "sample_idx": row.get("sample_idx"),
            "pred": row.get("pred"),
            "gold": row.get("gold"),
            "type": kind,
            "ontology_verdict": name,
            "ontology_confidence": verdict.get("confidence"),
            "ontology_weight": weight,
            "ontology_evidence": _evidence(verdict),
            "judge_median_t_prefusion": prefusion,
            "judge_median_t_fused": float(fusion.get("median_t_reward") or 0.0),
            "per_judge": per_judge,
            "none_conflict": bool(fusion.get("none_conflict")),
            "n_judges": n_judges,
            "judges_present": judges_present,
            "partial_panel": not is_full,
        })

    summary["n_disagreements"] = len(rows)
    rows.sort(key=lambda r: (
        0 if r["type"] == "hard" else 1,
        -abs(r["judge_median_t_prefusion"] - r["ontology_weight"]),
        str(r["case_id"] if r["case_id"] is not None else ""),
        r["sample_idx"] if isinstance(r["sample_idx"], int) else -1,
    ))
    return {"summary": summary, "disagreements": rows}
