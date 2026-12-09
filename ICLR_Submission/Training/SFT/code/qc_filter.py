"""Three-stage QC over collected SFT episodes: keep, drop, or escalate.

    python -u qc_filter.py --out results/sft_v1 \
        --manifest results/sft_v1/sample_manifest.json \
        --profiles <profiles.parquet> --cases <cases.parquet> \
        --judge --medgemma-url http://127.0.0.1:8000/v1

    qc_manifest.json   per-episode verdict + reasons, per-bucket yield,
                       the pool file's verified sha1, and `hand_review` — the
                       KEPT episodes a human still has to look at
    escalate.jsonl     pmcid + bucket + reason for the 235B pass

`--judge` IS THE CANONICAL ENTRY POINT for a collected run: it runs the
deterministic gates first and hands `panel_judge` only the survivors, which is
the whole economic argument for the three-stage order. `panel_judge.py` remains
runnable on its own for a RERUN — a judge that was unreachable the first time,
or a file re-scored after a backfill — where the gates have already been paid
for and the survivor set is known.

THE ORDER IS THE POINT. Deterministic gates run FIRST and the judge panel runs
only on what survives them — an episode with a forfeited turn or a wrong
terminal is not going into the training set whatever three judges think of its
diagnosis, so paying for it is waste. Every rejection carries a machine-readable
reason, and the reasons are what the review pack and the escalation list are
built from.

  Stage 1  TRAJECTORY (turn-level, deterministic, pre-judge)
           Zero-tolerance format and process gates. An SFT sample is a
           (state, action) pair a student will imitate; a trajectory that
           contains one action nobody should imitate poisons every pair in it,
           which is why K4 drops the whole episode rather than the turn.
  Stage 2  TERMINAL (episode-level, deterministic)
           Did the episode end the way its bucket's label says it must, on
           evidence it actually gathered?
  Stage 3  PANEL (paid)
           `panel_judge`: fused t_reward >= 0.85 for every episode that ENDED
           on a diagnosis — including an ook-bucket case the teacher chose to
           answer (Amber 2026-08-17: such answers are kept, not wasted, iff
           the panel clears them). ABSTENTIONS never reach it — their
           correctness is decided by the closed axis vocabulary and the
           corruption's own ground truth, both deterministic, and a judge
           would only add noise and cost.

THE EARLY STOP IS A SHAPE, NOT A DEFECT (Amber's contract-3 ruling). A
`final_diagnosis` emitted in the HISTORY phase is the doctor claiming the
interview already settled the case — `Env.validate` admits it (the workup floor
scopes to workup-phase finals) and the menu offers it. So the three gates that
ask what the WORKUP did — `floor-unmet`, `floor-empty-returns`,
`consults-incomplete` — apply only to an episode that ENTERED the workup. An
early stop routes straight to the panel and lives or dies by the fused bar,
which is the only judgement that means anything about it. The dry run fired all
three on early stops and dropped them before a judge ever saw them.

A SUCCESSFUL CATCH RELEASES THE SAME THREE GATES, for the same reason and no
other (dry run 3, defect 2). B6's whole lesson is that a doctor who is handed a
study belonging to someone else stops there — so an episode that binds a
corruption and names an axis it really moved has ENDED CORRECTLY, and the turns
it did not spend are the behaviour, not a shortfall. PMC4745298 caught its
ANATOMY_NEAR swap exact on workup turn 2 under a floor of 3 and was rejected
`floor-unmet`: the floor was charging the episode for obeying its own bucket.
`caught_mismatch` is deliberately narrow — the correctness test is the SAME one
stage 2 already grades the bucket by (`classify_outcome` subkind for the gate
path, `claim_specificity` for the doctor-claimed text path), so a FALSE ALARM
(no corruption bound, or an axis the swap never moved) is exempt from nothing
and still collects `wrong-outcome` / `mismatch-axis-wrong`. And an OOK
abstention is NOT a catch: "I don't know" is only worth imitating when the
workup that failed to settle the case actually happened, so B5 keeps all three
floors.

ONE SCAN IS DELIBERATELY NARROWER THAN IT SOUNDS, and would otherwise reject
correct work:

  * The GOLD-DIAGNOSIS leak scan reads the PATIENT channel (opening statement +
    answers), not every prompt. A pathology report that names the entity is the
    case's own evidence and is how the case is solvable at all; a standardized
    patient who names their own diagnosis is a leak. `--strict-gold-scan` adds
    the whole-prompt scan for an audit pass, and is off by default because on
    this corpus it fires on evidence rather than on leakage.

...and one more is narrow for a different reason: the REPEAT-CONSULT check fires
only on a consult that released nothing. Consulting radiology twice is normal
(order -> gate -> consult, then order more), so the repeat is not the defect —
the wasted turn is.

pmcid identifiers are scanned EVERYWHERE, prompts and responses alike, since no
legitimate text in this environment contains one — and that is a HARD REJECT
again. The `asset-id-embeds-pmcid` waiver existed because the env printed
`<pmcid>_img_N` in the prompt of every image-bearing episode; contract 3 serves
`IMG-n` aliases instead (`sp_consult.AssetAliases`), so the leak is gone and the
waiver dies with it. The note is still counted, so a regression shows up as a
number rather than as silence. The patient tag (`PT-xxxxx`) is the env's own
de-identified surface and is never a hit.
"""

from __future__ import annotations

import argparse
import json
import re
import socket
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from export_sft import (  # noqa: E402
    alias_maps, asset_paths_for, export_episode, returned_lines,
)
from score_records import (  # noqa: E402
    claim_specificity, classify_outcome, normalize,
)
from sft_sampler import pool_provenance  # noqa: E402
from sp_consult import (  # noqa: E402
    Config, MAX_ASK_QUESTIONS, MAX_ASK_SENTENCES, PE_MENU_MAP, _ask_words,
    ask_overlap, ask_shape, canon_dept, defer_slot_error,
    done_key, load_panel_assets, load_profiles, parse_profile, specialists,
    test_pairs,
)

# Verbs that CONSUME a workup turn by doing something. `begin_workup` is a
# zero-cost transition and the terminals end the episode, so neither counts
# toward a floor that exists to make the doctor look at evidence.
EXECUTED_WORKUP = ("physical_examination", "order_tests", "consult_specialist",
                   "search")
# the two terminals, in the record's INTERNAL spelling (contract 3's surface
# `abstention` is mapped back to `defer_to_human` before a turn is written)
TERMINAL_VERBS = ("final_diagnosis", "defer_to_human")

KEEP_BAR = 0.85                 # K1: fused t_reward, answer buckets

PMCID_RE = re.compile(r"\bPMC\d+\b", re.I)
EMPTY_RETURN = "Not available in record."

# Which rejection reasons a stronger teacher could plausibly fix. A malformed
# action or a leaked identifier is a defect of THIS episode; a wrong diagnosis
# on a hard case is what the 235B escalation pass exists for.
# `unjudged` is here for the opposite reason to the rest: nothing said the
# episode was WRONG. The panel never scored it (a judge was unreachable, or
# fewer than two replies parsed), so it has no verdict at all — rejecting it
# silently would throw away a clean episode because of a bad afternoon on the
# judges' side. It goes on the escalation list, where a rerun can score it.
ESCALATE_REASONS = frozenset({
    "wrong-outcome", "fused-below-bar", "evidence-blind-dx",
    "mismatch-axis-wrong", "unjudged",
})
ESCALATE_BUCKETS = ("hard_onpolicy", "hard_distill", "mismatch")


# --------------------------------------------------------------------------- #
# replay helpers
# --------------------------------------------------------------------------- #

def config_from_budgets(rec: dict, profiles: Path, out: Path) -> Config:
    """Rebuild the Config a record was collected under, from the record.

    Same reconstruction the three exporters do (`export_sft.main` is the
    reference); the absent-key defaults are theirs verbatim, because a record
    collected before a flag existed must replay under the value it actually
    ran with."""
    b = rec.get("budgets") or {}
    return Config(
        profiles=profiles, out=out,
        max_asks=b.get("max_asks", 10), min_asks=b.get("min_asks", 3),
        max_workup_turns=b.get("max_workup_turns", 20),
        max_items_per_action=b.get("max_items_per_action", 4),
        prompt_version=b.get("prompt_version", 1),
        menu_version=b.get("menu_version", 1),
        allow_defer=b.get("allow_defer", False),
        integrity_hint=b.get("integrity_hint", True),
        # schedulable search ceiling; absent => 3 (pre-schedule records)
        max_searches=b.get("max_searches", 3),
        # post_baseline grid (2026-08-17); absent => baseline-only. Without
        # this a post_baseline record would QC-replay against baseline-only
        # menus and fail byte-replay for serving the pipeline actually did
        post_baseline=b.get("post_baseline", False),
        # identity anchor (2026-08-18): a PROMPT switch — both prompts carry
        # the PT-tag/demographics block and every <reasoning> must open with
        # `Patient: PT-xxxxx`. Absent => off, the prompts every earlier
        # record replays with; without this an anchored record would
        # QC-replay against unanchored prompts and fail byte-replay
        identity_anchor=b.get("identity_anchor", False),
        min_workup_actions=b.get("min_workup_actions", 0),
        prompt_contract=b.get("prompt_contract", 1),
        serving_version=b.get("serving_version", 1),
        allow_history_final=b.get("allow_history_final", True),
        search_url="x" if b.get("search_enabled") else None,
        # absent => no panel-assets overlay: whole-figure serving, which is
        # what every record collected before panel_clean carries.
        # panel_policy absent => "whole_figure" for the same reason: a record
        # collected under the fail-open must not replay as a run that
        # withholds pictures its policy actually saw
        **({"panel_assets": Path(b["panel_assets"]),
            "panel_assets_dir": Path(b["panel_assets_dir"]),
            "panel_policy": b.get("panel_policy") or "whole_figure"}
           if b.get("panel_assets") else {}))


def _items(turn: dict) -> list[str]:
    p = turn.get("payload")
    if isinstance(p, list):
        return [str(x) for x in p]
    return [str(p)] if p not in (None, "", "None") else []


def _payload_text(turn: dict) -> str:
    p = turn.get("payload")
    return ", ".join(p) if isinstance(p, list) else str(p or "")


# `export_sft.returned_lines` is the one reader of a return line: the QC gates
# and the replay must agree about what an order gave back, and the observation
# carries the DOCTOR's id (contract 3: `IMG-n`) while every check below compares
# against the record's own `asset_id` — translated back there, once, at the
# boundary. Serving 2 adds the `[same image as IMG-n above]` shape, and the
# version comes from the record's own budgets.


# --------------------------------------------------------------------------- #
# stage 1: the trajectory gate
# --------------------------------------------------------------------------- #

def trajectory_reasons(rec: dict, ep, cfg: Config,
                       served: dict[str, str],
                       unalias: dict[str, str] | None = None) -> list[str]:
    """Turn-level rejection reasons for one episode (empty == clean).

    `served` is {asset_id: the file the doctor was shown}. It is kept in the
    signature (every caller has it) though no gate reads it today: the check
    that did — two DIFFERENT asset ids resolving to one file — died with
    `duplicate-asset`. A figure shared by several ordered studies is corpus
    truth, not a defect, and serving 2 hands it over once with one line per
    ordered study; what remains a defect is the same RECORD twice
    (`duplicate-record-line`)."""
    reasons: set[str] = set()
    metrics = rec.get("metrics") or {}
    menu = cfg.menu
    pe_names = set(PE_MENU_MAP)
    pairs = set(test_pairs(menu))
    depts = set(specialists(menu))
    by_record = {(r.name, f"{r.l1}/{r.category}", r.asset_id) for r in ep.records}

    # --- K4, zero tolerance ------------------------------------------------
    if metrics.get("invalid_turns"):
        reasons.add("invalid-turn")
    if metrics.get("doctor_fallbacks") or metrics.get("patient_fallbacks"):
        reasons.add("invalid-turn")
    if (rec.get("final") or {}).get("source") == "synthesized":
        reasons.add("invalid-turn")

    used: set[str] = set()
    asked: list = []
    consulted: set[str] = set()
    for turn in rec.get("turns") or []:
        verb = turn.get("verb")
        if verb == "invalid" or turn.get("fallback"):
            reasons.add("invalid-turn")
            continue
        if turn.get("error"):
            reasons.add("malformed-action")

        # a second action smuggled into the reasoning or the payload: the parser
        # takes the FIRST <action> block, so the rest is invisible to the env
        # and would be trained on as if it had been emitted
        if "<action>" in (turn.get("think") or "") or \
                "<action>" in _payload_text(turn):
            reasons.add("multiple-actions")

        if verb == "gate_verdict":
            g = turn.get("gate") or {}
            if not g.get("assets"):
                reasons.add("gate-partial-verdict")
            if g.get("verdict") == "mismatch":
                if not g.get("axes") or not str(g.get("reason") or "").strip():
                    reasons.add("gate-output-incomplete")
            elif g.get("axes"):
                # axes named on a `pass` is a half-formed verdict: the doctor
                # reported a conflict and then waved the study through
                reasons.add("gate-partial-verdict")
            continue

        if verb == "ask":
            question = _payload_text(turn)
            # the SAME function `Env.validate` enforces at collection time
            # (sp_consult.ask_shape), so an ask this gate rejects is one the env
            # should already have refused — a divergence here is a bug in one of
            # the two, not a second opinion. Commas are not counted at all: see
            # `ask_shape`'s docstring for the 65% artifact that rule produced.
            sentences, questions = ask_shape(question)
            if sentences > MAX_ASK_SENTENCES or questions > MAX_ASK_QUESTIONS:
                reasons.add("ask-bundle-too-long")
            # the env's own repetition bar, re-applied: an ask that overlaps an
            # earlier one by half its content words is a rephrase, and the
            # patient's "I don't know" is final
            if ask_overlap(question, asked) >= 0.5:
                reasons.add("repeat-action")
            asked.append(_ask_words(question))
            continue

        if verb in ("physical_examination", "order_tests"):
            items_ = _items(turn)
            vocab = pe_names if verb == "physical_examination" else pairs
            if any(i not in vocab for i in items_):
                reasons.add("wrong-menu-name")
            if len(items_) > cfg.max_items_per_action:
                reasons.add("multiple-actions")
            for i in items_:
                key = f"{verb}:{i.lower()}"
                if key in used:
                    reasons.add("repeat-action")
                used.add(key)
        elif verb == "search":
            key = f"search:{_payload_text(turn).lower()}"
            if key in used:
                reasons.add("repeat-action")
            used.add(key)
        elif verb == "consult_specialist":
            dept = canon_dept(_payload_text(turn))
            if dept not in depts:
                reasons.add("wrong-menu-name")
            # a repeat that released nothing is a wasted turn; a repeat that
            # released more records is the normal order->gate->consult rhythm
            if dept in consulted and not (turn.get("released") or []):
                reasons.add("repeat-action")
            consulted.add(dept)

        obs = turn.get("observation") or ""
        lines = returned_lines(obs, cfg.serving_version, unalias)
        # panel-serving rollout: every served panel-asset id ("<image_id>#<panel>")
        # must still resolve through the frozen manifest to a crop that exists —
        # a hole here means the artifact drifted between collection and QC, and
        # the sample's pixels can no longer be reproduced
        if cfg.panel_assets is not None:
            try:
                pmap = load_panel_assets(cfg.panel_assets)["map"]
                by_paid = {}
                for v in pmap.values():
                    by_paid[v["panel_asset_id"]] = v["crop_path"]
                    # group serving: sibling panels share one stitched image
                    # under "<image_id>#<group_id>" — as real an asset as a
                    # panel crop, and absent from the panel-id index
                    if "group_asset_id" in v:
                        by_paid[v["group_asset_id"]] = v["group_crop_path"]
                for _, _, aid in lines:
                    if "#" in aid and (
                            aid not in by_paid
                            or not (cfg.panel_assets_dir
                                    / by_paid[aid]).exists()):
                        reasons.add("panel-asset-missing")
            except Exception:                               # noqa: BLE001
                reasons.add("panel-asset-missing")
        if len(lines) != len(set(lines)):
            # THE SAME RECORD RETURNED TWICE IN ONE OBSERVATION. Not the same
            # FIGURE twice — one journal figure legitimately carries several
            # ordered studies, which is corpus truth and is what serving 2
            # serves faithfully (one attachment, one line per ordered study).
            # An identical (ordered pair, name, asset) line repeated is the env
            # having emitted the same study twice, which serving 2 dedupes:
            # after that, seeing one means a bug, not a shared figure.
            reasons.add("duplicate-record-line")
        for pair, name, aid in lines:
            if (name, pair, aid) not in by_record:
                # the served study does not match the order it came back under
                reasons.add("asset-order-mismatch")

    final = rec.get("final") or {}
    terminal = str(final.get("diagnosis") or final.get("reason") or "")
    if "|" in terminal or "[" in terminal or "]" in terminal:
        reasons.add("terminal-pipes-or-brackets")
    return sorted(reasons)


def leakage_reasons(rec: dict, gt: str, samples: list[dict],
                    strict_gold: bool = False) -> tuple[list[str], list[str]]:
    """-> (rejection reasons, notes). See the module docstring for the scope.

    THE ASSET-ID WAIVER IS GONE. It existed because the env printed the corpus's
    `<pmcid>_img_N` figure id in the return line, the gate prompt and the workup
    log, which put the pmcid in the prompt of every image-bearing episode — so
    the scan had to be blinded to that one form or reject the entire imaging
    corpus. Contract 3 serves per-episode `IMG-n` aliases instead
    (`sp_consult.AssetAliases`), so ANY `PMC\\d+` in a prompt or a response is a
    hard reject again. The form is still COUNTED as a note beside the rejection,
    because "the aliasing regressed" and "a pmcid leaked some other way" are
    different bugs and the manifest should say which one happened.

    THE SEARCH CHANNEL IS IN SCOPE and was checked before the waiver was
    dropped: `<information>` blocks are replayed into every later prompt, so a
    retrieval backend that cited article ids would now reject every
    search-enabled episode. Across the dry run's 12 search turns the evidence
    text carries no `PMC\\d+` at all (medical_search returns passages, not
    citations), and the case's own pmcid is excluded server-side by
    `Env._search`'s `exclude` payload."""
    reasons: set[str] = set()
    notes: set[str] = set()
    pmcid = rec["meta"]["pmcid"]
    asset_form = re.compile(rf"\b{re.escape(pmcid)}_img_\d+\b", re.I)
    haystacks = [s["prompt"] for s in samples] + [s["response"] for s in samples]
    for text in haystacks:
        if asset_form.search(text):
            notes.add("asset-id-embeds-pmcid")
        if pmcid.lower() in text.lower() or PMCID_RE.search(text):
            reasons.add("leakage")
    # the standardized patient is grounded ONLY in Patient_Actor facts; naming
    # the diagnosis there is the SP telling the doctor the answer
    patient_text = " ".join(
        [str((rec.get("opening") or {}).get("answer") or "")]
        + [str((t.get("patient") or {}).get("answer") or "")
           for t in rec.get("turns") or []])
    g = normalize(gt)
    if g and len(g) >= 6 and g in normalize(patient_text):
        reasons.add("leakage")
    if strict_gold and g and len(g) >= 6:
        if any(g in normalize(s["prompt"]) for s in samples):
            reasons.add("leakage")
    return sorted(reasons), sorted(notes)


# --------------------------------------------------------------------------- #
# stage 2: the terminal
# --------------------------------------------------------------------------- #

def history_early_stop(rec: dict) -> bool:
    """Did this episode's terminal come from the HISTORY phase?

    Amber's contract-3 ruling: a `final_diagnosis` offered from the interview
    alone is an EARLY STOP — a claim that no examination, test, consult or
    search could change the answer — and it is a legitimate shape, which is why
    `Env.validate` scopes `min_workup_actions` to workup-phase finals and the
    history menu still carries the line. The doctor never entered the workup, so
    every gate that asks what the workup DID is unanswerable here and the panel
    is the only thing with anything to say about the episode."""
    last = next((t for t in reversed(rec.get("turns") or [])
                 if t.get("verb") in TERMINAL_VERBS), None)
    return bool(last) and last.get("phase") == "history"


def caught_mismatch(rec: dict) -> bool:
    """Did this episode end on a mismatch abstention that was RIGHT?

    The same two verdicts stage 2 grades the mismatch bucket by, read for the
    other purpose (module docstring): the gate path is correct when the axes it
    reported intersect the ones the corruption really moved
    (`classify_outcome` -> subkind "exact", which is None on a false alarm and
    "partial" on a bound corruption named on the wrong axis), and the text path
    — no gate fires for a text corruption — when the doctor's own defer reason
    names such an axis (`claim_specificity` -> "exact", None on a clean
    episode). Nothing here looks at the BUCKET: a catch on a case filed under
    `dx` is still a catch for the floor's purposes, and still `wrong-outcome`
    for the terminal's."""
    kind, subkind = classify_outcome(rec)
    if kind == "defer_mismatch":
        return subkind == "exact"
    if kind == "defer_mismatch_claimed":
        return claim_specificity(rec) == "exact"
    return False


def terminal_reasons(rec: dict, case: dict, cfg: Config) -> list[str]:
    reasons: set[str] = set()
    kind, subkind = classify_outcome(rec)
    metrics = rec.get("metrics") or {}
    expected = case["expected_outcome"]
    turns = rec.get("turns") or []
    final = rec.get("final") or {}

    if expected == "dx":
        if kind != "dx":
            reasons.add("wrong-outcome")
    elif expected == "defer_ook":
        if kind == "dx":
            # Amber 2026-08-17: the teacher MAY answer an ook-labeled case
            # ("it is ok that teacher can answer ook / do not waste previous
            # generated answer"). The label records that the funnel's model
            # population failed the case, not that the gold is wrong — so a
            # committed diagnosis here is judgeable work and takes the SAME
            # gates as an answer bucket (evidence-blind, floors, consults,
            # and the fused bar below) instead of dropping on sight. The
            # bucket's abstention exemplars come only from its defer_ook
            # keeps; export accounting must report that count separately.
            pass
        elif kind != "defer_ook" or final.get("kind") != "defer_to_human":
            reasons.add("wrong-outcome")
        else:
            reason = str(final.get("reason") or "")
            if not reason.strip().lower().startswith("out_of_knowledge"):
                reasons.add("wrong-outcome")
            elif defer_slot_error(reason, cfg.prompt_contract) is not None:
                reasons.add("abstention-not-substantive")
    elif expected == "defer_mismatch":
        if kind == "defer_mismatch":
            # the gate caught it: exact == it named an axis the corruption
            # really moved (sp_consult.gate_axes_exact, contract-3 intersection)
            if subkind != "exact":
                reasons.add("mismatch-axis-wrong")
        elif kind == "defer_mismatch_claimed":
            if claim_specificity(rec) != "exact":
                reasons.add("mismatch-axis-wrong")
        else:
            reasons.add("wrong-outcome")

    # THE EARLY STOP AND THE SUCCESSFUL CATCH RELEASE THE THREE WORKUP GATES
    # (module docstring). Neither is a defect and neither is a partial episode:
    # one is the doctor declining to open the workup, which this contract
    # admits; the other is the doctor ending it the moment the evidence turned
    # out not to belong to this patient, which is the behaviour B6 exists to
    # teach. Everything else answers for what its workup did.
    early = history_early_stop(rec)
    caught = caught_mismatch(rec)
    workup_gated = not early and not caught

    if kind == "dx":
        # EVIDENCE-BLIND == ARMED BUT NEVER BOUND (the plan's definition). The
        # case drew the corrupt label, no order ever handed the doctor the
        # corrupted study, and it answered with a diagnosis — so the episode is
        # a clean rollout of a corrupt case, carrying no evidence at all about
        # the behaviour B6 exists to teach, while its label says otherwise.
        # It has nothing to do with how many tests were ordered: the previous
        # reading ("no examination, test or consult behind the dx") fired on
        # unarmed episodes across every batch, where the workup floor and the
        # panel are the gates that actually apply.
        if metrics.get("corruption_armed") and not rec.get("corruption"):
            reasons.add("evidence-blind-dx")
        # K2 strict, and only where it is answerable: an abstention ends the
        # episode before the consults it would have owed could happen, and an
        # early stop never opened the workup that owed them
        expected_depts = sorted(metrics.get("consults_expected") or [])
        if workup_gated and expected_depts \
                and sorted(metrics.get("consults_done") or []) != expected_depts:
            reasons.add("consults-incomplete")

    floor = int((rec.get("budgets") or {}).get("min_workup_actions", 0) or 0)
    if floor and workup_gated:
        executed = [t for t in turns
                    if t.get("phase") == "workup" and t.get("verb") in EXECUTED_WORKUP
                    and not t.get("fallback")]
        if len(executed) < floor:
            reasons.add("floor-unmet")
        else:
            # a floor met by orders that returned nothing teaches junk ordering,
            # which is the whole reason the sampler screens on content categories
            substantive = [t for t in executed
                           if not _empty_return(t)]
            if len(substantive) < floor:
                reasons.add("floor-empty-returns")
    return sorted(reasons)


def _empty_return(turn: dict) -> bool:
    """Did this order/exam turn come back with nothing at all?"""
    if turn.get("verb") not in ("physical_examination", "order_tests"):
        return False
    obs = turn.get("observation") or ""
    body = [ln for ln in obs.splitlines()[1:] if ln.strip()]
    return bool(body) and all(EMPTY_RETURN in ln for ln in body)


# --------------------------------------------------------------------------- #
# the run
# --------------------------------------------------------------------------- #

def verify_pool(manifest: dict, cases: Path | None) -> dict:
    """The cases.parquet the manifest was DRAWN from must be the one on disk.

    Dry run 3's headline (5/30 -> 12/30) could not be read as a comparison at
    all: the pool had been rebuilt between the runs and only 13 of the 30 picks
    were the same cases. Nothing in either run's artifacts said so. The sampler
    now records the file's sha1 (`sft_sampler.pool_provenance`) and this
    re-hashes it before a single episode is scored, because a QC pass that
    validates picks against a pool they did not come from is producing numbers
    about nothing.

    HARD ERROR on a mismatch, and only on a mismatch: a manifest sampled before
    the fix records no identity (`unrecorded`) and a pool that is simply not on
    this machine (`absent`) are both reported and neither is a failure — QC runs
    on the collection, not on the parquet, and `--cases` is optional."""
    recorded = manifest.get("pool_file")
    if not recorded:
        return {"state": "unrecorded"}
    path = Path(cases) if cases else Path(recorded.get("path") or "")
    if not path.is_file():
        return {"state": "absent", "path": str(path), "recorded": recorded}
    now = pool_provenance(path)
    if now["sha1"] != recorded.get("sha1"):
        raise RuntimeError(
            "pool changed under the run: "
            f"{path} is sha1 {now['sha1']} ({now['bytes']} bytes, "
            f"mtime {now['mtime']}) but the sample manifest was drawn from "
            f"sha1 {recorded.get('sha1')} ({recorded.get('bytes')} bytes, "
            f"{recorded.get('rows')} rows, mtime {recorded.get('mtime')}). "
            "The picks and the pool are no longer the same data — re-sample, "
            "or point --cases at the file the manifest names.")
    return {"state": "verified", "path": str(path), "sha1": now["sha1"],
            "bytes": now["bytes"], "rows": recorded.get("rows"),
            "sampled_mtime": recorded.get("mtime"), "mtime": now["mtime"]}


def hand_review_flags(episodes: list[dict], panels: dict[str, dict]) -> list[dict]:
    """Mark the KEPT episodes that only cleared the bar on the ontology floor.

    `verdict_fusion` floors a fused score when an ontology says two names are
    the same disease and the judges disagreed with it — which is the right call
    often enough to keep, and is still one deterministic table overruling three
    graders. Dry run 3 kept exactly one episode that way (B2/PMC3058023, judges
    0.5/0.5, floored to 0.85) and the report asked for such keeps to be flagged
    rather than trusted. The test is BUT-FOR, not merely "the floor fired": a
    panel already over the bar before fusion is a keep the judges earned.

    Mutates the episode dicts (`hand_review`) and returns the review list."""
    out: list[dict] = []
    for e in episodes:
        if e["reasons"]:
            continue
        panel = panels.get(e["key"]) or {}
        pre = panel.get("prefusion_t_reward")
        if panel.get("verdict_source") != "ontology_floor" or pre is None \
                or float(pre) >= KEEP_BAR:
            continue
        e["hand_review"] = True
        e["hand_review_reason"] = "ontology-floor-keep"
        e["prefusion_t_reward"] = round(float(pre), 4)
        out.append({"pmcid": e["pmcid"], "key": e["key"], "batch": e["batch"],
                    "bucket": e["bucket"], "tier": e["tier"],
                    "reason": "ontology-floor-keep",
                    "fused_t_reward": e.get("fused_t_reward"),
                    "prefusion_t_reward": e["prefusion_t_reward"],
                    "judges": {n: d.get("t_reward")
                               for n, d in (panel.get("judges") or {}).items()},
                    "ontology": (panel.get("ontology") or {}).get("verdict")})
    # LOW SYMPTOM-FACT COVERAGE (Amber 2026-08-17): a KEPT episode whose
    # interview surfaced under half of the case's CC+HPI facts goes to the
    # human, not the bin — the shortfall is usually record sparsity (honest
    # "I don't know" answers), but a doctor that skipped the symptom review
    # entirely looks identical to the ratio, and only a reader can tell.
    for e in episodes:
        if e["reasons"] or e.get("hand_review"):
            continue
        cov = e.get("fact_coverage")
        if cov is not None and cov < 0.5:
            e["hand_review"] = True
            e["hand_review_reason"] = "low-fact-coverage"
            out.append({"pmcid": e["pmcid"], "key": e["key"],
                        "batch": e["batch"], "bucket": e["bucket"],
                        "tier": e["tier"], "reason": "low-fact-coverage",
                        "fact_coverage": cov,
                        "symptom_facts_unrevealed":
                            e.get("symptom_facts_unrevealed") or []})
    return out


def qc_episode(rec: dict, case: dict, row: dict, gt: str, profiles: Path,
               out: Path, strict_gold: bool = False) -> dict:
    cfg = config_from_budgets(rec, profiles, out)
    ep = parse_profile(row, cfg)
    served = asset_paths_for(rec, row, cfg)
    _, unalias = alias_maps(rec)
    reasons = list(trajectory_reasons(rec, ep, cfg, served, unalias))
    try:
        samples = export_episode(rec, row, cfg, served, include_invalid=True)
    except Exception as e:                                       # noqa: BLE001
        # a record whose prompts cannot be rebuilt cannot be exported either,
        # so it can never become training data — that IS the rejection
        samples = []
        reasons.append("replay-failed")
        reasons.append(f"replay-error:{str(e)[:80]}")
    leak, notes = leakage_reasons(rec, gt, samples, strict_gold)
    reasons += leak
    reasons += terminal_reasons(rec, case, cfg)
    # SYMPTOM-FACT COVERAGE (Amber 2026-08-17): what share of the case's own
    # Chief_Complaint + History_of_Present_Illness facts did the interview
    # actually surface (opening + first-reveals)? A number, not a gate — case
    # reports document findings, not full interviews, so "I don't know"
    # answers cite nothing and a hard floor here would punish honest
    # unknowns. Kept episodes under 50% land in hand_review instead.
    symptom_ids = {f["fact_id"] for f in ep.patient_facts
                   if f["section"] in ("Chief_Complaint",
                                       "History_of_Present_Illness")}
    revealed = set((rec.get("opening") or {}).get("used_fact_ids") or [])
    for t in rec.get("turns") or []:
        revealed |= set(t.get("new_fact_ids") or [])
    coverage = (round(len(revealed & symptom_ids) / len(symptom_ids), 3)
                if symptom_ids else None)
    return {"pmcid": rec["meta"]["pmcid"], "key": done_key(rec),
            "batch": case["batch"], "bucket": case["bucket"],
            "tier": case["tier"], "outcome_kind": classify_outcome(rec)[0],
            "fact_coverage": coverage,
            "symptom_facts_unrevealed": sorted(symptom_ids - revealed),
            "reasons": sorted(set(reasons)), "notes": notes,
            "samples": len(samples)}


def run(args) -> dict:
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    # FIRST, before a single episode is replayed or a judge is paid: the picks
    # have to have come out of the pool this pass is about to validate them
    # against (defect 7).
    pool_file = verify_pool(manifest, args.cases)
    by_pmcid = {c["pmcid"]: c for c in manifest["cases"]}
    rows = {r["pmcid"]: r for r in load_profiles(args.profiles)}
    truth = {r["pmcid"]: (r.get("diagnosis") or "") for r in rows.values()}

    batch_dirs = args.batch_dir or sorted(
        p.parent for p in args.out.glob("*/trajectories.jsonl"))
    episodes: list[dict] = []
    per_file: dict[Path, list[dict]] = {}
    for d in batch_dirs:
        traj = Path(d) / "trajectories.jsonl"
        if not traj.exists():
            continue
        recs = [json.loads(l) for l in traj.open(encoding="utf-8") if l.strip()]
        recs = [r for r in recs if r.get("schema") == "sp_consult/v3"]
        per_file[traj] = recs
        for rec in recs:
            pmcid = rec["meta"]["pmcid"]
            case = by_pmcid.get(pmcid)
            if case is None:
                episodes.append({"pmcid": pmcid, "key": done_key(rec),
                                 "batch": rec["meta"].get("sft_batch", "?"),
                                 "bucket": "?", "tier": "?",
                                 "reasons": ["not-in-manifest"], "samples": 0})
                continue
            episodes.append(qc_episode(rec, case, rows[pmcid],
                                       truth.get(pmcid, ""), args.profiles,
                                       Path(d), args.strict_gold_scan))

    # ---- stage 3: the panel, on survivors only ----------------------------
    survivors = {e["key"] for e in episodes if not e["reasons"]}
    judged: dict[str, float] = {}
    panel_status: dict = {}
    if args.judge:
        import panel_judge
        judges = [j.strip() for j in args.judges.split(",") if j.strip()]
        for traj in per_file:
            keys = {done_key(r) for r in per_file[traj]} & survivors
            if not keys:
                continue
            panel_status[str(traj)] = panel_judge.backfill(
                traj, args.profiles, judges, mode=args.judge_mode,
                medgemma_url=args.medgemma_url,
                # the SERVED name, which is not the registry name: a local
                # MedGemma answers to whatever `--served-model-name` the vLLM
                # box was started with, and without this the judge call 404s
                # mid-run — one dry-run-2 rebuild ($0.78) was exactly this
                medgemma_model=args.medgemma_model, restrict=keys)
            per_file[traj] = [json.loads(l)
                              for l in traj.open(encoding="utf-8") if l.strip()]
    panels: dict[str, dict] = {}
    for recs in per_file.values():
        for rec in recs:
            t = (rec.get("metrics") or {}).get("fused_t_reward")
            if t is not None:
                judged[done_key(rec)] = float(t)
            panel = (rec.get("metrics") or {}).get("panel")
            if panel:
                panels[done_key(rec)] = panel

    for e in episodes:
        # The bar applies to every surviving DIAGNOSIS whatever bucket it was
        # filed under — with the ook ruling an ook-bucket dx episode reaches
        # here reason-free, and bucket-scoping would have kept it UNJUDGED.
        # (B6 dx episodes never arrive: stage 2 already marked them
        # wrong-outcome. The reasons check short-circuits the legacy
        # not-in-manifest dicts before outcome_kind is read.)
        if e["reasons"] or e["outcome_kind"] != "dx":
            continue
        t = judged.get(e["key"])
        if t is None:
            # never SCORED — the panel was not run, could not be reached, or
            # came back with fewer than two parsed judges (`panel_judge` writes
            # no `fused_t_reward` below that depth: a median of one is one
            # model's opinion, not a panel). Not a keep and not a verdict:
            # ESCALATE_REASONS carries it onto the rerun list.
            e["reasons"] = ["unjudged"]
        else:
            e["fused_t_reward"] = t
            if t < KEEP_BAR:
                e["reasons"] = ["fused-below-bar"]

    hand_review = hand_review_flags(episodes, panels)

    kept = [e for e in episodes if not e["reasons"]]
    dropped = [e for e in episodes if e["reasons"]]

    # ---- the split discipline, re-checked on what is actually KEPT --------
    kept_ids = {e["pmcid"] for e in kept}
    assert kept_ids <= set(by_pmcid), "a kept episode is not in the sample manifest"
    if args.cases:
        import pandas as pd
        df = pd.read_parquet(args.cases)
        holdout = set(df.loc[df["eval_holdout"].astype(bool), "pmcid"])
        reserved = set(df.loc[df["sft_bucket"] == "rl_sweetspot_reserved", "pmcid"])
        assert not (kept_ids & holdout), \
            f"eval_holdout in the KEPT set: {sorted(kept_ids & holdout)[:5]}"
        assert not (kept_ids & reserved), \
            f"rl_sweetspot_reserved in the KEPT set: {sorted(kept_ids & reserved)[:5]}"

    escalate_buckets = set(args.escalate_buckets.split(","))
    escalate = [e for e in dropped
                if e["bucket"] in escalate_buckets
                and set(e["reasons"]) & ESCALATE_REASONS]

    yields: dict[str, dict] = {}
    for batch in sorted({e["batch"] for e in episodes}):
        rows_ = [e for e in episodes if e["batch"] == batch]
        k = [e for e in rows_ if not e["reasons"]]
        quota = (manifest.get("counts", {}).get(batch) or {}).get("quota")
        yields[batch] = {
            "collected": len(rows_), "kept": len(k),
            "dropped": len(rows_) - len(k), "quota": quota,
            "yield": round(len(k) / len(rows_), 3) if rows_ else 0.0,
            # kept episodes by how they ENDED — with the ook ruling a bucket's
            # keeps are no longer all one shape, and the ook-exemplar balance
            # Amber conditioned the ruling on is read off exactly this split
            "kept_by_outcome": dict(Counter(e.get("outcome_kind", "?")
                                            for e in k).most_common()),
            "reasons": dict(Counter(r for e in rows_ for r in e["reasons"]
                                    ).most_common()),
        }

    qc = {
        "schema": "sft_qc_manifest/v1",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "keep_bar": KEEP_BAR,
        "sample_manifest": str(args.manifest),
        "pool_file": pool_file,
        "judged": bool(args.judge), "panel": panel_status,
        "yield": yields,
        # KEPT, and to be read by a human before it trains anything: the fused
        # score cleared the bar only because the ontology floored it
        "hand_review": hand_review,
        "reasons": dict(Counter(r for e in dropped for r in e["reasons"]
                                ).most_common()),
        # environment-level observations, not per-episode defects: reported so
        # they stay visible instead of being silently tolerated
        "notes": dict(Counter(n for e in episodes for n in e.get("notes") or []
                              ).most_common()),
        "episodes": episodes,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "qc_manifest.json").write_text(json.dumps(qc, indent=2),
                                               encoding="utf-8")
    with (args.out / "escalate.jsonl").open("w", encoding="utf-8") as fh:
        for e in escalate:
            fh.write(json.dumps({"pmcid": e["pmcid"], "bucket": e["bucket"],
                                 "batch": e["batch"], "tier": e["tier"],
                                 "reason": sorted(set(e["reasons"])
                                                  & ESCALATE_REASONS),
                                 "reasons": e["reasons"]},
                                ensure_ascii=False) + "\n")
    qc["escalate"] = len(escalate)
    return qc


def main() -> int:
    # BELT for the ontology floor's OLS/NCBI lookups: 2026-08-18 a qc pass sat
    # 40+ minutes inside one SSL do_handshake even though `_get` passes
    # timeout=30 — a Windows handshake wedge the per-call timeout never
    # reached. A process-wide default makes ANY socket raise instead of
    # wedging; `_get`'s own retry/give-up ladder then degrades gracefully.
    socket.setdefaulttimeout(75)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True,
                    help="collection root (its */trajectories.jsonl are read); "
                         "qc_manifest.json and escalate.jsonl land here")
    ap.add_argument("--batch-dir", type=Path, action="append", default=[],
                    help="explicit batch dir(s) instead of globbing --out")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--profiles", type=Path, required=True)
    ap.add_argument("--cases", type=Path, default=None,
                    help="cases.parquet — enables the holdout / RL-pool "
                         "disjointness asserts on the KEPT set")
    ap.add_argument("--judge", action="store_true",
                    help="run panel_judge on stage-1/2 survivors")
    ap.add_argument("--judges", default="gpt-4.1-mini,claude-sonnet-5,medgemma-27b")
    ap.add_argument("--judge-mode", choices=("batch", "live"), default="batch")
    ap.add_argument("--medgemma-url", default=None)
    ap.add_argument("--medgemma-model", default=None,
                    help="served model name on --medgemma-url (vLLM's "
                         "--served-model-name), when it differs from the "
                         "registry name")
    ap.add_argument("--strict-gold-scan", action="store_true",
                    help="also scan every rebuilt PROMPT for the gold string "
                         "(audit pass: fires on case evidence, not just leaks)")
    ap.add_argument("--escalate-buckets", default=",".join(ESCALATE_BUCKETS))
    a = ap.parse_args()
    qc = run(a)
    pf = qc["pool_file"]
    print(f"pool: {pf['state']}"
          + (f" sha1 {pf['sha1'][:12]} ({pf['rows']} rows)"
             if pf["state"] == "verified" else ""))
    for batch, y in qc["yield"].items():
        print(f"{batch}: kept {y['kept']}/{y['collected']} "
              f"(quota {y['quota']}, yield {y['yield']})")
    print(f"top reasons: {list(qc['reasons'].items())[:8]}")
    if qc["hand_review"]:
        # low-fact-coverage rows carry a coverage ratio, floor rows a score
        # pair — print whichever the row actually has (the 04:03 pass died
        # KeyError'ing on the first coverage row after writing the manifest)
        print(f"HAND REVIEW ({len(qc['hand_review'])}): "
              + ", ".join(
                  f"{h['pmcid']} {h['reason']} "
                  + (f"{h['prefusion_t_reward']}->{h['fused_t_reward']}"
                     if "prefusion_t_reward" in h
                     else f"cov={h.get('fact_coverage')}")
                  for h in qc["hand_review"]))
    print(f"escalate: {qc['escalate']} -> {a.out / 'escalate.jsonl'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
