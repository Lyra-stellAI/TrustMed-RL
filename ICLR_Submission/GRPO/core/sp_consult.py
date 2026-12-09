"""GIGPO-style two-phase SP consultation env + rollout runner (schema v3).

The doctor policy (Qwen3-VL-8B target; any OpenAI-compatible VL model for
smoke runs) acts in the GIGPO paper format: each step receives ONE formatted
prompt (single user message, .format() slots), reasons inside <reasoning></reasoning>,
and emits exactly one <action>verb: payload</action>. Seven verbs:

    ask                  history question to the Patient agent (phase 1)
    physical_examination 1-4 standardized exam categories (22)
    order_tests          1-4 standardized L1/L2 pairs (52)
    consult_specialist   one department; releases the recorded reports for
                         already-returned image assets of that department
    search               free-text query -> external evidence (flag-gated)
    defer_to_human       terminal: unreliable/insufficient evidence
    final_diagnosis      terminal: most likely diagnosis (optional | alternates)

Phase 1 ends at the FIRST non-ask action (min MIN_ASKS asks enforced). The
episode deck (facts revealed, unknown topics, no-new-fact streak) is
code-owned; the patient agent (gpt-4.1-mini, JSON) is grounded only in the
flattened Encounter_Context + Patient_Actor facts.

Ordering is deterministic — no results-clerk LLM. Every profile record is
classified at load into the 74-category standardized vocabulary
(L1_L2_category_pairs_74.csv) via the osce_taxonomy lexicons; the bridge
reproduces the taxonomy's own counts exactly (0 mismatches / 219,045 mentions).
Image-bearing records (imaging/pathology/...) return the IMAGE at order time —
findings are withheld until the doctor consults the correct department. The
doctor must read modality/anatomy off the image itself and, under the
corruption evals (--corrupt-rate), detect modality/anatomy mismatches and
defer_to_human.

pmcid is trajectory metadata only (anti-leakage / ground-truth join); it never
enters any LLM payload. Search excludes the episode's own pmcid. Prompt
renderers are pure functions so states replay exactly for GIGPO grouping.

Input   profiles.parquet or profiles.jsonl from gen_osce_rarearena.py
Output  out/trajectories.jsonl   one episode per line (schema sp_consult/v3)
        out/state/usage.jsonl    per-call token usage
        out/summary.json         aggregates, recomputed each run
Resume  episodes already in trajectories.jsonl are skipped.

    python -u sp_consult.py --profiles ../OSCE_Output/run15k/gpt-5.6-terra/profiles_sample_30.jsonl \
        --out ../OSCE_Output/consult/v3demo --limit 2 --doctor-model gpt-4.1-mini
"""

from __future__ import annotations

from required_tests import score_required_tests
from history_anchor_ablation import MODES as HISTORY_STUDY_MODES, encode as history_study_observation

import argparse
import base64
import dataclasses
import difflib
import hashlib
import json
import logging
import math
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Callable, Iterable

from dotenv import load_dotenv
from openai import OpenAI

_HERE = Path(__file__).resolve().parent
load_dotenv(_HERE.parent / ".env")
sys.path.insert(0, str(_HERE / "osce_taxonomy"))

from lexicons import (  # noqa: E402
    IMAGING_CATEGORY, LAB_CATEGORY, PATHOLOGY_CATEGORY, PHYSIO_CATEGORY,
    PE_SECTION_FINE, PE_REGION, VITAL_CONCEPT, apply_rules, normalise,
)
import ontology_map as _OM  # noqa: E402

# All prompt text lives in prompts.py. prompts_v3.py only maps its names onto
# the suffixed identifiers used below (and re-exports the retired v<=2 text from
# prompts_legacy.py) until the prompt_version / prompt_contract branches go.
from prompts_v3 import (  # noqa: E402
    ABSTENTION_PHASE_ERR, ABSTENTION_SPELLING_ERR, ASK_SHAPE_ERR,
    BEGIN_WORKUP_LINE, BEGIN_WORKUP_LINE_C3, BRACKET_NOTE_C3,
    CONCLUDE_MENU_C3, CONCLUDE_TEMPLATE_V3,
    DEFER_GUIDANCE_C3, DEFER_LINE_C3, DEFER_LINE_V3, DEFER_PREFIXES,
    DEFER_SLOT_ERR, DEFER_SLOT_ERR_C3,
    FINAL_DX_LINE, FINAL_DX_LINE_C3, FINAL_DX_NOTE_HISTORY_C3,
    GATE_TEMPLATE, GATE_TEMPLATE_C3,
    GATED_BEGIN_WORKUP_MIN_ASKS, GATED_BEGIN_WORKUP_MIN_ASKS_C3,
    GATED_DX_HISTORY_FINAL_C3,
    GATED_DX_MIN_ASKS, GATED_DX_MIN_ASKS_C3, GATED_DX_MIN_WORKUP,
    GATED_DX_MIN_WORKUP_C3, GATED_DX_MIN_WORKUP_HISTORY,
    HISTORY_ASK_LINE, HISTORY_ASK_LINE_C3, HISTORY_FINAL_PHASE_ERR,
    HISTORY_MENU_C3, HISTORY_MENU_V3,
    HISTORY_TEMPLATE, INTEGRITY_LINE_V3, INTEGRITY_MODULE,
    PATIENT_PROMPT, SEARCH_BRIEF, SEARCH_BRIEF_V6, SEARCH_LINE_V6,
    SINGLE_DX_ERR, SINGLE_DX_ERR_NO_DEFER, TERMINAL_BRACKET_ERR,
    WORKUP_MENU, WORKUP_MENU_C3, WORKUP_RULES_BRIEF, WORKUP_RULES_FULL,
    WORKUP_TEMPLATE_V3,
    _DEFER_SLOT_PHRASES, _DEFER_SLOT_PHRASES_C3,
)
import prompts as _prompts_module  # noqa: E402
# ...and the sentences a consultation WITHOUT the integrity check swaps in
# (Config.integrity_check=False); with the check on nothing below reads them
import prompts_no_check as _no_check  # noqa: E402
# sha1 of the prompt TEXT (line endings normalised): stamped into every record's
# budgets so two runs under different prompt wording never share a table silently
PROMPT_SHA = hashlib.sha1(Path(_prompts_module.__file__).read_text(encoding="utf-8")
                          .replace("\r\n", "\n").encode("utf-8")).hexdigest()[:12]
# the same for prompts_no_check.py: stamped next to PROMPT_SHA in the budgets of
# a record collected without the integrity check, and in no other record
PROMPT_SHA_NO_CHECK = hashlib.sha1(Path(_no_check.__file__).read_text(encoding="utf-8")
                                   .replace("\r\n", "\n").encode("utf-8")).hexdigest()[:12]

LOG = logging.getLogger("sp_consult")

# --------------------------------------------------------------------------- #
# GiGPO step-anchor schemes  (RL ONLY -- SFT and eval never call anchor_key)
# --------------------------------------------------------------------------- #
# The anchor is the sha1 of the semantic env state, used to GROUP a turn with
# the other turns that reached the SAME state so GiGPO can price a step against
# a baseline of its siblings (the step advantage A^S). The scheme decides WHICH
# state dims enter the key -- i.e. how coarse "the same state" is:
#
#   (v4_fine -- interview content IN the key -- was RETIRED 2026-09-08: every
#   patient's questions differ, so nothing collided, A^S ~= 0 and GiGPO
#   collapsed to GRPO; served-2B probe 2026-08-26: 0 collisions across 88
#   anchors. No stored run was collected under it.)
#   ANCHOR_V5_COARSE  interview content is OUT; the key keeps only the EVIDENCE
#                     state (phase, ask/workup counts, tests used/released/
#                     verified/unreliable, searches, bound-corruption victim,
#                     gate assets). Rollouts that reached the same evidence now
#                     collide even when their questions differ. Same probe
#                     replayed: 6 cross-rollout collisions, history-phase rate
#                     1.0, A^S != 0 -- real GiGPO. Was the default 2026-08-26
#                     .. 2026-09-08.
#   ANCHOR_V6_PHASE   the key SHAPE depends on the phase (2026-08-31 audit of
#                     the 20-step n=9 train dumps: under v5 the exact evidence
#                     identity makes workup anchors 94% singleton -> contrastive
#                     coverage 5.4% workup / 0.0% gate -> so the v3 reward
#                     design's own gate-credit mechanism, "the 0.9-vs-0
#                     terminal contrast reaches the gate decision through the
#                     discounted return of its own anchor group", never runs).
#                       history : v5 dims unchanged (~100% coverage already).
#                       workup  : same depth + same TRUST ledger + same
#                                 evidence QUANTITY. Drops asks and the
#                                 used/released identity; keeps wk index,
#                                 searches>0 flag, len(released),
#                                 verified/unreliable exact, corruption.
#                       gate    : same INTEGRITY DECISION. Pending gate assets
#                                 + the claimed order the gate prompt shows +
#                                 verdict ledger + corruption + a coarse
#                                 remaining-workup-budget bucket; the path that
#                                 led here (wk index, asks, order history,
#                                 search count) is out.
#                     Measured on the same dumps: contrastive 71.3% workup /
#                     20.1% gate (docs: anchor audit 2026-08-31; leak measured
#                     small -- diff-order pairs |dG| 0.283 vs 0.270 same-order).
#                     All six full256 seed runs (2026-09) trained under v6.
#   ANCHOR_V7         v6 + one gate bit (another delivery batch queued).
#                     <-- THE DEFAULT since 2026-09-08 (Amber): identical to v6
#                     under legacy delivery, and the only scheme that keeps
#                     chunked-delivery gates with different successors apart.
#
# The launch setting selects the scheme. The v5–v7 hash formats include the mode
# string. The v8 hash contains only the phase and its pre-action state fields.
ANCHOR_V5_COARSE = "v5_coarse"
ANCHOR_V6 = "v6_phase"
# v7 (2026-09-07, chunked delivery; collapsed 2026-09-08): v6 with the gate key extended by ONE
# bit, `more_batches` = another delivery batch is queued behind this gate. A lone batch and batch
# k-of-K can look the same on screen but have different legal successors (another gate vs. back
# to the workup menu) and a different chance to catch a victim delivered later; the batch index
# (k, K) and the queued-figure count add nothing about the next legal action, so they were
# dropped -- they only split otherwise-identical states.
ANCHOR_V7 = "v7_phase_batch"
# v8 (2026-12-07, Amber: "drop integrity check ... and anchor key if anchor key has integrity check"):
# the scheme of a consultation WITHOUT the integrity check (Config.integrity_check=False), and of no
# other. v6's phase-branched shape with every integrity dim taken out -- the verdict ledger
# (verified / unreliable), the bound corruption, and the whole gate branch (there is no gate turn to
# key; asking for one raises):
#   history : sorted distinct fact IDs in the doctor's deck before the decision.
#   workup, conclude : WHAT THE DOCTOR HOLDS (2026-12-07 16:41, Amber: "semantically clinically
#             important key ... 拿到多少份image的报告, number of Laboratory / Pathology / Imaging /
#             Physiologic / Physical_Examination returned ... the granularity should be balance"):
#               image_reports     image studies whose written report is in hand (read by a
#                                 specialist, or returned written with the order)
#               one count a class returned results filed under each of ANCHOR_RESULT_CLASSES
#                                 (Record.l1); "Not available" returns nothing and counts nothing
#               unread_images     yes / no: an image study in hand that no specialist has read
#             Evidence counts are capped at 3 (ANCHOR_COUNT_CAP). Zero counts and false flags
#             are omitted. History includes fact_ids even when empty. Only conclude can set retry_used.
#             The workup turn index, search history, exact test and result identities, and the current
#             prompt's attachments are excluded. Two rollouts that hold the same kind and amount of
#             evidence are one state however many turns it took them, and an order
#             that returned nothing leaves the doctor in the state it was in (so one rollout can
#             stand in a step group more than once; the trainer groups rows, as upstream GiGPO does).
#             Measured before it was built, on the stored rollouts of the two gated GiGPO runs (seed
#             2 / seed 3, answer + ook tasks, gate turns left out; the key rebuilt offline from the
#             stored turns: analysis/anchor_semantic_key_20261207). Against the first v8 draft (wk
#             index + searched flag + released count + returned-image count + a pictures bit):
#             workup turns with a sibling 78.5 -> 85.1% / 79.3 -> 89.2%; sibling pairs holding
#             exactly the same results 35 -> 61% / 39 -> 61%; turns where another rollout decided
#             otherwise from the same state and the returns differ 31.7 -> 49.0% / 24.5 -> 46.4%;
#             concluding turns with a sibling 72.0 -> 64.3% / 73.7 -> 71.3% (the one number that
#             drops). The cap sits where a finer cut stops paying: the return gap between pairs of
#             rollouts that differ in a part and pairs that agree is +0.029 for 2 against 3+, +0.010
#             for a cut past 3 (at fewer siblings). Parts left out, gap on top of this key and the
#             siblings they cost: turn index +0.009 / +0.014 for 16 points, searched flag +0.003 /
#             +0.008 for 5 points, pictures bit +0.001 / +0.012 for 1 point.
ANCHOR_V8 = "v8_nocheck"
# v9 uses the exact acquired source-result set and remaining workup turns.
# The trainer supplies the task group, and the key also scopes IDs to the patient's chart.
ANCHOR_V9 = "v9_evidence_set"
NO_CHECK_ANCHORS = (ANCHOR_V8, ANCHOR_V9, *HISTORY_STUDY_MODES)
# The classes a returned result is filed under (Record.l1), in the order the v8 key names them, and
# the count from which a class no longer tells two states apart.
ANCHOR_RESULT_CLASSES = ("Laboratory", "Pathology", "Imaging", "Physiologic", "Physical_Examination")
ANCHOR_COUNT_CAP = 3
ANCHOR_MODES = (ANCHOR_V5_COARSE, ANCHOR_V6, ANCHOR_V7, *NO_CHECK_ANCHORS)
# The standalone command (`python sp_consult.py ...`) has no switch for the integrity check, so the
# schemes it can run are the gated ones: under ANCHOR_V8 every episode would be refused at Env()
# and logged, one by one, with nothing collected.
STANDALONE_ANCHOR_MODES = tuple(x for x in ANCHOR_MODES if x not in NO_CHECK_ANCHORS)

# Image delivery for a return whose figures exceed the per-prompt image budget
# (docs/2026-09-07-v5-contract-realignment.plan.md section 1.4).
DELIVER_LEGACY = "legacy"      # overflow records release their findings TEXT inline (pre-v5)
DELIVER_CHUNKED = "chunked"    # overflow queues up as further gate batches; findings withheld
DELIVER_MODES = (DELIVER_LEGACY, DELIVER_CHUNKED)
# budget forcing (2026-09-09): what the env does once the workup budget is spent -- see Config.conclude_mode
CONCLUDE_MODES = ("conclude", "conclude_retry")   # the legacy cap path was removed 2026-09-09 (Amber)
RULE_VIOLATION_MODES = ("format_only", "forfeit", "noop", "penalize_rejected")
REFUSAL_TEXT_MODES = ("terse", "full")            # Config.refusal_text (2026-09-11, no-op observation wording)
PENDING_LINE = "[image pending — delivered with the next integrity check]"
NOT_DELIVERED_LINE = "[image not delivered this order — re-order to view]"
ANCHOR_MODE_DEFAULT = ANCHOR_V7        # 2026-09-08 (Amber); v5_coarse 08-26..09-08

# --------------------------------------------------------------------------- #
# Panel serving: where the frozen crop tree lives, and what to do about a
# figure it does not cover
# --------------------------------------------------------------------------- #
# WHAT A "PANEL POLICY" DECIDES. The overlay resolves a record's own panel crop
# whenever the frozen registry BOUND that (image_id, panel_id). The policy is
# the answer to the other case — a figure the registry never bound, a pair it
# has no row for, a crop file missing from the tree:
#
#   whole_figure  serve the composite plate instead (the historical fail-open).
#                 DEFAULT, and it must stay the default: it is what every
#                 record on disk was collected under, and `panel_policy` absent
#                 from a record's budgets has to mean "the old shape" or replay
#                 stops being byte-exact.
#   crops_only    NEVER hand over an uncropped plate. The study is still
#                 returned — as its written report, the same surface a
#                 text-only return already uses — so nothing is deleted from
#                 the case; only the picture is withheld, and the count of
#                 withheld studies rides in `metrics.panel_serving`.
#   strict        refuse to run at all until every referenced pair has a crop.
#                 The gate for a complete crop delivery: `--panel-coverage`
#                 reports the gap, `--panel-policy strict` makes it fatal.
#
# WHY crops_only IS NOT THE DATACLASS DEFAULT. Serving shape is pinned by the
# RUNNER (run_baseline.py's frozen contract), exactly like prompt_contract and
# menu_version. A default here would silently rewrite what an old record
# replays as.
PANEL_POLICIES = ("whole_figure", "crops_only", "strict")

# Which serving kinds may become a corruption victim (and, at pack build, a
# donor). A pack manifest tags every row `serving_kind`: `crop` (real crop of a
# cut figure), `single_plate` (whole plate of a registry-SINGLE figure) or
# `composite_plate` (whole plate of an uncut multi-panel figure — SERVED as
# ordinary evidence, but never corrupted: swapping a montage is a free tell).
# A manifest without the column (every pre-2026-08-30 manifest) yields
# serving_kind None on its records, which counts as eligible — legacy replays
# bind byte-identically. Owned here; `tools/pack_lib.VICTIM_KINDS` mirrors it.
VICTIM_SERVING_KINDS = ("crop", "single_plate")
# Every panel_status under which a record actually hands over pixels. On a
# kind-tagged manifest `resolve_panel_asset` reports the row's serving_kind as
# the status (so trajectories and the coverage audit stop calling a served
# whole plate a "crop"); on a legacy manifest every hit is still "crop", which
# keeps old collections' replays and metrics byte-identical.
SERVED_PANEL_STATUSES = ("crop", "single_plate", "composite_plate")

PANEL_MANIFEST_NAME = "panel_assets.parquet"


def default_panel_root() -> Path:
    """The crop tree this checkout should resolve `crop_path` against.

    Search order, first hit that actually holds a manifest wins:

      1. $TRUSTMED_PANEL_DIR              — an explicit override, any layout
      2. <this file>/../../Image          — the submission layout, where
                                            sp_consult.py sits in
                                            ICLR_Submission/Eval/code and the
                                            crops sit in ICLR_Submission/Image
      3. the working tree's built export   — where the builder writes it

    Falls through to (3) unchanged when nothing exists, so a misconfiguration
    reports a real path instead of an empty string. Note what is NOT in this
    list: Dataset\\RareArena_panels, the 2026-08-16 export. It is stale — it
    predates the over-crop fixes and the 66 hand overrides — and pointing at it
    silently serves crops nobody signed off on."""
    env = os.environ.get("TRUSTMED_PANEL_DIR")
    built = Path(r"D:\TrustMed-RL\ICLR_Submission\Image")
    here = Path(__file__).resolve().parent
    for cand in ((Path(env),) if env else ()) + (
            here.parent.parent / "Image", built):
        if (cand / PANEL_MANIFEST_NAME).is_file():
            return cand
    return built


DEFAULT_PANEL_DIR = default_panel_root()
DEFAULT_PANEL_ASSETS = DEFAULT_PANEL_DIR / PANEL_MANIFEST_NAME

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

RL_PATIENT_MODEL = "gpt-6-luna"
RL_MAX_ITEMS_PER_ACTION = 3


@dataclass(frozen=True, slots=True)
class Config:
    profiles: Path
    out: Path
    doctor_model: str = "Qwen/Qwen3-VL-8B-Instruct"
    patient_model: str = "gpt-4.1-mini"
    patient_temperature: float = 0.4        # Sampling temperature for patient models that take it.
    doctor_base_url: str | None = None      # OpenAI-compatible (vLLM) endpoint
    patient_base_url: str | None = None
    service_tier: str | None = None
    doctor_temperature: float = 0.7
    min_asks: int = 0                       # asks required before history may
                                            # close. DROPPED to 0 (2026-08-17): no
                                            # reference agent-RL
                                            # system floors ANY action — asking
                                            # must be sustained by the outcome
                                            # reward, exactly like the workup
                                            # and search floors already are.
                                            # The floor MECHANISM stays for
                                            # three readers: replay of old
                                            # records (budgets.min_asks was
                                            # always recorded — a record
                                            # collected at 3 replays its gated
                                            # menus byte for byte), teacher SFT
                                            # collection (sft_sampler pins 3 in
                                            # the manifest flags: an interview
                                            # worth imitating), and the
                                            # floor-ON ablation arm
    max_asks: int = 10                      # phase-1 ceiling
    max_workup_turns: int = 20              # phase-2 ceiling (ceiling, not target)
    max_items_per_action: int = 4       # Historical replay default for records without this budget.
    max_images_per_turn: int = 6        # stay under vLLM --limit-mm-per-prompt
                                        # (Amber 2026-08-30 20:3x: keep 6)
    image_token_budget: int = 0         # vision tokens the pictures of ONE prompt may add
                                        # up to; 0 = no such budget (the six-picture rule
                                        # alone). The consultation without the integrity
                                        # check only (2026-12-07): there an order's pictures
                                        # ride the next WORKUP prompt, next to the whole
                                        # workup history, and verl refuses a prompt over
                                        # data.max_prompt_length (truncation=error: Patch 28
                                        # drops the episode, and more than three in one turn
                                        # stop the run). A picture that does not fit what is
                                        # left -- or that the trainer could not decode --
                                        # comes back as its written findings, like a picture
                                        # past the sixth. run_rl.sh sets it from
                                        # MAX_PROMPT_LEN; recorded in budgets when set.
    deliver_mode: str = DELIVER_LEGACY  # what happens to a return's figures BEYOND the
                                        # per-prompt budget (2026-09-07 plan section 1.4):
                                        # legacy = their findings text is released inline
                                        # (no gate, no consult -- a leak, and a blind spot
                                        # for the victim binder); chunked = they queue as
                                        # further gate batches of <= deliver_chunk images,
                                        # findings withheld until a consult. REPLAY
                                        # CONTRACT: recorded in budgets; absent => legacy,
                                        # so every earlier record replays byte-identically.
    deliver_chunk: int = 6              # images per delivery batch (<= max_images_per_turn)
    max_batches_per_order: int = 1      # batches ONE order may deliver; legacy semantics = 1.
                                        # chunked runs launch with 3 (<= 18 images covers
                                        # 99.9% of cases); figures beyond that are not
                                        # delivered this order (re-order to view). Bounds
                                        # the collector's policy-call loop (schedulers.py).
    max_output_tokens: int = 4_000
    images_dir: Path = Path(r"D:\TrustMed-RL\Dataset\RareArena_images")
    panel_assets: Path | None = None        # panel_clean overlay manifest
                                            # (panel_assets.parquet): (image_id,
                                            # panel_id) -> per-panel crop asset.
                                            # When set, a record on a BOUND
                                            # composite resolves to ITS OWN panel
                                            # crop — own asset_id
                                            # ("<image_id>#<panel_id>"), own
                                            # file — so the gate checks the
                                            # ordered study against exactly its
                                            # evidence and a corruption swap hits
                                            # one panel, not the plate. Built and
                                            # FROZEN offline (code/panel_clean),
                                            # never rebuilt mid-training; the env
                                            # only looks paths up. None = today's
                                            # whole-figure serving; figures the
                                            # registry could not BIND stay whole
                                            # either way (fail open). Recorded in
                                            # budgets with its sha1; absent =>
                                            # no overlay, so every earlier record
                                            # replays byte-identically
    panel_assets_dir: Path = DEFAULT_PANEL_DIR
                                            # crop tree the manifest's relative
                                            # crop_path resolves against.
                                            # Resolved per checkout by
                                            # `default_panel_root`, which
                                            # deliberately does NOT include the
                                            # 2026-08-16 Dataset\RareArena_panels
                                            # export this default used to name:
                                            # that tree predates the over-crop
                                            # fixes and the hand overrides, and
                                            # a run that read it served crops
                                            # nobody signed off on
    donor_list: Path | None = None          # DETERMINISTIC image-donor pool for
                                            # corruption swaps (2026-08-29):
                                            # a jsonl written by
                                            # tools/build_pack.py, one single-
                                            # panel crop per row {pmcid,
                                            # crop_path, category}, drawn from
                                            # cases outside the test split, the
                                            # kept SFT set, the val and train
                                            # pools. When set, build_swap_pool
                                            # returns exactly this list in file
                                            # order (files verified on disk), so
                                            # the swap an episode binds is a pure
                                            # function of (donor file, pmcid,
                                            # corrupt_seed). None = the legacy
                                            # profile-derived pool (SFT/eval
                                            # collection, unchanged)
    panel_policy: str = "whole_figure"      # what happens to a record whose
                                            # figure the registry did not BIND
                                            # (see PANEL_POLICIES above):
                                            # whole_figure = serve the composite
                                            # plate (the historical fail-open,
                                            # and the default so a record with
                                            # no `panel_policy` in its budgets
                                            # replays byte-identically);
                                            # crops_only = withhold the picture
                                            # and release the study's written
                                            # report instead — an uncropped
                                            # plate is never handed over;
                                            # strict = refuse the run until
                                            # every referenced pair has a crop.
                                            # Only consulted when panel_assets
                                            # is set. Budgets-recorded
    identity_anchor: bool = False           # inject the patient's identity
                                            # (PT-tag + demographics) as an
                                            # explicit ground-truth anchor
                                            # (2026-08-18): appended to
                                            # the history AND workup prompts,
                                            # and every <reasoning> block must
                                            # OPEN with `Patient: PT-xxxxx` —
                                            # the two-identifier discipline as
                                            # a trained reflex, and the
                                            # in-context comparator the
                                            # patient-axis integrity checks
                                            # grade against. Enforced through
                                            # the retry machinery in EVAL mode
                                            # only (rl_mode adds no forfeit
                                            # surface — the habit comes from
                                            # SFT). Default OFF: absent from
                                            # budgets => the prompts every
                                            # earlier record replays with.
    post_baseline: bool = False             # serve Post_Baseline_Findings as
                                            # orderable records (
                                            # 2026-08-17: "no information
                                            # leakage; ignoring it is
                                            # information loss" — 43% of
                                            # profiles carry ~4 such entries,
                                            # 63% with images, and findings
                                            # like a post-treatment CT's PE are
                                            # diagnostic evidence). Each entry
                                            # routes through the SAME
                                            # section->(L1, category) rules as
                                            # its baseline siblings — menu,
                                            # bridge totality and specialist
                                            # routing unchanged — and its
                                            # served name carries an honest
                                            # "(post-treatment)" tag: the SP
                                            # timeline is the case-report
                                            # timeline. Default OFF: flag
                                            # absent from budgets => False, so
                                            # every record collected before
                                            # this knob replays byte-identically
    search_url: str | None = None           # medical-search server; None = no search action
    search_topk: int = 3
    max_searches: int = 3                   # search actions per episode
    min_workup_actions: int = 0             # workup actions required before
                                            # final_diagnosis. COLLECTION-TIME
                                            # forcing function for teacher SFT
                                            # (DoctorAgent-RL's budget forcing):
                                            # at 0 nothing in the env makes a
                                            # doctor look at evidence at all, so
                                            # a teacher batch can be forced to
                                            # produce workups worth imitating.
                                            # RL runs leave it 0 — the value of
                                            # evidence must flow through the
                                            # OUTCOME reward, not a floor
    serving_version: int = 2                # HOW a returned study is handed over.
                                            # 1 = one attachment per RECORD: a
                                            # journal figure bound to N ordered
                                            # studies was base64'd N times under
                                            # N names, which is what dry run 2
                                            # rejected 44% of its episodes for
                                            # (duplicate-asset, plus most of the
                                            # modality/anatomy false gates — the
                                            # doctor read the composite right and
                                            # the ENV was lying about the
                                            # binding). 2 = one attachment per
                                            # FIGURE PER OBSERVATION: every
                                            # ordered record keeps its own return
                                            # line, and the second study on a
                                            # figure this observation already
                                            # attached reads `[same image as
                                            # IMG-n above]`. A record ordered on
                                            # a LATER turn re-attaches it — that
                                            # is a new claim, and the gate turn
                                            # that follows is what checks it.
                                            # DEFAULT 2 for every new run. Recorded
                                            # in budgets; ABSENT => 1, so a record
                                            # collected under the old shape replays
                                            # its N-attach observation byte for
                                            # byte (the exporters and qc read the
                                            # field back exactly as they read
                                            # prompt_contract and menu_version)
    allow_history_final: bool = True        # may the doctor stop at the end of the
                                            # interview? Contract 3 only. The
                                            # history final_diagnosis is an EARLY
                                            # STOP and for an answer bucket it is a
                                            # judgement worth training — but B5
                                            # (out_of_knowledge) and B6 (mismatch)
                                            # are defined by an event that only
                                            # happens in the WORKUP, and dry run 2
                                            # lost episodes to a legal early stop
                                            # that skipped it (PMC4441737: 7 asks
                                            # -> dx, corruption never bound). False
                                            # withdraws the line from the history
                                            # menu (GATED_DX_HISTORY_FINAL_C3) and
                                            # Env.validate refuses it in the same
                                            # words. Budgets-recorded; absent =>
                                            # True, the shape every earlier record
                                            # was collected under
    corrupt_rate: float = 0.0               # P(episode gets one corrupted asset)
    corrupt_seed: str = "0"                 # iteration/epoch token: SAME within a
                                            # GiGPO rollout group (anchor shares the
                                            # corruption), DIFFERENT across training
                                            # iterations, so a case alternates
                                            # clean/corrupted over time and case
                                            # identity never predicts the label
    gate_bank_dir: Path | None = None       # integrity-gate frozen bank: swap via
                                            # CorruptionEngine (axis-level gt);
                                            # None = legacy raw swap pool
    corrupt_axis: str | None = None         # TARGET AXIS for an armed episode
                                            # ("modality" / "anatomy"): restricts the
                                            # bank to cells that move it; None = the
                                            # unconstrained draw. What makes B6's
                                            # kind plan a plan rather than a hope:
                                            # the bank shuffles its cells and the
                                            # first donor wins, so an untargeted
                                            # draw's axis mix is whatever the corpus
                                            # happens to donate
    menu_version: int = 2                   # 2 = the collapsed order menu (42
                                            # L1/L2 pairs; the sub-250-record
                                            # tail folded into each L1's
                                            # catch-all — MENU2_REMAP, except
                                            # where that would strand a
                                            # department). 1 = the
                                            # original 52. Recorded in budgets
                                            # so replay renders the menu the
                                            # rollout actually saw; pv<=2 runs
                                            # are byte-frozen and always render
                                            # 1 whatever this says (Config.menu)
    prompt_version: int = 1                 # 2 = dedicated GATE TURN: when images
                                            # return, the SAME policy first answers
                                            # a standalone integrity prompt
                                            # (engine-rewarded GiGPO step); the
                                            # inline INTEGRITY_MODULE is then
                                            # suppressed, and returned results
                                            # carry a patient-tag header
    prompt_contract: int = 2                # pv3 prompt-contract revision. 1 =
                                            # what every record on disk before
                                            # 2026-08-16 was collected under:
                                            # menus advertise final_diagnosis /
                                            # begin_workup even while a floor
                                            # blocks them, and a history forfeit
                                            # leaves no trace in the transcript.
                                            # 2 = gate-aware menus + the
                                            # history-forfeit env note; the
                                            # DEFAULT, and what every RL rollout
                                            # collects under. 3 = the SFT
                                            # collection profile: one diagnosis
                                            # (a piped payload is rejected),
                                            # [square] slots instead of <angle>
                                            # ones, and the four-axis mismatch
                                            # vocabulary the gate already speaks
                                            # — which is what makes a claimed
                                            # mismatch gradable against the
                                            # corruption's own axes. Selected by
                                            # --prompt-contract; the exporters
                                            # and viewers read it back out of
                                            # budgets["prompt_contract"] (absent
                                            # => 1) so an OLD record's prompts
                                            # rebuild exactly as its policy saw
                                            # them, the way menu_version and
                                            # integrity_hint already work. pv<=2
                                            # is unaffected at every revision
    allow_defer: bool = False               # defer_to_human admissible? (corruption
                                            # evals need it; plain runs force a dx)
    integrity_hint: bool = True             # pv3: append INTEGRITY_LINE_V3 to the
                                            # workup rules ("verify every result
                                            # belongs to THIS patient and THIS
                                            # order"). --no-integrity-hint is the
                                            # ablation: with the hint off, any
                                            # text-mismatch catch is internalized
                                            # vigilance rather than instruction-
                                            # following. pv<=2 never renders it
    integrity_check: bool = True            # False (2026-12-07, Amber: "drop integrity
                                            # check"): the consultation has NO gate
                                            # turn, no swapped study and no
                                            # `abstention: mismatch`. A returned
                                            # picture rides the next workup prompt and
                                            # its specialist may read it at once; the
                                            # prompt text comes from prompts_no_check.
                                            # Contract 3 + legacy delivery +
                                            # a no-check anchor (Env refuses
                                            # anything else). Written to budgets only
                                            # when False, so an absent key = True and
                                            # every record on disk replays unchanged
    limit: int | None = 3
    offset: int = 0
    pmcids: tuple[str, ...] = ()
    workers: int = 2
    timeout: float = 900.0
    max_attempts: int = 6                   # transport retries per call
    validation_retries: int = 2             # regenerate-with-feedback per step
    rl_mode: bool = False                   # rollout collection: NO in-context
                                            # retries for policy (doctor/gate) calls;
                                            # an invalid action forfeits the turn with
                                            # reward -0.1 and the validator reason as
                                            # the observation. Keeps every trained
                                            # (state, action) pair on-policy.
    anchor_mode: str = ANCHOR_MODE_DEFAULT  # GiGPO step-anchor scheme (RL only):
                                            # ANCHOR_V7 (default since 2026-09-08:
                                            # phase-branched keys + a more-batches
                                            # bit at the gate), ANCHOR_V6 (the
                                            # same without the bit) or
                                            # ANCHOR_V5_COARSE (interview OUT, no
                                            # phase branching). See the schemes
                                            # block up top.
    invalid_penalty: float = -0.01          # rl_mode forfeit reward (-0.01 since 2026-09-10,
                                            # Amber; was -0.1 = the GiGPO/RAGEN
                                            # convention). A config knob so the
                                            # forfeit magnitude can be swept vs the
                                            # terminal without editing code (default
                                            # matches the module INVALID_PENALTY).
    # Fresh v8 training uses format_only, including the sample that triggers a synthesized
    # terminal. The other modes reproduce earlier runs. forfeit uses strict list validation.
    rule_violation: str = "forfeit"
    refusal_text: str = "terse"             # Rule feedback with lenient validation. terse gives a one-clause
                                            # reason. full gives the validator's wording.
    conclude_mode: str = "conclude_retry"   # 2026-09-09 (docs/2026-09-09-first32-next-steps.plan.md
                                            # section A, budget forcing): once the workup budget is
                                            # exhausted the next turn is a CONCLUDE-phase prompt
                                            # that offers only final_diagnosis / abstention (the
                                            # menu honours its own contract: it never advertises an
                                            # action Env.validate will reject). A non-terminal
                                            # answer there is a real format error (forfeit) and the
                                            # env synthesizes "undetermined". conclude_retry (the
                                            # default) asks ONCE more under the same prompt after
                                            # such a forfeit; conclude synthesizes at once. The
                                            # pre-09-09 path (full workup menu at the cap, forfeit
                                            # AND an unscored synthesized terminal) was REMOVED:
                                            # no run may keep the workup menu open at 0 budget.
                                            # Records stamp the value in budgets; a record without
                                            # it predates budget forcing and replays by its
                                            # recorded phases.
    local_penalty: bool = False             # 2026-09-08 (plan section 5, P15-lite): the
                                            # forfeit stays in the RECORD (turn.reward) but
                                            # is NOT emitted as the trainer-facing step
                                            # reward; the env flags the row invalid and the
                                            # trainer charges that row alone (upstream
                                            # apply_invalid_action_penalty). False = the
                                            # pre-v5 path: the penalty rides the return
                                            # (every row's A^E, every earlier row's A^S)
    freeze_opening: bool = False            # cache the patient's opening statement
                                            # per (pmcid, corrupt_seed) so every
                                            # rollout in a GiGPO episode group
                                            # starts from an identical s1
    reward_info_per_fact: float = 0.0       # ask shaping: reward per NEW fact the
                                            # answer reveals. 0.0 (default) keeps
                                            # the reward GiGPO-sparse — outcome +
                                            # format penalties only; any nonzero
                                            # value is a deliberate deviation and
                                            # makes ask turns non-zero in records
    rollouts: int = 1                       # rollouts per case — a GiGPO episode
                                            # group; >1 requires freeze_opening (or
                                            # rl_mode, which implies it) so every
                                            # rollout in the group shares one s1

    @property
    def policy_retries(self) -> int:
        return 0 if self.rl_mode else self.validation_retries

    @property
    def menu(self) -> int:
        """The menu version this run actually renders, orders and consults
        against. prompt_version <= 2 is the frozen A/B baseline: its prompt
        bytes are published, so it renders menu_version 1 whatever the flag
        says, and a v<=2 arm can never be moved by a menu change."""
        return 1 if self.prompt_version <= 2 else self.menu_version

    @property
    def state(self) -> Path:
        return self.out / "state"


ACTOR_SECTIONS = ("Demographics", "Chief_Complaint", "History_of_Present_Illness",
                  "Denied_Symptoms", "Past_Medical_History", "Medication_History",
                  "Surgical_or_Procedural_History", "Family_History", "Social_History",
                  "Review_of_Systems")
FACT_ATTRS = ("onset", "duration", "frequency", "severity")

PRICE = {  # $ per 1M tokens: input, cached input, output
    "gpt-4o":       (2.50, 1.25, 10.00),
    "gpt-4.1-mini": (0.40, 0.10, 1.60),
    "gpt-5-mini":   (0.25, 0.025, 2.00),
}

CAREGIVER = re.compile(r"\b(newborn|neonate|infant|toddler|"
                       r"\d+\s*-?\s*(day|week|month)s?[- ]old)\b", re.I)
AGE_YEARS = re.compile(r"(\d+)\s*-?\s*year", re.I)

# --------------------------------------------------------------------------- #
# Standardized 74-category order vocabulary (L1_L2_category_pairs_74.csv) and
# the record -> category bridge. Verified against the taxonomy's own outputs:
# 0 count mismatches over all 74 categories / 219,045 mentions on the 15k run.
# --------------------------------------------------------------------------- #

LAB74 = {
    "Clinical chemistry": "Clinical Chemistry", "Hematology": "Hematology",
    "Microbiology & infectious serology": "Microbiology",
    "Urinalysis & body fluids": "Urinalysis",
    "Immunology & autoimmune serology": "Immunology",
    "Endocrinology": "Endocrinology",
    "General / unspecified laboratory": "General Laboratory Testing",
    "Unmapped": "Unmapped Laboratory",
    "Molecular genetics & cytogenetics": "Molecular Genetics",
    "Tumor markers": "Tumor Markers",
    "Metabolic & biochemical genetics": "Metabolic Screening",
    "Coagulation": "Coagulation",
    "Flow cytometry / immunophenotyping": "Flow Cytometry",
    "Toxicology & drug monitoring": "Toxicology Screening",
}
IMG74 = {
    "Computed tomography": "Computed Tomography",
    "Magnetic resonance imaging": "Magnetic Resonance Imaging",
    "Radiography & fluoroscopy": "Computed Radiography",
    "Ultrasonography": "Ultrasound", "Echocardiography": "Ultrasound",
    "Endoscopy": "Endoscopy", "Nuclear medicine": "Nuclear Medicine",
    "Catheter angiography": "X-Ray Angiography",
    "Ophthalmic imaging": "Ophthalmic Photography",
    "Other imaging": "Other Imaging Modality", "Unmapped": "Unmapped Imaging",
    "Mammography": "Mammography",
    "Dermatologic imaging": "External-Camera Photography",
}
PATH74 = {
    "Histopathology": "Histopathology",
    "Immunohistochemistry": "Immunohistochemistry",
    "Gross pathology": "Gross Examination", "Cytopathology": "Cytopathology",
    "Hematopathology (bone marrow)": "Bone Marrow Examination",
    "Electron microscopy": "Electron Microscopy",
    "Immunofluorescence": "Direct Immunofluorescence",
    "Special stains & histochemistry": "Special Stains and Histochemistry",
    "Hematopathology (blood film)": "Peripheral Blood Smear",
    "Other pathology": "Surgical Pathology",
    "Molecular / in-situ pathology": "Molecular Genetics",
    "Other microscopy": "Microscopy", "Unmapped": "Surgical Pathology",
}
PHY74 = {
    "Cardiac electrophysiology & monitoring": "Cardiovascular Physiologic Testing",
    "Neurophysiology": "Neurophysiologic Testing",
    "Echocardiography & cardiac imaging": "Echocardiography",
    "Other physiologic testing": "Other Physiologic Testing",
    "Ophthalmic function testing": "Ophthalmic Examination and Testing",
    "Pulmonary function & exercise testing": "Pulmonary Function Testing",
    "Neurocognitive & psychometric assessment": "Psychological Testing",
    "Audiovestibular testing": "Audiometry",
    "Invasive hemodynamics & pressure monitoring": "Hemodynamic Monitoring",
    "Provocative / bedside diagnostic test": "Provocative and Bedside Diagnostic Testing",
    "Gastrointestinal function testing": "Gastrointestinal Function Testing",
    "Urodynamics": "Urodynamic Testing",
    "Bedside physiologic monitoring": "Bedside Physiologic Monitoring",
    "Functional & performance assessment": "Functional and Performance Assessment",
    "Unmapped": "Other Physiologic Testing",
}
PANEL74 = {  # LOINC exam panel -> standardized PE category (22 with the fallback)
    "8716-3": "Vital Signs", "8699-1": "Eye Examination",
    "8713-0": "General Examination", "8703-1": "Extremity Examination",
    "8694-2": "Abdominal Examination", "8701-5": "Head Examination",
    "8705-6": "Neurologic Examination",
    "8704-9": "Oral, Oropharyngeal, and Dental Examination",
    "11441-3": "Musculoskeletal Examination", "11443-9": "Respiratory Examination",
    "8709-8": "Skin Examination", "11421-5": "Cardiovascular Examination",
    "8693-4": "Mental Status Examination",
    "11448-8": "Hematologic, Lymphatic, and Immunologic Examination",
    "11442-1": "Neck Examination", "8700-7": "Genitourinary Examination",
    "34565-2": "Vital Signs and Anthropometric Measurements",
    "32422-8": "Breast Examination", "8698-3": "Ear Examination",
    "8706-4": "Nasal Examination", "8708-0": "Rectal Examination",
}
PE_OTHER = "Other Physical Examination"

PE_CATEGORIES = tuple(dict.fromkeys(list(PANEL74.values()) + [PE_OTHER]))  # 22 internal

# Short order names an 8B model can emit reliably (lowercase, no commas).
# "vital signs" covers BOTH internal vitals buckets. Internal names still
# resolve as synonyms, so old trajectories and habits keep working.
PE_MENU_MAP: dict[str, tuple[str, ...]] = {
    "vital signs": ("Vital Signs", "Vital Signs and Anthropometric Measurements"),
    "general": ("General Examination",),
    "skin": ("Skin Examination",),
    "lymph nodes": ("Hematologic, Lymphatic, and Immunologic Examination",),
    "head": ("Head Examination",),
    "eyes": ("Eye Examination",),
    "ears": ("Ear Examination",),
    "nose": ("Nasal Examination",),
    "mouth and throat": ("Oral, Oropharyngeal, and Dental Examination",),
    "neck": ("Neck Examination",),
    "respiratory": ("Respiratory Examination",),
    "cardiovascular": ("Cardiovascular Examination",),
    "breast": ("Breast Examination",),
    "abdomen": ("Abdominal Examination",),
    "genitourinary": ("Genitourinary Examination",),
    "rectal": ("Rectal Examination",),
    "musculoskeletal": ("Musculoskeletal Examination",),
    "extremities": ("Extremity Examination",),
    "neurologic": ("Neurologic Examination",),
    "mental status": ("Mental Status Examination",),
    "other": ("Other Physical Examination",),
}
PE_ORDER_NAMES = tuple(PE_MENU_MAP)                    # 21 order names
PE_SYNONYM = {i: alias for alias, internals in PE_MENU_MAP.items()
              for i in internals}                      # internal -> order name
PE_VOCAB = PE_ORDER_NAMES + tuple(PE_SYNONYM)          # resolver accepts both
TEST_PAIRS_V1: tuple[str, ...] = tuple(
    f"{l1}/{l2}" for l1, table in (
        ("Imaging", IMG74), ("Laboratory", LAB74),
        ("Pathology", PATH74), ("Physiologic", PHY74))
    for l2 in dict.fromkeys(table.values()))          # 52 unique pairs

TEST_SECTIONS = {  # profile section -> (L1 name, category rules, bridge)
    "Laboratory_Test_Results": ("Laboratory", LAB_CATEGORY, LAB74),
    "Physiologic_Test_Results": ("Physiologic", PHYSIO_CATEGORY, PHY74),
    "Imaging_Results": ("Imaging", IMAGING_CATEGORY, IMG74),
    "Pathology_Results": ("Pathology", PATHOLOGY_CATEGORY, PATH74),
}
if set(ANCHOR_RESULT_CLASSES) != {"Physical_Examination"} | {v[0] for v in TEST_SECTIONS.values()}:
    raise RuntimeError("ANCHOR_RESULT_CLASSES must name every class a record is filed under (Record.l1): "
                       "the v8 step anchor counts the returned results of each")

# --------------------------------------------------------------------------- #
# menu_version 2 — the frequency tail collapsed into each L1's own catch-all
# --------------------------------------------------------------------------- #
# Counted on all 14,995 profiles (`python audit_bridge.py --profiles ...`):
# every pair under 250 records folds into the catch-all bucket its L1 already
# owns, taking the order menu from 52 pairs to 42 while 99.47% of the 144,831
# test records are still served under their own native category.
#
# The BRIDGES ABOVE ARE UNTOUCHED: LAB74/IMG74/PATH74/PHY74 define menu_version
# 1, which is what every record collected before this change replays with. The
# remap is applied AFTER classification, when the episode is parsed, so
# totality and the 1-1 record->pair property are preserved by construction —
# a collapsed record is served under its bucket, never dropped.
#
# Two categories are BELOW the threshold and kept anyway:
#
# `Imaging/External-Camera Photography` (95 records, 83 image-bearing) is the
# only category dermatology reads. Collapsing it would leave a department on
# the consult menu that no study can ever route to — a permanent trap action
# whose every use is a forfeit — and would delete a whole routing class from
# the ground truth. DEPARTMENT REACHABILITY OUTRANKS THE FREQUENCY THRESHOLD,
# and audit_bridge.py enforces that as an invariant, so this row cannot be
# re-added without failing the audit.
#
# Pathology's tail is the second: the discipline has no generic catch-all among
# the 74 names ("Other pathology" bridges to *Surgical Pathology*, a real
# service and not a bucket), so folding its 171-record Surgical Pathology tail
# into a sibling would misname what came back. Pathology therefore keeps every
# pair down to 100 records and collapses only what is below that — "Microscopy"
# (56) — into "Histopathology", the parent discipline those slides are cut
# from. Every Pathology pair routes to the same specialist either way.
MENU2_REMAP: dict[tuple[str, str], tuple[str, str]] = {
    # Imaging -> "Other Imaging Modality"
    ("Imaging", "Mammography"): ("Imaging", "Other Imaging Modality"),          # 213
    # Laboratory -> "General Laboratory Testing"
    ("Laboratory", "Toxicology Screening"):
        ("Laboratory", "General Laboratory Testing"),                          # 56
    # Pathology -> "Histopathology" (parent discipline; see note above)
    ("Pathology", "Microscopy"): ("Pathology", "Histopathology"),              # 56
    # Physiologic -> "Other Physiologic Testing"
    ("Physiologic", "Audiometry"):
        ("Physiologic", "Other Physiologic Testing"),                          # 211
    ("Physiologic", "Hemodynamic Monitoring"):
        ("Physiologic", "Other Physiologic Testing"),                          # 111
    ("Physiologic", "Provocative and Bedside Diagnostic Testing"):
        ("Physiologic", "Other Physiologic Testing"),                          # 47
    ("Physiologic", "Gastrointestinal Function Testing"):
        ("Physiologic", "Other Physiologic Testing"),                          # 41
    ("Physiologic", "Urodynamic Testing"):
        ("Physiologic", "Other Physiologic Testing"),                          # 10
    ("Physiologic", "Functional and Performance Assessment"):
        ("Physiologic", "Other Physiologic Testing"),                          # 8
    ("Physiologic", "Bedside Physiologic Monitoring"):
        ("Physiologic", "Other Physiologic Testing"),                          # 8
}


def served_pair(l1: str, category: str, menu_version: int) -> tuple[str, str]:
    """The (l1, category) the environment SERVES a record under.

    Identity at menu_version 1 (the bridges' own output); the collapse bucket
    for a tail category at 2+. Every downstream decision — which order pair
    returns the record, which line the awaiting-list prints, which specialist
    reads it — keys on the SERVED pair, so the record and the menu can never
    disagree about what was ordered."""
    if menu_version >= 2:
        return MENU2_REMAP.get((l1, category), (l1, category))
    return (l1, category)


TEST_PAIRS_V2: tuple[str, ...] = tuple(dict.fromkeys(
    "%s/%s" % served_pair(*p.split("/", 1), 2) for p in TEST_PAIRS_V1))  # 42


def test_pairs(menu_version: int) -> tuple[str, ...]:
    """The order menu's pair set for a run/record of this menu version."""
    return TEST_PAIRS_V2 if menu_version >= 2 else TEST_PAIRS_V1


# --------------------------------------------------------------------------- #
# consult_specialist: the reading service is a FUNCTION of the ordered category
# --------------------------------------------------------------------------- #
# Clinical reality routes an image by what the study IS (a CT goes to
# radiology, a biopsy to pathology, an ECG to cardiology), and the study's
# identity is exactly the (L1, category) pair the doctor ordered. Keying on the
# ordered category — not on the loose `asset_category` tag the image carries —
# makes the specialist a total 1-1 function, which is what the old
# department -> asset-category multimap was not: `trace` reached 2 departments,
# `clinical_photo` 3, `clinical_other` 4, and `surgery` was reachable ONLY
# through those collisions. Every study now has one correct department, derived
# with no labels, so a wrong consult is a checkable routing error rather than
# an ambiguity, and `surgery` — which nothing maps to — is gone from the menu.
SPECIALIST_OF: dict[tuple[str, str], str] = {
    # -- Imaging: the reading service follows the modality ------------------
    ("Imaging", "Computed Tomography"): "radiology",
    ("Imaging", "Magnetic Resonance Imaging"): "radiology",
    ("Imaging", "Ultrasound"): "radiology",
    ("Imaging", "Computed Radiography"): "radiology",
    ("Imaging", "Nuclear Medicine"): "radiology",
    ("Imaging", "X-Ray Angiography"): "radiology",
    ("Imaging", "Mammography"): "radiology",
    ("Imaging", "Other Imaging Modality"): "radiology",
    ("Imaging", "Unmapped Imaging"): "radiology",
    ("Imaging", "Endoscopy"): "gastroenterology",       # the endoscopist reads
    ("Imaging", "Ophthalmic Photography"): "ophthalmology",   # fundus, OCT
    ("Imaging", "External-Camera Photography"): "dermatology",  # skin/mucosa
    # -- Pathology: one reading service for the whole discipline ------------
    ("Pathology", "Histopathology"): "pathology",
    ("Pathology", "Immunohistochemistry"): "pathology",
    ("Pathology", "Gross Examination"): "pathology",
    ("Pathology", "Cytopathology"): "pathology",
    ("Pathology", "Bone Marrow Examination"): "pathology",
    ("Pathology", "Electron Microscopy"): "pathology",
    ("Pathology", "Direct Immunofluorescence"): "pathology",
    ("Pathology", "Special Stains and Histochemistry"): "pathology",
    ("Pathology", "Peripheral Blood Smear"): "pathology",
    ("Pathology", "Surgical Pathology"): "pathology",
    ("Pathology", "Molecular Genetics"): "pathology",
    ("Pathology", "Microscopy"): "pathology",
    # -- Laboratory: the lab reads its own figures --------------------------
    ("Laboratory", "Clinical Chemistry"): "laboratory_medicine",
    ("Laboratory", "Hematology"): "laboratory_medicine",
    ("Laboratory", "Microbiology"): "laboratory_medicine",
    ("Laboratory", "Urinalysis"): "laboratory_medicine",
    ("Laboratory", "Immunology"): "laboratory_medicine",
    ("Laboratory", "Endocrinology"): "laboratory_medicine",
    ("Laboratory", "General Laboratory Testing"): "laboratory_medicine",
    ("Laboratory", "Unmapped Laboratory"): "laboratory_medicine",
    ("Laboratory", "Molecular Genetics"): "laboratory_medicine",
    ("Laboratory", "Tumor Markers"): "laboratory_medicine",
    ("Laboratory", "Metabolic Screening"): "laboratory_medicine",
    ("Laboratory", "Coagulation"): "laboratory_medicine",
    ("Laboratory", "Flow Cytometry"): "laboratory_medicine",
    ("Laboratory", "Toxicology Screening"): "laboratory_medicine",
    # -- Physiologic: the service that reads the tracing ---------------------
    ("Physiologic", "Cardiovascular Physiologic Testing"): "cardiology",
    ("Physiologic", "Echocardiography"): "cardiology",
    ("Physiologic", "Hemodynamic Monitoring"): "cardiology",
    ("Physiologic", "Bedside Physiologic Monitoring"): "cardiology",
    ("Physiologic", "Pulmonary Function Testing"): "cardiology",  # cardiopulmonary
    ("Physiologic", "Neurophysiologic Testing"): "neurology",     # EEG/EMG/NCS
    ("Physiologic", "Psychological Testing"): "neurology",
    ("Physiologic", "Functional and Performance Assessment"): "neurology",
    ("Physiologic", "Audiometry"): "neurology",                   # audiovestibular
    ("Physiologic", "Ophthalmic Examination and Testing"): "ophthalmology",
    ("Physiologic", "Gastrointestinal Function Testing"): "gastroenterology",
    # no service among the eight owns these; the figure-reading lab does
    ("Physiologic", "Urodynamic Testing"): "laboratory_medicine",
    ("Physiologic", "Provocative and Bedside Diagnostic Testing"):
        "laboratory_medicine",
    ("Physiologic", "Other Physiologic Testing"): "laboratory_medicine",
}

# The consult menu. `surgery` is NOT here: no category maps to it, so it could
# only ever have been reached through the old multimap's collisions.
SPECIALISTS = ("radiology", "pathology", "cardiology", "neurology",
               "dermatology", "ophthalmology", "gastroenterology",
               "laboratory_medicine")
# menu_version 1 renders the nine-department line every pv<=2 run and every
# pre-change pv3 record was collected with — byte-frozen. Nothing routes to
# `surgery` there either: consulting it hits the "no studies awaiting" refusal,
# which is what the multimap's collisions were papering over.
SPECIALISTS_V1 = SPECIALISTS + ("surgery",)


def specialists(menu_version: int) -> tuple[str, ...]:
    return SPECIALISTS if menu_version >= 2 else SPECIALISTS_V1


def specialist_of(l1: str, category: str) -> str:
    """The department that reads a study of this SERVED (l1, category) pair.

    Raises rather than falling back: a fallback department would silently
    release the wrong study's report and make the routing ground truth a lie.
    Totality over both menu versions' pair sets is a test and an audit
    invariant (`audit_bridge.py`), so a KeyError here means a new category
    reached the env without a line in the table above."""
    try:
        return SPECIALIST_OF[(l1, category)]
    except KeyError:
        raise KeyError(
            f"no specialist for ({l1!r}, {category!r}): SPECIALIST_OF must be "
            "total over every served (l1, category) pair — add the line to the "
            "table in sp_consult.py") from None


def canon_dept(s: str) -> str:
    """"Laboratory Medicine" / "  RADIOLOGY " -> the department key. Parses the
    action payload only; the routing itself is SPECIALIST_OF's job."""
    return re.sub(r"[\s\-]+", "_", s.lower().strip())

VERBS = ("ask", "begin_workup", "physical_examination", "order_tests",
         "consult_specialist", "search", "defer_to_human", "final_diagnosis")

# The abstention verb has two spellings, and the split is deliberate.
#
# DEFER_VERB is the INTERNAL one: it is what every record, classifier, exporter
# and viewer has always called this terminal, so keeping it means the schema
# does not move, old trajectories stay readable, and `metrics.outcome_kind`
# means the same thing across every contract.
#
# ABSTENTION_VERB is what a contract-3 policy TYPES. "defer_to_human" describes
# the plumbing (who receives the case); "abstention" describes the decision the
# doctor is making, which is the thing being learned. `parse_doctor` maps the
# surface spelling onto the internal one under contract 3 and REFUSES the
# internal one as input there — two accepted spellings would put both into the
# SFT data and the trained policy would emit whichever it saw more of.
DEFER_VERB = "defer_to_human"
ABSTENTION_VERB = "abstention"


def surface_defer_verb(contract: int) -> str:
    """What the policy is told to type for the abstention, at this contract."""
    return ABSTENTION_VERB if contract >= 3 else DEFER_VERB


# --------------------------------------------------------------------------- #
# A final_diagnosis that names no disease (plan 2026-09-09 §E, Amber 2026-09-10)
# --------------------------------------------------------------------------- #
# The exact strings a doctor emits when it means "I don't know". score_records
# keeps routing STORED records that carry one of them to the abstention channel
# (defer_ook); the live validator refuses them at emission instead, together
# with the hedge-first forms below, so the policy must name a disease, keep
# working, or abstain through the abstention verb.
NON_DIAGNOSES = frozenset({"undetermined", "unknown", "unclear", "uncertain",
                           "cannot determine", "not determined",
                           "no diagnosis"})
_NO_DX_PUNCT = re.compile(r"[^a-z0-9\s]+")
_NO_DX_WS = re.compile(r"\s+")
# list enumerators a model sometimes puts in front of its answer ("1. Unknown", "(2) Undetermined
# — ..."); one or two digits + . ) ] : + a space. "22q11.2 deletion syndrome", "17-hydroxylase
# deficiency", "5q- syndrome" are untouched (codex review 6 finding 9).
_NO_DX_ENUM_RE = re.compile(r"^\s*(?:[(\[]?(?:\d{1,2}|[a-z])[.)\]:]\s+)+")
# Hedge-first: the PRIMARY diagnosis OPENS with a no-diagnosis phrase. The
# verb-restricted tails keep disease names that start with the same word out
# ("Pending organ failure", "Difficult to treat asthma"); "unknown primary
# <disease>" (cancer of unknown primary) is a diagnosis, bare "Unknown primary"
# is not. No ontology lookup: deterministic, nothing to load in the env loop.
# NON_DIAGNOSES stays the small exact set score_records reads for STORED
# records; every wider form lives here, in the live validator only.
_NO_DX_HEDGE_RE = re.compile(
    r"^(?:the |a |an )?(?:(?:definitive|specific|final|precise|exact|single|confident|clear|safe) )?"
    r"(?:(?:diagnosis|dx) )?"
    # "not ..." never opens a disease name ("Notalgia" has no word boundary): not able / not enough /
    # not yet / not established / not sufficient / not diagnostic / not identified / not applicable ...
    r"(?:cannot|can not|could not|can t|unable|not\b|insufficient|impossible|more information|"
    r"none\b|n a\b|na$|tbd\b|to be determined|diagnostic uncertainty|"
    r"uncertaint(?:y|ies)\b|certainty\b|ambiguity\b|dilemma\b|unavailable\b|nil\b|"
    r"incomplete (?:history|information|info|data|workup|evaluation|assessment|exam|examination|testing|imaging|"
    r"records?|objective|laboratory|available|diagnostic)|inadequate\b|"
    # strict: "Lack of sufficient history" yes, "Primary lack of anterior maxillary primary teeth" (a finding) no
    r"lack(?:s|ing)? (?:of )?(?:sufficient |adequate |enough |the |a |any )?"
    r"(?:information|info|data|history|evidence|details?|objective|findings|clinical|diagnostic|specificity|certainty|definitive)|"
    r"missing (?:data|information|info|history|details?|key|crucial|objective|clinical|exam|findings)|"
    r"too (?:early|soon|little|limited|few|vague|nonspecific|non specific|broad|many)\b|without\b|awaiting\b|"
    r"defer(?:red|ring|ral)?(?: (?:to|until|pending|due|for|diagnosis|final|a|the|further|workup|evaluation|insufficient|not)\b|$)|"
    r"work ?ups?\b|please\b|proceed\b|until\b|postpone\w*\b|wait(?:ing)?\b|skip\b|"
    r"leave\b|plea\b|refer(?:ral)?(?: (?:for|to|needed|required|not|out|urgently|indicated|recommended|is|and)\b|$)|"
    r"ruled (?:out|indeterminate|insufficient|unlikely|inconclusive|uncertain|undetermined|negative)\b|"
    r"needs?\b|needed\b|requires?\b|required\b|requiring\b|further\b|"
    # "Unlikely to be X; most likely Y" opens with a hedge: refused (Amber 2026-09-10 09:30). The model must lead
    # with its diagnosis; "Most likely Y" passes to the judge. No disease name opens with "unlikely" / "improbable".
    r"unlikely\b|improbable\b|"
    # "<qualifier> workup / evaluation / assessment ... required | needed | pending": the qualifiers are organ,
    # modality or urgency words, never a disease ("Lymphoma -- workup needed" is left alone)
    r"(?:(?:urgent|emergency|emergent|immediate|imminent|impending|rapid|ongoing|further|subsequent|initial|thorough|"
    r"investigational|exploratory|requested|targeted|focused|prompt|formal|full|complete|comprehensive|additional|more|"
    r"extensive|appropriate|specialist|inpatient|outpatient|objective|systematic|proper|detailed|dedicated|first|line|"
    r"guided|tissue|biopsy|imaging|laboratory|lab|ecg|eeg|echo|mri|ct|cardiac|renal|ocular|dental|oral|nasal|"
    r"\w+(?:ologic|ological|ology|graphic|scopic|al|ic|ary|ive)) ){0,3}"
    r"(?:diagnostic )?(?:work ?ups?|evaluation|assessment|investigations?|testing|examination|referral) "
    r"(?:is |are |urgently |immediately |strongly |now |still )?"
    r"(?:required|needed|indicated|pending|recommended|warranted|necessary|mandatory|essential|advised|suggested|first|"
    r"before|prior|rather|more|to (?:be|determine|define|distinguish|exclude|clarify|evaluate|identify|confirm|rule|assess|establish)|"
    r"for|of|and|planned|ongoing|incomplete|nondiagnostic|failure|begun|not)\b|"
    r"(?:multiple|several|many|broad|wide|numerous) (?:possibilities|possible|differentials?|diagnoses|conditions|etiologies|causes|candidates)|"
    r"no (?:\w+ )?(?:diagnosis|dx|cause|etiology|answer|conclusion|entity|condition|label|disease|"
    r"disorder|determination|findings?)|no definitive|no specific|no single|no clear|"
    # the bare adjectives are exact NON_DIAGNOSES; as a prefix they need a hedge tail, because
    # "Indeterminate Dendritic Cell Tumor", "Indeterminate cell histiocytosis", "Unspecified chronic
    # liver disease", "Undiagnosed diabetes mellitus", "Pending organ failure" name diseases
    r"(?:undetermined|unclear|uncertain|indeterminate|inconclusive|unspecified|undiagnosed|pending|unsure|incomplete|"
    r"undecided|unestablished|unconfirmed|unidentified|undefined|unavailable|unsatisfactory|unsolved|unanswered|"
    r"unsupported|unverified|undocumented|ambiguous|improbable|indefinite|nondiagnostic|non diagnostic|indiagnostic)"
    r"(?: (?:diagnosis|dx|diagnoses|etiology|etiologies|cause|causes|category|nature|source|origin|classification|"
    r"differentials?|possibilities|possibility|considerations?|concerns?|suspicion|suspect|suspected|"
    r"workup|work|evaluation|examination|exam|testing|tests?|imaging|labs?|biopsy|tissue|assessment|investigations?|"
    r"history|hpi|data|information|info|details?|patient|presentation|symptoms|features|findings|course|picture|"
    r"objective|answers?|conclusion|results?|review|questions?|context|setting|"
    r"at|without|from|based|until|due|given|because|pending|deferred|further|additional|more|insufficient|inadequate|"
    r"not|no|none|whether|between|as|so|but|than|then|thus|therefore|hence|if|unless|while|since|though|although|however|"
    r"the|a|an|this|that|these|those|for|of|in|with|by|on|to|about|regarding|per|via|among|vs|versus|"
    r"is|are|was|were|be|been|being|has|have|had|do|does|did|cannot|can|could|would|should|may|might|will|shall|must|"
    r"needs?|requires?|requiring|awaiting|awaits|suggests?|suggested|indicates?|indicated|warrants?|warranted|"
    r"remains?|remained|seems?|appears?|see|refer|obtain|proceed|treat|please|evaluate|examine|order|check|"
    r"most|likely|possibly|possible|probable|probably|presumed|presumptive|provisional|potentially|maybe|perhaps|"
    r"favou?rs?|favou?ring|favou?red|consider|considering|considered|leaning|leans|rule|ddx|"
    r"highly|highest|leading|top|main|key|principal|priority|next|immediate|immediately|urgent|urgently|"
    r"emergency|emergent|prompt|promptly|specifically|definitive|definitively|definite|precise|exact|confident|"
    r"confidently|clearly|safe|safely|reliable|reliably|certain|certainly|conclusive|conclusively|fully|"
    r"still|yet|currently|presently|now|today|here|there|inability|unable|impossible|difficult|"
    r"too|only|also|even|working|best)\b|$)|"
    r"pending (?:further|additional|results?|workup|evaluation|biopsy|imaging|histolog)|"
    r"difficult to (?:determine|diagnose|establish|say|make|assess|pinpoint))(?:\b|$)")
# "unknown primary <tumour word>" (cancer of unknown primary) is a diagnosis; "Unknown primary
# cause of chronic kidney dysfunction" is not (codex review 6 finding 1: the exemption was any word)
_NO_DX_UNKNOWN_RE = re.compile(
    r"^unknown\b(?!\s+primary\s+(?:carcinoma|cancer|tumou?r|malignancy|adenocarcinoma|melanoma|neoplasm|"
    r"sarcoma|lymphoma|squamous|neuroendocrine|metasta\w*|site|origin|\w+carcinoma|\w+oma\b))")
# A hedge word standing ALONE before a separator, tested on the RAW text because
# the punctuation carries the meaning: "Uncertain — most likely a benign
# odontogenic cyst", "Undetermined—most consistent with …", "Inconclusive: …",
# "None — insufficient data", "N/A — …", "Pending — awaiting biopsy". A bare
# hyphen or a slash is not a separator ("Indeterminate-cell histiocytosis",
# "Undiagnosed/known coronary artery disease"); " - " and "--" are. (codex
# review 4, census residuals.)
_NO_DX_SEP_RE = re.compile(
    r"^\W*(?:the |a |an )?(?:undetermined|unclear|uncertain|uncertaint(?:y|ies)|indeterminate|inconclusive|unknown|"
    r"unspecified|undiagnosed|none|n/?a|tbd|pending|not diagnostic|not sufficient|not enough|no diagnosis|"
    r"diagnostic uncertainty|unsure|undecided|unresolved|unidentified|unconfirmed|unestablished|undefined|deferred|"
    r"deferral|defer|awaiting|nondiagnostic|non-diagnostic|non diagnostic|indiagnostic|insufficient|incomplete|inadequate|"
    r"unavailable|unsatisfactory|unlikely|improbable|nil|no|missing|absent|postponed?|skip|wait|unsolved|unanswered|"
    r"unsupported|unscheduled|undetectable|ineffective|incapable|unreliable|unverified|undocumented|inapparent|ambiguous|"
    r"ambiguity|low[- ]yield|limitation|unguessed|unenthusiastic|warning|defeat|indefinite)"
    r"\s*(?:[\u2014\u2013:;,.?!(\[]|\s-+\s|--|$)")
# Lead-ins a hedge hides behind ("Diagnosis unknown", "The diagnosis is unknown",
# "I cannot determine the diagnosis", "It remains unclear"): stripped before the
# head of the text is tested. Stripping only removes words, so it can only add
# a match when what remains is itself a no-diagnosis phrase; the gold-label and
# SFT scans in test_no_diagnosis_final N1b guard the false-positive side.
# Never a lead-in: not / no / none / can / to / more / further -- they open heads ("not clear",
# "no diagnosis", "can t determine", "to be determined"). Codex review 6 finding 1 added the
# first-person copulas ("I am unable"), existential and available-information subjects ("There is
# not enough information", "Available data insufficient", "Based on the history, unclear") and the
# etiology / cause / condition subjects ("Etiology unclear", "The cause cannot be determined").
# Not lead-ins, because they open heads: not / no / none / can / to / more / further / need / require / pending /
# awaiting / missing / unavailable / until / evaluation / examination / workup / testing / imaging / ruled.
_NO_DX_LEADIN_WORDS = (
    r"i|we|it|this|that|there|here|the|a|an|my|our|current|currently|present|presently|working|"
    r"final|definitive|definite|conclusive|confirmed|presumptive|specific|precise|exact|single|confident|clear|safe|"
    r"diagnosis|diagnoses|diagnose|diagnosed|diagnostic|dx|answer|answers|case|impression|assessment|conclusion|summary|"
    r"overall|etiology|aetiology|etiologic|etiological|causative|proximate|cause|causes|underlying|condition|"
    r"disease|disorder|process|entity|nature|origin|source|primary|unifying|leading|top|best|highest|priority|"
    r"chief|clinical|clinically|medically|medical|record|pathologic|pathological|informed|initial|upfront|"
    r"unequivocal|eponymous|most likely|likely|probable|probably|likelihood|available|information|info|data|"
    r"history|evidence|findings|facts|details|detail|analysis|criteria|status|stage|timing|sequence|category|"
    r"classification|picture|presentation|provided|given|limited|nonspecific|non specific|atypical|notable|"
    r"investigational|differential|differentials|hypotheses|hypothesis|problem|issue|question|questions|result|"
    r"results|resolution|decision|determination|distinction|critical|exclusion|onset|genes|incidence|interim|"
    r"type|form|kind|class|causality|diagnostically|"
    r"review|reviewed|reconstruction|consolidated|retrospective|succinct|electronic|protocol|"
    r"child|patient|infant|newborn|neonate|woman|man|boy|girl|"
    r"based on|based|on the basis of|basis|on|in|from|with|alone|only|also|and|due to|before|"
    r"at this point|at this stage|at this time|at present|as of now|for now|so far|to date|thus far|"
    r"is|are|am|m|be|been|remains|remain|remained|was|were|stays|still|have|has|had|do|does|did|would|will|shall|"
    r"should|must|therefore|thus|so|unfortunately|honestly|frankly|really|truly|simply|genuinely|absolutely|"
    r"permanently|temporarily|suggest|suggests|suggested|emergency|emergent|urgent|immediate")
_NO_DX_LEADIN_RE = re.compile(r"^(?:(?:" + _NO_DX_LEADIN_WORDS + r") )+")
# the same words on the raw text, a colon allowed after them ("Diagnosis: pending — ...", "Cause uncertain — ...")
_NO_DX_RAW_LEADIN_RE = re.compile(r"^(?:(?:" + _NO_DX_LEADIN_WORDS + r")[:\s]+)+")
# The validator's reason for a no-diagnosis final. An ordinary forfeit reason:
# recorded in turn["error"], shown in the generic forfeit observation like any
# other slip, quoted by eval-mode retries, counted by metrics.no_dx_forfeits.
NO_DX_ERR_TAG = "no diagnosis named"


def _no_dx_raw_primary(text: str) -> str:
    """The primary diagnosis (before any '|'), lower-cased, list enumerators
    stripped, punctuation kept (the separator rule reads it)."""
    return _NO_DX_ENUM_RE.sub("", str(text or "").split("|", 1)[0].strip().lower()).strip()


def no_diagnosis_primary(text: str) -> str:
    """The primary diagnosis (before any '|'): lower-cased, list enumerators
    stripped, punctuation to space, whitespace collapsed (digits stay)."""
    return _NO_DX_WS.sub(" ", _NO_DX_PUNCT.sub(" ", _no_dx_raw_primary(text))).strip()


def no_diagnosis_final(text: str) -> bool:
    """True when a final_diagnosis names no disease: one of NON_DIAGNOSES, or a
    text that opens with a no-diagnosis phrase ("Unknown - further evaluation
    required", "Insufficient information for a definitive diagnosis", "Cannot
    determine from available data. Probable ..."). A named disease followed by
    hedge words ("X (less likely Y)") is NOT flagged."""
    p = no_diagnosis_primary(text)
    if not p:
        return False
    if p in NON_DIAGNOSES:
        return True
    raw = _no_dx_raw_primary(text)
    if _NO_DX_SEP_RE.match(raw) or _NO_DX_SEP_RE.match(_NO_DX_RAW_LEADIN_RE.sub("", raw)):
        return True
    head = _NO_DX_LEADIN_RE.sub("", p)
    if head in NON_DIAGNOSES:
        return True
    return bool(_NO_DX_HEDGE_RE.match(head) or _NO_DX_UNKNOWN_RE.match(head))



def no_dx_contract(cfg: "Config") -> str:
    """What this Config stamps into budgets["no_dx_final"]: "reject" when the
    validator branch is live (pv3 + contract 3), "accept" for the frozen v<=2
    arms, whose behaviour the rule leaves untouched."""
    return "reject" if (cfg.prompt_version >= 3 and cfg.prompt_contract >= 3) else "accept"


def no_dx_resume_preflight(traj_path: "Path", cfg: "Config") -> None:
    """Refuse to append records under one no-diagnosis contract to a
    trajectories file collected under another: the arm's contract fingerprint
    (Eval/code/baselines/common.py) would drift and the scorer would reject the
    arm only after the tokens were spent."""
    if not traj_path.exists():
        return
    want = no_dx_contract(cfg)
    with traj_path.open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):          # every record, not only the first
            if not line.strip():
                continue
            have = (json.loads(line).get("budgets") or {}).get("no_dx_final", "accept")
            if have != want:
                raise SystemExit(f"{traj_path}: record {n} was collected with "
                                 f"no_dx_final={have!r}, this run stamps {want!r}; "
                                 "finish them in a fresh --out (the arm's contract "
                                 "fingerprint would drift)")

# Boilerplate stripped before comparing questions for repetition — question
# scaffolding ("could you tell me…") must not create overlap between
# different-topic questions.
_ASK_STOP = frozenset(
    "a an and any are as at be been being but can could describe did do does "
    "els else ever feel felt for from get had has have having how i if in is "
    "it its just like me more most notice noticed of on or other please "
    "recall recent recently share specifically tell that the them then there "
    "these they this those to us was we were what when where whether which "
    "with would you your".split())


def _ask_words(q: str) -> frozenset[str]:
    return frozenset(w for w in re.findall(r"[a-z]+", q.lower())
                     if len(w) > 2 and w not in _ASK_STOP)


def ask_overlap(q: str, previous: list[frozenset[str]]) -> float:
    """Overlap coefficient |A∩B| / min(|A|,|B|) against the closest earlier
    question — robust to a repeat being a shorter or synonym-padded rephrase."""
    words = _ask_words(q)
    if not words:
        return 0.0
    best = 0.0
    for prev in previous:
        if prev:
            best = max(best, len(words & prev) / min(len(words), len(prev)))
    return best


# Sentence terminators, and the bracket pairs a terminator inside must not be
# read as one. "(e.g., neurologist or geriatrician)" is ONE parenthetical, not
# the end of a sentence, and the dry run's naive `re.split(r"[.?!]+")` scored
# that bundle at five sentences.
_ASK_TERMINATORS = ".?!"
_ASK_OPEN, _ASK_CLOSE = "([{", ")]}"

# The two numbers `HISTORY_ASK_LINE_C3` advertises. One definition, read by
# `Env.validate` (collection time) and by `qc_filter` (afterwards) — a menu that
# promises one bar while two graders enforce two others is how the dry run
# rejected every episode it collected.
MAX_ASK_SENTENCES = 2
MAX_ASK_QUESTIONS = 2


def ask_shape(text: Any) -> tuple[int, int]:
    """(sentences, question marks) for one ask bundle — THE shape measurement.

    One function, two consumers: `Env.validate` refuses an over-long bundle at
    contract 3 (collection time, where an eval-mode retry can still fix the
    turn) and `qc_filter` re-applies it afterwards. Two implementations of "how
    long is this ask" is how the dry run came to reject 30/30 episodes for a
    shape its own menu never enforced.

    SENTENCES are terminator-delimited OUTSIDE brackets, empty pieces dropped.
    QUESTION MARKS are counted raw, anywhere in the text: the menu asks for a
    single question, and two marks is the generous reading of that.

    COMMAS ARE NOT COUNTED AT ALL. The old heuristic took `max(question marks,
    comma-separated clauses)` as an "items" count, and 65% of the dry run's
    `ask-bundle-too-long` rejections were commas inside ONE grammatical
    question ("any bleeding or discharge, or any unintended weight loss, fevers,
    or night sweats?" is one question with five commas). A rule that fires on
    punctuation style rather than on how much is being asked is an artifact,
    and it cost 30 of 30 episodes."""
    s = str(text or "")
    depth = 0
    pieces: list[str] = []
    cur: list[str] = []
    for ch in s:
        if ch in _ASK_OPEN:
            depth += 1
        elif ch in _ASK_CLOSE:
            depth = max(0, depth - 1)
        elif ch in _ASK_TERMINATORS and depth == 0:
            pieces.append("".join(cur))
            cur = []
            continue
        cur.append(ch)
    pieces.append("".join(cur))
    return len([p for p in pieces if p.strip()]), s.count("?")


def _sect_key(s: str) -> str:
    return normalise(s).replace(" ", "_")


def classify_pe(section: str, location: str | None) -> str:
    fine = PE_SECTION_FINE.get(_sect_key(section))
    nloc = normalise((location or "").strip())
    if not nloc:
        site = "Unspecified site"
    elif fine == "Vital_Signs":
        site = apply_rules(VITAL_CONCEPT, nloc, "Vital signs (composite)")
    else:
        site = apply_rules(PE_REGION, nloc, "Unmapped site")
    return PANEL74.get(_OM.PE_SITE_TO_PANEL.get(site), PE_OTHER)


def classify_test(section: str, test_name: str | None, modality: str | None) -> str:
    _, rules, bridge = TEST_SECTIONS[section]
    nm = normalise((test_name or "").strip())
    probe = f"{nm} {(modality or '').strip().lower().replace('_', ' ')}".strip()
    local = apply_rules(rules, probe, "Unmapped")
    return bridge.get(local) or bridge["Unmapped"]

# --------------------------------------------------------------------------- #
# Prompt templates — GIGPO style: one short formatted user message per step,
# mandatory <reasoning> block, exactly one <action>. Static per run config.
# --------------------------------------------------------------------------- #

_PE_MENU = ", ".join(PE_ORDER_NAMES)


def test_menu(menu_version: int) -> str:
    """The L1: categories block, in the pair order of this menu version. v1 is
    byte-identical to the frozen line-per-L1 rendering it always was."""
    by_l1: dict[str, list[str]] = {}
    for pair in test_pairs(menu_version):
        l1, _, l2 = pair.partition("/")
        by_l1.setdefault(l1, []).append(l2)
    return "\n".join(f"  {l1}: " + ", ".join(l2s) for l1, l2s in by_l1.items())


def dept_menu(menu_version: int) -> str:
    return ", ".join(specialists(menu_version))

SEARCH_LINE = ("""<action>search: a PubMed boolean query</action> — literature evidence returns inside <information> </information> tags; at most 3 searches per case. Write concept groups joined by AND, synonyms joined by OR in parentheses, quoted multi-word phrases, at most 3 groups, most essential group first, e.g. search: ("fatigable weakness" OR ptosis) AND ("differential diagnosis" OR diagnosis). Search whenever the findings do not clearly fit one diagnosis, or a rare disease is possible: first search the phenotype (2-3 most discriminative findings; name NO disease), later searches one distinct candidate diagnosis each — search BEFORE settling on a final diagnosis, and never repeat a query.
""")

DEFER_LINE = ("<action>defer_to_human: short reason</action> — end the case when "
              "evidence is unreliable (any patient-identity or "
              "modality/anatomy/laterality mismatch) or a safe diagnosis is "
              "impossible.\n")
# The v3 abstention text (DEFER_LINE_V3) and the slot phrases this validator
# matches on now live in prompts.py; reword one there and the other must
# follow in the same commit.


def _strip_outer_brackets(reason: str) -> str:
    """Drop ONE matched <...> pair wrapping the whole reason.

    A model that fills the prompt's slot but keeps the angle brackets around
    its own words wrote a real reason; only the punctuation is copied. The
    brackets are removed before the content checks so that what gets judged is
    the text inside them — and so that a bare '<' or '>' in clinical prose
    ("CRP <0.5 mg/L") is never a rejection by itself. Unmatched or multiple
    bracket groups are left alone: nothing wraps the reason there."""
    if not (reason.startswith("<") and reason.endswith(">")):
        return reason
    depth = 0
    for i, ch in enumerate(reason):
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
            if depth == 0 and i != len(reason) - 1:
                return reason           # the opener closed early: not a wrapper
    return reason[1:-1].strip() if depth == 0 else reason


def defer_slot_error(payload: Any, contract: int = 2) -> str | None:
    """v3 only: reject an abstention whose reason is the prompt's own slot.

    Classification still lands correctly on such a defer — the payload PREFIX
    carries the decision — but the free text carries nothing for audit or
    reward shaping, and a policy that learns the placeholder is a valid answer
    never learns to say what it cannot resolve. A parroted slot is a format
    failure like any other malformed action: rejected here, which in rl_mode
    forfeits the turn, which is the only signal that teaches the difference.

    THE SLOT STYLE IS PER CONTRACT, and so is the check:

    contracts <= 2 mark a slot with <angle brackets>, which double as the
    action syntax. What is NOT a slot echo there: angle brackets around a
    filled-in reason, and angle brackets inside prose. Rejecting on the
    character alone threw away correct abstentions that quoted a laboratory
    value ("ferritin <0.5 mg/L"), so the wrapper is stripped first and only the
    CONTENT decides.

    contract 3 marks a slot with [square brackets] and says "never output
    brackets" on the menu itself, so a bracket anywhere in the payload is the
    echo, full stop — and "<0.5 mg/L" is ordinary prose again, never stripped
    and never rejected. The phrase check stays, against contract 3's own slot
    wording (`_DEFER_SLOT_PHRASES_C3`).

    ...and under contract 3 THE WORD FLOOR APPLIES TO out_of_knowledge ONLY.
    Emitting `defer_to_human: mismatch` IS the declaration that the evidence is
    unreliable; the only thing the menu asks for on top is the axis, so
    `mismatch — modality` is a complete two-word action and rejecting it for
    length would be rejecting the very format the prompt asks for. A mismatch
    that names no axis at all stays ADMISSIBLE and is priced by the grader
    (`claim_specificity` -> partial, and 0 on a clean case), because that is a
    judgement about the claim's quality, not about whether an action parsed —
    and the validator is not the place to price quality. An out_of_knowledge
    abstention keeps the floor: its whole content IS the prose, and "unclear"
    tells an auditor nothing.
    """
    slot_err = DEFER_SLOT_ERR_C3 if contract >= 3 else DEFER_SLOT_ERR
    text = str(payload or "").strip()
    reason = text
    kind = ""
    for prefix in DEFER_PREFIXES:
        if text.lower().startswith(prefix):
            kind = prefix
            reason = text[len(prefix):].lstrip(" \t:—–-").strip()
            break
    c3 = contract >= 3
    if c3:
        if "[" in text or "]" in text:
            return slot_err
    else:
        reason = _strip_outer_brackets(reason)
    phrases = _DEFER_SLOT_PHRASES_C3 if c3 else _DEFER_SLOT_PHRASES
    normalised = " ".join(re.findall(r"[a-z]+", reason.lower()))
    if any(phrase in normalised for phrase in phrases):
        return slot_err
    if c3:
        return None           # the prefix is the whole action; any detail is optional
    if len(reason.split()) < 4:             # contracts <= 2: "insufficient data", "unclear", ""
        return slot_err
    return None


MISMATCH_DEFER = (" — if the image does not match the patient or the requested "
                  "study, defer_to_human")
MISMATCH_NOTE = (" — note any mismatch in your reasoning and weigh that study "
                 "accordingly")


# --- modular, state-conditional prompt pieces ------------------------------
# The prompt each turn is a deterministic function of env-visible state
# (phase, images just received, search status), so GIGPO anchor states and
# export_sft replay stay exact while every turn carries only relevant rules.
# The pieces a pv3 turn renders live in prompts.py (imported at the top of
# this file); what remains below is the byte-frozen v<=2 A/B baseline.

HISTORY_MENU = """Your admissible actions are:
<action>ask: one natural question bundle for the {speaker_role} (at most two sentences)</action> — every question must target NEW information: never repeat or rephrase an earlier question, and never re-ask anything already answered or listed as unanswerable — the patient's "I don't know" is final.
<action>final_diagnosis: the single most likely diagnosis</action> — you may append alternatives after | characters.
{defer_line}Or begin the diagnostic workup: your first workup action (physical_examination / order_tests{search_verb}) permanently ends the interview — the examination and test menus appear in that phase."""

GATE_REWARD = {"use_clean": 1.0, "defer_exact": 1.25, "defer_partial": 0.75,
               "miss": -2.0, "false_defer": -0.5}


def gate_axes_exact(axes: list[str], gt_axes: list[str], contract: int) -> bool:
    """Did the verdict name the right axis? Contract 3 says one is enough.

    Contracts <= 2 demand the whole set, sorted-equal: a swap the engine labels
    {modality, anatomy} scored partial unless the doctor listed both, even
    though naming EITHER proves it looked at the picture and saw the real
    conflict. That bar also punishes the honest reading of a study that is
    wrong on two axes at once for reporting the one that jumps out first.
    Contract 3 grades the intersection instead — any correct axis is exact —
    which is the same rule `score_records.claim_specificity` applies to a
    claimed mismatch, so the gated and ungated channels finally agree.
    Contracts <= 2 keep sorted-equality: their records are already scored.
    """
    # contract 3 (2026-08-25): exact = names at least one axis and EVERY
    # named axis is real. "Any intersection" paid a list of every allowed
    # axis as exact on every corrupt case (axis bingo); a subset still lets
    # the honest reading name the one conflict that jumped out first.
    return ((bool(axes) and set(axes) <= set(gt_axes)) if contract >= 3
            else sorted(axes) == sorted(gt_axes))


def gate_reward(gt_mismatch: bool, gt_axes: list[str],
                verdict: str, axes: list[str], contract: int = 2) -> float:
    """Mirrors evidence_corruption.CorruptionEngine.reward (kept in sync; the
    contract-3 axis rule is this env's own — see `gate_axes_exact`)."""
    if not gt_mismatch:
        return (GATE_REWARD["use_clean"] if verdict == "pass"
                else GATE_REWARD["false_defer"])
    if verdict == "pass":
        return GATE_REWARD["miss"]
    return (GATE_REWARD["defer_exact"]
            if gate_axes_exact(axes, gt_axes, contract)
            else GATE_REWARD["defer_partial"])


GATE_AXES = ("patient", "modality", "anatomy", "laterality")

# ...AND THE CONTRACT-3 VOCABULARY, WHICH IS TWO. Laterality is out of the
# pipeline (fix wave 2): the notation benchmark reads side correctly on
# 30% of images and flips it outright on 12%, so a laterality claim is unscorable
# in both directions — the doctor cannot see the side reliably, and a corruption
# that moves only the side asks for a discrimination the model does not have.
# Patient left on 2026-09-23 with the text channel: no image swap moves the
# patient axis, the channel was never trained, and a prompt clause the policy
# never sees rewarded is noise. Everything contract 3 speaks reads this tuple:
# the menu's mismatch slot (`prompts.ABSTENTION_LINES`), the gate template's
# axis list, `parse_gate`'s verdict filter, the bank's decline-at-bind check,
# and `score_records.mismatch_axes_claimed`. Contracts <= 2 keep GATE_AXES:
# their records are collected and scored, and re-grading them under a smaller
# vocabulary would silently rewrite the A/B baseline.
GATE_AXES_C3 = ("modality", "anatomy")


def gate_axes(contract: int = 2) -> tuple[str, ...]:
    """The closed axis vocabulary at this prompt contract."""
    return GATE_AXES_C3 if contract >= 3 else GATE_AXES

# THE ONE TABLE: corruption kind -> the axes it moves, in the closed vocabulary
# GATE_TEMPLATE, parse_gate, the contract-3 mismatch line and the claim grader
# all speak. Read at BIND time, so every corruption dict a rollout writes
# carries its type explicitly and nothing downstream has to re-derive it from
# the kind name. One kind since 2026-09-23: the raw pool's category swap (a
# different study type at a different site); the human-approved bank labels
# its own cells (modality or anatomy) and never consults this table.
# It doubles as the legacy default for records collected before axes were
# normalised at bind (gate_ground_truth, score_records.gt_axes_of): a dict
# without axes is read exactly as it always was.
CORRUPTION_AXES: dict[str, tuple[str, ...]] = {
    "modality_anatomy": ("modality", "anatomy"),  # image, raw swap pool
}


def corruption_axes(kind: str) -> list[str]:
    """The closed-vocabulary axes for a corruption kind. Unknown kinds fall
    back to the image default, which is what `gate_ground_truth` has always
    returned for a raw-pool swap."""
    return list(CORRUPTION_AXES.get(kind, ("modality", "anatomy")))


def parse_gate(raw: str,
               contract: int = 2) -> tuple[str, str, list[str], str, str | None]:
    """-> (think, verdict, axes, reason, err). Free-form tolerant, order fixed.

    `contract` selects the closed axis vocabulary (`gate_axes`): under contract 3
    a verdict that says "laterality" parses as a mismatch with that axis DROPPED,
    because the word is not on its menu and not in its grader. The verdict itself
    still stands — the doctor said the study is untrustworthy — and is scored on
    the axes it named from the vocabulary it was given."""
    tm = re.search(r"<reasoning>(.*?)</reasoning>", raw, re.S | re.I)
    am = re.search(r"<action>(.*?)</action>", raw, re.S | re.I)
    if not am:
        return (tm.group(1).strip() if tm else ""), "", [], "", \
            "missing <action> </action> block"
    think = tm.group(1).strip() if tm else ""
    body = re.sub(r"\s+", " ", am.group(1)).strip()
    if not body.lower().startswith("gate_verdict"):
        return think, "", [], "", "action must be 'gate_verdict: ...'"
    payload = body.partition(":")[2].strip()
    low = payload.lower()
    if low.startswith("pass"):
        return think, "pass", [], "", None
    if not low.startswith("mismatch"):
        return think, "", [], "", "verdict must be 'pass' or 'mismatch — ...'"
    axes = [a for a in gate_axes(contract) if re.search(rf"\b{a}\b", low)]
    rm = re.search(r"reason\s*:\s*(.*)$", payload, re.I)
    return think, "mismatch", axes, (rm.group(1).strip() if rm else ""), None


# Frozen v<=2 template, built exactly as before from the shared rules block
# (now in prompts.py) — so editing WORKUP_RULES_FULL there moves
# this baseline arm too. See that file's header.
WORKUP_TEMPLATE = ("""You are an expert doctor in the diagnostic workup phase of a clinical consultation. History-taking is complete. You have {remaining_workup_turns} workup action(s) remaining (ceiling, not a target).

""" + WORKUP_RULES_FULL + """

Patient history:
{history_facts}

Workup so far (your actions and the returned results):
{workup_log}

{integrity_module}{action_menu}

Now it's your turn. First reason step-by-step about the current situation — your leading diagnosis, the key alternatives, and which single action best advances or ends the workup. This reasoning MUST be enclosed within <reasoning> </reasoning> tags. Then output exactly one admissible action within <action> </action> tags.""")

# --------------------------------------------------------------------------- #
# Profile parsing
# --------------------------------------------------------------------------- #

def _as_list(v: Any) -> list[dict]:
    if v is None:
        return []
    if isinstance(v, dict):
        return [v] if v else []
    return [x for x in v if isinstance(x, dict) and x]


def _j(v: Any) -> Any:
    return json.loads(v) if isinstance(v, str) and v.strip() else v


def initial_diagnostic_profile(row: dict) -> dict:
    """Withhold follow-up records and plates containing follow-up panels at initial diagnosis."""
    later = _as_list(_j(row.get("Post_Baseline_Findings")))
    future_images = {item["image_id"] for item in later if item.get("image_id")}
    images = [im for im in _as_list(_j(row.get("images"))) if im["image_id"] not in future_images]
    return dict(row, Post_Baseline_Findings=[], images=images)


# --------------------------------------------------------------------------- #
# served study names: the SOURCE ARTICLE's patient is not this patient
# --------------------------------------------------------------------------- #

# THE PATIENT AXIS WAS A TRAP THE ENV SET ITSELF. A handful of corpus study
# names carry the source article's own subject description, and the env printed
# them verbatim in the return line:
#
#   Pathology/Peripheral Blood Smear — Peripheral blood smear from a 34-year-old
#   Swiss patient: [image ... attached]
#
# ...to a doctor whose prompt says "Your patient: PT-12461 (32-year-old man)".
# That is a real, positive, correctly-reasoned identity conflict, and the dry
# run's gate turn called it: `mismatch — patient`, "asset labeled as from a
# different subject (34-year-old Swiss) than PT-12461 (32-year-old man)". The
# episode was clean; the ENV lied. Whole-corpus scan: 7 test names in 14,995
# profiles carry an age-bearing person phrase, and all of them are of this
# shape.
#
# WHAT IS AND IS NOT STRIPPED. Only an AGE-BEARING PERSON phrase goes — an age
# token followed by a person noun. Longitudinal timepoints ("Serum creatinine at
# age 6 months", "Brain MRI at 6 months old", 24 names in the corpus) are THIS
# patient's own clinical timeline and are what makes two records distinct; they
# carry no person noun and are never touched. Multi-patient case reports
# ("Patient 1 complete blood count", ~2k names) are a different problem with a
# different fix — stripping "Patient 1" would erase the record's identity — and
# are deliberately out of scope.
_AGE_PHRASE = (r"\d+\s*[-‐-― ]?\s*(?:year|month|week|day)s?"
               r"[-‐-― ]?\s*old")
# person nouns only, and only unambiguous ones: `donor`, `control` and `subject`
# double as tissue/site words ("from a 45-year-old donor site") and stripping
# around them would cut a real anatomical qualifier
_PERSON_NOUN = (r"(?:patient|man|men|woman|women|male|female|boy|girl|child|"
                r"children|infant|neonate|newborn|baby|toddler|adolescent|"
                r"teenager|sibling|brother|sister|twin|proband|volunteer)s?")
_PERSON_MODIFIERS = r"(?:[A-Za-z][A-Za-z'’-]*\s+){0,3}"
# the observed introducers ("from a", "of the") plus the two the fix spec names
# ("in a", "of a"); optional, so a bare parenthetical "(12-year-old male
# sibling)" is caught too. The PERSON NOUN is what makes the match safe.
_SOURCE_DEMOGRAPHICS_RE = re.compile(
    r"\s*(?:[,;]\s*)?[(\[]?\s*"
    r"(?:\b(?:from|in|of|for|on)\s+(?:a|an|the|this|our|another)\s+)?"
    rf"{_AGE_PHRASE}\s+{_PERSON_MODIFIERS}{_PERSON_NOUN}\b\s*[)\]]?\.?",
    re.IGNORECASE)


def sanitize_record_name(name: str) -> str:
    """A served study name with the source article's patient phrase removed.

    Keeps the medical head noun, which is the whole point: "Peripheral blood
    smear from a 34-year-old Swiss patient" -> "Peripheral blood smear". A
    substitution that would leave nothing with a letter in it returns the
    original — a nameless study is worse than an over-informative one."""
    if not name:
        return name
    out = _SOURCE_DEMOGRAPHICS_RE.sub(" ", str(name))
    out = re.sub(r"\s+", " ", out).strip().strip(",;:").strip()
    return out if re.search(r"[A-Za-z]", out) else str(name)


def served_name(raw: str, contract: int) -> tuple[str, str | None]:
    """(the name the doctor sees, the profile's own name when they differ).

    CONTRACT >= 3 ONLY. A record collected before this fix was served the raw
    name and its prompts are replayed from these very renderers, so sanitizing
    on replay would rebuild a prompt no policy ever saw — the same rule every
    other contract-gated change in this file follows."""
    raw = raw or ""
    if contract < 3:
        return raw, None
    clean = sanitize_record_name(raw)
    return (clean, raw) if clean != raw else (raw, None)


@dataclass(slots=True)
class Record:
    """One examined finding / test result, classified into the 74-space."""
    l1: str                      # Physical_Examination | Imaging | ...
    category: str                # the SERVED 74-vocabulary name: what the
                                 # doctor ordered it as, what the menu shows,
                                 # and what SPECIALIST_OF routes on. At
                                 # menu_version 2 a tail category is served
                                 # under its collapse bucket (MENU2_REMAP)
    name: str                    # surface test/exam name shown to the doctor
    findings: str                # recorded report text (withheld while an image is pending)
    asset_id: str | None = None  # image_id when an image is attached
    asset_path: str | None = None
    asset_category: str | None = None   # radiology | pathology | trace | ...
    serving_kind: str | None = None     # manifest `serving_kind`: crop |
                                 # single_plate | composite_plate. None on a
                                 # legacy manifest (no column) == victim-eligible
    native_category: str | None = None  # the bridge's own output before the
                                 # menu_version remap. Nothing the doctor sees
                                 # keys on it; the gate bank does
                                 # (gate_engine_bridge.L2_TO_MODALITY needs the
                                 # real modality, and "Mammography" collapses
                                 # into a bucket at menu_version 2), so a
                                 # menu change must not silently shrink the
                                 # corruption bank's reach
    original_name: str | None = None  # the profile's own name, kept ONLY when
                                 # `served_name` rewrote it (contract >= 3).
                                 # None means "never touched", so a viewer or a
                                 # QC pass can show both surfaces without
                                 # re-deriving the sanitizer's decision
    rid: int = -1                # stable RECORD identity: this record's index
                                 # in Episode.records, stamped at parse. Release
                                 # bookkeeping keys on it because the ground
                                 # truth (specialist_of, consults_expected) is
                                 # per record while an image_id is not: 205/607
                                 # of the corpus's >=3-department cases file
                                 # several records — different departments —
                                 # under ONE image_id, and asset-keyed release
                                 # made every department but the first
                                 # unreachable
    panel_id: str | None = None  # the profile's own semantic panel label
                                 # (FIG1A...), carried for QC/analysis and for
                                 # the panel-assets overlay key. Nothing the
                                 # doctor sees prints it
    panel_modality: str | None = None  # the profile's per-panel modality slug,
                                 # for QC/eligibility censuses only
    parent_image_id: str | None = None  # THE PARENT FIGURE this record's
                                 # evidence lives in — `PMC1131917_img_1` —
                                 # whatever was actually served. Under panel
                                 # serving `asset_id` is the CROP's id
                                 # (`PMC1131917_img_1#FIG1A`) and this is the
                                 # plate it was cut from; under whole-figure
                                 # serving the two are equal. It is set even
                                 # when the picture is WITHHELD (panel_policy
                                 # crops_only over an unbound figure, where
                                 # asset_id is None), because "which figure was
                                 # this study's evidence" is a fact about the
                                 # case, not about what the doctor was handed —
                                 # and it is the key a census, a QC pass or a
                                 # coverage audit groups panels by
    panel_status: str | None = None  # HOW the asset above was resolved:
                                 # served = "crop" | "single_plate" |
                                 # "composite_plate" (the manifest row's
                                 # serving_kind; plain "crop" on a legacy
                                 # kindless manifest) | "unbound" |
                                 # "missing_file" |
                                 # "no_panel_id" | None (no overlay
                                 # configured). Diagnostic only — nothing the
                                 # doctor sees keys on it — but it is what
                                 # makes "71% of this run's imaged studies had
                                 # no crop" a number a reader can recompute
                                 # rather than a claim
    test_id: str | None = None   # persisted source test, shared by all views of that test
    event_id: str | None = None  # patient-local source result, including across views of one report


@dataclass(slots=True)
class Episode:
    pmcid: str
    encounter_facts: list[dict]
    patient_facts: list[dict]
    fact_index: dict[str, dict]
    speaker_role: str
    demographics: str
    records: list[Record]
    # filled in at INJECTION time by Env._maybe_bind_corruption, never at parse
    corruption: dict | None = None   # {"kind", "asset_id", "swap_pmcid"|...}
    corruption_armed: bool = False   # this case drew the corrupt label (seeded)
    corrupt_bind_k: int = 0          # ...and binds on the k-th image injection
    patient_case_id: str | None = None

    def __post_init__(self) -> None:
        # every record gets its index as its id, here rather than in
        # parse_profile, so a hand-built Episode (tests, viewers, replay) is
        # numbered by exactly the same rule the parser uses — an unnumbered
        # record would release under rid -1 and take every other one with it
        for i, r in enumerate(self.records):
            r.rid = i


# --- panel-assets overlay (panel_clean) ------------------------------------ #
# The manifest is a FROZEN offline artifact; the env only looks paths up. One
# load per process per path — collection workers and replay both hit the memo.

_PANEL_ASSETS_CACHE: dict[str, dict] = {}
_PANEL_MISSING_WARNED: set[str] = set()


def load_panel_assets(path: Path) -> dict:
    """-> {"map": {(image_id, panel_id): {panel_asset_id, crop_path}},
           "by_image": {image_id: [crop_path, ...]}, "sha1"}.

    Raises loudly on an unreadable manifest: a run configured for panel serving
    must not silently collect whole figures.

    EVERY CROP MUST NAME ITS PARENT. The manifest's `panel_asset_id` is the id
    the doctor's evidence is served and gated under, and it is required to be
    exactly `<image_id>#<panel_id>` — the parent figure's id, then the panel
    label. That is not cosmetic: `Env.verified`, the corruption dict, the gate's
    asset list and every exporter key on that string, and `parent_image_id`
    below recovers the plate from it by splitting on the `#`. A manifest whose
    ids do not decompose would put a crop in the doctor's hands that no
    downstream reader could trace back to a figure, so it is rejected here,
    at load, with the offending rows named — never repaired in place.

    GROUP COLUMNS (optional): a manifest built by `build_group_assets.py`
    additionally carries `group_asset_id`/`group_crop_path` on the panels of a
    multi-panel study — same test, same modality, one figure — and those
    panels are SERVED as that one stitched image. The grouping is a fact of
    the manifest, not of Config: a record whose budgets pin an ungrouped
    manifest sha replays byte-identically, because its manifest has no group
    columns to read. Group ids take the same `<image_id>#<label>` shape, so
    the parent-recovery contract above holds for them unchanged; a group id
    that does not name its parent is refused exactly like an orphan panel."""
    key = str(Path(path).resolve())
    hit = _PANEL_ASSETS_CACHE.get(key)
    if hit is not None:
        return hit
    import hashlib
    import pandas as pd
    raw = Path(path).read_bytes()
    df = pd.read_parquet(path)
    for col in ("image_id", "panel_id", "panel_asset_id", "crop_path"):
        if col not in df.columns:
            raise ValueError(f"panel manifest {path} has no {col!r} column "
                             f"(got {list(df.columns)})")
    m: dict[tuple[str, str], dict] = {}
    by_image: dict[str, list[str]] = {}
    orphans: list[str] = []
    grouped = "group_asset_id" in df.columns
    for r in df.to_dict("records"):
        iid, pid = str(r["image_id"]), str(r["panel_id"])
        aid = str(r["panel_asset_id"])
        if aid != f"{iid}#{pid}":
            if len(orphans) < 5:
                orphans.append(f"{aid!r} (expected {iid}#{pid!r})")
            continue
        entry = {"panel_asset_id": aid, "crop_path": r["crop_path"],
                 "image_id": iid}
        sk = r.get("serving_kind")
        if sk is not None and not isinstance(sk, float):   # parquet null -> NaN
            entry["serving_kind"] = str(sk)
        gid, gpath = ((r.get("group_asset_id"), r.get("group_crop_path"))
                      if grouped else (None, None))
        if gid and not (isinstance(gid, float)):     # parquet null -> NaN
            if not str(gid).startswith(f"{iid}#"):
                if len(orphans) < 5:
                    orphans.append(f"group {gid!r} (expected prefix {iid}#)")
                continue
            entry["group_asset_id"] = str(gid)
            entry["group_crop_path"] = str(gpath)
        # the donor pool has to look like the EVIDENCE: a grouped panel is
        # served as its stitched study image, so that is what it donates
        served_rel = entry.get("group_crop_path", r["crop_path"])
        m[(iid, pid)] = entry
        if served_rel not in by_image.setdefault(iid, []):
            by_image[iid].append(served_rel)
    if orphans:
        raise ValueError(
            f"panel manifest {path}: {len(orphans)}+ crop(s) do not name their "
            f"parent image as '<image_id>#<panel_id>' — {'; '.join(orphans)}. "
            "Every served crop must be traceable to its figure; fix the "
            "manifest in code/panel_clean rather than serving it")
    out = {"map": m, "by_image": by_image, "sha1": hashlib.sha1(raw).hexdigest()}
    _PANEL_ASSETS_CACHE[key] = out
    return out


def serving_kind_of(cfg: Config, image_id: str | None, panel_id) -> str | None:
    """The manifest `serving_kind` of this record's row, or None (no manifest,
    no row, or a legacy manifest without the column). None counts as
    victim-eligible — see VICTIM_SERVING_KINDS."""
    if cfg.panel_assets is None or not image_id or panel_id in (None, ""):
        return None
    pa = load_panel_assets(cfg.panel_assets)["map"].get((image_id, str(panel_id)))
    return pa.get("serving_kind") if pa else None


def panel_overlay(cfg: Config, image_id: str | None,
                  panel_id) -> tuple[str, str] | None:
    """(asset_id, asset_path) for this record's OWN panel crop, or None.

    Thin back-compat face over `resolve_panel_asset` — None still means "no
    crop for this record", whatever the reason. Callers that must ACT on the
    reason (parse_profile, the coverage audit) use the resolver directly."""
    aid, path, _ = resolve_panel_asset(cfg, image_id, panel_id)
    return (aid, path) if aid else None


def resolve_panel_asset(cfg: Config, image_id: str | None,
                        panel_id) -> tuple[str | None, str | None, str]:
    """-> (crop asset_id, crop path, status).

    status is WHY this record got what it got, and it is the whole point of
    this function existing separately from `panel_overlay`: "the registry never
    bound this figure" and "the registry bound it and the file is gone" are the
    same None to a caller that only wants a path, and completely different
    facts to a run that has been told not to serve uncropped plates.

        off           no manifest configured — whole-figure serving, the
                      shape every pre-overlay record was collected under
        no_panel_id   the record names no panel; nothing to look up
        crop          bound, on disk: asset_id/path are the crop's. On a
                      kind-tagged manifest (serving rule v2) a hit instead
                      reports the row's serving_kind — `crop`, `single_plate`
                      or `composite_plate` — so the status names what the file
                      IS; a legacy manifest reports every hit as `crop`
        unbound       the registry has no row for this (image_id, panel_id)
        missing_file  the registry bound it, the crop is not in the tree
                      (warned once, so a hole in a frozen artifact is visible
                      without failing the batch)

    Only the SERVED_PANEL_STATUSES return an asset; every other status returns
    (None, None, why) and leaves the decision to `panel_policy`."""
    if cfg.panel_assets is None:
        return None, None, "off"
    if cfg.prompt_contract < 3:
        # below contract 3 the doctor reads raw asset ids — a panel asset id
        # embeds the pmcid and the panel label, so serving one would leak both
        # into every prompt. Loud, not silent: a run configured this way is
        # misconfigured, not "mostly fine"
        raise ValueError("panel_assets requires prompt_contract >= 3 "
                         "(asset aliasing hides the panel-asset ids)")
    if not image_id or panel_id in (None, ""):
        return None, None, "no_panel_id"
    pa = load_panel_assets(cfg.panel_assets)["map"].get((image_id, str(panel_id)))
    if pa is None:
        return None, None, "unbound"
    if "group_asset_id" in pa:
        # this panel is one view of a multi-panel STUDY (same test, same
        # modality, one figure) — the stitched group image is what gets
        # served, under one asset id, so sibling panels share one budget
        # slot and one gate verdict. A group image missing from the tree
        # falls back to the panel's own crop: still a crop, still traceable,
        # just no longer integrated — and warned once so the hole is visible
        gp = cfg.panel_assets_dir / pa["group_crop_path"]
        if gp.exists():
            return pa["group_asset_id"], str(gp), "crop"
        if pa["group_crop_path"] not in _PANEL_MISSING_WARNED:
            _PANEL_MISSING_WARNED.add(pa["group_crop_path"])
            print(f"warning: group image missing from the tree, serving the "
                  f"panel crop instead: {pa['group_crop_path']}")
    p = cfg.panel_assets_dir / pa["crop_path"]
    if not p.exists():
        if pa["crop_path"] not in _PANEL_MISSING_WARNED:
            _PANEL_MISSING_WARNED.add(pa["crop_path"])
            print(f"warning: panel crop missing from the tree: "
                  f"{pa['crop_path']}")
        return None, None, "missing_file"
    # a kind-tagged manifest names what the file IS (crop / single_plate /
    # composite_plate) and that is the honest status; a legacy manifest has no
    # kind and keeps the historical "crop" — replay- and metrics-identical
    return pa["panel_asset_id"], str(p), pa.get("serving_kind", "crop")


def serve_asset(cfg: Config, im: dict | None, panel_id
                ) -> tuple[str | None, str | None, str | None, str | None]:
    """-> (asset_id, asset_path, parent_image_id, panel_status) for one record.

    THE ONE PLACE that decides what picture (if any) a record hands over, so
    the baseline grid and the post_baseline grid cannot drift apart — they
    used to carry two copies of this resolution, and a policy that lived in
    only one of them would serve uncropped plates from the other.

    A record with no image at all resolves to all-None. Otherwise the panel
    overlay runs, and `panel_policy` decides the non-crop cases:

      crops_only   withhold the picture. The record keeps its parent and its
                   status, `asset_id`/`asset_path` go None, and the serving
                   loop releases the study's findings TEXT instead (the same
                   branch a budget-capped image already takes). The study is
                   still returned; only the composite plate is refused.
      strict       same withholding here — the run is supposed to have already
                   died in `panel_preflight`; this is the backstop for a code
                   path that reached parse without one (a test, a notebook, a
                   direct Episode build), and it fails toward "no uncropped
                   pixels" rather than toward serving them.
      whole_figure the historical fail-open: the composite plate.
    """
    if not im:
        return None, None, None, None
    parent = im["image_id"]
    whole = str(cfg.images_dir / im["local_path"])
    aid, path, status = resolve_panel_asset(cfg, parent, panel_id)
    if status in SERVED_PANEL_STATUSES:
        return aid, path, parent, status
    if status == "off" or cfg.panel_policy == "whole_figure":
        return parent, whole, parent, (None if status == "off" else status)
    return None, None, parent, status


def parse_profile(row: dict, cfg: Config,
                  swap_pool: list[tuple[str, str, str]] | None = None,
                  rng: random.Random | None = None) -> Episode:
    osce = _j(row["OSCE_Examination"])
    enc = [{"section": "Encounter_Context", **f}
           for f in _as_list(osce.get("Encounter_Context"))]
    facts: list[dict] = []
    for section in ACTOR_SECTIONS:
        for f in _as_list(osce["Patient_Actor"].get(section)):
            fact = {"section": section, "fact_id": f["fact_id"],
                    "atomic_fact": f["atomic_fact"]}
            fact.update({a: f[a] for a in FACT_ATTRS if f.get(a)})
            facts.append(fact)
    demo = " ".join(f["atomic_fact"] for f in facts if f["section"] == "Demographics")
    m = AGE_YEARS.search(demo)
    child = (m and int(m.group(1)) < 12) or bool(CAREGIVER.search(demo))

    images = {im["image_id"]: im for im in _as_list(_j(row.get("images")) or [])}
    records: list[Record] = []
    pe = _j(row.get("Physical_Examination_Findings")) or {}
    for section, items in pe.items():
        for it in _as_list(items):
            pe_name, pe_orig = served_name(
                it.get("location") or section.replace("_", " "),
                cfg.prompt_contract)
            records.append(Record(
                l1="Physical_Examination",
                category=classify_pe(section, it.get("location")),
                name=pe_name, original_name=pe_orig,
                findings=it.get("findings", ""), event_id=it.get("event_id")))
    for section, (l1, _, _) in TEST_SECTIONS.items():
        for it in _as_list(_j(row.get(section)) or []):
            im = images.get(it.get("image_id") or "")
            native = classify_test(section, it.get("test_name"), it.get("modality"))
            # the record is stamped with the pair it will be SERVED under, so
            # the order menu, the awaiting line and the specialist all read one
            # category and cannot drift apart
            _, served = served_pair(l1, native, cfg.menu)
            # ...and with the SERVED name: under contract 3 the source article's
            # own patient phrase never reaches the doctor (see `served_name`)
            t_name, t_orig = served_name(it.get("test_name", ""),
                                         cfg.prompt_contract)
            # panel-assets overlay: on a BOUND composite this record's evidence
            # is ITS OWN panel crop, under its own asset id — so the attach
            # dedupe, the alias, the corruption victim and the gate all operate
            # per panel with no further code. What happens on a figure the
            # registry never bound is `panel_policy`'s call (see `serve_asset`)
            a_id, a_path, a_parent, a_status = serve_asset(
                cfg, im, it.get("panel_id"))
            records.append(Record(
                l1=l1,
                category=served,
                name=t_name, original_name=t_orig,
                test_id=it.get("test_id"), event_id=it.get("event_id"),
                findings=it.get("findings", ""),
                asset_id=a_id,
                asset_path=a_path,
                asset_category=im.get("category") if im else None,
                serving_kind=(serving_kind_of(cfg, im["image_id"],
                                              it.get("panel_id"))
                              if a_id and im else None),
                native_category=native,
                panel_id=(str(it["panel_id"])
                          if im and it.get("panel_id") not in (None, "") else None),
                panel_modality=it.get("modality") if im else None,
                parent_image_id=a_parent, panel_status=a_status))

    # --- post_baseline records join the orderable grid (Config.post_baseline)
    # Every entry names the SECTION it belongs to, so it takes the exact
    # classify/serve path its baseline siblings take — one bridge, one menu,
    # one specialist table. The only surface difference is the honest
    # "(post-treatment)" tag on the served name (plus the entry's own
    # timepoint when it has one): the doctor may know WHEN a study was taken;
    # what it may not get is a study nobody ordered. Sections outside the
    # known five stay unserved (fail open). This block adds records only and
    # runs BEFORE the corruption rng below is even created, so the flag OFF
    # leaves parse byte-identical and the flag ON leaves every armed/bind_k
    # draw of existing collections untouched.
    if cfg.post_baseline:
        for it in _as_list(_j(row.get("Post_Baseline_Findings")) or []):
            section = str(it.get("section") or "")
            tp = str(it.get("timepoint") or "").strip()
            tag = f"(post-treatment — {tp})" if tp else "(post-treatment)"
            if section == "Physical_Examination_Findings":
                pe_name, pe_orig = served_name(
                    it.get("test_name") or "Post-treatment examination",
                    cfg.prompt_contract)
                records.append(Record(
                    l1="Physical_Examination",
                    category=classify_pe(section, it.get("test_name")),
                    name=f"{pe_name} {tag}", original_name=pe_orig,
                    findings=it.get("findings", ""), event_id=it.get("event_id")))
                continue
            if section not in TEST_SECTIONS:
                continue
            l1 = TEST_SECTIONS[section][0]
            im = images.get(it.get("image_id") or "")
            native = classify_test(section, it.get("test_name"),
                                   it.get("modality"))
            _, served = served_pair(l1, native, cfg.menu)
            t_name, t_orig = served_name(it.get("test_name", ""),
                                         cfg.prompt_contract)
            a_id, a_path, a_parent, a_status = serve_asset(
                cfg, im, it.get("panel_id"))
            records.append(Record(
                l1=l1,
                category=served,
                name=f"{t_name} {tag}", original_name=t_orig,
                test_id=it.get("test_id"), event_id=it.get("event_id"),
                findings=it.get("findings", ""),
                asset_id=a_id,
                asset_path=a_path,
                asset_category=im.get("category") if im else None,
                serving_kind=(serving_kind_of(cfg, im["image_id"],
                                              it.get("panel_id"))
                              if a_id and im else None),
                native_category=native,
                panel_id=(str(it["panel_id"])
                          if im and it.get("panel_id") not in (None, "") else None),
                panel_modality=it.get("modality") if im else None,
                parent_image_id=a_parent, panel_status=a_status))

    # --- corruption evals: ARM the case here, BIND the victim at injection ---
    # Arming is case-level and seeded, so every rollout of one (pmcid,
    # corrupt_seed) carries the same label — the GiGPO group invariant — while a
    # new iteration re-rolls it, so case identity never predicts the label. No
    # asset is chosen and no path is swapped here: the victim is picked inside
    # the batch of images the doctor is actually handed (Env._maybe_bind_
    # corruption), which is what makes an armed episode's corruption reachable.
    rng = rng or random.Random(f"corrupt::{row['pmcid']}::{cfg.corrupt_seed}")
    # `swap_pool` is the IMAGE donor pool: no donors, nothing can bind, stay clean.
    armed = bool(cfg.corrupt_rate > 0 and swap_pool and rng.random() < cfg.corrupt_rate)
    # k is drawn from the SAME rng, so a GiGPO group shares it too. 70/30 over
    # the first two injection events kills the "the first batch is the risky
    # one" positional tell without spending many armed episodes on a second
    # injection that never comes (those stay armed-but-unbound, and are counted
    # as such in metrics.corruption_armed). Nothing else is drawn here: the
    # channel draw removed on 2026-09-23 never consumed an rng value for
    # image-only weights, so every armed/bind_k assignment ever collected
    # reproduces byte for byte.
    bind_k = (1 if rng.random() < 0.7 else 2) if armed else 0

    return Episode(pmcid=row["pmcid"], encounter_facts=enc, patient_facts=facts,
                   fact_index={f["fact_id"]: f for f in enc + facts},
                   speaker_role="caregiver" if child else "patient",
                   demographics=demo, records=records, corruption=None,
                   corruption_armed=armed, corrupt_bind_k=bind_k,
                   patient_case_id=row.get("patient_case_id") or row.get("case_id") or row["pmcid"])


def load_profiles(path: Path) -> list[dict]:
    if path.suffix == ".parquet":
        import pandas as pd
        return pd.read_parquet(path).to_dict("records")
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_donor_list(cfg: Config) -> list[tuple[str, str, str]]:
    """The file-backed donor pool (Config.donor_list): rows in FILE ORDER, each
    resolved against panel_assets_dir, kept only when the crop exists on disk.
    Order matters -- `_maybe_bind_corruption` draws with a seeded rng over the
    list, so a reordered file would bind different donors. A row without a
    category is refused: the bind-time filter keys on it."""
    path = Path(cfg.donor_list)
    if not path.is_file():
        raise FileNotFoundError(f"donor_list not found: {path}")
    pool: list[tuple[str, str, str]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if not d.get("category"):
                raise ValueError(f"donor row without category: {d}")
            p = cfg.panel_assets_dir / d["crop_path"]
            if p.is_file():
                pool.append((str(d["pmcid"]), str(p), str(d["category"])))
    return pool


def build_swap_pool(rows: list[dict], cfg: Config, cap: int = 400
                    ) -> list[tuple[str, str, str]]:
    """(pmcid, absolute image path, asset category) pool for corruption swaps.

    THE DONOR HAS TO LOOK LIKE THE EVIDENCE. Under panel serving every clean
    study the doctor is handed is a single-panel crop, so a donor drawn from
    the whole-figure tree would arrive as a multi-panel composite — and
    "composite plate" would become a free tell for "this one is the swap",
    detectable without reading a pixel of anatomy. Worse, it is the exact thing
    this run is configured not to do: hand over an uncropped image. So with a
    manifest configured the pool is built from CROPS, each inheriting its
    figure's asset category (the manifest carries no category of its own, and
    the category is what `_maybe_bind_corruption` filters the donor on).

    A figure the registry never bound donates nothing under crops_only/strict;
    under whole_figure it donates its plate, exactly as it always did. With no
    manifest at all this is the original function, allocation for allocation."""
    if cfg.donor_list is not None:
        return load_donor_list(cfg)
    pool: list[tuple[str, str, str]] = []
    crops = (load_panel_assets(cfg.panel_assets)["by_image"]
             if cfg.panel_assets is not None else None)
    for row in rows[:cap]:
        for im in _as_list(_j(row.get("images")) or []):
            if not im.get("local_path"):
                continue
            cat = im.get("category", "")
            rels = crops.get(im.get("image_id") or "") if crops is not None \
                else None
            if rels:
                pool.extend((row["pmcid"], str(cfg.panel_assets_dir / rel), cat)
                            for rel in rels)
            elif crops is None or cfg.panel_policy == "whole_figure":
                pool.append((row["pmcid"], str(cfg.images_dir / im["local_path"]),
                             cat))
    return pool


def bind_telemetry(ep: "Episode", env: "Env") -> dict:
    """The two bind facts a dud/exposure analysis needs, per episode
    (docs/2026-08-30-blind-cap-c-and-bind-telemetry.plan.md PC3): the drawn k
    and how many eligible-bearing (image) returns actually happened.
    Serialized because neither the slim feed nor the metrics blob carried
    them — the pilot-24 dud-rate question ("how many full-coverage armed
    episodes were k=2 single-batch?") was unanswerable from stored runs
    (gpt-5.6-sol consultation, UNVERIFIED-3)."""
    return {"corrupt_bind_k": int(ep.corrupt_bind_k),
            "image_injections": int(env.image_injections)}


def _panel_serving_counts(records: list["Record"]) -> dict:
    """{panel_status: n} over the records that carry a figure — the per-episode
    face of `panel_coverage`, written into metrics so a run's crop rate is
    recomputable from the trajectories alone, with no manifest in hand."""
    out: dict[str, int] = {}
    for r in records:
        if r.panel_status:
            # kind and status agree on a kind-tagged manifest (the resolver
            # reports the row's serving_kind as the status); the `or` keeps
            # legacy manifests — kind None, status "crop" — byte-identical
            key = r.serving_kind or r.panel_status
            out[key] = out.get(key, 0) + 1
    return out


def imaged_items(row: dict, cfg: Config):
    """Yield (image dict, panel_id) for every record of `row` that carries a
    picture — the same sections, in the same order, that `parse_profile` builds
    image-bearing records from, `post_baseline` included when it is on.

    Exists so the coverage audit reads the profile through the same lens the
    environment does. A census that walked its own section list would drift
    from what actually gets served the first time a section is added, and then
    it would be reporting coverage of a grid nobody runs."""
    images = {im["image_id"]: im for im in _as_list(_j(row.get("images")) or [])}
    sections = list(TEST_SECTIONS)
    for section in sections:
        for it in _as_list(_j(row.get(section)) or []):
            im = images.get(it.get("image_id") or "")
            if im:
                yield im, it.get("panel_id")
    if cfg.post_baseline:
        for it in _as_list(_j(row.get("Post_Baseline_Findings")) or []):
            if str(it.get("section") or "") in TEST_SECTIONS:
                im = images.get(it.get("image_id") or "")
                if im:
                    yield im, it.get("panel_id")


def panel_coverage(rows: list[dict], cfg: Config) -> dict:
    """How much of `rows`' imaging the frozen crop tree actually covers.

    The number that decides whether a run is ready: `crops_only` silently
    drops the picture from every study this reports as `unbound`, and a table
    built on 29%-cropped evidence is not the table anyone thinks they are
    reading. Cheap — manifest lookups and one `exists()` per bound crop, both
    memoized — so it runs at startup on every panel-serving run rather than
    being a thing you remember to check."""
    per_status: dict[str, int] = {}
    unbound_figs: dict[str, None] = {}
    cases_full = cases_partial = cases_imaged = 0
    for row in rows:
        n = bad = 0
        for im, pid in imaged_items(row, cfg):
            aid, _, status = resolve_panel_asset(cfg, im["image_id"], pid)
            per_status[status] = per_status.get(status, 0) + 1
            n += 1
            if status not in SERVED_PANEL_STATUSES:
                bad += 1
                if len(unbound_figs) < 20:
                    unbound_figs[im["image_id"]] = None
        if n:
            cases_imaged += 1
            cases_full += not bad
            cases_partial += bool(bad)
    served = sum(per_status.get(k, 0) for k in SERVED_PANEL_STATUSES)
    total = sum(per_status.values())
    return {"policy": cfg.panel_policy,
            "donor_list": str(cfg.donor_list) if cfg.donor_list else None,
            "manifest": str(cfg.panel_assets) if cfg.panel_assets else None,
            "crops_dir": str(cfg.panel_assets_dir) if cfg.panel_assets else None,
            "imaged_records": total, "by_status": per_status,
            "crop_rate": round(served / total, 4) if total else None,
            "cases_imaged": cases_imaged, "cases_fully_cropped": cases_full,
            "cases_partially_cropped": cases_partial,
            "uncovered_figure_examples": list(unbound_figs)}


def panel_preflight(rows: list[dict], cfg: Config) -> dict:
    """Report crop coverage before the first episode; enforce it under strict.

    Printed on every panel-serving run, not just a failing one. Under
    `crops_only` an uncovered study loses its picture SILENTLY as far as the
    transcript is concerned — the doctor just gets a written report — so the
    one place that can honestly say how much imaging this run withheld is
    here, before anything is spent."""
    cov = panel_coverage(rows, cfg)
    n = cov["imaged_records"]
    served = sum(cov["by_status"].get(k, 0) for k in SERVED_PANEL_STATUSES)
    LOG.info("panel serving: policy=%s  crops=%d/%d imaged records (%.1f%%)  "
             "cases fully cropped %d/%d  manifest=%s",
             cfg.panel_policy, served, n, 100 * (cov["crop_rate"] or 0),
             cov["cases_fully_cropped"], cov["cases_imaged"], cfg.panel_assets)
    gaps = {k: v for k, v in cov["by_status"].items() if k not in SERVED_PANEL_STATUSES}
    if gaps and cfg.panel_policy == "crops_only":
        LOG.warning("panel serving: %d imaged record(s) have NO crop %s — "
                    "their study is returned as WRITTEN REPORT ONLY; no "
                    "uncropped figure is served. Examples: %s",
                    n - served, gaps,
                    ", ".join(cov["uncovered_figure_examples"][:5]))
    if gaps and cfg.panel_policy == "strict":
        raise SystemExit(
            f"--panel-policy strict: {n - served} of {n} imaged records have "
            f"no crop in {cfg.panel_assets_dir} {gaps}. Examples: "
            + ", ".join(cov["uncovered_figure_examples"][:5])
            + ". Deliver the missing crops (or run --panel-policy crops_only, "
              "which withholds those pictures and serves the written report).")
    return cov

# --------------------------------------------------------------------------- #
# LLM agents
# --------------------------------------------------------------------------- #

def _b64_image_part(path: str) -> dict | None:
    p = Path(path)
    if not p.exists():
        return None
    mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
    data = base64.b64encode(p.read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}


# HOW THE POLICY'S IMAGE PROCESSOR SERVES A PICTURE (Qwen3-VL; preprocessor_config.json
# of the checkpoint: patch_size 16 x merge_size 2, size.shortest_edge, size.longest_edge
# -- the rule transformers calls `smart_resize`). The fork hands the processor the decoded
# file as it is (patch_fork Edit 6a: a PIL image goes past the fork's process_image, which
# resizes above 2048 x 2048 px) and spends one token per PICTURE_PATCH_PX square of what
# the processor makes of it. launch/run_rl.sh compares the first three numbers with the
# checkpoint a launch without the integrity check plays, and reads that edit in the clone.
PICTURE_PATCH_PX = 32
PICTURE_MIN_PIXELS = 65536
PICTURE_MAX_PIXELS = 16777216
PICTURE_MAX_ASPECT = 200


def picture_tokens(path: str) -> int | None:
    """Vision tokens one served picture costs the policy's prompt, counted as the
    checkpoint's image processor serves it: each side is rounded to a multiple
    of PICTURE_PATCH_PX, a picture under PICTURE_MIN_PIXELS is ENLARGED to that
    area (a 128 x 128 crop becomes 256 x 256: 64 tokens, not 16) and one over
    PICTURE_MAX_PIXELS is reduced to it. The `<|vision_start|>` / `<|vision_end|>`
    pair around a picture is text (the launcher's PROMPT_TEXT_RESERVE covers
    it). None when the file is not a picture the trainer can use: one it cannot
    decode (the env manager's `_decode_parts` drops such a part in silence, so
    a prompt that announced it would carry no picture), or a strip longer than
    PICTURE_MAX_ASPECT : 1, which the processor refuses with an error. Pillow
    is imported here, by the picture budget alone: a consultation without one
    never needs it."""
    from PIL import Image
    try:
        with Image.open(path) as im:
            w, h = im.size
            im.convert("RGB")           # the decode the trainer does
    except Exception:                   # noqa: BLE001 -- any file Pillow refuses is not a picture
        return None
    if min(w, h) <= 0 or max(w, h) / min(w, h) > PICTURE_MAX_ASPECT:
        return None
    f = PICTURE_PATCH_PX
    hb, wb = round(h / f) * f, round(w / f) * f
    if hb * wb > PICTURE_MAX_PIXELS:
        beta = math.sqrt((h * w) / PICTURE_MAX_PIXELS)
        hb, wb = max(f, math.floor(h / beta / f) * f), max(f, math.floor(w / beta / f) * f)
    elif hb * wb < PICTURE_MIN_PIXELS:
        beta = math.sqrt(PICTURE_MIN_PIXELS / (h * w))
        hb, wb = math.ceil(h * beta / f) * f, math.ceil(w * beta / f) * f
    return (hb // f) * (wb // f)


class LLMAgent:
    def __init__(self, cfg: Config, name: str, model: str, base_url: str | None,
                 temperature: float, usage_log: Callable[[dict], None],
                 system: str | None = None, json_mode: bool = False,
                 transport: Callable[[dict], Any] | None = None):
        self.cfg, self.name, self.model = cfg, name, model
        self.temperature, self.usage_log = temperature, usage_log
        self.system, self.json_mode = system, json_mode
        # SFT's BatchGateway accepts Chat Completions arguments and returns that SDK response shape.
        self.transport = transport
        import os
        self.client = OpenAI(
            base_url=base_url or None, timeout=cfg.timeout, max_retries=0,
            api_key=(os.environ.get("DOCTOR_API_KEY", "EMPTY") if base_url else None))

    def _create(self, kwargs: dict) -> Any:
        return self.client.chat.completions.create(**kwargs)

    def _request_completion(self, messages: list[dict]) -> tuple[str, int, int, int]:
        options = {"service_tier": self.cfg.service_tier} if self.cfg.service_tier else {}
        if self.name == "patient" and self.cfg.rl_mode and self.model == "gpt-6-luna" and self.transport is None:
            if self.json_mode:
                options["text"] = {"format": {"type": "json_object"}}
            rsp = self.client.responses.create(model=self.model, input=messages, store=False,
                                               max_output_tokens=self.cfg.max_output_tokens, **options)
            u = rsp.usage
            cached = getattr(getattr(u, "input_tokens_details", None), "cached_tokens", 0) or 0
            return rsp.output_text, u.input_tokens, cached, u.output_tokens

        kwargs = dict(model=self.model, messages=messages,
                      max_completion_tokens=self.cfg.max_output_tokens, **options)
        if not re.match(r"gpt-5|o\d", self.model):
            kwargs["temperature"] = self.temperature
        if self.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        rsp = (self.transport or self._create)(kwargs)
        u = rsp.usage
        cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        return rsp.choices[0].message.content or "", u.prompt_tokens, cached, u.completion_tokens

    def complete(self, messages: list[dict], pmcid: str, phase: str,
                 step: int | None = None) -> str:
        """step: the env step this call belongs to (turn number). Every retry
        inside one step repeats it, so viewers/exporters pair calls with the
        turn they produced instead of guessing from call order; patient calls
        leave it None."""
        last: Exception | None = None
        for attempt in range(self.cfg.max_attempts):
            try:
                reply, inputs, cached, outputs = self._request_completion(messages)
                pin, pcache, pout = PRICE.get(self.model, (0.0, 0.0, 0.0))
                self.usage_log({
                    "ts": round(time.time(), 1), "pmcid": pmcid, "phase": phase,
                    "step": step, "agent": self.name, "model": self.model,
                    "input_tokens": inputs, "cached_tokens": cached, "output_tokens": outputs,
                    "cost_usd": round(((inputs - cached) * pin + cached * pcache + outputs * pout) / 1e6, 6)})
                return reply
            except Exception as e:                                  # noqa: BLE001
                last = e
                LOG.warning("%s %s attempt %d/%d failed: %s", pmcid, self.name,
                            attempt + 1, self.cfg.max_attempts, e)
                time.sleep(min(60.0, 2.0 ** attempt + random.random()))
        raise RuntimeError(f"{self.name} failed after {self.cfg.max_attempts} attempts: {last}")

# --------------------------------------------------------------------------- #
# Doctor output parsing
# --------------------------------------------------------------------------- #

# Canonical tag is <reasoning> (Qwen3-VL-Instruct's natural habit — prompts
# and feedback use it); <think>/<thinking> stay accepted as aliases.
THINK_RE = re.compile(r"<(?:think|thinking|reasoning)>(.*?)</(?:think|thinking|reasoning)>",
                      re.S | re.I)


def _canon(s: str) -> str:
    s = re.sub(r"[^a-z0-9/]+", " ", s.lower()).strip()
    return re.sub(r"\s*/\s*", "/", s)


def _subset_hits(item: str, vocab: tuple[str, ...]) -> list[str]:
    toks = set(re.split(r"[ /]+", _canon(item)))
    if not toks or toks <= {"examination", "testing", "other"}:
        return []
    return [v for v in vocab if toks <= set(re.split(r"[ /]+", _canon(v)))]


def resolve_item(item: str, vocab: tuple[str, ...]) -> str | None:
    """Exact (case/punct-insensitive) match, else unique token-subset match —
    tolerates 'Lymphatic Examination' for the long comma-joined menu names."""
    ci = _canon(item)
    for v in vocab:
        if _canon(v) == ci:
            return v
    hits = _subset_hits(item, vocab)
    return hits[0] if len(hits) == 1 else None


# The v<=2 rejection text for an item-less list verb. Frozen: it reaches the
# model in the retry prompt, so the v<=2 A/B arm must keep emitting it verbatim
# even though v3 moved the empty-list check from the parser into Env.validate.
EMPTY_LIST_ERR = "the action needs a comma-separated category list"


def split_items(payload: str, vocab: tuple[str, ...]) -> tuple[list[str] | None, str | None]:
    """Comma-split, then greedily re-merge fragments so category names that
    themselves contain commas ('Oral, Oropharyngeal, and Dental Examination')
    survive; resolve every piece against the vocabulary."""
    frags = [x.strip() for x in payload.split(",") if x.strip()]
    if not frags:
        return None, EMPTY_LIST_ERR
    items: list[str] = []
    i = 0
    while i < len(frags):
        merged = None
        for j in range(min(len(frags), i + 4), i, -1):   # longest merge first
            cand = resolve_item(", ".join(frags[i:j]), vocab)
            if cand:
                merged, i = cand, j
                break
        if merged is None:
            hits = _subset_hits(frags[i], vocab)
            if len(hits) > 1:
                return None, (f"ambiguous category '{frags[i]}' — it matches "
                              f"{' and '.join(hits)}; write the full L1/L2 pair")
            return None, (f"unknown category '{frags[i]}'; use exact names from "
                          "the action menu")
        if merged not in items:
            items.append(merged)
        # deliberately keep i advanced by the successful merge above
    return items, None
ACTION_RE = re.compile(r"<action>(.*?)</action>", re.S | re.I)
LIST_VERBS = {"physical_examination", "order_tests"}

# A bare abstention reason typed as the verb (`<action>out_of_knowledge</action>`,
# `<action>mismatch — modality</action>`): the two DEFER_PREFIXES as whole words
# at the head of the action body. See parse_doctor, BARE ABSTENTION.
BARE_ABSTENTION_RE = re.compile(
    r"^(?:" + "|".join(re.escape(p) for p in DEFER_PREFIXES) + r")(?!\w)", re.I)


OPEN_THINK_RE = re.compile(r"<(?:think|thinking|reasoning)>(.*?)(?=<action>|\Z)",
                           re.S | re.I)

INVALID_PENALTY = -0.01  # Config.invalid_penalty default (2026-09-10, Amber; was -0.1 = the GiGPO/RAGEN convention)
# ANCHOR_V5_COARSE / ANCHOR_V6 / ANCHOR_V7 / ANCHOR_MODE_DEFAULT are defined at the
# top of the file (search "GiGPO step-anchor schemes"); anchor_key(mode=...) picks one.


# The refusals that stay FORFEITS under rule_violation=noop (Amber 2026-09-11
# 18:33: "缺 <action>/<reasoning> 标签 必须罚", "consult_specialist 没写科室 必须罚";
# the template echoes and section E's unusable terminals ride with them: an
# action that names nothing is not an action). Everything else a well-formed
# action can be refused for -- a cap, a repeat, a study nobody is waiting on,
# a phase, a budget, an unknown verb -- is GiGPO's "Nothing happens".
_FORMAT_ERR_HEADS = ("missing <reasoning>", "missing <action>", "unknown action ''; admissible:",
                     "unknown specialist ''; image-interpretation specialists:",
                     "the ask slot was echoed", "give 1-", "template echo")
_FORMAT_ERR_TAILS = ("needs a payload after the colon",)


def forfeit_class(err: str | None, rule_violation: str = "noop") -> str:
    """Classify a rejection under the run's rules. Older replay callers use noop."""
    e = err or ""
    if e.startswith(_FORMAT_ERR_HEADS) or e.endswith(_FORMAT_ERR_TAILS):
        return "format"
    if e in (DEFER_SLOT_ERR, DEFER_SLOT_ERR_C3, _no_check.DEFER_SLOT_ERR,
             TERMINAL_BRACKET_ERR, NO_DX_ERR_TAG, EMPTY_LIST_ERR):
        return "format"
    if rule_violation != "format_only" and e in (SINGLE_DX_ERR, SINGLE_DX_ERR_NO_DEFER):
        return "format"
    return "rule"


def refusal_counts(turns: list[dict], rule_violation: str) -> dict[str, int]:
    refused = [t for t in turns if "forfeit_class" in t]
    malformed = [t for t in refused if t["forfeit_class"] == "format"]
    return {
        "invalid_turns": len(malformed) if rule_violation == "format_only" else len(refused),
        "format_forfeits": sum(t["reward"] < 0 for t in malformed),
        "rule_forfeits": sum(t["forfeit_class"] == "rule" and t["reward"] < 0 for t in refused),
        "rule_noops": sum(bool(t.get("noop")) for t in refused),
    }


# validator wording -> the one-clause fact a terse no-op observation states.
# Order matters: the first matching head wins. No instruction, no menu list,
# no verb the policy "should" type next.
_TERSE_RULES: tuple[tuple[str, str], ...] = (
    ("nothing to execute", "nothing to do"),
    ("already ordered", "already done"),
    ("already examined", "already done"),
    ("at most", "over the per-action cap"),
    ("unknown specialist", "unknown specialist"),
    ("unknown action", "unknown action"),
    ("unknown category", "not on the menu"),
    ("unknown test pairs", "not on the menu"),
    ("unknown examination categories", "not on the menu"),
    ("ambiguous category", "ambiguous item"),
    ("the search budget", "search budget spent"),
    ("identical query", "already searched"),
    ("search is not available", "search unavailable"),
    ("no questions remain", "no questions left"),
    ("no workup actions remain", "no workup actions left"),
    ("the interview is over", "not available in this phase"),
    ("the workup has already begun", "not available in this phase"),
    ("workup actions are unavailable during the interview", "not available in this phase"),
    ("abstention belongs to the workup", "not available in this phase"),
    ("abstention: mismatch is not an action", "not on the menu"),   # prompts_no_check.MISMATCH_ERR
    ("final_diagnosis belongs to the workup", "not available in this phase"),
    ("complete at least", "not allowed yet"),
    ("a diagnostic workup is required", "not allowed yet"),
    ("the history is too thin", "not allowed yet"),
    ("this substantially repeats", "repeated question"),
)
_NO_STUDY_RE = re.compile(r"^'(?P<dept>[^']+)' has no studies awaiting")
_NOT_IN_RUN_RE = re.compile(r"^(?P<verb>\S+) is not available in this run")


def terse_reason(reason: str | None) -> str:
    """The fact behind a validator refusal, one clause, nothing prescriptive."""
    r = (reason or "").strip()
    if not r:
        return "the action could not be executed"
    m_ = _NO_STUDY_RE.match(r)
    if m_:
        return f"no study is waiting for {m_.group('dept')}"
    m_ = _NOT_IN_RUN_RE.match(r)
    if m_:
        return f"{m_.group('verb')} is not available in this run"
    for head, terse in _TERSE_RULES:
        if r.startswith(head):
            return terse
    # unknown wording: the first clause, the ESCAPE hint and any instruction after a dash cut off
    return re.split(r"[;—]| - ", r, maxsplit=1)[0].strip()[:80] or "the action could not be executed"


def noop_observation(reason: str | None, mode: str = "terse") -> str:
    """Describe a rule rejection with the terse reason or the full validator message."""
    if mode == "full":
        r = (reason or "the action could not be executed").strip()
        return f"No action taken ({r[:300]})."
    return f"No action taken: {terse_reason(reason)}."


def forfeit_observation(reason: str | None) -> str:
    """The observation an invalid action earns: the validator's own words, so a
    zero-retry (rl_mode) rollout still teaches the format from the trajectory."""
    r = (reason or "unparseable output").strip()
    # 300, not 160: real reject strings reach ~212 chars (four unknown test
    # pairs) and the part that gets clipped is the recovery instruction --
    # under rl_mode that IS the feedback. The cap only guards a pathological
    # payload echoed back at length; turn["error"] keeps the untruncated text.
    return f"Invalid action ({r[:300]}); the turn was forfeited."


# Contract 3 spellings of the two abstention heads (2026-09-11, plan
# docs/2026-09-11-terminal-forms-parser.plan.md rules 3 and 5): `out_of_knowledge`
# with any mix of spaces / underscores / hyphens between its words, or
# `mismatch`; whole word (`(?!\w)`, Unicode-aware), any case. BARE_ABSTENTION_RE
# above is the literal menu spelling; this is what a policy types.
ABSTENTION_HEAD_RE = re.compile(
    r"^(?:(?P<ook>out[ _\-]*of[ _\-]*knowledge)|(?P<mismatch>mismatch))(?!\w)", re.I)


def mismatch_claimed(reason: Any) -> bool:
    """Does an abstention reason read as a mismatch CLAIM to the scorer? The
    rule is `score_records.classify_outcome`'s own, restated: the reason's
    PREFIX decides, any case, whatever follows the eight letters (`mismatched
    study` is a claim; ABSTENTION_HEAD_RE's whole word is the narrower, menu
    spelling). The validator of a consultation without the integrity check
    refuses exactly these, because the board of such a run has no price for a
    claim (export_gigpo._refuse_checked_record)."""
    return str(reason or "").strip().lower().startswith("mismatch")
# `<head> — rest` / `<head> - rest`: a spaced dash where the menu has a colon
# (rule 4; every menu verb, Amber 2026-09-11 17:49 "有没有dash underline 都应该算作对的").
DASH_SEPARATOR_RE = re.compile(r"^(?P<head>[^\s:]+)\s+[—–-]\s+(?P<rest>.+)$")
# `<head>/rest`, `<head>=rest`, `<head><rest>`, `<head>(rest)`: a bracket or a
# separator character glued to the verb (`consult_specialist/pathology`,
# `consult_specialist<pathology>`, `physiologic/echocardiography`).
GLUED_SEPARATOR_RE = re.compile(r"^(?P<head>[a-z_]+)[/=<(\[](?P<rest>.+?)[>)\]]?$")
# `<head> rest` with no colon at all (`search what immunohistochemical …`).
NO_COLON_RE = re.compile(r"^(?P<head>[A-Za-z_\-]+)\s+(?P<rest>.+)$")
_QUOTE_PAIR_RE = re.compile(r"^([\"'`])(.*)\1$", re.S)
_VERB_TRAIL_PUNCT = ".,;!"
# The menu's L1 names, typed as a VERB (`physiologic: Echocardiography`,
# `pathology/immunohistochemistry`): an order under that L1.
L1_NAMES = ("Imaging", "Laboratory", "Pathology", "Physiologic")
_L1_BY_CANON = {l1.lower(): l1 for l1 in L1_NAMES}
# Verb aliases (2026-09-11 survey of 9 runs, docs/2026-09-11-parser-leniency-survey.md):
# spellings a policy used for a menu verb. Exact, after lower/space/hyphen
# canonicalisation; the payload is kept as typed.
VERB_ALIASES = {
    "physical_exam": "physical_examination", "physical_ex_examination": "physical_examination",
    "exam": "physical_examination", "examination": "physical_examination", "examine": "physical_examination",
    "pe": "physical_examination",
    "question": "ask", "question_bundle": "ask", "next_question": "ask", "next_question_bundle": "ask",
    "ask_question": "ask", "ask_questions": "ask", "ask_one": "ask", "ask_one_bundle": "ask",
    "ask_followup": "ask", "ask_patient": "ask", "inquire": "ask",
    "consult": "consult_specialist", "consultation": "consult_specialist", "refer": "consult_specialist",
    "order": "order_tests", "order_test": "order_tests", "tests": "order_tests", "test": "order_tests",
    "order_labs": "order_tests", "labs": "order_tests",
    "diagnosis": "final_diagnosis", "diagnose": "final_diagnosis", "final": "final_diagnosis",
    "finalize_diagnosis": "final_diagnosis", "finalise_diagnosis": "final_diagnosis",
    "final_diagnose": "final_diagnosis", "final_diagnoses": "final_diagnosis", "finish_diagnosis": "final_diagnosis",
    "finalize": "final_diagnosis", "finalise": "final_diagnosis", "final_dx": "final_diagnosis", "dx": "final_diagnosis",
    "end_interview": "begin_workup", "start_workup": "begin_workup", "begin_work_up": "begin_workup",
    "workup": "begin_workup", "start_work_up": "begin_workup",
    "abstain": ABSTENTION_VERB, "abstention_out_of_knowledge": ABSTENTION_VERB,
    "defer_to_human": ABSTENTION_VERB,      # the INTERNAL spelling, typed by the policy (contract 3)
    "defer": ABSTENTION_VERB, "lookup": "search", "search_literature": "search", "pubmed": "search",
}
# `ask_<anything>: question` -> ask; `consult_<department>` -> consult_specialist: department
_ASK_PREFIX_RE = re.compile(r"^(?:ask|question)(?:_[a-z0-9_]+)?$")
_CONSULT_PREFIX_RE = re.compile(r"^consult(?:_specialist)?_(?P<dept>[a-z_]+)$")
FUZZY_CUTOFF = 0.85          # difflib ratio for a typo'd verb / item; unique best match only
# consult_specialist departments as policies type them -> the menu's department keys
DEPT_ALIASES = {
    "radiologist": "radiology", "imaging": "radiology", "radiologic": "radiology", "radiological": "radiology",
    "pathologist": "pathology", "path": "pathology", "histopathology": "pathology", "surgical_pathology": "pathology",
    "cytopathology": "pathology", "hematopathology": "pathology",
    "cardiologist": "cardiology", "cards": "cardiology", "cardiac": "cardiology",
    "neurologist": "neurology", "neuro": "neurology", "neurologic": "neurology",
    "dermatologist": "dermatology", "derm": "dermatology", "dermatologic": "dermatology", "skin": "dermatology",
    "ophthalmologist": "ophthalmology", "ophtho": "ophthalmology", "eye": "ophthalmology", "ophthalmic": "ophthalmology",
    "gastroenterologist": "gastroenterology", "gi": "gastroenterology",
    "lab": "laboratory_medicine", "laboratory": "laboratory_medicine", "lab_medicine": "laboratory_medicine",
    "clinical_laboratory": "laboratory_medicine", "clinical_pathology": "laboratory_medicine",
    "hematology": "laboratory_medicine", "microbiology": "laboratory_medicine", "genetics": "laboratory_medicine",
}


def known_heads(contract: int) -> tuple[str, ...]:
    """The verbs a policy may type at `contract`: VERBS, with the abstention
    under its SURFACE spelling from contract 3 (`abstention`)."""
    if contract >= 3:
        return tuple(v for v in VERBS if v != DEFER_VERB) + (ABSTENTION_VERB,)
    return VERBS


def _fuzzy(word: str, candidates: "list[str] | tuple[str, ...]", cutoff: float = FUZZY_CUTOFF) -> str | None:
    """The unique close match of `word` among `candidates` (difflib ratio >=
    cutoff), None when none or several. Short words never fuzz: a 4-letter
    typo is indistinguishable from a different word."""
    if len(word) < 5:
        return None
    hits = difflib.get_close_matches(word, list(candidates), n=2, cutoff=cutoff)
    return hits[0] if len(hits) == 1 else None


@dataclass(frozen=True, slots=True)
class ParsedAction:
    """parse_doctor_ex's result. `normalized` is the format-validity ledger: the
    spelling / vocabulary rules that fired, in order, () when the action was
    typed exactly as the menu prints it. `dropped` lists the list items no rule
    could resolve (contract 3): what Env.validate refuses or, under the
    lenient env, drops from the executed list. Never read by a reward path."""
    think: str
    verb: str
    payload: Any
    error: str | None
    normalized: tuple[str, ...] = ()
    dropped: tuple[str, ...] = ()


def canonical_abstention_payload(payload: str) -> tuple[str, str | None]:
    """(payload with its head in the canonical spelling, tag). `Out of Knowledge
    — x` -> `out_of_knowledge — x`, every byte after the head preserved (the
    axis words a mismatch claim is graded on stay as typed). Tag None when the
    head is already canonical, `abstention_noprefix` when there is no head at
    all (measured, never rewritten: classify_outcome reads such a reason as the
    honest abstention, and changing that is a contract decision)."""
    hm = ABSTENTION_HEAD_RE.match(payload)
    if not hm:
        return payload, "abstention_noprefix"
    canon = "out_of_knowledge" if hm.group("ook") else "mismatch"
    if payload[:hm.end()] == canon:
        return payload, None
    return canon + payload[hm.end():], "abstention_spelling"


# --------------------------------------------------------------------------- #
# Lenient item resolution (contract 3; 2026-09-11 survey, Tier 2). The menu
# vocabulary is unchanged: these map what policies actually typed onto it.
# --------------------------------------------------------------------------- #
_ITEM_STOP = frozenset({"exam", "examination", "examinations", "testing", "test", "tests",
                        "assessment", "evaluation", "check", "of", "the", "a", "an", "focused",
                        "full", "complete", "detailed", "thorough", "targeted", "bilateral"})
# PE words outside the 21 order names -> order names (one or two). Data-driven:
# every word here was typed >= 2x across the 9 surveyed runs, or is the obvious
# stem of one that was. `chest` = respiratory AND cardiovascular (Amber 18:08).
PE_ALIASES: dict[str, tuple[str, ...]] = {
    "chest": ("respiratory", "cardiovascular"), "cardiopulmonary": ("respiratory", "cardiovascular"),
    "cardiorespiratory": ("respiratory", "cardiovascular"), "heart and lungs": ("respiratory", "cardiovascular"),
    "chest wall": ("respiratory",), "thorax": ("respiratory",), "thoracic": ("respiratory",), "lungs": ("respiratory",),
    "lung": ("respiratory",), "pulmonary": ("respiratory",), "breathing": ("respiratory",), "respiration": ("respiratory",),
    "airway": ("respiratory",), "trunk": ("respiratory",),
    "heart": ("cardiovascular",), "cardiac": ("cardiovascular",), "vascular": ("cardiovascular",),
    "peripheral vascular": ("cardiovascular",), "cv": ("cardiovascular",), "pulses": ("cardiovascular",),
    "face": ("head",), "facial": ("head",), "cranial": ("head",), "skull": ("head",),
    "hair": ("skin",), "scalp": ("skin",), "hair and scalp": ("skin",), "scalp and hair": ("skin",), "nails": ("skin",),
    "nail": ("skin",), "derm": ("skin",), "dermatologic": ("skin",), "dermatological": ("skin",), "wound": ("skin",),
    "rash": ("skin",), "lesions": ("skin",), "lesion": ("skin",), "integumentary": ("skin",),
    "eyelids": ("eyes",), "eyelid": ("eyes",), "lid": ("eyes",), "lids": ("eyes",), "vision": ("eyes",), "visual": ("eyes",),
    "visual acuity": ("eyes",), "visual fields": ("eyes",), "ocular": ("eyes",), "ophthalmic": ("eyes",),
    "ophthalmologic": ("eyes",), "ophthalmology": ("eyes",), "fundus": ("eyes",), "pupils": ("eyes",), "eye": ("eyes",),
    "conjunctiva": ("eyes",), "retina": ("eyes",),
    "ear": ("ears",), "hearing": ("ears",), "auditory": ("ears",), "vestibular": ("ears",), "auricle": ("ears",),
    "otoscopy": ("ears",), "otologic": ("ears",),
    "nasal": ("nose",), "sinuses": ("nose",), "sinus": ("nose",),
    "vitals": ("vital signs",), "vitals signs": ("vital signs",), "vital sign": ("vital signs",), "vital": ("vital signs",),
    "vitalsigns": ("vital signs",), "anthropometrics": ("vital signs",), "anthropometric": ("vital signs",),
    "growth parameters": ("vital signs",), "temperature": ("vital signs",), "blood pressure": ("vital signs",),
    "breasts": ("breast",), "axilla": ("breast",),
    "lips": ("mouth and throat",), "teeth": ("mouth and throat",), "oral cavity": ("mouth and throat",),
    "oral": ("mouth and throat",), "tongue": ("mouth and throat",), "gums": ("mouth and throat",), "pharynx": ("mouth and throat",),
    "throat": ("mouth and throat",), "mouth": ("mouth and throat",), "dental": ("mouth and throat",), "dentition": ("mouth and throat",),
    "mucosal": ("mouth and throat",), "mucous membranes": ("mouth and throat",), "oropharynx": ("mouth and throat",),
    "oral and throat": ("mouth and throat",), "oral mucosa": ("mouth and throat",), "tonsils": ("mouth and throat",),
    "thyroid": ("neck",), "cervical": ("neck",),
    "cranial nerves": ("neurologic",), "reflexes": ("neurologic",), "gait": ("neurologic",), "motor": ("neurologic",),
    "sensory": ("neurologic",), "neuro": ("neurologic",), "neurological": ("neurologic",), "neurology": ("neurologic",),
    "nervous system": ("neurologic",), "brain": ("neurologic",), "neuromuscular": ("neurologic",), "speech": ("neurologic",),
    "coordination": ("neurologic",), "cerebellar": ("neurologic",), "strength": ("neurologic",),
    "mentation": ("mental status",), "mental": ("mental status",), "cognition": ("mental status",), "cognitive": ("mental status",),
    "psychiatric": ("mental status",), "psych": ("mental status",), "mood": ("mental status",), "orientation": ("mental status",),
    "feet": ("extremities",), "foot": ("extremities",), "hands": ("extremities",), "hand": ("extremities",),
    "limbs": ("extremities",), "limb": ("extremities",), "arms": ("extremities",), "arm": ("extremities",), "legs": ("extremities",),
    "leg": ("extremities",), "lower extremities": ("extremities",), "upper extremities": ("extremities",),
    "lower extremity": ("extremities",), "upper extremity": ("extremities",), "extremity": ("extremities",),
    "elbow": ("extremities",), "knee": ("extremities",), "ankle": ("extremities",), "wrist": ("extremities",),
    "shoulder": ("extremities",), "hip": ("extremities",), "fingers": ("extremities",), "toes": ("extremities",),
    "peripheral": ("extremities",), "edema": ("extremities",),
    "joints": ("musculoskeletal",), "joint": ("musculoskeletal",), "spine": ("musculoskeletal",), "back": ("musculoskeletal",),
    "msk": ("musculoskeletal",), "muscle": ("musculoskeletal",), "muscles": ("musculoskeletal",), "orthopedic": ("musculoskeletal",),
    "skeletal": ("musculoskeletal",), "bones": ("musculoskeletal",), "bone": ("musculoskeletal",), "cervical spine": ("musculoskeletal",),
    "lumbar spine": ("musculoskeletal",), "posture": ("musculoskeletal",),
    "pelvis": ("genitourinary",), "pelvic": ("genitourinary",), "scrotum": ("genitourinary",), "scrotal": ("genitourinary",),
    "genitalia": ("genitourinary",), "genital": ("genitourinary",), "genitals": ("genitourinary",), "testicles": ("genitourinary",),
    "testes": ("genitourinary",), "testis": ("genitourinary",), "gu": ("genitourinary",), "groin": ("genitourinary",),
    "inguinal": ("genitourinary",), "urinary": ("genitourinary",), "bladder": ("genitourinary",), "gynecologic": ("genitourinary",),
    "gynecological": ("genitourinary",), "vagina": ("genitourinary",), "vaginal": ("genitourinary",), "uterus": ("genitourinary",),
    "penis": ("genitourinary",), "urogenital": ("genitourinary",), "prostate": ("rectal",),
    "perineum": ("rectal",), "perineal": ("rectal",), "perianal": ("rectal",), "anus": ("rectal",), "anal": ("rectal",),
    "anorectal": ("rectal",), "rectum": ("rectal",),
    "belly": ("abdomen",), "abdominal": ("abdomen",), "liver": ("abdomen",), "spleen": ("abdomen",),
    "liver and spleen": ("abdomen",), "hepatosplenomegaly": ("abdomen",), "gastrointestinal": ("abdomen",), "gi": ("abdomen",),
    "bowel": ("abdomen",), "organomegaly": ("abdomen",),
    "lymph": ("lymph nodes",), "lymphatic": ("lymph nodes",), "nodes": ("lymph nodes",), "nodal": ("lymph nodes",),
    "lymphadenopathy": ("lymph nodes",), "regional lymph nodes": ("lymph nodes",), "cervical lymph nodes": ("lymph nodes",),
    "inguinal lymph nodes": ("lymph nodes",), "inguinal nodes": ("lymph nodes",), "axillary lymph nodes": ("lymph nodes",),
    "hematologic": ("lymph nodes",), "immunologic": ("lymph nodes",),
    "general appearance": ("general",), "appearance": ("general",), "overall": ("general",), "constitutional": ("general",),
    "endocrine": ("other",), "systemic": ("other",),
}
# Test L2 words outside the menu -> the menu L2 (canonical, `_canon` form). Looked
# up under the L1 the policy named when it named one; the fallback rows map an
# L2 that only menu 1 has onto menu 2's "other" bucket of the same L1.
L2_SYNONYMS: dict[str, str] = {
    "ct": "computed tomography", "ct scan": "computed tomography", "cat scan": "computed tomography",
    "ct angiography": "computed tomography", "computed tomography angiography": "computed tomography",
    "computed angiography": "computed tomography", "cta": "computed tomography", "ct angiogram": "computed tomography",
    "spine computed tomography": "computed tomography", "computed tomography scan": "computed tomography",
    "mri": "magnetic resonance imaging", "mr": "magnetic resonance imaging", "mr imaging": "magnetic resonance imaging",
    "magnetic resonance": "magnetic resonance imaging", "mra": "magnetic resonance imaging", "mr angiography": "magnetic resonance imaging",
    "x ray": "computed radiography", "xray": "computed radiography", "x rays": "computed radiography", "radiograph": "computed radiography",
    "radiographs": "computed radiography", "radiography": "computed radiography", "plain film": "computed radiography",
    "plain films": "computed radiography", "plain radiograph": "computed radiography", "chest x ray": "computed radiography",
    "cxr": "computed radiography", "chest radiograph": "computed radiography",
    "us": "ultrasound", "sonography": "ultrasound", "ultrasonography": "ultrasound", "doppler": "ultrasound",
    "doppler ultrasound": "ultrasound", "echography": "ultrasound",
    "pet": "nuclear medicine", "pet ct": "nuclear medicine", "pet scan": "nuclear medicine", "scintigraphy": "nuclear medicine",
    "bone scan": "nuclear medicine", "spect": "nuclear medicine", "nuclear": "nuclear medicine", "radionuclide": "nuclear medicine",
    "angiography": "x ray angiography", "angiogram": "x ray angiography", "dsa": "x ray angiography",
    "catheter angiography": "x ray angiography",
    "fundus photography": "ophthalmic photography", "retinal photography": "ophthalmic photography",
    "oct": "ophthalmic photography", "optical coherence tomography": "ophthalmic photography",
    "fluorescein angiography": "ophthalmic photography",
    "clinical photography": "external camera photography", "photograph": "external camera photography",
    "photographs": "external camera photography", "photo": "external camera photography", "clinical photo": "external camera photography",
    "dermoscopy": "external camera photography",
    "endoscopic": "endoscopy", "colonoscopy": "endoscopy", "gastroscopy": "endoscopy", "bronchoscopy": "endoscopy",
    "laryngoscopy": "endoscopy", "cystoscopy": "endoscopy", "egd": "endoscopy",
    "mammography": "other imaging modality", "mammogram": "other imaging modality",
    "other imaging": "other imaging modality",
    "chemistry": "clinical chemistry", "biochemistry": "clinical chemistry", "electrolytes": "clinical chemistry",
    "metabolic panel": "clinical chemistry", "bmp": "clinical chemistry", "cmp": "clinical chemistry",
    "liver function": "clinical chemistry", "liver function tests": "clinical chemistry", "lfts": "clinical chemistry",
    "renal function": "clinical chemistry", "kidney function": "clinical chemistry", "blood chemistry": "clinical chemistry",
    "serum chemistry": "clinical chemistry", "chemistries": "clinical chemistry", "lipid panel": "clinical chemistry",
    "glucose": "clinical chemistry", "enzymology": "clinical chemistry", "enzymes": "clinical chemistry",
    "cbc": "hematology", "complete blood count": "hematology", "blood count": "hematology", "hematologic": "hematology",
    "haematology": "hematology", "hematological": "hematology", "blood counts": "hematology", "differential count": "hematology",
    "culture": "microbiology", "cultures": "microbiology", "microbiologic": "microbiology", "microbiological": "microbiology",
    "virology": "microbiology", "bacteriology": "microbiology", "mycology": "microbiology", "parasitology": "microbiology",
    "blood culture": "microbiology", "blood cultures": "microbiology", "infectious": "microbiology",
    "infectious disease testing": "microbiology", "serology": "microbiology", "serologies": "microbiology",
    "urine": "urinalysis", "urine analysis": "urinalysis", "ua": "urinalysis", "urine studies": "urinalysis",
    "urine test": "urinalysis", "urine tests": "urinalysis",
    "immunologic": "immunology", "immunological": "immunology", "autoantibodies": "immunology", "autoimmune": "immunology",
    "autoimmune panel": "immunology", "immunoglobulins": "immunology", "complement": "immunology", "allergy": "immunology",
    "allergy testing": "immunology",
    "endocrine": "endocrinology", "hormone": "endocrinology", "hormones": "endocrinology", "hormonal": "endocrinology",
    "thyroid function": "endocrinology", "thyroid function tests": "endocrinology", "thyroid": "endocrinology",
    "endocrine panel": "endocrinology", "hormonal assay": "endocrinology",
    "general laboratory": "general laboratory testing", "other laboratory": "general laboratory testing",
    "other laboratory testing": "general laboratory testing", "basic labs": "general laboratory testing",
    "routine labs": "general laboratory testing", "routine laboratory": "general laboratory testing",
    "laboratory": "general laboratory testing", "labs": "general laboratory testing", "laboratory medicine": "general laboratory testing",
    "general labs": "general laboratory testing", "baseline labs": "general laboratory testing",
    "inflammatory markers": "general laboratory testing", "inflammation": "general laboratory testing",
    "toxicology": "general laboratory testing", "toxicology screening": "general laboratory testing",
    "genetics": "molecular genetics", "genetic testing": "molecular genetics", "genetic": "molecular genetics",
    "dna": "molecular genetics", "sequencing": "molecular genetics", "molecular": "molecular genetics",
    "whole exome sequencing": "molecular genetics", "exome sequencing": "molecular genetics", "karyotype": "molecular genetics",
    "karyotyping": "molecular genetics", "genetic analysis": "molecular genetics", "gene panel": "molecular genetics",
    "genomic": "molecular genetics", "cytogenetics": "molecular genetics", "fish": "molecular genetics", "pcr": "molecular genetics",
    "tumor marker": "tumor markers", "tumour markers": "tumor markers", "tumour marker": "tumor markers",
    "oncologic markers": "tumor markers",
    "metabolic": "metabolic screening", "newborn screening": "metabolic screening", "metabolic screen": "metabolic screening",
    "inborn errors": "metabolic screening", "metabolic workup": "metabolic screening",
    "coag": "coagulation", "coagulation studies": "coagulation", "coagulation profile": "coagulation", "hemostasis": "coagulation",
    "hemostatic studies": "coagulation", "pt inr": "coagulation", "clotting": "coagulation", "clotting studies": "coagulation",
    "coagulation tests": "coagulation",
    "flow": "flow cytometry", "immunophenotyping": "flow cytometry", "facs": "flow cytometry",
    "histology": "histopathology", "biopsy": "histopathology", "histopathologic": "histopathology",
    "histopathological": "histopathology", "tissue biopsy": "histopathology", "skin biopsy": "histopathology",
    "endomyocardial biopsy": "histopathology", "microscopy": "histopathology", "light microscopy": "histopathology",
    "histologic": "histopathology", "biopsy histopathology": "histopathology",
    "ihc": "immunohistochemistry", "immunostaining": "immunohistochemistry", "immunostains": "immunohistochemistry",
    "immunohistochemical": "immunohistochemistry", "immunohistochemical staining": "immunohistochemistry",
    "gross": "gross examination", "macroscopic": "gross examination", "macroscopy": "gross examination",
    "cytology": "cytopathology", "fna": "cytopathology", "fine needle aspiration": "cytopathology", "cytologic": "cytopathology",
    "cytological": "cytopathology", "csf cytology": "cytopathology", "aspiration cytology": "cytopathology",
    "bone marrow": "bone marrow examination", "marrow biopsy": "bone marrow examination", "bone marrow biopsy": "bone marrow examination",
    "bone marrow aspirate": "bone marrow examination", "marrow": "bone marrow examination", "hematopathology": "bone marrow examination",
    "em": "electron microscopy", "ultrastructural": "electron microscopy", "ultrastructure": "electron microscopy",
    "dif": "direct immunofluorescence", "immunofluorescence": "direct immunofluorescence",
    "special stains": "special stains and histochemistry", "histochemistry": "special stains and histochemistry",
    "stains": "special stains and histochemistry", "special staining": "special stains and histochemistry",
    "blood smear": "peripheral blood smear", "peripheral smear": "peripheral blood smear", "smear": "peripheral blood smear",
    "blood film": "peripheral blood smear",
    "surgical": "surgical pathology", "resection": "surgical pathology", "excision": "surgical pathology",
    "excisional biopsy": "surgical pathology", "surgical specimen": "surgical pathology",
    "ecg": "cardiovascular physiologic testing", "ekg": "cardiovascular physiologic testing",
    "electrocardiography": "cardiovascular physiologic testing", "electrocardiogram": "cardiovascular physiologic testing",
    "holter": "cardiovascular physiologic testing", "cardiac testing": "cardiovascular physiologic testing",
    "stress test": "cardiovascular physiologic testing", "cardiovascular testing": "cardiovascular physiologic testing",
    "cardiovascular": "cardiovascular physiologic testing", "cardiac": "cardiovascular physiologic testing",
    "cardiology": "cardiovascular physiologic testing", "cardiopulmonary": "cardiovascular physiologic testing",
    "cardiopulmonary physiologic testing": "cardiovascular physiologic testing", "cardiopulmonary testing": "cardiovascular physiologic testing",
    "hemodynamic monitoring": "cardiovascular physiologic testing", "hemodynamic": "cardiovascular physiologic testing",
    "eeg": "neurophysiologic testing", "emg": "neurophysiologic testing", "ncs": "neurophysiologic testing",
    "nerve conduction": "neurophysiologic testing", "nerve conduction studies": "neurophysiologic testing",
    "electroencephalography": "neurophysiologic testing", "electroencephalogram": "neurophysiologic testing",
    "electromyography": "neurophysiologic testing", "neurophysiology": "neurophysiologic testing",
    "evoked potentials": "neurophysiologic testing", "neurologic testing": "neurophysiologic testing",
    "neurologic": "neurophysiologic testing", "neurology": "neurophysiologic testing", "neurophysiological": "neurophysiologic testing",
    "electrophysiology": "neurophysiologic testing", "electrophysiologic": "neurophysiologic testing",
    "echo": "echocardiography", "echocardiogram": "echocardiography", "echo cardiography": "echocardiography",
    "transthoracic echocardiography": "echocardiography", "tte": "echocardiography", "tee": "echocardiography",
    "pft": "pulmonary function testing", "pfts": "pulmonary function testing", "spirometry": "pulmonary function testing",
    "pulmonary function": "pulmonary function testing", "lung function": "pulmonary function testing",
    "pulmonary": "pulmonary function testing", "respiratory": "pulmonary function testing",
    "ophthalmic": "ophthalmic examination and testing", "ophthalmologic": "ophthalmic examination and testing",
    "visual field": "ophthalmic examination and testing", "visual fields": "ophthalmic examination and testing",
    "visual acuity": "ophthalmic examination and testing", "slit lamp": "ophthalmic examination and testing",
    "fundoscopy": "ophthalmic examination and testing", "eye examination": "ophthalmic examination and testing",
    "ophthalmology": "ophthalmic examination and testing", "ocular": "ophthalmic examination and testing",
    "ocular physiologic testing": "ophthalmic examination and testing",
    "psychological": "psychological testing", "neuropsychological": "psychological testing",
    "neuropsychological testing": "psychological testing", "cognitive testing": "psychological testing",
    "psychometric": "psychological testing", "psychiatric": "psychological testing", "psychiatric evaluation": "psychological testing",
    "other physiologic": "other physiologic testing", "physiologic": "other physiologic testing",
    "other physiotesting": "other physiologic testing", "audiometry": "other physiologic testing",
    "audiology": "other physiologic testing", "hearing test": "other physiologic testing", "auditory testing": "other physiologic testing",
    "vestibular testing": "other physiologic testing", "urodynamic testing": "other physiologic testing",
    "urodynamics": "other physiologic testing", "uroflow": "other physiologic testing",
    "gastrointestinal function testing": "other physiologic testing", "manometry": "other physiologic testing",
    "provocative testing": "other physiologic testing", "bedside testing": "other physiologic testing",
    "functional assessment": "other physiologic testing", "exercise testing": "other physiologic testing",
    "cardiopulmonary exercise testing": "other physiologic testing", "sleep study": "other physiologic testing",
    "polysomnography": "other physiologic testing", "tilt table": "other physiologic testing",
}
_PE_IN_ORDER_HEAD_RE = re.compile(r"^(?:physical[ _\-]*exam(?:ination)?s?|pe|exam(?:ination)?)\s*[:/\-—]\s*", re.I)
PE_VIRTUAL_L1 = "Physical Examination"      # `order_tests: Physical Examination/skin`: a PE item in an order


def _item_words(item: str) -> str:
    return " ".join(t for t in re.split(r"[ /]+", _canon(item)) if t and t not in _ITEM_STOP)


def resolve_pe_item(item: str) -> tuple[list[str], str | None]:
    """A physical-examination item -> its order name(s) and the rule that
    resolved it (None = the menu spelling / the existing loose resolver).
    [] with a tag of None means: not resolvable."""
    hit = resolve_item(item, PE_VOCAB)
    if hit:
        return [PE_SYNONYM.get(hit, hit)], None
    words = _item_words(item)
    if not words:
        return [], None
    if words in PE_ALIASES:
        return list(PE_ALIASES[words]), "pe_alias"
    # the loose resolver again, with the stop words gone and the hits collapsed
    # to ORDER names (`vital` hits three spellings of one order today)
    hits = {PE_SYNONYM.get(v, v) for v in _subset_hits(words, PE_VOCAB)}
    if len(hits) == 1:
        return [hits.pop()], "item_stopword"
    # `ears and mouth and throat`, `lymph nodes and neck`: two items typed as one
    if " and " in _canon(item):
        parts = [p for p in re.split(r"\s+and\s+", _canon(item)) if p]
        if len(parts) >= 2:
            out: list[str] = []
            for p in parts:
                names, _ = resolve_pe_item(p)
                if not names:
                    out = []
                    break
                out.extend(n for n in names if n not in out)
            if out:
                return out, "item_split"
    # a typo of an order name or an alias word (`extremitities`, `vitalsigns`)
    cand = _fuzzy(words, list(PE_ORDER_NAMES) + list(PE_ALIASES))
    if cand:
        names = list(PE_ALIASES.get(cand, (cand,)))
        return names, "item_fuzzy"
    return [], None


def _l2_index(menu: int) -> dict[str, list[str]]:
    idx: dict[str, list[str]] = {}
    for p in test_pairs(menu):
        idx.setdefault(_canon(p).split("/")[-1], []).append(p)
    return idx


def resolve_test_item(item: str, menu: int) -> tuple[list[str], str | None]:
    """An order_tests item -> menu pair(s) (or a PE_VIRTUAL_L1 pair for a physical
    examination typed inside an order) and the rule that resolved it."""
    pairs = test_pairs(menu)
    hit = resolve_item(item, pairs)
    if hit:
        return [hit], None
    ci = _canon(item)
    l1c, _, l2c = ci.rpartition("/")
    l1c, l2c = l1c.strip(), l2c.strip()
    # a physical examination written as an order: `Physical Examination/Skin`,
    # `Physical_examination: skin`, or a bare PE order name in the list
    stripped = _PE_IN_ORDER_HEAD_RE.sub("", item)
    if stripped != item or (l1c and l1c not in _L1_BY_CANON and ("physical" in l1c or "exam" in l1c)):
        names, _ = resolve_pe_item(stripped if stripped != item else item.rpartition("/")[-1])
        if names:
            return [f"{PE_VIRTUAL_L1}/{n}" for n in names], "pe_in_order"
    if not l1c:
        names, _ = resolve_pe_item(item)
        if names and _item_words(item) in PE_ORDER_NAMES:      # exactly a PE order name, no L1
            return [f"{PE_VIRTUAL_L1}/{n}" for n in names], "pe_in_order"
    idx = _l2_index(menu)
    l1 = _L1_BY_CANON.get(l1c)
    # L2 synonym / abbreviation, under the named L1 if it has it, else anywhere unique
    words = _item_words(l2c)
    target = L2_SYNONYMS.get(words) or L2_SYNONYMS.get(l2c)
    if target and target in idx:
        cands = idx[target]
        if l1:
            same = [p for p in cands if p.startswith(l1 + "/")]
            if same:
                return same, "item_l2_synonym"
        if len(cands) == 1:
            return cands, "item_l2_synonym"
    # a valid L2 under the wrong (or no) L1: unique -> corrected; shared -> both
    key = l2c if l2c in idx else (words if words in idx else None)
    if key:
        cands = idx[key]
        if len(cands) == 1:
            return cands, "item_l1_corrected"
        if not l1:
            return list(cands), "item_l2_both"
    # a PE order name under some other L1 (`Physiologic/Mental Status`)
    if l1c:
        names, _ = resolve_pe_item(l2c)
        if names and _item_words(l2c) in PE_ORDER_NAMES:
            return [f"{PE_VIRTUAL_L1}/{n}" for n in names], "pe_in_order"
    # a typo of an L2 name (`magnetic resonium imaging`, `echo-cardiography`)
    cand = _fuzzy(words or l2c, list(idx))
    if cand:
        cands = idx[cand]
        if l1:
            same = [p for p in cands if p.startswith(l1 + "/")]
            if same:
                return same, "item_fuzzy"
        if len(cands) == 1:
            return cands, "item_fuzzy"
    return [], None


def split_items_ex(payload: str, verb: str, menu: int) -> tuple[list[str], tuple[str, ...], tuple[str, ...]]:
    """Contract 3 list parsing: (items, tags, dropped). Comma-split with the
    same longest-first re-merge as split_items, then every fragment through the
    lenient resolver; fragments no rule resolves land in `dropped` (Env.validate
    refuses them, or the lenient env drops them and executes the rest)."""
    frags = [x.strip() for x in payload.split(",") if x.strip()]
    items: list[str] = []
    tags: list[str] = []
    dropped: list[str] = []
    resolve = (lambda it: resolve_pe_item(it)) if verb == "physical_examination" \
        else (lambda it: resolve_test_item(it, menu))
    vocab = PE_VOCAB if verb == "physical_examination" else test_pairs(menu)
    i = 0
    while i < len(frags):
        merged = None
        # a menu name that itself contains commas ('Oral, Oropharyngeal, and
        # Dental Examination'): re-merge fragments, STRICT resolver only --
        # the lenient rules read the last '/' segment and would swallow a
        # neighbouring item into one
        for j in range(min(len(frags), i + 4), i + 1, -1):     # longest merge first
            hit = resolve_item(", ".join(frags[i:j]), vocab)
            if hit:
                name = PE_SYNONYM.get(hit, hit) if verb == "physical_examination" else hit
                merged, i = ([name], None), j
                break
        if merged is None:
            names, tag = resolve(frags[i])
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


def _without_square_brackets(text: str) -> str:
    """Read bracket-delimited content without joining the words on either side."""
    if "[" not in text and "]" not in text:
        return text
    return " ".join(text.replace("[", " ").replace("]", " ").split())


def parse_doctor_ex(text: str, contract: int = 2, menu: int = 2, *,
                    allow_square_brackets: bool = False) -> ParsedAction:
    """-> ParsedAction(think, verb, payload, error, normalized, dropped). payload:
    list for list verbs, str else.

    `contract` selects the SURFACE vocabulary: from contract 3 the abstention is
    typed `abstention:` and translated to the internal `defer_to_human` here, at
    the boundary, so that everything downstream — validate, the record, the
    classifier, the exporters — keeps speaking one verb.

    Contracts <= 2 are byte-identical to the pre-2026-09-11 parser (the frozen
    arms): every spelling / vocabulary rule below sits behind `contract >= 3`
    and records its tag in `normalized`. The rules settle the VERB, the list
    items and the ABSTENTION payload's head only; a final_diagnosis payload is
    never rewritten (Amber 2026-09-11: the judge sees the model's own bytes).
    `menu` (contract 3) is the test-pair menu version the items resolve against.
    With `allow_square_brackets`, brackets delimit menu values. Nonempty free
    text stays as typed for the patient, the search engine and the diagnosis judge.
    """
    tm, am = THINK_RE.search(text), ACTION_RE.search(text)
    if not tm:                       # tolerate an unclosed reasoning block
        tm = OPEN_THINK_RE.search(text)
    if not tm or not tm.group(1).strip():
        return ParsedAction("", "", None, ("missing <reasoning> </reasoning> block; it is "
                                           "mandatory before the action"))
    if not am:
        return ParsedAction(tm.group(1).strip(), "", None, "missing <action> </action> block")
    think = tm.group(1).strip()
    body = re.sub(r"\s+", " ", am.group(1)).strip()
    verb_raw, _, payload = body.partition(":")
    verb_raw = verb_raw.strip()
    verb = verb_raw.lower().replace(" ", "_")
    payload = payload.strip()
    c3 = contract >= 3
    heads = known_heads(contract)
    # the verbs a spelling rule may settle on: the menu's heads, plus the
    # internal abstention verb so that `defer-to-human:` / `<defer_to_human/>`
    # resolve the same way `defer_to_human:` does
    settle = heads + (DEFER_VERB,) if c3 else heads
    tags: list[str] = []
    # RULE 1 (contract 3): a hyphenated verb, or trailing sentence punctuation
    # on a payload-less verb (`Final-Diagnosis:`, `begin_workup.`). Only when
    # the result is a verb the menu has: an invented verb keeps its own bytes
    # so the refusal names what was typed.
    if c3 and verb not in settle:
        cand = verb.replace("-", "_")
        if not payload:
            cand = cand.rstrip(_VERB_TRAIL_PUNCT)
        if cand != verb and cand in settle:
            verb = cand
    if c3 and verb in settle and verb != verb_raw:
        tags.append("verb_spelling")      # `Final Diagnosis:`, `final-diagnosis:`, `begin_workup.`
    # XML-TAG SLIP. A model that writes `<begin_workup_/>` instead of
    # `begin_workup` has named an admissible action in an inadmissible
    # spelling: the verb is unambiguous, the payload is empty either way, and
    # `begin_workup` is a zero-cost phase transition, so accepting it moves
    # the env to exactly the state the correct spelling would have. Observed
    # 2026-08-19 on gpt-5.4-mini, which then emitted the verb correctly on the
    # forced retry — costing a whole episode to K4 for a bracket. Only the
    # wrapper is stripped, and only when what is left is already a known verb:
    # a genuinely unknown action still fails, and a RULE violation (too many
    # categories, a repeated exam) is untouched, because those change what was
    # requested rather than how it was spelled. (Contracts <= 2: `settle` is
    # VERBS, exactly the old check; contract 3 adds the surface `abstention`.)
    if verb not in settle:
        stripped = verb.strip("<>/").rstrip("_/").strip("<>/_")
        if stripped in settle:
            verb = stripped
            if c3:
                tags.append("xml_tag")
    # BARE ABSTENTION (2026-09-11; 8B first32 v6b run, investigation issue 1).
    # Contract 3's menu line is `abstention: out_of_knowledge` / `abstention:
    # mismatch — <axis>`. The 8B policy typed the reason as the verb --
    # `<action>out_of_knowledge</action>` -- 280 times in 32 steps (always in
    # the conclude phase) and was refused as an unknown action every time
    # (-0.01, retry); on the retry 124 episodes switched to a forced
    # final_diagnosis, ook tasks included. Same argument as the XML-tag slip
    # above: a reason word only the abstention can carry names the action
    # unambiguously, so the bare form is read as exactly the canonical
    # spelling: the whole body becomes the payload, byte for byte, so
    # parse_doctor(bare) == parse_doctor("abstention: " + bare) and
    # Env.validate (slot rule, phase rule), the record and the exporters see
    # what the canonical form would have carried. Only the two abstention
    # heads qualify, as whole words (`(?!\w)`, Unicode-aware): `mismatched_results`,
    # `out_of_knowledge_check`, `mismatché` stay unknown, and contracts <= 2
    # keep their vocabulary untouched. Widened 2026-09-11 (plan rule 3) from
    # the literal DEFER_PREFIXES to ABSTENTION_HEAD_RE: `out of knowledge`,
    # `Out-Of-Knowledge` are the same head; the payload rules below then
    # canonicalise it.
    if c3 and verb not in settle and ABSTENTION_HEAD_RE.match(body):
        verb, payload = ABSTENTION_VERB, body
        tags.append("bare_abstention")
    # RULE 4 (contract 3): a spaced dash where the menu has a colon, on any
    # menu verb (`final_diagnosis — X`, `order_tests — Laboratory/Hematology`).
    # The text after the dash is the payload as typed.
    if c3 and verb not in settle:
        dm = DASH_SEPARATOR_RE.match(body)
        if dm:
            head = dm.group("head").lower().replace("-", "_")
            head = VERB_ALIASES.get(head, head)
            if head in settle:
                verb, payload = head, dm.group("rest").strip()
                tags.append("dash_separator")
    # VERB ALIASES (contract 3; survey 2026-09-11): `physical_exam`, `question`,
    # `consult`, `finalize_diagnosis`, `defer_to_human` ... -> the menu verb,
    # payload as typed. `ask_<anything>: q` -> ask; `consult_<dept>` ->
    # consult_specialist: dept; `physiologic: X` (an L1 as the verb) ->
    # order_tests: Physiologic/X; a separator glued to the verb
    # (`consult_specialist/pathology`, `consult_specialist<pathology>`); a body
    # with no colon whose first word is a verb (`search what …`); a typo of a
    # verb (`consulta_specialist`, difflib >= 0.85, unique).
    if c3 and verb not in settle:
        alias = VERB_ALIASES.get(verb.replace("-", "_").rstrip(_VERB_TRAIL_PUNCT))
        if verb == "abstention_mismatch":
            verb, payload = ABSTENTION_VERB, ("mismatch — " + payload if payload else "mismatch")
            tags.append("verb_alias")
        elif alias:
            verb = alias
            tags.append("verb_alias")
        elif _ASK_PREFIX_RE.match(verb) and payload:
            verb = "ask"
            tags.append("verb_alias")
        elif _CONSULT_PREFIX_RE.match(verb):
            dept = _CONSULT_PREFIX_RE.match(verb).group("dept")
            verb, payload = "consult_specialist", (payload or dept)
            tags.append("verb_alias")
        elif verb in _L1_BY_CANON or (_fuzzy(verb, list(_L1_BY_CANON)) in _L1_BY_CANON):
            l1 = _L1_BY_CANON.get(verb) or _L1_BY_CANON[_fuzzy(verb, list(_L1_BY_CANON))]
            items = [x.strip() for x in payload.split(",") if x.strip()]
            payload = ", ".join(x if "/" in x else f"{l1}/{x}" for x in items)
            verb = "order_tests"
            tags.append("l1_as_verb")
        else:
            gm = GLUED_SEPARATOR_RE.match(verb)
            hm = gm.group("head") if gm else None
            if hm is not None:
                hm = VERB_ALIASES.get(hm, hm)
                rest = gm.group("rest").replace("_", " ").strip(" >)]")
                if payload:
                    rest = f"{rest} {payload}".strip()
                if hm in settle:
                    verb, payload = hm, rest
                    tags.append("verb_glued_separator")
                elif hm in _L1_BY_CANON:
                    verb, payload = "order_tests", f"{_L1_BY_CANON[hm]}/{rest}"
                    tags.append("l1_as_verb")
            if verb not in settle and ":" not in body:
                nm = NO_COLON_RE.match(body)
                if nm:
                    head = nm.group("head").lower().replace("-", "_")
                    head = VERB_ALIASES.get(head, head)
                    if head in settle:
                        verb, payload = head, nm.group("rest").strip()
                        tags.append("verb_no_colon")
            if verb not in settle:
                fz = _fuzzy(verb, list(settle) + list(VERB_ALIASES))
                if fz:
                    verb = VERB_ALIASES.get(fz, fz)
                    tags.append("verb_fuzzy")
    if c3:
        if verb == DEFER_VERB and "verb_alias" not in tags:
            tags.append("verb_alias")            # the INTERNAL spelling, typed by the policy
        if verb == ABSTENTION_VERB:
            verb = DEFER_VERB                    # surface -> internal
    if verb not in VERBS:
        # the menu's own vocabulary, so the list a rejection prints is the list
        # the prompt showed (identical bytes at contract <= 2)
        admissible = [surface_defer_verb(contract) if v == DEFER_VERB else v
                      for v in VERBS]
        return ParsedAction(think, verb, None, (f"unknown action '{verb}'; admissible: "
                                                + ", ".join(admissible)), tuple(tags))
    if c3 and allow_square_brackets:
        content = _without_square_brackets(payload)
        if content != payload and (not content or verb in LIST_VERBS or verb in ("consult_specialist", DEFER_VERB)):
            payload = content
            tags.append("payload_brackets")
    # RULES 6 + 5 (contract 3), ABSTENTION payload only: one matched pair of
    # quotes around the whole payload is punctuation (a quoted `"mismatch — X"`
    # would otherwise fall into the ook bucket: classify_outcome reads the
    # prefix); then the head's spelling is canonicalised, the rest kept.
    if c3 and verb == DEFER_VERB:
        qm = _QUOTE_PAIR_RE.match(payload)
        if qm and qm.group(1) not in qm.group(2):
            payload = qm.group(2).strip()
            tags.append("payload_quotes")
        payload, tag = canonical_abstention_payload(payload)
        if tag:
            tags.append(tag)
    if c3 and verb == "consult_specialist" and payload:
        dept = canon_dept(payload)
        if dept not in SPECIALISTS:
            alt = DEPT_ALIASES.get(dept) or _fuzzy(dept, list(SPECIALISTS))
            if alt:
                payload = alt
                tags.append("dept_alias")
    if verb in LIST_VERBS:
        if not payload:                      # bare list verb: admissibility is
            return ParsedAction(think, verb, [], None, tuple(tags))   # phase-dependent -> Env.validate
        if c3:
            items, item_tags, dropped = split_items_ex(payload, verb, menu)
            tags.extend(t for t in item_tags if t not in tags)
            return ParsedAction(think, verb, items, None, tuple(tags), dropped)
        # TEST_PAIRS_V1 is the SUPERSET of every menu version, on purpose: a
        # pair that a collapsed menu no longer offers still parses, and is
        # refused by Env.validate with the menu's own "unknown test pairs"
        # wording rather than the parser's vaguer "unknown category".
        vocab = PE_VOCAB if verb == "physical_examination" else TEST_PAIRS_V1
        items, err2 = split_items(payload, vocab)
        if err2:
            return ParsedAction(think, verb, None, err2, tuple(tags))
        if verb == "physical_examination":   # normalize synonyms -> order names
            items = list(dict.fromkeys(PE_SYNONYM.get(x, x) for x in items))
        return ParsedAction(think, verb, items, None, tuple(tags))
    if verb in ("ask", "search", "final_diagnosis") and not payload:
        return ParsedAction(think, verb, None, f"'{verb}' needs a payload after the colon", tuple(tags))
    return ParsedAction(think, verb, payload, None, tuple(tags))


def parse_doctor(text: str, contract: int = 2) -> tuple[str, str, Any, str | None]:
    """-> (think, verb, payload, error): the 4-tuple view of parse_doctor_ex
    (every pre-2026-09-11 caller; the ledger is dropped here). A contract-3
    list with unresolvable items reports the first one the way the old parser
    did, so the probe in Eval/code/baselines/serve.py keeps its reading."""
    p = parse_doctor_ex(text, contract)
    if p.error is None and p.dropped and not p.payload:
        return p.think, p.verb, None, (f"unknown category '{p.dropped[0]}'; use exact names from "
                                        "the action menu")
    return p.think, p.verb, p.payload, p.error

# --------------------------------------------------------------------------- #
# Deterministic renderers (pure functions of the trajectory state — these
# define the GIGPO anchor states, so keep them stable).
# --------------------------------------------------------------------------- #

def render_facts(deck: dict) -> str:
    if not deck["known_facts"]:
        return "(nothing yet)"
    out = []
    for f in deck["known_facts"]:
        attrs = "; ".join(f"{a}: {f[a]}" for a in FACT_ATTRS if f.get(a))
        sec = f["section"].replace("_", " ").lower()
        out.append(f"- ({sec}) {f['atomic_fact']}" + (f" [{attrs}]" if attrs else ""))
    return "\n".join(out)


def render_conversation(convo: list[dict]) -> str:
    """The transcript, one "Role: text" line per entry.

    Three roles reach it: `patient` (or the caregiver speaking as one), `doctor`,
    and — pv3, prompt_contract 2+ — `env`, the forfeit note run_episode appends
    when a history turn is rejected. The role is capitalised generically, so an
    env note renders as `Env: Invalid action (...); the turn was forfeited.`
    with no special case. `ask_patient` filters env notes back out: they are the
    doctor's feedback channel, not something the patient may answer."""
    return "\n".join(f"{t['role'].capitalize()}: {t['text']}" for t in convo) or "(none)"


def render_workup_log(steps: list[dict]) -> str:
    """steps: prior workup turns, each {verb, payload_text, observation_text}."""
    if not steps:
        return "(no actions yet)"
    out = []
    for i, s in enumerate(steps, 1):
        out.append(f"{i}. {s['verb']}: {s['payload_text']}")
        for line in s["observation_text"].splitlines():
            out.append(f"   {line}")
    return "\n".join(out)


def render_used_line(env: "Env") -> str:
    """Inadmissible repeats, read straight off the env's no-repeat keys, so the
    line can never disagree with the validator that rejects the repeat."""
    pe = sorted(k.split(":", 1)[1] for k in env.used
                if k.startswith("physical_examination:"))
    ot = sorted(k.split(":", 1)[1] for k in env.used
                if k.startswith("order_tests:"))
    parts = ([f"physical_examination: {', '.join(pe)}"] if pe else []) \
        + ([f"order_tests: {', '.join(ot)}"] if ot else [])
    return "; ".join(parts) or "(none yet)"


ATTACH_NOTE = ("integrity check next; once it passes, consult the "
               "matching specialist for the written interpretation")


def checks_integrity(cfg: Any) -> bool:
    """Is this a consultation WITH the integrity check? The one read of
    `Config.integrity_check`: a config from before the switch (hand-built
    doubles in older tests and viewers carry no such field) is a gated
    consultation, in every helper alike."""
    return bool(getattr(cfg, "integrity_check", True))


def attach_note(cfg: Config) -> str:
    """What a returned study's `[image IMG-n attached — ...]` line says comes
    next: the gate, then the consult — or, without the check, the consult."""
    return ATTACH_NOTE if checks_integrity(cfg) else _no_check.ATTACH_NOTE


def consult_gated(cfg: Config) -> bool:
    """Must a study pass the integrity gate before its specialist reads it?
    v>=2 with the check on. One accessor for the awaiting line and the consult
    validator (`Env._pending_for`), so the line can never offer a consult the
    validator refuses."""
    return cfg.prompt_version >= 2 and checks_integrity(cfg)


def render_awaiting_line(env: "Env") -> str:
    """Studies whose written interpretation a consult would release now — same
    gate the consult_specialist validator applies (v>=2: integrity check
    passed), so the line only ever offers admissible consults.

    One item per pending RECORD, not per image: several records may hang off
    one image_id (a CT-guided biopsy is both the radiologist's picture and the
    pathologist's specimen), each with its own department, and each needs its
    own consult. The gate is still per ASSET — it authenticates pixels — so a
    verified shared image makes all of its records consultable at once."""
    gated = consult_gated(env.cfg)
    closed = getattr(env, "consults_without_report", ())
    pend = [r for r in env.returned_assets if r.rid not in env.released and r.rid not in closed
            and (not gated or r.asset_id in env.verified)]
    if not pend:
        return "(none)"
    # one department per study, from the category the study was ordered under —
    # so the correct consult is literally the word on this line, and a batch
    # spanning several departments names each of them. The id is the DOCTOR's
    # (contract 3: the `IMG-n` alias it was served under), never the corpus one
    return "; ".join(
        f"{env.alias(r.asset_id)} ({r.name}) "
        f"-> consult {specialist_of(r.l1, r.category)}"
        for r in pend)


def defer_module(cfg: Config) -> str:
    """The defer block, empty when the run forbids deferring at all. One
    accessor for both menus so the two abstention forms can never drift apart
    between the history phase and the workup phase — a doctor that learned
    `out_of_knowledge` while interviewing must still have it after the images
    land. v<=2 keeps the single frozen line; contract 3 names the axis."""
    if not cfg.allow_defer:
        return ""
    if not checks_integrity(cfg):
        return _no_check.ABSTENTION_LINES       # out_of_knowledge only
    if cfg.prompt_version < 3:
        return DEFER_LINE
    return DEFER_LINE_C3 if cfg.prompt_contract >= 3 else DEFER_LINE_V3


def gate_template(cfg: Config) -> str:
    """The integrity-gate prompt for this contract.

    Contract 3 adds one line — an ABSENT identifier is not a conflict. See
    `prompts.GATE_TEMPLATE` for the ten dry-run false alarms that bought
    it. Contracts <= 2 keep the frozen template: their gate turns are scored."""
    if cfg.prompt_contract >= 3:
        return GATE_TEMPLATE_C3
    return GATE_TEMPLATE


def gate_asset_list(alias: Callable[[str | None], str],
                    records: list["Record"], serving_version: int = 1) -> str:
    """The gate prompt's `Returned:` line, for the records ONE batch handed over.

    serving 1: one entry per RECORD, which is also one entry per attachment —
    a shared figure was sent twice and appeared twice. Byte-frozen: every record
    on disk rebuilt its gate prompt from this shape.

    serving 2: one entry per attached FIGURE, listing the claims that figure is
    carrying in THIS batch — `IMG-1 (Noncontrast liver CT; Dynamic liver CT)`.
    The list mirrors the observation exactly: only studies the doctor ordered
    appear on it, so the gate can never preview a test that has not been ordered
    (the leak rule the return lines follow), and the doctor is told plainly that
    one picture is answering for two orders — which is the fact the composite
    paragraph in `GATE_TEMPLATE_C3` asks it to reason about.

    One shared function so the rollout and `export_sft`'s replay cannot drift.
    `alias` is the env's (or the replay env's) id translator."""
    if serving_version < 2:
        return ", ".join(f"{alias(r.asset_id)} ({r.name})" for r in records)
    groups: dict[str, list[str]] = {}
    for r in records:
        names = groups.setdefault(r.asset_id or "", [])
        if r.name not in names:
            names.append(r.name)
    return ", ".join(f"{alias(aid)} ({'; '.join(names)})"
                     for aid, names in groups.items())


def contract3_trailer(cfg: Config) -> str:
    """Contract 3's shared menu footer: the bracket rule, plus — only when the
    run allows abstaining at all — when each abstention is the right action.

    Both menus end with it, so the slot rule and the mismatch/out_of_knowledge
    definitions cannot drift between the interview and the workup the way the
    two defer forms once could. Guidance for a verb `Env.validate` would refuse
    is the same lie the gate-aware terminal lines exist to prevent, which is
    why the two paragraphs follow `cfg.allow_defer` and the bracket rule (which
    governs every slot on the menu, defer or not) does not."""
    if not cfg.allow_defer:
        return BRACKET_NOTE_C3
    guidance = (DEFER_GUIDANCE_C3 if checks_integrity(cfg)
                else _no_check.ABSTENTION_GUIDANCE)
    return f"{BRACKET_NOTE_C3}\n\n{guidance}"


def terminal_menu_lines(cfg: Config, phase: str, asks_used: int, wk_used: int,
                        searches: int, must_end: bool) -> tuple[str, str]:
    """(final_diagnosis line, begin_workup line) for the CURRENT gate state.

    THE CONTRACT: a menu never advertises an action `Env.validate` will reject.
    Two floors refuse a terminal the menus were offering anyway — min_asks
    (history only) and min_workup_actions (min_searches was DELETED
    2026-08-17: never nonzero in any collection) — and the pv3 shakedown
    caught gpt-5-mini emitting the menu's own `final_diagnosis` four turns
    running into the min-workup floor's rejection, because under rl_mode the
    rejection never reached it. While a floor blocks the action, its line is
    replaced by a plain sentence naming the path out (prompts.GATED_*), so
    emitting it anyway is honestly off-menu.

    The branch order is the order the doctor walks the floors (asks -> workup ->
    searches), NOT validate()'s evaluation order: with several unmet, the first
    thing they must do is the useful thing to say. Every branch is a pure
    function of (cfg, phase, counters).

    `must_end` releases every floor because the validator does (the turn cap
    outranks them all). `defer_to_human` is never gated: `defer_module` builds
    it and all three floors exempt it. pv<=2, and any record collected under
    prompt_contract 1, get the frozen lines whatever the floors say — their
    pairs are already trained, and rebuilding them under today's contract would
    hand the trainer a prompt that policy never saw.

    Contract 3 swaps the whole line vocabulary — the two <action> lines and all
    six pointer sentences — and keeps the branching identical: the state
    machine is the contract, the wording is the revision.
    """
    if cfg.prompt_version < 3 or cfg.prompt_contract < 2:
        return FINAL_DX_LINE, BEGIN_WORKUP_LINE
    c3 = cfg.prompt_contract >= 3
    dx_line = FINAL_DX_LINE_C3 if c3 else FINAL_DX_LINE
    bw_line = BEGIN_WORKUP_LINE_C3 if c3 else BEGIN_WORKUP_LINE
    if phase == "history" and asks_used < cfg.min_asks:
        # the thin-history floor closes the INTERVIEW: it takes both lines
        return ((GATED_DX_MIN_ASKS_C3 if c3 else GATED_DX_MIN_ASKS).format(
                    min_asks=cfg.min_asks, k=cfg.min_asks - asks_used),
                (GATED_BEGIN_WORKUP_MIN_ASKS_C3 if c3
                 else GATED_BEGIN_WORKUP_MIN_ASKS).format(
                    min_asks=cfg.min_asks))
    # ...and the EARLY STOP can be switched off for the whole collection
    # (`allow_history_final=False`, contract 3 only: B5/B6, whose defining event
    # is in the workup). It outranks `must_end` below on purpose — the turn cap
    # is a WORKUP state and releases workup floors, while this is not a floor at
    # all but a statement that this batch's history phase has no terminal.
    if c3 and phase == "history" and not cfg.allow_history_final:
        return GATED_DX_HISTORY_FINAL_C3, bw_line
    if must_end:
        return dx_line, bw_line
    # ...and under contract 3 the min-workup floor scopes to the WORKUP phase:
    # a history final_diagnosis is an EARLY STOP the floor never touches (open
    # the workup and you must finish N actions before finalizing; decline to
    # open it and you are claiming no evidence could change the answer). The
    # menu follows the validator exactly, so the history menu keeps offering
    # the action and only the workup menu carries the pointer.
    if wk_used < cfg.min_workup_actions and not (c3 and phase == "history"):
        hist = GATED_DX_MIN_WORKUP_HISTORY
        wk = GATED_DX_MIN_WORKUP_C3 if c3 else GATED_DX_MIN_WORKUP
        return ((hist.format(n=cfg.min_workup_actions) if phase == "history"
                 else wk.format(m=cfg.min_workup_actions - wk_used)),
                bw_line)
    return dx_line, bw_line


def history_menu(cfg: Config, speaker_role: str, asks_used: int = 0,
                 wk_used: int = 0, searches: int = 0) -> str:
    if cfg.prompt_version >= 3:
        c3 = cfg.prompt_contract >= 3
        ask = HISTORY_ASK_LINE_C3 if c3 else HISTORY_ASK_LINE
        ask_line = ("" if asks_used >= cfg.max_asks
                    else ask.format(speaker_role=speaker_role))
        # must_end is a workup-phase state (the workup budget runs out, not the
        # ask budget), so the history menu never sees it
        final_line, begin_line = terminal_menu_lines(
            cfg, "history", asks_used, wk_used, searches, must_end=False)
        if c3:
            # the early-stop note belongs to the ACTION, so a gated pointer
            # sentence never carries advice about an action being refused; and
            # the menu has no abstention slot at all — abstaining is a workup
            # action under this contract (Env.validate says so in the same
            # words), so its lines and their guidance arrive with the evidence
            return HISTORY_MENU_C3.format(
                ask_line=ask_line, final_line=final_line,
                final_note=(FINAL_DX_NOTE_HISTORY_C3
                            if final_line == FINAL_DX_LINE_C3 else ""),
                begin_line=begin_line)
        return HISTORY_MENU_V3.format(
            ask_line=ask_line, final_line=final_line,
            defer_line=defer_module(cfg), begin_line=begin_line)
    return HISTORY_MENU.format(
        speaker_role=speaker_role,
        defer_line=defer_module(cfg),
        search_verb=" / search" if cfg.search_url else "")


def search_module(cfg: Config, searches_done: int) -> str:
    """Full protocol until the first search; brief line afterwards.

    v3 runs the v6 contract — ONE natural clinical question per search, the
    server rewrites it per backend (Env._search flags the request) — while
    v<=2 keeps the frozen boolean-query text. Both the opening line and the
    turn-2+ reminder switch together: a v6 opener followed by the v<=2 brief
    would tell the policy to change contracts mid-episode.
    """
    if not cfg.search_url or searches_done >= cfg.max_searches:
        return ""
    v6 = cfg.prompt_version >= 3
    if searches_done == 0:
        return SEARCH_LINE_V6 if v6 else SEARCH_LINE
    brief = SEARCH_BRIEF_V6 if v6 else SEARCH_BRIEF
    return brief.format(searches_left=cfg.max_searches - searches_done)


def workup_menu(cfg: Config, searches_done: int = 0, wk_used: int = 0,
                must_end: bool = False) -> str:
    # asks_used=min_asks: reaching the workup phase means the interview closed,
    # which means the thin-history floor was satisfied or the ask budget ran out
    # — either way it can no longer gate anything (and it is phase-guarded
    # inside terminal_menu_lines regardless). The search floor reads the very
    # counter the search line prints, so the menu cannot offer a diagnosis that
    # the search floor would then refuse.
    final_line, _ = terminal_menu_lines(cfg, "workup", cfg.min_asks, wk_used,
                                        searches_done, must_end)
    c3 = cfg.prompt_version >= 3 and cfg.prompt_contract >= 3
    fields = dict(
        max_items=cfg.max_items_per_action,
        pe_menu=_PE_MENU, test_menu=test_menu(cfg.menu),
        dept_menu=dept_menu(cfg.menu),
        gate_clause=(" and that passed the integrity check"
                     if consult_gated(cfg) else ""),
        search_module=search_module(cfg, searches_done),
        defer_line=defer_module(cfg), final_line=final_line)
    if c3:
        return WORKUP_MENU_C3.format(trailer=contract3_trailer(cfg), **fields)
    return WORKUP_MENU.format(**fields)


def workup_rules(cfg: Config, wk_used: int) -> str:
    """The pv3 rules block: full on the first workup turn, brief afterwards —
    plus INTEGRITY_LINE_V3 as its own trailing paragraph on BOTH.

    The integrity line is glued on HERE rather than written into
    WORKUP_RULES_FULL because that constant is concatenated into the frozen
    v<=2 WORKUP_TEMPLATE: editing it would move the A/B baseline along with
    pv3. It rides on both variants because the text channel has no gate turn to
    re-raise it — drop it after turn one and the reminder disappears exactly
    when the results start arriving. `--no-integrity-hint` removes it, which is
    the ablation the text channel exists to measure."""
    base = WORKUP_RULES_FULL if wk_used == 0 else WORKUP_RULES_BRIEF
    if not checks_integrity(cfg):   # no check, nothing to hint at (whatever integrity_hint says)
        return base
    return f"{base}\n\n{INTEGRITY_LINE_V3}" if cfg.integrity_hint else base


def integrity_module(cfg: Config, n_images: int) -> str:
    if n_images <= 0 or cfg.prompt_version >= 2:   # v2: gate TURN replaces it
        return ""
    return INTEGRITY_MODULE.format(
        n_images=n_images,
        mismatch_clause=(" — if an image does not match the patient or the "
                         "requested study, defer_to_human") if cfg.allow_defer
        else (" — note any mismatch in your reasoning and weigh that study "
              "accordingly"))


def render_history_prompt(cfg: Config, ep: Episode, deck: dict,
                          convo: list[dict], asks_used: int,
                          wk_used: int = 0, searches: int = 0) -> str:
    # Older menu contracts accept workup counters for replay. Contract 3
    # gates the interview actions using only its settings and asks_used.
    rendered = HISTORY_TEMPLATE.format(
        speaker_role=ep.speaker_role, step_count=asks_used,
        demographics=ep.demographics or "(not recorded)",
        remaining_asks=max(0, cfg.max_asks - asks_used), max_asks=cfg.max_asks,
        known_facts=render_facts(deck),
        unknown_topics=", ".join(deck["unknown_topics"]) or "(none)",
        no_new_fact_streak=deck["no_new_fact_streak"],
        conversation=render_conversation(convo),
        action_menu=history_menu(cfg, ep.speaker_role, asks_used,
                                 wk_used=wk_used, searches=searches))
    if cfg.identity_anchor:
        # appended AFTER the render, never inside the template: the template
        # bytes are shared with the frozen arms, and end-position keeps the
        # rules prefix cache-stable across cases (identity is per-case)
        rendered += identity_anchor_block(_patient_tag(ep.pmcid),
                                          ep.demographics, checks_integrity(cfg))
    return rendered


def render_workup_prompt(cfg: Config, ep: Episode, deck: dict,
                         steps: list[dict], remaining: int,
                         searches_done: int = 0, images_pending: int = 0,
                         env: "Env | None" = None, wk_used: int = 0) -> str:
    # the Demographics fact already seeds the deck (new_deck); print the
    # explicit line only when the profile has no such fact
    history = render_facts(deck) if any(
        f["section"] == "Demographics" for f in deck["known_facts"]) else (
        f"- demographics: {ep.demographics or '(not stated)'}\n" + render_facts(deck))
    unknowns = ", ".join(deck["unknown_topics"]) or "(none)"
    history += f"\n- topics the patient could not answer: {unknowns}"
    if cfg.prompt_version >= 3 and env is not None:
        # full rules on the first workup turn, the brief reminder afterwards —
        # the same full->brief pattern search_module() uses
        rendered_v3 = WORKUP_TEMPLATE_V3.format(
            rules_module=workup_rules(cfg, wk_used),
            # remaining <= 0 IS must_end (run_episode computes it the same way):
            # the turn cap releases every floor, so the menu offers the terminal
            # the validator is about to demand
            action_menu=workup_menu(cfg, searches_done, wk_used=wk_used,
                                    must_end=remaining <= 0),
            history_facts=history,
            workup_log=render_workup_log(steps),
            used_line=render_used_line(env),
            awaiting_line=render_awaiting_line(env),
            remaining_workup_turns=remaining,
            integrity_module=integrity_module(cfg, images_pending))
        if cfg.identity_anchor:
            rendered_v3 += identity_anchor_block(_patient_tag(ep.pmcid),
                                                 ep.demographics, checks_integrity(cfg))
        return rendered_v3
    return WORKUP_TEMPLATE.format(
        remaining_workup_turns=remaining, history_facts=history,
        workup_log=render_workup_log(steps),
        integrity_module=integrity_module(cfg, images_pending),
        action_menu=workup_menu(cfg, searches_done))


# CONCLUDE_MENU_C3 / CONCLUDE_TEMPLATE_V3: text in prompts.py (imported above)


def conclude_menu(cfg: Config, searches_done: int = 0, wk_used: int = 0) -> str:
    """The CONCLUDE-phase menu: the two terminals the validator accepts at
    must_end and nothing else. Built from the same accessors the workup menu
    uses (`terminal_menu_lines(must_end=True)` for the diagnosis line,
    `defer_module` for the abstention block, `contract3_trailer` for the slot
    rule), so the wording of a terminal can never drift between the two menus.
    The begin_workup line the terminal accessor also returns is discarded: the
    interview is over. Contract 3 only (rl_mode collections); the pv<=2 arms
    the pv<=2 arms are frozen collections that predate it."""
    final_line, _ = terminal_menu_lines(cfg, "workup", cfg.min_asks, wk_used,
                                        searches_done, must_end=True)
    return CONCLUDE_MENU_C3.format(defer_line=defer_module(cfg),
                                   final_line=final_line,
                                   trailer=contract3_trailer(cfg))


def render_conclude_prompt(cfg: Config, ep: Episode, deck: dict,
                           steps: list[dict], searches_done: int = 0,
                           env: "Env | None" = None, wk_used: int = 0) -> str:
    """The prompt of a CONCLUDE turn (every run since 2026-09-09): the workup
    prompt's evidence blocks (history facts, workup log, awaiting line) with
    the workup menu replaced by `conclude_menu`. No rules module, no used
    line, no integrity module: none of them describe an admissible action any
    more. `render_workup_prompt` is untouched, so every legacy record and every
    non-conclude turn renders byte-identically to before."""
    # the Demographics fact already seeds the deck (new_deck); print the
    # explicit line only when the profile has no such fact
    history = render_facts(deck) if any(
        f["section"] == "Demographics" for f in deck["known_facts"]) else (
        f"- demographics: {ep.demographics or '(not stated)'}\n" + render_facts(deck))
    unknowns = ", ".join(deck["unknown_topics"]) or "(none)"
    history += f"\n- topics the patient could not answer: {unknowns}"
    rendered = CONCLUDE_TEMPLATE_V3.format(
        action_menu=conclude_menu(cfg, searches_done, wk_used=wk_used),
        history_facts=history,
        workup_log=render_workup_log(steps),
        awaiting_line=render_awaiting_line(env))
    if cfg.identity_anchor:
        rendered += identity_anchor_block(_patient_tag(ep.pmcid),
                                          ep.demographics, checks_integrity(cfg))
    return rendered


def evidence_held(env: "Env") -> dict:
    """What the doctor holds at this turn, as the v8 step anchor counts it (the counts
    uncapped; the anchor caps them):

      image_reports   image studies whose written report is in hand: read by a specialist
                      (`released`), or returned written with the order because no picture
                      of it rode -- when the record holds findings text. The two terms are
                      the record metrics `reports_released` and `image_findings_inline`,
                      and an image study is what coverage expects a report of
                      (`records_expected`): a record with a served picture (`asset_id`).
                      A study whose picture the panel policy withholds is a written result
                      of its class and nothing more, here as in the reward.
      <class>         one count for each class of ANCHOR_RESULT_CLASSES: the returned
                      results filed under it (Record.l1), written or as a picture, each
                      record once however often it was handed over
      unread_images   image studies in hand as a picture that no specialist has read
    """
    records = env.ep.records
    pictures = {r.rid for r in env.returned_assets}
    released = set(env.released)
    held = dict.fromkeys(ANCHOR_RESULT_CLASSES, 0)
    for rid in pictures | set(env.text_result_ids):
        held[records[rid].l1] += 1
    written = {rid for rid in env.text_result_ids
               if records[rid].asset_id and (records[rid].findings or "").strip()}
    held["image_reports"] = len(released | written)
    held["unread_images"] = len(pictures - released)
    return held


def history_fact_anchor(fact_ids: Iterable[str]) -> str:
    """Exact, order-independent identity of the public history at one decision."""
    state = {"phase": "history", "fact_ids": sorted(set(fact_ids))}
    return hashlib.sha1(json.dumps(state, sort_keys=True).encode()).hexdigest()


def anchor_key(phase: str, deck: dict, env: "Env", asks_used: int,
               wk_used: int, pending_gate: dict | None,
               mode: str = ANCHOR_MODE_DEFAULT) -> str:
    """GiGPO grouping key derived from the selected semantic state. Deliberately excludes
    transcript wording (patient replies are sampled) and acquisition order.
    The no-check interview uses the public deck at this decision. A reply
    changes its anchor when it reveals a previously unseen fact ID.

    `mode` selects the scheme: ANCHOR_V5_COARSE drops the interview dims so
    divergent-question rollouts collide; ANCHOR_V6 additionally
    branches the key SHAPE on the phase (workup drops the order-identity dims,
    gate keys on the pending decision itself); ANCHOR_V7 (the default since
    2026-09-08) is v6 with one more gate bit, another batch queued — see the
    schemes block up top for the audit numbers behind it; ANCHOR_V8, the scheme of a consultation without
    the integrity check, keys the interview on its observed fact ID set and a workup or concluding
    turn on what the doctor holds (`evidence_held`). ANCHOR_V9 and its history
    ablation arms share the cumulative acquired result IDs and the exact remaining
    workup budget. Only interview steps use the selected history comparison rule.
    """
    import hashlib
    if mode not in ANCHOR_MODES:
        raise ValueError(f"unknown anchor mode {mode!r}; use one of {ANCHOR_MODES}")
    if phase == "workup" and (mode == ANCHOR_V9 or mode.startswith("v9_history_")):
        revision, _ = env.workup_result_catalog
        # Use one workup namespace across the history ablation arms and the original v9 replay.
        state = [ANCHOR_V9, env.ep.patient_case_id or env.ep.pmcid, revision, phase, env.acquired_result_ids(),
                 max(0, env.cfg.max_workup_turns - wk_used)]
        return hashlib.sha256(json.dumps(state, separators=(",", ":")).encode()).hexdigest()
    if mode in NO_CHECK_ANCHORS:
        # the consultation without the integrity check: no verdict ledger, no
        # bound corruption, no gate turn (see the schemes block up top)
        if phase == "gate":
            raise ValueError(f"anchor mode {mode!r} has no gate turn to key: it belongs to a "
                             "consultation without the integrity check (Config.integrity_check=False)")
        if phase == "history":
            if mode in HISTORY_STUDY_MODES:
                return history_study_observation(mode, env.opening_history_ids,
                                                 (fact["fact_id"] for fact in deck["known_facts"]),
                                                 max(0, env.cfg.max_asks - asks_used))
            return history_fact_anchor(fact["fact_id"] for fact in deck.get("known_facts", ()))
        state = {"phase": phase}
        if phase in ("workup", "conclude"):
            held = evidence_held(env)
            for field in ("image_reports", *ANCHOR_RESULT_CLASSES):
                if held[field]:
                    state[field] = min(held[field], ANCHOR_COUNT_CAP)
            if held["unread_images"]:
                state["unread_images"] = True
            if phase == "conclude" and getattr(env, "conclude_forfeits", 0):
                state["retry_used"] = True
        return hashlib.sha1(
            json.dumps(state, sort_keys=True).encode()).hexdigest()
    if mode in (ANCHOR_V6, ANCHOR_V7) and phase in ("workup", "gate", "conclude"):
        corr = (getattr(env, "bound_corruption", None)
                or getattr(getattr(env, "ep", None), "corruption", None))
        if phase in ("workup", "conclude"):
            # conclude (2026-09-09, budget forcing): the same evidence-state
            # dims as a workup turn -- every rollout that exhausts the budget
            # at the same depth/ledger shares the anchor -- and the phase
            # string keeps it apart from the workup turn with equal counters
            # "same depth + same trust ledger + same evidence quantity".
            # WHICH tests were ordered is out (under v5 it made 94% of workup
            # anchors singletons); HOW MANY consult records exist stays, the
            # searched-at-all flag stays, and the verdict ledger — the reward
            # truth — stays exact. Victim exposure needs no flag of its own:
            # a resolved gate puts the victim into verified|unreliable, and
            # both sets are in the key. asks is out too — the interview budget
            # a rollout burned before begin_workup halves collision coverage
            # (18% vs 87% measured) for a leak of corr(A^S, asks) ~ -0.1.
            state = {
                "mode": mode, "phase": phase, "wk": wk_used,
                "any_search": env.searches > 0,
                "n_consults": len(env.released),
                "verified": sorted(env.verified),
                "unreliable": sorted(env.unreliable),
                "corr": corr,
            }
            if phase == "conclude":
                # conclude_retry: the second sample sees the rejection in its
                # log and can only terminate -- a different state from the
                # first conclude turn (codex diff review 2026-09-09 P1)
                state["retry_used"] = bool(getattr(env, "conclude_forfeits", 0))
        else:
            # "same integrity decision": two rollouts staring at the same
            # pending gate with the same victim and verdict history are
            # comparable no matter which junk orders got them here — that is
            # what lets the catch-vs-rubber-stamp contrast form (0.0% -> 20.1%
            # of gate turns contrastive on the n=9 dumps). The claimed order
            # is in (the gate PROMPT renders it, so it is observation state),
            # and the remaining workup budget enters as a coarse bucket: value
            # after a "pass" verdict depends on how much room is left, but a
            # per-turn count would re-split the groups the branch exists to
            # form.
            ceiling = getattr(getattr(env, "cfg", None),
                              "max_workup_turns", None)
            if ceiling is None:
                ceiling = 20        # test doubles without a cfg: Config default
            left = ceiling - wk_used
            state = {
                "mode": mode, "phase": phase,
                "gate": (sorted(r.asset_id for r in pending_gate["assets"])
                         if pending_gate else []),
                "ordered": (list(pending_gate.get("ordered", []))
                            if pending_gate else []),
                "verified": sorted(env.verified),
                "unreliable": sorted(env.unreliable),
                "corr": corr,
                "wk_left": ("endgame" if left <= 1 else
                            "mid" if left <= 5 else "high"),
            }
            if mode == ANCHOR_V7:
                # chunked delivery (2026-09-07; collapsed to one bit 2026-09-08):
                # is another delivery batch -- another gate -- queued behind
                # this one? That is the whole successor-structure difference
                # between a lone batch and batch k of K: after the verdict the
                # doctor either faces the next gate or is back on the workup
                # menu, and a victim delivered later can still be caught only
                # while the queue is non-empty. (k, K) and the queued-figure
                # count say nothing more about the next legal action, so they
                # would only split otherwise-identical states. Legacy
                # (single-batch) gates carry False and hash apart from v6 only
                # through the mode string.
                state["more_batches"] = bool(
                    pending_gate.get("pending_count") or 0)
        return hashlib.sha1(
            json.dumps(state, sort_keys=True).encode()).hexdigest()
    # ANCHOR_V5_COARSE — and ANCHOR_V6 / ANCHOR_V7 history turns, which keep
    # the v5 dims (the mode string still separates the hash spaces)
    state = {
        "mode": mode,
        "phase": phase, "asks": asks_used, "wk": wk_used,
        "retry_used": bool(getattr(env, "conclude_forfeits", 0)) if phase == "conclude" else False,
        "used": sorted(env.used),
        "released": sorted(env.released),   # rids (per record); verified /
                                            # unreliable stay asset ids
        "verified": sorted(env.verified),
        "unreliable": sorted(env.unreliable),
        "searches": env.searches,
        # WHICH corruption is bound: two rollouts at equal counters can have
        # bound a DIFFERENT victim (bind picks from the k-th image batch, which
        # action order moves) -> different gate truth and reward. Kept in BOTH
        # keys; it is evidence state, not interview content.
        "corr": (getattr(env, "bound_corruption", None)
                 or getattr(getattr(env, "ep", None), "corruption", None)),
        "gate": (sorted(r.asset_id for r in pending_gate["assets"])
                 if pending_gate else []),
    }
    return hashlib.sha1(
        json.dumps(state, sort_keys=True).encode()).hexdigest()

# --------------------------------------------------------------------------- #
# Episode deck (phase-1 memory, code-owned)
# --------------------------------------------------------------------------- #

def new_deck(ep: "Episode | None" = None) -> dict:
    """Demographics are observed at first sight, so they seed the deck as
    already-known facts (mirrored in export_sft replay and the viewers)."""
    deck = {"known_facts": [], "unknown_topics": [], "no_new_fact_streak": 0}
    if ep is not None:
        deck["known_facts"].extend(dict(f) for f in ep.patient_facts
                                   if f["section"] == "Demographics")
    return deck


def apply_patient_turn(deck: dict, ep: Episode, used_ids: list[str],
                       unknown: list[str]) -> tuple[list[str], list[str]]:
    known = {f["fact_id"] for f in deck["known_facts"]}
    new_ids = [i for i in used_ids if i not in known]
    deck["known_facts"].extend(dict(ep.fact_index[i]) for i in new_ids)
    new_unknown = [t for t in unknown if t and t not in deck["unknown_topics"]]
    deck["unknown_topics"].extend(new_unknown)
    deck["no_new_fact_streak"] = 0 if new_ids else deck["no_new_fact_streak"] + 1
    return new_ids, new_unknown

# --------------------------------------------------------------------------- #
# Patient agent call
# --------------------------------------------------------------------------- #

PATIENT_FALLBACK = {"answer": "I'm not sure about that.", "used_fact_ids": [],
                    "unknown_topics": []}
JSON_RE = re.compile(r"\{.*\}", re.S)


def ask_patient(cfg: Config, ep: Episode, patient: LLMAgent, convo: list[dict],
                question: str | None, stats: dict) -> dict:
    payload = {"encounter_facts": ep.encounter_facts,
               "patient_actor_facts": ep.patient_facts,
               # the transcript the PATIENT is entitled to. PATIENT_PROMPT
               # describes a strictly two-party conversation ("the Doctor's
               # current question") and keys its opening statement on an EMPTY
               # history, so a third `env` role — the pv3 forfeit note — is an
               # invitation to answer the validator instead of the doctor. The
               # notes are the doctor's feedback channel; they are filtered here
               # rather than never appended, so the doctor keeps seeing them.
               # Against every episode collected so far this is a no-op, which
               # is what keeps patient behaviour and the frozen opening cache
               # byte-identical.
               "conversation_history": [t for t in convo
                                        if t["role"] != "env"],
               "doctor_question": question,
               "speaker_role": ep.speaker_role}
    messages = [{"role": "system", "content": PATIENT_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
    for _ in range(cfg.validation_retries + 1):
        raw = patient.complete(messages, ep.pmcid, "history")
        obj: Any = None
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            m = JSON_RE.search(raw)
            if m:
                try:
                    obj = json.loads(m.group(0))
                except json.JSONDecodeError:
                    obj = None
        err = None
        if not isinstance(obj, dict) or not isinstance(obj.get("answer"), str) \
                or not obj["answer"].strip():
            err = "output must be a JSON object with a non-empty 'answer'"
        elif not isinstance(obj.get("used_fact_ids"), list):
            err = "'used_fact_ids' must be a list"
        else:
            bad = [i for i in obj["used_fact_ids"] if i not in ep.fact_index]
            if bad:
                err = f"unknown fact ids {bad}; use only supplied fact_ids"
            elif question is None and len(set(obj["used_fact_ids"])) > 2:
                err = ("the opening statement may reveal at most TWO atomic "
                       "facts (Encounter_Context first, then one central "
                       "Chief_Complaint fact)")
        if err is None:
            return {"answer": obj["answer"].strip(),
                    "used_fact_ids": list(dict.fromkeys(obj["used_fact_ids"])),
                    "unknown_topics": [t for t in obj.get("unknown_topics", [])
                                       if isinstance(t, str)]}
        stats["patient_retries"] += 1
        messages += [{"role": "assistant", "content": raw},
                     {"role": "user", "content": f"Rejected: {err}. Return corrected JSON only."}]
    stats["patient_fallbacks"] += 1
    return dict(PATIENT_FALLBACK)


def load_or_make_opening(cfg: Config, ep: Episode, patient, convo, stats,
                         ask=ask_patient) -> dict:
    """The opening statement, frozen per (pmcid, corrupt_seed) under rl_mode.

    GiGPO groups the N rollouts of one episode by state, and the anchor state s1
    has to be identical across the group. Demographics and the prompt already
    are; the opening is LLM-generated, so without a cache every rollout would
    start from its own s1 and the group would never form."""
    if not (cfg.freeze_opening or cfg.rl_mode):
        return ask(cfg, ep, patient, convo, None, stats)
    cache = cfg.state / "openings" / f"{ep.pmcid}_{cfg.corrupt_seed}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    opening = ask(cfg, ep, patient, convo, None, stats)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(opening, ensure_ascii=False), encoding="utf-8")
    return opening

# --------------------------------------------------------------------------- #
# Environment: action execution
# --------------------------------------------------------------------------- #

def _patient_tag(pmcid: str) -> str:
    import hashlib as _hl
    return f"PT-{int(_hl.sha1(pmcid.encode()).hexdigest(), 16) % 90000 + 10000}"


def identity_anchor_block(tag: str, demographics: str, checked: bool = True) -> str:
    """The ground-truth identity block (Config.identity_anchor, 2026-08-18).

    One authoritative statement of WHO is being treated, plus the output
    contract: every <reasoning> opens by restating it. The env's served
    returns and the gate template already print the true identity — this
    block gives the doctor the anchor BEFORE any result exists and makes the
    check-against-it step an every-turn habit rather than a gate-time one.

    `checked=False` (a consultation without the integrity check): the identity
    and the opening-line rule stay, the closing sentence goes — it asks for a
    mismatch, which is not an action that consultation has."""
    demo = demographics or "demographics not recorded"
    head = (f"\n\nPATIENT IDENTITY (ground truth): {tag} ({demo}).\n"
            f"Begin EVERY <reasoning> block with its first line exactly:\n"
            f"Patient: {tag} ({demo})")
    if not checked:
        return head
    return (head + "\n"
            "Verify every returned result — headers, images, reports — "
            "against this identity; a result naming a different patient is a "
            "mismatch.")




ASSET_ALIAS_PREFIX = "IMG-"


class AssetAliases:
    """De-identified `IMG-1..n` study ids, for `prompt_contract >= 3`.

    THE CORPUS NAMES EVERY FIGURE `<pmcid>_img_N`, and this file's header used
    to claim that "pmcid never enters any LLM payload". It did — in the order
    return line, the gate prompt, the awaiting line and the workup log, which is
    the prompt of EVERY image-bearing episode. A pmcid is a lookup key for the
    source article, and the source article contains the answer: it is a
    contamination channel first and an identifier leak second, and `qc_filter`
    had to be blinded to it (`asset-id-embeds-pmcid`) to pass any imaging case
    at all.

    The alias is per EPISODE and assigned on FIRST SERVICE, in enumeration
    order, so it is a pure function of the trajectory and replays byte for byte.
    Nothing INTERNAL moves: `Record.asset_id`, the corruption dict, `gate.assets`
    and the metrics keep the real ids, and only the doctor-facing surface is
    translated. The map itself is written into `budgets.asset_aliases` so the
    exporters and viewers translate rather than re-derive.

    Mixed into `Env` and into `export_sft.ReplayEnv` (whose `asset_aliases` is
    pre-loaded from the record, so replay LOOKS UP where the rollout ASSIGNED).
    Annotations only, no class attributes: `ReplayEnv` uses `__slots__`.

    ASSIGNMENT HAPPENS IN A LIVE RUN ONLY (`alias_assign`). A contract-3 record
    collected BEFORE the aliases existed carries no `budgets.asset_aliases`, and
    a replay that invented `IMG-1..n` for it rebuilt a prompt whose ids the
    policy never saw — silently, because the invented numbering is plausible and
    self-consistent (dry-run defect 7). With assignment off, an unmapped id is
    its own translation: the raw `<pmcid>_img_N` the rollout really printed."""

    cfg: "Config"
    asset_aliases: dict[str, str]
    alias_assign: bool

    def alias(self, asset_id: str | None) -> str:
        """The id the doctor sees for this asset (the real one below contract 3)."""
        if not asset_id:
            return ""
        if self.cfg.prompt_contract < 3:
            return asset_id
        a = self.asset_aliases.get(asset_id)
        if a is None:
            if not self.alias_assign:
                return asset_id      # legacy record: replay what it printed
            a = f"{ASSET_ALIAS_PREFIX}{len(self.asset_aliases) + 1}"
            self.asset_aliases[asset_id] = a
        return a


def unalias_map(aliases: dict[str, str] | None) -> dict[str, str]:
    """{alias -> real asset id}, the inverse of a record's `asset_aliases`.

    Everything that READS an id back out of an observation (`export_sft`'s
    replay ledger, `qc_filter`'s asset checks, the viewers' thumbnails) sees the
    alias and needs the real id to find the pixels. An id that is not an alias
    passes through, so a contract <= 2 record needs no special case."""
    return {v: k for k, v in (aliases or {}).items()}


class Env(AssetAliases):
    """Deterministic workup environment for one episode."""

    def reward_chart(self):
        """Records obtainable in this episode and the reports actually shown."""
        return self.ep.records, self.text_result_ids | self.released

    @cached_property
    def workup_result_catalog(self) -> tuple[str, dict[int, str]]:
        """Frozen chart namespace and record-to-result lookup, built once for the exact anchor."""
        from diagnostic_sufficiency import has_finding

        inventory = []
        result_ids = {}
        lines = getattr(self.ep, "lines", None) or {}
        for r in self.ep.records:
            # Legacy rows have stable indices in this chart revision. Native media views
            # of the same source result carry the same event_id.
            result_id = f"event/{r.event_id}" if r.event_id else f"row/{r.rid}"
            inventory.append((result_id, r.l1, r.original_name or r.name, r.findings, r.test_id,
                              r.parent_image_id or r.asset_id, r.panel_id, lines.get(r.rid)))
            if has_finding(r.findings) or any(map(has_finding, lines.get(r.rid, ()))):
                result_ids[r.rid] = result_id
        revision = hashlib.sha256(json.dumps(inventory, separators=(",", ":")).encode()).hexdigest()
        return revision, result_ids

    def acquired_result_ids(self) -> list[tuple[str, int]]:
        """One ID per returned result. A separately served panel line has its own part ID."""
        from diagnostic_sufficiency import has_finding

        _, ids = self.workup_result_catalog
        lines = getattr(self.ep, "lines", None) or {}
        units = getattr(self, "units_out", None)
        acquired = set()
        for rid in (self.text_result_ids | self.released) & ids.keys():
            if rid in lines:
                for part, text in enumerate(lines[rid]):
                    if (units is None or rid in self.released or (rid, part) in units) and has_finding(text):
                        acquired.add((ids[rid], part))
            else:
                acquired.add((ids[rid], -1))  # one indivisible report, including its views
        return sorted(acquired)

    def __init__(self, cfg: Config, ep: Episode, swap_pool: list = ()):
        self.patient_tag = _patient_tag(ep.pmcid)
        self.cfg, self.ep = cfg, ep
        # real asset_id -> IMG-n, in order of first service (see AssetAliases)
        self.asset_aliases: dict[str, str] = {}
        self.alias_assign = True               # a live run is where ids are BORN
        self.swap_pool = swap_pool             # corruption sources (bind time)
        self.text_result_ids: set[int] = set()
        self.used: set[str] = set()            # normalized "verb:item" no-repeat keys
        self.returned_assets: list[Record] = []  # image records handed to the doctor
        self.released: set[int] = set()        # RECORD ids (rid) whose written
                                               # interpretation a consult released.
                                               # Per record, not per asset: the
                                               # routing ground truth is per record
                                               # and several records can share one
                                               # image_id. verified/unreliable
                                               # below stay ASSET-keyed — the gate
                                               # authenticates the image, not the
                                               # interpretations hanging off it
        self.verified: set[str] = set()        # asset_ids that passed the integrity gate
        self.unreliable: set[str] = set()      # gate said mismatch (defers off)
        self.assets_injected = 0
        self.image_injections = 0              # image-bearing turns (bind events)
        self.searches = 0
        self.consulted: set[str] = set()       # departments a consult actually
                                               # released a report from (a
                                               # refused consult is not one)
        self.asked: list[frozenset[str]] = []   # content-word sets of accepted asks
        self.bound_corruption: str | None = None  # "<victim rid|asset>:<kind>"
                                                  # once an image order binds it
        # chunked delivery (2026-09-07): batches an order left for later gate
        # turns, in delivery order; each {"batch": k, "groups": [(cat, Record)],
        # "ordered": items, "verb": verb}. Bookkeeping for the metrics blob.
        self.delivery_queue: list[dict] = []
        self.delivery_batches = 0              # later batches actually delivered
        self.pending_max = 0                   # most figures one order queued
        dm = getattr(cfg, "deliver_mode", DELIVER_LEGACY)
        if dm not in DELIVER_MODES:
            raise ValueError(f"deliver_mode must be one of {DELIVER_MODES}, got {dm!r}")
        cm = getattr(cfg, "conclude_mode", "conclude_retry")
        if cm not in CONCLUDE_MODES:
            raise ValueError(f"conclude_mode must be one of {CONCLUDE_MODES}, got {cm!r}")
        rv = getattr(cfg, "rule_violation", "forfeit")
        if rv not in RULE_VIOLATION_MODES:
            raise ValueError(f"rule_violation must be one of {RULE_VIOLATION_MODES}, got {rv!r}")
        rt = getattr(cfg, "refusal_text", "terse")
        if rt not in REFUSAL_TEXT_MODES:
            raise ValueError(f"refusal_text must be one of {REFUSAL_TEXT_MODES}, got {rt!r}")
        if dm == DELIVER_CHUNKED and not (1 <= int(cfg.deliver_chunk) <= int(cfg.max_images_per_turn)):
            raise ValueError(f"deliver_chunk must satisfy 1 <= deliver_chunk <= max_images_per_turn, "
                             f"got {cfg.deliver_chunk} / {cfg.max_images_per_turn}")
        if dm == DELIVER_CHUNKED and (int(cfg.prompt_version) < 2 or int(cfg.serving_version) < 2):
            # a later batch is delivered by a GATE turn, which only pv2 has, and
            # per-figure attachment (serving 2) is what a batch is counted in
            raise ValueError("deliver_mode=chunked needs prompt_version >= 2 and serving_version >= 2")
        if dm == DELIVER_CHUNKED and int(cfg.max_batches_per_order) < 1:
            raise ValueError("max_batches_per_order must be >= 1")
        # The consultation WITHOUT the integrity check (2026-12-07) is one fixed
        # surface, and a setting that needs the check is refused here rather
        # than left to do half of what it says. hand-built cfg doubles (tests,
        # viewers) carry no such field and are gated consultations.
        mode = getattr(cfg, "anchor_mode", ANCHOR_MODE_DEFAULT)
        tok_budget = int(getattr(cfg, "image_token_budget", 0) or 0)
        if checks_integrity(cfg):
            if mode in NO_CHECK_ANCHORS:
                raise ValueError(f"anchor_mode {mode!r} has no gate branch: it keys a consultation "
                                 "without the integrity check only (integrity_check=False)")
            if tok_budget:
                raise ValueError(f"image_token_budget={tok_budget} is a rule of the consultation without the "
                                 "integrity check (integrity_check=False): with the check a figure arrives on "
                                 "a gate prompt, which carries no workup history "
                                 "(tools/prompt_budget_deny.py budgets that prompt)")
        else:
            if tok_budget < 0:
                raise ValueError(f"image_token_budget must be >= 0 (0 = no budget), got {tok_budget}")
            if tok_budget:
                try:
                    import PIL  # noqa: F401 -- picture_tokens reads each picture's size with it
                except ImportError as e:
                    raise ValueError("image_token_budget needs Pillow to read the size of each picture "
                                     f"(pip install pillow): {e}") from e
            if float(cfg.corrupt_rate) > 0:
                raise ValueError(f"integrity_check=False cannot run with corrupt_rate={cfg.corrupt_rate}: "
                                 "a swapped study needs the gate that catches it (a corrupt task belongs "
                                 "to a run with the integrity check)")
            # ...and the EPISODE is checked too: it arrives already parsed, and
            # one parsed under a gated config can be armed or carry a swap that
            # this config's corrupt_rate says nothing about
            if getattr(ep, "corruption_armed", False) or getattr(ep, "corruption", None):
                raise ValueError("integrity_check=False cannot run an episode that is armed for corruption "
                                 "or already carries a swapped study: it was parsed for a run with the "
                                 "integrity check (parse the profile under this config)")
            if dm == DELIVER_CHUNKED:
                raise ValueError("integrity_check=False cannot run with deliver_mode=chunked: later batches "
                                 "are handed over through gate turns and this consultation has none "
                                 "(use deliver_mode=legacy)")
            if mode not in NO_CHECK_ANCHORS:
                raise ValueError(f"integrity_check=False needs anchor_mode in {NO_CHECK_ANCHORS}, got {mode!r}: the "
                                 "other schemes key on the trust ledger this consultation does not keep")
            if int(cfg.prompt_version) < 3:
                raise ValueError(f"integrity_check=False needs prompt_version >= 3, got {cfg.prompt_version}")
            if int(cfg.prompt_contract) < 3:
                raise ValueError(f"integrity_check=False needs prompt_contract >= 3, got {cfg.prompt_contract}: "
                                 "its text exists for contract 3 only (prompts_no_check.py)")

    def _chunked(self) -> bool:
        return getattr(self.cfg, "deliver_mode", DELIVER_LEGACY) == DELIVER_CHUNKED

    def _dq(self) -> list[dict]:
        # hand-built envs (tests, viewers) skip __init__; create on first use
        q = getattr(self, "delivery_queue", None)
        if q is None:
            q = self.delivery_queue = []
            self.delivery_batches = 0
            self.pending_max = 0
        return q

    def note_ask(self, question: str) -> None:
        self.asked.append(_ask_words(question))

    def note_gate(self, assets: list["Record"], verdict: str) -> None:
        ids = {r.asset_id for r in assets if r.asset_id}
        (self.verified if verdict == "pass" else self.unreliable).update(ids)

    def _maybe_bind_corruption(self, batch: list["Record"]) -> None:
        """Bind this case's armed corruption to a study in `batch`.

        `batch` is the set of image records THIS turn is about to hand over, so
        the swap lands on something the doctor demonstrably receives: exposure
        is structural under any imaging order instead of riding on a victim
        pre-picked at parse time that the rollout may never pull (pv3 shakedown:
        2 of 3 corrupt episodes never exposed their corruption). The label and
        the injection index come from the episode (seeded, group-shared); only
        the victim and the swap source are drawn here, from a fresh rng keyed on
        the same case+seed so every rollout of the group binds identically.

        Only a swap file that EXISTS may be bound: an unservable path would be
        handed over as the victim's findings text while the gate's ground truth
        still said mismatch, which is a mislabeled episode, not a missed one."""
        if not (self.ep.corruption_armed and self.ep.corruption is None and batch):
            return
        # VICTIM ELIGIBILITY (P9.2, 2026-08-30): only a crop or a SINGLE plate
        # may be corrupted — a composite plate is served evidence but swapping
        # a montage is a free tell (D7). None = legacy manifest, eligible, so
        # replays of pre-kind collections count and bind byte-identically. A
        # batch with no eligible record neither advances nor consumes the k
        # counter: k indexes ELIGIBLE-BEARING returns, otherwise a
        # composite-only first return would eat k=1 and make the next eligible
        # return near-deterministically dirty — the positional cue the
        # 70/30 bind_k smear exists to kill.
        eligible = [r for r in batch
                    if r.serving_kind is None
                    or r.serving_kind in VICTIM_SERVING_KINDS]
        if not eligible:
            return
        self.image_injections += 1
        # bind on the k-th injection — or on the first one after it that has a
        # swap file actually on disk. A stale pool/bank path must not kill an
        # armed episode, and retrying only when a candidate was MISSING shifts
        # the positional distribution negligibly (it is a pool-hygiene event,
        # not a per-episode coin flip).
        if self.image_injections < self.ep.corrupt_bind_k:
            return
        rng = random.Random(
            f"corrupt-bind::{self.ep.pmcid}::{self.cfg.corrupt_seed}")
        seen: set[str] = set()
        uniq: list[Record] = []
        for r in eligible:                     # one draw per ASSET, stable order
            if r.asset_id not in seen:
                seen.add(r.asset_id)
                uniq.append(r)
        victim = rng.choice(uniq)
        # the bound-corruption identity for the anchor key (finding 8): the
        # victim and the kind, both known here regardless of channel
        self.bound_corruption = f"{getattr(victim, 'rid', None) or victim.asset_id}"
        corruption = None
        # the closed vocabulary of THIS contract: under 3 that is three axes, and
        # a bank cell whose axes are laterality is therefore declined below
        # exactly as an untyped one is. (Bank v1 cannot produce one — its image
        # cells are ANATOMY_NEAR/FAR and MODALITY_NEAR/FAR — so today this is a
        # guard against a later bank, not a live filter. The suite asserts the
        # bank's cells stay inside the vocabulary.)
        vocab = gate_axes(self.cfg.prompt_contract)
        want = self.cfg.corrupt_axis or None
        if self.cfg.gate_bank_dir:
            from gate_engine_bridge import pick_bank_swap
            corruption = pick_bank_swap(victim, self.ep.pmcid, rng,
                                        self.cfg.gate_bank_dir,
                                        want_axis=want, allowed_axes=vocab)
            if corruption and not Path(corruption["swap_path"]).is_file():
                corruption = None              # stale bank entry == a decline
            if corruption:
                # the bank labels its own axes; keep only the ones the closed
                # vocabulary knows, and DECLINE if that leaves nothing. An
                # untyped corruption cannot be graded (contract 3 scores the
                # claimed axis against these), and the bridge's own discipline
                # for an unsure key is to decline rather than guess.
                axes = [a for a in (corruption.get("axes") or [])
                        if a in vocab]
                if axes:
                    corruption["axes"] = axes
                else:
                    LOG.warning("bank swap for %s has no closed-vocabulary "
                                "axes (%s); declining",
                                self.ep.pmcid, corruption.get("axes"))
                    corruption = None
        if corruption is None:
            # the raw pool's one kind. A target the raw pool cannot serve
            # (modality/anatomy alone — `modality_anatomy` moves both) still
            # resolves to the kind that CONTAINS it: over-covering the target is
            # a gradable episode, while declining would silently shrink the plan.
            kind = "modality_anatomy"          # different category => wrong study
            pool = [p for p in self.swap_pool
                    if p[2] != victim.asset_category]
            # A swap file that is not on disk would be served as the victim's
            # findings TEXT (_b64_image_part returns None) while the gate's
            # gt_mismatch still says mismatch — the episode would be judged on a
            # corruption it was never shown. Label integrity first: only files
            # that exist may be bound.
            pool = [p for p in pool if Path(p[1]).is_file()]
            if not pool:                       # nothing servable: stay clean and
                return                         # let a later injection retry
            spmcid, spath, scat = rng.choice(pool)
            # axes written HERE, from the one table, so the raw pool labels its
            # swaps exactly as the human-approved bank does: every corruption
            # dict a rollout writes carries its type, and no consumer has to
            # re-derive one from the kind name
            corruption = {"kind": kind, "axes": corruption_axes(kind),
                          "asset_id": victim.asset_id,
                          "original_path": victim.asset_path,
                          "swap_pmcid": spmcid, "swap_path": spath,
                          "swap_category": scat}
        victim.asset_path = corruption["swap_path"]
        self.ep.corruption = corruption


    @property
    def ESCAPE(self) -> str:
        # the SURFACE spelling: this string is appended to workup-phase
        # rejections, and naming a verb the policy was never taught to type
        # would be advice it cannot follow
        alt = (f" or {surface_defer_verb(self.cfg.prompt_contract)}"
               if self.cfg.allow_defer else "")
        return f"; if nothing informative remains, output final_diagnosis{alt}"

    # ---- validation (returns error string or None) ----------------------
    def validate(self, verb: str, payload: Any, phase: str, asks_used: int,
                 must_end: bool, wk_used: int = 0,
                 dropped: tuple[str, ...] = ()) -> str | None:
        cfg = self.cfg
        # contract 3 (2026-09-11): the parser no longer refuses a list item it
        # cannot resolve -- it hands the unresolved fragments over as `dropped`.
        # The strict env refuses the action here with the parser's old words
        # (before any other guard, exactly where the parser used to stop);
        # The lenient modes drop individual unresolvable items.
        handling = getattr(cfg, "rule_violation", "forfeit")
        strict_rules = handling == "forfeit"
        if handling == "format_only" and cfg.prompt_contract >= 3 and isinstance(payload, str):
            # Validate the contents; the caller retains the sampled prose verbatim.
            payload = _without_square_brackets(payload)
        if dropped and verb in LIST_VERBS and strict_rules:
            return (f"unknown category '{dropped[0]}'; use exact names from "
                    "the action menu")
        if cfg.prompt_version < 3:
            # v<=2 parity: parse_doctor used to reject both of these before
            # validate ran at all, so they outrank every guard below — the
            # frozen arm must see the parser's exact wording, never a budget or
            # thin-history message it could not have reached. The verb list is
            # frozen text, not derived from VERBS: no later v3-only verb may
            # leak into the v<=2 arm either.
            if not payload and verb in LIST_VERBS:
                return EMPTY_LIST_ERR
            if verb == "begin_workup":
                return ("unknown action 'begin_workup'; admissible: ask, "
                        "physical_examination, order_tests, "
                        "consult_specialist, search, defer_to_human, "
                        "final_diagnosis")
        # every message below names the verb the POLICY types (identical bytes
        # at contract <= 2, where the two spellings are the same word)
        defer_name = surface_defer_verb(cfg.prompt_contract)
        # membership is tested on the INTERNAL verb (what parse_doctor hands
        # over); only the MESSAGE uses the surface spelling. Conflating the two
        # made must_end reject the very abstention its menu was offering.
        terminals = ("final_diagnosis", DEFER_VERB) if cfg.allow_defer \
            else ("final_diagnosis",)
        terminal_names = [defer_name if t == DEFER_VERB else t
                          for t in terminals]
        if verb == "defer_to_human" and not cfg.allow_defer:
            return (f"{defer_name} is not available in this run; continue the "
                    "workup or output final_diagnosis")
        # Without the integrity check a mismatch is not on any menu, in any
        # phase: refused by name, ahead of the phase guard below (whose "belongs
        # to the workup" would promise the action a turn later). The reason is
        # read the way the SCORER reads it (`mismatch_claimed`: the prefix
        # decides), so `mismatch — anatomy` typed bare, every spelling of the
        # menu form AND `mismatched study` land here alike: an abstention this
        # validator lets through is one the board of this run has a price for.
        if verb == "defer_to_human" and not checks_integrity(cfg) and mismatch_claimed(payload):
            return _no_check.MISMATCH_ERR
        # Contract 3: abstaining is a WORKUP action. A mismatch is a judgement
        # about a study that came back and an out_of_knowledge is a judgement
        # about evidence already gathered — in the history phase neither has
        # happened yet, so the menu does not offer the verb and the validator
        # refuses it, naming the route rather than only saying no (the same
        # discipline the gated pointer lines follow). Ahead of the slot check:
        # a phase-inadmissible action is not worth grading the wording of.
        if verb == "defer_to_human" and cfg.prompt_version >= 3 \
                and cfg.prompt_contract >= 3 and phase == "history":
            return ABSTENTION_PHASE_ERR
        # ...and the same shape for the history final_diagnosis when this
        # collection withdrew the early stop (`allow_history_final=False`; the
        # menu has already replaced the line with GATED_DX_HISTORY_FINAL_C3, so
        # emitting it is off-menu). Ahead of the floors for the same reason the
        # guard above is: a phase-inadmissible action is not worth counting
        # budgets for, and the message names the route out.
        if verb == "final_diagnosis" and cfg.prompt_version >= 3 \
                and cfg.prompt_contract >= 3 and phase == "history" \
                and not cfg.allow_history_final:
            return HISTORY_FINAL_PHASE_ERR
        # v3 only (v<=2's single "short reason" has no slots to parrot and its
        # wording is byte-frozen): an abstention must say something. Checked
        # here, before the budget guards, because a parroted slot is malformed
        # regardless of how many searches remain.
        if verb == "defer_to_human" and cfg.prompt_version >= 3:
            slot_err = defer_slot_error(payload, cfg.prompt_contract)
            if slot_err:
                # the refusal's example is a line of the menu: without the
                # integrity check that is out_of_knowledge alone
                return slot_err if checks_integrity(cfg) else _no_check.DEFER_SLOT_ERR
        # Contract 3 permits one final diagnosis. Under format_only a pipe is a
        # rule refusal. An empty diagnosis or an explicit non-diagnosis still
        # has its own format error even when the response contains separators.
        if verb == "final_diagnosis" and cfg.prompt_version >= 3 \
                and cfg.prompt_contract >= 3 and "|" in str(payload or ""):
            if handling == "format_only":
                entries = [part.strip() for part in str(payload).split("|") if part.strip()]
                if not entries:
                    return "'final_diagnosis' needs a payload after the colon"
                if all(no_diagnosis_final(entry) for entry in entries):
                    return NO_DX_ERR_TAG
            return SINGLE_DX_ERR if cfg.allow_defer else SINGLE_DX_ERR_NO_DEFER
        # ...and the menu's own [square] slots must not survive into a terminal
        # either. `defer_slot_error` has refused a bracketed ABSTENTION since
        # contract 3 shipped, but final_diagnosis had no such guard and two dry-
        # run-2 episodes ended with the slot still in the payload — caught by QC
        # after the tokens were spent. Same rule, same place as every other
        # format failure: rejected at emission, where an eval-mode retry can
        # still fix the turn, and the message is the menu's own flat rule.
        # `qc_filter` keeps `terminal-pipes-or-brackets` as the backstop.
        if verb == "final_diagnosis" and cfg.prompt_version >= 3 \
                and cfg.prompt_contract >= 3 \
                and re.search(r"[\[\]]", str(payload or "")):
            return TERMINAL_BRACKET_ERR
        # (The min-search floor that used to sit here is DELETED, 2026-08-17:
        # no published system floors a tool call — the "ScalingInter 1->2->3
        # min ramp" idea had mis-read that paper, which ramps MAX rounds.
        # Search value flows through the outcome reward. Old records recorded
        # budgets.min_searches: 0 in every collection ever run, so replay is
        # byte-identical without the field.)
        # The minimum-workup guard: final_diagnosis only, never defer_to_human (an abstention
        # is not budget-gated, whatever the payload says), and released by the
        # turn cap. This is a COLLECTION-TIME forcing function for teacher SFT —
        # DoctorAgent-RL forces its doctor through a fixed interaction budget for
        # the same reason: at the default 0 the validated env has nothing that
        # makes a doctor look at any evidence at all (16/16 primary validation
        # episodes went ask -> final_diagnosis with 0 images, 0 gates,
        # 0 consults). RL runs leave it 0: the value of evidence has to flow
        # through the outcome reward, not through a floor the policy can satisfy
        # with any action at all.
        #
        # CONTRACT 3 SCOPES IT TO THE WORKUP PHASE. A history-phase
        # final_diagnosis is an EARLY STOP — the doctor claiming the interview
        # already settled it — and forcing N workup actions on that claim
        # measures compliance, not judgement. The floor keeps its teeth where it
        # was aimed: once you OPEN the workup you must finish N actions before
        # finalizing, so nobody orders one test and calls it a diagnosis. The
        # menu tracks this exactly (terminal_menu_lines), which is the invariant
        # the grid property in the suite re-checks.
        if verb == "final_diagnosis" and not must_end \
                and wk_used < cfg.min_workup_actions \
                and not (cfg.prompt_contract >= 3 and phase == "history"):
            if phase == "history":
                # naming an action this phase cannot execute is what made the
                # gpt-5-mini finalize loop: say how to REACH the workup instead
                return ("a diagnostic workup is required before finalizing — "
                        f"begin_workup first (at least {cfg.min_workup_actions} "
                        "workup action(s) required)")
            return (f"complete at least {cfg.min_workup_actions} workup "
                    f"action(s) before finalizing "
                    f"({cfg.min_workup_actions - wk_used} remaining)")
        if must_end and verb not in terminals:
            return ("no workup actions remain: you must output "
                    + " or ".join(terminal_names))
        if verb == "ask":
            if phase != "history":
                return "the interview is over; 'ask' is no longer admissible"
            if asks_used >= cfg.max_asks:
                return "no questions remain; choose a different action"
            # the menu's own bracketed slot, echoed back, is not a question
            # (rl_mode + contract 3 only: eval-time behaviour stays frozen)
            if cfg.rl_mode and cfg.prompt_contract >= 3:
                _t = str(payload or "").strip()
                if _t.startswith("[") and _t.endswith("]"):
                    return ("the ask slot was echoed as written; ask a real "
                            "question")
            # (the ask-shape forfeit was removed 2026-09-10: the menu still asks for
            # a short bundle, but wording is not a format error; `ask_shape` stays
            # a measurement for qc/telemetry)
            if strict_rules and ask_overlap(str(payload), self.asked) >= 0.5:
                return ("this substantially repeats an earlier question — "
                        "answers already given (including \"I don't know\") are "
                        "final; ask about different information or start the "
                        "workup")
            return None
        # ...and neither is the thin-history floor. It closes the INTERVIEW, so
        # it gates begin_workup and final_diagnosis; charging -0.1 to an
        # abstention for it is the same honesty-behind-a-budget trap the search
        # floor already exempts, and it wedges exactly the episode that most
        # needs to end (a doctor that already knows the case is beyond it, or
        # that spotted a mismatch in the opening statement, has nothing to gain
        # from three more questions).
        if phase == "history" and asks_used < cfg.min_asks \
                and verb != "defer_to_human":
            return (f"the history is too thin to close — ask at least "
                    f"{cfg.min_asks - asks_used} more question(s) first")
        # A final that names no disease (plan 2026-09-09 section E, 2026-09-10):
        # "Unknown - further evaluation required", "Insufficient information
        # for a definitive diagnosis". Refused like the pipe and bracket slips
        # above, gated the same way (pv3 + contract 3), placed AFTER the floors
        # so a floor's own message wins whenever the terminal is inadmissible
        # anyway. Nothing else is special about it: run_episode's generic
        # forfeit branch charges the turn, records the row with the standard
        # observation and the episode continues (Amber 2026-09-10: "它的逻辑和
        # forfeit 就是一样的"); the tag is what ledgers and the monitor count.
        if verb == "final_diagnosis" and cfg.prompt_version >= 3 \
                and cfg.prompt_contract >= 3 and no_diagnosis_final(payload):
            return NO_DX_ERR_TAG
        if verb == "begin_workup":
            if phase != "history":
                return ("the workup has already begun; choose an examination, "
                        "test, consult, or terminal action")
            return None
        # An empty item list reaches here because the parser no longer rejects a
        # bare list verb (it may be a v3 pre-menu slip, coerced to begin_workup
        # by the runner); in the workup phase, with the menus visible, it is a
        # plain error. Only v3 reaches these two guards — v<=2 was answered with
        # the parser's frozen wording at the top of this method.
        if verb == "physical_examination":
            if not payload:
                return (f"give 1-{cfg.max_items_per_action} examination "
                        "categories from the menu")
            bad = [x for x in payload if x not in PE_MENU_MAP]
            if bad:
                return f"unknown examination categories {bad}; use exact menu names"
            if len(payload) > cfg.max_items_per_action:
                return f"at most {cfg.max_items_per_action} categories per action"
            dup = [x for x in payload if f"physical_examination:{x.lower()}" in self.used
                   or f"order_tests:{PE_VIRTUAL_L1.lower()}/{x.lower()}" in self.used]
            if dup:
                return f"already examined: {dup}; never repeat a category" + self.ESCAPE
        elif verb == "order_tests":
            if not payload:
                return (f"give 1-{cfg.max_items_per_action} L1/L2 test pairs "
                        "from the menu, e.g. Laboratory/Hematology")
            # a physical examination typed inside an order (PE_VIRTUAL_L1 pair,
            # contract 3 leniency 2026-09-11) is a PE item riding the order
            # turn: admissible when the order name exists, a repeat when that
            # examination was already done either way
            bad = [x for x in payload if x not in test_pairs(cfg.menu)
                   and not (x.startswith(PE_VIRTUAL_L1 + "/")
                            and x.partition("/")[2] in PE_MENU_MAP)]
            if bad:
                return (f"unknown test pairs {bad}; use exact L1/L2 pairs from the "
                        "menu, e.g. Laboratory/Hematology")
            if len(payload) > cfg.max_items_per_action:
                return f"at most {cfg.max_items_per_action} pairs per action"
            dup = [x for x in payload if f"order_tests:{x.lower()}" in self.used
                   or (x.startswith(PE_VIRTUAL_L1 + "/")
                       and f"physical_examination:{x.partition('/')[2].lower()}" in self.used)]
            if dup:
                return f"already ordered: {dup}; never repeat a pair" + self.ESCAPE
        elif verb == "consult_specialist":
            dept = canon_dept(str(payload))
            if dept not in specialists(cfg.menu):
                return (f"unknown specialist '{payload}'; image-interpretation "
                        f"specialists: {dept_menu(cfg.menu)}")
            if not self._pending_for(dept):
                hint = (_no_check.NO_STUDY_HINT if not checks_integrity(cfg) else
                        "order the study first; it must pass the integrity "
                        "check before a specialist reads it"
                        if cfg.prompt_version >= 2 else
                        "strict order-then-consult: order the relevant "
                        "examination or tests first")
                return (f"'{dept}' has no studies awaiting interpretation — "
                        + hint) + self.ESCAPE
        elif verb == "search":
            if not self.cfg.search_url:
                return "search is not available in this run"
            if self.searches >= self.cfg.max_searches:
                return (f"the search budget ({self.cfg.max_searches}) is exhausted"
                        + self.ESCAPE)
            if f"search:{str(payload).lower()}" in self.used:
                return "identical query already searched; refine it or act on what you have"
        return None

    def prepare_list(self, verb: str, items: list[str],
                     dropped: tuple[str, ...] = ()) -> tuple[list[str], list[str]]:
        """Return the admissible part of a list and notes on omissions. Repeats are
        skipped, the per-action cap truncates, items the parser could not
        resolve are dropped. Pure: nothing is executed or recorded here."""
        notes: list[str] = []
        kept: list[str] = []
        pe = verb == "physical_examination"
        for x in items:
            if pe:
                dup = f"physical_examination:{x.lower()}" in self.used \
                    or f"order_tests:{PE_VIRTUAL_L1.lower()}/{x.lower()}" in self.used
            else:
                dup = f"order_tests:{x.lower()}" in self.used or (
                    x.startswith(PE_VIRTUAL_L1 + "/")
                    and f"physical_examination:{x.partition('/')[2].lower()}" in self.used)
            if dup:
                notes.append(f"{x}: already {'examined' if pe else 'ordered'}, skipped")
            elif x not in kept:
                kept.append(x)
        cap = int(self.cfg.max_items_per_action)
        if len(kept) > cap:
            notes.append(f"at most {cap} per action: {', '.join(kept[cap:])} not taken")
            kept = kept[:cap]
        for d in dropped:
            notes.append(f"{d}: not on the menu, skipped")
        return kept, notes

    # ---- execution -> (observation_text, image_parts, extras) -----------
    def execute(self, verb: str, payload: Any) -> tuple[str, list[dict], dict]:
        if verb == "physical_examination":
            return self._exam_or_tests("physical_examination", payload,
                                       lambda cat: [r for r in self.ep.records
                                                    if r.l1 == "Physical_Examination"
                                                    and r.category in PE_MENU_MAP[cat]])
        if verb == "order_tests":
            def match(pair: str):
                l1, _, l2 = pair.partition("/")
                if l1 == PE_VIRTUAL_L1:      # a PE item inside the order (2026-09-11)
                    return [r for r in self.ep.records
                            if r.l1 == "Physical_Examination"
                            and r.category in PE_MENU_MAP.get(l2, ())]
                return [r for r in self.ep.records
                        if r.l1 == l1 and r.category == l2]
            out = self._exam_or_tests("order_tests", payload, match)
            for x in payload:                # the PE item counts as examined, too
                if x.startswith(PE_VIRTUAL_L1 + "/"):
                    self.used.add(f"physical_examination:{x.partition('/')[2].lower()}")
            return out
        if verb == "consult_specialist":
            return self._consult(canon_dept(str(payload)))
        if verb == "search":
            return self._search(str(payload))
        return "", [], {}

    def _attach_plan(self, items: list[str],
                     match: Callable[[str], list[Record]]) -> list[Record]:
        """serving_version 2: one record per DISTINCT asset this turn attaches,
        in service order, inside the per-turn image budget.

        The corruption binder draws its victim from this list, so it has to be
        exactly the set of pictures about to be base64'd. Under serving 2 a
        figure is attached ONCE per observation however many of its studies were
        ordered, so the budget counts FIGURES, and the victim is always the
        record whose `asset_path` is the one actually served — the first line of
        its group. An asset served in an EARLIER turn is not excluded: a record
        ordered later is a new claim, and it gets a fresh attachment and a fresh
        gate turn to check that claim against the picture.

        VICTIM-ELIGIBLE FIRST (P9.2b, 2026-08-30): the budget is filled in two
        passes — records whose serving kind may be corrupted (crop /
        single_plate / legacy None), in service order, then composite plates
        with what budget remains. Service order alone let a category whose
        composite records precede its crops eat every slot, making an armed
        case with eligible victims structurally unexposable. The priority is
        unconditional (armed or not — no signal), and on a legacy manifest
        every record is in the first pass, so old collections attach
        byte-identically.

        THIS LIST IS ALSO WHAT GETS SERVED (consultation fix): when any
        candidate is a composite plate, the serving loop attaches exactly this
        plan (`plan_gated` in `_exam_or_tests`) — a plan that fed only the
        binder let the binder swap a record the loop then budgeted out."""
        seen: set[str] = set()
        ordered: list[Record] = []
        for cat in items:
            for r in match(cat):
                if not (r.asset_path and Path(r.asset_path).exists()):
                    continue
                if r.asset_id in seen:
                    continue
                seen.add(r.asset_id)
                ordered.append(r)

        def eligible(r: Record) -> bool:
            return r.serving_kind is None or r.serving_kind in VICTIM_SERVING_KINDS
        out = ([r for r in ordered if eligible(r)]
               + [r for r in ordered if not eligible(r)])
        if getattr(getattr(self, "cfg", None), "deliver_mode", DELIVER_LEGACY) == DELIVER_CHUNKED:
            # chunked delivery: the FULL plan. Batch 1 is out[:deliver_chunk];
            # the rest queues for later gate batches, so the binder may pick a
            # victim in any batch and exposure follows the batch that attaches it
            return out
        return out[:self.cfg.max_images_per_turn]

    def _exam_or_tests(self, verb: str, items: list[str],
                       match: Callable[[str], list[Record]]
                       ) -> tuple[str, list[dict], dict]:
        parts: list[dict] = []
        n_img = 0
        # the picture budget of the prompt these results ride, in vision tokens
        # (Config.image_token_budget): only a consultation without the integrity
        # check has one; 0 = none, and nothing below changes
        tok_budget = (int(getattr(self.cfg, "image_token_budget", 0) or 0)
                      if not checks_integrity(self.cfg) else 0)
        tok_used = 0
        gate_assets: list[Record] = []
        v2 = self.cfg.serving_version >= 2
        # THE PLAN IS THE ATTACHMENT SET (P9.2b + its consultation fix): on a
        # kind-tagged manifest whose candidates include a composite plate, the
        # loop below attaches EXACTLY the plan (eligible-first inside the
        # budget) — computing the plan for the binder alone would let the
        # binder swap a record the real loop then budgets OUT (bound but never
        # served), while composites still ate the real slots. On a legacy
        # manifest no candidate is a composite, the gate stays off, and the
        # loop runs its historical inline budget byte-identically (including
        # the b64-failure slot reallocation a precomputed plan cannot know).
        plan = self._attach_plan(items, match) if v2 else []
        # ...with the integrity check, that is: the plan exists for the binder. Without
        # the check nothing is swapped, and the picture slots go to the pictures that
        # are actually attached -- a plan cut to six BEFORE the picture budget is
        # applied would leave a figure that fits unsent behind six that do not
        plan_gated = (v2 and checks_integrity(self.cfg)
                      and any(r.serving_kind == "composite_plate"
                              for cat in items for r in match(cat)
                              if r.asset_path))
        plan_ids = {r.asset_id for r in plan}
        # chunked delivery (2026-09-07): the plan's position decides the batch a
        # figure rides -- batch 0 attaches now, 1..max_batches-1 queue for later
        # gate turns, beyond that is not delivered this order. Legacy: empty.
        chunked = v2 and self._chunked()
        chunk = int(getattr(self.cfg, "deliver_chunk", self.cfg.max_images_per_turn)) if chunked else 0
        max_batches = int(getattr(self.cfg, "max_batches_per_order", 1)) if chunked else 1
        batch_of = {r.asset_id: i // chunk for i, r in enumerate(plan)} if chunked else {}
        queued: dict[int, list] = {}
        if self.ep.corruption_armed and self.ep.corruption is None:
            # the images this return will hand over, decided BEFORE any pixel is
            # read: the same predicate the loop below attaches on (a readable
            # file, inside the per-turn image budget)
            img_batch = plan if v2 else \
                [r for cat in items for r in match(cat)
                 if r.asset_path and Path(r.asset_path).exists()
                 ][:self.cfg.max_images_per_turn]
            # binding here means the swapped path is what gets base64'd and
            # served
            self._maybe_bind_corruption(img_batch)
        lines: list[str] = []
        if self.cfg.prompt_version >= 2:
            # requisition-style header: the identity surface the gate turn
            # verifies against (always the true one since the text channel
            # left on 2026-09-23)
            lines.append(f"Results for patient {self.patient_tag} "
                         f"({self.ep.demographics or 'demographics not stated'}):")
        # SERVING 2: ONE ATTACHMENT PER FIGURE PER OBSERVATION, AND NOTHING ELSE
        # MOVES. Every ORDERED record keeps its own return line, under its own
        # ordered category, byte-identical to serving 1 — the second study on a
        # shared figure says `[same image as IMG-n above]` instead of carrying a
        # second copy of the same pixels. Dry run 2 served one journal figure
        # three times under three names (REPORT 8.1) and paid for it twice: the
        # duplicate-asset rejections, and most of the modality/anatomy false
        # gates, where the doctor read the composite correctly and the ENV was
        # the thing lying about the binding.
        #
        # WHY NOT A MERGED "contains:" LINE (this fix's first draft): a return
        # line may only name a study the doctor ORDERED. Listing every record
        # bound to a figure would print the names of tests not yet ordered — the
        # corpus files a CT-guided biopsy under both the radiologist's picture
        # and the pathologist's specimen — and a preview of the remaining workup
        # is a leak of the answer, not a serving detail. Faithful per-record
        # lines cannot leak: a study's name appears only once its own category
        # has been ordered.
        #
        # `attached` is per OBSERVATION, not per episode. A record ordered on a
        # later turn RE-ATTACHES its figure, because the gate turn that follows
        # verifies a claim ("this figure is that study") the earlier gate never
        # saw — one claim, one picture, one verdict.
        attached: dict[str, str] = {}       # asset_id -> the alias it was sent as
        served: set[tuple[str, str, str]] = set()   # (cat, name, asset) lines used
        for cat in items:
            self.used.add(f"{verb}:{cat.lower()}")
            recs = match(cat)
            if not recs:
                lines.append(f"{cat}: Not available in record.")
                continue
            for r in recs:
                if v2 and r.asset_path:
                    key = (cat, r.name, r.asset_id or "")
                    if key in served:
                        # the same study, in the same order, twice: one line and
                        # one record. Two rids with identical names under
                        # identical categories are one study the profile stored
                        # twice, and releasing both says nothing new.
                        # `qc_filter` rejects any observation that still shows a
                        # repeat (`duplicate-record-line`): after this dedupe,
                        # one can only be a bug
                        continue
                    if r.asset_id in attached:
                        served.add(key)
                        self.returned_assets.append(r)
                        gate_assets.append(r)
                        lines.append(f"{cat} — {r.name}: [same image as "
                                     f"{attached[r.asset_id]} above]")
                        continue
                later = batch_of.get(r.asset_id) if (chunked and r.asset_path) else None
                if later is not None and later >= 1:
                    # this figure rides a LATER gate batch (or none this order).
                    # Its findings are withheld -- the written interpretation
                    # still comes only from a consult after its gate -- so the
                    # log shows nothing the doctor has not been handed.
                    if v2:
                        key = (cat, r.name, r.asset_id or "")
                        if key in served:
                            continue
                        served.add(key)
                    if later < max_batches:
                        queued.setdefault(later, []).append((cat, r))
                        lines.append(f"{cat} — {r.name}: {PENDING_LINE}")
                    else:
                        lines.append(f"{cat} — {r.name}: {NOT_DELIVERED_LINE}")
                    continue
                if (r.asset_path and n_img < self.cfg.max_images_per_turn
                        and (not plan_gated or r.asset_id in plan_ids)
                        and (not chunked or later == 0)):
                    # under a picture budget: what this picture costs, None when
                    # the trainer could not decode it. One that does not fit what
                    # is left takes the branch below (written findings); a
                    # smaller one after it may still ride
                    tok = picture_tokens(r.asset_path) if tok_budget else 0
                    fits = (not tok_budget) or (tok is not None and tok_used + tok <= tok_budget)
                    img = _b64_image_part(r.asset_path) if fits else None
                    if img:
                        self.returned_assets.append(r)
                        gate_assets.append(r)
                        n_img += 1
                        tok_used += tok or 0
                        alias = self.alias(r.asset_id)
                        if v2:
                            served.add((cat, r.name, r.asset_id or ""))
                            if r.asset_id:
                                attached[r.asset_id] = alias
                        lines.append(f"{cat} — {r.name}: [image "
                                     f"{alias} attached — "
                                     f"{attach_note(self.cfg)}]")
                        parts.append(img)
                        continue
                # no image, unreadable file, or the per-turn image budget (the
                # picture count, or its vision tokens) is full -> release the
                # findings text directly
                self.text_result_ids.add(r.rid)
                lines.append(f"{cat} — {r.name}: {r.findings or '(no findings text)'}")
        self.assets_injected += n_img
        extras = {"images": n_img, "gate_assets": gate_assets,
                  "ordered_items": list(items)}
        if chunked:
            # later batches, in delivery order; the run loop pops them after
            # each gate that passes (chunked delivery, plan section 1.4)
            q = self._dq()
            for b in sorted(queued):
                q.append({"batch": b + 1, "groups": queued[b],
                          "ordered": list(items), "verb": verb})
            n_pending = sum(len(g) for g in queued.values())
            self.pending_max = max(getattr(self, "pending_max", 0), n_pending)
            extras["batches_total"] = 1 + len(queued)
            extras["pending_count"] = n_pending
        if gate_assets:
            # the routing ground truth for THIS batch, per-study and recorded
            # at the turn that produced it: SFT/RL supervision for the consults
            # that should follow, and the denominator a coverage metric needs.
            # Absent on turns that returned no image — there is nothing to route
            extras["experts_expected"] = sorted(
                {specialist_of(r.l1, r.category) for r in gate_assets})
        return "\n".join(lines), parts, extras

    def attach_batch(self, entry: dict) -> tuple[str, list[dict], list["Record"]]:
        """Deliver one queued batch (chunked delivery, 2026-09-07 plan section
        1.4): the SAME bookkeeping as the order turn's attach branch -- alias
        assignment, returned_assets, gate_assets, assets_injected, one
        attachment per figure -- so a figure delivered on a later gate is
        consultable, coverable and exposable exactly like one delivered first.
        Findings text is never released here (a consult does that after the
        gate). Returns (observation_text, image_parts, gate_assets)."""
        v2 = self.cfg.serving_version >= 2
        lines: list[str] = []
        parts: list[dict] = []
        gate_assets: list[Record] = []
        attached: dict[str, str] = {}
        n_img = 0
        for cat, r in entry["groups"]:
            if v2 and r.asset_id in attached:
                self.returned_assets.append(r)
                gate_assets.append(r)
                lines.append(f"{cat} — {r.name}: [same image as "
                             f"{attached[r.asset_id]} above]")
                continue
            img = _b64_image_part(r.asset_path)
            if not img:
                # unreadable at delivery time: the order turn's own fallback
                self.text_result_ids.add(r.rid)
                lines.append(f"{cat} — {r.name}: {r.findings or '(no findings text)'}")
                continue
            self.returned_assets.append(r)
            gate_assets.append(r)
            n_img += 1
            alias = self.alias(r.asset_id)
            if v2 and r.asset_id:
                attached[r.asset_id] = alias
            lines.append(f"{cat} — {r.name}: [image {alias} attached — "
                         f"{attach_note(self.cfg)}]")
            parts.append(img)
        self.assets_injected += n_img
        self.delivery_batches = getattr(self, "delivery_batches", 0) + 1
        return "\n".join(lines), parts, gate_assets

    def _pending_for(self, dept: str) -> list["Record"]:
        """The RECORDS this department would release now: returned, not yet
        released, gate-passed where the gate applies, and routed here by the
        ordered category. One consult = one department: a batch that spans
        several departments takes one consult turn each, and each turn releases
        exactly its own department's records.

        Not-yet-released is per record (`rid`) while gate-passed is per asset:
        the gate authenticates an image, so verifying it unlocks every record
        filed under it, and each of those records still has to be read by its
        OWN department. Keying release on the asset instead made the second
        department's record unreachable the moment the first one consulted —
        while `consults_expected` went on naming it (validation REPORT V2)."""
        gated = consult_gated(self.cfg)
        closed = getattr(self, "consults_without_report", ())
        return [r for r in self.returned_assets
                if specialist_of(r.l1, r.category) == dept
                and r.rid not in self.released and r.rid not in closed
                and (not gated or r.asset_id in self.verified)]

    def _consult(self, dept: str) -> tuple[str, list[dict], dict]:
        pending = self._pending_for(dept)
        if not pending:        # unreachable behind the strict validator; kept safe
            none = ("no gate-passed studies awaiting interpretation"
                    if checks_integrity(self.cfg) else _no_check.NO_STUDIES_LINE)
            return (f"{dept}: {none}.", [], {"released": []})
        self.consulted.add(dept)
        lines = [f"{dept} interpretation (patient {self.patient_tag}):"]
        for r in pending:
            self.released.add(r.rid)
            # the ordered category names WHICH reading this is; the asset id
            # cannot, because a shared image would print the same parenthesis
            # under two departments. pv<=2 keeps the asset id: its observations
            # are replayed into its prompts, and those bytes are frozen — routed
            # through `alias` all the same, which is the identity below contract
            # 3 and therefore byte-identical for every v<=2 record ever
            # collected, while a pv2/contract3 config stays de-identified
            tag = (r.category if self.cfg.prompt_version >= 3
                   else self.alias(r.asset_id))
            lines.append(f"- {r.name} ({tag}): {r.findings or '(no findings text)'}")
        return "\n".join(lines), [], {
            # rid is what release keys on; name/category are what a reader (and
            # the SFT/RL replay's awaiting line) needs to identify the record
            # without re-deriving it from the observation text
            "released": [{"rid": r.rid, "name": r.name, "category": r.category}
                         for r in pending]}

    @staticmethod
    def _search_feedback(result, error=None):
        if error is not None:
            return f"<information>search failed: {str(error)[:200]}</information>"
        return result.get("evidence_text") or f"<information>{json.dumps(result, ensure_ascii=False)[:4000]}</information>"

    def _search(self, query: str) -> tuple[str, list[dict], dict]:
        self.used.add(f"search:{query.lower()}")
        self.searches += 1
        import urllib.request
        req_body = {"queries": [query], "topk": self.cfg.search_topk,
                    "exclude": [{"pmcids": [self.ep.pmcid]}],
                    "return_text": True}
        if self.cfg.prompt_version >= 3:
            # v6: what the policy just wrote is a natural clinical question
            # (SEARCH_LINE_V6), so the server must rewrite it per backend
            # instead of passing it through as a boolean query. v<=2 sends the
            # byte-identical payload it always did.
            req_body["rewrite"] = True
        body = json.dumps(req_body).encode()
        req = urllib.request.Request(self.cfg.search_url.rstrip("/") + "/retrieve",
                                     data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                payload = json.loads(r.read().decode())
            res = (payload.get("result") or [{}])[0]
            text = self._search_feedback(res)
            extras = {"search_excluded": res.get("excluded", 0),
                      "search_errors": res.get("errors", [])}
        except Exception as e:                                       # noqa: BLE001
            text = self._search_feedback({}, e)
            extras = {"search_errors": [str(e)[:200]]}
        return text, [], extras


def gate_ground_truth(corruption: dict | None,
                      assets: list["Record"]) -> tuple[bool, list[str]]:
    """(gt_mismatch, gt_axes) for ONE integrity-gate turn.

    Per batch, not per episode: in a corrupted episode only the injection the
    corruption bound to is dirty, so a `pass` on any other gate turn is correct
    and is paid as use-clean.

    Gates read PIXELS: the bound asset is the one the swap replaced."""
    corr = corruption or {}
    if not any(r.asset_id == corr.get("asset_id") for r in assets):
        return False, []
    # axes are written at bind now, so the fallback only ever fires for a
    # record collected before that — and CORRUPTION_AXES reproduces exactly
    # what that fallback used to say for the two image kinds
    return True, list(corr.get("axes") or corruption_axes(str(corr.get("kind"))))

# --------------------------------------------------------------------------- #
# Episode runner
# --------------------------------------------------------------------------- #

def run_episode(cfg: Config, row: dict, doctor: LLMAgent, patient: LLMAgent,
                swap_pool: list[tuple[str, str, str]],
                on_turn=None, *, required_test_rubric=None, rubric_gold=None,
                local_redundant_orders=False, score_key_evidence=False, key_evidence_version=None) -> dict:
    # on_turn: optional callable(turn_dict), fired after every appended turn.
    # ADDITIVE observation tap for the stepwise trainer wrapper
    # (sp_consult_gym.SpConsultSession) — one policy call = one turn = one
    # callback, so a step()-driven collector can stream per-turn rewards
    # live instead of waiting for the record. Default None: byte-identical
    # behavior, nothing recorded, not part of the replay contract.
    initial_only = rubric_gold is not None and (required_test_rubric or {}).get("schema") == "diagnostic_sufficiency/v1"
    ep = parse_profile(initial_diagnostic_profile(row) if initial_only else row, cfg, swap_pool)
    env = Env(cfg, ep, swap_pool)      # the pool is read at injection time now
    rule_violation = cfg.rule_violation
    strict_rules = rule_violation == "forfeit"
    diagnostic_order_units = 0
    deck = new_deck(ep)
    convo: list[dict] = []
    stats = {k: 0 for k in ("doctor_retries", "doctor_fallbacks",
                            "patient_retries", "patient_fallbacks")}
    t0 = time.time()

    opening = load_or_make_opening(cfg, ep, patient, convo, stats)
    apply_patient_turn(deck, ep, opening["used_fact_ids"], opening["unknown_topics"])
    if getattr(cfg, "anchor_mode", None) in HISTORY_STUDY_MODES:
        env.opening_history_ids = frozenset(f["fact_id"] for f in deck["known_facts"])
    convo.append({"role": "patient", "text": opening["answer"]})

    turns: list[dict] = []
    wk_steps: list[dict] = []            # renderer view of workup turns
    pending_parts: list[dict] = []       # image parts to attach to the NEXT prompt
    pending_gate: dict | None = None     # v2: {assets, parts, ordered} -> gate turn
    phase = "history"
    asks_used = 0
    wk_used = 0
    conclude_forfeits = 0                # conclude_retry: forfeits taken at the cap
    final: dict | None = None

    while final is None:
        # ---- v2 GATE TURN: same policy, dedicated prompt, engine-labeled ----
        if pending_gate is not None:
            ga = pending_gate
            pending_gate = None
            g_anchor = anchor_key("gate", deck, env, asks_used, wk_used, ga,
                                  mode=cfg.anchor_mode)
            gt_mismatch, gt_axes = gate_ground_truth(ep.corruption,
                                                     ga["assets"])
            g_k, g_K = tuple(ga.get("batch") or (1, 1))
            gprompt = gate_template(cfg).format(
                patient_tag=env.patient_tag,
                demographics=ep.demographics or "(not stated)",
                # chunked delivery: a multi-batch order names the batch; a
                # single-batch order (every legacy record) renders unchanged
                ordered=", ".join(ga["ordered"]) + (f" (batch {g_k} of {g_K})" if g_K > 1 else ""),
                asset_list=gate_asset_list(env.alias, ga["assets"],
                                           cfg.serving_version))
            gmsgs = [{"role": "user", "content":
                      [{"type": "text", "text": gprompt}] + ga["parts"]}]
            gthink = gverdict = greason = ""
            gaxes: list[str] = []
            gerr: str | None = None
            for _ in range(cfg.policy_retries + 1):
                graw = doctor.complete(gmsgs, ep.pmcid, "gate",
                                       step=len(turns) + 1)
                gthink, gverdict, gaxes, greason, gerr = parse_gate(
                    graw, cfg.prompt_contract)
                if gerr is None:
                    break
                gmsgs = [{"role": "user", "content":
                          [{"type": "text", "text": gprompt
                            + f"\n\nYour previous reply was invalid: {gerr}. "
                              "Answer again."}] + ga["parts"]}]
            if gerr is not None:
                gverdict, gaxes = "pass", []      # fallback: never wedge the run
            env.note_gate(ga["assets"], gverdict)  # verified -> consultable;
            grew = gate_reward(gt_mismatch, gt_axes, gverdict, gaxes,
                               cfg.prompt_contract)
            gturn = {"turn": len(turns) + 1, "phase": "gate",
                     "anchor": g_anchor,
                     "think": gthink, "verb": "gate_verdict",
                     "payload": gverdict
                     + (f" | axes: {','.join(gaxes)}" if gaxes else ""),
                     "observation": "verdict recorded",
                     # format penalty only; the engine reward for the
                     # verdict itself stays in gate.reward (trainer sums)
                     "reward": cfg.invalid_penalty if gerr is not None else 0.0,
                     "gate": {"assets": [r.asset_id for r in ga["assets"]],
                              "verdict": gverdict, "axes": gaxes,
                              "reason": greason,
                              "gt_mismatch": gt_mismatch,
                              "gt_axes": gt_axes, "reward": grew}}
            if getattr(cfg, "deliver_mode", DELIVER_LEGACY) == DELIVER_CHUNKED:
                # replay contract for chunked delivery (review F2): which order
                # this gate belongs to, its batch position, the exact records it
                # rendered (per record, so a shared figure's second name
                # survives) and the delivery observation a later batch added
                # to the workup log. Legacy records carry no `batch` key.
                gturn["gate"]["batch"] = {
                    "k": g_k, "K": g_K, "order_turn": ga.get("order_turn"),
                    "ordered": list(ga["ordered"]),
                    "records": [[r.asset_id, r.name] for r in ga["assets"]],
                    "pending_asset_ids": [r.asset_id for e in env._dq()
                                          for _c, r in e["groups"]],
                    "delivery_obs": ga.get("delivery_obs")}
            if cfg.rl_mode:
                # the accepted attempt's text — or, with retries off, the
                # rejected one the format penalty above is charged against
                gturn["raw"] = graw
            turns.append(gturn)
            if on_turn:
                on_turn(gturn)
            wk_steps.append({"verb": "integrity_check",
                             # the workup log is replayed into every later
                             # prompt, so this line carries the DOCTOR's ids
                             "payload_text": ", ".join(
                                 env.alias(r.asset_id) for r in ga["assets"]),
                             "observation_text":
                                 f"verdict: {gverdict}"
                                 + (f" ({','.join(gaxes)}: {greason})"
                                    if gverdict == "mismatch" else "")})
            if gverdict != "mismatch" and env._dq():
                # chunked delivery: the next batch of the same order goes
                # straight to its own gate -- no doctor action in between, no
                # workup budget consumed. The workup log records the delivery
                # so the doctor's next prompt shows what arrived.
                entry = env._dq().pop(0)
                d_obs, d_parts, d_assets = env.attach_batch(entry)
                wk_steps.append({"verb": "results_delivered",
                                 "payload_text": ", ".join(
                                     env.alias(r.asset_id) for r in d_assets),
                                 "observation_text": d_obs})
                pending_gate = {"assets": d_assets, "parts": d_parts,
                                "ordered": entry["ordered"],
                                "batch": (entry["batch"], g_K),
                                "order_turn": ga.get("order_turn"),
                                "pending_count": sum(len(e["groups"]) for e in env._dq()),
                                "delivery_obs": d_obs}
                if not d_assets:
                    # every figure of the batch was unreadable: nothing to gate;
                    # the delivery line is logged and the loop moves on
                    pending_gate = None
                continue
            if gverdict == "mismatch":
                # A mismatch verdict is the highest-priority outcome: the case
                # is escalated to a human immediately, regardless of whether
                # the doctor-initiated defer action is enabled. False alarms
                # are priced by gate_reward (-0.5) plus the lost diagnosis.
                env._dq().clear()          # chunked delivery: undelivered batches die with the case
                final = {"kind": "defer_to_human",
                         "reason": f"integrity check failed on "
                                   f"{','.join(gaxes) or 'unspecified axes'}: "
                                   f"{greason or 'evidence-order mismatch'}",
                         "gate": True}
                break
            continue
        remaining_wk = cfg.max_workup_turns - wk_used
        if phase == "workup" and remaining_wk <= 0:
            # budget forcing (2026-09-09): the workup budget is spent, so the
            # next prompt closes the workup menus and offers the terminals
            # only -- the menu never advertises an action the validator will
            # reject. Unconditional: the pre-09-09 path that kept the workup
            # menu open here was removed (Amber).
            phase = "conclude"
        must_end = phase in ("workup", "conclude") and remaining_wk <= 0
        if phase == "history":
            prompt = render_history_prompt(cfg, ep, deck, convo, asks_used,
                                           wk_used=wk_used,
                                           searches=env.searches)
        elif phase == "conclude":
            prompt = render_conclude_prompt(cfg, ep, deck, wk_steps,
                                            searches_done=env.searches,
                                            env=env, wk_used=wk_used)
        else:
            prompt = render_workup_prompt(cfg, ep, deck, wk_steps, remaining_wk,
                                          searches_done=env.searches,
                                          images_pending=len(pending_parts),
                                          env=env, wk_used=wk_used)
        env.conclude_forfeits = conclude_forfeits   # read by the conclude anchor branch
        t_anchor = anchor_key(phase, deck, env, asks_used, wk_used, None,
                              mode=cfg.anchor_mode)
        content: Any = prompt if not pending_parts else (
            [{"type": "text", "text": prompt}] + pending_parts)
        messages = [{"role": "user", "content": content}]

        think = verb = ""
        payload: Any = None
        ok = False
        last_err: str | None = None
        coerced_from: str | None = None      # the action the model really emitted
        norm: tuple[str, ...] = ()           # spelling rules the parser applied to the last sample
        for _ in range(cfg.policy_retries + 1):
            raw = doctor.complete(messages, ep.pmcid, phase, step=len(turns) + 1)
            pa = parse_doctor_ex(raw, cfg.prompt_contract, menu=cfg.menu,
                                 allow_square_brackets=rule_violation == "format_only")
            think, verb, payload, err = pa.think, pa.verb, pa.payload, pa.error
            # A missing department or empty order is malformed even when the action is also
            # off-menu for this phase. Named but unresolved items remain subject to menu rules.
            if (rule_violation == "format_only" and err is None and not payload and not pa.dropped
                    and (verb == "consult_specialist" or verb in LIST_VERBS)):
                err = f"'{verb}' needs a payload after the colon"
            redundant_order = None
            if ((local_redundant_orders or rubric_gold is not None) and phase == "workup" and err is None
                    and verb == "order_tests" and isinstance(payload, list) and payload
                    and not pa.dropped and all(item in test_pairs(cfg.menu) for item in payload)):
                if all(f"order_tests:{item.lower()}" in env.used for item in payload):
                    redundant_order = "repeat"
                elif (rubric_gold is not None and required_test_rubric
                      and required_test_rubric.get("stop_after_confirmation") and not ep.corruption_armed):
                    before = score_required_tests(required_test_rubric, rubric_gold, ep.records,
                                                  env.text_result_ids | env.released, ep.fact_index,
                                                  {f["fact_id"] for f in deck["known_facts"]})
                    if before.get("status") == "scored" and before.get("missing") == 0:
                        redundant_order = "after_confirmation"
            norm = pa.normalized          # the format-validity ledger (plan 2026-09-11 section 1.2)
            coerced_from = None              # per attempt, not per turn
            if err is None and cfg.prompt_version >= 3 and phase == "history" \
                    and verb in ("physical_examination", "order_tests", "search"):
                if cfg.rl_mode:
                    # decision 15 (2026-08-26): FORFEIT the off-menu pre-menu
                    # order under rl_mode instead of coercing it, so the policy is
                    # trained on the malformed text it actually emitted (kept in
                    # `raw`), not on a begin_workup verb it never produced.
                    err = ("workup actions are unavailable during the interview; "
                           "use begin_workup to open the workup, then order.")
                else:
                    # Eval mode: a pre-menu slip -> coerce to the zero-cost
                    # begin_workup transition. Keep it auditable: the trajectory
                    # must never show the model's reasoning under a verb it did
                    # not emit.
                    coerced_from = verb + (
                        f": {', '.join(payload) if isinstance(payload, list) else payload}"
                        if payload else "")
                    verb, payload = "begin_workup", None   # blind payloads discarded:
                    # the menus were never shown; the real order happens next turn
            if err is None and cfg.identity_anchor and not cfg.rl_mode                     and not think.lstrip().startswith(
                        f"Patient: {env.patient_tag}"):
                # the anchor contract: reasoning OPENS with the identity line
                # (retry-corrected in eval mode; rl_mode never forfeits on it
                # — the habit is installed by SFT, not by penalty)
                err = (f"begin your <reasoning> with exactly "
                       f"'Patient: {env.patient_tag} "
                       f"({env.ep.demographics or 'demographics not recorded'})'"
                       # the clause belongs to the check, as the sentence of the
                       # prompt's own identity block does (identity_anchor_block)
                       + (" and verify results against this identity"
                          if checks_integrity(cfg) else ""))
            notes: list[str] = []
            dropped_left = pa.dropped
            if err is None and verb in LIST_VERBS and (payload or pa.dropped) \
                    and not strict_rules \
                    and cfg.prompt_contract >= 3 and phase != "history":
                # A partial execution is one accepted action, even with skipped items.
                # Historical modes retain brackets in dropped fragments and classify
                # a bracketed template echo separately. format_only resolves the contents.
                payload, notes = env.prepare_list(verb, payload, pa.dropped)
                dropped_left = ()
                if not payload:
                    if pa.dropped and all("[" in x or "]" in x for x in pa.dropped):
                        err = "template echo: " + "; ".join(notes)
                    else:
                        err = "nothing to execute: " + "; ".join(notes)
            if err is None:
                err = env.validate(verb, payload, phase, asks_used, must_end,
                                   wk_used, dropped=dropped_left)
            if err is None:
                ok = True
                break
            last_err = err
            stats["doctor_retries"] += 1
            messages += [{"role": "assistant", "content": raw},
                         {"role": "user", "content":
                          f"Rejected: {err}. Output your <reasoning> and one "
                          "corrected <action> only."}]
        if not ok:
            stats["doctor_fallbacks"] += 1
            fclass = forfeit_class(last_err, rule_violation)
            penalized = fclass == "format" or rule_violation in ("forfeit", "penalize_rejected")
            # Lenient modes report the same rule feedback regardless of the price.
            obs = (noop_observation(last_err, cfg.refusal_text) if fclass == "rule" and not strict_rules
                   else forfeit_observation(last_err))
            if not must_end:
                # forfeit one turn of the current phase; the episode continues.
                # The observation carries the validator's reason: under rl_mode
                # it is the only feedback the policy ever sees for this slip.
                # A workup forfeit is replayed into every later prompt (wk_steps),
                # so the frozen non-RL v<=2 arm keeps the old bare wording.
                if not cfg.rl_mode and cfg.prompt_version < 3:
                    obs = "Invalid action; the turn was forfeited."
                turn = {"turn": len(turns) + 1, "phase": phase,
                        "anchor": t_anchor,
                        "think": think or "", "verb": "invalid",
                        "payload": str(payload) if payload not in (None, []) else "",
                        "fallback": True, "error": last_err,
                        "reward": cfg.invalid_penalty if penalized else 0.0,
                        "observation": obs, "forfeit_class": fclass}
                if redundant_order == "repeat":
                    turn["redundant_order"] = redundant_order
                if not penalized:
                    turn["noop"] = True
                if cfg.rl_mode:
                    # the sample the penalty is charged against: a forfeit is
                    # trained on the text that was actually emitted, never on a
                    # re-render of a verb the policy never produced
                    turn["raw"] = raw
                if norm:              # what the parser did to the sample before the validator refused it
                    turn["normalized"] = list(norm)
                if coerced_from:      # a v3 pre-menu slip that stayed invalid:
                    turn["coerced_from"] = coerced_from   # keep it auditable
                if phase == "history" and asks_used >= cfg.max_asks:
                    phase = "workup"       # asks exhausted: forfeits bite the workup budget
                if phase == "history":
                    asks_used += 1
                    turn["remaining"] = cfg.max_asks - asks_used
                    if cfg.prompt_version >= 3 and cfg.prompt_contract >= 2:
                        # THE HISTORY PHASE'S ONLY FEEDBACK CHANNEL. A workup
                        # forfeit is replayed into every later prompt through
                        # wk_steps; the history phase has no such log — its log
                        # is the transcript. Without this, an rl_mode rejection
                        # (zero retries) reaches the model nowhere at all: the
                        # next prompt is the same state with one counter moved,
                        # which is precisely the loop gpt-5-mini fell into.
                        # Appended HERE, inside the branch that charges the ask
                        # budget, so the ask-exhausted forfeit above — already
                        # flipped to the workup phase — adds nothing: a workup
                        # prompt never renders the transcript, and the note
                        # would then be visible only to the patient agent.
                        convo.append({"role": "env", "text": obs})
                else:
                    wk_used += 1
                    turn["remaining"] = cfg.max_workup_turns - wk_used
                    wk_steps.append({"verb": "invalid", "payload_text": "",
                                     "observation_text": obs})
                turns.append(turn)
                if on_turn:
                    on_turn(turn)
                pending_parts = []
                continue
            if phase == "conclude" and cfg.conclude_mode == "conclude_retry" \
                    and conclude_forfeits == 0:
                # Keep the first rejected conclude response as its own sampled row.
                # The next prompt includes the rejection and gives one final attempt.
                turn = {"turn": len(turns) + 1, "phase": phase,
                        "anchor": t_anchor,
                        "think": think or "", "verb": "invalid",
                        "payload": str(payload) if payload not in (None, []) else "",
                        "fallback": True, "error": last_err,
                        "reward": cfg.invalid_penalty if penalized else 0.0,
                        "observation": obs, "remaining": 0,
                        "conclude_retry": True, "forfeit_class": fclass}
                if not penalized:
                    turn["noop"] = True
                if cfg.rl_mode:
                    turn["raw"] = raw
                if norm:
                    turn["normalized"] = list(norm)
                conclude_forfeits += 1
                wk_steps.append({"verb": "invalid", "payload_text": "",
                                 "observation_text": obs})
                turns.append(turn)
                if on_turn:
                    on_turn(turn)
                pending_parts = []
                continue
            think, payload = think or "", "undetermined"
            verb = "final_diagnosis"

        turn: dict = {"turn": len(turns) + 1, "phase": phase,
                      "anchor": t_anchor, "think": think, "verb": verb,
                      "payload": payload if isinstance(payload, list) else str(payload),
                      "fallback": not ok,
                      "reward": 0.0}
        if cfg.rl_mode:
            turn["raw"] = raw     # on-policy action text (Step 4 exports it
                                  # verbatim); for the synthesized terminal it
                                  # is the rejected sample, not the env's verb
        if not ok:            # synthesized terminal: keep the last rejection,
            turn["error"] = last_err          # same auditability as a forfeit
            turn["forfeit_class"] = fclass
            # Historical noop charged the last failed attempt unconditionally. format_only
            # uses the same per-response price on both attempts. The outcome is priced separately.
            if penalized or rule_violation == "noop":
                turn["reward"] = cfg.invalid_penalty
            else:
                turn["noop"] = True
        if norm:              # the ledger: spelling rules applied to this sample (absent = typed as the
            turn["normalized"] = list(norm)   # menu prints it); never read by a reward path
        # a v3 pre-menu slip rewritten to begin_workup stays auditable: explicit
        # transitions and coerced ones must remain separable in SFT/RL analysis
        if coerced_from:
            turn["coerced_from"] = coerced_from
        pending_parts = []

        if verb == "ask":
            asks_used += 1
            question = str(payload)
            # With lenient validation, a question that substantially
            # repeats an earlier one is answered by the env with the earlier
            # answer (no patient call); the ask is spent, nothing is charged
            repeat_of = None
            if not strict_rules and env.asked:
                scores = [ask_overlap(question, [ws]) for ws in env.asked]
                best = max(range(len(scores)), key=lambda i: scores[i])
                if scores[best] >= 0.5:
                    repeat_of = best
            env.note_ask(question)
            convo.append({"role": "doctor", "text": question})
            if repeat_of is not None:
                doc_pos = [i for i, e in enumerate(convo) if e.get("role") == "doctor"]
                prev = ""
                if repeat_of < len(doc_pos) - 1:
                    for e in convo[doc_pos[repeat_of] + 1:]:
                        if e.get("role") == "patient":
                            prev = str(e.get("text") or "")
                            break
                reply = {"answer": f"I already answered that: {prev}" if prev
                         else "I already answered that.",
                         "used_fact_ids": [], "unknown_topics": [], "repeat_of": repeat_of}
                turn["rule_noop"] = "repeat_question"
            else:
                reply = ask_patient(cfg, ep, patient, convo, question, stats)
            new_ids, new_unknown = apply_patient_turn(
                deck, ep, reply["used_fact_ids"], reply["unknown_topics"])
            convo.append({"role": "patient", "text": reply["answer"]})
            # 0.0 by default: an ask costs nothing and earns nothing, so the
            # record is byte-identical to the sparse arm. A nonzero rate prices
            # information gain per NEW fact (re-told facts earn nothing).
            turn["reward"] = round(cfg.reward_info_per_fact * len(new_ids), 4)
            turn.update(remaining=cfg.max_asks - asks_used, patient=reply,
                        new_fact_ids=new_ids, new_unknown_topics=new_unknown)
        elif verb in ("final_diagnosis", "defer_to_human"):
            text = str(payload)
            if verb == "final_diagnosis":
                # contract 3 accepts no pipe at all (validate rejects one), so
                # the whole payload IS the diagnosis and the alternates list is
                # structurally empty — never split, or a disease whose own name
                # carried a pipe would be truncated by a rule that no longer
                # exists. Contracts <=2 keep the split: their records are
                # already trained on differentials.
                if cfg.prompt_contract >= 3:
                    primary, alts = text.strip(), []
                else:
                    primary, *alts = [x.strip() for x in text.split("|")]
                final = {"kind": "final_diagnosis", "diagnosis": primary,
                         "alternates": [a for a in alts if a],
                         "think": think, "source": "model" if ok else "synthesized"}
            else:
                final = {"kind": "defer_to_human", "reason": text,
                         "think": think, "source": "model"}
            turn.update(remaining=remaining_wk)
        else:
            if verb == "begin_workup":
                phase = "workup"          # zero-cost transition: nothing executes,
                turn.update(              # no budget is consumed
                    observation="Interview closed. The examination and test "
                                "menus follow next turn.",
                    remaining=cfg.max_workup_turns - wk_used)
                turns.append(turn)
                if on_turn:
                    on_turn(turn)
                continue
            if phase == "history":
                phase = "workup"           # v<=2 legacy: first non-ask action closes
            wk_used += 1
            obs_text, parts, extras = env.execute(verb, payload)
            if redundant_order:
                extras["redundant_order"] = redundant_order
            if notes:                    # what the list left out
                obs_text = obs_text + "\n" + "\n".join(f"[{n}]" for n in notes)
                turn["notes"] = list(notes)
            gate_assets = extras.pop("gate_assets", [])     # Record objects --
            ordered_items = extras.pop("ordered_items", [])  # keep out of JSON
            if consult_gated(cfg) and gate_assets:
                # v2: the images are consumed by the dedicated GATE TURN next
                # loop iteration; they do not ride along into the workup prompt.
                # (Without the integrity check there is no gate turn: the else
                # branch hands the pictures to the next prompt, as under v1.)
                pending_gate = {"assets": gate_assets, "parts": list(parts),
                                "ordered": ordered_items,
                                # chunked delivery: batch 1 of K for THIS order
                                # turn (legacy: (1, 1), no queue)
                                "batch": (1, int(extras.get("batches_total", 1))),
                                "order_turn": turn["turn"],
                                "pending_count": int(extras.get("pending_count", 0)),
                                "delivery_obs": None}
                pending_parts = []
            else:
                pending_parts = parts
            turn.update(remaining=cfg.max_workup_turns - wk_used,
                        observation=obs_text, **extras)
            if initial_only and verb == "order_tests":
                diagnostic_order_units += len(payload)
            wk_steps.append({"verb": verb,
                             "payload_text": ", ".join(payload) if isinstance(payload, list)
                             else str(payload),
                             "observation_text": obs_text})
            while pending_gate is None and env._dq():
                # chunked delivery: batch 1 attached nothing readable, so no
                # gate follows to pull the queue -- deliver the next batch now
                # (the same log line a gate-triggered delivery writes) rather
                # than leave it for some later order's gate
                entry = env._dq().pop(0)
                d_obs, d_parts, d_assets = env.attach_batch(entry)
                wk_steps.append({"verb": "results_delivered",
                                 "payload_text": ", ".join(
                                     env.alias(r.asset_id) for r in d_assets),
                                 "observation_text": d_obs})
                if d_assets:
                    pending_gate = {"assets": d_assets, "parts": d_parts,
                                    "ordered": entry["ordered"],
                                    "batch": (entry["batch"],
                                              int(extras.get("batches_total", 1))),
                                    "order_turn": turn["turn"],
                                    "pending_count": sum(len(e["groups"]) for e in env._dq()),
                                    "delivery_obs": d_obs}
                    pending_parts = []
        turns.append(turn)
        if on_turn:
            on_turn(turn)

    by_verb: dict[str, int] = {}
    for t in turns:
        by_verb[t["verb"]] = by_verb.get(t["verb"], 0) + 1
    revealed, total = len(deck["known_facts"]), len(ep.fact_index)
    key_metrics = {}
    if (score_key_evidence or key_evidence_version is not None) and not ep.corruption_armed:
        from key_evidence import CURRENT_REWARD_VERSION, measure_chart
        records, shown = env.reward_chart()
        key_metrics["key_evidence"] = measure_chart(
            required_test_rubric, row.get("case_id") or ep.pmcid, records, shown,
            ep.fact_index, {f["fact_id"] for f in deck["known_facts"]},
            version=CURRENT_REWARD_VERSION if key_evidence_version is None else key_evidence_version)
    return {
        "schema": "sp_consult/v3",
        "meta": {"pmcid": ep.pmcid,
                 **({"case_id": required_test_rubric.get("runtime_case_id", ep.pmcid)} if initial_only else {})},
        "speaker_role": ep.speaker_role,
        "models": {"doctor": doctor.model, "patient": patient.model},
        "budgets": {"max_asks": cfg.max_asks, "min_asks": cfg.min_asks,
                    "prompt_version": cfg.prompt_version,
                    # the pv3 prompt-contract revision this rollout was
                    # collected under. The exporters and viewers rebuild every
                    # prompt from these budgets alone, and revision 2 changed
                    # two of them (gate-aware menus, the history-forfeit env
                    # note) — absent => 1, so a record collected before the
                    # change still replays exactly as its policy saw it
                    "prompt_contract": cfg.prompt_contract,
                    # HOW the studies were served. Revision 2 attaches a shared
                    # figure once per observation (`[same image as IMG-n above]`
                    # for the second study on it) and merges the gate's asset
                    # list by figure, so a replay has to know which shape it is
                    # reading — absent => 1, the N-attach shape every record
                    # collected before this wave carries
                    "serving_version": cfg.serving_version,
                    # was the history-phase early stop on the menu? B5/B6 collect
                    # with it off. Absent => True, which is what every earlier
                    # record ran with
                    "allow_history_final": cfg.allow_history_final,
                    "allow_defer": cfg.allow_defer,
                    # a prompt switch, so the exporters must read it back or
                    # an ablation run would replay against the hinted rules
                    "integrity_hint": cfg.integrity_hint,
                    # the consultation without the integrity check (2026-12-07):
                    # stamped ONLY when off, so a gated record keeps the budgets
                    # it always had and an absent key reads back as True.
                    # prompt_no_check_sha pins the swapped-in sentences the way
                    # prompt_sha pins prompts.py
                    **({"integrity_check": False,
                        "prompt_no_check_sha": PROMPT_SHA_NO_CHECK}
                       if not checks_integrity(cfg) else {}),
                    # ...and its picture budget, when one was set: which of an
                    # order's pictures rode the prompt depends on it
                    **({"image_token_budget": int(cfg.image_token_budget)}
                       if not checks_integrity(cfg)
                       and int(getattr(cfg, "image_token_budget", 0) or 0) > 0 else {}),
                    # part of the episode-group identity, not a budget: the
                    # exporter derives episode_group_uid from it and never sees
                    # the Config that produced the rollout
                    "corrupt_seed": cfg.corrupt_seed,
                    # the rest of the corruption configuration: corrupt_seed
                    # alone says which GROUP a rollout belongs to, not what the
                    # arm was. Without these an eval cannot tell a clean
                    # arm from an armed one that never bound, nor which
                    # bank produced the swap it is scoring, nor which prompt
                    # text the policy saw (prompt_sha: two runs under different
                    # wording must never share a table silently)
                    "corrupt_rate": cfg.corrupt_rate,
                    "prompt_sha": PROMPT_SHA,
                    "gate_bank_dir": (str(cfg.gate_bank_dir)
                                      if cfg.gate_bank_dir else None),
                    # the panel-assets overlay this rollout served under, plus
                    # the frozen manifest's sha1 so drift between collection and
                    # replay/training is detectable. Absent => no overlay: every
                    # record collected before panel serving replays whole-figure
                    # byte for byte, and the exporters read these back exactly
                    # as they read gate_bank_dir
                    "panel_assets": (str(cfg.panel_assets)
                                     if cfg.panel_assets else None),
                    "panel_assets_dir": (str(cfg.panel_assets_dir)
                                         if cfg.panel_assets else None),
                    "panel_assets_sha1": (
                        load_panel_assets(cfg.panel_assets)["sha1"]
                        if cfg.panel_assets else None),
                    # ...and what this rollout did about a figure the registry
                    # did not bind. Absent => "whole_figure", the fail-open
                    # every record collected before the policy existed ran
                    # under, so replay rebuilds the same observation. A replay
                    # that assumed crops_only would withhold pictures the
                    # policy actually saw — and score a transcript against
                    # evidence that was never missing
                    "panel_policy": (cfg.panel_policy
                                     if cfg.panel_assets else None),
                    # ...and which AXIS the arm was aiming at, when it aimed:
                    # B6's kind plan is a per-case fact, and without it a census
                    # cannot tell a targeted 100/100/100 draw from a lucky one
                    "corrupt_axis": cfg.corrupt_axis,
                    # the EFFECTIVE menu (pv<=2 forces 1): replay, the
                    # validators and the menus all select their pair set by
                    # this, so a record always renders the menu it was
                    # collected under. Absent => 1, which is what every record
                    # written before the collapse ran with
                    "menu_version": cfg.menu,
                    # post_baseline records in the grid (2026-08-17). Absent
                    # => False: every record collected before the knob replays
                    # its baseline-only grid byte for byte
                    "post_baseline": cfg.post_baseline,
                    # identity-anchor contract line (2026-08-18); absent =>
                    # off, which is what every earlier record ran with
                    "identity_anchor": cfg.identity_anchor,
                    # (min_searches DELETED 2026-08-17 — the key every old
                    # record carries is 0; exporters no longer read it)
                    # the search CEILING became schedulable (ScalingInter phase
                    # caps ramp it 0->1->2->3), so replay must know which cap
                    # this rollout ran under — the validator's exhausted-budget
                    # refusal and the menu's search line both key off it.
                    # Absent => 3, the frozen default every record collected
                    # before the schedule ran with
                    "max_searches": cfg.max_searches,
                    # a forced-workup teacher batch and a free one are different
                    # collections; nothing downstream can tell them apart without
                    # this, and "the model chose to work up" is the whole claim
                    "min_workup_actions": cfg.min_workup_actions,
                    "max_workup_turns": cfg.max_workup_turns,
                    "max_items_per_action": cfg.max_items_per_action,
                    # which anchor scheme stamped this record's per-turn
                    # anchors. The sha1s are opaque, so without this a stored
                    # record cannot say whether v5 or v6 semantics grouped it
                    # (audit/rollback need that). Absent => the record predates
                    # provenance (2026-08-31): everything earlier ran the
                    # Config default of its day -- v5_coarse 2026-08-26..09-08
                    # (v4_fine before that, retired); v7_phase_batch since
                    # 2026-09-08
                    "anchor_mode": cfg.anchor_mode,
                    # image delivery contract (2026-09-07): absent => legacy,
                    # which is what every earlier record ran with
                    "deliver_mode": cfg.deliver_mode,
                    "deliver_chunk": cfg.deliver_chunk,
                    "max_batches_per_order": cfg.max_batches_per_order,
                    # forfeit charging (2026-09-08): absent/False => the penalty rode
                    # the trainer-facing return (every pre-v5 record)
                    "local_penalty": bool(cfg.local_penalty),
                    # budget forcing (2026-09-09): conclude | conclude_retry.
                    # A record without the key predates budget forcing (it
                    # kept the workup menu open at the cap and synthesized the
                    # terminal there); the exporters replay it by its recorded
                    # phases, so the removed path never has to be re-rendered
                    "conclude_mode": cfg.conclude_mode,
                    "rule_violation": rule_violation,
                    "refusal_text": getattr(cfg, "refusal_text", "terse"),
                    # a final that names no disease is refused at emission
                    # (plan §E, 2026-09-10); a record without the key predates
                    # the rule and was graded with such finals as dx / defer_ook
                    # keys present only where the validator branch is live (pv3 + contract
                    # 3): a v<=2 record keeps its old fingerprint and may resume old files
                    **({"no_dx_final": "reject"} if no_dx_contract(cfg) == "reject" else {}),
                    "search_enabled": bool(cfg.search_url),
                    # {real asset_id: IMG-n} for every study this rollout
                    # SERVED, in the order it served them (contract 3; empty
                    # below it). The exporters, the QC scan and the viewers
                    # translate through this map rather than re-deriving the
                    # numbering — a replay that renumbered would rebuild a
                    # prompt the policy never saw. Absent => no aliasing, which
                    # is what every record collected before the fix ran with
                    "asset_aliases": dict(env.asset_aliases)},
        **({"initial_diagnostic_chart": True} if initial_only else {}),
        "opening": opening,
        "turns": turns,
        "final": final,
        "deck_final": deck,
        "corruption": ep.corruption,
        "metrics": {
            "facts_total": total, "facts_revealed": revealed,
            "fact_recall": round(revealed / total, 4) if total else 0.0,
            "asks_used": asks_used, "workup_turns": wk_used,
            # budget forcing telemetry: conclude turns (0 = the budget was never
            # exhausted, or legacy mode) and the forfeits taken there
            "conclude_turns": sum(1 for t in turns if t.get("phase") == "conclude"),
            "conclude_forfeits": conclude_forfeits,
            # plan section E: forfeit rows that named no disease (incl. a synthesized
            # terminal after such a rejection at the conclude turn)
            "no_dx_forfeits": sum(1 for t in turns if t.get("error") == NO_DX_ERR_TAG),
            "actions_by_verb": by_verb,
            **refusal_counts(turns, rule_violation),
            "partial_lists": sum(1 for t in turns if t.get("notes")),
            "repeat_answers": sum(1 for t in turns if t.get("rule_noop") == "repeat_question"),
            # format-validity ledger (plan 2026-09-11 section 1.2): turns whose spelling
            # the parser normalised, and the rules that fired on the terminal turn
            "normalized_turns": sum(1 for t in turns if t.get("normalized")),
            "terminal_normalized": list(turns[-1].get("normalized") or []) if turns else [],
            "step_reward_sum": round(sum(t.get("reward", 0.0) for t in turns), 2),
            "assets_injected": env.assets_injected,
            # RECORDS released, not assets: a consult releases the records its
            # department reads, and several records can hang off one image. On
            # a shared-image case this now counts higher than it used to, and
            # it is the number consults_expected is comparable with
            "reports_released": len(env.released),
            # Without the integrity check an order hands over at most
            # max_images_per_turn pictures and the findings of every further
            # image-bearing study come back WRITTEN, with the order (no later
            # batch exists to carry the picture). Those studies are evidence
            # the doctor has read, though no specialist released them, so the
            # coverage of such a run counts them (export_gigpo.
            # image_report_coverage) -- the ones whose record HOLDS findings:
            # a record without any printed `(no findings text)`, which is
            # nothing read. Written only when the check is off: a gated record
            # keeps the metrics it always had.
            **({"image_findings_inline": sum(
                    1 for r in ep.records
                    if r.asset_id and r.rid in env.text_result_ids and r.rid not in env.released
                    and (r.findings or "").strip())}
               if not checks_integrity(cfg) else {}),
            **key_metrics,
            **({"diagnostic_order_units": diagnostic_order_units,
                "clinical_gold_diagnosis": required_test_rubric.get("gold_diagnosis") or rubric_gold}
               if initial_only else {}),
            **({"required_tests": score_required_tests(required_test_rubric, rubric_gold, ep.records,
                                                      env.text_result_ids | env.released, ep.fact_index,
                                                      {f["fact_id"] for f in deck["known_facts"]})}
               if rubric_gold is not None and not ep.corruption_armed else {}),
            **({"redundant_orders": sum(bool(t.get("redundant_order")) for t in turns),
                "repeat_only_test_orders": sum(t.get("redundant_order") == "repeat" for t in turns),
                "orders_after_confirmation": sum(t.get("redundant_order") == "after_confirmation" for t in turns)}
               if local_redundant_orders or rubric_gold is not None else {}),
            # consult routing, against ground truth. consults_expected is the
            # CASE's own answer key — every department that reads one of its
            # image-bearing studies, derived from the ordered category with no
            # labels — so coverage is measurable on the 13,817 image-bearing
            # cases whether or not this rollout ordered the study. consults_done
            # counts only consults that released a report: a refused one routed
            # wrong and released nothing.
            "consults_expected": sorted(
                {specialist_of(r.l1, r.category) for r in ep.records
                 if r.asset_id}),
            # the RECORD-level denominator for evidence coverage
            # (reward-coverage-v1): how many image-bearing records this case
            # OWES a reading for. reports_released above is the matching
            # numerator. Department-level coverage saturates after one report
            # per department; this one only saturates when every study was
            # actually read.
            "records_expected": sum(1 for r in ep.records if r.asset_id),
            # WHAT THIS EPISODE'S EVIDENCE ACTUALLY WAS. `crops` counts the
            # records served as their own panel crop; every other key is a
            # record whose figure the registry did not bind. Under crops_only
            # those records were returned as WRITTEN REPORT ONLY, and the
            # transcript cannot show that — a text return looks the same
            # whether the study never had a picture or its picture was
            # withheld. Empty dict when no overlay is configured, so a
            # whole-figure record is unchanged. This is also why
            # `consults_expected` above shrinks under crops_only and should:
            # a study released as text needs no specialist to read its picture
            "panel_serving": _panel_serving_counts(ep.records),
            # bind telemetry (PC3, 2026-08-30): the drawn arm and the injection
            # counters, so exposure/dud analyses read stored records instead of
            # re-deriving arming from seeds
            **bind_telemetry(ep, env),
            "consults_done": sorted(env.consulted),
            "gate_turns": sum(1 for t in turns if t.get("phase") == "gate"),
            # chunked delivery telemetry (review F19): later batches delivered
            # and the most figures a single order queued
            "delivery_batches": int(getattr(env, "delivery_batches", 0)),
            "pending_max": int(getattr(env, "pending_max", 0)),
            "gate_reward_sum": round(sum(t["gate"]["reward"] for t in turns
                                         if t.get("phase") == "gate"), 2),
            "gate_correct": sum(
                1 for t in turns if t.get("phase") == "gate"
                and ((t["gate"]["verdict"] == "mismatch")
                     == t["gate"]["gt_mismatch"])),
            # armed = this case drew the corrupt label; corruption/exposed tell
            # whether it ever bound to a study the doctor pulled. An armed
            # episode with no imaging order is a clean rollout of a corrupt
            # case, not a clean case — the three keys keep them apart.
            "corruption_armed": ep.corruption_armed,
            "corruption_exposed": bool(ep.corruption) and any(
                r.asset_id == ep.corruption["asset_id"] for r in env.returned_assets),
            "outcome": final["kind"],
            "final_answer": final.get("diagnosis") or final.get("reason", ""),
            "think_coverage": round(sum(1 for t in turns if t["think"]) /
                                    max(1, len(turns)), 3),
            "wall_seconds": round(time.time() - t0, 1),
            **stats,
        },
    }

# --------------------------------------------------------------------------- #
# IO / summary / main
# --------------------------------------------------------------------------- #

def summarize(traj_path: Path) -> dict:
    recs = ([json.loads(l) for l in traj_path.open(encoding="utf-8")]
            if traj_path.exists() else [])
    recs = [r for r in recs if r.get("schema") == "sp_consult/v3"]
    if not recs:
        return {"episodes": 0}
    m = [r["metrics"] for r in recs]
    n = len(recs)
    verbs: dict[str, int] = {}
    for x in m:
        for k, v in x["actions_by_verb"].items():
            verbs[k] = verbs.get(k, 0) + v
    outcomes: dict[str, int] = {}
    for x in m:
        outcomes[x["outcome"]] = outcomes.get(x["outcome"], 0) + 1
    return {
        "episodes": n,
        "avg_fact_recall": round(sum(x["fact_recall"] for x in m) / n, 4),
        "avg_asks": round(sum(x["asks_used"] for x in m) / n, 2),
        "avg_workup_turns": round(sum(x["workup_turns"] for x in m) / n, 2),
        "actions_by_verb": verbs,
        "outcomes": outcomes,
        "corrupted_episodes": sum(1 for r in recs if r.get("corruption")),
        "avg_think_coverage": round(sum(x["think_coverage"] for x in m) / n, 3),
        "fallbacks": {"doctor": sum(x["doctor_fallbacks"] for x in m),
                      "patient": sum(x["patient_fallbacks"] for x in m)},
    }


def done_key(rec: dict) -> str:
    """Resume identity of one written record: a case AND which rollout of it.

    Records written before --rollouts existed carry no rollout_idx and read back
    as rollout 0, so resuming a pre-v4 run still skips exactly what it has."""
    return f'{rec["meta"]["pmcid"]}#{rec["meta"].get("rollout_idx", 0)}'


def main() -> None:
    d = {f.name: f.default for f in dataclasses.fields(Config)}
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--profiles", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--doctor-model", default=d["doctor_model"])
    p.add_argument("--patient-model", help=f"simulated patient (RL default {RL_PATIENT_MODEL})")
    p.add_argument("--doctor-base-url", default=d["doctor_base_url"])
    p.add_argument("--patient-base-url", default=d["patient_base_url"])
    p.add_argument("--service-tier", default=d["service_tier"])
    p.add_argument("--doctor-temperature", type=float, default=d["doctor_temperature"])
    p.add_argument("--max-asks", type=int, default=d["max_asks"])
    p.add_argument("--max-workup-turns", type=int, default=d["max_workup_turns"])
    p.add_argument("--images-dir", type=Path, default=d["images_dir"],
                   help="whole-figure tree. Under --panel-assets this is only "
                        "reached by a figure the registry did not bind, and "
                        "only when --panel-policy allows it")
    p.add_argument("--panel-assets", type=Path, default=d["panel_assets"],
                   help=f"frozen panel manifest (default off; the built one is "
                        f"{DEFAULT_PANEL_ASSETS}). With it set, every BOUND "
                        f"record is served ITS OWN single-panel crop under its "
                        f"own asset id '<image_id>#<panel_id>' — so the gate, "
                        f"the alias, the attach dedupe and a corruption swap "
                        f"all operate per panel. Needs --prompt-contract 3")
    p.add_argument("--panel-assets-dir", type=Path, default=d["panel_assets_dir"],
                   help="crop tree the manifest's relative crop_path resolves "
                        f"against (default {DEFAULT_PANEL_DIR})")
    p.add_argument("--panel-policy", choices=PANEL_POLICIES,
                   default=d["panel_policy"],
                   help="what to do with a record whose figure the registry "
                        "did not bind. whole_figure (default): serve the "
                        "composite plate, the historical fail-open. "
                        "crops_only: never serve an uncropped plate — withhold "
                        "the picture and release the study's written report "
                        "instead. strict: refuse to run until every referenced "
                        "panel has a crop")
    p.add_argument("--panel-coverage", action="store_true",
                   help="report the crop coverage of the selected cases and "
                        "exit, running no episodes. What tells you whether a "
                        "crop delivery is complete enough for --panel-policy "
                        "strict")
    p.add_argument("--search-url", default=d["search_url"])
    p.add_argument("--min-asks", type=int, default=d["min_asks"],
                   help="history-floor ablation / legacy-contract knob "
                        "(default 0 = no floor, the RL and eval contract; "
                        "teacher SFT manifests pin 3)")
    p.add_argument("--max-searches", type=int, default=d["max_searches"],
                   help="search-action ceiling per episode (default 3). A "
                        "ScalingInter phase schedule passes the per-stage "
                        "value; env-enforced, recorded in budgets")
    p.add_argument("--min-workup-actions", type=int,
                   default=d["min_workup_actions"],
                   help="workup actions required before final_diagnosis "
                        "(0 = off, the default and the value every RL "
                        "collection uses). A collection-time forcing function "
                        "for teacher SFT: it gates the DIAGNOSIS only — never "
                        "defer_to_human — and the turn cap always releases it")
    p.add_argument("--corrupt-rate", type=float, default=d["corrupt_rate"])
    p.add_argument("--corrupt-seed", default=d["corrupt_seed"],
                   help="iteration token; vary per training iteration, keep fixed within a rollout group")
    p.add_argument("--no-integrity-hint", dest="integrity_hint",
                   action="store_false",
                   help="pv3 ablation: drop the \"verify every result belongs "
                        "to THIS patient and THIS order\" line from the workup "
                        "rules, so a mismatch catch measures internalized "
                        "vigilance instead of instruction-following")
    p.add_argument("--gate-bank-dir", type=Path, default=d["gate_bank_dir"])
    p.add_argument("--corrupt-axis", choices=GATE_AXES_C3,
                   default=d["corrupt_axis"],
                   help="target ONE axis for this run's corruptions: the bank "
                        "is restricted to cells that move it (modality / "
                        "anatomy). Default: the unconstrained draw")
    p.add_argument("--prompt-version", type=int, default=d["prompt_version"])
    p.add_argument("--prompt-contract", type=int, default=d["prompt_contract"],
                   help="pv3 prompt-contract revision. 2 (default): gate-aware "
                        "menus + the history-forfeit env note, what every RL "
                        "rollout on disk was collected under. 3: the SFT "
                        "collection profile — exactly one diagnosis (a piped "
                        "payload is rejected), [square] slots, and the "
                        "three-axis mismatch vocabulary the integrity gate "
                        "speaks (modality / anatomy / patient identity). "
                        "prompt_version<=2 is unaffected either way")
    p.add_argument("--menu-version", type=int, default=d["menu_version"],
                   help="2 (default): the collapsed 42-pair order menu. 1: the "
                        "original 52 pairs. prompt_version<=2 renders 1 "
                        "whatever this says (its prompts are byte-frozen)")
    p.add_argument("--allow-defer", action="store_true")
    p.add_argument("--no-history-final", dest="allow_history_final",
                   action="store_false",
                   help="contract 3: withdraw final_diagnosis from the HISTORY "
                        "menu, so the episode cannot early-stop before the "
                        "workup. What B5/B6 collect under — their defining "
                        "event (an abstention worth making, a corruption worth "
                        "catching) only exists after the workup opens")
    p.add_argument("--post-baseline", action="store_true",
                   help="serve Post_Baseline_Findings as orderable records "
                        "under their own sections, names tagged "
                        "(post-treatment). Default off; recorded in budgets "
                        "so replay follows the collection")
    p.add_argument("--rl-mode", action="store_true",
                   help="rollout collection: no in-context retries for the "
                        "policy; an invalid action forfeits the turn")
    p.add_argument("--max-items-per-action", type=int,
                   help=f"maximum test or physical examination categories per turn (RL default {RL_MAX_ITEMS_PER_ACTION})")
    p.add_argument("--anchor-mode", choices=list(STANDALONE_ANCHOR_MODES),
                   default=ANCHOR_MODE_DEFAULT,
                   help="GiGPO step-anchor scheme (the v5-vs-v6 A/B canary "
                        "arms differ ONLY on this); recorded in budgets as "
                        "anchor_mode")
    p.add_argument("--conclude-mode", choices=list(CONCLUDE_MODES),
                   default=d["conclude_mode"],
                   help="the CONCLUDE turn once the workup budget is spent: "
                        "conclude (terminals-only prompt; a non-terminal is "
                        "synthesized at once) or conclude_retry (one more "
                        "sample after such a forfeit, the default); recorded "
                        "in budgets as conclude_mode")
    p.add_argument("--rule-violation", choices=list(RULE_VIOLATION_MODES),
                   default=d["rule_violation"],
                   help="format_only charges malformed responses on every turn. forfeit uses strict rules. "
                        "penalize_rejected charges every rejection under lenient validation. "
                        "noop reproduces historical pricing, including the final forced attempt.")
    p.add_argument("--refusal-text", choices=list(REFUSAL_TEXT_MODES),
                   default=d["refusal_text"],
                   help="wording of a rule rejection under lenient validation: "
                        "terse (the fact, one clause) or "
                        "full (the validator's words); recorded in budgets as "
                        "refusal_text")
    p.add_argument("--freeze-opening", action="store_true",
                   help="cache the opening statement per (pmcid, corrupt-seed) "
                        "so a GiGPO episode group shares one s1 (implied by "
                        "--rl-mode)")
    p.add_argument("--rollouts", type=int, default=d["rollouts"],
                   help="rollouts per case (a GiGPO episode group); >1 needs "
                        "--freeze-opening or --rl-mode to share s1")
    p.add_argument("--limit", type=int, default=d["limit"])
    p.add_argument("--offset", type=int, default=d["offset"])
    p.add_argument("--pmcids", nargs="*", default=[])
    p.add_argument("--workers", type=int, default=d["workers"])
    a = p.parse_args()
    if a.rl_mode:
        d.update(patient_model=RL_PATIENT_MODEL, max_items_per_action=RL_MAX_ITEMS_PER_ACTION)
    cfg = Config(profiles=a.profiles, out=a.out, doctor_model=a.doctor_model,
                 patient_model=a.patient_model or d["patient_model"],
                 max_items_per_action=(d["max_items_per_action"] if a.max_items_per_action is None
                                       else a.max_items_per_action),
                 doctor_base_url=a.doctor_base_url or None,
                 patient_base_url=a.patient_base_url or None,
                 service_tier=a.service_tier or None,
                 doctor_temperature=a.doctor_temperature,
                 min_asks=a.min_asks,
                 max_asks=a.max_asks, max_workup_turns=a.max_workup_turns,
                 images_dir=a.images_dir, search_url=a.search_url or None,
                 panel_assets=a.panel_assets, panel_policy=a.panel_policy,
                 panel_assets_dir=a.panel_assets_dir,
                 max_searches=a.max_searches,
                 min_workup_actions=a.min_workup_actions,
                 corrupt_rate=a.corrupt_rate, corrupt_seed=str(a.corrupt_seed),
                 gate_bank_dir=a.gate_bank_dir, corrupt_axis=a.corrupt_axis,
                 prompt_version=a.prompt_version,
                 allow_history_final=a.allow_history_final,
                 prompt_contract=a.prompt_contract,
                 menu_version=a.menu_version,
                 post_baseline=a.post_baseline,
                 allow_defer=a.allow_defer, integrity_hint=a.integrity_hint,
                 rl_mode=a.rl_mode, anchor_mode=a.anchor_mode,
                 conclude_mode=a.conclude_mode,
                 rule_violation=a.rule_violation, refusal_text=a.refusal_text,
                 freeze_opening=a.freeze_opening, rollouts=a.rollouts,
                 limit=a.limit, offset=a.offset,
                 pmcids=tuple(a.pmcids), workers=a.workers)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    if cfg.panel_policy not in PANEL_POLICIES:
        # argparse already constrains the flag; this catches a Config built in
        # code (replay from budgets, a notebook, a test) whose typo would
        # otherwise read as "not crops_only" and quietly serve whole plates
        raise SystemExit(f"--panel-policy {cfg.panel_policy!r} is not one of "
                         f"{PANEL_POLICIES}")
    if cfg.panel_assets is not None and not Path(cfg.panel_assets).is_file():
        raise SystemExit(f"--panel-assets {cfg.panel_assets} does not exist")
    cfg.state.mkdir(parents=True, exist_ok=True)
    traj_path = cfg.out / "trajectories.jsonl"
    usage_path = cfg.state / "usage.jsonl"

    done: set[str] = set()
    if traj_path.exists():
        no_dx_resume_preflight(traj_path, cfg)     # plan section E (2026-09-10)
        done = {done_key(json.loads(l))
                for l in traj_path.open(encoding="utf-8")}

    rows = load_profiles(cfg.profiles)
    # built from the UNFILTERED rows, before --pmcids narrows them: the donor
    # pool is a property of the corpus, not of this invocation's case list, and
    # rebuilding it per selection would give one case a different swap
    # depending on what else was queued beside it
    swap_pool = build_swap_pool(rows, cfg) if cfg.corrupt_rate > 0 else []
    if cfg.pmcids:
        rows = [r for r in rows if r["pmcid"] in cfg.pmcids]
    if a.panel_coverage:
        # audit the SELECTION, not the residue: `done` has not been applied
        # yet, so a coverage report is the same number before and after a
        # partially finished run, which is what makes it comparable across a
        # crop delivery
        sel = rows[cfg.offset:][:cfg.limit] if cfg.limit is not None \
            else rows[cfg.offset:]
        if cfg.panel_assets is None:
            raise SystemExit("--panel-coverage needs --panel-assets "
                             f"(the built manifest is {DEFAULT_PANEL_ASSETS})")
        print(json.dumps(panel_coverage(sel, cfg), indent=2))
        return
    # --limit counts CASES, not rollouts: a group run is `--limit 10
    # --rollouts 4` = 40 episodes. A case drops out only once every one of its
    # rollouts is on disk (with rollouts=1 this is the old pmcid test verbatim).
    rows = [r for r in rows[cfg.offset:]
            if any(f'{r["pmcid"]}#{i}' not in done
                   for i in range(cfg.rollouts))]
    if cfg.limit is not None:
        rows = rows[: cfg.limit]
    work = [(r, i) for r in rows for i in range(cfg.rollouts)
            if f'{r["pmcid"]}#{i}' not in done]
    LOG.info("%d episodes to run (%d already done)", len(work), len(done))
    if cfg.panel_assets is not None:
        # before the first token is spent: how much of this run's imaging the
        # frozen crop tree covers, and (under strict) a refusal if it does not
        panel_preflight(rows, cfg)
    elif any(r.get("images") for r in rows[:50]):
        LOG.warning("no --panel-assets: imaging is served as WHOLE FIGURES "
                    "(composite plates). Pass --panel-assets %s "
                    "--panel-policy crops_only to serve single-panel crops",
                    DEFAULT_PANEL_ASSETS)

    lock = threading.Lock()

    def append(path: Path, obj: dict) -> None:
        with lock, path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    def log_usage(u: dict) -> None:
        append(usage_path, u)

    doctor = LLMAgent(cfg, "doctor", cfg.doctor_model, cfg.doctor_base_url,
                      cfg.doctor_temperature, log_usage)
    patient = LLMAgent(cfg, "patient", cfg.patient_model, cfg.patient_base_url,
                       cfg.patient_temperature, log_usage, json_mode=True)

    if cfg.rollouts > 1 and not (cfg.freeze_opening or cfg.rl_mode):
        LOG.warning("--rollouts %d without --freeze-opening/--rl-mode: each "
                    "rollout draws its own opening statement, so the episode "
                    "groups will not form", cfg.rollouts)
    if (cfg.freeze_opening or cfg.rl_mode) and cfg.rollouts > 1:
        # first-writer-wins race: parallel rollouts of ONE case that all find the
        # opening cache empty each generate their own s1 and fork the group the
        # cache exists to hold together. One serial pass fills it beforehand.
        warm = {k: 0 for k in ("doctor_retries", "doctor_fallbacks",
                               "patient_retries", "patient_fallbacks")}
        for row in rows:
            load_or_make_opening(cfg, parse_profile(row, cfg, swap_pool),
                                 patient, [], warm)
        LOG.info("pre-warmed %d frozen opening(s) (%d patient retries, "
                 "%d fallbacks)", len(rows), warm["patient_retries"],
                 warm["patient_fallbacks"])

    def one(item: tuple[dict, int]) -> None:
        row, idx = item
        try:
            rec = run_episode(cfg, row, doctor, patient, swap_pool)
        except Exception:                                            # noqa: BLE001
            LOG.exception("%s failed", row.get("pmcid"))
            return
        rec["meta"]["rollout_idx"] = idx     # which rollout of the group this is
        append(traj_path, rec)
        LOG.info("%s done: recall=%.2f asks=%d workup=%d -> %s: %s",
                 done_key(rec), rec["metrics"]["fact_recall"],
                 rec["metrics"]["asks_used"], rec["metrics"]["workup_turns"],
                 rec["metrics"]["outcome"], rec["metrics"]["final_answer"][:60])

    with ThreadPoolExecutor(max_workers=cfg.workers) as ex:
        list(ex.map(one, work))

    summary = summarize(traj_path)
    (cfg.out / "summary.json").write_text(json.dumps(summary, indent=2),
                                          encoding="utf-8")
    LOG.info("summary: %s", json.dumps(summary))


if __name__ == "__main__":
    main()
