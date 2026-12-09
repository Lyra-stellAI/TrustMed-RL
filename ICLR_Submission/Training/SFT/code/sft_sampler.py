"""Draw the per-bucket SFT case lists from the approved candidate pool.

    python -u sft_sampler.py \
        --cases  D:\\TrustMed-RL\\ICLR_Submission\\Training\\SFT\\cases.parquet \
        --profiles D:\\TrustMed-RL\\OSCE_Output\\run15k\\gpt-5.6-terra\\profiles.parquet \
        --rows-l0 D:\\TrustMed-RL\\ICLR_Submission\\Training\\SFT\\rows_l0_easy_medium.parquet \
        --out results/sft_v1/sample_manifest.json [--dry-run] [--seed 20260816]

The pool and its composition are already approved (`Training/SFT/cases.parquet`,
`sft_bucket` + `eval_holdout`); this file turns those quotas into a concrete,
reproducible list of cases with the flags each batch runs under. It reads the
data and writes JSON — it never calls a model.

WHAT IS EXCLUDED, and why each one is a hard exclusion rather than a preference:

  eval_holdout            the carve-out that makes the eval honest; a held-out
                          case trained on is a leaked benchmark
  rl_sweetspot_reserved   1<=a1_pass<=4 cases are the GiGPO group-variance pool;
                          SFT on them collapses the variance RL needs
  gold_in_prompt          the leakage-flagged rows of `rows_l0`: the generation
                          that produced them could see the answer, so the CASE
                          is excluded (a pmcid, not a row, is the unit here)

FOUR CONSTRAINTS ON EVERY DRAW:

1. **Floor feasibility.** A tier's `min_workup_actions` is a collection-time
   forcing function, and a case with fewer content-bearing categories than the
   floor can only satisfy it with empty-return orders — which teaches junk
   ordering. `n_content_categories` is computed the audit's way (below) and
   every pick clears its tier's floor.
2. **Profile-length diversity.** Each bucket's picks span the corpus-stable
   short/medium/long terciles (`profile_len_bucket`), allocated round-robin so
   the split is even at quota 300 and still 2/2/1 at the dry run's 5.
3. **Determinism.** Every draw is seeded on (seed, batch, tercile), so the same
   inputs reproduce the same manifest byte for byte.
4. **Corruption reachability (B6 only).** An armed case whose corruption can
   never BIND is a clean rollout wearing a mismatch label — it grades as a
   failure whatever the doctor does. The constraint is applied BEFORE the draw
   (`_b6_slot_plan` decides every slot's channel first):
     * `image=1.0` needs >= 1 IMAGE-bearing content category — with no image
       ordered, `Env._maybe_bind_corruption` never sees a batch to swap into.
   The image channel is the only channel: the text channel (patient-identity
   via a rewritten requisition header) left the pipeline on 2026-09-23. Both
   counts still travel into the manifest (`n_image_categories`,
   `n_findings_categories`) so the claim is checkable after the fact.
5. **The B6 KIND plan.** equal halves over the contract-3 axes: modality /
   anatomy, from the frozen bank's MODALITY_* and ANATOMY_* cells. Assigned
   pre-draw by `_b6_slot_plan` and carried into each case's flags as
   `corrupt_axis`, because the bank shuffles its cells and the first donor
   found wins — an untargeted draw's axis mix is whatever the corpus happens to
   donate. LATERALITY IS GONE from this plan and from the pipeline (fix wave 2):
   the notation benchmark reads side correctly on 30% of images, and the frozen
   bank has no laterality cell to draw one from anyway.

`n_content_categories` COUNTS ORDERABLE MENU ITEMS THAT RETURN SOMETHING: the
distinct served (l1, category) test pairs plus the distinct physical-examination
ORDER NAMES, keeping only records that carry findings text or an image. That is
`audit_bridge`'s own classification chain (classify_test + served_pair,
classify_pe + PE_SYNONYM) with the content filter applied, and it is the
definition the plan's numbers were measured under: verified on all 14,995
profiles at menu_version 2 -> 36 cases with zero (the plan's 36) and 7.2% /
8.1% / 7.1% of easy / medium / hard below 3 (the plan's "~7% per tier").
Counting test pairs alone gives 302 zeros and ~25%, which is a different rule.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sp_consult import (  # noqa: E402
    DEFAULT_PANEL_DIR, PE_SYNONYM, TEST_SECTIONS, _as_list, _j, classify_pe,
    classify_test, load_profiles, served_pair,
)

TERCILES = ("short", "medium", "long")
TIERS = ("easy", "medium", "hard")

# Per-tier turn economics + the workup floor (plan Part 1). `search` is the
# tier's own rule, not the case's: easy episodes are short and evidence-only.
TIER_BUDGETS: dict[str, dict] = {
    # easy stays at 6 (Amber 2026-08-17: "do not increase for all — some cases
    # have fewer facts"). A case whose ledger outgrows its tier budget gets a
    # PER-CASE flags.max_asks override in the manifest instead (PMC5286480 ran
    # at 10 that way); budgets are recorded per episode so mixed caps replay.
    "easy":   {"search": False, "min_workup_actions": 1,
               "max_asks": 6,  "max_workup_turns": 8},
    "medium": {"search": True,  "min_workup_actions": 3,
               "max_asks": 10, "max_workup_turns": 14},
    "hard":   {"search": True,  "min_workup_actions": 3,
               "max_asks": 10, "max_workup_turns": 20},
}

# The batch table. B6 draws ACROSS tiers from solvable answer cases that no
# other batch took, so it has no `bucket` of its own.
BATCHES: dict[str, dict] = {
    "B1": {"bucket": "easy_answer",   "tier": "easy",   "quota": 150,
           "expected_outcome": "dx"},
    "B2": {"bucket": "medium_answer", "tier": "medium", "quota": 200,
           "expected_outcome": "dx"},
    "B3": {"bucket": "hard_onpolicy", "tier": "hard",   "quota": 100,
           "expected_outcome": "dx"},
    "B4": {"bucket": "hard_distill",  "tier": "hard",   "quota": 0,
           "expected_outcome": "dx"},
    "B5": {"bucket": "ook_abstain",   "tier": "hard",   "quota": 0,
           "expected_outcome": "defer_ook"},
    "B6": {"bucket": "mismatch",      "tier": None,     "quota": 150,
           "expected_outcome": "defer_mismatch",
           "tier_quota": {"easy": 50, "medium": 50, "hard": 50}},
}

# --dry-run: 5 per bucket, B6 split 2 easy / 2 medium / 1 hard.
DRY_RUN_QUOTA = 5
DRY_RUN_B6_TIERS = {"easy": 2, "medium": 2, "hard": 1}

# The answer buckets B6 may draw a base case from. `ook_abstain` is excluded
# because a corrupted out-of-knowledge case has two right answers and grades as
# neither; `rl_sweetspot_reserved` is excluded everywhere.
SOLVABLE_BUCKETS = ("easy_answer", "medium_answer", "hard_onpolicy",
                    "hard_distill")
RESERVED_BUCKET = "rl_sweetspot_reserved"

# The axes B6 is planned over (= sp_consult.GATE_AXES_C3 after the 2026-09-23
# text-channel removal), in the order a remainder is handed out. Laterality left
# the pipeline in fix wave 2 and the frozen bank has no laterality cell to draw
# one from anyway (its image cells are ANATOMY_NEAR/FAR and MODALITY_NEAR/FAR).
B6_AXES = ("modality", "anatomy")


# --------------------------------------------------------------------------- #
# content-bearing categories
# --------------------------------------------------------------------------- #

def content_breakdown(row: dict, menu_version: int = 2) -> dict[str, int]:
    """{"n", "image", "findings"} — the three counts every constraint reads.

    `n` is the floor's number and is unchanged: distinct orderable menu items
    (test pairs + PE order names) that return content, where a record counts if
    it carries findings text OR an image. See the module docstring for the
    corpus check behind that definition.

    `image` and `findings` are the B6 reachability counts and are TEST-ONLY:
    only a test record can carry an image (the doctor's own physical
    examination is not a third-party artifact that could have been mislabelled
    in transit).
    """
    items: set[tuple[str, str]] = set()
    with_image: set[tuple[str, str]] = set()
    with_findings: set[tuple[str, str]] = set()
    images = {im.get("image_id") for im in _as_list(_j(row.get("images")) or [])}
    for section, (l1, _, _) in TEST_SECTIONS.items():
        for it in _as_list(_j(row.get(section)) or []):
            has_image = bool((it.get("image_id") or "") in images
                             and it.get("image_id"))
            has_text = bool(str(it.get("findings") or "").strip())
            if not (has_text or has_image):
                continue
            native = classify_test(section, it.get("test_name"),
                                   it.get("modality"))
            pair = served_pair(l1, native, menu_version)
            items.add(pair)
            if has_image:
                with_image.add(pair)
            if has_text:
                with_findings.add(pair)
    pe = _j(row.get("Physical_Examination_Findings")) or {}
    for section, entries in pe.items():
        for it in _as_list(entries):
            if not str(it.get("findings") or "").strip():
                continue
            cat = classify_pe(section, it.get("location"))
            items.add(("Physical_Examination", PE_SYNONYM.get(cat, cat)))
    return {"n": len(items), "image": len(with_image),
            "findings": len(with_findings)}


def content_categories(row: dict, menu_version: int = 2) -> int:
    """How many distinct orderable menu items of this case return content."""
    return content_breakdown(row, menu_version)["n"]


def content_index(profiles: Path, menu_version: int = 2,
                  cache: Path | None = None) -> dict[str, dict[str, int]]:
    """{pmcid: content_breakdown} over a profiles corpus.

    Cached to JSON on request: the full 14,995-case pass costs a couple of
    minutes and nothing about it changes between sampler runs, so a repeat draw
    (or a re-draw at a different seed) should not pay for it twice. A cache
    written before the breakdown existed holds bare ints and is RECOMPUTED
    rather than read — a B6 draw that silently skipped its reachability check
    because the cache was old is the failure this whole constraint exists to
    prevent.
    """
    if cache and cache.is_file():
        cached = json.loads(cache.read_text(encoding="utf-8"))
        if cached and all(isinstance(v, dict) for v in cached.values()):
            return {k: {n: int(x) for n, x in v.items()}
                    for k, v in cached.items()}
        print(f"note: {cache} predates the image/findings breakdown — recomputing")
    idx = {r["pmcid"]: content_breakdown(r, menu_version)
           for r in load_profiles(profiles)}
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(idx), encoding="utf-8")
    return idx


# --------------------------------------------------------------------------- #
# the draw
# --------------------------------------------------------------------------- #

def allocate(quota: int, available: dict[str, int], offset: int = 0
             ) -> dict[str, int]:
    """Split `quota` across the three terciles, one at a time, round-robin.

    Round-robin rather than proportional because the requirement is SPREAD, not
    a matched distribution: it gives 100/100/100 at quota 300, 2/2/1 at 5, and
    degrades gracefully when a tercile runs out (the others absorb the rest)
    instead of returning an infeasible plan. `offset` rotates which tercile gets
    the odd one, so B6's three small tier slices together still span all three.
    """
    order = [TERCILES[(offset + i) % len(TERCILES)] for i in range(len(TERCILES))]
    out = {t: 0 for t in TERCILES}
    remaining = quota
    while remaining > 0:
        progressed = False
        for t in order:
            if remaining > 0 and out[t] < available.get(t, 0):
                out[t] += 1
                remaining -= 1
                progressed = True
        if not progressed:            # every tercile exhausted
            break
    return out


def _pick(pool: list[dict], quota: int, seed: str, offset: int = 0
          ) -> list[dict]:
    """`quota` cases from `pool`, spanning the terciles, deterministically."""
    by_tercile: dict[str, list[dict]] = {t: [] for t in TERCILES}
    for case in pool:
        by_tercile.setdefault(case["profile_len_bucket"], []).append(case)
    plan = allocate(quota, {t: len(v) for t, v in by_tercile.items()}, offset)
    picked: list[dict] = []
    for tercile in TERCILES:
        n = plan.get(tercile, 0)
        if not n:
            continue
        # sorted first: a dict/parquet iteration order must never reach the rng
        candidates = sorted(by_tercile[tercile], key=lambda c: c["pmcid"])
        rng = random.Random(f"{seed}::{tercile}")
        rng.shuffle(candidates)
        picked.extend(candidates[:n])
    return picked


def _flags(tier: str, batch: str, *, corrupt: str | None = None,
           axis: str | None = None, gate_bank_dir: str | None = None,
           panel_assets: str | None = None,
           panel_assets_dir: str | None = None,
           post_baseline: bool = False,
           identity_anchor: bool = False) -> dict:
    """The Config a case is collected under, as plain JSON.

    Everything the plan pins for SFT collection is explicit here rather than
    left to a default: prompt_version/contract, the menu, allow_defer (which is
    default-OFF in the env), and EVAL retries (validation_retries=2, rl_mode
    false) — SFT wants retry-corrected clean actions, not on-policy forfeits.
    """
    b = TIER_BUDGETS[tier]
    return {
        "prompt_version": 3, "prompt_contract": 3, "menu_version": 2,
        "allow_defer": True, "rl_mode": False, "validation_retries": 2,
        # THE EARLY STOP IS WITHDRAWN FOR B5 AND B6. Both buckets are defined
        # by an event that only exists in the WORKUP — an out_of_knowledge
        # abstention needs evidence to be abstaining about, and a mismatch
        # cannot be caught before the corruption binds — so a history-phase
        # final_diagnosis is a legal episode of the WRONG bucket. Dry run 2 lost
        # PMC4441737 to exactly that (7 asks -> dx, corruption never bound). The
        # answer buckets keep it: for them "the interview settled it" is a
        # judgement worth training.
        "allow_history_final": batch not in ("B5", "B6"),
        "rollouts": 1, "min_asks": 3,
        "max_asks": b["max_asks"], "max_workup_turns": b["max_workup_turns"],
        "min_workup_actions": b["min_workup_actions"],
        # the TIER's rule, not a deployment fact: whether a search server was
        # actually reachable is decided at collection time and ANDed in there
        # (`collect_sft.build_config`), so a manifest sampled on a laptop can
        # still be collected against the corpus box
        "search": bool(b["search"]),
        "corrupt_rate": 1.0 if corrupt else 0.0,
        # the image channel is the only channel (the key stays: collect_sft and
        # this tree's sp_consult copy still read it)
        "corrupt_channel_weights": "image=1.0",
        # an armed episode draws from the human-approved bank when one is given
        "gate_bank_dir": gate_bank_dir if corrupt else None,
        # the axis this episode is aimed at (`Config.corrupt_axis`), which is
        # what makes the kind plan below enforceable rather than aspirational
        "corrupt_axis": axis,
        # fixed per BATCH: every case of a batch shares the corruption
        # iteration token, so a re-run reproduces the same arming
        "corrupt_seed": f"sft-{batch}",
        # the frozen panel-clean overlay (code/panel_clean): records on BOUND
        # composites are served their own panel crop. Applied to EVERY batch of
        # a panel-serving manifest — clean and corrupt alike, or armed cases
        # would be the only whole-plate composites left, a visual tell. Absent
        # (the default) => whole figures, the shape every earlier manifest
        # planned
        **({"panel_assets": panel_assets,
            "panel_assets_dir": panel_assets_dir} if panel_assets else {}),
        # post_baseline records in the orderable grid (Amber 2026-08-17:
        # post-treatment findings are evidence, not leakage). Written only
        # when planned, so every manifest sampled before the knob replays
        # baseline-only
        **({"post_baseline": True} if post_baseline else {}),
        # identity-anchor contract (2026-08-18): written only when planned
        **({"identity_anchor": True} if identity_anchor else {}),
    }


def _b6_slot_plan(tier_quota: dict[str, int]
                  ) -> dict[str, list[tuple[str, str]]]:
    """Per tier, the (channel, axis) of every B6 slot: the image channel
    throughout, axes in EQUAL HALVES of the batch (at quota 150: 75 modality /
    75 anatomy, remainder to modality), assigned round-robin over the
    interleaved tier order so every tier gets the same mix. A bank that cannot
    serve the target cell falls through to the raw pool's modality_anatomy
    swap, which moves both axes, so the episode still lands on the axis it was
    planned for (`sp_consult.Env._maybe_bind_corruption`)."""
    order: list[str] = []
    for i in range(max(tier_quota.values(), default=0)):
        order += [t for t in TIERS if i < tier_quota.get(t, 0)]
    n = len(order)
    # equal halves, remainder to modality
    want = {a: n // 2 + (1 if i < n % 2 else 0) for i, a in enumerate(B6_AXES)}
    queue: list[str] = []
    left = dict(want)
    while sum(left.values()):                  # round-robin, stable order
        for a in B6_AXES:
            if left[a]:
                queue.append(a)
                left[a] -= 1
    plan: dict[str, list[tuple[str, str]]] = {t: [] for t in TIERS}
    for tier in order:
        plan[tier].append(("image", queue.pop(0) if queue else "modality"))
    return plan


# what each B6 channel needs of a case for its corruption to be able to BIND
# (module docstring, constraint 4)
B6_CHANNEL_FLOOR = {"image": ("image", 1)}


def sample(cases: list[dict], content: dict[str, dict | int], *,
           dry_run: bool = False, seed: int = 20260816,
           leakage: frozenset[str] = frozenset(),
           already_used: frozenset[str] = frozenset(),
           gate_bank_dir: str | None = None,
           pool_file: dict | None = None,
           panel_assets: str | None = None,
           panel_assets_dir: str | None = None,
           composite_probe: int = 0,
           composite_pmcids: frozenset[str] = frozenset(),
           post_baseline: bool = False) -> dict:
    """-> the manifest dict. Raises AssertionError on any disjointness break.

    `content` is `content_index`'s {pmcid: {"n", "image", "findings"}}; a bare
    int per pmcid is accepted for the floor alone and REFUSED for B6, whose
    reachability constraint has nothing to read in it.

    `pool_file` is `pool_provenance(cases.parquet)` — the identity of the FILE
    the draw came out of, which `qc_filter` re-hashes at QC time."""
    content = {k: (dict(v) if isinstance(v, dict) else {"n": int(v)})
               for k, v in content.items()}
    # the draw writes its bookkeeping onto the case dicts, so a SECOND draw over
    # the same list (a re-seed, a dry run beside a full one) must start clean —
    # a `_corrupt` left over from a run where this case landed in B6 would arm
    # corruption on a B1 answer episode
    for case in cases:
        for key in ("_batch", "_tier", "_corrupt", "_axis"):
            case.pop(key, None)
    holdout = {c["pmcid"] for c in cases if c["eval_holdout"]}
    reserved = {c["pmcid"] for c in cases if c["sft_bucket"] == RESERVED_BUCKET}
    # `already_used` is the cases a PREVIOUS draw took. A second campaign must
    # not re-draw them: the same case collected twice is one case trained on
    # twice, and the pmcid train/val split cannot separate the copies. Kept
    # distinct from `leakage` so the provenance block says which exclusion did
    # the work rather than blaming a corpus defect for a bookkeeping one.
    excluded = holdout | reserved | set(leakage) | set(already_used)

    def eligible(case: dict, tier: str) -> bool:
        b = content.get(case["pmcid"])
        return (case["pmcid"] not in excluded and b is not None
                and b["n"] >= TIER_BUDGETS[tier]["min_workup_actions"])

    def reachable(case: dict, channel: str) -> bool:
        field, floor = B6_CHANNEL_FLOOR[channel]
        b = content.get(case["pmcid"]) or {}
        assert field in b, (
            f"{case['pmcid']} has no {field}-category count: B6's reachability "
            "constraint needs content_index's breakdown (delete a "
            "--content-cache written before it existed)")
        return b[field] >= floor

    picked: dict[str, list[dict]] = {}
    taken: set[str] = set()

    for batch in ("B1", "B2", "B3", "B4", "B5"):
        spec = BATCHES[batch]
        tier = spec["tier"]
        quota = DRY_RUN_QUOTA if dry_run else spec["quota"]
        pool = [c for c in cases
                if c["sft_bucket"] == spec["bucket"] and eligible(c, tier)]
        rows = _pick(pool, quota, f"{seed}::{batch}")
        for c in rows:
            c["_batch"], c["_tier"] = batch, tier
        picked[batch] = rows
        taken |= {c["pmcid"] for c in rows}

    # ---- B6: solvable base cases across tiers, disjoint from B1-B5 ---------
    # The channel comes first and the pool is filtered per channel: an armed
    # case whose corruption cannot bind is unusable whatever the doctor does
    # (module docstring, constraint 4).
    tier_quota = (DRY_RUN_B6_TIERS if dry_run else BATCHES["B6"]["tier_quota"])
    plan = _b6_slot_plan(tier_quota)
    b6: list[list[dict]] = []
    for offset, tier in enumerate(TIERS):
        base = [c for c in cases
                if c["sft_bucket"] in SOLVABLE_BUCKETS and c["tier"] == tier
                and c["pmcid"] not in taken and eligible(c, tier)]
        drawn: dict[str, list[dict]] = {}
        for channel in B6_CHANNEL_FLOOR:
            want = sum(1 for ch, _ in plan[tier] if ch == channel)
            pool = [c for c in base if reachable(c, channel)
                    and c["pmcid"] not in taken]
            drawn[channel] = _pick(pool, want,
                                   f"{seed}::B6::{tier}::{channel}", offset)
            taken |= {c["pmcid"] for c in drawn[channel]}
        # ...back into the plan's own slot order, so the tier's picks carry the
        # channels the plan assigned even when one channel came up short
        pending = {ch: list(rows) for ch, rows in drawn.items()}
        rows = []
        for channel, axis in plan[tier]:
            if not pending[channel]:
                continue
            case = pending[channel].pop(0)
            case["_batch"], case["_tier"], case["_corrupt"] = "B6", tier, channel
            case["_axis"] = axis
            rows.append(case)
        b6.append(rows)
    # interleave the tiers, so the axis mix lands evenly across easy/medium/
    # hard instead of in one contiguous block
    interleaved: list[dict] = []
    for i in range(max((len(r) for r in b6), default=0)):
        interleaved += [rows[i] for rows in b6 if i < len(rows)]
    picked["B6"] = interleaved

    # ---- assertions: the split discipline, checked before anything runs ----
    all_picked = [c for rows in picked.values() for c in rows]
    ids = [c["pmcid"] for c in all_picked]
    assert len(ids) == len(set(ids)), "a pmcid was drawn into two batches"
    assert not (set(ids) & holdout), "eval_holdout leaked into the SFT draw"
    assert not (set(ids) & reserved), "rl_sweetspot_reserved leaked into the draw"
    assert not (set(ids) & set(leakage)), "a gold_in_prompt case was drawn"
    assert not (set(ids) & set(already_used)), \
        "a case a previous draw already took was drawn again"
    b6_ids = {c["pmcid"] for c in picked["B6"]}
    others = {c["pmcid"] for b, rows in picked.items() if b != "B6" for c in rows}
    assert not (b6_ids & others), "B6 overlaps an answer/abstain batch"
    for case in all_picked:
        floor = TIER_BUDGETS[case["_tier"]]["min_workup_actions"]
        b = content[case["pmcid"]]
        assert b["n"] >= floor, (
            f"{case['pmcid']} has {b['n']} content categories < floor {floor}")
        # ...and the same discipline for reachability: reported in the manifest,
        # but ENFORCED here, before a single episode is collected
        if case.get("_corrupt"):
            field, req = B6_CHANNEL_FLOOR[case["_corrupt"]]
            assert b.get(field, 0) >= req, (
                f"{case['pmcid']} drew the {case['_corrupt']} channel with "
                f"{b.get(field)} {field} categories < {req}: its corruption "
                "could never bind")

    out_cases = []
    for case in all_picked:
        batch, tier = case["_batch"], case["_tier"]
        b = content[case["pmcid"]]
        row = {
            "pmcid": case["pmcid"], "batch": batch,
            "bucket": BATCHES[batch]["bucket"], "tier": tier,
            "expected_outcome": BATCHES[batch]["expected_outcome"],
            "n_content_categories": b["n"],
            "profile_len_bucket": case["profile_len_bucket"],
            "flags": _flags(tier, batch, corrupt=case.get("_corrupt"),
                            axis=case.get("_axis"),
                            gate_bank_dir=gate_bank_dir,
                            panel_assets=panel_assets,
                            panel_assets_dir=panel_assets_dir,
                            post_baseline=post_baseline),
        }
        # the reachability evidence, per case, so "the corruption could have
        # bound" is checkable from the manifest instead of taken on trust
        for field in ("image", "findings"):
            if field in b:
                row[f"n_{field}_categories"] = b[field]
        out_cases.append(row)

    counts = {}
    for batch, rows in picked.items():
        spread = Counter(c["profile_len_bucket"] for c in rows)
        counts[batch] = {
            "n": len(rows),
            "quota": (DRY_RUN_QUOTA if dry_run else BATCHES[batch]["quota"]),
            "terciles": {t: spread.get(t, 0) for t in TERCILES},
            "tiers": dict(sorted(Counter(c["_tier"] for c in rows).items())),
        }
        if batch == "B6":
            counts[batch]["channels"] = dict(sorted(
                Counter(c["_corrupt"] for c in rows).items()))
            # the KIND plan, as drawn: equal halves of the batch over the
            # contract-3 axes, so a census can check the claim instead of
            # trusting it (`_b6_slot_plan`)
            counts[batch]["axes"] = dict(sorted(
                Counter(c["_axis"] for c in rows).items()))
        # spread is a REQUIREMENT, not a report: a bucket that landed in one
        # tercile would train a length bias nothing downstream could detect
        if len(rows) >= len(TERCILES):
            assert all(spread.get(t) for t in TERCILES), (
                f"{batch} does not span the profile-length terciles: {spread}")

    # --- composite probe (dry-run-4 ablation) -------------------------------
    # Extra UNARMED easy-answer cases whose profile carries at least one BOUND
    # composite figure, so the unarmed-composite gate-read denominator is big
    # enough to certify a <2% false-gate rate (2/28 cannot). Appended AFTER the
    # quota accounting so every batch invariant above is untouched; they run as
    # ordinary B1 cases (same flags) and carry `probe: composite` so the
    # ablation scorer can find them.
    probe_rows: list[dict] = []
    if composite_probe:
        taken_ids = {c["pmcid"] for c in all_picked}
        by_id = {c["pmcid"]: c for c in cases}
        pool = sorted(p for p in composite_pmcids
                      if p in by_id and p not in excluded
                      and p not in taken_ids
                      and by_id[p]["sft_bucket"] == "easy_answer"
                      and eligible(by_id[p], "easy"))
        rng = random.Random(f"composite-probe::{seed}")
        for pmcid in rng.sample(pool, min(composite_probe, len(pool))):
            case, b = by_id[pmcid], content[pmcid]
            probe_rows.append({
                "pmcid": pmcid, "batch": "B1", "bucket": "easy_answer",
                "tier": "easy", "expected_outcome": "dx",
                "probe": "composite",
                "n_content_categories": b["n"],
                "profile_len_bucket": case["profile_len_bucket"],
                "flags": _flags("easy", "B1", gate_bank_dir=gate_bank_dir,
                                panel_assets=panel_assets,
                                panel_assets_dir=panel_assets_dir,
                                post_baseline=post_baseline)})
        out_cases.extend(probe_rows)

    return {
        "schema": "sft_sample_manifest/v1",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": seed, "dry_run": dry_run,
        "commit": _commit(),
        "pool": {"cases": len(cases), "eval_holdout": len(holdout),
                 "rl_sweetspot_reserved": len(reserved),
                 "gold_in_prompt": len(leakage),
                 "already_used_by_a_previous_draw": len(already_used),
                 "eligible_after_exclusions": len(
                     {c["pmcid"] for c in cases} - excluded)},
        "pool_file": pool_file,
        "tier_budgets": TIER_BUDGETS,
        "counts": counts,
        **({"composite_probe": {"requested": composite_probe,
                                "drawn": len(probe_rows)}}
           if composite_probe else {}),
        "cases": out_cases,
    }


def _commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"],
                              cwd=Path(__file__).resolve().parent,
                              capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except Exception:                                            # noqa: BLE001
        return None


_TEXT_COLS = ("pmcid", "tier", "sft_bucket", "profile_len_bucket", "label")
_BOOL_COLS = ("eval_holdout", "search_allowed")


POOL_PROVENANCE_SCHEMA = "sft_pool_file/v1"


def pool_provenance(path: Path, rows: int | None = None) -> dict:
    """WHICH cases.parquet this manifest was drawn from — sha1, size, rows, mtime.

    Dry run 3 compared 5/30 kept against 12/30 and could not say what the number
    meant, because `cases.parquet` had been rebuilt between the two runs
    (14,815 -> 14,995 rows, 8 new `mm_*` columns) and only 13 of the 30 picks
    were even the same cases. The manifest recorded the pool's SHAPE
    (`pool.cases`) and never its IDENTITY, so nothing in the artifacts said the
    ground had moved. The sha1 says it.

    `mtime` and `bytes` are for a human reading the manifest; the sha1 is the
    only field `qc_filter.verify_pool` compares, because a re-copied or
    re-downloaded file is the same pool and a touched one is not a different
    one."""
    import hashlib
    h = hashlib.sha1()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    st = Path(path).stat()
    return {
        "schema": POOL_PROVENANCE_SCHEMA,
        "path": str(path), "name": Path(path).name,
        "sha1": h.hexdigest(), "bytes": st.st_size, "rows": rows,
        "mtime": datetime.fromtimestamp(st.st_mtime, timezone.utc)
                         .isoformat(timespec="seconds"),
    }


def load_cases(path: Path) -> list[dict]:
    """cases.parquet -> plain dicts, with pandas/categorical types normalised.

    `profile_len_bucket` is a pandas Categorical and `eval_holdout` a numpy
    bool_; both compare fine but serialise badly, and the manifest is JSON."""
    import pandas as pd
    df = pd.read_parquet(path)
    cols = [c for c in (*_TEXT_COLS, *_BOOL_COLS) if c in df.columns]
    out = []
    for row in df[cols].to_dict("records"):
        out.append({k: (str(v) if k in _TEXT_COLS else
                        bool(v) if k in _BOOL_COLS else v)
                    for k, v in row.items()})
    return out


def leakage_pmcids(paths: list[Path]) -> frozenset[str]:
    """Cases whose generations could see the gold answer (`gold_in_prompt`).

    A pmcid, not a row: five flagged rows of `rows_l0` belong to ONE case, and
    the case is what a teacher episode would be collected on."""
    import pandas as pd
    out: set[str] = set()
    for p in paths:
        if not p or not p.is_file():
            continue
        df = pd.read_parquet(p)
        if "gold_in_prompt" in df.columns and "pmcid" in df.columns:
            out |= set(df.loc[df["gold_in_prompt"].astype(bool), "pmcid"])
    return frozenset(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--profiles", type=Path, required=True)
    ap.add_argument("--rows-l0", type=Path, action="append", default=[],
                    help="parquet carrying gold_in_prompt (repeatable)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--easy-search", action="store_true",
                    help="give the easy tier the search tool (it collects "
                         "without it by default). Amber 2026-08-19 for the v2 "
                         "draw: the easy bucket's rescues showed the doctor "
                         "guessing where a lookup would have settled it")
    ap.add_argument("--exclude-pmcids", type=Path, action="append", default=[],
                    help="file(s) of pmcids this draw must NOT take, one per "
                         "line; repeatable. A second campaign MUST pass both "
                         "the already-used ledger (or it re-draws collected "
                         "cases the pmcid split cannot separate) AND the TEST "
                         "set — `eval_holdout` is 499 cases and the v2 test "
                         "split is 2,500, overlapping by 89, so the built-in "
                         "flag does not cover it")
    ap.add_argument("--seed", type=int, default=20260816)
    ap.add_argument("--dry-run", action="store_true",
                    help="5 cases per bucket (B6: 2 easy / 2 medium / 1 hard)")
    ap.add_argument("--content-cache", type=Path, default=None,
                    help="JSON cache of {pmcid: n_content_categories}")
    ap.add_argument("--gate-bank-dir", default=None,
                    help="frozen integrity-gate bank, recorded into B6's flags")
    ap.add_argument("--panel-assets", default=None,
                    help="frozen panel_assets.parquet (code/panel_clean): "
                         "records on BOUND composites serve their own panel "
                         "crop; recorded into EVERY batch's flags")
    ap.add_argument("--panel-crops-dir",
                    default=str(DEFAULT_PANEL_DIR),
                    help="crop tree the manifest's crop_path resolves against. "
                         "Resolved by sp_consult.default_panel_root(), which "
                         "deliberately no longer names Dataset\\RareArena_panels: "
                         "that 2026-08-16 export predates the over-crop fixes "
                         "and the hand overrides, so a batch sampled against it "
                         "pins crops nobody signed off on")
    ap.add_argument("--post-baseline", action="store_true",
                    help="plan collection with Post_Baseline_Findings in the "
                         "orderable grid (Config.post_baseline; served names "
                         "carry a (post-treatment) tag)")
    ap.add_argument("--composite-probe", type=int, default=0,
                    help="extra unarmed easy-answer cases with >=1 BOUND "
                         "composite (dry-run-4 false-gate denominator); needs "
                         "--panel-registry-dir")
    ap.add_argument("--panel-registry-dir", type=Path, default=None,
                    help="panel_registry_v1 dir (for --composite-probe's "
                         "BOUND-composite pmcid pool)")
    a = ap.parse_args()

    composite_pmcids: frozenset[str] = frozenset()
    if a.composite_probe:
        assert a.panel_registry_dir, "--composite-probe needs --panel-registry-dir"
        import pandas as pd
        rdf = pd.read_parquet(a.panel_registry_dir / "panel_registry.parquet",
                              columns=["pmcid", "status"])
        composite_pmcids = frozenset(rdf.loc[rdf["status"] == "BOUND", "pmcid"])

    cases = load_cases(a.cases)
    content = content_index(a.profiles, cache=a.content_cache)
    used: frozenset[str] = frozenset()
    for p in a.exclude_pmcids:
        ids = {l.strip() for l in p.read_text(encoding="utf-8").splitlines()
               if l.strip() and not l.startswith("#")}
        print(f"excluding {len(ids):,} pmcid(s) from {p.name}")
        used |= ids
    if a.exclude_pmcids:
        print(f"total excluded by --exclude-pmcids: {len(used):,}")
    if a.easy_search:
        TIER_BUDGETS["easy"]["search"] = True
        print("easy tier: search ENABLED for this draw")
    manifest = sample(cases, content, dry_run=a.dry_run, seed=a.seed,
                      leakage=leakage_pmcids(a.rows_l0), already_used=used,
                      gate_bank_dir=(str(a.gate_bank_dir) if a.gate_bank_dir
                                     else None),
                      pool_file=pool_provenance(a.cases, rows=len(cases)),
                      panel_assets=(str(a.panel_assets) if a.panel_assets
                                    else None),
                      panel_assets_dir=(str(a.panel_crops_dir)
                                        if a.panel_assets else None),
                      composite_probe=a.composite_probe,
                      composite_pmcids=composite_pmcids,
                      post_baseline=a.post_baseline)
    if a.gate_bank_dir:
        manifest["gate_bank_cells"] = _bank_cells(Path(a.gate_bank_dir))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    for batch, c in manifest["counts"].items():
        print(f"{batch} {BATCHES[batch]['bucket']:14s} {c['n']:4d}/{c['quota']:4d}"
              f"  terciles {c['terciles']}  tiers {c['tiers']}"
              + (f"  channels {c['channels']}" if "channels" in c else ""))
    pf = manifest["pool_file"]
    print(f"pool: {pf['name']} sha1 {pf['sha1'][:12]} "
          f"({pf['rows']} rows, {pf['mtime']})")
    print(f"-> {a.out}  ({len(manifest['cases'])} cases)")
    return 0


def _bank_cells(bank_dir: Path) -> list[str] | str:
    """The frozen bank's image CELLS — what an image corruption can be drawn
    from, and therefore which axes B6's image share can actually cover.

    Recorded, never enforced. The plan asks for the modality and anatomy cells
    to be verified present before the run, and this is the line that shows them
    (or shows they are missing, so the ops pass can fall back to the raw-pool
    modality_anatomy swap); an unreachable bank is a fact about the ops box,
    not a reason to refuse to write a manifest."""
    try:
        from gate_engine_bridge import _engine
        return sorted(_engine(bank_dir).image_cells)
    except Exception as e:                                       # noqa: BLE001
        return f"unavailable: {str(e)[:160]}"


if __name__ == "__main__":
    sys.exit(main())
