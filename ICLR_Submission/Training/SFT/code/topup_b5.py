"""Supplemental draw into an EXISTING sample manifest — the plan's "top-up pass".

Amber 2026-08-17: B5's teacher answers ~half its ook-labeled cases, and those
answers are now KEPT when the panel clears them ("do not waste previous
generated answer") — so the bucket's defer_ook exemplar yield (~26%) no longer
covers the abstention share the composition wants ("as long as we have balanced
ook SFT in the dataset"). This draws EXTRA cases from the same bucket's unused
pool into the SAME manifest, so the already-running done-key machinery collects
exactly the new pmcids on relaunch and qc_filter sees one consistent manifest.

Discipline is the sampler's own, not a copy: `_pick` (tercile round-robin,
seeded, sorted-before-shuffle), the tier's content floor, holdout / reserved /
gold_in_prompt / already-picked exclusion, and the pool-hash guard (a manifest
must never be extended from a DIFFERENT cases.parquet than it was drawn from).
Flags are copied verbatim from an existing case of the batch — a top-up that
drifted the flags would fork the run's config mid-bucket.

The manifest is backed up beside itself, then rewritten atomically. Counts gain
the new draw; `topups` records provenance. The running collector holds the OLD
manifest in memory and is untouched — relaunch the batch's exact command after
it exits and resume collects only the new cases.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from sft_sampler import (TERCILES, TIER_BUDGETS, _pick, leakage_pmcids,
                         load_cases, pool_provenance)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--rows-l0", type=Path, action="append", default=[],
                    help="parquet carrying gold_in_prompt (repeatable)")
    ap.add_argument("--content-cache", type=Path, required=True)
    ap.add_argument("--batch", default="B5",
                    help="batch name to extend (its bucket/tier/flags are "
                         "read from the manifest's existing cases)")
    ap.add_argument("--extra", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20260817)
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    assert manifest.get("schema") == "sft_sample_manifest/v1", manifest.get("schema")

    # ---- pool-hash guard: same rule as qc_filter.verify_pool ---------------
    recorded = (manifest.get("pool_file") or {}).get("sha1")
    on_disk = pool_provenance(args.cases)
    if recorded and recorded != on_disk["sha1"]:
        raise SystemExit(
            f"cases.parquet sha1 {on_disk['sha1'][:12]} != manifest's "
            f"{recorded[:12]} — this manifest was drawn from a different pool "
            "and must not be extended from this one")

    template = [c for c in manifest["cases"] if c["batch"] == args.batch]
    if not template:
        raise SystemExit(f"manifest has no {args.batch} cases to copy flags from")
    bucket = template[0]["bucket"]
    tier = template[0]["tier"]
    expected = template[0]["expected_outcome"]
    flags = copy.deepcopy(template[0]["flags"])
    floor = TIER_BUDGETS[tier]["min_workup_actions"]

    cases = load_cases(args.cases)
    content = json.loads(args.content_cache.read_text(encoding="utf-8"))
    leakage = leakage_pmcids(list(args.rows_l0))
    picked = {c["pmcid"] for c in manifest["cases"]}
    holdout = {c["pmcid"] for c in cases if c["eval_holdout"]}
    reserved = {c["pmcid"] for c in cases
                if c["sft_bucket"] == "rl_sweetspot_reserved"}
    excluded = picked | holdout | reserved | set(leakage)

    pool = [c for c in cases
            if c["sft_bucket"] == bucket and c["pmcid"] not in excluded
            and (content.get(c["pmcid"]) or {}).get("n", 0) >= floor]
    rows = _pick(pool, args.extra, f"{args.seed}::{args.batch}::topup")
    if len(rows) < args.extra:
        print(f"WARNING pool exhausted: drew {len(rows)} of {args.extra}")

    out_rows = []
    for c in rows:
        b = content[c["pmcid"]]
        row = {"pmcid": c["pmcid"], "batch": args.batch, "bucket": bucket,
               "tier": tier, "expected_outcome": expected,
               "n_content_categories": b["n"],
               "profile_len_bucket": c["profile_len_bucket"],
               "flags": copy.deepcopy(flags)}
        for field in ("image", "findings"):
            if field in b:
                row[f"n_{field}_categories"] = b[field]
        out_rows.append(row)

    # ---- the split discipline, re-asserted over the EXTENDED case list -----
    ids = [c["pmcid"] for c in manifest["cases"]] + [r["pmcid"] for r in out_rows]
    assert len(ids) == len(set(ids)), "top-up drew an already-picked pmcid"
    new_ids = {r["pmcid"] for r in out_rows}
    assert not (new_ids & holdout), "eval_holdout leaked into the top-up"
    assert not (new_ids & reserved), "rl_sweetspot_reserved leaked into the top-up"
    assert not (new_ids & set(leakage)), "a gold_in_prompt case was drawn"

    manifest["cases"].extend(out_rows)
    all_batch = [c for c in manifest["cases"] if c["batch"] == args.batch]
    spread = Counter(c["profile_len_bucket"] for c in all_batch)
    counts = manifest["counts"][args.batch]
    counts["n"] = len(all_batch)
    counts["quota"] = (counts.get("quota") or 0) + len(out_rows)
    counts["terciles"] = {t: spread.get(t, 0) for t in TERCILES}
    counts["tiers"] = dict(sorted(Counter(c["tier"] for c in all_batch).items()))
    assert all(spread.get(t) for t in TERCILES), (
        f"{args.batch} no longer spans the profile-length terciles: {spread}")
    manifest.setdefault("topups", []).append({
        "batch": args.batch, "seed": args.seed,
        "requested": args.extra, "drawn": len(out_rows),
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reason": "Amber 2026-08-17 ook-balance ruling: answered ook cases are "
                  "kept as dx pairs, so defer_ook exemplars need a deeper draw"})

    backup = args.manifest.with_suffix(
        f".pre_topup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    backup.write_bytes(args.manifest.read_bytes())
    tmp = args.manifest.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    os.replace(tmp, args.manifest)

    print(f"drew {len(out_rows)} extra {bucket} case(s) into {args.batch} "
          f"(pool had {len(pool)} eligible; terciles now {counts['terciles']})")
    print(f"backup: {backup.name}")
    print(f"relaunch the {args.batch} collector with its EXACT original "
          "command after the current process exits — done-keys resume onto "
          "the new cases only")
    return 0


if __name__ == "__main__":
    sys.exit(main())
