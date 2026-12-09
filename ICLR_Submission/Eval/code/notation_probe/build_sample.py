"""Build the 100-image notation sample from `profiles.parquet`.

    python build_sample.py --work-dir <dir> [--n 100] [--seed 20260812]

Selection rules, in order of importance:

1. **Disjoint from the earlier probe.** The union of `sample.json` from every
   `Dataset/rarearena_runs/probe_*` run (273 images across 100 cases) is excluded
   by PMCID, so no case -- not just no image -- is reused.
2. **One image per case.** 100 images from 100 different articles, so no case
   contributes twice and the rows are independent.
3. **Every axis must have an answer key.** An image is eligible only if its
   modality slug normalises to a canonical class, a body region can be derived,
   and its laterality is unambiguous. Ambiguous laterality (both sides named, no
   "bilateral") is dropped, not guessed at.
4. **One item per image.** An image_id appearing in two test items would have two
   possible answer keys; those are dropped too.
5. **Laterality is over-sampled on purpose.** Half the sample states a side
   (~20 left / ~20 right / ~10 bilateral) so the axis is measurable at all --
   corpus-wide only 17% of image-linked items state one. The other half states
   none, which is what measures over-claiming. Read the strata separately.
6. **Spread across modality families** by round-robin within each stratum, so
   histopathology (26% of the corpus) cannot swamp the modality numbers.

Writes `sample.json` (the probe's input), `sample_audit.md` (every row's caption
next to its derived answer key, for hand-checking the derivation), and
`sample_strata.json`.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import os
from pathlib import Path

import pyarrow.parquet as pq

from notation_gt import (LATERALITY_RECOVERABLE, SITE_RECOVERABLE, canon_modality,
                         extract_laterality, gold_site, modality_family,
                         site_family)

# BUNDLE COPY. These three point at the authoring machine's data trees, which
# no bundle ships (hundreds of GB). Nothing reads them at import time and the
# eval runtime never calls candidates()/prior_pmcids() -- they are the BUILD
# path, used to draw a bank (baselines/build_donor_bank_v2.py). Made
# overridable so a rebuild on another machine fails loudly on a missing env
# var instead of silently reading the wrong tree.
PROFILES = Path(os.environ.get(
    "TRUSTMED_PROFILES_PARQUET",
    "D:/TrustMed-RL/OSCE_Output/run15k/gpt-5.6-terra/profiles.parquet"))
IMAGE_ROOT = Path(os.environ.get(
    "TRUSTMED_IMAGE_ROOT", "D:/TrustMed-RL/Dataset/RareArena_images"))
PRIOR_RUNS = Path(os.environ.get(
    "TRUSTMED_PRIOR_RUNS", "D:/TrustMed-RL/Dataset/rarearena_runs"))
SECTIONS = ("Imaging_Results", "Pathology_Results", "Physiologic_Test_Results",
            "Laboratory_Test_Results", "Post_Baseline_Findings")

# Half the sample states a side. Within that half, bilateral is rarer in the
# corpus and rarer here, but 10 is enough to notice a systematic miss.
LAT_QUOTA = {"left": 20, "right": 20, "bilateral": 10}


def prior_pmcids(runs_root: Path) -> set[str]:
    """PMCIDs used by any earlier probe run -- excluded whole, not per image."""
    out: set[str] = set()
    for p in sorted(runs_root.glob("probe_*/sample.json")):
        for r in json.loads(p.read_text(encoding="utf-8")):
            out.add(r["pmcid"])
    return out


def candidates(exclude: set[str]) -> tuple[list[dict], collections.Counter]:
    """Every image with a complete, unambiguous answer key on all three axes."""
    cols = ["pmcid", "images", *SECTIONS]
    table = pq.read_table(PROFILES, columns=cols)
    rows: list[dict] = []
    drop = collections.Counter()

    for case in table.to_pylist():
        if case["pmcid"] in exclude:
            drop["case_used_before"] += 1
            continue
        images = {i["image_id"]: i for i in json.loads(case["images"] or "[]")}

        # Collect items per image first: an image with two items has no single key.
        by_image: dict[str, list[tuple[str, dict]]] = collections.defaultdict(list)
        for sec in SECTIONS:
            try:
                items = json.loads(case[sec] or "[]")
            except json.JSONDecodeError:
                continue
            for it in items:
                if isinstance(it, dict) and it.get("image_id"):
                    by_image[it["image_id"]].append((sec, it))

        for image_id, entries in by_image.items():
            if len(entries) > 1:
                drop["image_in_multiple_items"] += 1
                continue
            sec, it = entries[0]
            img = images.get(image_id)
            if not img or not img.get("local_path"):
                drop["no_image_record"] += 1
                continue
            path = IMAGE_ROOT / img["local_path"]
            if not path.exists():
                drop["image_file_missing"] += 1
                continue

            modality = canon_modality(it.get("modality"))
            if not modality:
                drop["modality_unmappable"] += 1
                continue
            site = gold_site(modality, it.get("test_name"),
                             it.get("findings"))
            if not site:
                drop["site_undeterminable"] += 1
                continue
            lat, lat_src = extract_laterality(it.get("test_name"), it.get("findings"))
            if lat == "ambiguous":
                drop["laterality_ambiguous"] += 1
                continue
            family = modality_family(modality)
            # A stated side on an image that cannot show one (photomicrograph,
            # gel, trace) is a key the model is right to refuse. Those rows are
            # only usable in the not_stated stratum, where they measure whether
            # the model declines to guess.
            if lat != "not_stated" and family not in LATERALITY_RECOVERABLE:
                drop["laterality_not_visible_for_family"] += 1
                continue

            rows.append({
                "image_id": image_id, "pmcid": case["pmcid"],
                "local_path": str(path), "section": sec,
                "label": img.get("label"), "category": img.get("category"),
                "caption": (img.get("caption") or "").strip(),
                "test_name": it.get("test_name"), "findings": it.get("findings"),
                "panel_id": it.get("panel_id"), "view": it.get("view"),
                "stain": it.get("stain"), "magnification": it.get("magnification"),
                "gt_modality_raw": it.get("modality"),
                "gt_modality": modality,
                "gt_modality_family": family,
                "gt_site": site, "gt_site_family": site_family(site),
                "gt_laterality": lat, "gt_laterality_source": lat_src,
                # Which axes this image can fairly be graded on -- see
                # notation_gt.LATERALITY_RECOVERABLE / SITE_RECOVERABLE.
                "site_scoreable": family in SITE_RECOVERABLE,
                "laterality_scoreable": family in LATERALITY_RECOVERABLE,
            })
    return rows, drop


def one_per_case(rows: list[dict], rng: random.Random) -> list[dict]:
    """Collapse to one image per case, preferring a row that states a side.

    Without the preference the laterality stratum could not be filled: a case
    whose figure 3 states a side would be represented by its figure 1 instead.
    """
    by_case: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_case[r["pmcid"]].append(r)
    out = []
    for pmcid in sorted(by_case):
        pool = sorted(by_case[pmcid], key=lambda r: r["image_id"])
        stated = [r for r in pool if r["gt_laterality"] != "not_stated"]
        out.append(rng.choice(stated) if stated else rng.choice(pool))
    return out


def pick_round_robin(pool: list[dict], n: int, rng: random.Random) -> list[dict]:
    """Take n rows, cycling modality families so no family dominates."""
    by_fam: dict[str, list[dict]] = collections.defaultdict(list)
    for r in pool:
        by_fam[r["gt_modality_family"]].append(r)
    for fam in by_fam.values():
        rng.shuffle(fam)
    fams = sorted(by_fam, key=lambda f: -len(by_fam[f]))
    out: list[dict] = []
    while len(out) < n and any(by_fam[f] for f in fams):
        for f in fams:
            if by_fam[f] and len(out) < n:
                out.append(by_fam[f].pop())
    return out


def stratify(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    picked: list[dict] = []
    for lat, quota in LAT_QUOTA.items():
        want = round(quota * n / 100)
        pool = [r for r in rows if r["gt_laterality"] == lat]
        got = pick_round_robin(pool, want, rng)
        if len(got) < want:
            print(f"[sample] only {len(got)} available with laterality={lat} "
                  f"(wanted {want})")
        picked.extend(got)
    rest = n - len(picked)
    pool = [r for r in rows if r["gt_laterality"] == "not_stated"]
    picked.extend(pick_round_robin(pool, rest, rng))
    rng.shuffle(picked)
    return picked


def audit_markdown(rows: list[dict]) -> str:
    """Every row's source text next to its derived key, so the derivation can be
    checked by eye -- the answer key is derived, and a derived key needs an audit."""
    out = ["# Notation sample -- answer-key audit", "",
           f"{len(rows)} images. `gt_*` are DERIVED from `test_name` / `findings` /",
           "`modality`; the caption is shown for context but is not the key.", ""]
    for i, r in enumerate(rows, 1):
        out += [
            f"## {i}. {r['image_id']}  ({r['category']}, {r['section']})",
            f"- **key**: modality `{r['gt_modality']}` ({r['gt_modality_family']})"
            f" | site `{r['gt_site']}` ({r['gt_site_family']})"
            f" | laterality `{r['gt_laterality']}` (from {r['gt_laterality_source']})",
            f"- raw modality: `{r['gt_modality_raw']}`"
            + (f" | view: {r['view']}" if r.get("view") else "")
            + (f" | stain: {r['stain']}" if r.get("stain") else ""),
            f"- test_name: {r['test_name']}",
            f"- findings: {r['findings']}",
            f"- caption: {r['caption']}",
            "",
        ]
    return "\n".join(out)


def refresh_gt(work_dir: Path) -> int:
    """Re-derive the answer key for the images ALREADY in sample.json.

    Fixing a lexicon bug must not silently reshuffle which 100 images are in the
    benchmark -- that would mean re-running inference to keep the answers valid,
    and would make two runs incomparable. This recomputes `gt_*` for the same
    image_ids and reports every row whose key changed, so a scorer re-run is all
    that a key fix costs.
    """
    path = work_dir / "sample.json"
    old = json.loads(path.read_text(encoding="utf-8"))
    keep = {r["image_id"] for r in old}
    fresh, _drop = candidates(set())
    by_id = {r["image_id"]: r for r in fresh if r["image_id"] in keep}

    changed, lost = [], []
    out = []
    for row in old:
        new = by_id.get(row["image_id"])
        if new is None:
            lost.append(row["image_id"])
            out.append(row)          # keep the old key rather than drop the row
            continue
        diffs = {k: (row.get(k), new[k]) for k in
                 ("gt_modality", "gt_modality_family", "gt_site", "gt_site_family",
                  "gt_laterality", "site_scoreable", "laterality_scoreable")
                 if row.get(k) != new[k]}
        if diffs:
            changed.append((row["image_id"], diffs))
        out.append(new)

    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    (work_dir / "sample_audit.md").write_text(audit_markdown(out), encoding="utf-8")
    print(f"[refresh] {len(out)} rows, {len(changed)} key(s) changed")
    for iid, diffs in changed:
        print(f"  {iid}: " + "; ".join(
            f"{k} {old_v!r} -> {new_v!r}" for k, (old_v, new_v) in diffs.items()))
    if lost:
        print(f"[refresh] {len(lost)} row(s) no longer eligible under the new rules "
              f"and kept with their old key: {lost}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20260812)
    ap.add_argument("--prior-runs", type=Path, default=PRIOR_RUNS)
    ap.add_argument("--refresh", action="store_true",
                    help="re-derive the key for the existing sample.json instead of "
                         "drawing a new sample (use after a lexicon fix)")
    args = ap.parse_args(argv)

    if args.refresh:
        return refresh_gt(args.work_dir)

    exclude = prior_pmcids(args.prior_runs)
    print(f"[sample] excluding {len(exclude)} cases used by earlier probes")

    rows, drop = candidates(exclude)
    print(f"[sample] {len(rows)} eligible images across "
          f"{len({r['pmcid'] for r in rows})} cases")
    print("[sample] dropped: " + ", ".join(f"{k}={v}" for k, v in drop.most_common()))

    rng = random.Random(args.seed)
    per_case = one_per_case(rows, rng)
    lat_avail = collections.Counter(r["gt_laterality"] for r in per_case)
    print(f"[sample] one per case: {len(per_case)} | laterality available: "
          f"{dict(lat_avail)}")

    picked = stratify(per_case, args.n, rng)
    strata = {
        "n": len(picked),
        "laterality": dict(collections.Counter(r["gt_laterality"] for r in picked)),
        "modality_family": dict(collections.Counter(
            r["gt_modality_family"] for r in picked)),
        "modality": dict(collections.Counter(r["gt_modality"] for r in picked)),
        "site_family": dict(collections.Counter(r["gt_site_family"] for r in picked)),
        "site": dict(collections.Counter(r["gt_site"] for r in picked)),
        "category": dict(collections.Counter(r["category"] for r in picked)),
        "site_scoreable": sum(r["site_scoreable"] for r in picked),
        "laterality_scoreable": sum(r["laterality_scoreable"] for r in picked),
        "seed": args.seed,
        "excluded_prior_cases": len(exclude),
        "eligible_pool": len(rows),
    }

    args.work_dir.mkdir(parents=True, exist_ok=True)
    (args.work_dir / "sample.json").write_text(
        json.dumps(picked, ensure_ascii=False, indent=1), encoding="utf-8")
    (args.work_dir / "sample_strata.json").write_text(
        json.dumps(strata, ensure_ascii=False, indent=1), encoding="utf-8")
    (args.work_dir / "sample_audit.md").write_text(
        audit_markdown(picked), encoding="utf-8")

    print(f"\n[sample] {len(picked)} images -> {args.work_dir / 'sample.json'}")
    for key in ("laterality", "modality_family", "site_family"):
        print(f"  {key:16s} " + "  ".join(
            f"{k}={v}" for k, v in sorted(strata[key].items(), key=lambda x: -x[1])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
