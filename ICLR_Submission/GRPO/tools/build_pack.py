"""Build the run's image pack: the serving manifest restricted to the cases a
GiGPO/GRPO run needs, the deterministic corruption-donor list, and a
content-hashed pack manifest the launcher verifies.

    python tools/build_pack.py \\
        --serving-manifest D:/TrustMed-RL/ICLR_Submission/Image/panel_assets.parquet \\
        --panel-dir D:/TrustMed-RL/ICLR_Submission/Image \\
        --images-dir D:/TrustMed-RL/Dataset/RareArena_images \\
        --profiles data/profiles.parquet \\
        --tiered D:/TrustMed-RL/Dataset/rarearena_osce_terra_n15k/split/tiered_cases_v2.parquet \\
        --train data/tasks_train_v2.jsonl --val data/tasks_val_v2.jsonl \\
        --out-dir data [--stage /path/to/stage]

Outputs (all under --out-dir):
  panel_assets.parquet   rows of the serving manifest for train + val + donor
                         cases only, GROUP columns dropped (a stitched multi-panel
                         study is never served), EVERY remaining row kept and
                         tagged (plan section 9, pack_lib.serving_rows):
                         serving_kind = crop | single_plate | composite_plate --
                         the whole plate of an uncut multi-panel figure is
                         SERVED as evidence; only crop / single_plate rows may
                         be corrupted or donate; a cut figure serves only its
                         crops (no figure both ways, asserted); no test-split
                         or kept-SFT case, no forbidden image bytes (asserted)
  donors_v3.jsonl        the corruption donor pool: victim-eligible rows (crop /
                         SINGLE plate) of cases outside test / kept-SFT / val /
                         train, sorted then seeded-sampled per category, files
                         verified on disk. The env reads it as Config.donor_list
                         (in file order), so the swap a corrupt episode binds is
                         a pure function of (donor file, pmcid, corrupt_seed)
  pack_manifest.json     sha256 of every derived file + md5 of every image the
                         run needs (crops for every manifest row, figures for
                         train + val cases). run_rl.sh refuses to start when
                         sha256(PANEL_ASSETS) or sha256(DONOR_LIST) differ.
--stage copies the files into <stage>/Image/<crop_path>, <stage>/RareArena_images/
<local_path> and <stage>/data/ (the layout the boxes mount).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pack_lib as pl  # noqa: E402


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--serving-manifest", type=Path, required=True)
    ap.add_argument("--panel-dir", type=Path, required=True)
    ap.add_argument("--images-dir", type=Path, required=True)
    ap.add_argument("--profiles", type=Path, required=True)
    ap.add_argument("--tiered", type=Path, required=True)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--val", type=Path, required=True)
    ap.add_argument("--schedules", type=Path, nargs="*", default=[], help="schedule files pinned by sha256 in the pack manifest")
    ap.add_argument("--extra-pools", type=Path, nargs="*", default=[],
                    help="other task pools whose cases the pack must also serve (e.g. the shipped "
                         "smoke pool); their cases are excluded from the donor draw")
    ap.add_argument("--donors-main", type=int, default=100, help="donor crops per main category")
    ap.add_argument("--donors-other", type=int, default=30, help="donor crops per other category")
    ap.add_argument("--donors-exclude", type=str, nargs="*", default=["lab_figure", "clinical_other"],
                    help="image categories that never donate (Amber 2026-08-30 04:49 lab_figure: sequencing "
                         "chromatograms / trees / deletion diagrams / gels -- a drawn plot in an imaging slot is a "
                         "free tell, not a modality/anatomy mismatch; 18:20 clinical_other: mixed bag of "
                         "misclassified US / gross specimens / face photos)")
    ap.add_argument("--min-per-category", type=int, default=10)
    ap.add_argument("--donors-name", type=str, default="donors_v3.jsonl", help="TRAIN donor file name under --out-dir")
    ap.add_argument("--donors-val-name", type=str, default="donors_val_v3.jsonl", help="VAL donor file name under --out-dir")
    ap.add_argument("--donors-val-main", type=int, default=250, help="held-out VAL donors per main category (P8: val envs bind "
                    "from their own file so a val swap image is never a trained swap; drawn FIRST, train excludes its cases)")
    ap.add_argument("--donors-val-other", type=int, default=30, help="held-out VAL donors per other category")
    ap.add_argument("--donors-from", type=Path, default=None,
                    help="reuse this TRAIN donor file (the corruption contract of earlier packs) -- every row is re-validated "
                         "against the final single-panel manifest; default: <out-dir>/<donors-name> when it exists")
    ap.add_argument("--donors-val-from", type=Path, default=None,
                    help="reuse this VAL donor file; default: <out-dir>/<donors-val-name> when it exists")
    ap.add_argument("--redraw-donors", action="store_true", help="draw fresh donor sets even if files exist")
    ap.add_argument("--donor-deny", type=Path, default=None,
                    help="jsonl of {panel_asset_id, reason} rows that must never donate (visual audit rejects: "
                         "registry-SINGLE false negatives such as side-by-side montages or inset composites); "
                         "default: <out-dir>/donor_deny.jsonl when it exists. Applied to the donor DRAW only -- "
                         "serving is untouched")
    ap.add_argument("--donor-cats", choices=("modality", "category"), default="modality",
                    help="donor class source (Amber 2026-08-30 19:54): 'modality' = the per-record `modality` field "
                         "of the profile test items mapped by pack_lib.MODALITY_RULES (ground truth for what the "
                         "picture IS; images with conflicting or only-unmapped modalities never donate); 'category' "
                         "= the legacy figure-level images[].category (mislabels ~8%% of clinical_photo)")
    ap.add_argument("--seed", type=int, default=20260828)
    ap.add_argument("--frozen-test", type=Path, default=pl.FROZEN_TEST_DEFAULT,
                    help="the FROZEN test pmcid list (never served, never changed)")
    ap.add_argument("--victim-deny", type=Path, default=Path("data/victim_deny.jsonl"),
                    help="jsonl of {panel_asset_id, reason}: visual-audit composites inside registry-SINGLE; "
                         "retagged composite_plate in the pack manifest (served, never victim/donor); missing file = no deny")
    ap.add_argument("--registry", type=Path, default=pl.REGISTRY_DEFAULT,
                    help="panel registry parquet: whole-plate rows are kept only for status SINGLE (single-panel rule)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--stage", type=Path, default=None)
    a = ap.parse_args()
    import pandas as pd
    import sp_consult as m

    t0 = time.time()
    tiered = pl.load_tiered(a.tiered)
    forbidden = pl.forbidden_pmcids(tiered, a.frozen_test)
    train = pl.read_jsonl(a.train)
    val = pl.read_jsonl(a.val)
    train_ids = {r["pmcid"] for r in train}
    val_ids = {r["pmcid"] for r in val}
    assert not (train_ids & val_ids), "train/val pools overlap"
    extra_ids: set[str] = set()
    for ep in a.extra_pools:
        extra_ids |= {r["pmcid"] for r in pl.read_jsonl(ep)}
    extra_ids -= train_ids | val_ids
    bad = (train_ids | val_ids | extra_ids) & forbidden
    assert not bad, f"pools contain forbidden (test / kept-SFT) cases: {sorted(bad)[:5]}"

    prof_rows = m.load_profiles(a.profiles)
    if a.donor_cats == "modality":
        cats, mods_by_image, _tnames, mod_census = pl.image_modality_cats(prof_rows)
        donor_source = pl.MODALITY_SOURCE
        print(f"donor classes from item modality: {mod_census['classed']} images classed, "
              f"{mod_census['conflict']} conflicting, {mod_census['unmapped_only']} unmapped-only, "
              f"{mod_census['no_modality_field']} without the field")
    else:
        cats = pl.image_categories(prof_rows)
        mods_by_image, mod_census, donor_source = {}, None, "images_category"
    serving = pd.read_parquet(a.serving_manifest)
    registry = pl.load_registry(a.registry)
    nogroup = pl.strip_group_columns(serving)
    # forbidden image bytes come from the registry (every figure of a test / kept-SFT case, even
    # ones the serving manifest omits) + the crops of those cases
    forbidden_sha1s = pl.forbidden_image_sha1s(registry, nogroup, forbidden)
    # plan section 9: EVERY row is served (tagged by kind); only crop/SINGLE
    # rows may donate or become victims -- sample_donors filters on kind
    base, rows_by_kind = pl.serving_rows(nogroup, registry)
    v_denied = pl.load_victim_deny(a.victim_deny)
    if v_denied:
        base, n_retag = pl.retag_denied(base, v_denied)   # served, tagged composite -> never victim/donor
        print(f"victim deny {a.victim_deny}: {len(v_denied)} assets, {n_retag} manifest rows retagged composite_plate")
    print(f"serving manifest: {len(base)} rows by kind {rows_by_kind}")

    allowed = set(pl.rl_candidates(tiered)["pmcid"]) - forbidden - train_ids - val_ids - extra_ids
    per_cat = {c: a.donors_main for c in pl.MAIN_CATEGORIES}
    per_cat["*"] = a.donors_other
    excluded_cats = sorted(set(a.donors_exclude or []))
    bad_excl = [c for c in excluded_cats if c in pl.MAIN_CATEGORIES]
    assert not bad_excl, f"--donors-exclude cannot drop a main category: {bad_excl}"
    for c in excluded_cats:
        per_cat[c] = 0                                   # sample_donors skips a category with want <= 0
    per_cat_val = {c: a.donors_val_main for c in pl.MAIN_CATEGORIES}
    per_cat_val["*"] = a.donors_val_other
    for c in excluded_cats:
        per_cat_val[c] = 0

    deny_path = a.donor_deny or ((a.out_dir / "donor_deny.jsonl") if (a.out_dir / "donor_deny.jsonl").exists() else None)
    deny_rows = pl.read_jsonl(deny_path) if deny_path else []
    denied = {str(d["panel_asset_id"]) for d in deny_rows}
    if denied:
        print(f"donor denylist {deny_path}: {len(denied)} panel assets never donate")
    donor_base = base[~base["panel_asset_id"].astype(str).isin(denied)] if denied else base

    def load_reused(path, label):
        rows = pl.validate_reused_donors(pl.read_jsonl(path), base)
        hit = sorted({d["panel_asset_id"] for d in rows} & denied)
        assert not hit, f"reused {label} donors from {path} contain denylisted assets: {hit[:5]}"
        stale_src = sorted({d.get("category_source", "images_category") for d in rows} - {donor_source})
        assert not stale_src, (f"reused {label} donors from {path} were categorised by {stale_src}, this build uses "
                              f"{donor_source!r}: redraw (--redraw-donors)")
        excl_hit = sorted({d["category"] for d in rows} & set(excluded_cats))
        assert not excl_hit, f"reused {label} donors from {path} carry excluded categories {excl_hit}: redraw (--redraw-donors)"
        clash = sorted({d["pmcid"] for d in rows} - allowed)
        assert not clash, f"reused {label} donors from {path} collide with train/val/extra/forbidden cases: {clash[:5]}"
        gone = [d for d in rows if not (a.panel_dir / d["crop_path"]).is_file()]
        assert not gone, f"{len(gone)} reused {label} donor crops missing on disk"
        print(f"{label} donors reused from {path} ({len(rows)} rows, re-validated against the single-panel manifest)")
        return rows

    donors_from = a.donors_from or ((a.out_dir / a.donors_name) if (a.out_dir / a.donors_name).exists() else None)
    donors_val_from = a.donors_val_from or ((a.out_dir / a.donors_val_name) if (a.out_dir / a.donors_val_name).exists() else None)
    if not a.redraw_donors and donors_from is not None and donors_val_from is not None:
        donors_val = load_reused(donors_val_from, "val")
        donors = load_reused(donors_from, "train")
        donors_src, donors_val_src = str(donors_from), str(donors_val_from)
    else:
        # P8: VAL donors first (small, guaranteed), TRAIN from the remaining cases -> case-disjoint by construction
        donors_val = pl.sample_donors(donor_base, cats, allowed, a.panel_dir, per_cat_val, a.seed)
        donors = pl.sample_donors(donor_base, cats, allowed, a.panel_dir, per_cat, a.seed,
                                  exclude_cases={d["pmcid"] for d in donors_val})
        for d in donors + donors_val:                     # audit trail: what the picture IS, and who said so
            d["category_source"] = donor_source
            if mods_by_image.get(d["image_id"]):
                d["modalities"] = sorted(mods_by_image[d["image_id"]])
        donors_src = donors_val_src = "drawn"

    def census(rows, label, targets):
        by_cat: dict[str, int] = {}
        by_kind: dict[str, int] = {}
        for d in rows:
            by_cat[d["category"]] = by_cat.get(d["category"], 0) + 1
            by_kind[d["serving_kind"]] = by_kind.get(d["serving_kind"], 0) + 1
        short = [c for c in pl.MAIN_CATEGORIES if by_cat.get(c, 0) < a.min_per_category]
        assert not short, f"{label} donor categories under {a.min_per_category}: {short} ({by_cat})"
        assert set(by_kind) <= set(pl.VICTIM_KINDS), f"{label} donor serving kinds {by_kind} (composite may not donate)"
        ids = {d["pmcid"] for d in rows}
        assert len(ids) == len(rows), f"{label} donors: {len(rows) - len(ids)} cases donate more than once"
        assert not (ids & (forbidden | train_ids | val_ids | extra_ids)), f"{label} donors overlap pools/forbidden"
        tgt = {c: targets.get(c, targets.get("*", 0)) for c in sorted(by_cat)}
        print(f"{label} donors: {len(rows)} rows / {len(ids)} cases; achieved vs target per category: "
              + ", ".join(f"{c} {by_cat[c]}/{tgt[c]}" for c in sorted(by_cat)) + f"; kinds {by_kind}")
        return by_cat, by_kind, ids

    by_cat_val, by_kind_val, donor_val_ids = census(donors_val, "val", per_cat_val)
    by_cat, by_kind, donor_ids = census(donors, "train", per_cat)
    assert not (donor_ids & donor_val_ids), "train/val donor files share cases"

    keep = train_ids | val_ids | donor_ids | donor_val_ids | extra_ids
    manifest = pl.filter_manifest(base, keep, forbidden, forbidden_sha1s)
    assert not any(c in manifest.columns for c in pl.GROUP_COLUMNS)
    assert set(manifest["serving_kind"]) <= set(pl.SERVING_KINDS), sorted(set(manifest["serving_kind"]))
    # every donor (train AND val) is a row of the shipped manifest (same bytes the env resolves), never a forbidden image
    donor_rows = manifest.set_index("panel_asset_id")
    for d in donors + donors_val:
        r = donor_rows.loc[d["panel_asset_id"]]
        assert str(r["crop_path"]) == d["crop_path"] and str(r["serving_kind"]) == d["serving_kind"], d
        assert str(r["src_sha1"]) not in forbidden_sha1s and str(r["crop_sha1"]) not in forbidden_sha1s, d
    missing_crops = [p for p in manifest["crop_path"] if not (a.panel_dir / p).is_file()]
    assert not missing_crops, f"{len(missing_crops)} manifest crops missing on disk: {missing_crops[:3]}"

    a.out_dir.mkdir(parents=True, exist_ok=True)
    out_manifest = a.out_dir / "panel_assets.parquet"
    out_donors = a.out_dir / a.donors_name
    out_donors_val = a.out_dir / a.donors_val_name
    manifest.to_parquet(out_manifest, index=False)
    pl.write_jsonl(out_donors, donors)
    pl.write_jsonl(out_donors_val, donors_val)

    # image files the run needs
    crops = sorted(set(manifest["crop_path"]))
    figures = []
    prof_by_id = {r["pmcid"]: r for r in prof_rows}
    for p in sorted(train_ids | val_ids | extra_ids):
        for im in pl.as_list(prof_by_id.get(p, {}).get("images")):
            lp = im.get("local_path") if isinstance(im, dict) else None
            if lp and (a.images_dir / lp).is_file():
                figures.append(lp)
    figures = sorted(set(figures))
    files = {"crops": [{"path": c, "md5": md5_file(a.panel_dir / c)} for c in crops],
             "figures": [{"path": f, "md5": md5_file(a.images_dir / f)} for f in figures]}
    pack = {
        "version": 2, "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seed": a.seed,
        "profiles": {"path": str(a.profiles), "sha256": pl.sha256_file(a.profiles)},
        "tiered": {"path": str(a.tiered), "sha256": pl.sha256_file(a.tiered)},
        "frozen_test": {"path": str(a.frozen_test), "sha256": pl.sha256_file(a.frozen_test),
                        "cases": len(pl.load_frozen_test(a.frozen_test))},
        "source_manifest": {"path": str(a.serving_manifest), "sha1": pl.sha1_file(a.serving_manifest),
                            "sha256": pl.sha256_file(a.serving_manifest), "rows": int(len(serving))},
        # serving rule v2 (plan section 9): everything serves, tagged by kind; victims/donors are
        # crop + SINGLE only; run_rl.sh refuses any PANEL_POLICY other than crops_only against a
        # pack that declares a serving_rule
        "serving_rule": {"composite_serving": True, "kinds": list(pl.SERVING_KINDS),
                         "victim_kinds": list(pl.VICTIM_KINDS),
                         "registry": {"path": str(a.registry), "sha1": pl.sha1_file(a.registry)},
                         "victim_deny": ({"path": str(a.victim_deny), "sha256": pl.sha256_file(a.victim_deny),
                                          "assets": len(v_denied)} if v_denied else None),
                         "source_rows_by_kind": rows_by_kind,
                         "forbidden_image_sha1s": len(forbidden_sha1s),
                         "pack_rows_by_kind": {k: int(v) for k, v in manifest["serving_kind"].value_counts().sort_index().items()}},
        "panel_assets": {"path": out_manifest.name, "sha256": pl.sha256_file(out_manifest),
                         "rows": int(len(manifest)), "cases": len(keep),
                         "columns": list(manifest.columns)},
        "donors": {"path": out_donors.name, "sha256": pl.sha256_file(out_donors), "n": len(donors), "source": donors_src,
                   "category_source": donor_source, "modality_census": mod_census,
                   "per_category": by_cat, "per_kind": by_kind, "cases": len(donor_ids),
                   "targets": {"main": a.donors_main, "other": a.donors_other}, "one_row_per_case": True,
                   "excluded_categories": excluded_cats,
                   "exclusions": ["test split", "bucket sft_used (kept SFT)", "val pool", "train pool", "extra pools",
                                  "composite plates (registry status != SINGLE)", "forbidden image sha1",
                                  "val donor cases (held out)"]
                                 + [f"category {c}" for c in excluded_cats]},
        # P8: held-out donors for VALIDATION envs (envs.py donor_list_val) -- case-disjoint from the
        # train donors, so a val swap image is never an image the policy trained on as a swap
        "donors_val": {"path": out_donors_val.name, "sha256": pl.sha256_file(out_donors_val), "n": len(donors_val),
                       "source": donors_val_src, "category_source": donor_source,
                       "per_category": by_cat_val, "per_kind": by_kind_val,
                       "cases": len(donor_val_ids), "one_row_per_case": True,
                       "targets": {"main": a.donors_val_main, "other": a.donors_val_other},
                       "excluded_categories": excluded_cats},
        "extra_pools": [{"path": str(ep), "sha256": pl.sha256_file(ep)} for ep in a.extra_pools],
        "schedules": [{"path": str(sp), "sha256": pl.sha256_file(sp)} for sp in a.schedules],
        "extra_cases": len(extra_ids),
        "pools": {"train": {"path": a.train.name, "sha256": pl.sha256_file(a.train), "rows": len(train), "cases": len(train_ids)},
                  "val": {"path": a.val.name, "sha256": pl.sha256_file(a.val), "rows": len(val), "cases": len(val_ids)}},
        "layout": {"crops_root": "Image", "figures_root": "RareArena_images"},
        "files": files,
        "counts": {"crops": len(crops), "figures": len(figures)},
    }
    (a.out_dir / "pack_manifest.json").write_text(json.dumps(pack, indent=1), encoding="utf-8")
    print(json.dumps({k: pack[k] for k in ("panel_assets", "donors", "donors_val", "pools", "counts")}, indent=1))

    if a.stage:
        for c in crops:
            dst = a.stage / "Image" / c
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(a.panel_dir / c, dst)
        for f in figures:
            dst = a.stage / "RareArena_images" / f
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(a.images_dir / f, dst)
        (a.stage / "data").mkdir(parents=True, exist_ok=True)
        for p in (out_manifest, out_donors, out_donors_val, a.out_dir / "pack_manifest.json", a.train, a.val):
            shutil.copy2(p, a.stage / "data" / p.name)
        shutil.copy2(out_manifest, a.stage / "Image" / "panel_assets.parquet")
        print(f"staged {len(crops)} crops + {len(figures)} figures -> {a.stage}")
    print(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
