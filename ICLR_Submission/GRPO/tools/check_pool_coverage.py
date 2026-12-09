"""Preflight: every image-bearing case of a task pool must be served by the run's
manifest -- the defect behind the 2026-08-27/28 runs (a stale package manifest
left 15 of 24 corrupt-kind smoke cases with zero image records).

    python tools/check_pool_coverage.py --pool data/tasks_train_v3.jsonl \\
        --panel-assets data/panel_assets.parquet [--panel-dir /workspace/mounts/Image] \\
        [--recount --profiles data/profiles.parquet --images-dir /workspace/mounts/RareArena_images]

Rules:
- a pool row with `records_expected > 0` (written by tools/build_rl_pool.py) whose
  case has no manifest row -> FATAL (exit 1);
- a pool without `records_expected` is FATAL unless `--allow-legacy` (then: report
  the uncovered cases and FATAL only when NO case of the pool is covered);
- `--panel-dir`: additionally FATAL when a manifest crop of a pool case is
  missing on disk (the box mount is incomplete);
- the manifest must carry no group columns (no stitched-composite serving) and a
  `serving_kind` column whose values are all in {crop, single_plate,
  composite_plate} (plan section 9) -- a manifest without the column is a
  pre-rule pack;
- `--recount` (needs --profiles, --images-dir, --panel-dir): recompute
  `records_expected` for every non-ook pool row under THIS manifest AND
  `victims_expected` under this manifest filtered to victim kinds (crop /
  single_plate), both through the same Config factory the env uses
  (pack_lib.records_expected), and FATAL on any row whose stored value differs
  -- case-level presence cannot see a (image_id, panel_id) or runtime-config
  drift. ook rows are skipped: the builder writes 0 for them without parsing.
  A non-ook row without `victims_expected` is a pre-section-9 pool row: FATAL
  unless --allow-legacy.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pack_lib as pl  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", type=Path, required=True, action="append",
                    help="task pool jsonl (repeatable: train + val)")
    ap.add_argument("--panel-assets", type=Path, required=True)
    ap.add_argument("--panel-dir", type=Path, default=None)
    ap.add_argument("--allow-legacy", action="store_true",
                    help="accept a pool without records_expected (pre-2026-08-29 pools) with the permissive rule")
    ap.add_argument("--recount", action="store_true", help="recompute records_expected per row (see docstring)")
    ap.add_argument("--profiles", type=Path, default=None)
    ap.add_argument("--images-dir", type=Path, default=None)
    a = ap.parse_args()
    import pandas as pd
    pa = pd.read_parquet(a.panel_assets)
    groups = [c for c in pl.GROUP_COLUMNS if c in pa.columns]
    if groups:
        print(f"FATAL manifest {a.panel_assets} carries group columns {groups}: composite serving is not allowed")
        return 1
    if "serving_kind" not in pa.columns:
        print(f"FATAL manifest {a.panel_assets} has no serving_kind column: not a single-panel pack (rebuild with tools/build_pack.py)")
        return 1
    kinds = {str(k): int(v) for k, v in pa["serving_kind"].value_counts().sort_index().items()}
    bad_kinds = sorted(set(kinds) - set(pl.SERVING_KINDS))
    if bad_kinds:
        print(f"FATAL manifest {a.panel_assets} carries serving_kind values outside {pl.SERVING_KINDS}: {bad_kinds}")
        return 1
    print(json.dumps({"manifest": str(a.panel_assets), "rows": int(len(pa)), "serving_kind": kinds}))
    by_case: dict[str, list[str]] = {}
    for iid, cp in zip(pa["image_id"], pa["crop_path"]):
        by_case.setdefault(pl.pmcid_of_image_id(iid), []).append(str(cp))
    cfg = cfg_v = prof_rows = None
    if a.recount:
        if not (a.profiles and a.images_dir and a.panel_dir):
            print("FATAL --recount needs --profiles, --images-dir and --panel-dir")
            return 1
        import sp_consult as m
        prof_rows = {r["pmcid"]: r for r in m.load_profiles(a.profiles)}
        cfg = pl.eligibility_config(a.profiles, Path(tempfile.mkdtemp(prefix="coverage_cfg_")),
                                    a.panel_assets, a.panel_dir, a.images_dir)
        # victims_expected: the same manifest cut to victim kinds (plan section 9)
        vdir = Path(tempfile.mkdtemp(prefix="coverage_victim_"))
        victim_manifest = vdir / "panel_assets_victim.parquet"
        pa[pa["serving_kind"].isin(pl.VICTIM_KINDS)].to_parquet(victim_manifest, index=False)
        cfg_v = pl.eligibility_config(a.profiles, vdir / "cfg_out", victim_manifest,
                                      a.panel_dir, a.images_dir)
    rc = 0
    recount_cache: dict[str, int] = {}
    victim_cache: dict[str, int] = {}
    for pool in a.pool:
        rows = pl.read_jsonl(pool)
        cases = sorted({r["pmcid"] for r in rows})
        has_field = all("records_expected" in r for r in rows)
        if not has_field and not a.allow_legacy:
            print(f"FATAL {pool}: rows without records_expected (legacy pool) -- rebuild it or pass --allow-legacy")
            rc = 1
            continue
        need = sorted({r["pmcid"] for r in rows if int(r.get("records_expected", 0) or 0) > 0})
        uncovered = [p for p in need if p not in by_case]
        covered = sum(1 for p in cases if p in by_case)
        missing_files = []
        if a.panel_dir is not None:
            for p in cases:
                for cp in by_case.get(p, []):
                    if not (a.panel_dir / cp).is_file():
                        missing_files.append(cp)
        mismatches = []
        victim_mismatches = []
        legacy_no_victims = 0
        if a.recount:
            for r in rows:
                if r.get("task_kind") == "ook":
                    continue
                p = r["pmcid"]
                if p not in recount_cache:
                    if p not in prof_rows:
                        mismatches.append((p, r.get("records_expected"), "not in profiles"))
                        continue
                    recount_cache[p] = pl.records_expected(prof_rows[p], cfg)
                    victim_cache[p] = pl.records_expected(prof_rows[p], cfg_v)
                if recount_cache[p] != int(r.get("records_expected", 0) or 0):
                    mismatches.append((p, r.get("records_expected"), recount_cache[p]))
                if "victims_expected" not in r:
                    legacy_no_victims += 1
                elif victim_cache[p] != int(r.get("victims_expected", 0) or 0):
                    victim_mismatches.append((p, r.get("victims_expected"), victim_cache[p]))
        print(json.dumps({"pool": str(pool), "rows": len(rows), "cases": len(cases), "covered_cases": covered,
                          "image_cases_required": len(need) if has_field else None,
                          "uncovered_required": len(uncovered), "missing_crop_files": len(missing_files),
                          "recount_rows": (sum(1 for r in rows if r.get("task_kind") != "ook") if a.recount else None),
                          "recount_mismatches": len(mismatches) if a.recount else None,
                          "victim_mismatches": len(victim_mismatches) if a.recount else None,
                          "rows_without_victims_expected": legacy_no_victims if a.recount else None}))
        if has_field and uncovered:
            print(f"FATAL {pool}: {len(uncovered)} image-bearing cases have no manifest row: {uncovered[:5]}")
            rc = 1
        if not has_field and covered == 0:
            print(f"FATAL {pool}: no case of this pool is served by the manifest")
            rc = 1
        if missing_files:
            print(f"FATAL {pool}: {len(missing_files)} crops missing under {a.panel_dir}: {missing_files[:3]}")
            rc = 1
        if mismatches:
            print(f"FATAL {pool}: {len(mismatches)} rows whose records_expected differs under this manifest "
                  f"(pmcid, stored, recount): {mismatches[:5]}")
            rc = 1
        if victim_mismatches:
            print(f"FATAL {pool}: {len(victim_mismatches)} rows whose victims_expected differs under this "
                  f"manifest's victim kinds (pmcid, stored, recount): {victim_mismatches[:5]}")
            rc = 1
        if legacy_no_victims and not a.allow_legacy:
            print(f"FATAL {pool}: {legacy_no_victims} non-ook rows carry no victims_expected "
                  f"(pre-section-9 pool) -- rebuild it or pass --allow-legacy")
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
