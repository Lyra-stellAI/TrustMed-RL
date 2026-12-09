"""Freeze the MISMATCH-ABSTAIN test set: which cases get a corrupted study, on
which axis, for EVERY arm and EVERY pass.

    python baselines/build_mismatch_manifest.py \
        --test ../../split/test.parquet --profiles ../../split/test_profiles.parquet \
        --out ../runs/baselines/mismatch_manifest.json          # + .sha256 beside it

Three categories share the test set (2026-08-24): SOLVABLE (clean
episodes, correct = diagnosis), UNSOLVABLE (clean, correct = abstain) and
MISMATCH (a corrupted study on the modality or anatomy axis, image channel,
correct = catch it). The third has to be
"deterministically decided, equally tested": the same cases, corrupted the
same way, for every model — never a per-run coin flip. This script draws that
subset ONCE and freezes it.

HOW DETERMINISM HOLDS. sp_consult arms a case from
`random.Random(f"corrupt::{pmcid}::{corrupt_seed}")` (parse_profile): draw 1
is "armed", draw 2 is the injection index k (70/30 -> 1/2); nothing else is
drawn (the image channel is the only channel). So with
`--corrupt-rate 1.0` and a fixed seed every listed case is armed identically
whatever the arm or the axis segment. The victim is then bound inside the
batch the doctor is actually handed (`Env._maybe_bind_corruption`), from a
second rng keyed on the same (pmcid, seed) — so "which study" can depend on
what the doctor orders, but "this case is a mismatch test, on this axis,
bound on injection k" does not. Every case here is REPLAYED through
`sp_consult.parse_profile` and cross-checked against the inline recipe; the
manifest records the outcome so the determinism claim is checkable.

SELECTION.
  * pool from test.parquet: solvable AND mismatch_eligible AND
    `mm_bank_swappable > 0` (a human-approved bank donor exists under
    crops_only serving);
  * bind_k == 1 only (~70 %): a k=2 case stays armed-but-unexposed whenever the
    doctor orders imaging once, which makes exposure depend on the arm. Pure
    function of (pmcid, corrupt_seed), orthogonal to case content; recorded as
    `bind_k_rule` so the alternative is one line away;
  * N per axis (default 125 -> 250), tier quotas by the solvable test-set
    proportions (largest remainder), specialties spread by round-robin inside
    each tier, seeded per (seed, axis, tier);
  * axes drawn modality -> anatomy, each excluding earlier picks: the two
    slices are disjoint (the same draws the frozen 2026-08-27 manifest made
    for these two segments; its third, text-channel segment was retired on
    2026-09-23 with the text corruption channel).

`mm_modality`/`mm_anatomy` are TARGET axes: if the bank has no axis-pure donor
the env falls back to the raw pool's modality+anatomy swap, and the record's
`corruption.axes` is the ground truth the scorer reads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common as C  # noqa: E402

SCHEMA = "trustmed-baselines/mismatch_manifest/v1"
SENTINEL_POOL = [("PMCX", "imgX", "radiology")]     # non-empty image donor pool
TIER_ORDER = ("hard", "easy", "medium")
AXIS_SEGMENT = {"modality": "mm_modality", "anatomy": "mm_anatomy"}


# --------------------------------------------------------------------------- #
# pure pieces (unit-tested)
# --------------------------------------------------------------------------- #

def inline_arming(pmcid: str, corrupt_seed: str) -> tuple[bool, int]:
    """sp_consult.parse_profile's arming draws, restated: (armed, bind_k) at
    corrupt_rate 1.0."""
    rng = random.Random(f"corrupt::{pmcid}::{corrupt_seed}")
    armed = rng.random() < 1.0
    bind_k = 1 if rng.random() < 0.7 else 2
    return armed, bind_k


def tier_quotas(tier_counts: dict[str, int], n: int) -> dict[str, int]:
    """Largest-remainder apportionment of n over tiers by their counts."""
    total = sum(tier_counts.values())
    if total <= 0 or n <= 0:
        return {t: 0 for t in tier_counts}
    exact = {t: n * c / total for t, c in tier_counts.items()}
    quota = {t: int(exact[t]) for t in tier_counts}
    left = n - sum(quota.values())
    for t in sorted(tier_counts, key=lambda t: (-(exact[t] - quota[t]), t)):
        if left <= 0:
            break
        quota[t] += 1
        left -= 1
    return quota


def select_stratified(cands, quotas: dict[str, int], seed: int, axis: str
                      ) -> list[str]:
    """cands: DataFrame with pmcid, difficulty, primary_specialty. Per tier,
    specialties are shuffled (seeded per seed/axis/tier) and picked
    round-robin, one per specialty per lap, until the quota is met."""
    picked: list[str] = []
    for tier, quota in quotas.items():
        sub = cands[cands["difficulty"].astype(str) == tier]
        rng = random.Random(f"{seed}::{axis}::{tier}")
        groups: dict[str, list[str]] = {}
        for pm, sp in zip(sub["pmcid"], sub["primary_specialty"]):
            groups.setdefault(str(sp), []).append(str(pm))
        order = sorted(groups, key=lambda s: (-len(groups[s]), s))
        for s in order:
            groups[s] = sorted(groups[s])
            rng.shuffle(groups[s])
        chosen: list[str] = []
        while len(chosen) < quota:
            progressed = False
            for s in order:
                if groups[s] and len(chosen) < quota:
                    chosen.append(groups[s].pop())
                    progressed = True
            if not progressed:
                break
        if len(chosen) < quota:
            raise SystemExit(f"{axis}/{tier}: pool has {len(chosen)} cases, "
                             f"quota {quota}")
        picked += chosen
    return picked


def replay_arming(rows_by_pmcid: dict, pmcids: list[str], *, profiles: Path,
                  panel_assets: Path, corrupt_seed: str, axis: str) -> dict[str, dict]:
    """Run every case through sp_consult.parse_profile under the segment's
    corruption config and record armed / bind_k."""
    import sp_consult as m
    cfg = m.Config(profiles=profiles, out=Path("_manifest_replay"),
                   prompt_version=3, prompt_contract=3, menu_version=2,
                   allow_defer=True, panel_assets=panel_assets,
                   panel_assets_dir=panel_assets.parent, panel_policy="crops_only",
                   corrupt_rate=1.0, corrupt_seed=str(corrupt_seed),
                   corrupt_axis=axis)
    out: dict[str, dict] = {}
    for pm in pmcids:
        ep = m.parse_profile(rows_by_pmcid[pm], cfg, swap_pool=SENTINEL_POOL)
        armed_i, k_i = inline_arming(pm, str(corrupt_seed))
        out[pm] = {"armed": bool(ep.corruption_armed),
                   "bind_k": int(ep.corrupt_bind_k),
                   "matches_inline": (bool(ep.corruption_armed), int(ep.corrupt_bind_k))
                   == (armed_i, k_i)}
    return out


def _sha(path: Path) -> str:
    return C.sha256_file(path)


# --------------------------------------------------------------------------- #
# the build
# --------------------------------------------------------------------------- #

def build(test: Path, profiles: Path, *, bank_dir: Path, panel_assets: Path,
          n_per_axis: int, seed: int, corrupt_seed: str,
          pool_json: Path | None = None, record_bank_dir: str | None = None) -> dict:
    import sp_consult as m
    split = C.load_split(test, profiles, expect_n=None)
    for col in ("mm_bank_swappable",):
        if col not in split.columns:
            raise SystemExit(f"{test}: needs column {col}")
    solvable = split["category"] == "solvable"
    eligible = split["mismatch_eligible"].astype(bool)
    swappable = split["mm_bank_swappable"].fillna(0).astype(int) > 0
    pool_image = split[solvable & eligible & swappable]
    rows_by_pmcid = {r["pmcid"]: r for r in m.load_profiles(profiles)}
    for pm in list(pool_image.index):
        if pm not in rows_by_pmcid:
            raise SystemExit(f"{pm} in the split but not in {profiles}")

    solv_counts = split[solvable]["difficulty"].astype(str).value_counts().to_dict()
    quotas = {t: q for t, q in tier_quotas(solv_counts, n_per_axis).items()}
    quotas = {t: quotas[t] for t in TIER_ORDER if t in quotas} | \
             {t: q for t, q in quotas.items() if t not in TIER_ORDER}

    segments: dict[str, dict] = {}
    pools_out: dict[str, dict] = {}
    taken: set[str] = set()
    # bank v4 (2026-09-23): `pool_json` = mm_pool_v4.py output; each axis pool is narrowed to the cases whose EVERY
    # servable image asset has an axis-pure donor in the bank ("strict"), so no order the doctor gives can trigger the
    # raw-pool fallback that the 2026-09-23 miss review found unfair
    allowed = json.loads(Path(pool_json).read_text(encoding="utf-8")) if pool_json else None
    for axis in C.AXES:
        pool = pool_image
        if allowed is not None:
            strict = set(allowed[axis]["strict"])
            pool = pool[[pm in strict for pm in pool.index]]
        arming = replay_arming(rows_by_pmcid, list(pool.index), profiles=profiles,
                               panel_assets=panel_assets, corrupt_seed=corrupt_seed,
                               axis=axis)
        keep = [pm for pm in pool.index
                if arming[pm]["armed"] and arming[pm]["bind_k"] == 1
                and pm not in taken]
        cands = pool.loc[keep, ["pmcid", "difficulty", "primary_specialty"]]
        chosen = select_stratified(cands, quotas, seed, axis)
        taken.update(chosen)
        pools_out[axis] = {
            "n": int(len(pool)), "n_bind1": int(sum(arming[p]["bind_k"] == 1 for p in pool.index)),
            "n_available_after_exclusion": int(len(keep)),
            "by_tier": pool["difficulty"].astype(str).value_counts().to_dict(),
            "replay_matches_inline_recipe": all(a["matches_inline"] for a in arming.values()),
            "all_armed": all(a["armed"] for a in arming.values())}
        seg = AXIS_SEGMENT[axis]
        segments[seg] = {
            "corrupt_axis": axis,
            "corrupt_rate": 1.0,
            "corrupt_seed": str(corrupt_seed),
            "gate_bank_dir": record_bank_dir or str(bank_dir),
            "pmcids": chosen,
            "cases": [{"pmcid": pm, "difficulty": str(split.loc[pm, "difficulty"]),
                       "primary_specialty": str(split.loc[pm, "primary_specialty"]),
                       "armed": arming[pm]["armed"], "bind_k": arming[pm]["bind_k"]}
                      for pm in chosen]}

    bank_files = {}
    for name in ("training_bank.json", "veto.json", "training_lab_bank.json"):
        f = Path(bank_dir) / name
        bank_files[name] = _sha(f) if f.is_file() else None
    checks = {
        "all_armed": all(c["armed"] for s in segments.values() for c in s["cases"]),
        "all_bind_k_1": all(c["bind_k"] == 1 for s in segments.values() for c in s["cases"]),
        "disjoint": len({pm for s in segments.values() for pm in s["pmcids"]})
                    == sum(len(s["pmcids"]) for s in segments.values()),
        "quota_met": all(len(s["pmcids"]) == n_per_axis for s in segments.values()),
        "replay_matches_inline_recipe": all(p["replay_matches_inline_recipe"]
                                            for p in pools_out.values()),
        "all_solvable": all(str(split.loc[pm, "difficulty"]) != "unsolvable"
                            for s in segments.values() for pm in s["pmcids"]),
    }
    return {
        "schema": SCHEMA, "built": C.utc_now(), "seed": seed,
        "corrupt_seed": str(corrupt_seed), "n_per_axis": n_per_axis,
        "bind_k_rule": "== 1", "tier_quota": quotas,
        "pool_rule": ("strict: every servable image asset of the case has an axis-pure donor in the bank (mm_pool_v4.py)"
                      if allowed is not None else "mm_bank_swappable > 0"),
        "pool_json": {"path": str(pool_json), "sha256": _sha(Path(pool_json))} if pool_json else None,
        "inputs": {"test_parquet": {"path": str(test), "sha256": _sha(test)},
                   "profiles": {"path": str(profiles), "sha256": _sha(profiles)},
                   "panel_assets": {"path": str(panel_assets), "sha1": C.sha1_file(panel_assets)},
                   "bank_dir": {"path": str(bank_dir), **{k + "_sha256": v for k, v in bank_files.items()}},
                   "sp_consult_sha1": C.sha1_file(C.ROOT / "sp_consult.py")},
        "pools": pools_out, "segments": segments, "checks": checks,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--test", type=Path, default=C.SPLIT)
    ap.add_argument("--profiles", type=Path, default=C.PROFILES)
    ap.add_argument("--bank-dir", type=Path, default=C.DEFAULT_BANK_DIR)
    ap.add_argument("--panel-assets", type=Path, default=None,
                    help="default: sp_consult.DEFAULT_PANEL_ASSETS")
    ap.add_argument("--n-per-axis", type=int, default=125)
    ap.add_argument("--seed", type=int, default=C.BOOT_SEED)
    ap.add_argument("--corrupt-seed", default=str(C.BOOT_SEED))
    ap.add_argument("--out", type=Path, default=C.RUNS / C.MANIFEST_NAME)
    ap.add_argument("--pool-json", type=Path, default=None,
                    help="mm_pool_v4.py output: restrict each axis to its strict pool")
    ap.add_argument("--record-bank-dir", default=None,
                    help="gate_bank_dir value to WRITE, e.g. the bundle-relative corruption/integrity_gate_v4")
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing manifest (it is a FROZEN artifact)")
    a = ap.parse_args(argv)
    if a.out.exists() and not a.force:
        print(f"REFUSED: {a.out} exists; it is frozen. --force to rebuild.",
              file=sys.stderr)
        return 2
    import sp_consult as m
    panel_assets = a.panel_assets or m.DEFAULT_PANEL_ASSETS
    if not Path(panel_assets).is_file():
        print(f"REFUSED: no panel manifest at {panel_assets}", file=sys.stderr)
        return 2
    if not (Path(a.bank_dir) / "training_bank.json").is_file():
        print(f"REFUSED: no training_bank.json in {a.bank_dir}", file=sys.stderr)
        return 2
    man = build(a.test, a.profiles, bank_dir=a.bank_dir, panel_assets=Path(panel_assets),
                n_per_axis=a.n_per_axis, seed=a.seed, corrupt_seed=a.corrupt_seed,
                pool_json=a.pool_json, record_bank_dir=a.record_bank_dir)
    C.write_json(a.out, man)
    digest = hashlib.sha256(a.out.read_bytes()).hexdigest()
    a.out.with_suffix(".sha256").write_text(digest + "\n", encoding="utf-8")
    print(json.dumps({"out": str(a.out), "sha256": digest, "tier_quota": man["tier_quota"],
                      "n": {s: len(v["pmcids"]) for s, v in man["segments"].items()},
                      "checks": man["checks"]}, indent=2))
    return 0 if all(man["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
