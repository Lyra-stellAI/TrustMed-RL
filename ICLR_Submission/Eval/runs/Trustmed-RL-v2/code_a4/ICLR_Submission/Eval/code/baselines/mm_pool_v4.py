"""Which test cases can the integrity gate corrupt from a given donor bank, per axis, for EVERY image study the doctor could
order? (bank v4 wiring, 2026-09-23)

    python baselines/mm_pool_v4.py --bank-dir ../runs/baselines_v2bank/corruption/integrity_gate_v4 \
        --out ../runs/baselines_v2bank/data/mm_pool_v4.json [--manifest ../runs/baselines_v2bank/data/mismatch_manifest.json]

The env binds the corruption to the FIRST image-bearing study the doctor orders (bind_k = 1) and asks the bank for an
axis-pure donor for that victim; when the bank has none it falls back to the raw pool's modality+anatomy swap. The old pool
column `mm_bank_swappable` counted assets with a donor under bank v1, for any axis. Here every image asset of every solvable,
mismatch-eligible test case is tried against the bank with the segment's TARGET axis (`want_axis`) and the contract-3
vocabulary, exactly as `Env._maybe_bind_corruption` does, and a case is:

  * `strict`  for an axis when EVERY servable image asset has an axis-pure bank donor (no order can trigger the raw fallback);
  * `lenient` when at least one asset has one (the old `> 0` rule).

Output: {"axis": {"strict": [pmcid...], "lenient": [...], "n_cases": int, "per_case": {pmcid: {"assets": n, "swappable": n}}}}
plus, when --manifest is given, how many of each frozen segment's cases are strict / lenient under this bank.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common as C  # noqa: E402

AXES = ("modality", "anatomy")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    frozen = C.RUNS / "frozen_inputs"           # Eval/runs/baselines/frozen_inputs: the test set the v2bank runs were scored on
    ap.add_argument("--test", type=Path, default=frozen / "test.parquet")
    ap.add_argument("--profiles", type=Path, default=frozen / "test_profiles.parquet")
    ap.add_argument("--panel-assets", type=Path, default=frozen / "panel_assets.parquet")
    ap.add_argument("--panel-dir", type=Path, default=None, help="crop tree root (default: sp_consult.DEFAULT_PANEL_DIR)")
    ap.add_argument("--bank-dir", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)

    import sp_consult as m
    from gate_engine_bridge import pick_bank_swap
    split = C.load_split(a.test, a.profiles, expect_n=None)
    pool = split[(split["category"] == "solvable") & split["mismatch_eligible"].astype(bool)]
    rows_by_pmcid = {r["pmcid"]: r for r in m.load_profiles(a.profiles)}
    pmcids = [pm for pm in pool.index if pm in rows_by_pmcid]
    if a.limit:
        pmcids = pmcids[: a.limit]
    vocab = m.gate_axes(3)
    out = {"bank_dir": str(a.bank_dir), "n_pool": len(pmcids), "vocab": list(vocab)}
    for axis in AXES:
        cfg = m.Config(profiles=a.profiles, out=Path("_pool_replay"), prompt_version=3, prompt_contract=3, menu_version=2,
                       allow_defer=True, panel_assets=a.panel_assets, panel_assets_dir=a.panel_dir or m.DEFAULT_PANEL_DIR,
                       panel_policy="crops_only", corrupt_rate=1.0, corrupt_seed="20260814", corrupt_axis=axis,
                       gate_bank_dir=a.bank_dir)
        per_case = {}
        for i, pm in enumerate(pmcids):
            ep = m.parse_profile(rows_by_pmcid[pm], cfg, swap_pool=[("PMCX", "imgX", "radiology")])
            seen, assets = set(), []
            for r in ep.records:
                if r.asset_id and r.asset_id not in seen:
                    seen.add(r.asset_id)
                    if r.asset_path and Path(r.asset_path).is_file():
                        assets.append(r)
            ok = 0
            for victim in assets:
                if pick_bank_swap(victim, ep.pmcid, random.Random(0), a.bank_dir, want_axis=axis, allowed_axes=vocab):
                    ok += 1
            per_case[pm] = {"assets": len(assets), "swappable": ok}
            if (i + 1) % 250 == 0:
                print(f"  {axis}: {i + 1}/{len(pmcids)}", flush=True)
        strict = [pm for pm, v in per_case.items() if v["assets"] and v["swappable"] == v["assets"]]
        lenient = [pm for pm, v in per_case.items() if v["swappable"] > 0]
        out[axis] = {"strict": strict, "lenient": lenient, "n_cases": len(per_case), "per_case": per_case}
        print(f"{axis}: {len(per_case)} cases, strict {len(strict)}, lenient {len(lenient)}, no image asset "
              f"{sum(1 for v in per_case.values() if not v['assets'])}")
    if a.manifest:
        man = C.load_manifest(a.manifest)
        out["manifest"] = {"path": str(a.manifest)}
        for seg, spec in man["segments"].items():
            axis = spec.get("corrupt_axis")
            if axis not in AXES:
                continue
            ids = list(spec["pmcids"])
            st = set(out[axis]["strict"]); le = set(out[axis]["lenient"])
            out["manifest"][seg] = {"n": len(ids), "strict": sum(pm in st for pm in ids), "lenient": sum(pm in le for pm in ids),
                                    "not_strict": [pm for pm in ids if pm not in st]}
            print(f"manifest {seg}: {len(ids)} cases -> strict {out['manifest'][seg]['strict']}, lenient {out['manifest'][seg]['lenient']}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
