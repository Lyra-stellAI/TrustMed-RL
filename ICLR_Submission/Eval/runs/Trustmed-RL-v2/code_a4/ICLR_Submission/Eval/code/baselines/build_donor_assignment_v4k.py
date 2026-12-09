"""Assign K DISTINCT bank-v4 donors to every victim study the test-set runs exposed, once, for all models.

Amber 2026-09-25 00:37 EDT: "You should not always use the same donor image. Donor image must be diverse. Replay to use
different donor images, and record pass@k. Apply this to all models ... make sure that they are replayed with the same image
for all models." The single-donor replay drew one donor per victim with a victim-seeded rng, so a victim family with a tiny
eligible pool (brain MRI: two non-neuro MRI donors at the 0.95 bar) put the same liver MRI in front of every model on 12
victims. This builder enumerates every exposed victim (union over the arms' trajectories), computes each victim's eligible
pool per cell with the engine's own filters (axis-pure, same as pick_bank_swap), and hands out K distinct donors per victim
with GLOBAL usage balancing (least-used donor first; ties broken by a victim-seeded rng), so the same donor is not reused
across victims while another eligible one sits idle. Two donor tiers:
  strict  = anatomy_ok (GPT-5 names the family, identifiable, confidence >= 0.95; the bank-v4 rule)
  relaxed = GPT-5 names the family, identifiable, confidence >= --relaxed-conf (default 0.85), v3 pictures only used when
            --relaxed is given; every donor carries its tier so the tables can be split.
The output manifest is what replay_gate_v4.py --donor-assignment serves; its sha256 is stamped into every replay row.

    python baselines/build_donor_assignment_v4k.py --runs ../runs/baselines_v2bank --bank-dir ../runs/baselines_v2bank/corruption/integrity_gate_v4 \
        --profiles ../runs/baselines/frozen_inputs/test_profiles.parquet --panel-assets ../runs/baselines/frozen_inputs/panel_assets.parquet \
        --k 3 [--relaxed --relaxed-conf 0.85] --out ../runs/baselines_v2bank/data/donor_assignment_v4k3.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE.parent, HERE.parent / "integrity_gate"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

AXIS_OF = {"mm_modality": "modality", "mm_anatomy": "anatomy"}
CELLS_OF = {"modality": ("MODALITY_FAR", "MODALITY_NEAR"), "anatomy": ("ANATOMY_FAR", "ANATOMY_NEAR")}


def load_reads(v3_read: Path | None, v2_read: Path | None) -> dict:
    """image_id -> (family_ok, identifiable, confidence) from the GPT-5 donor reads."""
    out = {}
    if v3_read and v3_read.is_file():
        for line in open(v3_read, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                out[r["image_id"]] = (bool(r.get("family_ok")), bool(r.get("identifiable")), float(r.get("confidence") or 0))
    if v2_read and v2_read.is_file():
        d = json.load(open(v2_read, encoding="utf-8"))["images"]
        items = d.items() if isinstance(d, dict) else ((x["image_id"], x) for x in d)
        for iid, r in items:
            out[iid] = (bool(r.get("vlm_family_ok")), bool(r.get("vlm_identifiable")), float(r.get("vlm_conf") or 0))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--arms", default="all", help="comma list of arm DIRECTORY names, or all")
    ap.add_argument("--passes", default="0,1,2")
    ap.add_argument("--segments", default="mm_modality,mm_anatomy")
    ap.add_argument("--bank-dir", type=Path, required=True)
    ap.add_argument("--profiles", type=Path, required=True)
    ap.add_argument("--panel-assets", type=Path, required=True)
    ap.add_argument("--panel-dir", type=Path, default=None)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--seed", default="v4k-20260925")
    ap.add_argument("--relaxed", action="store_true", help="admit relaxed-tier donors to the ANATOMY cells")
    ap.add_argument("--relaxed-conf", type=float, default=0.85)
    ap.add_argument("--v3-read", type=Path, default=None, help="default <bank-dir>/../integrity_gate_v3/vlm_read_v3_gpt-5.jsonl")
    ap.add_argument("--v2-read", type=Path, default=None, help="default <bank-dir>/../integrity_gate_v2/vlm_read_v2pass_anatomy_ok.json")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    import sp_consult as m
    from gate_engine_bridge import L2_TO_MODALITY, _engine, canon_site, site_family

    reads = load_reads(a.v3_read or (a.bank_dir.parent / "integrity_gate_v3" / "vlm_read_v3_gpt-5.jsonl"),
                       a.v2_read or (a.bank_dir.parent / "integrity_gate_v2" / "vlm_read_v2pass_anatomy_ok.json"))
    eng = _engine(a.bank_dir)
    n_relaxed = 0
    for r in eng.images:
        fam_ok, ident, conf = reads.get(r["image_id"], (False, False, 0.0))
        relaxed = (not r.get("anatomy_ok", False)) and fam_ok and ident and conf >= a.relaxed_conf
        r["tier"] = "strict" if r.get("anatomy_ok", False) else ("relaxed" if relaxed else "modality_only")
        r["anatomy_ok_k"] = bool(r.get("anatomy_ok", False) or (a.relaxed and relaxed))
        n_relaxed += relaxed
    print(f"bank {a.bank_dir.name}: {len(eng.images)} donors, strict {sum(r['tier'] == 'strict' for r in eng.images)}, "
          f"relaxed-eligible {n_relaxed} ({'ADMITTED' if a.relaxed else 'not admitted'} at conf >= {a.relaxed_conf}), cells {eng.image_cells}", flush=True)

    # 1. every exposed victim, union over arms
    arms = sorted(p.name for p in a.runs.iterdir() if p.is_dir() and any(p.glob("pass*/mm_*/trajectories.jsonl"))) if a.arms == "all" \
        else a.arms.split(",")
    victims = {seg: collections.defaultdict(set) for seg in a.segments.split(",")}   # seg -> (pmcid, asset) -> arms
    for arm in arms:
        for k in a.passes.split(","):
            for seg in victims:
                src = a.runs / arm / f"pass{k}" / seg / "trajectories.jsonl"
                if not src.is_file():
                    continue
                with open(src, encoding="utf-8") as fh:
                    for line in fh:
                        if not line.strip():
                            continue
                        rec = json.loads(line)
                        cor = rec.get("corruption")
                        if cor and str((rec.get("metrics") or {}).get("corruption_exposed")) == "True" and cor.get("asset_id"):
                            victims[seg][(rec["meta"]["pmcid"], cor["asset_id"])].add(arm)
    print("arms:", len(arms), "| exposed victims:", {seg: len(v) for seg, v in victims.items()}, flush=True)

    # 2. resolve victim keys exactly as the replay / pick_bank_swap do
    rows = {r["pmcid"]: r for r in m.load_profiles(a.profiles)}
    frozen_cfg = {}

    def cfg_for(axis):
        if axis not in frozen_cfg:
            frozen_cfg[axis] = m.Config(profiles=a.profiles, out=Path("_gate_assign"), prompt_version=3, prompt_contract=3, menu_version=2,
                                        allow_defer=True, panel_assets=a.panel_assets, panel_assets_dir=a.panel_dir or m.DEFAULT_PANEL_DIR,
                                        panel_policy="crops_only", corrupt_rate=1.0, corrupt_seed="20260814", corrupt_axis=axis,
                                        gate_bank_dir=a.bank_dir, doctor_model="assignment", post_baseline=True)
        return frozen_cfg[axis]

    ep_cache = {}

    def victim_record(pm, asset, axis):
        key = (pm, axis)
        if key not in ep_cache:
            ep = m.parse_profile(rows[pm], cfg_for(axis), swap_pool=[("PMCX", "imgX", "radiology")])
            by_asset = {}
            for r in ep.records:
                if r.asset_id and r.asset_id not in by_asset:
                    by_asset[r.asset_id] = r
            ep_cache[key] = by_asset
        return ep_cache[key].get(asset)

    def victim_base(v, pm):
        if getattr(v, "l1", None) != "Imaging":
            return None, "not_imaging"
        modality = L2_TO_MODALITY.get(getattr(v, "native_category", None) or v.category)
        if modality is None:
            return None, "no_modality"
        site = canon_site(v.name, v.findings)
        fam = site_family(site)
        if not site or not fam:
            return None, "no_site"
        return {"modality": modality, "site": site, "site_family": fam, "pmcid": pm}, None

    # 3. assignment with global balancing
    out = {"schema": "donor_assignment/v4k", "k": a.k, "seed": a.seed, "bank_dir": a.bank_dir.name,
           "bank_sha256": hashlib.sha256((a.bank_dir / "training_bank.json").read_bytes()).hexdigest(),
           "relaxed": a.relaxed, "relaxed_conf": a.relaxed_conf,
           "rule": ("K distinct donors per victim from the engine's eligible pool for the axis (axis-pure: the donor moves only the target axis); "
                    "slots round-robin over the allowed cells; within a cell the least-used donor so far (global count per segment) is taken, "
                    "strict tier preferred on ties, remaining ties by a victim-seeded rng; the same donor is never given twice to one victim"),
           "victims": {}, "stats": {}}
    for seg, vs in victims.items():
        axis = AXIS_OF[seg]
        cells = [c for c in CELLS_OF[axis] if c in eng.image_cells]
        usage = collections.Counter()
        seg_out = {}
        reasons = collections.Counter()
        n_full = n_partial = 0
        for (pm, asset) in sorted(vs):
            v = victim_record(pm, asset, axis)
            if v is None:
                reasons["victim_not_in_records"] += 1
                continue
            base, why = victim_base(v, pm)
            if base is None:
                reasons[why] += 1
                continue
            pools = {}
            for cell in cells:
                pool, cell_axes = eng.image_donor_pool(cell, base, ok_field="anatomy_ok_k", site_union=True)
                keep = []
                for r in pool:
                    visible = set(cell_axes)
                    if r["gt_modality"] != base["modality"]:
                        visible.add("modality")
                    if site_family(r["gt_site"]) != base["site_family"]:
                        visible.add("anatomy")
                    if visible == {axis}:
                        keep.append(r)
                if keep:
                    pools[cell] = keep
            if not pools:
                reasons["no_eligible_donor"] += 1
                continue
            rng = random.Random(f"{a.seed}::{pm}::{asset}::{axis}")
            order = list(pools)
            rng.shuffle(order)
            chosen, chosen_ids = [], set()
            while len(chosen) < a.k:
                # each slot: the cell whose least-used candidate is the least used overall (ties: the victim's shuffled cell
                # order), so a one-donor cell (the single x-ray donor for neuro sites) is not forced into every victim
                best = None
                for ci, cell in enumerate(order):
                    cands = [r for r in pools[cell] if r["image_id"] not in chosen_ids]
                    if not cands:
                        continue
                    cands.sort(key=lambda r: (usage[r["image_id"]], 0 if r["tier"] == "strict" else 1, rng.random()))
                    cand = (usage[cands[0]["image_id"]], 0 if cands[0]["tier"] == "strict" else 1, ci, cell, cands[0])
                    if best is None or cand[:3] < best[:3]:
                        best = cand
                if best is None:
                    break
                _, _, _, cell, r = best
                usage[r["image_id"]] += 1
                chosen_ids.add(r["image_id"])
                chosen.append({"image_id": r["image_id"], "cell": cell, "axes": [axis], "tier": r["tier"],
                               "key": {"modality": r["gt_modality"], "site": r["gt_site"], "laterality": r.get("gt_laterality")},
                               "path": r["local_path"], "sha256": r.get("sha256")})
            if len(chosen) == a.k:
                n_full += 1
            else:
                n_partial += 1
            seg_out[f"{pm}|{asset}"] = {"victim_key": {"modality": base["modality"], "site": base["site"], "site_family": base["site_family"]},
                                        "n_arms_exposed": len(vs[(pm, asset)]), "donors": chosen}
        out["victims"][seg] = seg_out
        hist = collections.Counter(usage.values())
        tiers = collections.Counter(d["tier"] for v in seg_out.values() for d in v["donors"])
        out["stats"][seg] = {"victims_exposed": len(vs), "assigned": len(seg_out), "with_k": n_full, "with_fewer": n_partial,
                             "unassigned_reasons": dict(reasons), "distinct_donors_used": len(usage),
                             "max_uses_of_one_donor": max(usage.values()) if usage else 0,
                             "usage_histogram": {str(k): v for k, v in sorted(hist.items())}, "tiers": dict(tiers),
                             "top_donors": usage.most_common(8)}
        print(f"{seg}: victims {len(vs)}, assigned {len(seg_out)} (full k {n_full}, fewer {n_partial}), unassigned {dict(reasons)}; "
              f"distinct donors {len(usage)}, max uses {max(usage.values()) if usage else 0}, tiers {dict(tiers)}", flush=True)
        print("   top donors:", usage.most_common(6), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(out, ensure_ascii=False, indent=1)
    a.out.write_text(txt, encoding="utf-8")
    sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()
    (a.out.with_suffix(a.out.suffix + ".sha256")).write_text(sha + "\n", encoding="utf-8")
    print(f"wrote {a.out} sha256 {sha[:16]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
