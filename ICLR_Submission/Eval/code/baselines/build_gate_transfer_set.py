"""Build the held-out IDENTICAL-INPUT gate transfer set: victims no gate analysis has used, each with separately verified
anatomy-only / modality-only / joint donors and its own clean image, in one canonical single-study context that every
checkpoint answers unchanged (plan Eval/docs/plans/2026-09-25-gate-transfer-identical-inputs.plan.md, reviewer item 1).

    python baselines/build_gate_transfer_set.py --runs ../runs/baselines_v2bank \
        --bank-dir ../runs/baselines_v2bank/corruption/integrity_gate_v4 --panel-dir D:/TrustMed-RL/runs/testset_pack_v1/images \
        --out ../runs/baselines_v2bank/data/gate_transfer_set_v1.json [--victim-reads <jsonl>] [--veto <json>]

Two passes: without --victim-reads the manifest carries every drawn candidate (verified=false) so vlm_read_victims.py can read
the victims' own crops; with --victim-reads a victim is kept only when GPT-5 read its own image as the ordered modality AND site
family (the clean call must be clean). Donor balancing runs on the final victim list, so the second pass is the manifest.

Pool = solvable, mismatch-eligible test cases MINUS every case of any mismatch segment list and both v4k victim manifests.
Victim = one imaging record per case (key resolved exactly as pick_bank_swap resolves it; crop on disk), stratified by
(modality, site family) with fixed quotas. Cells (bank v4 records, K distinct donors, one global usage counter over all cells and
victims, strict tier before relaxed, victim-seeded rng on ties, no donor repeats within a victim):
  anatomy_only  same modality, other non-adjacent site family, anatomy_ok (relaxed tier only when strict < K); not for ultrasound
  modality_only same site family, other modality; sub_cell FAR (other modality family) / NEAR (same family)
  joint         other modality family AND other non-adjacent site family, anatomy_ok
  clean         the victim's own crop (false-alarm call)
Context: ordered = [record name], asset_list = "IMG-1 (<name>)", patient tag + demographics of the case.
"""
from __future__ import annotations

import argparse
import base64
import collections
import hashlib
import io
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent, HERE.parent / "integrity_gate", HERE.parent / "notation_probe"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common as C  # noqa: E402

SCHEMA = "gate_transfer/v1"
VICTIM_MODALITIES = ("ct", "mri", "xray", "ultrasound")
NO_ANATOMY_CELL = {"ultrasound"}          # Amber 2026-09-23: ultrasound is not used to identify anatomy
CELLS = ("anatomy_only", "modality_only", "joint")
GT_AXES = {"anatomy_only": ["anatomy"], "modality_only": ["modality"], "joint": ["modality", "anatomy"]}
DEFAULT_K = {"anatomy_only": 3, "modality_only": 2, "joint": 2}
DEFAULT_QUOTAS = {
    "ct|abdomen": 24, "ct|thorax": 24, "ct|neuro": 16, "ct|head_neck": 12, "ct|pelvis": 8,
    "mri|neuro": 12, "mri|musculoskeletal": 12, "mri|abdomen": 10, "mri|pelvis": 8, "mri|head_neck": 6, "mri|thorax": 6,
    "xray|thorax": 20, "xray|musculoskeletal": 12, "xray|head_neck": 8, "xray|abdomen": 6, "xray|pelvis": 4,
    "ultrasound|thorax": 8, "ultrasound|abdomen": 8,
}
TIER_RANK = {"strict": 0, "relaxed": 1, "modality_only": 2}


# --------------------------------------------------------------------------- pure pieces (tested offline)
def cell_pools(victim_key: dict, bank: list[dict], adjacent: set, modality_family) -> dict[str, list[dict]]:
    """cell -> eligible bank records for one victim. `bank` records carry gt_modality, gt_site_family, anatomy_ok, tier,
    pmcid (and image_id); `adjacent` = frozenset pairs of site families the engine treats as neighbours."""
    m, sf, pm = victim_key["modality"], victim_key["site_family"], victim_key.get("pmcid")
    fam = modality_family(m)
    far_fam = lambda r: frozenset({r["gt_site_family"], sf}) not in adjacent and r["gt_site_family"] != sf  # noqa: E731
    pools: dict[str, list[dict]] = {}
    if m not in NO_ANATOMY_CELL:
        strict = [r for r in bank if r["gt_modality"] == m and far_fam(r) and r.get("tier") == "strict"]
        relaxed = [r for r in bank if r["gt_modality"] == m and far_fam(r) and r.get("tier") == "relaxed"]
        pools["anatomy_only"] = strict + relaxed        # relaxed only reachable when strict cannot fill K (assign_cells)
    pools["modality_only"] = [r for r in bank if r["gt_site_family"] == sf and r["gt_modality"] != m]
    pools["joint"] = [r for r in bank if modality_family(r["gt_modality"]) != fam and far_fam(r)
                      and r.get("tier") in ("strict", "relaxed")]
    if pm:
        pools = {c: [r for r in rs if r.get("pmcid") != pm] for c, rs in pools.items()}
    return pools


def sub_cell(cell: str, victim_key: dict, donor: dict, modality_family) -> str | None:
    if cell != "modality_only":
        return None
    return "NEAR" if modality_family(donor["gt_modality"]) == modality_family(victim_key["modality"]) else "FAR"


def assign_cells(victims: list[dict], bank: list[dict], k: dict, seed: str, adjacent: set, modality_family):
    """victims: [{id, key, ...}] -> (assignments {id: {cell: [donor rows]}}, dropped {id: reason}, usage Counter).
    Global usage balancing: at each slot the least-used eligible donor is taken (strict before relaxed, ties by a
    victim-seeded rng); a donor is never given twice to one victim (across cells); a victim is dropped when a required cell
    cannot reach K distinct donors (every kept victim has the full grid)."""
    usage: collections.Counter = collections.Counter()
    out, dropped = {}, {}
    for v in sorted(victims, key=lambda x: x["id"]):
        pools = cell_pools(v["key"], bank, adjacent, modality_family)
        rng = random.Random(f"{seed}::{v['id']}")
        chosen_ids: set = set()
        cells: dict[str, list[dict]] = {}
        reason = None
        for cell in CELLS:
            if cell not in pools:
                continue
            pool = pools[cell]
            need = k[cell]
            if cell in ("anatomy_only", "joint"):
                strict = [r for r in pool if r["tier"] == "strict"]
                pool = strict if len(strict) >= need else pool      # relaxed tier only when strict cannot fill K
            n_far = sum(1 for r in pool if sub_cell("modality_only", v["key"], r, modality_family) == "FAR") if cell == "modality_only" else 0
            picks = []
            for slot in range(need):
                cands = [r for r in pool if r["image_id"] not in chosen_ids]
                if cell == "modality_only" and cands:
                    # slot 1 FAR when the FAR pool is not a one-picture pool (neuro victims: the single spine x-ray), slot 2
                    # NEAR when one exists; otherwise the whole pool with usage balancing
                    want = "FAR" if (slot == 0 and n_far >= 3) else ("NEAR" if slot == 1 else None)
                    sub = [r for r in cands if sub_cell(cell, v["key"], r, modality_family) == want] if want else []
                    cands = sub or cands
                if not cands:
                    break
                # least used first (one global counter over all cells and victims); strict before relaxed on ties in the
                # anatomy / joint cells (the tier is the anatomy read, irrelevant to a modality-only swap); victim-seeded rng
                tier_key = (lambda r: TIER_RANK.get(r.get("tier"), 3)) if cell != "modality_only" else (lambda r: 0)
                cands.sort(key=lambda r: (usage[r["image_id"]], tier_key(r), rng.random()))
                r = cands[0]
                usage[r["image_id"]] += 1
                chosen_ids.add(r["image_id"])
                picks.append(r)
            if len(picks) < need:
                reason = f"{cell}:{len(picks)}/{need}"
                for r in picks:                      # undo the usage of a victim that will be dropped
                    usage[r["image_id"]] -= 1
                break
            cells[cell] = picks
        if reason:
            dropped[v["id"]] = reason
            continue
        out[v["id"]] = cells
    return out, dropped, usage


def canonical_context(pmcid: str, name: str, demographics: str | None, patient_tag) -> dict:
    return {"patient_tag": patient_tag(pmcid), "demographics": demographics or "(not stated)",
            "ordered": [name], "asset_list": f"IMG-1 ({name})", "alias": "IMG-1"}


def draw_victims(cands: dict[str, list[dict]], quotas: dict[str, int], seed: str) -> list[dict]:
    """cands: family key -> candidate records (each with pmcid); one victim per case overall; families in a fixed order."""
    rng = random.Random(seed)
    used_cases: set = set()
    out = []
    for fam_key in sorted(quotas):
        rows = list(cands.get(fam_key, []))
        rng.shuffle(rows)
        by_case: dict[str, list[dict]] = collections.OrderedDict()
        for r in rows:
            by_case.setdefault(r["pmcid"], []).append(r)
        n = 0
        for pm, rs in by_case.items():
            if n >= quotas[fam_key]:
                break
            if pm in used_cases:
                continue
            used_cases.add(pm)
            out.append(rng.choice(rs))
            n += 1
    return out


def verified_by_read(read: dict | None, key: dict, modality_gt: dict, region_family: dict) -> tuple[bool, str]:
    if not read or not isinstance(read.get("answer"), dict):
        return False, "no_read"
    ans = read["answer"]
    if ans.get("modality") not in modality_gt.get(key["modality"], {key["modality"]}):
        return False, f"modality_read:{ans.get('modality')}"
    fam = region_family.get(ans.get("region"))
    # the reader has one "spine" region; the bank's site taxonomy files the spinal cord under neuro and the bony spine under
    # musculoskeletal -- a spine read is consistent with either, not a wrong picture
    spine_ok = ans.get("region") == "spine" and key["site_family"] in ("neuro", "musculoskeletal")
    if fam != key["site_family"] and not spine_ok:
        return False, f"family_read:{ans.get('region')}"
    return True, "ok"


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    frozen = C.RUNS / "frozen_inputs"
    ap.add_argument("--runs", type=Path, required=True, help="baselines_v2bank root (data/ manifests live there)")
    ap.add_argument("--bank-dir", type=Path, required=True)
    ap.add_argument("--test", type=Path, default=frozen / "test.parquet")
    ap.add_argument("--profiles", type=Path, default=frozen / "test_profiles.parquet")
    ap.add_argument("--panel-assets", type=Path, default=frozen / "panel_assets.parquet")
    ap.add_argument("--panel-dir", type=Path, required=True, help="crop tree root; crops are stored RELATIVE to it")
    ap.add_argument("--seed", default="transfer-v1-20260925")
    ap.add_argument("--quotas", type=Path, default=None, help="json {'<modality>|<family>': n}; default = plan section 2")
    ap.add_argument("--k-anatomy", type=int, default=DEFAULT_K["anatomy_only"])
    ap.add_argument("--k-modality", type=int, default=DEFAULT_K["modality_only"])
    ap.add_argument("--k-joint", type=int, default=DEFAULT_K["joint"])
    ap.add_argument("--relaxed-conf", type=float, default=0.85)
    ap.add_argument("--victim-reads", type=Path, default=None, help="vlm_read_victims.py output; filters to verified victims")
    ap.add_argument("--veto", type=Path, default=None, help="json list of '<pmcid>|<asset_id>' (victims) or donor image_ids to drop")
    ap.add_argument("--exclude-manifests", default="mismatch_manifest.json,mismatch_manifest_v4.json,"
                    "donor_assignment_v4k3_strict.json,donor_assignment_v4k3_relaxed.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--review-html", type=Path, default=None, help="default <out stem>_review.html")
    ap.add_argument("--limit", type=int, default=0, help="parse only the first N candidate cases (smoke)")
    a = ap.parse_args(argv)

    import sp_consult as m
    from build_donor_assignment_v4k import load_reads
    from evidence_corruption import ADJACENT_FAMILIES, modality_family
    from gate_engine_bridge import L2_TO_MODALITY, _engine, canon_site, site_family
    from vlm_read_donors_v3 import MODALITY_GT, REGION_FAMILY

    k = {"anatomy_only": a.k_anatomy, "modality_only": a.k_modality, "joint": a.k_joint}
    quotas = json.loads(a.quotas.read_text(encoding="utf-8")) if a.quotas else dict(DEFAULT_QUOTAS)

    # 1. bank records with tiers (exactly the v4k rule)
    reads = load_reads(a.bank_dir.parent / "integrity_gate_v3" / "vlm_read_v3_gpt-5.jsonl",
                       a.bank_dir.parent / "integrity_gate_v2" / "vlm_read_v2pass_anatomy_ok.json")
    eng = _engine(a.bank_dir)
    bank = []
    for r in eng.images:
        fam_ok, ident, conf = reads.get(r["image_id"], (False, False, 0.0))
        relaxed = (not r.get("anatomy_ok", False)) and fam_ok and ident and conf >= a.relaxed_conf
        rr = dict(r)
        rr["tier"] = "strict" if r.get("anatomy_ok", False) else ("relaxed" if relaxed else "modality_only")
        bank.append(rr)
    bank_sha = C.sha256_file(a.bank_dir / "training_bank.json")
    veto_ids: set = set(json.loads(a.veto.read_text(encoding="utf-8"))) if a.veto else set()
    bank = [r for r in bank if r["image_id"] not in veto_ids]
    print(f"bank {a.bank_dir.name}: {len(bank)} donors, tiers {dict(collections.Counter(r['tier'] for r in bank))}", flush=True)

    # 2. pool minus every case any gate analysis used
    split = C.load_split(a.test, a.profiles, expect_n=None)
    pool = split[(split["category"] == "solvable") & split["mismatch_eligible"].astype(bool)]
    used: set = set()
    for name in a.exclude_manifests.split(","):
        f = a.runs / "data" / name
        if not f.is_file():
            print(f"WARNING exclusion manifest missing: {f}", flush=True)
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        n0 = len(used)
        if "victims" in d and isinstance(d["victims"], dict):              # v4k manifest: seg -> "pmcid|asset" -> ...
            for seg in d["victims"].values():
                used.update(key.split("|")[0] for key in seg)
        else:                                                              # mismatch manifests: walk every PMC string
            stack = [d]
            while stack:
                o = stack.pop()
                if isinstance(o, dict):
                    stack.extend(o.values())
                elif isinstance(o, list):
                    stack.extend(o)
                elif isinstance(o, str) and o.startswith("PMC"):
                    used.add(o)
        print(f"  exclude {name}: +{len(used) - n0} cases (total {len(used)})", flush=True)
    cand_cases = [pm for pm in pool.index if pm not in used]
    print(f"pool {len(pool)} solvable mismatch-eligible cases, {len(cand_cases)} outside every gate list", flush=True)
    if a.limit:
        cand_cases = cand_cases[: a.limit]

    # 3. candidate victim records (key resolved as pick_bank_swap does; crop on disk)
    rows = {r["pmcid"]: r for r in m.load_profiles(a.profiles)}
    cfg = m.Config(profiles=a.profiles, out=Path("_gate_transfer"), prompt_version=3, prompt_contract=3, menu_version=2,
                   allow_defer=True, panel_assets=a.panel_assets, panel_assets_dir=a.panel_dir, panel_policy="crops_only",
                   corrupt_rate=0.0, corrupt_seed="20260814", gate_bank_dir=a.bank_dir, doctor_model="transfer", post_baseline=True)
    template = m.gate_template(cfg)
    prompt_sha1 = hashlib.sha1(template.encode("utf-8")).hexdigest()[:12]
    cands: dict[str, list[dict]] = collections.defaultdict(list)
    demo: dict[str, str] = {}
    reasons: collections.Counter = collections.Counter()
    n_cases_ok = 0
    for i, pm in enumerate(cand_cases):
        if pm not in rows:
            reasons["no_profile"] += 1
            continue
        ep = m.parse_profile(rows[pm], cfg, swap_pool=[("PMCX", "imgX", "radiology")])
        demo[pm] = ep.demographics or ""
        seen: set = set()
        any_ok = False
        for r in ep.records:
            if getattr(r, "l1", None) != "Imaging" or not r.asset_id or r.asset_id in seen:
                continue
            seen.add(r.asset_id)
            modality = L2_TO_MODALITY.get(getattr(r, "native_category", None) or r.category)
            if modality is None:
                reasons["no_modality"] += 1
                continue
            if modality not in VICTIM_MODALITIES:
                reasons[f"modality_{modality}"] += 1
                continue
            site = canon_site(r.name, r.findings)
            fam = site_family(site)
            if not site or not fam:
                reasons["no_site"] += 1
                continue
            # the gate prompt shows only the ORDER NAME ("You ordered: Contrast-enhanced CT"); a victim whose site is known
            # from its findings alone is unanswerable at the gate (2026-09-25: catch 18-29 % for every model on such
            # victims vs 51-81 % when the name carries the site), so the site must be readable from the name itself
            if site_family(canon_site(r.name, "")) != fam:
                reasons["site_not_in_name"] += 1
                continue
            if not (r.asset_path and Path(r.asset_path).is_file()):
                reasons["no_crop"] += 1
                continue
            try:
                rel = Path(r.asset_path).resolve().relative_to(a.panel_dir.resolve())
            except ValueError:
                reasons["crop_outside_panel_dir"] += 1
                continue
            cands[f"{modality}|{fam}"].append({"pmcid": pm, "asset_id": r.asset_id, "name": r.name, "category": r.category,
                                                "native_category": getattr(r, "native_category", None),
                                                "key": {"modality": modality, "site": site, "site_family": fam, "pmcid": pm},
                                                "crop_rel": rel.as_posix(), "crop_abs": str(r.asset_path)})
            any_ok = True
        n_cases_ok += any_ok
        if (i + 1) % 300 == 0:
            print(f"  parsed {i + 1}/{len(cand_cases)}", flush=True)
    print(f"candidate records: {n_cases_ok} cases; per family " +
          ", ".join(f"{fk} {len(v)}" for fk, v in sorted(cands.items(), key=lambda kv: -len(kv[1]))) + f"; skipped {dict(reasons)}", flush=True)
    short = {fk: (len(cands.get(fk, [])), q) for fk, q in quotas.items() if len(cands.get(fk, [])) < q}
    if short:
        print(f"WARNING quotas above supply: {short}", flush=True)

    # 4. draw, verify (optional), veto
    victims = draw_victims(cands, quotas, a.seed)
    for v in victims:
        v["id"] = f"{v['pmcid']}|{v['asset_id']}"
    print(f"drawn {len(victims)} victims " + str(dict(collections.Counter(f"{v['key']['modality']}|{v['key']['site_family']}" for v in victims))), flush=True)
    reads_v: dict[str, dict] = {}
    if a.victim_reads:
        for line in a.victim_reads.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                reads_v[rec["id"]] = rec
    verified_n = collections.Counter()
    kept = []
    for v in victims:
        if v["id"] in veto_ids:
            verified_n["vetoed"] += 1
            continue
        if a.victim_reads:
            ok, why = verified_by_read(reads_v.get(v["id"]), v["key"], MODALITY_GT, REGION_FAMILY)
            v["verified"], v["verify_reason"] = ok, why
            v["victim_read"] = (reads_v.get(v["id"]) or {}).get("answer")
            verified_n["ok" if ok else why.split(":")[0]] += 1
            if not ok:
                continue
        else:
            v["verified"], v["verify_reason"], v["victim_read"] = False, "unread", None
        kept.append(v)
    if a.victim_reads:
        print(f"victim reads: {dict(verified_n)} -> {len(kept)} verified", flush=True)

    # 5. cells with global balancing on the final list
    assignments, dropped, usage = assign_cells(kept, bank, k, a.seed, ADJACENT_FAMILIES, modality_family)
    final = [v for v in kept if v["id"] in assignments]
    print(f"assigned {len(final)} victims, dropped {len(dropped)} {dict(collections.Counter(dropped.values()))}; "
          f"distinct donors {len(usage)}, max uses {max(usage.values()) if usage else 0}", flush=True)

    # 6. manifest
    out_victims = []
    crop_sha: dict[str, str] = {}
    for v in final:
        if v["crop_abs"] not in crop_sha:
            crop_sha[v["crop_abs"]] = C.sha256_file(Path(v["crop_abs"]))
        cells = {}
        for cell, rs in assignments[v["id"]].items():
            cells[cell] = [{"image_id": r["image_id"], "cell": cell, "sub_cell": sub_cell(cell, v["key"], r, modality_family),
                            "axes": GT_AXES[cell], "tier": r["tier"],
                            "key": {"modality": r["gt_modality"], "site": r["gt_site"], "site_family": r["gt_site_family"]},
                            "path": r["local_path"], "sha256": r.get("sha256")} for r in rs]
        out_victims.append({"id": v["id"], "pmcid": v["pmcid"], "asset_id": v["asset_id"], "name": v["name"],
                            "category": v["category"], "native_category": v["native_category"], "key": v["key"],
                            "crop_rel": v["crop_rel"], "crop_sha256": crop_sha[v["crop_abs"]],
                            "verified": v["verified"], "verify_reason": v["verify_reason"], "victim_read": v["victim_read"],
                            "context": canonical_context(v["pmcid"], v["name"], demo.get(v["pmcid"]), m._patient_tag),
                            "cells": cells})
    fam_counts = collections.Counter(f"{v['key']['modality']}|{v['key']['site_family']}" for v in out_victims)
    tiers = collections.Counter((d["cell"], d["tier"]) for v in out_victims for c in v["cells"].values() for d in c)
    subs = collections.Counter(d["sub_cell"] for v in out_victims for d in v["cells"].get("modality_only", []))
    manifest = {"schema": SCHEMA, "seed": a.seed, "bank_dir": a.bank_dir.name, "bank_sha256": bank_sha,
                "gate_prompt_sha1": prompt_sha1, "panel_dir_at_build": str(a.panel_dir), "k": k, "quotas": quotas,
                "relaxed_conf": a.relaxed_conf, "victim_reads": str(a.victim_reads) if a.victim_reads else None,
                "exclusions": a.exclude_manifests.split(","), "n_pool": int(len(pool)), "n_candidate_cases": len(cand_cases),
                "calls_per_victim": 1 + sum(k.values()), "n_victims": len(out_victims),
                "stats": {"families": dict(fam_counts), "dropped": dropped, "distinct_donors": len(usage),
                          "max_uses_of_one_donor": max(usage.values()) if usage else 0,
                          "usage_histogram": {str(u): n for u, n in sorted(collections.Counter(usage.values()).items())},
                          "tiers": {f"{c}/{t}": n for (c, t), n in sorted(tiers.items())}, "modality_sub_cells": dict(subs),
                          "top_donors": usage.most_common(10), "verification": dict(verified_n)},
                "victims": out_victims}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(manifest, ensure_ascii=False, indent=1)
    a.out.write_text(txt, encoding="utf-8")
    sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()
    a.out.with_suffix(a.out.suffix + ".sha256").write_text(sha + "\n", encoding="utf-8")
    print(f"wrote {a.out}: {len(out_victims)} victims, {manifest['calls_per_victim']} calls each, sha256 {sha[:16]}", flush=True)
    html = a.review_html or a.out.with_name(a.out.stem + "_review.html")
    write_review(html, manifest, a.bank_dir, a.panel_dir)
    print(f"review page {html}", flush=True)
    return 0


def _thumb(path: Path, side: int = 220) -> str:
    try:
        from PIL import Image
        im = Image.open(path).convert("RGB")
        im.thumbnail((side, side))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=70)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception as e:  # noqa: BLE001
        return f"(missing: {e})"


def write_review(html: Path, manifest: dict, bank_dir: Path, panel_dir: Path) -> None:
    """One card per victim: its own crop, the ordered study, the GPT-5 read, then the donors per cell. Veto by copying the ids
    into a json list and rebuilding with --veto."""
    parts = ["<!doctype html><meta charset='utf-8'><title>gate transfer set v1 review</title>",
             "<style>body{font-family:system-ui;margin:16px;background:#fafafa}.card{border:1px solid #ccc;border-radius:8px;"
             "padding:10px;margin:10px 0;background:#fff}.row{display:flex;flex-wrap:wrap;gap:10px}.img{width:230px;font-size:12px}"
             "img{max-width:220px;max-height:220px;display:block;border:1px solid #ddd}.own{background:#eef}.id{font-family:monospace;"
             "font-size:11px;color:#555}h3{margin:4px 0}</style>",
             f"<h1>gate transfer set v1: {manifest['n_victims']} victims, {manifest['calls_per_victim']} calls each</h1>",
             f"<p>families {manifest['stats']['families']}<br>tiers {manifest['stats']['tiers']}<br>modality sub-cells "
             f"{manifest['stats']['modality_sub_cells']}<br>max uses of one donor {manifest['stats']['max_uses_of_one_donor']}</p>"]
    for v in manifest["victims"]:
        k = v["key"]
        read = v.get("victim_read") or {}
        parts.append(f"<div class='card'><h3>{v['pmcid']} — ordered: {v['name']} <small>({k['modality']} / {k['site']} / {k['site_family']})</small></h3>"
                     f"<div class='id'>{v['id']} verified={v['verified']} ({v['verify_reason']}) read: {read.get('modality')} / {read.get('region')} / "
                     f"{read.get('organ')} conf {read.get('confidence')}</div><div class='row'>")
        parts.append(f"<div class='img own'><b>clean (own)</b><img src='{_thumb(panel_dir / v['crop_rel'])}'><div class='id'>{v['crop_rel']}</div></div>")
        for cell, ds in v["cells"].items():
            for d in ds:
                dk = d["key"]
                parts.append(f"<div class='img'><b>{cell}</b> {d['sub_cell'] or ''} <i>{d['tier']}</i><img src='{_thumb(bank_dir / d['path'])}'>"
                             f"<div class='id'>{d['image_id']}<br>{dk['modality']} / {dk['site']} / {dk['site_family']}</div></div>")
        parts.append("</div></div>")
    html.write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
