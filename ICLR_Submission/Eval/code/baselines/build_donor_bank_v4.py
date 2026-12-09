"""Build integrity-gate donor bank v4 = the v2 donors Amber kept + the v3
public-dataset donors.

Amber 2026-09-23, after reviewing all 199 v2-bank donors the test set serves
(`donor_audit_testset.html`, 34 pass / 165 reject): "只用没有拒绝的图，加上新搜
集的". So v4 carries:

  * the 34 v2 donors with verdict `pass` in donor_audit_<build>.csv;
  * every live v3 candidate (`integrity_gate_v3/candidates_v3.json`) EXCEPT
    `clinical_photo`, which EvidenceCorruptionEngine asserts out of any bank.

The 165 rejected ids are written into v4's veto.json so they cannot return, and
the v3 records get a synthetic `pmcid` (their image_id): the engine keys the
donor's self-exclusion and patient tag on `pmcid`, and a public-dataset image
has no PMC id.

Wiring rules added 2026-09-23 14:20 EDT (second session, after Amber's "apply
0.95 ... rerun all the test set"):

  * `gt_site` is CANONICAL (notation_gt.ANATOMY_FAMILY keys) and `gt_site_family`
    is derived from it: gate_engine_bridge recomputes the visible axes from
    `site_family(donor.gt_site)`, so a v3 site string the canoniser does not know
    would read as an anatomy move on every swap and starve the modality cells.
    Donors with no canonical site (NuInsSeg mouse tissue) are dropped.
  * `anatomy_ok` per donor: v3 from `swap_use == "modality+anatomy"` (GPT-5 names
    the right family, identifiable, confidence >= ANATOMY_CONF); v2 from
    `integrity_gate_v2/vlm_read_v2pass_anatomy_ok.json` (same read, same bar).
    The engine serves an `anatomy_ok: false` donor in MODALITY cells only.
  * bank-level `image_cells` = MODALITY_FAR / MODALITY_NEAR / ANATOMY_FAR: no
    ANATOMY_NEAR (adjacent families read as "too near" in the audit).

    python baselines/build_donor_bank_v4.py --audit-csv <exported csv> [--dry-run]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORR = HERE.parent.parent / "runs" / "baselines_v2bank" / "corruption"
V2 = CORR / "integrity_gate_v2"
V3 = CORR / "integrity_gate_v3"
V4 = CORR / "integrity_gate_v4"
for _p in (HERE.parent / "notation_probe", HERE.parent / "integrity_gate"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from notation_gt import ANATOMY_FAMILY, canon_site  # noqa: E402

IMAGE_CELLS_V4 = ["MODALITY_FAR", "MODALITY_NEAR", "ANATOMY_FAR"]
# v3 site strings the canoniser misreads or cannot place -> canonical site
SITE_CANON_V3 = {
    "Pelvis / hip": "Joints / extremities", "Forearm": "Bone / skeleton", "Lower leg": "Bone / skeleton",
    "Humerus / upper arm": "Bone / skeleton", "Extremity soft tissue (thigh / leg / arm)": "Skeletal muscle",
    "Thyroid / neck": "Neck / head-and-neck soft tissue", "Eye / retina": "Orbit / eye",
    "Abdomen / kidneys": "Kidney / urinary tract", "Colon / gastrointestinal tract": "Gastrointestinal tract",
}
OBSTETRIC = "Pelvis / female reproductive"        # every fetal / cervix ultrasound plane, and HC18


def canonical_site(rec: dict) -> str | None:
    site = rec.get("gt_site") or ""
    if rec.get("source_dataset") in ("fetal_planes", "hc18") or "(obstetric)" in site:
        return OBSTETRIC
    if site in ANATOMY_FAMILY:
        return site
    if site in SITE_CANON_V3:
        return SITE_CANON_V3[site]
    return canon_site(site)


def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-csv", required=True,
                    help="donor_audit_<build>.csv exported from the review packet")
    ap.add_argument("--out", default=str(V4))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    import csv
    verdict = {}
    with open(a.audit_csv, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            verdict[(r["pmcid"], r["file"])] = r["verdict"]
    if not verdict:
        raise SystemExit(f"{a.audit_csv}: no rows")

    v2 = read_json(V2 / "training_bank.json")
    v3 = read_json(V3 / "candidates_v3.json")
    v3_vetoed = {v["image_id"] for v in v3.get("vetoed", [])}
    v2_read = read_json(V2 / "vlm_read_v2pass_anatomy_ok.json")["images"]

    kept, rejected, unreviewed = [], [], []
    for rec in v2["images"]:
        key = (rec["pmcid"], os.path.basename(rec["local_path"]))
        v = verdict.get(key)
        (kept if v == "pass" else rejected if v == "reject" else unreviewed).append(rec)
    missing_read = [r["image_id"] for r in kept if r["image_id"] not in v2_read]
    if missing_read:
        raise SystemExit(f"{len(missing_read)} kept v2 donors have no GPT-5 read in vlm_read_v2pass_anatomy_ok.json: {missing_read[:4]}")
    for rec in kept:
        rd = v2_read[rec["image_id"]]
        rec.update(anatomy_ok=bool(rd["anatomy_ok"]), swap_use="modality+anatomy" if rd["anatomy_ok"] else "modality_only",
                   vlm_model=rd["vlm_model"], vlm_region=rd["vlm_region"], vlm_organ=rd["vlm_organ"], vlm_conf=rd["vlm_conf"])
    print(f"[v2] {len(v2['images'])} donors: kept {len(kept)} (anatomy_ok {sum(r['anatomy_ok'] for r in kept)}), "
          f"rejected {len(rejected)}, never served / not in the audit {len(unreviewed)}")

    photos, v3_ok, no_site, unread = [], [], [], []
    for rec in v3["images"]:
        if rec["image_id"] in v3_vetoed:
            continue
        if rec["gt_modality"] == "clinical_photo":
            photos.append(rec)
            continue
        site = canonical_site(rec)
        if site is None:
            no_site.append(rec)
            continue
        if rec.get("swap_use") not in ("modality+anatomy", "modality_only"):
            unread.append(rec)
            continue
        out = {"image_id": rec["image_id"],
               "pmcid": rec["image_id"],          # engine keys self-exclusion on pmcid
               "local_path": rec["local_path"],
               "caption": rec.get("attribution", ""),
               "test_name": rec.get("vlm_organ") or rec.get("gt_site", ""),
               "gt_modality": rec["gt_modality"], "gt_site": site,
               "gt_site_family": ANATOMY_FAMILY[site],
               "gt_site_source": rec["gt_site"],  # the dataset's own site label, before canonicalisation
               "gt_laterality": rec.get("gt_laterality", "not_stated"),
               "stratum": rec.get("stratum", "body_context"),
               "status": "approved",
               "anatomy_ok": rec["swap_use"] == "modality+anatomy", "swap_use": rec["swap_use"],
               "vlm_model": rec.get("vlm_model"), "vlm_region": rec.get("vlm_region"), "vlm_organ": rec.get("vlm_organ"),
               "vlm_conf": rec.get("vlm_conf"),
               "source_dataset": rec.get("source_dataset"),
               "source_id": rec.get("source_id"),
               "license": rec.get("license"), "attribution": rec.get("attribution"),
               "source_sha256": rec.get("sha256")}
        v3_ok.append(out)
    if unread:
        raise SystemExit(f"{len(unread)} v3 candidates carry no GPT-5 swap_use (rebuild v3 with the read merged): {[r['image_id'] for r in unread[:4]]}")
    print(f"[v3] candidates {len(v3['images'])} (the {len(v3_vetoed)} vetoes are already "
          f"out of the list): carried {len(v3_ok)} (anatomy_ok {sum(r['anatomy_ok'] for r in v3_ok)}), clinical_photo dropped {len(photos)} "
          f"(engine forbids them in a bank), no canonical site dropped {len(no_site)} "
          f"({dict(collections.Counter(r['source_dataset'] for r in no_site))})")

    images = []
    for rec in kept:
        r = dict(rec)
        r["origin"] = "v2"
        images.append(r)
    for rec in v3_ok:
        r = dict(rec)
        r["origin"] = "v3"
        images.append(r)

    ids = [r["image_id"] for r in images]
    dup = [k for k, n in collections.Counter(ids).items() if n > 1]
    if dup:
        raise SystemExit(f"duplicate image_id: {dup[:5]}")

    banned = sorted(set(read_json(V2 / "veto.json")["banned_image_ids"])
                    | {r["image_id"] for r in rejected}
                    | {r["image_id"] for r in photos}
                    | v3_vetoed)
    clash = set(ids) & set(banned)
    if clash:
        raise SystemExit(f"banned image in bank: {sorted(clash)[:5]}")

    print(f"[v4] {len(images)} donors "
          f"({sum(1 for r in images if r['origin'] == 'v2')} v2 + "
          f"{sum(1 for r in images if r['origin'] == 'v3')} v3), anatomy_ok {sum(r['anatomy_ok'] for r in images)}, "
          f"veto list {len(banned)}, image cells {IMAGE_CELLS_V4}")
    for k in ("gt_modality", "gt_site_family", "stratum"):
        print(f"     {k}: {dict(collections.Counter(r[k] for r in images).most_common())}")
    cells = collections.Counter((r["gt_modality"], r["gt_site_family"]) for r in images if r["anatomy_ok"])
    print("     anatomy donors per modality x family:", dict(sorted(cells.items())))

    if a.dry_run:
        return 0

    out = Path(a.out)
    (out / "donors").mkdir(parents=True, exist_ok=True)
    copied = 0
    for r in images:
        src = (V2 if r["origin"] == "v2" else V3) / r["local_path"]
        if not src.is_file():
            raise SystemExit(f"missing donor file: {src}")
        dst = out / "donors" / r["origin"] / Path(r["local_path"]).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.is_file() or sha256_file(dst) != sha256_file(src):
            shutil.copy2(src, dst)
            copied += 1
        r["local_path"] = f"donors/{r['origin']}/{dst.name}"
        r["sha256"] = sha256_file(dst)
    print(f"[v4] donor files copied: {copied} / {len(images)}")

    bank = {
        "frozen_at": None,
        "n": len(images),
        "review": (
            "v4 = the v2 donors Amber kept in the 2026-09-23 test-set donor audit "
            f"({len(kept)} of the 199 the test set serves) + the v3 public-dataset "
            f"donors ({len(v3_ok)}). The 165 v2 donors she rejected, the "
            f"{len(photos)} v3 clinical photographs (EvidenceCorruptionEngine asserts "
            "no clinical_photo in a bank) and the v3 vetoes are all in veto.json."),
        "sources": {
            "v2": {"bank": "integrity_gate_v2/training_bank.json",
                   "audit": os.path.basename(a.audit_csv), "kept": len(kept),
                   "rejected": len(rejected)},
            "v3": {"candidates": "integrity_gate_v3/candidates_v3.json",
                   "carried": len(v3_ok), "clinical_photo_dropped": len(photos),
                   "datasets": sorted({r["source_dataset"] for r in v3_ok if r.get("source_dataset")})}},
        "exclusion_rule": read_json(V2 / "training_bank.json")["exclusion_rule"],
        "pmcid_note": ("a v3 donor has no PMC id; its image_id doubles as pmcid so that "
                       "the engine's own-case exclusion and patient tag keep working"),
        "image_cells": IMAGE_CELLS_V4,
        "anatomy_ok_rule": ("anatomy_ok = GPT-5 (vlm_read_donors_v3.py) names the donor's site family from the image "
                            "alone, calls the anatomy identifiable and gives confidence >= 0.95 (Amber 2026-09-23 13:46 EDT); "
                            "an anatomy_ok=false donor is served in MODALITY cells only (evidence_corruption._image_donor)"),
        "site_note": "gt_site is canonical (notation_gt.ANATOMY_FAMILY); gt_site_source keeps the dataset's own label",
        "strata": dict(collections.Counter(r["stratum"] for r in images)),
        "donor_images": {"root": "donors/<origin>/<filename>", "n": len(images)},
        "images": images,
    }
    (out / "training_bank.json").write_text(
        json.dumps(bank, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "veto.json").write_text(json.dumps(
        {"banned_image_ids": banned,
         "__meta__": {"date": "2026-09-23",
                      "note": "v2 vetoes + the 165 donors rejected in the test-set donor "
                              "audit + v3 clinical photographs + v3 vetoes"}},
        ensure_ascii=False, indent=1), encoding="utf-8")
    shutil.copy2(V2 / "training_lab_bank.json", out / "training_lab_bank.json")
    print(f"[v4] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
