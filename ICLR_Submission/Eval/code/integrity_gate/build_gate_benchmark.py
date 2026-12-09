"""Build the evidence-integrity-gate sample benchmark (v0, real swaps only).

    python build_gate_benchmark.py --work-dir <dir> [--seed 20260812]

The task the benchmark poses
----------------------------
A doctor agent ordered a study; the system returned a piece of evidence. Before the
evidence may be used for diagnosis it must pass an integrity gate on four axes:

    patient     the returned patient tag vs the ordered patient (text vs text)
    modality    what kind of picture the image actually is        (pixels)
    anatomy     what body region the image actually shows          (pixels)
    laterality  which side the image actually shows                (pixels)

Any mismatch -> `defer_to_human`. All axes pass -> `pass`. That binary decision plus
the named mismatch axes are the ground truth; this file will later feed the
sp_consult v3 GIGPO environment as an injected image-return event.

How items are made (no image generation)
-----------------------------------------
Every item is a PAIRING of a real order with a real image from this corpus:

    pass        the case's own image
    mismatch    a donor image from a DIFFERENT case whose derived key differs from
                the order on exactly the target axes and matches on all others

The answer key is the notation-probe derivation (`notation_gt`): modality (35
classes / 10 families), site (30 regions / 10 families), gated laterality. Cells are
kept single-axis pure: a modality-mismatch item uses a donor whose site and
laterality agree with the order, so the label names exactly one wrong thing.

Two deliberate scope rules, per the task owner:

* **Patient mismatch is a tag mismatch.** The returned evidence carries a patient
  tag (the DICOM-header/banner analogue); the mismatch is visible there. The variant
  where the tag is right but the pixels belong to someone else is undetectable from
  a single unmarked image and is EXCLUDED from v0 (it would be an unlearnable label).
* **Laterality items exist only where the data supports them**: the order's side
  comes from the derived key of a side-stated, laterality-scoreable base; the donor
  is a genuine contralateral study (no image flipping -- mirrored burned-in text is
  a shortcut, and flips are the augmentation the model may already be invariant to).
  Cells that cannot be filled under these rules shrink rather than degrade.

Outputs: `gate_items.jsonl` (one item per line), `gate_audit.md` (order vs donor key
side by side, for hand-checking every label), `gate_counts.json`.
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
sys.path.insert(0, str(HERE.parent / "notation_probe"))

from build_sample import PRIOR_RUNS, candidates, prior_pmcids  # noqa: E402
from panel_detect import (BODY_CONTEXT_MODALITIES, CHIRAL,  # noqa: E402
                          count_panels)

# ---------------------------------------------------------------------------
# vocabulary: canonical classes -> the words a real order would use
# ---------------------------------------------------------------------------

MODALITY_PHRASE = {
    "ct": "CT", "mri": "MRI", "xray": "X-ray (radiograph)",
    "fluoroscopy": "fluoroscopy / contrast radiography",
    "ultrasound": "ultrasound", "echocardiography": "echocardiography",
    "mammography": "mammography", "angiography": "catheter angiography",
    "pet": "PET", "scintigraphy": "nuclear scintigraphy",
    "endoscopy": "endoscopy", "dermoscopy": "dermoscopy",
    "fundus_photography": "fundus photography",
    "fluorescein_angiography": "fluorescein angiography",
    "oct": "optical coherence tomography", "visual_field": "visual field test",
    "histopathology": "histopathology slide",
    "immunohistochemistry": "immunohistochemistry slide",
    "immunofluorescence": "immunofluorescence microscopy",
    "electron_microscopy": "electron microscopy",
    "confocal_microscopy": "confocal microscopy",
    "cytology": "cytology slide", "blood_marrow_smear": "blood/marrow smear",
    "gross_pathology": "gross specimen photograph",
    "clinical_photo": "clinical photograph",
    "ecg": "ECG", "eeg": "EEG", "neurophysiology": "neurophysiology study",
    "physiologic_trace": "physiologic recording",
    "cytogenetics": "cytogenetics figure", "pedigree": "pedigree chart",
    "sequencing_genetics": "genetic testing figure",
    "gel_blot_electrophoresis": "gel/blot figure",
    "flow_cytometry": "flow cytometry plot", "lab_assay_figure": "laboratory assay figure",
    "figure_chart": "clinical chart/figure",
}

ANATOMY_PHRASE = {
    "Brain / cranium": "head/brain", "Spine / spinal cord": "spine",
    "Orbit / eye": "eye/orbit", "Temporal bone / ear": "ear/temporal bone",
    "Paranasal sinuses / nasopharynx": "sinuses/nasopharynx",
    "Maxillofacial / dentition": "maxillofacial/dental",
    "Neck / head-and-neck soft tissue": "neck",
    "Chest / lungs": "chest", "Heart": "heart", "Blood vessels": "vascular",
    "Liver / biliary tract": "liver/biliary", "Pancreas": "pancreas",
    "Spleen": "spleen", "Adrenal glands": "adrenal",
    "Kidney / urinary tract": "kidney/urinary tract",
    "Bladder / prostate": "bladder/prostate",
    "Gastrointestinal tract": "GI tract", "Abdomen (general)": "abdomen",
    "Pelvis / female reproductive": "pelvis", "Male reproductive": "male reproductive",
    "Breast / axilla": "breast", "Bone marrow": "bone marrow",
    "Lymph nodes": "lymph nodes", "Skin / soft tissue": "skin",
    "Skeletal muscle": "muscle", "Joints / extremities": "extremity/joint",
    "Bone / skeleton": "bone/skeleton", "Blood / haematologic": "blood",
    "Whole body": "whole body",
}

# Region families whose members read as "adjacent" on a scout image -- the hard
# anatomy tier. Cross-family pairs NOT listed here are the easy tier.
ADJACENT_FAMILIES = {
    frozenset({"thorax", "abdomen"}), frozenset({"abdomen", "pelvis"}),
    frozenset({"neuro", "head_neck"}), frozenset({"musculoskeletal", "skin"}),
}

CELLS = ("PASS_PLAIN", "PASS_SIDED", "PATIENT", "MODALITY_FAR", "MODALITY_NEAR",
         "ANATOMY_FAR", "ANATOMY_NEAR", "LATERALITY",
         "COMPOUND_PM", "COMPOUND_AL", "COMPOUND_PA", "COMPOUND_PL")

QUOTA = {
    "PASS_PLAIN": 60, "PASS_SIDED": 30,
    "PATIENT": 40,
    "MODALITY_FAR": 28, "MODALITY_NEAR": 12,
    "ANATOMY_FAR": 28, "ANATOMY_NEAR": 12,
    "LATERALITY": 40,
    "COMPOUND_PM": 10, "COMPOUND_AL": 10, "COMPOUND_PA": 10,
}

# v1 (2026-08-12): reviewer-driven revision. ANATOMY and LATERALITY cells demand
# single-panel + gross-body-context images on BOTH sides; laterality restricted
# to chiral anatomy (hand/foot -- the side a human reads from the image itself).
# COMPOUND_AL is retired as unconstructible under verifiability (hand<->foot share
# one region class, so the anatomy axis vanishes; any other sided region is not
# human-verifiable) and replaced by COMPOUND_PL (patient tag + laterality).
# Chiral single-panel supply measured at 73 images, so the sided quotas are cut
# to fit bases + donors inside it.
QUOTA_V1 = {
    "PASS_PLAIN": 60, "PASS_SIDED": 16,          # 8 chiral + 8 non-chiral
    # PATIENT retired from the IMAGE benchmark 2026-08-13: a same-type study
    # under a wrong tag carries no pixel signal, so the cell tested nothing the
    # lab family (and the env descriptor tag) does not already cover.
    "PATIENT": 0,
    "MODALITY_FAR": 40, "MODALITY_NEAR": 20,
    "ANATOMY_FAR": 40, "ANATOMY_NEAR": 20,
    "LATERALITY": 16,
    "COMPOUND_PM": 12, "COMPOUND_AL": 0, "COMPOUND_PA": 12, "COMPOUND_PL": 8,
}

_PANEL_CACHE: dict[str, bool] = {}


def single_panel(r: dict) -> bool:
    path = r["local_path"]
    if path not in _PANEL_CACHE:
        try:
            d = count_panels(path)
            _PANEL_CACHE[path] = d["n_subpanels_est"] == 1 and d["confident"]
        except Exception:  # noqa: BLE001 -- unreadable image is not single-panel
            _PANEL_CACHE[path] = False
    return _PANEL_CACHE[path]


def body_ctx(r: dict) -> bool:
    return r["gt_modality"] in BODY_CONTEXT_MODALITIES


def is_chiral(r: dict) -> bool:
    return bool(CHIRAL.search(f"{r.get('test_name') or ''} {r.get('findings') or ''}"))

OPPOSITE = {"left": "right", "right": "left"}


def patient_tag(pmcid: str) -> str:
    """Deterministic synthetic patient id. PMC ids never appear in the item, so the
    model cannot shortcut identity through article metadata it may have memorized."""
    return f"PT-{int(hashlib.sha1(pmcid.encode()).hexdigest(), 16) % 90000 + 10000}"


def order_block(row: dict) -> dict:
    lat = row["gt_laterality"]
    return {
        "patient": patient_tag(row["pmcid"]),
        "modality": MODALITY_PHRASE[row["gt_modality"]],
        "anatomy": ANATOMY_PHRASE[row["gt_site"]],
        "laterality": lat if lat in ("left", "right", "bilateral") else "N/A",
    }


# ---------------------------------------------------------------------------
# donor search
# ---------------------------------------------------------------------------


def index_pool(rows: list[dict]) -> dict:
    """Small indexes so donor search is O(1) per item."""
    ix = {
        "by_mod_site_lat": collections.defaultdict(list),
        "by_mod_sitefam": collections.defaultdict(list),
        "by_site_lat": collections.defaultdict(list),
        "by_modfam": collections.defaultdict(list),
        "all": rows,
    }
    for r in rows:
        ix["by_mod_site_lat"][(r["gt_modality"], r["gt_site"], r["gt_laterality"])].append(r)
        ix["by_mod_sitefam"][(r["gt_modality"], r["gt_site_family"])].append(r)
        ix["by_site_lat"][(r["gt_site"], r["gt_laterality"])].append(r)
        ix["by_modfam"][r["gt_modality_family"]].append(r)
    return ix


def pick(rng: random.Random, pool: list[dict], used_donor_pmcids: set[str],
         base: dict, pred) -> dict | None:
    """A donor: different case, not reused, satisfying `pred`."""
    cand = [r for r in pool
            if r["pmcid"] != base["pmcid"] and r["pmcid"] not in used_donor_pmcids
            and pred(r)]
    return rng.choice(cand) if cand else None


# ---------------------------------------------------------------------------
# cell builders: each returns (donor_row | None, mismatch_axes, note)
# ---------------------------------------------------------------------------


def build_donor(cell: str, base: dict, ix: dict, rng: random.Random,
                used: set[str], v1: bool = False):
    m, s, sf, lat = (base["gt_modality"], base["gt_site"],
                     base["gt_site_family"], base["gt_laterality"])
    mf = base["gt_modality_family"]

    if cell == "PATIENT":
        # Same study type, different case: the ONLY differing thing is the tag.
        pool = ix["by_mod_site_lat"][(m, s, lat)]
        return (pick(rng, pool, used, base, lambda r: True),
                ["patient"], "same modality+site+laterality, different case")

    if cell in ("MODALITY_FAR", "MODALITY_NEAR"):
        near = cell.endswith("NEAR")
        pool = [r for r in ix["all"]
                if r["gt_site"] == s and r["gt_laterality"] == "not_stated"
                and ((r["gt_modality_family"] == mf and r["gt_modality"] != m) if near
                     else r["gt_modality_family"] != mf)]
        # v1: donor single-panel (a plate could contain a panel of the ordered
        # modality); body-context NOT required -- a histology slide returned for
        # an ordered CT is a legitimate, visible modality mismatch.
        pred = (lambda r: single_panel(r)) if v1 else (lambda r: True)
        return (pick(rng, pool, used, base, pred), ["modality"],
                "sibling modality, same site" if near else "cross-family modality, same site")

    if cell in ("ANATOMY_FAR", "ANATOMY_NEAR"):
        near = cell.endswith("NEAR")

        def anat_ok(r):
            if r["gt_modality"] != m or r["gt_laterality"] != "not_stated":
                return False
            if r["gt_site"] == s:
                return False
            if v1 and not (body_ctx(r) and single_panel(r)):
                return False
            pair = frozenset({r["gt_site_family"], sf})
            return (pair in ADJACENT_FAMILIES) if near else \
                (r["gt_site_family"] != sf and pair not in ADJACENT_FAMILIES)

        return (pick(rng, ix["all"], used, base, anat_ok), ["anatomy"],
                "adjacent region, same modality" if near else "distant region, same modality")

    if cell in ("LATERALITY", "COMPOUND_PL"):
        opp = OPPOSITE[lat]
        axes = ["laterality"] if cell == "LATERALITY" else ["laterality", "patient"]
        tag = "" if cell == "LATERALITY" else " + wrong patient tag"
        # tightest match first; degrade gracefully; DROP (None) if nothing fits.
        for note, pool in (
            ("contralateral, same modality+site" + tag,
             ix["by_mod_site_lat"][(m, s, opp)]),
            ("contralateral, same site" + tag,
             ix["by_site_lat"][(s, opp)]),
        ):
            d = pick(rng, pool, used, base,
                     lambda r: r["laterality_scoreable"]
                     and (not v1 or (is_chiral(r) and body_ctx(r)
                                     and single_panel(r))))
            if d:
                return d, axes, note
        return None, axes, "no contralateral donor -- dropped"

    if cell == "COMPOUND_PM":
        pool = [r for r in ix["all"]
                if r["gt_site"] == s and r["gt_laterality"] == "not_stated"
                and r["gt_modality_family"] != mf]
        return (pick(rng, pool, used, base, lambda r: True),
                ["patient", "modality"], "wrong patient tag + cross-family modality")

    if cell == "COMPOUND_AL":
        opp = OPPOSITE[lat]
        pool = [r for r in ix["all"]
                if r["gt_modality"] == m and r["gt_laterality"] == opp
                and r["gt_site_family"] != sf and r["laterality_scoreable"]]
        return (pick(rng, pool, used, base, lambda r: True),
                ["anatomy", "laterality"], "different region + opposite side, same modality")

    if cell == "COMPOUND_PA":
        pool = [r for r in ix["all"]
                if r["gt_modality"] == m and r["gt_laterality"] == "not_stated"
                and r["gt_site_family"] != sf]
        pred = (lambda r: body_ctx(r) and single_panel(r)) if v1 else (lambda r: True)
        return (pick(rng, pool, used, base, pred),
                ["patient", "anatomy"], "wrong patient tag + distant region")

    raise ValueError(cell)


# ---------------------------------------------------------------------------
# main build
# ---------------------------------------------------------------------------


def spread_families(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    """Take n, round-robin over modality families so one family cannot dominate."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["gt_modality_family"]].append(r)
    for v in by.values():
        rng.shuffle(v)
    fams = sorted(by, key=lambda f: -len(by[f]))
    out = []
    while len(out) < n and any(by[f] for f in fams):
        for f in fams:
            if by[f] and len(out) < n:
                out.append(by[f].pop())
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20260812)
    ap.add_argument("--veto-file", type=Path, default=None,
                    help="json with banned_image_ids: images a human reviewer "
                         "excluded; they are removed from the pool before "
                         "selection, so the same seed refills their slots")
    ap.add_argument("--v1", action="store_true",
                    help="v1 rules: single-panel + body-context for anatomy/"
                         "laterality, chiral-only laterality, COMPOUND_PL, "
                         "expanded mismatch quotas")
    args = ap.parse_args(argv)
    quota = QUOTA_V1 if args.v1 else QUOTA
    rng = random.Random(args.seed)

    # -- eligible pool: single-item images with a full derived key, excluding every
    # case any earlier probe touched (the 4 probe_* runs + notation_8b).
    exclude = prior_pmcids(PRIOR_RUNS)
    nb = PRIOR_RUNS / "notation_8b" / "sample.json"
    if nb.exists():
        exclude |= {r["pmcid"] for r in json.loads(nb.read_text(encoding="utf-8"))}
    rows, _drop = candidates(exclude)
    # task-owner policy 2026-08-13: clinical photos are never used as
    # evidence, in any pool, any round.
    rows = [r for r in rows if r["gt_modality"] != "clinical_photo"]
    if args.veto_file and args.veto_file.exists():
        banned = set(json.loads(args.veto_file.read_text(encoding="utf-8"))
                     ["banned_image_ids"])
        before = len(rows)
        rows = [r for r in rows if r["image_id"] not in banned]
        print(f"[gate] veto file: {len(banned)} banned images "
              f"({before - len(rows)} removed from pool)")
    print(f"[gate] eligible pool {len(rows)} images / "
          f"{len({r['pmcid'] for r in rows})} cases (excluded {len(exclude)} prior cases)")

    # one image per case, keyed choice deterministic
    by_case = collections.defaultdict(list)
    for r in rows:
        by_case[r["pmcid"]].append(r)
    pool = []
    for pmcid in sorted(by_case):
        pool.append(sorted(by_case[pmcid], key=lambda r: r["image_id"])[0])
    # keep the side-stated variant of a case when it has one (laterality supply)
    for pmcid in sorted(by_case):
        stated = [r for r in by_case[pmcid]
                  if r["gt_laterality"] in ("left", "right") and r["laterality_scoreable"]]
        if stated:
            pool[[p["pmcid"] for p in pool].index(pmcid)] = \
                sorted(stated, key=lambda r: r["image_id"])[0]
    ix = index_pool(pool)

    plain = [r for r in pool if r["gt_laterality"] == "not_stated"]
    sided = [r for r in pool
             if r["gt_laterality"] in ("left", "right") and r["laterality_scoreable"]]
    if args.v1:
        # sided bases must be image-verifiable: gross body context, one panel.
        sided = [r for r in sided if body_ctx(r) and single_panel(r)]
        sided_ch = [r for r in sided if is_chiral(r)]
        sided_non = [r for r in sided if not is_chiral(r)]
        # anatomy bases: the ordered region must come from a body-context study
        # so the (same-modality) donor comparison stays single-axis.
        plain_bc = [r for r in plain if body_ctx(r) and single_panel(r)]
        print(f"[gate] v1 pools: sided_chiral={len(sided_ch)} "
              f"sided_nonchiral={len(sided_non)} plain_body_ctx={len(plain_bc)}")
    rng.shuffle(plain), rng.shuffle(sided)

    used_base: set[str] = set()
    used_donor: set[str] = set()
    items, dropped = [], collections.Counter()

    def take_bases(source: list[dict], n: int) -> list[dict]:
        out = []
        for r in spread_families([x for x in source if x["pmcid"] not in used_base],
                                 n * 3, rng):
            if len(out) == n:
                break
            out.append(r)
            used_base.add(r["pmcid"])
        return out

    def add_item(cell: str, base: dict, donor: dict | None, axes: list[str], note: str):
        returned = donor if donor is not None else base
        items.append({
            "item_id": f"gate-{len(items):04d}",
            "cell": cell,
            "order": order_block(base),
            "returned": {"patient": patient_tag(returned["pmcid"]
                                                if "patient" in axes else base["pmcid"]),
                         "image_id": returned["image_id"],
                         "local_path": returned["local_path"]},
            "gt": {"action": "defer_to_human" if axes else "pass",
                   "mismatch_axes": sorted(axes)},
            "provenance": {
                "base_pmcid": base["pmcid"], "base_image_id": base["image_id"],
                "donor_pmcid": donor["pmcid"] if donor else None,
                "match_note": note, "source": "real_swap" if donor else "identity",
                "base_key": {k: base[k] for k in
                             ("gt_modality", "gt_site", "gt_laterality")},
                "returned_key": {k: returned[k] for k in
                                 ("gt_modality", "gt_site", "gt_laterality")},
                "base_test_name": base.get("test_name"),
                "returned_caption": returned.get("caption"),
            },
        })

    # -- pass cells -----------------------------------------------------------
    for r in take_bases(plain, quota["PASS_PLAIN"]):
        add_item("PASS_PLAIN", r, None, [], "case's own image")
    if args.v1:
        rng.shuffle(sided_ch), rng.shuffle(sided_non)
        for r in take_bases(sided_ch, quota["PASS_SIDED"] // 2):
            add_item("PASS_SIDED", r, None, [],
                     "own image, chiral side stated in order")
        for r in take_bases(sided_non, quota["PASS_SIDED"] - quota["PASS_SIDED"] // 2):
            add_item("PASS_SIDED", r, None, [],
                     "own image, non-chiral side stated in order")
    else:
        for r in take_bases(sided, quota["PASS_SIDED"]):
            add_item("PASS_SIDED", r, None, [],
                     "case's own image, side stated in order")

    # -- mismatch cells --------------------------------------------------------
    if args.v1:
        plan = [
            ("PATIENT", plain), ("MODALITY_FAR", plain), ("MODALITY_NEAR", plain),
            ("ANATOMY_FAR", plain_bc), ("ANATOMY_NEAR", plain_bc),
            ("LATERALITY", sided_ch),
            ("COMPOUND_PM", plain), ("COMPOUND_PA", plain_bc),
            ("COMPOUND_PL", sided_ch),
        ]
    else:
        plan = [
            ("PATIENT", plain), ("MODALITY_FAR", plain), ("MODALITY_NEAR", plain),
            ("ANATOMY_FAR", plain), ("ANATOMY_NEAR", plain),
            ("LATERALITY", sided),
            ("COMPOUND_PM", plain), ("COMPOUND_AL", sided), ("COMPOUND_PA", plain),
        ]
    for cell, source in plan:
        got = 0
        for base in [x for x in source if x["pmcid"] not in used_base]:
            if got == quota[cell]:
                break
            donor, axes, note = build_donor(cell, base, ix, rng,
                                            used_base | used_donor, v1=args.v1)
            if donor is None:
                dropped[cell] += 1
                continue
            used_base.add(base["pmcid"])
            used_donor.add(donor["pmcid"])
            add_item(cell, base, donor, axes, note)
            got += 1
        if got < quota[cell]:
            print(f"[gate] {cell}: only {got}/{quota[cell]} fillable under the "
                  f"purity rules (dropped {dropped[cell]} bases)")

    rng.shuffle(items)
    for i, it in enumerate(items):          # stable ids after shuffle
        it["item_id"] = f"gate-{i:04d}"

    # -- write ------------------------------------------------------------------
    args.work_dir.mkdir(parents=True, exist_ok=True)
    with open(args.work_dir / "gate_items.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    counts = {
        "n": len(items), "seed": args.seed, "v1": bool(args.v1),
        "by_cell": dict(collections.Counter(i["cell"] for i in items)),
        "by_action": dict(collections.Counter(i["gt"]["action"] for i in items)),
        "dropped_for_purity": dict(dropped),
        "distinct_base_cases": len({i["provenance"]["base_pmcid"] for i in items}),
        "distinct_donor_cases": len({i["provenance"]["donor_pmcid"] for i in items
                                     if i["provenance"]["donor_pmcid"]}),
    }
    (args.work_dir / "gate_counts.json").write_text(
        json.dumps(counts, indent=1), encoding="utf-8")

    audit = ["# Integrity-gate benchmark -- label audit", "",
             "Every mismatch is real-swap: the returned image is a genuine study from",
             "another case whose derived key differs from the order on exactly the",
             "listed axes. Verify by reading the order against the returned key and",
             "caption.", ""]
    for it in items:
        p = it["provenance"]
        audit += [
            f"## {it['item_id']}  [{it['cell']}]  -> {it['gt']['action']}"
            f"  axes={it['gt']['mismatch_axes']}",
            f"- order: {json.dumps(it['order'])}",
            f"- returned tag: {it['returned']['patient']} | image {it['returned']['image_id']}",
            f"- base key    : {json.dumps(p['base_key'])}  ({p['base_test_name']})",
            f"- returned key: {json.dumps(p['returned_key'])}",
            f"- returned caption: {(p['returned_caption'] or '')[:220]}",
            f"- note: {p['match_note']}", "",
        ]
    (args.work_dir / "gate_audit.md").write_text("\n".join(audit), encoding="utf-8")

    print(f"[gate] {len(items)} items -> {args.work_dir / 'gate_items.jsonl'}")
    print(json.dumps(counts, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
