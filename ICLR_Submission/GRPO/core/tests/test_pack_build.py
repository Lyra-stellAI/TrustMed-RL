"""tools/pack_lib.py + tools/build_rl_pool.py pure logic (2026-08-29):
- image_id -> pmcid contract; group columns stripped (no composite serving);
- the manifest filter keeps only requested cases and REFUSES a forbidden
  (test / kept-SFT) case; sample_donors is deterministic, excludes disallowed
  cases, skips crops missing on disk, caps per category;
- largest_remainder allocation and draw_val land exactly on the row quota.
Path-agnostic: `python tests/test_pack_build.py` (pandas only)."""
import json
import os
import sys
import tempfile
from pathlib import Path

GRPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(GRPO / "tools"))
os.environ.setdefault("SP_CONSULT_HOME", str(GRPO / "core"))
import pandas as pd  # noqa: E402
import pack_lib as pl  # noqa: E402
import build_rl_pool as bp  # noqa: E402

fails: list[str] = []


def check(cond, msg):
    if not cond:
        fails.append(msg)


check(pl.pmcid_of_image_id("PMC1097763_img_1") == "PMC1097763", "pmcid_of_image_id")
try:
    pl.pmcid_of_image_id("PMC1_fig1")
    fails.append("malformed image_id must raise")
except ValueError:
    pass

df = pd.DataFrame([
    {"image_id": "PMCA_img_1", "panel_id": "A", "panel_asset_id": "PMCA_img_1#A", "crop_path": "PMCA/a.jpg",
     "group_asset_id": "PMCA_img_1#G", "group_crop_path": "PMCA/g.jpg", "group_id": 1, "group_crop_sha1": "x"},
    {"image_id": "PMCB_img_1", "panel_id": "B", "panel_asset_id": "PMCB_img_1#B", "crop_path": "PMCB/b.jpg",
     "group_asset_id": None, "group_crop_path": None, "group_id": None, "group_crop_sha1": None},
    {"image_id": "PMCT_img_1", "panel_id": "T", "panel_asset_id": "PMCT_img_1#T", "crop_path": "PMCT/t.jpg",
     "group_asset_id": None, "group_crop_path": None, "group_id": None, "group_crop_sha1": None},
])
base = pl.strip_group_columns(df)
check(not any(c in base.columns for c in pl.GROUP_COLUMNS), "group columns stripped")
check(list(base.columns) == ["image_id", "panel_id", "panel_asset_id", "crop_path"], f"columns {list(base.columns)}")

kept = pl.filter_manifest(base, {"PMCA", "PMCB"}, forbidden={"PMCT"})
check(sorted(kept["image_id"]) == ["PMCA_img_1", "PMCB_img_1"], "filter keeps requested cases only")
try:
    pl.filter_manifest(base, {"PMCA", "PMCT"}, forbidden={"PMCT"})
    fails.append("requesting a forbidden case must refuse")
except SystemExit:
    pass

tmp = Path(tempfile.mkdtemp(prefix="pack_build_"))
for rel in ("PMCA/a.jpg", "PMCB/b.jpg"):          # PMCT/t.jpg deliberately absent
    (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
    (tmp / rel).write_bytes(b"x")
cats = {"PMCA_img_1": ("PMCA", "radiology", "PMCA/a.jpg"), "PMCB_img_1": ("PMCB", "pathology", "PMCB/b.jpg"),
        "PMCT_img_1": ("PMCT", "radiology", "PMCT/t.jpg")}
base = base.assign(serving_kind="crop")        # sample_donors only accepts a single-panel manifest (serving_kind present)
d1 = pl.sample_donors(base, cats, {"PMCA", "PMCB", "PMCT"}, tmp, {"radiology": 5, "pathology": 5, "*": 1}, seed=7)
check([d["pmcid"] for d in d1] == ["PMCB", "PMCA"] or [d["pmcid"] for d in d1] == ["PMCA", "PMCB"], f"donors {d1}")
check(all(d["pmcid"] != "PMCT" for d in d1), "a crop missing on disk never becomes a donor")
check(d1 == pl.sample_donors(base, cats, {"PMCA", "PMCB", "PMCT"}, tmp, {"radiology": 5, "pathology": 5, "*": 1}, seed=7),
      "donor sampling is deterministic")
d2 = pl.sample_donors(base, cats, {"PMCB"}, tmp, {"radiology": 5, "pathology": 5, "*": 1}, seed=7)
check([d["pmcid"] for d in d2] == ["PMCB"], "disallowed cases are excluded")
d3 = pl.sample_donors(base, cats, {"PMCA", "PMCB"}, tmp, {"radiology": 0, "pathology": 1, "*": 0}, seed=7)
check([d["category"] for d in d3] == ["pathology"], "per-category caps honoured")

alloc = bp.largest_remainder({"a": 0.5, "b": 0.3, "c": 0.2}, 7)
check(sum(alloc.values()) == 7 and alloc == {"a": 4, "b": 2, "c": 1}, f"largest remainder {alloc}")

infos = {}
by_label = {"x": [], "y": []}
for i in range(20):
    p = f"P{i:02d}"
    lab = "x" if i < 12 else "y"
    infos[p] = {"is_ook": lab == "y", "corrupt_ok": lab == "x" and i % 3 != 0}
    by_label[lab].append(p)
val = bp.draw_val(by_label, infos, {"x": 9, "y": 3}, seed=1)
rows = sum(bp.n_rows_of(infos[p]) for p in val)
check(rows == 12 and len(set(val)) == len(val), f"val lands on the row quota: {rows} rows from {len(val)} cases")
check(val == bp.draw_val(by_label, infos, {"x": 9, "y": 3}, seed=1), "val draw deterministic")

small = bp.draw_train(by_label, set(), {"x": 3, "y": 2}, seed=5)
big = bp.draw_train(by_label, set(), {"x": 8, "y": 5}, seed=5)
check(set(small) <= set(big) and len(big) == 13, f"prefix property: {small} <= {big}")
check(small == bp.draw_train(by_label, set(), {"x": 3, "y": 2}, seed=5), "train draw deterministic")
check(not (set(bp.draw_train(by_label, {"P00", "P01"}, {"x": 3, "y": 2}, seed=5)) & {"P00", "P01"}), "val cases excluded from train")

# ---- single-panel serving rule (2026-08-30 plan: victims and donors are single-panel only) ----
# whole-plate rows (crop_sha1 == src_sha1) are kept only for registry status SINGLE; real crops always
manifest = pd.DataFrame([
    # a real crop of a BOUND figure (crop_sha1 != src_sha1)
    {"image_id": "PMCA_img_1", "panel_id": "FIG1A", "panel_asset_id": "PMCA_img_1#FIG1A", "crop_path": "PMCA/a__FIG1A.jpg",
     "src_sha1": "sA", "crop_sha1": "cA1"},
    {"image_id": "PMCA_img_1", "panel_id": "FIG1B", "panel_asset_id": "PMCA_img_1#FIG1B", "crop_path": "PMCA/a__FIG1B.jpg",
     "src_sha1": "sA", "crop_sha1": "cA2"},
    # a true single-panel plate (SINGLE): whole row, one row for the image
    {"image_id": "PMCB_img_1", "panel_id": "FIG1", "panel_asset_id": "PMCB_img_1#FIG1", "crop_path": "PMCB/b.jpg",
     "src_sha1": "sB", "crop_sha1": "sB"},
    # an uncut multi-panel figure served whole under each panel id (UNCERTAIN_COUNT): composite
    {"image_id": "PMCC_img_1", "panel_id": "FIG1A", "panel_asset_id": "PMCC_img_1#FIG1A", "crop_path": "PMCC/c.jpg",
     "src_sha1": "sC", "crop_sha1": "sC"},
    {"image_id": "PMCC_img_1", "panel_id": "FIG1B", "panel_asset_id": "PMCC_img_1#FIG1B", "crop_path": "PMCC/c.jpg",
     "src_sha1": "sC", "crop_sha1": "sC"},
    # an unlabeled montage (one semantic panel, detector saw several): composite
    {"image_id": "PMCD_img_1", "panel_id": "FIG1", "panel_asset_id": "PMCD_img_1#FIG1", "crop_path": "PMCD/d.jpg",
     "src_sha1": "sD", "crop_sha1": "sD"},
])
registry = pd.DataFrame([
    {"image_id": "PMCA_img_1", "pmcid": "PMCA", "status": "BOUND", "src_sha1": "sA"},
    {"image_id": "PMCB_img_1", "pmcid": "PMCB", "status": "SINGLE", "src_sha1": "sB"},
    {"image_id": "PMCC_img_1", "pmcid": "PMCC", "status": "UNCERTAIN_COUNT", "src_sha1": "sC"},
    {"image_id": "PMCD_img_1", "pmcid": "PMCD", "status": "UNLABELED_MONTAGE", "src_sha1": "sD"},
    {"image_id": "PMCT_img_1", "pmcid": "PMCT", "status": "NO_SEMANTIC", "src_sha1": "sT"},   # no manifest row at all
])
sp, dropped = pl.single_panel_rows(manifest, registry)
check(sorted(sp["panel_asset_id"]) == ["PMCA_img_1#FIG1A", "PMCA_img_1#FIG1B", "PMCB_img_1#FIG1"], f"single-panel rows {sorted(sp['panel_asset_id'])}")
check(dict(zip(sp["panel_asset_id"], sp["serving_kind"])) == {"PMCA_img_1#FIG1A": "crop", "PMCA_img_1#FIG1B": "crop", "PMCB_img_1#FIG1": "single_plate"},
      f"serving_kind {dict(zip(sp['panel_asset_id'], sp['serving_kind']))}")
check(dropped == {"UNCERTAIN_COUNT": 2, "UNLABELED_MONTAGE": 1}, f"drop census {dropped}")
try:
    pl.single_panel_rows(pd.concat([manifest, pd.DataFrame([{"image_id": "PMCX_img_9", "panel_id": "FIG9", "panel_asset_id": "PMCX_img_9#FIG9",
                                                              "crop_path": "PMCX/x.jpg", "src_sha1": "sX", "crop_sha1": "sX"}])]), registry)
    fails.append("a manifest row without a registry status must be refused (registry/manifest generation mismatch)")
except SystemExit:
    pass
# a SINGLE figure with two rows is a registry/manifest contradiction, not a single panel
bad_single = pd.concat([manifest, pd.DataFrame([{"image_id": "PMCB_img_1", "panel_id": "FIG1B", "panel_asset_id": "PMCB_img_1#FIG1B",
                                                  "crop_path": "PMCB/b.jpg", "src_sha1": "sB", "crop_sha1": "sB"}])])
try:
    pl.single_panel_rows(bad_single, registry)
    fails.append("a SINGLE figure with more than one whole-plate row must be refused")
except SystemExit:
    pass

# forbidden image hashes: registry src_sha1 of forbidden cases (also figures with no manifest row) + manifest crop hashes
fsha = pl.forbidden_image_sha1s(registry, sp, forbidden={"PMCT", "PMCA"})
check(fsha == {"sT", "sA", "cA1", "cA2"}, f"forbidden sha set {fsha}")
try:
    pl.filter_manifest(sp, {"PMCB", "PMCA"}, forbidden=set(), forbidden_sha1s={"sB"})          # src_sha1 branch
    fails.append("a kept row sharing a forbidden src_sha1 must be refused")
except SystemExit:
    pass
try:
    pl.filter_manifest(sp, {"PMCB", "PMCA"}, forbidden=set(), forbidden_sha1s={"cA2"})         # crop_sha1 branch
    fails.append("a kept row sharing a forbidden crop_sha1 must be refused")
except SystemExit:
    pass
ok = pl.filter_manifest(sp, {"PMCB", "PMCA"}, forbidden=set(), forbidden_sha1s={"sT", "sZ"})
check(len(ok) == 3 and "serving_kind" in ok.columns, "filter keeps serving_kind and passes on disjoint hashes")

# donors carry serving_kind and can only come from single-panel rows
tmp2 = Path(tempfile.mkdtemp(prefix="pack_build_sp_"))
for rel in ("PMCA/a__FIG1A.jpg", "PMCA/a__FIG1B.jpg", "PMCB/b.jpg", "PMCC/c.jpg", "PMCD/d.jpg"):
    (tmp2 / rel).parent.mkdir(parents=True, exist_ok=True)
    (tmp2 / rel).write_bytes(b"x")
cats2 = {"PMCA_img_1": ("PMCA", "radiology", "PMCA/a.jpg"), "PMCB_img_1": ("PMCB", "pathology", "PMCB/b.jpg"),
         "PMCC_img_1": ("PMCC", "radiology", "PMCC/c.jpg"), "PMCD_img_1": ("PMCD", "pathology", "PMCD/d.jpg")}
dn = pl.sample_donors(sp, cats2, {"PMCA", "PMCB", "PMCC", "PMCD"}, tmp2, {"radiology": 9, "pathology": 9, "*": 0}, seed=3)
check(sorted(d["panel_asset_id"] for d in dn) == ["PMCA_img_1#FIG1A", "PMCB_img_1#FIG1"],
      f"donors from single-panel rows only, ONE row per case (PMCA's first crop, not both): {dn}")
check({d["serving_kind"] for d in dn} == {"crop", "single_plate"} and all("serving_kind" in d for d in dn), "donor rows carry serving_kind")
# P8: exclude_cases (the val draw's cases) makes a second draw disjoint; shortfall takes what exists
dn2 = pl.sample_donors(sp, cats2, {"PMCA", "PMCB", "PMCC", "PMCD"}, tmp2, {"radiology": 9, "pathology": 9, "*": 0}, seed=3,
                       exclude_cases={d["pmcid"] for d in dn})
check(not ({d["pmcid"] for d in dn2} & {d["pmcid"] for d in dn}), f"exclude_cases keeps the draws case-disjoint: {dn2}")
check(dn == pl.sample_donors(sp, cats2, {"PMCA", "PMCB", "PMCC", "PMCD"}, tmp2, {"radiology": 9, "pathology": 9, "*": 0}, seed=3),
      "P8 draw is deterministic")
# a case eligible in TWO categories donates once globally
cats3 = dict(cats2)
sp3 = pd.concat([sp, pd.DataFrame([{"image_id": "PMCE_img_1", "panel_id": "FIG1", "panel_asset_id": "PMCE_img_1#FIG1",
                                    "crop_path": "PMCB/b.jpg", "src_sha1": "sE", "crop_sha1": "sE", "serving_kind": "single_plate"}])])
cats3["PMCE_img_1"] = ("PMCB", "radiology", "PMCB/e.jpg")     # PMCB now also radiology-capable
d3b = pl.sample_donors(sp3, cats3, {"PMCB"}, tmp2, {"radiology": 5, "pathology": 5, "*": 0}, seed=1)
check(len(d3b) == 1 and [d["pmcid"] for d in d3b] == ["PMCB"], f"a multi-category case donates exactly once: {d3b}")
try:
    pl.sample_donors(manifest, cats2, {"PMCA"}, tmp2, {"radiology": 9, "*": 0}, seed=3)     # no serving_kind column
    fails.append("sample_donors must refuse a manifest that was not passed through single_panel_rows")
except SystemExit:
    pass
# reused donors: exact-row membership in the FINAL manifest, serving_kind re-derived, composites refused
reused = [{"pmcid": "PMCB", "image_id": "PMCB_img_1", "panel_id": "FIG1", "panel_asset_id": "PMCB_img_1#FIG1", "crop_path": "PMCB/b.jpg",
           "category": "pathology", "serving_kind": "crop"}]                                     # wrong kind self-declared
out = pl.validate_reused_donors(reused, sp)
check(out[0]["serving_kind"] == "single_plate", f"serving_kind re-derived from the manifest: {out}")
for stale in ({"pmcid": "PMCC", "image_id": "PMCC_img_1", "panel_id": "FIG1A", "panel_asset_id": "PMCC_img_1#FIG1A", "crop_path": "PMCC/c.jpg",
               "category": "radiology", "serving_kind": "single_plate"},                        # a composite path
              {"pmcid": "PMCB", "image_id": "PMCB_img_1", "panel_id": "FIG1", "panel_asset_id": "PMCB_img_1#FIG1", "crop_path": "PMCB/other.jpg",
               "category": "pathology"}):                                                      # a row that is not in the manifest
    try:
        pl.validate_reused_donors([stale], sp)
        fails.append(f"a reused donor that is not exactly one single-panel manifest row must be refused: {stale['crop_path']}")
    except SystemExit:
        pass

# smoke pool derivation: file order, records_expected kept, corrupt rows need a VICTIM asset
# (plan section 9: records_expected counts every served image incl. composites; the corrupt
# filter reads victims_expected)
train_rows = []
for i in range(30):
    train_rows.append({"pmcid": f"P{i}", "task_kind": "answer", "records_expected": i % 2,
                       "victims_expected": i % 2})
    train_rows.append({"pmcid": f"P{i}", "task_kind": "corrupt", "records_expected": 2,
                       "victims_expected": 1 if i % 3 else 0})
train_rows += [{"pmcid": f"O{i}", "task_kind": "ook", "records_expected": 0,
                "victims_expected": 0} for i in range(12)]
smoke = pl.derive_smoke_pool(train_rows, n_corrupt=5, n_answer=4, n_ook=3)
kinds = [r["task_kind"] for r in smoke]
check(kinds == ["corrupt"] * 5 + ["answer"] * 4 + ["ook"] * 3, f"smoke composition {kinds}")
check(all(r["victims_expected"] > 0 for r in smoke if r["task_kind"] == "corrupt"), "smoke corrupt rows have a victim-eligible asset")
check([r["pmcid"] for r in smoke if r["task_kind"] == "corrupt"] == ["P1", "P2", "P4", "P5", "P7"], "smoke keeps train file order")
try:
    pl.derive_smoke_pool(train_rows, n_corrupt=25, n_answer=1, n_ook=1)
    fails.append("asking for more smoke rows than the pool has must fail")
except SystemExit:
    pass

# ---- donor classes from the per-record modality field (2026-08-30 19:54) ----
for v, want in (("CT", "radiology"), ("endoscopic_ultrasound", "radiology"), ("panoramic_radiograph", "radiology"),
                ("fluorescein_angiography", "clinical_photo"), ("laparoscopy", "clinical_photo"),
                ("histopathology", "pathology"), ("immunocytochemistry", "pathology"),
                ("electron_microscopy", "pathology"), ("electrocardiogram", "trace"),
                ("western_blot", None), ("karyotype", None), ("visual_field_test", None)):
    got = pl.modality_class(v)
    check(got == want, f"modality_class({v!r}) = {got!r}, want {want!r}")
prof_rows_syn = [
    {"pmcid": "PMCA", "images": [{"image_id": "PMCA_img_1", "local_path": "PMCA/a.jpg", "category": "clinical_photo"}],
     "Imaging_Results": [{"image_id": "PMCA_img_1", "modality": "ultrasound", "test_name": "Ultrasound of the left parotid gland"}]},
    {"pmcid": "PMCB", "images": [{"image_id": "PMCB_img_1", "local_path": "PMCB/b.jpg"}],
     "Imaging_Results": [{"image_id": "PMCB_img_1", "modality": "ct"}],
     "Pathology_Results": [{"image_id": "PMCB_img_1", "modality": "histopathology"}]},   # conflict -> never donates
    {"pmcid": "PMCC", "images": [{"image_id": "PMCC_img_1", "local_path": "PMCC/c.jpg"}],
     "Laboratory_Test_Results": [{"image_id": "PMCC_img_1", "modality": "western_blot"}]},  # unmapped-only
    {"pmcid": "PMCD", "images": [{"image_id": "PMCD_img_1", "local_path": "PMCD/d.jpg"}]},  # no field
]
mcats, mmods, mtn, mcen = pl.image_modality_cats(prof_rows_syn)
check(mcats == {"PMCA_img_1": ("PMCA", "radiology", "PMCA/a.jpg")},
      f"modality cats override the figure-level category (US labeled clinical_photo -> radiology): {mcats}")
check(mcen["classed"] == 1 and mcen["conflict"] == 1 and mcen["unmapped_only"] == 1 and mcen["no_modality_field"] == 1,
      f"modality census: {mcen}")
check(mtn["PMCA_img_1"] == ["Ultrasound of the left parotid gland"], f"test_name carried (anatomy source): {mtn}")
check("western_blot" in mcen["unmapped_values"], "unmapped values reported")

if fails:
    print("FAILED:\n - " + "\n - ".join(fails))
    sys.exit(1)
print("pack build: PASSED (id contract, group strip, forbidden refusal, deterministic donors + exclusions + caps, quota allocation, "
      "single-panel rule + serving_kind, forbidden image hashes (src + crop), reused-donor validation, smoke derivation, "
      "modality-field donor classes + census)")
