"""Donor bank v3 candidates: sample a few clean, high-resolution 2D images per public source (no slicing), record
provenance + license, write donors_v3/<source>/<id>.<ext>, candidates.json and a review page.

    python baselines/build_donor_bank_v3.py --raw <raw dir> --out <bank dir> [--per-source 12]

Sources handled (present = processed, absent = skipped): nlm_cxr, kvasir_seg, arcade, hc18, fracatlas, brain_tumor_figshare,
dentex, busi, nuinsseg, isic_cc0, and the 2026-09-23 second batch cbis_ddsm (mammography PNGs from the TCIA NBIA API), orthofrac_xr,
tn5000, phe_sich_ct, covid_ct_rate (DICOM -> lung-window PNG), kidneystone_ct (RAR pre-extracted with bsdtar into x/),
sustech_fundus, fetal_planes, focus7d_us, camus_echo (NIfTI ED frames pre-converted to PNG; CC BY-NC-SA, flagged).
Each entry: image_id, source_dataset, source_id, license, attribution, gt_modality, gt_site,
gt_site_family, stratum, width, height, sha256. The review page shows every candidate at 480 px with its key so the reviewer can
veto by id (same flow as the v2 bank_review.html).
"""
import argparse
import csv
import hashlib
import html
import io
import json
import random
import re
import shutil
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

RNG = random.Random(20260923)
ANATOMY_CONF = 0.95  # Amber 2026-09-23 13:46 EDT: anatomy donor = family right AND identifiable AND GPT-5 confidence >= 0.95 (0.6 -> 0.8 -> 0.9 -> 0.95)
SOURCES = {
    "nlm_cxr": dict(license="NLM / NIH open research use (Jaeger et al. 2014; cite)", attribution="Jaeger S et al., Quant Imaging Med Surg 2014; NLM Tuberculosis Chest X-ray Datasets",
                    modality="xray", site="Chest / lungs", family="thorax", stratum="body_context"),
    "kvasir_seg": dict(license="CC BY 4.0 (Kvasir-SEG, Jha et al. 2020)", attribution="Jha D et al., Kvasir-SEG, MMM 2020, Simula datasets",
                       modality="endoscopy", site="Colon / gastrointestinal tract", family="abdomen", stratum="other_modality"),
    "arcade": dict(license="CC0 1.0 (ARCADE, Zenodo 10390295)", attribution="Popov M et al., ARCADE: coronary artery disease diagnostics from X-ray angiography, Sci Data 2024",
                   modality="angiography", site="Heart", family="thorax", stratum="body_context"),
    "hc18": dict(license="CC BY 4.0 (HC18, Zenodo 1327317)", attribution="van den Heuvel TLA et al., Automated measurement of fetal head circumference using 2D ultrasound images, PLoS ONE 2018",
                 modality="ultrasound", site="Pelvis / female reproductive", family="pelvis", stratum="body_context"),
    "fracatlas": dict(license="CC BY 4.0 (FracAtlas, figshare 22363012)", attribution="Abedeen I et al., FracAtlas, Sci Data 2023",
                      modality="xray", site=None, family=None, stratum="body_context"),
    "brain_tumor_figshare": dict(license="CC BY 4.0 (brain tumor dataset, figshare 1512427)", attribution="Cheng J et al., brain tumor dataset, figshare 2017",
                                 modality="mri", site="Brain / cranium", family="neuro", stratum="body_context"),
    "dentex": dict(license="CC BY 4.0 (DENTEX 2023, Zenodo 7812323)", attribution="Hamamci IE et al., DENTEX challenge 2023",
                   modality="xray", site="Maxillofacial / dentition", family="head_neck", stratum="body_context"),
    "busi": dict(license="CC BY 4.0 (BUSI, Al-Dhabyani et al. 2020)", attribution="Al-Dhabyani W et al., Dataset of breast ultrasound images, Data in Brief 2020",
                 modality="ultrasound", site="Breast / axilla", family="thorax", stratum="body_context"),
    "nuinsseg": dict(license="CC BY 4.0 (NuInsSeg, Zenodo 10518968)", attribution="Mahbod A et al., NuInsSeg, Sci Data 2024",
                     modality="histopathology", site=None, family=None, stratum="other_modality"),
    "isic_cc0": dict(license="CC0 (ISIC Archive, per-image copyright_license=CC-0)", attribution="International Skin Imaging Collaboration (ISIC) Archive",
                     modality="clinical_photo", site="Skin", family="skin", stratum="other_modality"),
    # --- second batch (2026-09-23, "more body parts") ---
    "cbis_ddsm": dict(license="CC BY 3.0 (TCIA CBIS-DDSM)", attribution="Lee RS et al., A curated mammography data set (CBIS-DDSM), Sci Data 2017; The Cancer Imaging Archive",
                      modality="xray", site="Breast / axilla", family="thorax", stratum="body_context"),
    "orthofrac_xr": dict(license="CC BY 4.0 (OrthoFrac-XR, figshare 32021085)", attribution="OrthoFrac-XR: clinically validated high-resolution orthopedic X-ray dataset, figshare 2026",
                         modality="xray", site=None, family=None, stratum="body_context"),
    "tn5000": dict(license="CC BY (TN5000, figshare 28455641)", attribution="TN5000: an ultrasound image dataset for thyroid nodule detection and classification, figshare 2025",
                   modality="ultrasound", site="Thyroid / neck", family="head_neck", stratum="body_context"),
    "phe_sich_ct": dict(license="CC BY 4.0 (PHE-SICH-CT-IDS, figshare 23957937)", attribution="PHE-SICH-CT-IDS: CT images of spontaneous intracerebral hemorrhage with perihematomal edema labels, figshare 2023",
                        modality="ct", site="Brain / cranium", family="neuro", stratum="body_context"),
    "covid_ct_rate": dict(license="CC BY 4.0 (COVID-CT-Rate, figshare 18339416)", attribution="Enshaei N et al., COVID-Rate: chest CT with radiologist-verified infection masks, Sci Rep 2022",
                          modality="ct", site="Chest / lungs", family="thorax", stratum="body_context"),
    "kidneystone_ct": dict(license="CC BY 4.0 (KidneyStoneTR, figshare 31156783)", attribution="KidneyStoneTR: patient-level split abdominal CT dataset for kidney stone detection (TUBITAK 123E442), figshare 2026",
                           modality="ct", site="Abdomen / kidneys", family="abdomen", stratum="body_context"),
    "sustech_fundus": dict(license="CC BY 4.0 (SUSTech-SYSU, figshare 12570770)", attribution="Lin L et al., The SUSTech-SYSU dataset for automated exudate detection and diabetic retinopathy grading, Sci Data 2020",
                           modality="fundus_photography", site="Eye / retina", family="eye", stratum="other_modality"),
    "fetal_planes": dict(license="CC BY 4.0 (FETAL_PLANES_DB, Zenodo 3904280)", attribution="Burgos-Artizzu XP et al., Evaluation of deep convolutional neural networks for automatic classification of common maternal fetal ultrasound planes, Sci Rep 2020",
                         modality="ultrasound", site=None, family="pelvis", stratum="body_context"),
    "focus7d_us": dict(license="CC BY 4.0 (FOCUS-7D, figshare 31338496; prospective Fatty-Liver subset only)", attribution="FOCUS-7D: foundational cross-organ ultrasound set for 7 diseases, figshare 2026",
                       modality="ultrasound", site=None, family="abdomen", stratum="body_context"),
    "camus_echo": dict(license="CC BY-NC-SA 4.0 (CAMUS; non-commercial, share-alike: REVIEW)", attribution="Leclerc S et al., Deep learning for segmentation using an open large-scale dataset in 2D echocardiography, IEEE TMI 2019",
                       modality="ultrasound", site="Heart", family="thorax", stratum="body_context"),
    # --- MRI batch (2026-09-23 13:00 EDT, "我们现在缺少MRI的图像"): one native-plane middle slice per DICOM / NIfTI stack, no reformatting ---
    "tcia_mri": dict(license=None, attribution="The Cancer Imaging Archive (Clark K et al., J Digit Imaging 2013); collection cited per row",
                     modality="mri", site=None, family=None, stratum="body_context"),
    "lumbar_spine_mri": dict(license="CC BY 4.0 (Lumbar Spine MRI Dataset, Mendeley Data k57fr854j2 v2)", attribution="Sudirman S et al., Lumbar Spine MRI Dataset, Mendeley Data 2019, doi:10.17632/k57fr854j2.2",
                             modality="mri", site="Lumbar spine", family="musculoskeletal", stratum="body_context"),
    "acdc_mri": dict(license="CC BY-NC-SA 4.0 (ACDC; non-commercial, share-alike: REVIEW)", attribution="Bernard O et al., Deep learning techniques for automatic MRI cardiac multi-structures segmentation and diagnosis (ACDC), IEEE TMI 2018",
                     modality="mri", site="Heart", family="thorax", stratum="body_context"),
}
FRAC_PARTS = {"hand": ("Joints / extremities", "musculoskeletal"), "leg": ("Joints / extremities", "musculoskeletal"),
              "hip": ("Pelvis / hip", "pelvis"), "shoulder": ("Joints / extremities", "musculoskeletal")}
ORTHO_SITES = {"elbow": "Elbow", "humerus": "Humerus / upper arm", "radius": "Forearm", "ulna": "Forearm", "carpal": "Wrist / hand",
               "metacarpal": "Wrist / hand", "finger": "Wrist / hand", "shoulder": "Shoulder", "femur": "Femur / thigh", "tibia": "Lower leg",
               "fibula": "Lower leg", "knee": "Knee", "calcaneus": "Ankle / foot", "foot": "Ankle / foot", "tarsal": "Ankle / foot",
               "metatarsal": "Ankle / foot", "hip join": "Pelvis / hip"}
ORTHO_PICK = ["knee", "knee", "knee", "femur", "femur", "tibia", "tibia", "elbow", "elbow", "shoulder", "hip join", "radius", "humerus", "carpal"]
FETAL_SITES = {"Fetal brain": "Fetal brain (obstetric)", "Fetal abdomen": "Fetal abdomen (obstetric)", "Fetal femur": "Fetal femur (obstetric)",
               "Fetal thorax": "Fetal thorax (obstetric)", "Maternal cervix": "Uterine cervix (obstetric)"}
FOCUS_SUBSETS = {"Fatty-Liver": "Liver"}  # the Appendix subset is full machine screenshots with an "Abdomen" text overlay: excluded


def dicom_to_png(src, dst, window=None):
    """One DICOM slice -> 8-bit PNG (percentile stretch, or a (center, width) HU window when given)."""
    import pydicom
    ds = pydicom.dcmread(str(src))
    arr = ds.pixel_array.astype(np.float32)
    slope, icpt = float(getattr(ds, "RescaleSlope", 1) or 1), float(getattr(ds, "RescaleIntercept", 0) or 0)
    arr = arr * slope + icpt
    if window:
        c, w = window
        lo, hi = c - w / 2, c + w / 2
    else:
        lo, hi = np.percentile(arr, [1, 99.5])
    arr = np.clip((arr - lo) / max(1e-6, hi - lo), 0, 1) * 255
    if str(getattr(ds, "PhotometricInterpretation", "")) == "MONOCHROME1":
        arr = 255 - arr
    Image.fromarray(arr.astype(np.uint8)).save(dst)
    return dst


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def unzip(z, dst):
    """Extract once; a corrupt or non-zip download is reported and the source skipped (returns None)."""
    dst.mkdir(parents=True, exist_ok=True)
    if not any(dst.iterdir()):
        try:
            with zipfile.ZipFile(z) as zf:
                zf.extractall(dst)
        except zipfile.BadZipFile:
            print(f"SKIP {z.name}: not a zip file (download returned something else)")
            return None
    return dst


def pick(files, n):
    files = sorted(files)
    RNG.shuffle(files)
    return files[:n]


def candidates(raw, per):
    out = []
    if (raw / "nlm_cxr").is_dir():
        files = sorted((raw / "nlm_cxr").glob("*.png"))
        mc = [f for f in files if f.name.startswith("MCUCXR")][: per // 2 + 1]
        chn = [f for f in files if f.name.startswith("CHNCXR")][: per - len(mc)]
        out += [("nlm_cxr", f, f.stem, {}) for f in mc + chn]
    if (raw / "kvasir_seg" / "kvasir-seg.zip").exists():
        d = unzip(raw / "kvasir_seg" / "kvasir-seg.zip", raw / "kvasir_seg" / "x")
        files = [f for f in d.rglob("images/*.jpg")] if d else []
        big = [f for f in files if min(Image.open(f).size) >= 900]
        out += [("kvasir_seg", f, f.stem, {}) for f in pick(big or files, per)]
    if (raw / "arcade" / "arcade.zip").exists():
        d = unzip(raw / "arcade" / "arcade.zip", raw / "arcade" / "x")
        files = [f for f in d.rglob("*.png") if "images" in f.parts and "syntax" in str(f)] if d else []
        out += [("arcade", f, f.stem, {}) for f in pick(files, per)]
    if (raw / "hc18" / "training_set.zip").exists():
        d = unzip(raw / "hc18" / "training_set.zip", raw / "hc18" / "x")
        files = [f for f in d.rglob("*.png") if "Annotation" not in f.name] if d else []
        out += [("hc18", f, f.stem, {}) for f in pick(files, per)]
    if (raw / "fracatlas" / "FracAtlas.zip").exists():
        d = unzip(raw / "fracatlas" / "FracAtlas.zip", raw / "fracatlas" / "x")
        meta = {}
        for csvp in (d.rglob("dataset.csv") if d else []):
            with open(csvp, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    meta[r.get("image_id")] = r
        files = [f for f in d.rglob("*.jpg") if "Non_fractured" in str(f)] if d else []
        chosen = []
        for part in ("hand", "leg", "hip", "shoulder"):
            fs = [f for f in files if str(meta.get(f.name, {}).get(part, "0")) == "1"]
            chosen += pick(fs, max(3, per // 4))
        out += [("fracatlas", f, f.stem, {"part": next((p for p in FRAC_PARTS if str(meta.get(f.name, {}).get(p, "0")) == "1"), "other")}) for f in chosen[:per + 4]]
    if (raw / "brain_tumor_figshare").is_dir() and list((raw / "brain_tumor_figshare").glob("*.zip")):
        import h5py
        d = unzip(next((raw / "brain_tumor_figshare").glob("*.zip")), raw / "brain_tumor_figshare" / "x")
        mats = pick(list(d.rglob("*.mat")), per * 3) if d else []
        png_dir = raw / "brain_tumor_figshare" / "png"
        png_dir.mkdir(exist_ok=True)
        got = 0
        for m in mats:
            try:
                with h5py.File(m, "r") as h:
                    img = np.array(h["cjdata"]["image"], dtype=np.float32)
            except Exception:  # noqa: BLE001
                continue
            if min(img.shape) < 400:
                continue
            lo, hi = np.percentile(img, [0.5, 99.5])
            arr = np.clip((img - lo) / max(1e-6, hi - lo), 0, 1) * 255
            p = png_dir / (m.stem + ".png")
            Image.fromarray(arr.astype(np.uint8)).save(p)
            out.append(("brain_tumor_figshare", p, m.stem, {}))
            got += 1
            if got >= per:
                break
    if (raw / "dentex" / "validation_data.zip").exists():
        d = unzip(raw / "dentex" / "validation_data.zip", raw / "dentex" / "x")
        files = [f for f in d.rglob("*") if f.suffix.lower() in (".png", ".jpg", ".jpeg")] if d else []
        out += [("dentex", f, f.stem, {}) for f in pick(files, per)]
    if (raw / "busi" / "Dataset_BUSI.zip").exists():
        d = unzip(raw / "busi" / "Dataset_BUSI.zip", raw / "busi" / "x")
        files = [f for f in d.rglob("*.png") if "normal" in str(f).lower() and "mask" not in f.name.lower()] if d else []
        out += [("busi", f, re.sub(r"[^A-Za-z0-9_-]", "_", f.stem), {}) for f in pick(files, per)]
    if (raw / "nuinsseg" / "NuInsSeg.zip").exists():
        d = unzip(raw / "nuinsseg" / "NuInsSeg.zip", raw / "nuinsseg" / "x")
        files = [f for f in d.rglob("*.png") if "tissue images" in str(f).lower()] if d else []
        out += [("nuinsseg", f, f.parent.parent.name.replace(" ", "_") + "__" + f.stem, {"organ": f.parent.parent.name}) for f in pick(files, per)]
    if (raw / "isic_cc0").is_dir():
        out += [("isic_cc0", f, f.stem, {}) for f in sorted((raw / "isic_cc0").glob("*.jpg"))[:per + 3]]
    # --- second batch ---
    if (raw / "cbis_ddsm").is_dir():
        out += [("cbis_ddsm", f, f.stem, {}) for f in sorted((raw / "cbis_ddsm").glob("*.png"))[:per]]
    if (raw / "orthofrac_xr" / "OrthoFrac-XR.zip").exists():
        d = unzip(raw / "orthofrac_xr" / "OrthoFrac-XR.zip", raw / "orthofrac_xr" / "x")
        rows = []
        for csvp in (d.rglob("Bone_metadata.csv") if d else []):
            with open(csvp, encoding="utf-8-sig") as f:
                rows = [r for r in csv.DictReader(f) if r.get("fracture_type") == "non_fracture"]
        by_bone = {}
        for r in rows:
            by_bone.setdefault(r["bone_type"], []).append(r)
        used = set()
        for bone in ORTHO_PICK[:per + 2]:
            cands = [r for r in by_bone.get(bone, []) if r["id"] not in used]
            if not cands:
                continue
            r = pick([c["id"] for c in cands], 1)[0]
            used.add(r)
            fp = next(iter(d.rglob(r + ".jpg")), None)
            if fp:
                out.append(("orthofrac_xr", fp, r, {"bone": bone}))
    if (raw / "tn5000" / "TN5000_forReview.zip").exists():
        d = unzip(raw / "tn5000" / "TN5000_forReview.zip", raw / "tn5000" / "x")
        files = [f for f in d.rglob("JPEGImages/*.jpg")] if d else []
        out += [("tn5000", f, f.stem, {}) for f in pick(files, per)]
    if (raw / "phe_sich_ct" / "PHE-SICH-CT-IDS.zip").exists():
        d = unzip(raw / "phe_sich_ct" / "PHE-SICH-CT-IDS.zip", raw / "phe_sich_ct" / "x")
        per_patient = {}
        for f in (d.rglob("SubdatasetC_PNG/set/*/*.png") if d else []):
            per_patient.setdefault(f.parent.name, []).append(f)
        for pat in pick(list(per_patient), per):
            fs = sorted(per_patient[pat])
            f = fs[len(fs) // 2]  # the middle slice of the patient's exported stack (hematoma level)
            out.append(("phe_sich_ct", f, f.stem, {}))
    if (raw / "covid_ct_rate" / "COVID-CT-Rate.zip").exists():
        d = unzip(raw / "covid_ct_rate" / "COVID-CT-Rate.zip", raw / "covid_ct_rate" / "x")
        per_patient = {}
        for f in (d.rglob("*.dcm") if d else []):
            per_patient.setdefault(f.parent.name, []).append(f)
        png_dir = raw / "covid_ct_rate" / "png"
        png_dir.mkdir(exist_ok=True)
        for pat in pick(list(per_patient), per):
            fs = sorted(per_patient[pat])
            src = fs[len(fs) // 2]
            try:
                p = dicom_to_png(src, png_dir / (src.stem + ".png"), window=(-600, 1500))
            except Exception as e:  # noqa: BLE001
                print(f"SKIP {src.name}: {e}")
                continue
            out.append(("covid_ct_rate", p, src.stem, {}))
    if (raw / "kidneystone_ct" / "x").is_dir():
        files = [f for f in (raw / "kidneystone_ct" / "x").rglob("*.jpg") if "Negative" in f.parts]
        png_dir = raw / "kidneystone_ct" / "png"
        png_dir.mkdir(exist_ok=True)
        for f in pick(files, per):
            im = Image.open(f).convert("L")  # the exported slices carry a thin red ruler on the left and bottom edges: crop 12 px all round
            w, h = im.size
            p = png_dir / ("neg_" + f.stem + ".png")
            im.crop((12, 12, w - 12, h - 12)).save(p)
            out.append(("kidneystone_ct", p, "neg_" + f.stem, {}))
    if (raw / "sustech_fundus" / "sustech_sysu.zip").exists():
        d = unzip(raw / "sustech_fundus" / "sustech_sysu.zip", raw / "sustech_fundus" / "x")
        files = [f for f in d.rglob("originalImages/*.jpg")] if d else []
        out += [("sustech_fundus", f, f.stem, {}) for f in pick(files, per)]
    if (raw / "fetal_planes" / "FETAL_PLANES_ZENODO.zip").exists():
        d = unzip(raw / "fetal_planes" / "FETAL_PLANES_ZENODO.zip", raw / "fetal_planes" / "x")
        by_plane = {}
        for csvp in (d.rglob("*.csv") if d else []):
            text = csvp.read_text(encoding="utf-8-sig", errors="replace")
            delim = ";" if text.splitlines()[0].count(";") > text.splitlines()[0].count(",") else ","
            for r in csv.DictReader(io.StringIO(text), delimiter=delim):
                r = {k.strip(): (v or "").strip() for k, v in r.items() if k}
                if r.get("Plane") in FETAL_SITES:
                    by_plane.setdefault(r["Plane"], []).append(r["Image_name"])
        want = max(2, per // len(FETAL_SITES))
        for plane, ids in by_plane.items():
            for iid in pick(ids, want):
                fp = next(iter(d.rglob(iid + ".png")), None)
                if fp:
                    out.append(("fetal_planes", fp, iid, {"plane": plane}))
    if (raw / "focus7d_us" / "FOCUS-7D_Public.zip").exists():
        d = unzip(raw / "focus7d_us" / "FOCUS-7D_Public.zip", raw / "focus7d_us" / "x")
        for sub in FOCUS_SUBSETS:
            files = [f for f in d.rglob(f"classification/{sub}/0/*.png")] if d else []  # class 0 = normal liver
            out += [("focus7d_us", f, f"{sub}_{f.stem}", {"subset": sub}) for f in pick(files, per)]
    if (raw / "camus_echo").is_dir():
        out += [("camus_echo", f, f.stem, {}) for f in sorted((raw / "camus_echo").glob("*.png"))[:per]]
    # --- MRI batch ---
    if (raw / "tcia_mri" / "manifest.json").exists():
        man = json.loads((raw / "tcia_mri" / "manifest.json").read_text(encoding="utf-8"))
        per_coll = {}
        for m in man["images"]:
            per_coll.setdefault(m["collection"], []).append(m)
        for coll, ms in per_coll.items():
            for m in ms[: max(3, per // len(per_coll) + 1)]:
                out.append(("tcia_mri", raw / "tcia_mri" / m["file"], re.sub(r"[^A-Za-z0-9_-]", "_", m["file"].rsplit(".", 1)[0])[:70],
                            {"site": m["site"], "family": m["family"], "license": m["license"], "collection": coll, "series": m.get("description")}))
    if (raw / "lumbar_spine_mri" / "png" / "manifest.json").exists():
        man = json.loads((raw / "lumbar_spine_mri" / "png" / "manifest.json").read_text(encoding="utf-8"))
        out += [("lumbar_spine_mri", raw / "lumbar_spine_mri" / "png" / m["file"], m["file"].rsplit(".", 1)[0], {"plane": m["plane"]}) for m in man["images"][:per]]
    if (raw / "acdc_mri").is_dir():
        out += [("acdc_mri", f, f.stem, {}) for f in sorted((raw / "acdc_mri").glob("*.png"))[:per]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-source", type=int, default=12)
    ap.add_argument("--vlm-read", type=Path, default=None,
                    help="vlm_read_donors_v3.py jsonl; default <out>/vlm_read_v3_gpt-5.jsonl when present. Rows the reader cannot place "
                         f"(family wrong, or not identifiable, or confidence < {ANATOMY_CONF}) are marked swap_use=modality_only")
    a = ap.parse_args()
    vlm_path = a.vlm_read or (a.out / "vlm_read_v3_gpt-5.jsonl")
    vlm = {}
    if vlm_path.exists():
        for line in vlm_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                vlm[rec["image_id"]] = rec
    donors_dir = a.out / "donors_v3"
    donors_dir.mkdir(parents=True, exist_ok=True)
    # reviewer vetoes: <out>/vetoes_v3.json = {"sources": [...], "image_ids": [...], "reasons": {...}}; vetoed rows are dropped
    # from donors_v3/ and the review page and listed under "vetoed" in candidates_v3.json
    vetoes = {"sources": [], "image_ids": [], "reasons": {}}
    vp = a.out / "vetoes_v3.json"
    if vp.exists():
        vetoes.update(json.loads(vp.read_text(encoding="utf-8")))
    vetoed = []
    rows = []
    for src, path, sid, extra in candidates(a.raw, a.per_source):
        meta = SOURCES[src]
        image_id = f"{src}__{sid}"
        if src in vetoes["sources"] or image_id in vetoes["image_ids"]:
            vetoed.append({"image_id": image_id, "reason": vetoes["reasons"].get(image_id) or vetoes["reasons"].get(src, "vetoed")})
            continue
        im = Image.open(path)
        w, h = im.size
        if min(w, h) < (200 if meta["modality"] == "mri" else 300):  # MRI acquisition matrices are 192-512 px: native, not "low-res"
            continue
        ext = ".png" if path.suffix.lower() == ".png" else ".jpg"
        dst = donors_dir / src / (image_id + ext)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)
        site, fam = meta["site"], meta["family"]
        if src == "fracatlas":
            site, fam = FRAC_PARTS.get(extra.get("part"), ("Joints / extremities", "musculoskeletal"))
        if src == "nuinsseg":
            site, fam = extra.get("organ"), "histology"
        if src == "orthofrac_xr":
            bone = extra.get("bone", "")
            site, fam = ORTHO_SITES.get(bone, "Joints / extremities"), ("pelvis" if bone == "hip join" else "musculoskeletal")
        if src == "fetal_planes":
            site = FETAL_SITES.get(extra.get("plane"), "Obstetric")
        if src == "focus7d_us":
            site = FOCUS_SUBSETS.get(extra.get("subset"), "Abdomen")
        lic, attr = meta["license"], meta["attribution"]
        if src == "tcia_mri":
            site, fam, lic = extra["site"], extra["family"], extra["license"]
            attr = f"{attr}; {extra['collection']} series '{extra.get('series')}'"
        if src == "lumbar_spine_mri":
            site = f"Lumbar spine ({extra.get('plane')} T2)"
        row = dict(image_id=image_id, source_dataset=src, source_id=sid, license=lic, attribution=attr,
                   gt_modality=meta["modality"], gt_site=site, gt_site_family=fam, gt_laterality="not_stated", stratum=meta["stratum"],
                   local_path=str(dst.relative_to(a.out)).replace("\\", "/"), width=w, height=h, sha256=sha256(dst), status="candidate")
        v = vlm.get(image_id)
        if v:
            ans = v.get("answer", {})
            row.update(vlm_model=v.get("model"), vlm_region=ans.get("region"), vlm_organ=ans.get("organ"), vlm_family_ok=bool(v.get("family_ok")),
                       vlm_identifiable=bool(v.get("identifiable")), vlm_conf=round(float(v.get("confidence") or 0), 2),
                       swap_use="modality+anatomy" if (v.get("family_ok") and v.get("identifiable") and float(v.get("confidence") or 0) >= ANATOMY_CONF) else "modality_only")
        else:
            row.update(swap_use="unread")
        rows.append(row)
    (a.out / "candidates_v3.json").write_text(json.dumps({"built": "2026-09-23", "n": len(rows), "images": rows, "vetoed": vetoed}, indent=1), encoding="utf-8")
    if vetoed:
        print(f"vetoed: {len(vetoed)} ({', '.join(sorted({v['reason'] for v in vetoed}))})")
    # review page: one section per source (license + attribution once), summary table by cell at the top
    by_src = {}
    for r in rows:
        by_src.setdefault(r["source_dataset"], []).append(r)
    order = [s for s in SOURCES if s in by_src]
    trs = []
    for s in order:
        rs = by_src[s]
        lic = rs[0]["license"]
        flag = " class='nc'" if "NC" in lic else ""
        cells = sorted({(r["gt_modality"], str(r["gt_site_family"])) for r in rs})
        n_anat = sum(r.get("swap_use") == "modality+anatomy" for r in rs)
        anat = f"{n_anat}/{len(rs)}" if any(r.get("swap_use") != "unread" for r in rs) else "–"
        trs.append(f"<tr{flag}><td>{html.escape(s)}</td><td>{html.escape(rs[0]['gt_modality'])}</td><td>{html.escape(', '.join(sorted({str(r['gt_site']) for r in rs})))}</td>"
                   f"<td>{html.escape(', '.join(sorted({c[1] for c in cells})))}</td><td class='n'>{len(rs)}</td><td class='n'>{anat}</td><td>{html.escape(lic)}</td></tr>")
    sections = []
    for s in order:
        rs = by_src[s]
        cards = []
        for r in rs:
            im = Image.open(a.out / r["local_path"]).convert("RGB")
            im.thumbnail((520, 520))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=80)
            uri = "data:image/jpeg;base64," + __import__("base64").b64encode(buf.getvalue()).decode()
            if r.get("swap_use") == "modality+anatomy":
                tag = f"<span class='ok'>anatomy OK · GPT-5 {html.escape(str(r.get('vlm_region')))} {r.get('vlm_conf')}</span>"
            elif r.get("swap_use") == "modality_only":
                tag = f"<span class='mo'>modality only · GPT-5 read {html.escape(str(r.get('vlm_region')))} / {html.escape(str(r.get('vlm_organ')))[:40]} {r.get('vlm_conf')}</span>"
            else:
                tag = "<span class='mo'>not read yet</span>"
            cards.append(f"<figure><img src='{uri}' alt=''><figcaption><b>{html.escape(r['image_id'])}</b><br>{html.escape(r['gt_modality'])} · {html.escape(str(r['gt_site']))} · {html.escape(str(r['gt_site_family']))} · {r['width']}x{r['height']}<br>{tag}</figcaption></figure>")
        lic = rs[0]["license"]
        sections.append(f"<section id='{html.escape(s)}'><h2>{html.escape(s)} <span class='n'>{len(rs)}</span></h2>"
                        f"<p class='meta'{' style=\"color:var(--warn)\"' if 'NC' in lic else ''}>{html.escape(lic)} — {html.escape(rs[0]['attribution'])}</p><div class='grid'>{''.join(cards)}</div></section>")
    page = ("<title>Donor bank v3 candidates</title>"
            "<style>:root{--bg:#faf9f6;--fg:#1e1d1a;--mute:#6b675f;--line:#d9d5cc;--card:#ffffff;--warn:#a8451c}"
            "@media (prefers-color-scheme: dark){:root:not([data-theme=\"light\"]){--bg:#171614;--fg:#ece9e2;--mute:#a19c92;--line:#3a3833;--card:#211f1c;--warn:#f0a070}}"
            ":root[data-theme=\"dark\"]{--bg:#171614;--fg:#ece9e2;--mute:#a19c92;--line:#3a3833;--card:#211f1c;--warn:#f0a070}"
            "body{background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif;padding-inline:16px;padding-block:20px;max-width:1400px;margin:0 auto}"
            "h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 2px;border-top:1px solid var(--line);padding-top:14px}"
            ".sub{color:var(--mute);margin:0 0 14px}.meta{color:var(--mute);font-size:12px;margin:0 0 8px}"
            "table{border-collapse:collapse;font-size:13px}td,th{border-bottom:1px solid var(--line);padding:4px 10px;text-align:left;vertical-align:top}"
            "th{color:var(--mute);font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:.04em}td.n{text-align:right;font-variant-numeric:tabular-nums}tr.nc td{color:var(--warn)}"
            ".wrap{overflow-x:auto}.grid{display:flex;flex-wrap:wrap;gap:10px}figure{margin:0;width:330px;max-width:100%;background:var(--card);border:1px solid var(--line);padding:6px}"
            "img{display:block;width:100%;height:auto;max-height:330px;object-fit:contain;background:#000}figcaption{font-size:11px;line-height:1.35;margin-top:4px;word-break:break-all}"
            "span.n{color:var(--mute);font-weight:400;font-size:13px}span.ok{color:#2f7a3d}span.mo{color:var(--warn)}"
            ":root[data-theme=\"dark\"] span.ok{color:#7fd08f}@media (prefers-color-scheme: dark){:root:not([data-theme=\"light\"]) span.ok{color:#7fd08f}}</style>"
            f"<h1>Donor bank v3 candidates ({len(rows)})</h1><p class='sub'>Public 2D sources, native images (MRI: one native-plane middle slice per stack). Veto by image_id. "
            f"Rows in orange carry a non-commercial licence. 'anatomy OK' = GPT-5 named the right body region from the image alone with confidence ≥ {ANATOMY_CONF}; "
            "'modality only' donors serve MODALITY swaps but not ANATOMY swaps.</p>"
            f"<div class='wrap'><table><thead><tr><th>source</th><th>modality</th><th>site</th><th>family</th><th>n</th><th>anatomy OK</th><th>licence</th></tr></thead><tbody>{''.join(trs)}</tbody></table></div>"
            + "".join(sections))
    (a.out / "candidates_v3_review.html").write_text(page, encoding="utf-8")
    by = {}
    for r in rows:
        by[(r["gt_modality"], r["gt_site_family"])] = by.get((r["gt_modality"], r["gt_site_family"]), 0) + 1
    print("candidates:", len(rows))
    for k, v in sorted(by.items()):
        n_anat = sum(r.get("swap_use") == "modality+anatomy" for r in rows if (r["gt_modality"], r["gt_site_family"]) == k)
        print(f"  {k[0]:14s} {str(k[1]):16s} {v:3d}   anatomy-usable {n_anat}")


if __name__ == "__main__":
    main()
