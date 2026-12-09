"""Donor bank v3: a few MRI slices per body region from public TCIA collections through the NBIA REST API (no login).

    python baselines/fetch_tcia_mri_v3.py --out <raw dir>/tcia_mri [--per-collection 3]

For each collection: list MR series (getSeries), keep short anatomical series (12..80 images, axial / sagittal T1 or T2, no
localizer / calibration / diffusion / subtraction / PET-aligned volumes), one series per patient, download the series zip
(getImage), keep ONLY the middle slice by InstanceNumber (native acquisition plane, no reformatting) and write it as an 8-bit
PNG (0.5-99.5 percentile stretch) plus a manifest with SeriesInstanceUID, PatientID, SeriesDescription and the collection licence.
"""
import argparse
import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pydicom
from PIL import Image

NBIA = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
HDR = {"User-Agent": "Mozilla/5.0"}
BAD = re.compile(r"loc|calib|adc|dwi|diff|sub|mip|align|reform|pjn|realtime|screen|asset|dyn|multiphase|vibrant|dce|b\d{3}|apparent|trace|ser\b|pe\d", re.I)
COLLECTIONS = {
    # collection: (preferred description regex, site, family, licence)
    "TCGA-LIHC": (r"ax|axial|tra", "Liver", "abdomen", "CC BY 3.0 (TCIA TCGA-LIHC)"),
    "TCGA-KIRC": (r"axial t2|axial t1|ax t2|ax t1", "Kidney", "abdomen", "CC BY 3.0 (TCIA TCGA-KIRC)"),
    "QIN-PROSTATE-Repeatability": (r"t2 weighted axial", "Prostate / pelvis", "pelvis", "CC BY 3.0 (TCIA QIN-PROSTATE-Repeatability)"),
    "TCGA-BRCA": (r"ax stir|ax t2|ax t1|axial t2|axial t1|sag t2|sag t1", "Breast / axilla", "thorax", "CC BY 3.0 (TCIA TCGA-BRCA)"),
    "Soft-tissue-Sarcoma": (r"axial|ax stir|ax t1|ax t2|sag|cor", "Extremity soft tissue (thigh / leg / arm)", "musculoskeletal", "CC BY 3.0 (TCIA Soft-tissue-Sarcoma)"),
}


def get(url, timeout=600):
    return urllib.request.urlopen(urllib.request.Request(url, headers=HDR), timeout=timeout).read()


def series_for(coll, prefer, per):
    d = json.loads(get(f"{NBIA}/getSeries?Collection={coll}&Modality=MR", 120))
    ok = []
    for s in d:
        desc = (s.get("SeriesDescription") or "").strip()
        n = int(s.get("ImageCount") or 0)
        if not (12 <= n <= 80) or BAD.search(desc) or not re.search(prefer, desc, re.I):
            continue
        ok.append(s)
    ok.sort(key=lambda s: (s["PatientID"], -int(s.get("ImageCount") or 0)))
    seen, picked = set(), []
    for s in ok:
        if s["PatientID"] in seen:
            continue
        seen.add(s["PatientID"])
        picked.append(s)
        if len(picked) >= per:
            break
    return picked, len(d), len(ok)


def middle_slice_png(zip_bytes, dst):
    z = zipfile.ZipFile(io.BytesIO(zip_bytes))
    dcms = []
    for name in z.namelist():
        if name.lower().endswith(".dcm"):
            ds = pydicom.dcmread(io.BytesIO(z.read(name)), stop_before_pixels=True)
            dcms.append((int(getattr(ds, "InstanceNumber", 0) or 0), name))
    if not dcms:
        raise RuntimeError("no dcm in series zip")
    dcms.sort()
    name = dcms[len(dcms) // 2][1]
    ds = pydicom.dcmread(io.BytesIO(z.read(name)))
    arr = ds.pixel_array.astype(np.float32)
    if arr.ndim == 3:
        arr = arr[arr.shape[0] // 2]
    lo, hi = np.percentile(arr, [0.5, 99.5])
    arr = np.clip((arr - lo) / max(1e-6, hi - lo), 0, 1) * 255
    if str(getattr(ds, "PhotometricInterpretation", "")) == "MONOCHROME1":
        arr = 255 - arr
    Image.fromarray(arr.astype(np.uint8)).save(dst)
    return {"rows": int(ds.Rows), "cols": int(ds.Columns), "n_slices": len(dcms), "instance": dcms[len(dcms) // 2][0],
            "orientation": [round(float(x), 2) for x in getattr(ds, "ImageOrientationPatient", [])] or None,
            "body_part": str(getattr(ds, "BodyPartExamined", "")), "sequence": str(getattr(ds, "SeriesDescription", ""))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-collection", type=int, default=3)
    ap.add_argument("--collections", default=",".join(COLLECTIONS))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    mp = a.out / "manifest.json"
    manifest = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {"images": []}
    done = {m["series_uid"] for m in manifest["images"]}
    for coll in a.collections.split(","):
        prefer, site, family, licence = COLLECTIONS[coll]
        try:
            picked, n_all, n_ok = series_for(coll, prefer, a.per_collection)
        except Exception as e:  # noqa: BLE001
            print(f"{coll}: getSeries failed: {e}")
            continue
        print(f"{coll}: {n_all} MR series, {n_ok} eligible, picked {len(picked)}")
        for s in picked:
            if s["SeriesInstanceUID"] in done:
                continue
            slug = re.sub(r"[^A-Za-z0-9]+", "_", f"{coll}__{s['PatientID']}__{s.get('SeriesDescription','')}").strip("_")[:90]
            dst = a.out / (slug + ".png")
            try:
                info = middle_slice_png(get(f"{NBIA}/getImage?SeriesInstanceUID={s['SeriesInstanceUID']}"), dst)
            except Exception as e:  # noqa: BLE001
                print(f"  fail {slug}: {str(e)[:90]}")
                continue
            manifest["images"].append({"file": dst.name, "collection": coll, "patient": s["PatientID"], "series_uid": s["SeriesInstanceUID"],
                                       "description": s.get("SeriesDescription"), "site": site, "family": family, "license": licence, **info})
            mp.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
            print(f"  ok {dst.name} {info['cols']}x{info['rows']} slice {info['instance']}/{info['n_slices']}")
    print("total", len(manifest["images"]))


if __name__ == "__main__":
    main()
