"""Donor bank v3 recognisability check: can a strong VLM name the modality and the body region of each donor from the image alone?

    python baselines/vlm_read_donors_v3.py --bank <bank dir> [--model gpt-5] [--sources ultrasound-only|all] [--workers 8]

Reads <bank>/candidates_v3.json, sends every candidate (long side <= 1024 px) to the OpenAI model with a fixed taxonomy, writes
<bank>/vlm_read_v3_<model>.jsonl (resumable) and <bank>/vlm_read_v3_<model>_summary.md: per source, modality agreement, site-family
agreement, the model's own "anatomy identifiable" verdict and its mean confidence. A donor whose anatomy the reader cannot name is
unusable for an ANATOMY swap (the gate cannot be expected to see a mismatch the reader cannot see) and is kept for MODALITY swaps only.
"""
import argparse
import base64
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

REGIONS = ["brain", "head_neck", "thyroid_neck", "chest_lungs", "heart", "breast", "abdomen", "gastrointestinal_lumen",
           "pelvis_prostate_bladder", "obstetric_fetal", "spine", "upper_limb", "lower_limb", "eye", "skin", "tissue_microscopy", "unknown"]
MODALITIES = ["xray", "mammography", "ct", "mri", "ultrasound", "angiography", "nuclear", "endoscopy", "fundus", "dermoscopy_or_clinical_photo",
              "histopathology", "other"]
REGION_FAMILY = {"brain": "neuro", "head_neck": "head_neck", "thyroid_neck": "head_neck", "chest_lungs": "thorax", "heart": "thorax", "breast": "thorax",
                 "abdomen": "abdomen", "gastrointestinal_lumen": "abdomen", "pelvis_prostate_bladder": "pelvis", "obstetric_fetal": "pelvis",
                 "spine": "musculoskeletal", "upper_limb": "musculoskeletal", "lower_limb": "musculoskeletal", "eye": "eye", "skin": "skin",
                 "tissue_microscopy": "histology", "unknown": None}
MODALITY_GT = {"xray": {"xray", "mammography"}, "ct": {"ct"}, "mri": {"mri"}, "ultrasound": {"ultrasound"}, "angiography": {"angiography", "xray"},
               "endoscopy": {"endoscopy"}, "fundus_photography": {"fundus"}, "clinical_photo": {"dermoscopy_or_clinical_photo"},
               "histopathology": {"histopathology"}}
PROMPT = ("You are reading one medical image with no clinical context. Answer as strict JSON with keys: "
          f"modality (one of {MODALITIES}), region (one of {REGIONS}), organ (short free text, the specific organ or structure you see), "
          "anatomy_identifiable (true if the body region can be determined from this image alone, false if it could be several regions), "
          "confidence (0-1 for the region), reason (one sentence). Do not guess a region from habit: if an ultrasound or microscopy field could come from "
          "several organs, say region unknown or anatomy_identifiable false.")


def encode(path, max_side=1024):
    im = Image.open(path).convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def read_one(client, model, row, bank):
    uri = encode(bank / row["local_path"])
    kw = {}
    if model.startswith("gpt-5"):
        kw["reasoning_effort"] = "low"
    r = client.chat.completions.create(
        model=model, response_format={"type": "json_object"},
        messages=[{"role": "user", "content": [{"type": "text", "text": PROMPT}, {"type": "image_url", "image_url": {"url": uri, "detail": "high"}}]}],
        **kw)
    txt = r.choices[0].message.content
    try:
        ans = json.loads(txt)
    except json.JSONDecodeError:
        ans = {"parse_error": txt[:300]}
    fam = REGION_FAMILY.get(ans.get("region"))
    return {"image_id": row["image_id"], "source": row["source_dataset"], "gt_modality": row["gt_modality"], "gt_site": row["gt_site"],
            "gt_family": row["gt_site_family"], "model": model, "answer": ans,
            "modality_ok": ans.get("modality") in MODALITY_GT.get(row["gt_modality"], {row["gt_modality"]}),
            "family_ok": fam is not None and fam == row["gt_site_family"],
            "identifiable": bool(ans.get("anatomy_identifiable")), "confidence": float(ans.get("confidence") or 0),
            "usage": {"in": r.usage.prompt_tokens, "out": r.usage.completion_tokens}}


def summarise(recs, out_md, model):
    by = {}
    for r in recs:
        by.setdefault(r["source"], []).append(r)
    lines = [f"# VLM read of donor bank v3 candidates — {model}", "",
             "| source | gt modality x family | n | modality ok | family ok | identifiable (model) | mean conf | regions named |", "|---|---|---|---|---|---|---|---|"]
    tot = {"n": 0, "m": 0, "f": 0, "i": 0}
    for s, rs in sorted(by.items(), key=lambda kv: (kv[1][0]["gt_modality"], kv[0])):
        n = len(rs)
        m, f, i = sum(r["modality_ok"] for r in rs), sum(r["family_ok"] for r in rs), sum(r["identifiable"] for r in rs)
        conf = sum(r["confidence"] for r in rs) / n
        regs = {}
        for r in rs:
            regs[r["answer"].get("region")] = regs.get(r["answer"].get("region"), 0) + 1
        regs_s = ", ".join(f"{k} {v}" for k, v in sorted(regs.items(), key=lambda kv: -kv[1]))
        lines.append(f"| {s} | {rs[0]['gt_modality']} x {rs[0]['gt_family']} | {n} | {m}/{n} | {f}/{n} | {i}/{n} | {conf:.2f} | {regs_s} |")
        tot["n"] += n; tot["m"] += m; tot["f"] += f; tot["i"] += i
    lines.append(f"| **all** | | {tot['n']} | {tot['m']}/{tot['n']} | {tot['f']}/{tot['n']} | {tot['i']}/{tot['n']} | | |")
    lines += ["", "## Family misses", ""]
    for r in recs:
        if not r["family_ok"]:
            a = r["answer"]
            lines.append(f"- {r['image_id']}: gt {r['gt_modality']} / {r['gt_site']} ({r['gt_family']}) -> read {a.get('modality')} / {a.get('region')} / {a.get('organ')} "
                         f"(identifiable={a.get('anatomy_identifiable')}, conf {a.get('confidence')}): {a.get('reason')}")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:len(by) + 5]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--model", default="gpt-5")
    ap.add_argument("--sources", default="all", help="'all', 'ultrasound-only', or a comma list of source ids")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    import openai
    client = openai.OpenAI(api_key=C.env_value("OPENAI_API_KEY"))
    rows = json.loads((a.bank / "candidates_v3.json").read_text(encoding="utf-8"))["images"]
    if a.sources == "ultrasound-only":
        rows = [r for r in rows if r["gt_modality"] == "ultrasound"]
    elif a.sources != "all":
        keep = set(a.sources.split(","))
        rows = [r for r in rows if r["source_dataset"] in keep]
    out = a.bank / f"vlm_read_v3_{a.model}.jsonl"
    recs = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                recs[rec["image_id"]] = rec
    todo = [r for r in rows if r["image_id"] not in recs]
    print(f"{len(rows)} rows, {len(recs)} cached, {len(todo)} to read with {a.model}")
    if todo and not a.summary_only:
        with ThreadPoolExecutor(a.workers) as ex, open(out, "a", encoding="utf-8") as f:
            futs = {ex.submit(read_one, client, a.model, r, a.bank): r for r in todo}
            for i, fut in enumerate(as_completed(futs), 1):
                try:
                    rec = fut.result()
                except Exception as e:  # noqa: BLE001
                    print("fail", futs[fut]["image_id"], str(e)[:120])
                    continue
                recs[rec["image_id"]] = rec
                f.write(json.dumps(rec) + "\n")
                f.flush()
                if i % 20 == 0:
                    print(f"  {i}/{len(todo)}")
    ordered = [recs[r["image_id"]] for r in rows if r["image_id"] in recs]
    tok_in = sum(r["usage"]["in"] for r in ordered); tok_out = sum(r["usage"]["out"] for r in ordered)
    print(f"tokens in {tok_in:,} out {tok_out:,}")
    summarise(ordered, a.bank / f"vlm_read_v3_{a.model}_summary.md", a.model)


if __name__ == "__main__":
    main()
