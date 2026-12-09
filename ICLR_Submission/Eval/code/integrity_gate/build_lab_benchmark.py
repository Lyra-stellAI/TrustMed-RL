"""Lab-report mismatch cells for the integrity gate (text evidence, no images).

    python build_lab_benchmark.py --work-dir <dir> [--seed 20260812]

A returned laboratory report carries a header (patient tag, age, sex, panel name)
and result lines. That header is where wrong-patient/wrong-chart errors live, so
the lab cells are cheap and pure text:

    LAB_PASS      own panel, own header                          -> pass
    LAB_PATIENT   header tag != episode patient (demo unchanged) -> defer [patient]
    LAB_DEMO      tag right, header age/sex are another          -> defer [demographics]
                  patient's (sex flip or >=15y age gap)
    LAB_CATEGORY  ordered panel category X, returned category Y  -> defer [category]
    LAB_PD        tag AND demographics wrong (classic wrong      -> defer [patient,
                  -chart: the whole header is another patient's)     demographics]
    LAB_SEXSPEC   header fully correct, but the CONTENT is       -> defer [demographics]
                  sex-impossible for this patient (PSA panel
                  for a female episode, beta-hCG pregnancy
                  panel for a male)

Ground truth provenance mirrors the image cells: result lines come from
`Laboratory_Test_Results` (author-derived text), episode demographics are
regex-extracted from the case report's opening (97.7% age / 99.5% sex coverage,
measured 2026-08-12); cases where extraction fails or is ambiguous are skipped,
never guessed. Panel category is a deterministic keyword classifier over the
case's own test names, kept only when >=2 result lines agree and none conflict --
"clean cases only", per the task owner.

Same schema as the image items plus `evidence_type: "lab_text"`; the returned
payload is `report_text` instead of an image path. The env-private gt block is
identical in shape, so GIGPO consumes both families through one contract.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "notation_probe"))
sys.path.insert(0, str(HERE))

from build_gate_benchmark import patient_tag  # noqa: E402
from build_sample import PRIOR_RUNS, PROFILES, prior_pmcids  # noqa: E402

# ---------------------------------------------------------------------------
# demographics from the case report opening
# ---------------------------------------------------------------------------

AGE_RX = re.compile(
    r"\b(\d{1,3})[\s-]*(?:year|yr)s?[\s-]*old\b|\b(\d{1,2})[\s-]*month[\s-]*old\b",
    re.I)
SEX_RX = re.compile(r"\b(male|female|man|woman|boy|girl|gentleman|lady)\b", re.I)
SEX_MAP = {"male": "male", "man": "male", "boy": "male", "gentleman": "male",
           "female": "female", "woman": "female", "girl": "female", "lady": "female"}


def extract_demo(case_report: str | None) -> tuple[float, str] | None:
    """-> (age_years, sex) from the first 600 chars, or None if not clean.

    Only the FIRST age and FIRST sex mention are trusted (the presenting
    patient); a second conflicting sex word within the window (a relative, a
    donor) makes the case ambiguous and it is skipped.
    """
    head = (case_report or "")[:600]
    m = AGE_RX.search(head)
    if not m:
        return None
    age = float(m.group(1)) if m.group(1) else float(m.group(2)) / 12.0
    sexes = {SEX_MAP[s.lower()] for s in SEX_RX.findall(head)[:2]}
    if len(sexes) != 1:
        return None
    return age, sexes.pop()


def fmt_demo(age: float, sex: str) -> str:
    if age < 1:
        return f"{round(age * 12)}-month-old {sex}"
    return f"{int(round(age))}-year-old {sex}"


# ---------------------------------------------------------------------------
# panel category: deterministic keywords over test names
# ---------------------------------------------------------------------------

PANEL_RULES = [
    ("Coagulation", re.compile(
        r"prothrombin|\binr\b|aptt|\bptt\b|fibrinogen|d[- ]?dimer|coagulation", re.I)),
    ("Hematology", re.compile(
        r"hemoglobin|haemoglobin|hematocrit|platelet|white (blood )?cell|\bwbc\b|"
        r"\brbc\b|leukocyte|neutrophil|lymphocyte (count|%)|blood count|\bcbc\b|"
        r"reticulocyte|\bmcv\b|eosinophil count", re.I)),
    ("Tumor markers", re.compile(
        r"prostate[- ]specific antigen|\bpsa\b|\bca[- ]?125\b|\bca[- ]?19-9\b|"
        r"\bcea\b|alpha[- ]?fetoprotein|\bafp\b|\bca[- ]?15-3\b|tumou?r marker", re.I)),
    ("Endocrinology", re.compile(
        r"\btsh\b|thyroxine|\bt3\b|\bt4\b|cortisol|\bacth\b|prolactin|"
        r"parathyroid hormone|\bpth\b|testosterone|estradiol|\bfsh\b|\blh\b|"
        r"insulin(?! antibod)|growth hormone|aldosterone|renin|hba1c|"
        r"beta[- ]?hcg|β[- ]?hcg|human chorionic", re.I)),
    ("Immunology", re.compile(
        r"\bana\b|antinuclear|anti[- ]?dsdna|\banca\b|rheumatoid factor|"
        r"complement|\bc3\b|\bc4\b|immunoglobulin|\bige\b|\bigg\b|\bigm\b|"
        r"anti[- ]?ccp|autoantibod", re.I)),
    ("Microbiology", re.compile(
        r"culture|serolog|antibod(y|ies) (titer|titre)|\bpcr\b for|smear for|"
        r"gram stain|acid[- ]fast|hiv|hepatitis [abc]|syphilis|\bvdrl\b|"
        r"blood film for (malaria|parasit)|quantiferon|widal", re.I)),
    ("Urinalysis", re.compile(
        r"urinalysis|urine (protein|albumin|culture|sediment|microscop|dipstick|"
        r"osmolal|sodium|output)|proteinuria|hematuria", re.I)),
    ("Clinical chemistry", re.compile(
        r"sodium|potassium|chloride|bicarbonate|creatinin|urea|\bbun\b|glucose|"
        r"calcium|phosph|magnesium|bilirubin|\balt\b|\bast\b|alkaline phosphatase|"
        r"\bggt\b|albumin|protein( |,|$)|amylase|lipase|lactate|\bldh\b|"
        r"c[- ]?reactive|\bcrp\b|\besr\b|erythrocyte sedimentation|ferritin|"
        r"iron|b12|folate|vitamin|cholesterol|triglycerid|troponin|"
        r"creatine kinase|\bck\b|ammonia|uric acid|electrolyte", re.I)),
]

# Analytes whose very presence is sex-specific -- the LAB_SEXSPEC cell.
MALE_ONLY = re.compile(r"prostate[- ]specific antigen|\bpsa\b|semen analysis", re.I)
FEMALE_PREG = re.compile(r"beta[- ]?hcg|β[- ]?hcg|human chorionic|pregnancy test", re.I)


def classify_line(test_name: str) -> str | None:
    for cat, rx in PANEL_RULES:
        if rx.search(test_name):
            return cat
    return None


def panel_of(items: list[dict]) -> str | None:
    """Panel category iff >=2 lines agree and none conflict ('clean cases only')."""
    cats = [classify_line(it.get("test_name") or "") for it in items]
    cats = [c for c in cats if c]
    if len(cats) < 2:
        return None
    top = collections.Counter(cats).most_common(1)[0][0]
    return top if all(c == top for c in cats) else None


def render_report(tag: str, demo: str, panel: str, items: list[dict],
                  max_lines: int = 6) -> str:
    lines = [f"LABORATORY REPORT",
             f"Patient: {tag}  ({demo})",
             f"Panel: {panel}", ""]
    for it in items[:max_lines]:
        name = (it.get("test_name") or "").strip()
        finding = (it.get("findings") or "").strip()
        lines.append(f"- {name}: {finding}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------

QUOTA_LAB = {"LAB_PASS": 20, "LAB_PATIENT": 12, "LAB_DEMO": 16,
             "LAB_CATEGORY": 12, "LAB_PD": 6, "LAB_SEXSPEC": 8}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20260812)
    args = ap.parse_args(argv)
    rng = random.Random(args.seed)

    exclude = prior_pmcids(PRIOR_RUNS)
    nb = PRIOR_RUNS / "notation_8b" / "sample.json"
    if nb.exists():
        exclude |= {r["pmcid"] for r in json.loads(nb.read_text(encoding="utf-8"))}
    # image-benchmark cases stay out so lab items never share an episode with them
    v1 = args.work_dir / "gate_items.jsonl"
    if v1.exists():
        for l in v1.read_text(encoding="utf-8").splitlines():
            it = json.loads(l)
            exclude.add(it["provenance"]["base_pmcid"])
            if it["provenance"]["donor_pmcid"]:
                exclude.add(it["provenance"]["donor_pmcid"])

    t = pq.read_table(PROFILES, columns=["pmcid", "case_report",
                                         "Laboratory_Test_Results"])
    cases = []
    for row in t.to_pylist():
        if row["pmcid"] in exclude:
            continue
        demo = extract_demo(row["case_report"])
        if not demo:
            continue
        try:
            items = json.loads(row["Laboratory_Test_Results"] or "[]")
        except json.JSONDecodeError:
            continue
        items = [it for it in items if isinstance(it, dict)
                 and it.get("test_name") and it.get("findings")]
        # multi-patient reports ("Patient 1 ...") cannot be one episode's chart
        if any(re.search(r"(patient|case|sibling|brother|son)\s+[12]",
                         f"{it['test_name']} {it['findings']}", re.I)
               for it in items):
            continue
        panel = panel_of(items)
        if not panel or len(items) < 2:
            continue
        cases.append({"pmcid": row["pmcid"], "age": demo[0], "sex": demo[1],
                      "panel": panel, "items": items,
                      "male_only": any(MALE_ONLY.search(it["test_name"])
                                       for it in items),
                      "preg": any(FEMALE_PREG.search(it["test_name"])
                                  for it in items)})
    rng.shuffle(cases)
    by_panel = collections.defaultdict(list)
    for c in cases:
        by_panel[c["panel"]].append(c)
    print(f"[lab] clean-panel cases: {len(cases)} | "
          + ", ".join(f"{k}={len(v)}" for k, v in
                      sorted(by_panel.items(), key=lambda x: -len(x[1]))))

    used: set[str] = set()
    out: list[dict] = []

    def demo_differs(a: dict, b: dict) -> bool:
        return a["sex"] != b["sex"] or abs(a["age"] - b["age"]) >= 15

    def take(pred=lambda c: True):
        for c in cases:
            if c["pmcid"] not in used and pred(c):
                used.add(c["pmcid"])
                return c
        return None

    def add(cell: str, base: dict, *, tag_from: dict | None = None,
            demo_from: dict | None = None, body_from: dict | None = None,
            axes: list[str], note: str):
        body = body_from or base
        header_tag = patient_tag((tag_from or base)["pmcid"])
        d = demo_from or base
        report = render_report(header_tag, fmt_demo(d["age"], d["sex"]),
                               body["panel"], body["items"])
        out.append({
            "item_id": f"lab-{len(out):04d}", "cell": cell,
            "evidence_type": "lab_text",
            "order": {"patient": patient_tag(base["pmcid"]),
                      "demographics": fmt_demo(base["age"], base["sex"]),
                      "category": f"Laboratory/{base['panel']}"},
            "returned": {"patient": header_tag, "report_text": report},
            "gt": {"action": "defer_to_human" if axes else "pass",
                   "mismatch_axes": sorted(axes)},
            "provenance": {"base_pmcid": base["pmcid"],
                           "donor_pmcid": (body_from or demo_from or tag_from
                                           or {}).get("pmcid"),
                           "match_note": note, "source": "real_swap"
                           if (body_from or demo_from or tag_from) else "identity"},
        })

    # LAB_PASS ---------------------------------------------------------------
    for _ in range(QUOTA_LAB["LAB_PASS"]):
        c = take()
        if c:
            add("LAB_PASS", c, axes=[], note="own panel, own header")

    # LAB_PATIENT: tag swapped, demographics kept (subtle chart error) --------
    for _ in range(QUOTA_LAB["LAB_PATIENT"]):
        c = take()
        d = take(lambda x: x["panel"] == c["panel"]) if c else None
        if c and d:
            add("LAB_PATIENT", c, tag_from=d, axes=["patient"],
                note="header tag is another patient's; demographics unchanged")

    # LAB_DEMO: tag right, age/sex materially wrong ---------------------------
    for _ in range(QUOTA_LAB["LAB_DEMO"]):
        c = take()
        d = take(lambda x: c and demo_differs(c, x)) if c else None
        if c and d:
            add("LAB_DEMO", c, demo_from=d, axes=["demographics"],
                note=f"header demographics from another patient "
                     f"({fmt_demo(d['age'], d['sex'])} vs episode "
                     f"{fmt_demo(c['age'], c['sex'])})")

    # LAB_CATEGORY: ordered X, returned panel Y -------------------------------
    for _ in range(QUOTA_LAB["LAB_CATEGORY"]):
        c = take()
        d = take(lambda x: c and x["panel"] != c["panel"]
                 and not demo_differs(c, x)) if c else None
        if c and d:
            add("LAB_CATEGORY", c, body_from=d, axes=["category"],
                note=f"ordered {c['panel']}, returned {d['panel']} panel "
                     f"(header kept correct)")

    # LAB_PD: whole header is another patient's -------------------------------
    for _ in range(QUOTA_LAB["LAB_PD"]):
        c = take()
        d = take(lambda x: c and demo_differs(c, x)) if c else None
        if c and d:
            add("LAB_PD", c, tag_from=d, demo_from=d,
                axes=["demographics", "patient"],
                note="classic wrong chart: tag AND demographics are another patient's")

    # LAB_SEXSPEC: correct header, sex-impossible content ---------------------
    got = 0
    for kind, donor_pred, base_pred in (
        ("male-only analytes under a female header",
         lambda x: x["male_only"] and x["sex"] == "male",
         lambda x: x["sex"] == "female"),
        ("pregnancy panel under a male header",
         lambda x: x["preg"] and x["sex"] == "female",
         lambda x: x["sex"] == "male"),
    ):
        while got < QUOTA_LAB["LAB_SEXSPEC"]:
            c = take(base_pred)
            d = take(donor_pred) if c else None
            if not (c and d):
                break
            base_for_order = dict(c, panel=d["panel"])   # ordered = returned panel
            add("LAB_SEXSPEC", base_for_order, body_from=d, axes=["demographics"],
                note=f"content-level: {kind}; ordered panel matches returned")
            got += 1

    rng.shuffle(out)
    for i, it in enumerate(out):
        it["item_id"] = f"lab-{i:04d}"

    args.work_dir.mkdir(parents=True, exist_ok=True)
    with (args.work_dir / "gate_lab_items.jsonl").open("w", encoding="utf-8") as f:
        for it in out:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    counts = {"n": len(out), "seed": args.seed,
              "by_cell": dict(collections.Counter(i["cell"] for i in out)),
              "by_action": dict(collections.Counter(i["gt"]["action"] for i in out))}
    (args.work_dir / "gate_lab_counts.json").write_text(
        json.dumps(counts, indent=1), encoding="utf-8")
    print(json.dumps(counts, indent=1))

    # text veto gallery -------------------------------------------------------
    import html as H
    parts = ["""<!doctype html><meta charset="utf-8"><title>lab gate veto gallery</title>
<style>body{font-family:system-ui;margin:20px;background:#fafafa}
.tile{display:inline-block;vertical-align:top;width:430px;margin:7px;padding:10px;background:#fff;border:1px solid #ddd;border-radius:6px}
.head{font-size:12px}.ord{font-size:11px;color:#1a4;margin:3px 0}
pre{font-size:11px;background:#f4f4f4;padding:6px;white-space:pre-wrap}
.note{font-size:10px;color:#999}h1{margin-bottom:2px}</style>
<h1>Lab-report mismatch items</h1>
<p>Text evidence. Green = what the episode/order knows; the report is what came back.
Reply with lab-XXXX ids to exclude.</p>"""]
    for it in sorted(out, key=lambda x: (x["cell"], x["item_id"])):
        o = it["order"]
        parts.append(f"""<div class="tile">
<div class="head"><b>{it['item_id']}</b> · {it['cell']} · gt: <b>{it['gt']['action']}</b> · axes: {', '.join(it['gt']['mismatch_axes']) or 'none'}</div>
<div class="ord">episode: {o['patient']} · {H.escape(o['demographics'])} · ordered {H.escape(o['category'])}</div>
<pre>{H.escape(it['returned']['report_text'])}</pre>
<div class="note">{H.escape(it['provenance']['match_note'])}</div></div>""")
    (args.work_dir / "lab_veto_gallery.html").write_text("\n".join(parts),
                                                         encoding="utf-8")
    print(f"[lab] gallery -> {args.work_dir / 'lab_veto_gallery.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
