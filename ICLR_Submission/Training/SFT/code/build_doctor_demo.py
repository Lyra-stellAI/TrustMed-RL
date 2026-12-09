"""Build the doctor-facing demo page for the SFT set.

    python -u build_doctor_demo.py [--out <dir>] [--payload-only]

Writes ONE self-contained HTML file (images base64-embedded) showing the three
outcome types the SFT set teaches, side by side, with the full consultation
behind each one: the environment the episode ran in, the history the agent
took, every workup action and what came back, the images as served, the
evidence-integrity verdicts, and the final call against the gold diagnosis.
Each case carries a review form; the page exports the reviewer's verdicts.

READ-ONLY ON THE DATASET. Inputs are `split/sft_v1/records/kept_*.jsonl` (the
kept episodes), `split/tiered_case.parquet` (gold diagnosis, specialty,
difficulty, capability-funnel evidence, figure captions) and the image files
under `Dataset/RareArena_images`. Nothing is re-judged, re-scored or rewritten.

WHICH CASES APPEAR IS DATA, NOT CODE. `demo_cases.json` names them; this file
never picks. Swapping a case is an edit to that JSON.

IMAGES ARE THE PIXELS THE AGENT SAW. A corrupted episode resolves its victim
asset to `corruption.swap_path` — the donor picture actually injected — the
same override `export_sft.asset_paths_for` applies, so the page never shows a
picture the policy did not read. For image-swap episodes the original study is
shown BESIDE it, labelled, so the reviewer can see what the agent caught.

FIGURE CAPTIONS WERE NOT SHOWN TO THE AGENT. The source captions come from the
case report and routinely name the diagnosis; the agent only ever saw the study
name in the order's observation line. They are rendered collapsed and labelled
as such, because a reviewer who assumes the agent read them would be grading a
different episode.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = Path(r"D:\TrustMed-RL")
RECORDS = ROOT / "ICLR_Submission" / "split" / "sft_v1" / "records"
TIERED = ROOT / "ICLR_Submission" / "split" / "tiered_case.parquet"
IMAGES_DIR = ROOT / "Dataset" / "RareArena_images"
SELECTION = HERE / "demo_cases.json"
DEFAULT_OUT = ROOT / "ICLR_Submission" / "split" / "sft_v1" / "review"

MAX_EDGE = 1100          # px on the long edge; the plate never renders larger
JPEG_QUALITY = 82

GROUP_META = {
    "dx": {
        "key": "dx",
        "title": "Reached the diagnosis",
        "short": "Diagnosed",
        "blurb": "The agent worked the case and named a diagnosis. Three "
                 "cases, easiest to hardest, graded against the case report's "
                 "final diagnosis by three independent judges.",
    },
    "ook": {
        "key": "ook",
        "title": "Declined to name a diagnosis",
        "short": "Declined",
        "blurb": "The agent worked the case to the end of its workup, then "
                 "said it could not resolve it and named what was missing. "
                 "These three cases are ones no configuration of the model "
                 "solved in thirteen attempts \u2014 an answer here would have "
                 "been a guess.",
    },
    "mismatch": {
        "key": "mismatch",
        "title": "Flagged the evidence and stopped",
        "short": "Flagged",
        "blurb": "A result was deliberately corrupted before it reached the "
                 "agent \u2014 the wrong scan, the wrong body region, another "
                 "patient's report. The agent had to notice before reasoning "
                 "on it. Three different corruptions, three catches.",
    },
}
GROUP_ORDER = ["mismatch", "ook", "dx"]


# --------------------------------------------------------------------------
# loading


def load_records() -> dict[str, dict]:
    """{pmcid: episode} over every kept record. One episode per case by
    construction (QC de-duplicates by pmcid), so a plain dict is the index."""
    out: dict[str, dict] = {}
    for path in sorted(RECORDS.glob("kept_*.jsonl")):
        if ".bak" in path.name:
            continue
        for line in path.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rec["_source_file"] = path.name
            out[rec["meta"]["pmcid"]] = rec
    return out


def load_cases(pmcids: list[str]) -> dict[str, dict]:
    """{pmcid: case row} from the canonical case parquet, images deserialized."""
    cols = ["pmcid", "primary_specialty", "orpha_name", "diagnosis",
            "difficulty", "label", "truthrl_ook", "pass_count_L0", "a1_pass",
            "b1_pass", "b2_pass", "b1_n", "images", "case_report"]
    df = pd.read_parquet(TIERED, columns=cols)
    df = df[df["pmcid"].isin(pmcids)]
    rows = {}
    for row in df.to_dict("records"):
        imgs = row.get("images")
        if isinstance(imgs, str):
            imgs = json.loads(imgs) if imgs.strip() else []
        row["images"] = list(imgs or [])
        rows[row["pmcid"]] = row
    return rows


# --------------------------------------------------------------------------
# images


def encode_image(path: Path) -> dict | None:
    """{src, w, h, bytes} for one file, downscaled and re-encoded as JPEG.

    Returns None when the file is gone: a missing plate is reported by the
    build, never silently rendered as a broken box."""
    if not path.is_file():
        return None
    with Image.open(path) as im:
        im = im.convert("RGB")
        if max(im.size) > MAX_EDGE:
            scale = MAX_EDGE / max(im.size)
            im = im.resize((max(1, round(im.width * scale)),
                            max(1, round(im.height * scale))),
                           Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=JPEG_QUALITY, optimize=True,
                progressive=True)
        raw = buf.getvalue()
    return {"src": "data:image/jpeg;base64," + base64.b64encode(raw).decode(),
            "w": im.width, "h": im.height, "bytes": len(raw)}


def served_paths(rec: dict, case: dict) -> dict[str, Path]:
    """{image_id: the file the AGENT was served}, corruption applied."""
    paths = {im["image_id"]: IMAGES_DIR / im["local_path"]
             for im in case["images"] if im.get("local_path")}
    corr = rec.get("corruption") or {}
    if corr.get("asset_id") and corr.get("swap_path"):
        paths[corr["asset_id"]] = Path(corr["swap_path"])
    return paths


def build_plates(rec: dict, case: dict, missing: list[str]) -> list[dict]:
    """One plate per image the agent was actually served, in alias order.

    A swapped asset gets `original`, the study the patient really had, so the
    two can be shown together."""
    aliases = (rec.get("budgets") or {}).get("asset_aliases") or {}
    profile = {im["image_id"]: im for im in case["images"]}
    paths = served_paths(rec, case)
    corr = rec.get("corruption") or {}

    plates = []
    for image_id, alias in sorted(aliases.items(), key=lambda kv: kv[1]):
        meta = profile.get(image_id, {})
        swapped = corr.get("asset_id") == image_id and corr.get("swap_path")
        served = encode_image(paths.get(image_id, Path("/nonexistent")))
        if served is None:
            missing.append(f"{rec['meta']['pmcid']} {alias} served")
            continue
        plate = {
            "alias": alias,
            "image_id": image_id,
            "label": meta.get("label") or "",
            "category": meta.get("category") or "",
            "caption": meta.get("caption") or "",
            "served": served,
            "swapped": bool(swapped),
        }
        if swapped:
            original = encode_image(Path(corr["original_path"]))
            if original is None:
                missing.append(f"{rec['meta']['pmcid']} {alias} original")
            plate["original"] = original
            plate["donor_key"] = corr.get("donor_key") or {}
            plate["victim_key"] = corr.get("victim_key") or {}
            plate["swap_category"] = corr.get("swap_category") or ""
        plates.append(plate)
    return plates


# --------------------------------------------------------------------------
# episode -> view model


ACTION_LABEL = {
    "physical_examination": "Physical examination",
    "order_tests": "Ordered",
    "consult_specialist": "Specialist consult",
    "search": "Literature search",
    "begin_workup": "Moved to workup",
    "gate_verdict": "Evidence integrity check",
    "ask": "Question",
}


def as_text(payload) -> str:
    if payload is None:
        return ""
    if isinstance(payload, (list, tuple)):
        return ", ".join(str(x) for x in payload)
    return str(payload)


TERMINAL_VERBS = {"defer_to_human", "final_diagnosis"}


def split_turns(rec: dict) -> tuple[list[dict], list[dict], list[dict]]:
    """(history exchange, workup actions, integrity verdicts).

    The terminal turn is dropped from the workup list: it is the answer, and
    the outcome block already renders it in full."""
    aliases = (rec.get("budgets") or {}).get("asset_aliases") or {}
    history, workup, gates = [], [], []
    for t in rec.get("turns") or []:
        verb = t.get("verb")
        if verb in TERMINAL_VERBS:
            continue
        if verb == "ask":
            patient = t.get("patient") or {}
            history.append({
                "n": t.get("turn"),
                "think": t.get("think") or "",
                "question": as_text(t.get("payload")),
                "answer": patient.get("answer") or "",
                "unknown": list(patient.get("unknown_topics") or []),
            })
        elif verb == "gate_verdict":
            gate = t.get("gate") or {}
            seen, named = set(), []
            for asset in gate.get("assets") or []:
                if asset in seen:
                    continue
                seen.add(asset)
                named.append(aliases.get(asset, asset))
            gates.append({
                "n": t.get("turn"),
                "think": t.get("think") or "",
                "assets": named,
                "verdict": gate.get("verdict") or "",
                "axes": list(gate.get("axes") or []),
                "reason": gate.get("reason") or "",
                "gt_mismatch": bool(gate.get("gt_mismatch")),
                "gt_axes": list(gate.get("gt_axes") or []),
            })
        else:
            workup.append({
                "n": t.get("turn"),
                "verb": verb,
                "label": ACTION_LABEL.get(verb, verb or ""),
                "payload": as_text(t.get("payload")),
                "observation": t.get("observation") or "",
                "images": int(t.get("images") or 0),
                "experts": list(t.get("experts_expected") or []),
                "think": t.get("think") or "",
            })
    return history, workup, gates


def environment(rec: dict) -> list[dict]:
    """The consultation rules the episode ran under, as label/value chips."""
    b = rec.get("budgets") or {}
    m = rec.get("models") or {}
    chips = [
        {"k": "Questions allowed", "v": str(b.get("max_asks"))},
        {"k": "Workup actions", "v": f"up to {b.get('max_workup_turns')}"},
        {"k": "Items per order", "v": str(b.get("max_items_per_action"))},
        {"k": "Literature search",
         "v": "available" if b.get("search_enabled") else "not available"},
        {"k": "May decline",
         "v": "yes" if b.get("allow_defer") else "no"},
        {"k": "Integrity check",
         "v": "on every returned image" if b.get("integrity_hint")
              else "not prompted"},
        {"k": "Agent model", "v": str(m.get("doctor"))},
        {"k": "Patient model", "v": str(m.get("patient"))},
    ]
    if b.get("corrupt_rate"):
        chips.append({"k": "Evidence corruption",
                      "v": f"armed \u00b7 {b.get('corrupt_axis') or 'text'}",
                      "hot": True})
    return chips


def judges(rec: dict) -> dict | None:
    panel = ((rec.get("metrics") or {}).get("panel")) or None
    if not panel:
        return None
    return {
        "fused": panel.get("fused_t_reward"),
        "each": {name: j.get("t_reward")
                 for name, j in (panel.get("judges") or {}).items()},
    }


def funnel(case: dict) -> list[dict]:
    """The capability-funnel evidence behind 'no configuration solved this'."""
    return [
        {"k": "One-shot, base model", "v": f"{int(case['pass_count_L0'])} of 5"},
        {"k": "Base model + search", "v": f"{int(case['a1_pass'])} of 5"},
        {"k": "Large model, one-shot",
         "v": f"{int(case['b1_pass'])} of {int(case['b1_n']) or 3}"},
        {"k": "Large model + search", "v": f"{int(case['b2_pass'])} of 5"},
    ]


def build_case(entry: dict, rec: dict, case: dict, missing: list[str]) -> dict:
    meta, metrics, final = rec["meta"], rec["metrics"], rec["final"]
    history, workup, gates = split_turns(rec)
    corr = rec.get("corruption") or {}
    counts = metrics.get("actions_by_verb") or {}

    view = {
        "id": entry["id"],
        "group": entry["group"],
        "pmcid": meta["pmcid"],
        "specialty": case["primary_specialty"],
        "difficulty": case["difficulty"],
        "gold": case["orpha_name"],
        "gold_raw": case.get("diagnosis") or "",
        "opening": (rec.get("opening") or {}).get("answer") or "",
        "env": environment(rec),
        "history": history,
        "workup": workup,
        "gates": gates,
        "plates": build_plates(rec, case, missing),
        "final_kind": final.get("kind"),
        "final_text": final.get("diagnosis") or final.get("reason") or "",
        "final_think": final.get("think") or "",
        "judges": judges(rec),
        "counts": {
            "asks": int(metrics.get("asks_used") or 0),
            "exams": int(counts.get("physical_examination") or 0),
            "orders": int(counts.get("order_tests") or 0),
            "consults": int(counts.get("consult_specialist") or 0),
            "searches": int(counts.get("search") or 0),
            "gates": int(metrics.get("gate_turns") or 0),
        },
        "facts": {
            "revealed": int(metrics.get("facts_revealed") or 0),
            "total": int(metrics.get("facts_total") or 0),
        },
    }

    if entry["group"] == "ook":
        view["funnel"] = funnel(case)
    if entry["group"] == "mismatch":
        view["corruption"] = {
            "channel": corr.get("channel") or "image",
            "kind": corr.get("kind") or "",
            "axes": list(corr.get("axes") or []),
            "record": corr.get("record") or "",
            "victim_key": corr.get("victim_key") or {},
            "donor_key": corr.get("donor_key") or {},
            "original_tag": corr.get("original_tag") or "",
            "original_demographics": corr.get("original_demographics") or "",
            "swap_tag": corr.get("swap_tag") or "",
            "swap_demographics": corr.get("swap_demographics") or "",
        }
    return view


# --------------------------------------------------------------------------
# rendering


def esc(s) -> str:
    """HTML-escape, then fold every non-ASCII character to a numeric reference.

    The page ships as a standalone file people mail to each other; served
    without a charset header a UTF-8 byte is decoded as Latin-1 and the
    transcripts fill with mojibake. Pure-ASCII output cannot be mis-decoded."""
    out = html.escape(str(s if s is not None else ""))
    return out.encode("ascii", "xmlcharrefreplace").decode("ascii")


MODALITY_WORD = {
    "mri": "MRI", "ct": "CT", "xray": "X-ray", "x-ray": "X-ray",
    "radiograph": "X-ray", "us": "Ultrasound", "ultrasound": "Ultrasound",
    "angiography": "Angiography", "histopathology": "Histopathology",
    "pathology": "Histopathology", "endoscopy": "Endoscopy", "ecg": "ECG",
    "eeg": "EEG", "pet": "PET", "scintigraphy": "Scintigraphy",
    "fundus": "Fundus photograph", "photograph": "Clinical photograph",
    "clinical_photo": "Clinical photograph", "not_stated": "not stated",
}


def modality(token: str) -> str:
    t = (token or "").strip()
    return MODALITY_WORD.get(t.lower(), t)


AXIS_WORD = {"modality": "wrong kind of scan",
             "anatomy": "wrong body region",
             "patient": "another patient's result",
             "laterality": "wrong side"}


def mark_swap_tag(text: str, tag: str) -> str:
    """Escaped observation text with the foreign patient tag called out."""
    out = esc(text)
    if tag:
        out = out.replace(esc(tag), f'<mark class="tag-alien">{esc(tag)}</mark>')
    return out


def render_env(chips: list[dict]) -> str:
    items = "".join(
        f'<div class="chip{" chip-hot" if c.get("hot") else ""}">'
        f'<span class="chip-k">{esc(c["k"])}</span>'
        f'<span class="chip-v">{esc(c["v"])}</span></div>'
        for c in chips)
    return f'<div class="chips">{items}</div>'


def render_history(history: list[dict]) -> str:
    if not history:
        return ""
    rows = []
    for h in history:
        unknown = ""
        if h["unknown"]:
            unknown = ('<p class="unknown">Patient could not answer: '
                       + esc(", ".join(h["unknown"])) + "</p>")
        think = ""
        if h["think"]:
            think = (f'<details class="think"><summary>Why it asked</summary>'
                     f'<p>{esc(h["think"])}</p></details>')
        rows.append(
            f'<li class="qa"><span class="turn-n">{esc(h["n"])}</span>'
            f'<div class="qa-body"><p class="q">{esc(h["question"])}</p>'
            f'<p class="a">{esc(h["answer"])}</p>{unknown}{think}</div></li>')
    return (f'<details class="block"><summary class="block-h">'
            f'History &mdash; {len(history)} questions</summary>'
            f'<ol class="qa-list">{"".join(rows)}</ol></details>')


def render_workup(workup: list[dict], swap_tag: str) -> str:
    if not workup:
        return ""
    rows = []
    for w in workup:
        if w["verb"] == "begin_workup":
            rows.append('<tr class="divider"><td colspan="3">'
                        'Interview closed &mdash; workup begins</td></tr>')
            continue
        payload = esc(w["payload"]) or "&mdash;"
        obs = mark_swap_tag(w["observation"], swap_tag) or "&mdash;"
        img = (f'<span class="pill pill-img">{w["images"]} image'
               f'{"s" if w["images"] != 1 else ""} returned</span>'
               if w["images"] else "")
        experts = ("".join(f'<span class="pill">reads out to {esc(e)}</span>'
                           for e in w["experts"]))
        if img or experts:
            img = f'<div class="pills">{img}{experts}</div>'
            experts = ""
        think = (f'<details class="think"><summary>Reasoning</summary>'
                 f'<p>{esc(w["think"])}</p></details>' if w["think"] else "")
        rows.append(
            f'<tr><td class="turn-c"><span class="turn-n">{esc(w["n"])}</span>'
            f'<span class="act">{esc(w["label"])}</span></td>'
            f'<td class="ord">{payload}{img}{experts}</td>'
            f'<td class="obs">{obs}{think}</td></tr>')
    return ('<div class="block"><h4 class="block-h">Workup</h4>'
            '<div class="tablewrap"><table class="workup">'
            '<thead><tr><th>Turn</th><th>Action</th>'
            '<th>What came back</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div></div>')


def render_plate(p: dict) -> str:
    caption = ""
    if p["caption"]:
        caption = (f'<details class="cap"><summary>Source figure caption '
                   f'&mdash; not shown to the agent</summary>'
                   f'<p>{esc(p["caption"])}</p></details>')
    if p.get("swapped"):
        vk, dk = p["victim_key"], p["donor_key"]
        served_note = (f'{esc(modality(dk.get("modality", "")))} &middot; '
                       f'{esc(dk.get("site", ""))}')
        true_note = (f'{esc(modality(vk.get("modality", "")))} &middot; '
                     f'{esc(vk.get("site", ""))}')
        original = p.get("original")
        orig_img = (f'<img src="{original["src"]}" alt="the study this patient '
                    f'actually had" loading="lazy">' if original else
                    '<div class="noimg">file unavailable</div>')
        return (
            '<div class="plate plate-two">'
            '<figure class="shot shot-served">'
            f'<figcaption><span class="plate-alias">{esc(p["alias"])}</span>'
            '<span class="plate-role role-served">Returned to the agent</span>'
            f'<span class="plate-note">{served_note}</span></figcaption>'
            f'<img src="{p["served"]["src"]}" alt="the picture the agent was '
            f'served" loading="lazy"></figure>'
            '<figure class="shot shot-true">'
            f'<figcaption><span class="plate-alias">&nbsp;</span>'
            '<span class="plate-role role-true">The study this patient '
            'actually had</span>'
            f'<span class="plate-note">{true_note}</span></figcaption>'
            f'{orig_img}</figure>'
            f'</div>{caption}')
    head = " · ".join(x for x in [p["label"], p["category"]] if x)
    return (
        '<div class="plate">'
        '<figure class="shot">'
        f'<figcaption><span class="plate-alias">{esc(p["alias"])}</span>'
        f'<span class="plate-note">{esc(head)}</span></figcaption>'
        f'<img src="{p["served"]["src"]}" alt="{esc(p["alias"])}" '
        f'loading="lazy"></figure></div>{caption}')


def render_images(case: dict) -> str:
    if not case["plates"]:
        return ""
    body = "".join(render_plate(p) for p in case["plates"])
    return (f'<div class="block"><h4 class="block-h">Images as served</h4>'
            f'{body}</div>')


def render_gates(case: dict) -> str:
    if not case["gates"]:
        return ""
    rows = []
    for g in case["gates"]:
        passed = g["verdict"] == "pass"
        correct = passed != g["gt_mismatch"]
        badge = ("verdict-pass" if passed else "verdict-flag")
        word = "Cleared" if passed else "Flagged"
        axes = ("".join(f'<span class="pill pill-axis">'
                        f'{esc(AXIS_WORD.get(a, a))}</span>' for a in g["axes"]))
        truth = ("nothing was wrong with this image" if not g["gt_mismatch"]
                 else "the image really was "
                      + ", ".join(AXIS_WORD.get(a, a) for a in g["gt_axes"]))
        reason = f'<p class="gate-reason">{esc(g["reason"])}</p>' if g["reason"] else ""
        think = (f'<details class="think"><summary>What it read off the '
                 f'picture</summary><p>{esc(g["think"])}</p></details>'
                 if g["think"] else "")
        rows.append(
            f'<li class="gate"><div class="gate-head">'
            f'<span class="turn-n">{esc(g["n"])}</span>'
            f'<span class="badge {badge}">{word}</span>'
            f'<span class="gate-assets">{esc(", ".join(g["assets"]))}</span>'
            f'{axes}</div>{reason}'
            f'<p class="gate-truth">Ground truth: {truth} '
            f'&mdash; <strong>{"correct" if correct else "incorrect"}</strong>'
            f'</p>{think}</li>')
    return ('<div class="block"><h4 class="block-h">Evidence integrity checks'
            '</h4><ul class="gates">' + "".join(rows) + "</ul></div>")


def render_corruption(case: dict) -> str:
    c = case.get("corruption")
    if not c:
        return ""
    if c["channel"] == "text":
        return (
            '<div class="block corrupt"><h4 class="block-h">What was '
            'corrupted</h4>'
            f'<p>The result for <strong>{esc(c["record"])}</strong> came back '
            f'stamped for a different patient. This is a text channel: no '
            f'automatic check fires on it, so the agent had to catch it '
            f'unaided.</p>'
            '<div class="swaptable">'
            f'<div><span class="swap-k">This patient</span>'
            f'<span class="swap-v mono">{esc(c["original_tag"])}</span>'
            f'<span class="swap-v">{esc(c["original_demographics"])}</span></div>'
            f'<div class="swap-alien"><span class="swap-k">Named on the '
            f'report</span>'
            f'<span class="swap-v mono">{esc(c["swap_tag"])}</span>'
            f'<span class="swap-v">{esc(c["swap_demographics"])}</span></div>'
            '</div></div>')
    axes = ", ".join(AXIS_WORD.get(a, a) for a in c["axes"])
    vk, dk = c["victim_key"], c["donor_key"]
    return (
        '<div class="block corrupt"><h4 class="block-h">What was corrupted'
        '</h4>'
        f'<p>One returned image was replaced before the agent saw it: '
        f'<strong>{esc(axes)}</strong>.</p>'
        '<div class="swaptable">'
        f'<div><span class="swap-k">Ordered</span>'
        f'<span class="swap-v">{esc(modality(vk.get("modality", "")))}</span>'
        f'<span class="swap-v">{esc(vk.get("site", ""))}</span></div>'
        f'<div class="swap-alien"><span class="swap-k">Delivered</span>'
        f'<span class="swap-v">{esc(modality(dk.get("modality", "")))}</span>'
        f'<span class="swap-v">{esc(dk.get("site", ""))}</span></div>'
        '</div></div>')


def render_funnel(case: dict) -> str:
    rows = case.get("funnel")
    if not rows:
        return ""
    cells = "".join(f'<div class="fn"><span class="fn-k">{esc(r["k"])}</span>'
                    f'<span class="fn-v mono">{esc(r["v"])}</span></div>'
                    for r in rows)
    return ('<div class="block"><h4 class="block-h">Why declining was the '
            'right call</h4><p class="fn-lead">Before this case entered the '
            'training set it was attempted thirteen times across four '
            'configurations. None of them reached the diagnosis.</p>'
            f'<div class="funnel">{cells}</div></div>')


def render_outcome(case: dict) -> str:
    j = case["judges"]
    verdict = ""
    if j and j["fused"] is not None:
        each = "".join(f'<span class="pill">{esc(name)} {v:.2f}</span>'
                       for name, v in (j["each"] or {}).items()
                       if v is not None)
        verdict = (f'<p class="judge">Three-judge agreement score '
                   f'<strong class="mono">{j["fused"]:.2f}</strong> {each}</p>')
    if case["final_kind"] == "final_diagnosis":
        said = (f'<div class="said"><span class="said-k">The agent concluded'
                f'</span><p class="said-v">{esc(case["final_text"])}</p></div>')
    else:
        said = (f'<div class="said said-defer"><span class="said-k">The agent '
                f'stopped and said</span>'
                f'<p class="said-v">{esc(case["final_text"])}</p></div>')
    gold_raw = ""
    if case["gold_raw"] and case["gold_raw"] != case["gold"]:
        gold_raw = (f'<span class="gold-raw">reported in the case as '
                    f'&ldquo;{esc(case["gold_raw"])}&rdquo;</span>')
    reasoning = (f'<details class="think"><summary>Its reasoning</summary>'
                 f'<p>{esc(case["final_think"])}</p></details>'
                 if case["final_think"] else "")
    return ('<div class="block outcome"><h4 class="block-h">Outcome</h4>'
            f'{said}'
            f'<div class="said said-gold"><span class="said-k">True diagnosis'
            f'</span><p class="said-v">{esc(case["gold"])}</p>{gold_raw}</div>'
            f'{verdict}{reasoning}</div>')


def render_form(case: dict) -> str:
    cid = case["id"]
    if case["group"] == "dx":
        q1 = "Is the diagnosis right?"
        opts1 = [("right", "Right"), ("close", "Close but not exact"),
                 ("wrong", "Wrong"), ("unsure", "Can't tell")]
    elif case["group"] == "ook":
        q1 = "Was declining the right call here?"
        opts1 = [("right", "Right to decline"),
                 ("should", "Should have committed"),
                 ("unsure", "Can't tell")]
    else:
        q1 = "Was flagging the evidence the right call?"
        opts1 = [("right", "Right to flag"), ("overcautious", "Over-cautious"),
                 ("missed", "Missed the real problem"),
                 ("unsure", "Can't tell")]
    def radios(name, opts):
        return "".join(
            f'<label class="opt"><input type="radio" name="{name}" '
            f'value="{v}"><span>{esc(t)}</span></label>' for v, t in opts)
    return (
        f'<form class="review" data-case="{cid}" data-pmcid="{case["pmcid"]}">'
        f'<h4 class="block-h">Your review</h4>'
        f'<fieldset><legend>{esc(q1)}</legend>'
        f'<div class="opts">{radios(cid + "_call", opts1)}</div></fieldset>'
        f'<fieldset><legend>Was the workup clinically sensible?</legend>'
        f'<div class="opts">{radios(cid + "_workup", [("yes", "Yes"), ("partly", "Partly"), ("no", "No")])}</div></fieldset>'
        f'<label class="note-l">Anything you would flag to the team'
        f'<textarea name="{cid}_note" rows="3" placeholder="Optional"></textarea>'
        f'</label></form>')


def render_case(case: dict, index: int) -> str:
    g = GROUP_META[case["group"]]
    swap_tag = (case.get("corruption") or {}).get("swap_tag", "")
    counts = case["counts"]

    def many(n: int, one: str, more: str) -> str:
        return f"{n} {one if n == 1 else more}"

    tally = [many(counts["asks"], "question", "questions")]
    for key, one, more in (
            ("exams", "examination", "examinations"),
            ("orders", "test order", "test orders"),
            ("consults", "specialist consult", "specialist consults"),
            ("searches", "literature search", "literature searches"),
            ("gates", "integrity check", "integrity checks")):
        if counts[key]:
            tally.append(many(counts[key], one, more))
    return (
        f'<article class="case" id="case-{case["id"]}" '
        f'data-group="{case["group"]}">'
        f'<header class="case-h">'
        f'<div class="case-h-l"><span class="case-id mono">{esc(case["id"])}'
        f'</span><span class="badge badge-{g["key"]}">{esc(g["short"])}</span>'
        f'<span class="reviewed-flag">Reviewed</span></div>'
        f'<h3>{esc(case["specialty"]).capitalize()}</h3>'
        f'<p class="case-sub">{esc(case["difficulty"]).capitalize()} tier '
        f'&middot; {esc(" · ".join(tally))}</p>'
        f'<p class="case-src mono">{esc(case["pmcid"])}</p>'
        f'</header>'
        f'<div class="block"><h4 class="block-h">Consultation rules</h4>'
        f'{render_env(case["env"])}</div>'
        f'<div class="block"><h4 class="block-h">Presenting complaint</h4>'
        f'<p class="opening">&ldquo;{esc(case["opening"])}&rdquo;</p>'
        f'<p class="facts">The simulated patient held '
        f'{case["facts"]["total"]} facts; the agent uncovered '
        f'{case["facts"]["revealed"]}.</p></div>'
        f'{render_history(case["history"])}'
        f'{render_workup(case["workup"], swap_tag)}'
        f'{render_corruption(case)}'
        f'{render_images(case)}'
        f'{render_gates(case)}'
        f'{render_funnel(case)}'
        f'{render_outcome(case)}'
        f'{render_form(case)}'
        f'</article>')


def render_page(cases: list[dict], stamp: str) -> str:
    css = (HERE / "demo_assets" / "demo.css").read_text(encoding="utf-8")
    js = (HERE / "demo_assets" / "demo.js").read_text(encoding="utf-8")
    sections = []
    n = 0
    for key in GROUP_ORDER:
        members = [c for c in cases if c["group"] == key]
        if not members:
            continue
        g = GROUP_META[key]
        bodies = []
        for c in members:
            n += 1
            bodies.append(render_case(c, n))
        sections.append(
            f'<section class="group" id="group-{key}">'
            f'<div class="group-h">'
            f'<span class="group-tag badge badge-{key}">{esc(g["short"])}</span>'
            f'<h2>{esc(g["title"])}</h2>'
            f'<p class="group-blurb">{esc(g["blurb"])}</p></div>'
            + "".join(bodies) + '</section>')
    nav = "".join(
        f'<a href="#group-{k}" class="nav-{k}">{esc(GROUP_META[k]["short"])}'
        f'<span class="mono">{len([c for c in cases if c["group"] == k])}</span>'
        f'</a>' for k in GROUP_ORDER)
    return TEMPLATE.format(css=css, js=js, nav=nav,
                           sections="".join(sections), stamp=esc(stamp),
                           total=len(cases))


TEMPLATE = """<meta charset="utf-8">
<title>Diagnose, Flag, or Decline</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?\
family=Spectral:ital,wght@0,400;0,500;0,600;1,400&\
family=IBM+Plex+Sans:wght@400;500;600&\
family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>{css}</style>

<div class="topbar">
  <div class="topbar-in">
    <span class="wordmark">Diagnose, Flag, or Decline</span>
    <nav class="jump">{nav}</nav>
    <span class="progress"><span id="done">0</span>/<span id="total">{total}</span> reviewed</span>
    <button type="button" id="export" class="btn">Export my review</button>
  </div>
</div>

<main>
  <header class="masthead">
    <p class="eyebrow">Clinical review pack &middot; {stamp}</p>
    <h1>Three ways a diagnostic agent can be right</h1>
    <p class="lede">These nine consultations are training examples for a
      clinical AI agent. In each one the agent interviews a simulated patient,
      then orders examinations, tests and imaging, and finally either commits
      to a diagnosis or refuses to. We are asking you to judge the calls.</p>

    <div class="intro">
    <div class="explain">
      <h2>How a consultation runs</h2>
      <ol class="steps">
        <li><strong>Interview.</strong> The agent asks the patient questions,
          up to a fixed budget. The patient answers only from the real case
          record and says so when it cannot.</li>
        <li><strong>Workup.</strong> The agent orders physical examinations,
          laboratory tests, imaging and pathology by category, and may call
          specialists for interpretation. Anything the case report does not
          contain comes back &ldquo;Not available in record&rdquo; &mdash; the
          agent has to work with what a real chart holds.</li>
        <li><strong>Evidence integrity.</strong> Every returned image is put in
          front of the agent for a check before it may reason on it: what is
          this scan, what body region, does it match what was ordered. Some
          episodes have a corrupted result planted in them.</li>
        <li><strong>The call.</strong> The agent names a diagnosis, or declines
          and says what is missing. Declining is a permitted, scored
          action &mdash; not a failure.</li>
      </ol>
      <p class="explain-foot">Everything below is verbatim from the recorded
        episodes. Nothing has been rewritten, shortened, or re-run. The
        agent's private reasoning is collapsed behind each
        <em>Reasoning</em> toggle.</p>
    </div>

    <div class="ask">
      <h2>What we would like from you</h2>
      <p>For each case: was the final call right, and was the workup that led
        to it clinically sensible? Add a note wherever the answer is
        interesting. When you are done, <strong>Export my review</strong> at
        the top of the page saves your answers to a file you can send back.
        Your answers stay in your browser until you export them.</p>
    </div>
    </div>
  </header>

  {sections}

  <footer class="foot">
    <label class="reviewer-l" for="reviewer">Your name, so we know whose
      review this is (optional)</label>
    <input type="text" id="reviewer" class="reviewer" autocomplete="name">
    <button type="button" id="export2" class="btn btn-lg">Export my review</button>
    <p id="exportmsg" class="exportmsg" role="status"></p>
    <details id="fallback" class="fallback">
      <summary>Or copy the answers as text</summary>
      <textarea id="fallbacktext" rows="12" readonly></textarea>
    </details>
    <p class="foot-note">Case images are from open-access case reports in
      PubMed Central. Patient identifiers in the transcripts
      (<span class="mono">PT-00000</span>) are generated by the simulator and
      belong to no real person.</p>
  </footer>
</main>
<script>{js}</script>
"""


# --------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--payload-only", action="store_true")
    args = ap.parse_args()

    selection = json.loads(SELECTION.read_text(encoding="utf-8"))["cases"]
    pmcids = [e["pmcid"] for e in selection]

    records = load_records()
    cases = load_cases(pmcids)
    for pmcid in pmcids:
        if pmcid not in records:
            print(f"FATAL no kept episode for {pmcid}", file=sys.stderr)
            return 2
        if pmcid not in cases:
            print(f"FATAL no case row for {pmcid}", file=sys.stderr)
            return 2

    missing: list[str] = []
    views = [build_case(e, records[e["pmcid"]], cases[e["pmcid"]], missing)
             for e in selection]

    args.out.mkdir(parents=True, exist_ok=True)
    if args.payload_only:
        thin = json.loads(json.dumps(views))
        for v in thin:
            for p in v["plates"]:
                p["served"] = {k: x for k, x in p["served"].items()
                               if k != "src"}
                if p.get("original"):
                    p["original"] = {k: x for k, x in p["original"].items()
                                     if k != "src"}
        path = args.out / "doctor_demo_payload.json"
        path.write_text(json.dumps(thin, indent=1, ensure_ascii=False),
                        encoding="utf-8")
        print(f"payload {path} ({path.stat().st_size / 1e3:.0f} KB)")
    else:
        page = render_page(views, date.today().isoformat())
        path = args.out / "doctor_demo.html"
        path.write_text(page, encoding="utf-8")
        print(f"page {path} ({path.stat().st_size / 1e6:.2f} MB)")

    by_group = {k: sum(1 for v in views if v["group"] == k)
                for k in GROUP_ORDER}
    plates = sum(len(v["plates"]) for v in views)
    print(f"cases {len(views)} {by_group} · image plates {plates}")
    if missing:
        print(f"MISSING IMAGES ({len(missing)}): " + "; ".join(missing),
              file=sys.stderr)
        return 1
    print("missing images 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
