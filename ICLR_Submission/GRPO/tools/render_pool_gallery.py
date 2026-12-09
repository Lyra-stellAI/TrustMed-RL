"""Render an HTML gallery of every corruption DONOR image and every VICTIM-eligible
image of the RL pools (Amber 2026-08-30 03:40 EDT: "show me the html of all the
victim and donor images").

    python tools/render_pool_gallery.py --pack-dir data --profiles data/profiles.parquet \\
        --panel-dir D:/TrustMed-RL/ICLR_Submission/Image --images-dir D:/TrustMed-RL/Dataset/RareArena_images \\
        --pool train=data/tasks_train_full256_v3.jsonl --pool valA=data/tasks_val_a192_v3.jsonl \\
        --pool valB=data/tasks_val_valB_v3.jsonl --pool canary=data/tasks_train_v3.jsonl \\
        --out docs/reports/gallery_v3

Donors: the rows of <pack-dir>/donors_v3.jsonl (by category). Victims: for every
`corrupt` row's case of each pool, the image records the doctor can be handed
under the PACK manifest (the same parse the env runs: pack_lib.eligibility_config
+ sp_consult.parse_profile) FILTERED to victim kinds (crop / SINGLE plate) --
exactly the assets `_maybe_bind_corruption` can draw the victim from. Served
composite plates (plan section 9) are counted per pool but not rendered as
victims: they are evidence, not candidates. Every image is annotated with its
manifest serving_kind and registry status; anything that is not a crop / SINGLE
plate is drawn with a red frame and counted (expected 0). Thumbnails are
file:// links into the crop tree (no copies); pages split at --per-page images.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pack_lib as pl  # noqa: E402

OK_STATUS = {"SINGLE", "BOUND"}
CSS = """
body{font-family:system-ui,sans-serif;margin:16px;background:#fafafa;color:#222}
h1,h2,h3{margin:12px 0 6px} .meta{color:#555;font-size:13px}
.grid{display:flex;flex-wrap:wrap;gap:10px}
.card{width:190px;border:1px solid #ddd;background:#fff;padding:4px;font-size:11px;word-break:break-all}
.card img{width:180px;height:150px;object-fit:contain;background:#eee;display:block}
.card.bad{border:3px solid #d00;background:#fee}
.case{margin:10px 0 18px;padding:8px;border-left:4px solid #8ab;background:#fff}
.tag{display:inline-block;padding:1px 5px;border-radius:3px;background:#eef;margin-right:4px}
.tag.kind-crop{background:#e6f4e6}.tag.kind-single_plate{background:#fff3d6}.tag.kind-composite_plate{background:#e8e8f8}
table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:3px 8px;font-size:13px}
a{color:#06c}
"""


def file_url(p: Path) -> str:
    return "file:///" + str(p.resolve()).replace("\\", "/")


def card(img_path: Path, lines: list[str], kind: str, status: str) -> str:
    # donors and victims must both be victim-eligible: composite = red
    bad = kind not in pl.VICTIM_KINDS or status not in OK_STATUS
    body = "<br>".join(html.escape(x) for x in lines)
    return (f'<div class="card{" bad" if bad else ""}"><a href="{file_url(img_path)}" target="_blank">'
            f'<img loading="lazy" src="{file_url(img_path)}"></a>'
            f'<span class="tag kind-{html.escape(kind)}">{html.escape(kind)}</span>'
            f'<span class="tag">{html.escape(status)}</span><br>{body}</div>')


def page(title: str, body: str, nav: str) -> str:
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
            f"<style>{CSS}</style></head><body>{nav}<h1>{html.escape(title)}</h1>{body}</body></html>")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pack-dir", type=Path, required=True)
    ap.add_argument("--donors-name", type=str, default="donors_v3.jsonl")
    ap.add_argument("--donors-val-name", type=str, default="donors_val_v3.jsonl")
    ap.add_argument("--profiles", type=Path, required=True)
    ap.add_argument("--panel-dir", type=Path, required=True)
    ap.add_argument("--images-dir", type=Path, required=True)
    ap.add_argument("--registry", type=Path, default=pl.REGISTRY_DEFAULT)
    ap.add_argument("--pool", action="append", required=True, help="name=path.jsonl (repeatable)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-page", type=int, default=2500)
    a = ap.parse_args()
    import pandas as pd
    import sp_consult as m

    manifest = a.pack_dir / "panel_assets.parquet"
    pm = pd.read_parquet(manifest)
    if "serving_kind" not in pm.columns:
        raise SystemExit(f"{manifest} has no serving_kind column: not a single-panel pack")
    registry = pl.load_registry(a.registry)
    status_of = dict(zip(registry["image_id"], registry["status"]))
    kind_by_path = dict(zip(pm["crop_path"].astype(str), pm["serving_kind"].astype(str)))
    image_by_path = dict(zip(pm["crop_path"].astype(str), pm["image_id"].astype(str)))
    prof_list = m.load_profiles(a.profiles)
    prof_rows = {r["pmcid"]: r for r in prof_list}
    cats = pl.image_categories(prof_list)
    _mcats, _mods, tnames_map, _mcensus = pl.image_modality_cats(prof_list)   # per-image test_name (anatomy GT source)
    cfg = pl.eligibility_config(a.profiles, Path(tempfile.mkdtemp(prefix="gallery_cfg_")), manifest, a.panel_dir, a.images_dir)
    panel_root = a.panel_dir.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    summary: dict = {"pack_manifest_rows": int(len(pm)), "pages": [], "red": 0}
    nav_links: list[str] = []

    def rel_crop(asset_path: str) -> str:
        p = Path(asset_path).resolve()
        try:
            return p.relative_to(panel_root).as_posix()
        except ValueError:
            return p.as_posix()

    # ---- donors (train + held-out val, P8) -----------------------------------
    donor_files = [("train", a.donors_name)]
    if (a.pack_dir / a.donors_val_name).is_file():
        donor_files.append(("val", a.donors_val_name))
    all_parts: list[str] = []
    n_donor_imgs = 0
    for split, fname in donor_files:
        donors = pl.read_jsonl(a.pack_dir / fname)
        by_cat: dict[str, list[dict]] = {}
        for d in donors:
            by_cat.setdefault(d["category"], []).append(d)
        red = 0
        per_kind: dict[str, int] = {}
        parts = []
        for cat in sorted(by_cat):
            cards = []
            for d in by_cat[cat]:
                st = status_of.get(d["image_id"], "?")
                kind = d.get("serving_kind", "?")
                per_kind[kind] = per_kind.get(kind, 0) + 1
                red += int(kind not in pl.VICTIM_KINDS or st not in OK_STATUS)
                tn = (tnames_map.get(d["image_id"]) or [""])[0]
                gt = " / ".join(d.get("modalities", [])) or "?"
                cards.append(card(a.panel_dir / d["crop_path"],
                                  [d["pmcid"], d["panel_asset_id"], f"modality: {gt}", f"test: {tn}", d["crop_path"]],
                                  kind, st))
            parts.append(f"<h2>{html.escape(split)} · {html.escape(cat)} ({len(cards)})</h2><div class='grid'>{''.join(cards)}</div>")
        head = (f"<p class='meta'>{html.escape(split).upper()} donors ({html.escape(fname)}): {len(donors)} rows from "
                f"{len({d['pmcid'] for d in donors})} cases (one row per case); by kind {html.escape(json.dumps(per_kind))}; "
                f"red (non-single-panel) = {red}</p>")
        all_parts.append(head + "".join(parts))
        key = "donors" if split == "train" else "donors_val"
        summary[key] = {"rows": len(donors), "cases": len({d["pmcid"] for d in donors}),
                        "per_category": {k: len(v) for k, v in by_cat.items()}, "per_kind": per_kind, "red": red}
        summary["red"] += red
        n_donor_imgs += len(donors)
    (a.out / "donors.html").write_text(
        page("Corruption donors (v3)", "".join(all_parts), "<a href='index.html'>index</a>"), encoding="utf-8")
    nav_links.append(f"<li><a href='donors.html'>donors.html</a> — {n_donor_imgs} images "
                     f"({' + '.join(s for s, _ in donor_files)})</li>")

    # ---- victims per pool ----------------------------------------------------
    victim_cache: dict[str, list[dict]] = {}
    for spec in a.pool:
        name, path = spec.split("=", 1)
        rows = pl.read_jsonl(Path(path))
        corrupt_cases: dict[str, dict] = {}
        for r in rows:
            if r.get("task_kind") == "corrupt":
                corrupt_cases.setdefault(r["pmcid"], r)
        blocks: list[tuple[str, str, int]] = []       # (label, html, n_images)
        n_img = 0
        red = 0
        n_composite = 0                                # served, never victims
        kinds: dict[str, int] = {}
        for pmcid in sorted(corrupt_cases, key=lambda p: (corrupt_cases[p].get("label", ""), p)):
            r = corrupt_cases[pmcid]
            if pmcid not in victim_cache:
                ep = m.parse_profile(prof_rows[pmcid], cfg, None)
                seen: set[str] = set()
                recs = []
                comp = 0
                for rec in ep.records:
                    if rec.asset_id and rec.asset_id not in seen:
                        seen.add(rec.asset_id)
                        if rec.serving_kind is not None and rec.serving_kind not in pl.VICTIM_KINDS:
                            comp += 1              # served composite: evidence, not a victim
                            continue
                        cp = rel_crop(rec.asset_path)
                        iid = image_by_path.get(cp) or (rec.parent_image_id or "")
                        recs.append({"asset_id": rec.asset_id, "crop_path": cp, "panel_id": rec.panel_id,
                                     "category": rec.asset_category or cats.get(iid, ("", "", ""))[1],
                                     "kind": rec.serving_kind or kind_by_path.get(cp, "?"),
                                     "status": status_of.get(iid, "?"),
                                     "name": rec.original_name or rec.name})
                victim_cache[pmcid] = (recs, comp)
            recs, comp = victim_cache[pmcid]
            n_composite += comp
            cards = []
            for v in recs:
                kinds[v["kind"]] = kinds.get(v["kind"], 0) + 1
                red += int(v["kind"] not in pl.SERVING_KINDS or v["status"] not in OK_STATUS)
                cards.append(card(a.panel_dir / v["crop_path"], [v["asset_id"], f"{v['category']} · {v['name']}", v["crop_path"]],
                                  v["kind"], v["status"]))
            n_img += len(cards)
            meta = (f"<b>{pmcid}</b> <span class='tag'>{html.escape(str(r.get('label', '')))}</span>"
                    f"<span class='tag'>rung {r.get('spectrum_rank', '')}</span><span class='tag'>records_expected {r.get('records_expected', '')}</span>"
                    f"<span class='meta'> parsed image records: {len(recs)}</span>")
            blocks.append((str(r.get("label", "")), f"<div class='case'>{meta}<div class='grid'>{''.join(cards)}</div></div>", len(cards)))
        # split into pages of <= per-page images
        pages: list[list[tuple[str, str, int]]] = [[]]
        count = 0
        for b in blocks:
            if count + b[2] > a.per_page and pages[-1]:
                pages.append([]); count = 0
            pages[-1].append(b); count += b[2]
        files = []
        for i, chunk in enumerate(pages, 1):
            fn = f"victims_{name}" + (f"_p{i}" if len(pages) > 1 else "") + ".html"
            body = []
            cur = None
            for label, h, _ in chunk:
                if label != cur:
                    body.append(f"<h2>{html.escape(label)}</h2>"); cur = label
                body.append(h)
            nav = "<a href='index.html'>index</a> · " + " · ".join(
                f"<a href='victims_{name}{'_p%d' % j if len(pages) > 1 else ''}.html'>part {j}</a>" for j in range(1, len(pages) + 1))
            head = (f"<p class='meta'>pool {html.escape(path)} — {len(corrupt_cases)} corrupt-row cases, {n_img} victim-eligible images "
                    f"(by kind {html.escape(json.dumps(kinds))}), red (non-single-panel) = {red}; "
                    f"served composite assets (evidence, never victims): {n_composite}; this part: "
                    f"{sum(c[2] for c in chunk)} images</p>")
            (a.out / fn).write_text(page(f"Victim-eligible images — pool {name} (v4)", head + "".join(body), nav), encoding="utf-8")
            files.append(fn)
        summary["pages"].append({"pool": name, "path": path, "corrupt_cases": len(corrupt_cases), "images": n_img,
                                 "per_kind": kinds, "red": red, "served_composites": n_composite, "files": files})
        summary["red"] += red
        nav_links.append(f"<li>{html.escape(name)}: " + ", ".join(f"<a href='{f}'>{f}</a>" for f in files)
                         + f" — {len(corrupt_cases)} cases / {n_img} victim images / {n_composite} served composites</li>")

    idx = (f"<p class='meta'>pack manifest {html.escape(str(manifest))} ({len(pm)} rows, by kind "
           f"{html.escape(json.dumps({k: int(v) for k, v in pm['serving_kind'].value_counts().items()}))}); registry {html.escape(str(a.registry))}</p>"
           f"<p>Serving rule v2 (plan section 9): composite plates are SERVED evidence; victims and donors are crop / SINGLE only.</p>"
           f"<p>Red-framed cards = a donor or listed victim that is NOT a crop / SINGLE plate. Total red: <b>{summary['red']}</b></p>"
           f"<ul>{''.join(nav_links)}</ul>")
    (a.out / "index.html").write_text(page("Donor + victim gallery (serving rule v2)", idx, ""), encoding="utf-8")
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
