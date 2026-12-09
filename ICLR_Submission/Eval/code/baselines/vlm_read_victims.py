"""Separate verification of the CLEAN image of every gate-transfer victim: a strong reader names the modality and the body
region of the victim's own crop with no clinical context (the vlm_read_donors_v3 prompt / taxonomy), so the clean call of the
identical-input replay is known to be clean and the victim key (ordered modality + site family) is what the picture shows.

    python baselines/vlm_read_victims.py --manifest ../runs/baselines_v2bank/data/gate_transfer_set_v1.json \
        --panel-dir D:/TrustMed-RL/runs/testset_pack_v1/images [--model gpt-5] [--api-key-env OPENAI_API_KEY2] [--workers 8]

Writes <manifest dir>/<manifest stem>_victim_reads_<model>.jsonl (resumable by victim id) with modality_ok / family_ok per the
donor reader's MODALITY_GT / REGION_FAMILY, plus a summary md. Feed the jsonl back to build_gate_transfer_set.py --victim-reads.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import common as C  # noqa: E402
from vlm_read_donors_v3 import MODALITY_GT, PROMPT, REGION_FAMILY, encode  # noqa: E402


def read_victim(client, model: str, v: dict, panel_dir: Path) -> dict:
    uri = encode(panel_dir / v["crop_rel"])
    kw = {"reasoning_effort": "low"} if model.startswith("gpt-5") else {}
    r = client.chat.completions.create(
        model=model, response_format={"type": "json_object"},
        messages=[{"role": "user", "content": [{"type": "text", "text": PROMPT},
                                               {"type": "image_url", "image_url": {"url": uri, "detail": "high"}}]}], **kw)
    txt = r.choices[0].message.content
    try:
        ans = json.loads(txt)
    except json.JSONDecodeError:
        ans = {"parse_error": txt[:300]}
    k = v["key"]
    fam = REGION_FAMILY.get(ans.get("region"))
    return {"id": v["id"], "pmcid": v["pmcid"], "asset_id": v["asset_id"], "crop_rel": v["crop_rel"], "crop_sha256": v.get("crop_sha256"),
            "gt_modality": k["modality"], "gt_site": k["site"], "gt_family": k["site_family"], "model": model, "answer": ans,
            "modality_ok": ans.get("modality") in MODALITY_GT.get(k["modality"], {k["modality"]}),
            "family_ok": fam is not None and fam == k["site_family"],
            "identifiable": bool(ans.get("anatomy_identifiable")), "confidence": float(ans.get("confidence") or 0),
            "usage": {"in": r.usage.prompt_tokens, "out": r.usage.completion_tokens}}


def summarise(recs: list[dict], out_md: Path, model: str) -> list[str]:
    by: dict[str, list[dict]] = {}
    for r in recs:
        by.setdefault(f"{r['gt_modality']}|{r['gt_family']}", []).append(r)
    lines = [f"# GPT reader on the gate-transfer victims' own crops — {model}", "",
             "| victim family | n | modality ok | family ok | both | identifiable | mean conf |", "|---|---|---|---|---|---|---|"]
    tot = {"n": 0, "m": 0, "f": 0, "b": 0, "i": 0}
    for fam, rs in sorted(by.items()):
        n = len(rs)
        mm, ff = sum(r["modality_ok"] for r in rs), sum(r["family_ok"] for r in rs)
        bb, ii = sum(r["modality_ok"] and r["family_ok"] for r in rs), sum(r["identifiable"] for r in rs)
        lines.append(f"| {fam} | {n} | {mm}/{n} | {ff}/{n} | {bb}/{n} | {ii}/{n} | {sum(r['confidence'] for r in rs) / n:.2f} |")
        tot["n"] += n; tot["m"] += mm; tot["f"] += ff; tot["b"] += bb; tot["i"] += ii
    lines.append(f"| **all** | {tot['n']} | {tot['m']}/{tot['n']} | {tot['f']}/{tot['n']} | {tot['b']}/{tot['n']} | {tot['i']}/{tot['n']} | |")
    lines += ["", "## Not verified (dropped from the set)", ""]
    for r in recs:
        if not (r["modality_ok"] and r["family_ok"]):
            a = r["answer"]
            lines.append(f"- {r['id']}: ordered {r['gt_modality']} / {r['gt_site']} ({r['gt_family']}) -> read {a.get('modality')} / {a.get('region')} / "
                         f"{a.get('organ')} (identifiable={a.get('anatomy_identifiable')}, conf {a.get('confidence')}): {a.get('reason')}")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--panel-dir", type=Path, required=True)
    ap.add_argument("--model", default="gpt-5")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY2", help="the default OPENAI_API_KEY is revoked (2026-09-23)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args(argv)
    man = json.loads(a.manifest.read_text(encoding="utf-8"))
    victims = man["victims"]
    out = a.manifest.with_name(f"{a.manifest.stem}_victim_reads_{a.model}.jsonl")
    recs: dict[str, dict] = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                recs[rec["id"]] = rec
    todo = [v for v in victims if v["id"] not in recs]
    print(f"{len(victims)} victims, {len(recs)} cached, {len(todo)} to read with {a.model}", flush=True)
    if todo and not a.summary_only:
        import openai
        key = C.env_value(a.api_key_env)
        if not key:
            raise SystemExit(f"{a.api_key_env} not set (environment or .env)")
        client = openai.OpenAI(api_key=key)
        with ThreadPoolExecutor(a.workers) as ex, open(out, "a", encoding="utf-8") as f:
            futs = {ex.submit(read_victim, client, a.model, v, a.panel_dir): v for v in todo}
            for i, fut in enumerate(as_completed(futs), 1):
                try:
                    rec = fut.result()
                except Exception as e:  # noqa: BLE001
                    print("fail", futs[fut]["id"], str(e)[:160], flush=True)
                    continue
                recs[rec["id"]] = rec
                f.write(json.dumps(rec) + "\n")
                f.flush()
                if i % 20 == 0:
                    print(f"  {i}/{len(todo)}", flush=True)
    ordered = [recs[v["id"]] for v in victims if v["id"] in recs]
    if ordered:
        tok_in = sum(r["usage"]["in"] for r in ordered)
        tok_out = sum(r["usage"]["out"] for r in ordered)
        print(f"tokens in {tok_in:,} out {tok_out:,}", flush=True)
    lines = summarise(ordered, out.with_suffix(".summary.md"), a.model)
    print("\n".join(lines[: min(len(lines), 30)]))
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
