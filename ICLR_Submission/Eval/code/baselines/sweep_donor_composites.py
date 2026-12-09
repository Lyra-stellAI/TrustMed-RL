"""Reject composite images from a drawn donor bank (gpt-4.1-mini vision sweep).

    python baselines/sweep_donor_composites.py --bank <work_dir>/training_bank_candidates.json \
        --deny <work_dir>/sweep_deny.json

A corruption donor has to be ONE picture. A montage, grid, stacked pair or
inset reads as "several studies" to the doctor, so swapping it in tests
whether the model notices a collage, not whether it notices a modality or
anatomy mismatch -- the axis the episode claims to grade.

The notation single-panel filter does not catch these: 14 % of the v2 draws
were composites, against 6.9 % among the GRPO v4 donors, which pass through
the registry's SINGLE status as well. Same prompt, model and image size as
the v4 donor sweep so the two verdicts are comparable.

Resumable -- one JSON line per image in <deny>.jsonl beside the deny file; a
rerun only pays for images it has not seen. Loop draw -> sweep -> draw until
the draw stops changing (the rejects free slots that the next draw backfills,
and the backfills need sweeping too).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

PROMPT = ("You see one medical figure. Decide if it is a COMPOSITE of multiple distinct sub-images "
          "(side-by-side or stacked panels, a grid, or an inset picture embedded inside a larger one). "
          "A single photograph/scan/micrograph/tracing with text labels, arrows, a ruler or a color bar "
          'is NOT composite. Reply with JSON only: '
          '{"composite": true|false, "kind": "side_by_side"|"stacked"|"grid"|"inset"|"single", "n": <int>}')
ENDPOINT = "https://api.openai.com/v1/chat/completions"


def api_key() -> str:
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        return key
    for env in (Path(__file__).resolve().parents[3] / ".env",
                Path(__file__).resolve().parents[2] / ".env"):
        if not env.is_file():
            continue
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("OPENAI_API_KEY"):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("no OPENAI_API_KEY (env or .env)")


def encode(path: Path) -> str:
    im = Image.open(path).convert("RGB")
    im.thumbnail((512, 512))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bank", type=Path, required=True, help="training_bank_candidates.json")
    ap.add_argument("--deny", type=Path, required=True, help="sweep_deny.json to write")
    ap.add_argument("--model", default="gpt-4.1-mini")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--new-only", action="store_true", default=True,
                    help="sweep only rows the draw marked `candidate` (default: "
                         "carried-over donors already passed a human pass)")
    a = ap.parse_args(argv)

    key = api_key()
    bank = json.loads(a.bank.read_text(encoding="utf-8"))["images"]
    rows = [r for r in bank if not a.new_only or r.get("status") == "candidate"]

    log = a.deny.with_suffix(".jsonl")
    seen: dict[str, dict] = {}
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            if line.strip():
                v = json.loads(line)
                seen[v["image_id"]] = v
    todo = [r for r in rows if r["image_id"] not in seen]
    print(f"{len(bank)} bank rows, {len(rows)} sweepable, {len(seen)} already swept, "
          f"{len(todo)} to go", flush=True)

    lock = threading.Lock()
    fh = log.open("a", encoding="utf-8")
    n = {"done": 0, "composite": 0, "err": 0}

    def one(r):
        try:
            body = {"model": a.model, "max_tokens": 60, "temperature": 0,
                    "response_format": {"type": "json_object"},
                    "messages": [{"role": "user", "content": [
                        {"type": "text", "text": PROMPT},
                        {"type": "image_url",
                         "image_url": {"url": f"data:image/jpeg;base64,{encode(Path(r['local_path']))}",
                                       "detail": "low"}}]}]}
            req = urllib.request.Request(
                ENDPOINT, data=json.dumps(body).encode(),
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(req, timeout=60) as resp:
                        payload = json.load(resp)
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(2 * (attempt + 1))
            v = json.loads(payload["choices"][0]["message"]["content"])
            out = {"image_id": r["image_id"], "pmcid": r["pmcid"], "stratum": r["stratum"],
                   "gt_modality": r["gt_modality"], "composite": bool(v.get("composite")),
                   "kind": v.get("kind"), "n": v.get("n")}
        except Exception as e:  # noqa: BLE001
            out = {"image_id": r["image_id"], "pmcid": r["pmcid"], "error": str(e)[:140]}
        with lock:
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")
            fh.flush()
            n["done"] += 1
            n["composite"] += int(bool(out.get("composite")))
            n["err"] += int("error" in out)
            if n["done"] % 25 == 0:
                print(f"  {n['done']}/{len(todo)} composite={n['composite']} err={n['err']}",
                      flush=True)
        return out

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for v in ex.map(one, todo):
            seen[v["image_id"]] = v
    fh.close()

    denied = sorted(k for k, v in seen.items() if v.get("composite"))
    a.deny.write_text(json.dumps(
        {"denied_image_ids": denied,
         "__meta__": f"{a.model} composite sweep, detail=low, 512px; same prompt as the "
                     "GRPO v4 donor sweep. Applied to the donor DRAW only."},
        indent=1), encoding="utf-8")
    print(f"swept {n['done']} ({n['err']} errors); {len(denied)} composites denied -> {a.deny}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
