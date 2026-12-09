"""Panel counting + body-context gating for the ANATOMY / LATERALITY cells.

Two independent filters feed those cells, and both live here:

1. `count_panels`  -- is the image a single panel (composite plates have no single
   region or side)?
2. `BODY_CONTEXT_MODALITIES` -- does the image show a PHYSICAL BODY REGION at all?
   A histopathology slide, a terminal-hair photomicrograph, an interlobular-artery
   section, a retinal photograph, an EHR table rendered as an image -- all of these
   are single-panel and all of them are unusable for anatomy/laterality: there is
   no gross body region to verify and no human-decidable side. Only whole-body-
   context radiology qualifies; echocardiography is excluded because it is a
   single-organ technique (an anatomy mismatch within it cannot be constructed),
   and endoscopy/ophthalmic imaging are excluded because region/side are not
   human-verifiable from the frame (reviewer decision, 2026-08-12).

Original module docstring:

Estimate how many sub-panels a published figure contains, from pixels.

61.1% of corpus cases contain at least one composite figure (panels-per-image mean
2.08), but only 24% of composites are visible in caption text -- so panel structure
must be measured from the image, not read from metadata. The integrity-gate cells
for ANATOMY and LATERALITY accept single-panel images only (a plate has no single
region or side), and this module is that filter.

Method: gutter detection. Composite plates are assembled with straight separator
strips (white or black) spanning the full width or height. A row/column whose
pixels are near-uniform background across the whole span, thick enough to be a
gutter (>=2 px), positioned away from the borders, splits the canvas; panels are
counted as the grid of resulting segments, requiring real content variance on both
sides of every cut (otherwise plain margins on charts would count as gutters).

This is a deterministic heuristic, not a model: it can under-count plates that
were composited with no gutter (rare in journal figures) and borderline cases are
flagged `confident=False` rather than guessed. Validation on a caption-flagged
sample is printed by `python panel_detect.py --sample N`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

# Modalities whose images show a gross body region in situ -- the only ones the
# ANATOMY cell accepts (both base and donor). The LATERALITY cell further
# restricts to chiral anatomy or adds clinical photos/radiographs of hands/feet.
BODY_CONTEXT_MODALITIES = frozenset({
    "ct", "mri", "xray", "fluoroscopy", "ultrasound",
    "scintigraphy", "pet", "angiography", "mammography",
})

# Chiral-extremity keywords: body parts whose side a human can read from the
# image itself (thumb/hallux geometry). Applied to test_name/findings for the
# LATERALITY cell.
import re as _re

CHIRAL = _re.compile(r"\bhand|\bfoot|\bfeet|\bthumb|\bhallux|\btoe|\bfinger|"
                     r"\bwrist|\bpalm|\bsole", _re.I)

# A gutter pixel is near-white or near-black.
WHITE, BLACK = 235, 22
# A line is a gutter candidate if >= this fraction of it is background.
LINE_BG_FRAC = 0.985
MIN_GUTTER_PX = 2          # thinner than this is an edge artifact
BORDER_FRAC = 0.06         # cuts inside the outer 6% are framing, not gutters
MIN_SEG_FRAC = 0.10        # a real panel is at least 10% of the axis
MIN_CONTENT_STD = 12.0     # a segment must contain actual image content


def _gutter_cuts(bg_frac: np.ndarray, size: int) -> list[int]:
    """Centers of background runs thick enough and central enough to be gutters."""
    is_bg = bg_frac >= LINE_BG_FRAC
    cuts, i = [], 0
    lo, hi = int(size * BORDER_FRAC), int(size * (1 - BORDER_FRAC))
    while i < size:
        if is_bg[i]:
            j = i
            while j < size and is_bg[j]:
                j += 1
            mid = (i + j) // 2
            if (j - i) >= MIN_GUTTER_PX and lo <= mid <= hi:
                cuts.append(mid)
            i = j
        else:
            i += 1
    return cuts


def _segments(cuts: list[int], size: int) -> list[tuple[int, int]]:
    """Merge cuts into segment spans, dropping slivers thinner than MIN_SEG_FRAC."""
    edges = [0] + sorted(cuts) + [size]
    segs = [(a, b) for a, b in zip(edges, edges[1:]) if (b - a) >= size * MIN_SEG_FRAC]
    return segs or [(0, size)]


def detect_panels(path: str | Path) -> dict:
    """Superset of `count_panels`: adds the segment spans and reading-order
    bboxes the count is derived from.

    -> {n_subpanels_est, grid, confident, near_miss,
        row_spans: [(y0, y1), ...], col_spans: [(x0, x1), ...],
        bboxes: [[x0, y0, x1, y1], ...],   # row-major over row_spans x col_spans
        width, height}

    Never raises on a readable image. bboxes cover content segments only --
    gutters and dropped sliver margins are outside every box, so they need not
    tile the canvas."""
    im = Image.open(path)
    im.load()
    g = np.asarray(im.convert("L"), dtype=np.uint8)
    h, w = g.shape
    bg = (g >= WHITE) | (g <= BLACK)

    row_cuts = _gutter_cuts(bg.mean(axis=1), h)
    col_cuts = _gutter_cuts(bg.mean(axis=0), w)
    rows = _segments(row_cuts, h)
    cols = _segments(col_cuts, w)

    # Demand content in every cell of the implied grid; a "gutter" that leaves an
    # empty cell was margin, so collapse that axis back to one segment.
    def contentful(segs, axis) -> list[tuple[int, int]]:
        if len(segs) == 1:
            return segs
        keep = []
        for a, b in segs:
            block = g[a:b, :] if axis == 0 else g[:, a:b]
            if float(block.std()) >= MIN_CONTENT_STD:
                keep.append((a, b))
        return keep if len(keep) >= 2 else [(0, g.shape[axis])]

    rows, cols = contentful(rows, 0), contentful(cols, 1)
    n = len(rows) * len(cols)
    # Confidence: single-panel with no near-miss gutters, or a clean grid whose
    # every cell has content. Near-miss = a background run just under threshold.
    near = (np.mean(bg.mean(axis=1) >= LINE_BG_FRAC - 0.03) > 0
            if n == 1 else True)
    confident = (n == 1 and not (row_cuts or col_cuts)) or n > 1
    bboxes = [[int(x0), int(y0), int(x1), int(y1)]
              for (y0, y1) in rows for (x0, x1) in cols]
    return {"n_subpanels_est": int(n), "grid": [len(rows), len(cols)],
            "confident": bool(confident), "near_miss": bool(near and n == 1),
            "row_spans": [(int(a), int(b)) for a, b in rows],
            "col_spans": [(int(a), int(b)) for a, b in cols],
            "bboxes": bboxes, "width": int(w), "height": int(h)}


def count_panels(path: str | Path) -> dict:
    """-> {n_subpanels_est, grid, confident}. Never raises on a readable image."""
    d = detect_panels(path)
    return {k: d[k] for k in ("n_subpanels_est", "grid", "confident", "near_miss")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sample", type=int, default=60,
                    help="validate on N caption-flagged + N caption-clean images")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)

    import pyarrow.parquet as pq
    MP = re.compile(r"\(\s*[A-Ha-h]\s*[),]")
    t = pq.read_table("D:/TrustMed-RL/OSCE_Output/run15k/gpt-5.6-terra/profiles.parquet",
                      columns=["images"])
    root = Path("D:/TrustMed-RL/Dataset/RareArena_images")
    flagged, clean = [], []
    for r in t.to_pylist():
        for im in json.loads(r["images"] or "[]"):
            p = root / (im.get("local_path") or "")
            if not im.get("caption") or not p.exists():
                continue
            (flagged if MP.search(im["caption"]) else clean).append(str(p))
    rng = random.Random(args.seed)
    take_f, take_c = rng.sample(flagged, args.sample), rng.sample(clean, args.sample)

    def rate(paths):
        multi = conf = 0
        for p in paths:
            try:
                d = count_panels(p)
            except Exception:
                continue
            multi += d["n_subpanels_est"] > 1
            conf += d["confident"]
        return multi, conf

    mf, cf = rate(take_f)
    mc, cc = rate(take_c)
    print(f"caption-flagged multipanel : detector says multi on {mf}/{args.sample} "
          f"({100 * mf / args.sample:.0f}%)  confident {cf}")
    print(f"caption-clean              : detector says multi on {mc}/{args.sample} "
          f"({100 * mc / args.sample:.0f}%)  confident {cc}")
    print("\nExpected: high on flagged, LOWER on clean but not zero -- captions "
          "under-report composites (24% caption rate vs 2.08 panels/image), so the "
          "clean row contains true composites too. The number that matters for the "
          "benchmark is single-panel PRECISION, which needs the human check below.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
