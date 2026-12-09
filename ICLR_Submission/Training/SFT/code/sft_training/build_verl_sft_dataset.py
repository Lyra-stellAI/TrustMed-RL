"""Export pairs -> verl SFT parquet for Qwen3-VL-8B-Instruct.

    python -u sft_training/build_verl_sft_dataset.py \
        --train results/sft_full_v1/export/sft_train.jsonl \
        --val   results/sft_full_v1/export/sft_val.jsonl \
        --qc-manifest results/sft_full_v1/qc_manifest.json \
        --out-dir results/sft_full_v1/export/verl

Input rows are export_sft.py pairs — one DOCTOR DECISION each:
    {"pmcid","turn","phase","images":[abs paths],"prompt","response"}
with the prompt byte-identical to what the teacher saw and images to be
attached BEFORE the text (export_sft contract).

Output: sft_train.parquet / sft_val.parquet, one row per pair:
    messages   [{role:"user",   content:[{"type":"image","image": path}xN,
                                         {"type":"text","text": prompt}]},
                {role:"assistant","content":[{"type":"text",
                                              "text": response}]}]
               (assistant content is part-list shaped too — one arrow struct
                type per column; Qwen's chat template accepts it for any role)
    images     [abs paths]           # flat copy for loaders that want it
    prompt / response / pmcid / phase / turn
`messages` follows the Qwen-VL chat convention (qwen_vl_utils reads the
"image" key; images precede the text part). Loss is on the assistant turn
only — single-turn pairs, so every trainer's masking agrees.

QC GATE: --qc-manifest keeps only episodes whose qc reasons are EMPTY (the
survivors of all three stages — sft_qc_manifest/v1 `episodes[]`). Join is by
pmcid: SFT collection runs rollouts=1 (asserted). Without the flag the pairs
pass through unfiltered (e.g. a dry run).

The pmcid-level train/val split is split_sft.py's job and is trusted here —
this builder re-asserts disjointness and never reassigns.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def kept_pmcids(qc_path: Path) -> set[str]:
    qc = json.loads(qc_path.read_text(encoding="utf-8"))
    assert qc.get("schema") == "sft_qc_manifest/v1", qc.get("schema")
    eps = qc["episodes"]
    keys = Counter(e["pmcid"] for e in eps)
    dup = {p for p, n in keys.items() if n > 1}
    assert not dup, f"rollouts>1 for {sorted(dup)[:5]} — pmcid join unsafe"
    return {e["pmcid"] for e in eps if not e["reasons"]}


def to_rows(pairs: list[dict], keep: set[str] | None) -> tuple[list[dict], dict]:
    rows, missing_img = [], []
    for p in pairs:
        if keep is not None and p["pmcid"] not in keep:
            continue
        imgs = [str(Path(x)) for x in (p.get("images") or [])]
        for x in imgs:
            if not Path(x).exists():
                missing_img.append(x)
        content = ([{"type": "image", "image": x} for x in imgs]
                   + [{"type": "text", "text": p["prompt"]}])
        # assistant content in the SAME list-of-parts shape as the user turn:
        # arrow needs one struct type per column, and the Qwen chat template
        # accepts part-lists for every role
        rows.append({"messages": [{"role": "user", "content": content},
                                  {"role": "assistant",
                                   "content": [{"type": "text",
                                                "text": p["response"]}]}],
                     "images": imgs, "prompt": p["prompt"],
                     "response": p["response"], "pmcid": p["pmcid"],
                     "phase": p.get("phase", ""), "turn": p.get("turn", -1)})
    lens = sorted(len(r["prompt"]) + len(r["response"]) for r in rows) or [0]
    stats = {"pairs": len(rows),
             "episodes": len({r["pmcid"] for r in rows}),
             "images_per_pair": dict(Counter(len(r["images"])
                                             for r in rows).most_common()),
             "missing_images": len(missing_img),
             # chars/4 ~ tokens; image tokens come ON TOP (cap them with the
             # processor's max_pixels — see run_sft_qwen3vl.sh)
             "approx_text_tokens_p50": lens[len(lens) // 2] // 4,
             "approx_text_tokens_p95": lens[int(len(lens) * 0.95) - 1] // 4,
             "approx_text_tokens_max": lens[-1] // 4}
    assert not missing_img, f"{len(missing_img)} image paths missing, first: " \
                            f"{missing_img[:3]}"
    return rows, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--val", type=Path, required=True)
    ap.add_argument("--qc-manifest", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()

    keep = kept_pmcids(a.qc_manifest) if a.qc_manifest else None
    if keep is not None:
        print(f"qc keeps: {len(keep)} episodes")
    tr_rows, tr_stats = to_rows(read_jsonl(a.train), keep)
    va_rows, va_stats = to_rows(read_jsonl(a.val), keep)
    tr_p = {r["pmcid"] for r in tr_rows}
    va_p = {r["pmcid"] for r in va_rows}
    assert not (tr_p & va_p), f"train/val pmcid overlap: {sorted(tr_p & va_p)[:5]}"

    a.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(tr_rows).to_parquet(a.out_dir / "sft_train.parquet",
                                     index=False)
    pd.DataFrame(va_rows).to_parquet(a.out_dir / "sft_val.parquet",
                                     index=False)
    manifest = {"schema": "verl_sft_dataset/v1",
                "qc_manifest": str(a.qc_manifest) if a.qc_manifest else None,
                "train": tr_stats, "val": va_stats}
    (a.out_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
