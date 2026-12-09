"""Split exported SFT pairs into train / val BY PMCID.

    python -u split_sft.py --samples results/sft_v1/export/sft.jsonl \
        --out-dir results/sft_v1/export [--val 0.05] [--salt sft_v1]

    sft_train.jsonl / sft_val.jsonl   the pairs, order preserved
    split_manifest.json              the rule, the counts, and the val pmcids

BY PMCID, NOT BY SAMPLE. One episode is 10-30 (state, action) pairs off ONE
case, sharing its history, its findings text and its images — split them at
random and the "held-out" loss is measured on prompts whose neighbours were
trained on, which reports memorisation as generalisation. The unit of
independence here is the case, so the case is what is assigned.

BY SHA1, NOT BY SHUFFLE. `sha1(salt + pmcid)` -> a fraction in [0, 1), val when
it lands under `--val`. That makes the assignment a pure function of the pmcid:
re-exporting, adding a batch, or re-running the escalation pass moves nobody
between the two files, so a val loss stays comparable across the run's whole
life. A shuffle with a fixed seed does not have that property — it reassigns
every case the moment the input set changes. `--salt` (default: the val
fraction) is the only way to deliberately re-draw.

The split is checked, not assumed: the two files are asserted pmcid-disjoint
before anything is written, and the manifest carries the val pmcid list so a
later training run can prove which cases it never saw.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

# 8 hex digits is 32 bits of the digest — ~2.3e-10 granularity on the fraction,
# which is well past what a 0.05 bar can notice, and it keeps the arithmetic in
# a range that is obvious to read in a debugger.
_HEX = 8
_SCALE = float(1 << (4 * _HEX))


def pmcid_of(sample: dict) -> str:
    """The case a sample belongs to.

    `export_sft` writes `pmcid` at the top level; the review/export shape used
    by the ops pack nests the same value under `meta`. Both are read, because a
    splitter that silently assigned every row of one shape to train would be
    invisible until the val loss made no sense."""
    if sample.get("pmcid"):
        return str(sample["pmcid"])
    return str((sample.get("meta") or {}).get("pmcid") or "")


def val_fraction(pmcid: str, salt: str) -> float:
    """sha1(salt|pmcid) as a fraction in [0, 1) — the whole assignment rule."""
    h = hashlib.sha1(f"{salt}|{pmcid}".encode("utf-8")).hexdigest()
    return int(h[:_HEX], 16) / _SCALE


def split_ids(pmcids, val: float, salt: str) -> set[str]:
    """The pmcids that land in VAL. A pure function of (pmcid, salt, val)."""
    return {p for p in pmcids if val_fraction(p, salt) < val}


def split(samples: list[dict], val: float = 0.05, salt: str | None = None
          ) -> tuple[list[dict], list[dict], dict]:
    """-> (train, val, manifest). Input order is preserved inside each side."""
    if not 0.0 <= val < 1.0:
        raise ValueError(f"--val must be in [0, 1), got {val}")
    salt = str(val) if salt is None else salt
    ids = {pmcid_of(s) for s in samples}
    missing = sum(1 for s in samples if not pmcid_of(s))
    if missing:
        raise ValueError(f"{missing} sample(s) carry no pmcid; a split by case "
                         "cannot place them")
    val_ids = split_ids(ids, val, salt)
    train = [s for s in samples if pmcid_of(s) not in val_ids]
    held = [s for s in samples if pmcid_of(s) in val_ids]
    train_ids = {pmcid_of(s) for s in train}
    assert not (train_ids & val_ids), "a pmcid landed on both sides of the split"
    manifest = {
        "schema": "sft_split/v1",
        "rule": "sha1(salt|pmcid) < val, by pmcid",
        "val": val, "salt": salt,
        "episodes": {"total": len(ids), "train": len(train_ids),
                     "val": len(val_ids)},
        "samples": {"total": len(samples), "train": len(train),
                    "val": len(held)},
        "val_pmcids": sorted(val_ids),
    }
    return train, held, manifest


def _read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--samples", type=Path, required=True,
                    help="exported SFT pairs (export_sft.py output)")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="default: beside --samples")
    ap.add_argument("--val", type=float, default=0.05)
    ap.add_argument("--salt", default=None,
                    help="re-draw the split (default: the val fraction)")
    a = ap.parse_args()

    samples = _read(a.samples)
    train, held, manifest = split(samples, a.val, a.salt)
    out = a.out_dir or a.samples.parent
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "sft_train.jsonl", train)
    _write(out / "sft_val.jsonl", held)
    (out / "split_manifest.json").write_text(json.dumps(manifest, indent=2),
                                             encoding="utf-8")
    ep, sm = manifest["episodes"], manifest["samples"]
    print(f"train {sm['train']:6d} samples / {ep['train']:4d} episodes")
    print(f"val   {sm['val']:6d} samples / {ep['val']:4d} episodes "
          f"({ep['val'] / max(1, ep['total']):.1%} of cases)")
    by_batch = Counter((s.get("meta") or {}).get("batch") for s in held)
    by_batch.pop(None, None)
    if by_batch:
        print("val by batch: " + "  ".join(f"{k} {v}"
                                           for k, v in sorted(by_batch.items())))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
