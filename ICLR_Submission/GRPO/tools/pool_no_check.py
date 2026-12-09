#!/usr/bin/env python3
"""Task pools for a run WITHOUT the integrity check: a shipped pool minus its corrupt rows.

Why (2026-12-07, Amber: "drop integrity check, so it will be removed from reward function, RL
environment, and anchor key"). A corrupt row is the same case as its answer row with one study
swapped; with no gate and no mismatch abstention there is nothing to play on it. The curriculum,
the validation rows and the launcher all REFUSE a pool that still holds one when the check is off
(INTEGRITY_CHECK=0) instead of skipping it in memory: the checkpoint pickers count a validation
step as complete only when its records cover every (pmcid, task_kind) of the pool FILE, so the
file itself has to be the pool that is played.

Write the three pools of the full run (kept rows are the stored bytes, never re-serialised):

    python3 tools/pool_no_check.py --pool data/rl_train.jsonl        --out data/rl_train_nocheck.jsonl
    python3 tools/pool_no_check.py --pool data/rl_val.jsonl          --out data/rl_val_nocheck.jsonl --val
    python3 tools/pool_no_check.py --pool data/rl_val_extended.jsonl --out data/rl_val_extended_nocheck.jsonl --val

--val: a validation pool must split into FULL batches (val_rows.val_batch_size: the largest batch
of at most 96 rows that divides it). When the row count has no such size, answer rows are dropped
one at a time -- the case whose id hashes highest (sha1) first -- until it has; out-of-knowledge
rows, the smaller stratum, are never dropped. rl_val_extended: 311 rows (a prime) -> 310, batch 62.

Launcher preflight (run_rl.sh with INTEGRITY_CHECK=0), each pool in the part it plays:

    python3 tools/pool_no_check.py --check "$POOL" --check-val "$VAL_POOL" --check-val "$VAL_POOL_B" \
        --manifest "$PACK_MANIFEST"

exit 1 when a pool still holds a corrupt row or has no row at all, and -- the pools without the check
are not listed in pack_manifest.json, so the launcher's sha check passes them by -- when a
`<name>_nocheck.jsonl` file is not, row for row, what this tool writes from `<name>.jsonl` beside it
FOR THAT PART (--check: the training pool, every playable row; --check-val: a validation pool, trimmed
as --val trims it), or when that original is not the file the pack lists (sha256), or when the pack
lists `<name>.jsonl` and it is not beside the pool. A pool whose name the pack does not know is a pool
of one's own: only the first two rules apply, and the check says so.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core" / "verl_integration"))
from val_rows import val_batch_size                          # noqa: E402  (torch-free)


def read_lines(path: Path) -> list[bytes]:
    """The pool's rows as the exact bytes they are stored in."""
    return [ln.rstrip(b"\r") for ln in Path(path).read_bytes().split(b"\n") if ln.strip()]


def kind(line: bytes) -> str:
    return str(json.loads(line).get("task_kind") or "answer")


def count_corrupt(path: Path) -> int:
    return sum(1 for ln in read_lines(path) if kind(ln) == "corrupt")


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _has_batch(n: int) -> int | None:
    try:
        return val_batch_size(n)
    except ValueError:
        return None


def derive(lines: list[bytes], val: bool) -> tuple[list[bytes], dict]:
    """-> (the rows to keep, in order and byte-identical; a report). `val`: also trim answer rows
    until the row count has a validation batch size."""
    kept = [ln for ln in lines if kind(ln) != "corrupt"]
    if not kept:
        # nothing to play: the curriculum would go on emitting empty chunks from such a pool
        raise ValueError(f"no row left to play: all {len(lines)} rows of the pool are corrupt tasks")
    report = {"rows_in": len(lines), "corrupt_removed": len(lines) - len(kept), "trimmed": []}
    if val:
        while kept and _has_batch(len(kept)) is None:
            answers = [json.loads(ln)["pmcid"] for ln in kept if kind(ln) == "answer"]
            if not answers:
                raise ValueError("no answer row left to trim and the pool still has no validation batch size")
            drop = max(answers, key=lambda p: hashlib.sha1(str(p).encode()).hexdigest())
            kept = [ln for ln in kept if not (kind(ln) == "answer" and json.loads(ln)["pmcid"] == drop)]
            report["trimmed"].append(drop)
        report["val_batch"] = _has_batch(len(kept))
    kinds: dict[str, int] = {}
    for ln in kept:
        kinds[kind(ln)] = kinds.get(kind(ln), 0) + 1
    report.update(rows_out=len(kept), kinds=dict(sorted(kinds.items())))
    return kept, report


SUFFIX = "_nocheck.jsonl"


def original_of(pool: Path) -> Path | None:
    """The shipped pool a `<name>_nocheck.jsonl` file is written from: `<name>.jsonl` beside it."""
    name = Path(pool).name
    return Path(pool).with_name(name[: -len(SUFFIX)] + ".jsonl") if name.endswith(SUFFIX) else None


def pack_sha(manifest: dict, name: str) -> str | None:
    """The sha256 the pack lists for a pool file, looked up by file name as run_rl.sh does."""
    def base(path) -> str:
        return re.split(r"[\\/]", str(path))[-1]
    pools = manifest.get("pools", {})
    for k in ("train", "val"):
        if base(pools.get(k, {}).get("path", "")) == name:
            return pools[k]["sha256"]
    for e in manifest.get("extra_pools", []):
        if base(e.get("path", "")) == name:
            return e["sha256"]
    return None


def _derived(src: list[bytes], val: bool) -> list[bytes] | None:
    try:
        return derive(src, val)[0]
    except ValueError:
        return None


def check_pool(pool: Path, manifest: Path | None, val: bool = False) -> tuple[bool, list[str]]:
    """The preflight of ONE pool of a run without the check, for the part it plays (`val`: a validation
    pool, else the training pool) -> (may the run start, what to print)."""
    n = count_corrupt(pool)
    if n:
        return False, [f"FATAL {pool} holds {n} corrupt rows, which need the integrity check; this run is "
                       f"without it (INTEGRITY_CHECK=0). Write the pool without them:\n"
                       f"    python3 tools/pool_no_check.py --pool {pool} --out <new file>"
                       f"   (add --val for a validation pool)"]
    lines = read_lines(pool)
    if not lines:
        return False, [f"FATAL {pool} has no row to play"]
    part, flag = ("validation", " --val") if val else ("training", "")
    said = f"[pool_no_check] {pool}: {len(lines)} rows, no corrupt row"
    orig = original_of(pool)
    listed = (pack_sha(json.loads(Path(manifest).read_text(encoding="utf-8")), orig.name)
              if manifest is not None and orig is not None else None)
    if orig is None or not orig.is_file():
        if listed is not None:
            # named as the pack's <name>.jsonl without its corrupt rows, and nothing to hold it against
            return False, [f"FATAL {pool} is named after the pack file {orig.name}, which is not beside it "
                           f"({orig}): its rows cannot be compared with the pack. Put the pool next to "
                           f"{orig.name}, or give a pool of your own another name"]
        why = f"{orig.name} is not beside it" if orig is not None else f"its name is not <name>{SUFFIX}"
        return True, [said, f"WARN {pool}: no shipped pool to compare it with ({why}); "
                            "only the corrupt-row rule was checked"]
    src = read_lines(orig)
    # compared row by row: a copy with other line endings is the same pool
    if _derived(src, val) != lines:
        if _derived(src, not val) == lines:
            other = "--check-val" if not val else "--check"
            return False, [f"FATAL {pool} is what this tool writes from {orig.name} for the other part: it was "
                           f"handed in as the {part} pool, and a {part} pool is written with\n"
                           f"    python3 tools/pool_no_check.py --pool {orig} --out {pool}{flag}\n"
                           f"(the two differ where --val trims rows to full validation batches; as it stands "
                           f"this file passes {other})"]
        return False, [f"FATAL {pool} is not what this tool writes from {orig}: a row is missing, changed or "
                       f"out of place. Write it again:\n"
                       f"    python3 tools/pool_no_check.py --pool {orig} --out {pool}{flag}"]
    said += f"; row for row what this tool writes from {orig.name} for a {part} pool"
    if manifest is None:
        return True, [f"{said}; {orig.name} not compared with a pack (no --manifest)"]
    want = listed
    if want is None:
        return True, [said, f"WARN {orig} is not a pack file of {manifest} (no sha to check)"]
    got = sha256(orig)
    if got != want:
        return False, [f"FATAL {orig}, which {Path(pool).name} is written from, differs from the pack_manifest "
                       f"copy (sha256 {got[:12]} != {want[:12]}, {manifest})"]
    return True, [f"{said}; {orig.name} is the pack's file (sha256 {got[:12]})"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", type=Path, help="the shipped pool (jsonl)")
    ap.add_argument("--out", type=Path, help="where the pool without corrupt rows is written")
    ap.add_argument("--val", action="store_true", help="a validation pool: trim to a row count with a batch size")
    ap.add_argument("--check", type=Path, nargs="+", action="extend", default=[],
                    help="preflight of TRAINING pools: exit 1 if one holds a corrupt row, has no row, or is a "
                         "<name>_nocheck.jsonl file that is not this tool's output from <name>.jsonl beside it")
    ap.add_argument("--check-val", type=Path, nargs="+", action="extend", default=[],
                    help="the same preflight for VALIDATION pools: the output expected is the one --val writes")
    ap.add_argument("--manifest", type=Path,
                    help="with --check / --check-val: pack_manifest.json; the original of each pool must be "
                         "the file it lists")
    a = ap.parse_args()
    if a.check or a.check_val:
        bad = 0
        for pool, val in [(p, False) for p in a.check] + [(p, True) for p in a.check_val]:
            ok, said = check_pool(pool, a.manifest, val=val)
            bad += not ok
            print("\n".join(said))
        return 1 if bad else 0
    if not (a.pool and a.out):
        print("FATAL: give --pool and --out (write a pool) or --check / --check-val (preflight)")
        return 2
    try:
        kept, report = derive(read_lines(a.pool), a.val)
    except ValueError as e:
        print(f"FATAL {a.pool}: {e}; nothing written")
        return 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(a.out.suffix + ".tmp")
    tmp.write_bytes(b"\n".join(kept) + b"\n")               # LF on every platform
    os.replace(tmp, a.out)
    print(f"[pool_no_check] {a.pool} (sha256 {sha256(a.pool)[:12]}) -> {a.out} (sha256 {sha256(a.out)[:12]})")
    print(f"[pool_no_check] {json.dumps(report)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
