"""Step 8/12 (embeddings) -- Local MedCPT-Article-Encoder encode (delta + small corpora).

Encodes every corpus row that still has no vector with MedCPT-Article-Encoder on
a GPU. For pubmed that is only the post-snapshot delta step 7 could not cover
(~4.5M rows); for statpearls/textbooks/wikipedia -- which have no PMIDs and so no
NCBI vectors to join -- it is every row. Checkpointed after every 8,192-row slice,
so a killed run resumes instead of restarting. Coverage must reach 1.0: step 10
refuses to index a partially embedded corpus.

Example:
    python scripts/ICLR2027submission/embeds_encode_medcpt.py --corpus statpearls --device cuda
    python scripts/ICLR2027submission/embeds_encode_medcpt.py --corpus pubmed --device cuda --batch-size 128

Pipeline position: after step 7 for pubmed; directly after steps 4-6 for the other
three corpora. Precedes steps 9-10.

--------------------------------------------------------------------------
Original module documentation follows, unchanged.
--------------------------------------------------------------------------
Encode rows with no NCBI-precomputed embedding using MedCPT-Article-Encoder
locally -- the fallback half of the dense-embeddings stage
(embeds_join_ncbi.py is the NCBI-precomputed half; README.md, steps 7-8).

Two distinct callers:
  - pubmed (has has_vec.npy from embeds_join_ncbi.py): encodes only the
    POST-SNAPSHOT DELTA -- rows the NCBI dump predates (~2-5M rows, since
    the dump's snapshot is older than our 2026-07-30 corpus). After this
    runs, has_vec.mean() must reach 1.0 (stored as
    manifest["vec_coverage_final"]) -- index_build_faiss.py refuses to
    run on partial coverage.
  - statpearls/textbooks (no has_vec.npy -- these corpora have no PMIDs to
    join NCBI vectors against in the first place): this script is the ONLY
    embedding source, so it creates both embeds_fp16.npy and has_vec.npy
    from scratch and encodes every row.

Usage:
    python scripts/ICLR2027submission/embeds_encode_medcpt.py --corpus pubmed --device cuda --batch-size 128
    python scripts/ICLR2027submission/embeds_encode_medcpt.py --corpus statpearls --device cuda
    python scripts/ICLR2027submission/embeds_encode_medcpt.py --corpus textbooks --device cuda --fp16
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# parents[2], not [1] as in scripts/: this copy sits one directory deeper
# (scripts/ICLR2027submission/), so the repo root is two levels up. The
# bootstrap is otherwise unchanged -- every script here runs from the repo
# root exactly like the original it was copied from.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from medical_search.local_corpus import resolve_root
from medical_search.local_corpus.dense import EMBED_DIM
from medical_search.local_corpus.manifest import read_manifest, write_manifest
from medical_search.local_corpus.store import CorpusStore

SLICE_SIZE = 8_192


# --------------------------------------------------------------------------
# Pure logic -- no torch. Unit tested directly in test_local_dense.py.
# --------------------------------------------------------------------------


def rows_needing_encode(has_vec, n: int):
    """Ascending row ids that still need an ArticleEncoder vector.
    `has_vec=None` (no has_vec.npy on disk yet -- statpearls/textbooks have
    no PMIDs to have joined NCBI vectors against) means "every row";
    otherwise the rows where has_vec is False. Snapshotted ONCE per main()
    invocation as the fixed target list a resumed run's cursor indexes
    into (see read_encode_progress) -- NOT recomputed per slice."""
    if has_vec is None:
        return np.arange(n, dtype=np.int64)
    return np.flatnonzero(~np.asarray(has_vec))


def read_encode_progress(path, total_targets: int) -> int:
    """0 if `path` doesn't exist, or if its saved total_targets no longer
    matches `total_targets` -- the eligible-row set changed size since the
    checkpoint was written (e.g. the NCBI join ran again in between and
    covered more rows), so the saved cursor no longer indexes into the SAME
    target array (rows_needing_encode's return value) and resuming from it
    would encode the wrong rows. Otherwise the saved cursor."""
    path = Path(path)
    if not path.exists():
        return 0
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("total_targets") != total_targets:
        return 0
    return int(payload.get("cursor", 0))


def write_encode_progress(path, cursor: int, total_targets: int) -> None:
    """Atomic (tmp-file-then-os.replace, same pattern as manifest.py's
    write_manifest) checkpoint written after every slice -- a killed
    process resumes from the last completed slice instead of re-encoding
    from row 0. main() deletes this file on a clean finish so a later,
    unrelated re-run doesn't see a stale total_targets and mistake it for
    real resumable progress."""
    import tempfile

    path = Path(path)
    payload = {
        "cursor": cursor,
        "total_targets": total_targets,
        "written_at": datetime.now(timezone.utc).isoformat(),
    }
    fd, tmp_name = tempfile.mkstemp(prefix=".encode_progress-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.remove(tmp_name)
        except OSError:
            pass
        raise


# --------------------------------------------------------------------------
# torch-backed encode loop -- real-run only, not unit tested.
# --------------------------------------------------------------------------


def _open_or_create_targets(corpus_dir: Path, n: int):
    embeds_path = corpus_dir / "embeds_fp16.npy"
    has_vec_path = corpus_dir / "has_vec.npy"

    if embeds_path.exists():
        memmap = np.lib.format.open_memmap(embeds_path, mode="r+")
        if memmap.shape != (n, EMBED_DIM):
            raise ValueError(
                f"{embeds_path} shape {memmap.shape} != expected ({n}, {EMBED_DIM}) -- "
                "corpus grew/shrank since this file was created; investigate before encoding."
            )
        if memmap.dtype != np.float16:
            # A wrong-dtype pre-existing file would silently poison the
            # fp16 memmap contract index_build_faiss.py depends on --
            # fail loudly at reopen time rather than writing float16-cast
            # values into an array some other dtype expects to own.
            raise ValueError(
                f"{embeds_path} dtype {memmap.dtype} != expected float16 -- investigate before encoding."
            )
    else:
        memmap = np.lib.format.open_memmap(
            embeds_path, mode="w+", dtype=np.float16, shape=(n, EMBED_DIM)
        )

    has_vec_existed = has_vec_path.exists()
    if has_vec_existed:
        has_vec = np.lib.format.open_memmap(has_vec_path, mode="r+")
        if has_vec.dtype != np.bool_:
            raise ValueError(
                f"{has_vec_path} dtype {has_vec.dtype} != expected bool -- investigate before encoding."
            )
    else:
        has_vec = np.lib.format.open_memmap(has_vec_path, mode="w+", dtype=np.bool_, shape=(n,))
        has_vec[:] = False

    return memmap, has_vec, has_vec_existed


def main(
    corpus: str,
    root: Path,
    device: str = None,
    batch_size: int = 128,
    fp16: bool = False,
    slice_size: int = SLICE_SIZE,
) -> dict:
    corpus_dir = Path(root) / corpus
    if not (corpus_dir / "manifest.json").exists():
        raise FileNotFoundError(
            f"{corpus_dir} has no manifest.json -- build the corpus itself "
            f"(CorpusStore.build via its own script) before encoding embeddings."
        )

    store = CorpusStore(corpus_dir)
    n = len(store)

    memmap, has_vec, has_vec_existed = _open_or_create_targets(corpus_dir, n)
    rows_to_encode = rows_needing_encode(has_vec if has_vec_existed else None, n)
    if has_vec_existed:
        print(
            f"{corpus}: has_vec.npy found -- {len(rows_to_encode)}/{n} rows need encoding "
            f"(coverage={has_vec.mean():.4f})"
        )
    else:
        print(f"{corpus}: no has_vec.npy -- encoding all {n} rows")

    total = len(rows_to_encode)
    progress_path = corpus_dir / "encode_progress.json"
    cursor = read_encode_progress(progress_path, total)
    if cursor:
        print(f"{corpus}: resuming from cursor={cursor}/{total}")

    if total == 0:
        print(f"{corpus}: nothing to encode (coverage already 1.0)")
    else:
        from medical_search.local_corpus.dense import ArticleEncoder  # lazy: torch

        encoder = ArticleEncoder(device=device, batch_size=batch_size, fp16=fp16)
        print(
            f"{corpus}: encoding on device={encoder.device} batch_size={batch_size} "
            f"fp16={fp16} slice_size={slice_size}"
        )

        started = time.monotonic()
        rows_done_this_run = 0
        for slice_start in range(cursor, total, slice_size):
            slice_end = min(slice_start + slice_size, total)
            row_ids = rows_to_encode[slice_start:slice_end]

            docs = store.get(row_ids.tolist())
            pairs = [(doc["title"], doc["content"]) for doc in docs]
            vectors = encoder(pairs)

            memmap[row_ids] = vectors.astype(np.float16)
            has_vec[row_ids] = True
            rows_done_this_run += len(row_ids)

            # Force this slice's writes to disk BEFORE the progress
            # checkpoint below claims it done -- a hard crash between an
            # unflushed write and the checkpoint would otherwise let a
            # resumed run skip re-encoding rows that never actually made it
            # to disk.
            memmap.flush()
            has_vec.flush()

            write_encode_progress(progress_path, slice_end, total)

            elapsed = time.monotonic() - started
            rate = rows_done_this_run / elapsed if elapsed > 0 else 0.0
            print(
                f"{corpus}: encoded {slice_end}/{total} ({rate:.1f} rows/s, {elapsed:.1f}s elapsed)"
            )

        # Clean finish -- see write_encode_progress's docstring for why this
        # is deleted rather than left at cursor==total.
        progress_path.unlink(missing_ok=True)

    coverage_final = float(has_vec.mean())
    print(f"{corpus}: coverage_final={coverage_final:.4f}")

    manifest = read_manifest(corpus_dir)
    manifest["vec_coverage_final"] = coverage_final
    write_manifest(corpus_dir, manifest)
    return manifest


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, help="corpus subdir name, e.g. 'textbooks'")
    parser.add_argument("--root", type=Path, default=resolve_root())
    parser.add_argument("--device", default=None, help="default: cuda if available else cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="torch.autocast fp16 compute for throughput (off by default). Output is still "
        "stored as float16 either way (embeds_fp16.npy), so the extra precision loss from "
        "autocast's internal compute is negligible on top of that.",
    )
    parser.add_argument("--slice-size", type=int, default=SLICE_SIZE)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(
        args.corpus,
        args.root,
        device=args.device,
        batch_size=args.batch_size,
        fp16=args.fp16,
        slice_size=args.slice_size,
    )
