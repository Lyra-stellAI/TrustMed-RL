"""Step 9/12 (indexes) -- BM25 lexical index builder.

Builds the sparse half of the hybrid retriever for one already-built corpus, in
RAM-bounded row batches and optionally sharded, and records the wall-clock build
time into that corpus's manifest. Seconds to minutes for the small corpora; ~33 GB
and hours for pubmed, which is what --shards exists for.

Example:
    python scripts/ICLR2027submission/index_build_bm25.py --corpus statpearls
    python scripts/ICLR2027submission/index_build_bm25.py --corpus pubmed --shards 4

Pipeline position: after the corpus itself exists (steps 3-6). Independent of the
embedding steps -- BM25 needs no vectors -- and of step 10.

--------------------------------------------------------------------------
Original module documentation follows, unchanged.
--------------------------------------------------------------------------
CLI: build a BM25 index for one already-built local_corpus corpus.

Thin argparse wrapper over `medical_search.local_corpus.bm25.build_bm25`
(see that module's docstring for the RAM/sharding contract). This script's
own job is just the operational bits build_bm25() itself has no business
knowing about: opening the CorpusStore, timing the run wall-clock, and
recording that timing into the manifest build_bm25() already wrote (a
second read-modify-write, same pattern as everywhere else in this package --
see manifest.py's docstring on why that's always safe: the write is
atomic, and read-modify-write only ever adds/overwrites its own keys).

Usage:
    python scripts/ICLR2027submission/index_build_bm25.py --corpus textbooks
    python scripts/ICLR2027submission/index_build_bm25.py --corpus statpearls
    python scripts/ICLR2027submission/index_build_bm25.py --corpus pubmed --shards 4
"""

import argparse
import sys
import time
from pathlib import Path

# parents[2], not [1] as in scripts/: this copy sits one directory deeper
# (scripts/ICLR2027submission/), so the repo root is two levels up. The
# bootstrap is otherwise unchanged -- every script here runs from the repo
# root exactly like the original it was copied from.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from medical_search.local_corpus import resolve_root
from medical_search.local_corpus.bm25 import build_bm25
from medical_search.local_corpus.manifest import read_manifest, write_manifest
from medical_search.local_corpus.store import CorpusStore


def main(corpus: str, root: Path, shards: int, batch_rows: int) -> dict:
    corpus_dir = Path(root) / corpus
    if not (corpus_dir / "manifest.json").exists():
        raise FileNotFoundError(
            f"{corpus_dir} has no manifest.json -- build the corpus itself "
            f"(CorpusStore.build via its own script) before indexing it."
        )

    store = CorpusStore(corpus_dir)
    print(f"{corpus}: {len(store)} rows, shards={shards}, batch_rows={batch_rows}")

    started = time.monotonic()
    build_bm25(store, corpus_dir, batch_rows=batch_rows, shards=shards)
    elapsed = time.monotonic() - started

    manifest = read_manifest(corpus_dir)
    manifest["bm25_build_seconds"] = elapsed
    write_manifest(corpus_dir, manifest)

    mb = manifest["bm25_bytes"] / (1024 * 1024)
    print(
        f"{corpus}: bm25 index built in {elapsed:.1f}s -> "
        f"{mb:.1f} MB across {manifest['bm25_shards']} shard(s)"
    )
    return manifest


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, help="corpus subdir name, e.g. 'textbooks'")
    parser.add_argument("--root", type=Path, default=resolve_root())
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--batch-rows", type=int, default=500_000)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(args.corpus, args.root, args.shards, args.batch_rows)
