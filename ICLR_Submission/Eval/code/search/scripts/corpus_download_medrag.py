"""Step 5/12 (corpora) -- MedRAG pre-chunked textbooks / wikipedia download + ingest.

Snapshot-downloads MedRAG's already-chunked jsonl corpora from the Hugging Face
Hub and ingests them into a local CorpusStore with no field mapping and no
parsing port -- their rows already carry id/title/content. `--corpus textbooks`
is the MedQA 18-book corpus (125,847 rows, exact row-count gate, ~1 GB);
`--corpus wikipedia` is the ENTIRE English Wikipedia (~29.9M snippets, 42.6 GB)
and is normally NOT built this way -- step 6 builds its medical subset instead.

Example:
    python scripts/ICLR2027submission/corpus_download_medrag.py --corpus textbooks --root ./Dataset/local_corpus

Pipeline position: one of the four independent corpus builds, steps 3-6. For
Wikipedia, prefer step 6 over `--corpus wikipedia` here.

--------------------------------------------------------------------------
Original module documentation follows, unchanged.
--------------------------------------------------------------------------
Download MedRAG's pre-chunked textbooks/wikipedia jsonl corpora from
Hugging Face and ingest them into a local CorpusStore.

MedRAG's jsonl rows carry id/title/content/contents; CorpusStore.build's
defaults (id_field="id", title_field="title", content_field="content")
already fit them with no field mapping -- `contents` (their redundant
title+abstract concatenation) is simply never read.

No parsing port here (unlike pubmed/statpearls): this is a straight
snapshot-download + ingest.
"""

import argparse
import shutil
import sys
from pathlib import Path

# parents[2], not [1] as in scripts/: this copy sits one directory deeper
# (scripts/ICLR2027submission/), so the repo root is two levels up. The
# bootstrap is otherwise unchanged -- every script here runs from the repo
# root exactly like the original it was copied from.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from huggingface_hub import snapshot_download

from medical_search.local_corpus import resolve_root
from medical_search.local_corpus.manifest import write_manifest
from medical_search.local_corpus.store import CorpusStore

REPOS = {"textbooks": "MedRAG/textbooks", "wikipedia": "MedRAG/wikipedia"}

# The exact row count MedRAG's own dataset card publishes for textbooks --
# the one corpus here we can hard-assert an exact match against. wikipedia's
# card doesn't publish an equally precise figure, so it only gets a printed
# count, no pass/fail gate.
EXPECTED_ROWS = {"textbooks": 125_847}


def main(corpus: str, root: Path, keep_jsonl: bool) -> dict:
    # local_dir= (not the default HF cache) so this download lands as real
    # files under our own corpus root -- huggingface_hub>=0.23 downloads
    # real files (not symlinks) by default when local_dir is given, no
    # local_dir_use_symlinks needed (removed in this version's signature).
    # Without local_dir, snapshot_download's default cache location returns
    # a snapshot dir that's a tree of symlinks into the shared HF blobs/
    # store; shutil.rmtree() on that snapshot dir removes the symlinks but
    # not their targets, so "delete after a successful build" silently
    # orphaned the actual payload there (verified: 202 MB stayed in
    # blobs/ after an rmtree of the textbooks snapshot dir).
    download_dir = root / corpus / "_hf_download"
    local = snapshot_download(
        repo_id=REPOS[corpus],
        repo_type="dataset",
        allow_patterns=["*.jsonl", "chunk/*.jsonl"],
        local_dir=download_dir,
    )  # resumable
    paths = sorted(Path(local).rglob("*.jsonl"))
    if not paths:
        raise SystemExit(f"no *.jsonl found under HF snapshot {local!r} for {REPOS[corpus]}")

    manifest = CorpusStore.build(paths, root / corpus, source_name=corpus)
    manifest["hf_repo"] = REPOS[corpus]
    manifest["jsonl_files"] = len(paths)
    write_manifest(root / corpus, manifest)

    rows = manifest["rows"]
    print(f"{corpus}: {rows} rows from {len(paths)} jsonl files (hf snapshot {local})")

    expected = EXPECTED_ROWS.get(corpus)
    if expected is not None:
        gate_ok = rows == expected
        print(f"GATE rows_exact[{expected}]: rows={rows} -> {'PASS' if gate_ok else 'FAIL'}")
        if not gate_ok:
            raise SystemExit(
                f"STOP: {corpus} rows={rows} != expected {expected} (MedRAG dataset card). "
                "Investigate before proceeding."
            )

    if not keep_jsonl:
        shutil.rmtree(local, ignore_errors=True)
        print(f"deleted HF download dir {local} (pass --keep-jsonl to retain)")

    return manifest


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, choices=sorted(REPOS))
    parser.add_argument("--root", type=Path, default=resolve_root())
    parser.add_argument(
        "--keep-jsonl",
        action="store_true",
        help="keep the downloaded HF snapshot dir instead of deleting it after a successful build",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(args.corpus, args.root, args.keep_jsonl)
