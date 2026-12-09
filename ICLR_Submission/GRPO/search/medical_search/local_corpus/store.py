"""CorpusStore: jsonl -> mmap'd Arrow IPC doc store with random-access get().

Every later local_corpus task (BM25 build, FAISS build, embedding memmap,
leak audit) addresses documents by the same global 0-based row id, and this
module is the single writer/reader of that address space. Kept import-light
per the plan's "stdlib-only core" rule: pyarrow and numpy are imported
inside the functions/methods that need them, never at module scope, so
`import medical_search.local_corpus.store` (e.g. from a type-check or a
lightweight caller) does not force those dependencies in.

On-disk layout, one directory per corpus (see manifest.py for manifest.json):
    docs.arrow  Arrow IPC file, batches of BATCH_ROWS rows: doc_id, pmid,
                title, content (all present in the Arrow schema so get()
                never has to cross-reference pmids.npy for a handful of rows)
    pmids.npy   int64 (n,), -1 where the source id had no numeric pmid --
                a separate flat array purely so later tasks can run
                vectorized numpy ops (np.isin for leak audits, sentinel
                membership checks, ...) across the whole corpus without
                materializing millions of Arrow Python objects to do it.

Windows note: pyarrow's memory-mapped file handle (opened in __init__) and
numpy's mmap'd pmids.npy cannot be released by gc.collect()/del/close on
Windows (WinError 32 on delete while a handle is live) -- this is why
__init__ opens each mmap exactly once and holds it for the store's lifetime
rather than reopening per call.
"""

import json
from pathlib import Path

BATCH_ROWS = 65536

# Signed int64 bounds -- pmid must fit here or pa.array(..., type=pa.int64())
# / np.array(..., dtype=np.int64) raise OverflowError at *batch-flush* time,
# far from the offending row and deep enough into build() that a naive
# try/except around int() alone would never see it (Python ints don't
# overflow, so int("123456789012345678901") succeeds fine -- the overflow
# only happens later, at fixed-width array construction).
_INT64_MIN = -(2**63)
_INT64_MAX_EXCLUSIVE = 2**63


def _parse_pmid(raw_id: str) -> int:
    """int(raw_id) when raw_id is all digits and fits in a signed int64,
    else -1. Must never raise: build() is the shared entry point for every
    future source with unverified id formats, and an hours-long build must
    not abort with zero partial progress over one malformed row.

    Two failure modes plain `int(id) if id.isdigit() else -1` misses:
      - Unicode digit characters (e.g. superscript "²") are
        str.isdigit() == True but int() raises ValueError on them.
      - Ordinary all-ASCII-digit ids longer than ~19 characters parse fine
        as a Python int (arbitrary precision -- int() itself never raises
        OverflowError) but don't fit int64, which only surfaces later at
        pa.array()/np.array() construction and would otherwise kill the
        whole build.
    """
    if not raw_id.isdigit():
        return -1
    try:
        value = int(raw_id)
    except (ValueError, OverflowError):
        return -1
    if not (_INT64_MIN <= value < _INT64_MAX_EXCLUSIVE):
        return -1
    return value


class CorpusStore:
    def __init__(self, corpus_dir: Path):
        import numpy as np
        import pyarrow as pa

        self.corpus_dir = Path(corpus_dir)
        arrow_path = self.corpus_dir / "docs.arrow"
        pmids_path = self.corpus_dir / "pmids.npy"

        # Opened once and held for the store's lifetime -- see module
        # docstring's Windows note. Never reopen these per call.
        self._reader = pa.ipc.open_file(pa.memory_map(str(arrow_path)))
        self._pmids = np.load(pmids_path, mmap_mode="r")

        # Precompute cumulative batch lengths once so get() can map a row id
        # to (batch index, in-batch offset) with a binary search instead of
        # rescanning batch metadata on every call.
        self._cum_lengths = []
        total = 0
        for batch_index in range(self._reader.num_record_batches):
            total += self._reader.get_batch(batch_index).num_rows
            self._cum_lengths.append(total)
        self._len = total

    def __len__(self) -> int:
        return self._len

    def _locate(self, row: int):
        """Map a global row id to (batch_index, offset_within_batch)."""
        import bisect

        if row < 0 or row >= self._len:
            raise IndexError(f"row {row} out of range for corpus of size {self._len}")
        batch_index = bisect.bisect_right(self._cum_lengths, row)
        prev_total = self._cum_lengths[batch_index - 1] if batch_index > 0 else 0
        return batch_index, row - prev_total

    def get(self, rows) -> list:
        """Return [{"doc_id","pmid","title","content"}, ...] for `rows`, in
        the same order as `rows` (not sorted). O(#rows) batch slices: rows
        are grouped by their containing batch so each touched batch is
        materialized once regardless of how many of its rows are requested,
        then each row is a single `.slice(offset, 1)` off that batch.
        """
        rows = list(rows)
        results = [None] * len(rows)
        by_batch = {}
        for position, row in enumerate(rows):
            batch_index, offset = self._locate(row)
            by_batch.setdefault(batch_index, []).append((position, offset))

        for batch_index, entries in by_batch.items():
            batch = self._reader.get_batch(batch_index)
            for position, offset in entries:
                results[position] = batch.slice(offset, 1).to_pylist()[0]
        return results

    def pmids(self):
        """int64 view of pmids.npy (mmap'd once in __init__, held for the
        store's lifetime -- see module docstring's Windows note)."""
        return self._pmids

    @staticmethod
    def build(
        jsonl_paths,
        corpus_dir: Path,
        source_name: str,
        id_field: str = "id",
        title_field: str = "title",
        content_field: str = "content",
        *,
        _batch_rows: int = BATCH_ROWS,
    ) -> dict:
        """Stream jsonl lines from `jsonl_paths` into docs.arrow + pmids.npy
        + manifest.json under corpus_dir, and return the written manifest.

        doc_id = f"{source_name}:{id}"; pmid = int(id) when id is all
        digits, else -1; rows with both title and content empty are skipped
        (counted in manifest["skipped"], not written).

        `_batch_rows` overrides BATCH_ROWS -- keyword-only and underscore-
        prefixed because it exists for tests (a small override lets a unit
        test exercise get()'s multi-batch grouping without building a
        65536-row corpus), not as a knob callers should reach for.
        """
        import numpy as np
        import pyarrow as pa

        from .manifest import read_manifest, write_manifest

        corpus_dir = Path(corpus_dir)
        corpus_dir.mkdir(parents=True, exist_ok=True)
        arrow_path = corpus_dir / "docs.arrow"
        pmids_path = corpus_dir / "pmids.npy"

        schema = pa.schema(
            [
                pa.field("doc_id", pa.string()),
                pa.field("pmid", pa.int64()),
                pa.field("title", pa.string()),
                pa.field("content", pa.string()),
            ]
        )

        all_pmids = []
        rows_written = 0
        skipped = 0

        batch_doc_ids = []
        batch_pmids = []
        batch_titles = []
        batch_contents = []

        # Opened via `with` so the writer (and its OS file handle) is fully
        # closed before this function touches docs.arrow again -- required
        # on Windows, where a still-open writer would make the subsequent
        # np.save/manifest write (and any CorpusStore(corpus_dir) a caller
        # constructs right after build() returns) fail or see a truncated
        # file.
        with pa.ipc.new_file(arrow_path, schema) as writer:

            def flush():
                if not batch_doc_ids:
                    return
                record_batch = pa.record_batch(
                    [
                        pa.array(batch_doc_ids, type=pa.string()),
                        pa.array(batch_pmids, type=pa.int64()),
                        pa.array(batch_titles, type=pa.string()),
                        pa.array(batch_contents, type=pa.string()),
                    ],
                    schema=schema,
                )
                writer.write_batch(record_batch)
                batch_doc_ids.clear()
                batch_pmids.clear()
                batch_titles.clear()
                batch_contents.clear()

            for jsonl_path in jsonl_paths:
                with open(jsonl_path, "r", encoding="utf-8") as handle:
                    for line in handle:
                        line = line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        raw_id = str(row[id_field])
                        title = str(row.get(title_field) or "")
                        content = str(row.get(content_field) or "")
                        if not title and not content:
                            skipped += 1
                            continue

                        pmid = _parse_pmid(raw_id)

                        batch_doc_ids.append(f"{source_name}:{raw_id}")
                        batch_pmids.append(pmid)
                        batch_titles.append(title)
                        batch_contents.append(content)
                        all_pmids.append(pmid)
                        rows_written += 1

                        if len(batch_doc_ids) >= _batch_rows:
                            flush()
            flush()

        np.save(pmids_path, np.array(all_pmids, dtype=np.int64))

        write_manifest(
            corpus_dir,
            {
                "rows": rows_written,
                "skipped": skipped,
                "source_name": source_name,
            },
        )
        return read_manifest(corpus_dir)
