import json, tempfile, unittest
from pathlib import Path
from medical_search.local_corpus.store import CorpusStore
from medical_search.local_corpus.manifest import read_manifest

def _write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

class CorpusStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "pubmed"
        rows = [
            {"id": "100", "title": "Myasthenia gravis", "content": "AChR antibody."},
            {"id": "200", "title": "AML", "content": "Blasts over 20 percent."},
            {"id": "NBK99", "title": "CF chapter", "content": "Sweat chloride."},
            {"id": "300", "title": "", "content": ""},          # skipped
        ]
        path = Path(self.tmp.name) / "part0.jsonl"
        _write_jsonl(path, rows)
        self.manifest = CorpusStore.build([path], self.dir, source_name="pubmed")

    def tearDown(self):
        # Windows deviation from the brief (documented in task-1-report.md):
        # pyarrow/numpy mmap file handles opened by a CorpusStore constructed
        # inside a test method cannot be released by gc.collect()/del/close
        # on Windows, so TemporaryDirectory.cleanup() can raise WinError 32
        # here even though the test itself passed. Tolerate that; the OS
        # reclaims the tempdir on process exit either way.
        try:
            self.tmp.cleanup()
        except (OSError, PermissionError):
            pass

    def test_len_and_roundtrip(self):
        store = CorpusStore(self.dir)
        self.assertEqual(len(store), 3)
        docs = store.get([2, 0])
        self.assertEqual(docs[0]["doc_id"], "pubmed:NBK99")
        self.assertEqual(docs[1]["title"], "Myasthenia gravis")

    def test_pmids_numeric_or_minus_one(self):
        pmids = CorpusStore(self.dir).pmids()
        self.assertEqual(list(pmids), [100, 200, -1])

    def test_manifest_written(self):
        manifest = read_manifest(self.dir)
        self.assertEqual(manifest["rows"], 3)
        self.assertEqual(manifest["skipped"], 1)
        self.assertEqual(manifest["source_name"], "pubmed")
        self.assertIn("written_at", manifest)


class CorpusStoreBatchBoundaryTests(unittest.TestCase):
    """CorpusStore.build's real default is BATCH_ROWS=65536 -- too large to
    exercise multi-batch get() in a fast unit test. build() takes a
    keyword-only `_batch_rows` override (not in the brief's interface list,
    added for this test; see task-1-report.md) so a small corpus can still
    span several Arrow batches and exercise the row -> (batch, offset)
    grouping logic in get()."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "pubmed"
        rows = [
            {"id": str(100 + i), "title": f"Title {i}", "content": f"Content {i}"}
            for i in range(5)
        ]
        path = Path(self.tmp.name) / "part0.jsonl"
        _write_jsonl(path, rows)
        # batch_rows=2 over 5 rows -> batches of size [2, 2, 1]; row 4 sits
        # alone in the last batch and rows 1/3 sit at a batch's last offset,
        # so a query mixing all three batches out of order is a real test of
        # the boundary math, not just of a single in-batch slice.
        self.manifest = CorpusStore.build([path], self.dir, source_name="pubmed", _batch_rows=2)

    def tearDown(self):
        try:
            self.tmp.cleanup()
        except (OSError, PermissionError):
            pass

    def test_get_spans_multiple_batches_and_preserves_request_order(self):
        store = CorpusStore(self.dir)
        self.assertEqual(len(store), 5)
        docs = store.get([4, 0, 2, 1, 3])
        self.assertEqual(
            [d["doc_id"] for d in docs],
            ["pubmed:104", "pubmed:100", "pubmed:102", "pubmed:101", "pubmed:103"],
        )
        self.assertEqual(
            [d["title"] for d in docs],
            ["Title 4", "Title 0", "Title 2", "Title 1", "Title 3"],
        )
        self.assertEqual([d["pmid"] for d in docs], [104, 100, 102, 101, 103])
        self.assertEqual(
            [d["content"] for d in docs],
            ["Content 4", "Content 0", "Content 2", "Content 1", "Content 3"],
        )


class CorpusStoreMultiFileOrderTests(unittest.TestCase):
    """Row ids are the shared address space BM25/FAISS/embeddings all key
    off of, so build()'s file-then-line ordering across MULTIPLE jsonl
    paths is the plan's most load-bearing invariant -- yet nothing exercised
    build() with more than one path until this class. `_batch_rows=4` over
    3+3 surviving rows makes the first Arrow batch (rows 0-3) straddle the
    part0.jsonl/part1.jsonl boundary, so this also doubles as another
    batch-boundary case."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "pubmed"
        rows_a = [
            {"id": "100", "title": "A0", "content": "Content A0"},
            {"id": "101", "title": "A1", "content": "Content A1"},
            {"id": "102", "title": "A2", "content": "Content A2"},
        ]
        rows_b = [
            {"id": "200", "title": "B0", "content": "Content B0"},
            {"id": "201", "title": "B1", "content": "Content B1"},
            {"id": "202", "title": "B2", "content": "Content B2"},
        ]
        path_a = Path(self.tmp.name) / "part0.jsonl"
        path_b = Path(self.tmp.name) / "part1.jsonl"
        _write_jsonl(path_a, rows_a)
        _write_jsonl(path_b, rows_b)
        self.manifest = CorpusStore.build(
            [path_a, path_b], self.dir, source_name="pubmed", _batch_rows=4
        )

    def tearDown(self):
        try:
            self.tmp.cleanup()
        except (OSError, PermissionError):
            pass

    def test_multi_file_build_preserves_file_then_line_order(self):
        self.assertEqual(self.manifest["rows"], 6)
        store = CorpusStore(self.dir)
        self.assertEqual(len(store), 6)
        docs = store.get([0, 1, 2, 3, 4, 5])
        self.assertEqual(
            [d["doc_id"] for d in docs],
            [
                "pubmed:100", "pubmed:101", "pubmed:102",
                "pubmed:200", "pubmed:201", "pubmed:202",
            ],
        )
        self.assertEqual(
            [d["title"] for d in docs],
            ["A0", "A1", "A2", "B0", "B1", "B2"],
        )
        # pmids() (the separate mmap'd array used by later tasks) must agree
        # with docs.arrow's own order row-for-row.
        self.assertEqual(list(store.pmids()), [100, 101, 102, 200, 201, 202])


class CorpusStoreMalformedIdTests(unittest.TestCase):
    """build() is the shared entry point for every future source, and those
    sources' id formats are not pre-verified. A single malformed id must
    degrade to pmid -1, not abort an hours-long build with zero partial
    progress. Two failure modes plain `int(id) if id.isdigit() else -1`
    misses: ids that overflow int64 (int() itself never raises -- Python
    ints are arbitrary precision -- so this only surfaces later, as
    OverflowError, at pa.array()/np.array() batch-flush time) and Unicode
    digit characters like the superscript "²" (str.isdigit() is True
    for it, but int() raises ValueError)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "pubmed"
        rows = [
            {"id": "100", "title": "Normal", "content": "Plain numeric id."},
            {
                "id": "123456789012345678901",  # 21 digits, > int64 max
                "title": "Overflow",
                "content": "All-digit id too large for int64.",
            },
            {
                "id": "²",  # superscript two: isdigit() True, int() raises
                "title": "Unicode digit",
                "content": "isdigit()-true id that int() rejects.",
            },
        ]
        path = Path(self.tmp.name) / "part0.jsonl"
        _write_jsonl(path, rows)
        # The regression: this call used to raise OverflowError/ValueError
        # and abort the build outright.
        self.manifest = CorpusStore.build([path], self.dir, source_name="pubmed")

    def tearDown(self):
        try:
            self.tmp.cleanup()
        except (OSError, PermissionError):
            pass

    def test_build_completes_despite_malformed_ids(self):
        self.assertEqual(self.manifest["rows"], 3)
        self.assertEqual(self.manifest["skipped"], 0)

    def test_overflow_id_falls_back_to_minus_one(self):
        store = CorpusStore(self.dir)
        doc = store.get([1])[0]
        self.assertEqual(doc["doc_id"], "pubmed:123456789012345678901")
        self.assertEqual(doc["pmid"], -1)
        self.assertEqual(store.pmids()[1], -1)

    def test_unicode_digit_id_falls_back_to_minus_one(self):
        store = CorpusStore(self.dir)
        doc = store.get([2])[0]
        self.assertEqual(doc["doc_id"], "pubmed:²")
        self.assertEqual(doc["pmid"], -1)
        self.assertEqual(store.pmids()[2], -1)
