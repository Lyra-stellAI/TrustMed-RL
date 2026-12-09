"""Tests for medical_search.local_corpus.source (Task 6): hybrid local
sources, schema parity with live PubMed, exclusion passthrough, registry
integration, and the BM25-only fallback. Entirely offline: a tiny synthetic
6-doc "pubmed" corpus is (re)built fresh in each test's setUp (CorpusStore +
BM25 + a flat FAISS index over random 768-d vectors, via
`_build_hybrid_corpus`/`_build_bm25_only_corpus` below), and every dense step
is driven by test_local_dense's `_FakeEncoder` (pinned to the
"achr"/"Myasthenia gravis" doc's row) rather than a real MedCPT model -- no
torch, no network, no GPU required to run this file. See task-6-report.md for
the separate, manual, real-corpus smoke run (which does use the real
QueryEncoder).
"""

import json
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = str(Path(__file__).resolve().parents[2])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from medical_search import sources as SOURCES  # noqa: E402
from medical_search.local_corpus.bm25 import build_bm25  # noqa: E402
from medical_search.local_corpus.dense import build_faiss  # noqa: E402
from medical_search.local_corpus.source import make_local_search  # noqa: E402
from medical_search.local_corpus.store import CorpusStore  # noqa: E402
from medical_search.tests.test_local_dense import _FakeEncoder  # noqa: E402

# Doc "100" is the only one containing "achr"/"antibody"/"ptosis" together,
# so it is BM25's unambiguous #1 for that query; pinning the fake dense
# encoder to its row (row 0 -- see _build_hybrid_corpus/LocalSourceSchemaTests.
# setUp) makes it dense's #1 too, for every query, which keeps the exclusion
# test's baseline top-1 unambiguous.
_DOCS = [
    {
        "id": "100", "title": "Myasthenia gravis",
        "content": (
            "Ocular ptosis and diplopia with fatigable weakness; "
            "acetylcholine receptor achr antibody positive confirms the diagnosis."
        ),
    },
    {
        "id": "200", "title": "Cystic fibrosis",
        "content": "Sweat chloride testing is the diagnostic standard confirming cystic fibrosis.",
    },
    {
        "id": "300", "title": "Guillain-Barre syndrome",
        "content": "Ascending weakness with areflexia and albuminocytologic dissociation on LP.",
    },
    {
        "id": "400", "title": "Lambert-Eaton myasthenic syndrome",
        "content": "Presynaptic voltage-gated calcium channel antibody causes proximal weakness.",
    },
    {
        "id": "500", "title": "Graves ophthalmopathy",
        "content": "Thyroid eye disease with diplopia and proptosis, distinct from ptosis.",
    },
    {
        "id": "600", "title": "Multiple sclerosis",
        "content": "Demyelination with optic neuritis, a relapsing remitting course.",
    },
]


def _write_mini_jsonl(root: Path, name: str) -> Path:
    jsonl_path = root / f"{name}_mini.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as handle:
        for doc in _DOCS:
            handle.write(json.dumps(doc) + "\n")
    return jsonl_path


def _build_bm25_only_corpus(root: Path, name: str = "pubmed") -> Path:
    """CorpusStore + BM25, deliberately WITHOUT embeds_fp16.npy/build_faiss
    -- the on-disk shape of a BM25-only corpus (e.g. Task 9b's disease_kb)."""

    corpus_dir = root / name
    jsonl_path = _write_mini_jsonl(root, name)
    CorpusStore.build([jsonl_path], corpus_dir, source_name=name)
    build_bm25(CorpusStore(corpus_dir), corpus_dir)
    return corpus_dir


def _build_hybrid_corpus(root: Path, name: str = "pubmed"):
    """Same as `_build_bm25_only_corpus` plus a flat FAISS index over
    random 768-d vectors -- returns (corpus_dir, vectors) so callers can
    pin a `_FakeEncoder` to a specific row."""

    corpus_dir = _build_bm25_only_corpus(root, name)
    rng = np.random.default_rng(0)
    vectors = rng.standard_normal((len(_DOCS), 768)).astype(np.float16)
    np.save(corpus_dir / "embeds_fp16.npy", vectors)
    build_faiss(corpus_dir, preset="flat")
    return corpus_dir, vectors


class LocalSourceSchemaTests(unittest.TestCase):
    """search_fn's own contract: schema parity, exclusion, determinism --
    built directly via make_local_search, no registry involved."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        _, vectors = _build_hybrid_corpus(self.root)
        # Row 0 == doc "100" (Myasthenia gravis) -- see _DOCS' ordering.
        self.encoder = _FakeEncoder(vectors, row=0)
        self.search_fn = make_local_search("pubmed_local", root=self.root, encoder=self.encoder)

    def tearDown(self):
        try:
            self.tmp.cleanup()
        except (OSError, PermissionError):
            pass  # Windows: live mmap handles on docs.arrow/bm25s/faiss can't be released yet

    def test_schema_parity_with_live_pubmed(self):
        response = self.search_fn("achr antibody ptosis", limit=2)
        self.assertEqual(response["database"], "PubMed")
        self.assertEqual(response["backend"], "local")
        for key in ("query", "requested_query", "executed_query", "sort",
                    "results", "excluded_results"):
            self.assertIn(key, response)
        self.assertEqual(response["sort"], "hybrid_rrf")
        item = response["results"][0]
        for key in ("source", "pmid", "pmcid", "url", "title", "abstract",
                    "content", "journal", "year"):
            self.assertIn(key, item)
        # "id" is load-bearing for RRF dedup (ranking._document_key) -- not
        # in the brief's literal key list above, but explicitly called out
        # as required, so worth its own assertion.
        self.assertTrue(item["id"])
        self.assertEqual(item["title"], "Myasthenia gravis")
        self.assertEqual(item["pmid"], "100")
        self.assertEqual(item["url"], "https://pubmed.ncbi.nlm.nih.gov/100/")

    def test_exclusion_moves_doc_to_excluded_results(self):
        baseline = self.search_fn("achr antibody ptosis", limit=1)
        top_pmid = baseline["results"][0]["pmid"]
        self.assertEqual(top_pmid, "100")

        response = self.search_fn("achr antibody ptosis", limit=1, exclude_pmids=(top_pmid,))

        self.assertNotIn(top_pmid, [r["pmid"] for r in response["results"]])
        self.assertEqual(response["excluded_results"][0]["pmid"], top_pmid)

    def test_deterministic_byte_identical(self):
        self.assertEqual(
            json.dumps(self.search_fn("sweat chloride", limit=3), sort_keys=True),
            json.dumps(self.search_fn("sweat chloride", limit=3), sort_keys=True),
        )

    def test_rejects_empty_query_and_nonpositive_limit(self):
        with self.assertRaises(ValueError):
            self.search_fn("   ")
        with self.assertRaises(ValueError):
            self.search_fn("query", limit=0)


class Bm25OnlyFallbackTests(unittest.TestCase):
    """A corpus with BM25 but no FAISS index (Task 9b's disease_kb shape)
    must never crash -- dense is skipped and sort degrades to "bm25_only"."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        _build_bm25_only_corpus(self.root)  # no embeds_fp16.npy, no build_faiss

    def tearDown(self):
        try:
            self.tmp.cleanup()
        except (OSError, PermissionError):
            pass

    def test_missing_faiss_index_falls_back_to_bm25_only(self):
        placeholder_vectors = np.zeros((len(_DOCS), 768), dtype=np.float32)
        search_fn = make_local_search(
            "pubmed_local", root=self.root, encoder=_FakeEncoder(placeholder_vectors, row=0)
        )

        response = search_fn("achr antibody ptosis", limit=2)

        self.assertEqual(response["sort"], "bm25_only")
        self.assertGreaterEqual(len(response["results"]), 1)
        self.assertEqual(response["results"][0]["title"], "Myasthenia gravis")


class UnreadableFaissIndexFallbackTests(unittest.TestCase):
    """A different failure mode than Bm25OnlyFallbackTests: here the
    manifest DOES name a faiss index file (`make_local_search`'s prior
    `except FileNotFoundError:` never fired for this), but the file itself
    is missing from disk -- deleted, corrupted, a botched sync. faiss's C++
    IOReader raises RuntimeError for that, not FileNotFoundError (confirmed
    directly against this faiss build below, matching the reviewer's
    reproduction: "Error in faiss::FileIOReader::FileIOReader(...) ... No
    such file or directory"). make_local_search must degrade to bm25_only
    here too, never crash."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.corpus_dir, self.vectors = _build_hybrid_corpus(self.root)

    def tearDown(self):
        try:
            self.tmp.cleanup()
        except (OSError, PermissionError):
            pass

    def test_missing_index_file_on_disk_falls_back_to_bm25_only(self):
        from medical_search.local_corpus.manifest import read_manifest

        manifest = read_manifest(self.corpus_dir)
        index_path = self.corpus_dir / manifest["faiss_index_file"]
        self.assertTrue(index_path.is_file())  # sanity: it really was there
        index_path.unlink()  # manifest still names it -- the file itself is gone now

        # Reproduce the reviewer's exact failure mode directly, before
        # trusting the fallback: faiss.read_index on a manifest-named but
        # missing file raises RuntimeError, not FileNotFoundError.
        import faiss

        with self.assertRaises(RuntimeError):
            faiss.read_index(str(index_path))

        with self.assertLogs("medical_search.local_corpus.source", level="WARNING") as logs:
            search_fn = make_local_search(
                "pubmed_local", root=self.root, encoder=_FakeEncoder(self.vectors, row=0)
            )
        self.assertTrue(any("bm25-only" in line for line in logs.output))

        response = search_fn("achr antibody ptosis", limit=2)

        self.assertEqual(response["sort"], "bm25_only")
        self.assertGreaterEqual(len(response["results"]), 1)
        self.assertEqual(response["results"][0]["title"], "Myasthenia gravis")


class RegisterAndSessionTests(unittest.TestCase):
    """register_local_sources -> SEARCH_FUNCTIONS -> SearchSession, end to
    end. Restores SEARCH_FUNCTIONS in tearDown: this test mutates a shared,
    process-wide registry and must never leak state into another test
    file's assertions about it (see source.py's module docstring re.
    "statpearls_local")."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        _, self.vectors = _build_hybrid_corpus(self.root)
        self._registry_snapshot = dict(SOURCES.SEARCH_FUNCTIONS)

    def tearDown(self):
        SOURCES.SEARCH_FUNCTIONS.clear()
        SOURCES.SEARCH_FUNCTIONS.update(self._registry_snapshot)
        try:
            self.tmp.cleanup()
        except (OSError, PermissionError):
            pass

    def test_register_and_session_end_to_end(self):
        from medical_search.local_corpus import register_local_sources
        from medical_search.session import SearchSession

        encoder = _FakeEncoder(self.vectors, row=0)
        registered = register_local_sources(root=self.root, encoder=encoder)
        # statpearls_local/textbooks_local have no corpus under self.root
        # (manifest missing) -- skipped, not registered.
        self.assertIn("pubmed_local", registered)
        self.assertNotIn("statpearls_local", registered)
        self.assertNotIn("textbooks_local", registered)
        self.assertIn("pubmed_local", SOURCES.SEARCH_FUNCTIONS)

        session = SearchSession(
            sources=("pubmed_local",), reranker=None,
            exclude_pmids=("100",), max_searches=1,
            limits={"pubmed_local": 3},
        )
        information = session.search("achr antibody ptosis")

        self.assertIn("<information>", information)
        self.assertNotIn("Myasthenia gravis", information)  # excluded case doc (pmid 100)

    def test_registration_is_idempotent_per_name_and_root(self):
        from medical_search.local_corpus import register_local_sources

        first = register_local_sources(root=self.root, encoder=_FakeEncoder(self.vectors, row=0))
        first_fn = SOURCES.SEARCH_FUNCTIONS["pubmed_local"]
        second = register_local_sources(root=self.root, encoder=_FakeEncoder(self.vectors, row=1))
        second_fn = SOURCES.SEARCH_FUNCTIONS["pubmed_local"]

        self.assertEqual(first, second)
        self.assertIs(first_fn, second_fn)  # 2nd encoder ignored -- same pair, same closure

    def test_replacing_a_pre_registered_name_logs_a_warning(self):
        # Simulates the real "statpearls_local" collision (see source.py's
        # module docstring) using "pubmed_local" instead, to keep this test
        # isolated from that name -- a stub already occupies the registry
        # slot before register_local_sources ever runs.
        from medical_search.local_corpus import register_local_sources

        def _stub(query, limit, **kwargs):
            return {"database": "PubMed", "results": []}

        SOURCES.SEARCH_FUNCTIONS["pubmed_local"] = _stub

        with self.assertLogs("medical_search.local_corpus.source", level="WARNING") as logs:
            registered = register_local_sources(
                root=self.root, names=["pubmed_local"],
                encoder=_FakeEncoder(self.vectors, row=0),
            )

        self.assertIn("pubmed_local", registered)
        self.assertIsNot(SOURCES.SEARCH_FUNCTIONS["pubmed_local"], _stub)  # replaced
        warnings = [line for line in logs.output if "replacing existing" in line]
        self.assertEqual(len(warnings), 1)
        self.assertIn("pubmed_local", warnings[0])

    def test_idempotent_reregistration_does_not_warn_again(self):
        # Companion to the test above: the SAME (name, root) pair
        # re-registered a second time must NOT warn -- SEARCH_FUNCTIONS
        # already holds the exact object register_local_sources is about
        # to put there (existing is search_fn), so nothing is displaced.
        from medical_search.local_corpus import register_local_sources

        encoder = _FakeEncoder(self.vectors, row=0)
        register_local_sources(root=self.root, names=["pubmed_local"], encoder=encoder)

        with self.assertNoLogs("medical_search.local_corpus.source", level="WARNING"):
            register_local_sources(root=self.root, names=["pubmed_local"], encoder=encoder)


class WikipediaLocalRegistrationTests(unittest.TestCase):
    """``wikipedia_local`` as a first-class ``LOCAL_DATABASES`` member: corpus
    dir ``root/wikipedia`` (via ``_corpus_dir_name``), database label
    "Wikipedia" -- the SAME label ``sources.search_wikipedia`` reports, so
    ``ranking.merge_and_rank``/``format_evidence_prompt`` treat the local twin
    identically to the live one.

    Deliberately BM25-only (no embeds/FAISS built): registration must not
    require a dense index -- see ``make_local_search``'s BM25-ONLY FALLBACK --
    and the mini corpus keeps this test offline. Restores SEARCH_FUNCTIONS in
    tearDown for the same reason ``RegisterAndSessionTests`` does.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        _build_bm25_only_corpus(self.root, name="wikipedia")
        # Never None: an encoder=None source would build the REAL MedCPT
        # query encoder eagerly, even though this corpus has no dense stage.
        self.encoder = _FakeEncoder(np.zeros((1, 768), dtype=np.float16), row=0)
        self._registry_snapshot = dict(SOURCES.SEARCH_FUNCTIONS)

    def tearDown(self):
        SOURCES.SEARCH_FUNCTIONS.clear()
        SOURCES.SEARCH_FUNCTIONS.update(self._registry_snapshot)
        try:
            self.tmp.cleanup()
        except (OSError, PermissionError):
            pass

    def test_registers_and_serves_the_wikipedia_corpus(self):
        from medical_search.local_corpus import register_local_sources

        registered = register_local_sources(
            root=self.root, names=["wikipedia_local"], encoder=self.encoder
        )

        self.assertEqual(registered, ["wikipedia_local"])
        self.assertIn("wikipedia_local", SOURCES.SEARCH_FUNCTIONS)

        response = SOURCES.SEARCH_FUNCTIONS["wikipedia_local"](
            "achr antibody ptosis", limit=2
        )

        self.assertEqual(response["database"], "Wikipedia")
        self.assertEqual(response["backend"], "local")
        self.assertEqual(response["sort"], "bm25_only")  # no faiss index built
        for key in ("query", "requested_query", "executed_query", "sort",
                    "results", "excluded_results"):
            self.assertIn(key, response)
        self.assertEqual(response["results"][0]["title"], "Myasthenia gravis")
        self.assertEqual(response["results"][0]["source"], "Wikipedia")

    def test_direct_construction_resolves_the_wikipedia_subdir(self):
        # make_local_search must find root/wikipedia (not root/wikipedia_local)
        # -- _corpus_dir_name strips the "_local" suffix.
        search_fn = make_local_search(
            "wikipedia_local", root=self.root, encoder=self.encoder
        )

        self.assertEqual(search_fn("achr antibody ptosis", limit=1)["database"], "Wikipedia")


class PmcidTranslationTests(unittest.TestCase):
    """pubmed_local's pmcid_to_pmid.json translation -- case identity in this
    repo is PMCID-only (profiles.parquet has no pmid column) but the corpus
    itself only carries pmid, so exclude_pmcids only works via this lazily-
    loaded map (Task 8's resolver output). Covers both the happy path and
    the "map absent" loud-once-warning path Task 8's Gate A turns into a
    hard failure."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        _, vectors = _build_hybrid_corpus(self.root)
        self.encoder = _FakeEncoder(vectors, row=0)

    def tearDown(self):
        try:
            self.tmp.cleanup()
        except (OSError, PermissionError):
            pass

    def test_translates_excluded_pmcid_to_pmid_when_map_present(self):
        pmcid_map_path = self.root / "pubmed" / "pmcid_to_pmid.json"
        pmcid_map_path.write_text(json.dumps({"PMC100": "100"}), encoding="utf-8")
        search_fn = make_local_search("pubmed_local", root=self.root, encoder=self.encoder)

        response = search_fn("achr antibody ptosis", limit=1, exclude_pmcids=("PMC100",))

        self.assertNotIn("100", [r["pmid"] for r in response["results"]])
        self.assertEqual(response["excluded_results"][0]["pmid"], "100")

    def test_missing_map_makes_pmcid_exclusion_inert_and_warns_once(self):
        # No pmcid_to_pmid.json written under self.root/pubmed -- Task 8's
        # resolver hasn't produced one yet.
        search_fn = make_local_search("pubmed_local", root=self.root, encoder=self.encoder)

        with self.assertLogs("medical_search.local_corpus.source", level="WARNING") as logs:
            first = search_fn("achr antibody ptosis", limit=1, exclude_pmcids=("PMC100",))
            second = search_fn("achr antibody ptosis", limit=1, exclude_pmcids=("PMC100",))

        # Inert: pmid "100" is NOT excluded -- the pmcid could not be translated.
        self.assertEqual(first["results"][0]["pmid"], "100")
        self.assertEqual(second["results"][0]["pmid"], "100")
        self.assertEqual(first["excluded_results"], [])
        # Loud, but only ONCE across both calls -- not once per call.
        warnings = [line for line in logs.output if "pmcid exclusions inert" in line]
        self.assertEqual(len(warnings), 1)
        self.assertIn("resolve_case_pmids.py", warnings[0])

    def test_pmcid_exclusion_is_a_silent_no_op_on_non_pubmed_sources(self):
        # StatPearls/textbook snippets carry no PMIDs -- exclude_pmcids on a
        # non-pubmed_local source must never even attempt to load the map,
        # and never warn: this is documented as inherent to the corpus, not
        # a missing-file problem. Separate corpus (root/statpearls, sibling
        # of root/pubmed) so make_local_search resolves the right subdir.
        _, statpearls_vectors = _build_hybrid_corpus(self.root, name="statpearls")
        search_fn = make_local_search(
            "statpearls_local", root=self.root, encoder=_FakeEncoder(statpearls_vectors, row=0)
        )

        with self.assertNoLogs("medical_search.local_corpus.source", level="WARNING"):
            response = search_fn("achr antibody ptosis", limit=1, exclude_pmcids=("PMC100",))

        # Nothing wrongly excluded: exclude_pmcids is inert (silently, no
        # warning) for a non-pubmed_local source regardless of whether a
        # pmcid_to_pmid.json even exists -- no attempt is made to load one.
        self.assertEqual(response["excluded_results"], [])


class SessionSearchToolAutoRegistrationTests(unittest.TestCase):
    def test_missing_local_corpus_fails_fast_at_construction(self):
        from medical_search.session import SessionSearchTool

        with tempfile.TemporaryDirectory() as empty_root:
            with patch.dict("os.environ", {"MEDICAL_SEARCH_LOCAL_ROOT": empty_root}):
                with self.assertRaises(ValueError) as ctx:
                    SessionSearchTool(max_searches=1, reranker=None, sources=("pubmed_local",))

        self.assertIn("pubmed_local", str(ctx.exception))

    def test_non_local_sources_never_touch_the_registry(self):
        from medical_search.session import SessionSearchTool

        # No local_corpus import/patch here at all -- if this touched
        # register_local_sources it would hit the real resolve_root() and
        # (if a real corpus happens to be present) mutate the live registry.
        # Constructing successfully with only non-"_local" names is the
        # test: no exception, no registration attempted.
        tool = SessionSearchTool(max_searches=1, reranker=None, sources=("pubmed", "wikipedia"))
        self.assertEqual(tool.max_searches, 1)


class EncodeCacheTests(unittest.TestCase):
    """_encode_cached's process-wide dedup, isolated from the real MedCPT
    model via a monkeypatched _shared_query_encoder: N registered local
    sources searching the SAME query text must invoke the shared encoder's
    forward pass exactly once, not N times."""

    def tearDown(self):
        from medical_search.local_corpus import source as SOURCE_MODULE

        SOURCE_MODULE._encode_cached.cache_clear()

    def test_same_query_reuses_one_encoder_call(self):
        from medical_search.local_corpus import source as SOURCE_MODULE

        calls = []

        class _CountingEncoder:
            def __call__(self, queries):
                calls.append(list(queries))
                return np.zeros((len(queries), 768), dtype=np.float32)

        SOURCE_MODULE._encode_cached.cache_clear()
        with patch.object(SOURCE_MODULE, "_shared_query_encoder", return_value=_CountingEncoder()):
            first = SOURCE_MODULE._encode_cached("achr antibody ptosis")
            second = SOURCE_MODULE._encode_cached("achr antibody ptosis")
            SOURCE_MODULE._encode_cached("a different query")

        self.assertEqual(len(calls), 2)  # 2 distinct query strings, not 3 calls
        np.testing.assert_array_equal(first, second)


if __name__ == "__main__":
    unittest.main()


class RecallGateServeSettingsTests(unittest.TestCase):
    """make_local_search must serve DenseSearch at the manifest's gated
    nprobe/refine_depth, not the constructor defaults (pubmed: 0.823 recall
    at defaults vs 0.959 at the gated 512/1000)."""

    def test_gated_settings_reach_dense_search(self):
        import json

        from medical_search.local_corpus import source as source_module

        captured = {}

        class _CapturingDense:
            def __init__(self, corpus_dir, nprobe=128, refine_depth=200, encoder=None):
                captured["nprobe"] = nprobe
                captured["refine_depth"] = refine_depth

            def search(self, query, k):
                return []

        with tempfile.TemporaryDirectory() as tmp:
            corpus_dir = Path(tmp) / "pubmed"
            corpus_dir.mkdir(parents=True)
            (corpus_dir / "manifest.json").write_text(json.dumps({
                "rows": 1,
                "recall_gate": {"nprobe": 512, "refine_depth": 1000, "recall": 0.9589},
            }), encoding="utf-8")
            with unittest.mock.patch.object(source_module, "CorpusStore"),                  unittest.mock.patch.object(source_module, "Bm25Search"),                  unittest.mock.patch.object(source_module, "DenseSearch", _CapturingDense):
                source_module.make_local_search(
                    "pubmed_local", root=Path(tmp), encoder=lambda q: None
                )
        self.assertEqual(captured, {"nprobe": 512, "refine_depth": 1000})
