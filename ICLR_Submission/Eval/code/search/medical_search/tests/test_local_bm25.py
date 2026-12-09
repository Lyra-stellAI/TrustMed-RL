import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from medical_search.local_corpus.store import CorpusStore
from medical_search.local_corpus.bm25 import Bm25Search, build_bm25, _resolve_backend
from medical_search.tests.test_local_store import _write_jsonl

try:
    import numba  # noqa: F401 -- presence is all that matters here
    HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False

# Shared fixture rows: doc 0 = myasthenia gravis, doc 1 = AML, doc 2 = cystic
# fibrosis. Row ids are 0/1/2 by construction order (see store.py's
# build()) -- every test below keys off that.
_ROWS = [
    {"id": str(i), "title": t, "content": c}
    for i, (t, c) in enumerate(
        [
            ("Myasthenia gravis", "AChR antibody, ptosis, fatigable weakness."),
            ("Acute myeloid leukemia", "Blasts, Auer rods, pancytopenia."),
            ("Cystic fibrosis", "Sweat chloride, CFTR mutation."),
        ]
    )
]


class Bm25Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        rows = [{"id": str(i), "title": t, "content": c} for i, (t, c) in enumerate([
            ("Myasthenia gravis", "AChR antibody, ptosis, fatigable weakness."),
            ("Acute myeloid leukemia", "Blasts, Auer rods, pancytopenia."),
            ("Cystic fibrosis", "Sweat chloride, CFTR mutation."),
        ])]
        _write_jsonl(root / "p.jsonl", rows)
        self.dir = root / "mini"
        CorpusStore.build([root / "p.jsonl"], self.dir, "mini")
        build_bm25(CorpusStore(self.dir), self.dir)

    def tearDown(self):
        # Windows deviation (see task-0-report.md / test_local_store.py):
        # BM25.load(mmap=True)'s numpy mmap handles cannot be released by
        # gc.collect()/del/close on Windows, so TemporaryDirectory.cleanup()
        # can raise WinError 32 here even though the test itself passed.
        try:
            self.tmp.cleanup()
        except (OSError, PermissionError):
            pass

    def test_topk_and_determinism(self):
        search = Bm25Search(self.dir)
        first = search.search("sweat chloride CFTR", k=2)
        self.assertEqual(first[0][0], 2)
        self.assertEqual(first, search.search("sweat chloride CFTR", k=2))

    def test_k_larger_than_corpus(self):
        self.assertEqual(len(Bm25Search(self.dir).search("antibody", k=10)), 3)

    def test_empty_token_query_returns_empty_no_crash(self):
        # "the"/"of"/"and" are all English stopwords -- tokenizes to zero
        # terms. Must not raise (bm25s.retrieve() itself can raise
        # ValueError for unrelated reasons -- e.g. k > corpus size -- so
        # this specifically exercises the all-stopword path).
        search = Bm25Search(self.dir)
        result = search.search("the of and", k=2)
        self.assertEqual(result, [])

    def test_manifest_records_bm25_fields_and_preserves_existing(self):
        from medical_search.local_corpus.manifest import read_manifest

        manifest = read_manifest(self.dir)
        self.assertEqual(manifest["bm25_shards"], 1)
        self.assertGreater(manifest["bm25_bytes"], 0)
        # build_bm25 must not clobber what CorpusStore.build already wrote.
        self.assertEqual(manifest["rows"], 3)
        self.assertEqual(manifest["source_name"], "mini")

    def test_single_shard_layout_is_flat(self):
        bm25_dir = self.dir / "bm25s"
        self.assertTrue((bm25_dir / "params.index.json").exists())
        self.assertFalse((bm25_dir / "shard_0").exists())


class Bm25ShardedTests(unittest.TestCase):
    """build_bm25(..., shards=2) over the same 3-doc fixture must produce
    per-shard dirs bm25s/shard_0, bm25s/shard_1 and, at search time, the
    SAME global top-1 row id as the single-shard build above (row 2, the
    cystic fibrosis doc) -- Bm25Search must correctly offset each shard's
    locally-numbered row ids by that shard's cumulative row-range base.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        _write_jsonl(root / "p.jsonl", _ROWS)
        self.dir = root / "mini_sharded"
        CorpusStore.build([root / "p.jsonl"], self.dir, "mini")
        build_bm25(CorpusStore(self.dir), self.dir, shards=2)

    def tearDown(self):
        try:
            self.tmp.cleanup()
        except (OSError, PermissionError):
            pass

    def test_sharded_layout_has_two_shard_dirs(self):
        bm25_dir = self.dir / "bm25s"
        self.assertTrue((bm25_dir / "shard_0" / "params.index.json").exists())
        self.assertTrue((bm25_dir / "shard_1" / "params.index.json").exists())

    def test_sharded_top1_matches_single_shard(self):
        result = Bm25Search(self.dir).search("sweat chloride CFTR", k=2)
        self.assertEqual(result[0][0], 2)

    def test_sharded_manifest_records_shard_count(self):
        from medical_search.local_corpus.manifest import read_manifest

        manifest = read_manifest(self.dir)
        self.assertEqual(manifest["bm25_shards"], 2)
        self.assertGreater(manifest["bm25_bytes"], 0)


class Bm25MultiBatchTests(unittest.TestCase):
    """_build_one_shard streams CorpusStore.get() in `batch_rows` slices
    through one persistent-vocab Tokenizer (see bm25.py's module
    docstring). Every other test in this file builds with the default
    batch_rows=500_000, which is >= this fixture's 3 rows and so never
    actually forces more than one streaming_tokenize() call -- the
    multi-batch accumulation path itself is otherwise untested. This
    builds the same fixture twice, once with the default (single batch)
    and once with batch_rows=2 (batches of rows [0,2) then [2,3), forcing
    2 streaming_tokenize() calls against the same persistent vocab), and
    asserts search results -- row ids AND scores -- are identical either
    way: chunking should never change which words get discovered when, so
    the resulting vocab/token-ids/BM25 scores must match exactly.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        _write_jsonl(root / "p.jsonl", _ROWS)

        self.single_batch_dir = root / "mini_single_batch"
        CorpusStore.build([root / "p.jsonl"], self.single_batch_dir, "mini")
        build_bm25(CorpusStore(self.single_batch_dir), self.single_batch_dir)

        self.multi_batch_dir = root / "mini_multi_batch"
        CorpusStore.build([root / "p.jsonl"], self.multi_batch_dir, "mini")
        build_bm25(CorpusStore(self.multi_batch_dir), self.multi_batch_dir, batch_rows=2)

    def tearDown(self):
        try:
            self.tmp.cleanup()
        except (OSError, PermissionError):
            pass

    def test_multi_batch_search_matches_single_batch(self):
        single = Bm25Search(self.single_batch_dir)
        multi = Bm25Search(self.multi_batch_dir)
        queries = [
            ("sweat chloride CFTR", 2),
            ("antibody", 10),
            ("Auer rods pancytopenia", 3),
            ("the of and", 2),
        ]
        for query, k in queries:
            self.assertEqual(
                multi.search(query, k=k),
                single.search(query, k=k),
                msg=f"query={query!r} k={k}",
            )


class ResolveBackendTests(unittest.TestCase):
    """_resolve_backend() -- pure function, no corpus/index needed."""

    @staticmethod
    def _env_without_override() -> dict:
        env = dict(os.environ)
        env.pop("MEDICAL_SEARCH_BM25_BACKEND", None)
        return env

    def test_env_override_numba(self):
        env = self._env_without_override()
        env["MEDICAL_SEARCH_BM25_BACKEND"] = "numba"
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(_resolve_backend(), "numba")

    def test_env_override_numpy(self):
        env = self._env_without_override()
        env["MEDICAL_SEARCH_BM25_BACKEND"] = "numpy"
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(_resolve_backend(), "numpy")

    def test_env_override_invalid_value_raises_naming_both_choices(self):
        env = self._env_without_override()
        env["MEDICAL_SEARCH_BM25_BACKEND"] = "gpu"
        with patch.dict(os.environ, env, clear=True):
            with self.assertRaises(ValueError) as ctx:
                _resolve_backend()
        message = str(ctx.exception)
        self.assertIn("numba", message)
        self.assertIn("numpy", message)

    @unittest.skipUnless(HAVE_NUMBA, "numba not installed")
    def test_defaults_to_numba_when_importable_and_no_override(self):
        env = self._env_without_override()
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(_resolve_backend(), "numba")

    def test_falls_back_to_numpy_when_numba_import_fails(self):
        # Simulates "numba not installed" regardless of whether it actually
        # is in this environment: sys.modules[name] = None makes `import
        # numba` raise ImportError (documented CPython import behavior),
        # exercising the except ImportError branch either way.
        env = self._env_without_override()
        with patch.dict(os.environ, env, clear=True), \
                patch.dict(sys.modules, {"numba": None}):
            self.assertEqual(_resolve_backend(), "numpy")


class Bm25BackendSelectionTests(unittest.TestCase):
    """Bm25Search.__init__ resolves a backend, stamps it onto every loaded
    shard's retriever, and (numba only) warms the JIT immediately so the
    ~8s first-compile never lands on a live query -- see bm25.py's module
    docstring / _resolve_backend().
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        _write_jsonl(root / "p.jsonl", _ROWS)
        self.dir = root / "mini_backend"
        CorpusStore.build([root / "p.jsonl"], self.dir, "mini")
        build_bm25(CorpusStore(self.dir), self.dir)

    def tearDown(self):
        try:
            self.tmp.cleanup()
        except (OSError, PermissionError):
            pass

    def _load_with_backend(self, backend: str) -> Bm25Search:
        env = dict(os.environ)
        env["MEDICAL_SEARCH_BM25_BACKEND"] = backend
        with patch.dict(os.environ, env, clear=True):
            return Bm25Search(self.dir)

    def test_numpy_backend_is_stamped_and_search_is_correct(self):
        search = self._load_with_backend("numpy")
        self.assertEqual(search._retrievers[0].backend, "numpy")
        result = search.search("sweat chloride CFTR", k=2)
        self.assertEqual(result[0][0], 2)

    @unittest.skipUnless(HAVE_NUMBA, "numba not installed")
    def test_numba_backend_is_stamped_and_search_is_correct(self):
        search = self._load_with_backend("numba")
        self.assertEqual(search._retrievers[0].backend, "numba")
        result = search.search("sweat chloride CFTR", k=2)
        self.assertEqual(result[0][0], 2)

    def test_load_logs_the_resolved_backend_exactly_once(self):
        env = dict(os.environ)
        env["MEDICAL_SEARCH_BM25_BACKEND"] = "numpy"
        with patch.dict(os.environ, env, clear=True):
            with self.assertLogs(
                "medical_search.local_corpus.bm25", level="INFO"
            ) as logs:
                Bm25Search(self.dir)

        backend_lines = [line for line in logs.output if "bm25 backend" in line]
        self.assertEqual(len(backend_lines), 1)
        self.assertIn("numpy", backend_lines[0])

    def test_numba_warmup_failure_falls_back_to_numpy_for_that_instance(self):
        # monkeypatch retrieve() to raise on its first call (the warmup
        # call Bm25Search.__init__ makes) and behave normally afterward --
        # exercises the fallback without depending on numba actually being
        # installed or ever really JIT-compiling anything.
        import bm25s

        original_retrieve = bm25s.BM25.retrieve
        calls = {"n": 0}

        def flaky_retrieve(self_, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("simulated JIT warmup failure")
            return original_retrieve(self_, *args, **kwargs)

        env = dict(os.environ)
        env["MEDICAL_SEARCH_BM25_BACKEND"] = "numba"
        with patch.dict(os.environ, env, clear=True), \
                patch.object(bm25s.BM25, "retrieve", flaky_retrieve):
            with self.assertLogs(
                "medical_search.local_corpus.bm25", level="WARNING"
            ) as logs:
                search = Bm25Search(self.dir)

        self.assertEqual(calls["n"], 1)
        self.assertEqual(search._retrievers[0].backend, "numpy")
        self.assertTrue(any("warmup" in line.lower() for line in logs.output))

        # Retriever is now genuinely on numpy -- a real (unpatched) search
        # afterward must still return the correct top-1.
        result = search.search("sweat chloride CFTR", k=2)
        self.assertEqual(result[0][0], 2)


class EffectiveBackendTest(unittest.TestCase):
    """/health serve_contract reports the EFFECTIVE bm25 backend, so a numba
    warmup that fell back to numpy on any shard cannot pass as numba."""

    def test_homogeneous_backend_is_reported_as_is(self):
        s = Bm25Search.__new__(Bm25Search)
        s.backends = ["numba", "numba"]
        self.assertEqual(s.effective_backend, "numba")

    def test_mixed_backends_are_joined_so_a_fallback_is_visible(self):
        s = Bm25Search.__new__(Bm25Search)
        s.backends = ["numba", "numpy"]
        self.assertEqual(s.effective_backend, "numba,numpy")
