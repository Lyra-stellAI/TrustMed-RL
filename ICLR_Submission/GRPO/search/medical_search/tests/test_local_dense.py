import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

try:
    import torch  # noqa: F401

    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

try:
    import faiss  # noqa: F401

    HAVE_FAISS = True
except ImportError:
    HAVE_FAISS = False


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class EncoderTests(unittest.TestCase):
    def test_query_and_article_encoders_agree_on_relevance(self):
        from medical_search.local_corpus.dense import ArticleEncoder, QueryEncoder

        query = QueryEncoder()(["diagnosis of cystic fibrosis"])
        articles = ArticleEncoder()(
            [
                ("Cystic fibrosis", "Sweat chloride testing confirms the diagnosis."),
                ("Stock markets", "Equities rallied on Tuesday."),
            ]
        )
        self.assertEqual(query.shape, (1, 768))
        scores = articles @ query[0]
        self.assertGreater(scores[0], scores[1])


class JoinChunkTests(unittest.TestCase):
    """join_chunk synthetic-array tests -- no network, no torch. Store
    fixture: 5 rows, pmids [300, 100, -1, 100, 200] in INGESTION order
    (deliberately unsorted -- see store.py's row-order contract /
    task-2-report.md). Row 1 and row 3 share pmid 100 (exercises the
    single-match decision); row 2's pmid is -1 (exercises the "-1 never
    matches" guard from both directions)."""

    def setUp(self):
        from scripts.embeds_join_ncbi import sorted_pmid_index

        self.store_pmids = np.array([300, 100, -1, 100, 200], dtype=np.int64)
        self.store_pmids_sorted, self.sort_idx = sorted_pmid_index(self.store_pmids)
        self.n = len(self.store_pmids)
        self.dim = 4  # small dim -- join_chunk doesn't care that real vectors are 768-d

    def _fresh_targets(self):
        memmap = np.zeros((self.n, self.dim), dtype=np.float16)
        has_vec = np.zeros((self.n,), dtype=bool)
        return memmap, has_vec

    def test_matching_pmid_writes_row_and_flips_has_vec(self):
        from scripts.embeds_join_ncbi import join_chunk

        memmap, has_vec = self._fresh_targets()
        written = join_chunk(
            [200],
            np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32),
            self.store_pmids_sorted,
            self.sort_idx,
            memmap,
            has_vec,
        )

        self.assertEqual(written, 1)
        self.assertTrue(has_vec[4])  # row 4 is pmid 200
        np.testing.assert_array_equal(memmap[4], np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float16))
        self.assertFalse(has_vec[[0, 1, 2, 3]].any())

    def test_fp32_chunk_vector_cast_to_fp16_in_memmap(self):
        from scripts.embeds_join_ncbi import join_chunk

        memmap, has_vec = self._fresh_targets()
        self.assertEqual(memmap.dtype, np.float16)
        chunk_vecs = np.array([[1.0 / 3, 0.1, -2.5, 100.25]], dtype=np.float32)

        join_chunk([300], chunk_vecs, self.store_pmids_sorted, self.sort_idx, memmap, has_vec)

        self.assertEqual(memmap.dtype, np.float16)
        np.testing.assert_array_equal(memmap[0], chunk_vecs[0].astype(np.float16))

    def test_absent_pmid_leaves_store_untouched(self):
        from scripts.embeds_join_ncbi import join_chunk

        memmap, has_vec = self._fresh_targets()
        written = join_chunk(
            [999999],
            np.array([[9.0, 9.0, 9.0, 9.0]], dtype=np.float32),
            self.store_pmids_sorted,
            self.sort_idx,
            memmap,
            has_vec,
        )

        self.assertEqual(written, 0)
        self.assertFalse(has_vec.any())
        np.testing.assert_array_equal(memmap, np.zeros((self.n, self.dim), dtype=np.float16))

    def test_negative_one_chunk_pmid_never_matches_negative_one_store_rows(self):
        # Row 2's store pmid is -1 (no real pmid, e.g. a StatPearls-style
        # id). A chunk entry that is ALSO -1 (malformed/sentinel -- real
        # NCBI data never contains this) must not be treated as a match:
        # -1 means "unknown", not "these are the same article".
        from scripts.embeds_join_ncbi import join_chunk

        memmap, has_vec = self._fresh_targets()
        written = join_chunk(
            [-1],
            np.array([[7.0, 7.0, 7.0, 7.0]], dtype=np.float32),
            self.store_pmids_sorted,
            self.sort_idx,
            memmap,
            has_vec,
        )

        self.assertEqual(written, 0)
        self.assertFalse(has_vec[2])
        np.testing.assert_array_equal(memmap[2], np.zeros(self.dim, dtype=np.float16))

    def test_duplicate_store_pmid_writes_exactly_one_row_deterministically(self):
        # pmid 100 appears at store rows 1 AND 3 (should never happen for a
        # real corpus -- pubmed's merge keeps only the last occurrence per
        # pmid -- but join_chunk must not crash or double-write). Documented
        # decision: single-match, resolved to the LOWEST original row id
        # via sorted_pmid_index's stable argsort (see join_chunk's
        # docstring).
        from scripts.embeds_join_ncbi import join_chunk

        memmap, has_vec = self._fresh_targets()
        written = join_chunk(
            [100],
            np.array([[5.0, 5.0, 5.0, 5.0]], dtype=np.float32),
            self.store_pmids_sorted,
            self.sort_idx,
            memmap,
            has_vec,
        )

        self.assertEqual(written, 1)
        self.assertTrue(has_vec[1])
        self.assertFalse(has_vec[3])
        np.testing.assert_array_equal(memmap[1], np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float16))
        np.testing.assert_array_equal(memmap[3], np.zeros(self.dim, dtype=np.float16))

    def test_multiple_pmids_in_one_chunk_join_independently(self):
        from scripts.embeds_join_ncbi import join_chunk

        memmap, has_vec = self._fresh_targets()
        chunk_pmids = [200, 999999, 300, -1]
        chunk_vecs = np.array(
            [[1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3], [4, 4, 4, 4]], dtype=np.float32
        )

        written = join_chunk(
            chunk_pmids, chunk_vecs, self.store_pmids_sorted, self.sort_idx, memmap, has_vec
        )

        self.assertEqual(written, 2)  # 200 and 300 matched; 999999 and -1 did not
        self.assertTrue(has_vec[4])  # pmid 200 -> row 4
        self.assertTrue(has_vec[0])  # pmid 300 -> row 0
        self.assertFalse(has_vec[[1, 2, 3]].any())
        np.testing.assert_array_equal(memmap[4], np.array([1, 1, 1, 1], dtype=np.float16))
        np.testing.assert_array_equal(memmap[0], np.array([3, 3, 3, 3], dtype=np.float16))


class SortedPmidIndexTests(unittest.TestCase):
    def test_sorted_and_sort_idx_round_trip(self):
        from scripts.embeds_join_ncbi import sorted_pmid_index

        store_pmids = np.array([300, 100, -1, 100, 200], dtype=np.int64)
        sorted_pmids, sort_idx = sorted_pmid_index(store_pmids)

        np.testing.assert_array_equal(sorted_pmids, np.sort(store_pmids))
        np.testing.assert_array_equal(store_pmids[sort_idx], sorted_pmids)

    def test_stable_tie_break_keeps_lowest_row_id_first(self):
        # Duplicates (pmid 100 at rows 1 and 3) must resolve to the LOWEST
        # original row id appearing first in sort order -- join_chunk's
        # single-match decision depends on this determinism.
        from scripts.embeds_join_ncbi import sorted_pmid_index

        store_pmids = np.array([300, 100, -1, 100, 200], dtype=np.int64)
        _, sort_idx = sorted_pmid_index(store_pmids)
        tied_positions = np.flatnonzero(store_pmids[sort_idx] == 100)
        self.assertEqual(list(sort_idx[tied_positions]), [1, 3])


class ChunkJoinedMarkerTests(unittest.TestCase):
    """embeds_join_ncbi.py's per-chunk resumability: download+join+delete
    are one atomic unit of resumable progress -- the marker is written only
    once the whole unit succeeds (see that module's docstring)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dl_dir = Path(self.tmp.name) / "_ncbi_chunks"

    def tearDown(self):
        self.tmp.cleanup()

    def test_not_joined_until_marked(self):
        from scripts.embeds_join_ncbi import is_chunk_joined, mark_chunk_joined

        self.assertFalse(is_chunk_joined(self.dl_dir, 7))
        mark_chunk_joined(self.dl_dir, 7)
        self.assertTrue(is_chunk_joined(self.dl_dir, 7))

    def test_markers_are_independent_per_chunk(self):
        from scripts.embeds_join_ncbi import is_chunk_joined, mark_chunk_joined

        mark_chunk_joined(self.dl_dir, 3)
        self.assertTrue(is_chunk_joined(self.dl_dir, 3))
        self.assertFalse(is_chunk_joined(self.dl_dir, 4))


class OpenOrCreateTargetsJoinTests(unittest.TestCase):
    """The single most safety-critical property in embeds_join_ncbi.py:
    reopening an EXISTING embeds_fp16.npy/has_vec.npy (what every resumed
    run does) must never re-zero it -- that would silently discard every
    already-joined chunk's vectors. No network, no torch: `n` is just an
    arbitrary row count, `_open_or_create_targets` doesn't touch a
    CorpusStore at all."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        try:
            self.tmp.cleanup()
        except (OSError, PermissionError):
            pass

    def test_reopen_preserves_prior_rows_and_has_vec(self):
        from scripts.embeds_join_ncbi import _open_or_create_targets

        memmap, has_vec, embeds_path, has_vec_path = _open_or_create_targets(self.dir, 5)
        self.assertFalse(has_vec.any())  # freshly created: nothing joined yet
        memmap[2] = np.full(768, 3.5, dtype=np.float16)
        has_vec[2] = True
        del memmap, has_vec  # release before reopening, same as a real process restart

        memmap2, has_vec2, embeds_path2, has_vec_path2 = _open_or_create_targets(self.dir, 5)

        self.assertEqual(embeds_path2, embeds_path)
        self.assertEqual(has_vec_path2, has_vec_path)
        self.assertTrue(has_vec2[2])
        self.assertFalse(has_vec2[[0, 1, 3, 4]].any())
        np.testing.assert_array_equal(memmap2[2], np.full(768, 3.5, dtype=np.float16))

    def test_reopen_rejects_wrong_dtype_embeds_file(self):
        from scripts.embeds_join_ncbi import _open_or_create_targets

        np.lib.format.open_memmap(
            self.dir / "embeds_fp16.npy", mode="w+", dtype=np.float32, shape=(5, 768)
        )
        with self.assertRaises(ValueError):
            _open_or_create_targets(self.dir, 5)

    def test_reopen_rejects_wrong_dtype_has_vec_file(self):
        from scripts.embeds_join_ncbi import _open_or_create_targets

        np.lib.format.open_memmap(
            self.dir / "has_vec.npy", mode="w+", dtype=np.int64, shape=(5,)
        )
        with self.assertRaises(ValueError):
            _open_or_create_targets(self.dir, 5)


class MeanRowCosineTests(unittest.TestCase):
    """The --verify-alignment gate's QC metric -- synthetic vectors only, no
    torch/network. Cosine (not raw inner product) is deliberate here even
    though the rest of local_corpus never normalizes (dense.py's module
    docstring / research doc §4): this one spot needs a scale-invariant
    "are these basically the same embedding" check."""

    def test_identical_vectors_cosine_one(self):
        from scripts.embeds_join_ncbi import mean_row_cosine

        a = np.array([[1.0, 2.0, 3.0], [0.0, 5.0, -1.0]])
        self.assertAlmostEqual(mean_row_cosine(a, a), 1.0, places=6)

    def test_orthogonal_vectors_cosine_zero(self):
        from scripts.embeds_join_ncbi import mean_row_cosine

        a = np.array([[1.0, 0.0]])
        b = np.array([[0.0, 1.0]])
        self.assertAlmostEqual(mean_row_cosine(a, b), 0.0, places=6)

    def test_opposite_vectors_cosine_negative_one(self):
        from scripts.embeds_join_ncbi import mean_row_cosine

        a = np.array([[1.0, 2.0, 3.0]])
        self.assertAlmostEqual(mean_row_cosine(a, -a), -1.0, places=6)

    def test_scale_invariant(self):
        # Same direction, different magnitude, must not matter -- the whole
        # point of cosine over raw inner product for this QC check is that
        # two independently-encoded copies of "the same" vector can differ
        # slightly in magnitude from harmless float rounding.
        from scripts.embeds_join_ncbi import mean_row_cosine

        a = np.array([[1.0, 2.0, 3.0]])
        self.assertAlmostEqual(mean_row_cosine(a, a * 1000.0), 1.0, places=6)


class ParseDumpDateTests(unittest.TestCase):
    def test_extracts_iso_date_from_readme_text(self):
        from scripts.embeds_join_ncbi import parse_dump_date

        text = "MedCPT PubMed embeddings\nGenerated: 2023-10-02\nSee README for details.\n"
        self.assertEqual(parse_dump_date(text), "2023-10-02")

    def test_falls_back_to_unknown_when_no_date_found(self):
        from scripts.embeds_join_ncbi import parse_dump_date

        self.assertEqual(parse_dump_date("no date in here at all"), "unknown")


class OpenOrCreateTargetsEncodeTests(unittest.TestCase):
    """Same resume-no-rezero property as embeds_join_ncbi's version (see
    that test class's docstring) -- embeds_encode_medcpt.py's own
    `_open_or_create_targets` must not re-zero an existing
    embeds_fp16.npy/has_vec.npy on a resumed run either. No torch: `n` is
    an arbitrary row count, this function never touches a CorpusStore."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        try:
            self.tmp.cleanup()
        except (OSError, PermissionError):
            pass

    def test_reopen_preserves_prior_rows_and_has_vec(self):
        from scripts.embeds_encode_medcpt import _open_or_create_targets

        memmap, has_vec, has_vec_existed = _open_or_create_targets(self.dir, 5)
        self.assertFalse(has_vec_existed)  # freshly created this call
        memmap[2] = np.full(768, 3.5, dtype=np.float16)
        has_vec[2] = True
        del memmap, has_vec  # release before reopening, same as a real process restart

        memmap2, has_vec2, has_vec_existed2 = _open_or_create_targets(self.dir, 5)

        self.assertTrue(has_vec_existed2)  # this call found the prior file
        self.assertTrue(has_vec2[2])
        self.assertFalse(has_vec2[[0, 1, 3, 4]].any())
        np.testing.assert_array_equal(memmap2[2], np.full(768, 3.5, dtype=np.float16))

    def test_reopen_rejects_wrong_dtype_embeds_file(self):
        from scripts.embeds_encode_medcpt import _open_or_create_targets

        np.lib.format.open_memmap(
            self.dir / "embeds_fp16.npy", mode="w+", dtype=np.float32, shape=(5, 768)
        )
        with self.assertRaises(ValueError):
            _open_or_create_targets(self.dir, 5)

    def test_reopen_rejects_wrong_dtype_has_vec_file(self):
        from scripts.embeds_encode_medcpt import _open_or_create_targets

        np.lib.format.open_memmap(
            self.dir / "has_vec.npy", mode="w+", dtype=np.int64, shape=(5,)
        )
        with self.assertRaises(ValueError):
            _open_or_create_targets(self.dir, 5)


class RowsNeedingEncodeTests(unittest.TestCase):
    def test_no_has_vec_means_every_row(self):
        from scripts.embeds_encode_medcpt import rows_needing_encode

        rows = rows_needing_encode(None, 5)
        np.testing.assert_array_equal(rows, np.arange(5))

    def test_has_vec_selects_only_false_rows_ascending(self):
        from scripts.embeds_encode_medcpt import rows_needing_encode

        has_vec = np.array([True, False, True, False, False])
        rows = rows_needing_encode(has_vec, 5)
        np.testing.assert_array_equal(rows, np.array([1, 3, 4]))

    def test_fully_covered_returns_empty(self):
        from scripts.embeds_encode_medcpt import rows_needing_encode

        has_vec = np.array([True, True, True])
        rows = rows_needing_encode(has_vec, 3)
        self.assertEqual(len(rows), 0)


class EncodeProgressTests(unittest.TestCase):
    """encode_progress.json checkpoint -- pure file I/O, no torch."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "encode_progress.json"

    def tearDown(self):
        self.tmp.cleanup()

    def test_missing_file_resumes_from_zero(self):
        from scripts.embeds_encode_medcpt import read_encode_progress

        self.assertEqual(read_encode_progress(self.path, total_targets=100), 0)

    def test_round_trip_cursor(self):
        from scripts.embeds_encode_medcpt import read_encode_progress, write_encode_progress

        write_encode_progress(self.path, cursor=8192, total_targets=100_000)
        self.assertEqual(read_encode_progress(self.path, total_targets=100_000), 8192)

    def test_target_count_mismatch_restarts_from_zero(self):
        # If the eligible-row set size changed since the checkpoint was
        # written, the saved cursor no longer indexes into the SAME target
        # array -- resuming from it would encode the wrong rows.
        from scripts.embeds_encode_medcpt import read_encode_progress, write_encode_progress

        write_encode_progress(self.path, cursor=8192, total_targets=100_000)
        self.assertEqual(read_encode_progress(self.path, total_targets=99_000), 0)

    def test_written_file_is_valid_json_with_expected_keys(self):
        from scripts.embeds_encode_medcpt import write_encode_progress

        write_encode_progress(self.path, cursor=42, total_targets=1000)
        with open(self.path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        self.assertEqual(payload["cursor"], 42)
        self.assertEqual(payload["total_targets"], 1000)


class _FakeEncoder:
    """Stand-in for QueryEncoder in DenseSearch tests: always returns the
    SAME stored vector (vectors[row], defaulting to row 7 per the brief's
    "encoder returning vectors[7]") regardless of query text or how many
    queries are passed -- exercises DenseSearch's index/refine mechanics
    without torch or a real MedCPT model. Mirrors QueryEncoder.__call__'s
    contract (list of query strings in, (len(queries), 768) float32 out) so
    it's a drop-in DenseSearch(encoder=) substitute. Reused by Task 6's
    local-source tests per the plan doc (`from
    medical_search.tests.test_local_dense import _FakeEncoder`)."""

    def __init__(self, vectors, row: int = 7):
        self.vector = np.asarray(vectors[row], dtype=np.float32)

    def __call__(self, queries):
        return np.tile(self.vector, (len(queries), 1))


class _FakeStore:
    """Minimal store stand-in for build_gate_queries tests: only __len__ and
    get([...]) -> [{"title": ...}, ...], no docs.arrow/CorpusStore needed."""

    def __init__(self, titles):
        self._titles = titles

    def __len__(self):
        return len(self._titles)

    def get(self, rows):
        return [{"title": self._titles[r], "content": "", "doc_id": str(r), "pmid": -1} for r in rows]


@unittest.skipUnless(HAVE_FAISS, "faiss not installed")
class DenseSearchTests(unittest.TestCase):
    """Synthetic-vector tests: no network, no big data. Windows note (see
    store.py's module docstring): DenseSearch holds a memmap'd
    embeds_fp16.npy open for its whole lifetime -- tearDown tolerates the
    PermissionError a still-open mmap causes on cleanup, same pattern as
    every other local_corpus test with a live mmap."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        try:
            self.tmp.cleanup()
        except (OSError, PermissionError):
            pass

    def _corpus_dir_with(self, vectors, has_vec=None, name="corpus"):
        """Writes embeds_fp16.npy (+ has_vec.npy when given) + a minimal
        manifest.json -- everything build_faiss/DenseSearch need,
        deliberately WITHOUT docs.arrow/pmids.npy: build_faiss must work
        from the embeddings file alone, never via CorpusStore."""
        from medical_search.local_corpus.manifest import write_manifest

        corpus_dir = self.dir / name
        corpus_dir.mkdir(parents=True, exist_ok=True)
        np.save(corpus_dir / "embeds_fp16.npy", vectors.astype(np.float16))
        if has_vec is not None:
            np.save(corpus_dir / "has_vec.npy", np.asarray(has_vec, dtype=bool))
        write_manifest(corpus_dir, {"rows": len(vectors), "source_name": "test"})
        return corpus_dir

    def test_flat_build_and_refined_search(self):
        from medical_search.local_corpus import dense

        rng = np.random.default_rng(0)
        vectors = rng.standard_normal((500, 768)).astype(np.float16)
        corpus_dir = self._corpus_dir_with(vectors)

        dense.build_faiss(corpus_dir, preset="flat")
        search = dense.DenseSearch(corpus_dir, encoder=_FakeEncoder(vectors))
        rows = [row for row, _ in search.search("q", k=3)]

        self.assertEqual(rows[0], 7)  # exact self-match survives fp16 + refine

    def test_deterministic(self):
        from medical_search.local_corpus import dense

        rng = np.random.default_rng(1)
        vectors = rng.standard_normal((200, 768)).astype(np.float16)
        corpus_dir = self._corpus_dir_with(vectors)
        dense.build_faiss(corpus_dir, preset="flat")
        search = dense.DenseSearch(corpus_dir, encoder=_FakeEncoder(vectors, row=3))

        first = search.search("q", k=5)
        second = search.search("q", k=5)

        self.assertEqual(first, second)

    def test_refine_depth_exceeding_ntotal_drops_padding_not_crash(self):
        # 6-doc corpus, refine_depth=200 >> ntotal=6 -- faiss pads the
        # excess result slots with id -1 (confirmed directly against this
        # faiss build before writing this test). Must not crash, and the
        # top-k must still be the TRUE top-k: naively gathering memmap[-1]
        # for the padding ids would silently substitute the corpus's LAST
        # row wherever a -1 slipped through, corrupting results without
        # ever raising -- this exact case burned a reviewer earlier.
        from medical_search.local_corpus import dense

        rng = np.random.default_rng(2)
        vectors = rng.standard_normal((6, 768)).astype(np.float16)
        corpus_dir = self._corpus_dir_with(vectors)
        dense.build_faiss(corpus_dir, preset="flat")
        search = dense.DenseSearch(corpus_dir, refine_depth=200, encoder=_FakeEncoder(vectors, row=4))

        results = search.search("q", k=3)

        self.assertEqual(len(results), 3)  # not 200, not crashed on -1 padding
        rows = [row for row, _ in results]
        self.assertEqual(rows[0], 4)  # exact self-match still wins
        self.assertTrue(all(0 <= row < 6 for row in rows))  # never -1, never a phantom memmap[-1] row
        self.assertEqual(len(set(rows)), len(rows))  # no duplicates from mishandled padding

    def test_allow_partial_false_refuses_with_encode_command_named(self):
        from medical_search.local_corpus import dense

        rng = np.random.default_rng(3)
        vectors = rng.standard_normal((6, 768)).astype(np.float16)
        has_vec = [True, True, False, True, True, True]  # one row never got embedded
        corpus_dir = self._corpus_dir_with(vectors, has_vec=has_vec)

        with self.assertRaises(Exception) as ctx:
            dense.build_faiss(corpus_dir, preset="flat")
        self.assertIn("embeds_encode_medcpt", str(ctx.exception))

    def test_allow_partial_true_builds_anyway(self):
        from medical_search.local_corpus import dense

        rng = np.random.default_rng(4)
        vectors = rng.standard_normal((6, 768)).astype(np.float16)
        has_vec = [True, True, False, True, True, True]
        corpus_dir = self._corpus_dir_with(vectors, has_vec=has_vec)

        dense.build_faiss(corpus_dir, preset="flat", allow_partial=True)

        self.assertTrue((corpus_dir / "faiss_flat.index").exists())

    def test_search_vectors_batches_multiple_distinct_queries(self):
        # search_vectors takes ALREADY-ENCODED vectors directly (bypassing
        # _FakeEncoder/the encoder entirely) -- three DIFFERENT query
        # vectors in one batched call must come back as three INDEPENDENT
        # result lists, in query order, each correctly self-matching its
        # own row and not some other query's.
        from medical_search.local_corpus import dense

        rng = np.random.default_rng(9)
        vectors = rng.standard_normal((50, 768)).astype(np.float16)
        corpus_dir = self._corpus_dir_with(vectors)
        dense.build_faiss(corpus_dir, preset="flat")
        search = dense.DenseSearch(corpus_dir, encoder=_FakeEncoder(vectors))

        query_vecs = np.stack([vectors[7], vectors[3], vectors[0]]).astype(np.float32)
        batched = search.search_vectors(query_vecs, k=3)

        self.assertEqual(len(batched), 3)
        self.assertEqual(batched[0][0][0], 7)
        self.assertEqual(batched[1][0][0], 3)
        self.assertEqual(batched[2][0][0], 0)

    def test_search_delegates_to_search_vectors_same_result(self):
        # Regression guard for the search()->search_vectors() refactor:
        # search()'s single-query result must be byte-identical to what
        # search_vectors([that same vector]) returns directly.
        from medical_search.local_corpus import dense

        rng = np.random.default_rng(10)
        vectors = rng.standard_normal((50, 768)).astype(np.float16)
        corpus_dir = self._corpus_dir_with(vectors)
        dense.build_faiss(corpus_dir, preset="flat")
        search = dense.DenseSearch(corpus_dir, encoder=_FakeEncoder(vectors, row=5))

        via_search = search.search("q", k=4)
        via_batch = search.search_vectors(vectors[5].astype(np.float32).reshape(1, -1), k=4)[0]

        self.assertEqual(via_search, via_batch)


@unittest.skipUnless(HAVE_FAISS, "faiss not installed")
class PresetsFactoryStringTests(unittest.TestCase):
    """Confirms every PRESETS factory string is valid faiss index_factory
    syntax -- cheap (construction alone does no training or real-data
    allocation), but it's the whole safety net against a typo'd factory
    string that would otherwise only surface hours into a real
    pubmed-scale build."""

    def test_every_preset_factory_string_constructs(self):
        import faiss

        from medical_search.local_corpus.dense import EMBED_DIM, PRESETS

        for name, factory_string in PRESETS.items():
            index = faiss.index_factory(EMBED_DIM, factory_string, faiss.METRIC_INNER_PRODUCT)
            self.assertEqual(index.d, EMBED_DIM, msg=f"preset {name!r}")


class EffectivePresetTests(unittest.TestCase):
    def test_small_corpus_forces_flat(self):
        from medical_search.local_corpus.dense import _effective_preset

        self.assertEqual(_effective_preset("ivfpq", 100), "flat")

    def test_large_corpus_keeps_requested_preset(self):
        from medical_search.local_corpus.dense import _effective_preset

        self.assertEqual(_effective_preset("ivfpq", 3_000_000), "ivfpq")

    def test_flat_request_stays_flat_regardless_of_size(self):
        from medical_search.local_corpus.dense import _effective_preset

        self.assertEqual(_effective_preset("flat", 3_000_000), "flat")

    def test_min_rows_for_ivf_override_disables_forcing(self):
        from medical_search.local_corpus.dense import _effective_preset

        self.assertEqual(_effective_preset("ivfpq", 100, min_rows_for_ivf=0), "ivfpq")


@unittest.skipUnless(HAVE_FAISS, "faiss not installed")
class IvfPqSmallScaleRealTrainingTests(unittest.TestCase):
    """Exercises the REAL ivf-pq training/nprobe/search code path at small
    scale, with no monkeypatching. PRESETS itself stays frozen -- its real
    "OPQ64,IVF65536,PQ64"/"OPQ64,IVF16384,PQ64" strings need far more
    training points than belong in a fast offline test (see
    build_faiss's own Concerns in task-5-report.md) -- so this test uses
    two seams instead: min_rows_for_ivf=0 (never force "flat", regardless
    of corpus size -- see _effective_preset) and factory_override (a
    TEST-SEAM-ONLY build_faiss param -- see its docstring -- that swaps in
    a tiny "OPQ8,IVF16,PQ8" factory string, confirmed directly against this
    faiss build to actually train on a few thousand synthetic rows without
    the "please provide at least N training points" warning threshold
    real IVF16384/65536 would hit at this scale). Together these are the
    first automated test to exercise index_factory's
    IndexPreTransform+IndexIVF branch, index.train(), and DenseSearch's
    extract_index_ivf-based nprobe application end to end -- everything
    PresetsFactoryStringTests deliberately stops short of (construction
    only, no training)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        try:
            self.tmp.cleanup()
        except (OSError, PermissionError):
            pass

    def test_trains_applies_nprobe_and_searches_at_small_scale(self):
        import faiss

        from medical_search.local_corpus import dense
        from medical_search.local_corpus.manifest import read_manifest, write_manifest

        rng = np.random.default_rng(8)
        vectors = rng.standard_normal((4000, 768)).astype(np.float16)
        corpus_dir = self.dir / "corpus"
        corpus_dir.mkdir(parents=True, exist_ok=True)
        np.save(corpus_dir / "embeds_fp16.npy", vectors)
        write_manifest(corpus_dir, {"rows": len(vectors), "source_name": "test"})

        dense.build_faiss(
            corpus_dir,
            preset="ivfpq-small",
            min_rows_for_ivf=0,
            factory_override="OPQ8,IVF16,PQ8",
            seed=0,
        )

        manifest = read_manifest(corpus_dir)
        self.assertEqual(manifest["faiss_preset"], "ivfpq-small")  # NOT forced to flat
        self.assertEqual(manifest["faiss_factory"], "OPQ8,IVF16,PQ8")
        self.assertEqual(manifest["faiss_ntotal"], 4000)

        raw_index = faiss.read_index(str(corpus_dir / manifest["faiss_index_file"]))
        self.assertIsInstance(raw_index, faiss.IndexPreTransform)  # OPQ-wrapped IVF, not plain Flat

        search = dense.DenseSearch(corpus_dir, nprobe=5, encoder=_FakeEncoder(vectors, row=42))
        # nprobe actually reached the IVF sub-index buried inside the OPQ
        # IndexPreTransform wrapper -- the exact subtlety DenseSearch.__init__
        # guards against with its extract_index_ivf/RuntimeError handling.
        self.assertEqual(faiss.extract_index_ivf(search.index).nprobe, 5)

        results = search.search("q", k=3)
        self.assertEqual(len(results), 3)
        self.assertTrue(all(0 <= row < 4000 for row, _ in results))


class TrainSampleIdxTests(unittest.TestCase):
    def test_returns_every_row_when_sample_size_covers_corpus(self):
        from medical_search.local_corpus.dense import _train_sample_idx

        idx = _train_sample_idx(50, 100, seed=0)
        np.testing.assert_array_equal(np.sort(idx), np.arange(50))

    def test_deterministic_for_same_seed(self):
        from medical_search.local_corpus.dense import _train_sample_idx

        a = _train_sample_idx(1000, 100, seed=7)
        b = _train_sample_idx(1000, 100, seed=7)
        np.testing.assert_array_equal(a, b)

    def test_sample_size_and_bounds_respected(self):
        from medical_search.local_corpus.dense import _train_sample_idx

        idx = _train_sample_idx(1000, 100, seed=1)
        self.assertEqual(len(idx), 100)
        self.assertTrue((idx >= 0).all())
        self.assertTrue((idx < 1000).all())


# ---------------------------------------------------------------------------
# scripts/index_build_faiss.py -- CLI wiring only (build_faiss's own behaviour
# is covered by PresetsFactoryStringTests/IvfPqSmallScaleRealTrainingTests
# above), same convention as the index_recall_gate tests below.
# ---------------------------------------------------------------------------


class IndexBuildFaissCliTests(unittest.TestCase):
    """``--factory-override`` must survive argparse and reach ``build_faiss``.

    The pubmed index that actually shipped was built with the LITERAL factory
    "IVF65536,PQ64": ``PRESETS["ivfpq"]``'s leading OPQ64 stage trained
    single-threaded for hours and was dropped. Without this flag that proven
    >=2M-row recipe is unreachable from the CLI -- which is why the param
    graduated from test seam to operational escape hatch.

    Runs the script through ``runpy`` with ``run_name="__main__"`` so the
    ``__main__`` block's args->main() wiring is under test too, not just
    main()'s signature; ``build_faiss`` is stubbed at its DEFINITION site
    (``local_corpus.dense``) so the script's own fresh ``from ... import
    build_faiss`` binds the stub and nothing trains a real index.
    """

    SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "index_build_faiss.py"

    def setUp(self):
        from medical_search.local_corpus.manifest import write_manifest

        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.corpus_dir = self.root / "wikipedia"
        self.corpus_dir.mkdir(parents=True)
        # main() gates on embeds_fp16.npy before calling build_faiss and then
        # reports the manifest/index file build_faiss would have written --
        # all three faked here, since build_faiss itself is stubbed out.
        (self.corpus_dir / "embeds_fp16.npy").write_bytes(b"")
        (self.corpus_dir / "faiss_ivfpq.index").write_bytes(b"x" * 16)
        write_manifest(
            self.corpus_dir,
            {
                "rows": 3_000_000,
                "faiss_index_file": "faiss_ivfpq.index",
                "faiss_preset": "ivfpq",
                "faiss_requested_preset": "ivfpq",
                "faiss_ntotal": 3_000_000,
            },
        )

    def tearDown(self):
        try:
            self.tmp.cleanup()
        except (OSError, PermissionError):
            pass

    def _run_cli(self, *extra_argv) -> dict:
        import runpy

        from medical_search.local_corpus import dense

        captured = {}

        def fake_build_faiss(corpus_dir, **kwargs):
            captured["corpus_dir"] = corpus_dir
            captured.update(kwargs)

        argv = [
            str(self.SCRIPT), "--corpus", "wikipedia", "--root", str(self.root),
            *extra_argv,
        ]
        with patch.object(dense, "build_faiss", fake_build_faiss), patch.object(
            sys, "argv", argv
        ):
            runpy.run_path(str(self.SCRIPT), run_name="__main__")
        return captured

    def test_factory_override_flag_reaches_build_faiss(self):
        captured = self._run_cli(
            "--factory-override", "IVF65536,PQ64", "--preset", "ivfpq", "--train-gpu"
        )

        self.assertEqual(captured["factory_override"], "IVF65536,PQ64")
        # The rest of the proven pubmed recipe still lands unchanged.
        self.assertEqual(captured["preset"], "ivfpq")
        self.assertTrue(captured["train_gpu"])
        self.assertEqual(captured["corpus_dir"], self.corpus_dir)

    def test_factory_override_defaults_to_none(self):
        captured = self._run_cli()

        # None (not "" / not absent): build_faiss reads `is not None` to decide
        # between the literal factory and PRESETS[effective_preset].
        self.assertIsNone(captured["factory_override"])


# ---------------------------------------------------------------------------
# scripts/index_recall_gate.py -- pure logic tested here, same convention as
# scripts/embeds_join_ncbi.py / scripts/embeds_encode_medcpt.py above.
# ---------------------------------------------------------------------------


class SortedUniqueUnionTests(unittest.TestCase):
    def test_union_deduped_sorted_and_limited(self):
        import pandas as pd

        from scripts.index_recall_gate import sorted_unique_union

        df = pd.DataFrame(
            {
                "diagnosis": ["banana", "apple", None, "apple"],
                "orpha_name": ["cherry", "apple", "", "  "],
            }
        )
        result = sorted_unique_union(df, ["diagnosis", "orpha_name"], limit=2)
        self.assertEqual(result, ["apple", "banana"])

    def test_empty_and_whitespace_values_excluded(self):
        import pandas as pd

        from scripts.index_recall_gate import sorted_unique_union

        df = pd.DataFrame({"diagnosis": ["", "  ", "real"], "orpha_name": [None, "real", ""]})
        result = sorted_unique_union(df, ["diagnosis", "orpha_name"], limit=10)
        self.assertEqual(result, ["real"])


class StridedRowIdsTests(unittest.TestCase):
    def test_count_and_bounds(self):
        from scripts.index_recall_gate import strided_row_ids

        ids = strided_row_ids(358_500, 500)
        self.assertEqual(len(ids), 500)
        self.assertEqual(ids[0], 0)
        self.assertTrue(all(0 <= i < 358_500 for i in ids))
        self.assertEqual(ids, sorted(ids))  # strictly increasing at this scale (n >> count)

    def test_evenly_spaced_formula_matches_brief(self):
        from scripts.index_recall_gate import strided_row_ids

        n, count = 1000, 500
        expected = [i * n // count for i in range(count)]
        self.assertEqual(strided_row_ids(n, count), expected)


class RecallAtKTests(unittest.TestCase):
    def test_perfect_recall(self):
        from scripts.index_recall_gate import recall_at_k

        self.assertEqual(recall_at_k([[1, 2, 3]], [[3, 2, 1]], k=3), 1.0)

    def test_partial_recall(self):
        from scripts.index_recall_gate import recall_at_k

        self.assertAlmostEqual(recall_at_k([[1, 2, 99]], [[1, 2, 3]], k=3), 2 / 3)

    def test_padding_excluded_from_denominator(self):
        from scripts.index_recall_gate import recall_at_k

        # a tiny corpus where only 2 real ground-truth ids exist for k=5
        predicted = [[1, 2, -1, -1, -1]]
        truth = [[1, 2, -1, -1, -1]]
        self.assertEqual(recall_at_k(predicted, truth, k=5), 1.0)

    def test_mean_across_queries(self):
        from scripts.index_recall_gate import recall_at_k

        predicted = [[1, 2], [5, 6]]
        truth = [[1, 2], [5, 9]]
        self.assertAlmostEqual(recall_at_k(predicted, truth, k=2), 0.75)


class ExactTopKChunkedNumpyTests(unittest.TestCase):
    def test_matches_naive_full_computation_across_chunk_boundaries(self):
        from scripts.index_recall_gate import exact_top_k_chunked_numpy

        rng = np.random.default_rng(5)
        memmap = rng.standard_normal((37, 16)).astype(np.float16)  # not a clean multiple of chunk_rows
        queries = rng.standard_normal((4, 16)).astype(np.float32)

        got = exact_top_k_chunked_numpy(queries, memmap, k=5, chunk_rows=10)  # forces chunks of 10,10,10,7

        full = np.asarray(memmap, dtype=np.float32)
        naive_scores = queries @ full.T
        naive_order = np.argsort(-naive_scores, axis=1, kind="stable")[:, :5]
        np.testing.assert_array_equal(got, naive_order)

    def test_single_chunk_covering_whole_corpus(self):
        from scripts.index_recall_gate import exact_top_k_chunked_numpy

        rng = np.random.default_rng(6)
        memmap = rng.standard_normal((10, 8)).astype(np.float16)
        queries = rng.standard_normal((2, 8)).astype(np.float32)

        got = exact_top_k_chunked_numpy(queries, memmap, k=3, chunk_rows=1_000_000)

        full = np.asarray(memmap, dtype=np.float32)
        naive_scores = queries @ full.T
        naive_order = np.argsort(-naive_scores, axis=1, kind="stable")[:, :3]
        np.testing.assert_array_equal(got, naive_order)


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class ExactTopKChunkedTorchAgreesWithNumpyTests(unittest.TestCase):
    def test_torch_and_numpy_paths_agree(self):
        from scripts.index_recall_gate import exact_top_k_chunked_numpy, exact_top_k_chunked_torch

        rng = np.random.default_rng(7)
        memmap = rng.standard_normal((53, 16)).astype(np.float16)
        queries = rng.standard_normal((5, 16)).astype(np.float32)

        numpy_result = exact_top_k_chunked_numpy(queries, memmap, k=4, chunk_rows=20)
        torch_result = exact_top_k_chunked_torch(queries, memmap, k=4, chunk_rows=20, device="cpu")

        np.testing.assert_array_equal(numpy_result, torch_result)


class WriteGateQueriesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        try:
            self.tmp.cleanup()
        except (OSError, PermissionError):
            pass

    def test_round_trip_one_json_object_per_line(self):
        from scripts.index_recall_gate import write_gate_queries

        path = self.dir / "sub" / "gate_queries.jsonl"
        write_gate_queries(path, ["first query", "second query"])

        with open(path, "r", encoding="utf-8") as handle:
            lines = [json.loads(line) for line in handle]
        self.assertEqual(lines, [{"query": "first query"}, {"query": "second query"}])


class BuildGateQueriesTests(unittest.TestCase):
    def test_skip_parquet_returns_title_only_queries(self):
        from scripts.index_recall_gate import build_gate_queries

        titles = [f"title-{i}" for i in range(1000)]
        store = _FakeStore(titles)

        queries = build_gate_queries(store, skip_parquet=True)

        self.assertEqual(len(queries), 500)
        self.assertEqual(queries[0], "title-0")  # strided_row_ids(1000, 500)[0] == 0


if __name__ == "__main__":
    unittest.main()
