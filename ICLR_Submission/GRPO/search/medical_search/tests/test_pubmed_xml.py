import gzip, tempfile, unittest
from pathlib import Path
from scripts.corpus_build_pubmed_baseline import (
    build_pubmed, cutoff_updatefiles, parse_medline_file, _write_source_chunk)
from medical_search.local_corpus.store import CorpusStore

# One tag per line — the MedRAG parser is line-based; baseline XML is formatted this way.
# XML_A includes a CommentsCorrectionsList (PMID 999 AFTER </Article>): the port's
# unconditional last-wins PMID rule must keep 100/200/300 intact and never emit 999.
XML_A = """<?xml version="1.0" encoding="UTF-8"?>
<PubmedArticleSet>
<PubmedArticle>
<MedlineCitation Status="MEDLINE" Owner="NLM">
<PMID Version="1">100</PMID>
<Article PubModel="Print">
<ArticleTitle>Myasthenia gravis review</ArticleTitle>
<Abstract>
<AbstractText>AChR antibody disease.</AbstractText>
</Abstract>
</Article>
<CommentsCorrectionsList>
<CommentsCorrections RefType="ErratumIn">
<PMID Version="1">999</PMID>
</CommentsCorrections>
</CommentsCorrectionsList>
</MedlineCitation>
</PubmedArticle>
<PubmedArticle>
<MedlineCitation Status="MEDLINE" Owner="NLM">
<PMID Version="1">200</PMID>
<Article PubModel="Print">
<ArticleTitle>CF trial</ArticleTitle>
<Abstract>
<AbstractText Label="OBJECTIVE" NlmCategory="OBJECTIVE">Test sweat chloride.</AbstractText>
<AbstractText Label="METHODS" NlmCategory="METHODS">Newborn cohort.</AbstractText>
</Abstract>
</Article>
</MedlineCitation>
</PubmedArticle>
<PubmedArticle>
<MedlineCitation Status="MEDLINE" Owner="NLM">
<PMID Version="1">300</PMID>
<Article PubModel="Print">
<ArticleTitle>No abstract item</ArticleTitle>
</Article>
</MedlineCitation>
</PubmedArticle>
</PubmedArticleSet>
"""

XML_B = """<?xml version="1.0" encoding="UTF-8"?>
<PubmedArticleSet>
<PubmedArticle>
<MedlineCitation Status="MEDLINE" Owner="NLM">
<PMID Version="1">100</PMID>
<Article PubModel="Print">
<ArticleTitle>Myasthenia gravis review (revised)</ArticleTitle>
<Abstract>
<AbstractText>AChR and MuSK antibody disease.</AbstractText>
</Abstract>
</Article>
</MedlineCitation>
</PubmedArticle>
<DeletedCitation>
<PMID Version="1">200</PMID>
</DeletedCitation>
</PubmedArticleSet>
"""

LISTING = ('<a href="pubmed26n1400.xml.gz">pubmed26n1400.xml.gz</a> 2026-07-29 22:10 30M\n'
           '<a href="pubmed26n1401.xml.gz">pubmed26n1401.xml.gz</a> 2026-07-30 22:10 30M\n'
           '<a href="pubmed26n1402.xml.gz">pubmed26n1402.xml.gz</a> 2026-07-31 22:10 31M')

# XML_C/XML_D: 3 winning pmids across 2 files, deliberately out of pmid
# order within XML_C (500 before 100) so ingestion order ([500, 100, 300])
# and pmid-sorted order ([100, 300, 500]) disagree -- a test that happened
# to use already-sorted fixture pmids couldn't tell a "sort by pmid" bug
# from a correct "keep ingestion order" implementation.
XML_C = """<?xml version="1.0" encoding="UTF-8"?>
<PubmedArticleSet>
<PubmedArticle>
<MedlineCitation Status="MEDLINE" Owner="NLM">
<PMID Version="1">500</PMID>
<Article PubModel="Print">
<ArticleTitle>Five hundred article</ArticleTitle>
<Abstract>
<AbstractText>Five hundred abstract.</AbstractText>
</Abstract>
</Article>
</MedlineCitation>
</PubmedArticle>
<PubmedArticle>
<MedlineCitation Status="MEDLINE" Owner="NLM">
<PMID Version="1">100</PMID>
<Article PubModel="Print">
<ArticleTitle>One hundred article</ArticleTitle>
<Abstract>
<AbstractText>One hundred abstract.</AbstractText>
</Abstract>
</Article>
</MedlineCitation>
</PubmedArticle>
</PubmedArticleSet>
"""

XML_D = """<?xml version="1.0" encoding="UTF-8"?>
<PubmedArticleSet>
<PubmedArticle>
<MedlineCitation Status="MEDLINE" Owner="NLM">
<PMID Version="1">300</PMID>
<Article PubModel="Print">
<ArticleTitle>Three hundred article</ArticleTitle>
<Abstract>
<AbstractText>Three hundred abstract.</AbstractText>
</Abstract>
</Article>
</MedlineCitation>
</PubmedArticle>
</PubmedArticleSet>
"""

class PubmedBuildTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.a = Path(self.tmp.name) / "pubmed26n0001.xml.gz"
        self.b = Path(self.tmp.name) / "pubmed26n1400.xml.gz"
        self.a.write_bytes(gzip.compress(XML_A.encode()))
        self.b.write_bytes(gzip.compress(XML_B.encode()))

    def tearDown(self):
        # Windows deviation from the brief's literal bare `self.tmp.cleanup()`,
        # same pattern as test_local_store.py (see task-1-report.md deviation
        # #1): test_merge_last_wins_deleted_dropped_empty_skipped constructs a
        # CorpusStore whose pyarrow/numpy mmap handles cannot be released by
        # gc.collect()/del on Windows, so cleanup() can raise WinError 32 here
        # even though the test itself passed. The OS reclaims the tempdir on
        # process exit either way.
        try:
            self.tmp.cleanup()
        except (OSError, PermissionError):
            pass

    def test_parse_structured_abstract_and_deleted(self):
        records = list(parse_medline_file(self.b))
        self.assertEqual(records[0]["abstract"], "AChR and MuSK antibody disease.")
        self.assertEqual(records[1], {"pmid": 200, "deleted": True})
        parsed_a = list(parse_medline_file(self.a))
        # CommentsCorrections PMID 999 must corrupt nothing (last-wins rule)
        self.assertEqual([r["pmid"] for r in parsed_a], [100, 200, 300])
        # MedRAG logic: segments space-joined, Label attributes dropped
        self.assertEqual(parsed_a[1]["abstract"], "Test sweat chloride. Newborn cohort.")
        # state reset after </Article>: no-abstract record must not inherit
        self.assertEqual(parsed_a[2]["abstract"], "")

    def test_cutoff_includes_files_dated_exactly_on_cutoff(self):
        self.assertIn("pubmed26n1401.xml.gz",
                      cutoff_updatefiles(LISTING, "2026-07-30"))

    def test_merge_last_wins_deleted_dropped_empty_skipped(self):
        corpus_dir = Path(self.tmp.name) / "pubmed"
        build_pubmed([self.a, self.b], corpus_dir)
        store = CorpusStore(corpus_dir)
        self.assertEqual(len(store), 1)                     # 200 deleted, 300 no abstract
        doc = store.get([0])[0]
        self.assertEqual(doc["pmid"], 100)
        self.assertIn("revised", doc["title"])              # updatefile beat baseline

    def test_cutoff_updatefiles(self):
        self.assertEqual(cutoff_updatefiles(LISTING, "2026-07-30"),
                         ["pubmed26n1400.xml.gz", "pubmed26n1401.xml.gz"])

    def test_row_order_is_ingestion_order_not_pmid_sorted(self):
        c = Path(self.tmp.name) / "pubmed26n0002.xml.gz"
        d = Path(self.tmp.name) / "pubmed26n1401.xml.gz"
        c.write_bytes(gzip.compress(XML_C.encode()))
        d.write_bytes(gzip.compress(XML_D.encode()))

        corpus_dir = Path(self.tmp.name) / "pubmed_order"
        manifest = build_pubmed([c, d], corpus_dir)
        self.assertEqual(manifest["row_order"], "file_seq,line_no")

        store = CorpusStore(corpus_dir)
        self.assertEqual(len(store), 3)
        docs = store.get([0, 1, 2])
        # (file_seq, line_no) order: file c's two lines (500 then 100) first,
        # then file d's one line (300) -- NOT pmid-sorted ([100, 300, 500]).
        self.assertEqual([doc["pmid"] for doc in docs], [500, 100, 300])

        pmids = list(store.pmids())
        self.assertEqual(pmids, [500, 100, 300])
        self.assertNotEqual(pmids, sorted(pmids))

    def test_merge_last_wins_deleted_dropped_empty_skipped_parse_workers_2(self):
        # Same fixtures/assertions as test_merge_last_wins_deleted_dropped_empty_skipped
        # above, but through the parallel pass-1 path -- proves parse_workers=2 alone
        # (2 files, 2 workers) doesn't change merge output.
        corpus_dir = Path(self.tmp.name) / "pubmed_pw2"
        build_pubmed([self.a, self.b], corpus_dir, parse_workers=2)
        store = CorpusStore(corpus_dir)
        self.assertEqual(len(store), 1)                     # 200 deleted, 300 no abstract
        doc = store.get([0])[0]
        self.assertEqual(doc["pmid"], 100)
        self.assertIn("revised", doc["title"])              # updatefile beat baseline

    def test_parse_workers_equivalent_to_sequential(self):
        # Build the same fixtures twice -- parse_workers=1 (sequential pass 1) and
        # parse_workers=2 (ProcessPoolExecutor pass 1) -- into separate corpus dirs,
        # and assert the two builds are indistinguishable: same full doc lists in the
        # same row order, same pmids.npy, same manifest counts. Phase B (the
        # pointer-scan) always re-reads chunk files in `paths` order regardless of
        # what order phase A's workers finished in, so this must hold.
        corpus_seq = Path(self.tmp.name) / "pubmed_seq"
        corpus_par = Path(self.tmp.name) / "pubmed_par"
        manifest_seq = build_pubmed([self.a, self.b], corpus_seq, parse_workers=1)
        manifest_par = build_pubmed([self.a, self.b], corpus_par, parse_workers=2)

        for key in ("rows", "skipped", "deleted_pmids", "row_order"):
            self.assertEqual(manifest_seq[key], manifest_par[key], key)

        store_seq = CorpusStore(corpus_seq)
        store_par = CorpusStore(corpus_par)
        self.assertEqual(len(store_seq), len(store_par))
        rows = list(range(len(store_seq)))
        self.assertEqual(store_seq.get(rows), store_par.get(rows))
        self.assertEqual(store_seq.pmids().tolist(), store_par.pmids().tolist())

    def test_parse_workers_resume_skips_existing_chunk(self):
        # Pre-create self.a's chunk pair, as if a prior run had already parsed it,
        # then build with parse_workers=2. Phase A's pending-file filter must skip
        # self.a (mtimes unchanged) and only dispatch self.b to the pool; phase B's
        # merge output must still be correct.
        corpus_dir = Path(self.tmp.name) / "pubmed_resume"
        chunk_dir = corpus_dir / "chunk"
        chunk_dir.mkdir(parents=True)
        chunk_path, deleted_path = _write_source_chunk(self.a, chunk_dir)
        mtime_before = (chunk_path.stat().st_mtime_ns, deleted_path.stat().st_mtime_ns)

        build_pubmed([self.a, self.b], corpus_dir, parse_workers=2)

        mtime_after = (chunk_path.stat().st_mtime_ns, deleted_path.stat().st_mtime_ns)
        self.assertEqual(mtime_before, mtime_after)          # self.a not re-parsed

        store = CorpusStore(corpus_dir)
        self.assertEqual(len(store), 1)                      # 200 deleted, 300 no abstract
        doc = store.get([0])[0]
        self.assertEqual(doc["pmid"], 100)
        self.assertIn("revised", doc["title"])               # updatefile beat baseline
