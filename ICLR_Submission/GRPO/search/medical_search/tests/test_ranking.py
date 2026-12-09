import sys
import unittest
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[2])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from medical_search import ranking as MODULE


class SearchRankingTest(unittest.TestCase):
    def test_same_document_is_merged_but_keeps_occurrences(self):
        rows = [
            {
                "database": "PubMed", "pmid": "1", "url": "https://pubmed/1/",
                "title": "Ocular weakness", "content": "ptosis diplopia",
                "list_id": "q1", "rank": 2, "stage": "phenotype",
                "topic": "weakness", "query": "ocular weakness",
            },
            {
                "database": "PubMed", "pmid": "1", "url": "https://pubmed/1",
                "title": "Ocular weakness", "content": "ptosis diplopia",
                "list_id": "q2", "rank": 1, "stage": "candidate",
                "topic": "MG", "query": "MG diagnosis",
            },
        ]
        ranked = MODULE.merge_and_rank(rows, "ptosis diplopia")
        self.assertEqual(len(ranked), 1)
        self.assertEqual(len(ranked[0]["occurrences"]), 2)

    def test_cross_source_items_are_not_deduplicated_by_claim(self):
        common = {
            "title": "Myasthenia gravis", "content": "ptosis diplopia",
            "rank": 1, "stage": "candidate", "topic": "MG", "query": "MG",
        }
        rows = [
            {**common, "database": "StatPearls", "id": "NBK559331", "list_id": "s"},
            {**common, "database": "Wikipedia", "id": "123", "list_id": "w"},
        ]
        self.assertEqual(len(MODULE.merge_and_rank(rows, "ptosis")), 2)

    def test_bm25_promotes_case_relevant_document(self):
        rows = [
            {
                "database": "PubMed", "pmid": str(index), "list_id": "q",
                "rank": index, "stage": "phenotype", "topic": "x", "query": "x",
                "title": title, "content": content,
            }
            for index, (title, content) in enumerate(
                [("Unrelated", "cardiac surgery"), ("Ptosis", "ocular weakness diplopia")], 1
            )
        ]
        ranked = MODULE.merge_and_rank(rows, "ocular weakness ptosis diplopia")
        self.assertEqual(ranked[0]["pmid"], "2")


def _fixture_rows():
    """Three documents with distinct retrieval-rank and BM25 profiles.

    A: one list at rank 1, strongest BM25 match for the fixture query.
    B: two lists (ranks 2 and 1), middling BM25.
    C: one list at rank 2, no BM25 overlap.
    """

    base = {"stage": "candidate", "topic": "t", "query": "q"}
    return [
        {**base, "database": "PubMed", "pmid": "A", "list_id": "q1", "rank": 1,
         "title": "Ptosis diplopia", "content": "ocular weakness ptosis diplopia"},
        {**base, "database": "PubMed", "pmid": "B", "list_id": "q1", "rank": 2,
         "title": "Weakness", "content": "ocular weakness"},
        {**base, "database": "PubMed", "pmid": "B", "list_id": "q2", "rank": 1,
         "title": "Weakness", "content": "ocular weakness"},
        {**base, "database": "PubMed", "pmid": "C", "list_id": "q2", "rank": 2,
         "title": "Cardiac", "content": "cardiac surgery"},
    ]


FIXTURE_QUERY = "ocular weakness ptosis diplopia"


class FusionV2Test(unittest.TestCase):
    def test_default_path_is_unchanged_fusion_v1(self):
        ranked = MODULE.merge_and_rank(_fixture_rows(), FIXTURE_QUERY)
        self.assertEqual([item["pmid"] for item in ranked], ["A", "B", "C"])
        self.assertTrue(all(item["ranking_method"] == "fusion_v1" for item in ranked))
        self.assertTrue(all("ce_score" not in item for item in ranked))
        # Fusion is still exactly RRF(retrieval rank) + RRF(BM25 rank).
        top = ranked[0]
        expected = 1.0 / (60 + 2) + 1.0 / (60 + 1)
        self.assertAlmostEqual(top["fusion_score"], expected)

    def test_reranker_adds_weighted_third_rank_list(self):
        def stub_reranker(query, documents):
            return [{"A": 5.0, "B": 1.0, "C": 10.0}[doc["pmid"]] for doc in documents]

        ranked = MODULE.merge_and_rank(
            _fixture_rows(), FIXTURE_QUERY, reranker=stub_reranker
        )
        self.assertEqual([item["pmid"] for item in ranked], ["A", "C", "B"])
        self.assertTrue(all(item["ranking_method"] == "fusion_v2_ce" for item in ranked))
        by_id = {item["pmid"]: item for item in ranked}
        self.assertEqual(by_id["C"]["ce_score"], 10.0)

    def test_fusion_weights_are_honored(self):
        def stub_reranker(query, documents):
            return [{"A": 5.0, "B": 1.0, "C": 10.0}[doc["pmid"]] for doc in documents]

        ranked = MODULE.merge_and_rank(
            _fixture_rows(), FIXTURE_QUERY,
            reranker=stub_reranker, fusion_weights=(1.0, 1.0, 10.0),
        )
        self.assertEqual(ranked[0]["pmid"], "C")

    def test_failing_reranker_falls_back_to_fusion_v1(self):
        def broken_reranker(query, documents):
            raise RuntimeError("GPU fell over")

        with self.assertLogs(MODULE.LOGGER, level="ERROR"):
            ranked = MODULE.merge_and_rank(
                _fixture_rows(), FIXTURE_QUERY, reranker=broken_reranker
            )
        self.assertEqual([item["pmid"] for item in ranked], ["A", "B", "C"])
        self.assertTrue(all(item["ranking_method"] == "fusion_v1" for item in ranked))

    def test_reranker_with_wrong_score_count_falls_back(self):
        with self.assertLogs(MODULE.LOGGER, level="ERROR"):
            ranked = MODULE.merge_and_rank(
                _fixture_rows(), FIXTURE_QUERY,
                reranker=lambda query, documents: [1.0],
            )
        self.assertEqual([item["pmid"] for item in ranked], ["A", "B", "C"])

    def test_empty_occurrences_with_reranker(self):
        self.assertEqual(
            MODULE.merge_and_rank([], "query", reranker=lambda q, d: []), []
        )


if __name__ == "__main__":
    unittest.main()
