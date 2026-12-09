import sys
import unittest
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[2])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from medical_search import execution as MODULE

MODULE.plan_candidate_queries = lambda topic: {
    "pubmed": f"{topic} diagnosis",
    "statpearls": topic,
    "wikipedia": topic,
}


def plan():
    return {
        "phenotype_query": "finding differential diagnosis",
        "syndrome_queries": [
            {
                "topic": "Syndrome",
                "queries": {
                    "pubmed": "syndrome diagnosis",
                    "statpearls": "Syndrome",
                    "wikipedia": "Syndrome",
                },
            }
        ],
        "candidate_queries": [
            {
                "diagnosis": "Disease",
                "queries": {
                    "pubmed": "disease diagnosis",
                    "statpearls": "Disease",
                    "wikipedia": "Disease",
                },
            }
        ],
    }


class QueryExecutionTest(unittest.TestCase):
    def test_ranks_already_fetched_sources_without_a_planner(self):
        sources = [
            {
                "database": "PubMed",
                "executed_query": "ocular weakness",
                "results": [
                    {
                        "pmid": "1",
                        "title": "Ptosis and diplopia",
                        "content": "fluctuating ocular weakness",
                        "url": "https://pubmed.ncbi.nlm.nih.gov/1/",
                    }
                ],
            },
            {
                "database": "Wikipedia",
                "executed_query": "ocular weakness",
                "results": [
                    {
                        "id": "2",
                        "title": "Unrelated",
                        "content": "cardiac surgery",
                        "url": "https://en.wikipedia.org/wiki/Unrelated",
                    }
                ],
            },
        ]
        result = MODULE.rank_source_results("fluctuating ptosis diplopia", sources)
        self.assertEqual(result["method"], "manual_query_bm25_rrf_v1")
        self.assertEqual(result["evidence"][0]["pmid"], "1")
        self.assertEqual(len(result["selected_evidence"]), 2)

    def test_plan_has_one_broad_and_three_calls_per_topic(self):
        calls = MODULE.planned_searches(plan())
        self.assertEqual(len(calls), 7)
        self.assertEqual(calls[0]["stage"], "phenotype")
        self.assertEqual(calls[0]["source"], "pubmed")

    def test_plan_deduplicates_identical_source_queries(self):
        duplicate = plan()
        duplicate["candidate_queries"][0]["queries"] = dict(
            duplicate["syndrome_queries"][0]["queries"]
        )
        calls = MODULE.planned_searches(duplicate)
        self.assertEqual(len(calls), 4)

    def test_direct_arm_expands_each_raw_topic_to_three_sources(self):
        direct = {
            "clinical_question": "Question",
            "key_findings": ["finding"],
            "search_topics": [
                {"topic": "Disease A", "rationale": "Reason"},
                {"topic": "Syndrome B", "rationale": "Reason"},
            ],
        }
        calls = MODULE.planned_direct_searches(direct)
        self.assertEqual(len(calls), 6)
        self.assertEqual(
            {call["source"] for call in calls},
            {"pubmed", "statpearls", "wikipedia"},
        )
        self.assertEqual(calls[0]["query"], "Disease A diagnosis")

    def test_executes_deduplicates_and_retains_source_error(self):
        def search(source):
            def run(query, limit):
                if source == "wikipedia":
                    raise TimeoutError("slow")
                return {
                    "database": source,
                    "results": [
                        {
                            "id": "1",
                            "title": query,
                            "content": "evidence",
                            "url": f"https://example.org/{source}/same",
                        }
                    ],
                }

            return run

        functions = {name: search(name) for name in ("pubmed", "statpearls", "wikipedia")}
        result = MODULE.execute_query_plan(plan(), limit=2, functions=functions)
        self.assertEqual(result["search_budget"]["planned_calls"], 7)
        self.assertEqual(result["errors"], 2)
        # Repeated topic queries from one source resolve to one URL.
        self.assertEqual(len(result["evidence"]), 2)
        self.assertGreater(len(result["evidence_occurrences"]), len(result["evidence"]))
        self.assertTrue(any(item["database"] == "pubmed" for item in result["evidence"]))

    def test_rejects_nonpositive_result_limit(self):
        with self.assertRaises(ValueError):
            MODULE.execute_query_plan(plan(), limit=0, functions={})

    def test_planned_pubmed_search_preserves_anti_leakage_filters(self):
        calls = []

        def pubmed(query, limit, **kwargs):
            calls.append((query, kwargs))
            return {"database": "PubMed", "results": []}

        empty = lambda query, limit: {"database": "Other", "results": []}
        MODULE.execute_query_plan(
            plan(), limit=2,
            functions={"pubmed": pubmed, "statpearls": empty, "wikipedia": empty},
            exclude_pmcids=["PMC123"], exclude_pmids=["456"],
        )
        self.assertTrue(calls)
        self.assertTrue(all(kwargs["exclude_pmcids"] == ["PMC123"] for _, kwargs in calls))
        self.assertTrue(all(kwargs["exclude_pmids"] == ["456"] for _, kwargs in calls))

    def test_selects_unranked_evidence_with_hard_budgets(self):
        rich_plan = {
            **plan(),
            "clinical_question": "fluctuating ocular weakness",
            "key_findings": ["ptosis", "diplopia"],
        }
        evidence = [
            {
                "database": "PubMed",
                "rank": 1,
                "title": "Ocular weakness and ptosis",
                "content": "diplopia " * 100,
                "url": "p1",
            },
            {
                "database": "PubMed",
                "rank": 2,
                "title": "Other ocular study",
                "content": "weakness",
                "url": "p2",
            },
            {
                "database": "StatPearls",
                "rank": 1,
                "title": "Ptosis",
                "content": "ocular weakness",
                "url": "s1",
            },
            {
                "database": "Wikipedia",
                "rank": 1,
                "title": "Diplopia",
                "content": "ocular finding",
                "url": "w1",
            },
        ]
        selected = MODULE.select_evidence(
            rich_plan,
            evidence,
            max_documents=3,
            max_chars_per_document=20,
            max_total_chars=45,
        )
        self.assertEqual(len(selected), 3)
        self.assertLessEqual(sum(len(item["content"]) for item in selected), 45)
        self.assertTrue(all(len(item["content"]) <= 20 for item in selected))
        rendered = MODULE.format_evidence_prompt(selected)
        self.assertIn("[E1 |", rendered)

    def test_preserves_fused_rank_during_selection(self):
        evidence = [
            {
                "database": "Wikipedia", "rank": 2, "fusion_score": 0.02,
                "title": "Weak", "content": "finding", "url": "w",
            },
            {
                "database": "PubMed", "rank": 1, "fusion_score": 0.03,
                "title": "Strong", "content": "finding", "url": "p",
            },
        ]
        selected = MODULE.select_evidence(plan(), evidence, max_documents=2)
        self.assertEqual([item["rank"] for item in selected], [1, 2])


if __name__ == "__main__":
    unittest.main()
