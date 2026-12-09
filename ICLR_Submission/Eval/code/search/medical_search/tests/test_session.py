import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = str(Path(__file__).resolve().parents[2])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from medical_search import session as MODULE
from medical_search.session import SearchSession, SessionSearchTool


def _found(query="q"):
    return {
        "database": "internet",
        "query": query,
        "sources": [
            {
                "database": "PubMed",
                "executed_query": query,
                "results": [
                    {
                        "pmid": "1",
                        "title": "Relevant paper",
                        "content": "evidence body",
                        "url": "https://pubmed.ncbi.nlm.nih.gov/1/",
                    }
                ],
                "excluded_results": [{"pmid": "99"}],
            }
        ],
        "errors": [],
        "all_failed": False,
    }


class SearchSessionTest(unittest.TestCase):
    def _session(self, **kwargs):
        kwargs.setdefault("reranker", None)
        return SearchSession(**kwargs)

    def test_budget_is_enforced_and_overruns_are_traced(self):
        with patch.object(MODULE, "search_internet", side_effect=lambda q, **k: _found(q)) as fan_out:
            session = self._session(max_searches=3)
            replies = [session.search(f"query {index}") for index in range(4)]

        self.assertEqual(fan_out.call_count, 3)
        self.assertEqual(session.remaining, 0)
        for reply in replies[:3]:
            self.assertIn("[E1 | PubMed 1]", reply)
        self.assertIn("Search budget exhausted (3/3)", replies[3])
        self.assertEqual(len(session.searches), 4)
        self.assertTrue(session.searches[3]["exhausted"])

    def test_information_block_wraps_every_reply(self):
        with patch.object(MODULE, "search_internet", side_effect=lambda q, **k: _found(q)):
            session = self._session(max_searches=1)
            replies = [session.search("query"), session.search("again")]

        for reply in replies:
            self.assertTrue(reply.startswith("<information>\n"))
            self.assertTrue(reply.endswith("\n</information>"))

    def test_scalinginter_schedule_can_shrink_budget(self):
        with patch.object(MODULE, "search_internet", side_effect=lambda q, **k: _found(q)):
            session = self._session(max_searches=1)
            session.search("first")
            reply = session.search("second")

        self.assertIn("exhausted (1/1)", reply)

    def test_exclusions_limits_and_deadline_are_forwarded(self):
        captured = {}

        def fake_search_internet(query, **kwargs):
            captured.update(kwargs)
            return _found(query)

        with patch.object(MODULE, "search_internet", side_effect=fake_search_internet):
            session = self._session(
                exclude_pmcids=["PMC7"], exclude_pmids=["7"], max_searches=3
            )
            session.search("query")

        self.assertEqual(captured["exclude_pmcids"], ("PMC7",))
        self.assertEqual(captured["exclude_pmids"], ("7",))
        self.assertEqual(
            captured["limits"], {"pubmed": 10, "statpearls": 5, "wikipedia": 5}
        )
        self.assertEqual(captured["statpearls_deadline_seconds"], 15.0)
        self.assertEqual(session.searches[0]["excluded_results"], 1)

    def test_evidence_budgets_reach_the_ranker(self):
        captured = {}
        real_rank = MODULE.rank_source_results

        def spy_rank(query, sources, **kwargs):
            captured.update(kwargs)
            return real_rank(query, sources, **kwargs)

        with patch.object(MODULE, "search_internet", side_effect=lambda q, **k: _found(q)), \
             patch.object(MODULE, "rank_source_results", side_effect=spy_rank):
            session = self._session(
                max_documents=2, max_chars_per_document=100, max_total_chars=150
            )
            session.search("query")

        self.assertEqual(captured["max_documents"], 2)
        self.assertEqual(captured["max_chars_per_document"], 100)
        self.assertEqual(captured["max_total_chars"], 150)
        self.assertIsNone(captured["reranker"])

    def test_total_failure_returns_apology_inside_information(self):
        with patch.object(
            MODULE, "search_internet", side_effect=TimeoutError("offline")
        ):
            session = self._session(max_searches=3)
            reply = session.search("query")

        self.assertIn("Search failed (TimeoutError)", reply)
        self.assertTrue(reply.startswith("<information>"))
        self.assertEqual(len(session.errors), 1)
        # A failed attempt still consumes budget: retry loops must not be free.
        self.assertEqual(session.remaining, 2)

    def test_all_sources_failing_is_a_failure(self):
        def all_failed(query, **kwargs):
            return {
                "sources": [], "all_failed": True,
                "errors": [{"source": "pubmed", "error": "boom"}],
            }

        with patch.object(MODULE, "search_internet", side_effect=all_failed):
            session = self._session()
            reply = session.search("query")

        self.assertIn("Search failed (RuntimeError)", reply)

    def test_reset_restores_budget_and_clears_traces(self):
        with patch.object(MODULE, "search_internet", side_effect=lambda q, **k: _found(q)):
            session = self._session(max_searches=1)
            session.search("query")
            session.reset()
            reply = session.search("query")

        self.assertIn("[E1 | PubMed 1]", reply)
        self.assertEqual(len(session.searches), 1)

    def test_rejects_nonpositive_budget(self):
        with self.assertRaisesRegex(ValueError, "max_searches"):
            self._session(max_searches=0)

    def test_duplicate_guard_bounces_near_duplicates_without_burning_budget(self):
        with patch.object(MODULE, "search_internet", side_effect=lambda q, **k: _found(q)) as fan_out:
            session = self._session(max_searches=3, duplicate_query_guard=True)
            session.search("fatigable ptosis diplopia differential diagnosis")
            reply = session.search("differential diagnosis fatigable diplopia ptosis")
            session.search("thymoma chest imaging findings")

        self.assertIn("Query rejected", reply)
        self.assertIn("did not consume", reply)
        self.assertTrue(reply.startswith("<information>"))
        self.assertEqual(fan_out.call_count, 2)      # duplicate never fanned out
        self.assertEqual(session.remaining, 1)       # only two turns consumed
        self.assertEqual(
            session.searches[1]["rejected_duplicate_of"],
            "fatigable ptosis diplopia differential diagnosis",
        )

    def test_duplicate_guard_is_off_by_default(self):
        with patch.object(MODULE, "search_internet", side_effect=lambda q, **k: _found(q)) as fan_out:
            session = self._session(max_searches=3)
            session.search("same query")
            session.search("same query")

        self.assertEqual(fan_out.call_count, 2)
        self.assertEqual(session.remaining, 1)

    def test_duplicate_guard_resets_with_the_session(self):
        with patch.object(MODULE, "search_internet", side_effect=lambda q, **k: _found(q)) as fan_out:
            session = self._session(max_searches=3, duplicate_query_guard=True)
            session.search("same query")
            session.reset()
            session.search("same query")

        self.assertEqual(fan_out.call_count, 2)

    def test_source_selection_is_forwarded(self):
        captured = {}

        def fake_search_internet(query, **kwargs):
            captured.update(kwargs)
            return _found(query)

        with patch.object(MODULE, "search_internet", side_effect=fake_search_internet):
            self._session(
                sources=("pubmed", "bookshelf", "medlineplus", "wikipedia"),
                limits={"pubmed": 10, "bookshelf": 5,
                        "medlineplus": 5, "wikipedia": 5},
            ).search("query")

        self.assertEqual(
            captured["source_names"],
            ("pubmed", "bookshelf", "medlineplus", "wikipedia"),
        )
        self.assertEqual(captured["limits"]["medlineplus"], 5)

    def test_default_source_selection_is_none(self):
        captured = {}

        def fake_search_internet(query, **kwargs):
            captured.update(kwargs)
            return _found(query)

        with patch.object(MODULE, "search_internet", side_effect=fake_search_internet):
            self._session().search("query")

        self.assertIsNone(captured["source_names"])

    def test_guidance_block_lists_previous_queries_and_remaining_budget(self):
        with patch.object(MODULE, "search_internet", side_effect=lambda q, **k: _found(q)):
            session = self._session(max_searches=3, guidance=True)
            first = session.search("fatigable ptosis differential")
            second = session.search("thymoma chest imaging")

        self.assertIn("</information>", first)
        self.assertIn("SEARCH MODE (2 of 3 searches remaining)", first)
        self.assertIn("'fatigable ptosis differential'", first)
        self.assertIn("SEARCH MODE (1 of 3 searches remaining)", second)
        self.assertIn("'thymoma chest imaging'", second)
        self.assertIn("DIFFERENTIATE", first)
        # Guidance sits OUTSIDE the information block: env text either way,
        # but the loss-mask boundary tags stay clean.
        self.assertLess(first.index("</information>"), first.index("SEARCH MODE"))

    def test_rewriter_output_feeds_source_queries(self):
        captured = {}

        def fake_search_internet(query, **kwargs):
            captured.update(kwargs)
            return _found(query)

        def rewriter(query):
            return {"pubmed": "a AND b", "statpearls": "topic",
                    "wikipedia": "topic"}

        with patch.object(MODULE, "search_internet", side_effect=fake_search_internet):
            session = self._session(rewriter=rewriter)
            session.search("what causes a with b?")

        self.assertEqual(captured["source_queries"]["pubmed"], "a AND b")
        self.assertEqual(session.searches[0]["query"], "what causes a with b?")

    def test_failing_rewriter_degrades_to_raw_query(self):
        captured = {}

        def fake_search_internet(query, **kwargs):
            captured.update(kwargs)
            return _found(query)

        def broken(query):
            raise RuntimeError("rewriter exploded")

        with patch.object(MODULE, "search_internet", side_effect=fake_search_internet):
            self._session(rewriter=broken).search("raw question")

        self.assertIsNone(captured["source_queries"])

    def test_guidance_off_by_default(self):
        with patch.object(MODULE, "search_internet", side_effect=lambda q, **k: _found(q)):
            reply = self._session().search("query")

        self.assertNotIn("SEARCH MODE", reply)

    def test_clinical_filter_is_forwarded(self):
        captured = {}

        def fake_search_internet(query, **kwargs):
            captured.update(kwargs)
            return _found(query)

        with patch.object(MODULE, "search_internet", side_effect=fake_search_internet):
            self._session(pubmed_clinical_filter=True).search("query")

        self.assertTrue(captured["pubmed_clinical_filter"])


class SessionSearchToolTest(unittest.TestCase):
    def test_new_exclusions_get_a_fresh_budget(self):
        with patch.object(MODULE, "search_internet", side_effect=lambda q, **k: _found(q)):
            tool = SessionSearchTool(max_searches=1, reranker=None)
            first_case = tool.search("q", exclude_pmcids=["PMC1"])
            exhausted = tool.search("q again", exclude_pmcids=["PMC1"])
            second_case = tool.search("q", exclude_pmcids=["PMC2"])

        self.assertIn("[E1 | PubMed 1]", first_case)
        self.assertIn("exhausted (1/1)", exhausted)
        self.assertIn("[E1 | PubMed 1]", second_case)
        self.assertEqual(len(tool.sessions), 2)

    def test_errors_aggregate_across_sessions(self):
        with patch.object(
            MODULE, "search_internet", side_effect=TimeoutError("offline")
        ):
            tool = SessionSearchTool(max_searches=1, reranker=None)
            tool.search("q", exclude_pmcids=["PMC1"])
            tool.search("q", exclude_pmcids=["PMC2"])

        self.assertEqual(len(tool.errors), 2)


if __name__ == "__main__":
    unittest.main()
