import importlib.util
import http.client
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch


MODULE_PATH = Path(__file__).resolve().parents[1] / "pubmed.py"


class PubMedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("pubmed_under_test", MODULE_PATH)
        cls.module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.module
        spec.loader.exec_module(cls.module)

    def test_search_keeps_query_and_structured_citation(self):
        article = {
            "source": "PubMed",
            "pmid": "123",
            "pmcid": "PMC123",
            "url": "https://pubmed.ncbi.nlm.nih.gov/123/",
            "title": "Example",
            "abstract": "Evidence",
            "journal": "Journal",
            "year": "2025",
        }
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "pubmed.json"
            with patch.object(self.module, "CACHE_PATH", cache), patch.object(
                self.module, "_articles_relaxed",
                side_effect=lambda q, n: ([article], q, [q]),
            ) as fetch:
                client = self.module.PubMed(n_abstracts=2)
                result = client.search("  myasthenia   gravis  ")
                again = client.search("myasthenia gravis")

        self.assertEqual(result["query"], "myasthenia gravis")
        self.assertIn("diagnosis, differential[MeSH:noexp]", result["executed_query"])
        self.assertEqual(result["results"][0]["pmid"], "123")
        self.assertEqual(again, result)
        self.assertEqual(fetch.call_count, 1)
        self.assertEqual(fetch.call_args.args[1], 4)
        self.assertEqual((client.misses, client.hits), (1, 1))

    def test_search_filters_source_article_after_shared_cache(self):
        articles = [
            {"pmid": "1", "pmcid": "PMC1", "title": "Leaked", "abstract": "answer"},
            {"pmid": "2", "pmcid": "PMC2", "title": "Safe", "abstract": "evidence"},
            {"pmid": "3", "pmcid": "", "title": "Also safe", "abstract": "evidence"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(self.module, "CACHE_PATH", Path(directory) / "cache.json"), \
                 patch.object(self.module, "_articles_relaxed",
                              side_effect=lambda q, n: (articles, q, [q])):
                client = self.module.PubMed(n_abstracts=2, clinical_filter=False)
                filtered = client.search("query", exclude_pmcids=["1"])
                unfiltered = client.search("query")

        self.assertEqual([item["pmid"] for item in filtered["results"]], ["2", "3"])
        self.assertEqual([item["pmid"] for item in filtered["excluded_results"]], ["1"])
        self.assertEqual([item["pmid"] for item in unfiltered["results"]], ["1", "2"])
        self.assertEqual(client.misses, 1)
        self.assertEqual(client.hits, 1)

    def test_articles_extracts_pmcid(self):
        search = b'{"esearchresult":{"idlist":["123"]}}'
        fetch = b"""<PubmedArticleSet><PubmedArticle>
          <MedlineCitation><PMID>123</PMID><Article><ArticleTitle>Case</ArticleTitle>
          <Abstract><AbstractText>Evidence</AbstractText></Abstract>
          <Journal><Title>Journal</Title></Journal></Article></MedlineCitation>
          <PubmedData><ArticleIdList>
            <ArticleId IdType="pubmed">123</ArticleId>
            <ArticleId IdType="pmc">PMC999</ArticleId>
          </ArticleIdList></PubmedData>
        </PubmedArticle></PubmedArticleSet>"""
        with patch.object(self.module, "_get", side_effect=[search, fetch]):
            result = self.module._articles("query", 1)

        self.assertEqual(result[0]["pmcid"], "PMC999")

    def test_abstracts_is_compatibility_view(self):
        client = object.__new__(self.module.PubMed)
        client.search = lambda query: {
            "results": [{"title": "Title", "abstract": "Body"}]
        }
        self.assertEqual(client.abstracts("x"), ["Title — Body"])

    def test_rejects_empty_query(self):
        client = object.__new__(self.module.PubMed)
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            client.search("   ")

    def test_rate_limiter_spaces_concurrent_reservations(self):
        limiter = self.module._RateLimiter()
        with patch.object(self.module.time, "monotonic", return_value=100.0), \
             patch.object(self.module.time, "sleep") as sleep:
            limiter.wait(2.0)
            limiter.wait(2.0)

        sleep.assert_called_once_with(0.5)

    def test_retry_delay_caps_at_sixty_seconds_and_honors_retry_after(self):
        with patch.object(self.module.random, "uniform", return_value=0.0):
            self.assertEqual(self.module._retry_delay(10), 60.0)
            self.assertEqual(self.module._retry_delay(2), 4.0)
        self.assertEqual(self.module._retry_delay(0, "7"), 7.0)

    def test_normalize_query_collapses_case_but_preserves_boolean_operators(self):
        normalize = self.module._normalize_query
        self.assertEqual(normalize("  Myasthenia   Gravis ."), "myasthenia gravis")
        self.assertEqual(normalize("Cancer AND MRI"), "cancer AND mri")
        self.assertNotEqual(normalize("cancer and mri"), normalize("cancer AND mri"))

    def test_equivalent_queries_share_one_cache_row(self):
        article = {"pmid": "9", "pmcid": "", "title": "T", "abstract": "A"}
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(self.module, "CACHE_PATH", Path(directory) / "pubmed.json"), \
                 patch.object(self.module, "_articles_relaxed",
                              side_effect=lambda q, n: ([article], q, [q])) as fetch:
                client = self.module.PubMed(n_abstracts=1, clinical_filter=False)
                client.search("Myasthenia  Gravis .")
                client.search("myasthenia gravis")

        self.assertEqual(fetch.call_count, 1)
        self.assertEqual((client.misses, client.hits), (1, 1))

    def test_single_flight_dedupes_concurrent_identical_queries(self):
        calls = []

        def slow_articles(query, n):
            calls.append(query)
            time.sleep(0.05)
            return ([{"pmid": "1", "pmcid": "", "title": "T", "abstract": "A"}],
                    query, [query])

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(self.module, "CACHE_PATH", Path(directory) / "pubmed.json"), \
                 patch.object(self.module, "_articles_relaxed", side_effect=slow_articles):
                client = self.module.PubMed(n_abstracts=1, clinical_filter=False)
                threads = [
                    threading.Thread(target=client.search, args=("same query",))
                    for _ in range(4)
                ]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join()

        self.assertEqual(len(calls), 1)

    def test_cache_persists_as_appended_jsonl_lines(self):
        article = {"pmid": "5", "pmcid": "", "title": "T", "abstract": "A"}
        with tempfile.TemporaryDirectory() as directory:
            cache_json = Path(directory) / "pubmed.json"
            with patch.object(self.module, "CACHE_PATH", cache_json):
                with patch.object(
                    self.module, "_articles_relaxed",
                    side_effect=lambda q, n: ([article], q, [q]),
                ):
                    self.module.PubMed(n_abstracts=1, clinical_filter=False).search("q1")

                jsonl = cache_json.with_name("pubmed_cache.jsonl")
                self.assertTrue(jsonl.exists())
                self.assertEqual(len(jsonl.read_text(encoding="utf-8").splitlines()), 1)

                # A fresh in-memory cache must be able to serve from disk alone.
                with self.module._CACHE_LOCK:
                    self.module._CACHE["path"] = None
                    self.module._CACHE["data"] = {}
                with patch.object(
                    self.module, "_articles_relaxed",
                    side_effect=AssertionError("disk cache should have answered"),
                ):
                    result = self.module.PubMed(
                        n_abstracts=1, clinical_filter=False
                    ).search("q1")

        self.assertEqual(result["results"][0]["pmid"], "5")

    def test_load_compacts_duplicate_heavy_jsonl(self):
        with tempfile.TemporaryDirectory() as directory:
            cache_json = Path(directory) / "pubmed.json"
            jsonl = cache_json.with_name("pubmed_cache.jsonl")
            lines = []
            for index in range(60):
                lines.append(json.dumps({"k": f"key{index}", "v": [index]}))
            for index in range(45):
                lines.append(json.dumps({"k": f"key{index}", "v": ["stale-dupe"]}))
            jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")

            with patch.object(self.module, "CACHE_PATH", cache_json):
                with self.module._CACHE_LOCK:
                    self.module._CACHE["path"] = None
                    self.module._CACHE["data"] = {}
                    data = self.module._load_cache_locked()
            compacted_lines = len(jsonl.read_text(encoding="utf-8").splitlines())

        self.assertEqual(len(data), 60)
        self.assertEqual(data["key3"], [3])  # first write wins
        self.assertEqual(compacted_lines, 60)

    def test_metrics_exposes_request_and_cache_counters(self):
        article = {"pmid": "7", "pmcid": "", "title": "T", "abstract": "A"}
        before = dict(self.module.metrics())
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(self.module, "CACHE_PATH", Path(directory) / "pubmed.json"), \
                 patch.object(self.module, "_articles_relaxed",
                              side_effect=lambda q, n: ([article], q, [q])):
                client = self.module.PubMed(n_abstracts=1, clinical_filter=False)
                client.search("metric query")
                client.search("metric query")

        after = self.module.metrics()
        self.assertEqual(after["cache_misses"] - before.get("cache_misses", 0), 1)
        self.assertEqual(after["cache_hits"] - before.get("cache_hits", 0), 1)
        self.assertIn("requests", after)

    def test_relaxation_ladder_drops_last_boolean_group_first(self):
        ladder = self.module.relaxation_ladder(
            '("necrotizing dermatitis" OR "skin necrosis") AND tacrolimus '
            "AND histopathology"
        )
        self.assertEqual(
            ladder,
            [
                '("necrotizing dermatitis" OR "skin necrosis") AND tacrolimus',
                '("necrotizing dermatitis" OR "skin necrosis")',
            ],
        )

    def test_relaxation_ladder_truncates_unstructured_queries(self):
        ladder = self.module.relaxation_ladder(
            "tacrolimus-induced necrotizing dermatitis of the skin with "
            "clinical features and histopathology findings review"
        )
        # Function words drop; then the first 8 and first 5 content terms.
        self.assertEqual(
            ladder[0],
            "tacrolimus-induced necrotizing dermatitis skin clinical "
            "features histopathology findings",
        )
        self.assertEqual(
            ladder[1],
            "tacrolimus-induced necrotizing dermatitis skin clinical",
        )

    def test_relaxation_ladder_short_query_gets_a_three_term_fallback(self):
        self.assertEqual(
            self.module.relaxation_ladder("fatigable ptosis diplopia weakness"),
            ["fatigable ptosis diplopia"],
        )

    def test_articles_relaxed_walks_ladder_until_hits(self):
        counts = iter([0, 0, 7])
        with patch.object(self.module, "_esearch_count",
                          side_effect=lambda q: next(counts)), \
             patch.object(self.module, "_articles",
                          return_value=[{"pmid": "1"}]) as fetch:
            articles, executed, attempted = self.module._articles_relaxed(
                "alpha AND beta AND gamma", 6
            )

        self.assertEqual(articles, [{"pmid": "1"}])
        self.assertEqual(executed, "alpha")
        self.assertEqual(attempted, ["alpha AND beta AND gamma",
                                     "alpha AND beta", "alpha"])
        fetch.assert_called_once_with("alpha", 6)

    def test_articles_relaxed_returns_empty_when_every_variant_misses(self):
        with patch.object(self.module, "_esearch_count", return_value=0), \
             patch.object(self.module, "_articles") as fetch:
            articles, executed, attempted = self.module._articles_relaxed(
                "alpha AND beta", 6
            )

        self.assertEqual(articles, [])
        self.assertEqual(executed, "alpha AND beta")
        self.assertEqual(attempted, ["alpha AND beta", "alpha"])
        fetch.assert_not_called()

    def test_search_reports_relaxation_trace(self):
        article = {"pmid": "3", "pmcid": "", "title": "T", "abstract": "A"}
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(self.module, "CACHE_PATH",
                              Path(directory) / "pubmed.json"), \
                 patch.object(
                     self.module, "_articles_relaxed",
                     side_effect=lambda q, n: ([article], "alpha", [q, "alpha"]),
                 ):
                result = self.module.PubMed(
                    n_abstracts=1, clinical_filter=False
                ).search("alpha AND beta")

        self.assertEqual(result["requested_query"], "alpha AND beta")
        self.assertEqual(result["executed_query"], "alpha")
        self.assertEqual(result["relaxation_attempts"],
                         ["alpha AND beta", "alpha"])

    def test_get_retries_remote_disconnect(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = b"ok"
        with patch.object(self.module._EUTILS_LIMITER, "wait"), \
             patch.object(self.module, "_retry_delay", return_value=0), \
             patch.object(self.module.time, "sleep"), \
             patch.object(
                 self.module.urllib.request,
                 "urlopen",
                 side_effect=[http.client.RemoteDisconnected("closed"), response],
             ) as request:
            result = self.module._get("esearch", db="pubmed", term="test")

        self.assertEqual(result, b"ok")
        self.assertEqual(request.call_count, 2)


if __name__ == "__main__":
    unittest.main()
