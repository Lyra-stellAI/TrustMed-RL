import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = str(Path(__file__).resolve().parents[2])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from medical_search import pubmed as PUBMED
from medical_search import sources as SOURCES


def _statpearls_payloads(accessions):
    """esearch + esummary byte payloads for the given chapter accessions."""

    search = {"esearchresult": {"idlist": [str(i) for i in range(len(accessions))]}}
    summary = {"result": {"uids": [str(i) for i in range(len(accessions))]}}
    for index, accession in enumerate(accessions):
        summary["result"][str(index)] = {
            "chapteraccessionid": accession,
            "title": f"Chapter {accession}",
        }
    return [json.dumps(search).encode(), json.dumps(summary).encode()]


class MedicalSourcesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = SOURCES

    def setUp(self):
        # The StatPearls description cache shares pubmed's disk store; point it
        # at a per-test directory so tests never write the real cache file.
        self._cache_dir = tempfile.TemporaryDirectory()
        self._cache_patch = patch.object(
            PUBMED, "CACHE_PATH", Path(self._cache_dir.name) / "pubmed.json"
        )
        self._cache_patch.start()
        self._reset_memory_cache()

    def tearDown(self):
        self._cache_patch.stop()
        self._cache_dir.cleanup()
        self._reset_memory_cache()

    @staticmethod
    def _reset_memory_cache():
        with PUBMED._CACHE_LOCK:
            PUBMED._CACHE["path"] = None
            PUBMED._CACHE["data"] = {}

    def test_wikipedia_preserves_search_rank(self):
        payload = {
            "query": {
                "pages": [
                    {"pageid": 2, "index": 2, "title": "B", "extract": "b"},
                    {"pageid": 1, "index": 1, "title": "A", "extract": "a"},
                ]
            }
        }
        with patch.object(self.module, "_json_request", return_value=payload):
            result = self.module.search_wikipedia("  test   query ", limit=2)
        self.assertEqual(result["query"], "test query")
        self.assertEqual([item["title"] for item in result["results"]], ["A", "B"])

    def test_wikipedia_can_be_disabled_for_large_evaluations(self):
        with patch.dict("os.environ", {"DISABLE_WIKIPEDIA": "1"}), patch.object(
            self.module, "_json_request"
        ) as request:
            result = self.module.search_wikipedia("test query", limit=2)
        self.assertEqual(result["results"], [])
        self.assertIn("disabled", result["skipped"])
        request.assert_not_called()

    def test_statpearls_deduplicates_objects_to_chapters(self):
        search = {"esearchresult": {"idlist": ["10", "11"]}}
        summary = {
            "result": {
                "uids": ["10", "11"],
                "10": {
                    "chapteraccessionid": "NBK1",
                    "title": "Table",
                    "bookinfo": (
                        "<Info><Parent type='chapter'><Title>Chapter A</Title>"
                        "</Parent></Info>"
                    ),
                    "pubdate": "2026",
                },
                "11": {"chapteraccessionid": "NBK1", "title": "Duplicate"},
            }
        }
        with patch.object(
            self.module,
            "_get",
            side_effect=[json.dumps(search).encode(), json.dumps(summary).encode()],
        ), patch.object(
            self.module, "_statpearls_description", return_value="Evidence"
        ):
            result = self.module.search_statpearls("query", limit=2)
        self.assertEqual(len(result["results"]), 1)
        self.assertEqual(result["results"][0]["title"], "Chapter A")
        self.assertEqual(result["results"][0]["content"], "Evidence")

    def test_statpearls_excludes_chapter_when_description_times_out(self):
        search = {"esearchresult": {"idlist": ["10"]}}
        summary = {
            "result": {
                "uids": ["10"],
                "10": {"chapteraccessionid": "NBK1", "title": "Chapter A"},
            }
        }
        with patch.object(
            self.module,
            "_get",
            side_effect=[json.dumps(search).encode(), json.dumps(summary).encode()],
        ), patch.object(
            self.module,
            "_statpearls_description",
            side_effect=TimeoutError("TLS handshake timed out"),
        ):
            result = self.module.search_statpearls("query", limit=1)

        self.assertEqual(result["results"], [])
        self.assertEqual(result["errors"][0]["id"], "NBK1")
        self.assertIn("TimeoutError", result["errors"][0]["error"])

    def test_statpearls_fetches_descriptions_concurrently(self):
        def slow_description(accession, deadline=None):
            time.sleep(0.2)
            return f"About {accession}"

        with patch.object(
            self.module, "_get",
            side_effect=_statpearls_payloads(["NBK1", "NBK2", "NBK3"]),
        ), patch.object(
            self.module, "_statpearls_description", side_effect=slow_description
        ), patch.object(self.module, "_description_cache_get", return_value=None), \
             patch.object(self.module, "_description_cache_put"):
            started = time.monotonic()
            result = self.module.search_statpearls("query", limit=3)
            elapsed = time.monotonic() - started

        self.assertEqual(len(result["results"]), 3)
        # Serial fetching would need >= 0.6s; three workers need ~0.2s.
        self.assertLess(elapsed, 0.5)
        self.assertEqual(
            [item["id"] for item in result["results"]], ["NBK1", "NBK2", "NBK3"]
        )

    def test_statpearls_descriptions_are_cached_across_calls(self):
        calls = []

        def description(accession, deadline=None):
            calls.append(accession)
            return "Evidence"

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(PUBMED, "CACHE_PATH", Path(directory) / "pubmed.json"), \
                 patch.object(
                     self.module, "_get",
                     side_effect=_statpearls_payloads(["NBK9"])
                     + _statpearls_payloads(["NBK9"]),
                 ), patch.object(
                     self.module, "_statpearls_description", side_effect=description
                 ):
                first = self.module.search_statpearls("query", limit=1)
                second = self.module.search_statpearls("query", limit=1)

        self.assertEqual(calls, ["NBK9"])
        self.assertEqual(first["results"][0]["content"], "Evidence")
        self.assertEqual(second["results"][0]["content"], "Evidence")

    def test_statpearls_deadline_parameter_is_forwarded(self):
        seen = {}

        def description(accession, deadline=None):
            seen["deadline"] = deadline
            return "Evidence"

        with patch.object(
            self.module, "_get", side_effect=_statpearls_payloads(["NBK1"])
        ), patch.object(
            self.module, "_statpearls_description", side_effect=description
        ), patch.object(self.module, "_description_cache_get", return_value=None), \
             patch.object(self.module, "_description_cache_put"):
            with patch.object(self.module.time, "monotonic", return_value=1000.0):
                self.module.search_statpearls("query", limit=1, deadline_seconds=15)

        self.assertEqual(seen["deadline"], 1015.0)

    def test_internet_search_accepts_per_source_limits(self):
        calls = []

        def fake(name):
            def search(query, limit):
                calls.append((name, limit))
                return {"database": name, "results": []}

            return search

        functions = {
            name: fake(name) for name in ("pubmed", "statpearls", "wikipedia")
        }
        with patch.object(self.module, "SEARCH_FUNCTIONS", functions):
            self.module.search_internet(
                "query", limit=15,
                limits={"pubmed": 10, "statpearls": 5, "wikipedia": 5},
            )

        self.assertEqual(
            calls, [("pubmed", 10), ("statpearls", 5), ("wikipedia", 5)]
        )

    def test_internet_search_rejects_unknown_limit_source(self):
        with self.assertRaisesRegex(ValueError, "unknown search source"):
            self.module.search_internet("query", limits={"google": 3})

    def test_internet_search_forwards_clinical_filter_to_pubmed_only(self):
        calls = []

        def pubmed(query, limit, **kwargs):
            calls.append(("pubmed", kwargs))
            return {"database": "PubMed", "results": []}

        def other(name):
            def search(query, limit):
                calls.append((name, {}))
                return {"database": name, "results": []}
            return search

        functions = {
            "pubmed": pubmed,
            "statpearls": other("statpearls"),
            "wikipedia": other("wikipedia"),
        }
        with patch.object(self.module, "SEARCH_FUNCTIONS", functions):
            self.module.search_internet(
                "query", limit=1, pubmed_clinical_filter=True
            )

        self.assertEqual(calls[0], ("pubmed", {"clinical_filter": True}))

    def test_search_pubmed_clinical_filter_reaches_the_client(self):
        captured = {}

        class FakePubMed:
            def __init__(self, n_abstracts, clinical_filter):
                captured["clinical_filter"] = clinical_filter

            def search(self, query, exclude_pmcids=(), exclude_pmids=()):
                return {"database": "PubMed", "results": []}

        with patch.object(self.module, "PubMed", FakePubMed):
            self.module.search_pubmed("query", 3, clinical_filter=True)

        self.assertTrue(captured["clinical_filter"])

    def test_bookshelf_searches_all_books_unfiltered(self):
        with patch.object(
            self.module, "_get", side_effect=_statpearls_payloads(["NBK7"])
        ) as get, patch.object(
            self.module, "_statpearls_description", return_value="Chapter text"
        ):
            result = self.module.search_bookshelf("appendicitis", limit=1)

        self.assertEqual(result["database"], "Bookshelf")
        self.assertEqual(result["executed_query"], "appendicitis")
        self.assertNotIn("statpearls[book]", get.call_args_list[0].kwargs["term"])
        self.assertEqual(result["results"][0]["source"], "Bookshelf")
        self.assertEqual(result["results"][0]["content"], "Chapter text")

    def test_statpearls_still_filters_to_its_book(self):
        with patch.object(
            self.module, "_get", side_effect=_statpearls_payloads(["NBK7"])
        ) as get, patch.object(
            self.module, "_statpearls_description", return_value="x"
        ):
            result = self.module.search_statpearls("appendicitis", limit=1)

        self.assertIn("statpearls[book]", get.call_args_list[0].kwargs["term"])
        self.assertEqual(result["database"], "StatPearls")

    _MEDLINEPLUS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<nlmSearchResult><count>1</count><list>
  <document rank="0" url="https://medlineplus.gov/myastheniagravis.html">
    <content name="title">&lt;span class="qt0"&gt;Myasthenia&lt;/span&gt; Gravis</content>
    <content name="organizationName">National Library of Medicine</content>
    <content name="FullSummary">What is &lt;span class="qt0"&gt;myasthenia&lt;/span&gt; gravis?&lt;p&gt;A chronic disease causing muscle weakness.&lt;/p&gt;</content>
  </document>
</list></nlmSearchResult>"""

    def test_medlineplus_parses_and_strips_highlight_markup(self):
        import xml.etree.ElementTree as ET

        with patch.object(
            self.module, "_xml_request",
            return_value=ET.fromstring(self._MEDLINEPLUS_XML),
        ), patch.object(self.module._MEDLINEPLUS_LIMITER, "wait"):
            result = self.module.search_medlineplus("myasthenia gravis", limit=3)

        item = result["results"][0]
        self.assertEqual(result["database"], "MedlinePlus")
        self.assertEqual(item["title"], "Myasthenia Gravis")
        self.assertEqual(item["url"], "https://medlineplus.gov/myastheniagravis.html")
        self.assertIn("chronic disease causing muscle weakness", item["content"])
        self.assertNotIn("span", item["content"])

    def test_medlineplus_caches_responses(self):
        import xml.etree.ElementTree as ET

        with patch.object(
            self.module, "_xml_request",
            return_value=ET.fromstring(self._MEDLINEPLUS_XML),
        ) as request, patch.object(self.module._MEDLINEPLUS_LIMITER, "wait"):
            first = self.module.search_medlineplus("Myasthenia Gravis", limit=3)
            second = self.module.search_medlineplus("myasthenia gravis", limit=3)

        self.assertEqual(request.call_count, 1)
        self.assertEqual(first["results"], second["results"])

    def test_wikipedia_whole_response_is_cached(self):
        payload = {
            "query": {"pages": [
                {"pageid": 1, "index": 1, "title": "A", "extract": "a"},
            ]}
        }
        with patch.object(self.module, "_json_request", return_value=payload) as req:
            first = self.module.search_wikipedia("test query", limit=2)
            second = self.module.search_wikipedia("Test  Query", limit=2)

        self.assertEqual(req.call_count, 1)
        self.assertEqual(first["results"], second["results"])

    def test_concurrent_identical_source_calls_fetch_once(self):
        import threading
        import time as _time

        calls = []

        def slow_fetch(*args, **kwargs):
            calls.append(1)
            _time.sleep(0.05)
            return {
                "query": {"pages": [
                    {"pageid": 1, "index": 1, "title": "A", "extract": "a"},
                ]}
            }

        results = []
        with patch.object(self.module, "_json_request", side_effect=slow_fetch):
            threads = [
                threading.Thread(
                    target=lambda: results.append(
                        self.module.search_wikipedia("same query", limit=2)
                    )
                )
                for _ in range(8)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

        self.assertEqual(len(calls), 1)
        # GiGPO determinism: all eight rollouts observe the same evidence.
        self.assertEqual(len({json.dumps(r, sort_keys=True) for r in results}), 1)

    def test_degraded_statpearls_response_is_not_cached(self):
        attempts = iter([TimeoutError("page timed out"), "Recovered text"])

        def description(accession, deadline=None):
            outcome = next(attempts)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        with patch.object(
            self.module, "_get",
            side_effect=_statpearls_payloads(["NBK1"]) + _statpearls_payloads(["NBK1"]),
        ), patch.object(
            self.module, "_statpearls_description", side_effect=description
        ):
            degraded = self.module.search_statpearls("query", limit=1)
            recovered = self.module.search_statpearls("query", limit=1)

        self.assertTrue(degraded["errors"])
        self.assertEqual(recovered["results"][0]["content"], "Recovered text")

    def test_internet_search_selects_sources_by_name(self):
        calls = []

        def fake(name):
            def search(query, limit):
                calls.append(name)
                return {"database": name, "results": []}

            return search

        functions = {
            name: fake(name)
            for name in ("pubmed", "statpearls", "bookshelf",
                         "medlineplus", "wikipedia")
        }
        with patch.object(self.module, "SEARCH_FUNCTIONS", functions):
            self.module.search_internet(
                "query", limit=1,
                source_names=("pubmed", "bookshelf", "medlineplus", "wikipedia"),
            )
            default_calls_start = len(calls)
            self.module.search_internet("query", limit=1)

        self.assertEqual(
            calls[:default_calls_start],
            ["pubmed", "bookshelf", "medlineplus", "wikipedia"],
        )
        self.assertEqual(
            calls[default_calls_start:], ["pubmed", "statpearls", "wikipedia"]
        )

    def test_internet_search_rejects_unknown_source_name(self):
        with self.assertRaisesRegex(ValueError, "unknown search source"):
            self.module.search_internet("query", source_names=("pubmed", "google"))

    def test_rejects_empty_queries_and_bad_limits(self):
        for function in (
            self.module.search_pubmed,
            self.module.search_statpearls,
            self.module.search_wikipedia,
        ):
            with self.assertRaises(ValueError):
                function(" ")
            with self.assertRaises(ValueError):
                function("query", 0)

    def test_textbook_search_fails_explicitly_without_corpus(self):
        with self.assertRaisesRegex(NotImplementedError, "licensed corpus"):
            self.module.search_textbooks("myasthenia gravis")

    def test_internet_search_keeps_source_specific_query_plan(self):
        calls = []

        def fake(name):
            def search(query, limit):
                calls.append((name, query, limit))
                return {"database": name, "results": []}

            return search

        functions = {
            name: fake(name) for name in ("pubmed", "statpearls", "wikipedia")
        }
        with patch.object(self.module, "SEARCH_FUNCTIONS", functions):
            result = self.module.search_internet(
                "fatigable weakness ptosis",
                limit=2,
                source_queries={
                    "pubmed": "myasthenia gravis diagnosis",
                    "statpearls": "myasthenia gravis",
                    "wikipedia": "myasthenia gravis",
                },
            )

        self.assertEqual(result["query"], "fatigable weakness ptosis")
        self.assertEqual(result["query_plan"]["statpearls"], "myasthenia gravis")
        self.assertEqual(
            calls,
            [
                ("pubmed", "myasthenia gravis diagnosis", 2),
                ("statpearls", "myasthenia gravis", 2),
                ("wikipedia", "myasthenia gravis", 2),
            ],
        )

    def test_local_twins_inherit_their_live_source_query_and_limit(self):
        # Both the v6 rewriter's plan and DEFAULT_SOURCE_LIMITS are keyed on
        # the LIVE names; a local-first training fan-out has to inherit both
        # (the statpearls_local precedent, generalized) instead of dropping
        # back to the raw query and the caller's blanket limit.
        from medical_search.rewrite import rule_rewrite
        from medical_search.session import DEFAULT_SOURCE_LIMITS

        calls = {}

        def fake(name):
            def search(query, limit):
                calls[name] = (query, limit)
                return {"database": name, "results": []}

            return search

        question = "fatigable ptosis and diplopia in an adult"
        plan = rule_rewrite(question)
        functions = {
            name: fake(name)
            for name in (
                "pubmed", "statpearls", "wikipedia",
                "pubmed_local", "statpearls_local", "wikipedia_local",
                "textbooks_local",
            )
        }
        with patch.object(self.module, "SEARCH_FUNCTIONS", functions):
            self.module.search_internet(
                question,
                limit=15,
                source_queries=plan,
                limits=dict(DEFAULT_SOURCE_LIMITS),
                source_names=(
                    "pubmed_local", "statpearls_local", "wikipedia_local",
                    "textbooks_local",
                ),
            )

        self.assertEqual(calls["pubmed_local"], (plan["pubmed"], 10))
        self.assertEqual(calls["statpearls_local"], (plan["statpearls"], 5))
        self.assertEqual(calls["wikipedia_local"], (plan["wikipedia"], 5))
        # textbooks_local has no live twin: raw query, caller's blanket limit
        # (the search server sizes it via its own LOCAL_SOURCE_LIMITS).
        self.assertEqual(calls["textbooks_local"], (question, 15))

    def test_internet_search_rejects_unknown_source_override(self):
        with self.assertRaisesRegex(ValueError, "unknown search source"):
            self.module.search_internet("query", source_queries={"google": "x"})

    def test_internet_search_passes_case_ids_only_to_pubmed(self):
        calls = []

        def pubmed(query, limit, **kwargs):
            calls.append(("pubmed", kwargs))
            return {"database": "PubMed", "results": []}

        def other(name):
            def search(query, limit):
                calls.append((name, {}))
                return {"database": name, "results": []}
            return search

        functions = {
            "pubmed": pubmed,
            "statpearls": other("statpearls"),
            "wikipedia": other("wikipedia"),
        }
        with patch.object(self.module, "SEARCH_FUNCTIONS", functions):
            self.module.search_internet(
                "query", limit=1,
                exclude_pmcids=["PMC1"], exclude_pmids=["123"],
            )

        self.assertEqual(
            calls[0],
            ("pubmed", {"exclude_pmcids": ["PMC1"], "exclude_pmids": ["123"]}),
        )

    def test_internet_search_passes_case_ids_to_pubmed_local_too(self):
        # Task 6: exclude_pmcids/exclude_pmids must reach "pubmed_local" the
        # same way they reach "pubmed" (local_corpus.source.make_local_search
        # accepts the same kwargs) -- but clinical_filter must NOT, since the
        # local search_fn signature has no such parameter (see sources.py's
        # search_internet comment on the TypeError trap this guards against).
        calls = []

        def pubmed_local(query, limit, **kwargs):
            calls.append(("pubmed_local", kwargs))
            return {"database": "PubMed", "results": []}

        def other(name):
            def search(query, limit, **kwargs):
                calls.append((name, kwargs))
                return {"database": name, "results": []}
            return search

        functions = {
            "pubmed_local": pubmed_local,
            "statpearls": other("statpearls"),
            "wikipedia": other("wikipedia"),
        }
        with patch.object(self.module, "SEARCH_FUNCTIONS", functions):
            self.module.search_internet(
                "query", limit=1,
                source_names=("pubmed_local", "statpearls", "wikipedia"),
                exclude_pmcids=["PMC1"], exclude_pmids=["123"],
                pubmed_clinical_filter=True,
            )

        self.assertEqual(
            calls[0],
            ("pubmed_local", {"exclude_pmcids": ["PMC1"], "exclude_pmids": ["123"]}),
        )

    def test_internet_search_reports_when_all_sources_fail(self):
        def fail(query, limit):
            raise TimeoutError("offline")

        functions = {name: fail for name in ("pubmed", "statpearls", "wikipedia")}
        with patch.object(self.module, "SEARCH_FUNCTIONS", functions):
            result = self.module.search_internet("query", limit=1)

        self.assertTrue(result["all_failed"])
        self.assertEqual(len(result["errors"]), 3)
        self.assertTrue(all(not source["results"] for source in result["sources"]))

    def test_formats_evidence_with_source_identifier_and_url(self):
        search = {
            "sources": [
                {
                    "database": "PubMed",
                    "results": [
                        {
                            "pmid": "123",
                            "title": "Clinical review",
                            "content": "Evidence text",
                            "url": "https://pubmed.ncbi.nlm.nih.gov/123/",
                        }
                    ],
                },
                {
                    "database": "StatPearls",
                    "results": [
                        {
                            "id": "NBK1",
                            "title": "Disease",
                            "content": "Chapter evidence",
                            "url": "https://www.ncbi.nlm.nih.gov/books/NBK1/",
                        }
                    ],
                },
            ]
        }
        evidence = self.module.format_internet_evidence(search)
        self.assertIn("[PubMed 123] Clinical review", evidence)
        self.assertIn("[StatPearls NBK1] Disease", evidence)
        self.assertIn("URL: https://www.ncbi.nlm.nih.gov/books/NBK1/", evidence)

    def test_plans_short_topic_queries_and_diagnostic_pubmed_query(self):
        plan = self.module.plan_candidate_queries("  myasthenia   gravis ")
        self.assertEqual(plan["pubmed"], "myasthenia gravis diagnosis")
        self.assertEqual(plan["statpearls"], "myasthenia gravis")
        self.assertEqual(plan["wikipedia"], "myasthenia gravis")

        already_diagnostic = self.module.plan_candidate_queries(
            "ocular weakness differential diagnosis"
        )
        self.assertEqual(
            already_diagnostic["pubmed"], "ocular weakness differential diagnosis"
        )


if __name__ == "__main__":
    unittest.main()
