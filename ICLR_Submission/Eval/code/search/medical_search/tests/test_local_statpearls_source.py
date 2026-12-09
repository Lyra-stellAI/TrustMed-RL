"""``statpearls_local``: the on-disk StatPearls BM25 index as a search source.

Runs against the REAL corpus (see ``local_corpus.resolve_root``) rather than a
tempdir fixture — the point of this source is that the built index answers a
clinical query offline, and a three-document toy index cannot show that. The
whole file shares one process, so ``sources``'s lazy singleton mmaps the index
once (~0.8 s) for every test here. Skips, loudly, when the corpus is absent.
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = str(Path(__file__).resolve().parents[2])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from medical_search import sources as SOURCES

_CORPUS_DIR = SOURCES._local_statpearls_dir()
_HAVE_CORPUS = (_CORPUS_DIR / "docs.arrow").is_file() and (
    _CORPUS_DIR / "bm25s"
).is_dir()


def _no_network(*args, **kwargs):
    raise AssertionError("the local StatPearls source must not touch the network")


@unittest.skipUnless(_HAVE_CORPUS, f"local StatPearls corpus not built at {_CORPUS_DIR}")
class LocalStatPearlsSourceTest(unittest.TestCase):
    def test_returns_results_in_the_remote_source_shape_without_network(self):
        # Every outbound path in this package funnels through urlopen
        # (sources._json_request/_statpearls_description, pubmed._get), so
        # one patch proves the local source never leaves the machine.
        with patch("urllib.request.urlopen", side_effect=_no_network):
            response = SOURCES.search_statpearls_local("appendicitis", limit=5)

        self.assertEqual(response["database"], "StatPearls")
        self.assertEqual(response["query"], "appendicitis")
        self.assertEqual(response["executed_query"], "appendicitis")
        self.assertEqual(response["sort"], "relevance")
        self.assertEqual(response["errors"], [])
        self.assertGreaterEqual(len(response["results"]), 1)
        self.assertLessEqual(len(response["results"]), 5)

        # Same per-item keys as search_statpearls' — the ranker and the
        # MedCPT reranker read these and must not care which backend ran.
        for item in response["results"]:
            self.assertEqual(
                set(item),
                {"source", "id", "url", "title", "content", "date"},
            )
            self.assertEqual(item["source"], "StatPearls")
            self.assertTrue(item["url"].startswith("statpearls-local://"))
            self.assertTrue(item["id"])
            self.assertTrue(item["content"])
        joined = " ".join(item["title"] for item in response["results"]).lower()
        self.assertIn("appendicitis", joined)

    def test_query_is_cleaned_like_the_remote_source(self):
        with patch("urllib.request.urlopen", side_effect=_no_network):
            response = SOURCES.search_statpearls_local(
                "  acute\n appendicitis  ", limit=3
            )
        self.assertEqual(response["query"], "acute appendicitis")
        self.assertGreaterEqual(len(response["results"]), 1)

    def test_is_deterministic(self):
        first = SOURCES.search_statpearls_local("appendicitis", limit=5)
        second = SOURCES.search_statpearls_local("appendicitis", limit=5)
        self.assertEqual(first, second)

    def test_rejects_empty_query_and_nonpositive_limit(self):
        with self.assertRaises(ValueError):
            SOURCES.search_statpearls_local("   ")
        with self.assertRaises(ValueError):
            SOURCES.search_statpearls_local("appendicitis", limit=0)

    def test_registered_in_the_search_registry(self):
        self.assertIs(
            SOURCES.SEARCH_FUNCTIONS["statpearls_local"],
            SOURCES.search_statpearls_local,
        )


class DefaultSourceSwapTest(unittest.TestCase):
    """The env switch, tested without loading any corpus."""

    def test_default_is_unchanged_when_switch_is_unset(self):
        with patch.dict("os.environ", {}, clear=False) as environment:
            environment.pop(SOURCES.LOCAL_STATPEARLS_ENV, None)
            self.assertEqual(
                SOURCES.default_internet_sources(),
                ("pubmed", "statpearls", "wikipedia"),
            )

    def test_switch_swaps_only_statpearls(self):
        for value in ("1", "true", "YES"):
            with self.subTest(value=value), patch.dict(
                "os.environ", {SOURCES.LOCAL_STATPEARLS_ENV: value}
            ):
                self.assertEqual(
                    SOURCES.default_internet_sources(),
                    ("pubmed", "statpearls_local", "wikipedia"),
                )

    def test_switch_off_for_other_values(self):
        with patch.dict("os.environ", {SOURCES.LOCAL_STATPEARLS_ENV: "0"}):
            self.assertEqual(
                SOURCES.default_internet_sources(), SOURCES.DEFAULT_INTERNET_SOURCES
            )

    def test_search_internet_runs_the_local_source_under_the_switch(self):
        called = {}

        def stub(name):
            def run(query, limit, **kwargs):
                called[name] = {"query": query, "limit": limit}
                return {"database": name, "query": query, "results": []}

            return run

        functions = {name: stub(name) for name in SOURCES.SEARCH_FUNCTIONS}
        with patch.dict(
            "os.environ", {SOURCES.LOCAL_STATPEARLS_ENV: "1"}
        ), patch.object(SOURCES, "SEARCH_FUNCTIONS", functions):
            SOURCES.search_internet(
                "chest pain",
                # Both keyed on "statpearls": the swap must inherit the
                # caller's sizing and rewritten query, not fall back.
                limits={"pubmed": 10, "statpearls": 5, "wikipedia": 5},
                source_queries={"statpearls": "acute coronary syndrome"},
            )

        self.assertIn("statpearls_local", called)
        self.assertNotIn("statpearls", called)
        self.assertEqual(called["statpearls_local"]["limit"], 5)
        self.assertEqual(
            called["statpearls_local"]["query"], "acute coronary syndrome"
        )

    def test_explicit_source_names_ignore_the_switch(self):
        called = []

        def stub(query, limit, **kwargs):
            called.append(query)
            return {"database": "x", "query": query, "results": []}

        functions = {name: stub for name in SOURCES.SEARCH_FUNCTIONS}
        with patch.dict(
            "os.environ", {SOURCES.LOCAL_STATPEARLS_ENV: "1"}
        ), patch.object(SOURCES, "SEARCH_FUNCTIONS", functions):
            found = SOURCES.search_internet("chest pain", source_names=("statpearls",))
        self.assertEqual([source["database"] for source in found["sources"]], ["x"])
        self.assertEqual(len(called), 1)


class ServerDefaultSourcesTest(unittest.TestCase):
    """The switch has to survive the CLI, not just the library call.

    ``server.main()`` used to default ``--sources`` to the frozen
    ``DEFAULT_SOURCES`` tuple, so a server launched with
    ``MEDSEARCH_LOCAL_STATPEARLS=1`` and no explicit flag still fanned out to
    live NCBI StatPearls — the switch was a no-op for exactly the launch that
    needs it. These run main() with uvicorn and create_app stubbed, so nothing
    binds a port or loads a corpus."""

    def _sources_main_passes(self, environment):
        from medical_search import server

        seen = {}

        def fake_create_app(fanout_workers, sources):
            seen["sources"] = sources
            return object()

        with patch.dict("os.environ", environment) as env:
            if not environment:
                env.pop(SOURCES.LOCAL_STATPEARLS_ENV, None)
            with patch.object(sys, "argv", ["medical_search.server"]), patch.object(
                server, "create_app", fake_create_app
            ), patch("uvicorn.run"):
                server.main()
        return seen["sources"]

    def test_default_is_the_live_trio_without_the_switch(self):
        self.assertEqual(self._sources_main_passes({}),
                         ("pubmed", "statpearls", "wikipedia"))

    def test_switch_reaches_the_server_default(self):
        self.assertEqual(
            self._sources_main_passes({SOURCES.LOCAL_STATPEARLS_ENV: "1"}),
            ("pubmed", "statpearls_local", "wikipedia"),
        )

    def test_explicit_flag_still_wins(self):
        from medical_search import server

        seen = {}

        def fake_create_app(fanout_workers, sources):
            seen["sources"] = sources
            return object()

        with patch.dict("os.environ", {SOURCES.LOCAL_STATPEARLS_ENV: "1"}), patch.object(
            sys, "argv", ["medical_search.server", "--sources", "pubmed,wikipedia"]
        ), patch.object(server, "create_app", fake_create_app), patch("uvicorn.run"):
            server.main()
        self.assertEqual(seen["sources"], ("pubmed", "wikipedia"))


if __name__ == "__main__":
    unittest.main()
