import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = str(Path(__file__).resolve().parents[2])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

try:
    from fastapi.testclient import TestClient
except ImportError:  # pragma: no cover - optional extra absent
    TestClient = None


@unittest.skipIf(TestClient is None, "fastapi not installed (optional extra)")
class RetrieveServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from medical_search import server as MODULE

        cls.module = MODULE

    def _client(self, session_factory, sources=None, extra_patchers=()):
        # Patches must stay active for the requests themselves, not only for
        # create_app: retrieve_one resolves SearchSession at call time.
        patchers = [
            patch.object(self.module, "get_reranker", return_value=None),
            patch.object(self.module, "_warn_if_second_client"),
            patch.object(self.module, "SearchSession", session_factory),
            *extra_patchers,
        ]
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)
        return TestClient(self.module.create_app(fanout_workers=2, sources=sources))

    @staticmethod
    def _fake_session(constructed):
        class FakeSession:
            def __init__(self, **kwargs):
                constructed.append(kwargs)
                self.searches = []

            def search(self, query):
                if query == "boom":
                    raise RuntimeError("worker exploded")
                self.searches.append(
                    {
                        "turn": 1,
                        "query": query,
                        "evidence": [{"pmid": "1", "title": f"doc for {query}"}],
                        "excluded_results": 1,
                        "source_errors": [],
                    }
                )
                return f"<information>\n[E1 | PubMed 1] doc for {query}\n</information>"

        return FakeSession

    def test_batch_returns_one_result_per_query(self):
        constructed = []
        client = self._client(self._fake_session(constructed))
        response = client.post(
            "/retrieve", json={"queries": ["alpha", "beta"], "topk": 5}
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()["result"]
        self.assertEqual(len(payload), 2)
        self.assertIn("doc for alpha", payload[0]["evidence_text"])
        self.assertIn("doc for beta", payload[1]["evidence_text"])
        self.assertEqual(payload[0]["excluded"], 1)
        # topk becomes the evidence-document budget; budget=1 search per call.
        self.assertTrue(all(k["max_documents"] == 5 for k in constructed))
        self.assertTrue(all(k["max_searches"] == 1 for k in constructed))

    def test_parallel_exclusions_map_to_queries(self):
        constructed = []
        client = self._client(self._fake_session(constructed))
        response = client.post(
            "/retrieve",
            json={
                "queries": ["alpha", "beta"],
                "exclude": [{"pmcids": ["PMC1"]}, {"pmids": ["42"]}],
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(constructed[0]["exclude_pmcids"], ["PMC1"])
        self.assertEqual(constructed[0]["exclude_pmids"], ())
        self.assertEqual(constructed[1]["exclude_pmids"], ["42"])

    def test_single_exclusion_dict_broadcasts(self):
        constructed = []
        client = self._client(self._fake_session(constructed))
        client.post(
            "/retrieve",
            json={"queries": ["a", "b"], "exclude": {"pmcids": ["PMC9"]}},
        )

        self.assertEqual(
            [k["exclude_pmcids"] for k in constructed], [["PMC9"], ["PMC9"]]
        )

    def test_mismatched_exclusion_list_is_a_400(self):
        client = self._client(self._fake_session([]))
        response = client.post(
            "/retrieve", json={"queries": ["a", "b"], "exclude": [{}]}
        )

        self.assertEqual(response.status_code, 400)

    def test_one_failing_query_does_not_poison_the_batch(self):
        client = self._client(self._fake_session([]))
        response = client.post("/retrieve", json={"queries": ["boom", "fine"]})

        payload = response.json()["result"]
        self.assertIn("RuntimeError", payload[0]["errors"][0])
        self.assertIn("Search failed (RuntimeError)", payload[0]["evidence_text"])
        self.assertIn("doc for fine", payload[1]["evidence_text"])

    def test_return_text_false_omits_information_block(self):
        client = self._client(self._fake_session([]))
        response = client.post(
            "/retrieve", json={"queries": ["alpha"], "return_text": False}
        )

        self.assertNotIn("evidence_text", response.json()["result"][0])

    def test_health_reports_metrics_and_cache(self):
        client = self._client(self._fake_session([]))
        with patch.object(
            self.module.pubmed, "metrics", return_value={"requests": 7}
        ), patch.object(self.module.pubmed, "cache_size", return_value=3):
            response = client.get("/health")

        body = response.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["pubmed"]["requests"], 7)
        self.assertEqual(body["cache_entries"], 3)

    # -- v6 opt-in: "rewrite": true runs the env-side query rewriter --------

    def _rule_tier(self, tier="rule"):
        """MEDICAL_SEARCH_REWRITER pinned for the whole client lifetime --
        create_app resolves the rewriter once, at construction."""

        return patch.dict(
            self.module.os.environ, {"MEDICAL_SEARCH_REWRITER": tier}
        )

    def test_rewrite_flag_hands_the_session_a_working_rule_rewriter(self):
        from medical_search import rewrite as REWRITE

        constructed = []
        client = self._client(
            self._fake_session(constructed), extra_patchers=[self._rule_tier()]
        )

        response = client.post(
            "/retrieve",
            json={
                "queries": ["What causes fatigable ptosis and diplopia?"],
                "rewrite": True,
            },
        )

        self.assertEqual(response.status_code, 200)
        # The rule tier needs no model and no network, so the seam is usable
        # on a box with nothing configured: call what the session was given.
        rewriter = constructed[0]["rewriter"]
        self.assertIs(rewriter, REWRITE.rule_rewrite)
        rewritten = rewriter("What causes fatigable ptosis and diplopia?")
        self.assertEqual(set(rewritten), {"pubmed", "statpearls", "wikipedia"})
        self.assertIn("AND", rewritten["pubmed"])
        self.assertNotIn("what", rewritten["statpearls"].lower())

    def test_request_without_rewrite_keeps_the_pre_v6_passthrough(self):
        constructed = []
        client = self._client(
            self._fake_session(constructed), extra_patchers=[self._rule_tier()]
        )

        # No "rewrite" key at all: the frozen A/B arm's payload.
        client.post("/retrieve", json={"queries": ["ptosis AND diplopia"]})
        client.post(
            "/retrieve",
            json={"queries": ["ptosis AND diplopia"], "rewrite": False},
        )

        self.assertEqual([k["rewriter"] for k in constructed], [None, None])

    def test_rewriter_disabled_by_env_is_passthrough_even_when_asked(self):
        constructed = []
        client = self._client(
            self._fake_session(constructed),
            extra_patchers=[self._rule_tier("none")],
        )

        client.post("/retrieve", json={"queries": ["alpha"], "rewrite": True})

        self.assertIsNone(constructed[0]["rewriter"])
        self.assertEqual(client.get("/health").json()["rewriter"], "none")

    def test_health_reports_the_resolved_rewriter_tier(self):
        client = self._client(
            self._fake_session([]), extra_patchers=[self._rule_tier()]
        )

        self.assertEqual(client.get("/health").json()["rewriter"], "rule")

    def test_rewriter_typo_fails_the_server_not_every_query(self):
        with patch.object(self.module, "get_reranker", return_value=None), \
                patch.object(self.module, "_warn_if_second_client"), \
                self._rule_tier("boolean"), \
                self.assertRaises(ValueError) as ctx:
            self.module.create_app(fanout_workers=2)

        self.assertIn("MEDICAL_SEARCH_REWRITER", str(ctx.exception))


@unittest.skipIf(TestClient is None, "fastapi not installed (optional extra)")
class ServerLocalModeTest(unittest.TestCase):
    """Task 7: --sources / create_app(sources=...), local-mode session
    limits, the NCBI client-lock skip, fail-fast registration, and /health's
    "sources"/"local_corpora" fields. Every registry-touching test here
    stubs `register_local_sources` (a bare "*_local" name like "stub_local"
    is not a real `LOCAL_DATABASES` member -- the real function would raise
    `ValueError` immediately) EXCEPT the one real-corpus /health test, which
    snapshots/restores `sources.SEARCH_FUNCTIONS` the same way
    test_local_source.py's `RegisterAndSessionTests` does.
    """

    @classmethod
    def setUpClass(cls):
        from medical_search import server as MODULE

        cls.module = MODULE

    def _client(self, session_factory, sources=None, extra_patchers=()):
        patchers = [
            patch.object(self.module, "get_reranker", return_value=None),
            patch.object(self.module, "_warn_if_second_client"),
            patch.object(self.module, "SearchSession", session_factory),
            *extra_patchers,
        ]
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)
        return TestClient(self.module.create_app(fanout_workers=2, sources=sources))

    @staticmethod
    def _fake_session(constructed):
        return RetrieveServerTest._fake_session(constructed)

    # -- (a) --sources reaches every throwaway SearchSession -------------

    def test_sources_flag_reaches_session_construction(self):
        constructed = []
        client = self._client(
            self._fake_session(constructed),
            sources=("stub_local",),
            extra_patchers=[
                patch.object(
                    self.module, "register_local_sources", return_value=["stub_local"]
                ),
            ],
        )

        response = client.post("/retrieve", json={"queries": ["alpha"]})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(constructed[0]["sources"], ("stub_local",))
        # "stub_local" is in neither LOCAL_SOURCE_LIMITS nor
        # DEFAULT_SOURCE_LIMITS -- the _UNKNOWN_SOURCE_LIMIT default applies.
        self.assertEqual(constructed[0]["limits"], {"stub_local": 5})

    def test_local_source_limits_applied_for_known_local_names(self):
        constructed = []
        client = self._client(
            self._fake_session(constructed),
            sources=("pubmed_local", "statpearls_local", "textbooks_local"),
            extra_patchers=[
                patch.object(
                    self.module, "register_local_sources",
                    return_value=["pubmed_local", "statpearls_local", "textbooks_local"],
                ),
            ],
        )

        client.post("/retrieve", json={"queries": ["alpha"]})

        self.assertEqual(
            constructed[0]["limits"],
            {"pubmed_local": 10, "statpearls_local": 5, "textbooks_local": 5},
        )

    def test_wikipedia_local_is_sized_explicitly(self):
        # Deliberate entry, not the _UNKNOWN_SOURCE_LIMIT fallback that
        # happens to be 5 today: the training trio's third source is sized
        # like its live twin (DEFAULT_SOURCE_LIMITS["wikipedia"] == 5).
        self.assertEqual(self.module.LOCAL_SOURCE_LIMITS["wikipedia_local"], 5)
        self.assertEqual(
            self.module._session_limits_for(("wikipedia_local",)),
            {"wikipedia_local": 5},
        )

    # -- (b)/(c) NCBI client-lock skip only when EVERY source is local ---

    def test_all_local_sources_skip_the_client_lock(self):
        patchers = [
            patch.object(self.module, "get_reranker", return_value=None),
            patch.object(
                self.module, "register_local_sources",
                return_value=["stub_local", "stub2_local"],
            ),
        ]
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)
        warn_patcher = patch.object(self.module, "_warn_if_second_client")
        warn_mock = warn_patcher.start()
        self.addCleanup(warn_patcher.stop)

        self.module.create_app(fanout_workers=2, sources=("stub_local", "stub2_local"))

        warn_mock.assert_not_called()

    def test_mixed_live_and_local_sources_still_locks(self):
        patchers = [
            patch.object(self.module, "get_reranker", return_value=None),
            patch.object(
                self.module, "register_local_sources", return_value=["stub_local"]
            ),
        ]
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)
        warn_patcher = patch.object(self.module, "_warn_if_second_client")
        warn_mock = warn_patcher.start()
        self.addCleanup(warn_patcher.stop)

        self.module.create_app(fanout_workers=2, sources=("pubmed", "stub_local"))

        warn_mock.assert_called_once()

    def test_default_sources_are_all_live_and_lock_as_before(self):
        # No sources= override at all -- must reproduce the pre-Task-7
        # default exactly: the live trio, lock always engaged.
        patchers = [patch.object(self.module, "get_reranker", return_value=None)]
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)
        warn_patcher = patch.object(self.module, "_warn_if_second_client")
        warn_mock = warn_patcher.start()
        self.addCleanup(warn_patcher.stop)

        self.module.create_app(fanout_workers=2)

        warn_mock.assert_called_once()

    # -- (e) fail fast when a requested local corpus never registers -----

    def test_fail_fast_when_a_requested_local_source_does_not_register(self):
        patchers = [
            patch.object(self.module, "get_reranker", return_value=None),
            patch.object(self.module, "_warn_if_second_client"),
            # Only "stub_local" comes back registered -- "other_local" is
            # requested but its corpus is missing/incomplete.
            patch.object(
                self.module, "register_local_sources", return_value=["stub_local"]
            ),
        ]
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)

        with self.assertRaises(SystemExit) as ctx:
            self.module.create_app(fanout_workers=2, sources=("stub_local", "other_local"))

        self.assertIn("other_local", str(ctx.exception))
        self.assertNotIn("stub_local", str(ctx.exception))

    # -- /health carries "sources" always, "local_corpora" when active ---

    def test_health_reports_default_sources_and_no_local_corpora(self):
        client = self._client(self._fake_session([]))

        body = client.get("/health").json()

        self.assertEqual(body["sources"], ["pubmed", "statpearls", "wikipedia"])
        self.assertNotIn("local_corpora", body)

    def test_health_reports_local_manifest_summary_for_a_real_tmp_corpus(self):
        # (d) Real mini corpus (CorpusStore.build + build_bm25, no FAISS --
        # BM25-only, same shape test_local_source.py's
        # Bm25OnlyFallbackTests uses), registered against a tmp root via
        # MEDICAL_SEARCH_LOCAL_ROOT so create_app's own (unmocked)
        # register_local_sources() call resolves to it too.
        from medical_search import sources as SOURCES_MODULE
        from medical_search.local_corpus import register_local_sources as REAL_REGISTER
        from medical_search.local_corpus.bm25 import build_bm25
        from medical_search.local_corpus.store import CorpusStore
        from medical_search.tests.test_local_dense import _FakeEncoder

        registry_snapshot = dict(SOURCES_MODULE.SEARCH_FUNCTIONS)

        def _restore_registry():
            SOURCES_MODULE.SEARCH_FUNCTIONS.clear()
            SOURCES_MODULE.SEARCH_FUNCTIONS.update(registry_snapshot)

        self.addCleanup(_restore_registry)

        tmp = tempfile.TemporaryDirectory()
        try:
            root = Path(tmp.name)
            corpus_dir = root / "pubmed"
            jsonl_path = root / "pubmed_mini.jsonl"
            with open(jsonl_path, "w", encoding="utf-8") as handle:
                handle.write(
                    json.dumps({"id": "1", "title": "Test doc", "content": "hello world"})
                    + "\n"
                )
            CorpusStore.build([jsonl_path], corpus_dir, source_name="pubmed")
            build_bm25(CorpusStore(corpus_dir), corpus_dir)

            env_patcher = patch.dict("os.environ", {"MEDICAL_SEARCH_LOCAL_ROOT": str(root)})
            env_patcher.start()
            self.addCleanup(env_patcher.stop)

            # No FAISS index in this BM25-only corpus -- make_local_search's
            # dense stage never gets far enough to call the encoder, but a
            # fake one avoids ever touching the real (encoder=None) shared
            # QueryEncoder singleton path, which would load a real model.
            fake_encoder = _FakeEncoder(np.zeros((1, 768), dtype=np.float32), row=0)
            pre_registered = REAL_REGISTER(names=["pubmed_local"], encoder=fake_encoder)
            self.assertEqual(pre_registered, ["pubmed_local"])

            patchers = [
                patch.object(self.module, "get_reranker", return_value=None),
                patch.object(self.module, "_warn_if_second_client"),
            ]
            for patcher in patchers:
                patcher.start()
                self.addCleanup(patcher.stop)

            client = TestClient(
                self.module.create_app(fanout_workers=2, sources=("pubmed_local",))
            )
            response = client.get("/health")
        finally:
            try:
                tmp.cleanup()
            except (OSError, PermissionError):
                pass  # Windows: live mmap handles can't be released yet

        body = response.json()
        self.assertEqual(body["sources"], ["pubmed_local"])
        summary = body["local_corpora"]["pubmed_local"]
        self.assertEqual(summary["rows"], 1)
        self.assertEqual(summary["bm25_shards"], 1)
        # Never crashes on a missing key -- this BM25-only corpus has no
        # FAISS/recall-gate keys in its manifest at all.
        self.assertNotIn("recall_gate", summary)
        self.assertNotIn("vec_coverage_final", summary)
        # serve_contract: what /health could not tell before -- a BM25-only
        # corpus (no usable FAISS index) looked identical to a hybrid one,
        # and nothing reported the backend, the encoder device or the code
        # actually serving. A client pins these (search_contract.json).
        contract = body["serve_contract"]
        self.assertEqual(contract["sources"], ["pubmed_local"])
        self.assertEqual(contract["reranker"], "none")
        self.assertIsNone(contract["reranker_device"])
        local = contract["local"]["pubmed_local"]
        self.assertEqual(local["sort"], "bm25_only")
        self.assertIsNone(local["nprobe"])
        self.assertIsNone(local["refine_depth"])
        self.assertEqual(local["rows"], 1)
        self.assertEqual(len(local["manifest_sha256"]), 64)
        self.assertIn(local["bm25_backend"], ("numba", "numpy"))
        self.assertIn(contract["bm25_backend"], ("numba", "numpy"))
        self.assertEqual(len(contract["package_sha256"]), 64)
        self.assertIn("encoder_device", contract)
        self.assertIn("python", contract["versions"])

    def test_health_serve_contract_for_live_sources_has_empty_local_block(self):
        constructed = []
        client = self._client(self._fake_session(constructed))
        contract = client.get("/health").json()["serve_contract"]
        self.assertEqual(contract["sources"], ["pubmed", "statpearls", "wikipedia"])
        self.assertEqual(contract["local"], {})
        self.assertIsNone(contract["bm25_backend"])
        self.assertIsNone(contract["encoder_device"])
        self.assertEqual(contract["reranker"], "none")
        self.assertEqual(len(contract["package_sha256"]), 64)

    # -- pure-function coverage for the new helpers themselves -----------

    def test_package_sha256_ignores_line_endings_tests_and_pycache(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            for d in (a, b):
                (d / "local_corpus").mkdir(parents=True)
                (d / "tests").mkdir()
                (d / "__pycache__").mkdir()
            (a / "server.py").write_bytes(b"x = 1\ny = 2\n")
            (b / "server.py").write_bytes(b"x = 1\r\ny = 2\r\n")
            (a / "local_corpus" / "s.py").write_bytes(b"z\n")
            (b / "local_corpus" / "s.py").write_bytes(b"z\r\n")
            (a / "tests" / "t.py").write_bytes(b"only in a\n")
            (b / "__pycache__" / "c.py").write_bytes(b"only in b\n")
            self.assertEqual(self.module._package_sha256(a), self.module._package_sha256(b))
            (b / "server.py").write_bytes(b"x = 1\r\ny = 3\r\n")
            self.assertNotEqual(self.module._package_sha256(a), self.module._package_sha256(b))

    def test_local_names_filters_by_suffix(self):
        self.assertEqual(
            self.module._local_names(("pubmed", "statpearls_local", "textbooks_local")),
            ["statpearls_local", "textbooks_local"],
        )

    def test_session_limits_for_mixes_local_live_and_unknown(self):
        limits = self.module._session_limits_for(
            ("pubmed_local", "wikipedia", "mystery_source")
        )
        self.assertEqual(
            limits, {"pubmed_local": 10, "wikipedia": 5, "mystery_source": 5}
        )

    def test_local_manifest_summary_only_includes_present_keys(self):
        from medical_search.local_corpus.manifest import write_manifest

        with tempfile.TemporaryDirectory() as tmp:
            corpus_dir = Path(tmp)
            write_manifest(corpus_dir, {"rows": 42, "bm25_shards": 1, "source_name": "x"})
            summary = self.module._local_manifest_summary(corpus_dir)

        self.assertEqual(summary, {"rows": 42, "bm25_shards": 1})

    def test_local_manifest_summary_empty_for_unbuilt_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = self.module._local_manifest_summary(Path(tmp) / "nope")

        self.assertEqual(summary, {})

    def test_parse_sources_trims_whitespace_and_drops_blanks(self):
        self.assertEqual(self.module._parse_sources(" a, b ,,c "), ("a", "b", "c"))


@unittest.skipIf(TestClient is None, "fastapi not installed (optional extra)")
class AppFactoryTest(unittest.TestCase):
    """--workers>1 (see ServerWorkersCliTest) hands uvicorn an IMPORT STRING
    ("medical_search.server:app_factory") rather than an app object, because
    uvicorn's multi-process mode re-imports and calls the factory once per
    worker process -- an already-built FastAPI object can't cross that
    fork/spawn boundary. app_factory() is that zero-argument factory: it
    rebuilds exactly what main()'s object-mode call would have passed to
    create_app, read back from the two env vars main() stamps first
    (MEDSEARCH_SERVER_SOURCES, MEDSEARCH_SERVER_FANOUT).
    """

    @classmethod
    def setUpClass(cls):
        from medical_search import server as MODULE

        cls.module = MODULE

    def test_reads_sources_and_fanout_env_vars_into_a_working_app(self):
        patchers = [
            patch.object(self.module, "get_reranker", return_value=None),
            patch.object(self.module, "_warn_if_second_client"),
            patch.object(
                self.module, "register_local_sources", return_value=["stub_local"]
            ),
        ]
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)
        spy = patch.object(self.module, "create_app", wraps=self.module.create_app)
        fake_create_app = spy.start()
        self.addCleanup(spy.stop)
        env_patcher = patch.dict(
            self.module.os.environ,
            {"MEDSEARCH_SERVER_SOURCES": "stub_local", "MEDSEARCH_SERVER_FANOUT": "4"},
        )
        env_patcher.start()
        self.addCleanup(env_patcher.stop)

        app = self.module.app_factory()

        fake_create_app.assert_called_once_with(fanout_workers=4, sources=("stub_local",))
        response = TestClient(app).get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["sources"], ["stub_local"])

    def test_defaults_to_the_live_trio_and_fanout_16_when_env_vars_absent(self):
        patchers = [
            patch.object(self.module, "get_reranker", return_value=None),
            patch.object(self.module, "_warn_if_second_client"),
        ]
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)
        spy = patch.object(self.module, "create_app", wraps=self.module.create_app)
        fake_create_app = spy.start()
        self.addCleanup(spy.stop)
        env_patcher = patch.dict(self.module.os.environ, {}, clear=False)
        env_patcher.start()
        self.addCleanup(env_patcher.stop)
        self.module.os.environ.pop("MEDSEARCH_SERVER_SOURCES", None)
        self.module.os.environ.pop("MEDSEARCH_SERVER_FANOUT", None)

        app = self.module.app_factory()

        fake_create_app.assert_called_once_with(fanout_workers=16, sources=None)
        response = TestClient(app).get("/health")
        self.assertEqual(
            response.json()["sources"], ["pubmed", "statpearls", "wikipedia"]
        )


@unittest.skipIf(TestClient is None, "fastapi not installed (optional extra)")
class ServerWorkersCliTest(unittest.TestCase):
    """--workers: default/1 keeps main()'s original object-mode uvicorn.run
    call untouched; >1 switches to uvicorn's import-string + factory=True
    multi-process mode, after stamping the two env vars app_factory() reads
    (AppFactoryTest). Mirrors test_local_statpearls_source.py's
    ServerDefaultSourcesTest: create_app and uvicorn.run stubbed, so nothing
    binds a port or loads a corpus.
    """

    def test_default_workers_keeps_object_mode_uvicorn_run(self):
        from medical_search import server

        sentinel = object()
        with patch.object(sys, "argv", ["medical_search.server"]), \
                patch.object(
                    server, "create_app", return_value=sentinel
                ) as fake_create_app, \
                patch("uvicorn.run") as fake_run:
            server.main()

        fake_create_app.assert_called_once_with(
            fanout_workers=16, sources=("pubmed", "statpearls", "wikipedia")
        )
        fake_run.assert_called_once_with(
            sentinel, host="127.0.0.1", port=8130, log_level="info"
        )

    def test_explicit_workers_one_is_still_object_mode(self):
        from medical_search import server

        sentinel = object()
        with patch.object(
            sys, "argv", ["medical_search.server", "--workers", "1"]
        ), patch.object(server, "create_app", return_value=sentinel), \
                patch("uvicorn.run") as fake_run:
            server.main()

        args, kwargs = fake_run.call_args
        self.assertIs(args[0], sentinel)
        self.assertNotIn("factory", kwargs)
        self.assertNotIn("workers", kwargs)

    def test_workers_above_one_sets_env_vars_before_calling_uvicorn_run_with_the_factory(self):
        from medical_search import server

        captured = {}

        def _capture_env_at_call(*_args, **_kwargs):
            # side_effect runs AT the uvicorn.run call, not after main()
            # returns -- this is what proves the env vars land before the
            # call, not merely "somewhere during main()".
            captured["sources"] = server.os.environ.get("MEDSEARCH_SERVER_SOURCES")
            captured["fanout"] = server.os.environ.get("MEDSEARCH_SERVER_FANOUT")

        env_patcher = patch.dict(server.os.environ, {}, clear=False)
        env_patcher.start()
        self.addCleanup(env_patcher.stop)

        with patch.object(
            sys, "argv",
            ["medical_search.server", "--workers", "3", "--fanout-workers", "24",
             "--sources", "pubmed_local,statpearls_local"],
        ), patch("uvicorn.run", side_effect=_capture_env_at_call) as fake_run:
            server.main()

        self.assertEqual(captured["sources"], "pubmed_local,statpearls_local")
        self.assertEqual(captured["fanout"], "24")
        fake_run.assert_called_once_with(
            "medical_search.server:app_factory",
            factory=True,
            workers=3,
            host="127.0.0.1",
            port=8130,
            log_level="info",
        )


if __name__ == "__main__":
    unittest.main()
