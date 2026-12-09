import importlib.util
import json
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


MAKE = _load("make_batch_queries")
RUN = _load("run_search_batch")
BENCH = _load("bench_retrieval")


class MakeBatchQueriesTest(unittest.TestCase):
    def test_phenotype_template_uses_patient_facts_only(self):
        profile = {
            "pmcid": "PMC42",
            "diagnosis": "acute cholecystitis",
            "OSCE_Examination": json.dumps(
                {
                    "Objective_for_Doctor": "suspected gallbladder inflammation",
                    "Patient_Actor": {
                        "Demographics": {"atomic_fact": "51-year-old female"},
                        "Chief_Complaint": [
                            {"atomic_fact": "acute right upper abdominal pain"}
                        ],
                        "History_of_Present_Illness": [
                            {"atomic_fact": "pain radiates to the right shoulder"},
                            {"atomic_fact": "nausea after fatty meals"},
                        ],
                    },
                }
            ),
        }
        query = MAKE.phenotype_template_query(profile)
        self.assertIn("51-year-old female", query)
        self.assertIn("acute right upper abdominal pain", query)
        self.assertTrue(query.endswith("differential diagnosis"))
        self.assertNotIn("gallbladder", query)      # Objective_for_Doctor excluded
        self.assertNotIn("cholecystitis", query)    # gold never enters queries

    def test_rows_from_cases_carry_pmcid_exclusions(self):
        profile = {
            "pmcid": "PMC7",
            "OSCE_Examination": {
                "Patient_Actor": {
                    "Chief_Complaint": [{"atomic_fact": "fatigable ptosis"}]
                }
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            cases = Path(directory) / "cases.jsonl"
            cases.write_text(json.dumps(profile) + "\n", encoding="utf-8")
            rows = MAKE.rows_from_cases(cases, "phenotype")

        self.assertEqual(rows[0]["case_id"], "PMC7")
        self.assertEqual(rows[0]["exclude_pmcids"], ["PMC7"])
        self.assertEqual(len(rows[0]["queries"]), 1)

    def test_rows_from_transcripts_join_pmcids_by_index(self):
        records = [
            {"idx": 0, "search_queries": ["painless inguinal tumor"]},
            {"idx": 1, "search_queries": []},
        ]
        cases = [{"pmcid": "PMC1"}, {"pmcid": "PMC2"}]
        with tempfile.TemporaryDirectory() as directory:
            gen = Path(directory) / "gen.json"
            gen.write_text(json.dumps(records), encoding="utf-8")
            case_file = Path(directory) / "profiles.jsonl"
            case_file.write_text(
                "\n".join(json.dumps(case) for case in cases) + "\n",
                encoding="utf-8",
            )
            rows = MAKE.rows_from_transcripts(gen, case_file)

        self.assertEqual(len(rows), 1)  # the empty-queries case is dropped
        self.assertEqual(rows[0]["exclude_pmcids"], ["PMC1"])
        self.assertEqual(rows[0]["queries"], ["painless inguinal tumor"])


class RunSearchBatchTest(unittest.TestCase):
    def test_load_rows_skips_malformed_lines(self):
        lines = [
            json.dumps({"case_id": "a", "queries": ["q"]}),
            "not json at all {",
            json.dumps({"queries": ["missing id"]}),
            json.dumps({"case_id": "b", "queries": ["q2"]}),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "queries.jsonl"
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            rows = RUN.load_rows(path)

        self.assertEqual([row["case_id"] for row in rows], ["a", "b"])

    def test_completed_case_ids_enable_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results.jsonl"
            output.write_text(
                json.dumps({"case_id": "done1"}) + "\n"
                + "torn line\n"
                + json.dumps({"case_id": "done2"}) + "\n",
                encoding="utf-8",
            )
            done = RUN.completed_case_ids(output)

        self.assertEqual(done, {"done1", "done2"})

    def test_server_mode_shapes_request_and_flattens_errors(self):
        posted = {}

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b""

        def fake_urlopen(request, timeout=None):
            posted["url"] = request.full_url
            posted["body"] = json.loads(request.data.decode("utf-8"))
            payload = {
                "result": [
                    {"evidence": [], "errors": ["HTTPError: 500"]},
                    {"evidence": [{"pmid": "1"}], "errors": []},
                ]
            }

            class Response(FakeResponse):
                pass

            response = Response()
            response.read = lambda: json.dumps(payload).encode("utf-8")
            return response

        row = {
            "case_id": "PMC5",
            "queries": ["q1", "q2"],
            "exclude_pmcids": ["PMC5"],
        }
        with unittest.mock.patch.object(
            RUN.urllib.request, "urlopen", side_effect=fake_urlopen
        ):
            outcome = RUN.search_case_server(row, "http://server:8130", topk=4)

        self.assertEqual(posted["url"], "http://server:8130/retrieve")
        self.assertEqual(posted["body"]["topk"], 4)
        self.assertEqual(
            posted["body"]["exclude"],
            [{"pmcids": ["PMC5"], "pmids": []}] * 2,
        )
        self.assertEqual(len(outcome["searches"]), 2)
        self.assertEqual(outcome["errors"][0]["query"], "q1")


class BenchRetrievalTest(unittest.TestCase):
    """Pure-logic + HTTP-transport coverage for scripts/bench_retrieval.py
    (Task 7). InProcessTransport and the real /health, ivf-pq, cold/warm CLI
    run end to end are exercised as a real smoke run instead (see
    task-7-report.md) -- fastapi.testclient + a live corpus/encoder is
    integration territory, not a fast unit test."""

    def test_load_queries_reads_query_key_and_ignores_extra_keys(self):
        lines = [
            json.dumps({"query": "diagnosis of cystic fibrosis", "extra": 1}),
            "   ",  # blank lines skipped
            json.dumps({"query": "treatment of pneumonia"}),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "queries.jsonl"
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            queries = BENCH.load_queries(path)

        self.assertEqual(
            queries, ["diagnosis of cystic fibrosis", "treatment of pneumonia"]
        )

    def test_load_queries_raises_on_missing_query_key_naming_the_line(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "queries.jsonl"
            path.write_text(
                json.dumps({"query": "ok"}) + "\n" + json.dumps({"nope": 1}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as ctx:
                BENCH.load_queries(path)

        self.assertIn(":2:", str(ctx.exception))

    def test_load_queries_raises_on_empty_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "queries.jsonl"
            path.write_text("\n\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                BENCH.load_queries(path)

    def test_make_batches_cycles_when_fewer_queries_than_needed(self):
        batches = BENCH.make_batches(["a", "b", "c"], batch=4, rounds=2)

        self.assertEqual(len(batches), 2)
        self.assertTrue(all(len(batch) == 4 for batch in batches))
        # round 0: indices 0,1,2,3 % 3 -> a,b,c,a
        self.assertEqual(batches[0], ["a", "b", "c", "a"])
        # round 1: indices 4,5,6,7 % 3 -> b,c,a,b
        self.assertEqual(batches[1], ["b", "c", "a", "b"])

    def test_percentile_matches_known_values(self):
        values = [10.0, 20.0, 30.0, 40.0]

        self.assertEqual(BENCH.percentile(values, 50), 25.0)
        self.assertEqual(BENCH.percentile(values, 0), 10.0)
        self.assertEqual(BENCH.percentile(values, 100), 40.0)
        self.assertEqual(BENCH.percentile([5.0], 95), 5.0)
        self.assertEqual(BENCH.percentile([], 50), 0.0)

    def test_summarize_computes_qps_and_percentiles(self):
        # 2 rounds, batch=10 each: round A takes 1s (10 q/s), round B takes
        # 2s (5 q/s) -- per-query ms: 100ms and 200ms.
        round_stats = [
            {"elapsed": 1.0, "batch": 10, "errors": 0},
            {"elapsed": 2.0, "batch": 10, "errors": 1},
        ]

        stats = BENCH.summarize(round_stats, "warm")

        self.assertEqual(stats["rounds"], 2)
        self.assertEqual(stats["queries"], 20)
        self.assertEqual(stats["qps"], round(20 / 3.0, 2))
        self.assertEqual(stats["p50_ms"], 150.0)
        self.assertEqual(stats["p95_ms"], round(100.0 + 0.95 * 100.0, 2))
        self.assertEqual(stats["errors"], 1)

    def test_summarize_empty_rounds_is_zero_not_a_crash(self):
        stats = BENCH.summarize([], "cold")

        self.assertEqual(stats, {"label": "cold", "rounds": 0})

    def test_run_bench_counts_per_query_errors_from_the_result_payload(self):
        class FakeTransport:
            def __init__(self):
                self.calls = []

            def post(self, queries, topk):
                self.calls.append((list(queries), topk))
                return {
                    "result": [
                        {"errors": []},
                        {"errors": ["RuntimeError: boom"]},
                        {"errors": []},
                    ]
                }

        transport = FakeTransport()
        round_stats = BENCH.run_bench(transport, [["q1", "q2", "q3"]], topk=5)

        self.assertEqual(len(round_stats), 1)
        self.assertEqual(round_stats[0]["batch"], 3)
        self.assertEqual(round_stats[0]["errors"], 1)
        self.assertGreaterEqual(round_stats[0]["elapsed"], 0.0)
        self.assertEqual(transport.calls, [(["q1", "q2", "q3"], 5)])

    def test_http_transport_posts_the_retrieve_contract(self):
        posted = {}

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps({"result": [{"errors": []}]}).encode("utf-8")

        def fake_urlopen(request, timeout=None):
            posted["url"] = request.full_url
            posted["body"] = json.loads(request.data.decode("utf-8"))
            posted["timeout"] = timeout
            return FakeResponse()

        transport = BENCH.HttpTransport("http://127.0.0.1:8130/")
        with unittest.mock.patch.object(
            BENCH.urllib.request, "urlopen", side_effect=fake_urlopen
        ):
            payload = transport.post(["alpha", "beta"], topk=7)

        self.assertEqual(posted["url"], "http://127.0.0.1:8130/retrieve")
        self.assertEqual(posted["body"], {"queries": ["alpha", "beta"], "topk": 7})
        self.assertEqual(payload["result"], [{"errors": []}])

    # -- build_report / write_report: persisted bench_results.json --------

    def test_build_report_includes_gate_when_warm_rounds_present(self):
        cold = {"label": "cold (round 0)", "rounds": 1, "queries": 64, "qps": 40.0,
                "p50_ms": 20.0, "p95_ms": 30.0, "errors": 0}
        warm = {"label": "warm (rounds 1+)", "rounds": 19, "queries": 1216, "qps": 55.5,
                "p50_ms": 12.0, "p95_ms": 450.0, "errors": 0}

        report = BENCH.build_report(
            query_file=Path("/x/pubmed/gate_queries.jsonl"), transport="http",
            batch=64, rounds=20, topk=3, queries_loaded=500, cold=cold, warm=warm,
        )

        self.assertEqual(report["query_file"], str(Path("/x/pubmed/gate_queries.jsonl")))
        self.assertEqual(report["transport"], "http")
        self.assertEqual(report["cold"], cold)
        self.assertEqual(report["warm"], warm)
        self.assertIn("generated_at", report)
        self.assertEqual(
            report["gate"],
            {
                "floor_qps": 30.0, "qps": 55.5, "qps_pass": True,
                "p95_ms_target": 500.0, "p95_ms": 450.0, "p95_pass": True,
            },
        )

    def test_build_report_gate_fails_below_floor_or_over_p95_target(self):
        warm = {"label": "warm (rounds 1+)", "rounds": 5, "queries": 320, "qps": 12.0,
                "p50_ms": 12.0, "p95_ms": 900.0, "errors": 0}

        report = BENCH.build_report(
            query_file=Path("/x/q.jsonl"), transport="http", batch=64, rounds=6,
            topk=3, queries_loaded=100, cold={"rounds": 0}, warm=warm,
        )

        self.assertFalse(report["gate"]["qps_pass"])
        self.assertFalse(report["gate"]["p95_pass"])

    def test_build_report_omits_gate_when_no_warm_rounds(self):
        report = BENCH.build_report(
            query_file=Path("/x/q.jsonl"), transport="http", batch=64, rounds=1,
            topk=3, queries_loaded=10, cold={"rounds": 1}, warm={"rounds": 0},
        )

        self.assertNotIn("gate", report)

    def test_build_report_merges_extra_transport_metadata(self):
        report = BENCH.build_report(
            query_file=Path("/x/q.jsonl"), transport="inprocess", batch=8, rounds=1,
            topk=3, queries_loaded=10, cold={"rounds": 0}, warm={"rounds": 0},
            extra={"sources": ["statpearls_local"], "fanout_workers": 8},
        )

        self.assertEqual(report["sources"], ["statpearls_local"])
        self.assertEqual(report["fanout_workers"], 8)

    def test_write_report_writes_bench_results_json_next_to_query_file(self):
        with tempfile.TemporaryDirectory() as directory:
            query_file = Path(directory) / "pubmed" / "gate_queries.jsonl"
            query_file.parent.mkdir()
            query_file.write_text(json.dumps({"query": "x"}) + "\n", encoding="utf-8")
            report = {"queries_loaded": 1, "cold": {}, "warm": {}}

            out_path = BENCH.write_report(query_file, report)

            self.assertEqual(out_path, query_file.parent / "bench_results.json")
            self.assertEqual(out_path.name, "bench_results.json")
            written = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(written, report)

    # -- format_table --------------------------------------------------

    def test_format_table_includes_both_labels_when_present(self):
        cold = {"label": "cold (round 0)", "rounds": 1, "queries": 64, "qps": 40.0,
                "p50_ms": 20.0, "p95_ms": 30.0, "errors": 0}
        warm = {"label": "warm (rounds 1+)", "rounds": 19, "queries": 1216, "qps": 55.5,
                "p50_ms": 12.0, "p95_ms": 450.0, "errors": 0}

        table = BENCH.format_table(cold, warm)

        self.assertIn("cold (round 0)", table)
        self.assertIn("warm (rounds 1+)", table)
        self.assertIn("qps", table)  # header present

    def test_format_table_skips_zero_round_entries(self):
        table = BENCH.format_table({"rounds": 0}, {"rounds": 0})

        self.assertNotIn("cold", table)
        self.assertNotIn("warm", table)


if __name__ == "__main__":
    unittest.main()
