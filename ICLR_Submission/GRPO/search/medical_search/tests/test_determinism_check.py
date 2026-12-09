"""Unit coverage for scripts/determinism_check.py (Task W5).

The identity assertion and its reporting are pure functions over a `fetch`
callable, so every case here runs on stubbed responses -- no server, no
corpus, no network. The two real transports are covered at the request-shape
level only (a stubbed `urlopen`); driving them for real is a box job.
"""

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


CHECK = _load("determinism_check")


class CanonicalTest(unittest.TestCase):
    def test_dict_responses_are_key_order_independent(self):
        first = {"result": [{"evidence": [], "errors": []}], "topk": 3}
        second = {"topk": 3, "result": [{"errors": [], "evidence": []}]}

        self.assertEqual(CHECK.canonical(first), CHECK.canonical(second))

    def test_dict_responses_keep_list_order_significant(self):
        self.assertNotEqual(
            CHECK.canonical({"result": ["a", "b"]}),
            CHECK.canonical({"result": ["b", "a"]}),
        )

    def test_string_responses_pass_through_untouched(self):
        text = '<information>\nDoc 1: ...\n</information>'

        self.assertEqual(CHECK.canonical(text), text)


class FirstDifferenceTest(unittest.TestCase):
    def test_excerpt_points_at_the_first_differing_offset(self):
        baseline = "identical prefix AAA tail"
        other = "identical prefix BBB tail"

        excerpt = CHECK.first_difference(baseline, other)

        self.assertIn("offset 17", excerpt)
        self.assertIn("AAA", excerpt)
        self.assertIn("BBB", excerpt)

    def test_length_only_difference_is_reported(self):
        excerpt = CHECK.first_difference("abc", "abcdef")

        self.assertIn("offset 3", excerpt)
        self.assertIn("len 3", excerpt)
        self.assertIn("len 6", excerpt)

    def test_identical_strings_report_no_difference(self):
        self.assertEqual(CHECK.first_difference("abc", "abc"), "")


class CheckQueryTest(unittest.TestCase):
    def test_ok_when_every_repeat_is_byte_identical(self):
        calls = []

        def fetch(query):
            calls.append(query)
            return {"result": [{"evidence": [{"pmid": "1"}]}]}

        outcome = CHECK.check_query("cystic fibrosis", fetch, repeats=8)

        self.assertTrue(outcome["ok"])
        self.assertEqual(outcome["repeats"], 8)
        self.assertEqual(outcome["query"], "cystic fibrosis")
        self.assertEqual(outcome["diff"], "")
        self.assertIsNone(outcome["mismatch_at"])
        self.assertEqual(calls, ["cystic fibrosis"] * 8)

    def test_mismatch_names_the_repeat_and_carries_a_diff_excerpt(self):
        responses = [
            {"result": ["stable"]},
            {"result": ["stable"]},
            {"result": ["drifted"]},
        ]

        def fetch(_query):
            return responses.pop(0)

        outcome = CHECK.check_query("q", fetch, repeats=3)

        self.assertFalse(outcome["ok"])
        self.assertEqual(outcome["mismatch_at"], 3)  # 1-based repeat index
        self.assertIn("stable", outcome["diff"])
        self.assertIn("drifted", outcome["diff"])

    def test_stops_fetching_at_the_first_mismatch(self):
        calls = []

        def fetch(query):
            calls.append(query)
            return {"n": len(calls)}  # every repeat differs

        outcome = CHECK.check_query("q", fetch, repeats=8)

        self.assertFalse(outcome["ok"])
        self.assertEqual(len(calls), 2)

    def test_session_mode_strings_are_compared_the_same_way(self):
        outcome = CHECK.check_query("q", lambda _q: "<information>x</information>",
                                    repeats=4)

        self.assertTrue(outcome["ok"])

    def test_repeats_must_be_at_least_two(self):
        with self.assertRaises(ValueError):
            CHECK.check_query("q", lambda _q: "x", repeats=1)


class RunChecksTest(unittest.TestCase):
    def test_one_outcome_per_query_in_order(self):
        drift = {"b": 0}

        def fetch(query):
            if query == "b":
                drift["b"] += 1
                return {"n": drift["b"]}
            return {"n": 0}

        outcomes = CHECK.run_checks(["a", "b", "c"], fetch, repeats=2,
                                    log=lambda *_a, **_k: None)

        self.assertEqual([o["query"] for o in outcomes], ["a", "b", "c"])
        self.assertEqual([o["ok"] for o in outcomes], [True, False, True])

    def test_logs_a_line_per_query(self):
        lines = []

        CHECK.run_checks(["a", "b"], lambda _q: "x", repeats=2, log=lines.append)

        self.assertEqual(len(lines), 2)
        self.assertIn("OK", lines[0])


class ReportTest(unittest.TestCase):
    OUTCOMES = [
        {"query": "alpha", "repeats": 8, "ok": True, "mismatch_at": None, "diff": ""},
        {"query": "beta", "repeats": 8, "ok": False, "mismatch_at": 4,
         "diff": "offset 12: ...AAA... vs ...BBB..."},
    ]

    def test_report_marks_both_verdicts_and_the_diff(self):
        report = CHECK.format_report(self.OUTCOMES)

        self.assertIn("MISMATCH", report)
        self.assertIn("beta", report)
        self.assertIn("offset 12", report)
        self.assertIn("1/2 queries byte-identical", report)

    def test_exit_code_is_nonzero_only_when_something_mismatched(self):
        self.assertEqual(CHECK.exit_code(self.OUTCOMES), 1)
        self.assertEqual(CHECK.exit_code(self.OUTCOMES[:1]), 0)

    def test_no_queries_is_a_failure_not_a_vacuous_pass(self):
        self.assertEqual(CHECK.exit_code([]), 1)


class LoadQueriesTest(unittest.TestCase):
    def test_takes_the_first_n_query_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gate_queries.jsonl"
            path.write_text(
                "\n".join(json.dumps({"query": f"q{i}"}) for i in range(5)) + "\n",
                encoding="utf-8",
            )

            queries = CHECK.load_queries(path, 3)

        self.assertEqual(queries, ["q0", "q1", "q2"])

    def test_blank_lines_are_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "q.jsonl"
            path.write_text(
                json.dumps({"query": "a"}) + "\n\n" + json.dumps({"query": "b"}) + "\n",
                encoding="utf-8",
            )

            self.assertEqual(CHECK.load_queries(path, 10), ["a", "b"])

    def test_missing_query_key_names_the_line(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "q.jsonl"
            path.write_text(json.dumps({"nope": 1}) + "\n", encoding="utf-8")

            with self.assertRaises(ValueError) as ctx:
                CHECK.load_queries(path, 10)

        self.assertIn(":1:", str(ctx.exception))

    def test_empty_file_raises(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "q.jsonl"
            path.write_text("\n", encoding="utf-8")

            with self.assertRaises(ValueError):
                CHECK.load_queries(path, 10)


class HttpTransportTest(unittest.TestCase):
    def test_posts_the_retrieve_contract_one_query_at_a_time(self):
        posted = {}

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return json.dumps({"result": [{"errors": []}]}).encode("utf-8")

        def fake_urlopen(request, timeout=None):
            posted["url"] = request.full_url
            posted["body"] = json.loads(request.data.decode("utf-8"))
            return FakeResponse()

        transport = CHECK.HttpTransport("http://127.0.0.1:8130/", topk=3)
        with unittest.mock.patch.object(
            CHECK.urllib.request, "urlopen", side_effect=fake_urlopen
        ):
            payload = transport("cystic fibrosis")

        self.assertEqual(posted["url"], "http://127.0.0.1:8130/retrieve")
        # rewrite:true = what sp_consult sends under prompt_version >= 3 (the policy)
        self.assertEqual(posted["body"], {"queries": ["cystic fibrosis"], "topk": 3, "rewrite": True})
        self.assertEqual(payload, {"result": [{"errors": []}]})


class HttpTransportRewriteFlagTest(unittest.TestCase):
    def _post(self, transport):
        posted = {}

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return json.dumps({"result": [{"errors": []}]}).encode("utf-8")

        def fake_urlopen(request, timeout=None):
            posted["body"] = json.loads(request.data.decode("utf-8"))
            return FakeResponse()

        with unittest.mock.patch.object(
            CHECK.urllib.request, "urlopen", side_effect=fake_urlopen
        ):
            transport("q")
        return posted["body"]

    def test_no_rewrite_sends_the_pre_v6_shape(self):
        body = self._post(CHECK.HttpTransport("http://127.0.0.1:8130", topk=3, rewrite=False))
        self.assertEqual(body, {"queries": ["q"], "topk": 3})

    def test_parity_checks_compare_two_servers_byte_for_byte(self):
        same = CHECK.parity_checks(["a", "b"], lambda q: {"r": q}, lambda q: {"r": q})
        self.assertTrue(all(o["same"] for o in same))
        self.assertIn("2/2 queries byte-identical", CHECK.format_parity(same))
        diff = CHECK.parity_checks(["a"], lambda q: {"r": [1, 2]}, lambda q: {"r": [2, 1]})
        self.assertFalse(diff[0]["same"])
        self.assertTrue(diff[0]["diff"])
        self.assertIn("-> FAIL", CHECK.format_parity(diff))


if __name__ == "__main__":
    unittest.main()
