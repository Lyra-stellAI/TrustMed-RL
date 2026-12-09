"""Unit tests for scripts/build_wiki_medical_titles.py.

No network: every test either calls a pure function or injects a fake
`request_fn` / patches `urlopen`. The one WDQS-shaped payload used
throughout is a trimmed copy of a real
`application/sparql-results+json` response.
"""

import http.client
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

import scripts.build_wiki_medical_titles as W1


def _select_payload(*urls):
    """A WDQS SELECT ?article response carrying `urls` as sitelinks."""
    return {
        "head": {"vars": ["article"]},
        "results": {
            "bindings": [{"article": {"type": "uri", "value": url}} for url in urls]
        },
    }


def _count_payload(value):
    return {
        "head": {"vars": ["count"]},
        "results": {
            "bindings": [
                {
                    "count": {
                        "datatype": "http://www.w3.org/2001/XMLSchema#integer",
                        "type": "literal",
                        "value": str(value),
                    }
                }
            ]
        },
    }


def _limit_of(query):
    """The LIMIT the pager put on `query` -- lets a fake request_fn react to
    page size (and pins the query text the real endpoint will receive)."""
    return int(query.rsplit("LIMIT", 1)[1].split()[0])


def _offset_of(query):
    return int(query.rsplit("OFFSET", 1)[1].split()[0])


class SitelinkTitleTests(unittest.TestCase):
    def test_underscores_become_spaces(self):
        self.assertEqual(
            W1.title_from_sitelink("https://en.wikipedia.org/wiki/Myasthenia_gravis"),
            "Myasthenia gravis",
        )

    def test_percent_escapes_are_decoded(self):
        self.assertEqual(
            W1.title_from_sitelink("https://en.wikipedia.org/wiki/Crohn%27s_disease"),
            "Crohn's disease",
        )

    def test_unicode_percent_escapes_decode_to_utf8(self):
        self.assertEqual(
            W1.title_from_sitelink(
                "https://en.wikipedia.org/wiki/Guillain%E2%80%93Barr%C3%A9_syndrome"
            ),
            "Guillain–Barré syndrome",
        )

    def test_encoded_underscore_stays_an_underscore(self):
        # %5F is a LITERAL underscore in the title, not the URL's
        # space-encoding, so the underscore->space swap must happen on the
        # still-encoded string (before unquote), never after it.
        self.assertEqual(
            W1.title_from_sitelink("https://en.wikipedia.org/wiki/A%5FB_c"),
            "A_B c",
        )

    def test_encoded_space_decodes_to_space(self):
        self.assertEqual(
            W1.title_from_sitelink("https://en.wikipedia.org/wiki/Type%202%20diabetes"),
            "Type 2 diabetes",
        )

    def test_non_wiki_url_or_empty_is_tolerated(self):
        self.assertEqual(W1.title_from_sitelink(""), "")
        self.assertEqual(W1.title_from_sitelink(None), "")


class SparqlParsingTests(unittest.TestCase):
    def test_parse_titles_from_bindings(self):
        payload = _select_payload(
            "https://en.wikipedia.org/wiki/Asthma",
            "https://en.wikipedia.org/wiki/Cystic_fibrosis",
        )
        self.assertEqual(W1.parse_titles(payload), ["Asthma", "Cystic fibrosis"])

    def test_parse_titles_of_empty_result_is_empty(self):
        self.assertEqual(W1.parse_titles(_select_payload()), [])
        self.assertEqual(W1.parse_titles({}), [])

    def test_parse_count(self):
        self.assertEqual(W1.parse_count(_count_payload(12345)), 12345)

    def test_parse_count_of_empty_result_raises(self):
        # An empty COUNT result means the query did not run as intended --
        # silently reporting 0 would trip the "count > 0" gate as if the
        # class were genuinely empty, hiding the real (query-shape) fault.
        with self.assertRaises(W1.SparqlError):
            W1.parse_count(_select_payload())

    def test_binding_count_counts_rows_not_titles(self):
        # The pager's "was this a full page?" test must count BINDINGS: a
        # binding whose sitelink yields no title would otherwise shorten the
        # page and stop paging early, silently truncating a big class.
        payload = _select_payload("https://en.wikipedia.org/wiki/Asthma", "")
        self.assertEqual(len(W1.sparql_bindings(payload)), 2)
        self.assertEqual(W1.parse_titles(payload), ["Asthma"])


class QueryShapeTests(unittest.TestCase):
    def test_instance_query_uses_p31_p279_and_enwiki_sitelink(self):
        query = W1.build_select_query("Q12136", W1.TRAVERSAL_INSTANCE, 100, 200)
        self.assertIn("?item wdt:P31/wdt:P279* wd:Q12136", query)
        self.assertIn("?article schema:about ?item", query)
        self.assertIn("schema:isPartOf <https://en.wikipedia.org/>", query)
        self.assertIn("SELECT ?article", query)
        self.assertEqual(_limit_of(query), 100)
        self.assertEqual(_offset_of(query), 200)

    def test_taxon_query_uses_parent_taxon_chain(self):
        query = W1.build_select_query("Q10876", W1.TRAVERSAL_TAXON, 10, 0)
        self.assertIn("?item wdt:P171* wd:Q10876", query)
        self.assertNotIn("P31", query)
        self.assertIn("schema:isPartOf <https://en.wikipedia.org/>", query)

    def test_subclass_query_uses_the_bare_p279_chain(self):
        # The traversal the original build was missing: Wikidata models most
        # specific diseases/drugs as SUBCLASSES of their parent concept, not
        # as instances of it, so P31/P279* alone reaches only a fraction.
        query = W1.build_select_query("Q12136", W1.TRAVERSAL_SUBCLASS, 10, 0)
        self.assertIn("?item wdt:P279* wd:Q12136", query)
        self.assertNotIn("P31", query)
        self.assertIn("schema:isPartOf <https://en.wikipedia.org/>", query)

    def test_count_query_counts_distinct_articles(self):
        # COUNT(*) counts SOLUTIONS -- an item reachable by several P279
        # paths matches several times (measured: +8.3% on Q12136), which
        # would corrupt the titles-vs-count coverage instrument since the
        # SELECT side dedups into a set.
        query = W1.build_count_query("Q764", W1.TRAVERSAL_TAXON)
        self.assertIn("SELECT (COUNT(DISTINCT ?article) AS ?count)", query)
        self.assertNotIn("COUNT(*)", query)
        self.assertIn("?item wdt:P171* wd:Q764", query)
        self.assertIn("schema:isPartOf <https://en.wikipedia.org/>", query)
        self.assertNotIn("LIMIT", query)

    def test_every_configured_class_is_sitelink_joined(self):
        for entry in W1.class_plan():
            with self.subTest(qid=entry.qid, traversal=entry.traversal_name):
                for query in (
                    W1.build_count_query(entry.qid, entry.traversal),
                    W1.build_select_query(entry.qid, entry.traversal, 1, 0),
                ):
                    self.assertIn("schema:about ?item", query)
                    self.assertIn("schema:isPartOf <https://en.wikipedia.org/>", query)

    def test_class_plan_covers_the_planned_qids(self):
        self.assertEqual(
            [qid for qid, _label in W1.INSTANCE_CLASSES],
            [
                "Q12136", "Q169872", "Q112965645", "Q179630", "Q1441305",
                "Q12140", "Q4936952", "Q796194", "Q2671652", "Q930752",
            ],
        )
        self.assertEqual(
            [qid for qid, _label in W1.TAXON_CLASSES], ["Q10876", "Q808", "Q764"]
        )

    def test_every_ontology_class_is_queried_with_both_traversals(self):
        plan = W1.class_plan()
        self.assertEqual(len(plan), 2 * len(W1.INSTANCE_CLASSES) + len(W1.TAXON_CLASSES))

        by_qid = {}
        for entry in plan:
            by_qid.setdefault(entry.qid, []).append(entry.traversal_name)
        for qid, _label in W1.INSTANCE_CLASSES:
            self.assertEqual(by_qid[qid], ["P31/P279*", "P279*"], qid)
        for qid, _label in W1.TAXON_CLASSES:
            # Organisms stay P171*-only -- the ontology shapes reach ~0 taxa.
            self.assertEqual(by_qid[qid], ["P171*"], qid)

    def test_plan_entries_carry_their_gate_bucket(self):
        buckets = {entry.qid: entry.bucket for entry in W1.class_plan()}
        self.assertEqual(buckets["Q12136"], "instance")
        self.assertEqual(buckets["Q10876"], "taxon")


class PagingTests(unittest.TestCase):
    def test_pages_until_a_short_page_and_advances_offset(self):
        seen = []

        def request_fn(query):
            seen.append((_limit_of(query), _offset_of(query)))
            offset = _offset_of(query)
            urls = [
                f"https://en.wikipedia.org/wiki/T{offset + i}"
                for i in range(2 if offset < 4 else 1)
            ]
            return _select_payload(*urls)

        titles, failed = W1.fetch_class_titles(
            "Q1", W1.TRAVERSAL_INSTANCE, request_fn, page_size=2, min_page_size=1
        )

        self.assertFalse(failed)
        self.assertEqual(seen, [(2, 0), (2, 2), (2, 4)])
        self.assertEqual(titles, {"T0", "T1", "T2", "T3", "T4"})

    def test_page_size_halves_on_timeout_then_completes(self):
        seen = []

        def request_fn(query):
            limit = _limit_of(query)
            seen.append(limit)
            if limit > 2:
                raise W1.SparqlError(f"timeout at LIMIT {limit}")
            offset = _offset_of(query)
            count = 2 if offset == 0 else 1
            return _select_payload(
                *[f"https://en.wikipedia.org/wiki/T{offset + i}" for i in range(count)]
            )

        titles, failed = W1.fetch_class_titles(
            "Q1", W1.TRAVERSAL_INSTANCE, request_fn, page_size=8, min_page_size=2
        )

        self.assertFalse(failed)
        # 8 and 4 time out, 2 works and is KEPT for the rest of the class.
        self.assertEqual(seen, [8, 4, 2, 2])
        self.assertEqual(titles, {"T0", "T1", "T2"})

    def test_page_size_floors_and_class_fails_after_five_failures(self):
        seen = []

        def request_fn(query):
            seen.append(_limit_of(query))
            raise W1.SparqlError("always down")

        titles, failed = W1.fetch_class_titles(
            "Q1",
            W1.TRAVERSAL_INSTANCE,
            request_fn,
            page_size=200_000,
            min_page_size=25_000,
            max_consecutive_failures=5,
        )

        self.assertTrue(failed)
        self.assertEqual(titles, set())
        self.assertEqual(seen, [200_000, 100_000, 50_000, 25_000, 25_000])

    def test_a_success_resets_the_failure_counter(self):
        calls = []

        def request_fn(query):
            calls.append(_limit_of(query))
            # Fail 4 times, serve a FULL page, fail 4 more, serve a short
            # page: 8 failures but never 5 in a row, so the class must NOT
            # be marked failed and must keep every title it did collect.
            if len(calls) in (1, 2, 3, 4, 6, 7, 8, 9):
                raise W1.SparqlError("flaky")
            offset = _offset_of(query)
            count = 2 if offset == 0 else 1
            return _select_payload(
                *[f"https://en.wikipedia.org/wiki/T{offset + i}" for i in range(count)]
            )

        titles, failed = W1.fetch_class_titles(
            "Q1", W1.TRAVERSAL_INSTANCE, request_fn, page_size=8, min_page_size=2
        )

        self.assertFalse(failed)
        self.assertEqual(len(calls), 10)
        self.assertEqual(titles, {"T0", "T1", "T2"})

    def test_defaults_match_the_planned_page_sizes(self):
        self.assertEqual(W1.PAGE_SIZE, 200_000)
        self.assertEqual(W1.MIN_PAGE_SIZE, 25_000)
        self.assertEqual(W1.MAX_CONSECUTIVE_FAILURES, 5)


class MergeDedupTests(unittest.TestCase):
    """`fetch_all` is where the two ontology traversals become a union."""

    def _request_fn(self, by_traversal, counts=None, fail=()):
        """A fake WDQS: answers COUNT and SELECT out of `by_traversal`,
        keyed by the traversal fragment present in the query text."""

        def request_fn(query):
            for fragment, urls in by_traversal.items():
                if fragment not in query:
                    continue
                if fragment in fail:
                    raise W1.SparqlError("down")
                if "COUNT" in query:
                    if counts is not None and counts.get(fragment) is None:
                        raise W1.SparqlError("count down")
                    value = counts[fragment] if counts else len(urls)
                    return _count_payload(value)
                # One short page ends the class immediately.
                return _select_payload(*urls)
            raise AssertionError(f"unexpected query: {query}")

        return request_fn

    def test_the_two_ontology_traversals_are_unioned_not_replaced(self):
        # Neither traversal is a superset of the other, and they overlap:
        # exactly the shape the client-side set-merge exists for.
        plan = [
            W1.PlanEntry("Q12136", "disease", W1.TRAVERSAL_INSTANCE, "P31/P279*", "instance"),
            W1.PlanEntry("Q12136", "disease", W1.TRAVERSAL_SUBCLASS, "P279*", "instance"),
        ]
        request_fn = self._request_fn({
            "?item wdt:P31/wdt:P279* wd:Q12136": [
                "https://en.wikipedia.org/wiki/Asthma",
                "https://en.wikipedia.org/wiki/Cystic_fibrosis",
            ],
            "?item wdt:P279* wd:Q12136": [
                "https://en.wikipedia.org/wiki/Cystic_fibrosis",   # in both
                "https://en.wikipedia.org/wiki/Down_syndrome",     # subclass only
            ],
        })

        titles, rows = W1.fetch_all(request_fn, plan=plan)

        self.assertEqual(titles, {"Asthma", "Cystic fibrosis", "Down syndrome"})
        self.assertEqual([row.traversal_name for row in rows], ["P31/P279*", "P279*"])
        self.assertEqual([row.count for row in rows], [2, 2])
        self.assertEqual([row.failed for row in rows], [False, False])

    def test_a_failed_traversal_is_recorded_without_losing_the_other(self):
        plan = [
            W1.PlanEntry("Q12136", "disease", W1.TRAVERSAL_INSTANCE, "P31/P279*", "instance"),
            W1.PlanEntry("Q12136", "disease", W1.TRAVERSAL_SUBCLASS, "P279*", "instance"),
        ]
        request_fn = self._request_fn(
            {
                "?item wdt:P31/wdt:P279* wd:Q12136": ["https://en.wikipedia.org/wiki/Asthma"],
                "?item wdt:P279* wd:Q12136": ["https://en.wikipedia.org/wiki/Down_syndrome"],
            },
            fail=("?item wdt:P279* wd:Q12136",),
        )

        titles, rows = W1.fetch_all(request_fn, plan=plan)

        self.assertEqual(titles, {"Asthma"})
        self.assertEqual([row.failed for row in rows], [False, True])
        self.assertIsNone(rows[1].count)

    def test_a_failed_count_records_none_not_zero(self):
        plan = [W1.PlanEntry("Q764", "fungi", W1.TRAVERSAL_TAXON, "P171*", "taxon")]
        request_fn = self._request_fn(
            {"?item wdt:P171* wd:Q764": ["https://en.wikipedia.org/wiki/Candida"]},
            counts={"?item wdt:P171* wd:Q764": None},
        )

        titles, rows = W1.fetch_all(request_fn, plan=plan)

        self.assertEqual(titles, {"Candida"})
        self.assertIsNone(rows[0].count)
        self.assertFalse(rows[0].failed)


def _instance(qid, count, failed=False, traversal="P31/P279*"):
    return W1.ClassRow(qid, "label", traversal, "instance", count, failed)


def _taxon(qid, count, failed=False):
    return W1.ClassRow(qid, "label", "P171*", "taxon", count, failed)


def _healthy_rows():
    """One ontology class reached by both traversals plus one organism
    class -- the minimal all-gates-pass shape."""
    return [
        _instance("Q12136", 3_000),
        _instance("Q12136", 12_000, traversal="P279*"),
        _taxon("Q10876", 6_000),
    ]


class GateTests(unittest.TestCase):
    def _gates(self, rows, total):
        return {gate.name: gate.ok for gate in W1.evaluate_gates(rows, total)}

    def test_all_gates_pass_on_healthy_counts(self):
        gates = self._gates(_healthy_rows(), 40_000)
        self.assertTrue(all(gates.values()), gates)

    def test_class_dead_in_both_traversals_fails(self):
        rows = _healthy_rows() + [
            _instance("Q930752", 0),
            _instance("Q930752", 0, traversal="P279*"),
        ]
        self.assertFalse(self._gates(rows, 80_000)["ontology_classes_nonzero"])

    def test_class_alive_in_only_one_traversal_passes(self):
        # The whole point of the union: a class legitimately reached only as
        # subclasses (or only as instances) is not a defect.
        rows = _healthy_rows() + [
            _instance("Q2671652", 0),
            _instance("Q2671652", 900, traversal="P279*"),
        ]
        self.assertTrue(self._gates(rows, 80_000)["ontology_classes_nonzero"])

    def test_errored_count_never_counts_as_alive(self):
        # A COUNT that never returned records None, not 0 -- it must not
        # satisfy "this traversal reached something".
        rows = [
            _instance("Q12136", None),
            _instance("Q12136", None, traversal="P279*"),
            _taxon("Q10876", 6_000),
        ]
        self.assertFalse(self._gates(rows, 80_000)["ontology_classes_nonzero"])

    def test_broken_p171_traversal_fails_the_organism_gate(self):
        rows = [
            _instance("Q12136", 3_000),
            _instance("Q12136", 12_000, traversal="P279*"),
            _taxon("Q10876", 0), _taxon("Q808", 0), _taxon("Q764", 0),
        ]
        gates = self._gates(rows, 80_000)
        self.assertFalse(gates["organisms_cumulative"])
        self.assertTrue(gates["ontology_classes_nonzero"])

    def test_organism_gate_is_cumulative_not_per_class(self):
        rows = [
            _instance("Q12136", 3_000),
            _taxon("Q10876", 4_000), _taxon("Q808", 1_500), _taxon("Q764", 0),
        ]
        self.assertTrue(self._gates(rows, 80_000)["organisms_cumulative"])

    def test_total_titles_gate(self):
        self.assertFalse(self._gates(_healthy_rows(), 39_999)["total_titles"])
        self.assertTrue(self._gates(_healthy_rows(), 40_000)["total_titles"])

    def test_gate_thresholds_match_the_plan(self):
        self.assertEqual(W1.ORGANISM_MIN_TOTAL, 5_000)
        self.assertEqual(W1.TOTAL_TITLES_MIN, 40_000)


class NoClassFailedGateTests(unittest.TestCase):
    """A truncated list must never look like a complete one: an abandoned
    pair used to pass every other gate as long as the totals happened to
    clear."""

    def _gate(self, rows):
        gates = {gate.name: gate for gate in W1.evaluate_gates(rows, 80_000)}
        return gates["no_class_failed"]

    def test_passes_when_every_pair_completed(self):
        self.assertTrue(self._gate(_healthy_rows()).ok)

    def test_fails_on_abandoned_paging(self):
        rows = _healthy_rows() + [_instance("Q4936952", 500_000, failed=True)]
        gate = self._gate(rows)
        self.assertFalse(gate.ok)
        self.assertIn("Q4936952", gate.detail)
        self.assertIn("paging", gate.detail)

    def test_fails_on_a_missing_count(self):
        rows = _healthy_rows() + [_instance("Q796194", None)]
        gate = self._gate(rows)
        self.assertFalse(gate.ok)
        self.assertIn("Q796194", gate.detail)
        self.assertIn("count", gate.detail)

    def test_fails_on_a_missing_taxon_count_even_when_totals_clear(self):
        # The exact hole this gate closes: the organism gate sums the
        # OTHER taxa past its floor, so nothing else notices.
        rows = _healthy_rows() + [_taxon("Q764", None)]
        gates = {gate.name: gate.ok for gate in W1.evaluate_gates(rows, 80_000)}
        self.assertTrue(gates["organisms_cumulative"])
        self.assertTrue(gates["ontology_classes_nonzero"])
        self.assertTrue(gates["total_titles"])
        self.assertFalse(gates["no_class_failed"])

    def test_names_the_traversal_that_failed(self):
        rows = _healthy_rows() + [
            _instance("Q12140", 100, failed=True, traversal="P279*")
        ]
        self.assertIn("Q12140:P279*", self._gate(rows).detail)


class OutputFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "wikipedia" / "medical_titles.txt"

    def tearDown(self):
        try:
            self.tmp.cleanup()
        except (OSError, PermissionError):
            pass

    def test_header_carries_every_class_traversal_count(self):
        header = W1.build_header(
            "https://query.wikidata.org/sparql",
            [
                _instance("Q12136", 3_000),
                _instance("Q12136", 12_000, traversal="P279*"),
                _taxon("Q10876", 6_000),
            ],
            36_000,
            True,
        )
        # Both traversals of a class are separately attributable.
        self.assertIn("# class Q12136 label P31/P279* 3000", header)
        self.assertIn("# class Q12136 label P279* 12000", header)
        self.assertIn("# class Q10876 label P171* 6000", header)
        self.assertIn("# total 36000", header)
        self.assertTrue(all(line.startswith("#") for line in header))

    def test_header_marks_failed_and_errored_pairs(self):
        header = W1.build_header(
            "e", [_taxon("Q808", 900, failed=True), _taxon("Q764", None)], 1, True
        )
        self.assertIn("# class Q808 label P171* FAILED", header)
        self.assertIn("# class Q764 label P171* ERROR", header)

    def test_header_records_the_gate_verdict(self):
        rows = [_taxon("Q10876", 6_000)]
        self.assertIn("# gates PASS", W1.build_header("e", rows, 40_000, True))
        self.assertIn("# gates FAIL", W1.build_header("e", rows, 1, False))

    def test_gate_verdict_line_survives_the_write(self):
        # The consumer (corpus_build_wikipedia_medical.load_titles) reads
        # this line off the file, so it has to be there after the write, not
        # just in the returned list.
        W1.write_titles(
            self.path, W1.build_header("e", [_taxon("Q10876", 1)], 1, False), {"Asthma"}
        )
        lines = self.path.read_text(encoding="utf-8").splitlines()
        self.assertIn("# gates FAIL", lines)
        self.assertEqual(lines[-1], "Asthma")

    def test_write_titles_puts_sorted_unique_titles_after_the_header(self):
        W1.write_titles(
            self.path, ["# class Q1 disease 3"], {"Cystic fibrosis", "Asthma", "Asthma"}
        )
        text = self.path.read_bytes().decode("utf-8")
        self.assertEqual(
            text.split("\n"), ["# class Q1 disease 3", "Asthma", "Cystic fibrosis", ""]
        )
        # LF, never CRLF: this file is written on Windows, consumed on the
        # Linux build box, and its sha256 is recorded in the corpus manifest.
        self.assertNotIn(b"\r", self.path.read_bytes())

    def test_write_titles_is_atomic_and_leaves_no_tmp_files(self):
        W1.write_titles(self.path, ["# a"], {"Asthma"})
        W1.write_titles(self.path, ["# b"], {"Beriberi"})
        self.assertEqual(
            self.path.read_text(encoding="utf-8").splitlines(), ["# b", "Beriberi"]
        )
        self.assertEqual([p.name for p in self.path.parent.iterdir()], [self.path.name])

    def test_failed_write_does_not_clobber_the_previous_file(self):
        W1.write_titles(self.path, ["# a"], {"Asthma"})
        with self.assertRaises(TypeError):
            W1.write_titles(self.path, ["# b"], {"Beriberi", 42})
        self.assertEqual(
            self.path.read_text(encoding="utf-8").splitlines(), ["# a", "Asthma"]
        )
        self.assertEqual([p.name for p in self.path.parent.iterdir()], [self.path.name])


class RequestTests(unittest.TestCase):
    """sparql_request's retry/etiquette behaviour, urlopen fully mocked."""

    def _response(self, payload):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(payload).encode()
        return response

    def test_returns_parsed_json_and_sends_required_headers(self):
        with patch.object(W1._LIMITER, "wait"), patch.object(
            W1.urllib.request, "urlopen", return_value=self._response(_count_payload(7))
        ) as urlopen:
            payload = W1.sparql_request("SELECT 1", endpoint="http://x/sparql", timeout=90)

        self.assertEqual(W1.parse_count(payload), 7)
        request = urlopen.call_args.args[0]
        self.assertEqual(request.get_header("User-agent"), W1.USER_AGENT)
        self.assertEqual(request.get_header("Accept"), "application/sparql-results+json")
        self.assertIn("amberwxz98@gmail.com", W1.USER_AGENT)
        self.assertIn("format=json", request.full_url)
        self.assertEqual(urlopen.call_args.kwargs["timeout"], 90)

    def test_retries_5xx_then_succeeds(self):
        error = urllib.error.HTTPError("u", 503, "busy", {}, None)
        with patch.object(W1._LIMITER, "wait"), patch.object(
            W1, "_retry_delay", return_value=0
        ), patch.object(W1.time, "sleep"), patch.object(
            W1.urllib.request,
            "urlopen",
            side_effect=[error, self._response(_count_payload(3))],
        ) as urlopen:
            payload = W1.sparql_request("SELECT 1", attempts=3)

        self.assertEqual(W1.parse_count(payload), 3)
        self.assertEqual(urlopen.call_count, 2)

    def test_retries_429_and_network_errors(self):
        with patch.object(W1._LIMITER, "wait"), patch.object(
            W1, "_retry_delay", return_value=0
        ), patch.object(W1.time, "sleep"), patch.object(
            W1.urllib.request,
            "urlopen",
            side_effect=[
                urllib.error.HTTPError("u", 429, "slow down", {}, None),
                http.client.RemoteDisconnected("closed"),
                self._response(_count_payload(1)),
            ],
        ) as urlopen:
            W1.sparql_request("SELECT 1", attempts=3)

        self.assertEqual(urlopen.call_count, 3)

    def test_exhausted_attempts_raise_sparql_error_for_the_pager(self):
        # The pager only halves its page on SparqlError, so a raw HTTPError
        # escaping here would abort the whole run instead of degrading.
        with patch.object(W1._LIMITER, "wait"), patch.object(
            W1, "_retry_delay", return_value=0
        ), patch.object(W1.time, "sleep"), patch.object(
            W1.urllib.request,
            "urlopen",
            side_effect=urllib.error.HTTPError("u", 500, "timeout", {}, None),
        ) as urlopen:
            with self.assertRaises(W1.SparqlError):
                W1.sparql_request("SELECT 1", attempts=2)

        self.assertEqual(urlopen.call_count, 2)

    def test_non_retryable_status_raises_sparql_error_immediately(self):
        with patch.object(W1._LIMITER, "wait"), patch.object(
            W1.urllib.request,
            "urlopen",
            side_effect=urllib.error.HTTPError("u", 400, "bad query", {}, None),
        ) as urlopen:
            with self.assertRaises(W1.SparqlError):
                W1.sparql_request("SELECT bogus", attempts=4)

        self.assertEqual(urlopen.call_count, 1)

    def test_rate_limiter_is_waited_on_every_attempt(self):
        with patch.object(W1._LIMITER, "wait") as wait, patch.object(
            W1, "_retry_delay", return_value=0
        ), patch.object(W1.time, "sleep"), patch.object(
            W1.urllib.request,
            "urlopen",
            side_effect=[
                urllib.error.HTTPError("u", 503, "busy", {}, None),
                self._response(_count_payload(1)),
            ],
        ):
            W1.sparql_request("SELECT 1", attempts=3)

        self.assertEqual(wait.call_count, 2)
        # >= 1s between requests (WDQS etiquette) == <= 1 request/second.
        self.assertLessEqual(wait.call_args.args[0], 1.0)


if __name__ == "__main__":
    unittest.main()
