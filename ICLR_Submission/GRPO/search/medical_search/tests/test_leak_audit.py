"""Unit coverage for scripts/leak_audit.py (Task W5).

Everything here runs on stub `search_fn`s and a tiny synthetic parquet: no
corpus registration, no index/mmap opens, no network. `run_audit` takes its
sources and its pmcid->pmid map as arguments precisely so the gate logic can
be exercised without any of that (`main` is the only thing that registers).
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


AUDIT = _load("leak_audit")


# --- fixtures --------------------------------------------------------------


def make_profile(pmcid="PMC1", diagnosis="", orpha_name="", demographics=None,
                 chief_complaint=(), history=()):
    """An OSCE profile row shaped like profiles.parquet (OSCE_Examination is
    a JSON *string* there, which is what the real loader hands us)."""

    actor = {}
    if demographics:
        actor["Demographics"] = {"atomic_fact": demographics}
    if chief_complaint:
        actor["Chief_Complaint"] = [{"atomic_fact": f} for f in chief_complaint]
    if history:
        actor["History_of_Present_Illness"] = [{"atomic_fact": f} for f in history]
    return {
        "pmcid": pmcid,
        "diagnosis": diagnosis,
        "orpha_name": orpha_name,
        "OSCE_Examination": json.dumps({
            "Objective_for_Doctor": "never reaches a query",
            "Patient_Actor": actor,
        }),
    }


# A profile whose template query is exactly 12 + 2 = 14 words, so both halves
# clear the 3-word floor.
FULL_PROFILE = make_profile(
    pmcid="PMC1",
    diagnosis="acute cholecystitis",
    orpha_name="gallbladder inflammation",
    demographics="51-year-old female",
    chief_complaint=("acute right upper abdominal pain",),
    history=("pain radiates to the right shoulder",),
)


def stub_source(items=(), translate=None, leak=False):
    """A `search_fn`-shaped stub with the real response schema.

    `translate` is the pmcid->pmid map the real pubmed source applies to
    `exclude_pmcids`; `leak=True` makes the stub ignore exclusions entirely
    (a broken anti-leak mechanism), which is what Gate A must catch.
    """

    translate = dict(translate or {})
    documents = [
        {"pmid": str(item["pmid"]), "title": item.get("title", ""), "source": "PubMed"}
        for item in items
    ]

    def search_fn(query, limit=15, exclude_pmcids=(), exclude_pmids=()):
        blocked = set()
        if not leak:
            blocked = {str(pmid) for pmid in exclude_pmids if pmid}
            for pmcid in exclude_pmcids:
                translated = translate.get(pmcid)
                if translated:
                    blocked.add(str(translated))
        excluded = [doc for doc in documents if doc["pmid"] in blocked]
        results = [doc for doc in documents if doc["pmid"] not in blocked][:limit]
        return {"results": results, "excluded_results": excluded}

    return search_fn


# --- query construction ----------------------------------------------------


class AuditQueriesTest(unittest.TestCase):
    def test_builds_the_template_query_plus_both_halves(self):
        queries = AUDIT.audit_queries(FULL_PROFILE)

        self.assertEqual(len(queries), 3)
        self.assertTrue(queries[0].endswith("differential diagnosis"))
        self.assertEqual(len(queries[0].split()), 14)  # 12 fact words + 2
        # q2/q3 partition q1's words in order, nothing added or dropped.
        self.assertEqual(f"{queries[1]} {queries[2]}", queries[0])
        self.assertEqual(len(queries[1].split()), 7)
        self.assertEqual(len(queries[2].split()), 7)

    def test_never_leaks_gold_into_a_query(self):
        queries = AUDIT.audit_queries(FULL_PROFILE)

        for query in queries:
            self.assertNotIn("cholecystitis", query)
            self.assertNotIn("never reaches", query)

    def test_skips_halves_shorter_than_three_words(self):
        # "fatigable ptosis differential diagnosis" -> halves of 2 words each.
        profile = make_profile(chief_complaint=("fatigable ptosis",))

        queries = AUDIT.audit_queries(profile)

        self.assertEqual(queries, ["fatigable ptosis differential diagnosis"])

    def test_keeps_halves_of_exactly_three_words(self):
        # 4 fact words + 2 -> 6 words -> two 3-word halves.
        profile = make_profile(chief_complaint=("painless monocular vision loss",))

        queries = AUDIT.audit_queries(profile)

        self.assertEqual(len(queries), 3)
        self.assertEqual(len(queries[1].split()), 3)
        self.assertEqual(len(queries[2].split()), 3)

    def test_no_patient_facts_yields_no_queries(self):
        self.assertEqual(AUDIT.audit_queries(make_profile()), [])

    def test_honors_max_words(self):
        queries = AUDIT.audit_queries(FULL_PROFILE, max_words=4)

        self.assertEqual(len(queries[0].split()), 6)


# --- Gate A ----------------------------------------------------------------


class GateATest(unittest.TestCase):
    MAP = {"PMC1": "111"}

    def _run(self, search_fns, profiles=(FULL_PROFILE,), pmid_map=None):
        return AUDIT.run_audit(
            list(profiles),
            search_fns,
            self.MAP if pmid_map is None else pmid_map,
            log=lambda *_args, **_kwargs: None,
        )

    def test_violation_when_the_gold_pmid_survives_exclusions(self):
        leaky = stub_source(
            items=[{"pmid": "111", "title": "case report"}],
            translate=self.MAP,
            leak=True,
        )

        report = self._run({"pubmed_local": leaky})

        self.assertFalse(report["gate_a"]["pass"])
        violations = report["gate_a"]["violations"]
        self.assertEqual(len(violations), 3)  # one per query
        self.assertEqual(violations[0]["pmcid"], "PMC1")
        self.assertEqual(violations[0]["pmid"], "111")
        self.assertEqual(violations[0]["source"], "pubmed_local")
        self.assertEqual(violations[0]["rank"], 1)
        self.assertIn("differential diagnosis", violations[0]["query"])

    def test_passes_and_counts_hits_that_land_in_excluded_results(self):
        working = stub_source(
            items=[{"pmid": "111", "title": "case report"}],
            translate=self.MAP,
        )

        report = self._run({"pubmed_local": working})

        self.assertTrue(report["gate_a"]["pass"])
        self.assertEqual(report["gate_a"]["violations"], [])
        self.assertEqual(report["gate_a"]["excluded_hits"], 3)  # one per query

    def test_unresolved_pmcid_is_a_hard_failure(self):
        working = stub_source(items=[{"pmid": "111"}], translate=self.MAP)

        report = self._run({"pubmed_local": working}, pmid_map={})

        self.assertFalse(report["gate_a"]["pass"])
        self.assertEqual(report["gate_a"]["unresolved"], ["PMC1"])
        self.assertEqual(report["gate_a"]["violations"], [])

    def test_gates_look_only_at_pubmed_local(self):
        """A non-pubmed source echoing the pmid is not leakage: only the
        pubmed corpus is keyed by pmid, and only it is gated."""

        report = self._run({
            "pubmed_local": stub_source(items=[{"pmid": "999"}], translate=self.MAP),
            "statpearls_local": stub_source(
                items=[{"pmid": "111", "title": "s"}], translate=self.MAP, leak=True
            ),
        })

        self.assertEqual(report["gate_a"]["violations"], [])
        self.assertTrue(report["gate_a"]["pass"])

    def test_profile_without_queries_is_recorded_not_gated(self):
        report = self._run(
            {"pubmed_local": stub_source(items=[{"pmid": "111"}], translate=self.MAP)},
            profiles=(make_profile(pmcid="PMC1"),),
        )

        self.assertEqual(report["profiles_without_queries"], ["PMC1"])
        self.assertEqual(report["queries"], 0)
        self.assertTrue(report["gate_a"]["pass"])


# --- Gate B (positive control) --------------------------------------------


class GateBTest(unittest.TestCase):
    MAP = {"PMC1": "111"}

    def test_control_hits_when_the_pmid_is_reachable_without_exclusions(self):
        working = stub_source(items=[{"pmid": "111"}], translate=self.MAP)

        report = AUDIT.run_audit(
            [FULL_PROFILE], {"pubmed_local": working}, self.MAP,
            log=lambda *_a, **_k: None,
        )

        self.assertTrue(report["gate_b"]["pass"])
        self.assertEqual(report["gate_b"]["control_hits"], 3)
        self.assertEqual(report["gate_b"]["control_profiles"], 1)
        self.assertTrue(report["gate_a"]["pass"])  # exclusions still working

    def test_fails_when_the_audit_can_never_see_the_pmid(self):
        """No control hit means the audit is blind -- Gate A's pass would be
        vacuous, so this is a hard failure too."""

        blind = stub_source(items=[{"pmid": "222"}], translate=self.MAP)

        report = AUDIT.run_audit(
            [FULL_PROFILE], {"pubmed_local": blind}, self.MAP,
            log=lambda *_a, **_k: None,
        )

        self.assertFalse(report["gate_b"]["pass"])
        self.assertEqual(report["gate_b"]["control_hits"], 0)

    def test_unresolved_profiles_cannot_contribute_a_control_hit(self):
        working = stub_source(items=[{"pmid": "111"}], translate=self.MAP)

        report = AUDIT.run_audit(
            [FULL_PROFILE], {"pubmed_local": working}, {},
            log=lambda *_a, **_k: None,
        )

        self.assertEqual(report["gate_b"]["control_hits"], 0)
        self.assertFalse(report["gate_b"]["pass"])


# --- canary ----------------------------------------------------------------


class CanaryTest(unittest.TestCase):
    MAP = {"PMC1": "111"}

    def _canary(self, items, profile=FULL_PROFILE):
        report = AUDIT.run_audit(
            [profile],
            {"pubmed_local": stub_source(items=items, translate=self.MAP)},
            self.MAP,
            log=lambda *_a, **_k: None,
        )
        return report["canary"]["pubmed_local"]

    def test_fraction_counts_titles_containing_the_gold_diagnosis(self):
        canary = self._canary([
            {"pmid": "1", "title": "Acute Cholecystitis (a case report)"},
            {"pmid": "2", "title": "Biliary colic in adults"},
        ])

        # 3 queries x 2 results = 6 returned results, 3 of them gold-titled.
        self.assertEqual(canary["results"], 6)
        self.assertEqual(canary["diagnosis"]["hits"], 3)
        self.assertEqual(canary["diagnosis"]["results"], 6)
        self.assertAlmostEqual(canary["diagnosis"]["fraction"], 0.5)

    def test_orpha_name_is_scored_separately(self):
        canary = self._canary([
            {"pmid": "1", "title": "Gallbladder inflammation revisited"},
        ])

        self.assertEqual(canary["diagnosis"]["hits"], 0)
        self.assertEqual(canary["orpha_name"]["hits"], 3)
        self.assertAlmostEqual(canary["orpha_name"]["fraction"], 1.0)

    def test_excluded_results_never_count_toward_the_canary(self):
        canary = self._canary([{"pmid": "111", "title": "Acute cholecystitis"}])

        self.assertEqual(canary["results"], 0)
        self.assertEqual(canary["diagnosis"]["fraction"], 0.0)

    def test_missing_gold_term_leaves_that_denominator_empty(self):
        profile = make_profile(
            pmcid="PMC1",
            diagnosis="acute cholecystitis",
            demographics="51-year-old female",
            chief_complaint=("acute right upper abdominal pain",),
        )

        canary = self._canary([{"pmid": "1", "title": "x"}], profile=profile)

        self.assertGreater(canary["diagnosis"]["results"], 0)
        self.assertEqual(canary["orpha_name"]["results"], 0)
        self.assertEqual(canary["orpha_name"]["fraction"], 0.0)

    def test_canary_is_reported_per_source(self):
        report = AUDIT.run_audit(
            [FULL_PROFILE],
            {
                "pubmed_local": stub_source(
                    items=[{"pmid": "1", "title": "Acute cholecystitis"}],
                    translate=self.MAP,
                ),
                "wikipedia_local": stub_source(items=[{"pmid": "2", "title": "Bile"}]),
            },
            self.MAP,
            log=lambda *_a, **_k: None,
        )

        self.assertEqual(sorted(report["canary"]), ["pubmed_local", "wikipedia_local"])
        self.assertEqual(report["canary"]["pubmed_local"]["diagnosis"]["hits"], 3)
        self.assertEqual(report["canary"]["wikipedia_local"]["diagnosis"]["hits"], 0)


# --- searches actually issued ---------------------------------------------


class SearchCallTest(unittest.TestCase):
    def test_each_query_and_source_is_searched_twice(self):
        calls = []

        def recorder(query, limit=15, exclude_pmcids=(), exclude_pmids=()):
            calls.append((query, tuple(exclude_pmcids)))
            return {"results": [], "excluded_results": []}

        AUDIT.run_audit(
            [FULL_PROFILE], {"a": recorder, "b": recorder}, {"PMC1": "111"},
            log=lambda *_a, **_k: None,
        )

        # 3 queries x 2 sources x (exclusions on, exclusions off)
        self.assertEqual(len(calls), 12)
        self.assertEqual(sum(1 for _q, ex in calls if ex == ("PMC1",)), 6)
        self.assertEqual(sum(1 for _q, ex in calls if ex == ()), 6)

    def test_progress_is_logged_on_the_configured_interval(self):
        lines = []
        profiles = [make_profile(pmcid=f"PMC{i}", chief_complaint=("chest pain",))
                    for i in range(4)]

        AUDIT.run_audit(
            profiles, {"a": stub_source()}, {}, progress_every=2, log=lines.append,
        )

        self.assertEqual(len([line for line in lines if "4" in line]), 2)


# --- pandas missing values -------------------------------------------------


class MissingValueTest(unittest.TestCase):
    """profiles.parquet columns are nullable; `str(NaN)` would poison both
    the gold terms and the pmcid if they were not filtered first."""

    def test_text_blanks_every_missing_sentinel(self):
        self.assertEqual(AUDIT._text(None), "")
        self.assertEqual(AUDIT._text(float("nan")), "")
        self.assertEqual(AUDIT._text("  padded  "), "padded")

    def test_nan_orpha_name_is_not_the_gold_term_none(self):
        profile = dict(FULL_PROFILE, orpha_name=float("nan"))

        report = AUDIT.run_audit(
            [profile],
            {"pubmed_local": stub_source(
                items=[{"pmid": "1", "title": "No one has none of this"}]
            )},
            {"PMC1": "111"},
            log=lambda *_a, **_k: None,
        )

        self.assertEqual(report["canary"]["pubmed_local"]["orpha_name"]["results"], 0)
        self.assertEqual(report["canary"]["pubmed_local"]["orpha_name"]["hits"], 0)

    def test_nan_pmcid_is_reported_empty_not_fabricated(self):
        profile = dict(FULL_PROFILE, pmcid=float("nan"))

        report = AUDIT.run_audit(
            [profile], {"pubmed_local": stub_source()}, {"PMC1": "111"},
            log=lambda *_a, **_k: None,
        )

        self.assertEqual(report["gate_a"]["unresolved"], [""])
        self.assertFalse(report["gate_a"]["pass"])


# --- loaders ---------------------------------------------------------------


class LoadPmidMapTest(unittest.TestCase):
    def test_missing_map_raises_pointing_at_the_resolver(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError) as ctx:
                AUDIT.load_pmid_map(Path(directory))

        self.assertIn("resolve_case_pmids", str(ctx.exception))

    def test_values_are_normalized_the_way_the_search_path_normalizes_them(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "pubmed").mkdir()
            (root / "pubmed" / "pmcid_to_pmid.json").write_text(
                json.dumps({"pmc42": 777, "PMC7": "13"}), encoding="utf-8"
            )

            mapping = AUDIT.load_pmid_map(root)

        # int pmids -> str, bare/lowercase pmcids -> canonical PMC-prefixed.
        self.assertEqual(mapping, {"PMC42": "777", "PMC7": "13"})


class LoadProfilesTest(unittest.TestCase):
    def _write_parquet(self, directory, count=20):
        import pandas as pd

        path = Path(directory) / "profiles.parquet"
        pd.DataFrame(
            [
                {
                    "pmcid": f"PMC{i}",
                    "diagnosis": f"disease {i}",
                    "orpha_name": "",
                    "case_report": "a column we never read",
                    "OSCE_Examination": json.dumps(
                        {"Patient_Actor": {"Chief_Complaint": [{"atomic_fact": "pain"}]}}
                    ),
                }
                for i in range(count)
            ]
        ).to_parquet(path)
        return path

    def test_sampling_is_deterministic_for_a_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._write_parquet(directory)

            first = AUDIT.load_profiles(path, sample=5, seed=0)
            again = AUDIT.load_profiles(path, sample=5, seed=0)
            other = AUDIT.load_profiles(path, sample=5, seed=1)

        self.assertEqual(len(first), 5)
        self.assertEqual([row["pmcid"] for row in first],
                         [row["pmcid"] for row in again])
        self.assertNotEqual([row["pmcid"] for row in first],
                            [row["pmcid"] for row in other])

    def test_sample_larger_than_the_file_takes_every_row(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._write_parquet(directory, count=3)

            rows = AUDIT.load_profiles(path, sample=500, seed=0)

        self.assertEqual([row["pmcid"] for row in rows], ["PMC0", "PMC1", "PMC2"])

    def test_rows_carry_what_the_audit_needs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._write_parquet(directory, count=1)

            row = AUDIT.load_profiles(path, sample=1, seed=0)[0]

        self.assertEqual(row["pmcid"], "PMC0")
        self.assertEqual(row["diagnosis"], "disease 0")
        self.assertEqual(AUDIT.audit_queries(row), ["pain differential diagnosis"])


# --- summary ---------------------------------------------------------------


class SummaryTest(unittest.TestCase):
    def test_summary_names_both_gates_and_their_verdicts(self):
        report = {
            "sampled": 2, "queries": 6, "profiles_without_queries": [],
            "gate_a": {"pass": False, "violations": [
                {"pmcid": "PMC1", "pmid": "111", "source": "pubmed_local",
                 "query": "q", "rank": 2}],
                "unresolved": ["PMC9"], "excluded_hits": 4},
            "gate_b": {"pass": True, "control_hits": 5, "control_profiles": 2},
            "canary": {"pubmed_local": {
                "results": 10,
                "diagnosis": {"hits": 1, "results": 10, "fraction": 0.1},
                "orpha_name": {"hits": 0, "results": 0, "fraction": 0.0},
            }},
        }

        summary = AUDIT.format_summary(report)

        self.assertIn("GATE A: FAIL", summary)
        self.assertIn("GATE B: PASS", summary)
        self.assertIn("PMC1", summary)
        self.assertIn("PMC9", summary)
        self.assertIn("pubmed_local", summary)


if __name__ == "__main__":
    unittest.main()
