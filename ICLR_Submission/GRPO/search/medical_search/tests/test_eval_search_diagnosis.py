import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
spec = importlib.util.spec_from_file_location(
    "eval_search_diagnosis", SCRIPTS / "eval_search_diagnosis.py"
)
EVAL = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = EVAL
spec.loader.exec_module(EVAL)


class ParseActionTest(unittest.TestCase):
    def test_answer_tag_wins_over_search_tag(self):
        kind, payload = EVAL.parse_action(
            "<search>ignored</search> ... <answer>Fabry disease</answer>"
        )
        self.assertEqual((kind, payload), ("answer", "Fabry disease"))

    def test_search_tag_extracts_query(self):
        kind, payload = EVAL.parse_action(
            "I should look this up. <search>fatigable ptosis\ndiplopia</search>"
        )
        self.assertEqual((kind, payload), ("search", "fatigable ptosis diplopia"))

    def test_untagged_text_is_treated_as_answer(self):
        kind, payload = EVAL.parse_action("Most likely myasthenia gravis.")
        self.assertEqual(kind, "answer")
        self.assertIn("myasthenia gravis", payload)


class DiagnosisMatchTest(unittest.TestCase):
    PROFILE = {"diagnosis": "Erdheim-Chester Disease", "orpha_name": "Erdheim-Chester disease"}

    def test_gold_inside_prediction_matches(self):
        self.assertTrue(
            EVAL.diagnosis_match(
                "final diagnosis: Erdheim-Chester disease (ECD)", self.PROFILE
            )
        )

    def test_partial_prediction_needs_most_of_the_gold_term(self):
        self.assertTrue(EVAL.diagnosis_match("erdheim chester", self.PROFILE))
        self.assertFalse(EVAL.diagnosis_match("Chester", self.PROFILE))
        self.assertFalse(EVAL.diagnosis_match("disease", self.PROFILE))

    def test_no_prediction_never_matches(self):
        self.assertFalse(EVAL.diagnosis_match("", self.PROFILE))


class ArmSTest(unittest.TestCase):
    def test_search_then_answer_conversation_flow(self):
        replies = iter([
            "thinking <search>fatigable ptosis differential</search>",
            "based on evidence <answer>Myasthenia gravis</answer>",
        ])

        class FakeModel:
            def chat(self, conversations, max_new=0, desc=""):
                return [next(replies)]

        class FakeSession:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.used = 0
                self.searches = []
                self.errors = []

            def search(self, query):
                self.used += 1
                self.searches.append({"query": query})
                return "<information>\n[E1] evidence\n</information>"

        with patch.object(EVAL, "SearchSession", FakeSession):
            outcome = EVAL.run_arm_s(FakeModel(), {"pmcid": "PMC1"})

        self.assertEqual(outcome["prediction"], "Myasthenia gravis")
        self.assertEqual(outcome["n_searches"], 1)
        self.assertEqual(
            outcome["searches"][0]["query"], "fatigable ptosis differential"
        )

    def test_budget_forces_a_final_round(self):
        replies = iter([
            "<search>q1</search>",
            "<search>q2</search>",
            "<search>q3</search>",
            "<answer>Whipple disease</answer>",
        ])

        class FakeModel:
            def chat(self, conversations, max_new=0, desc=""):
                return [next(replies)]

        class FakeSession:
            def __init__(self, **kwargs):
                self.used = 0
                self.searches = []
                self.errors = []

            def search(self, query):
                self.used += 1
                return "<information>\nempty\n</information>"

        with patch.object(EVAL, "SearchSession", FakeSession):
            outcome = EVAL.run_arm_s(FakeModel(), {"pmcid": "PMC2"})

        self.assertEqual(outcome["prediction"], "Whipple disease")
        self.assertEqual(outcome["n_searches"], 3)


if __name__ == "__main__":
    unittest.main()
