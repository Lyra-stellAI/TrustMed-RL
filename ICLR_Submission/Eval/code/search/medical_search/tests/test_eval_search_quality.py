import importlib.util
import sys
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
spec = importlib.util.spec_from_file_location(
    "eval_search_quality", SCRIPTS / "eval_search_quality.py"
)
EVAL = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = EVAL
spec.loader.exec_module(EVAL)


class MetricTest(unittest.TestCase):
    def test_normalize_strips_case_punctuation_and_parentheticals(self):
        self.assertEqual(
            EVAL.normalize("Erdheim-Chester Disease (ECD)!"),
            "erdheim chester disease",
        )

    def test_gold_terms_deduplicate(self):
        profile = {"diagnosis": "Fabry Disease", "orpha_name": "FABRY disease"}
        self.assertEqual(EVAL.gold_terms(profile), ["fabry disease"])

    def test_query_metrics_first_hit_rank(self):
        terms = ["fabry disease"]
        ranked = [
            {"title": "Unrelated", "content": "cardiac amyloidosis"},
            {"title": "Alpha-galactosidase deficiency", "content":
                "Fabry disease presents with angiokeratomas"},
            {"title": "Also relevant", "content": "fabry disease review"},
        ]
        metrics = EVAL.query_metrics(ranked, terms)
        self.assertFalse(metrics["hit@1"])
        self.assertTrue(metrics["hit@3"])
        self.assertTrue(metrics["hit@8"])
        self.assertEqual(metrics["reciprocal_rank"], 0.5)

    def test_case_metrics_take_the_best_query(self):
        per_query = [
            {"hit@1": False, "hit@3": False, "hit@8": False,
             "reciprocal_rank": 0.0},
            {"hit@1": False, "hit@3": True, "hit@8": True,
             "reciprocal_rank": 1 / 3},
        ]
        case = EVAL.case_metrics(per_query)
        self.assertFalse(case["hit@1"])
        self.assertTrue(case["hit@3"])
        self.assertEqual(case["reciprocal_rank"], 1 / 3)

    def test_case_metrics_with_no_queries_is_a_miss(self):
        case = EVAL.case_metrics([])
        self.assertFalse(case["hit@8"])
        self.assertEqual(case["reciprocal_rank"], 0.0)

    def test_presentation_excludes_gold_and_case_report(self):
        profile = {
            "diagnosis": "acute cholecystitis",
            "orpha_name": "none",
            "case_report": "the diagnosis was acute cholecystitis",
            "OSCE_Examination": {
                "Objective_for_Doctor": "irrelevant",
                "Patient_Actor": {"Chief_Complaint": [
                    {"atomic_fact": "right upper quadrant pain"}
                ]},
            },
            "Physical_Examination_Findings": "Murphy sign positive",
        }
        text = EVAL.case_presentation(profile)
        self.assertIn("right upper quadrant pain", text)
        self.assertIn("Murphy sign positive", text)
        self.assertNotIn("cholecystitis", text)


if __name__ == "__main__":
    unittest.main()
