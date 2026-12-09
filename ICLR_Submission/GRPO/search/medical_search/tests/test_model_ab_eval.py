import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "mtmeddialog" / "src"), str(ROOT / "generate_dialog"), str(ROOT)]

from medical_search.model_ab_eval import (  # noqa: E402
    clean_diagnosis,
    clean_query,
    generate_query_plans,
    diagnostic_plan_context,
    plan_quality_error,
    planner_conversation,
    retrieve,
)


class ModelABEvalTest(unittest.TestCase):
    def test_cleans_tagged_and_plain_queries(self):
        self.assertEqual(clean_query("<search>  hip pain MRI  </search>"), "hip pain MRI")
        self.assertEqual(clean_query("`hip pain differential`\nextra"), "hip pain differential")

    def test_extracts_tagged_diagnosis(self):
        self.assertEqual(
            clean_diagnosis("<think>x</think><diagnosis>Avascular necrosis</diagnosis>"),
            "Avascular necrosis",
        )

    def test_diagnostic_plan_context_contains_hypotheses_without_gold(self):
        plan = {
            "candidate_queries": [
                {"diagnosis": "Gastrinoma", "rationale": "recurrent ulcers"}
            ]
        }
        context = diagnostic_plan_context(plan, None)
        self.assertIn("Gastrinoma", context)
        self.assertNotIn("gold", context.lower())

    def test_planner_prompt_contains_case_and_raw_query_without_gold(self):
        class Case:
            def full_info(self):
                return "bone pain and thrombocytopenia"

        messages = planner_conversation(Case(), "storage disorder")
        prompt = messages[1]["content"]
        self.assertIn("bone pain and thrombocytopenia", prompt)
        self.assertIn("storage disorder", prompt)
        self.assertNotIn("ground truth", prompt.lower())

    def test_rejects_candidate_reused_as_syndrome(self):
        plan = {
            "syndrome_queries": [{"topic": "Gallbladder cancer"}],
            "candidate_queries": [
                {"diagnosis": "Gallbladder cancer"},
                {"diagnosis": "Xanthogranulomatous cholecystitis"},
            ],
        }
        self.assertIn("must not repeat", plan_quality_error(plan))

    def test_rejects_followup_candidate_with_only_a_new_modifier(self):
        plan = {
            "syndrome_queries": [{"topic": "Inflammatory mass"}],
            "candidate_queries": [
                {"diagnosis": "Gallbladder adenomyomatosis with mass formation"},
                {"diagnosis": "Rare mesenchymal tumor"},
            ],
        }
        error = plan_quality_error(
            plan,
            forbidden_candidates=["Gallbladder adenomyomatosis with acute inflammation"],
        )
        self.assertIn("near-duplicates", error)

    def test_selectively_repairs_invalid_plan(self):
        import json

        def raw_plan(syndrome, candidates):
            return json.dumps({
                "clinical_question": "question",
                "key_findings": ["finding"],
                "phenotype_query": "unusual gallbladder mass differential",
                "syndrome_queries": [{
                    "topic": syndrome, "rationale": "reason",
                    "queries": {"pubmed": syndrome, "statpearls": syndrome,
                                "wikipedia": syndrome},
                }],
                "candidate_queries": [{
                    "diagnosis": name, "rationale": "reason",
                    "queries": {"pubmed": name, "statpearls": name,
                                "wikipedia": name},
                } for name in candidates],
            })

        class Model:
            calls = 0

            def chat(self, messages, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    return [raw_plan("Cancer", ["Cancer", "Inflammation"])]
                self.assert_repair = "VALIDATION ERROR" in messages[0][1]["content"]
                return [raw_plan("Inflammatory mass", ["Cancer", "Rare tumor"])]

        class Case:
            def full_info(self):
                return "unresectable gallbladder mass"

        model = Model()
        plans, history, errors = generate_query_plans(model, [Case()], ["mass"], 500)
        self.assertEqual(plans[0]["candidate_queries"][1]["diagnosis"], "Rare tumor")
        self.assertEqual(len(history[0]), 2)
        self.assertEqual(errors[0], "")
        self.assertTrue(model.assert_repair)

    def test_planned_retrieval_uses_same_small_context_budget(self):
        class Case:
            source_pmcid = "PMC123"
            source_pmid = "456"

        plan = {
            "clinical_question": "question",
            "phenotype_query": "phenotype",
            "key_findings": ["finding"],
        }
        evidence = [
            {
                "database": "PubMed", "rank": i + 1,
                "title": f"finding {i}", "content": "x" * 2000,
                "url": f"https://example.org/{i}",
            }
            for i in range(5)
        ]
        found = {
            "evidence": evidence, "selected_evidence": evidence,
            "evidence_text": "x" * 10000, "errors": 0, "all_failed": False,
        }
        with patch("medical_search.model_ab_eval.execute_query_plan", return_value=found) as run:
            result = retrieve(Case(), "query", 5, plan)
        self.assertEqual(len(result["selected_evidence"]), 3)
        self.assertTrue(all(len(x["content"]) <= 800 for x in result["selected_evidence"]))
        self.assertLess(len(result["evidence_text"]), 3000)
        self.assertEqual(result["evidence"], result["evidence_text"])
        self.assertEqual(len(result["ranked_evidence"]), 5)
        self.assertEqual(run.call_args.kwargs["exclude_pmcids"], ["PMC123"])
        self.assertEqual(run.call_args.kwargs["exclude_pmids"], ["456"])


if __name__ == "__main__":
    unittest.main()
