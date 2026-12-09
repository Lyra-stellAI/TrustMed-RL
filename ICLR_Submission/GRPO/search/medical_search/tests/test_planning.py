import json
import sys
import unittest
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[2])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from medical_search import planning as MODULE


class QueryPlanningTest(unittest.TestCase):
    def test_prompt_contains_no_gold_field(self):
        prompt = MODULE.planner_user_prompt("Case facts", "Wrong diagnosis")
        self.assertIn("Case facts", prompt)
        self.assertNotIn("Wrong diagnosis", prompt)
        self.assertNotIn("ground_truth", prompt.lower())
        self.assertNotIn("gold diagnosis", prompt.lower())

        ablation = MODULE.planner_user_prompt(
            "Case facts", "Wrong diagnosis", include_prediction=True
        )
        self.assertIn("Wrong diagnosis", ablation)

    def test_parses_fenced_plan(self):
        plan = {
            "clinical_question": "What explains the presentation?",
            "key_findings": ["finding"],
            "phenotype_query": "finding differential diagnosis",
            "syndrome_queries": [
                {
                    "topic": "Syndrome A",
                    "rationale": "It groups the findings.",
                    "queries": {
                        "pubmed": "Syndrome A differential diagnosis",
                        "statpearls": "Syndrome A",
                        "wikipedia": "Syndrome A",
                    },
                }
            ],
            "candidate_queries": [
                {
                    "diagnosis": "Disease A",
                    "rationale": "It explains the finding.",
                    "queries": {
                        "pubmed": "Disease A diagnosis finding",
                        "statpearls": "Disease A",
                        "wikipedia": "Disease A",
                    },
                }
            ],
        }
        parsed = MODULE.parse_query_plan("```json\n" + json.dumps(plan) + "\n```")
        self.assertEqual(parsed["candidate_queries"][0]["diagnosis"], "Disease A")

    def test_rejects_missing_source_query(self):
        raw = json.dumps(
            {
                "clinical_question": "Question",
                "key_findings": [],
                "phenotype_query": "finding differential diagnosis",
                "syndrome_queries": [
                    {
                        "topic": "Syndrome",
                        "rationale": "Reason",
                        "queries": {
                            "pubmed": "Syndrome diagnosis",
                            "statpearls": "Syndrome",
                            "wikipedia": "Syndrome",
                        },
                    }
                ],
                "candidate_queries": [
                    {
                        "diagnosis": "Disease",
                        "rationale": "Reason",
                        "queries": {"pubmed": "Disease diagnosis"},
                    }
                ],
            }
        )
        with self.assertRaisesRegex(ValueError, "all three"):
            MODULE.parse_query_plan(raw)

    def test_rejects_candidate_name_in_phenotype_query(self):
        raw = {
            "clinical_question": "Question",
            "key_findings": ["finding"],
            "phenotype_query": "Disease A finding differential diagnosis",
            "syndrome_queries": [
                {
                    "topic": "Syndrome",
                    "rationale": "Reason",
                    "queries": {
                        "pubmed": "Syndrome diagnosis",
                        "statpearls": "Syndrome",
                        "wikipedia": "Syndrome",
                    },
                }
            ],
            "candidate_queries": [
                {
                    "diagnosis": "Disease A",
                    "rationale": "Reason",
                    "queries": {
                        "pubmed": "Disease A diagnosis",
                        "statpearls": "Disease A",
                        "wikipedia": "Disease A",
                    },
                }
            ],
        }
        with self.assertRaisesRegex(ValueError, "must not name"):
            MODULE.parse_query_plan(json.dumps(raw))

    def test_parses_direct_control_plan_and_builds_optimizer_input(self):
        direct = MODULE.parse_direct_plan(
            json.dumps(
                {
                    "clinical_question": "What explains this case?",
                    "key_findings": ["finding"],
                    "search_topics": [
                        {"topic": "Syndrome A", "rationale": "Matches finding"}
                    ],
                }
            )
        )
        self.assertEqual(direct["search_topics"][0]["topic"], "Syndrome A")
        optimizer_input = MODULE.optimizer_user_prompt("Case facts", direct)
        self.assertIn("Case facts", optimizer_input)
        self.assertIn("Syndrome A", optimizer_input)
        self.assertNotIn("ground_truth", optimizer_input)


if __name__ == "__main__":
    unittest.main()
