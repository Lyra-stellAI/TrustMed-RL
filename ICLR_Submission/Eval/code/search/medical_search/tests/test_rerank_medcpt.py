import unittest
from unittest.mock import patch

import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[2])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from medical_search import rerank_medcpt as MODULE


class GetRerankerTest(unittest.TestCase):
    def setUp(self):
        MODULE._SCORER = None

    def test_defaults_to_no_reranker(self):
        with patch.dict(MODULE.os.environ, {}, clear=True):
            self.assertIsNone(MODULE.get_reranker())
        with patch.dict(MODULE.os.environ, {"MEDICAL_SEARCH_RERANKER": "none"}):
            self.assertIsNone(MODULE.get_reranker())

    def test_medcpt_choice_builds_scorer_once(self):
        def fake_scorer(*args, **kwargs):
            return lambda query, documents: [0.0] * len(documents)

        with patch.dict(MODULE.os.environ, {"MEDICAL_SEARCH_RERANKER": "medcpt"}), \
             patch.object(MODULE, "medcpt_scorer", side_effect=fake_scorer) as factory:
            first = MODULE.get_reranker()
            second = MODULE.get_reranker()

        self.assertIs(first, second)
        self.assertEqual(factory.call_count, 1)
        self.assertEqual(first("q", [{"title": "t"}]), [0.0])

    def test_unknown_choice_is_loud(self):
        with patch.dict(MODULE.os.environ, {"MEDICAL_SEARCH_RERANKER": "bm42"}):
            with self.assertRaisesRegex(ValueError, "bm42"):
                MODULE.get_reranker()

    def test_bge_choice_dispatches_to_bge_module(self):
        from medical_search import rerank_bge

        def fake_scorer(*args, **kwargs):
            return lambda query, documents: [1.0] * len(documents)

        rerank_bge._SCORER = None
        with patch.dict(MODULE.os.environ, {"MEDICAL_SEARCH_RERANKER": "bge"}), \
             patch.object(rerank_bge, "bge_scorer", side_effect=fake_scorer) as factory:
            first = MODULE.get_reranker()
            second = MODULE.get_reranker()

        self.assertIs(first, second)
        self.assertEqual(factory.call_count, 1)
        rerank_bge._SCORER = None


if __name__ == "__main__":
    unittest.main()
