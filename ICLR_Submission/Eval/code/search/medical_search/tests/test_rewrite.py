import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = str(Path(__file__).resolve().parents[2])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from medical_search import pubmed as PUBMED
from medical_search import rewrite as MODULE


class RuleRewriteTest(unittest.TestCase):
    def test_natural_question_becomes_three_backend_queries(self):
        result = MODULE.rule_rewrite(
            "What conditions cause fatigable ptosis and diplopia?"
        )
        self.assertEqual(set(result), {"pubmed", "statpearls", "wikipedia"})
        self.assertIn("AND", result["pubmed"])
        self.assertIn("fatigable ptosis", result["pubmed"])
        # Topic head drops question and intent words.
        self.assertNotIn("what", result["statpearls"].lower())
        self.assertNotIn("cause", result["statpearls"].lower())
        self.assertIn("fatigable ptosis", result["statpearls"])
        self.assertEqual(result["statpearls"], result["wikipedia"])

    def test_versus_question_splits_into_and_groups(self):
        result = MODULE.rule_rewrite(
            "What distinguishes Lambert-Eaton syndrome versus myasthenia "
            "gravis on examination?"
        )
        self.assertIn('"Lambert-Eaton syndrome"', result["pubmed"])
        self.assertIn("AND", result["pubmed"])
        self.assertIn("myasthenia gravis", result["pubmed"])

    def test_short_topic_passes_through(self):
        result = MODULE.rule_rewrite("neurobrucellosis")
        self.assertEqual(result["pubmed"], "neurobrucellosis")
        self.assertEqual(result["statpearls"], "neurobrucellosis")


class LlmRewriteTest(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self._patch = patch.object(
            PUBMED, "CACHE_PATH", Path(self._dir.name) / "pubmed.json"
        )
        self._patch.start()
        with PUBMED._CACHE_LOCK:
            PUBMED._CACHE["path"] = None
            PUBMED._CACHE["data"] = {}

    def tearDown(self):
        self._patch.stop()
        self._dir.cleanup()
        with PUBMED._CACHE_LOCK:
            PUBMED._CACHE["path"] = None
            PUBMED._CACHE["data"] = {}

    @staticmethod
    def _client(payload):
        client = MagicMock()
        message = MagicMock()
        message.content = payload
        client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=message)]
        )
        return client

    def test_llm_rewrite_parses_line_format_with_nested_quotes_and_caches(self):
        payload = (
            'PUBMED: ("fatigable ptosis" OR "diplopia") AND ("myasthenia gravis")\n'
            "STATPEARLS: myasthenia gravis\n"
            "WIKIPEDIA: Myasthenia gravis"
        )
        client = self._client(payload)
        first = MODULE.llm_rewrite("q1", "model-x", client)
        second = MODULE.llm_rewrite("q1", "model-x", client)

        self.assertIn('"fatigable ptosis"', first["pubmed"])
        self.assertEqual(first["statpearls"], "myasthenia gravis")
        self.assertEqual(first, second)
        self.assertEqual(client.chat.completions.create.call_count, 1)

    def test_incomplete_llm_output_raises(self):
        client = self._client("PUBMED: only this line")
        with self.assertRaises(ValueError):
            MODULE.llm_rewrite("q2", "model-x", client)

    def test_get_rewriter_modes(self):
        with patch.dict(MODULE.os.environ, {"MEDICAL_SEARCH_REWRITER": "none"}):
            self.assertIsNone(MODULE.get_rewriter())
        with patch.dict(MODULE.os.environ, {"MEDICAL_SEARCH_REWRITER": "rule"}):
            self.assertIs(MODULE.get_rewriter(), MODULE.rule_rewrite)
        with patch.dict(MODULE.os.environ, {"MEDICAL_SEARCH_REWRITER": "bogus"}):
            with self.assertRaisesRegex(ValueError, "bogus"):
                MODULE.get_rewriter()


if __name__ == "__main__":
    unittest.main()
