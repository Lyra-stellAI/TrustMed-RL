import os
import unittest
from pathlib import Path
from unittest import mock

from medical_search import pubmed
from medical_search.local_corpus import resolve_root


class ResolveRootTests(unittest.TestCase):
    def test_env_override_takes_precedence(self):
        with mock.patch.dict(os.environ, {"MEDICAL_SEARCH_LOCAL_ROOT": "D:/custom_root"}):
            self.assertEqual(resolve_root(), Path("D:/custom_root"))

    def test_default_anchored_to_repo_root_when_env_unset(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MEDICAL_SEARCH_LOCAL_ROOT", None)
            self.assertEqual(resolve_root(), pubmed.REPO_ROOT / "Dataset" / "local_corpus")


if __name__ == "__main__":
    unittest.main()
