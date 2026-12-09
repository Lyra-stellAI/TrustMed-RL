"""MedConsultEnv's search wiring: local-first defaults, register-or-die, and
clean caller overrides.

The env builds its ``SearchSession`` DIRECTLY (it never goes through
``SessionSearchTool``), so both of that adapter's guarantees have to be
re-established here: the local corpora a rollout depends on are registered at
construction or the env refuses to exist, and the case's own article is
excluded on every turn no matter what a caller passes.

``training/med_consult_env.py`` lives outside the ``medical_search`` package
(``training/`` is the verl-agent drop-in directory), so it is imported exactly
the way ``scripts/eval_consult_episode.py`` imports it -- by putting
``training/`` on ``sys.path`` -- rather than by moving the file.
"""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TRAINING_DIR = ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from med_consult_env import (  # noqa: E402
    LOCAL_SOURCE_LIMITS,
    LOCAL_SOURCES,
    MedConsultEnv,
)

PROFILE = {
    "pmcid": "PMC42",
    "OSCE_Examination": {
        "Patient_Actor": {"Chief_Complaint": [{"atomic_fact": "fatigable ptosis"}]}
    },
}


def _env(**kwargs) -> MedConsultEnv:
    return MedConsultEnv(
        patient_llm=lambda question, profile: "I don't know.",
        order_bridge=lambda request, profile: "Result: normal.",
        judge=lambda prediction, profile: False,
        **kwargs,
    )


class _CapturingSession:
    """SearchSession stand-in: records the kwargs the env constructed it with."""

    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.searches = []
        _CapturingSession.instances.append(self)


class RegisterOrDieTests(unittest.TestCase):
    """Without this guard an unregistered local source fails per-search inside
    ``search_internet``, gets folded into a "Search failed ... rely on your own
    knowledge" observation, and trains the policy on a tool that silently never
    fires. Mirrors ``session.SessionSearchTool.__init__``."""

    def test_missing_local_corpora_fail_at_construction(self):
        with tempfile.TemporaryDirectory() as empty_root:
            with patch.dict("os.environ", {"MEDICAL_SEARCH_LOCAL_ROOT": empty_root}):
                with self.assertRaises(ValueError) as ctx:
                    _env()

        message = str(ctx.exception)
        for name in LOCAL_SOURCES:
            self.assertIn(name, message)

    def test_registration_requests_exactly_the_local_names(self):
        with patch(
            "medical_search.local_corpus.register_local_sources",
            side_effect=lambda names=None, **kwargs: list(names or ()),
        ) as register:
            _env()

        self.assertEqual(register.call_args.kwargs["names"], list(LOCAL_SOURCES))

    def test_live_sources_never_touch_the_registry(self):
        # An all-live caller must not need the local corpora (or the
        # local_corpus extras) at all -- no registration attempted. An
        # explicitly empty selection is the same story: SearchSession reads
        # `sources` for truthiness and falls back to its own live default, so
        # there is nothing local to register (and nothing to refuse to start
        # over).
        for selection in (("pubmed", "wikipedia"), ()):
            with self.subTest(sources=selection):
                with patch(
                    "medical_search.local_corpus.register_local_sources"
                ) as register:
                    env = _env(search_kwargs={"sources": selection})

                register.assert_not_called()
                self.assertEqual(env.search_kwargs["sources"], selection)


class SessionDefaultsTests(unittest.TestCase):
    """What reset() actually hands SearchSession. Registration is stubbed to
    succeed here -- RegisterOrDieTests owns that path."""

    def setUp(self):
        _CapturingSession.instances = []
        register_patcher = patch(
            "medical_search.local_corpus.register_local_sources",
            side_effect=lambda names=None, **kwargs: list(names or ()),
        )
        register_patcher.start()
        self.addCleanup(register_patcher.stop)
        session_patcher = patch("med_consult_env.SearchSession", _CapturingSession)
        session_patcher.start()
        self.addCleanup(session_patcher.stop)

    @staticmethod
    def _session_kwargs(env) -> dict:
        env.reset(dict(PROFILE))
        return _CapturingSession.instances[-1].kwargs

    def test_defaults_are_the_local_trio(self):
        env = _env()

        kwargs = self._session_kwargs(env)

        self.assertEqual(kwargs["sources"], LOCAL_SOURCES)
        self.assertEqual(
            kwargs["limits"],
            {"pubmed_local": 10, "statpearls_local": 5, "wikipedia_local": 5},
        )
        self.assertEqual(kwargs["exclude_pmcids"], ["PMC42"])
        self.assertEqual(kwargs["max_searches"], env.search_budget)
        self.assertTrue(kwargs["duplicate_query_guard"])
        # A copy, never the module constant itself: SearchSession keeps the
        # dict it is given, and one episode must not resize another's sources.
        self.assertIsNot(kwargs["limits"], LOCAL_SOURCE_LIMITS)

    def test_search_kwargs_override_without_duplicate_keyword_error(self):
        env = _env(
            search_kwargs={
                "sources": ("pubmed",),
                "limits": {"pubmed": 3},
                "max_searches": 1,
                "duplicate_query_guard": False,
                "reranker": None,
            }
        )

        kwargs = self._session_kwargs(env)

        self.assertEqual(kwargs["sources"], ("pubmed",))
        self.assertEqual(kwargs["limits"], {"pubmed": 3})
        self.assertEqual(kwargs["max_searches"], 1)
        self.assertFalse(kwargs["duplicate_query_guard"])
        self.assertIsNone(kwargs["reranker"])

    def test_overriding_sources_alone_drops_the_local_limits(self):
        # The local limits are keyed on the local names; handing them to a
        # caller's own source selection would trip search_internet's
        # limits-key validation (unregistered "*_local" names are not in
        # SEARCH_FUNCTIONS) and turn every search into a "Search failed"
        # observation. No `limits` at all -> SearchSession's own
        # DEFAULT_SOURCE_LIMITS sizes the live sources.
        env = _env(search_kwargs={"sources": ("pubmed", "wikipedia")})

        self.assertNotIn("limits", self._session_kwargs(env))

    def test_exclude_pmcids_is_not_overridable(self):
        # Case identity is a correctness invariant (anti-leak), not a default:
        # a caller cannot switch it off through search_kwargs.
        env = _env(search_kwargs={"exclude_pmcids": []})

        self.assertEqual(self._session_kwargs(env)["exclude_pmcids"], ["PMC42"])


if __name__ == "__main__":
    unittest.main()
