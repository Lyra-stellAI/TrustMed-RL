"""Budgeted, anti-leak search sessions for RL rollouts.

Protocol (Search-R1 / R1-Searcher): the policy emits ``<search>query</search>``
and this session answers with an ``<information>...</information>`` block.
Everything inside the block — tags included — is environment-generated text
and must be loss-masked by the trainer; the policy's own ``<search>`` tokens
stay in the loss.

The search budget is enforced here, environment-side, not by the prompt: past
the limit the session returns an explicit "budget exhausted" observation so
format behaviour stays learnable, and a ScalingInter-RL schedule can raise
``max_searches`` per training stage (1 -> 2 -> 3; 3 is the task ceiling).

Anti-leakage: the case's own ``pmcid``/``pmid`` are excluded from PubMed
results on every turn, so a policy can never retrieve the case report its
episode was generated from.
"""

import logging
import re
import threading
import time

from .execution import rank_source_results
from .rerank_medcpt import get_reranker
from .sources import search_internet

_QUERY_TOKEN = re.compile(r"[a-z0-9]+")

LOGGER = logging.getLogger(__name__)

# All three sources on every search (task requirement); sizes tuned so a live
# dialogue turn stays fast — StatPearls page fetches are the slow part.
DEFAULT_SOURCE_LIMITS = {"pubmed": 10, "statpearls": 5, "wikipedia": 5}
DEFAULT_STATPEARLS_DEADLINE_SECONDS = 15.0

_EXHAUSTED_TEMPLATE = (
    "Search budget exhausted ({used}/{budget}). No documents retrieved. "
    "Provide your final answer using the evidence already shown."
)
_DUPLICATE_TEMPLATE = (
    "Query rejected: too similar to your earlier search {previous!r}. "
    "Rephrase with a different candidate diagnosis or different "
    "discriminative findings. This attempt did not consume your search "
    "budget ({remaining} remaining)."
)
DUPLICATE_JACCARD_THRESHOLD = 0.6

# Conditional-search coaching appended (outside the <information> block) when
# guidance mode is on. It re-focuses the model on the search decision itself —
# not the consultation framing — and forces the conditional question: support
# the leading assumption, or differentiate between remaining candidates?
_GUIDANCE_TEMPLATE = """
SEARCH MODE ({remaining} of {budget} searches remaining).
Previous searches: {previous}.
Look only at the evidence above and your current differential — ignore the
consultation instructions for this decision. Ask yourself:
- Does this evidence SUPPORT your leading diagnosis? If yes and you are
  confident, answer now with <answer>diagnosis</answer>.
- If candidates remain, what single finding would DIFFERENTIATE them? Search
  for that: one NEW query (never repeat or rephrase a previous one), boolean
  form, naming the candidate to test or the discriminative finding."""


def _information_block(body: str) -> str:
    return f"<information>\n{body}\n</information>"


def _query_tokens(query: str) -> frozenset:
    return frozenset(_QUERY_TOKEN.findall(str(query).lower()))


def _jaccard(first: frozenset, second: frozenset) -> float:
    if not first or not second:
        return 0.0
    return len(first & second) / len(first | second)


class SearchSession:
    """One episode's search tool: budgeted, excluded, fully traced."""

    def __init__(
        self,
        exclude_pmcids=(),
        exclude_pmids=(),
        max_searches: int = 3,
        limits: dict = None,
        max_documents: int = 3,
        max_chars_per_document: int = 800,
        max_total_chars: int = 3000,
        reranker="env",
        statpearls_deadline_seconds: float = DEFAULT_STATPEARLS_DEADLINE_SECONDS,
        pubmed_clinical_filter: bool = False,
        duplicate_query_guard: bool = False,
        sources=None,
        guidance: bool = False,
        rewriter=None,
    ):
        if max_searches <= 0:
            raise ValueError("max_searches must be positive")
        self.sources = tuple(sources) if sources else None
        # "env" resolves MEDICAL_SEARCH_REWRITER; None passes the raw query
        # to every backend; a callable(query)->{backend: query} is used as-is.
        if rewriter == "env":
            from .rewrite import get_rewriter

            rewriter = get_rewriter()
        self.rewriter = rewriter
        # When on, every successful search observation carries a SEARCH MODE
        # coaching block after </information> (still environment text).
        self.guidance = guidance
        self._query_history = []
        self.exclude_pmcids = tuple(exclude_pmcids)
        self.exclude_pmids = tuple(exclude_pmids)
        self.max_searches = max_searches
        self.limits = dict(DEFAULT_SOURCE_LIMITS if limits is None else limits)
        self.pubmed_clinical_filter = pubmed_clinical_filter
        # When on, a query near-duplicating an earlier accepted query is
        # bounced with guidance instead of burning a turn on the same
        # hypothesis twice (three turns should test three hypotheses).
        self.duplicate_query_guard = duplicate_query_guard
        self._accepted_query_tokens = []
        self.budgets = {
            "max_documents": max_documents,
            "max_chars_per_document": max_chars_per_document,
            "max_total_chars": max_total_chars,
        }
        # "env" resolves MEDICAL_SEARCH_RERANKER once; a config typo should
        # fail session construction loudly, not every search quietly.
        self.reranker = get_reranker() if reranker == "env" else reranker
        self.statpearls_deadline_seconds = statpearls_deadline_seconds
        self.searches = []
        self.errors = []
        self.used = 0

    @property
    def remaining(self) -> int:
        return max(0, self.max_searches - self.used)

    def reset(self) -> None:
        """New episode over the same case: budget and traces start fresh."""

        self.searches = []
        self.errors = []
        self.used = 0
        self._accepted_query_tokens = []
        self._query_history = []

    def _guidance_block(self) -> str:
        if not self.guidance:
            return ""
        previous = (
            "; ".join(repr(q) for q in self._query_history) or "(none)"
        )
        return _GUIDANCE_TEMPLATE.format(
            remaining=self.remaining, budget=self.max_searches,
            previous=previous,
        )

    def _duplicate_of(self, query: str):
        tokens = _query_tokens(query)
        for previous, previous_tokens in self._accepted_query_tokens:
            if _jaccard(tokens, previous_tokens) >= DUPLICATE_JACCARD_THRESHOLD:
                return previous
        return None

    def search(self, query: str) -> str:
        started = time.monotonic()
        query = " ".join(str(query).split()).strip()
        if self.duplicate_query_guard and self.used < self.max_searches:
            previous = self._duplicate_of(query)
            if previous is not None:
                information = _information_block(
                    _DUPLICATE_TEMPLATE.format(
                        previous=previous, remaining=self.remaining
                    )
                )
                self.searches.append(
                    {
                        "turn": self.used,
                        "query": query,
                        "rejected_duplicate_of": previous,
                        "exhausted": False,
                        "information": information,
                        "elapsed": time.monotonic() - started,
                    }
                )
                return information
        if self.used >= self.max_searches:
            information = _information_block(
                _EXHAUSTED_TEMPLATE.format(used=self.used, budget=self.max_searches)
            )
            # Over-budget attempts are traced too — they are policy behaviour
            # a reward or analysis may care about — but consume nothing.
            self.searches.append(
                {
                    "turn": self.used,
                    "query": query,
                    "exhausted": True,
                    "information": information,
                    "elapsed": time.monotonic() - started,
                }
            )
            return information

        self.used += 1
        self._query_history.append(query)
        if self.duplicate_query_guard:
            self._accepted_query_tokens.append((query, _query_tokens(query)))
        try:
            source_queries = None
            if self.rewriter is not None:
                try:
                    source_queries = self.rewriter(query)
                except Exception:  # noqa: BLE001 - rewriting is best-effort
                    LOGGER.exception("query rewrite failed for %r", query)
            found = search_internet(
                query,
                limits=dict(self.limits),
                source_queries=source_queries,
                exclude_pmcids=self.exclude_pmcids,
                exclude_pmids=self.exclude_pmids,
                statpearls_deadline_seconds=self.statpearls_deadline_seconds,
                pubmed_clinical_filter=self.pubmed_clinical_filter,
                source_names=self.sources,
            )
            if found.get("all_failed"):
                details = "; ".join(
                    f"{item['source']}: {item['error']}"
                    for item in found.get("errors", [])
                )
                raise RuntimeError(f"all medical search sources failed: {details}")
            ranked = rank_source_results(
                query,
                found.get("sources", []),
                reranker=self.reranker,
                **self.budgets,
            )
            information = _information_block(ranked["evidence_text"])
            information += self._guidance_block()
            excluded = sum(
                len(source.get("excluded_results") or [])
                for source in found.get("sources", [])
            )
            if excluded:
                LOGGER.info(
                    "SESSION ANTI-LEAKAGE turn=%d excluded=%d query=%r",
                    self.used, excluded, query,
                )
            self.searches.append(
                {
                    "turn": self.used,
                    "query": query,
                    "query_plan": found.get("query_plan"),
                    "exhausted": False,
                    "information": information,
                    "evidence": ranked["selected_evidence"],
                    "method": ranked["method"],
                    "source_errors": found.get("errors", []),
                    "excluded_results": excluded,
                    "elapsed": time.monotonic() - started,
                }
            )
            return information
        except Exception as error:  # noqa: BLE001 - a search must never kill a rollout
            LOGGER.exception("Search session turn failed for query=%r", query)
            self.errors.append({"query": query, "error": repr(error)})
            information = _information_block(
                f"Search failed ({type(error).__name__}); "
                "rely on your own knowledge."
            )
            self.searches.append(
                {
                    "turn": self.used,
                    "query": query,
                    "exhausted": False,
                    "information": information,
                    "error": repr(error),
                    "elapsed": time.monotonic() - started,
                }
            )
            return information


class SessionSearchTool:
    """Adapter with generate_dialog's search-tool duck type, budgeted per case.

    Rollout code calls ``search(payload, exclude_pmcids=..., exclude_pmids=...)``
    with one tool instance for a whole run; the exclusion identifiers are the
    case identity, so a new exclusion set starts a fresh budgeted
    :class:`SearchSession`. ``errors`` aggregates across sessions for run.py's
    ``search_errors.json`` dump; ``sessions`` retains every per-case trace.
    """

    def __init__(self, max_searches: int = 3, **session_kwargs):
        self.max_searches = max_searches
        self._session_kwargs = session_kwargs
        self.sessions = {}
        self._lock = threading.Lock()

        # Fail fast on a dead local source instead of letting it die quietly
        # per search call: search_internet catches an unregistered source
        # name inside its per-source try/except, SearchSession folds that
        # into a "Search failed ... rely on your own knowledge" observation,
        # and GiGPO would then train on a tool that silently never fires.
        requested_sources = session_kwargs.get("sources") or ()
        local_names = [name for name in requested_sources if str(name).endswith("_local")]
        if local_names:
            from .local_corpus import register_local_sources

            registered = register_local_sources(names=local_names)
            missing = sorted(set(local_names) - set(registered))
            if missing:
                raise ValueError(
                    "SessionSearchTool: local search source(s) requested but "
                    f"their corpus is missing or incomplete: {', '.join(missing)}"
                )

    @property
    def errors(self) -> list:
        return [
            error
            for session in self.sessions.values()
            for error in session.errors
        ]

    def _session_for(self, exclude_pmcids, exclude_pmids) -> SearchSession:
        key = (
            tuple(sorted(str(value) for value in exclude_pmcids)),
            tuple(sorted(str(value) for value in exclude_pmids)),
        )
        with self._lock:
            session = self.sessions.get(key)
            if session is None:
                session = SearchSession(
                    exclude_pmcids=key[0],
                    exclude_pmids=key[1],
                    max_searches=self.max_searches,
                    **self._session_kwargs,
                )
                self.sessions[key] = session
        return session

    def search(self, query: str, exclude_pmcids=(), exclude_pmids=()) -> str:
        return self._session_for(exclude_pmcids, exclude_pmids).search(query)
