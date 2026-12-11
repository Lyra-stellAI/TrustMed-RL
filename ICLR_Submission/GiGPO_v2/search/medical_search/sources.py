"""Small, auditable search functions for AgentClinic's internet sources.

AgentClinic groups PubMed, StatPearls, and Wikipedia into its ``internet``
adaptive-RAG tool.  Keeping one function per source makes ablations and traces
explicit; ``search_internet`` is only a convenience fan-out across all three.
"""

import html
import http.client
import json
import logging
import os
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from typing import Optional

from .pubmed import (
    PubMed,
    _RateLimiter,
    _cache_get,
    _cache_put,
    _env_float,
    _flight_lock,
    _get,
)

WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
BOOKSHELF = "https://www.ncbi.nlm.nih.gov/books"
USER_AGENT = "TrustMed-RL/medical-search"
LOGGER = logging.getLogger(__name__)
STATPEARLS_DEADLINE_SECONDS = float(
    os.environ.get("STATPEARLS_DEADLINE_SECONDS", "45")
)
STATPEARLS_PAGE_TIMEOUT_SECONDS = float(
    os.environ.get("STATPEARLS_PAGE_TIMEOUT_SECONDS", "10")
)
_BOOKSHELF_LIMITER = _RateLimiter()
_WIKIPEDIA_LIMITER = _RateLimiter()
_BOOKSHELF_CONNECTIONS = threading.BoundedSemaphore(
    int(os.environ.get("NCBI_BOOKSHELF_CONCURRENCY", "3"))
)


def _clean_query(query: str) -> str:
    query = " ".join(query.split()).strip()
    if not query:
        raise ValueError("search query must not be empty")
    return query


def _cached_source_response(source: str, query: str, limit: int, fetch) -> dict:
    """Whole-response cache + single-flight for one source call.

    GiGPO groups fire the same query from up to 8 concurrent rollouts. Without
    this wrapper each of them fetched independently — racing the shared rate
    limiters into deadlines and 429s and, worse, observing *different*
    evidence for the same anchor state. One rollout fetches; the group reads
    its frozen response. Degraded responses (per-item errors, skips) are NOT
    cached, so a flaky page gets retried on the next occurrence instead of
    freezing the degradation.
    """

    key = json.dumps(["src", source, query.lower(), limit])
    cached = _cache_get(key)
    if cached is not None:
        return cached
    with _flight_lock(key):
        cached = _cache_get(key)
        if cached is not None:
            return cached
        response = fetch()
        if not response.get("errors") and not response.get("skipped"):
            _cache_put(key, response)
        return response


def _json_request(url: str, params: dict) -> dict:
    request_url = url + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(
        request_url,
        headers={"User-Agent": USER_AGENT},
    )
    for attempt in range(4):
        # Planner fan-out can otherwise turn several case workers into a burst
        # of synchronized Wikipedia requests and retries. One process-wide
        # limiter spaces both initial calls and retry attempts.
        if url == WIKIPEDIA_API:
            # 1/s: Wikipedia 429s aggressively under grouped-rollout bursts,
            # and the whole-response cache makes repeat calls free anyway.
            _WIKIPEDIA_LIMITER.wait(_env_float("WIKIPEDIA_RPS", 1.0))
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = json.load(response)
                LOGGER.debug(
                    "HTTP OK attempt=%d/4 elapsed=%.2fs status=%s url=%s",
                    attempt + 1, time.monotonic() - started,
                    getattr(response, "status", "unknown"), request_url,
                )
                return payload
        except urllib.error.HTTPError as error:
            LOGGER.warning(
                "HTTP FAIL attempt=%d/4 elapsed=%.2fs type=%s status=%s reason=%r url=%s",
                attempt + 1, time.monotonic() - started, type(error).__name__,
                error.code, error.reason, request_url,
            )
            if error.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
        except (urllib.error.URLError, TimeoutError) as error:
            LOGGER.warning(
                "HTTP FAIL attempt=%d/4 elapsed=%.2fs type=%s reason=%r url=%s",
                attempt + 1, time.monotonic() - started, type(error).__name__,
                getattr(error, "reason", error), request_url,
            )
            if attempt == 3:
                raise
        time.sleep(2**attempt)
    raise RuntimeError("unreachable")


def _xml_request(url: str, params: dict) -> ET.Element:
    """GET an XML endpoint with the same transient-retry policy as JSON."""

    request_url = url + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(
        request_url, headers={"User-Agent": USER_AGENT}
    )
    for attempt in range(4):
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return ET.fromstring(response.read())
        except urllib.error.HTTPError as error:
            LOGGER.warning(
                "HTTP FAIL attempt=%d/4 elapsed=%.2fs status=%s url=%s",
                attempt + 1, time.monotonic() - started, error.code, request_url,
            )
            if error.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
        except (urllib.error.URLError, TimeoutError, ET.ParseError) as error:
            LOGGER.warning(
                "HTTP FAIL attempt=%d/4 elapsed=%.2fs type=%s url=%s",
                attempt + 1, time.monotonic() - started,
                type(error).__name__, request_url,
            )
            if attempt == 3:
                raise
        time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


class _DescriptionParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.description = ""

    def handle_starttag(self, tag, attrs):
        if tag.lower() != "meta":
            return
        fields = {key.lower(): value for key, value in attrs if value is not None}
        if fields.get("name", "").lower() == "description":
            self.description = html.unescape(fields.get("content", "")).strip()


def _statpearls_description(accession: str, deadline: Optional[float] = None) -> str:
    url = f"{BOOKSHELF}/{accession}/?report=printable"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(2):
        remaining = (
            STATPEARLS_PAGE_TIMEOUT_SECONDS
            if deadline is None
            else deadline - time.monotonic()
        )
        if remaining <= 0:
            raise TimeoutError("StatPearls source deadline exceeded")
        timeout = min(STATPEARLS_PAGE_TIMEOUT_SECONDS, remaining)
        requests_per_second = _env_float("NCBI_BOOKSHELF_RPS", 2.0)
        _BOOKSHELF_LIMITER.wait(requests_per_second, deadline=deadline)
        started = time.monotonic()
        try:
            with _BOOKSHELF_CONNECTIONS:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    page = response.read().decode("utf-8", "replace")
            break
        except urllib.error.HTTPError as error:
            LOGGER.warning(
                "STATPEARLS PAGE FAIL accession=%s attempt=%d/2 elapsed=%.2fs "
                "type=%s status=%s reason=%r url=%s",
                accession, attempt + 1, time.monotonic() - started,
                type(error).__name__, error.code, error.reason, url,
            )
            if error.code not in (429, 500, 502, 503, 504) or attempt == 1:
                raise
        except (
            urllib.error.URLError,
            TimeoutError,
            http.client.RemoteDisconnected,
        ) as error:
            LOGGER.warning(
                "STATPEARLS PAGE FAIL accession=%s attempt=%d/2 elapsed=%.2fs "
                "type=%s reason=%r url=%s",
                accession, attempt + 1, time.monotonic() - started,
                type(error).__name__, getattr(error, "reason", error), url,
            )
            if attempt == 1:
                raise
        if deadline is not None and deadline - time.monotonic() <= 1:
            raise TimeoutError("StatPearls source deadline exceeded")
        time.sleep(1 + random.uniform(0, 0.25))
    parser = _DescriptionParser()
    parser.feed(page)
    return parser.description


def search_pubmed(
    query: str,
    limit: int = 15,
    exclude_pmcids=(),
    exclude_pmids=(),
    clinical_filter: bool = False,
) -> dict:
    """Search live PubMed through NCBI E-utilities.

    ``clinical_filter=True`` narrows with PubMed's broad diagnosis Clinical
    Query (see ``pubmed.DIAGNOSIS_FILTER``) — favours diagnostic papers over
    incidental disease mentions, useful when the query is a differential
    hypothesis rather than a bibliographic lookup.
    """

    query = _clean_query(query)
    if limit <= 0:
        raise ValueError("limit must be positive")
    result = PubMed(n_abstracts=limit, clinical_filter=clinical_filter).search(
        query,
        exclude_pmcids=exclude_pmcids,
        exclude_pmids=exclude_pmids,
    )
    for item in result["results"]:
        item.setdefault("content", item.get("abstract", ""))
    return result


def _description_cache_get(accession: str):
    return _cache_get(json.dumps(["statpearls_desc", accession]))


def _description_cache_put(accession: str, description: str) -> None:
    _cache_put(json.dumps(["statpearls_desc", accession]), description)


def search_statpearls(
    query: str, limit: int = 15, deadline_seconds: float = None
) -> dict:
    """Search StatPearls chapters hosted by the public NCBI Bookshelf."""

    query = _clean_query(query)
    if limit <= 0:
        raise ValueError("limit must be positive")
    return _cached_source_response(
        "statpearls", query, limit,
        lambda: _search_books(
            query, limit,
            book_filter="statpearls[book]",
            database="StatPearls",
            source="StatPearls",
            deadline_seconds=deadline_seconds,
        ),
    )


def search_bookshelf(
    query: str, limit: int = 15, deadline_seconds: float = None
) -> dict:
    """Search the whole public NCBI Bookshelf (all clinical books).

    General-medicine variant of the StatPearls source: no per-book filter, so
    chapters from any indexed textbook can answer. StatPearls chapters remain
    reachable here; the two sources should not run in the same fan-out.
    """

    query = _clean_query(query)
    if limit <= 0:
        raise ValueError("limit must be positive")
    return _cached_source_response(
        "bookshelf", query, limit,
        lambda: _search_books(
            query, limit,
            book_filter=None,
            database="Bookshelf",
            source="Bookshelf",
            deadline_seconds=deadline_seconds,
        ),
    )


def _search_books(
    query: str,
    limit: int,
    book_filter: Optional[str],
    database: str,
    source: str,
    deadline_seconds: float = None,
) -> dict:
    """Shared NCBI Books retrieval.

    Chapter descriptions require one Bookshelf page fetch each — the slow part
    of this source. They are fetched by a small worker pool (still throttled by
    the shared Bookshelf limiter/semaphore) and cached on disk by accession, so
    a live dialogue turn is not stalled behind fifteen serial page loads.
    """

    query = _clean_query(query)
    if limit <= 0:
        raise ValueError("limit must be positive")
    executed = f"({query}) AND {book_filter}" if book_filter else query
    found = json.loads(
        _get(
            "esearch",
            db="books",
            term=executed,
            retmax=max(20, limit * 10),
            retmode="json",
            sort="relevance",
        )
    )
    ids = found["esearchresult"]["idlist"]
    summaries = (
        json.loads(_get("esummary", db="books", id=",".join(ids), retmode="json"))
        if ids
        else {"result": {"uids": []}}
    )

    candidates = []
    seen = set()
    for uid in summaries["result"].get("uids", []):
        record = summaries["result"][uid]
        accession = record.get("chapteraccessionid") or record.get("accessionid")
        if not accession or accession in seen:
            continue
        seen.add(accession)
        title = record.get("title", "")
        # Search can return a table/figure object. Its chapter accession is the
        # stable page we want; prefer the chapter title encoded in bookinfo when
        # present, while still remaining useful if NCBI changes that XML field.
        bookinfo = record.get("bookinfo", "")
        try:
            import xml.etree.ElementTree as ET

            root = ET.fromstring(bookinfo)
            chapter = root.find(".//Parent[@type='chapter']/Title")
            if chapter is not None and chapter.text:
                title = chapter.text.strip()
        except ET.ParseError:
            pass
        candidates.append(
            {"accession": accession, "title": title, "date": record.get("pubdate", "")}
        )
        # A small overshoot tolerates a couple of failed page fetches without
        # fanning out to every search hit.
        if len(candidates) == limit + 2:
            break

    total_seconds = (
        STATPEARLS_DEADLINE_SECONDS if deadline_seconds is None else deadline_seconds
    )
    deadline = time.monotonic() + total_seconds

    def fetch_description(accession: str) -> str:
        cached = _description_cache_get(accession)
        if cached is not None:
            return cached
        description = _statpearls_description(accession, deadline=deadline)
        _description_cache_put(accession, description)
        return description

    descriptions = {}
    failures = {}
    if candidates:
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = {
                pool.submit(fetch_description, item["accession"]): item["accession"]
                for item in candidates
            }
            for future, accession in futures.items():
                try:
                    descriptions[accession] = future.result()
                except Exception as exc:  # one flaky page must not erase the source
                    failures[accession] = f"{type(exc).__name__}: {exc}"
                    LOGGER.warning(
                        "STATPEARLS PAGE SKIP accession=%s exception=%r cause=%r",
                        accession, exc, exc.__cause__ or exc.__context__,
                    )

    results = []
    errors = []
    for item in candidates:
        accession = item["accession"]
        url = f"{BOOKSHELF}/{accession}/"
        if accession in failures:
            errors.append(
                {
                    "id": accession,
                    "url": url,
                    "title": item["title"],
                    "error": failures[accession],
                }
            )
        elif accession in descriptions and len(results) < limit:
            results.append(
                {
                    "source": source,
                    "id": accession,
                    "url": url,
                    "title": item["title"],
                    "content": descriptions[accession],
                    "date": item["date"],
                }
            )
    return {
        "database": database,
        "query": query,
        "executed_query": executed,
        "sort": "relevance",
        "results": results,
        "errors": errors,
    }


LOCAL_STATPEARLS_URL_SCHEME = "statpearls-local"
LOCAL_STATPEARLS_CORPUS_ENV = "MEDSEARCH_LOCAL_CORPUS"
_LOCAL_STATPEARLS = {"dir": None, "searcher": None, "store": None}
_LOCAL_STATPEARLS_LOCK = threading.Lock()


def _local_statpearls_dir():
    """Corpus directory for the local StatPearls index.

    ``MEDSEARCH_LOCAL_CORPUS`` points at one specific corpus directory;
    otherwise the package's own data-root resolver decides (see
    ``local_corpus.resolve_root``), which anchors to TRUSTMED_ROOT / the
    package location rather than the process's working directory.
    """

    from pathlib import Path

    override = os.environ.get(LOCAL_STATPEARLS_CORPUS_ENV)
    if override:
        return Path(override)
    from .local_corpus import resolve_root

    return resolve_root() / "statpearls"


def _local_statpearls_index():
    """``(Bm25Search, CorpusStore)`` for the local corpus, opened once.

    Both objects hold mmap handles for their lifetime (a Windows constraint
    documented in ``local_corpus/store.py``), and loading the index costs
    far more than a query does, so one process-wide pair is built lazily and
    reused. Keyed on the resolved directory so a caller that repoints
    ``MEDSEARCH_LOCAL_CORPUS`` is never served the previous corpus.
    """

    corpus_dir = _local_statpearls_dir()
    with _LOCAL_STATPEARLS_LOCK:
        if _LOCAL_STATPEARLS["dir"] != corpus_dir:
            # bm25s/pyarrow/numpy stay lazy per the package convention (see
            # local_corpus/__init__.py): importing sources.py must not drag
            # the local-retrieval stack into callers that never search it.
            from .local_corpus.bm25 import Bm25Search
            from .local_corpus.store import CorpusStore

            searcher = Bm25Search(corpus_dir)
            store = CorpusStore(corpus_dir)
            _LOCAL_STATPEARLS["searcher"] = searcher
            _LOCAL_STATPEARLS["store"] = store
            _LOCAL_STATPEARLS["dir"] = corpus_dir
        return _LOCAL_STATPEARLS["searcher"], _LOCAL_STATPEARLS["store"]


def search_statpearls_local(query: str, limit: int = 15) -> dict:
    """Search the locally indexed StatPearls corpus with BM25 — no network.

    Same response shape as :func:`search_statpearls`, so the server
    pipeline, the RRF ranker, and the MedCPT reranker treat local and
    Bookshelf evidence identically. Only ``url`` differs: a local chunk has
    no Bookshelf page, so it carries a ``statpearls-local://<chunk id>``
    handle naming the source article — which is also the only marker of
    provenance the doctor sees, since ``database``/``source`` stay
    "StatPearls".

    Deliberately not wrapped in ``_cached_source_response``: that cache
    exists to stop grouped rollouts racing a rate limiter into *different*
    evidence for one anchor state. BM25 over a frozen index is already
    deterministic and local, so the cache would only add a disk write.
    """

    query = _clean_query(query)
    if limit <= 0:
        raise ValueError("limit must be positive")
    searcher, store = _local_statpearls_index()
    hits = searcher.search(query, limit)  # [(global row id, score), ...]
    documents = store.get([row for row, _ in hits]) if hits else []
    results = []
    for document in documents:
        # doc_id is "<source_name>:<chunk id>" (see CorpusStore.build); the
        # chunk id is the source nxml article plus its chunk index.
        chunk_id = document["doc_id"].split(":", 1)[-1]
        results.append(
            {
                "source": "StatPearls",
                "id": chunk_id,
                "url": f"{LOCAL_STATPEARLS_URL_SCHEME}://{chunk_id}",
                "title": document["title"],
                "content": document["content"],
                "date": "",
            }
        )
    return {
        "database": "StatPearls",
        "query": query,
        "executed_query": query,
        "sort": "relevance",
        "results": results,
        "errors": [],
    }


MEDLINEPLUS_API = "https://wsearch.nlm.nih.gov/ws/query"
_MEDLINEPLUS_LIMITER = _RateLimiter()
_MEDLINEPLUS_TAGS = re.compile(r"<[^>]+>")


def _medlineplus_text(value: str) -> str:
    """wsearch values carry escaped highlight markup; return plain text."""

    return " ".join(_MEDLINEPLUS_TAGS.sub(" ", html.unescape(value or "")).split())


def search_medlineplus(query: str, limit: int = 15) -> dict:
    """Search MedlinePlus health topics (NIH-curated general disease pages).

    Documented service limit is 85 requests/min/IP; the shared limiter
    defaults well under it (``MEDLINEPLUS_RPS``, 1/s). Responses are cached
    in the shared disk store: health topics change rarely, and grouped RL
    rollouts need identical observations for identical queries.
    """

    query = _clean_query(query)
    if limit <= 0:
        raise ValueError("limit must be positive")
    return _cached_source_response(
        "medlineplus", query, limit, lambda: _fetch_medlineplus(query, limit)
    )


def _fetch_medlineplus(query: str, limit: int) -> dict:
    _MEDLINEPLUS_LIMITER.wait(_env_float("MEDLINEPLUS_RPS", 1.0))
    payload = _xml_request(
        MEDLINEPLUS_API,
        {"db": "healthTopics", "term": query, "retmax": limit},
    )
    results = []
    for document in payload.iter("document"):
        fields = {}
        for content in document.iter("content"):
            fields[content.get("name", "")] = "".join(content.itertext())
        title = _medlineplus_text(fields.get("title", ""))
        summary = _medlineplus_text(fields.get("FullSummary", ""))
        url = document.get("url", "")
        if not title or not url:
            continue
        results.append(
            {
                "source": "MedlinePlus",
                "id": url,
                "url": url,
                "title": title,
                "content": summary,
            }
        )
        if len(results) == limit:
            break
    return {
        "database": "MedlinePlus",
        "query": query,
        "executed_query": query,
        "sort": "relevance",
        "results": results,
    }


def search_wikipedia(query: str, limit: int = 15) -> dict:
    """Search English Wikipedia and return lead-section evidence."""

    query = _clean_query(query)
    if limit <= 0:
        raise ValueError("limit must be positive")
    if os.environ.get("DISABLE_WIKIPEDIA", "").lower() in {"1", "true", "yes"}:
        return {
            "database": "Wikipedia",
            "query": query,
            "executed_query": query,
            "sort": "relevance",
            "results": [],
            "skipped": "disabled by DISABLE_WIKIPEDIA",
        }
    return _cached_source_response(
        "wikipedia", query, limit, lambda: _fetch_wikipedia(query, limit)
    )


def _fetch_wikipedia(query: str, limit: int) -> dict:
    payload = _json_request(
        WIKIPEDIA_API,
        {
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrlimit": limit,
            "prop": "extracts|info",
            "exintro": 1,
            "explaintext": 1,
            "inprop": "url",
            "redirects": 1,
            "format": "json",
            "formatversion": 2,
        },
    )
    pages = payload.get("query", {}).get("pages", [])
    pages.sort(key=lambda page: page.get("index", 10**9))
    return {
        "database": "Wikipedia",
        "query": query,
        "executed_query": query,
        "sort": "relevance",
        "results": [
            {
                "source": "Wikipedia",
                "id": str(page["pageid"]),
                "url": page.get(
                    "fullurl",
                    "https://en.wikipedia.org/wiki/"
                    + urllib.parse.quote(page.get("title", "").replace(" ", "_")),
                ),
                "title": page.get("title", ""),
                "content": page.get("extract", ""),
            }
            for page in pages
        ],
    }


SEARCH_FUNCTIONS = {
    "pubmed": search_pubmed,
    "statpearls": search_statpearls,
    "statpearls_local": search_statpearls_local,
    "bookshelf": search_bookshelf,
    "medlineplus": search_medlineplus,
    "wikipedia": search_wikipedia,
}

# The registry gained sources over time; callers that do not pick get the
# original three-source AgentClinic fan-out unchanged. "statpearls",
# "statpearls_local" and "bookshelf" should not run together — the first two
# are the same StatPearls text served over the network and off a local index,
# and both are subsets of the whole Bookshelf.
DEFAULT_INTERNET_SOURCES = ("pubmed", "statpearls", "wikipedia")

LOCAL_STATPEARLS_ENV = "MEDSEARCH_LOCAL_STATPEARLS"


def default_internet_sources() -> tuple:
    """The default fan-out, honouring the local-StatPearls switch.

    ``MEDSEARCH_LOCAL_STATPEARLS=1`` swaps ``statpearls`` (live NCBI
    Bookshelf) for ``statpearls_local`` (the on-disk BM25 index). Off by
    default and read per call rather than at import: it is an operator
    decision made when the search server starts, a missing or half-built
    corpus must never silently displace a working network source, and a
    module-level constant would freeze whichever value the first import
    happened to observe.
    """

    if os.environ.get(LOCAL_STATPEARLS_ENV, "").lower() not in {"1", "true", "yes"}:
        return DEFAULT_INTERNET_SOURCES
    return tuple(
        "statpearls_local" if name == "statpearls" else name
        for name in DEFAULT_INTERNET_SOURCES
    )


# Local corpus -> the live source it is a twin of. ``textbooks_local`` is
# deliberately ABSENT: NCBI Bookshelf textbooks have no live source in this
# registry, so it keeps the raw query and the caller's default limit (the
# search server sizes it explicitly via server.LOCAL_SOURCE_LIMITS).
_LIVE_TWIN = {
    "pubmed_local": "pubmed",
    "statpearls_local": "statpearls",
    "wikipedia_local": "wikipedia",
}


def _for_source(name: str, overrides: dict, default):
    """Per-source override lookup, with a local corpus inheriting whatever
    the caller configured for the live source it twins (``_LIVE_TWIN``).

    Serving a source locally swaps its *backend*, not the evidence budget or
    the query plan: callers keyed on the live names (``DEFAULT_SOURCE_LIMITS``
    in session.py, the v6 query rewriter, which both emit "pubmed"/
    "statpearls"/"wikipedia") must keep applying to the local twin instead of
    silently dropping back to the unsized, unrewritten default -- for the
    ``MEDSEARCH_LOCAL_STATPEARLS`` swap and, since the wiki integration, for a
    fully local training fan-out too. An explicit override keyed on the local
    name itself always wins over the inherited one.
    """

    if name in overrides:
        return overrides[name]
    twin = _LIVE_TWIN.get(name)
    if twin is not None and twin in overrides:
        return overrides[twin]
    return default


def plan_candidate_queries(candidate: str) -> dict[str, str]:
    """Deterministic v1 plan for a doctor-proposed diagnostic candidate."""

    candidate = _clean_query(candidate)
    pubmed = candidate if "diagnos" in candidate.lower() else f"{candidate} diagnosis"
    return {
        "pubmed": pubmed,
        "statpearls": candidate,
        "wikipedia": candidate,
    }


def format_internet_evidence(search: dict) -> str:
    """Render one structured internet search for an evidence prompt."""

    documents = []
    for source in search.get("sources", []):
        database = source.get("database", "Unknown")
        for item in source.get("results", []):
            identifier = item.get("pmid") or item.get("id") or "unknown"
            title = item.get("title", "Untitled")
            content = item.get("content") or item.get("abstract") or ""
            url = item.get("url", "")
            documents.append(
                f"[{database} {identifier}] {title}\n{content}\nURL: {url}".strip()
            )
    return "\n\n".join(documents) or "No results."


def search_internet(
    query: str,
    limit: int = 15,
    source_queries: Optional[dict[str, str]] = None,
    exclude_pmcids=(),
    exclude_pmids=(),
    limits: Optional[dict[str, int]] = None,
    statpearls_deadline_seconds: Optional[float] = None,
    pubmed_clinical_filter: bool = False,
    source_names=None,
) -> dict:
    """Run the multi-source ``internet`` search explicitly.

    ``query`` is the original clinical information need. ``source_queries``
    optionally supplies a query tailored to one or more backends. Keeping both
    in the trace makes query optimization measurable instead of silently
    rewriting what the doctor asked. ``limits`` optionally sets a per-source
    result count (e.g. ``{"pubmed": 10, "statpearls": 5, "wikipedia": 5}``);
    every selected source is always searched — sources are sized, not
    silently dropped. ``source_names`` selects which registered sources run
    (default: ``default_internet_sources()`` — the original three-source
    AgentClinic fan-out, with StatPearls served locally when
    ``MEDSEARCH_LOCAL_STATPEARLS`` is set).
    """

    query = _clean_query(query)
    selected = tuple(source_names or default_internet_sources())
    unknown_selected = set(selected) - set(SEARCH_FUNCTIONS)
    if unknown_selected:
        raise ValueError(
            f"unknown search source(s): {', '.join(sorted(unknown_selected))}"
        )
    source_queries = source_queries or {}
    unknown = set(source_queries) - set(SEARCH_FUNCTIONS)
    if unknown:
        raise ValueError(f"unknown search source(s): {', '.join(sorted(unknown))}")
    unknown_limits = set(limits or {}) - set(SEARCH_FUNCTIONS)
    if unknown_limits:
        raise ValueError(
            f"unknown search source(s): {', '.join(sorted(unknown_limits))}"
        )
    plan = {
        name: _clean_query(_for_source(name, source_queries, query))
        for name in selected
    }
    source_limits = {
        name: _for_source(name, limits or {}, limit) for name in selected
    }
    sources = []
    errors = []
    failed = 0
    for name in selected:
        started = time.monotonic()
        LOGGER.info(
            "SOURCE START source=%s query=%r limit=%d",
            name, plan[name], source_limits[name],
        )
        try:
            # Optional kwargs are passed only when set, so injected test
            # doubles with a plain (query, limit) signature keep working.
            extra = {}
            if name in ("pubmed", "pubmed_local"):
                if exclude_pmcids or exclude_pmids:
                    extra.update(
                        exclude_pmcids=exclude_pmcids, exclude_pmids=exclude_pmids
                    )
                # clinical_filter stays "pubmed"-only: the local search_fn
                # signature (local_corpus.source.make_local_search) does not
                # accept it, and widening this to "pubmed_local" too would
                # TypeError -> get caught by the per-source try/except below
                # -> silently report pubmed_local as a failed source whenever
                # pubmed_clinical_filter=True (a live config -- see
                # eval_search_diagnosis.py's v2 arm). StatPearls/textbook
                # snippets carry no PMIDs either way; case-report leakage
                # lives in the PubMed corpus only.
                if name == "pubmed" and pubmed_clinical_filter:
                    extra["clinical_filter"] = True
            elif name == "statpearls" and statpearls_deadline_seconds is not None:
                extra["deadline_seconds"] = statpearls_deadline_seconds
            result = SEARCH_FUNCTIONS[name](
                plan[name], source_limits[name], **extra
            )
            sources.append(result)
            LOGGER.info(
                "SOURCE OK source=%s results=%d elapsed=%.2fs query=%r",
                name, len(result.get("results", [])),
                time.monotonic() - started, plan[name],
            )
        except Exception as exc:  # one source failure must not erase the others
            failed += 1
            error = f"{type(exc).__name__}: {exc}"
            errors.append({"source": name, "query": plan[name], "error": error})
            LOGGER.warning(
                "SOURCE FAIL source=%s elapsed=%.2fs query=%r exception=%r cause=%r",
                name, time.monotonic() - started, plan[name], exc,
                exc.__cause__ or exc.__context__,
            )
            sources.append(
                {
                    "database": name,
                    "query": plan[name],
                    "executed_query": plan[name],
                    "results": [],
                    "error": error,
                }
            )
    log = LOGGER.warning if failed else LOGGER.info
    log(
        "SOURCE SUMMARY total=%d succeeded=%d failed=%d all_failed=%s query=%r",
        len(sources), len(sources) - failed, failed,
        bool(sources) and failed == len(sources), query,
    )
    return {
        "database": "internet",
        "query": query,
        "query_plan": plan,
        "sources": sources,
        "errors": errors,
        "all_failed": bool(sources) and failed == len(sources),
    }


def search_textbooks(query: str, limit: int = 15) -> dict:
    """Reserved interface for a licensed, locally indexed textbook corpus.

    AgentClinic describes an 18-textbook database but does not expose it as a
    public search API.  Failing explicitly prevents experiments from silently
    treating web evidence as a reproduction of Adaptive RAG (Book).
    """

    _clean_query(query)
    if limit <= 0:
        raise ValueError("limit must be positive")
    raise NotImplementedError(
        "textbook search requires a licensed corpus and a configured local index"
    )
