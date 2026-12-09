"""Auditable PubMed retrieval via NCBI E-utilities.

The search baseline needs more than an abstract string: a result must retain
the exact query and enough citation metadata to reproduce and inspect it.
Requests are rate-limited according to NCBI's keyless/keyed limits and cached
on disk so reruns do not silently search a newer PubMed snapshot. The disk
cache is an append-only JSONL file: RL rollouts issue tens of thousands of
searches, and appending one line per miss stays O(1) where rewriting one big
JSON document per miss was O(cache). Frozen responses also keep grouped RL
rollouts (GiGPO) deterministic: the same query always yields the same
observation once any rollout has fetched it.

This module assumes it is the only process talking to NCBI on this API key
(the retrieval server topology). The rate limiter and single-flight guards
are therefore in-process only — see MEDICAL_SEARCH.md's one-client rule.
"""

import json
import http.client
import logging
import os
import random
import threading
import time
import urllib.parse
import urllib.request
import urllib.error
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
REPO_ROOT = Path(os.environ.get("TRUSTMED_ROOT") or Path(__file__).resolve().parents[1])
CACHE_PATH = REPO_ROOT / "Dataset" / "corpus" / "pubmed.json"
# v6: cache values became {articles, executed, attempted} when zero-hit
# query relaxation landed; earlier list-valued rows must not be reused.
CACHE_VERSION = 6
LOGGER = logging.getLogger(__name__)

# PubMed's official broad diagnostic Clinical Query. This favours papers about
# diagnosis/differential diagnosis over incidental mentions of a disease.
DIAGNOSIS_FILTER = (
    "(sensitiv*[Title/Abstract] OR sensitivity and specificity[MeSH Terms] "
    "OR diagnose[Title/Abstract] OR diagnosed[Title/Abstract] "
    "OR diagnoses[Title/Abstract] OR diagnosing[Title/Abstract] "
    "OR diagnosis[Title/Abstract] OR diagnostic[Title/Abstract] "
    "OR diagnosis[MeSH:noexp] OR diagnostic equipment[MeSH:noexp] "
    "OR diagnostic errors[MeSH:noexp] OR diagnostic imaging[MeSH:noexp] "
    "OR diagnostic services[MeSH:noexp] "
    "OR diagnosis, differential[MeSH:noexp] "
    "OR diagnosis[Subheading:noexp])"
)


class _RateLimiter:
    """Thread-safe request-start limiter shared by concurrent case rollouts."""

    def __init__(self):
        self._lock = threading.Lock()
        self._next_call = 0.0

    def wait(self, requests_per_second: float, deadline: float = None) -> None:
        if requests_per_second <= 0:
            raise ValueError("requests_per_second must be positive")
        interval = 1.0 / requests_per_second
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next_call)
            if deadline is not None and start >= deadline:
                raise TimeoutError("request deadline exceeded while rate limited")
            self._next_call = start + interval
        delay = start - now
        if delay > 0:
            time.sleep(delay)


_EUTILS_LIMITER = _RateLimiter()
_CACHE_LOCK = threading.Lock()
_CACHE = {"path": None, "data": {}}
_FLIGHTS = {}
_FLIGHTS_GUARD = threading.Lock()
_METRICS = Counter()

# Boolean operators are the one part of a PubMed query where letter case is
# officially significant, so key normalization must never fold them.
_BOOLEAN_OPERATORS = {"AND", "OR", "NOT"}


def metrics() -> dict:
    """Cumulative process-level counters for the retrieval server's /health."""

    return dict(_METRICS)


def cache_size() -> int:
    """Number of cached query rows currently loaded (for /health)."""

    with _CACHE_LOCK:
        return len(_load_cache_locked())


def _normalize_query(query: str) -> str:
    """Canonical cache-key form: identical intent must share one cache row."""

    tokens = str(query).split()
    joined = " ".join(
        token if token in _BOOLEAN_OPERATORS else token.lower() for token in tokens
    )
    return joined.rstrip(" .,;:")


def _cache_file() -> Path:
    return CACHE_PATH.with_name(CACHE_PATH.stem + "_cache.jsonl")


def _load_cache_locked() -> dict:
    """Load (once per path) the JSONL cache; caller holds _CACHE_LOCK."""

    path = _cache_file()
    if _CACHE["path"] == path:
        return _CACHE["data"]
    data = {}
    lines = duplicates = 0
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    # A torn final line from a crash mid-append is expected;
                    # anything else would also be re-fetched harmlessly.
                    continue
                lines += 1
                if row["k"] in data:
                    duplicates += 1
                else:
                    data[row["k"]] = row["v"]
    if lines > 100 and duplicates > 0.2 * lines:
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            for key, value in data.items():
                handle.write(json.dumps({"k": key, "v": value}, ensure_ascii=False) + "\n")
        temporary.replace(path)
        LOGGER.info("PUBMED CACHE compacted %d lines to %d", lines, len(data))
    _CACHE["path"] = path
    _CACHE["data"] = data
    return data


def _cache_get(key: str):
    with _CACHE_LOCK:
        return _load_cache_locked().get(key)


def _cache_put(key: str, value):
    """First writer wins; the entry is appended durably before use."""

    with _CACHE_LOCK:
        data = _load_cache_locked()
        if key in data:
            return data[key]
        data[key] = value
        path = _cache_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"k": key, "v": value}, ensure_ascii=False) + "\n")
        return value


def _flight_lock(key: str) -> threading.Lock:
    with _FLIGHTS_GUARD:
        return _FLIGHTS.setdefault(key, threading.Lock())


def _retry_delay(attempt: int, retry_after: str = None) -> float:
    if retry_after:
        try:
            return max(0.0, float(retry_after))
        except ValueError:
            pass
    base = min(60.0, 2 ** attempt)
    return base + random.uniform(0, base * 0.25)


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    return default if not value else float(value)


def _get(op: str, **params) -> bytes:
    key = os.environ.get("NCBI_API_KEY")
    if key:
        params["api_key"] = key
    params.setdefault("tool", "TrustMedRL")
    if os.environ.get("NCBI_EMAIL"):
        params.setdefault("email", os.environ["NCBI_EMAIL"])
    documented_rps = 10.0 if key else 3.0
    requests_per_second = _env_float("NCBI_EUTILS_RPS", documented_rps)
    timeout = _env_float("NCBI_EUTILS_TIMEOUT_SECONDS", 30.0)
    attempts = int(os.environ.get("NCBI_EUTILS_ATTEMPTS", "4"))
    if attempts <= 0:
        raise ValueError("NCBI_EUTILS_ATTEMPTS must be positive")

    url = f"{EUTILS}/{op}.fcgi?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(
        url, headers={"User-Agent": "TrustMed-RL/medical-search"}
    )
    for attempt in range(attempts):
        # Every retry consumes rate-limit capacity too. Reserving request starts
        # under a lock prevents concurrent case threads from waking together.
        _EUTILS_LIMITER.wait(requests_per_second)
        _METRICS["requests"] += 1
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            # NCBI can briefly throttle or fail even when the documented request
            # rate is respected. Retry only transient responses; malformed
            # queries and authentication errors should remain visible.
            if error.code == 429:
                _METRICS["retries_429"] += 1
            if error.code not in (429, 500, 502, 503, 504) or attempt == attempts - 1:
                raise
            retry_after = error.headers.get("Retry-After")
            time.sleep(_retry_delay(attempt, retry_after))
        except (
            urllib.error.URLError,
            TimeoutError,
            http.client.RemoteDisconnected,
        ):
            if attempt == attempts - 1:
                raise
            time.sleep(_retry_delay(attempt))
    raise RuntimeError("unreachable")


def _text(node) -> str:
    return "" if node is None else "".join(node.itertext()).strip()


def _normalize_pmcid(value: str) -> str:
    value = str(value or "").strip().upper()
    if value and not value.startswith("PMC"):
        value = f"PMC{value}"
    return value


def _normalize_pmid(value: str) -> str:
    return str(value or "").strip()


def _identifier_values(values) -> list:
    return [values] if isinstance(values, str) else list(values or ())


# Function words dropped when truncating an unstructured query. Clinical
# content words (findings, drugs, anatomy) are never in this list — term
# -count truncation does the heavy lifting.
_RELAX_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "by", "for", "from", "has", "have",
    "in", "into", "is", "its", "of", "on", "or", "that", "the", "their",
    "this", "to", "was", "were", "with",
}


def _esearch_count(query: str) -> int:
    found = json.loads(
        _get("esearch", db="pubmed", term=query, retmax=0, retmode="json")
    )
    return int(found["esearchresult"].get("count", 0))


def relaxation_ladder(query: str) -> list[str]:
    """Progressively broader PubMed queries derived from ``query``.

    PubMed ANDs every term after automatic term mapping, so a long
    natural-language query usually matches nothing (measured: 73-82% of live
    dialogue searches returned zero PubMed documents). The ladder:

    1. Boolean queries (the preferred form — concept groups OR'd inside,
       AND between): drop the LAST ``AND`` group repeatedly. Authors put the
       core concept first, qualifiers later.
    2. Unstructured queries: strip quotes, drop function words, then keep the
       first 8 and then the first 5 content terms — leading terms carry the
       disease/finding, trailing terms carry qualifiers like "clinical
       features and histopathology" that kill recall.
    """

    query = " ".join(str(query).split()).strip()
    variants = []

    def add(candidate: str) -> None:
        # Parentheses are kept: PubMed accepts a fully wrapped group, and
        # stripping them blindly would break '("a" OR "b") AND c' prefixes.
        candidate = " ".join(candidate.split())
        if candidate and candidate.lower() not in {v.lower() for v in variants}:
            variants.append(candidate)

    if " AND " in query:
        groups = [group.strip() for group in query.split(" AND ") if group.strip()]
        for keep in range(len(groups) - 1, 0, -1):
            add(" AND ".join(groups[:keep]))
    else:
        unquoted = query.replace('"', " ")
        tokens = [
            token for token in unquoted.split()
            if token.lower() not in _RELAX_STOPWORDS
        ]
        for keep in (8, 5):
            if len(tokens) > keep:
                add(" ".join(tokens[:keep]))
        if len(tokens) >= 3 and len(variants) < 2:
            add(" ".join(tokens[:3]))
    return variants


def _articles_relaxed(query: str, n: int) -> tuple[list[dict], str, list[str]]:
    """Fetch articles, walking the relaxation ladder while nothing matches.

    Returns (articles, executed_query, attempted_queries). Each ladder step
    costs one cheap ``retmax=0`` count probe; the full fetch runs once, on
    the first variant with hits.
    """

    attempted = [query]
    if _esearch_count(query) > 0:
        return _articles(query, n), query, attempted
    for variant in relaxation_ladder(query):
        attempted.append(variant)
        if _esearch_count(variant) > 0:
            LOGGER.info(
                "PUBMED RELAXED %r -> %r (step %d)",
                query, variant, len(attempted) - 1,
            )
            return _articles(variant, n), variant, attempted
    return [], query, attempted


def _articles(query: str, n: int) -> list[dict]:
    found = json.loads(
        _get(
            "esearch",
            db="pubmed",
            term=query,
            # Some PubMed records have no abstract. Fetch a larger candidate
            # window so the search function can still return close to n items.
            retmax=max(n * 2, 20),
            retmode="json",
            sort="relevance",
        )
    )
    pmids = found["esearchresult"]["idlist"]
    if not pmids:
        return []

    root = ET.fromstring(
        _get("efetch", db="pubmed", id=",".join(pmids), retmode="xml")
    )
    results = []
    for article in root.iter("PubmedArticle"):
        citation = article.find("MedlineCitation")
        body = " ".join(
            _text(part) for part in article.iter("AbstractText") if _text(part)
        ).strip()
        title = _text(article.find(".//ArticleTitle"))
        if citation is None or not title or not body:
            continue
        pmid = _text(citation.find("PMID"))
        pmcid = ""
        for article_id in article.findall(".//PubmedData/ArticleIdList/ArticleId"):
            if article_id.get("IdType", "").lower() == "pmc":
                pmcid = _normalize_pmcid(_text(article_id))
                break
        journal = _text(article.find(".//Journal/Title"))
        year = (
            _text(article.find(".//PubDate/Year"))
            or _text(article.find(".//ArticleDate/Year"))
            or _text(article.find(".//PubDate/MedlineDate"))
        )
        results.append(
            {
                "source": "PubMed",
                "pmid": pmid,
                "pmcid": pmcid,
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                "title": title,
                "abstract": body,
                "journal": journal,
                "year": year,
            }
        )
        if len(results) == n:
            break
    return results


class PubMed:
    """Cached, structured PubMed search used as a model search tool."""

    def __init__(self, n_abstracts: int = 3, clinical_filter: bool = True):
        self.n = n_abstracts
        self.clinical_filter = clinical_filter
        self.hits = self.misses = 0

    def search(
        self,
        query: str,
        exclude_pmcids=(),
        exclude_pmids=(),
    ) -> dict:
        query = " ".join(query.split()).strip()
        if not query:
            raise ValueError("PubMed query must not be empty")
        pubmed_query = (
            f"({query}) AND {DIAGNOSIS_FILTER}" if self.clinical_filter else query
        )
        # The key is normalized for identity only; the query NCBI executes is
        # the exact string above. Per-case exclusions are applied after lookup
        # and never become part of the cache identity, so the cached candidate
        # pool stays shared across cases.
        key = json.dumps(
            [CACHE_VERSION, _normalize_query(pubmed_query), self.n],
            ensure_ascii=False,
        )
        cached = _cache_get(key)
        if cached is None:
            # Single-flight: concurrent rollouts of the same case ask the same
            # question at the same moment. One thread fetches; the rest block
            # here and then read its cache entry instead of calling NCBI.
            with _flight_lock(key):
                cached = _cache_get(key)
                if cached is None:
                    self.misses += 1
                    _METRICS["cache_misses"] += 1
                    articles, executed, attempted = _articles_relaxed(
                        pubmed_query, self.n * 2
                    )
                    cached = _cache_put(key, {
                        "articles": articles,
                        "executed": executed,
                        "attempted": attempted,
                    })
                else:
                    self.hits += 1
                    _METRICS["cache_hits"] += 1
        else:
            self.hits += 1
            _METRICS["cache_hits"] += 1
        candidates = cached["articles"]
        executed_query = cached["executed"]
        attempted_queries = cached["attempted"]
        blocked_pmcids = {
            _normalize_pmcid(value)
            for value in _identifier_values(exclude_pmcids)
            if value
        }
        blocked_pmids = {
            _normalize_pmid(value)
            for value in _identifier_values(exclude_pmids)
            if value
        }
        excluded = [
            item for item in candidates
            if (
                _normalize_pmcid(item.get("pmcid")) in blocked_pmcids
                or _normalize_pmid(item.get("pmid")) in blocked_pmids
            )
        ]
        if excluded:
            LOGGER.info(
                "PUBMED ANTI-LEAKAGE excluded=%d pmcids=%s pmids=%s query=%r",
                len(excluded), sorted(blocked_pmcids), sorted(blocked_pmids), query,
            )
        results = [item for item in candidates if item not in excluded][: self.n]
        response = {
            "database": "PubMed",
            "query": query,
            "requested_query": pubmed_query,
            "executed_query": executed_query,
            "sort": "relevance",
            "results": results,
            "excluded_results": excluded,
        }
        if len(attempted_queries) > 1:
            response["relaxation_attempts"] = attempted_queries
        return response

    def abstracts(self, query: str) -> list[str]:
        """Compatibility view for callers that only need prompt text."""
        return [
            f"{item['title']} — {item['abstract']}"
            for item in self.search(query)["results"]
        ]
