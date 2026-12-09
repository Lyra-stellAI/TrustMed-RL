"""Deterministic fusion and reranking for heterogeneous medical search results.

The default path (``reranker=None``) is the frozen ``fusion_v1`` baseline:
RRF over source-native ranks fused with a local BM25 rank. An optional
cross-encoder reranker (e.g. MedCPT, see ``rerank_medcpt.py``) contributes a
third rank list fused with the same reciprocal-rank arithmetic — ranks, not
raw scores, because the lists do not share a calibrated scale.
"""

import logging
import math
import re
from collections import Counter, defaultdict
from urllib.parse import urlsplit, urlunsplit

LOGGER = logging.getLogger(__name__)


_WORD = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _WORD.findall(str(text).lower())


def _canonical_url(url: str) -> str:
    parts = urlsplit(str(url).strip())
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip("/"), "", ""))


def _document_key(database: str, item: dict) -> tuple:
    """Identify the same document, not merely two sources making the same claim."""

    identifier = item.get("pmid") or item.get("id")
    if identifier:
        return database.lower(), str(identifier).lower()
    url = _canonical_url(item.get("url", ""))
    if url:
        return "url", url
    return database.lower(), "title", " ".join(_tokens(item.get("title", "")))


def _bm25_scores(documents: list[dict], query: str) -> list[float]:
    """Small-corpus BM25 used only as a local second-stage reranker."""

    if not documents:
        return []
    query_terms = _tokens(query)
    bodies = [
        _tokens(f"{doc.get('title', '')} {doc.get('title', '')} "
                f"{doc.get('content') or doc.get('abstract') or ''}")
        for doc in documents
    ]
    average_length = sum(map(len, bodies)) / len(bodies) or 1.0
    frequencies = Counter(term for body in bodies for term in set(body))
    scores = []
    for body in bodies:
        counts = Counter(body)
        score = 0.0
        for term in set(query_terms):
            frequency = counts[term]
            if not frequency:
                continue
            inverse_document_frequency = math.log(
                1 + (len(bodies) - frequencies[term] + 0.5) / (frequencies[term] + 0.5)
            )
            denominator = frequency + 1.2 * (
                1 - 0.75 + 0.75 * len(body) / average_length
            )
            score += inverse_document_frequency * frequency * 2.2 / denominator
        scores.append(score)
    return scores


def merge_and_rank(
    occurrences: list[dict],
    query: str,
    rrf_k: int = 60,
    reranker=None,
    fusion_weights: tuple = (1.0, 1.0, 2.0),
) -> list[dict]:
    """Exact-deduplicate results, then fuse rank lists with (weighted) RRF.

    Each occurrence must include ``list_id`` and ``rank``. Repeated retrieval of
    the same document is retained in ``occurrences`` and increases its retrieval
    fusion score. Cross-source documents are not collapsed merely because their
    titles or claims are similar; independent provenance is useful evidence.

    ``reranker`` is an optional ``callable(query, documents) -> list[float]``
    (higher = more relevant). When given and healthy, its rank list joins the
    fusion with weight ``fusion_weights[2]`` and results are tagged
    ``ranking_method="fusion_v2_ce"``; when absent or failing, the output is
    the unchanged ``fusion_v1`` baseline (a reranker crash must never take a
    rollout down with it).
    """

    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")
    grouped = {}
    for occurrence in occurrences:
        key = _document_key(occurrence.get("database", ""), occurrence)
        if key not in grouped:
            grouped[key] = {
                key_name: value
                for key_name, value in occurrence.items()
                if key_name not in {"list_id", "rank", "stage", "topic", "query"}
            }
            grouped[key]["occurrences"] = []
        grouped[key]["occurrences"].append(
            {
                name: occurrence.get(name)
                for name in ("list_id", "rank", "stage", "topic", "query")
            }
        )

    documents = list(grouped.values())
    for document in documents:
        # A document can appear once in every query list. Only its best rank in
        # each list contributes, preventing duplicate API rows from inflating it.
        best_by_list = defaultdict(lambda: 10**9)
        for occurrence in document["occurrences"]:
            list_id = occurrence["list_id"]
            best_by_list[list_id] = min(best_by_list[list_id], occurrence["rank"])
        document["retrieval_rrf_score"] = sum(
            1.0 / (rrf_k + rank) for rank in best_by_list.values()
        )

    retrieval_order = sorted(
        range(len(documents)),
        key=lambda index: (-documents[index]["retrieval_rrf_score"], index),
    )
    retrieval_rank = {index: rank for rank, index in enumerate(retrieval_order, 1)}
    bm25 = _bm25_scores(documents, query)
    bm25_order = sorted(range(len(documents)), key=lambda index: (-bm25[index], index))
    bm25_rank = {index: rank for rank, index in enumerate(bm25_order, 1)}

    ce_scores = None
    if reranker is not None and documents:
        try:
            ce_scores = list(reranker(query, documents))
            if len(ce_scores) != len(documents):
                raise ValueError(
                    f"reranker returned {len(ce_scores)} scores "
                    f"for {len(documents)} documents"
                )
        except Exception:
            LOGGER.exception("reranker failed; falling back to fusion_v1")
            ce_scores = None
    ce_rank = {}
    if ce_scores is not None:
        ce_order = sorted(
            range(len(documents)), key=lambda index: (-ce_scores[index], index)
        )
        ce_rank = {index: rank for rank, index in enumerate(ce_order, 1)}

    retrieval_weight, bm25_weight, ce_weight = fusion_weights
    for index, document in enumerate(documents):
        document["bm25_score"] = bm25[index]
        fusion = (
            retrieval_weight / (rrf_k + retrieval_rank[index])
            + bm25_weight / (rrf_k + bm25_rank[index])
        )
        if ce_scores is not None:
            document["ce_score"] = ce_scores[index]
            fusion += ce_weight / (rrf_k + ce_rank[index])
        document["fusion_score"] = fusion
        document["ranking_method"] = (
            "fusion_v2_ce" if ce_scores is not None else "fusion_v1"
        )
    # Opposite retrieval/BM25 ranks can produce an exact RRF tie. Prefer the
    # case-relevant BM25 result rather than an accidental API/insertion order.
    documents.sort(
        key=lambda item: (-item["fusion_score"], -item["bm25_score"])
    )
    for rank, document in enumerate(documents, 1):
        document["rank"] = rank
    return documents
