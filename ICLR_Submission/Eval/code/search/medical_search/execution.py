"""Execute a validated medical query plan with an explicit search budget."""

import logging
import re
import time
from typing import Optional

from .ranking import merge_and_rank
from .sources import SEARCH_FUNCTIONS, plan_candidate_queries

LOGGER = logging.getLogger(__name__)


_STOPWORDS = {
    "and", "are", "for", "from", "has", "have", "the", "this", "that",
    "with", "what", "which", "diagnosis", "differential", "patient",
}


def _terms(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", str(text).lower())
        if len(token) > 2 and token not in _STOPWORDS
    }


def select_evidence(
    plan: dict,
    evidence: list[dict],
    max_documents: int = 8,
    max_chars_per_document: int = 1800,
    max_total_chars: int = 12000,
) -> list[dict]:
    """Select ranked evidence in final-rank order under a hard context budget."""

    if min(max_documents, max_chars_per_document, max_total_chars) <= 0:
        raise ValueError("evidence budgets must be positive")
    need = " ".join(
        [
            plan.get("clinical_question", ""),
            plan.get("phenotype_query", ""),
            *plan.get("key_findings", []),
        ]
    )
    need_terms = _terms(need)
    if evidence and all("fusion_score" in item for item in evidence):
        # Ranking already fused source-native ranks and BM25. Re-ranking here
        # would silently replace that method and can promote a weak source only
        # to satisfy diversity. Preserve the auditable final rank instead.
        ordered = sorted(
            evidence,
            key=lambda item: (item.get("rank", 10**9), -item["fusion_score"]),
        )
    else:
        # Compatibility fallback for callers that supply unranked documents.
        ranked = []
        for position, item in enumerate(evidence):
            title_terms = _terms(item.get("title", ""))
            content_terms = _terms(item.get("content") or item.get("abstract") or "")
            score = 2 * len(need_terms & title_terms) + len(need_terms & content_terms)
            ranked.append((score, -item.get("rank", position + 1), -position, item))
        ranked.sort(reverse=True, key=lambda row: row[:3])
        ordered = [item for _, _, _, item in ranked]

    selected = []
    total = 0
    for item in ordered:
        if len(selected) == max_documents or total >= max_total_chars:
            break
        content = str(item.get("content") or item.get("abstract") or "").strip()
        allowance = min(max_chars_per_document, max_total_chars - total)
        if allowance <= 0:
            break
        content = content[:allowance]
        selected.append({**item, "content": content})
        total += len(content)
    return selected


def format_evidence_prompt(evidence: list[dict]) -> str:
    """Format selected evidence with stable, inspectable citation labels."""

    blocks = []
    for number, item in enumerate(evidence, 1):
        identifier = item.get("pmid") or item.get("id") or "unknown"
        label = f"E{number}"
        blocks.append(
            f"[{label} | {item.get('database')} {identifier}] {item.get('title', '')}\n"
            f"{item.get('content', '')}\nURL: {item.get('url', '')}"
        )
    return "\n\n".join(blocks) or "No relevant evidence was retrieved."


def rank_source_results(
    query: str,
    sources: list[dict],
    max_documents: int = 8,
    max_chars_per_document: int = 1800,
    max_total_chars: int = 12000,
    reranker=None,
) -> dict:
    """Merge and rank already-fetched source results without a query planner."""

    query = " ".join(str(query).split()).strip()
    if not query:
        raise ValueError("ranking query must not be empty")
    occurrences = []
    for source_index, source in enumerate(sources, 1):
        database = source.get("database", "Unknown")
        executed_query = source.get("executed_query") or source.get("query") or query
        list_id = f"manual:{source_index}:{database}:{executed_query}"
        for rank, item in enumerate(source.get("results", []), 1):
            occurrences.append(
                {
                    "list_id": list_id,
                    "stage": "manual",
                    "topic": query,
                    "query": executed_query,
                    "database": database,
                    "rank": rank,
                    **item,
                }
            )
    evidence = merge_and_rank(occurrences, query, reranker=reranker)
    plan = {
        "clinical_question": query,
        "phenotype_query": query,
        "key_findings": [],
    }
    selected = select_evidence(
        plan,
        evidence,
        max_documents=max_documents,
        max_chars_per_document=max_chars_per_document,
        max_total_chars=max_total_chars,
    )
    ranked_with_ce = bool(evidence) and evidence[0].get("ranking_method") == "fusion_v2_ce"
    return {
        # The historical name is kept verbatim for the deterministic path so
        # existing traces remain comparable across runs.
        "method": (
            "manual_query_fusion_v2_ce" if ranked_with_ce
            else "manual_query_bm25_rrf_v1"
        ),
        "evidence_occurrences": occurrences,
        "evidence": evidence,
        "selected_evidence": selected,
        "evidence_text": format_evidence_prompt(selected),
    }


def planned_searches(plan: dict) -> list[dict]:
    """Flatten planner v2 into auditable source/query calls."""

    calls = [
        {
            "stage": "phenotype",
            "topic": "broad phenotype",
            "source": "pubmed",
            "query": plan["phenotype_query"],
        }
    ]
    for group_name, stage, name_field in (
        ("syndrome_queries", "syndrome", "topic"),
        ("candidate_queries", "candidate", "diagnosis"),
    ):
        for group in plan[group_name]:
            for source in ("pubmed", "statpearls", "wikipedia"):
                calls.append(
                    {
                        "stage": stage,
                        "topic": group[name_field],
                        "source": source,
                        "query": group["queries"][source],
                    }
                )
    return _deduplicate_calls(calls)


def planned_direct_searches(plan: dict) -> list[dict]:
    """Expand arm A's raw doctor topics without an optimizer model call."""

    calls = []
    for item in plan["search_topics"]:
        topic = item["topic"]
        queries = plan_candidate_queries(topic)
        for source in ("pubmed", "statpearls", "wikipedia"):
            calls.append(
                {
                    "stage": "direct",
                    "topic": topic,
                    "source": source,
                    "query": queries[source],
                }
            )
    return _deduplicate_calls(calls)


def _deduplicate_calls(calls: list[dict]) -> list[dict]:
    """Remove identical backend queries while preserving the first trace entry."""

    unique = []
    seen = set()
    for call in calls:
        key = (call["source"], " ".join(call["query"].lower().split()))
        if key in seen:
            continue
        seen.add(key)
        unique.append(call)
    return unique


def execute_query_plan(
    plan: dict,
    limit: int = 15,
    functions: Optional[dict] = None,
    exclude_pmcids=(),
    exclude_pmids=(),
) -> dict:
    """Execute every planned call, retaining errors and deduplicated evidence."""

    calls = planned_searches(plan)
    return _execute_calls(
        plan, calls, limit, functions,
        exclude_pmcids=exclude_pmcids,
        exclude_pmids=exclude_pmids,
    )


def execute_direct_plan(
    plan: dict,
    limit: int = 15,
    functions: Optional[dict] = None,
    exclude_pmcids=(),
    exclude_pmids=(),
) -> dict:
    """Execute arm A with the same sources, selector, and result schema."""

    calls = planned_direct_searches(plan)
    return _execute_calls(
        plan, calls, limit, functions,
        exclude_pmcids=exclude_pmcids,
        exclude_pmids=exclude_pmids,
    )


def _execute_calls(
    plan: dict,
    calls: list[dict],
    limit: int,
    functions,
    exclude_pmcids=(),
    exclude_pmids=(),
) -> dict:
    if limit <= 0:
        raise ValueError("limit must be positive")
    functions = functions or SEARCH_FUNCTIONS
    searches = []
    occurrences = []
    succeeded = 0
    failed = 0
    for call_number, call in enumerate(calls, 1):
        started = time.monotonic()
        LOGGER.info(
            "SEARCH START call=%d/%d source=%s query=%r limit=%d",
            call_number, len(calls), call["source"], call["query"], limit,
        )
        try:
            if call["source"] == "pubmed" and (exclude_pmcids or exclude_pmids):
                result = functions[call["source"]](
                    call["query"], limit,
                    exclude_pmcids=exclude_pmcids,
                    exclude_pmids=exclude_pmids,
                )
            else:
                result = functions[call["source"]](call["query"], limit)
            error = None
            succeeded += 1
            LOGGER.info(
                "SEARCH OK call=%d/%d source=%s results=%d elapsed=%.2fs query=%r",
                call_number, len(calls), call["source"],
                len(result.get("results", [])), time.monotonic() - started,
                call["query"],
            )
        except Exception as exc:  # one external source must not erase the case
            result = None
            error = f"{type(exc).__name__}: {exc}"
            failed += 1
            LOGGER.warning(
                "SEARCH FAIL call=%d/%d source=%s elapsed=%.2fs query=%r exception=%r cause=%r",
                call_number, len(calls), call["source"],
                time.monotonic() - started, call["query"], exc,
                exc.__cause__ or exc.__context__,
            )
        record = {**call, "result": result, "error": error}
        searches.append(record)
        if result is None:
            continue
        for rank, item in enumerate(result.get("results", []), 1):
            occurrences.append(
                {
                    "list_id": f"{len(searches)}:{call['source']}:{call['query']}",
                    "stage": call["stage"],
                    "topic": call["topic"],
                    "query": call["query"],
                    "database": result.get("database"),
                    "rank": rank,
                    **item,
                }
            )
    log = LOGGER.warning if failed else LOGGER.info
    log(
        "SEARCH SUMMARY total=%d succeeded=%d failed=%d all_failed=%s",
        len(calls), succeeded, failed, bool(calls) and failed == len(calls),
    )
    ranking_query = " ".join(
        [
            plan.get("clinical_question", ""),
            plan.get("phenotype_query", ""),
            *plan.get("key_findings", []),
        ]
    )
    evidence = merge_and_rank(occurrences, ranking_query)
    selected = select_evidence(plan, evidence)
    return {
        "search_budget": {
            "planned_calls": len(calls),
            "results_per_call": limit,
        },
        "searches": searches,
        "evidence_occurrences": occurrences,
        "evidence": evidence,
        "selected_evidence": selected,
        "evidence_text": format_evidence_prompt(selected),
        "errors": sum(search["error"] is not None for search in searches),
        "all_failed": bool(searches) and all(
            search["result"] is None for search in searches
        ),
    }
