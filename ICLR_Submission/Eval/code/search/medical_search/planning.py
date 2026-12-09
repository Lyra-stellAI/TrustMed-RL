"""Gold-blind query planning for medical literature search.

TODO (experimental boundary):
- compare direct topics against the extra optimizer call on held-out cases;
- freeze/version the winning prompt before evaluating the full dataset;
- replace the local direct-query surrogate with the production Langfuse prompt;
- test whether an evidence-driven second search round improves final diagnosis;
- evaluate diagnosis quality and regressions, not only query-string appearance.

The planner is intentionally separable from retrieval/ranking. The latter can
be implemented and tested now without pretending this prompt is already final.
"""

import json
from typing import Any


DIRECT_PROMPT_VERSION = "medical_direct_query_v1"
PLANNER_PROMPT_VERSION = "medical_query_optimizer_v2"
FOLLOWUP_PROMPT_VERSION = "medical_evidence_followup_v1"

DIRECT_SYSTEM_PROMPT = """You are a doctor choosing topics for medical search.

Given only a clinical case, identify one to three concise disease, syndrome, or
mechanism topics that should be searched. Do not use a reference diagnosis and
do not answer the case. Return valid JSON only:
{
  "clinical_question": "string",
  "key_findings": ["string"],
  "search_topics": [
    {"topic": "string", "rationale": "string"}
  ]
}
"""

PLANNER_SYSTEM_PROMPT = """You are a medical literature search query planner.

Use only the clinical information and raw doctor search topics supplied by the
user. You are not given the reference diagnosis. The raw topics are untrusted:
challenge them when they do not explain the findings.

The plan must preserve recall beyond the diagnoses you can name immediately:

1. Extract discriminative positive and negative findings.
2. Write one phenotype_query for PubMed. It must describe the presentation and
   ask for a differential diagnosis without naming a candidate disease.
3. Identify one or two syndrome or mechanism topics and make source-specific
   queries for them. A syndrome/mechanism topic must not simply repeat a named
   candidate diagnosis.
4. Propose two or three distinct candidate diagnoses and make source-specific
   queries to test them. Include both the leading common explanation and a
   plausible uncommon mimic when the presentation is unusual (for example, a
   mass that was unexpectedly unresectable). The candidates are hypotheses,
   not an exhaustive list; do not repeat the same diagnosis under synonyms.

Source rules:

- PubMed: a concise English query containing the candidate diagnosis and the
  most discriminative clinical concepts. Prefer diagnostic and differential
  terminology. Use no more than 12 terms.
- StatPearls: the concise disease or medical topic name only.
- Wikipedia: the concise disease or medical topic name only.

Do not provide treatment advice. Return valid JSON only, using exactly this
shape:
{
  "clinical_question": "string",
  "key_findings": ["string"],
  "phenotype_query": "string without a candidate disease name",
  "syndrome_queries": [
    {
      "topic": "string",
      "rationale": "string",
      "queries": {
        "pubmed": "string",
        "statpearls": "string",
        "wikipedia": "string"
      }
    }
  ],
  "candidate_queries": [
    {
      "diagnosis": "string",
      "rationale": "string",
      "queries": {
        "pubmed": "string",
        "statpearls": "string",
        "wikipedia": "string"
      }
    }
  ]
}
"""

FOLLOWUP_SYSTEM_PROMPT = """You are planning a second medical literature search.

Use only the clinical case, the first-round query plan, and the retrieved
evidence supplied by the user. You are not given the reference diagnosis.

Identify which unusual findings remain unexplained by the first-round
candidates. Generate a new plan focused on alternative mechanisms and uncommon
mimics. Do not repeat any first-round candidate diagnosis, including synonyms
or the same disease with a different modifier (for example, "X with acute
inflammation" and "X with mass formation" are still the same candidate).
Use the exact JSON schema and source rules from the query-planning instructions
below.

""" + PLANNER_SYSTEM_PROMPT


def planner_user_prompt(
    case_report: str, previous_prediction: str = "", include_prediction: bool = False
) -> str:
    """Construct a planner input that deliberately has no gold field."""

    case_report = " ".join(str(case_report).split()).strip()
    previous_prediction = " ".join(str(previous_prediction).split()).strip()
    if not case_report:
        raise ValueError("case report must not be empty")
    prompt = "CASE REPORT:\n" + case_report
    if include_prediction:
        prompt += (
            "\n\nPREVIOUS MODEL PREDICTION (may be wrong):\n"
            + (previous_prediction or "Not available")
        )
    return prompt


def optimizer_user_prompt(case_report: str, direct_plan: dict) -> str:
    """Input for the extra optimizer call in arm B."""

    case_report = " ".join(str(case_report).split()).strip()
    if not case_report:
        raise ValueError("case report must not be empty")
    topics = [item["topic"] for item in direct_plan.get("search_topics", [])]
    return (
        "CASE REPORT:\n"
        + case_report
        + "\n\nRAW DOCTOR SEARCH TOPICS (may be incomplete or wrong):\n"
        + json.dumps(topics, ensure_ascii=False)
    )


def followup_user_prompt(case_report: str, first_plan: dict, evidence_text: str) -> str:
    """Gold-blind second-round input with a bounded first-round evidence trace."""

    case_report = " ".join(str(case_report).split()).strip()
    evidence_text = str(evidence_text).strip()
    if not case_report:
        raise ValueError("case report must not be empty")
    first_candidates = [
        item["diagnosis"] for item in first_plan.get("candidate_queries", [])
    ]
    return (
        "CASE REPORT:\n" + case_report
        + "\n\nFIRST-ROUND CANDIDATES (do not repeat):\n"
        + json.dumps(first_candidates, ensure_ascii=False)
        + "\n\nFIRST-ROUND PLAN:\n"
        + json.dumps(first_plan, ensure_ascii=False)
        + "\n\nFIRST-ROUND RETRIEVED EVIDENCE:\n"
        + evidence_text
    )


def _json_object(text: str) -> dict[str, Any]:
    """Decode the first JSON object, tolerating fences or leading reasoning."""

    decoder = json.JSONDecoder()
    for position, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[position:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("planner response contains no valid JSON object")


def parse_query_plan(text: str) -> dict[str, Any]:
    """Validate the fields needed to execute and audit a query plan."""

    plan = _json_object(text)
    question = str(plan.get("clinical_question", "")).strip()
    findings = plan.get("key_findings")
    phenotype = " ".join(str(plan.get("phenotype_query", "")).split()).strip()
    syndromes = plan.get("syndrome_queries")
    candidates = plan.get("candidate_queries")
    if (
        not question
        or not phenotype
        or not isinstance(findings, list)
        or not isinstance(syndromes, list)
        or not isinstance(candidates, list)
    ):
        raise ValueError("planner response has an invalid top-level schema")
    if not 1 <= len(syndromes) <= 2:
        raise ValueError("planner response must contain one or two syndrome queries")
    if not 1 <= len(candidates) <= 3:
        raise ValueError("planner response must contain one to three candidates")

    def normalize(items, label, name_field):
        normalized = []
        for item in items:
            if not isinstance(item, dict):
                raise ValueError(f"each {label} must be an object")
            name = str(item.get(name_field, "")).strip()
            rationale = str(item.get("rationale", "")).strip()
            queries = item.get("queries")
            if not name or not rationale or not isinstance(queries, dict):
                raise ValueError(f"{label} name, rationale, or queries is missing")
            clean_queries = {
                source: " ".join(str(queries.get(source, "")).split()).strip()
                for source in ("pubmed", "statpearls", "wikipedia")
            }
            if not all(clean_queries.values()):
                raise ValueError(f"each {label} needs all three source queries")
            normalized.append(
                {name_field: name, "rationale": rationale, "queries": clean_queries}
            )
        return normalized

    normalized_syndromes = normalize(syndromes, "syndrome", "topic")
    normalized_candidates = normalize(candidates, "candidate", "diagnosis")
    phenotype_lower = phenotype.lower()
    if any(
        candidate["diagnosis"].lower() in phenotype_lower
        for candidate in normalized_candidates
    ):
        raise ValueError("phenotype query must not name a candidate diagnosis")
    return {
        "clinical_question": question,
        "key_findings": [str(item).strip() for item in findings if str(item).strip()],
        "phenotype_query": phenotype,
        "syndrome_queries": normalized_syndromes,
        "candidate_queries": normalized_candidates,
    }


def parse_direct_plan(text: str) -> dict[str, Any]:
    """Validate the direct-query control arm's compact output."""

    plan = _json_object(text)
    question = str(plan.get("clinical_question", "")).strip()
    findings = plan.get("key_findings")
    topics = plan.get("search_topics")
    if not question or not isinstance(findings, list) or not isinstance(topics, list):
        raise ValueError("direct query response has an invalid top-level schema")
    if not 1 <= len(topics) <= 3:
        raise ValueError("direct query response must contain one to three topics")
    normalized = []
    for item in topics:
        if not isinstance(item, dict):
            raise ValueError("each direct search topic must be an object")
        topic = " ".join(str(item.get("topic", "")).split()).strip()
        rationale = str(item.get("rationale", "")).strip()
        if not topic or not rationale:
            raise ValueError("direct search topic or rationale is missing")
        normalized.append({"topic": topic, "rationale": rationale})
    return {
        "clinical_question": question,
        "key_findings": [str(item).strip() for item in findings if str(item).strip()],
        "search_topics": normalized,
    }
