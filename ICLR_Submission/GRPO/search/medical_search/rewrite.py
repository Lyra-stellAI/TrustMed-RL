"""Per-backend query rewriting: one natural clinical question in, three
backend-native queries out.

Search-R1/R1-Searcher let the policy ask plain natural-language questions and
leave retrieval mechanics to the environment. This module is that mechanic:
the model's single <search> question is rewritten into

- ``pubmed``     : boolean building-block form (concept groups AND'd, quoted
                   phrases; the client's zero-hit relaxation ladder still
                   backstops recall),
- ``statpearls`` : the concise disease/topic head (chapter titles are disease
                   names),
- ``wikipedia``  : the same concise head (article titles).

Two tiers, selected with ``MEDICAL_SEARCH_REWRITER``:

- ``rule`` (default): deterministic heuristics, zero latency, zero deps.
- ``llm``: one rewrite call to an OpenAI-compatible endpoint
  (``MEDICAL_SEARCH_REWRITER_MODEL``, default the doctor endpoint), strict
  JSON out, disk-cached per query so grouped RL rollouts see identical
  rewrites; falls back to ``rule`` on any failure.
- ``none``: passthrough (every backend gets the raw query).
"""

import json
import logging
import os
import re

from .pubmed import _cache_get, _cache_put, _flight_lock

LOGGER = logging.getLogger(__name__)

_QUESTION_LEAD = re.compile(
    r"^(what|which|who|when|where|why|how|does|do|did|is|are|was|were|can|"
    r"could|should|would|will|may|might)\b[\s,]*",
    re.I,
)
_STOP = {
    "a", "an", "and", "are", "be", "between", "by", "can", "could", "do",
    "does", "for", "from", "in", "into", "is", "it", "of", "on", "or",
    "should", "that", "the", "their", "there", "this", "to", "we", "what",
    "when", "which", "with", "would", "you",
}
# Words that signal question intent rather than clinical content; dropped
# from both the topic head and the PubMed concept groups (the clinical
# entities carry the retrieval signal; intent words only narrow AND-matches).
_INTENT = {
    "cause", "caused", "causes", "causing", "characteristic",
    "characteristics", "compare", "compared", "comparison", "condition",
    "conditions", "diagnose", "diagnosed", "diagnosis", "differential",
    "differentiate", "differentiates", "disease", "diseases", "distinguish",
    "distinguishes", "distinguishing", "evaluation", "exam", "examination",
    "feature", "features", "finding", "findings", "imply", "implies",
    "manifestation", "manifestations", "presentation", "role", "sign",
    "signs", "symptom", "symptoms", "test", "tests", "typical", "typically",
    "versus", "vs", "workup",
}


def _content_terms(text: str) -> list:
    return [t for t in re.findall(r"[A-Za-z0-9'\-]+", text)
            if t.lower() not in _STOP]


def rule_rewrite(query: str) -> dict:
    """Deterministic per-backend rewrite of one natural question."""

    question = " ".join(str(query).split()).strip().rstrip("?.!")
    stripped = _QUESTION_LEAD.sub("", question)

    terms = _content_terms(stripped)
    topic_terms = [t for t in terms if t.lower() not in _INTENT][:4]
    topic = " ".join(topic_terms) or " ".join(terms[:4]) or question

    # PubMed: split into concept chunks on connective punctuation/keywords,
    # AND the first three chunks, quote multi-word chunks.
    chunks = re.split(
        r",|;| versus | vs\.? | compared (?:to|with) | in patients? with "
        r"| associated with | and | from | with | without ",
        stripped, flags=re.I,
    )
    groups = []
    for chunk in chunks:
        chunk_terms = [t for t in _content_terms(chunk)
                       if t.lower() not in _INTENT][:5]
        if not chunk_terms:
            continue
        phrase = " ".join(chunk_terms)
        groups.append(f'"{phrase}"' if len(chunk_terms) > 1 else phrase)
        if len(groups) == 3:
            break
    pubmed = " AND ".join(groups) if groups else (topic or question)

    return {"pubmed": pubmed, "statpearls": topic, "wikipedia": topic}


# Line format, not JSON: PubMed boolean queries are full of double quotes,
# and models reliably emit them unescaped inside JSON strings (live failure:
# JSONDecodeError on every rewrite).
_LLM_SYSTEM = """You rewrite one clinical search question into three \
backend-native queries. Reply with exactly three lines, nothing else:
PUBMED: <boolean query: concept groups joined by AND, synonyms OR'd inside \
parentheses, multi-word phrases in double quotes, at most 3 groups>
STATPEARLS: <concise disease or topic name only>
WIKIPEDIA: <concise disease or topic name only>"""

_LLM_LINE = re.compile(r"^(PUBMED|STATPEARLS|WIKIPEDIA)\s*:\s*(.+)$", re.I | re.M)


def llm_rewrite(query: str, model_id: str, client) -> dict:
    key = json.dumps(["rewrite_llm", model_id, query.lower()])
    cached = _cache_get(key)
    if cached is not None:
        return cached
    with _flight_lock(key):
        cached = _cache_get(key)
        if cached is not None:
            return cached
        response = client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": _LLM_SYSTEM},
                {"role": "user", "content": query},
            ],
            max_completion_tokens=200,
        )
        text = response.choices[0].message.content or ""
        rewritten = {
            match.group(1).lower(): " ".join(match.group(2).split())
            for match in _LLM_LINE.finditer(text)
        }
        result = {
            name: rewritten.get(name, "")
            for name in ("pubmed", "statpearls", "wikipedia")
        }
        if not all(result.values()):
            raise ValueError(f"incomplete rewrite: {text[:200]!r}")
        _cache_put(key, result)
        return result


def get_rewriter():
    """Resolve MEDICAL_SEARCH_REWRITER: callable(query)->dict, or None."""

    choice = os.environ.get("MEDICAL_SEARCH_REWRITER", "rule").strip().lower()
    if choice in ("", "none"):
        return None
    if choice == "rule":
        return rule_rewrite
    if choice == "llm":
        from openai import OpenAI

        model_id = os.environ.get(
            "MEDICAL_SEARCH_REWRITER_MODEL", "Qwen/Qwen3-VL-8B-Instruct"
        )
        client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"),
            base_url=os.environ.get("OPENAI_BASE_URL"),
            max_retries=3,
            timeout=120,
        )

        def rewrite(query: str) -> dict:
            try:
                return llm_rewrite(query, model_id, client)
            except Exception as error:  # noqa: BLE001 - degrade, never break a turn
                LOGGER.warning("llm rewrite failed (%r); using rules", error)
                return rule_rewrite(query)

        return rewrite
    raise ValueError(
        f"unknown MEDICAL_SEARCH_REWRITER={choice!r}; "
        "expected 'none', 'rule', or 'llm'"
    )
