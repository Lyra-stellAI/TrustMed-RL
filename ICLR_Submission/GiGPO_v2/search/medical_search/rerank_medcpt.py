"""Optional MedCPT cross-encoder reranker (``ncbi/MedCPT-Cross-Encoder``).

MedCPT was trained on 255M PubMed search-log pairs and is the reranker MedRAG
recommends fusing with BM25 for medical retrieval. It is an optional extra:
``transformers`` and ``torch`` are imported lazily, and every caller must
tolerate ``get_reranker()`` returning ``None`` (the deterministic ``fusion_v1``
path). Select it with ``MEDICAL_SEARCH_RERANKER=medcpt``.

The scorer signature matches ``ranking.merge_and_rank``'s ``reranker`` hook:
``callable(query, documents) -> list[float]``, higher = more relevant.
"""

import logging
import os
import threading

LOGGER = logging.getLogger(__name__)

_SCORER = None
# Concurrent case workers must not race the lazy construction: parallel
# `import torch` on Windows can fail transiently, and double-building the
# model wastes VRAM. One thread builds; the rest wait.
_BUILD_LOCK = threading.Lock()


def medcpt_scorer(
    model_id: str = "ncbi/MedCPT-Cross-Encoder",
    device: str = None,
    batch_size: int = 16,
    max_length: int = 512,
):
    """Build a query/document cross-encoder scorer. Heavy: loads the model."""

    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as error:
        raise ImportError(
            "MEDICAL_SEARCH_RERANKER=medcpt requires the optional rerank extras: "
            "pip install transformers torch"
        ) from error

    import threading

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    # Concurrent case workers share one model instance; forward passes are
    # serialized (scoring is ~1s, far cheaper than the LLM turns it overlaps).
    lock = threading.Lock()
    LOGGER.info("MedCPT reranker ready model=%s device=%s", model_id, device)

    def score(query: str, documents: list) -> list:
        texts = [
            f"{item.get('title', '')} "
            f"{item.get('content') or item.get('abstract') or ''}".strip()
            for item in documents
        ]
        scores = []
        with lock, torch.no_grad():
            for start in range(0, len(texts), batch_size):
                pairs = [[query, text] for text in texts[start:start + batch_size]]
                encoded = tokenizer(
                    pairs,
                    truncation=True,
                    padding=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(device)
                logits = model(**encoded).logits.squeeze(-1)
                scores.extend(logits.float().cpu().tolist())
        return scores

    # serve-contract facts for /health: which model, on which device
    score.device = device
    score.model_id = model_id
    return score


def get_reranker():
    """Resolve the process-wide reranker from ``MEDICAL_SEARCH_RERANKER``."""

    choice = os.environ.get("MEDICAL_SEARCH_RERANKER", "none").strip().lower()
    if choice in ("", "none"):
        return None
    if choice == "medcpt":
        global _SCORER
        with _BUILD_LOCK:
            if _SCORER is None:
                _SCORER = medcpt_scorer()
        return _SCORER
    if choice == "bge":
        from .rerank_bge import get_bge_reranker

        return get_bge_reranker()
    raise ValueError(
        f"unknown MEDICAL_SEARCH_RERANKER={choice!r}; "
        "expected 'none', 'medcpt', or 'bge'"
    )
