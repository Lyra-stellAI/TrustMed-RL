"""Optional BGE reranker (``BAAI/bge-reranker-v2-m3``).

A general-domain cross-encoder alternative to MedCPT: multilingual, trained
on broad relevance data rather than PubMed search logs. Same scorer contract
as ``ranking.merge_and_rank``'s ``reranker`` hook:
``callable(query, documents) -> list[float]`` (higher = more relevant).
Select with ``MEDICAL_SEARCH_RERANKER=bge``.
"""

import logging
import threading

LOGGER = logging.getLogger(__name__)

_SCORER = None
_BUILD_LOCK = threading.Lock()


def bge_scorer(
    model_id: str = "BAAI/bge-reranker-v2-m3",
    device: str = None,
    batch_size: int = 16,
    max_length: int = 512,
):
    """Build the BGE cross-encoder scorer. Heavy: loads the model."""

    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as error:
        raise ImportError(
            "MEDICAL_SEARCH_RERANKER=bge requires the optional rerank extras: "
            "pip install transformers torch"
        ) from error

    import threading

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    lock = threading.Lock()
    LOGGER.info("BGE reranker ready model=%s device=%s", model_id, device)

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


def get_bge_reranker():
    global _SCORER
    with _BUILD_LOCK:
        if _SCORER is None:
            _SCORER = bge_scorer()
    return _SCORER
