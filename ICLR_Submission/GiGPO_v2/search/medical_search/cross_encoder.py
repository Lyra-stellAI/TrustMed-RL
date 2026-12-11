"""Cross-request dynamic micro-batching for cross-encoder rerankers.

The problem this replaces: the old ``medcpt``/``bge`` scorers guarded every
forward pass with a global ``threading.Lock``, so under the server's fan-out
(up to ~144 concurrent rollouts) each request's rerank ran *strictly serially*
on the GPU -- the reranker became the throughput wall.

The fix: ONE worker thread owns the model. Concurrent ``score()`` calls enqueue
their ``(query, doc)`` pairs and block on a per-request Event; the worker
coalesces pairs from many in-flight requests into a single padded forward pass
(up to ``max_batch`` pairs, after at most ``wait_ms`` of coalescing), then
scatters the scores back to each waiting request. This delivers, in one design,
the three things asked for:

  1. bigger batch          -- ``max_batch`` (env ``RERANK_MAX_BATCH``) >> the old 16;
  2. true cross-request     -- pairs from different requests share one forward;
     dynamic batching
  3. lock safely removed    -- exactly one thread ever touches the model, so the
                               forward needs no lock (one CUDA stream, one owner
                               = thread-safe by construction), and VRAM is
                               bounded by ``max_batch`` rows, not by the number
                               of concurrent requests.

Per-pair scores are independent of batch composition (attention is masked over
padding), so batching across requests does not change any document's score --
the reranker's output is identical to the old serial path, just faster.

``DynamicBatcher`` itself is torch-free and unit-testable with a fake
``forward_fn``; ``build_cross_encoder_scorer`` wires it to a real HF model.
"""

import logging
import os
import queue
import threading
import time

LOGGER = logging.getLogger(__name__)


class _Job:
    """One in-flight ``score()`` call: its pairs, its result slot, its Event."""

    __slots__ = ("pairs", "scores", "error", "event")

    def __init__(self, pairs):
        self.pairs = pairs          # list[(query, doc_text)]
        self.scores = None          # list[float], filled by the worker
        self.error = None           # Exception, propagated to the caller
        self.event = threading.Event()


class DynamicBatcher:
    """Coalesce concurrent scoring requests onto one GPU-owning worker thread.

    ``forward_fn(pairs) -> list[float]`` runs the model over a flat list of
    ``(query, doc_text)`` pairs and MUST return one score per pair, in order;
    it is responsible for chunking to a GPU-safe size (see
    ``build_cross_encoder_scorer``). It is only ever called from the single
    worker thread, so it needs no locking.
    """

    def __init__(self, forward_fn, max_batch=32, wait_ms=5.0,
                 request_timeout_s=300.0, name="cross-encoder"):
        self._forward = forward_fn
        self._max_batch = max(1, int(max_batch))
        self._wait = max(0.0, float(wait_ms)) / 1000.0
        self._timeout = float(request_timeout_s)
        self._name = name
        self._q = queue.Queue()
        self._worker = threading.Thread(
            target=self._run, name=f"rerank-batcher-{name}", daemon=True)
        self._worker.start()

    # -- caller side (any thread) --------------------------------------------
    def score(self, query, documents):
        """``callable(query, documents) -> list[float]`` (the reranker hook)."""
        texts = [
            f"{item.get('title', '')} "
            f"{item.get('content') or item.get('abstract') or ''}".strip()
            for item in documents
        ]
        if not texts:
            return []
        job = _Job([(query, text) for text in texts])
        self._q.put(job)
        if not job.event.wait(self._timeout):
            # Never strand a rollout: a timeout surfaces as an exception, which
            # ranking.merge_and_rank catches and falls back to fusion_v1.
            raise TimeoutError(
                f"{self._name} rerank batcher timed out after {self._timeout}s")
        if job.error is not None:
            raise job.error
        return job.scores

    # -- worker side (single thread) -----------------------------------------
    def _collect(self):
        """Pull the first job, then coalesce more until max_batch or wait."""
        job = self._q.get()                     # block for the first request
        jobs = [job]
        pairs = len(job.pairs)
        if pairs < self._max_batch and self._wait > 0:
            deadline = time.monotonic() + self._wait
            while pairs < self._max_batch:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    nxt = self._q.get(timeout=remaining)
                except queue.Empty:
                    break
                jobs.append(nxt)
                pairs += len(nxt.pairs)
        return jobs

    def _run(self):
        while True:
            try:
                jobs = self._collect()
                flat = [pair for job in jobs for pair in job.pairs]
                try:
                    scores = self._forward(flat)
                    if len(scores) != len(flat):
                        raise ValueError(
                            f"forward returned {len(scores)} scores for "
                            f"{len(flat)} pairs")
                except Exception as exc:        # noqa: BLE001
                    # Collateral: the whole coalesced batch fails together, but
                    # each request independently falls back to fusion_v1 in
                    # ranking.merge_and_rank -- never a stuck rollout.
                    for job in jobs:
                        job.error = exc
                        job.event.set()
                    continue
                offset = 0
                for job in jobs:
                    width = len(job.pairs)
                    job.scores = scores[offset:offset + width]
                    offset += width
                    job.event.set()
            except Exception:                   # noqa: BLE001
                # The worker must never die and leave callers blocked forever.
                LOGGER.exception("%s rerank batcher worker error", self._name)


def build_cross_encoder_scorer(model_id, *, device=None, batch_size=32,
                               max_length=512, wait_ms=None, name=None):
    """Load an HF cross-encoder and return a dynamically-batched ``score`` fn.

    ``batch_size`` is the GPU forward chunk (VRAM bound); env ``RERANK_MAX_BATCH``
    overrides it, ``RERANK_BATCH_WAIT_MS`` the coalesce window,
    ``RERANK_REQUEST_TIMEOUT_S`` the caller safety timeout.
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    max_batch = int(os.environ.get("RERANK_MAX_BATCH", batch_size))
    if wait_ms is None:
        wait_ms = float(os.environ.get("RERANK_BATCH_WAIT_MS", 5.0))
    request_timeout_s = float(os.environ.get("RERANK_REQUEST_TIMEOUT_S", 300.0))
    label = name or model_id

    def forward_fn(pairs):
        """Score a flat list of (query, doc_text) pairs; chunk to bound VRAM."""
        out = []
        with torch.no_grad():
            for start in range(0, len(pairs), max_batch):
                chunk = pairs[start:start + max_batch]
                encoded = tokenizer(
                    [[query, text] for (query, text) in chunk],
                    truncation=True,
                    padding=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(device)
                logits = model(**encoded).logits
                out.extend(logits.float().reshape(-1).cpu().tolist())
        return out

    batcher = DynamicBatcher(
        forward_fn, max_batch=max_batch, wait_ms=wait_ms,
        request_timeout_s=request_timeout_s, name=label)
    LOGGER.info(
        "cross-encoder reranker ready model=%s device=%s max_batch=%d "
        "wait_ms=%.1f (dynamic cross-request batching, no forward lock)",
        model_id, device, max_batch, wait_ms)
    return batcher.score
