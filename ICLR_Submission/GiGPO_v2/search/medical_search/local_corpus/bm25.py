"""BM25 index build + mmap search wrapper (bm25s 0.2.14).

Consumes a CorpusStore (see store.py): reads "title\\n content" per GLOBAL
row id, indexes with bm25s, and searches back into that same global row-id
address space, so a (row_id, score) result can be handed straight to
CorpusStore.get() by any downstream caller (FAISS fusion, RRF, ...).

RAM note: bm25s.BM25.index() has no incremental/streaming *indexing* API --
the full per-doc token-id list for whatever corpus you hand it must sit in
memory at once ("token lists are unavoidable in bm25s single-shot"). What
IS avoidable is holding the full RAW TEXT for that corpus in memory at the
same time as those token lists: build_bm25 streams CorpusStore.get() in
`batch_rows` slices and tokenizes each slice immediately via
bm25s.tokenization.Tokenizer, which keeps one persistent vocab across
`streaming_tokenize()` calls -- unlike the module-level bm25s.tokenize()
convenience function, which starts a fresh vocab every call and so can't be
used incrementally like this. Each batch's raw text is discarded before the
next batch is pulled. For pubmed-scale corpora (~27M docs) even the
per-shard token-id lists are too large for one process; that's what
`shards` is for -- each shard gets its own Tokenizer/vocab/index over a
contiguous row range (shard i takes ~total/shards docs), built and freed
one shard at a time (a shard's tokenizer/corpus_token_ids/retriever all go
out of scope when _build_one_shard returns, before the next shard starts).

Sharded search offsets each shard's LOCAL row ids by that shard's row-range
base -- the cumulative doc count of all earlier shards, in shard-index
order. That base is reconstructed at load time from each shard's own saved
`scores["num_docs"]` and is never stored separately; the only invariant
this depends on is that build_bm25 always partitions rows into contiguous,
shard-index-ordered ranges (see _shard_ranges), which it does. Every
shard's candidates are merged by (-score, row_id) before truncating to k.
Per-shard idf drift from splitting one corpus into independently-idf'd
shards is a known, accepted approximation (see task-3-brief.md): these raw
scores only ever feed RRF ranks downstream, never get compared as absolute
magnitudes across a shard boundary in a way that would matter.

Windows note (see store.py / task-0-report.md): a BM25.load(mmap=True)
retriever's numpy mmap handles cannot be released by gc.collect()/del/close
on Windows -- callers that build a Bm25Search inside a short-lived scope
(e.g. a test's tempdir) must tolerate a PermissionError/OSError on cleanup,
same as CorpusStore.
"""

import logging
import os
from pathlib import Path

LOGGER = logging.getLogger(__name__)

# Values _resolve_backend() (and MEDICAL_SEARCH_BM25_BACKEND) will accept.
_VALID_BACKENDS = ("numba", "numpy")


def _resolve_backend() -> str:
    """Which bm25s retrieval backend Bm25Search should use.

    MEDICAL_SEARCH_BM25_BACKEND, if set, wins outright ("numba" or "numpy"
    -- anything else is a config error and raises rather than silently
    picking one). With no override, numba is preferred whenever the numba
    package is importable (measured on the pubmed 27M-doc mmap shard:
    ~2171ms/query on numpy vs ~115ms/query once numba's JIT is warm -- a
    19x speedup; see Bm25Search.__init__ for the warmup), falling back to
    numpy on a box where numba (or its llvmlite dependency) isn't
    installed.

    numba's parallel float summation order differs from numpy's, so BM25
    scores can differ in their low bits between backends. Bm25Search only
    guarantees PER-BACKEND determinism (same backend, same query -> same
    result every time); cross-backend score equality is NOT a contract.
    Freeze the backend via this env var for any run (e.g. an RL training
    run) that needs bit-identical repeatability across processes.
    """
    env_value = os.environ.get("MEDICAL_SEARCH_BM25_BACKEND")
    if env_value is not None:
        if env_value not in _VALID_BACKENDS:
            raise ValueError(
                "MEDICAL_SEARCH_BM25_BACKEND must be 'numba' or 'numpy', "
                f"got {env_value!r}"
            )
        return env_value
    try:
        import numba  # noqa: F401 -- presence is all that matters here
    except ImportError:
        return "numpy"
    return "numba"


def _shard_ranges(total: int, shards: int) -> list:
    """[(start, end), ...]: `shards` contiguous, as-even-as-possible slices
    covering [0, total) in row-id order -- shard i's range ends exactly
    where shard i+1's begins. How any remainder is distributed among
    shards doesn't matter for correctness; the only thing Bm25Search's
    cumulative-base reconstruction (see module docstring) depends on is
    that build time and load time agree on "in shard-index order", which
    they always do since load time never recomputes ranges at all -- it
    just sums each shard's own saved doc count in order.
    """
    if shards < 1:
        raise ValueError(f"shards must be >= 1, got {shards}")
    if total < shards:
        raise ValueError(
            f"cannot split {total} docs into {shards} shards -- each shard needs >= 1 doc"
        )
    base_size, remainder = divmod(total, shards)
    ranges = []
    start = 0
    for i in range(shards):
        size = base_size + (1 if i < remainder else 0)
        ranges.append((start, start + size))
        start += size
    return ranges


def _dir_size(path: Path) -> int:
    """Total bytes of every file under `path`, recursively."""
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())


def _build_one_shard(store, start: int, end: int, shard_dir: Path, batch_rows: int) -> None:
    """Stream rows [start, end) out of `store` in `batch_rows` slices,
    tokenize each slice against one persistent Tokenizer vocab (see module
    docstring), and save the resulting BM25 index to `shard_dir`. Never
    passes `corpus=` to .index()/.save() -- CorpusStore is the single
    source of document text (see store.py), so bm25s's own optional
    corpus.jsonl snapshot would be pure duplication on disk.
    """
    import bm25s
    from bm25s.tokenization import Tokenizer

    tokenizer = Tokenizer(stopwords="en")
    corpus_token_ids = []
    for batch_start in range(start, end, batch_rows):
        batch_end = min(batch_start + batch_rows, end)
        docs = store.get(range(batch_start, batch_end))
        texts = [f"{doc['title']}\n {doc['content']}" for doc in docs]
        corpus_token_ids.extend(tokenizer.streaming_tokenize(texts, update_vocab=True))
        del docs, texts  # freed before the next batch's store.get() -- see module docstring

    retriever = bm25s.BM25()
    retriever.index((corpus_token_ids, tokenizer.word_to_id))
    retriever.save(str(shard_dir))


def build_bm25(store, corpus_dir: Path, batch_rows: int = 500_000, shards: int = 1) -> None:
    """Build a BM25 index over every row in `store` and save it under
    corpus_dir/"bm25s" (shards=1, flat layout) or
    corpus_dir/"bm25s"/"shard_{i}" (shards>1, contiguous row ranges -- see
    _shard_ranges). Updates corpus_dir/manifest.json in place with
    "bm25_shards" and "bm25_bytes": read-modify-write on whatever manifest
    is already there (same pattern corpus_build_statpearls.py uses for its
    own extra fields) so CorpusStore.build's "rows"/"source_name"/etc. keys
    survive.
    """
    from .manifest import read_manifest, write_manifest

    corpus_dir = Path(corpus_dir)
    bm25_dir = corpus_dir / "bm25s"
    total = len(store)

    for shard_index, (start, end) in enumerate(_shard_ranges(total, shards)):
        shard_dir = bm25_dir if shards == 1 else bm25_dir / f"shard_{shard_index}"
        _build_one_shard(store, start, end, shard_dir, batch_rows)

    manifest = read_manifest(corpus_dir)
    manifest["bm25_shards"] = shards
    manifest["bm25_bytes"] = _dir_size(bm25_dir)
    write_manifest(corpus_dir, manifest)


class Bm25Search:
    """mmap'd BM25 search over a CorpusStore's global row-id address space.

    Auto-detects the on-disk layout build_bm25 wrote: sharded
    (corpus_dir/"bm25s"/"shard_0" exists) or flat single-shard
    (corpus_dir/"bm25s" itself holds params.index.json etc.).
    """

    def __init__(self, corpus_dir: Path, mmap: bool = True):
        import bm25s

        self.corpus_dir = Path(corpus_dir)
        bm25_dir = self.corpus_dir / "bm25s"

        if (bm25_dir / "shard_0").is_dir():
            shard_dirs = sorted(
                bm25_dir.glob("shard_*"),
                key=lambda p: int(p.name.split("_", 1)[1]),
            )
        else:
            shard_dirs = [bm25_dir]

        backend = _resolve_backend()
        LOGGER.info("bm25 backend: %s", backend)

        self._retrievers = [bm25s.BM25.load(str(p), mmap=mmap) for p in shard_dirs]

        for retriever in self._retrievers:
            # See _resolve_backend()'s docstring: per-backend determinism
            # only -- cross-backend score equality is NOT a contract.
            retriever.backend = backend
            if backend == "numba":
                # bm25s JIT-compiles its numba kernel on first retrieve()
                # (~8s -- see _resolve_backend()). Warm it here, at load
                # time, with a throwaway retrieve, so that cost never
                # lands on a live first query. Unlike search()'s
                # deliberately bare retrieve() call (see its docstring:
                # errors there must surface, not be swallowed), a warmup
                # failure (e.g. a broken numba/llvmlite install) is caught
                # and degrades to numpy for just this shard's retriever --
                # a load-time nice-to-have failing loud would crash the
                # whole server over a latency optimization, not a
                # correctness one.
                num_docs = retriever.scores["num_docs"]
                try:
                    warmup_tokens = bm25s.tokenize(
                        "warmup query", stopwords="en", show_progress=False
                    )
                    retriever.retrieve(
                        warmup_tokens, k=min(1, num_docs), show_progress=False
                    )
                except Exception as error:  # noqa: BLE001 - isolate warmup failures
                    LOGGER.warning(
                        "bm25 numba JIT warmup failed (%r); falling back "
                        "to numpy backend for this shard", error,
                    )
                    retriever.backend = "numpy"

        # Contiguous row-range bases in shard order -- see module
        # docstring. Reconstructed purely from each shard's own saved doc
        # count, never stored separately.
        self._bases = []
        base = 0
        for retriever in self._retrievers:
            self._bases.append(base)
            base += retriever.scores["num_docs"]

        # What actually serves: the resolved backend, and per shard the one
        # in effect after any JIT-warmup fallback -- surfaced by the server's
        # /health serve_contract so a client can pin it.
        self.backend = backend
        self.backends = [retriever.backend for retriever in self._retrievers]

    @property
    def effective_backend(self) -> str:
        """The backend actually in force after any per-shard JIT-warmup
        fallback: the single value when every shard agrees, else the distinct
        backends joined (e.g. "numba,numpy") so a partial fallback can never
        pass as the homogeneous backend a determinism contract pins."""
        distinct = sorted(set(self.backends))
        return distinct[0] if len(distinct) == 1 else ",".join(distinct)

    def search(self, query: str, k: int) -> list:
        """[(row_id, score), ...], desc by score, ties broken by ascending
        row_id, length <= k. row_id is GLOBAL (see module docstring) even
        in sharded mode.

        An all-stopword query (e.g. "the of and") tokenizes to zero terms.
        Rather than let that reach bm25s's internal zero-vocabulary-match
        fallback (which returns arbitrary docs at score 0.0 -- not a
        crash, but not a meaningful result either), this short-circuits to
        [] before ever calling retrieve().
        """
        import bm25s

        query_tokens = bm25s.tokenize([query], stopwords="en", show_progress=False)
        if not query_tokens.ids[0]:
            return []

        candidates = []
        for base, retriever in zip(self._bases, self._retrievers):
            num_docs = retriever.scores["num_docs"]
            shard_k = min(k, num_docs)
            if shard_k <= 0:
                continue
            # No try/except here on purpose: k is already clamped to
            # num_docs above, which is the only documented trigger for
            # retrieve()'s ValueError (bm25s: "k of {k} is larger than the
            # number of available scores"). Swallowing exceptions this deep
            # into a medical retrieval path would make a real future
            # regression (a corrupted shard, a bm25s version change that
            # adds a new failure mode) silently drop that shard's
            # candidates from every query instead of failing loudly.
            ids, scores = retriever.retrieve(
                query_tokens, k=shard_k, show_progress=False, n_threads=0
            )
            for row_id, score in zip(ids[0], scores[0]):
                candidates.append((base + int(row_id), float(score)))

        candidates.sort(key=lambda pair: (-pair[1], pair[0]))
        return candidates[:k]
