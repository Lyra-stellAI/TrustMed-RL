"""Hybrid local search sources (Task 6): BM25 + dense RRF fusion over a
``CorpusStore`` corpus, exposed as ``sources.SEARCH_FUNCTIONS``-compatible
``search_fn(query, limit=15, exclude_pmcids=(), exclude_pmids=()) -> dict``
callables with the same response/item schema as the live PubMed/StatPearls
sources (see ``sources.search_pubmed`` / ``pubmed.PubMed.search``) so the
ranker (``ranking.merge_and_rank``), the MedCPT reranker, and
``execution.format_evidence_prompt`` all treat local and live evidence
identically.

COEXISTENCE WITH THE ALREADY-REGISTERED ``"statpearls_local"`` ENTRY (read
this before calling :func:`register_local_sources` with that name in-process
or from anywhere shared with the test suite): ``sources.py`` independently
ships its own ``search_statpearls_local`` (sqlite/BM25-only over the same
corpus, no dense stage, no RRF, a minimal response shape, gated by the
``MEDSEARCH_LOCAL_STATPEARLS`` env switch) and registers it under
``SEARCH_FUNCTIONS["statpearls_local"]`` at import time. ``LOCAL_DATABASES``
here *also* claims the name ``"statpearls_local"`` -- a genuine, intentional
collision, not a bug: both implementations read the SAME on-disk corpus
(``resolve_root() / "statpearls"``) through the SAME ``CorpusStore`` /
``Bm25Search`` primitives, just with different retrieval power (BM25-only vs.
BM25+dense RRF) and different response shapes.

Until something calls :func:`register_local_sources` with ``"statpearls_local"``
in its (effective) ``names``, ``SEARCH_FUNCTIONS["statpearls_local"]`` keeps
resolving to ``sources.search_statpearls_local`` exactly as before --
including under the ``MEDSEARCH_LOCAL_STATPEARLS`` env switch. The FIRST such
call overwrites that registry entry, process-wide and permanently (for the
life of the process), with this module's hybrid implementation: a one-way
upgrade, not a toggle -- deliberate, since Task 6's whole point is the richer
retriever, but worth knowing before wiring any code path that might invoke
:func:`register_local_sources` with its default ``names=None`` (which sweeps
all of ``LOCAL_DATABASES``, including this name) in a process that also cares
about the sqlite-FTS behaviour.

``sources.py``'s own ``test_local_statpearls_source.py`` asserts
``SEARCH_FUNCTIONS["statpearls_local"] is search_statpearls_local`` by
identity. This module's own tests never call :func:`register_local_sources`
with ``"statpearls_local"`` in its effective names while running under
pytest/unittest (every registry-touching test here uses ``"pubmed_local"``
against a throwaway tmp corpus instead, which the default manifest-missing
skip keeps harmless for the other two names too) -- a real
``"statpearls_local"``/``"textbooks_local"`` registration against the real
corpus is exercised once, manually, in a separate process (see
task-6-report.md for that transcript), specifically so the identity
assertion above is never at the mercy of test collection order.
"""

import hashlib
import json
import logging
import threading
from functools import lru_cache
from pathlib import Path

from . import resolve_root
from .bm25 import Bm25Search
from .dense import DenseSearch
from .manifest import read_manifest
from .store import CorpusStore

LOGGER = logging.getLogger(__name__)

# name -> "database" label every response/item carries. The label matches the
# LIVE source's (sources.search_pubmed/search_wikipedia/...), so ranking and
# evidence formatting cannot tell a local twin from its network original.
# `_corpus_dir_name` strips the "_local" suffix to get the corpus subdir, so
# "wikipedia_local" reads $ROOT/wikipedia.
LOCAL_DATABASES = {
    "pubmed_local": "PubMed",
    "statpearls_local": "StatPearls",
    "textbooks_local": "Textbooks",
    "wikipedia_local": "Wikipedia",
}

CANDIDATE_DEPTH = 50  # per retriever (bm25, dense), pre-fusion
RRF_K = 60

_LOCAL_SUFFIX = "_local"

# --- shared, lazily-built, real query encoder --------------------------
# Mirrors rerank_medcpt.py's `_BUILD_LOCK` singleton pattern: concurrent
# registration/search calls must not race a second `ncbi/MedCPT-Query-
# Encoder` load, and every source constructed with encoder=None (the real,
# non-test path) shares the SAME instance so a query is embedded once
# process-wide, not once per registered local source (see _encode_cached).
_ENCODER_LOCK = threading.Lock()
_SHARED_ENCODER = {"instance": None}


def _shared_query_encoder():
    if _SHARED_ENCODER["instance"] is None:
        with _ENCODER_LOCK:
            if _SHARED_ENCODER["instance"] is None:
                from .dense import QueryEncoder

                _SHARED_ENCODER["instance"] = QueryEncoder()
    return _SHARED_ENCODER["instance"]


@lru_cache(maxsize=4096)
def _encode_cached(query: str):
    """The shared real encoder's embedding for `query`, computed once.

    Keyed only on query text: this is deliberately reserved for the shared
    singleton encoder (`encoder=None` sources), never for an injected
    test/offline encoder (see `make_local_search`'s `use_shared_cache`) --
    an injected encoder is typically test-local and short-lived, and
    keying this process-wide cache on it too would need a hashable-encoder
    assumption this module has no reason to require.
    """

    return _shared_query_encoder()([query])[0]


# --- registration --------------------------------------------------------

_REGISTRY_LOCK = threading.Lock()
_REGISTERED = {}  # (name, str(resolved_root)) -> search_fn, for idempotency
# (name, str(resolved_root)) -> the facts the server's /health serve_contract
# reports for that source (sort mode, dense settings actually in effect,
# BM25 backend, encoder device, manifest digest). Filled by make_local_search.
_LOCAL_META = {}


def local_source_meta(name: str, root: Path = None) -> dict:
    """Serve facts recorded when `make_local_search(name, root)` built the
    source; `{}` for a (name, root) pair that was never built. A copy: the
    caller cannot mutate the registry's record."""

    resolved_root = Path(root) if root is not None else resolve_root()
    return dict(_LOCAL_META.get((name, str(resolved_root)), {}))


def _corpus_dir_name(name: str) -> str:
    if name not in LOCAL_DATABASES:
        raise ValueError(
            f"unknown local database {name!r} -- choose one of {sorted(LOCAL_DATABASES)}"
        )
    return name[: -len(_LOCAL_SUFFIX)]


def _normalize_pmid(value) -> str:
    return str(value or "").strip()


def _normalize_pmcid(value) -> str:
    value = str(value or "").strip().upper()
    if value and not value.startswith("PMC"):
        value = f"PMC{value}"
    return value


def _identifier_values(values) -> list:
    return [values] if isinstance(values, str) else list(values or ())


def _load_pmcid_to_pmid(root: Path) -> dict:
    """``{normalized pmcid: normalized pmid}`` from
    ``root/pubmed/pmcid_to_pmid.json`` (Task 8's resolver), or ``{}`` when
    that file does not exist yet. Keys/values are normalized on load (via
    the same `_normalize_pmcid`/`_normalize_pmid` used for exclusion
    matching) so this is correct regardless of the file's own raw casing.
    """

    path = Path(root) / "pubmed" / "pmcid_to_pmid.json"
    if not path.is_file():
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    return {_normalize_pmcid(key): _normalize_pmid(value) for key, value in raw.items()}


def make_local_search(name: str, root: Path = None, encoder=None):
    """Build one hybrid local search_fn for the corpus registered as `name`.

    Store/BM25/FAISS are opened EAGERLY here (cheap mmap opens; avoids a
    first-request thundering herd under the server's thread fan-out) --
    never inside the returned closure. `root` defaults to `resolve_root()`.
    `encoder`: an injectable `QueryEncoder`-shaped object (query list in,
    (n, 768) float32 out) for tests/offline; `None` uses the shared,
    lazily-built real encoder (see `_shared_query_encoder`) and routes
    query embedding through the process-wide `_encode_cached` cache so N
    sources searching the same query embed it once.

    BM25-ONLY FALLBACK: when the corpus has no FAISS index recorded in its
    manifest (e.g. a BM25-only corpus like Task 9b's disease_kb), the dense
    stage is skipped entirely and every response from the returned
    search_fn carries `"sort": "bm25_only"` instead of `"hybrid_rrf"` --
    never a crash.
    """

    corpus_dir_name = _corpus_dir_name(name)
    resolved_root = Path(root) if root is not None else resolve_root()
    corpus_dir = resolved_root / corpus_dir_name
    database = LOCAL_DATABASES[name]

    store = CorpusStore(corpus_dir)
    bm25_index = Bm25Search(corpus_dir, mmap=True)

    effective_encoder = encoder if encoder is not None else _shared_query_encoder()
    dense_index = None
    sort_mode = "bm25_only"
    # The recall gate records the nprobe/refine_depth that actually met the
    # >=0.95 recall bar for THIS index (an approximate IVF-PQ index served at
    # DenseSearch's constructor defaults can sit far below it -- pubmed
    # measured 0.823 at 128/200 vs 0.959 at 512/1000). Serve at the gated
    # settings whenever the manifest carries them.
    gate = read_manifest(corpus_dir).get("recall_gate") or {}
    dense_kwargs = {}
    if gate.get("nprobe"):
        dense_kwargs["nprobe"] = int(gate["nprobe"])
    if gate.get("refine_depth"):
        dense_kwargs["refine_depth"] = int(gate["refine_depth"])
    try:
        dense_index = DenseSearch(corpus_dir, encoder=effective_encoder, **dense_kwargs)
        sort_mode = "hybrid_rrf"
    except (FileNotFoundError, RuntimeError):
        # FileNotFoundError: manifest has no faiss_index_file entry at all
        # (DenseSearch.__init__ raises this itself). RuntimeError: the
        # manifest DOES name an index file, but faiss.read_index can't open
        # it -- deleted, corrupted, a botched sync -- faiss's C++ IOReader
        # surfaces that as RuntimeError, not FileNotFoundError (confirmed
        # directly: "Error in faiss::FileIOReader::FileIOReader(...) ...
        # No such file or directory"). Both are "no usable dense index" --
        # never a crash, always bm25-only.
        LOGGER.warning(
            "local source %s: no usable faiss index under %s -- serving "
            "bm25-only (sort=%r)", name, corpus_dir, sort_mode,
        )

    manifest_path = corpus_dir / "manifest.json"
    _LOCAL_META[(name, str(resolved_root))] = {
        "corpus_dir": str(corpus_dir),
        "rows": read_manifest(corpus_dir).get("rows"),
        "manifest_sha256": (
            hashlib.sha256(manifest_path.read_bytes()).hexdigest()
            if manifest_path.is_file() else None
        ),
        "sort": sort_mode,
        "nprobe": getattr(dense_index, "nprobe", None),
        "refine_depth": getattr(dense_index, "refine_depth", None),
        # the EFFECTIVE backend, not the requested one: a numba JIT-warmup
        # failure silently drops a shard to numpy (bm25.py), and cross-backend
        # scores are not bit-identical -- so a mixed/fallen-back server must
        # read as off-contract, never as the numba it was asked to be.
        "bm25_backend": bm25_index.effective_backend,
        "bm25_backends": list(bm25_index.backends),
        "encoder_device": getattr(effective_encoder, "device", None),
    }

    use_shared_cache = encoder is None
    is_pubmed = name == "pubmed_local"
    pmcid_state = {"map": None, "warned": False}

    def _blocked_pmids(exclude_pmcids, exclude_pmids) -> set:
        blocked = {
            _normalize_pmid(value) for value in _identifier_values(exclude_pmids) if value
        }
        pmcids = {
            _normalize_pmcid(value) for value in _identifier_values(exclude_pmcids) if value
        }
        if not (is_pubmed and pmcids):
            return blocked
        if pmcid_state["map"] is None:
            pmcid_state["map"] = _load_pmcid_to_pmid(resolved_root)  # lazy, cached on the closure
        pmcid_map = pmcid_state["map"]
        if pmcid_map:
            for pmcid in pmcids:
                translated = pmcid_map.get(pmcid)
                if translated:
                    blocked.add(translated)
        elif not pmcid_state["warned"]:
            LOGGER.warning(
                "local source %s: exclude_pmcids given but %s is missing -- "
                "pmcid exclusions inert; run scripts/resolve_case_pmids.py.",
                name, resolved_root / "pubmed" / "pmcid_to_pmid.json",
            )
            pmcid_state["warned"] = True
        return blocked

    def search_fn(query: str, limit: int = 15, exclude_pmcids=(), exclude_pmids=()) -> dict:
        query = " ".join(str(query).split()).strip()
        if not query:
            raise ValueError("search query must not be empty")
        if limit <= 0:
            raise ValueError("limit must be positive")

        bm25_hits = bm25_index.search(query, CANDIDATE_DEPTH)
        if dense_index is not None:
            if use_shared_cache:
                vector = _encode_cached(query)
                dense_hits = dense_index.search_vectors(vector.reshape(1, -1), CANDIDATE_DEPTH)[0]
            else:
                dense_hits = dense_index.search(query, CANDIDATE_DEPTH)
        else:
            dense_hits = []

        # RRF: score(row) = sum(1 / (RRF_K + rank_list(row))) over whichever
        # of the two lists row appears in; ties broken by ascending row id
        # for determinism (same tie-break convention as bm25.py/dense.py).
        bm25_rank = {row: rank for rank, (row, _score) in enumerate(bm25_hits, 1)}
        dense_rank = {row: rank for rank, (row, _score) in enumerate(dense_hits, 1)}
        fused_rows = set(bm25_rank) | set(dense_rank)
        fused_scores = {
            row: (1.0 / (RRF_K + bm25_rank[row]) if row in bm25_rank else 0.0)
            + (1.0 / (RRF_K + dense_rank[row]) if row in dense_rank else 0.0)
            for row in fused_rows
        }
        fused_order = sorted(fused_rows, key=lambda row: (-fused_scores[row], row))
        documents = store.get(fused_order)

        blocked_pmids = _blocked_pmids(exclude_pmcids, exclude_pmids)

        items = []
        for row, document in zip(fused_order, documents):
            pmid_value = document.get("pmid", -1)
            pmid_str = str(pmid_value) if pmid_value > 0 else ""
            content = document.get("content", "")
            items.append(
                {
                    "source": database,
                    # "id" is load-bearing: ranking._document_key keys on
                    # `pmid or id`, then url, then title tokens -- StatPearls
                    # sections and textbook chunks share titles across
                    # distinct chunks, so omitting "id" would collapse them
                    # into one document during RRF dedup.
                    "id": document["doc_id"],
                    "doc_id": document["doc_id"],
                    "pmid": pmid_str,
                    "pmcid": "",
                    "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid_str}/" if pmid_str else "",
                    "title": document.get("title", ""),
                    "abstract": content,
                    "content": content,
                    "journal": "",
                    "year": "",
                    "score": round(fused_scores[row], 6),
                }
            )

        # Post-filter exclusions exactly like PubMed.search: match against
        # the whole materialized candidate pool (not just the top `limit`),
        # so a caller can see what was withheld.
        excluded_results = [
            item for item in items if item["pmid"] and item["pmid"] in blocked_pmids
        ]
        excluded_ids = {item["id"] for item in excluded_results}
        results = [item for item in items if item["id"] not in excluded_ids][:limit]

        return {
            "database": database,
            "backend": "local",
            "query": query,
            "requested_query": query,
            "executed_query": query,
            "sort": sort_mode,
            "results": results,
            "excluded_results": excluded_results,
        }

    return search_fn


def register_local_sources(root: Path = None, names=None, encoder=None) -> list:
    """Idempotently insert `make_local_search(name, root, encoder)` into
    `sources.SEARCH_FUNCTIONS` for each of `names` (default: every key in
    `LOCAL_DATABASES`) whose corpus is built, under a module lock.

    A corpus counts as "built" when its manifest.json exists AND records a
    completed BM25 build (`"bm25_shards"` -- written only after
    `bm25.build_bm25` finishes; BM25 is mandatory, unlike the FAISS index,
    which `make_local_search` already treats as optional -- see its
    docstring's BM25-ONLY FALLBACK). Missing/incomplete corpora are skipped
    with a warning, never raised on -- callers that REQUIRE a source must
    check the returned list themselves (`SessionSearchTool.__init__` does).

    Idempotent per `(name, resolved root)`: a repeat call for a pair already
    registered re-points `SEARCH_FUNCTIONS[name]` at the SAME already-built
    search_fn (cheap) rather than reopening mmap handles -- `encoder` is
    therefore only consulted the FIRST time a given `(name, root)` pair is
    registered; a later call with a different `encoder` for the same pair
    is a no-op with respect to the encoder.

    Raises `ValueError` immediately for a name outside `LOCAL_DATABASES`
    (an unrecognized name is a caller bug, not a "not built yet" corpus).

    Replacing a name that already resolves to something else in
    `SEARCH_FUNCTIONS` (e.g. `"statpearls_local"` -- see this module's
    docstring) is allowed, on purpose, but never silent: a `LOGGER.warning`
    names both the source and the object being displaced.
    """

    from ..sources import SEARCH_FUNCTIONS  # lazy: avoids a top-level cycle with sources.py

    resolved_root = Path(root) if root is not None else resolve_root()
    requested = tuple(names) if names is not None else tuple(LOCAL_DATABASES)

    registered = []
    with _REGISTRY_LOCK:
        for name in requested:
            if name not in LOCAL_DATABASES:
                raise ValueError(
                    f"unknown local database {name!r} -- choose one of {sorted(LOCAL_DATABASES)}"
                )
            cache_key = (name, str(resolved_root))
            search_fn = _REGISTERED.get(cache_key)
            if search_fn is None:
                corpus_dir = resolved_root / _corpus_dir_name(name)
                manifest = read_manifest(corpus_dir)
                if not manifest or "bm25_shards" not in manifest:
                    LOGGER.warning(
                        "register_local_sources: %s corpus not built yet (no "
                        "manifest/bm25 at %s) -- skipping", name, corpus_dir,
                    )
                    continue
                search_fn = make_local_search(name, root=resolved_root, encoder=encoder)
                _REGISTERED[cache_key] = search_fn
            existing = SEARCH_FUNCTIONS.get(name)
            if existing is not None and existing is not search_fn:
                LOGGER.warning(
                    "register_local_sources: replacing existing SEARCH_FUNCTIONS[%r] "
                    "(%r) with hybrid local implementation", name, existing,
                )
            SEARCH_FUNCTIONS[name] = search_fn
            registered.append(name)
    return registered
