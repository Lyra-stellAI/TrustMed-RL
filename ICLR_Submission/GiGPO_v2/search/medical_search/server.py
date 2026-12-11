"""Batched retrieval server — the one process that talks to NCBI.

Search-R1 serves its retriever behind one HTTP endpoint that the trainer's
rollout workers call; AgentGym exposes environments the same way. This server
adopts that topology for live medical search: every vectorized rollout worker
posts to ``/retrieve`` here, so the NCBI quota, the disk cache, and the
optional MedCPT reranker all live in exactly one process and the in-process
rate limiter in ``pubmed.py`` is globally correct.

Request shape (Search-R1-compatible at the ``queries``/``topk`` level)::

    POST /retrieve
    {"queries": ["q1", "q2"], "topk": 3,
     "exclude": [{"pmcids": ["PMC1"]}, {}],   # optional; dict broadcasts
     "return_text": true,
     "rewrite": false}                        # optional; v6 pipeline, below

``"rewrite": true`` runs the eval's **arm S v6** pipeline for that request:
the query is read as ONE natural clinical question and the environment
rewrites it per backend (``MEDICAL_SEARCH_REWRITER``: ``rule``, the default,
needs no model; ``llm`` needs one and falls back to ``rule``). It is opt-in
per request, not a server flag, because a v6 caller and a frozen
boolean-query A/B arm routinely share one server. The rest of v6's
``session_kwargs`` need nothing here: ``max_documents``/``max_total_chars``
already land on v6's 3/3000 at the default ``topk=3``, while ``guidance``
and ``duplicate_query_guard`` are per-EPISODE session state that this
stateless server cannot hold — its session is single-shot, so guidance would
report a bogus "0 of 1 searches remaining" and the duplicate guard would
have no history to compare against. A budgeted caller keeps both on its own
:class:`~medical_search.session.SearchSession`.

Response::

    {"result": [{"evidence": [...], "evidence_text": "<information>...",
                 "excluded": 1, "errors": []}, ...]}

The server is stateless: per-episode search budgets belong to
:class:`medical_search.session.SearchSession` next to the rollout, not here.

Multi-process serving (``--workers`` N>1, see :func:`main`/:func:`app_factory`)
is for CPU-bound, GIL-limited hybrid retrieval: the THREAD fan-out
(``--fanout-workers``) still serializes on the GIL during BM25/FAISS
scoring, so a single process's QPS caps out well below what the CPU cores
could otherwise do. N uvicorn worker *processes* sidestep the GIL entirely.
Each worker's on-disk indexes are mmap'd, so the OS page cache is shared
across all of them -- only the Python heap and the ~1GB MedCPT encoder are
duplicated per worker. Expect roughly N-times the single-worker QPS until
memory bandwidth, not CPU, becomes the bottleneck.

Run: ``python -m medical_search.server --host 0.0.0.0 --port 8130``.
Multi-process: add ``--workers N``.
Requires the optional extras ``fastapi`` and ``uvicorn``.
"""

import argparse
import atexit
import hashlib
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional, Union

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import pubmed
from .local_corpus import local_source_meta, register_local_sources, resolve_root
from .local_corpus.manifest import read_manifest
from .rerank_medcpt import get_reranker
from .rewrite import get_rewriter
from .sources import default_internet_sources
from .session import (
    DEFAULT_SOURCE_LIMITS,
    DEFAULT_STATPEARLS_DEADLINE_SECONDS,
    SearchSession,
)

LOGGER = logging.getLogger(__name__)

CLIENT_LOCK_PATH = pubmed.CACHE_PATH.parent / ".ncbi_client.lock"
CLIENT_LOCK_STALE_SECONDS = 300.0

# The original three-source AgentClinic fan-out: --sources'/create_app's
# default when nothing overrides it, so every pre-Task-7 caller (verl-agent,
# the existing tests) keeps this exact behavior unchanged.
DEFAULT_SOURCES = ("pubmed", "statpearls", "wikipedia")

_LOCAL_SUFFIX = "_local"

# Session limits for local-mode sources -- mirrors DEFAULT_SOURCE_LIMITS'
# sizing (session.py) so a local dialogue turn stays just as fast as a live
# one; statpearls_deadline_seconds is a live-network-only concept and is
# left untouched for local runs.
LOCAL_SOURCE_LIMITS = {
    "pubmed_local": 10,
    "statpearls_local": 5,
    "textbooks_local": 5,
    "wikipedia_local": 5,
}
# A selected source that is neither a known live name (DEFAULT_SOURCE_LIMITS)
# nor a known local name (LOCAL_SOURCE_LIMITS) still needs a sane per-source
# document budget rather than an unbounded fetch.
_UNKNOWN_SOURCE_LIMIT = 5

# manifest.json keys /health surfaces per active local source (see
# _local_manifest_summary). Pulled defensively -- a BM25-only corpus (no
# FAISS yet) or a mid-build corpus legitimately lacks some of these, and a
# missing key must never crash the endpoint.
_MANIFEST_SUMMARY_KEYS = (
    "rows", "row_order", "recall_gate", "bm25_shards", "vec_coverage_final",
)


class RetrieveRequest(BaseModel):
    queries: list[str] = Field(min_length=1)
    topk: int = Field(default=3, ge=1, le=20)
    exclude: Optional[Union[dict, list]] = None
    return_text: bool = True
    # v6 opt-in (see module docstring). Absent/false = the frozen behaviour
    # every pre-v6 caller already gets: the query reaches every backend
    # verbatim, no rewriter resolved, no model touched.
    rewrite: bool = False


def _exclusions_for(request: RetrieveRequest) -> list[dict]:
    """One exclusion dict per query; a single dict broadcasts to all."""

    if request.exclude is None:
        return [{} for _ in request.queries]
    if isinstance(request.exclude, dict):
        return [request.exclude for _ in request.queries]
    if len(request.exclude) != len(request.queries):
        raise HTTPException(
            status_code=400,
            detail=(
                f"exclude list has {len(request.exclude)} entries "
                f"for {len(request.queries)} queries"
            ),
        )
    return [entry or {} for entry in request.exclude]


def _warn_if_second_client() -> None:
    """One NCBI-talking process per API key: advisory lock file, not a mutex."""

    try:
        if CLIENT_LOCK_PATH.exists():
            age = time.time() - CLIENT_LOCK_PATH.stat().st_mtime
            other = CLIENT_LOCK_PATH.read_text(encoding="utf-8").strip()
            if age < CLIENT_LOCK_STALE_SECONDS and other != str(os.getpid()):
                LOGGER.warning(
                    "Another NCBI client (pid %s, %.0fs ago) may be running; "
                    "two clients on one API key will trip NCBI rate limits.",
                    other, age,
                )
        CLIENT_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
        CLIENT_LOCK_PATH.write_text(str(os.getpid()), encoding="utf-8")
        atexit.register(_release_client_lock)
    except OSError:
        LOGGER.warning("Could not write %s; skipping client guard", CLIENT_LOCK_PATH)


def _release_client_lock() -> None:
    try:
        if CLIENT_LOCK_PATH.read_text(encoding="utf-8").strip() == str(os.getpid()):
            CLIENT_LOCK_PATH.unlink()
    except OSError:
        pass


def _local_names(sources) -> list:
    """The subset of `sources` naming a local corpus (suffix "_local"), in
    the same order -- used both to decide which sources need
    register_local_sources() at startup and (by comparing lengths against
    `sources`) whether EVERY selected source is local, which is what lets
    create_app skip the NCBI client lock entirely."""

    return [name for name in sources if str(name).endswith(_LOCAL_SUFFIX)]


def _session_limits_for(active_sources) -> dict:
    """Per-source result-count budget for a throwaway SearchSession, built
    from the ACTIVE sources: a local name (LOCAL_SOURCE_LIMITS) or a live
    name (DEFAULT_SOURCE_LIMITS) keeps its own table's value; a name in
    neither table (a future addition to one of them) still gets a bounded
    default rather than an unlimited fetch.
    """

    limits = {}
    for name in active_sources:
        if name in LOCAL_SOURCE_LIMITS:
            limits[name] = LOCAL_SOURCE_LIMITS[name]
        elif name in DEFAULT_SOURCE_LIMITS:
            limits[name] = DEFAULT_SOURCE_LIMITS[name]
        else:
            limits[name] = _UNKNOWN_SOURCE_LIMIT
    return limits


def _local_manifest_summary(corpus_dir: Path) -> dict:
    """The subset of corpus_dir's manifest.json /health surfaces for one
    local source: whichever of _MANIFEST_SUMMARY_KEYS are actually present.
    Never raises on a missing key or a missing manifest (read_manifest
    itself returns {} when the corpus has no manifest.json) -- a BM25-only
    or still-building corpus is legitimately missing some of these.
    """

    manifest = read_manifest(corpus_dir)
    return {key: manifest[key] for key in _MANIFEST_SUMMARY_KEYS if key in manifest}


_PACKAGE_DIR = Path(__file__).resolve().parent


def _package_sha256(package_dir: Path = None) -> str:
    """One digest over every .py file of the served package -- tests/ and
    __pycache__/ excluded, CRLF folded to LF. The vendored copies of this
    package are CRLF-stripped on the Linux boxes that serve it, so a client
    hashing its own (Windows-checkout) copy must land on the same digest
    whenever the code is the same code."""

    base = Path(package_dir) if package_dir is not None else _PACKAGE_DIR
    digest = hashlib.sha256()
    paths = sorted(base.rglob("*.py"), key=lambda p: p.relative_to(base).as_posix())
    for path in paths:
        rel = path.relative_to(base)
        if any(part in ("tests", "__pycache__") for part in rel.parts):
            continue
        digest.update(rel.as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def _versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for module_name in ("bm25s", "faiss", "numba", "torch", "transformers", "numpy"):
        try:
            out[module_name] = str(__import__(module_name).__version__)
        except Exception:  # noqa: BLE001 - optional extras may be absent
            out[module_name] = None
    return out


def _one_or_joined(values) -> Optional[str]:
    """A single agreed value, "a,b" when the sources disagree, None when
    nothing reported one -- so a mixed serving state is visible, never
    averaged away."""

    present = sorted({str(v) for v in values if v})
    if not present:
        return None
    return present[0] if len(present) == 1 else ",".join(present)


def _serve_contract(active_sources, local_names, reranker, rewriter_name) -> dict:
    """Everything that decides what a /retrieve call returns and that /health
    could not report before: the per-source sort mode (hybrid vs the silent
    BM25-only fallback), the dense settings actually in effect, the BM25
    backend, the encoder/reranker devices, the code digest and the library
    versions. A client (baseline harness, RL launcher) pins these in a
    search_contract.json and refuses to run against a server that differs."""

    local = {name: local_source_meta(name) for name in local_names}
    return {
        "sources": list(active_sources),
        "reranker": (
            "none" if reranker is None
            else os.environ.get("MEDICAL_SEARCH_RERANKER", "none").strip().lower()
        ),
        "reranker_device": getattr(reranker, "device", None),
        "rewriter": rewriter_name,
        "bm25_backend": _one_or_joined(m.get("bm25_backend") for m in local.values()),
        "encoder_device": _one_or_joined(m.get("encoder_device") for m in local.values()),
        "package_sha256": _package_sha256(),
        "versions": _versions(),
        "local": local,
    }


def _parse_sources(raw: str) -> tuple:
    """Comma list (e.g. ``"a, b ,c"``) -> ``("a", "b", "c")`` -- blank
    entries dropped, whitespace trimmed. Backs main()'s --sources flag;
    factored out so it is testable without going through argparse."""

    return tuple(name.strip() for name in raw.split(",") if name.strip())


def create_app(fanout_workers: int = 8, sources: tuple = None) -> FastAPI:
    active_sources = tuple(sources) if sources else DEFAULT_SOURCES
    local_names = _local_names(active_sources)

    local_manifests = {}
    if local_names:
        # Names ending "_local" register their on-disk corpus NOW, at
        # startup -- not lazily on the first request -- so a missing or
        # half-built corpus fails the server immediately, with the missing
        # name(s) in the message, instead of surfacing as a mysterious
        # per-query "Search failed" for every rollout worker later.
        registered = register_local_sources(names=local_names)
        missing = sorted(set(local_names) - set(registered))
        if missing:
            raise SystemExit(
                "medical_search.server: requested local search source(s) "
                f"missing or incomplete corpus (no manifest/bm25 index): "
                f"{', '.join(missing)} (root={resolve_root()})"
            )
        root = resolve_root()
        local_manifests = {
            name: _local_manifest_summary(root / name[: -len(_LOCAL_SUFFIX)])
            for name in local_names
        }

    # One NCBI-talking process per API key: pointless -- and one more file
    # write to coordinate -- when nothing selected here ever talks to NCBI.
    if len(local_names) != len(active_sources):
        _warn_if_second_client()

    app = FastAPI(title="medical_search retrieval server")
    # Resolve once at startup: a MEDICAL_SEARCH_RERANKER typo should fail the
    # server here, not degrade every request quietly.
    reranker = get_reranker()
    # Same rule for the v6 rewriter, and one resolution instead of one per
    # query: the llm tier builds an API client, and a MEDICAL_SEARCH_REWRITER
    # typo raises here rather than turning every "rewrite": true query into a
    # "Search failed" observation. None (MEDICAL_SEARCH_REWRITER=none) means
    # the operator disabled rewriting; "rewrite": true is then a passthrough.
    rewriter = get_rewriter()
    executor = ThreadPoolExecutor(max_workers=fanout_workers)
    session_limits = _session_limits_for(active_sources)
    rewriter_name = (
        os.environ.get("MEDICAL_SEARCH_REWRITER", "rule") if rewriter is not None else "none"
    )
    # Resolved once: the contract cannot change for the life of the process.
    serve_contract = _serve_contract(active_sources, local_names, reranker, rewriter_name)

    def retrieve_one(query: str, exclusion: dict, request: RetrieveRequest) -> dict:
        try:
            # A throwaway single-shot session reuses the exact rollout code
            # path (fan-out, ranking, bounding, <information> formatting).
            session = SearchSession(
                exclude_pmcids=exclusion.get("pmcids", ()),
                exclude_pmids=exclusion.get("pmids", ()),
                max_searches=1,
                limits=dict(session_limits),
                max_documents=request.topk,
                max_chars_per_document=800,
                max_total_chars=max(3000, 1000 * request.topk),
                reranker=reranker,
                statpearls_deadline_seconds=DEFAULT_STATPEARLS_DEADLINE_SECONDS,
                sources=active_sources,
                rewriter=rewriter if request.rewrite else None,
            )
            information = session.search(query)
            trace = session.searches[0]
            result = {
                "evidence": trace.get("evidence", []),
                "excluded": trace.get("excluded_results", 0),
                "errors": (
                    [trace["error"]] if "error" in trace
                    else [e["error"] for e in trace.get("source_errors", [])]
                ),
            }
            if request.return_text:
                result["evidence_text"] = information
            return result
        except Exception as error:  # noqa: BLE001 - isolate per-query failures
            LOGGER.exception("retrieve failed for query=%r", query)
            result = {"evidence": [], "excluded": 0, "errors": [repr(error)]}
            if request.return_text:
                result["evidence_text"] = (
                    "<information>\nSearch failed "
                    f"({type(error).__name__}); rely on your own knowledge."
                    "\n</information>"
                )
            return result

    @app.post("/retrieve")
    def retrieve(request: RetrieveRequest) -> dict:
        exclusions = _exclusions_for(request)
        started = time.monotonic()
        futures = [
            executor.submit(retrieve_one, query, exclusion, request)
            for query, exclusion in zip(request.queries, exclusions)
        ]
        results = [future.result() for future in futures]
        LOGGER.info(
            "RETRIEVE queries=%d topk=%d elapsed=%.2fs",
            len(results), request.topk, time.monotonic() - started,
        )
        return {"result": results}

    @app.get("/health")
    def health() -> dict:
        payload = {
            "status": "ok",
            "pubmed": pubmed.metrics(),
            "cache_entries": pubmed.cache_size(),
            "reranker": os.environ.get("MEDICAL_SEARCH_RERANKER", "none"),
            # Which tier a "rewrite": true request will use, and whether one
            # was resolved at all -- the two things an operator debugging a
            # v6 run needs before reading query_plan traces.
            "rewriter": rewriter_name,
            "sources": list(active_sources),
            "serve_contract": serve_contract,
        }
        if local_manifests:
            payload["local_corpora"] = local_manifests
        return payload

    return app


def app_factory() -> FastAPI:
    """Zero-argument factory for uvicorn's multi-process mode (``--workers``
    N>1, see :func:`main`). Uvicorn's multi-process serving re-imports the
    given module path and calls this function once PER WORKER PROCESS --
    it needs an import string (``"medical_search.server:app_factory"``)
    rather than an already-built ``FastAPI`` object, because a live app
    instance (open mmap handles, a loaded encoder, a
    ``ThreadPoolExecutor``) cannot cross the fork/spawn boundary uvicorn
    uses to start each worker.

    Reads what main()'s object-mode call would otherwise pass to
    ``create_app()`` directly, from the two env vars ``main()`` stamps
    before invoking uvicorn in multi-worker mode:

    - ``MEDSEARCH_SERVER_SOURCES``: comma list (see ``_parse_sources``);
      unset or blank -> ``create_app``'s own default (the live NCBI trio).
    - ``MEDSEARCH_SERVER_FANOUT``: int, default 16.
    """

    raw_sources = os.environ.get("MEDSEARCH_SERVER_SOURCES", "")
    sources = _parse_sources(raw_sources) if raw_sources.strip() else None
    fanout_workers = int(os.environ.get("MEDSEARCH_SERVER_FANOUT", "16"))
    return create_app(fanout_workers=fanout_workers, sources=sources)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8130)
    # 4-source hybrid fan-out is CPU-bound at ~0.5s/query; 96-core boxes
    # take 16 concurrent workers easily.
    parser.add_argument("--fanout-workers", type=int, default=16,
                        help="concurrent queries per request batch")
    # THREAD fan-out (--fanout-workers) still serializes on the GIL during
    # BM25/FAISS scoring; N uvicorn worker PROCESSES sidestep it (see
    # app_factory's docstring for the mmap/page-cache story).
    parser.add_argument("--workers", type=int, default=1,
                        help=(
                            "uvicorn worker processes. 1 (default): unchanged "
                            "single-process object-mode serving. >1: "
                            "multi-process serving via app_factory, for "
                            "CPU-bound GIL-limited hybrid retrieval"
                        ))
    parser.add_argument(
        # default_internet_sources(), not DEFAULT_SOURCES: the frozen constant
        # ignored MEDSEARCH_LOCAL_STATPEARLS, so a server started with the
        # local-corpus switch on still fanned out to live NCBI StatPearls and
        # the switch was silently a no-op for every default launch. Read here,
        # inside main(), so it reflects the environment the operator started
        # the server in rather than whatever was set at import time.
        "--sources", default=",".join(default_internet_sources()),
        help=(
            "comma-separated source names, e.g. pubmed,statpearls,wikipedia "
            "(the default live NCBI trio) or "
            "pubmed_local,statpearls_local,textbooks_local (on-disk "
            "corpora -- registered, and the NCBI client lock skipped, "
            "automatically when every selected name ends \"_local\")"
        ),
    )
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args()

    import uvicorn

    logging.basicConfig(level=args.log_level.upper())
    if args.workers > 1:
        # Multi-process mode: uvicorn re-imports "medical_search.server" and
        # calls app_factory() once per worker, so the config that would
        # otherwise be create_app()'s direct keyword arguments has to cross
        # that process boundary as env vars instead -- set BEFORE uvicorn.run
        # so every worker (the first one included) sees them.
        os.environ["MEDSEARCH_SERVER_SOURCES"] = args.sources
        os.environ["MEDSEARCH_SERVER_FANOUT"] = str(args.fanout_workers)
        print(
            f"medical_search.server: starting {args.workers} worker processes -- "
            "each JIT-warms its own bm25 numba backend (~8s) and loads its "
            "own encoder."
        )
        uvicorn.run(
            "medical_search.server:app_factory",
            factory=True,
            workers=args.workers,
            host=args.host,
            port=args.port,
            log_level=args.log_level,
        )
    else:
        uvicorn.run(
            create_app(fanout_workers=args.fanout_workers, sources=_parse_sources(args.sources)),
            host=args.host,
            port=args.port,
            log_level=args.log_level,
        )


if __name__ == "__main__":
    main()
