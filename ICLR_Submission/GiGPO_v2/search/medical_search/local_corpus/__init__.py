"""Local retrieval corpus: jsonl -> mmap'd Arrow doc store + BM25/FAISS/embedding
indices, so GiGPO-scale RL rollouts never queue behind NCBI's live rate limit.

Kept import-light on purpose: importing this package must stay cheap for any
caller that only needs `resolve_root()` (every build script and source module
does). pyarrow/numpy/faiss/bm25s are lazy-imported inside the functions that
actually need them (see store.py) rather than at module scope here or there.

Task 6's `source.py` (hybrid local search sources: `LOCAL_DATABASES`,
`CANDIDATE_DEPTH`, `RRF_K`, `make_local_search`, `register_local_sources`) is
re-exported below via a module `__getattr__` (PEP 562) instead of a plain
top-level `from .source import ...` -- so a bare `from medical_search.
local_corpus import resolve_root` (e.g. `sources.py`'s
`_local_statpearls_dir()`, on the hot path of every StatPearls search) still
never imports `source.py` -- or, transitively, `.bm25`/`.dense`/`.store` --
just to resolve a directory. Those imports happen lazily, on first actual
access to one of the names below.
"""

import os
from pathlib import Path

# Re-exported lazily from .source -- see module docstring.
_SOURCE_EXPORTS = frozenset(
    {
        "LOCAL_DATABASES", "CANDIDATE_DEPTH", "RRF_K", "make_local_search",
        "register_local_sources", "local_source_meta",
    }
)


def __getattr__(name: str):
    if name in _SOURCE_EXPORTS:
        from . import source

        return getattr(source, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | _SOURCE_EXPORTS)


def resolve_root() -> Path:
    """THE data-root resolver every local_corpus script and source uses.

    ``Path(os.environ["MEDICAL_SEARCH_LOCAL_ROOT"])`` when that env var is
    set (and non-empty); otherwise ``pubmed.REPO_ROOT / "Dataset" /
    "local_corpus"``. REPO_ROOT is imported lazily from ``..pubmed`` inside
    this function (not at module scope) so importing this package never
    pulls pubmed.py's stdlib-only setup in unless a caller actually resolves
    a path -- and so the resolved root is anchored to TRUSTMED_ROOT / the
    package's on-disk location, never to the process's current working
    directory, which would silently change per invocation.
    """
    override = os.environ.get("MEDICAL_SEARCH_LOCAL_ROOT")
    if override:
        return Path(override)
    from ..pubmed import REPO_ROOT

    return REPO_ROOT / "Dataset" / "local_corpus"
