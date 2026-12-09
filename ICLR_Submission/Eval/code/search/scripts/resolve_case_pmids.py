"""Step 12/12 (case-map) -- PMCID -> PMID case-exclusion map.

Evaluation case identity is PMCID-only while the pubmed corpus is keyed by PMID,
so retrieval-time leakage exclusions are a silent no-op without a translation
map. This reads the unique `pmcid` values out of an evaluation profiles parquet,
resolves them through NCBI's PMC ID Converter in throttled batches, and writes
$ROOT/pubmed/pmcid_to_pmid.json (plus unresolved_pmcids.json, so a leakage audit
can fail loudly on cases whose source article could not be excluded). Resumable
and checkpointed after every batch.

Example:
    export NCBI_EMAIL="you@your-institution.example"
    python scripts/ICLR2027submission/resolve_case_pmids.py --profiles /path/to/profiles.parquet

Pipeline position: LAST. Needs only the pubmed corpus directory to exist (step 3);
independent of the index and gate steps, but required before any leakage-audited
evaluation or RL run.

--------------------------------------------------------------------------
Original module documentation follows, unchanged.
--------------------------------------------------------------------------
PMCID -> PMID resolver: case identity in the evaluation set is
PMCID-only (`profiles.parquet` has no `pmid` column) while the local pubmed
corpus is keyed by PMID, so leakage exclusions (`exclude_pmcids=...`) are a
silent no-op without this map. Reads the unique `pmcid` values out of an
OSCE profiles parquet, resolves them to PMIDs via NCBI's PMC ID Converter
(https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/), and writes
`$ROOT/pubmed/pmcid_to_pmid.json` -- the exact file
`medical_search.local_corpus.source._load_pmcid_to_pmid` reads at search
time (verified directly against that loader; see
`test_resolve_case_pmids.py::ConsumerIntegrationTest`). Also writes
`$ROOT/pubmed/unresolved_pmcids.json` (sorted list) so a leakage audit can
fail loudly on cases whose source article couldn't be excluded.

Retry/backoff/rate-limit idioms are deliberately mirrored from
`medical_search/pubmed.py`'s `_get`/`_RateLimiter`/`_retry_delay` (same
NCBI-facing reliability posture, stdlib `urllib` only, no new dependency)
rather than imported from it -- `pubmed.py` is intentionally import-light
and this script's simpler (single-threaded, no on-disk query cache) needs
don't justify pulling its extra surface in. Unlike `pubmed._get`, rate
limiting here is applied once per BATCH request in the caller (`run`'s
loop), not before every retry attempt inside `_fetch` -- retries are rare
(only on 429/5xx) and already self-throttle via `_retry_delay`'s backoff, so
a second, finer-grained limiter inside `_fetch` would add complexity this
script's single-threaded, ~75-request scale doesn't need.

Resumable: an existing `pmcid_to_pmid.json` is loaded first and every
already-resolved id is skipped (no network call spent reconfirming a
known-good mapping). PMCIDs still unresolved -- new ones from a bigger
profiles file, or ones that failed a prior run (interrupted, or genuinely
have no PMID) -- are always retried; nothing is ever permanently written
off. Progress is checkpointed (atomic tmp+`os.replace`) after every batch,
so a mid-run crash or NCBI outage loses at most one in-flight batch, never
prior progress -- and one batch that fails outright (network error,
exhausted retries) is logged and skipped rather than aborting the whole
run, so the other ~74 batches' resolutions are never held hostage to one
flaky request.
"""

import argparse
import http.client
import json
import os
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

# parents[2], not [1] as in scripts/: this copy sits one directory deeper
# (scripts/ICLR2027submission/), so the repo root is two levels up. The
# bootstrap is otherwise unchanged -- every script here runs from the repo
# root exactly like the original it was copied from.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from medical_search.local_corpus import resolve_root  # noqa: E402

IDCONV_URL = "https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/"
TOOL = "medical-retrieval-corpus"

# Contact address sent to NCBI as the `email` parameter and advertised in the
# User-Agent. Set a monitored contact per NCBI/WDQS etiquette -- NCBI uses it
# to reach the operator of a noisy client before throttling or blocking it:
#     export NCBI_EMAIL="you@your-institution.example"
EMAIL = os.environ.get("NCBI_EMAIL") or "anonymous@example.com"
USER_AGENT = f"medical-retrieval-corpus/1.0 ({EMAIL})"

ATTEMPTS = 4
TIMEOUT_SECONDS = 30.0

# The evaluation profiles parquet lives outside this repository, so there is
# deliberately NO default path: --profiles is a REQUIRED argument (see
# README.md, 'Arguments with no default').


def _normalize_pmcid(value) -> str:
    """Mirrors `pubmed._normalize_pmcid` exactly: accepts raw digits or an
    already-`PMC`-prefixed id, any case; returns the canonical `PMC<digits>`
    form (or "" for a blank/missing value)."""
    value = str(value or "").strip().upper()
    if value and not value.startswith("PMC"):
        value = f"PMC{value}"
    return value


class _RateLimiter:
    """Sequential-caller request-start spacing -- same interval math as
    `pubmed._RateLimiter.wait`, minus the thread-safety lock, since this
    script issues batches from a single thread."""

    def __init__(self, requests_per_second: float):
        if requests_per_second <= 0:
            raise ValueError("requests_per_second must be positive")
        self._interval = 1.0 / requests_per_second
        self._next_call = 0.0

    def wait(self) -> None:
        now = time.monotonic()
        start = max(now, self._next_call)
        self._next_call = start + self._interval
        delay = start - now
        if delay > 0:
            time.sleep(delay)


def _retry_delay(attempt: int, retry_after: str = None) -> float:
    """Verbatim port of `pubmed._retry_delay`: capped exponential backoff
    with jitter, honoring a server-supplied `Retry-After` when present."""
    if retry_after:
        try:
            return max(0.0, float(retry_after))
        except ValueError:
            pass
    base = min(60.0, 2 ** attempt)
    return base + random.uniform(0, base * 0.25)


def load_unique_pmcids(profiles_path) -> list:
    """Unique, normalized, non-empty `pmcid` values from the profiles
    parquet's `pmcid` column, sorted for a deterministic batch order.
    pandas/pyarrow are imported lazily here (not at module scope) so this
    script's other pure-logic helpers stay importable/testable without
    paying that import cost."""
    import pandas as pd

    frame = pd.read_parquet(profiles_path, columns=["pmcid"])
    normalized = {_normalize_pmcid(value) for value in frame["pmcid"].dropna().tolist()}
    normalized.discard("")
    return sorted(normalized)


def _batched(items: list, size: int):
    if size <= 0:
        raise ValueError("batch size must be positive")
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _build_url(batch: list) -> str:
    params = {
        "ids": ",".join(batch),
        "format": "json",
        "tool": TOOL,
        "email": EMAIL,
    }
    # safe="," keeps the id list human-readable in logs/error messages;
    # NCBI's idconv endpoint accepts either literal or %2C-encoded commas.
    return f"{IDCONV_URL}?{urllib.parse.urlencode(params, safe=',')}"


def _fetch(url: str, *, attempts: int = ATTEMPTS, timeout: float = TIMEOUT_SECONDS) -> bytes:
    """GET `url` with the same retry-on-transient-failure idiom as
    `pubmed._get`: retries HTTP 429/500/502/503/504 (honoring `Retry-After`
    when present) and connection-level errors, with capped exponential
    backoff; any other HTTPError, or exhausting `attempts`, propagates."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == attempts - 1:
                raise
            retry_after = error.headers.get("Retry-After")
            time.sleep(_retry_delay(attempt, retry_after))
        except (
            urllib.error.URLError,
            TimeoutError,
            http.client.RemoteDisconnected,
        ):
            if attempt == attempts - 1:
                raise
            time.sleep(_retry_delay(attempt))
    raise RuntimeError("unreachable")


def _parse_records(payload: dict) -> dict:
    """`{pmcid: pmid}` for every idconv response record carrying both a
    `pmcid` and a resolvable `pmid`. A batch id absent from this dict --
    because the record is missing entirely, errored (`"status": "error"`),
    or has no `pmid` (some PMC records, e.g. preprints, genuinely have none)
    -- is treated as unresolved by the caller (`set(batch) -
    resolved.keys()`, see `_unresolved`), not specially parsed here."""
    resolved = {}
    for record in payload.get("records", []):
        pmcid = _normalize_pmcid(record.get("pmcid", ""))
        pmid_raw = record.get("pmid")
        if not pmcid or not pmid_raw:
            continue
        try:
            resolved[pmcid] = int(pmid_raw)
        except (TypeError, ValueError):
            continue
    return resolved


def resolve_batch(batch: list, *, attempts: int = ATTEMPTS, timeout: float = TIMEOUT_SECONDS) -> dict:
    """One idconv request for pre-normalized `batch` pmcids -> `{pmcid:
    pmid}` for whichever of them resolved."""
    url = _build_url(batch)
    payload = json.loads(_fetch(url, attempts=attempts, timeout=timeout))
    return _parse_records(payload)


def _atomic_write_json(path: Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        os.replace(tmp, path)
    except BaseException:
        # A failed serialize/write must never leave debris behind or touch
        # the real destination -- same discipline as corpus_build_pubmed_
        # baseline.py's download_file() unlinking its own partial file on
        # a verification failure.
        tmp.unlink(missing_ok=True)
        raise


def load_resolved_map(path: Path) -> dict:
    """Existing `pmcid_to_pmid.json` (normalized on load, same defensive
    posture as `local_corpus.source._load_pmcid_to_pmid`), or `{}` if the
    file doesn't exist yet -- e.g. the very first run."""
    path = Path(path)
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    resolved = {}
    for key, value in raw.items():
        pmcid = _normalize_pmcid(key)
        if not pmcid:
            continue
        try:
            resolved[pmcid] = int(value)
        except (TypeError, ValueError):
            continue
    return resolved


def _unresolved(all_pmcids: list, resolved: dict) -> list:
    return sorted(pmcid for pmcid in all_pmcids if pmcid not in resolved)


def _flush(resolved: dict, all_pmcids: list, map_path: Path, unresolved_path: Path) -> list:
    unresolved = _unresolved(all_pmcids, resolved)
    _atomic_write_json(map_path, resolved)
    _atomic_write_json(unresolved_path, unresolved)
    return unresolved


def run(profiles_path, root=None, batch_size: int = 200, rps: float = 3.0) -> dict:
    """Full resolve run: read `profiles_path`'s unique pmcids, skip ones
    already resolved under `root/pubmed/pmcid_to_pmid.json`, resolve the
    rest via NCBI idconv in `batch_size` chunks throttled to `rps`, and
    (re)write both output files. Returns a summary dict; also the function
    `main()` calls after parsing CLI args -- kept separate from arg parsing
    so tests exercise it directly, with no `sys.argv`/subprocess plumbing."""
    root = Path(root) if root is not None else resolve_root()
    pubmed_dir = root / "pubmed"
    map_path = pubmed_dir / "pmcid_to_pmid.json"
    unresolved_path = pubmed_dir / "unresolved_pmcids.json"

    print(f"reading pmcids from {profiles_path} ...")
    all_pmcids = load_unique_pmcids(profiles_path)
    total = len(all_pmcids)
    print(f"total unique pmcids: {total}")

    resolved = load_resolved_map(map_path)
    print(f"already resolved on disk (skipped): {len(resolved)}")

    to_resolve = _unresolved(all_pmcids, resolved)
    print(f"to resolve this run: {len(to_resolve)}")

    limiter = _RateLimiter(rps)
    batches = list(_batched(to_resolve, batch_size))
    for index, batch in enumerate(batches, 1):
        limiter.wait()
        try:
            newly = resolve_batch(batch)
        except Exception as error:  # noqa: BLE001 -- see module docstring:
            # one bad batch must not lose every other batch's progress; its
            # ids stay unresolved and are retried automatically next run.
            print(f"batch {index}/{len(batches)} FAILED ({len(batch)} ids): {error}")
            continue
        resolved.update(newly)
        _flush(resolved, all_pmcids, map_path, unresolved_path)
        print(
            f"batch {index}/{len(batches)}: resolved {len(newly)}/{len(batch)} "
            f"(cumulative {len(resolved)}/{total})"
        )

    unresolved = _flush(resolved, all_pmcids, map_path, unresolved_path)
    resolved_count = total - len(unresolved)
    fraction = resolved_count / total if total else 0.0
    print(f"total unique: {total}")
    print(f"resolved: {resolved_count}")
    print(f"unresolved: {len(unresolved)}")
    print(f"resolved fraction: {fraction:.4f}")
    return {
        "total": total,
        "resolved": resolved_count,
        "unresolved": len(unresolved),
        "resolved_fraction": fraction,
        "map_path": map_path,
        "unresolved_path": unresolved_path,
    }


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profiles",
        type=Path,
        required=True,
        help="evaluation profiles parquet carrying a `pmcid` column "
        "(REQUIRED -- there is deliberately no default path)",
    )
    parser.add_argument("--root", type=Path, default=resolve_root())
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--rps", type=float, default=3.0)
    return parser.parse_args()


def main() -> dict:
    args = _parse_args()
    return run(
        profiles_path=args.profiles,
        root=args.root,
        batch_size=args.batch_size,
        rps=args.rps,
    )


if __name__ == "__main__":
    main()
