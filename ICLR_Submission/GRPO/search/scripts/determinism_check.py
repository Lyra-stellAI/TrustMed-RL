"""GiGPO grouped-rollout contract check: identical query in, identical bytes out.

GiGPO computes its step-level advantage by grouping rollouts that share an
anchor state, so two rollouts that issued the same search MUST have received
the same observation -- otherwise the grouping is comparing different states
and the advantage estimate is noise. `env.rollout.n=8` makes that eight
concurrent identical requests per group, which is exactly what this script
fires.

Non-determinism at this layer is not hypothetical: FAISS nprobe/refine
settings, a reranker batching differently under concurrency, dict iteration
leaking into a tie-break, or a cache warming mid-run all show up as a
one-document reshuffle that nothing else would catch.

Two modes, matching the two ways training reaches retrieval:

--url (default)  POST /retrieve to a running server -- the real training
                 topology. Responses are compared as `json.dumps(...,
                 sort_keys=True)`, so key ORDER is (correctly) not treated as
                 a difference while list order and every value still is.

--inprocess      Register the local trio and drive `SearchSession` directly,
                 fresh session per repeat, comparing the raw observation
                 STRING the policy would actually see -- the tighter check of
                 the two, since it covers evidence formatting and truncation
                 as well as retrieval.

Example:
    python scripts/determinism_check.py --url http://127.0.0.1:8130 --repeats 8
    python scripts/determinism_check.py --inprocess --n 5
"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from medical_search.local_corpus import resolve_root  # noqa: E402

DEFAULT_URL = "http://127.0.0.1:8130"
# The training default: server.py's local-mode trio and med_consult_env's
# session sources. textbooks_local is deliberately not here -- see
# training/README_TRAINING.md.
LOCAL_TRIO = ("pubmed_local", "statpearls_local", "wikipedia_local")
DEFAULT_TOPK = 3
DIFF_CONTEXT = 60


def canonical(response) -> str:
    """The byte string two repeats are compared on.

    A dict (an HTTP JSON payload) is dumped with `sort_keys=True`: JSON
    object key order carries no meaning and is not stable across
    serializers, while list order -- document ranking, the thing that
    actually must not move -- is fully preserved. A string (a
    `SearchSession` observation) is already the exact bytes the policy sees
    and is compared as-is.
    """

    if isinstance(response, str):
        return response
    return json.dumps(response, sort_keys=True, ensure_ascii=False)


def first_difference(baseline: str, other: str, context: int = DIFF_CONTEXT) -> str:
    """Human-readable excerpt around the first differing offset ("" if the
    two are identical)."""

    if baseline == other:
        return ""
    shared = min(len(baseline), len(other))
    offset = shared
    for index in range(shared):
        if baseline[index] != other[index]:
            offset = index
            break
    start = max(0, offset - context)
    stop = offset + context
    return (
        f"offset {offset} (len {len(baseline)} vs len {len(other)}): "
        f"{baseline[start:stop]!r} != {other[start:stop]!r}"
    )


def check_query(query: str, fetch, repeats: int) -> dict:
    """Fire `repeats` identical requests for `query`; report byte identity.

    Stops at the FIRST mismatch: the contract is already broken and the
    remaining repeats would only add cost to a run whose exit code is
    settled.
    """

    if repeats < 2:
        raise ValueError("repeats must be >= 2 to compare anything")
    baseline = canonical(fetch(query))
    for repeat in range(2, repeats + 1):
        current = canonical(fetch(query))
        if current != baseline:
            return {
                "query": query,
                "repeats": repeats,
                "ok": False,
                "mismatch_at": repeat,
                "diff": first_difference(baseline, current),
            }
    return {"query": query, "repeats": repeats, "ok": True,
            "mismatch_at": None, "diff": ""}


def run_checks(queries: list, fetch, repeats: int, log=print) -> list:
    outcomes = []
    for index, query in enumerate(queries, 1):
        outcome = check_query(query, fetch, repeats)
        verdict = "OK" if outcome["ok"] else "MISMATCH"
        log(f"[{index}/{len(queries)}] {verdict:<8} {query!r}")
        if not outcome["ok"]:
            log(f"           repeat {outcome['mismatch_at']}: {outcome['diff']}")
        outcomes.append(outcome)
    return outcomes


def format_report(outcomes: list) -> str:
    identical = sum(1 for outcome in outcomes if outcome["ok"])
    lines = [f"{identical}/{len(outcomes)} queries byte-identical across repeats"]
    for outcome in outcomes:
        if outcome["ok"]:
            continue
        lines.append(f"MISMATCH {outcome['query']!r} at repeat "
                     f"{outcome['mismatch_at']}/{outcome['repeats']}")
        lines.append(f"  {outcome['diff']}")
    return "\n".join(lines)


def exit_code(outcomes: list) -> int:
    """Nonzero on any mismatch -- and on an EMPTY run, which would otherwise
    report a green "0/0" that proves nothing."""

    if not outcomes:
        return 1
    return 0 if all(outcome["ok"] for outcome in outcomes) else 1


def load_queries(path: Path, n: int) -> list:
    """First `n` queries from an `index_recall_gate.py`-style
    `{"query": ...}` jsonl."""

    queries = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if "query" not in record:
                raise ValueError(f"{path}:{line_number}: no 'query' key")
            queries.append(str(record["query"]))
            if n and len(queries) >= n:
                break
    if not queries:
        raise ValueError(f"{path}: no queries")
    return queries


# --- transports ------------------------------------------------------------


class HttpTransport:
    """One `/retrieve` POST per call -- the shape a rollout worker sends.

    `rewrite=True` (default) is what sp_consult's `_search` sends under
    prompt_version >= 3 (the trained/evaluated policy): the v6 rule rewriter
    runs server-side. A check that omitted it exercised a code path no
    rollout uses.
    """

    def __init__(self, url: str, topk: int = DEFAULT_TOPK, timeout: float = 600.0,
                 rewrite: bool = True):
        self.url = url.rstrip("/") + "/retrieve"
        self.topk = topk
        self.timeout = timeout
        self.rewrite = rewrite

    def __call__(self, query: str) -> dict:
        body = {"queries": [query], "topk": self.topk}
        if self.rewrite:
            body["rewrite"] = True
        request = urllib.request.Request(
            self.url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))


class InProcessTransport:
    """A FRESH `SearchSession` per call, returning the observation string.

    Fresh matters: a session carries per-episode budget and duplicate-query
    state, so reusing one would have repeat 2 answer "0 searches remaining"
    instead of searching -- a trivially "deterministic" pass that tests
    nothing.
    """

    def __init__(self, sources=LOCAL_TRIO, root=None):
        from medical_search.local_corpus import register_local_sources

        self.sources = tuple(sources)
        registered = register_local_sources(root=root, names=self.sources)
        missing = [name for name in self.sources if name not in registered]
        if missing:
            raise RuntimeError(
                f"corpora not built: {', '.join(missing)} -- "
                f"register_local_sources skipped them (no manifest/bm25)"
            )

    def __call__(self, query: str) -> str:
        from medical_search.session import SearchSession

        return SearchSession(sources=self.sources).search(query)


# --- cross-server parity ---------------------------------------------------


def parity_checks(queries, fetch_a, fetch_b) -> list:
    """One call per query against each of two servers; identical bytes or
    not. The "same search on two boxes" check the baseline/RL split needs:
    the store (eval arms) vs a co-located trainer server (GiGPO) must answer
    every query identically -- same corpus bytes, same code, same contract,
    same CPU float path."""

    outcomes = []
    for query in queries:
        a = canonical(fetch_a(query))
        b = canonical(fetch_b(query))
        outcomes.append({"query": query, "same": a == b,
                         "diff": first_difference(a, b)})
    return outcomes


def format_parity(outcomes: list) -> str:
    lines = []
    n_same = sum(1 for o in outcomes if o["same"])
    for o in outcomes:
        mark = "SAME" if o["same"] else "DIFF"
        lines.append(f"[{mark}] {o['query'][:80]}" + ("" if o["same"] else f"\n       {o['diff']}"))
    lines.append("")
    lines.append(f"PARITY: {n_same}/{len(outcomes)} queries byte-identical across the two servers"
                 + (" -> PASS" if n_same == len(outcomes) else " -> FAIL"))
    return "\n".join(lines)


# --- CLI -------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--url", default=None,
                      help=f"retrieval server base URL (default: {DEFAULT_URL})")
    mode.add_argument("--inprocess", action="store_true",
                      help="register locally and drive SearchSession directly")
    parser.add_argument("--queries-file", type=Path, default=None,
                        help="jsonl of {\"query\": ...} "
                             "(default: <root>/pubmed/gate_queries.jsonl)")
    parser.add_argument("--n", type=int, default=10,
                        help="queries to check (default: 10)")
    parser.add_argument("--repeats", type=int, default=8,
                        help="identical requests per query (default: 8, the "
                             "GiGPO group size)")
    parser.add_argument("--topk", type=int, default=DEFAULT_TOPK,
                        help=f"topk for --url mode (default: {DEFAULT_TOPK})")
    parser.add_argument("--sources", default=",".join(LOCAL_TRIO),
                        help="comma list for --inprocess mode "
                             f"(default: {','.join(LOCAL_TRIO)})")
    parser.add_argument("--no-rewrite", action="store_true",
                        help="omit rewrite:true from --url requests (the pre-v6 shape; "
                             "the trained policy always sends rewrite:true)")
    parser.add_argument("--url-b", default=None,
                        help="a SECOND server: after the repeat check, every query is "
                             "fetched once from --url and once from --url-b and the "
                             "bytes must be identical (store vs co-located parity)")
    args = parser.parse_args()

    if args.repeats < 2:
        parser.error("--repeats must be >= 2")

    queries_file = args.queries_file or (resolve_root() / "pubmed" / "gate_queries.jsonl")
    queries = load_queries(queries_file, args.n)

    if args.inprocess:
        sources = [name.strip() for name in args.sources.split(",") if name.strip()]
        fetch = InProcessTransport(sources=sources)
        mode_label = f"inprocess SearchSession(sources={','.join(sources)})"
    else:
        fetch = HttpTransport(args.url or DEFAULT_URL, topk=args.topk,
                              rewrite=not args.no_rewrite)
        mode_label = f"POST {fetch.url} topk={args.topk} rewrite={not args.no_rewrite}"

    print(f"{mode_label}: {len(queries)} queries x {args.repeats} repeats "
          f"({queries_file})")
    outcomes = run_checks(queries, fetch, args.repeats)
    print()
    print(format_report(outcomes))
    code = exit_code(outcomes)
    if args.url_b:
        if args.inprocess:
            parser.error("--url-b needs --url mode")
        fetch_b = HttpTransport(args.url_b, topk=args.topk, rewrite=not args.no_rewrite)
        print()
        print(f"parity: {fetch.url} vs {fetch_b.url}: {len(queries)} queries")
        parity = parity_checks(queries, fetch, fetch_b)
        print(format_parity(parity))
        if not all(o["same"] for o in parity):
            code = code or 1
    sys.exit(code)


if __name__ == "__main__":
    main()
