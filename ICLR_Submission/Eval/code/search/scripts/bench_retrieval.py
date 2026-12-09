"""Throughput/latency bench for medical_search's ``/retrieve`` endpoint (Task 7).

Two transports:
- default: POSTs batches of queries to a running server (``--url``), the
  same JSON contract ``scripts/run_search_batch.py``'s ``--server-url``
  transport uses.
- ``--inprocess``: drives ``medical_search.server.create_app(...)`` directly
  via ``fastapi.testclient.TestClient`` -- no server process, no network
  hop. Lets ``--sources`` bench local-mode retrieval
  (``statpearls_local``/``textbooks_local``/``pubmed_local``) against the
  real corpora and the real MedCPT query encoder in one process.

Query source: ``--query-file``, one ``{"query": ...}`` JSON object per line
(extra keys ignored) -- defaults to ``resolve_root()/"pubmed"/
"gate_queries.jsonl"``, the file ``scripts/index_recall_gate.py``'s recall
gate writes for the corpus it was run against. Any corpus's own
``gate_queries.jsonl`` works too, e.g.
``--query-file .../statpearls/gate_queries.jsonl``.

Rounds: ``--rounds`` batches of ``--batch`` queries each are POSTed
sequentially, cycling through the query file when it has fewer than
``rounds * batch`` queries. Round 0 is COLD (first-request model loads,
disk-cache warmup, thread-pool spin-up); rounds ``1..N-1`` are WARM. QPS and
p50/p95 latency are reported separately for cold vs warm -- warm is the
number that matters for the >= 30 QPS floor / p95 < 500ms gate (see
task-7-brief.md); cold is reported for visibility only, not gated.

Per-query latency is derived PER ROUND as (round wall-clock elapsed / batch
size): the ``/retrieve`` response contract carries no per-query timestamp
(Task 7 keeps that contract unchanged, so verl-agent needs no client
edits), and every round uses the same ``--batch`` size, so a percentile
over one sample per round is exactly equal to a percentile over every
individual query's share of its round.

Usage:
    python scripts/bench_retrieval.py --url http://127.0.0.1:8130 \\
        --batch 64 --rounds 20 --query-file "$ROOT/pubmed/gate_queries.jsonl"
    python scripts/bench_retrieval.py --inprocess \\
        --sources statpearls_local,textbooks_local --batch 16 --rounds 5 \\
        --query-file "$ROOT/statpearls/gate_queries.jsonl"
"""

import argparse
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from medical_search.local_corpus import resolve_root  # noqa: E402


# ---------------------------------------------------------------------------
# Pure logic -- no I/O, no network, no fastapi. Unit tested directly.
# ---------------------------------------------------------------------------


def load_queries(path: Path) -> list:
    """One query string per non-blank line of `path`, a jsonl file of
    ``{"query": ..., ...other keys ignored...}`` objects (the shape
    scripts/index_recall_gate.py's `write_gate_queries` writes)."""

    queries = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "query" not in row:
                raise ValueError(f'{path}:{line_number}: missing "query" key')
            queries.append(str(row["query"]))
    if not queries:
        raise ValueError(f"{path}: no queries found")
    return queries


def make_batches(queries: list, batch: int, rounds: int) -> list:
    """`rounds` lists of `batch` query strings each, cycling through
    `queries` by index when there are fewer than `rounds * batch` of them."""

    total = len(queries)
    return [
        [queries[(round_index * batch + i) % total] for i in range(batch)]
        for round_index in range(rounds)
    ]


def percentile(values: list, pct: float) -> float:
    """Linear-interpolation percentile (0-100) over `values` -- matches
    numpy.percentile's default method, without pulling numpy into a script
    that otherwise has no need for it."""

    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def summarize(round_stats: list, label: str) -> dict:
    """QPS + per-query p50/p95 (ms) + error count over `round_stats`
    (``[{"elapsed": seconds, "batch": n, "errors": n}, ...]``, one dict per
    round -- see run_bench). Every round is assumed to share the same batch
    size (true for one bench invocation's fixed `--batch`), which is what
    makes "percentile of round_elapsed/batch, one sample per round" exactly
    equal to "percentile over every individual query's latency"."""

    if not round_stats:
        return {"label": label, "rounds": 0}
    total_queries = sum(r["batch"] for r in round_stats)
    total_elapsed = sum(r["elapsed"] for r in round_stats)
    per_query_ms = [
        (r["elapsed"] / r["batch"]) * 1000.0 for r in round_stats if r["batch"]
    ]
    return {
        "label": label,
        "rounds": len(round_stats),
        "queries": total_queries,
        "elapsed_s": round(total_elapsed, 4),
        "qps": round(total_queries / total_elapsed, 2) if total_elapsed else 0.0,
        "p50_ms": round(percentile(per_query_ms, 50), 2),
        "p95_ms": round(percentile(per_query_ms, 95), 2),
        "errors": sum(r["errors"] for r in round_stats),
    }


_GATE_FLOOR_QPS = 30.0
_GATE_P95_TARGET_MS = 500.0


def build_report(
    *, query_file: Path, transport: str, batch: int, rounds: int, topk: int,
    queries_loaded: int, cold: dict, warm: dict, extra: dict = None,
) -> dict:
    """The JSON payload `write_report` persists: run parameters, the
    `summarize()` dicts for both splits, and -- only when `warm` actually
    has rounds (an all-cold or zero-round bench has nothing to gate) -- the
    task-7-brief.md gate (>=30 QPS floor, p95 < 500ms warm) evaluated
    against `warm`. `extra` merges in transport-specific metadata (e.g.
    `--url` for HttpTransport, `sources`/`fanout_workers` for
    InProcessTransport) without this function needing to know either
    transport's shape."""

    report = {
        "query_file": str(query_file),
        "transport": transport,
        "batch": batch,
        "rounds": rounds,
        "topk": topk,
        "queries_loaded": queries_loaded,
        "cold": cold,
        "warm": warm,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    if extra:
        report.update(extra)
    if warm.get("rounds"):
        report["gate"] = {
            "floor_qps": _GATE_FLOOR_QPS,
            "qps": warm["qps"],
            "qps_pass": warm["qps"] >= _GATE_FLOOR_QPS,
            "p95_ms_target": _GATE_P95_TARGET_MS,
            "p95_ms": warm["p95_ms"],
            "p95_pass": warm["p95_ms"] < _GATE_P95_TARGET_MS,
        }
    return report


def write_report(query_file: Path, report: dict) -> Path:
    """Writes `report` as ``bench_results.json`` next to `query_file`
    (the same directory, not the current working directory) and returns
    that path. Overwrites any previous run's results for that corpus --
    one bench_results.json per query-file directory, latest run wins."""

    out_path = Path(query_file).parent / "bench_results.json"
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    return out_path


_TABLE_HEADER = (
    f"{'label':<18} {'rounds':>6} {'queries':>8} {'qps':>8} "
    f"{'p50_ms':>8} {'p95_ms':>8} {'errors':>7}"
)


def format_table(*stats_dicts) -> str:
    """A fixed-width text table, one row per `summarize()` dict in
    `stats_dicts` that actually has rounds (a zero-round split, e.g. an
    empty warm set from a single-round bench, is silently omitted rather
    than printed as a row of zeros)."""

    rows = [stats for stats in stats_dicts if stats.get("rounds")]
    lines = [_TABLE_HEADER, "-" * len(_TABLE_HEADER)]
    for stats in rows:
        lines.append(
            f"{stats['label']:<18} {stats['rounds']:>6} {stats['queries']:>8} "
            f"{stats['qps']:>8} {stats['p50_ms']:>8} {stats['p95_ms']:>8} "
            f"{stats['errors']:>7}"
        )
    if not rows:
        lines.append("(no rounds recorded)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Transports
# ---------------------------------------------------------------------------


class HttpTransport:
    """POSTs to a running server's /retrieve -- stdlib urllib, matching
    scripts/run_search_batch.py's own --server-url transport (no `requests`
    dependency needed for a JSON POST)."""

    def __init__(self, url: str, timeout: float = 600.0):
        self.endpoint = url.rstrip("/") + "/retrieve"
        self.timeout = timeout

    def post(self, queries: list, topk: int) -> dict:
        body = json.dumps({"queries": queries, "topk": topk}).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint, data=body, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.load(response)


class InProcessTransport:
    """Drives medical_search.server.create_app(...) directly via
    fastapi.testclient -- no server process, no network hop; lets --sources
    bench local-mode retrieval against the real corpora/encoder in one
    process (see module docstring)."""

    def __init__(self, sources=None, fanout_workers: int = 8):
        from fastapi.testclient import TestClient

        from medical_search.server import create_app

        app = create_app(fanout_workers=fanout_workers, sources=sources)
        self.client = TestClient(app)

    def post(self, queries: list, topk: int) -> dict:
        response = self.client.post(
            "/retrieve", json={"queries": queries, "topk": topk}
        )
        response.raise_for_status()
        return response.json()


def run_bench(transport, batches: list, topk: int) -> list:
    """POST each batch in `batches` in turn; one {"elapsed", "batch",
    "errors"} dict per round, in round order (round_stats[0] is COLD)."""

    round_stats = []
    for batch in batches:
        started = time.perf_counter()
        payload = transport.post(batch, topk)
        elapsed = time.perf_counter() - started
        results = payload.get("result", [])
        errors = sum(1 for item in results if item.get("errors"))
        round_stats.append({"elapsed": elapsed, "batch": len(batch), "errors": errors})
    return round_stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--url", default="http://127.0.0.1:8130",
                        help="running server base URL (ignored with --inprocess)")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument(
        "--query-file", type=Path, default=None,
        help='jsonl of {"query": ...} objects; default resolve_root()/pubmed/gate_queries.jsonl',
    )
    parser.add_argument("--inprocess", action="store_true",
                        help="drive create_app(...) directly instead of --url")
    parser.add_argument("--sources", default=None,
                        help="comma list, --inprocess only (default: create_app's live trio)")
    parser.add_argument("--fanout-workers", type=int, default=8,
                        help="--inprocess only (create_app's fanout_workers)")
    args = parser.parse_args()

    query_file = args.query_file or (resolve_root() / "pubmed" / "gate_queries.jsonl")
    queries = load_queries(query_file)
    batches = make_batches(queries, args.batch, args.rounds)

    extra = {}
    if args.inprocess:
        sources = (
            tuple(name.strip() for name in args.sources.split(",") if name.strip())
            if args.sources else None
        )
        print(f"[bench] transport=inprocess sources={sources or '(live trio default)'} "
              f"fanout_workers={args.fanout_workers}")
        transport = InProcessTransport(sources=sources, fanout_workers=args.fanout_workers)
        transport_name = "inprocess"
        extra["sources"] = list(sources) if sources else None
        extra["fanout_workers"] = args.fanout_workers
    else:
        print(f"[bench] transport=http url={args.url}")
        transport = HttpTransport(args.url)
        transport_name = "http"
        extra["url"] = args.url

    print(f"[bench] query_file={query_file} queries_loaded={len(queries)} "
          f"batch={args.batch} rounds={args.rounds} topk={args.topk}")

    round_stats = run_bench(transport, batches, args.topk)
    cold = summarize(round_stats[:1], "cold (round 0)")
    warm = summarize(round_stats[1:], "warm (rounds 1+)")

    print(format_table(cold, warm))

    report = build_report(
        query_file=query_file, transport=transport_name, batch=args.batch,
        rounds=args.rounds, topk=args.topk, queries_loaded=len(queries),
        cold=cold, warm=warm, extra=extra,
    )
    if "gate" in report:
        gate = report["gate"]
        print(
            f"[bench] gate: QPS>={gate['floor_qps']:g} "
            f"{'PASS' if gate['qps_pass'] else 'FAIL'} ({gate['qps']}), "
            f"p95<{gate['p95_ms_target']:g}ms "
            f"{'PASS' if gate['p95_pass'] else 'FAIL'} ({gate['p95_ms']}ms) "
            "-- the >=30 QPS floor is defined against the full live pubmed "
            "trio (task-7-brief.md); treat this as plumbing evidence unless "
            "that is what was just benched."
        )

    out_path = write_report(query_file, report)
    print(f"[bench] wrote {out_path}")


if __name__ == "__main__":
    main()
