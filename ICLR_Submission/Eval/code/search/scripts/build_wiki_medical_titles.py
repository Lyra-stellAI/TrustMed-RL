"""Step 1/12 (titles) -- Wikidata SPARQL medical article-title list.

Queries the Wikidata Query Service for every English Wikipedia article whose
item is (transitively) a disease, symptom, sign, syndrome, medication,
anatomical structure, medical procedure, medical test or medical specialty, or
a bacterium/virus/fungus, and writes the deduplicated article titles to
medical_titles.txt together with a PASS/FAIL gate verdict in the file's own
header. That title list is the filter that turns the (entirely unfiltered)
MedRAG Wikipedia dump into a medical corpus. Network only -- reads no corpus
data and writes no corpus artifacts.

Example:
    export WDQS_CONTACT_EMAIL="you@your-institution.example"
    python scripts/ICLR2027submission/build_wiki_medical_titles.py --root ./Dataset/local_corpus

Pipeline position: FIRST. Independent of every other step except step 6
(corpus_build_wikipedia_medical.py), which refuses to run without its output.

--------------------------------------------------------------------------
Original module documentation follows, unchanged.
--------------------------------------------------------------------------
Build the enwiki article-title list for the MEDICAL Wikipedia subset.

MedRAG/wikipedia is the ENTIRE English Wikipedia (6.5M articles ->
29.9M snippets, 42.6GB) with zero topical filtering. This script produces
the filter that turns it into a medical corpus: every enwiki article whose
Wikidata item is (transitively) a disease/symptom/syndrome/sign/
medication/anatomical structure/procedure/test/specialty, or a bacterium/
virus/fungus. `scripts/ICLR2027submission/corpus_build_wikipedia_medical.py` then keeps only
the MedRAG chunks whose title is in this list.

Three traversal shapes, because they reach genuinely different parts of the
graph. The ten ontology classes are queried with the first TWO and the
results set-merged client-side; organisms get the third alone.

  - `wdt:P31/wdt:P279*` -- "instance of something that is a subclass* of X".
  - `wdt:P279*` -- "is itself a subclass* of X". NOT redundant with the
    above, and skipping it was this script's original defect: Wikidata
    models most specific diseases and drugs as SUBCLASSES of their parent
    concept, not as instances of it. Measured live against WDQS: disease
    (Q12136) reaches 2,795 enwiki articles by P31/P279* but 12,143 by the
    union -- a 4.3x difference, and only ~12.7k across all ten classes
    without it, which is nowhere near a medical Wikipedia.
  - `wdt:P171*` (parent taxon) for organisms. Taxa are NOT reachable from
    Q10876/Q808/Q764 by either shape above: a species is `P31 taxon` and
    hangs off its genus by P171, so the P279 subclass chain simply does not
    run through them. Using an ontology shape on organisms yields ~0 rows,
    which is exactly what this module's organism gate exists to catch.

Each (class, traversal) pair is its own query pair -- its own COUNT and its
own paging run -- so a pair that fails stays attributable to the traversal
that failed rather than silently halving a class's reach. The existing
set-merge absorbs the (large) overlap between the two ontology shapes.

EVERY query -- COUNT and SELECT alike -- joins the enwiki sitelink
(`?article schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/>`)
and selects the ARTICLE, not the item: an item with no English Wikipedia
article contributes nothing to a Wikipedia corpus, and joining the sitelink
inside the query (rather than filtering afterwards) also keeps the result
sets an order of magnitude smaller, which is what makes the big classes
survive WDQS's 60-second query cap at all.

Per-class queries, never one mega-query: WDQS charges its 60s budget per
query, so one union over every class fails as a unit while many smaller
ones mostly succeed -- and a per-class failure stays attributable in the
output header instead of vanishing into a single "it timed out".

The output file's header records the gate verdict as `# gates PASS` or
`# gates FAIL`, and `corpus_build_wikipedia_medical.py` REFUSES a FAIL file
unless explicitly overridden -- a title list that failed its gates must not
be able to reach a 42.6GB corpus build by looking like any other file.

Big classes are additionally paged (LIMIT/OFFSET, `PAGE_SIZE` rows) and the
page HALVES on repeated failure down to `MIN_PAGE_SIZE`, so a class that
cannot be served whole degrades to smaller pages instead of being lost.
Paging without ORDER BY is not a stable window over the result set, so the
titles land in a set (dedup) and each class prints titles-vs-COUNT
coverage as the cross-check; adding ORDER BY would force a full sort of a
multi-hundred-thousand-row result and push the big classes back over the
60s cap, trading a small dedup-able overlap risk for a guaranteed timeout.

Cost note: a page that WDQS cannot serve is retried `WDQS_ATTEMPTS`
(default 3) times before the pager halves it, and each of those attempts
can burn the full 60s server cap. Set WDQS_ATTEMPTS=1 to halve faster at
the cost of losing the retry cushion for genuine throttling.

Run (network, ~10-30 min):
    python scripts/ICLR2027submission/build_wiki_medical_titles.py
"""

import argparse
import http.client
import json
import os
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import namedtuple
from datetime import datetime, timezone
from pathlib import Path

# parents[2], not [1] as in scripts/: this copy sits one directory deeper
# (scripts/ICLR2027submission/), so the repo root is two levels up. The
# bootstrap is otherwise unchanged -- every script here runs from the repo
# root exactly like the original it was copied from.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from medical_search.local_corpus import resolve_root

# Imported rather than re-implemented: these two are the retry/etiquette
# idiom this repo already runs against NCBI (thread-safe request-start
# reservation + exponential backoff with jitter and Retry-After support),
# and a private copy here would silently drift from it.
from medical_search.pubmed import _RateLimiter, _retry_delay

ENDPOINT = "https://query.wikidata.org/sparql"

# Contact address advertised in the User-Agent. Set a monitored contact per
# NCBI/WDQS etiquette -- WDQS has no other way to reach the operator of a
# misbehaving anonymous client before throttling or blocking it:
#     export WDQS_CONTACT_EMAIL="you@your-institution.example"
CONTACT_EMAIL = os.environ.get("WDQS_CONTACT_EMAIL") or "anonymous@example.com"
USER_AGENT = f"medical-retrieval-corpus/1.0 ({CONTACT_EMAIL})"

# WDQS caps a query at 60s server-side. A 90s client timeout is deliberately
# LONGER than that so a slow query comes back as the server's own 500
# QueryTimeoutException (attributable, and what the pager reacts to) rather
# than as a client-side socket timeout that tells us nothing.
DEFAULT_TIMEOUT = 90

# WDQS asks anonymous clients to stay well under one query per second.
REQUESTS_PER_SECOND = 1.0

PAGE_SIZE = 200_000
MIN_PAGE_SIZE = 25_000
MAX_CONSECUTIVE_FAILURES = 5

# Gates. The per-class COUNT floors are "> 0" rather than fixed numbers
# because a correct build can legitimately land under any guessed floor --
# the measured counts themselves are the evidence. The two absolute
# thresholds below are the two failure modes that are NOT a judgement call:
# a broken P171 traversal (organisms collapse to ~0) and a filter so small
# it cannot be the medical subset.
ORGANISM_MIN_TOTAL = 5_000
# Recalibrated down from 60,000 once the union traversal was measured
# against live WDQS: the earlier number was extrapolated from
# WikiProject-Medicine's ~50k scale, which counts talk-page-tagged articles
# rather than sitelinked Wikidata items. 40,000 is the floor below which
# this cannot be a medical Wikipedia at all.
TOTAL_TITLES_MIN = 40_000

# Ontology classes -- queried with BOTH ontology traversals and merged.
INSTANCE_CLASSES = (
    ("Q12136", "disease"),
    ("Q169872", "symptom"),
    ("Q112965645", "symptom-or-sign"),  # post-migration merged class
    ("Q179630", "syndrome"),
    ("Q1441305", "medical-sign"),
    ("Q12140", "medication"),
    ("Q4936952", "anatomical-structure"),
    ("Q796194", "medical-procedure"),
    ("Q2671652", "medical-test"),
    ("Q930752", "medical-specialty"),
)

# `wdt:P171*` (parent taxon) classes. Gene (Q7187) is deliberately EXCLUDED
# from both lists: stub-heavy and near-worthless for clinical retrieval.
TAXON_CLASSES = (
    ("Q10876", "bacteria"),
    ("Q808", "viruses"),
    ("Q764", "fungi"),
)

TRAVERSAL_INSTANCE = "?item wdt:P31/wdt:P279* wd:{qid} ."
TRAVERSAL_SUBCLASS = "?item wdt:P279* wd:{qid} ."
TRAVERSAL_TAXON = "?item wdt:P171* wd:{qid} ."

# Short names for the header/prints -- a (class, traversal) pair is the unit
# of work, so every count and every failure is labelled with the traversal
# that produced it.
TRAVERSAL_NAMES = {
    TRAVERSAL_INSTANCE: "P31/P279*",
    TRAVERSAL_SUBCLASS: "P279*",
    TRAVERSAL_TAXON: "P171*",
}

# Both ontology traversals, in query order, for every INSTANCE_CLASSES entry.
ONTOLOGY_TRAVERSALS = (TRAVERSAL_INSTANCE, TRAVERSAL_SUBCLASS)

# The enwiki-sitelink join every query carries -- see module docstring.
SITELINK_JOIN = (
    "  ?article schema:about ?item ;\n"
    "           schema:isPartOf <https://en.wikipedia.org/> ."
)

Gate = namedtuple("Gate", "name ok detail")

# One unit of work: a class queried under one traversal.
PlanEntry = namedtuple("PlanEntry", "qid label traversal traversal_name bucket")

# Its result: the measured COUNT (None when the COUNT query itself failed)
# and whether the paging run gave up.
ClassRow = namedtuple("ClassRow", "qid label traversal_name bucket count failed")

_LIMITER = _RateLimiter()


class SparqlError(RuntimeError):
    """A WDQS request that did not yield a usable result set.

    Every network/HTTP/parse failure is funnelled into this one type
    because `fetch_class_titles` degrades (halve the page, retry) on it --
    a raw HTTPError escaping the request layer would abort the entire run
    over one unservable page.
    """


# --------------------------------------------------------------------------
# Query construction
# --------------------------------------------------------------------------


def _where_clause(qid: str, traversal: str) -> str:
    return f"  {traversal.format(qid=qid)}\n{SITELINK_JOIN}"


def build_count_query(qid: str, traversal: str) -> str:
    """The step-0 validation query: how many enwiki articles does this
    (class, traversal) pair reach? Cheap relative to materializing them, and
    its answer is what the per-class gates are evaluated against.

    COUNT(DISTINCT ?article), not COUNT(*): the traversal patterns are
    many-to-one (an item reachable by several P279 paths matches several
    times), so COUNT(*) counts SOLUTIONS, not articles. Measured on
    Q12136 that inflates by 8.3% -- which would silently corrupt the
    titles-vs-count coverage instrument the pager is checked against, since
    the SELECT side dedups into a set and the COUNT side did not.
    """
    return (
        f"SELECT (COUNT(DISTINCT ?article) AS ?count) WHERE "
        f"{{\n{_where_clause(qid, traversal)}\n}}"
    )


def build_select_query(qid: str, traversal: str, limit: int, offset: int) -> str:
    return (
        f"SELECT ?article WHERE {{\n{_where_clause(qid, traversal)}\n}}"
        f" LIMIT {int(limit)} OFFSET {int(offset)}"
    )


def class_plan():
    """Every (class, traversal) unit of work, in query order.

    Each ontology class appears TWICE -- once per ontology traversal -- and
    each organism class once. `bucket` ("instance"/"taxon") is what routes a
    measured count to the right gate, so a gate can never silently disagree
    with the traversal a class was actually queried with.
    """
    plan = [
        PlanEntry(qid, label, traversal, TRAVERSAL_NAMES[traversal], "instance")
        for qid, label in INSTANCE_CLASSES
        for traversal in ONTOLOGY_TRAVERSALS
    ]
    plan += [
        PlanEntry(qid, label, TRAVERSAL_TAXON, TRAVERSAL_NAMES[TRAVERSAL_TAXON], "taxon")
        for qid, label in TAXON_CLASSES
    ]
    return plan


# --------------------------------------------------------------------------
# Result parsing
# --------------------------------------------------------------------------


def title_from_sitelink(url) -> str:
    """`https://en.wikipedia.org/wiki/Guillain%E2%80%93Barr%C3%A9_syndrome`
    -> `Guillain–Barré syndrome`.

    Underscores are swapped for spaces BEFORE percent-decoding, not after:
    `_` is the URL's encoding of a space, while a literal underscore in the
    title arrives as `%5F`. Decoding first would turn that `%5F` into a `_`
    and then a space, corrupting the title.
    """
    url = str(url or "")
    marker = "/wiki/"
    index = url.find(marker)
    if index < 0:
        return ""
    encoded = url[index + len(marker):].split("#", 1)[0].split("?", 1)[0]
    return urllib.parse.unquote(encoded.replace("_", " ")).strip()


def sparql_bindings(payload) -> list:
    """The raw binding rows. The pager's full-page test counts THESE, not
    the extracted titles: a binding whose sitelink yields no title would
    otherwise shorten the page and stop paging early, silently truncating
    the class."""
    if not isinstance(payload, dict):
        return []
    return payload.get("results", {}).get("bindings", []) or []


def titles_from_bindings(bindings, var: str = "article") -> list:
    titles = []
    for binding in bindings:
        cell = binding.get(var) or {}
        title = title_from_sitelink(cell.get("value"))
        if title:
            titles.append(title)
    return titles


def parse_titles(payload, var: str = "article") -> list:
    return titles_from_bindings(sparql_bindings(payload), var)


def parse_count(payload, var: str = "count") -> int:
    """The single integer out of a `SELECT (COUNT(*) AS ?count)` response.

    Raises rather than returning 0 on an empty/misshaped result: a COUNT
    query that did not run as intended must not be reported as "this class
    is genuinely empty", which is a gate FAIL that points at the wrong
    thing.
    """
    bindings = sparql_bindings(payload)
    if not bindings:
        raise SparqlError(f"COUNT response had no bindings: {json.dumps(payload)[:200]}")
    try:
        return int(bindings[0][var]["value"])
    except (KeyError, TypeError, ValueError) as error:
        raise SparqlError(f"unparseable COUNT response: {json.dumps(payload)[:200]}") from error


# --------------------------------------------------------------------------
# Transport
# --------------------------------------------------------------------------


def sparql_request(query: str, endpoint: str = ENDPOINT, timeout: int = DEFAULT_TIMEOUT,
                   attempts: int = None) -> dict:
    """Run `query` against WDQS and return the parsed JSON result set.

    Retries 429/5xx and transient network errors with the pubmed.py backoff;
    everything else (a 400 from a malformed query, say) fails immediately so
    it stays visible. All failures surface as SparqlError -- see that class.
    """
    if attempts is None:
        attempts = int(os.environ.get("WDQS_ATTEMPTS", "3"))
    if attempts <= 0:
        raise ValueError("attempts must be positive")

    url = endpoint + "?" + urllib.parse.urlencode({"query": query, "format": "json"})
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/sparql-results+json",
        },
    )
    for attempt in range(attempts):
        # Reserve the request start under the limiter's lock on EVERY
        # attempt: a retry is a request too, and WDQS throttles on arrivals,
        # not on intentions.
        _LIMITER.wait(REQUESTS_PER_SECOND)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == attempts - 1:
                raise SparqlError(f"WDQS HTTP {error.code} ({error.reason})") from error
            retry_after = error.headers.get("Retry-After") if error.headers else None
            time.sleep(_retry_delay(attempt, retry_after))
        except (
            urllib.error.URLError,
            TimeoutError,
            http.client.HTTPException,
            json.JSONDecodeError,
        ) as error:
            if attempt == attempts - 1:
                raise SparqlError(f"WDQS request failed: {error!r}") from error
            time.sleep(_retry_delay(attempt))
    raise SparqlError("unreachable")


# --------------------------------------------------------------------------
# Per-class fetch
# --------------------------------------------------------------------------


def fetch_class_titles(qid: str, traversal: str, request_fn, page_size: int = PAGE_SIZE,
                       min_page_size: int = MIN_PAGE_SIZE,
                       max_consecutive_failures: int = MAX_CONSECUTIVE_FAILURES,
                       label: str = "") -> tuple:
    """Page one class's articles out of WDQS. Returns (titles set, failed).

    `request_fn(query) -> payload` is injected so the paging/halving logic
    is unit-testable without a network.

    On failure the page HALVES (floor `min_page_size`) and the same offset
    is retried, so a class WDQS cannot serve 200k rows at a time still
    completes at 25k. A smaller page is never grown back: once the endpoint
    has shown it cannot serve the big page for this class, the rest of the
    class is almost certainly the same. Only `max_consecutive_failures`
    failures IN A ROW give up on the class (a single flaky page must not
    discard the pages already collected) -- and giving up returns `failed`
    plus whatever was collected rather than raising, so one dead class
    cannot cost the other twelve their work. The gates decide whether the
    resulting file is usable.
    """
    titles = set()
    offset = 0
    page = page_size
    failures = 0

    while True:
        query = build_select_query(qid, traversal, page, offset)
        try:
            payload = request_fn(query)
        except SparqlError as error:
            failures += 1
            print(
                f"class={qid} label={label} page={page} offset={offset} "
                f"failure {failures}/{max_consecutive_failures}: {error}",
                flush=True,
            )
            if failures >= max_consecutive_failures:
                return titles, True
            page = max(min_page_size, page // 2)
            continue

        failures = 0
        bindings = sparql_bindings(payload)
        titles.update(titles_from_bindings(bindings))
        if len(bindings) < page:
            return titles, False
        offset += len(bindings)


def fetch_class_count(qid: str, traversal: str, request_fn, label: str = ""):
    """The class's COUNT, or None when the COUNT query itself failed (which
    the gates treat as a failure, never as zero)."""
    try:
        return parse_count(request_fn(build_count_query(qid, traversal)))
    except SparqlError as error:
        print(f"class={qid} label={label} COUNT failed: {error}", flush=True)
        return None


# --------------------------------------------------------------------------
# Gates and output
# --------------------------------------------------------------------------


def evaluate_gates(class_rows, total_titles: int) -> list:
    """The four PASS/FAIL gates, computed from the step-0 COUNTs plus the
    merged title total. Pure: `main` prints these and exits nonzero if any
    is False.

    `class_rows` is a sequence of ClassRow -- one per (class, traversal)
    pair, which is also the unit of work, so no gate can be computed over a
    grouping the queries did not actually use.
    """
    by_class = {}
    for row in class_rows:
        if row.bucket == "instance":
            by_class.setdefault((row.qid, row.label), []).append(row.count)

    # A class passes if EITHER ontology traversal reached something: the two
    # shapes cover different parts of the graph and a class legitimately
    # living entirely in one of them (e.g. reached only as subclasses) is
    # not a defect. A pair that errored is caught by no_class_failed below,
    # so nothing hides here.
    dead = sorted(qid for (qid, _label), counts in by_class.items()
                  if not any(count and count > 0 for count in counts))
    organisms = sum(row.count for row in class_rows
                    if row.bucket == "taxon" and row.count)
    abandoned = sorted(
        f"{row.qid}:{row.traversal_name}"
        + ("(paging)" if row.failed else "(count)")
        for row in class_rows
        if row.failed or row.count is None
    )

    return [
        Gate(
            "ontology_classes_nonzero",
            not dead,
            f"{len(by_class) - len(dead)}/{len(by_class)} ontology classes reached by at "
            "least one traversal" + (f"; dead: {', '.join(dead)}" if dead else ""),
        ),
        Gate(
            "organisms_cumulative",
            organisms > ORGANISM_MIN_TOTAL,
            f"organism classes total {organisms} (need > {ORGANISM_MIN_TOTAL}; "
            "~0 means the P171 parent-taxon traversal is broken)",
        ),
        Gate(
            "total_titles",
            total_titles >= TOTAL_TITLES_MIN,
            f"{total_titles} unique titles (need >= {TOTAL_TITLES_MIN})",
        ),
        # Without this, a class whose paging was abandoned after 5 failures
        # (or whose COUNT never returned) contributes a silently truncated
        # slice and the run still exits 0 as long as the totals happen to
        # clear. A partial list must never look like a complete one.
        Gate(
            "no_class_failed",
            not abandoned,
            "every (class, traversal) pair completed with a COUNT"
            if not abandoned
            else f"{len(abandoned)} abandoned: {', '.join(abandoned)}",
        ),
    ]


def build_header(endpoint: str, class_rows, total_titles: int, gates_ok: bool) -> list:
    """The `#` comment block that opens medical_titles.txt.

    `class_rows` is a sequence of ClassRow in query order. Every pair gets a
    `# class QID label TRAVERSAL COUNT` line (COUNT is the literal `ERROR`
    when the count query failed); a pair whose SELECT paging gave up gets an
    additional `# class QID label TRAVERSAL FAILED` marker, so "we never
    asked" and "we asked and could not finish" stay distinguishable in the
    artifact itself.

    The `# gates PASS|FAIL` line is the one a CONSUMER reads: without it a
    gate-failed list is byte-indistinguishable from a good one to
    `corpus_build_wikipedia_medical.py`, which would then spend a 42.6GB
    download filtering against a list this script already rejected.
    """
    lines = [
        "# medical_titles.txt -- enwiki article titles of the medical Wikipedia subset",
        f"# generated {datetime.now(timezone.utc).isoformat()} endpoint {endpoint}",
        f"# gates {'PASS' if gates_ok else 'FAIL'}",
    ]
    for row in class_rows:
        head = f"# class {row.qid} {row.label} {row.traversal_name}"
        lines.append(f"{head} {'ERROR' if row.count is None else row.count}")
        if row.failed:
            lines.append(f"{head} FAILED")
    lines.append(f"# total {total_titles}")
    return lines


def write_titles(path: Path, header_lines, titles) -> None:
    """Atomically write header + sorted unique titles to `path`.

    tmp-file-then-os.replace (the manifest.py idiom): this file is the input
    to an hours-long corpus build, so a reader must never observe a
    half-written or truncated list -- including when a later run of this
    script dies mid-write over an already-good file.

    newline="\\n" explicitly: written on Windows, consumed on the Linux
    build box, and its sha256 is recorded in the corpus manifest as
    provenance -- CRLF would make that hash platform-dependent.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".medical_titles-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            for line in header_lines:
                handle.write(line + "\n")
            for title in sorted(titles):
                handle.write(title + "\n")
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.remove(tmp_name)
        except OSError:
            pass
        raise


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------


def fetch_all(request_fn, plan=None) -> tuple:
    """Run every (class, traversal) pair and merge. Returns (titles set,
    [ClassRow, ...] in query order).

    The set-merge here is what makes the two ontology traversals a union
    rather than two competing answers: they overlap heavily and neither is
    a superset of the other, so dedup happens client-side and each pair's
    own coverage stays separately measurable. Separated from `main` so the
    union is testable without a network.
    """
    titles_all = set()
    class_rows = []

    for entry in plan if plan is not None else class_plan():
        count = fetch_class_count(entry.qid, entry.traversal, request_fn, label=entry.label)
        print(
            f"class={entry.qid} label={entry.label} traversal={entry.traversal_name} "
            f"count={'ERROR' if count is None else count}",
            flush=True,
        )

        titles, failed = fetch_class_titles(
            entry.qid, entry.traversal, request_fn, label=entry.label
        )
        coverage = f"{len(titles) / count:.3f}" if count else "n/a"
        print(
            f"class={entry.qid} label={entry.label} traversal={entry.traversal_name} "
            f"titles={len(titles)} coverage={coverage} merged={len(titles_all | titles)}"
            + (" FAILED" if failed else ""),
            flush=True,
        )
        titles_all |= titles
        class_rows.append(
            ClassRow(entry.qid, entry.label, entry.traversal_name, entry.bucket, count, failed)
        )

    return titles_all, class_rows


def main(out: Path, endpoint: str = ENDPOINT, timeout: int = DEFAULT_TIMEOUT) -> int:
    def request_fn(query):
        return sparql_request(query, endpoint=endpoint, timeout=timeout)

    all_titles, class_rows = fetch_all(request_fn)

    # Gates are evaluated BEFORE the write so their verdict can go into the
    # header -- the file must carry its own provenance, not just the console.
    gates = evaluate_gates(class_rows, len(all_titles))
    gates_ok = all(gate.ok for gate in gates)

    header = build_header(endpoint, class_rows, len(all_titles), gates_ok)
    write_titles(out, header, all_titles)
    print(f"wrote {len(all_titles)} unique titles -> {out}")

    for gate in gates:
        print(f"GATE {gate.name}: {gate.detail} -> {'PASS' if gate.ok else 'FAIL'}")
    if not gates_ok:
        raise SystemExit(
            "STOP: medical title list failed its gates (see GATE lines above); "
            f"the partial list is at {out}, marked '# gates FAIL' so the corpus "
            "builder refuses it."
        )
    return len(all_titles)


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=resolve_root())
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output title list (default <root>/wikipedia/medical_titles.txt)",
    )
    parser.add_argument("--endpoint", default=ENDPOINT)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    args = parser.parse_args()
    if args.out is None:
        args.out = args.root / "wikipedia" / "medical_titles.txt"
    return args


if __name__ == "__main__":
    _args = _parse_args()
    main(_args.out, endpoint=_args.endpoint, timeout=_args.timeout)
