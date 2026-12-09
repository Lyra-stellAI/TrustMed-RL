"""Step 11/12 (gates) -- Approximate-index recall@10 gate and serve-parameter selection.

Measures the FAISS index's recall@10 against an exact brute-force ground truth
computed directly over the fp16 embeddings, on a deterministic 1,000-query set
(500 evenly-strided corpus titles plus 500 sorted unique diagnosis names), and
records the passing (nprobe, refine_depth) into the corpus manifest -- those
become the serve-time defaults. Gate: recall@10 >= 0.95, with one automatic
retry at escalated search parameters. Also writes gate_queries.jsonl, which the
throughput benchmark reuses.

Example:
    python scripts/ICLR2027submission/index_recall_gate.py --corpus statpearls --skip-parquet
    python scripts/ICLR2027submission/index_recall_gate.py --corpus pubmed --parquet-path /path/to/profiles.parquet

Pipeline position: after step 10, per corpus. The last step before the corpus is
considered servable.

--------------------------------------------------------------------------
Original module documentation follows, unchanged.
--------------------------------------------------------------------------
CLI: measure DenseSearch's recall@k against an exact ground truth, and
record the passing (nprobe, refine_depth) in the corpus's manifest.json --
those become the serve defaults (see dense.DenseSearch).

Query construction (deterministic, no placeholders): 500 = first 500 unique
values, sorted, of the union of the `diagnosis` and `orpha_name` columns from
an out-of-repo evaluation profiles parquet (`--parquet-path`, REQUIRED unless
`--skip-parquet`); plus 500 doc titles strided evenly across
the corpus's own store (`strided_row_ids`). All 1000 (or just the 500
titles, with --skip-parquet -- see below) are written FIRST to
`gate_queries.jsonl` under the corpus dir (one `{"query": ...}` per line) --
the throughput benchmark reuses this exact file, so the write always
happens before anything else, even if the recall measurement itself later
fails or is interrupted.

Ground truth is the TRUE top-k by chunked fp32 matmul directly over the
fp16 embeddings memmap (exact_top_k_chunked) -- no faiss, no approximation,
just brute force in RAM-bounded slices; torch (GPU, when available) or
numpy (CPU) -- see exact_top_k_chunked's docstring. This is the same
"exact fp32 inner product" DenseSearch's own refine step recomputes per
candidate, just run over EVERY row instead of only faiss's top-refine_depth
candidates, so it is a legitimate independent check of whether the
approximate index (ivfpq/ivfpq-small) is even putting the true top-k into
that candidate set in the first place.

Gate: recall@10 >= 0.95 at the requested (nprobe, refine_depth). Below that,
this script automatically retries ONCE at the plan's own documented
escalation values (nprobe=256, refine_depth=500) before giving up -- the
LAST attempt's numbers (passing or not) are what get recorded, so a human
reading the manifest always sees the final state the script actually left
the corpus in, not just its first guess.

Usage:
    python scripts/ICLR2027submission/index_recall_gate.py --corpus pubmed --parquet-path PATH
    python scripts/ICLR2027submission/index_recall_gate.py --corpus statpearls --skip-parquet
    python scripts/ICLR2027submission/index_recall_gate.py --corpus pubmed --parquet-path PATH --nprobe 256 --refine-depth 500
"""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

# parents[2], not [1] as in scripts/: this copy sits one directory deeper
# (scripts/ICLR2027submission/), so the repo root is two levels up. The
# bootstrap is otherwise unchanged -- every script here runs from the repo
# root exactly like the original it was copied from.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from medical_search.local_corpus import resolve_root
from medical_search.local_corpus.dense import DenseSearch
from medical_search.local_corpus.manifest import read_manifest, write_manifest
from medical_search.local_corpus.store import CorpusStore

# The evaluation profiles parquet lives outside this repository, so there is
# deliberately NO default path: --parquet-path is REQUIRED unless --skip-parquet
# is passed (see README.md, 'Arguments with no default').
PARQUET_COLUMNS = ["diagnosis", "orpha_name"]

N_PARQUET_QUERIES = 500
N_TITLE_QUERIES = 500
DEFAULT_K = 10
DEFAULT_CHUNK_ROWS = 200_000  # see exact_top_k_chunked's docstring for the RAM math
RECALL_GATE_THRESHOLD = 0.95
ESCALATED_NPROBE = 256
ESCALATED_REFINE_DEPTH = 500


# ---------------------------------------------------------------------------
# Pure logic -- no I/O, no faiss, no torch. Unit tested directly in
# test_local_dense.py.
# ---------------------------------------------------------------------------


def sorted_unique_union(df, columns: list, limit: int) -> list:
    """First `limit` unique, sorted (ascending) values across the union of
    `columns` in `df` -- blank/whitespace-only/NaN cells excluded. Pure
    pandas transform, no I/O: the real parquet read lives in
    load_parquet_queries so this stays testable with a tiny synthetic
    DataFrame."""
    import pandas as pd

    values = pd.concat([df[c] for c in columns], ignore_index=True).dropna()
    values = values.astype(str)
    values = values[values.str.strip() != ""]
    return sorted(set(values))[:limit]


def strided_row_ids(n: int, count: int) -> list:
    """`count` evenly-strided global row ids across [0, n): row `i * n //
    count` for i in range(count) -- the `store.get([i * len(store) // 500])`
    sampling this gate specifies, factored so it's testable without a real
    CorpusStore."""
    return [i * n // count for i in range(count)]


def recall_at_k(predicted_ids, ground_truth_ids, k: int) -> float:
    """Mean, over queries, of |predicted ∩ ground_truth| / |real ground
    truth ids| -- standard recall@k against an exact ground truth.
    `predicted_ids`/`ground_truth_ids` are one sequence of up-to-k global
    row ids per query; -1 padding (fewer real candidates than k -- routine
    for a corpus smaller than k) is excluded from both sides before
    intersecting, and the per-query denominator is the count of REAL
    ground-truth ids, so a query against a corpus with < k documents isn't
    unfairly penalized for the impossible-to-fill fraction. A query with
    zero real ground-truth ids (k=0, or a literally empty corpus) is
    excluded from the mean entirely rather than treated as 0/0.
    """
    per_query = []
    for predicted, truth in zip(predicted_ids, ground_truth_ids):
        predicted_set = {int(i) for i in predicted if i != -1}
        truth_set = {int(i) for i in truth if i != -1}
        if not truth_set:
            continue
        per_query.append(len(predicted_set & truth_set) / len(truth_set))
    return sum(per_query) / len(per_query) if per_query else 0.0


def exact_top_k_chunked_numpy(query_vecs, memmap, k: int, chunk_rows: int = DEFAULT_CHUNK_ROWS):
    """(n_queries, k) int64 array of GLOBAL row ids -- exact top-k inner
    product of every query against every row of `memmap` (n, dim; on-disk
    fp16), ties broken by ascending row id (same rule as DenseSearch.search,
    so recall@k compares like-for-like). Processes the corpus in
    chunk_rows-row slices (chunk_rows=200_000 * 768 * 4B fp32 ~= 614 MB per
    chunk) so the full corpus is never materialized as one fp32 array
    regardless of corpus size -- only a (n_queries, k) "best so far"
    accumulator persists across chunks.

    Per chunk: compute (n_queries, chunk_rows) scores, concatenate with the
    running best (n_queries, k_so_far) along the row axis, then re-select
    the top-k of that combined (k_so_far + chunk_rows) pool per query via
    np.lexsort (primary key -score i.e. descending score, secondary key
    row id i.e. ascending -- lexsort's LAST key is primary) along the row
    axis. Correctness across chunk boundaries (not just within one chunk)
    is what test_matches_naive_full_computation_across_chunk_boundaries
    checks, deliberately with a chunk_rows that does not evenly divide the
    corpus size.
    """
    n_queries = query_vecs.shape[0]
    n = memmap.shape[0]
    best_scores = np.zeros((n_queries, 0), dtype=np.float32)
    best_ids = np.zeros((n_queries, 0), dtype=np.int64)

    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        chunk = np.asarray(memmap[start:end], dtype=np.float32)  # (rows, dim)
        chunk_scores = query_vecs @ chunk.T  # (n_queries, rows)
        chunk_ids = np.broadcast_to(np.arange(start, end, dtype=np.int64), (n_queries, end - start))

        combined_scores = np.concatenate([best_scores, chunk_scores], axis=1)
        combined_ids = np.concatenate([best_ids, chunk_ids], axis=1)

        kk = min(k, combined_scores.shape[1])
        order = np.lexsort((combined_ids, -combined_scores), axis=-1)[:, :kk]
        best_scores = np.take_along_axis(combined_scores, order, axis=1)
        best_ids = np.take_along_axis(combined_ids, order, axis=1)

    return best_ids


def exact_top_k_chunked_torch(query_vecs, memmap, k: int, chunk_rows: int = DEFAULT_CHUNK_ROWS, device=None):
    """Same contract/chunking as exact_top_k_chunked_numpy (see that
    docstring), computed with torch tensors -- GPU when available -- for
    speed at real corpus scale (the plan's own "~30 min CPU" estimate is
    the numpy path; this is the "torch if available" half of that same
    line). One accepted simplification vs the numpy path: torch.topk's tie
    -break is implementation-defined rather than the numpy path's explicit
    ascending-row-id rule. This only matters for LITERAL floating-point
    score ties, which real, independently-computed 768-d embeddings
    essentially never produce (measure-zero for continuous dot products) --
    ExactTopKChunkedTorchAgreesWithNumpyTests confirms the two paths agree
    on synthetic random data.
    """
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    q = torch.as_tensor(np.asarray(query_vecs, dtype=np.float32), device=device)
    n_queries = q.shape[0]
    n = memmap.shape[0]
    best_scores = torch.zeros((n_queries, 0), dtype=torch.float32, device=device)
    best_ids = torch.zeros((n_queries, 0), dtype=torch.int64, device=device)

    with torch.no_grad():
        for start in range(0, n, chunk_rows):
            end = min(start + chunk_rows, n)
            chunk = torch.as_tensor(np.asarray(memmap[start:end], dtype=np.float32), device=device)
            chunk_scores = q @ chunk.T  # (n_queries, rows)
            chunk_ids = torch.arange(start, end, dtype=torch.int64, device=device).expand(n_queries, end - start)

            combined_scores = torch.cat([best_scores, chunk_scores], dim=1)
            combined_ids = torch.cat([best_ids, chunk_ids], dim=1)

            kk = min(k, combined_scores.shape[1])
            top_scores, top_pos = torch.topk(combined_scores, kk, dim=1, largest=True, sorted=True)
            top_ids = torch.gather(combined_ids, 1, top_pos)
            best_scores, best_ids = top_scores, top_ids

    return best_ids.cpu().numpy()


def exact_top_k_chunked(query_vecs, memmap, k: int, chunk_rows: int = DEFAULT_CHUNK_ROWS, use_torch: bool = None):
    """Dispatches to the torch path when torch is importable (and
    use_torch is not explicitly False), else numpy."""
    if use_torch is None:
        try:
            import torch  # noqa: F401

            use_torch = True
        except ImportError:
            use_torch = False
    if use_torch:
        return exact_top_k_chunked_torch(query_vecs, memmap, k, chunk_rows=chunk_rows)
    return exact_top_k_chunked_numpy(query_vecs, memmap, k, chunk_rows=chunk_rows)


def write_gate_queries(path, queries: list) -> None:
    """Atomic (tmp-file-then-os.replace, same pattern as manifest.py's
    write_manifest) write of one `{"query": ...}` JSON object per line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".gate_queries-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for query in queries:
                handle.write(json.dumps({"query": query}) + "\n")
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.remove(tmp_name)
        except OSError:
            pass
        raise


def build_gate_queries(store, skip_parquet: bool, parquet_path: Path = None) -> list:
    """500 doc titles strided evenly across `store`, plus (unless
    skip_parquet) 500 unique sorted diagnosis/orpha_name values from the
    OSCE profiles parquet -- see module docstring for the exact
    construction. `skip_parquet` produces a title-only, 500-query set with
    no parquet dependency at all, for running the gate as a smoke test on a
    corpus the parquet's diagnoses have no particular relationship to
    (e.g. statpearls/textbooks) without requiring that out-of-repo file to
    even exist.
    """
    title_ids = strided_row_ids(len(store), N_TITLE_QUERIES)
    docs = store.get(title_ids)
    titles = [doc["title"] for doc in docs]

    if skip_parquet:
        return titles

    if parquet_path is None:
        raise ValueError(
            "parquet_path is required unless skip_parquet=True -- pass "
            "--parquet-path (the evaluation profiles parquet lives outside this repo)."
        )

    import pandas as pd

    df = pd.read_parquet(parquet_path, columns=PARQUET_COLUMNS)
    parquet_queries = sorted_unique_union(df, PARQUET_COLUMNS, N_PARQUET_QUERIES)
    return parquet_queries + titles


# ---------------------------------------------------------------------------
# Real-run orchestration -- opens a CorpusStore/DenseSearch, times things,
# writes the manifest. Not unit tested (network-free but data/model-heavy,
# same posture as embeds_join_ncbi.run_join / embeds_encode_medcpt.main).
# ---------------------------------------------------------------------------


def main(
    corpus: str,
    root: Path,
    queries_out: Path = None,
    skip_parquet: bool = False,
    parquet_path: Path = None,
    nprobe: int = 128,
    refine_depth: int = 200,
    k: int = DEFAULT_K,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> dict:
    corpus_dir = Path(root) / corpus
    if not (corpus_dir / "manifest.json").exists():
        raise FileNotFoundError(f"{corpus_dir} has no manifest.json -- build the corpus first.")

    # DenseSearch itself is the thing that checks faiss_index_file is
    # recorded (raises FileNotFoundError naming index_build_faiss.py if
    # not) -- no separate check needed here before constructing it below.
    store = CorpusStore(corpus_dir)
    queries = build_gate_queries(store, skip_parquet, parquet_path)

    queries_path = Path(queries_out) if queries_out else corpus_dir / "gate_queries.jsonl"
    write_gate_queries(queries_path, queries)
    print(f"{corpus}: wrote {len(queries)} gate queries -> {queries_path}")

    # DenseSearch (built once, only for its shared QueryEncoder) supplies
    # the exact same query embeddings used for both the predicted side
    # (per-attempt, below) and the ground-truth side -- no encoder drift
    # between the two halves of the comparison.
    probe_search = DenseSearch(corpus_dir, nprobe=nprobe, refine_depth=refine_depth)
    query_vecs = np.asarray(probe_search.encoder(queries), dtype=np.float32)
    memmap = np.load(corpus_dir / "embeds_fp16.npy", mmap_mode="r")

    started = time.monotonic()
    ground_truth = exact_top_k_chunked(query_vecs, memmap, k, chunk_rows=chunk_rows)
    gt_elapsed = time.monotonic() - started
    print(f"{corpus}: exact ground truth over {len(queries)} queries x {memmap.shape[0]} rows in {gt_elapsed:.1f}s")

    attempts = [(nprobe, refine_depth)]
    if (nprobe, refine_depth) != (ESCALATED_NPROBE, ESCALATED_REFINE_DEPTH):
        attempts.append((ESCALATED_NPROBE, ESCALATED_REFINE_DEPTH))

    final = None
    for attempt_nprobe, attempt_refine_depth in attempts:
        search = probe_search if (attempt_nprobe, attempt_refine_depth) == (nprobe, refine_depth) else DenseSearch(
            corpus_dir, nprobe=attempt_nprobe, refine_depth=attempt_refine_depth, encoder=probe_search.encoder
        )

        started = time.monotonic()
        # search_vectors, not a per-query search(query, k) loop: query_vecs
        # was already computed once above (for the ground-truth pass) --
        # reusing it here means every query is encoded exactly once total,
        # not once for ground truth AND once more per predicted-side
        # attempt, and faiss's own search is issued as one batched call
        # instead of len(queries) separate ones.
        batched_results = search.search_vectors(query_vecs, k)
        predicted = []
        for results in batched_results:
            row_ids = [row for row, _ in results]
            row_ids += [-1] * (k - len(row_ids))
            predicted.append(row_ids)
        search_elapsed = time.monotonic() - started

        recall = recall_at_k(predicted, ground_truth, k)
        gate_ok = recall >= RECALL_GATE_THRESHOLD
        print(
            f"{corpus}: nprobe={attempt_nprobe} refine_depth={attempt_refine_depth} "
            f"recall@{k}={recall:.4f} ({search_elapsed:.1f}s for {len(queries)} queries) -> "
            f"{'PASS' if gate_ok else 'FAIL'} (gate >= {RECALL_GATE_THRESHOLD})"
        )
        final = {"nprobe": attempt_nprobe, "refine_depth": attempt_refine_depth, "recall": recall}
        if gate_ok:
            break

    manifest = read_manifest(corpus_dir)
    manifest["recall_gate"] = final
    write_manifest(corpus_dir, manifest)
    return manifest


def _parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--corpus", default="pubmed", help="corpus subdir name (default: pubmed)")
    parser.add_argument("--root", type=Path, default=resolve_root())
    parser.add_argument(
        "--queries-out",
        type=Path,
        default=None,
        help="override gate_queries.jsonl path (default: $ROOT/<corpus>/gate_queries.jsonl)",
    )
    parser.add_argument(
        "--skip-parquet",
        action="store_true",
        help="500 store-title queries only, no OSCE parquet dependency -- for running the gate "
        "as a smoke test on a corpus (e.g. statpearls/textbooks) the parquet's diagnoses have "
        "no particular relationship to.",
    )
    parser.add_argument(
        "--parquet-path",
        type=Path,
        default=None,
        help="evaluation profiles parquet carrying `diagnosis`/`orpha_name` columns. "
        "REQUIRED unless --skip-parquet -- there is deliberately no default path.",
    )
    parser.add_argument("--nprobe", type=int, default=128)
    parser.add_argument("--refine-depth", type=int, default=200)
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--chunk-rows", type=int, default=DEFAULT_CHUNK_ROWS)
    args = parser.parse_args()
    if not args.skip_parquet and args.parquet_path is None:
        parser.error("--parquet-path is required unless --skip-parquet is passed")
    return args


if __name__ == "__main__":
    args = _parse_args()
    main(
        args.corpus,
        args.root,
        queries_out=args.queries_out,
        skip_parquet=args.skip_parquet,
        parquet_path=args.parquet_path,
        nprobe=args.nprobe,
        refine_depth=args.refine_depth,
        k=args.k,
        chunk_rows=args.chunk_rows,
    )
