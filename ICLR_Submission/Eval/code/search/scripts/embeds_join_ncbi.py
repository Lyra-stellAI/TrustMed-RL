"""Step 7/12 (embeddings) -- NCBI precomputed MedCPT embeddings download + PMID join.

Downloads NCBI's 38 precomputed MedCPT-Article-Encoder embedding chunks (~104 GB
transferred, deleted chunk-by-chunk as they are joined) and joins them into the
pubmed corpus's embeds_fp16.npy by PMID, so the overwhelming majority of ~29M
articles never has to be re-encoded locally. Resumable per file AND per chunk.
A second mode (--verify-alignment) re-encodes a sample locally and gates the join
on mean cosine >= 0.99. Coverage below 0.75 stops the pipeline.

Example:
    python scripts/ICLR2027submission/embeds_join_ncbi.py --corpus pubmed --root ./Dataset/local_corpus
    python scripts/ICLR2027submission/embeds_join_ncbi.py --corpus pubmed --verify-alignment

Pipeline position: after step 3 (pubmed only -- the other corpora have no PMIDs to
join against). Precedes step 8, which encodes whatever this leaves uncovered.

--------------------------------------------------------------------------
Original module documentation follows, unchanged.
--------------------------------------------------------------------------
Join NCBI's precomputed MedCPT embeddings into a corpus's embeds_fp16.npy
by PMID -- so the (huge) pubmed corpus mostly avoids re-encoding ~24-30M
articles locally. NCBI's FTP mirror hosts 38 chunk files, each holding the
MedCPT-Article-Encoder embedding for ~1M pubmed articles as of NCBI's own
(older) snapshot date:
    https://ftp.ncbi.nlm.nih.gov/pub/lu/MedCPT/pubmed_embeddings/
    embeds_chunk_{0..37}.npy   (N, 768) float32, N ~= 1,000,000
    pmids_chunk_{0..37}.json   flat JSON array of int pmids, same row order

Row-order contract this join depends on (see local_corpus/store.py):
CorpusStore rows are in INGESTION order (manifest["row_order"] ==
"file_seq,line_no"), NOT sorted by pmid -- a chunk pmid's store ROW ID can
only be recovered by searching a SORTED VIEW of store.pmids() and mapping
back through the argsort indices (sorted_pmid_index/join_chunk below), never
by assuming pmid N lives at row N or that store.pmids() is itself sorted.

Resumability is two-layered, matching the two expensive things this script
does per chunk (a multi-GB download, then a join+delete):
  - download_file: per-FILE .part+os.replace+.done marker (same idiom as
    corpus_build_pubmed_baseline.download_file), so a killed download of
    ONE of a chunk's two files (embeds_chunk_i.npy vs pmids_chunk_i.json)
    resumes just that file next run.
  - is_chunk_joined/mark_chunk_joined: a separate per-CHUNK ".joined"
    marker written only after that chunk's download AND join AND delete all
    succeed. This has to be independent of the per-file .done markers above
    because a successfully-joined chunk's .npy/.json get DELETED (freeing
    ~2-3 GB) -- "the files are gone" must never be misread as "not
    downloaded yet" on a resumed run, which is exactly what re-checking
    "not is_chunk_joined()" first (before ever looking at the deleted
    files) prevents.

Two-stage CLI (both share --corpus/--root, default resolve_root()):
    python scripts/ICLR2027submission/embeds_join_ncbi.py --corpus pubmed                    # download + join, ~3-8h
    python scripts/ICLR2027submission/embeds_join_ncbi.py --corpus pubmed --verify-alignment # QC gate, no re-download
"""

import argparse
import json
import os
import re
import shutil
import sys
import urllib.request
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
from medical_search.local_corpus.dense import EMBED_DIM  # 768 -- single source of truth
from medical_search.local_corpus.manifest import read_manifest, write_manifest
from medical_search.local_corpus.store import CorpusStore

NCBI_BASE_URL = "https://ftp.ncbi.nlm.nih.gov/pub/lu/MedCPT/pubmed_embeddings/"
NCBI_README_URL = NCBI_BASE_URL + "README.txt"
NUM_CHUNKS = 38
CHUNK_DIRNAME = "_ncbi_chunks"

_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")


# --------------------------------------------------------------------------
# Pure join logic -- no network, no torch. Unit tested directly against
# synthetic arrays in test_local_dense.py (network paths below are
# script-level / real-run only).
# --------------------------------------------------------------------------


def sorted_pmid_index(store_pmids):
    """(store_pmids_sorted, sort_idx) for join_chunk's searchsorted join --
    computed ONCE per corpus by the caller (main(), below), never
    recomputed per chunk: that's the whole point of pre-sorting, and
    join_chunk's docstring's performance claim depends on the caller not
    re-doing this 38 times.

    kind="stable" so join_chunk's single-match decision (see its docstring)
    resolves duplicate pmids deterministically to the LOWEST original row
    id, not quicksort's unspecified tie order.
    """
    store_pmids = np.asarray(store_pmids, dtype=np.int64)
    sort_idx = np.argsort(store_pmids, kind="stable")
    return store_pmids[sort_idx], sort_idx


def join_chunk(chunk_pmids, chunk_vecs, store_pmids_sorted, sort_idx, memmap, has_vec) -> int:
    """Join one NCBI embedding chunk into `memmap`/`has_vec` by PMID.
    Returns the number of `chunk_pmids` entries that found a store row (the
    caller's running per-chunk coverage count).

    Single-match semantics: if `store_pmids_sorted` contains more than one
    row sharing the same real pmid (should never happen for pubmed --
    corpus_build_pubmed_baseline's baseline+updatefiles merge keeps only
    the LAST occurrence of each pmid, see that script's module docstring),
    `np.searchsorted(..., side="left")` returns exactly ONE matching
    position -- the leftmost/lowest-row-id one (see sorted_pmid_index's
    stable argsort) -- so exactly one of the duplicate rows gets the NCBI
    vector and the rest stay `has_vec=False`, falling back to local
    encoding (embeds_encode_medcpt.py) rather than silently sharing a
    vector that may not match their own title/content. Chosen over
    "write every matching row" because it matches this module's actual
    join (plain searchsorted) with no
    extra per-pmid branching on a path real corpora don't exercise.

    `chunk_pmids[i] == -1` is always skipped even if -1 also appears in
    `store_pmids_sorted` (rows with no real pmid, e.g. StatPearls's "NBK.."
    ids parsed by store.py's _parse_pmid) -- -1 means "unknown", never
    "these two unrelated documents are the same article".
    """
    chunk_pmids = np.asarray(chunk_pmids, dtype=np.int64)
    n_sorted = len(store_pmids_sorted)

    positions = np.searchsorted(store_pmids_sorted, chunk_pmids, side="left")
    in_bounds = positions < n_sorted
    safe_positions = np.where(in_bounds, positions, 0)
    matched = in_bounds & (store_pmids_sorted[safe_positions] == chunk_pmids) & (chunk_pmids != -1)

    if not matched.any():
        return 0

    rows = sort_idx[positions[matched]]
    memmap[rows] = np.asarray(chunk_vecs)[matched].astype(np.float16)
    has_vec[rows] = True
    return int(matched.sum())


def mean_row_cosine(a, b) -> float:
    """Mean cosine similarity between corresponding rows of `a` and `b`
    ((k, d) each). This is the --verify-alignment gate's QC metric ONLY --
    the join itself, and every downstream retrieval score in local_corpus,
    uses MedCPT's raw un-normalized inner product (see local_corpus/dense.py's
    module docstring). Cosine belongs here and nowhere else: the
    gate is asking "are these two independently-produced vectors basically
    the same embedding" (scale-invariant, robust to harmless magnitude
    drift from e.g. a different torch/transformers version), not "what
    would this query score against this article".
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a_norm = a / np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = b / np.linalg.norm(b, axis=1, keepdims=True)
    return float(np.sum(a_norm * b_norm, axis=1).mean())


def parse_dump_date(readme_text: str) -> str:
    """Best-effort YYYY-MM-DD extraction from NCBI's MedCPT embeddings
    README (exact format deliberately not assumed -- NCBI publishes no
    schema for it and it has changed shape before).
    Falls back to "unknown" rather than raising: the dump date is
    provenance metadata recorded in the manifest, not something an
    hours-long download+join job should abort over."""
    match = _DATE_RE.search(readme_text)
    return match.group(1) if match else "unknown"


def _joined_marker_path(dl_dir: Path, chunk_index: int) -> Path:
    return Path(dl_dir) / f"chunk_{chunk_index}.joined"


def is_chunk_joined(dl_dir: Path, chunk_index: int) -> bool:
    return _joined_marker_path(dl_dir, chunk_index).exists()


def mark_chunk_joined(dl_dir: Path, chunk_index: int) -> None:
    dl_dir = Path(dl_dir)
    dl_dir.mkdir(parents=True, exist_ok=True)
    _joined_marker_path(dl_dir, chunk_index).write_text("ok", encoding="utf-8")


# --------------------------------------------------------------------------
# Network / real-run only below -- not unit tested (see module docstring).
# --------------------------------------------------------------------------


def _fetch_text(url: str, timeout: float = 60.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="replace")


def download_file(url: str, dest: Path, *, timeout: float = 120.0) -> bool:
    """Resumable single-file download: url -> dest. Same .part+os.replace+
    .done idiom as corpus_build_pubmed_baseline.download_file, minus md5
    verification: NCBI's MedCPT embeddings FTP directory does not publish
    per-file .md5 sidecars the way pubmed/baseline does. Chunk correctness
    is instead checked once, in bulk, by the --verify-alignment cosine gate
    after the whole join finishes. Returns True iff a download happened."""
    dest = Path(dest)
    done_marker = dest.with_name(dest.name + ".done")
    if done_marker.exists() and dest.exists():
        return False

    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_name(dest.name + ".part")

    with urllib.request.urlopen(url, timeout=timeout) as response, open(part_path, "wb") as out:
        shutil.copyfileobj(response, out)

    os.replace(part_path, dest)
    done_marker.write_text("ok", encoding="utf-8")
    return True


def _release_and_delete(path: Path) -> None:
    """Best-effort delete of a downloaded chunk file. On Windows, a numpy
    mmap'd array's underlying file handle is not guaranteed to be released
    by del/gc.collect() (same deviation as CorpusStore/Bm25Search -- see
    store.py's module docstring: "Windows CANNOT release ... mmap handles
    ... WinError 32 on delete while a handle is live"). Rather than crash an
    hours-long join over a multi-GB file the OS reclaims on process exit
    anyway, this retries once after an explicit gc.collect() and otherwise
    logs and moves on -- the next run's is_chunk_joined() check is keyed off
    the .joined marker (written only after a successful delete), never off
    whether these files still happen to exist, so a leftover file here
    costs disk space, not correctness.

    CALLERS holding a numpy mmap over `path` (i.e. the npy_path/chunk_vecs
    case, not the plain-closed-file json_path case) MUST `del` their own
    last reference to it *before* calling this -- CPython refcounts are
    per-scope, so this function cannot release a reference the caller still
    holds no matter how many times it calls gc.collect() itself."""
    import gc

    gc.collect()
    try:
        path.unlink(missing_ok=True)
        return
    except (OSError, PermissionError):
        pass
    gc.collect()
    try:
        path.unlink(missing_ok=True)
    except (OSError, PermissionError) as error:
        print(f"WARNING: could not delete {path} (Windows mmap hold?): {error}")


def _chunk_urls(chunk_index: int):
    return (
        f"{NCBI_BASE_URL}embeds_chunk_{chunk_index}.npy",
        f"{NCBI_BASE_URL}pmids_chunk_{chunk_index}.json",
    )


def _open_or_create_targets(corpus_dir: Path, n: int):
    embeds_path = corpus_dir / "embeds_fp16.npy"
    has_vec_path = corpus_dir / "has_vec.npy"

    if embeds_path.exists():
        memmap = np.lib.format.open_memmap(embeds_path, mode="r+")
        if memmap.shape != (n, EMBED_DIM):
            raise ValueError(
                f"{embeds_path} shape {memmap.shape} != expected ({n}, {EMBED_DIM}) -- "
                "corpus grew/shrank since this file was created; investigate before joining."
            )
        if memmap.dtype != np.float16:
            # A wrong-dtype pre-existing file (e.g. hand-created, or from a
            # future format change) would silently poison the fp16 memmap
            # contract index_build_faiss.py depends on -- fail loudly at
            # reopen time instead of writing float16-cast values into an
            # array some other dtype expects to own.
            raise ValueError(
                f"{embeds_path} dtype {memmap.dtype} != expected float16 -- investigate before joining."
            )
    else:
        memmap = np.lib.format.open_memmap(
            embeds_path, mode="w+", dtype=np.float16, shape=(n, EMBED_DIM)
        )

    if has_vec_path.exists():
        has_vec = np.lib.format.open_memmap(has_vec_path, mode="r+")
        if has_vec.dtype != np.bool_:
            raise ValueError(
                f"{has_vec_path} dtype {has_vec.dtype} != expected bool -- investigate before joining."
            )
    else:
        has_vec = np.lib.format.open_memmap(has_vec_path, mode="w+", dtype=np.bool_, shape=(n,))
        has_vec[:] = False

    return memmap, has_vec, embeds_path, has_vec_path


def run_join(corpus_dir: Path, num_chunks: int, dump_date: str) -> dict:
    store = CorpusStore(corpus_dir)
    n = len(store)
    store_pmids_sorted, sort_idx = sorted_pmid_index(store.pmids())

    memmap, has_vec, _embeds_path, _has_vec_path = _open_or_create_targets(corpus_dir, n)

    dl_dir = corpus_dir / CHUNK_DIRNAME
    dl_dir.mkdir(parents=True, exist_ok=True)

    if dump_date is None:
        try:
            dump_date = parse_dump_date(_fetch_text(NCBI_README_URL))
        except Exception as error:  # noqa: BLE001 -- provenance metadata, must not abort the join
            print(f"WARNING: could not fetch/parse NCBI README for dump date: {error}")
            dump_date = "unknown"

    for chunk_index in range(num_chunks):
        if is_chunk_joined(dl_dir, chunk_index):
            print(f"chunk {chunk_index}/{num_chunks - 1}: already joined, skip")
            continue

        npy_url, json_url = _chunk_urls(chunk_index)
        npy_path = dl_dir / f"embeds_chunk_{chunk_index}.npy"
        json_path = dl_dir / f"pmids_chunk_{chunk_index}.json"
        download_file(npy_url, npy_path)
        download_file(json_url, json_path)

        chunk_vecs = np.load(npy_path, mmap_mode="r")
        with open(json_path, "r", encoding="utf-8") as handle:
            chunk_pmids = [int(x) for x in json.load(handle)]

        matched = join_chunk(chunk_pmids, chunk_vecs, store_pmids_sorted, sort_idx, memmap, has_vec)
        print(
            f"chunk {chunk_index}/{num_chunks - 1}: {matched}/{len(chunk_pmids)} pmids matched, "
            f"running coverage={has_vec.mean():.4f}"
        )

        # Force this chunk's writes to disk BEFORE mark_chunk_joined() below
        # claims it done -- a hard crash between an unflushed write and the
        # marker would otherwise let a resumed run skip re-joining a chunk
        # whose vectors never actually made it to disk.
        memmap.flush()
        has_vec.flush()

        del chunk_vecs  # drop our only reference before deleting -- see _release_and_delete's docstring
        _release_and_delete(json_path)
        _release_and_delete(npy_path)
        for path in (npy_path, json_path):
            path.with_name(path.name + ".done").unlink(missing_ok=True)
        mark_chunk_joined(dl_dir, chunk_index)

    coverage = float(has_vec.mean())
    print(f"coverage = {coverage:.4f}")

    manifest = read_manifest(corpus_dir)
    manifest["ncbi_vec_coverage"] = coverage
    manifest["ncbi_dump_date"] = dump_date
    write_manifest(corpus_dir, manifest)

    if coverage < 0.75:
        raise SystemExit(
            f"STOP: coverage {coverage:.4f} < 0.75 -- investigate the join before encoding anything."
        )
    return manifest


def run_alignment_gate(corpus_dir: Path, sample_size: int, seed: int, device: str) -> dict:
    from medical_search.local_corpus.dense import ArticleEncoder  # lazy: torch

    store = CorpusStore(corpus_dir)
    embeds_path = corpus_dir / "embeds_fp16.npy"
    has_vec_path = corpus_dir / "has_vec.npy"
    if not embeds_path.exists() or not has_vec_path.exists():
        raise FileNotFoundError(
            f"{corpus_dir} has no embeds_fp16.npy/has_vec.npy yet -- run the join "
            "(without --verify-alignment) first."
        )

    memmap = np.lib.format.open_memmap(embeds_path, mode="r")
    has_vec = np.load(has_vec_path, mmap_mode="r")
    candidate_rows = np.flatnonzero(has_vec)
    if len(candidate_rows) == 0:
        raise SystemExit(f"STOP: has_vec.npy has zero True rows in {corpus_dir} -- nothing to verify.")

    rng = np.random.default_rng(seed)
    size = min(sample_size, len(candidate_rows))
    sample = np.sort(rng.choice(candidate_rows, size=size, replace=False))

    docs = store.get(sample.tolist())
    pairs = [(doc["title"], doc["content"]) for doc in docs]
    encoder = ArticleEncoder(device=device)
    fresh = encoder(pairs)
    stored = np.asarray(memmap[sample], dtype=np.float32)

    cosine = mean_row_cosine(fresh, stored)
    print(f"alignment gate: mean cosine over {size} rows = {cosine:.4f}")

    manifest = read_manifest(corpus_dir)
    manifest["join_alignment_cosine"] = cosine
    write_manifest(corpus_dir, manifest)

    if cosine < 0.99:
        raise SystemExit(
            f"STOP: alignment cosine {cosine:.4f} < 0.99 -- join misaligned or NCBI encoder changed."
        )
    return manifest


def main(
    corpus: str,
    root: Path,
    verify_alignment: bool = False,
    dump_date: str = None,
    num_chunks: int = NUM_CHUNKS,
    sample_size: int = 32,
    seed: int = 0,
    device: str = None,
) -> dict:
    corpus_dir = Path(root) / corpus
    if not (corpus_dir / "manifest.json").exists():
        raise FileNotFoundError(
            f"{corpus_dir} has no manifest.json -- build the corpus itself "
            f"(CorpusStore.build via its own script) before joining embeddings."
        )

    if verify_alignment:
        return run_alignment_gate(corpus_dir, sample_size, seed, device)
    return run_join(corpus_dir, num_chunks, dump_date)


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, help="corpus subdir name, e.g. 'pubmed'")
    parser.add_argument("--root", type=Path, default=resolve_root())
    parser.add_argument(
        "--verify-alignment",
        action="store_true",
        help="run the QC gate instead of the join: re-encode a sample of has_vec rows "
        "and compare cosine similarity against the joined NCBI vectors (no re-download)",
    )
    parser.add_argument(
        "--dump-date",
        default=None,
        help="override manifest['ncbi_dump_date'] instead of fetching+parsing NCBI's README "
        "(also lets offline/test runs skip the network fetch entirely)",
    )
    parser.add_argument("--sample-size", type=int, default=32, help="--verify-alignment sample size")
    parser.add_argument("--seed", type=int, default=0, help="--verify-alignment sample RNG seed")
    parser.add_argument("--device", default=None, help="--verify-alignment ArticleEncoder device")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(
        args.corpus,
        args.root,
        verify_alignment=args.verify_alignment,
        dump_date=args.dump_date,
        sample_size=args.sample_size,
        seed=args.seed,
        device=args.device,
    )
