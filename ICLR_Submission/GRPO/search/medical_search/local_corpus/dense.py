"""MedCPT dense encoders (Task 4) + FAISS index/search (Task 5).

QueryEncoder/ArticleEncoder wrap ``ncbi/MedCPT-Query-Encoder`` and
``ncbi/MedCPT-Article-Encoder``. Both models were trained so a query and an
article are compared by *raw inner product* on their CLS vectors -- NOT
cosine similarity -- so __call__ never L2-normalizes here, and nothing
downstream (the NCBI embedding join, the FAISS index below) does either
(research doc §4, docs/research/2026-08-14-local-medical-search-corpus.md).

Import discipline matches medical_search/rerank_medcpt.py (the existing
MedCPT cross-encoder wrapper this package already ships): torch/transformers
are imported inside __init__, never at module scope, so importing this
module -- e.g. `from medical_search.local_corpus.dense import ...` from a
test that only touches join logic -- never forces a torch import. Each
encoder instance also serializes its own forward passes behind a
threading.Lock, same rationale as rerank_medcpt.medcpt_scorer's module
docstring: cheap insurance against concurrent callers (DenseSearch below is
called from GiGPO rollout workers the same way rerank_medcpt's scorer is
called from concurrent case workers today), and forward passes here are fast
enough (batched, GPU) that serializing them costs nothing that matters.

FAISS half (build_faiss/DenseSearch): faiss/numpy are ALSO lazy-imported,
same rule, same reason -- only the functions/methods that actually touch
them import them, at call time, never at module scope. PRESETS/EMBED_DIM/
SMALL_CORPUS_ROW_THRESHOLD are plain stdlib values, so importing just those
(e.g. a CLI's argparse `choices=`) never forces numpy/faiss in either.

Every id in this half is a GLOBAL row id: build_faiss adds rows to faiss in
ascending 0..n-1 order via plain `.add()` (never `.add_with_ids()`), which is
what makes faiss's own internal id space identical to CorpusStore's/BM25's/
the embeddings memmap's row-id address space everywhere else in
local_corpus -- asserted in build_faiss, not just assumed.

Determinism: DenseSearch never touches faiss's GPU API -- only
build_faiss's optional train_gpu path (training only, never search) does,
and even that clones the trained index back to CPU before add()/write.
GPU FAISS search is non-deterministic run-to-run; this plan requires
identical (query, k) to produce byte-identical results, so search stays
CPU-only, always (research doc's Requirements section).
"""

import contextlib
import os
import threading
from pathlib import Path

EMBED_DIM = 768

# faiss.index_factory strings, keyed by the name callers pass as `preset` to
# build_faiss (also recorded in manifest.json's "faiss_preset"). "ivfpq"/
# "ivfpq-small" both start with OPQ64 -- a *learned orthonormal rotation*,
# which preserves inner products exactly, so pairing it with
# faiss.METRIC_INNER_PRODUCT stays mathematically correct straight through
# that stage -- feeding an inverted-file PQ index; "ivfpq-small" is the same
# scheme at 1/4 the coarse-quantizer cluster count, for corpora too small
# for IVF65536 to make sense but still >= SMALL_CORPUS_ROW_THRESHOLD.
# "flat" is exhaustive brute force (no training, no approximation) --
# forced automatically for small corpora, see _effective_preset.
PRESETS = {
    "ivfpq": "OPQ64,IVF65536,PQ64",
    "ivfpq-small": "OPQ64,IVF16384,PQ64",
    "flat": "Flat",
}

# Corpora with fewer rows than this force preset="flat" in build_faiss
# regardless of what was requested -- see _effective_preset's docstring.
SMALL_CORPUS_ROW_THRESHOLD = 2_000_000

# Row-slice size for build_faiss's index.add() calls -- keeps peak RAM for
# the fp32-cast working slice bounded (1_000_000 * 768 * 4B ~= 3.1GB)
# regardless of total corpus size.
ADD_SLICE_ROWS = 1_000_000


class QueryEncoder:
    """ncbi/MedCPT-Query-Encoder, CLS pooling, max_length=64.

    ``model(**enc).last_hidden_state[:, 0, :]`` -- the CLS token's final
    hidden state -- IS the query embedding MedCPT was trained to produce;
    no pooling layer, no normalization.
    """

    MODEL_ID = "ncbi/MedCPT-Query-Encoder"
    MAX_LENGTH = 64

    def __init__(self, device: str = None, batch_size: int = 64):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_ID)
        self.model = AutoModel.from_pretrained(self.MODEL_ID)
        self.model.to(self.device)
        self.model.eval()
        self._lock = threading.Lock()

    def __call__(self, queries: list) -> "np.ndarray":
        """(len(queries), 768) float32 CLS embeddings, un-normalized."""
        import numpy as np
        import torch

        if not queries:
            return np.zeros((0, EMBED_DIM), dtype=np.float32)

        chunks = []
        with self._lock, torch.no_grad():
            for start in range(0, len(queries), self.batch_size):
                batch = queries[start : start + self.batch_size]
                encoded = self.tokenizer(
                    batch,
                    truncation=True,
                    padding=True,
                    max_length=self.MAX_LENGTH,
                    return_tensors="pt",
                ).to(self.device)
                cls = self.model(**encoded).last_hidden_state[:, 0, :]
                chunks.append(cls.float().cpu().numpy())
        return np.concatenate(chunks, axis=0)


class ArticleEncoder:
    """ncbi/MedCPT-Article-Encoder over [title, content] pairs, max_length=512.

    MedCPT's own usage example tokenizes a batch of ``[title, abstract]``
    pairs by passing them straight as the tokenizer's ``text=`` argument
    (HF's batch_encode_plus accepts a list where each element is itself a
    2-sequence pair, encoding title/abstract as sequence-A/sequence-B with
    a [SEP] between them -- this is NOT the pretokenized-input special case,
    just ordinary pair batching); the tokenizer call below mirrors that.

    ``fp16``: wraps the forward pass in ``torch.autocast`` on CUDA for
    throughput (off by default -- opt in via embeds_encode_medcpt.py's
    ``--fp16``). This only affects INTERNAL compute precision; __call__
    still returns float32 (autocast, unlike half()'ing the model, doesn't
    change parameter/output dtypes on its own -- the framework casts back
    at the autocast-region boundary), so the extra precision loss on top of
    what callers already accept by storing float16 in embeds_fp16.npy is
    negligible.
    """

    MODEL_ID = "ncbi/MedCPT-Article-Encoder"
    MAX_LENGTH = 512

    def __init__(self, device: str = None, batch_size: int = 128, fp16: bool = False):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.fp16 = fp16
        self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_ID)
        self.model = AutoModel.from_pretrained(self.MODEL_ID)
        self.model.to(self.device)
        self.model.eval()
        self._lock = threading.Lock()

    def __call__(self, pairs: list) -> "np.ndarray":
        """(len(pairs), 768) float32 CLS embeddings, un-normalized."""
        import numpy as np
        import torch

        if not pairs:
            return np.zeros((0, EMBED_DIM), dtype=np.float32)

        use_autocast = self.fp16 and self.device.startswith("cuda")

        chunks = []
        with self._lock, torch.no_grad():
            for start in range(0, len(pairs), self.batch_size):
                batch = [[title, content] for title, content in pairs[start : start + self.batch_size]]
                encoded = self.tokenizer(
                    batch,
                    truncation=True,
                    padding=True,
                    max_length=self.MAX_LENGTH,
                    return_tensors="pt",
                ).to(self.device)
                autocast_ctx = (
                    torch.autocast(device_type="cuda", dtype=torch.float16)
                    if use_autocast
                    else contextlib.nullcontext()
                )
                with autocast_ctx:
                    cls = self.model(**encoded).last_hidden_state[:, 0, :]
                chunks.append(cls.float().cpu().numpy())
        return np.concatenate(chunks, axis=0)


# ------------------------------------------------------------------------
# FAISS index build -- pure-ish helpers first, torch-free, numpy/faiss
# lazy-imported inside build_faiss itself (see module docstring).
# ------------------------------------------------------------------------


def _effective_preset(preset: str, n: int, min_rows_for_ivf: int = SMALL_CORPUS_ROW_THRESHOLD) -> str:
    """`preset`, unless the corpus has fewer than `min_rows_for_ivf` rows,
    in which case "flat" is forced regardless of what was requested.
    Building/training a 65536- or 16384-cluster IVF-PQ index needs far more
    training points than that to produce meaningful clusters (faiss itself
    warns when training points are anywhere near cluster-count-scale --
    see _train_sample_idx's callers), and a small corpus gains nothing from
    the approximation anyway: an exhaustive Flat scan over well under 2M
    768-d vectors is already fast.

    `min_rows_for_ivf` defaults to SMALL_CORPUS_ROW_THRESHOLD (real callers
    never need to pass it); it's a real build_faiss parameter, not just a
    test seam, so a caller CAN legitimately lower it -- e.g. a smaller,
    custom IVF cluster count (see build_faiss's `factory_override`) may be
    reasonable well under the PRESETS-scale threshold. Tests use
    min_rows_for_ivf=0 specifically to exercise the real ivfpq training/
    search code path at small scale without ever needing PRESETS' own
    65536-/16384-cluster strings to actually train (see
    IvfPqSmallScaleRealTrainingTests).
    """
    if n < min_rows_for_ivf and preset != "flat":
        return "flat"
    return preset


def _train_sample_idx(n: int, sample_size: int, seed: int):
    """Deterministic, evenly-strided sample of `sample_size` row indices
    out of range(n) (or every row, if sample_size >= n) for IVF/PQ
    training -- reproducible for a given (n, sample_size, seed).

    The STRIDE itself (n / sample_size) is fixed by the requested sample
    size, spacing samples evenly across the WHOLE corpus rather than
    clustering them at the front (IVF/PQ training wants a representative
    spread of the real distribution, not just however documents 0..k
    happen to be ordered). `seed` picks WHICH of the many possible phase
    offsets of that evenly-spaced grid is used, so a re-run with the same
    seed always trains on the exact same rows, but a different seed can
    still probe a different phase of the same grid.
    """
    import numpy as np

    if sample_size >= n:
        return np.arange(n, dtype=np.int64)
    stride = n / sample_size
    rng = np.random.default_rng(seed)
    offset = rng.uniform(0, stride)
    idx = (offset + np.arange(sample_size) * stride).astype(np.int64)
    return np.clip(idx, 0, n - 1)


def build_faiss(
    corpus_dir: Path,
    preset: str = "ivfpq",
    train_sample: int = 2_500_000,
    seed: int = 0,
    allow_partial: bool = False,
    train_gpu: bool = False,
    min_rows_for_ivf: int = SMALL_CORPUS_ROW_THRESHOLD,
    factory_override: str = None,
    add_gpu: bool = False,
) -> None:
    """Build a FAISS index over corpus_dir/embeds_fp16.npy and write it to
    corpus_dir/faiss_<effective preset>.index (tmp-file-then-os.replace,
    same atomicity pattern as manifest.py's write_manifest -- see that
    module's docstring: a process killed mid-write must never leave
    DenseSearch reading a half-written index file).

    Metric is ALWAYS faiss.METRIC_INNER_PRODUCT (raw inner product, matching
    how MedCPT's encoders were trained -- see this module's top docstring).
    `preset` selects the faiss index_factory string from PRESETS; corpora
    under `min_rows_for_ivf` rows (default SMALL_CORPUS_ROW_THRESHOLD) force
    preset="flat" regardless of what was requested (see _effective_preset)
    -- the WRITTEN filename and manifest["faiss_preset"] reflect this
    EFFECTIVE preset, never the originally requested one
    (manifest["faiss_requested_preset"] keeps that for provenance), so a
    caller never mistakes a plain Flat index on disk for the IVF-PQ one it
    asked for.

    `factory_override`, when given, is the LITERAL faiss index_factory
    string actually built (bypassing PRESETS[effective_preset] entirely,
    though effective_preset itself -- and therefore the written filename
    and manifest["faiss_preset"] -- is still computed and used normally).
    It began as a test seam and is now ALSO an operational escape hatch,
    exposed as `index_build_faiss.py --factory-override`: the shipped
    29M-row pubmed index was built with the literal "IVF65536,PQ64"
    because PRESETS["ivfpq"]'s leading OPQ64 stage trains single-threaded
    on CPU and stalled for hours -- the proven recipe for any >=2M-row
    corpus. As a test seam, PRESETS' real "OPQ64,IVF65536,PQ64"/
    "OPQ64,IVF16384,PQ64" strings need far more training data than belongs
    in a fast test, so IvfPqSmallScaleRealTrainingTests pairs this with
    min_rows_for_ivf=0 and a tiny factory (e.g. "OPQ8,IVF16,PQ8") that can
    actually train on a few thousand synthetic rows, exercising the real
    IndexPreTransform+IndexIVF construction/training/nprobe/search code
    path with no monkeypatching and PRESETS itself left frozen.

    "flat" needs no training (index.is_trained is already True right out of
    index_factory). "ivfpq"/"ivfpq-small" train on a seeded, evenly-strided
    sample of up to `train_sample` rows (_train_sample_idx) gathered from
    the fp16 memmap and cast to fp32 -- OPQ is a learned orthonormal
    rotation, so the inner product between two vectors both passed through
    it is IDENTICAL to their pre-rotation inner product; METRIC_INNER_
    PRODUCT stays correct straight through the OPQ64 stage rather than
    needing separate handling for it. `train_gpu=True` (wired from the
    script's --train-gpu) clones the untrained index to GPU for JUST the
    train() call when faiss has GPU support compiled in and a GPU is
    visible, then clones the trained result back to CPU before add()/write;
    when GPU support isn't available (faiss-cpu, this repo's pinned
    package) it prints a warning and trains on CPU instead of raising --
    FAISS SEARCH must always run on CPU regardless (GPU FAISS search is
    non-deterministic across runs -- see module docstring), so training is
    the ONLY step GPU cloning ever touches.

    Rows are added in ADD_SLICE_ROWS-row slices, in ascending row-id order,
    covering the WHOLE corpus 0..n-1 exactly once each via plain `.add()`
    (never `.add_with_ids()`) -- this is what makes faiss's own internal ids
    identical to this package's global row ids everywhere else (CorpusStore,
    BM25, the embeddings memmap itself); asserted via `index.ntotal == n`
    below rather than trusted silently.

    REFUSES to run when corpus_dir/has_vec.npy exists and its mean is < 1.0
    (some rows have no embedding yet -- their all-zero vectors would sort
    into the index as real "content" and could never be legitimately
    retrieved, silently making those rows unfindable by dense search --
    exactly the post-2023 pubmed records the 2026-07-30 requirement exists
    for) unless allow_partial=True.
    """
    import numpy as np
    import faiss

    from .manifest import read_manifest, write_manifest

    corpus_dir = Path(corpus_dir)
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r} -- choose one of {sorted(PRESETS)}")

    has_vec_path = corpus_dir / "has_vec.npy"
    if has_vec_path.exists():
        has_vec = np.load(has_vec_path, mmap_mode="r")
        coverage = float(np.asarray(has_vec).mean())
        if coverage < 1.0 and not allow_partial:
            raise RuntimeError(
                f"{corpus_dir}: has_vec coverage {coverage:.4f} < 1.0 -- some rows have no "
                "MedCPT embedding yet (their vectors are all-zero and would be silently "
                "unretrievable by dense search). Run `python scripts/embeds_encode_medcpt.py "
                f"--corpus {corpus_dir.name}` (after `python scripts/embeds_join_ncbi.py "
                f"--corpus {corpus_dir.name}`, for pubmed) to finish encoding before building "
                "a FAISS index, or pass allow_partial=True to build anyway."
            )

    embeds_path = corpus_dir / "embeds_fp16.npy"
    vectors = np.load(embeds_path, mmap_mode="r")
    n, dim = vectors.shape
    if dim != EMBED_DIM:
        raise ValueError(f"{embeds_path}: dim {dim} != expected {EMBED_DIM}")

    effective_preset = _effective_preset(preset, n, min_rows_for_ivf=min_rows_for_ivf)
    if effective_preset != preset:
        print(
            f"build_faiss: {corpus_dir.name} has {n} rows (< {min_rows_for_ivf}) -- "
            f"forcing preset 'flat' (requested {preset!r})"
        )

    factory_string = factory_override if factory_override is not None else PRESETS[effective_preset]
    index = faiss.index_factory(EMBED_DIM, factory_string, faiss.METRIC_INNER_PRODUCT)

    sample_rows_used = 0
    gpu_add_index = None
    if not index.is_trained:
        sample_size = min(train_sample, n)
        sample_idx = np.sort(_train_sample_idx(n, sample_size, seed))
        # Fancy-indexing the fp16 memmap allocates a real fp16 COPY (numpy
        # fancy indexing always copies, never views), then casting to fp32
        # allocates a SECOND, separate array -- both resident at once until
        # the fp16 intermediate is garbage-collected. At the default
        # train_sample=2_500_000: 2_500_000*768*2B (fp16) + 2_500_000*768*4B
        # (fp32) ~= 3.8GB + 7.7GB ~= 11.5GB transient peak, freed by `del
        # sample` below once train() returns.
        sample = np.ascontiguousarray(vectors[sample_idx], dtype=np.float32)
        sample_rows_used = len(sample_idx)

        train_index = index
        cloned_to_gpu = False
        if train_gpu:
            if hasattr(faiss, "StandardGpuResources") and faiss.get_num_gpus() > 0:
                gpu_res = faiss.StandardGpuResources()
                # PQ64 x 8-bit lookup tables need 64KB shared memory per block in
                # fp32 -- more than consumer GPUs expose (e.g. RTX 3090: 48KB).
                # useFloat16 halves the table and is faiss's own remedy for
                # "requiredSmemSize <= getMaxSharedMemPerBlock" failures.
                cloner_options = faiss.GpuClonerOptions()
                cloner_options.useFloat16 = True
                try:
                    train_index = faiss.index_cpu_to_gpu(
                        gpu_res, 0, index, cloner_options
                    )
                    cloned_to_gpu = True
                    print("build_faiss: cloned index to GPU for training (fp16 tables)")
                except RuntimeError as error:
                    print(
                        "build_faiss: GPU clone failed -- training on CPU instead: "
                        f"{error}"
                    )
            else:
                print(
                    "build_faiss: train_gpu requested but faiss has no GPU support compiled "
                    "in, or no GPU is visible -- training on CPU"
                )

        print(f"build_faiss: training {factory_string!r} on {sample_rows_used} rows (seed={seed})")
        train_index.train(sample)
        # CPU-side IVF add spends its time brute-force assigning each vector to
        # one of nlist centroids -- hours at 29M x 65536. When the index is
        # already on the GPU, adding through it does assignment + PQ encode on
        # the GPU instead (minutes); the finished index is cloned back once.
        if cloned_to_gpu and not add_gpu:
            index = faiss.index_gpu_to_cpu(train_index)
        elif cloned_to_gpu:
            gpu_add_index = train_index
        del sample

    adding_on_gpu = gpu_add_index is not None
    add_target = gpu_add_index if adding_on_gpu else index
    for start in range(0, n, ADD_SLICE_ROWS):
        end = min(start + ADD_SLICE_ROWS, n)
        chunk = np.ascontiguousarray(vectors[start:end], dtype=np.float32)
        add_target.add(chunk)
        print(f"build_faiss: added {end}/{n} rows")
    if adding_on_gpu:
        index = faiss.index_gpu_to_cpu(gpu_add_index)

    assert index.ntotal == n, (
        f"faiss ntotal {index.ntotal} != corpus rows {n} -- id/row mapping would be broken "
        "(every downstream DenseSearch result depends on faiss id == global row id)"
    )

    index_filename = f"faiss_{effective_preset}.index"
    index_path = corpus_dir / index_filename
    tmp_path = corpus_dir / f".{index_filename}.tmp"
    faiss.write_index(index, str(tmp_path))
    os.replace(tmp_path, index_path)

    manifest = read_manifest(corpus_dir)
    manifest["faiss_preset"] = effective_preset
    manifest["faiss_requested_preset"] = preset
    manifest["faiss_index_file"] = index_filename
    manifest["faiss_factory"] = factory_string
    manifest["faiss_ntotal"] = int(index.ntotal)
    manifest["faiss_train_sample_rows"] = sample_rows_used
    manifest["faiss_train_seed"] = seed
    write_manifest(corpus_dir, manifest)


class DenseSearch:
    """CPU FAISS search with an exact fp32 refine pass over the fp16 memmap.

    faiss's own top-refine_depth candidates use whatever the index's native
    scoring is (exact for "flat"; lossy PQ-approximated for "ivfpq"/
    "ivfpq-small"); the refine step then recomputes the TRUE inner product
    for each candidate straight from embeds_fp16.npy (gathered, upcast to
    fp32) and re-ranks by THAT -- so an ivfpq index's inherent recall loss
    is purely about which documents make it into the top-refine_depth
    candidate set in the first place, never about mis-scoring a document
    that did make the cut. See scripts/index_recall_gate.py for how
    (nprobe, refine_depth) get tuned so that candidate set actually
    contains the true top-k >= 95% of the time.

    Search always runs on CPU -- this class never touches faiss's GPU API
    (see module docstring's Determinism note).
    """

    def __init__(
        self,
        corpus_dir: Path,
        nprobe: int = 128,
        refine_depth: int = 200,
        encoder: "QueryEncoder" = None,
    ):
        import numpy as np
        import faiss

        from .manifest import read_manifest

        self.corpus_dir = Path(corpus_dir)
        self.nprobe = nprobe
        self.refine_depth = refine_depth

        manifest = read_manifest(self.corpus_dir)
        index_file = manifest.get("faiss_index_file")
        if not index_file:
            raise FileNotFoundError(
                f"{self.corpus_dir} has no faiss_index_file recorded in manifest.json -- run "
                f"`python scripts/index_build_faiss.py --corpus {self.corpus_dir.name}` first."
            )

        self.index = faiss.read_index(str(self.corpus_dir / index_file))
        try:
            faiss.extract_index_ivf(self.index).nprobe = nprobe
        except RuntimeError:
            pass  # e.g. a "flat" index has no IVF component to tune -- already exhaustive

        self._vectors = np.load(self.corpus_dir / "embeds_fp16.npy", mmap_mode="r")
        self.encoder = encoder if encoder is not None else QueryEncoder()

    def search(self, query: str, k: int) -> list:
        """[(row_id, score), ...], desc by exact fp32 inner product, ties
        broken by ascending row_id, length <= k (fewer than k only when the
        corpus itself has fewer than k retrievable rows). row_id is GLOBAL
        (faiss id == global row id -- see build_faiss's docstring).

        Thin wrapper: encodes the ONE query, then delegates to
        search_vectors (see that method for the actual candidate-gather/
        exact-refine mechanics and for batching multiple queries at once).
        """
        import numpy as np

        query_vec = np.asarray(self.encoder([query])[0], dtype=np.float32)
        return self.search_vectors(query_vec.reshape(1, -1), k)[0]

    def search_vectors(self, query_vecs, k: int) -> list:
        """Batched form of search(): `query_vecs` (n_queries, EMBED_DIM) is
        ALREADY-ENCODED float32 -- skips the encoder entirely, so a caller
        holding a batch of precomputed query vectors (e.g.
        scripts/index_recall_gate.py's predicted-side pass, which already
        computed these same vectors for its ground-truth pass and would
        otherwise re-encode every query a second time, one at a time; or a
        future Task 7 server batching concurrent requests) never pays
        per-query encoder overhead N times. Returns one
        `[(row_id, score), ...]` list per query, in query order -- same
        per-query contract as search() (drop -1 padding, exact fp32
        refine, ties by ascending row_id, length <= k).

        faiss's own `.search()` is natively batched -- one call returns
        results for the WHOLE (n_queries, depth) request, not a Python loop
        issuing one faiss call per query. Only the per-candidate-set exact
        refine below loops per query, since each query's faiss candidates
        are a different set of rows gathered from a different memmap slice
        (there's no shared "the whole batch's candidates" array to refine
        in one matmul the way scripts/index_recall_gate.py's ground-truth
        pass can, because that pass scores EVERY row for EVERY query --
        here each query only has its own up-to-depth candidates).
        """
        import numpy as np

        query_vecs = np.ascontiguousarray(np.asarray(query_vecs, dtype=np.float32))
        if query_vecs.ndim == 1:
            query_vecs = query_vecs.reshape(1, -1)

        depth = max(self.refine_depth, k)
        _, batch_ids = self.index.search(query_vecs, depth)  # one batched faiss call

        results = []
        for query_vec, ids in zip(query_vecs, batch_ids):
            row_ids = ids[ids != -1]  # DROP padding -- see class docstring / build_faiss
            if len(row_ids) == 0:
                results.append([])
                continue

            rows = np.asarray(self._vectors[row_ids], dtype=np.float32)  # gather + upcast fp16 memmap rows
            scores = rows @ query_vec  # exact inner product -- replaces faiss's own (possibly lossy) score

            candidates = list(zip((int(r) for r in row_ids), (float(s) for s in scores)))
            candidates.sort(key=lambda pair: (-pair[1], pair[0]))
            results.append(candidates[:k])
        return results
