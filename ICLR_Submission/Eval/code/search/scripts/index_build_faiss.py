"""Step 10/12 (indexes) -- FAISS dense index builder.

Builds the dense half of the hybrid retriever over the corpus's fp16 embedding
memmap. Small corpora are forced to an exact flat index; large ones train an
IVF-PQ index (GPU-assisted training via --train-gpu; search always runs on CPU).
Refuses by default to index a corpus whose embedding coverage is incomplete.

Example:
    python scripts/ICLR2027submission/index_build_faiss.py --corpus statpearls
    python scripts/ICLR2027submission/index_build_faiss.py --corpus pubmed --factory-override "IVF65536,PQ64" --train-gpu

Pipeline position: after step 8 (needs full embedding coverage). Precedes step 11,
which measures the resulting index's recall.

--------------------------------------------------------------------------
Original module documentation follows, unchanged.
--------------------------------------------------------------------------
CLI: build a FAISS index for one already-built local_corpus corpus.

Thin argparse wrapper over `medical_search.local_corpus.dense.build_faiss`
(see that function's docstring for the preset-forcing/training/refusal
contract). This script's own job is just the operational bits build_faiss()
itself has no business knowing about: validating the corpus is actually
ready to index, timing the run wall-clock, and reporting the manifest
build_faiss() already wrote.

Usage:
    python scripts/ICLR2027submission/index_build_faiss.py --corpus statpearls
    python scripts/ICLR2027submission/index_build_faiss.py --corpus textbooks
    python scripts/ICLR2027submission/index_build_faiss.py --corpus pubmed --preset ivfpq --train-gpu
    python scripts/ICLR2027submission/index_build_faiss.py --corpus pubmed --allow-partial
    # >=2M rows: the proven pubmed recipe (see --factory-override's help)
    python scripts/ICLR2027submission/index_build_faiss.py --corpus wikipedia \\
        --factory-override "IVF65536,PQ64" --train-gpu
"""

import argparse
import sys
import time
from pathlib import Path

# parents[2], not [1] as in scripts/: this copy sits one directory deeper
# (scripts/ICLR2027submission/), so the repo root is two levels up. The
# bootstrap is otherwise unchanged -- every script here runs from the repo
# root exactly like the original it was copied from.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from medical_search.local_corpus import resolve_root
from medical_search.local_corpus.dense import PRESETS, SMALL_CORPUS_ROW_THRESHOLD, build_faiss
from medical_search.local_corpus.manifest import read_manifest


def main(
    corpus: str,
    root: Path,
    preset: str = "ivfpq",
    train_sample: int = 2_500_000,
    seed: int = 0,
    train_gpu: bool = False,
    allow_partial: bool = False,
    min_rows_for_ivf: int = SMALL_CORPUS_ROW_THRESHOLD,
    factory_override: str = None,
) -> dict:
    corpus_dir = Path(root) / corpus
    if not (corpus_dir / "manifest.json").exists():
        raise FileNotFoundError(
            f"{corpus_dir} has no manifest.json -- build the corpus itself "
            f"(CorpusStore.build via its own script) before indexing it."
        )
    if not (corpus_dir / "embeds_fp16.npy").exists():
        raise FileNotFoundError(
            f"{corpus_dir}/embeds_fp16.npy not found -- run "
            f"`python scripts/ICLR2027submission/embeds_encode_medcpt.py --corpus {corpus}` (and, for pubmed, "
            f"`python scripts/ICLR2027submission/embeds_join_ncbi.py --corpus {corpus}` first) before building a "
            "FAISS index."
        )

    print(
        f"{corpus}: building faiss index -- preset={preset!r} train_sample={train_sample} "
        f"seed={seed} train_gpu={train_gpu} allow_partial={allow_partial} "
        f"min_rows_for_ivf={min_rows_for_ivf} factory_override={factory_override!r}"
    )
    started = time.monotonic()
    build_faiss(
        corpus_dir,
        preset=preset,
        train_sample=train_sample,
        seed=seed,
        allow_partial=allow_partial,
        train_gpu=train_gpu,
        min_rows_for_ivf=min_rows_for_ivf,
        factory_override=factory_override,
    )
    elapsed = time.monotonic() - started

    manifest = read_manifest(corpus_dir)
    index_path = corpus_dir / manifest["faiss_index_file"]
    mb = index_path.stat().st_size / (1024 * 1024)
    print(
        f"{corpus}: faiss index built in {elapsed:.1f}s -> {manifest['faiss_index_file']} "
        f"({mb:.1f} MB, preset={manifest['faiss_preset']} requested={manifest['faiss_requested_preset']}, "
        f"ntotal={manifest['faiss_ntotal']})"
    )
    return manifest


def _parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--corpus", required=True, help="corpus subdir name, e.g. 'statpearls'")
    parser.add_argument("--root", type=Path, default=resolve_root())
    parser.add_argument("--preset", default="ivfpq", choices=sorted(PRESETS))
    parser.add_argument(
        "--train-sample",
        type=int,
        default=2_500_000,
        help="max rows sampled for IVF/PQ training (evenly-strided, seeded -- see "
        "dense._train_sample_idx). Ignored for preset='flat' (no training).",
    )
    parser.add_argument("--seed", type=int, default=0, help="training sample seed (reproducibility)")
    parser.add_argument(
        "--train-gpu",
        action="store_true",
        help="clone the index to GPU for the train() step only (search always runs on CPU -- "
        "see dense.py's determinism note); no-ops with a printed warning when faiss has no "
        "GPU support compiled in (faiss-cpu, this repo's pinned package) or no GPU is visible.",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="build even when has_vec.npy shows incomplete embedding coverage (unembedded "
        "rows become silently unretrievable -- see build_faiss's docstring). Off by default.",
    )
    parser.add_argument(
        "--min-rows-for-ivf",
        type=int,
        default=SMALL_CORPUS_ROW_THRESHOLD,
        help="corpora under this row count force preset='flat' regardless of --preset (see "
        "dense._effective_preset). Default matches dense.SMALL_CORPUS_ROW_THRESHOLD -- "
        "production callers should not normally need to change this.",
    )
    parser.add_argument(
        "--factory-override",
        default=None,
        help="LITERAL faiss index_factory string to build, bypassing PRESETS[--preset] (the "
        "written filename and manifest['faiss_preset'] still follow --preset -- see "
        "dense.build_faiss). Operational escape hatch, not a test seam: the shipped pubmed "
        "index (29M rows) was built with --factory-override \"IVF65536,PQ64\" --train-gpu "
        "because PRESETS['ivfpq']'s leading OPQ64 stage trains single-threaded on CPU and "
        "stalled for hours; that is the proven recipe for any >=2M-row corpus. Leave unset "
        "to build the preset as-is.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(
        args.corpus,
        args.root,
        preset=args.preset,
        train_sample=args.train_sample,
        seed=args.seed,
        train_gpu=args.train_gpu,
        allow_partial=args.allow_partial,
        min_rows_for_ivf=args.min_rows_for_ivf,
        factory_override=args.factory_override,
    )
