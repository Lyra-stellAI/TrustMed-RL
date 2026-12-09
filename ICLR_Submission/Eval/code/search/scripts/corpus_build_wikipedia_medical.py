"""Step 6/12 (corpora) -- MedRAG-Wikipedia filtered to the medical subset.

Downloads the MedRAG Wikipedia dump (646 shards, 42.6 GB transient disk) and
keeps only the snippets whose article title appears in step 1's Wikidata-derived
medical title list, then ingests the survivors as the `wikipedia` CorpusStore.
A single-shard probe runs FIRST and aborts before the full download if the
dump's `title` field is not what the filter assumes; the title list is refused
outright when its own header says `# gates FAIL`. ~268k rows out.

Example:
    python scripts/ICLR2027submission/corpus_build_wikipedia_medical.py --probe-only
    python scripts/ICLR2027submission/corpus_build_wikipedia_medical.py --root ./Dataset/local_corpus

Pipeline position: after step 1 (needs medical_titles.txt). One of the four
independent corpus builds, steps 3-6.

--------------------------------------------------------------------------
Original module documentation follows, unchanged.
--------------------------------------------------------------------------
Build the MEDICAL subset of MedRAG/wikipedia into a local CorpusStore.

MedRAG/wikipedia is all of English Wikipedia -- 646 chunk shards, ~29.9M
snippets, 42.6GB -- with no topical filtering at all. This script keeps
only the snippets whose article title is in the Wikidata-derived medical
title list that `scripts/ICLR2027submission/build_wiki_medical_titles.py` produces, then hands
the survivors to `CorpusStore.build` as the `wikipedia` corpus (pmids all
-1: Wikipedia rows have no PubMed identity).

PROBE FIRST, ALWAYS. The whole filter rests on one unverified assumption:
that a MedRAG wikipedia row's `title` is the bare article title. Their
StatPearls corpus does NOT work that way -- it splices the section heading
path into the title with " -- " -- and if wikipedia did the same, every
exact match would miss and this script would cheerfully build an empty
corpus after a 42.6GB download. So a single shard is downloaded first, 20
raw titles are printed, the match rate is measured BOTH ways (exact, and
after stripping at the separator), the better one is adopted for the full
run, and a rate of ~0 aborts before the big download instead of after it.

Matching is deliberately EXACT and CASE-SENSITIVE after underscore->space,
whitespace collapse and NFC (see `normalize_title`). Casefolding would
merge genuinely distinct enwiki articles (WHO vs Who), and fuzzy matching
would drag in the non-medical 97% this script exists to exclude.

The title list is refused outright when its header says `# gates FAIL`
(pass `--allow-failed-titles` to override): the builder already judged that
list partial, and nothing here could tell from the titles alone -- the
build would just quietly produce a smaller corpus that looks fine.

`match_fraction` is recorded, never gated: the MedRAG dump is the
2022-03-01 Wikipedia snapshot while the title list comes from live
Wikidata sitelinks, so titles that were renamed or created since simply
have no rows to match. The row gate is derived from what actually matched
instead -- see `evaluate_row_gate`.

Run (network + ~43GB transient disk, box job):
    python scripts/ICLR2027submission/corpus_build_wikipedia_medical.py --probe-only
    python scripts/ICLR2027submission/corpus_build_wikipedia_medical.py
"""

import argparse
import hashlib
import json
import random
import shutil
import sys
import unicodedata
from collections import namedtuple
from pathlib import Path

# parents[2], not [1] as in scripts/: this copy sits one directory deeper
# (scripts/ICLR2027submission/), so the repo root is two levels up. The
# bootstrap is otherwise unchanged -- every script here runs from the repo
# root exactly like the original it was copied from.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from huggingface_hub import HfApi, snapshot_download

from medical_search.local_corpus import resolve_root
from medical_search.local_corpus.manifest import read_manifest, write_manifest
from medical_search.local_corpus.store import CorpusStore

REPO_ID = "MedRAG/wikipedia"
CORPUS = "wikipedia"

# MedRAG's StatPearls title-splice separator -- the shape the probe is
# looking for in wikipedia titles.
SECTION_SEPARATOR = " -- "

PROBE_SAMPLE_SIZE = 1000
PROBE_SAMPLE_SEED = 0

# Abort thresholds. BOTH must be missed to abort: one shard is 1 of ~646,
# so only ~0.15% of the medical titles can possibly appear in it and the
# sample rate is EXPECTED to sit under its floor on a perfectly healthy
# run. The shard-row rate is the load-bearing signal (a few percent of any
# Wikipedia shard is medical); the sample rate is the cross-check that
# catches a shard that is somehow unrepresentative.
PROBE_ROW_RATE_FLOOR = 0.001
PROBE_SAMPLE_FLOOR = 0.005

# Row-gate ceiling: MedRAG chunks an article into ~1-40 snippets. Above
# that, the filter is matching something far broader than article titles.
MAX_CHUNKS_PER_TITLE = 40

MATCH_MODES = ("exact", "stripped")

Gate = namedtuple("Gate", "name ok detail")


# --------------------------------------------------------------------------
# Title normalization and matching
# --------------------------------------------------------------------------


def normalize_title(value) -> str:
    """The one canonical form both sides of the match run through.

    underscore -> space (the URL form enwiki titles arrive in), whitespace
    runs collapsed, NFC. Case is PRESERVED: enwiki titles are
    case-significant past the first character, so casefolding would merge
    distinct articles. NFC is safe in the other direction -- it is a
    canonical equivalence, so it can only turn a spurious miss (a
    decomposed form arriving via percent-decoding on the Wikidata side)
    into a hit, never two distinct titles into one.
    """
    text = str(value or "").replace("_", " ")
    return unicodedata.normalize("NFC", " ".join(text.split()))


def strip_section_suffix(value, separator: str = SECTION_SEPARATOR) -> str:
    """"Asthma -- Signs and symptoms" -> "Asthma"; untouched when the
    separator is absent."""
    return str(value or "").split(separator, 1)[0]


def match_key(title, mode: str) -> str:
    """The normalized string this title is looked up by, under `mode`."""
    if mode not in MATCH_MODES:
        raise ValueError(f"unknown match mode {mode!r} (expected one of {MATCH_MODES})")
    if mode == "stripped":
        title = strip_section_suffix(title)
    return normalize_title(title)


def read_gate_verdict(path: Path):
    """"PASS"/"FAIL" off the `# gates ...` header line, or None when the
    file has no such line (a hand-written list, or one from before the
    builder recorded its verdict)."""
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line.startswith("#"):
                # The header is contiguous and precedes every title, so the
                # first non-comment line ends the search.
                return None
            parts = line.split()
            if len(parts) >= 3 and parts[1] == "gates":
                return parts[2]
    return None


def load_titles(path: Path, allow_failed: bool = False) -> set:
    """The medical title set, normalized, out of medical_titles.txt.

    Lines starting with '#' are the builder's header. A real MediaWiki
    title can never start with '#' (it is the fragment separator and is
    rejected by the software), so the marker is unambiguous.

    A list whose header says `# gates FAIL` is REFUSED: the builder already
    judged it unusable (a class was abandoned mid-paging, a traversal
    returned nothing, the total came in short), and nothing downstream can
    detect that from the titles alone -- the build would just quietly
    produce a smaller corpus. `--allow-failed-titles` is the deliberate
    override for a partial run someone actually wants.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"medical title list not found at {path} -- run "
            "scripts/ICLR2027submission/build_wiki_medical_titles.py first."
        )

    verdict = read_gate_verdict(path)
    if verdict == "FAIL" and not allow_failed:
        raise SystemExit(
            f"STOP: {path} is marked '# gates FAIL' by build_wiki_medical_titles.py -- "
            "it is a partial/short title list. Re-run the builder, or pass "
            "--allow-failed-titles to build against it anyway."
        )
    if verdict is None:
        print(f"note: {path} carries no '# gates' header line; provenance unknown")

    titles = set()
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            normalized = normalize_title(line)
            if normalized:
                titles.add(normalized)
    return titles


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# --------------------------------------------------------------------------
# Streaming filter
# --------------------------------------------------------------------------


def iter_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def filter_rows(rows, title_set, mode: str, id_field: str = "id",
                title_field: str = "title", content_field: str = "content"):
    """Yield `(match_key, out_row_or_None)` for EVERY row in `rows`.

    A generator, never a list: a shard is ~46k rows and there are 646 of
    them. Misses are yielded too (as `(key, None)`) because the caller
    needs every distinct title seen for `source_titles`, not just the
    matching ones.

    `out_row` carries id/title/content only -- MedRAG's fourth field,
    `contents`, is their redundant title+content concatenation and would
    double the corpus on disk for nothing. The row keeps its OWN title
    verbatim; only the lookup key is normalized/stripped.

    A row without `id` raises KeyError rather than being silently dropped:
    the id is this row's address in the store's shared doc_id space, and
    the probe has already confirmed the schema on a real shard, so a
    missing id means the dump changed underneath us.
    """
    for row in rows:
        raw_title = row.get(title_field)
        key = match_key(raw_title, mode)
        if key and key in title_set:
            yield key, {
                "id": row[id_field],
                "title": str(raw_title or ""),
                "content": str(row.get(content_field) or ""),
            }
        else:
            yield key, None


# --------------------------------------------------------------------------
# Probe
# --------------------------------------------------------------------------


def probe_match_rates(shard_titles, title_set) -> dict:
    """Fraction of `shard_titles` that match, computed both ways."""
    exact_hits = 0
    stripped_hits = 0
    separator_present = False
    total = 0
    for title in shard_titles:
        total += 1
        if SECTION_SEPARATOR in str(title or ""):
            separator_present = True
        if match_key(title, "exact") in title_set:
            exact_hits += 1
        if match_key(title, "stripped") in title_set:
            stripped_hits += 1
    return {
        "rows": total,
        "exact_hits": exact_hits,
        "stripped_hits": stripped_hits,
        "exact_rate": exact_hits / total if total else 0.0,
        "stripped_rate": stripped_hits / total if total else 0.0,
        "separator_present": separator_present,
    }


def choose_match_mode(exact_rate: float, stripped_rate: float) -> str:
    """Stripping is lossy (it discards everything past the separator), so it
    only wins when it is STRICTLY better -- a tie goes to exact."""
    return "stripped" if stripped_rate > exact_rate else "exact"


def sample_found_rate(title_set, shard_keys, sample_size: int = PROBE_SAMPLE_SIZE,
                      seed: int = PROBE_SAMPLE_SEED) -> float:
    """Fraction of a deterministic sample of medical titles found in this
    shard. Sampled from a sorted population with a fixed seed so two runs
    of the probe report the same number."""
    population = sorted(title_set)
    if not population:
        return 0.0
    size = min(sample_size, len(population))
    sample = random.Random(seed).sample(population, size)
    return sum(1 for title in sample if title in shard_keys) / size


def probe_verdict(best_rate: float, sample_rate: float,
                  row_floor: float = PROBE_ROW_RATE_FLOOR,
                  sample_floor: float = PROBE_SAMPLE_FLOOR) -> tuple:
    """(ok, detail). Abort only when BOTH signals are dead -- see the
    PROBE_* constants for why one of them is expected to be low."""
    ok = best_rate >= row_floor or sample_rate >= sample_floor
    detail = (
        f"best shard-row match rate {best_rate} (floor {row_floor}), "
        f"title-sample found rate {sample_rate} (floor {sample_floor})"
    )
    return ok, detail


def discover_shards(repo_id: str = REPO_ID) -> list:
    """Every *.jsonl path in the dataset repo, sorted. Metadata only -- no
    payload is transferred, which is what lets the probe pick a shard by
    name before committing to the 42.6GB download."""
    files = HfApi().list_repo_files(repo_id, repo_type="dataset")
    shards = sorted(name for name in files if name.endswith(".jsonl"))
    if not shards:
        raise SystemExit(f"STOP: no *.jsonl shards found in {repo_id}")
    return shards


def run_probe(root: Path, title_set, repo_id: str = REPO_ID) -> dict:
    """Download ONE shard, print evidence, and decide the match mode.

    Raises SystemExit (with the evidence printed) when neither match mode
    finds anything -- which means the `title` field is not what we think it
    is, and no amount of downloading would fix that.
    """
    shards = discover_shards(repo_id)
    shard = shards[0]
    probe_dir = Path(root) / CORPUS / "_hf_probe"
    local = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        allow_patterns=[shard],
        local_dir=probe_dir,
    )
    shard_path = Path(local) / shard
    print(f"probe shard {shard} (1 of {len(shards)}) -> {shard_path}")

    titles = []
    first_row = None
    for row in iter_jsonl(shard_path):
        if first_row is None:
            first_row = row
        titles.append(row.get("title"))
    if first_row is None:
        raise SystemExit(f"STOP: probe shard {shard} is empty")

    print(f"probe row fields: {sorted(first_row)}")
    # ascii(), not repr(): this evidence gets read off a Windows cp1252
    # console where printing a raw non-ASCII title raises
    # UnicodeEncodeError and takes the probe down with it -- and escaped
    # codepoints are the better evidence here anyway, since the whole point
    # is to see EXACTLY what is in the title field.
    print("probe raw titles (first 20):")
    for title in titles[:20]:
        print(f"  {ascii(title)}")

    rates = probe_match_rates(titles, title_set)
    mode = choose_match_mode(rates["exact_rate"], rates["stripped_rate"])
    shard_keys = {match_key(title, mode) for title in titles}
    sample_rate = sample_found_rate(title_set, shard_keys)

    print(
        f"probe rows={rates['rows']} separator_present={rates['separator_present']} "
        f"exact_rate={rates['exact_rate']:.6f} ({rates['exact_hits']} rows) "
        f"stripped_rate={rates['stripped_rate']:.6f} ({rates['stripped_hits']} rows) "
        f"-> mode={mode}"
    )
    print(
        f"probe title-sample: {sample_rate:.6f} of {min(PROBE_SAMPLE_SIZE, len(title_set))} "
        f"medical titles found in this 1-of-{len(shards)} shard "
        f"(a low value here is expected -- one shard holds ~{1 / len(shards):.4f} of the dump)"
    )

    best_rate = max(rates["exact_rate"], rates["stripped_rate"])
    ok, detail = probe_verdict(best_rate, sample_rate)
    print(f"GATE probe_title_field: {detail} -> {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit(
            f"STOP: MedRAG {repo_id} titles do not look like enwiki article titles. "
            f"{detail}. Raw titles printed above -- fix the title assumption before "
            "spending the full download."
        )

    return {
        "mode": mode,
        "shard": shard,
        "shard_count": len(shards),
        "exact_rate": rates["exact_rate"],
        "stripped_rate": rates["stripped_rate"],
        "separator_present": rates["separator_present"],
        "sample_found_rate": sample_rate,
    }


# --------------------------------------------------------------------------
# Gates and manifest
# --------------------------------------------------------------------------


def evaluate_row_gate(rows: int, matched_titles: int) -> Gate:
    """Derived, not fixed: every matched article must yield at least one
    chunk, and MedRAG does not chunk an article into more than ~40. Zero
    matched titles FAILS rather than passing vacuously -- an empty corpus
    is the exact outcome this gate exists to catch."""
    low = matched_titles
    high = matched_titles * MAX_CHUNKS_PER_TITLE
    ok = matched_titles > 0 and low <= rows <= high
    return Gate(
        "rows_per_matched_title",
        ok,
        f"rows={rows} matched_titles={matched_titles} "
        f"(need {matched_titles} <= rows <= {high}, and matched_titles > 0)",
    )


def build_manifest_extras(source_titles: int, matched_titles: int, title_set_size: int,
                          titles_sha256: str, probe: dict, shard_count: int) -> dict:
    """The provenance block merged into the corpus manifest after build.

    `match_fraction` is recorded, not gated -- the MedRAG dump is the
    2022-03-01 snapshot and the title list comes from live Wikidata
    sitelinks, so a value below 1.0 is normal drift, not a defect.

    `gated` starts False and is flipped only after the row gate passes.
    This block is written BEFORE the gate runs, so a process killed in that
    window leaves a corpus whose manifest honestly says it was never
    gated -- rather than a manifest that never appeared at all (evidence
    lost) or one that claims a verdict it never reached.
    """
    return {
        "hf_repo": REPO_ID,
        "jsonl_files": shard_count,
        "source_titles": source_titles,
        "matched_titles": matched_titles,
        "medical_titles": title_set_size,
        "match_fraction": (matched_titles / title_set_size) if title_set_size else 0.0,
        "medical_titles_sha256": titles_sha256,
        "probe": probe,
        "gated": False,
    }


def merge_manifest_extras(corpus_dir: Path, extras: dict) -> dict:
    """read -> update -> write, so CorpusStore.build's own counts survive."""
    manifest = read_manifest(corpus_dir)
    manifest.update(extras)
    write_manifest(corpus_dir, manifest)
    return read_manifest(corpus_dir)


# --------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------


def filter_shards(shard_paths, title_set, mode: str, filtered_path: Path) -> tuple:
    """Stream every shard into filtered.jsonl. Returns (source_titles,
    matched_titles, rows_kept).

    `source_titles` accumulates every DISTINCT title in the dump, medical or
    not -- ~6.5M short strings, on the order of half a gigabyte of RAM. That
    is the price of the manifest's denominator (how many articles the filter
    chose from); the rows themselves are never held, only streamed.
    """
    source_titles = set()
    matched_titles = set()
    kept_total = 0

    with open(filtered_path, "w", encoding="utf-8") as out:
        for shard_path in shard_paths:
            kept = seen = 0
            try:
                for key, row in filter_rows(iter_jsonl(shard_path), title_set, mode):
                    seen += 1
                    if key:
                        source_titles.add(key)
                    if row is not None:
                        out.write(json.dumps(row) + "\n")
                        matched_titles.add(key)
                        kept += 1
            except KeyError as error:
                raise SystemExit(
                    f"STOP: shard {shard_path.name} has a row missing field {error} "
                    f"around row {seen + 1}; the MedRAG schema changed."
                ) from error
            kept_total += kept
            print(f"shard={shard_path.name} kept={kept}/{seen}", flush=True)

    return source_titles, matched_titles, kept_total


def main(root: Path, titles_path: Path, keep_jsonl: bool = False,
         probe_only: bool = False, allow_failed_titles: bool = False) -> dict:
    root = Path(root)
    corpus_dir = root / CORPUS
    corpus_dir.mkdir(parents=True, exist_ok=True)

    title_set = load_titles(titles_path, allow_failed=allow_failed_titles)
    titles_sha = sha256_file(titles_path)
    print(f"medical titles: {len(title_set)} from {titles_path} (sha256 {titles_sha})")

    probe = run_probe(root, title_set)
    if probe_only:
        print("--probe-only: stopping before the full download")
        return probe

    # local_dir= (not the default HF cache): the cache hands back a tree of
    # symlinks into shared blobs/, so the post-build rmtree would delete the
    # links and orphan 42.6GB of payload -- see corpus_download_medrag.py.
    download_dir = corpus_dir / "_hf_download"
    local = snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        allow_patterns=["*.jsonl", "chunk/*.jsonl"],
        local_dir=download_dir,
    )  # resumable
    shard_paths = sorted(Path(local).rglob("*.jsonl"))
    if not shard_paths:
        raise SystemExit(f"STOP: no *.jsonl found under HF snapshot {local!r}")

    filtered_path = corpus_dir / "filtered.jsonl"
    source_titles, matched_titles, kept_total = filter_shards(
        shard_paths, title_set, probe["mode"], filtered_path
    )
    print(
        f"{CORPUS}: kept {kept_total} rows from {len(shard_paths)} shards "
        f"({len(matched_titles)} of {len(title_set)} medical titles matched, "
        f"{len(source_titles)} distinct titles in the dump) -> {filtered_path}"
    )

    CorpusStore.build([filtered_path], corpus_dir, source_name=CORPUS)
    manifest = merge_manifest_extras(
        corpus_dir,
        build_manifest_extras(
            source_titles=len(source_titles),
            matched_titles=len(matched_titles),
            title_set_size=len(title_set),
            titles_sha256=titles_sha,
            probe=probe,
            shard_count=len(shard_paths),
        ),
    )

    rows = manifest["rows"]
    print(
        f"{CORPUS}: {rows} corpus rows, match_fraction={manifest['match_fraction']:.4f} "
        "(recorded, not gated -- 2022 dump vs live sitelinks)"
    )
    gate = evaluate_row_gate(rows, len(matched_titles))
    print(f"GATE {gate.name}: {gate.detail} -> {'PASS' if gate.ok else 'FAIL'}")
    if not gate.ok:
        raise SystemExit(
            f"STOP: {CORPUS} {gate.detail}; investigate the title match before proceeding. "
            "The manifest records gated=false."
        )
    manifest = merge_manifest_extras(corpus_dir, {"gated": True})

    if not keep_jsonl:
        for path in (download_dir, corpus_dir / "_hf_probe"):
            shutil.rmtree(path, ignore_errors=True)
            print(f"deleted {path} (pass --keep-jsonl to retain)")
    print(f"kept {filtered_path} (small, and the audit trail for what was filtered in)")

    return manifest


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=resolve_root())
    parser.add_argument(
        "--titles",
        type=Path,
        default=None,
        help="medical title list (default <root>/wikipedia/medical_titles.txt)",
    )
    parser.add_argument(
        "--keep-jsonl",
        action="store_true",
        help="keep the downloaded HF snapshot dirs instead of deleting them after build",
    )
    parser.add_argument(
        "--probe-only",
        action="store_true",
        help="run the one-shard title probe and stop before the full download",
    )
    parser.add_argument(
        "--allow-failed-titles",
        action="store_true",
        help="build against a title list whose header says '# gates FAIL' (default: refuse)",
    )
    args = parser.parse_args()
    if args.titles is None:
        args.titles = args.root / CORPUS / "medical_titles.txt"
    return args


if __name__ == "__main__":
    _args = _parse_args()
    main(
        _args.root,
        _args.titles,
        keep_jsonl=_args.keep_jsonl,
        probe_only=_args.probe_only,
        allow_failed_titles=_args.allow_failed_titles,
    )
