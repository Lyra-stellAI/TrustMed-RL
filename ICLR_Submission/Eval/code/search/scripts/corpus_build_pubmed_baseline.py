"""Step 3/12 (corpora) -- PubMed 2026 baseline + updatefiles download, parse and merge.

Downloads NLM's annual MEDLINE baseline (1,334 gzip'd XML files) plus every
daily update file dated on or before --cutoff from NCBI's FTP mirror --
resumably and MD5-verified -- stream-parses each one with a byte-faithful port
of MedRAG's line-scan MEDLINE parser, and merges them PMID-keyed with
last-occurrence-wins semantics (DeletedCitation entries dropped) into a
CorpusStore. ~60 GB of raw downloads in, ~29.2M rows out; a full run is a
multi-hour, many-core job and both halves are resumable.

Example:
    python scripts/ICLR2027submission/corpus_build_pubmed_baseline.py --root ./Dataset/local_corpus --parse-workers 48

Pipeline position: after step 2. Steps 3-6 build the four corpora and are independent
of one another; all of them feed steps 7-11.

--------------------------------------------------------------------------
Original module documentation follows, unchanged.
--------------------------------------------------------------------------
PubMed 2026 baseline + updatefiles corpus builder.

Verbatim port of MedRAG's src/data/pubmed.py line-scan parser
(https://github.com/Teddy-XiongGZ/MedRAG/blob/main/src/data/pubmed.py) --
gzip text scanned line by line, NO XML parser, the exact same string-slicing
offsets. Four deviations from that reference (all required; all recorded
here):

  1. Download step -- MedRAG's script assumes the baseline/*.xml.gz files
     are already on disk. This one fetches baseline 0001-1334 plus
     cutoff-filtered updatefiles from NCBI's FTP mirror itself, resumably
     (.part + os.replace, .md5 verify, .done marker per file).
  2. DeletedCitation suppress-state -- MedRAG's extract() has no notion of
     <DeletedCitation> (never appears in baseline files, which is all their
     own pipeline reads). Our port adds an `in_deleted` flag so <PMID> lines
     inside <DeletedCitation>...</DeletedCitation> neither overwrite the
     "current record" id nor ever reach a real-record emit -- instead they
     yield {"pmid": N, "deleted": True}.
  3. Bare-digit ids, no "PMID:" prefix -- MedRAG keeps the parsed id as the
     raw sliced string and later writes "PMID:"+id into its own chunk
     jsonl. Our port casts pmid to a plain int in parse_medline_file and
     writes the bare digit string as the chunk jsonl "id" field
     (CorpusStore.build's doc_id = f"{source}:{id}" already namespaces it
     as "pubmed:<digits>", so a prefix here would be double-namespacing).
  4. No "contents" field -- MedRAG's chunk jsonl also writes a redundant
     title+abstract concatenation under "contents". We drop it: BM25
     tokenizes title+content itself, and dropping it saves ~30 GB across
     ~30M rows.

Everything else -- the per-line state machine, the exact slice offsets, the
three independent (not elif-chained) <PMID>/<ArticleTitle>/<AbstractText>
checks, and above all the UNCONDITIONAL last-wins <PMID> overwrite on every
matching line -- is unchanged from the reference. See parse_medline_file's
docstring for why that last-wins rule must not be "improved" to
first-PMID-per-record: doing so would corrupt every record following an
erratum/comment, because <CommentsCorrectionsList>'s own <PMID> children
sit textually AFTER </Article> but still inside the same <MedlineCitation>.

One structural difference beyond the four above, NOT counted as a fifth
deviation because it doesn't change parsing/slicing logic at all: MedRAG's
own extract() applies `if abs.strip() == "": continue` at </Article> time,
dropping no-abstract records before they're ever added to its output lists.
Our parse_medline_file instead YIELDS every record, abstract "" included
(this is exactly what test_parse_structured_abstract_and_deleted's
`parsed_a[2]["abstract"] == ""` pins down), and the equivalent filter is
reapplied at merge time in build_pubmed's pass 2 instead. This isn't
optional polish -- it's required for correct last-wins semantics: if a
later update file supersedes an earlier abstract-bearing citation with an
abstract-less one, "last occurrence wins" means the citation should now be
dropped, and pass 1 can only know that happened if the empty-abstract
occurrence was itself yielded and tracked as that pmid's new winner.

Memory guard: pass 1 below streams every file straight to a per-file chunk
jsonl on disk (corpus_dir/"chunk"/) and keeps only a pmid -> (file_seq,
line_no) pointer dict, plus a deleted-pmid set, in RAM -- never the parsed
records themselves. At real PubMed scale (~30M unique pmids) that dict is
~5-7 GB; holding parsed title/abstract text for all of them instead would be
an order of magnitude worse, which is exactly what this two-pass,
disk-spilling architecture avoids. Pass 1's parse step (build_pubmed's
"phase A") is what --parse-workers parallelizes across a ProcessPoolExecutor;
each worker streams and holds state for exactly one file at a time and never
touches the pointer dict (phase B alone builds that, sequentially, after
every file is parsed), so N workers costs N times one file's parse
footprint, not N times the corpus.
"""

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import sys
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterator, Sequence

# parents[2], not [1] as in scripts/: this copy sits one directory deeper
# (scripts/ICLR2027submission/), so the repo root is two levels up. The
# bootstrap is otherwise unchanged -- every script here runs from the repo
# root exactly like the original it was copied from.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from medical_search.local_corpus import resolve_root
from medical_search.local_corpus.manifest import write_manifest
from medical_search.local_corpus.store import CorpusStore

BASELINE_URL = "https://ftp.ncbi.nlm.nih.gov/pubmed/baseline/"  # pubmed26n0001-1334.xml.gz
UPDATE_URL = "https://ftp.ncbi.nlm.nih.gov/pubmed/updatefiles/"  # pubmed26n1335+.xml.gz, one per day
CUTOFF = "2026-07-30"

YEAR_CODE = "26"
BASELINE_FILE_COUNT = 1334

CHUNK_DIRNAME = "chunk"
MERGED_DIRNAME = "merged"

MEDRAG_PORT_OF = "Teddy-XiongGZ/MedRAG@src/data/pubmed.py"

# 2023-era MedRAG filter (title+abstract only, one snippet/article) yielded
# 23.9M rows; three more baseline years (24/25/26) must only add rows, never
# subtract, so 24M is a hard floor -- below it, something is badly wrong
# (truncated download, broken filter) and the build must stop. 26-29M is
# the expected steady-state band; outside it but above the floor is a softer
# "investigate" signal, not an auto-stop.
HARD_FLOOR_ROWS = 24_000_000
EXPECTED_ROWS_LOW = 26_000_000
EXPECTED_ROWS_HIGH = 29_000_000

# The only online step besides the FTP downloads: one esearch call picks 3
# recent PMIDs so the finished build can be sanity-checked against a source
# independent of the FTP mirror itself. --pick-sentinels is a flag (not
# always-on) specifically so a build can run fully offline against files
# that are already downloaded.
SENTINEL_URL = (
    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed"
    "&term=hasabstract&datetype=edat&mindate=2026/07/01&maxdate=2026/07/25"
    "&retmax=3&retmode=json"
)

_STRIP_PMID_CHARS = "</PMID>"
_DIGITS_RE = re.compile(r"\d+")
_MD5_HEX_RE = re.compile(r"([0-9a-fA-F]{32})")
_SEQ_RE = re.compile(r"pubmed\d{2}n(\d+)\.xml\.gz$")
_LISTING_RE = re.compile(r'<a href="([^"]+\.xml\.gz)">[^<]*</a>\s+(\d{4}-\d{2}-\d{2})\s+\d{2}:\d{2}')


# --------------------------------------------------------------------------
# parse_medline_file -- MedRAG src/data/pubmed.py port (see module docstring)
# --------------------------------------------------------------------------


def _digits_only(raw_token: str) -> str:
    """Digits-only normalization (deviation 3) of the PMID text token
    MedRAG's raw slice-and-split extracts. Real MEDLINE data is always
    plain ASCII digits with no surrounding noise; this is a defensive guard
    against stray whitespace/artifacts so one odd line degrades gracefully
    (skipped, see below) instead of raising deep inside a many-hour build --
    same "never abort partial progress on one bad row" philosophy as
    local_corpus/store.py's _parse_pmid. Never exercised by well-formed
    input (including every fixture in test_pubmed_xml.py); first match of
    a contiguous digit run, or "" if none."""
    match = _DIGITS_RE.search(raw_token)
    return match.group(0) if match else ""


def parse_medline_file(path: Path) -> Iterator[dict]:
    """Stream-parse one gzip'd MEDLINE XML file (baseline or updatefile)
    into a sequence of dicts, one per line-scanned event:
      - a real citation, emitted at its </Article> close:
        {"pmid": int, "title": str, "abstract": str, "deleted": False}
        (abstract may be "" -- see module docstring; callers filter, this
        function does not)
      - a deleted citation (our addition, MedRAG has no equivalent):
        {"pmid": int, "deleted": True}

    title/abstract are reset to "" at every <Article ...> open AND at every
    </Article> close (so a following no-abstract record never inherits the
    previous record's text); pmid itself is NEVER reset -- exactly MedRAG's
    behaviour -- it persists until the next <PMID line overwrites it,
    which is what makes the last-wins-through-CommentsCorrectionsList
    property hold (see module docstring).
    """
    title = ""
    abstract = ""
    pmid = None
    in_deleted = False

    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()

            # --- our addition: DeletedCitation suppress-state ---
            if line == "<DeletedCitation>":
                in_deleted = True
                continue
            if line == "</DeletedCitation>":
                in_deleted = False
                continue

            # --- MedRAG verbatim: Article open/close ---
            if line == "<Article>" or line.startswith("<Article "):
                title = ""
                abstract = ""
            elif line == "</Article>":
                # `if pmid is not None` is NOT in MedRAG: their `id` is
                # implicitly created on first <PMID> assignment, so reaching
                # </Article> before any <PMID> line in the whole file raises
                # NameError there. We deliberately degrade instead (skip
                # this emit) rather than let one hypothetically malformed
                # file abort an hours-long build. Never exercised by
                # well-formed MEDLINE data -- every citation's <PMID>
                # precedes its <Article> -- or by any fixture below.
                if pmid is not None:
                    yield {"pmid": pmid, "title": title, "abstract": abstract, "deleted": False}
                title = ""
                abstract = ""

            # --- MedRAG verbatim slicing (three independent ifs, not
            # elif-chained -- matches the reference exactly) ---
            if line.startswith("<PMID"):
                raw_token = line.strip(_STRIP_PMID_CHARS).split(">")[-1]
                digits = _digits_only(raw_token)
                if digits:
                    if in_deleted:
                        yield {"pmid": int(digits), "deleted": True}
                    else:
                        pmid = int(digits)
            if line.startswith("<ArticleTitle>"):
                title = line[14:-15]
            if line.startswith("<AbstractText"):
                segment = "".join(line[13:-15].split(">")[1:])
                abstract = segment if not abstract else abstract + " " + segment


# --------------------------------------------------------------------------
# cutoff_updatefiles -- FTP directory-index parsing
# --------------------------------------------------------------------------


def cutoff_updatefiles(listing_html: str, cutoff: str) -> list:
    """Parse an NCBI FTP directory-index HTML listing (Apache/nginx
    autoindex style: `<a href="NAME">NAME</a>  DATE TIME  SIZE`) and return
    the ".xml.gz" filenames dated on-or-before `cutoff` ("YYYY-MM-DD"),
    sorted ascending. Comparison is a plain string "<=" against the DATE
    PART only (so a file dated exactly on the cutoff day is included) --
    ISO-8601 dates sort lexicographically so this is exact, no date parsing
    needed. The href-anchored ".xml.gz" pattern excludes the real listing's
    ".xml.gz.md5" and "_stats.html" sidecar links.
    """
    names = sorted(name for name, date in _LISTING_RE.findall(listing_html) if date <= cutoff)
    return names


def _file_seq_number(name: str):
    match = _SEQ_RE.search(name)
    return int(match.group(1)) if match else None


def _is_baseline_name(name: str) -> bool:
    seq = _file_seq_number(name)
    return seq is not None and seq <= BASELINE_FILE_COUNT


# --------------------------------------------------------------------------
# build_pubmed -- our overlay: two-pass, pmid-keyed, last-file-wins merge
# --------------------------------------------------------------------------


def _chunk_stem_for(path: Path) -> str:
    name = path.name
    if name.endswith(".xml.gz"):
        return name[: -len(".xml.gz")]
    return path.stem


def _chunk_paths_for(path: Path, chunk_dir: Path):
    """(chunk_path, deleted_path) for one source file -- the same pair
    _write_source_chunk writes, derived without touching disk. Shared with
    build_pubmed's phase-A pending-file filter so "does this file still need
    parsing" and "where did _write_source_chunk put its output" can never
    disagree with each other."""
    stem = _chunk_stem_for(path)
    return chunk_dir / f"{stem}.jsonl", chunk_dir / f"{stem}.deleted.jsonl"


def _write_source_chunk(path: Path, chunk_dir: Path):
    """Parse one source file into its per-file chunk jsonl (real records:
    {"id","title","content"}) and deleted-pmid sidecar jsonl
    ({"pmid": N} lines) under chunk_dir, both via a .part temp name +
    os.replace so a file only ever looks "done" (both final names present)
    after a complete, uninterrupted parse -- that's exactly what the
    skip-existing resume check below relies on. The sidecar exists because
    "skip re-parsing a file whose chunk already exists" (this script's
    resumability contract for pass 1) would otherwise silently lose that
    file's DeletedCitation contributions on a resumed run -- they're never
    written into the chunk jsonl itself (it only holds real doc rows), and
    MedRAG's own pipeline never needed to solve this because it never
    tracked deletions at all.

    Top-level module function taking two trivially-picklable args (Path,
    Path) -- required so build_pubmed can hand this exact function, unwrapped,
    to a ProcessPoolExecutor task under Windows' spawn start method.

    Returns (chunk_path, deleted_path), whether freshly written this call
    or already present (and therefore skipped) from a prior run.
    """
    chunk_path, deleted_path = _chunk_paths_for(path, chunk_dir)

    if chunk_path.exists() and deleted_path.exists():
        return chunk_path, deleted_path  # skip-existing resume

    stem = _chunk_stem_for(path)
    chunk_part = chunk_dir / f"{stem}.jsonl.part"
    deleted_part = chunk_dir / f"{stem}.deleted.jsonl.part"

    with open(chunk_part, "w", encoding="utf-8") as chunk_out, open(
        deleted_part, "w", encoding="utf-8"
    ) as deleted_out:
        for record in parse_medline_file(path):
            if record.get("deleted"):
                deleted_out.write(json.dumps({"pmid": record["pmid"]}) + "\n")
            else:
                row = {"id": str(record["pmid"]), "title": record["title"], "content": record["abstract"]}
                chunk_out.write(json.dumps(row) + "\n")

    os.replace(chunk_part, chunk_path)
    os.replace(deleted_part, deleted_path)
    return chunk_path, deleted_path


def build_pubmed(paths: Sequence[Path], corpus_dir: Path, parse_workers: int = 1) -> dict:
    """MEDLINE merge: process `paths` in the order given (caller's
    responsibility -- baseline 0001-1334 ascending, then updatefiles
    ascending) and keep, per pmid, only its LAST occurrence across all
    files; DeletedCitation pmids are dropped even if an earlier file had a
    real record for them (and a later real record un-deletes a pmid an
    earlier file deleted, for strict last-occurrence-wins symmetry); rows
    surviving that are then filtered to non-empty title AND abstract
    (MedRAG's own filter, relocated to merge time -- see module docstring).

    Pass 1 always runs as two phases, in order, whether parse_workers is 1
    or not (one code path, not a fork on worker count):

      Phase A -- parse: for every path whose chunk pair (see
      _write_source_chunk) isn't already on disk, parse it into that chunk
      pair. Sequential (plain loop, no pool) when parse_workers<=1 --
      identical cost to the old single-pass code. When parse_workers>1,
      farmed out across a ProcessPoolExecutor(max_workers=parse_workers):
      the line-scan parse is CPU-bound pure-Python, so processes (not
      threads/asyncio, which the GIL would serialize) are what buys
      throughput. Which worker finishes which file when is unobserved and
      unconstrained -- nothing below depends on completion order.

      Phase B -- pointer-scan: re-read every chunk pair, strictly in
      `paths` order, building the pmid -> (file_seq, line_no) winner dict
      and the deleted-pmid set exactly as the old single-pass version did
      inline. This phase only reads finished files off disk -- it never
      observes phase A's completion order -- so its output, and everything
      downstream of it, is byte-for-byte identical for any parse_workers
      value. That's what makes phase A safe to parallelize without touching
      merge semantics.

    Pass 2: group winning (file_seq, line_no) pointers by file_seq, and
    re-read each chunk file exactly once more (sequentially, in line order)
    to pull out just the winning lines' title/content, applying the
    empty-title-or-abstract filter, into merged shard jsonl(s). Those shards
    are what CorpusStore.build actually ingests.

    Row-order contract: the resulting CorpusStore's row order (and so
    pmids.npy's order) is (file_seq, line_no) of each winning occurrence --
    files in the order `paths` was given, each file's own surviving lines in
    ascending line order -- NOT sorted by pmid. This is fully deterministic
    for a fixed `paths` and fixed source files, but a caller that needs
    pmid-sorted access (e.g. a searchsorted-based join against another
    pmid-keyed array) must argsort pmids.npy itself; nothing here does that
    sort, and re-sorting ~27M rows externally just to get a sorted-on-disk
    corpus buys nothing an in-memory argsort doesn't already give a reader.
    Recorded in the manifest as `manifest["row_order"] = "file_seq,line_no"`
    so this contract is discoverable without reading this docstring.
    """
    corpus_dir = Path(corpus_dir)
    chunk_dir = corpus_dir / CHUNK_DIRNAME
    chunk_dir.mkdir(parents=True, exist_ok=True)

    # Phase A: parse. chunk_paths/deleted_paths are derived up front (never
    # from _write_source_chunk's return value) so their order always matches
    # `paths`/file_seq regardless of what order phase A actually parses in.
    chunk_paths = []
    deleted_paths = []
    pending = []
    for path in paths:
        chunk_path, deleted_path = _chunk_paths_for(path, chunk_dir)
        chunk_paths.append(chunk_path)
        deleted_paths.append(deleted_path)
        if not (chunk_path.exists() and deleted_path.exists()):
            pending.append(path)

    if parse_workers > 1 and pending:
        total = len(pending)
        done = 0
        print(f"build_pubmed: parsing {total} file(s) with {parse_workers} workers ...")
        with ProcessPoolExecutor(max_workers=parse_workers) as pool:
            futures = [pool.submit(_write_source_chunk, path, chunk_dir) for path in pending]
            for future in as_completed(futures):
                future.result()  # re-raise a worker's exception here, not silently at shutdown
                done += 1
                print(f"build_pubmed: parsed {done}/{total} files")
    else:
        for path in pending:
            _write_source_chunk(path, chunk_dir)

    # Phase B: pointer-scan (sequential, `paths` order -- see docstring).
    winners = {}  # pmid(int) -> (file_seq, line_no)
    deleted_pmids = set()  # pmid(int)

    for file_seq, (chunk_path, deleted_path) in enumerate(zip(chunk_paths, deleted_paths)):
        with open(chunk_path, "r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle):
                line = line.strip()
                if not line:
                    continue
                pmid = int(json.loads(line)["id"])
                winners[pmid] = (file_seq, line_no)
                deleted_pmids.discard(pmid)  # a real record supersedes any earlier deletion

        with open(deleted_path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                pmid = json.loads(line)["pmid"]
                deleted_pmids.add(pmid)
                winners.pop(pmid, None)  # a deletion supersedes any earlier record

    by_file = {}
    for pmid, (file_seq, line_no) in winners.items():
        by_file.setdefault(file_seq, {})[line_no] = pmid

    # by_file now holds everything pass 2 needs (grouped by file_seq instead
    # of flat by pmid) -- free winners here, before the pass-2 write loop
    # that runs for the rest of this function, rather than after it. At real
    # scale (~30M winning pmids) winners and by_file hold roughly the same
    # total entry count; keeping both alive simultaneously for the entire
    # multi-hour pass-2 loop would double this function's peak RAM for no
    # reason once winners itself is no longer read from.
    winning_count = len(winners)
    del winners

    merged_dir = corpus_dir / MERGED_DIRNAME
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged_path = merged_dir / "pubmed_merged.jsonl"

    kept = 0
    empty_filtered = 0
    with open(merged_path, "w", encoding="utf-8") as merged_out:
        for file_seq, wanted_lines in sorted(by_file.items()):
            with open(chunk_paths[file_seq], "r", encoding="utf-8") as handle:
                for line_no, line in enumerate(handle):
                    if line_no not in wanted_lines:
                        continue
                    row = json.loads(line)
                    if not (row.get("title") or "").strip() or not (row.get("content") or "").strip():
                        empty_filtered += 1
                        continue
                    merged_out.write(json.dumps(row) + "\n")
                    kept += 1

    print(
        f"build_pubmed: {winning_count} winning pmids, {len(deleted_pmids)} deleted, "
        f"{kept} kept ({empty_filtered} filtered for empty title/abstract) -> {merged_path}"
    )

    manifest = CorpusStore.build([merged_path], corpus_dir, source_name="pubmed")
    manifest["deleted_pmids"] = len(deleted_pmids)
    manifest["medrag_port_of"] = MEDRAG_PORT_OF
    # See build_pubmed's docstring "Row-order contract" -- rows are written
    # in (file_seq, line_no) order, not sorted by pmid.
    manifest["row_order"] = "file_seq,line_no"
    write_manifest(corpus_dir, manifest)

    # Ephemeral: not part of the persisted manifest.json (added to the
    # in-memory dict only after the write_manifest call above), here purely
    # so main()'s "deleted pmid absent from pmids.npy" gate check doesn't
    # have to re-derive a deleted pmid by re-scanning every chunk's sidecar.
    manifest["_deleted_pmid_sample"] = next(iter(deleted_pmids), None)
    return manifest


# --------------------------------------------------------------------------
# Download loop -- resumable: .part + os.replace, .md5 verify, .done marker
# --------------------------------------------------------------------------


def _fetch_text(url: str, timeout: float = 60.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="replace")


def _md5_of_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_md5_sidecar(text: str) -> str:
    """NCBI's .md5 sidecar format is `MD5(filename)= hexdigest` (verified
    live against https://ftp.ncbi.nlm.nih.gov/pubmed/updatefiles/*.md5).
    Falls back to the first 32-hex-char token found, for robustness against
    minor format drift, rather than raising on a format we didn't predict."""
    match = _MD5_HEX_RE.search(text)
    if not match:
        raise ValueError(f"no md5 hex digest found in sidecar content: {text!r}")
    return match.group(1).lower()


def download_file(url: str, dest: Path, *, verify_md5: bool = True) -> bool:
    """Resumable single-file download: url -> dest.

    dest.name + ".done" existing (alongside dest itself) means a prior run
    already downloaded AND verified this file -- skip outright. Otherwise
    download to dest.name + ".part", verify against url + ".md5" (raising,
    deleting the partial file, on any mismatch or fetch failure -- integrity
    over silent partial progress), then os.replace() into dest and write the
    .done marker. Returns True iff a download actually happened this call.
    """
    dest = Path(dest)
    done_marker = dest.with_name(dest.name + ".done")
    if done_marker.exists() and dest.exists():
        return False

    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_name(dest.name + ".part")

    with urllib.request.urlopen(url, timeout=120) as response, open(part_path, "wb") as out:
        shutil.copyfileobj(response, out)

    if verify_md5:
        try:
            expected = _parse_md5_sidecar(_fetch_text(url + ".md5"))
        except (urllib.error.URLError, ValueError) as error:
            part_path.unlink(missing_ok=True)
            raise RuntimeError(f"could not fetch/parse md5 sidecar for {url}: {error}") from error
        actual = _md5_of_file(part_path)
        if actual != expected:
            part_path.unlink(missing_ok=True)
            raise RuntimeError(f"MD5 mismatch for {url}: expected {expected}, got {actual}")

    os.replace(part_path, dest)
    done_marker.write_text("ok", encoding="utf-8")
    return True


def _baseline_filename(seq: int) -> str:
    return f"pubmed{YEAR_CODE}n{seq:04d}.xml.gz"


def list_baseline_files() -> list:
    return [_baseline_filename(seq) for seq in range(1, BASELINE_FILE_COUNT + 1)]


def list_update_files(cutoff: str) -> list:
    return cutoff_updatefiles(_fetch_text(UPDATE_URL), cutoff)


def download_all(root: Path, cutoff: str) -> list:
    """Download baseline (all BASELINE_FILE_COUNT files) + cutoff-filtered
    updatefiles into root/"pubmed"/"raw"/. Returns local Paths in
    baseline-then-update, ascending order -- exactly the order build_pubmed
    requires for correct last-wins merge semantics."""
    raw_dir = Path(root) / "pubmed" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    paths = []
    for name in list_baseline_files():
        dest = raw_dir / name
        download_file(BASELINE_URL + name, dest)
        paths.append(dest)

    for name in list_update_files(cutoff):
        dest = raw_dir / name
        download_file(UPDATE_URL + name, dest)
        paths.append(dest)

    return paths


def pick_sentinels() -> list:
    """One live esearch call -- 3 recent PMIDs to sanity-check are present
    in the finished build's pmids.npy, from a source independent of the FTP
    mirror. Only called when --pick-sentinels is passed (network, and only
    meaningful once the build's cutoff window has real data behind it)."""
    payload = json.loads(_fetch_text(SENTINEL_URL))
    idlist = payload.get("esearchresult", {}).get("idlist", [])
    return [int(pmid) for pmid in idlist]


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoff", default=CUTOFF)
    parser.add_argument("--root", type=Path, default=resolve_root())
    parser.add_argument(
        "--pick-sentinels",
        action="store_true",
        help="one live esearch call to pick 3 recent-PMID sentinels before building (skippable offline)",
    )
    parser.add_argument(
        "--parse-workers",
        type=int,
        default=1,
        help="pass-1 parse parallelism: ProcessPoolExecutor worker count for phase A (default 1 = sequential)",
    )
    return parser.parse_args()


def main() -> dict:
    args = _parse_args()
    root = args.root
    corpus_dir = root / "pubmed"

    print(f"downloading baseline (1-{BASELINE_FILE_COUNT}) + updatefiles through {args.cutoff} ...")
    paths = download_all(root, args.cutoff)
    baseline_names = [p.name for p in paths if _is_baseline_name(p.name)]
    update_names = [p.name for p in paths if not _is_baseline_name(p.name)]
    print(f"downloaded/verified {len(baseline_names)} baseline files, {len(update_names)} update files")

    sentinels = None
    if args.pick_sentinels:
        sentinels = pick_sentinels()
        print(f"sentinels picked: {sentinels}")

    print("building merged pubmed corpus (pass 1 chunk + pass 2 materialize) ...")
    manifest = build_pubmed(paths, corpus_dir, parse_workers=args.parse_workers)
    deleted_sample = manifest.pop("_deleted_pmid_sample", None)

    manifest["baseline_files"] = len(baseline_names)
    manifest["update_files"] = update_names
    manifest["cutoff"] = args.cutoff
    manifest["md5_verified"] = True
    if sentinels is not None:
        manifest["sentinels"] = sentinels
    write_manifest(corpus_dir, manifest)

    rows = manifest["rows"]
    print(f"pubmed: {rows} rows ({manifest['deleted_pmids']} deleted pmids dropped)")

    floor_ok = rows >= HARD_FLOOR_ROWS
    range_ok = EXPECTED_ROWS_LOW <= rows <= EXPECTED_ROWS_HIGH
    print(f"GATE rows_hard_floor[>={HARD_FLOOR_ROWS}]: rows={rows} -> {'PASS' if floor_ok else 'FAIL'}")
    print(
        f"GATE rows_expected_range[{EXPECTED_ROWS_LOW}-{EXPECTED_ROWS_HIGH}]: rows={rows} -> "
        f"{'PASS' if range_ok else 'OUTSIDE EXPECTED RANGE (investigate; not an auto-stop above the hard floor)'}"
    )
    if not floor_ok:
        raise SystemExit(f"STOP: pubmed rows={rows} below hard floor {HARD_FLOOR_ROWS}")

    if sentinels or deleted_sample is not None:
        import numpy as np

        store = CorpusStore(corpus_dir)
        pmids_arr = store.pmids()

        if sentinels:
            hits = np.isin(np.array(sentinels, dtype=np.int64), pmids_arr)
            all_present = bool(hits.all())
            print(
                f"GATE sentinels_present {sentinels}: present={hits.tolist()} -> "
                f"{'PASS' if all_present else 'FAIL'}"
            )
            if not all_present:
                raise SystemExit(f"STOP: sentinel pmids not all present in pmids.npy: {sentinels}")

        if deleted_sample is not None:
            is_absent = not bool(np.isin(np.array([deleted_sample], dtype=np.int64), pmids_arr)[0])
            print(f"GATE deleted_pmid_absent[{deleted_sample}]: -> {'PASS' if is_absent else 'FAIL'}")
            if not is_absent:
                raise SystemExit(f"STOP: deleted pmid {deleted_sample} unexpectedly present in pmids.npy")

    return manifest


if __name__ == "__main__":
    main()
