"""Step 2/12 (raw sources) -- StatPearls tarball download from NCBI litarch.

Fetches NCBI Bookshelf's litarch package index (`file_list.csv`), locates the
StatPearls `.tar.gz` package in it, and downloads that package resumably to
`--out` (default `<root>/statpearls_src/statpearls.tar.gz`) -- which is exactly
where step 4 (corpus_build_statpearls.py) looks for it by default. The package
path is NEVER hardcoded: litarch stores every package under a two-level
content-hash prefix (e.g. `3d/12/statpearls_NBK430685.tar.gz`) that changes
when NCBI re-publishes, so the index is the only stable way to find it. ~1.9 GB
as of 2026-08; a few minutes on a fast link.

Example:
    export NCBI_EMAIL="you@your-institution.example"
    python scripts/ICLR2027submission/download_statpearls.py --root ./Dataset/local_corpus
    python scripts/ICLR2027submission/download_statpearls.py --out /data/statpearls.tar.gz

Pipeline position: second, right after step 1. Nothing depends on it except
step 4 (corpus_build_statpearls.py), which cannot run without the tarball.

--------------------------------------------------------------------------
Resumability contract (same idiom as corpus_build_pubmed_baseline.download_file
and embeds_join_ncbi.download_file, with byte-range resume added because this
is ONE ~1.9 GB object rather than 1,557 small ones):

  - `<out>.done` present alongside `<out>` means a prior run downloaded AND
    size-checked this file -- skip outright, no network call at all.
  - Otherwise the transfer lands in `<out>.part`, and the URL those bytes came
    from is recorded next to it in `<out>.part.src`. An existing `.part` is
    RESUMED via an HTTP `Range: bytes=N-` request ONLY when its `.src` matches
    the URL this run resolved; otherwise the prefix belongs to a different
    archive (NCBI republished under a new content-hash path, or `--package-path`
    changed) and appending to it would splice two archives together, so it is
    discarded and the transfer restarts from zero.
  - A server that answers 200 instead of 206 (i.e. ignored the range) likewise
    restarts rather than silently appending a second full copy.
  - `.part` is only `os.replace`d into `<out>` after the byte count matches
    what the server said it would send AND clears the size floor below. A short
    transfer leaves the `.part` exactly where it is, so the next run resumes it
    instead of restarting.

There is no checksum to verify against: unlike `pubmed/baseline/`, NCBI's
litarch directory publishes no per-file `.md5` sidecars. The length check
above plus step 4's own row-count gate (240k-360k paragraph snippets) are what
catch a truncated or corrupt archive.
"""

import argparse
import csv
import io
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path, PurePosixPath

# parents[2], not [1] as in scripts/: this copy sits one directory deeper
# (scripts/ICLR2027submission/), so the repo root is two levels up. The
# bootstrap is otherwise unchanged -- every script here runs from the repo
# root exactly like the original it was copied from.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from medical_search.local_corpus import resolve_root

LITARCH_BASE_URL = "https://ftp.ncbi.nlm.nih.gov/pub/litarch/"
FILE_LIST_URL = LITARCH_BASE_URL + "file_list.csv"

# Contact address advertised in the User-Agent. Set a monitored contact per
# NCBI/WDQS etiquette -- NCBI uses it to reach the operator of a noisy client
# before throttling or blocking it:
#     export NCBI_EMAIL="you@your-institution.example"
EMAIL = os.environ.get("NCBI_EMAIL") or "anonymous@example.com"
USER_AGENT = f"medical-retrieval-corpus/1.0 ({EMAIL})"

# The column holding each package's path relative to LITARCH_BASE_URL. The
# index also carries Title / Publisher / Publication Year / Accession ID /
# Last Updated, which are printed as provenance but never matched on.
FILE_COLUMN = "File"
PACKAGE_PREFIX = "statpearls_"
PACKAGE_SUFFIX = ".tar.gz"

DEFAULT_RELPATH = Path("statpearls_src") / "statpearls.tar.gz"

# Sanity floor, not an exact expectation: the archive was ~1.9 GB in 2026-08
# and only ever grows (StatPearls adds chapters). A file materially under 1 GB
# is a truncated transfer or an NCBI-side change, and step 4 would waste a full
# tar scan discovering that -- so stop here instead.
MIN_EXPECTED_BYTES = 1_000_000_000

PROGRESS_EVERY_BYTES = 64 << 20
DOWNLOAD_CHUNK_BYTES = 1 << 20
DEFAULT_TIMEOUT = 120.0


# --------------------------------------------------------------------------
# Index parsing -- pure, no network.
# --------------------------------------------------------------------------


def find_statpearls_entry(csv_text: str) -> dict:
    """The one litarch index row describing the StatPearls package.

    Matched on the BASENAME of the `File` column (`statpearls_NBK*.tar.gz`),
    never on the full path: the two-level `xx/yy/` prefix is a content hash
    that changes whenever NCBI re-publishes the package, and matching a
    substring anywhere in the path would also catch an unrelated package that
    merely happens to hash into a directory named after one.

    Raises rather than guessing when zero or several rows match -- silently
    picking one of two candidates would make WHICH archive a corpus was built
    from unreproducible, which is precisely what this index lookup exists to
    pin down.
    """
    reader = csv.DictReader(io.StringIO(csv_text))
    if not reader.fieldnames or FILE_COLUMN not in reader.fieldnames:
        raise SystemExit(
            f"STOP: litarch index has no {FILE_COLUMN!r} column "
            f"(columns: {reader.fieldnames}); NCBI changed the index format."
        )

    matches = []
    for row in reader:
        name = PurePosixPath(str(row.get(FILE_COLUMN) or "")).name
        if name.startswith(PACKAGE_PREFIX) and name.endswith(PACKAGE_SUFFIX):
            matches.append(row)

    if not matches:
        raise SystemExit(
            f"STOP: no {PACKAGE_PREFIX}*{PACKAGE_SUFFIX} package found in {FILE_LIST_URL} -- "
            "NCBI renamed or withdrew the StatPearls litarch package."
        )
    if len(matches) > 1:
        listed = ", ".join(str(row[FILE_COLUMN]) for row in matches)
        raise SystemExit(
            f"STOP: {len(matches)} StatPearls packages in the litarch index ({listed}); "
            "pass the one you want explicitly via --package-path."
        )
    return matches[0]


def _describe(entry: dict) -> str:
    """Provenance line for the console and any run log -- which archive, which
    Bookshelf accession, and when NCBI last republished it. Every field is
    optional on purpose: the index gaining or losing a column must not take a
    download down."""
    parts = [str(entry.get(FILE_COLUMN) or "?")]
    for column in ("Accession ID", "Publication Year"):
        value = entry.get(column)
        if value:
            parts.append(f"{column}={value}")
    for column, value in entry.items():
        if column.startswith("Last Updated") and value:
            parts.append(f"last_updated={value}")
    return " ".join(parts)


# --------------------------------------------------------------------------
# Network.
# --------------------------------------------------------------------------


def _get(url: str, *, headers: dict = None, timeout: float = DEFAULT_TIMEOUT):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    return urllib.request.urlopen(request, timeout=timeout)


def fetch_file_list(url: str = FILE_LIST_URL, timeout: float = DEFAULT_TIMEOUT) -> str:
    with _get(url, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="replace")


def _expected_total(response, resume_from: int) -> int:
    """Total object size the server just committed to, or 0 when it did not
    say. For a 206 the Content-Length covers only the REMAINING bytes, so the
    already-downloaded prefix has to be added back."""
    raw = response.headers.get("Content-Length")
    if not raw:
        return 0
    try:
        length = int(raw)
    except ValueError:
        return 0
    return resume_from + length if response.status == 206 else length


def _check_size_floor(size: int, part_path: Path, url: str) -> None:
    """Refuse to promote a `.part` that is implausibly small.

    Called on EVERY path that renames `.part` into place, so the `.done` marker
    -- which claims the file was "downloaded AND size-checked" -- can never be
    written over an archive nothing ever checked. The `.part` is deliberately
    left on disk: it is a valid prefix, and the next run resumes it.
    """
    if size >= MIN_EXPECTED_BYTES:
        return
    raise SystemExit(
        f"STOP: {part_path} is {size} bytes, under the {MIN_EXPECTED_BYTES}-byte floor "
        f"for {url} -- truncated transfer or an NCBI-side change. The partial file is "
        "kept; delete it to force a clean restart."
    )


def download_resumable(url: str, dest: Path, *, timeout: float = DEFAULT_TIMEOUT) -> bool:
    """Resumable single-file download: url -> dest. See the module docstring
    for the .part/.part.src/.done/Range contract. Returns True iff bytes were
    actually transferred this call."""
    dest = Path(dest)
    done_marker = dest.with_name(dest.name + ".done")
    if done_marker.exists() and dest.exists():
        print(f"{dest} already downloaded ({dest.stat().st_size} bytes, .done present) -- skip")
        return False

    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_name(dest.name + ".part")
    src_path = part_path.with_name(part_path.name + ".src")
    resume_from = part_path.stat().st_size if part_path.exists() else 0

    if resume_from:
        # Bind the prefix to the URL it came from: resuming a .part left by a
        # DIFFERENT archive would concatenate two files into one plausible-sized,
        # silently corrupt tarball -- and litarch's content-hash paths change
        # whenever NCBI republishes, so this is a real scenario, not a
        # hypothetical one.
        recorded = src_path.read_text(encoding="utf-8").strip() if src_path.exists() else None
        if recorded != url:
            print(
                f"{part_path.name} came from {recorded or 'an unrecorded URL'}, not {url} -- "
                "discarding it and restarting from zero"
            )
            part_path.unlink(missing_ok=True)
            resume_from = 0

    headers = {"Range": f"bytes={resume_from}-"} if resume_from else {}
    try:
        response = _get(url, headers=headers, timeout=timeout)
    except urllib.error.HTTPError as error:
        if error.code == 416 and resume_from:
            # HTTP 416: the requested range starts at or past the end of the
            # object, i.e. the .part already holds every byte the server has (a
            # previous run died between its last write and the rename). Finalize
            # it -- but only after the same size floor a fresh download has to
            # clear, so a truncated prefix cannot be promoted to "complete"
            # merely because the server had nothing more to add.
            print(f"server reports {part_path} is already complete ({resume_from} bytes)")
            _check_size_floor(resume_from, part_path, url)
            os.replace(part_path, dest)
            src_path.unlink(missing_ok=True)
            done_marker.write_text("ok", encoding="utf-8")
            return False
        raise

    with response:
        total = _expected_total(response, resume_from)
        if resume_from and response.status != 206:
            # The server ignored the Range header and is about to send the
            # WHOLE object. Appending it to the existing prefix would produce a
            # silently corrupt archive, so restart the transfer instead.
            print(
                f"server ignored Range (HTTP {response.status}) -- restarting "
                f"{part_path.name} from zero instead of appending"
            )
            resume_from = 0
        mode = "ab" if resume_from else "wb"
        if resume_from:
            print(f"resuming {part_path.name} at byte {resume_from}")

        # Written before the first byte lands (and after any restart decision
        # above), so the marker always describes whatever is actually in .part.
        src_path.write_text(url, encoding="utf-8")

        written = resume_from
        next_report = written + PROGRESS_EVERY_BYTES
        with open(part_path, mode) as out:
            while True:
                block = response.read(DOWNLOAD_CHUNK_BYTES)
                if not block:
                    break
                out.write(block)
                written += len(block)
                if written >= next_report:
                    suffix = f"/{total}" if total else ""
                    print(f"  {written}{suffix} bytes", flush=True)
                    next_report = written + PROGRESS_EVERY_BYTES

    if total and written != total:
        # Deliberately leave the .part in place: it is a valid prefix and the
        # next run resumes from it. Deleting it would throw away a multi-GB
        # transfer to punish one dropped connection.
        raise RuntimeError(
            f"short transfer for {url}: got {written} bytes, server said {total}. "
            f"{part_path} kept -- re-run to resume."
        )

    _check_size_floor(written, part_path, url)
    os.replace(part_path, dest)
    src_path.unlink(missing_ok=True)
    done_marker.write_text("ok", encoding="utf-8")
    print(f"downloaded {written} bytes -> {dest}")
    return True


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def main(out: Path, *, file_list_url: str = FILE_LIST_URL, package_path: str = None,
         timeout: float = DEFAULT_TIMEOUT) -> Path:
    if package_path is None:
        print(f"fetching litarch index {file_list_url} ...")
        entry = find_statpearls_entry(fetch_file_list(file_list_url, timeout=timeout))
        package_path = str(entry[FILE_COLUMN])
        print(f"statpearls package: {_describe(entry)}")
    else:
        print(f"statpearls package: {package_path} (--package-path override, index not fetched)")

    url = LITARCH_BASE_URL + package_path.lstrip("/")
    print(f"downloading {url} -> {out}")
    download_resumable(url, out, timeout=timeout)

    size = Path(out).stat().st_size
    gate_ok = size >= MIN_EXPECTED_BYTES
    print(f"GATE tarball_size[>={MIN_EXPECTED_BYTES}]: bytes={size} -> {'PASS' if gate_ok else 'FAIL'}")
    if not gate_ok:
        raise SystemExit(
            f"STOP: {out} is {size} bytes, under the {MIN_EXPECTED_BYTES}-byte floor -- "
            "truncated transfer or an NCBI-side change. Delete it and re-run."
        )
    return Path(out)


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=resolve_root())
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="destination tarball (default <root>/statpearls_src/statpearls.tar.gz, "
        "which is where corpus_build_statpearls.py looks by default)",
    )
    parser.add_argument(
        "--file-list-url",
        default=FILE_LIST_URL,
        help="litarch package index to resolve the StatPearls path from",
    )
    parser.add_argument(
        "--package-path",
        default=None,
        help="skip the index lookup and download this litarch-relative path directly, "
        "e.g. '3d/12/statpearls_NBK430685.tar.gz' (pins an exact archive for a "
        "reproducible rebuild)",
    )
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    args = parser.parse_args()
    if args.out is None:
        args.out = args.root / DEFAULT_RELPATH
    return args


if __name__ == "__main__":
    _args = _parse_args()
    main(
        _args.out,
        file_list_url=_args.file_list_url,
        package_path=_args.package_path,
        timeout=_args.timeout,
    )
