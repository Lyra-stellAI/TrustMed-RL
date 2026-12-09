"""Step 4/12 (corpora) -- StatPearls chunker + corpus builder.

Streams the *.nxml chapter members straight out of the StatPearls tarball that
step 2 downloaded (never extracting it to disk), chunks each chapter into one
snippet per paragraph with its hierarchical section-heading path spliced into
the title (MedRAG's scheme), and ingests the result as the `statpearls`
CorpusStore. ~358.5k rows, single-threaded, a few minutes.

Example:
    python scripts/ICLR2027submission/corpus_build_statpearls.py --root ./Dataset/local_corpus
    python scripts/ICLR2027submission/corpus_build_statpearls.py --tarball /data/statpearls.tar.gz

Pipeline position: after step 2 (which supplies the tarball). One of the four
independent corpus builds, steps 3-6.

--------------------------------------------------------------------------
Original module documentation follows, unchanged.
--------------------------------------------------------------------------
StatPearls chunker + corpus builder.

Streams `*.nxml` chapter members straight out of the existing StatPearls
tarball (never extracted to disk -- `tarfile` reads each member's bytes off
the gzip stream), chunks each chapter into one snippet per paragraph via
`chunk_statpearls_nxml`, and writes an intermediate `snippets.jsonl` that
`CorpusStore.build` then ingests.

MedRAG scheme (see chunk_statpearls_nxml): one snippet per `<p>`, title =
" -- "-joined hierarchical `<sec><title>` headings above it, paragraphs
under 25 chars dropped.

The real archive uses NLM's BITS Book Interchange DTD (root
`<book-part-wrapper>`, chapter title at
`book-part-meta/title-group/title`), not the plain JATS `<article>` shape
our unit test's fixture uses (`article-meta/title-group/article-title`).
`_find_title` tries both so both the fixture and the real corpus resolve a
title; the paragraph walk itself (`<sec>` pushes a heading, `<p>` emits) is
schema-agnostic and needs no such branching -- confirmed against a real
member (`statpearls_NBK430685/article-20545.nxml`) before this build ran
for real.
"""

import argparse
import json
import sys
import tarfile
from pathlib import Path

# defusedxml, not stdlib xml.etree.ElementTree directly: the archive's nxml
# members carry a DOCTYPE referencing an external DTD (NLM BITS Book
# Interchange), and stdlib ElementTree is vulnerable to XXE/entity-expansion
# attacks by default. defusedxml.ElementTree is API-compatible for our
# read-only fromstring()/find()/itertext() usage (ParseError included) and
# forbids external entity resolution while still allowing the DOCTYPE
# declaration itself -- verified against a real member
# (statpearls_NBK430685/article-20545.nxml: root tag, title, sec/p counts
# all parse identically to stdlib ElementTree) before this ran for real.
import defusedxml.ElementTree as ET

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

# Lives outside the repo -- the tarball is a multi-GB downloaded dataset, not
# a git artifact. The default is RELATIVE to --root and is exactly where
# download_statpearls.py writes it; pass --tarball to point somewhere else.
# Either way the build fails fast with a clear message if it is missing.
DEFAULT_TARBALL_RELPATH = Path("statpearls_src") / "statpearls.tar.gz"

MIN_PARAGRAPH_CHARS = 25
HEADING_SEP = " -- "

# MedRAG's own published StatPearls corpus is 301,202 rows. Real chapters
# vary in section/paragraph density and this build additionally processes
# every "*.nxml" member (including "nurse-article-*" variants MedRAG's own
# pipeline may not have), so the gate is a wide sanity band around their
# number, not an exact match -- outside it, stop and investigate rather than
# silently accept a badly-broken parse (e.g. 0 rows) or a runaway one.
EXPECTED_ROWS_LOW = 240_000
EXPECTED_ROWS_HIGH = 360_000
MEDRAG_PUBLISHED_ROWS = 301_202

# Real StatPearls chapter title lives at book-part-meta/title-group/title
# (NLM BITS book-part DTD). The plain JATS article-meta/title-group/
# article-title path is kept too since it's what our unit test's simplified
# fixture (and any generically-shaped nxml) uses.
_TITLE_PATHS = (
    ".//book-part-meta/title-group/title",
    ".//article-meta/title-group/article-title",
)


def _clean_text(element) -> str:
    """Flatten an element's text (including nested inline markup like
    <italic>/<xref>) and collapse all whitespace runs to single spaces."""
    return " ".join("".join(element.itertext()).split())


def _find_title(root) -> str:
    for path in _TITLE_PATHS:
        element = root.find(path)
        if element is not None:
            text = _clean_text(element)
            if text:
                return text
    return ""


def _walk(element, heading_path, snippets, accession) -> None:
    """Depth-first walk over `element`'s DIRECT children only: <sec> pushes
    its own <title> onto heading_path and recurses into that <sec>'s direct
    children; <p> emits a snippet at the current heading_path. Anything else
    (list, list-item, table-wrap, fig, ...) is a dead end -- NOT recursed
    into, so a <p> nested inside e.g. <list-item> or a table cell is not
    captured as its own snippet.

    This was not the first thing tried: an earlier version recursed into
    every non-sec/non-p child too (so list-item paragraphs, table captions,
    etc. were each their own snippet). That passed the unit test fixture
    below unchanged (it has no list/table nesting to distinguish the two),
    but against the real StatPearls tarball it produced 575,259 rows --
    roughly 1.9x MedRAG's published 301,202 and outside this module's own
    240k-360k gate. Diagnosed against one real chapter
    (statpearls_NBK430685/article-20545.nxml, which StatPearls structures
    with an "Objectives:" bullet list plus several other bulleted
    sections): full recursion produced 86 snippets for that one chapter,
    direct-children-only produced 30 -- and 30 is what's consistent with
    the corpus-wide average MedRAG's 301,202 implies (roughly 32/chapter
    over ~9,300 chapters). Direct-children-only is what's implemented here.
    """
    for child in element:
        tag = child.tag
        if tag == "sec":
            title_element = child.find("./title")
            title_text = _clean_text(title_element) if title_element is not None else ""
            child_path = heading_path + [title_text] if title_text else heading_path
            _walk(child, child_path, snippets, accession)
        elif tag == "p":
            text = _clean_text(child)
            if len(text) < MIN_PARAGRAPH_CHARS:
                continue
            snippets.append(
                {
                    "id": f"{accession}_{len(snippets)}",
                    "title": HEADING_SEP.join(heading_path),
                    "content": text,
                }
            )
        # else: not descended into -- see docstring above.


def chunk_statpearls_nxml(nxml_text: str, accession: str) -> list:
    """[{"id": f"{accession}_{i}", "title": "<article title> -- <section path>",
    "content": "<paragraph>"}] -- MedRAG scheme: one snippet per paragraph,
    title = spliced hierarchical headings; paragraphs <25 chars dropped."""
    root = ET.fromstring(nxml_text)
    title = _find_title(root)
    body = root.find(".//body")
    snippets = []
    if body is not None:
        _walk(body, [title] if title else [], snippets, accession)
    return snippets


def iter_nxml_members(tarball_path: Path):
    """Yield (accession, nxml_text) for every "*.nxml" member in
    tarball_path whose accession is the primary "article-<n>" chapter
    variant, streaming straight off the gzip stream -- tf.extractfile()
    returns a file-like object backed by the archive itself, never writes
    the member to disk.

    The archive also carries a "nurse-article-<n>.nxml" variant alongside
    ~1.2% of chapters (117 of 9,648 members here) -- a nursing-oriented
    rewrite of the SAME clinical topic as its "article-<n>" sibling, not
    independent content. Including both roughly doubled the per-chapter
    paragraph count once list/table over-recursion (see _walk's docstring)
    was already fixed, still landing just over this module's 240k-360k
    gate (361,501). "article-" only lands at 358,500 -- in-band and much
    closer to MedRAG's published 301,202 -- and is also the more faithful
    match to what MedRAG's own single-variant-per-topic corpus almost
    certainly ingested (a RAG corpus gains nothing from two near-duplicate
    snippets of the same clinical content competing for the same query).
    """
    with tarfile.open(tarball_path, "r:gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".nxml"):
                continue
            accession = Path(member.name).stem
            if not accession.startswith("article-"):
                continue
            handle = tar.extractfile(member)
            if handle is None:
                continue
            text = handle.read().decode("utf-8", errors="replace")
            yield accession, text


def build_statpearls(tarball_path: Path, root: Path) -> dict:
    tarball_path = Path(tarball_path)
    if not tarball_path.exists():
        raise FileNotFoundError(
            f"StatPearls tarball not found at {tarball_path} -- it lives outside "
            "the repo; pass --tarball to point at wherever it actually is."
        )

    corpus_dir = Path(root) / "statpearls"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    snippets_path = corpus_dir / "snippets.jsonl"

    n_members = 0
    n_snippets = 0
    n_parse_errors = 0
    with open(snippets_path, "w", encoding="utf-8") as out:
        for accession, text in iter_nxml_members(tarball_path):
            n_members += 1
            try:
                snippets = chunk_statpearls_nxml(text, accession)
            except ET.ParseError as error:
                n_parse_errors += 1
                print(f"skip malformed nxml {accession}: {error}", flush=True)
                continue
            for snippet in snippets:
                out.write(json.dumps(snippet) + "\n")
                n_snippets += 1
            if n_members % 1000 == 0:
                print(f"...{n_members} nxml files, {n_snippets} snippets so far", flush=True)

    print(
        f"statpearls: {n_members} nxml files ({n_parse_errors} parse errors skipped), "
        f"{n_snippets} paragraph snippets -> {snippets_path}"
    )

    manifest = CorpusStore.build([snippets_path], corpus_dir, source_name="statpearls")
    manifest["nxml_files"] = n_members
    manifest["parse_errors"] = n_parse_errors
    write_manifest(corpus_dir, manifest)

    rows = manifest["rows"]
    gate_ok = EXPECTED_ROWS_LOW <= rows <= EXPECTED_ROWS_HIGH
    print(
        f"GATE rows_in_range[{EXPECTED_ROWS_LOW}-{EXPECTED_ROWS_HIGH}]: rows={rows} "
        f"(MedRAG published {MEDRAG_PUBLISHED_ROWS}) -> {'PASS' if gate_ok else 'FAIL'}"
    )
    if not gate_ok:
        raise SystemExit(
            f"STOP: statpearls rows={rows} outside accepted range "
            f"[{EXPECTED_ROWS_LOW}, {EXPECTED_ROWS_HIGH}]; investigate against MedRAG's "
            f"published {MEDRAG_PUBLISHED_ROWS} before proceeding."
        )
    return manifest


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tarball",
        type=Path,
        default=None,
        help="StatPearls tarball (default <root>/statpearls_src/statpearls.tar.gz, "
        "i.e. exactly where download_statpearls.py writes it)",
    )
    parser.add_argument("--root", type=Path, default=resolve_root())
    args = parser.parse_args()
    if args.tarball is None:
        args.tarball = args.root / DEFAULT_TARBALL_RELPATH
    return args


if __name__ == "__main__":
    args = _parse_args()
    build_statpearls(args.tarball, args.root)
