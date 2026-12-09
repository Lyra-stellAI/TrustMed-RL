# NOTE: excluded from supplement (contains identity literals)
"""Anonymity guard for scripts/ICLR2027submission/.

The submission subfolder ships to a DOUBLE-BLIND venue, so nothing in it may
carry an author's identity: no personal email address, no account or handle, no
absolute path off an author's machine. Those leak in by accident every time
someone copies a working script over, and a human diff review is exactly the
wrong instrument for catching them -- hence this test, which reads every file
in the subfolder as text and fails naming the offending file and line.

Deliberately a TEXT scan, not an import: the copied scripts are CLI entry
points that must not be imported (and are not named `test_*`, so pytest never
collects them). Reading them as bytes also means a stray .md, .txt or .sh
dropped into the folder later is covered automatically, with no list to update.

The banned patterns are written out here, in the tests tree, on purpose -- this
file is NOT inside the scanned directory, so it cannot trip its own scan. It is
also excluded from the supplement itself (see the "Supplement manifest" section
of scripts/ICLR2027submission/README.md), which is why the literals can stay
readable rather than being obfuscated: a guard whose patterns you cannot read
is a guard nobody can audit.
"""

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SUBMISSION_DIR = REPO_ROOT / "scripts" / "ICLR2027submission"

# Every data-acquisition/build script the pipeline README documents. Listed
# explicitly so DELETING one is a test failure, not a silently smaller bundle.
EXPECTED_SCRIPTS = (
    "build_wiki_medical_titles.py",
    "download_statpearls.py",
    "corpus_build_pubmed_baseline.py",
    "corpus_build_statpearls.py",
    "corpus_download_medrag.py",
    "corpus_build_wikipedia_medical.py",
    "embeds_join_ncbi.py",
    "embeds_encode_medcpt.py",
    "index_build_bm25.py",
    "index_build_faiss.py",
    "index_recall_gate.py",
    "resolve_case_pmids.py",
)

# (label, pattern). Case-insensitive: `D:/Users/...` and `d:\users\...` are the
# same leak, and an account name retyped in another case is still that account.
BANNED_PATTERNS = (
    ("author email local-part", r"amberwxz"),
    ("author name", r"wxin\.zhan"),
    ("account/handle", r"Lyra-stellAI"),
    ("absolute user-profile path", r"[A-Za-z]:[/\\]Users[/\\]"),
    ("absolute author drive path", r"D:[/\\]TrustMed"),
    ("personal email domain", r"@gmail\.com"),
    ("author repository path", r"TrustMed-RL[/\\]"),
    # Bare codename, no path punctuation required: the working repo's name is
    # also the project's, and a paper named after it would be identified by a
    # single stray mention in a docstring or a `tool=` API parameter. The
    # patterns above all demand a trailing slash or a drive prefix, so this is
    # the one that catches prose.
    ("project codename", r"trustmed"),
)

_COMPILED = tuple((label, re.compile(pattern, re.IGNORECASE)) for label, pattern in BANNED_PATTERNS)

SKIP_DIRS = frozenset({"__pycache__", ".ipynb_checkpoints"})


def _submission_files():
    """Every regular file under the submission dir, caches and dotfiles aside,
    in a stable order so a failure report reads the same on every run."""
    return sorted(
        path
        for path in SUBMISSION_DIR.rglob("*")
        if path.is_file()
        and not any(part in SKIP_DIRS or part.startswith(".") for part in path.relative_to(SUBMISSION_DIR).parts)
    )


class SubmissionLayoutTests(unittest.TestCase):
    def test_submission_dir_exists(self):
        self.assertTrue(SUBMISSION_DIR.is_dir(), f"{SUBMISSION_DIR} is missing")

    def test_readme_exists(self):
        readme = SUBMISSION_DIR / "README.md"
        self.assertTrue(readme.is_file(), f"{readme} is missing")
        self.assertGreater(readme.stat().st_size, 0, f"{readme} is empty")

    def test_every_pipeline_script_present(self):
        missing = [name for name in EXPECTED_SCRIPTS if not (SUBMISSION_DIR / name).is_file()]
        self.assertEqual([], missing, f"missing from {SUBMISSION_DIR}: {', '.join(missing)}")

    def test_no_package_init(self):
        """No __init__.py: the copies are CLI entry points, and making the
        folder a package would put shadowing module names (`corpus_build_*`,
        `index_*`) on the import path next to the originals in `scripts/`."""
        self.assertFalse((SUBMISSION_DIR / "__init__.py").exists())

    def test_no_compiled_artifacts(self):
        """No `__pycache__` / `*.pyc` anywhere in the bundle.

        Not housekeeping -- an anonymity requirement. CPython bakes each
        module's ABSOLUTE source path into its bytecode (`co_filename`), so a
        `.pyc` left behind by so much as one local `--help` run carries the
        author's full build path into whatever gets zipped up and uploaded.
        The text scan below deliberately skips these files (they are binary and
        never shipped), which is exactly why their mere presence has to fail
        here instead.
        """
        stale = sorted(
            path.relative_to(SUBMISSION_DIR).as_posix()
            for path in SUBMISSION_DIR.rglob("*")
            if path.name == "__pycache__" or path.suffix in {".pyc", ".pyo"}
        )
        self.assertEqual(
            [],
            stale,
            "compiled artifacts embed absolute build paths and must not ship; "
            f"delete from {SUBMISSION_DIR}: {', '.join(stale)}",
        )


class SubmissionAnonymityTests(unittest.TestCase):
    def test_scan_is_not_vacuous(self):
        """A scan that walked zero files would pass every assertion below
        without reading anything -- the one way this guard could silently stop
        guarding."""
        files = _submission_files()
        self.assertGreaterEqual(
            len(files),
            len(EXPECTED_SCRIPTS) + 1,  # + README.md
            f"only {len(files)} file(s) found under {SUBMISSION_DIR}",
        )

    def test_no_identifying_strings(self):
        violations = []
        for path in _submission_files():
            text = path.read_text(encoding="utf-8", errors="replace")
            for line_no, line in enumerate(text.splitlines(), 1):
                for label, pattern in _COMPILED:
                    match = pattern.search(line)
                    if match:
                        violations.append(
                            f"{path.relative_to(REPO_ROOT).as_posix()}:{line_no}: "
                            f"{label} -- {match.group(0)!r} in {line.strip()!r}"
                        )
        self.assertEqual(
            [],
            violations,
            "ICLR double-blind violation(s) in the submission bundle:\n" + "\n".join(violations),
        )


if __name__ == "__main__":
    unittest.main()
