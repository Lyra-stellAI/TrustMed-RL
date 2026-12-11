"""Read/write manifest.json for a local_corpus corpus directory.

Every corpus build (CorpusStore.build, plus the index/embedding builders in
later tasks) records its counts, source snapshot identifiers, and build
provenance here. The write is a tmp-file-then-os.replace so a process killed
mid-write (large corpus builds run for hours) never leaves a reader observing
a half-written manifest.json -- os.replace is atomic on both POSIX and
Windows (unlike a plain open("w") over the target, which truncates first).
"""

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

MANIFEST_NAME = "manifest.json"


def write_manifest(corpus_dir: Path, payload: dict) -> None:
    """Atomically write ``payload`` (plus a fresh "written_at" ISO-8601 UTC
    timestamp) to ``corpus_dir/manifest.json``. Creates corpus_dir if absent.
    """
    corpus_dir = Path(corpus_dir)
    corpus_dir.mkdir(parents=True, exist_ok=True)

    data = dict(payload)
    data["written_at"] = datetime.now(timezone.utc).isoformat()

    fd, tmp_name = tempfile.mkstemp(prefix=".manifest-", suffix=".tmp", dir=corpus_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)
        os.replace(tmp_name, corpus_dir / MANIFEST_NAME)
    except BaseException:
        try:
            os.remove(tmp_name)
        except OSError:
            pass
        raise


def read_manifest(corpus_dir: Path) -> dict:
    """Return the parsed manifest.json for corpus_dir, or {} when the corpus
    has not been built yet (no manifest written)."""
    path = Path(corpus_dir) / MANIFEST_NAME
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)
