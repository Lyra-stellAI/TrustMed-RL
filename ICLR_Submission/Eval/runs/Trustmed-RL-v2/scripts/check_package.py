"""check_package.py DIR PREFIX [ROOT_INSIDE] -- what traced launcher processes opened and loaded under the repository.

A run started with PYTHONPATH=scripts/trace_site and TRACE_OPEN_FILE=DIR/PREFIX writes one file per process,
DIR/PREFIX.<pid>. This lists, by folder, the files of the repository those processes opened and the modules they
loaded; with ROOT_INSIDE (this folder), everything outside it is listed as a LEAK. The pictures of the cases
(ICLR_Submission/Image) are data and are expected there; _classes.py and _ops.py are names torch reports without a
folder, not files of the repository."""
import sys
from collections import Counter, defaultdict
from pathlib import Path

d, prefix = Path(sys.argv[1]), sys.argv[2]
inside = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else None
REPO = Path("D:/Trustmed-RL").resolve()
rows = set()
for f in d.glob(prefix + ".*"):
    for line in f.open(encoding="utf-8"):
        kind, _, path = line.rstrip("\n").partition("\t")
        rows.add((kind, path))
by = defaultdict(set)
for kind, path in rows:
    try:
        p = Path(path).resolve()
    except (OSError, ValueError):
        continue
    try:
        rel = p.relative_to(REPO)
    except ValueError:
        continue
    by[kind].add(rel.as_posix())
out = d / (prefix + ".repo_files.txt")
with out.open("w", encoding="utf-8") as f:
    for kind in sorted(by):
        for rel in sorted(by[kind]):
            f.write(f"{kind}\t{rel}\n")
print(f"{len(rows)} traced rows; under the repository: " + ", ".join(f"{k} {len(v)}" for k, v in sorted(by.items())), "->", out)
for kind in sorted(by):
    c = Counter()
    for rel in by[kind]:
        parts = rel.split("/")
        c["/".join(parts[:-1])] += 1
    print(f"-- {kind}")
    for folder, n in sorted(c.items()):
        print(f"   {n:5d}  {folder}")
if inside is not None:
    rel_in = inside.relative_to(REPO).as_posix().lower()
    leaks = sorted((k, r) for k in by for r in by[k] if not r.lower().startswith(rel_in + "/"))
    print(f"outside {rel_in}: {len(leaks)}")
    for k, r in leaks[:80]:
        print("   LEAK", k, r)
