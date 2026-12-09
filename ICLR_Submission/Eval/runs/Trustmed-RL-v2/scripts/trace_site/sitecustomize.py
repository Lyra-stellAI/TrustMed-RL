"""sitecustomize.py -- when TRACE_OPEN_FILE is set, every file this Python process opens and every module it loads
is written to that file when the process ends. Python imports a module of this name by itself at start when its
folder is on PYTHONPATH, so no line of the traced program changes:

    PYTHONPATH=<this folder> TRACE_OPEN_FILE=<out.txt> python -B launcher.py ...

Used by scripts/check_package.py to prove that a run of code/ reads no code of the repository outside this folder.
Lines: "open<TAB>path", "db<TAB>path" (sqlite3.connect), "module<TAB>file". Files read by compiled libraries
without Python's open (pyarrow reading a .parquet) are not seen: check_package.py lists those from the sources."""
import atexit
import os
import sys

_out = os.environ.get("TRACE_OPEN_FILE")
if _out:
    _seen: set = set()

    def _hook(event, args):
        if event == "open":
            path = args[0]
            if isinstance(path, bytes):
                path = path.decode("utf-8", "replace")
            if isinstance(path, str):
                _seen.add(("open", path))
        elif event == "sqlite3.connect" and args and isinstance(args[0], str):
            _seen.add(("db", args[0]))

    sys.addaudithook(_hook)

    def _dump():
        rows = sorted(_seen)
        rows += sorted(("module", f) for f in {getattr(m, "__file__", None) for m in list(sys.modules.values())} if f)
        with open(f"{_out}.{os.getpid()}", "w", encoding="utf-8") as f:
            for kind, path in rows:
                f.write(f"{kind}\t{path}\n")

    atexit.register(_dump)
