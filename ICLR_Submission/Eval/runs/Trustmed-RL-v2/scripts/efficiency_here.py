#!/usr/bin/env python
"""efficiency_here.py RUN [RUN ...] [--same-as REF] [--xlsx FILE] -- scripts/efficiency.py of the code copy (accuracy,
and what the workup turns bought) on a run of THIS folder.

efficiency.py looks for a run under the runs/ folder next to it; here a run name is looked for in runs/ of this
folder first, and in the repository's folder of the earlier runs
(Eval/runs/staged_hospital_1023/nogate_cov_20261204/runs) when it is not here. So

    python -B scripts/efficiency_here.py testset_2706 --same-as testset_1023 --xlsx runs/testset_2706/reports/efficiency.xlsx

shows the run of the whole test set whole, and in two parts: the 1,023 cases the run of 2026-12-04 held, and the rest.
Nothing of efficiency.py is changed: only where it finds a run. No model is called; frozen test cases, counting only.
"""
import sys
from pathlib import Path

V2 = Path(__file__).resolve().parents[1]
S = V2 / "code" / "ICLR_Submission" / "Eval" / "runs" / "staged_hospital_1023" / "nogate_cov_20261204" / "scripts"
REPO_RUNS = V2.parent / "staged_hospital_1023" / "nogate_cov_20261204" / "runs"
sys.dont_write_bytecode = True
sys.path.insert(0, str(S))
import efficiency as E          # noqa: E402


def _root(name: str) -> Path:
    here = V2 / "runs" / name
    return here if here.is_dir() else REPO_RUNS / name


def run_dir(name: str, arm: str):
    snap = _root(name) / "_snap" / arm
    return snap, snap / "pass0" / "clean"


def live_dir(name: str, arm: str) -> Path:
    return _root(name) / arm / "pass0" / "clean"


E.run_dir, E.live_dir = run_dir, live_dir
if __name__ == "__main__":
    sys.exit(E.main())
