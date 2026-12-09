"""make_box_scripts.py -- writes box_setup_cov.sh and serve_cov.sh next to this file.

They are the box scripts of runs/ablation_nocov_nopb/scripts (GiGPO nocov checkpoint, vLLM 0.27.1, the search
server with the four corpora) pointed at the GiGPO checkpoint WITH coverage. Only the checkpoint, its folder on
the box, its served name and the script names change; every replacement must hit, or nothing is written. The
originals are read, never edited.
"""
from __future__ import annotations

import difflib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "ablation_nocov_nopb" / "scripts"          # runs/ablation_nocov_nopb/scripts

REPO = "andyjoecn/TrustMed-RL-gigpo-seed2-v7-Qwen3VL-8B"           # public; the paper's "Full" row (GiGPO with coverage)
REV = "e820cc8c15c6d07d704386b5951396d89e61bf37"
ARM = "qwen3-vl-8b-gigpo-seed2-v7-s256"
CORPUS = "Trustmed-RL/trustmed-medical-retrieval"                 # public: pubmed + wikipedia of the search corpus

SETUP = [
    ("# box_setup.sh -- rented-box setup for the nocov / no-post-baseline-findings run.",
     "# box_setup_cov.sh -- rented-box setup for the GiGPO doctor WITH coverage (nogate_cov_20261204).\n"
     "# Made by make_box_scripts.py from runs/ablation_nocov_nopb/scripts/box_setup.sh: only the checkpoint, its\n"
     "# folder on the box and its served name differ.", 1),
    ("bash box_setup.sh ", "bash box_setup_cov.sh ", 7),
    ("global_step_256 of the nocov checkpoint", "global_step_256 of the with-coverage checkpoint", 1),
    ("REPO=andyjoecn/TrustMed-RL-gigpo-seed2-v7-nocov-Qwen3VL-8B", "REPO=" + REPO, 1),
    ("REV=a45422e28e62d59a61a99d9fc82a57b875c66bc1", "REV=" + REV, 1),
    ("CKPT=$W/ckpts/gigpo_seed2_v7_nocov", "CKPT=$W/ckpts/gigpo_seed2_v7_cov", 1),
    ("ARM=qwen3-vl-8b-gigpo-seed2-v7-nocov-s256", "ARM=" + ARM, 1),
    ('"$W/scripts/serve_nocov.sh" > "$LOG/serve_nocov.out"', '"$W/scripts/serve_cov.sh" > "$LOG/serve_cov.out"', 1),
    # Amber 2026-12-04 05:42 EST: "use https://huggingface.co/datasets/Trustmed-RL/trustmed-medical-retrieval" --
    # the public half of the corpus (pubmed + wikipedia) is pulled under that name (the same commit, a89cc17c, and
    # the same 26 files as the name pull_prebuilt.sh defaults to). If the pull stalls on its last big file, as it
    # did that day after ~100 GB: box_corpus_finish.sh.
    ("    PYTHON=$W/dlenv/bin/python HF_WORKERS=16 bash $W/search/pull_prebuilt.sh",
     "    PUBLIC_REPO=" + CORPUS + " PYTHON=$W/dlenv/bin/python HF_WORKERS=16 bash $W/search/pull_prebuilt.sh", 1),
]
SERVE = [
    ("rendered by baselines/serve.py; edit the matrix, not this file",
     "made by make_box_scripts.py from runs/ablation_nocov_nopb/scripts/serve_nocov.sh (same serve line)", 1),
    ("gigpo_seed2_v7_nocov", "gigpo_seed2_v7_cov", 1),
    ("qwen3-vl-8b-gigpo-seed2-v7-nocov-s256", ARM, 3),
]


def make(source: str, target: str, swaps: list) -> bool:
    old = (SRC / source).read_text(encoding="utf-8").replace("\r\n", "\n")
    new = old
    for find, put, times in swaps:
        if new.count(find) != times:
            print(f"{source}: expected {times} x {find!r}, found {new.count(find)}: nothing written")
            return False
        new = new.replace(find, put)
    if "nocov" in new.replace("ablation_nocov_nopb", "").replace("serve_nocov.sh (same serve line)", ""):
        print(f"{target}: the word nocov is still in it: nothing written")
        return False
    (HERE / target).write_text(new, encoding="utf-8", newline="\n")
    changed = [d for d in difflib.unified_diff(old.split("\n"), new.split("\n"), source, target, lineterm="", n=0)
               if d[:1] in "+-" and not d.startswith(("---", "+++"))]
    print(f"{target}: written, {len(changed)} changed lines")
    for d in changed:
        print("   ", d[:200])
    return True


if __name__ == "__main__":
    ok = make("box_setup.sh", "box_setup_cov.sh", SETUP) and make("serve_nocov.sh", "serve_cov.sh", SERVE)
    sys.exit(0 if ok else 1)
