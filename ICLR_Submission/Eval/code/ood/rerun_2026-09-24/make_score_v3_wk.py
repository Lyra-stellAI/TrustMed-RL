"""Derive score_v3_wk.py from the 09-23 score_v3.py: same scoring, but the RUNS tree is a parameter (--runs-root, e.g.
Eval/runs_ood_wk for the 2026-09-24 orders3+search3 rerun), judge caches are read from BOTH the canonical
runs_ood/<corpus>/judge_cache{,_v3} and <runs-root>/<corpus>/judge_cache (score_ood.py writes there), new verdicts still go
to the canonical judge_cache_v3, and the tables land in <runs-root>/tables/v3 by default."""
import re
from pathlib import Path

SRC = Path(r"C:/Users/Amber/AppData/Local/Temp/claude/D--Agent/be6d21a2-36b5-49df-a7e4-800f122e1a25/scratchpad/ood_table/score_v3.py")
DST = Path(r"C:/Users/Amber/AppData/Local/Temp/claude/D--Agent/9d485f27-74f4-455a-87c5-9d9422e11a53/scratchpad/ood_rerun/score_v3_wk.py")
s = SRC.read_text(encoding="utf-8")


def rep(old, new, n=1):
    global s
    assert s.count(old) == n, (old[:60], s.count(old))
    s = s.replace(old, new)


rep("ROOT = Path('D:/TrustMed-RL/ICLR_Submission/Eval/runs_ood')\n",
    "ROOT = Path('D:/TrustMed-RL/ICLR_Submission/Eval/runs_ood')\n"
    "RUNS = ROOT            # the tree whose <corpus>/<arm>/pass*/trajectories.jsonl are scored (--runs-root)\n")
# run enumeration from RUNS
rep("    for root in (ROOT / corpus, ROOT / corpus / corpus):\n",
    "    for root in (RUNS / corpus, RUNS / corpus / corpus):\n")
# caches: read canonical old + v3 + the runs tree's own score_ood cache; write canonical v3
rep("        for cdir in (self.old, self.new):\n",
    "        extra = [RUNS / corpus / 'judge_cache'] if RUNS != ROOT else []\n"
    "        for cdir in (self.old, self.new, *extra):\n")
# CLI
rep("    ap.add_argument('--out', default=None, help='output dir (default tables/v3 for gpt-4.1-mini-v2, tables/v3_<judge> otherwise)')\n",
    "    ap.add_argument('--out', default=None, help='output dir (default tables/v3 for gpt-4.1-mini-v2, tables/v3_<judge> otherwise)')\n"
    "    ap.add_argument('--runs-root', default=None, help='runs tree to score (default the canonical runs_ood)')\n"
    "    ap.add_argument('--arms', default=None, help='comma list: score only these arms')\n")
rep("    global JUDGE, OUT\n", "    global JUDGE, OUT, RUNS\n")
rep("    JUDGE = a.judge\n    if a.out:\n        OUT = Path(a.out)\n",
    "    JUDGE = a.judge\n    if a.runs_root:\n        RUNS = Path(a.runs_root)\n"
    "    if a.out:\n        OUT = Path(a.out)\n    elif a.runs_root:\n        OUT = RUNS / ('tables/v3' if JUDGE == 'gpt-4.1-mini-v2' else f'tables/v3_{JUDGE}')\n")
rep("        runs = [r for r in arm_dirs(corpus) if r[0] not in EXCLUDE_ARMS]\n",
    "        runs = [r for r in arm_dirs(corpus) if r[0] not in EXCLUDE_ARMS]\n"
    "        if a.arms:\n            runs = [r for r in runs if r[0] in a.arms.split(',')]\n")
DST.write_text(s, encoding="utf-8")
print("wrote", DST)
