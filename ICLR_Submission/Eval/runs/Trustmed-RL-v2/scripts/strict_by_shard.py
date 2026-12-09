#!/usr/bin/env python
"""strict_by_shard.py RUN_DIR -- check_strict.py of the code copy on every shard of a sharded run, one after the
other, and their counts added up.

check_strict.py (strict mode and the decision model, checked from the run's own files against the rule) keeps every
prompt of the folder it reads in memory. The merged dialogue.jsonl of the whole test set is several GB; a shard is a
sixth of it. Each shard's own output is kept in RUN_DIR/reports/strict_check_s<i>.txt. Exit 1 when a shard fails.

    python -B scripts/strict_by_shard.py runs/testset_2706
"""
import collections
import re
import subprocess
import sys
from pathlib import Path

V2 = Path(__file__).resolve().parents[1]
CHECK = (V2 / "code" / "ICLR_Submission" / "Eval" / "runs" / "staged_hospital_1023" / "nogate_cov_20261204"
         / "scripts" / "check_strict.py")
COUNT = re.compile(r"^ {3}(.{48}) +(\d+)$")
ANSWER = re.compile(r"^ {3}(\S.*?)\s+answers\s+(\d+)\s+decision model asked\s+(\d+)$")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    run = Path(sys.argv[1]).resolve()
    (run / "reports").mkdir(exist_ok=True)
    tot: collections.Counter = collections.Counter()
    order: list[str] = []
    ans: collections.Counter = collections.Counter()
    asked: collections.Counter = collections.Counter()
    bad = 0
    head = ""
    for d in sorted((p for p in (run / "shards").glob("s*") if p.is_dir() and p.name[1:].isdigit()), key=lambda p: int(p.name[1:])):
        p = subprocess.run([sys.executable, "-B", str(CHECK), str(d)], capture_output=True, text=True, encoding="utf-8", errors="replace")
        text = (p.stdout or "") + (p.stderr or "")
        (run / "reports" / f"strict_check_{d.name}.txt").write_text(text, encoding="utf-8")
        lines = text.split("\n")
        head = head or next((x for x in lines if x.startswith("launcher.json:")), "")
        verdict = "all checks passed" if "all checks passed" in text else next((x for x in lines if x.startswith("FAILED")), f"rc={p.returncode}")
        starts = next((x.strip() for x in lines if x.startswith("launcher starts:")), "")
        bad += verdict != "all checks passed"
        print(f"{d.name}: {verdict}   {starts}")
        for x in lines:
            m = COUNT.match(x)
            if m:
                k = m.group(1).rstrip()
                if k not in tot:
                    order.append(k)
                tot[k] += int(m.group(2))
                continue
            m = ANSWER.match(x)
            if m:
                ans[m.group(1)] += int(m.group(2)); asked[m.group(1)] += int(m.group(3))
    print(head)
    print("\nall shards added up:")
    for k in order:
        print(f"   {k:<48} {tot[k]:>8}")
    print("\ndoctor workup answers by action kind, and how often the decision model was asked for that kind:")
    for k, n in ans.most_common():
        print(f"   {k:<26} answers {n:>7}   decision model asked {asked[k]:>7}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
