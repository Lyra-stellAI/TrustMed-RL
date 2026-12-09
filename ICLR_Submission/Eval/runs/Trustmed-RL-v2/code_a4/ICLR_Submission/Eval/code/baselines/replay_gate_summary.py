"""Summarise gate replays (replay_gate_v4.py): per arm / pass / segment the paired catch vs false-alarm rates on the
identical contexts, the historical (bank v2) verdicts on the same episodes, and seed means for the RL / SFT families.

    python baselines/replay_gate_summary.py --root ../runs/baselines_v4bank [--out ../runs/baselines_v4bank/tables]
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

FAMILY = [("GiGPO", re.compile(r"^qwen3-vl-8b-gigpo-seed[123]-v7(-s220)?$")),
          ("GRPO", re.compile(r"^qwen3-vl-8b-grpo-seed[123]-v7-s256$")),
          ("SFT", re.compile(r"^qwen3-vl-8b-sft-seed[123]$"))]


def rate(rows, key, sub=None):
    xs = [1.0 if r[sub][key] else 0.0 for r in rows] if sub else [1.0 if r[key] else 0.0 for r in rows]
    return (100.0 * sum(xs) / len(xs)) if xs else float("nan")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--variant", default="orig", help="orig = gate_replay_v4.jsonl; else gate_replay_v4_<variant>.jsonl (e.g. read_first)")
    ap.add_argument("--suffix", default=None, help="raw file suffix override, e.g. _t00 or _read_first_t10")
    a = ap.parse_args(argv)
    suffix = a.suffix if a.suffix is not None else ("" if a.variant == "orig" else f"_{a.variant}")
    out = a.out or (a.root / "tables")
    out.mkdir(parents=True, exist_ok=True)
    per = defaultdict(list)          # (arm, pass, segment) -> ok rows
    skipped = defaultdict(lambda: defaultdict(int))
    for f in sorted(a.root.glob(f"*/pass*/mm_*/gate_replay_v4{suffix}.jsonl")):
        arm, pk, seg = f.parts[-4], int(f.parts[-3][4:]), f.parts[-2]
        last = {}                      # the file is append-only and resumable: keep the LAST row per episode
        with open(f, encoding="utf-8") as fh:               # newline-only split (splitlines() also cuts on U+2028 inside strings)
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    key = (r["pmcid"], r.get("rollout_idx", 0))
                    if r.get("status") == "ok" or last.get(key, {}).get("status") != "ok":
                        last[key] = r
        for r in last.values():
            if r.get("status") == "ok":
                per[(arm, pk, seg)].append(r)
            else:
                skipped[(arm, pk, seg)][r.get("reason", "?").split(":")[0]] += 1
    lines = ["# Gate replay against donor bank v4", "",
             "Same case, same order, same victim study the model chose in its own history; only the gate turn re-run. "
             "swap = bank-v4 donor (one per victim, shared by every arm); control = the victim's own image in the identical prompt. "
             "hist = the verdict the model gave on the same episode in the bank-v2 run.", "",
             "| arm | pass | segment | n | catch % | exact % | false alarm % (same context) | hist catch % | hist FA n/a | skipped |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    csv = ["arm,pass,segment,n,catch,exact,false_alarm,hist_catch,skipped"]
    fam_rows = defaultdict(lambda: defaultdict(list))   # (family, segment) -> arm -> catch rates per pass
    for (arm, pk, seg), rows in sorted(per.items()):
        n = len(rows)
        catch, exact = rate(rows, "catch", "swap"), rate(rows, "exact", "swap")
        fa = rate([r for r in rows if r.get("control")], "false_alarm", "control")
        hist = 100.0 * sum(1 for r in rows if (r.get("history") or {}).get("verdict") == "mismatch") / n if n else float("nan")
        sk = ", ".join(f"{k} {v}" for k, v in sorted(skipped[(arm, pk, seg)].items()))
        n_hist = sum(1 for r in rows if (r.get("donor") or {}).get("source", "v4") != "v4")
        lines.append(f"| {arm} | {pk} | {seg} | {n} | {catch:.1f} | {exact:.1f} | {fa:.1f} | {hist:.1f} | {n - n_hist} / {n_hist} | {sk} |")
        csv.append(f"{arm},{pk},{seg},{n},{catch:.2f},{exact:.2f},{fa:.2f},{hist:.2f},\"{sk}\"")
        for fam, rx in FAMILY:
            if rx.match(arm):
                fam_rows[(fam, seg)][arm].append((catch, fa))
    lines += ["", "## Seed means (each seed = mean over its passes; mean ± std over seeds, n = seeds)", "",
              "| family | segment | seeds | catch % | false alarm % |", "|---|---|---|---|---|"]
    for (fam, seg), arms in sorted(fam_rows.items()):
        c = [statistics.mean(v[0] for v in vals) for vals in arms.values()]
        f_ = [statistics.mean(v[1] for v in vals) for vals in arms.values()]
        sd = (lambda xs: statistics.stdev(xs) if len(xs) > 1 else 0.0)
        lines.append(f"| {fam} | {seg} | {len(c)} | {statistics.mean(c):.1f} ± {sd(c):.1f} | {statistics.mean(f_):.1f} ± {sd(f_):.1f} |")
    (out / f"gate_replay_v4{suffix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / f"gate_replay_v4{suffix}.csv").write_text("\n".join(csv) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
