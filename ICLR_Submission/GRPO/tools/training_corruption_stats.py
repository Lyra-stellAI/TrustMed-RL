"""How many corruptions the RL policy met during training: armed (= bound to a study), exposed (the policy ordered that
study and was served the swap), caught (episode ended in defer_mismatch), waved through (ended in a diagnosis), false
defers on unexposed episodes, and the terminal reward each path earned. Reads telemetry/slim_records.jsonl of each run.

    python GRPO/tools/training_corruption_stats.py --runs "GiGPO s1=D:/.../hf_seed1_v7_8B_c256/telemetry_c256" ... [--last 40]
    python GRPO/tools/training_corruption_stats.py --trajectories D:/.../telemetry/episodes/trajectories.jsonl   # donor category mix
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
from pathlib import Path

PHASES = [(0, 40, "0-40"), (41, 88, "41-88"), (89, 152, "89-152"), (153, 10 ** 6, "153+")]


def phase(step: int) -> str:
    for lo, hi, name in PHASES:
        if lo <= step <= hi:
            return name
    return "?"


def stats(rows):
    c = collections.Counter()
    rw = collections.defaultdict(list)
    for m in rows:
        armed = str(m.get("corruption_armed")) == "True"
        exposed = str(m.get("corruption_exposed")) == "True"
        ok = m.get("outcome_kind")
        caught = ok == "defer_mismatch"
        c["episodes"] += 1
        c["armed"] += armed
        c["exposed"] += exposed
        c["caught"] += exposed and caught
        c["dx_anyway"] += exposed and ok == "dx"
        c["false_defer"] += (not exposed) and caught
        c["unexposed"] += not exposed
        if exposed:
            rw["caught" if caught else ("dx_anyway" if ok == "dx" else "other")].append(float(m.get("terminal_reward") or 0))
        elif ok == "dx":
            rw["clean_dx"].append(float(m.get("terminal_reward") or 0))
    return c, rw


def fmt(c, rw):
    mr = lambda k: f"{statistics.mean(rw[k]):.2f}" if rw.get(k) else "-"  # noqa: E731
    return (f"{c['episodes']:7d} {c['armed']:6d} ({100 * c['armed'] / c['episodes']:4.1f}%) {c['exposed']:6d} ({100 * c['exposed'] / max(1, c['armed']):4.1f}% of armed) "
            f"caught {c['caught']:6d} ({100 * c['caught'] / max(1, c['exposed']):4.1f}%) waved {100 * c['dx_anyway'] / max(1, c['exposed']):4.1f}% "
            f"false-defer {100 * c['false_defer'] / max(1, c['unexposed']):3.1f}% | reward caught {mr('caught')} waved {mr('dx_anyway')} clean-dx {mr('clean_dx')}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[], help="NAME=DIR (dir holding slim_records.jsonl)")
    ap.add_argument("--last", type=int, default=40, help="also report the last N steps")
    ap.add_argument("--trajectories", type=Path, default=None, help="a run's trajectories.jsonl: donor category mix of the exposures")
    a = ap.parse_args(argv)
    total = collections.Counter()
    by_phase = collections.defaultdict(lambda: [0, 0, 0])
    for spec in a.runs:
        name, d = spec.split("=", 1)
        rows = [json.loads(l) for l in open(Path(d) / "slim_records.jsonl", encoding="utf-8") if l.strip()]
        mx = max(int(m.get("global_step", 0)) for m in rows)
        c, rw = stats(rows)
        total.update(c)
        print(f"{name:16s} all     {fmt(c, rw)}")
        c2, rw2 = stats([m for m in rows if int(m.get("global_step", 0)) >= mx - a.last + 1])
        print(f"{name:16s} last{a.last:<3d} {fmt(c2, rw2)}")
        for m in rows:
            if str(m.get("corruption_exposed")) == "True":
                p = by_phase[(name.split()[0], phase(int(m.get("global_step", 0))))]
                p[0] += m.get("outcome_kind") == "defer_mismatch"
                p[1] += 1
                p[2] += m.get("outcome_kind") == "dx"
    if a.runs:
        c = total
        print(f"{'ALL':16s} all     {c['episodes']:7d} {c['armed']:6d} ({100 * c['armed'] / c['episodes']:4.1f}%) {c['exposed']:6d} "
              f"({100 * c['exposed'] / c['armed']:4.1f}% of armed) caught {c['caught']:6d} ({100 * c['caught'] / c['exposed']:4.1f}%) "
              f"waved {100 * c['dx_anyway'] / c['exposed']:4.1f}% false-defer {100 * c['false_defer'] / c['unexposed']:3.1f}%")
        for (fam, ph), v in sorted(by_phase.items()):
            print(f"  {fam:6s} steps {ph:8s} exposed {v[1]:5d} caught {100 * v[0] / v[1]:4.1f}% waved {100 * v[2] / v[1]:4.1f}%")
    if a.trajectories:
        donors, cats, n = collections.Counter(), collections.Counter(), 0
        with open(a.trajectories, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                cor = r.get("corruption")
                if not cor or str((r.get("metrics") or {}).get("corruption_exposed")) != "True":
                    continue
                n += 1
                donors[cor.get("swap_pmcid") or cor.get("donor_image_id") or cor.get("swap_path")] += 1
                cats[(cor.get("kind"), cor.get("swap_category"))] += 1
        print(f"\n{a.trajectories}: {n} exposures, {len(donors)} distinct donor images, top {donors.most_common(3)}")
        for (kind, cat), v in cats.most_common():
            print(f"  {kind} -> donor category {cat}: {v} ({100 * v / n:.1f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
