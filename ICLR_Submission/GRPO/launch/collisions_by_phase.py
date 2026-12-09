"""Anchor-collision distribution of a run, from episodes/trajectories.jsonl.

Group = the rollouts of one (global_step, pmcid, task_kind). A turn "collides" when its
anchor is visited by >= 2 DISTINCT rollouts of the group; it is "informative" when those
rollouts' discounted step returns differ (only then is the GiGPO step advantage non-zero).
Turn 1 (the frozen opener) is shared by construction and excluded.

    python collisions_by_phase.py --run runs/gigpo8b_20step_fp32_seed1 [--total-steps 20] [--gamma 0.99]

Prints: env phase x curriculum phase table, totals by env phase, collided-anchor size
distribution, and the per-turn-index table (share of turns with a sibling / informative).
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core" / "tools"))
from gigpo_sim import trainer_returns as _trainer_returns   # noqa: E402
KNOBS: dict = {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--total-steps", type=int, default=20)
    ap.add_argument("--gamma", type=float, default=None,
                    help="A^S discount; default = the run's launch_knobs.json GAMMA, else 0.99")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    # the run's own contract knobs: gamma and the forfeit charging path (review G9)
    global KNOBS
    if (a.run / "launch_knobs.json").exists():
        KNOBS = json.loads((a.run / "launch_knobs.json").read_text(encoding="utf-8"))
    if a.gamma is None:
        a.gamma = float(KNOBS.get("GAMMA") or 0.99)
    path = a.run / "episodes" / "trajectories.jsonl"
    recs = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
    groups = collections.defaultdict(list)
    for r in recs:
        m = r.get("meta", {}) or {}
        groups[(m.get("global_step"), m.get("pmcid"), m.get("task_kind"))].append(r)

    def cphase(step):
        s = int(step or 0) + 1
        q = max(1, a.total_steps // 4)
        return "P%d" % min(4, (s - 1) // q + 1)

    S = collections.defaultdict(lambda: dict(turns=0, distinct=0, collided=0, tic=0, inform=0, tic_inform=0, sizes=[]))
    T = collections.defaultdict(lambda: dict(turns=0, tic=0, tic_inform=0, phases=collections.Counter()))
    sizes_all = collections.Counter()
    n_groups = 0
    for key, rs in groups.items():
        if len(rs) < 2:
            continue
        n_groups += 1
        cp = cphase(key[0])
        by_anchor = collections.defaultdict(lambda: dict(rollouts=set(), G=[], phase=None, turn_idx=[]))
        for ri, r in enumerate(rs):
            turns = r.get("turns", [])
            # the trainer's own A^S input (contract-aware: a P15-lite record charges a forfeit
            # on its row after discounting, a pre-v5 record carries it in the stream)
            G = _trainer_returns(r, gamma=a.gamma, knobs=KNOBS)
            for k, t in enumerate(turns):
                if k == 0:
                    continue
                an = by_anchor[t.get("anchor")]
                an["rollouts"].add(ri)
                an["G"].append(G[k])
                an["phase"] = t.get("phase") or "?"
                an["turn_idx"].append(k + 1)
                S[(cp, an["phase"])]["turns"] += 1
                T[k + 1]["turns"] += 1
                T[k + 1]["phases"][an["phase"]] += 1
        for an in by_anchor.values():
            s = S[(cp, an["phase"])]
            s["distinct"] += 1
            if len(an["rollouts"]) >= 2:
                inform = len(set(round(g, 6) for g in an["G"])) > 1
                s["collided"] += 1
                s["tic"] += len(an["G"])
                s["sizes"].append(len(an["rollouts"]))
                sizes_all[len(an["rollouts"])] += 1
                if inform:
                    s["inform"] += 1
                    s["tic_inform"] += len(an["G"])
                for ti in set(an["turn_idx"]):
                    c = sum(1 for x in an["turn_idx"] if x == ti)
                    T[ti]["tic"] += c
                    if inform:
                        T[ti]["tic_inform"] += c

    print(f"run {a.run.name}: {len(recs)} trajectories, {n_groups} groups (>=2 rollouts)")
    print("curr | env phase | turns | distinct | collided | anchor-collision | turns w/ sibling | informative | mean rollouts/collided")
    agg = collections.defaultdict(lambda: dict(turns=0, distinct=0, collided=0, tic=0, tic_inform=0, sizes=[]))
    for (cp, ph), s in sorted(S.items()):
        if not s["turns"]:
            continue
        print("%-3s | %-8s | %5d | %5d | %4d | %5.1f%% | %5d (%4.1f%%) | %5d (%4.1f%%) | %.2f" % (
            cp, ph, s["turns"], s["distinct"], s["collided"], 100 * s["collided"] / max(s["distinct"], 1),
            s["tic"], 100 * s["tic"] / max(s["turns"], 1), s["tic_inform"], 100 * s["tic_inform"] / max(s["turns"], 1),
            (sum(s["sizes"]) / len(s["sizes"])) if s["sizes"] else 0))
        g = agg[ph]
        for k in ("turns", "distinct", "collided", "tic", "tic_inform"):
            g[k] += s[k]
        g["sizes"] += s["sizes"]
    print("--- all steps by env phase")
    for ph, g in sorted(agg.items()):
        print("%-8s | turns %5d | distinct %5d | collided %4d (%.1f%%) | turns w/ sibling %5d (%.1f%%) | informative %5d (%.1f%%) | mean rollouts %.2f" % (
            ph, g["turns"], g["distinct"], g["collided"], 100 * g["collided"] / max(g["distinct"], 1),
            g["tic"], 100 * g["tic"] / max(g["turns"], 1), g["tic_inform"], 100 * g["tic_inform"] / max(g["turns"], 1),
            (sum(g["sizes"]) / len(g["sizes"])) if g["sizes"] else 0))
    print("collided-anchor size distribution:", dict(sorted(sizes_all.items())))
    print("--- by turn index (turn 1 = opener, excluded)")
    print("turn | turns | phase mix | turns w/ sibling | informative")
    for ti in sorted(T):
        t = T[ti]
        if t["turns"] < 20:
            continue
        mix = ", ".join("%s %d%%" % (p[:4], 100 * c / t["turns"]) for p, c in t["phases"].most_common(3))
        print("%4d | %5d | %-32s | %5.1f%% | %5.1f%%" % (ti, t["turns"], mix, 100 * t["tic"] / t["turns"], 100 * t["tic_inform"] / t["turns"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
