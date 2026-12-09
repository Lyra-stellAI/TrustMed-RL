"""Offline curriculum simulation: how many times does each task row get visited over a run?

    python tools/sim_visits.py --pool data/tasks_train_full640.jsonl --schedule data/schedule_long_v2.json \\
        --steps 640 [--max-visits 3] [--seed 20260814] [--rollouts 9]

Drives core/curriculum.py exactly as the trainer does (init_state -> emit_chunk -> ingest per chunk)
with a synthetic outcome model instead of a policy: each rollout of a task succeeds with a
per-task probability drawn from Beta(2, 5) (mean 0.29 ~ the measured dx-hit) that drifts up by
`--learn` per visit; forfeits (reward -0.1) with prob 0.3 falling to 0.1. Reports the visit
histogram, the share of rows never visited, max visits, and retire/shelve counts -- the numbers
the full-run plan's pool-size argument needs (review F4: pool size alone does not bound repeats).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
from pathlib import Path

GRPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GRPO / "core"))
os.environ.setdefault("SP_CONSULT_HOME", str(GRPO / "core"))
import curriculum as cur  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--schedule", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=640)
    ap.add_argument("--max-visits", type=int, default=None, help="override sampler.max_visits (0 = off)")
    ap.add_argument("--eps-floor", type=int, default=None, help="override sampler.eps_floor (1/0)")
    ap.add_argument("--seed", type=int, default=20260814)
    ap.add_argument("--rollouts", type=int, default=9)
    ap.add_argument("--learn", type=float, default=0.08, help="success-prob gain per visit")
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()

    sched = cur.load_schedule(a.schedule)
    if a.max_visits is not None:
        sched["sampler"]["max_visits"] = a.max_visits
    if a.eps_floor is not None:
        sched["sampler"]["eps_floor"] = bool(a.eps_floor)
        cur._EPS_FLOOR = bool(a.eps_floor)
    rows = [json.loads(l) for l in a.pool.read_text(encoding="utf-8").splitlines() if l.strip()]
    # the launcher's INTEGRITY_CHECK, as the trainer's plan reads it (unset = with the check): =0 simulates
    # the curriculum of a run without it and refuses a pool that still holds corrupt rows
    state = cur.init_state(rows, sched, a.seed, a.steps, integrity_check=cur.integrity_check_from_env())
    rng = random.Random(a.seed)
    p_succ = {uid: rng.betavariate(2, 5) for uid in state["tasks"]}
    visits = collections.Counter()
    chunk = sched["chunk_steps"]
    per_step = sched["tasks_per_step"]
    n_chunks = a.steps // chunk
    rmax = {"answer": 1.0, "corrupt": 0.9, "ook": None}
    short = topup = 0
    min_plan = None
    for ci in range(n_chunks):
        out = cur.emit_chunk(state, ci)
        short += int(out["header"].get("short", 0)); topup += int(out["header"].get("topup", 0))
        per_step_len = collections.Counter(r["step"] for r in out["plan"])
        m = min(per_step_len.values()) if per_step_len else 0
        min_plan = m if min_plan is None else min(min_plan, m)
        recs = []
        for row in out["plan"]:
            uid = cur._uid(row["pmcid"], row["task_kind"])
            visits[uid] += 1
            step = row["step"]
            ps = min(0.95, p_succ[uid] + a.learn * (visits[uid] - 1))
            top = cur.r_ook_at(sched, a.steps, step) if row["task_kind"] == "ook" else rmax[row["task_kind"]]
            for _ in range(a.rollouts):
                forfeit = rng.random() < max(0.1, 0.3 - 0.02 * visits[uid])
                reward = -0.1 if forfeit else (top if rng.random() < ps else 0.0)
                recs.append({"pmcid": row["pmcid"], "task_kind": row["task_kind"], "global_step": step,
                             "reward": reward, "workup_turns": rng.randint(2, 10), "searches": rng.randint(0, 2)})
        cur.ingest(state, recs)
    n_rows = len(state["tasks"])
    hist = collections.Counter(visits[uid] for uid in state["tasks"])
    tasks = state["tasks"].values()
    rep = {"pool_rows": n_rows, "steps": a.steps, "visits_total": sum(visits.values()),
           "mean_visits_per_row": round(sum(visits.values()) / n_rows, 3),
           "never_visited_share": round(hist.get(0, 0) / n_rows, 3),
           "max_visits": max(visits.values()) if visits else 0,
           "rows_visited_ge3": sum(1 for u in state["tasks"] if visits[u] >= 3),
           "rows_visited_ge5": sum(1 for u in state["tasks"] if visits[u] >= 5),
           "visit_hist": {str(k): v for k, v in sorted(hist.items())},
           "retired": sum(1 for t in tasks if t["retired"]), "shelved": sum(1 for t in tasks if t["shelved"]),
           "short_rows": short, "topup_rows": topup, "min_rows_per_step": min_plan,
           "every_step_full": bool(min_plan == per_step and short == topup),
           "max_visits_cap": sched["sampler"].get("max_visits"), "eps_floor": sched["sampler"].get("eps_floor", True)}
    print(json.dumps(rep, indent=1))
    if a.json:
        a.json.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
