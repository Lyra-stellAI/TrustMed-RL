"""curriculum.py knobs added 2026-08-29 for the held-out-stopped full run:
- sampler.max_visits: a task at the cap leaves the admitted set (hard bound on repeats);
  absent/0 = off and the emitted plans are byte-identical to before;
- sampler.eps_floor: with it, a per-(step, kind) draw of k < 5 still contains one uniform pick;
  default off = byte-identical draws.
Path-agnostic: `python tests/test_curriculum_knobs.py`."""
from pathlib import Path as _P
_FIX = _P(__file__).resolve().parent / "data"
import copy
import json
import os
import random
import sys
from pathlib import Path

LH = Path(__file__).resolve().parents[1]
os.environ.setdefault("SP_CONSULT_HOME", str(LH))
sys.path.insert(0, str(LH))
import curriculum as cur  # noqa: E402

fails: list[str] = []


def check(cond, msg):
    if not cond:
        fails.append(msg)


sched0 = cur.load_schedule(_FIX / "schedule_smoke_search_v1.json")
rows = []
for i in range(40):
    kind = "ook" if i % 8 == 0 else ("corrupt" if i % 3 == 0 else "answer")
    rows.append({"pmcid": f"PMC{i:03d}", "task_kind": kind, "spectrum_rank": 1 + i % 5, "curriculum_score": 0.5,
                 "ir_workup": 2 + i % 3, "ir_searches": 0, "difficulty": "hard"})


def run(sched, steps=16, seed=7):
    st = cur.init_state(rows, sched, seed, steps)
    rng = random.Random(seed)
    plans = []
    for ci in range(steps // sched["chunk_steps"]):
        out = cur.emit_chunk(st, ci)
        plans.append([(r["pmcid"], r["task_kind"], r["step"]) for r in out["plan"]])
        recs = [{"pmcid": r["pmcid"], "task_kind": r["task_kind"], "global_step": r["step"],
                 "reward": 1.0 if rng.random() < 0.5 else 0.0, "workup_turns": 3, "searches": 0}
                for r in out["plan"] for _ in range(3)]
        cur.ingest(st, recs)
    return st, plans


# default: no cap, no floor -> identical to a schedule that spells the defaults out
s_default = copy.deepcopy(sched0)
s_spelled = copy.deepcopy(sched0); s_spelled["sampler"]["max_visits"] = 0; s_spelled["sampler"]["eps_floor"] = False
st0, p0 = run(s_default)
cur._EPS_FLOOR = False
st1, p1 = run(s_spelled)
check(p0 == p1, "absent knobs == spelled-out defaults (byte-identical plans)")
visits0 = max(t["visits"] for t in st0["tasks"].values())
check(visits0 >= 2, f"the uncapped smoke schedule revisits tasks (max visits {visits0}) -- precondition for the cap test")

# cap 1 on a pool with enough capacity (200 rows >= 128 visits): no task visited twice, every step full
big_rows = [dict(r, pmcid=f"PMC{i:03d}") for i in range(200) for r in [rows[i % len(rows)]]]
rows_backup = rows
rows = big_rows
s_cap = copy.deepcopy(sched0); s_cap["sampler"]["max_visits"] = 1
st2, p2 = run(s_cap)
rows = rows_backup
check(max(t["visits"] for t in st2["tasks"].values()) <= 1, "max_visits=1 -> no task visited twice")
check(all(len(p) == sched0["chunk_steps"] * sched0["tasks_per_step"] for p in p2), f"plans stay full under the cap: {[len(p) for p in p2]}")
# admitted() drops capped tasks
adm = cur.admitted(st2, 0)
check(all(st2["tasks"][u]["visits"] < 1 for u in adm), "admitted() excludes tasks at the cap")
# a pool that runs dry reports it in the header (short > topup) instead of failing silently
s_dry = copy.deepcopy(sched0); s_dry["sampler"]["max_visits"] = 1
st_dry = cur.init_state(rows_backup, s_dry, 7, 16)
outs = []
for ci in range(4):                      # 40 rows x cap 1 < 128 visits: the pool runs dry after chunk 1
    o = cur.emit_chunk(st_dry, ci)
    outs.append(o)
    cur.ingest(st_dry, [{"pmcid": r["pmcid"], "task_kind": r["task_kind"], "global_step": r["step"],
                         "reward": 0.0, "workup_turns": 3, "searches": 0} for r in o["plan"]])
check(any(o["header"]["short"] > o["header"]["topup"] for o in outs), f"an exhausted pool is reported as short in the chunk header: {[(o['header']['short'], o['header']['topup']) for o in outs]}")

# eps floor: a draw of 3 with eps 0.1 gets one uniform pick only when the floor is on
pri = {f"u{i}": float(100 - i) for i in range(20)}       # steep ranking: u0 always first without exploration
cur._EPS_FLOOR = False
picks_off = [cur._weighted_draw(random.Random(s), dict(pri), 3, 0.1) for s in range(30)]
cur._EPS_FLOOR = True
picks_on = [cur._weighted_draw(random.Random(s), dict(pri), 3, 0.1) for s in range(30)]
cur._EPS_FLOOR = False
low = {f"u{i}" for i in range(10, 20)}
n_off = sum(1 for p in picks_off for u in p if u in low)
n_on = sum(1 for p in picks_on for u in p if u in low)
check(n_on > n_off, f"the floor puts low-ranked tasks into more draws ({n_on} vs {n_off} of 90 picks)")
check(all(len(p) == 3 for p in picks_on), "floor keeps the draw size")
# pmcid uniqueness within a step (answer + corrupt rows of one case never share a batch)
for st, plans in ((st0, p0), (st2, p2)):
    for plan in plans:
        by_step = {}
        for pm, kind, step in plan:
            by_step.setdefault(step, []).append(pm)
        check(all(len(v) == len(set(v)) for v in by_step.values()), "no PMCID twice in one step")
# load_schedule sets the module flag from the schedule
tmp = LH.parent / "data" / "_knobs_tmp_schedule.json"
s_floor = copy.deepcopy(sched0); s_floor["sampler"]["eps_floor"] = True
tmp.write_text(json.dumps(s_floor), encoding="utf-8")
cur.load_schedule(tmp); check(cur._EPS_FLOOR is True, "eps_floor: true in the schedule turns the floor on")
cur.load_schedule(_FIX / "schedule_smoke_search_v1.json"); check(cur._EPS_FLOOR is False, "a schedule without the knob turns it off")
tmp.unlink()

if fails:
    print("FAILED:\n - " + "\n - ".join(fails))
    sys.exit(1)
print("curriculum knobs: PASSED (defaults byte-identical, max_visits cap enforced + plans stay full, eps floor on/off, schedule wiring)")
