"""Clone a curriculum schedule into one of the curriculum-ablation arms (2026-09-18).

    python tools/gen_schedule_ablation.py --base data/schedule_full256_v6.json --arm B  --out data/schedule_full256_v6_B_uniform.json
    python tools/gen_schedule_ablation.py --base data/schedule_full256_v6.json --arm C3 --out data/schedule_full256_v6_C3_flat_uniform.json
    python tools/gen_schedule_ablation.py --base data/schedule_full256_v6.json --arm C1 --out data/schedule_full256_v6_C1_sampler_off.json

Arms (everything not listed stays byte-identical to the base: kind quotas, corrupt ramp, r_ook ramp,
max_visits, eval_budgets, chunk/tasks/rollouts):

  B   dynamic sampler OFF, horizon schedule kept ("constrained uniform"):
      sampler.eps_uniform 1.0 (every draw uniform inside the eligible kind stratum), sampler.rho 0.
      Retire / shelve / H ratchet / replay stay as in the base (they gate eligibility, not priority).
  C1  dynamic sampler ENTIRELY OFF, horizon schedule kept (2026-09-20, the missing "U" arm):
      the B edits plus the C3 status-rule edits -- replay_frac 0, retire.mu_gt 1.1 (unreachable),
      shelve.mu_lt -1.0 (unreachable), ratchet_successes 1000000 -- so nothing in the draw depends on
      observed rewards. Phases, jitter, quotas, corrupt / r_ook ramps and max_visits stay as in the base;
      B differs from C1 only in those four rules, C3 differs from C1 only in the flat caps + jitter 0.
  C2  horizon schedule OFF, dynamic sampler kept:
      every phase's caps = eval_budgets (validator: monotone + last == eval hold), jitter 0/0.
      Admission becomes all-in (horizon_class == 1 for every case that fits the eval budget).
  C3  both OFF and the online status rules OFF ("w/o curriculum", strict):
      C2 edits + eps_uniform 1.0, rho 0, replay_frac 0, retire.mu_gt 1.1 (unreachable),
      shelve.mu_lt -1.0 (unreachable), ratchet_successes 1000000.
  C3total  C3 + the task-mix / reward ramps flattened (corrupt quota = corrupt_end, r_ook = end from
      step 1). Only if the paper calls those ramps "curriculum"; it also changes early rewards.

The output is validated with core.curriculum.validate_schedule and its sha256 is printed
(run_rl.sh stamps it into launch_knobs.json). The rules are those of the run the schedule is
written for: INTEGRITY_CHECK=0 in the shell (the launcher's switch) = a run without the
integrity check, whose schedule may leave the corrupt ramp at zero; unset or 1 = with it.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "core"))
import curriculum  # noqa: E402

ARMS = ("B", "C1", "C2", "C3", "C3total")


def apply_arm(s: dict, arm: str) -> dict:
    d = copy.deepcopy(s)
    smp = d["sampler"]
    if arm in ("B", "C1", "C3", "C3total"):
        smp["eps_uniform"] = 1.0
        smp["rho"] = 0.0
    if arm in ("C2", "C3", "C3total"):
        ev = d["eval_budgets"]
        for p in d["phases"]:
            p["max_asks"] = int(ev["max_asks"])
            p["max_workup_turns"] = int(ev["max_workup_turns"])
            p["max_searches"] = int(ev["max_searches"])
        d["jitter"] = {"workup_width": 0, "asks_width": 0}
    if arm in ("C1", "C3", "C3total"):
        smp["replay_frac"] = 0.0
        smp["retire"] = dict(smp["retire"], mu_gt=1.1)
        smp["shelve"] = dict(smp["shelve"], mu_lt=-1.0)
        smp["ratchet_successes"] = 1000000
    if arm == "C3total":
        q = d["quotas"]
        q["corrupt_start"] = q["corrupt_end"]
        r = d["r_ook"]
        r["start"] = r["end"]
    return d


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    base = json.loads(a.base.read_text(encoding="utf-8"))
    d = apply_arm(base, a.arm)
    d["comment"] = (base.get("comment", "") + f" | gen_schedule_ablation 2026-09-18: arm {a.arm} from "
                    f"{a.base.name} (sha256 {hashlib.sha256(a.base.read_bytes()).hexdigest()[:12]})"
                    + (f" ({a.note})" if a.note else ""))
    curriculum.validate_schedule(d, curriculum.integrity_check_from_env())
    a.out.write_text(json.dumps(d, indent=1), encoding="utf-8")
    sha = hashlib.sha256(a.out.read_bytes()).hexdigest()
    caps = [(p["name"], p["max_asks"], p["max_workup_turns"], p["max_searches"]) for p in d["phases"]]
    print(f"wrote {a.out} arm={a.arm} sha256={sha}")
    print(f"  phases={caps} jitter={d['jitter']}")
    print(f"  sampler eps_uniform={d['sampler']['eps_uniform']} rho={d['sampler']['rho']} replay_frac={d['sampler']['replay_frac']} "
          f"retire.mu_gt={d['sampler']['retire']['mu_gt']} shelve.mu_lt={d['sampler']['shelve']['mu_lt']} ratchet={d['sampler']['ratchet_successes']} "
          f"max_visits={d['sampler'].get('max_visits')}")
    print(f"  quotas={d['quotas']} r_ook={d['r_ook']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
