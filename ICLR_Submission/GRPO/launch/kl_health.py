"""Canary KL-health gate (KL budget v2, docs/2026-08-31-kl-budget-v2.plan.md).

    python3 launch/kl_health.py --run-dir "$RUN_DIR"

Replays generation-0 metrics rows through the same recent-8 / preceding-8 medians the supervisor
Rule saw, at every eval boundary (TEST_FREQ, 2xTEST_FREQ, ...; eval windows exclude the boundary
step's own row, which lands after the val). PASS iff, over every boundary window:
  recent-8 median actor/ppo_kl            < --ppo-kl-max        (0.01)
  recent-8 median actor/pg_clipfrac       < --clipfrac-max      (0.05)
  recent-8 median actor/entropy_loss      > --entropy-min       (0.8)
and supervisor.json (when present) holds zero collapse events. The reference-KL medians and their
adjacent-window rise are PRINTED per window (and kl_warn events are listed) but never fail the gate:
no reference-KL stop lines anywhere (Amber 2026-09-12; the 2026-08-31 --ref-kl-max / --ref-kl-rise-max
criteria are gone, ref-KL is a cumulative distance that grows under healthy learning). All criteria
are window MEDIANS, never per-row extrema. Exit 0 PASS / 1 FAIL with every offending window printed.
Generation 0 only: rows before the first relaunch's metrics_offset (lineage.json with >1 entry means
a collapse already happened -> FAIL outright)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from full_run_supervisor import med, read_metrics  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--test-freq", type=int, default=0, help="0 = read from supervisor.json rule, else 32")
    # accepted and ignored (2026-09-12): no reference-KL stop lines
    ap.add_argument("--ref-kl-max", type=float, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--ref-kl-rise-max", type=float, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--ppo-kl-max", type=float, default=0.01)
    ap.add_argument("--clipfrac-max", type=float, default=0.05)
    ap.add_argument("--entropy-min", type=float, default=0.8)
    a = ap.parse_args()

    fails: list[str] = []
    sup = {}
    sup_path = a.run_dir / "supervisor.json"
    if sup_path.exists():
        sup = json.loads(sup_path.read_text(encoding="utf-8"))
        for e in sup.get("events", []):
            if e.get("kind") == "collapse":
                fails.append(f"collapse event at step {e.get('at_step')}: flags {e.get('flags')}")
            if e.get("kind") in ("kl_warn", "kl_jump_watch"):
                # informational since 2026-09-12: printed, never a failure
                print(f"[kl_health] note: {e['kind']} event at step {e.get('step')}: ref_kl_med {e.get('ref_kl_med')}")
    lineage = sup.get("lineage") or [{"from_step": 0, "generation": 0}]
    lin_path = a.run_dir / "lineage.json"
    if lin_path.exists():
        lineage = json.loads(lin_path.read_text(encoding="utf-8")).get("lineage", lineage)
    if len(lineage) > 1:
        fails.append(f"lineage has {len(lineage)} entries: the run relaunched (a collapse or resume happened)")

    rows = read_metrics(a.run_dir / "ckpt" / "metrics.jsonl")
    gen0: list[dict] = []
    seen_steps: set[int] = set()
    for r in rows:                                       # generation 0 = the first occurrence of each step
        s = int(r["step"])
        if s in seen_steps:
            break                                        # a repeated step = a relaunch appended rows; stop there
        seen_steps.add(s)
        gen0.append(r)
    if not gen0:
        print(f"FAIL: no metrics rows under {a.run_dir}")
        return 1
    test_freq = a.test_freq or int((sup.get("rule") or {}).get("test_freq") or 32)

    last = int(gen0[-1]["step"])
    boundaries = [b for b in range(test_freq, last + 1, test_freq)]
    if not boundaries:
        boundaries = [last]                              # short canary: one window at the tail
    for b in boundaries:
        window = [r for r in gen0 if b - test_freq < int(r["step"]) < b] or [r for r in gen0 if int(r["step"]) <= b]
        tail16 = window[-16:]
        recent, prev = tail16[-8:], (tail16[:8] if len(tail16) >= 16 else None)
        ref, ppo = med(recent, "actor/kl_loss"), med(recent, "actor/ppo_kl")
        clip, ent = med(recent, "actor/pg_clipfrac"), med(recent, "actor/entropy_loss")
        name = f"window@{b} (rows {int(window[0]['step'])}-{int(window[-1]['step'])})"
        # ref-KL level and adjacent-window rise: reported only (no stop lines, 2026-09-12)
        rise = None
        if prev is not None:
            ref_prev = med(prev, "actor/kl_loss")
            if ref is not None and ref_prev is not None:
                rise = ref - ref_prev
        if ppo is not None and not (ppo < a.ppo_kl_max):
            fails.append(f"{name}: recent-8 ppo_kl median {ppo} !< {a.ppo_kl_max}")
        if clip is not None and not (clip < a.clipfrac_max):
            fails.append(f"{name}: recent-8 clipfrac median {clip} !< {a.clipfrac_max}")
        if ent is None or not (ent > a.entropy_min):
            fails.append(f"{name}: recent-8 entropy median {ent} !> {a.entropy_min}")
        print(f"[kl_health] {name}: ref {None if ref is None else round(ref, 5)} (rise {None if rise is None else round(rise, 5)}, "
              f"reported only) ppo {None if ppo is None else round(ppo, 6)} "
              f"clip {None if clip is None else round(clip, 5)} ent {None if ent is None else round(ent, 4)}")

    if fails:
        print("FAIL:\n - " + "\n - ".join(fails))
        return 1
    print(f"PASS: {len(boundaries)} window(s), {len(gen0)} generation-0 rows, zero collapse events (ref-KL reported, not gated)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
