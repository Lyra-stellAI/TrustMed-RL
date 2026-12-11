"""Where a collection's time goes, and how many complete groups a run collects per hour.

    python tools/rollout_timing.py <run dir | rollout_timing.jsonl> [more runs ...]
                                   [--split train|val|all] [--steps A:B] [--all-steps] [--turns]
                                   [--csv out.csv] [--json out.json]

Source: <run>/ckpt/rollout_timing.jsonl, one line per collection, written by the consultation collector
(core/verl_integration/consult_rollout.py, fork Patch 30). Nothing else is read and no model is called.

Per run:
  share of the collection wall time spent on
      prepare input      chat template, tokenizer, image processor
      doctor replies     the engine (vLLM) generating
      patient / tool     waiting on the environment steps
      both               schedule 'ready' only: the engine and the patients / tools awaited at the same
                         time. Under 'ready' the two columns before it count the time only ONE of them
                         was awaited, so compare schedules on GPU busy and groups/h, not on those two.
      engine wake + release, environment reset, other
  GPU busy              share of the collection the GPU workers spent inside a reply (worker seconds over
                        workers x wall): the same measure under every schedule
  wait > median case    turn-locked schedules: time a turn waited for cases slower than its median case
                        (what the 'ready' schedule can win back)
  rows / collection     replies requested from the engine; under the old loop, the share of them that
                        belonged to consultations already concluded
  groups/h              COMPLETE groups (every consultation of the group reached a conclusion) per hour of
                        collection time. Update time is not in it: this is what the machines can collect.

Several runs are compared on the steps they all have (same seed = same cases at the same step), so that
legacy / turns / ready are measured on the same consultations; --all-steps uses every collection instead.
--turns adds the per-turn profile: consultations still in progress, seconds per turn, slowest against median case.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

NAME = "rollout_timing.jsonl"
STAGES = ("prepare_input", "doctor_generation", "patient_or_tool", "both_at_once", "engine_wake", "engine_release",
          "env_reset", "other")


def find_file(path) -> Path:
    """A run directory, its ckpt directory, or the file itself -> the file."""
    path = Path(path)
    if path.is_file():
        return path
    for cand in (path / NAME, path / "ckpt" / NAME):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"no {NAME} at {path} or {path / 'ckpt'}")


def read_lines(path, split: str = "train", stats: dict | None = None) -> list[dict]:
    """The collections of one run. A line that does not parse (a run stopped mid-write) is counted in
    stats['unreadable'] and skipped."""
    out, bad = [], 0
    with find_file(path).open(encoding="utf-8") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
            except ValueError:
                bad += 1
                continue
            if isinstance(row, dict) and isinstance(row.get("stage_s"), dict) and row.get("wall_s") is not None:
                if split == "all" or row.get("split") == split:
                    out.append(row)
            else:
                bad += 1
    if stats is not None:
        stats["unreadable"] = stats.get("unreadable", 0) + bad
    return out


def _median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def _steps_label(steps) -> str:
    steps = sorted({int(s) for s in steps if int(s) >= 0})          # -1 = the collection carried no step number
    if not steps:
        return ""
    if len(steps) == 1:
        return str(steps[0])
    label = f"{steps[0]}-{steps[-1]}"
    return label if len(steps) == steps[-1] - steps[0] + 1 else f"{label} ({len(steps)} steps)"


def summarize(lines: list[dict]) -> dict:
    """One row for a set of collections. Shares are of the summed wall time; medians are per collection."""
    wall = sum(float(x["wall_s"]) for x in lines)
    stage_sum = {k: sum(float(x["stage_s"].get(k, 0.0) or 0.0) for x in lines) for k in STAGES}
    rows = sum(int(x["engine"]["rows"]) for x in lines)
    after = sum(int(x["engine"].get("rows_after_conclusion", 0) or 0) for x in lines)
    beyond = [x["patient_or_tool"].get("beyond_median_s") for x in lines]
    beyond_known = [b for b in beyond if b is not None]
    complete = sum(int(x["groups_complete"]) for x in lines)
    consultations = sum(int(x["consultations"]) for x in lines)
    slots = [x["engine"].get("slots_waiting_on_longest_reply") for x in lines]
    slots = [s for s in slots if s is not None]
    # worker seconds inside a reply over workers x wall; only where every collection says how many workers it had
    worker_wall = [float(x["wall_s"]) * int(x["engine"]["workers"]) for x in lines if x["engine"].get("workers")]
    busy = sum(float(x["engine"].get("worker_busy_s", 0.0) or 0.0) for x in lines)
    return {
        "collections": len(lines),
        "schedule": "+".join(sorted({str(x.get("schedule")) for x in lines})),
        "steps": _steps_label(x.get("step", -1) for x in lines),
        "lanes": max((int(x.get("lanes", 1) or 1) for x in lines), default=None),
        "engine_session_share": (sum(1 for x in lines if x.get("engine_session")) / len(lines)) if lines else None,
        "wall_s_sum": wall,
        "wall_s_median": _median([float(x["wall_s"]) for x in lines]),
        "share": {k: (stage_sum[k] / wall if wall > 0 else None) for k in STAGES},
        "stage_s_median": {k: _median([float(x["stage_s"].get(k, 0.0) or 0.0) for x in lines]) for k in STAGES},
        "worker_utilisation": (busy / sum(worker_wall)
                               if lines and len(worker_wall) == len(lines) and sum(worker_wall) > 0 else None),
        # only where every collection measured it: a sum over some of them would understate the share
        "wait_beyond_median_case_share": (sum(beyond_known) / wall
                                          if lines and len(beyond_known) == len(lines) and wall > 0 else None),
        "wait_beyond_median_case_s_median": _median(beyond),
        "queue_wait_p90_s_median": _median([x.get("queue_wait", {}).get("p90_s") for x in lines]),
        "engine_calls_median": _median([int(x["engine"]["calls"]) for x in lines]),
        "engine_rows_median": _median([int(x["engine"]["rows"]) for x in lines]),
        "rows_after_conclusion_share": (after / rows) if rows else None,
        "padding_rows": sum(int(x["engine"].get("padding_rows", 0) or 0) for x in lines),
        "slots_waiting_on_longest_reply": (sum(slots) / len(slots)) if slots else None,
        "consultations": consultations,
        "consultation_turns_mean": (sum(int(x["consultation_turns"]["sum"]) for x in lines) / consultations
                                    if consultations else None),
        "aborted": sum(int(x.get("aborted", 0) or 0) for x in lines),
        "cut": sum(int(x.get("cut", 0) or 0) for x in lines),
        "groups": sum(int(x["groups"]) for x in lines),
        "groups_complete": complete,
        "groups_per_hour": (complete / wall * 3600.0) if lines and wall > 0 else None,
    }


def shared_steps(runs: dict[str, list[dict]]):
    """The steps every run has, or None when the runs cannot be matched by step: one run alone, or a run
    whose collections carry no step number."""
    if len(runs) < 2:
        return None
    shared = None
    for lines in runs.values():
        steps = {int(x.get("step", -1)) for x in lines if int(x.get("step", -1)) >= 0}
        if lines and not steps:
            return None
        shared = steps if shared is None else shared & steps
    return shared


def compare(runs: dict[str, list[dict]], same_steps: bool = True) -> list[dict]:
    """One summary row per run, in the order given. With several runs and same_steps, only collections of
    the steps every run has are counted. `vs_first` = groups per hour against the first run's."""
    shared = shared_steps(runs) if same_steps else None
    if shared is not None:
        runs = {name: [x for x in lines if int(x.get("step", -1)) in shared] for name, lines in runs.items()}
    out, first = [], None
    for name, lines in runs.items():
        row = {"run": name, **summarize(lines)}
        if first is None:
            first = row["groups_per_hour"]
        row["vs_first"] = (row["groups_per_hour"] / first) if row["groups_per_hour"] and first else None
        out.append(row)
    if out and out[0]["groups_per_hour"]:
        out[0]["vs_first"] = 1.0
    return out


def turn_profile(lines: list[dict]) -> list[dict]:
    """Turn by turn, over the turn-locked collections (under 'ready' a call is not a turn)."""
    by: dict[int, list[dict]] = {}
    for x in lines:
        if x.get("schedule") == "ready":
            continue
        for k, call in enumerate(x.get("calls") or [], start=1):
            by.setdefault(k, []).append(call)
    return [{"turn": k, "collections": len(calls),
             "live_median": _median([c.get("live") for c in calls]),       # consultations in progress
             "rows_median": _median([c.get("rows") for c in calls]),       # replies requested from the engine
             "doctor_generation_s_median": _median([c.get("doctor_generation_s") for c in calls]),
             "patient_or_tool_s_median": _median([c.get("patient_or_tool_s") for c in calls]),
             "slowest_case_s_median": _median([c.get("session_max_s") for c in calls]),
             "median_case_s_median": _median([c.get("session_p50_s") for c in calls])}
            for k, calls in sorted(by.items())]


# ---------------------------------------------------------------------------------------------------------
def _label(path: Path, taken: set) -> str:
    f = find_file(path)
    name = f.parent.parent.name if f.parent.name == "ckpt" else f.parent.name
    base, k = name or str(f), 2
    while name in taken:
        name, k = f"{base}#{k}", k + 1
    taken.add(name)
    return name


def _pct(x) -> str:
    return "-" if x is None else f"{100.0 * x:.0f}%"


def _num(x, nd=0) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    width = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    out = ["  ".join(str(c).ljust(w) if i == 0 else str(c).rjust(w) for i, (c, w) in enumerate(zip(r, width)))
           for r in [header] + rows]
    return "\n".join(out)


def _flat(row: dict) -> dict:
    out = {}
    for k, v in row.items():
        if k == "share":
            out.update({f"share_{s}": v[s] for s in STAGES})
        elif k == "stage_s_median":
            out.update({f"median_s_{s}": v[s] for s in STAGES})
        else:
            out[k] = v
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", type=Path, help=f"run directory, ckpt directory or {NAME}")
    ap.add_argument("--split", choices=("train", "val", "all"), default="train")
    ap.add_argument("--steps", default=None, help="A:B, only collections of training steps A..B (inclusive)")
    ap.add_argument("--all-steps", action="store_true", help="several runs: do not restrict to the steps they share")
    ap.add_argument("--turns", action="store_true", help="add the per-turn profile of each turn-locked run")
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args(argv)

    lo = hi = None
    if a.steps:
        try:
            lo, hi = (int(v) for v in a.steps.split(":"))
        except ValueError:
            print(f"--steps wants A:B, got {a.steps!r}", file=sys.stderr)
            return 2
    runs, taken = {}, set()
    for path in a.runs:
        try:
            stats: dict = {}
            lines = read_lines(path, split=a.split, stats=stats)
            name = _label(path, taken)
        except FileNotFoundError as ex:
            print(str(ex), file=sys.stderr)
            return 2
        if stats.get("unreadable"):
            n = stats["unreadable"]
            print(f"{name}: {n} unreadable line{'s' if n != 1 else ''} skipped")
        if lo is not None:
            lines = [x for x in lines if lo <= int(x.get("step", -1)) <= hi]
        runs[name] = lines

    shared = None if a.all_steps else shared_steps(runs)
    rows = compare(runs, same_steps=not a.all_steps)
    counted = {name: [x for x in lines if shared is None or int(x.get("step", -1)) in shared] for name, lines in runs.items()}
    covered = _steps_label(x.get("step", -1) for lines in counted.values() for x in lines)
    what = {"train": "training", "val": "validation", "all": "all"}[a.split]
    if shared is not None:
        scope = f"steps {covered} (the steps every run has)" if covered else "no step in common"
    else:
        scope = f"steps {covered}" if covered else "every collection (no step numbers to match by)"
    print(f"{what} collections, {scope}; shares are of collection wall time; groups/h = complete groups per hour of collection")
    header = ["run", "schedule", "lanes", "n", "wall s", "prepare", "doctor", "patient/tool", "both", "wake+rel", "reset",
              "other", "GPU busy", "wait>median", "rows", "dead rows", "groups/h", "vs first"]
    body = []
    for r in rows:
        sh = r["share"]
        wake = None if sh["engine_wake"] is None else sh["engine_wake"] + sh["engine_release"]
        body.append([r["run"], r["schedule"] or "-", _num(r["lanes"]), str(r["collections"]), _num(r["wall_s_median"]),
                     _pct(sh["prepare_input"]), _pct(sh["doctor_generation"]), _pct(sh["patient_or_tool"]),
                     _pct(sh["both_at_once"]), _pct(wake), _pct(sh["env_reset"]), _pct(sh["other"]),
                     _pct(r["worker_utilisation"]), _pct(r["wait_beyond_median_case_share"]),
                     _num(r["engine_rows_median"]), _pct(r["rows_after_conclusion_share"]),
                     _num(r["groups_per_hour"], 1), "-" if r["vs_first"] is None else f"{r['vs_first']:.2f}x"])
    print(_table(header, body))
    print("wall s and rows = median per collection; dead rows = replies requested for consultations already concluded; "
          "wait>median = time turns waited for cases slower than the median case")
    print("both = engine and patients / tools awaited at the same time (schedule ready; doctor and patient/tool are then "
          "the time only one was awaited); GPU busy = share of the collection the GPU workers spent inside a reply")
    if a.turns:
        for name, lines in counted.items():
            prof = turn_profile(lines)
            if not prof:
                continue
            print(f"\n{name}: per turn (medians over the collections that reached the turn)")
            print(_table(["turn", "collections", "in progress", "rows", "doctor s", "patient/tool s", "slowest case s", "median case s"],
                         [[str(p["turn"]), str(p["collections"]), _num(p["live_median"]), _num(p["rows_median"]),
                           _num(p["doctor_generation_s_median"], 1),
                           _num(p["patient_or_tool_s_median"], 1), _num(p["slowest_case_s_median"], 1),
                           _num(p["median_case_s_median"], 1)] for p in prof]))
    if a.csv:
        flat = [_flat(r) for r in rows]
        a.csv.parent.mkdir(parents=True, exist_ok=True)
        with a.csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(flat[0]) if flat else ["run"])
            w.writeheader()
            w.writerows(flat)
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps({"split": a.split, "steps": covered, "same_steps": shared is not None,
                                      "runs": rows}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
