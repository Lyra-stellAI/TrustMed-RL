"""tools/rollout_timing.py: the report over rollout_timing.jsonl (written by the consultation collector, Patch 30).

  T1 a run directory, its ckpt directory or the file itself is accepted; a missing file is named
  T2 one run: stage shares add up to the wall time, complete groups per hour = groups / collection time,
     rows submitted for concluded consultations (old loop), the wait beyond the median case
  T3 several runs are compared on the steps they all have, unless asked otherwise
  T4 the command line: one row per run, csv + json, validation lines left out, a torn last line tolerated
  T5 the per-turn profile of a turn-locked run

    python tests/test_rollout_timing_report.py
"""
from __future__ import annotations

import atexit
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

GRPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(GRPO / "tools"))

fails: list[str] = []


def check(cond, msg):
    if not cond:
        fails.append(msg)


def section(title):
    def deco(fn):
        fn.title = title
        return fn
    return deco


TMP = Path(tempfile.mkdtemp(prefix="rollout_timing_"))
atexit.register(lambda: shutil.rmtree(TMP, ignore_errors=True))


def line(step, schedule, wall, prep, gen, env, *, reset=1.0, wake=0.0, release=0.0, calls=(), groups=16, complete=16,
         group_n=9, split="train", after=0, beyond=None, lanes=1, session=True, wait_p90=None, both=0.0, workers=4,
         busy=None):
    """One collection as the collector writes it. `calls` = [(rows, doctor s, patient/tool s, slowest case s, median case s)];
    both = seconds engine calls and patient / tool steps were awaited together ('ready'); busy = seconds the GPU
    workers spent inside a reply, summed over the workers (default: every worker for the whole of `gen`)."""
    stage = {"env_reset": reset, "engine_wake": wake, "prepare_input": prep, "doctor_generation": gen,
             "patient_or_tool": env, "both_at_once": both, "engine_release": release}
    stage["other"] = round(wall - sum(stage.values()), 4)
    rows = sum(c[0] for c in calls)
    busy = gen * workers if busy is None else busy
    return {"time": "2026-12-10T00:00:00Z", "split": split, "step": step, "schedule": schedule,
            "engine_session": session, "lanes": lanes, "consultations": groups * group_n, "groups": groups,
            "group_n": group_n, "wall_s": wall, "stage_s": stage,
            "engine": {"calls": len(calls), "rows": rows, "padding_rows": 0, "rows_after_conclusion": after,
                       "workers": workers, "worker_busy_s": busy, "worker_utilisation": round(busy / (wall * workers), 4),
                       "reply_tokens": 1000 * rows, "slots_waiting_on_longest_reply": 0.4},
            "patient_or_tool": {"steps": rows - after, "session_s": env * 3, "p50_s": 2.0, "p90_s": 6.0, "max_s": 30.0,
                                "beyond_median_s": beyond},
            "queue_wait": {"turns": rows - after, "mean_s": 0.1, "p90_s": wait_p90, "max_s": 1.0},
            "consultation_turns": {"sum": rows - after, "mean": round((rows - after) / (groups * group_n), 2), "max": len(calls)},
            "finished": complete * group_n, "aborted": 0, "cut": (groups - complete) * group_n,
            "groups_complete": complete, "groups_per_hour": round(complete / wall * 3600, 3),
            "calls": [{"rows": r, "live": r, "prepare_input_s": 1.0, "doctor_generation_s": g, "patient_or_tool_s": e,
                       "session_max_s": mx, "session_p50_s": md} for r, g, e, mx, md in calls]}


LEGACY_CALLS = [(144, 20.0, 12.0, 12.0, 3.0), (144, 20.0, 9.0, 9.0, 3.0), (144, 20.0, 6.0, 6.0, 2.0)]
TURNS_CALLS = [(144, 20.0, 12.0, 12.0, 3.0), (90, 14.0, 9.0, 9.0, 3.0), (20, 6.0, 6.0, 6.0, 2.0)]
RUNS = {
    "legacy_s2": [line(s, "legacy", 500.0 + s, 60.0, 200.0, 180.0, calls=LEGACY_CALLS, after=178, session=False)
                  for s in (1, 2, 3)],
    "turns_s2": [line(s, "turns", 400.0 + s, 40.0, 150.0, 180.0, wake=2.0, release=1.0, calls=TURNS_CALLS, beyond=120.0,
                      complete=16 if s != 2 else 15) for s in (1, 2, 3)],
    # 'ready': the engine alone 140 s, the patients alone 20 s, both at once 60 s; the four workers 700 s inside replies
    "ready_s2": [line(s, "ready", 300.0 + s, 40.0, 140.0, 20.0, wake=2.0, release=1.0, calls=TURNS_CALLS, lanes=4,
                      wait_p90=4.0, both=60.0, busy=700.0) for s in (1, 2)],
}
VAL = line(0, "turns", 90.0, 5.0, 40.0, 40.0, groups=64, complete=64, group_n=1, split="val")


def write_runs() -> dict:
    out = {}
    for name, lines in RUNS.items():
        d = TMP / name / "ckpt"
        d.mkdir(parents=True)
        body = [VAL] + lines if name == "turns_s2" else lines
        (d / "rollout_timing.jsonl").write_text("".join(json.dumps(x) + "\n" for x in body), encoding="utf-8")
        out[name] = TMP / name
    return out


DIRS = write_runs()
try:
    import rollout_timing as rt
    IMPORT_ERROR = ""
except Exception as _e:  # noqa: BLE001
    rt, IMPORT_ERROR = None, f"{type(_e).__name__}: {_e}"


@section("T1 where the file is")
def _t1():
    run = DIRS["turns_s2"]
    want = run / "ckpt" / "rollout_timing.jsonl"
    check(rt.find_file(run) == want and rt.find_file(run / "ckpt") == want and rt.find_file(want) == want,
          "a run directory, its ckpt directory and the file itself all resolve to the file")
    try:
        rt.find_file(TMP / "nowhere")
        check(False, "a directory without the file is refused")
    except FileNotFoundError as ex:
        check("rollout_timing.jsonl" in str(ex) and "nowhere" in str(ex), f"the message names what was looked for: {ex}")


@section("T2 one run")
def _t2():
    lines = rt.read_lines(DIRS["turns_s2"])
    check(len(lines) == 3 and all(x["split"] == "train" for x in lines), f"training collections only by default: {len(lines)}")
    check(len(rt.read_lines(DIRS["turns_s2"], split="all")) == 4 and len(rt.read_lines(DIRS["turns_s2"], split="val")) == 1,
          "split=all / split=val")
    s = rt.summarize(lines)
    wall = sum(x["wall_s"] for x in lines)
    check(s["collections"] == 3 and s["schedule"] == "turns" and s["steps"] == "1-3" and s["lanes"] == 1,
          f"what was run: {s['collections']} {s['schedule']} {s['steps']} {s['lanes']}")
    check(abs(s["wall_s_sum"] - wall) < 1e-6 and abs(s["wall_s_median"] - 402.0) < 1e-6, f"wall: {s['wall_s_sum']} {s['wall_s_median']}")
    share = s["share"]
    check(set(share) == {"env_reset", "engine_wake", "prepare_input", "doctor_generation", "patient_or_tool",
                         "both_at_once", "engine_release", "other"}, f"stage names: {sorted(share)}")
    check(abs(sum(share.values()) - 1.0) < 1e-6, f"the stage shares add up to the wall time: {sum(share.values())}")
    check(share.get("both_at_once") == 0.0, f"a turn schedule never awaits the engine and the patients together: {share}")
    check(s.get("worker_utilisation") is not None and abs(s["worker_utilisation"] - 3 * 4 * 150.0 / (4 * wall)) < 1e-6,
          f"the share of the collection time the GPU workers spent inside a reply: {s.get('worker_utilisation')}")
    quick = rt.summarize(rt.read_lines(DIRS["ready_s2"]))
    q_wall = 301.0 + 302.0
    check(abs((quick["share"].get("both_at_once") or 0.0) - 120.0 / q_wall) < 1e-6
          and abs(quick["share"]["doctor_generation"] - 280.0 / q_wall) < 1e-6
          and abs(sum(quick["share"].values()) - 1.0) < 1e-6,
          f"ready: the time both were awaited is a share of its own, and the shares still add up: {quick['share']}")
    check(quick.get("worker_utilisation") is not None and abs(quick["worker_utilisation"] - 1400.0 / (4 * q_wall)) < 1e-6,
          f"ready: worker seconds over workers x wall: {quick.get('worker_utilisation')}")
    bare = [{**x, "engine": {k: v for k, v in x["engine"].items() if k not in ("workers", "worker_utilisation")}} for x in lines]
    check(rt.summarize(bare).get("worker_utilisation", 0) is None,
          "lines that do not say how many workers there were: the share is not guessed")
    check(abs(share["doctor_generation"] - 450.0 / wall) < 1e-6 and abs(share["patient_or_tool"] - 540.0 / wall) < 1e-6
          and abs(share["prepare_input"] - 120.0 / wall) < 1e-6, f"shares: {share}")
    check(abs(s["stage_s_median"]["doctor_generation"] - 150.0) < 1e-6 and abs(s["stage_s_median"]["engine_wake"] - 2.0) < 1e-6,
          f"median seconds per collection: {s['stage_s_median']}")
    check(s["groups"] == 48 and s["groups_complete"] == 47, f"groups: {s['groups_complete']} of {s['groups']}")
    check(abs(s["groups_per_hour"] - 47 / wall * 3600) < 1e-6, f"complete groups per hour of collection: {s['groups_per_hour']}")
    check(abs(s["wait_beyond_median_case_share"] - 360.0 / wall) < 1e-6 and abs(s["wait_beyond_median_case_s_median"] - 120.0) < 1e-6,
          f"the wait on cases slower than the median one: {s['wait_beyond_median_case_share']}")
    check(s["engine_calls_median"] == 3 and s["engine_rows_median"] == 254 and s["rows_after_conclusion_share"] == 0.0,
          f"engine calls and rows: {s['engine_calls_median']} {s['engine_rows_median']} {s['rows_after_conclusion_share']}")
    check(abs(s["engine_session_share"] - 1.0) < 1e-9, "every collection held one engine session")
    old = rt.summarize(rt.read_lines(DIRS["legacy_s2"]))
    check(abs(old["rows_after_conclusion_share"] - 178 / 432) < 1e-6 and old["engine_session_share"] == 0.0,
          f"old loop: share of submitted rows that belonged to concluded consultations: {old['rows_after_conclusion_share']}")
    check(old["wait_beyond_median_case_share"] is None, "no per-case step times under the old loop: the wait is not reported")
    empty = rt.summarize([])
    check(empty["collections"] == 0 and empty["groups_per_hour"] is None, "no collections: nothing is invented")


@section("T3 several runs")
def _t3():
    runs = {name: rt.read_lines(path) for name, path in DIRS.items()}
    rows = rt.compare(runs)
    check([r["run"] for r in rows] == list(DIRS), f"one row per run, in the order given: {[r['run'] for r in rows]}")
    check(all(r["steps"] == "1-2" and r["collections"] == 2 for r in rows),
          f"compared on the steps every run has: {[(r['run'], r['steps'], r['collections']) for r in rows]}")
    by = {r["run"]: r for r in rows}
    check(abs(by["ready_s2"]["groups_per_hour"] - 32 / 603.0 * 3600) < 1e-6
          and abs(by["turns_s2"]["groups_per_hour"] - 31 / 803.0 * 3600) < 1e-6
          and abs(by["legacy_s2"]["groups_per_hour"] - 32 / 1003.0 * 3600) < 1e-6,
          f"groups per hour on the shared steps: {[(r['run'], r['groups_per_hour']) for r in rows]}")
    check(by["legacy_s2"]["vs_first"] == 1.0 and abs(by["turns_s2"]["vs_first"] - (31 / 803.0) / (32 / 1003.0)) < 1e-6,
          f"each run against the first one: {[(r['run'], r['vs_first']) for r in rows]}")
    every = rt.compare(runs, same_steps=False)
    check([r["collections"] for r in every] == [3, 3, 2], f"same_steps=False keeps every collection: {[r['collections'] for r in every]}")
    lone = rt.compare({"turns_s2": runs["turns_s2"]})
    check(lone[0]["collections"] == 3 and lone[0]["vs_first"] == 1.0, "one run alone is summarized whole")
    apart = rt.compare({"a": runs["ready_s2"], "b": [x for x in runs["legacy_s2"] if x["step"] == 3]})
    check(all(r["collections"] == 0 for r in apart), "runs without a step in common are not compared on different ones")
    unknown = [dict(x, step=-1) for x in runs["ready_s2"]]
    blind = rt.compare({"a": unknown, "b": runs["legacy_s2"]})
    check([r["collections"] for r in blind] == [2, 3] and blind[0]["steps"] == "",
          f"a run whose collections carry no step number cannot be matched by step: every collection is kept "
          f"{[(r['collections'], r['steps']) for r in blind]}")


@section("T4 the command line")
def _t4():
    tool = GRPO / "tools" / "rollout_timing.py"
    with (DIRS["ready_s2"] / "ckpt" / "rollout_timing.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"split": "train", "step": 3, "schedule": "rea')          # a run stopped while writing
    out_csv, out_json = TMP / "report.csv", TMP / "report.json"
    r = subprocess.run([sys.executable, str(tool), *(str(p) for p in DIRS.values()), "--csv", str(out_csv), "--json", str(out_json)],
                       capture_output=True, text=True, encoding="utf-8")
    check(r.returncode == 0, f"exit {r.returncode}: {r.stderr[-300:]}")
    for name in DIRS:
        check(name in r.stdout, f"{name} is in the printed table")
    check("groups/h" in r.stdout and "steps 1-2" in r.stdout, f"the table says what it compares:\n{r.stdout[-600:]}")
    head = next((ln for ln in r.stdout.splitlines() if ln.startswith("run ")), "")
    check("both" in head.split() and "GPU busy" in head, f"the table has a column for both awaited at once and one for the workers: {head}")
    ready_row = next((ln for ln in r.stdout.splitlines() if ln.split()[:1] == ["ready_s2"]), "")
    check("20%" in ready_row.split() and "58%" in ready_row.split(),
          f"ready: both at once 120 of 603 s = 20%, workers busy 1400 of 2412 worker-seconds = 58%: {ready_row}")
    check("1 unreadable line" in r.stdout or "1 unreadable line" in r.stderr, "the torn line is counted, not fatal")
    if out_csv.exists() and out_json.exists():
        with out_csv.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        check([x["run"] for x in rows] == list(DIRS) and float(rows[0]["groups_per_hour"]) > 0
              and "share_doctor_generation" in rows[0], f"csv: one flat row per run: {list(rows[0])[:8] if rows else rows}")
        check("share_both_at_once" in rows[0] and "worker_utilisation" in rows[0], f"csv: the two new columns: {sorted(rows[0])}")
        data = json.loads(out_json.read_text(encoding="utf-8"))
        check([x["run"] for x in data["runs"]] == list(DIRS) and data["steps"] == "1-2" and data["split"] == "train",
              "json: the same rows and what they cover")
    else:
        check(False, "--csv and --json write their files")
    r2 = subprocess.run([sys.executable, str(tool), str(TMP / "nowhere")], capture_output=True, text=True, encoding="utf-8")
    check(r2.returncode == 2 and "rollout_timing.jsonl" in (r2.stderr + r2.stdout), f"a missing file: exit 2 and its name: {r2.returncode}")
    r3 = subprocess.run([sys.executable, str(tool), str(DIRS["turns_s2"]), "--split", "val"], capture_output=True, text=True, encoding="utf-8")
    check(r3.returncode == 0 and "turns_s2" in r3.stdout, f"--split val: {r3.returncode} {r3.stderr[-200:]}")


@section("T5 the per-turn profile")
def _t5():
    prof = rt.turn_profile(rt.read_lines(DIRS["turns_s2"]))
    check([p["turn"] for p in prof] == [1, 2, 3] and [p["rows_median"] for p in prof] == [144, 90, 20],
          f"consultations still in progress, turn by turn: {[(p['turn'], p['rows_median']) for p in prof]}")
    check(prof[0]["doctor_generation_s_median"] == 20.0 and prof[0]["patient_or_tool_s_median"] == 12.0
          and prof[0]["slowest_case_s_median"] == 12.0 and prof[0]["median_case_s_median"] == 3.0,
          f"seconds per turn, and the slowest case against the median one: {prof[0]}")
    check(prof[0]["collections"] == 3, "how many collections reached that turn")
    old = rt.turn_profile(rt.read_lines(DIRS["legacy_s2"]))
    check([p["rows_median"] for p in old] == [144, 144, 144] and all("live_median" in p for p in old),
          "rows requested and consultations in progress are two columns (the old loop requests every row every turn)")
    tool = GRPO / "tools" / "rollout_timing.py"
    r = subprocess.run([sys.executable, str(tool), str(DIRS["turns_s2"]), "--turns"], capture_output=True, text=True, encoding="utf-8")
    check(r.returncode == 0 and "turn" in r.stdout and "144" in r.stdout, f"--turns prints the profile: {r.returncode} {r.stderr[-200:]}")


if rt is None:
    fails.append(f"tools/rollout_timing.py does not import: {IMPORT_ERROR}")
else:
    for _fn in (_t1, _t2, _t3, _t4, _t5):
        print(f"== {_fn.title}")
        _before = len(fails)
        try:
            _fn()
        except Exception as _ex:  # noqa: BLE001
            import traceback
            fails.append(f"{_fn.title}: {type(_ex).__name__}: {_ex}\n{traceback.format_exc(limit=4)}")
        print("   ok" if len(fails) == _before else f"   {len(fails) - _before} problem(s)")
if fails:
    print("FAILED:\n - " + "\n - ".join(fails))
    sys.exit(1)
print("rollout timing report: PASSED")
