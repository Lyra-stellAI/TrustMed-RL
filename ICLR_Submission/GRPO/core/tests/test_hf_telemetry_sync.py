"""launch/hf_telemetry_sync.py: what counts as telemetry (no weights, no raw logs, no judge cache/raw),
torn-row / torn-JSON snapshots, restaging only what moved, the pushed trigger (complete shard set only),
telemetry growth alone never uploading, a failed upload retried, a re-saved step, the saved trigger,
final.json and idle-exit last syncs, the /proc run-process probe, preflight (no token, read token,
unreachable repo), --check / --once / --dry-run, the one-watcher lock, and run_full256_hf.sh resolving
RUN_DIR with run_full256.sh's own defaults. No network: a fake HfApi. Stdlib only."""
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

GRPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(GRPO / "launch"))
import hf_telemetry_sync as hts  # noqa: E402

fails: list[str] = []


def check(cond, msg):
    if not cond:
        fails.append(msg)


class FakeHub:
    def __init__(self):
        self.files: list[str] = []
        self.uploads: list[dict] = []
        self.fail_uploads = 0
        self.role = "write"
        self.repo_exists = True

    def whoami(self):
        return {"name": "collab", "auth": {"accessToken": {"role": self.role}}}

    def repo_info(self, repo_id, repo_type=None):
        if not self.repo_exists:
            raise RuntimeError("404 Repository Not Found")
        return {}

    def list_repo_files(self, repo_id, repo_type=None):
        return list(self.files)

    def upload_folder(self, **kw):
        if self.fail_uploads:
            self.fail_uploads -= 1
            raise ConnectionError("hub down")
        root = Path(kw["folder_path"])
        kw["snapshot"] = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}
        self.uploads.append(kw)


class NoListHub(FakeHub):
    def list_repo_files(self, repo_id, repo_type=None):
        raise AssertionError("trigger saved must not need the Hub listing")


def push_weights(hub, step, shards=4, only=None):
    hub.files += [f"global_step_{step}/config.json", f"global_step_{step}/model.safetensors.index.json"]
    hub.files += [f"global_step_{step}/model-{k:05d}-of-{shards:05d}.safetensors" for k in (only or range(1, shards + 1))]


def save(run, step, t):
    d = run / "ckpt" / f"global_step_{step}"
    (d / "actor").mkdir(parents=True, exist_ok=True)
    (d / "data.pt").write_bytes(b"dataloader")
    os.utime(d / "data.pt", (t, t))
    (run / "ckpt" / "latest_checkpointed_iteration.txt").write_text(str(step))


def args(run, stage, **kw):
    a = dict(run_dir=run, repo="collab/TrustMed-RL-test", path_in_repo="telemetry", trigger="pushed", poll=0,
             idle_exit=3600, stage_dir=stage, once=False, check=False, dry_run=False)
    a.update(kw)
    return SimpleNamespace(**a)


def fresh_state():
    return {"synced": float("-inf"), "idle_since": None}


tmp = Path(tempfile.mkdtemp(prefix="hf_telemetry_"))
noproc = tmp / "absent_proc"
t0 = time.time() - 10_000

# --- a run dir mid-training
run = tmp / "runs" / "gigpo8b_full256_seed9_test"
for sub in ("ckpt", "episodes", "curriculum", "retained/global_step_20"):
    (run / sub).mkdir(parents=True)
ROWS = json.dumps({"step": 1}) + "\n" + json.dumps({"step": 2}) + "\n"
(run / "ckpt" / "metrics.jsonl").write_bytes((ROWS + '{"step": 3, "actor/kl').encode())  # row 3 still being written
(run / "slim_records.jsonl").write_bytes(b'{"a": 1}\n')                                 # bytes: no CRLF on Windows
(run / "episodes" / "trajectories.jsonl").write_bytes(b'{"t": 1}\n{"t": 2}\n')
(run / "supervisor.json").write_text('{"best_step": 20}')
(run / "retained" / "retained.json").write_text('{"steps": {"20": "/x"')              # caught mid-rewrite
(run / "curriculum" / "chunk_000.json").write_text('{"header": {}}')
(run / "launch_knobs.json").write_text('{"ALGO": "gigpo"}')
(run / "live_monitor.log").write_bytes(b"step 1 ok\nstep 2 ok\nstep 3 ha")
(run / "train.log").write_text("raw trainer log\n")
(run / "panel_raw.jsonl").write_text('{"judge": "raw"}\n')
(run / "panel_cache.jsonl").write_text('{"judge": "cache"}\n')
(run / "retained" / "global_step_20" / "config.json").write_text("{}")
(run / "retained" / "global_step_20" / "model-00001-of-00004.safetensors").write_bytes(b"w")
os.utime(run / "retained" / "global_step_20" / "config.json", (t0 - 500, t0 - 500))

rels = set(hts.collect(run))
check({"ckpt/metrics.jsonl", "slim_records.jsonl", "episodes/trajectories.jsonl", "supervisor.json", "retained/retained.json",
       "curriculum/chunk_000.json", "launch_knobs.json", "live_monitor.log"} <= rels, f"telemetry selected: {sorted(rels)}")
check(not rels & {"train.log", "panel_raw.jsonl", "panel_cache.jsonl"} and not any("global_step_" in r for r in rels),
      f"raw logs, judge cache/raw and weights are never selected: {sorted(rels)}")

# --- what a finished push looks like
hub = FakeHub()
push_weights(hub, 20, only=[1, 2, 3])
check(hts.pushed_steps(hub.files) == set(), "3 of 4 shards is not a finished push")
push_weights(hub, 20, only=[4])
check(hts.pushed_steps(hub.files) == {20}, "config.json + all 4 shards = pushed")
check(hts.pushed_steps(["global_step_7/model.safetensors"]) == set()
      and hts.pushed_steps(["global_step_7/config.json", "global_step_7/model.safetensors"]) == {7}
      and hts.pushed_steps(["telemetry/global_step_7/config.json", "telemetry/global_step_7/model.safetensors"]) == set(),
      "single-file weights need config.json; nested folders are not checkpoints")

# --- trigger pushed
stage = tmp / "stage"
hub, a, st = FakeHub(), args(run, stage), fresh_state()
save(run, 40, t0)
check(hts.poll(hub, a, stage, st, proc=noproc) is False and hub.uploads == [], "saved but not pushed: no upload")
push_weights(hub, 40)
hts.poll(hub, a, stage, st, proc=noproc)
check(len(hub.uploads) == 1, f"pushed: exactly one upload ({len(hub.uploads)})")
up = hub.uploads[-1]
snap = up["snapshot"]
check(up["repo_id"] == "collab/TrustMed-RL-test" and up["path_in_repo"] == "telemetry" and up["repo_type"] == "model",
      "uploads into <repo>/telemetry of the model repo")
check("global_step_40" in up["commit_message"] and "through step 2" in up["commit_message"],
      f"commit message names the push and the last complete trainer step: {up['commit_message']}")
check(snap.get("ckpt/metrics.jsonl") == ROWS.encode(), "a torn jsonl row is cut, complete rows kept")
check(snap.get("live_monitor.log") == b"step 1 ok\nstep 2 ok\n", "a torn log line is cut")
check("retained/retained.json" not in snap, "a .json caught mid-rewrite is not uploaded")
check(set(snap) == rels - {"retained/retained.json"} | {"ckpt/latest_checkpointed_iteration.txt"},
      f"exactly the telemetry, nothing from the stage bookkeeping: {sorted(snap)}")

with (run / "slim_records.jsonl").open("a") as f:
    f.write('{"a": 2}\n')
hts.poll(hub, a, stage, st, proc=noproc)
check(len(hub.uploads) == 1, "telemetry growth alone never uploads; only a new pushed save does")

staged_traj = stage / "files" / "episodes" / "trajectories.jsonl"
before = staged_traj.stat().st_mtime_ns
save(run, 60, t0 + 100)
push_weights(hub, 60)
(run / "retained" / "retained.json").write_text('{"steps": {"20": "/x"}}')
hts.poll(hub, a, stage, st, proc=noproc)
snap = hub.uploads[-1]["snapshot"]
check(len(hub.uploads) == 2 and b'{"a": 2}' in snap["slim_records.jsonl"]
      and json.loads(snap["retained/retained.json"]) == {"steps": {"20": "/x"}},
      "the next pushed save uploads the grown ledger and the now-complete json")
check(staged_traj.stat().st_mtime_ns == before, "an unchanged file is not copied again")

save(run, 80, t0 + 200)
push_weights(hub, 80)
hub.fail_uploads = 1
hts.poll(hub, a, stage, st, proc=noproc)
check(len(hub.uploads) == 2, "a failed upload records nothing")
hts.poll(hub, a, stage, st, proc=noproc)
check(len(hub.uploads) == 3 and "global_step_80" in hub.uploads[-1]["commit_message"],
      "the save stays pending after a failed upload and the next poll uploads it")

save(run, 60, t0 + 300)                                   # a rollback re-saved step 60, already on the Hub
hts.poll(hub, a, stage, st, proc=noproc)
check(len(hub.uploads) == 4 and "global_step_60" in hub.uploads[-1]["commit_message"], "a re-saved step is a new save")

(run / "final.json").write_text('{"final_step": 60}')
check(hts.poll(hub, a, stage, st, proc=noproc) is True and "final.json" in hub.uploads[-1]["commit_message"]
      and "final.json" in hub.uploads[-1]["snapshot"], "final.json: one last sync carrying final.json, then done")

# --- trigger saved + idle exit
run2 = tmp / "runs" / "saved_trigger"
(run2 / "ckpt").mkdir(parents=True)
(run2 / "ckpt" / "metrics.jsonl").write_text('{"step": 5}\n')
stage2 = tmp / "stage2"
hub2, a2, st2 = NoListHub(), args(run2, stage2, trigger="saved"), fresh_state()
hts.poll(hub2, a2, stage2, st2, proc=noproc)
check(hub2.uploads == [], "trigger saved, no save yet: nothing")
save(run2, 20, time.time() - 50)
hts.poll(hub2, a2, stage2, st2, proc=noproc)
check(len(hub2.uploads) == 1 and "saved" in hub2.uploads[0]["commit_message"],
      "trigger saved uploads on the local save without listing the Hub")

proc = tmp / "proc"
for pid, cmd in (("101", b"python3\0/w/GRPO/launch/full_run_supervisor.py\0--run-dir\0" + str(run2).encode() + b"\0"),
                 ("102", b"python3\0/w/GRPO/launch/live_monitor.py\0--run-dir\0" + str(run2).encode() + b"\0")):
    (proc / pid).mkdir(parents=True)
    (proc / pid / "cmdline").write_bytes(cmd)
check(hts.run_active(run2, proc) is True, "a supervisor naming RUN_DIR = run active")
(proc / "101" / "cmdline").write_bytes(b"python3\0/w/GRPO/launch/full_run_supervisor.py\0--run-dir\0/other/run\0")
check(hts.run_active(run2, proc) is False, "the live monitor alone, or another run's supervisor, is not this run")
check(hts.run_active(run2, noproc) is None, "no /proc: unknown, so the watcher never idle-exits")
a2.idle_exit = 0
check(hts.poll(hub2, a2, stage2, st2, proc=proc) is True and "no run process" in hub2.uploads[-1]["commit_message"],
      "no run process past --idle-exit: one last sync, then done")

# --- preflight and entry modes
good = FakeHub()
check(hts.preflight(good, "collab/r") is None, "a write token that reaches the repo passes")
good.role = "read"
check("read-only" in (hts.preflight(good, "collab/r") or ""), "a read token is refused before training starts")
good.role, good.repo_exists = "write", False
check("not reachable" in (hts.preflight(good, "collab/r") or ""), "a missing or inaccessible repo is refused")


class NoTokenHub(FakeHub):
    def whoami(self):
        raise RuntimeError("401 Unauthorized")


check("token missing" in (hts.preflight(NoTokenHub(), "collab/r") or ""), "no token is refused")
check(hts.run(FakeHub(), args(run, tmp / "stage3", check=True)) == 0, "--check: 0 on a good token and repo")
bad = FakeHub()
bad.role = "read"
check(hts.run(bad, args(run, tmp / "stage3", check=True)) == 2, "--check: 2 on a read token")
hub4 = FakeHub()
check(hts.run(hub4, args(run, tmp / "stage4", once=True)) == 0 and len(hub4.uploads) == 1, "--once uploads now, whatever the trigger")
dry = FakeHub()
check(hts.run(dry, args(run, None, once=True, dry_run=True)) == 0 and dry.uploads == []
      and (run.parent / ".hf_telemetry_stage" / run.name / "files" / "ckpt" / "metrics.jsonl").is_file(),
      "--dry-run stages under <runs root>/.hf_telemetry_stage/<run> and never uploads")
try:
    import fcntl  # noqa: F401
    held = hts.hold_lock(tmp / "stage6")
    check(held is not None and hts.hold_lock(tmp / "stage6") is None, "a second watcher on the same run gets no lock")
except ImportError:                                       # not POSIX: the lock is a no-op there
    pass

# --- the wrapper resolves RUN_DIR with run_full256.sh's own defaults
launcher = (GRPO / "launch" / "run_full256.sh").read_text(encoding="utf-8")
wrapper = (GRPO / "launch" / "run_full256_hf.sh").read_text(encoding="utf-8")
for needle in ('[[ -n "${TRAIN_CONFIG:-}" ]] && source "$TRAIN_CONFIG"', 'SEED_IDX="${SEED_IDX:-1}"',
               'RUN_TAG="${RUN_TAG:-gigpo8b_full256_seed${SEED_IDX}}"', 'RUN_DIR="${RUN_DIR:-/workspace/runs/$RUN_TAG}"'):
    check(needle in launcher and needle in wrapper, f"run_full256_hf.sh and run_full256.sh share: {needle}")
check('exec bash "$HERE/run_full256.sh"' in wrapper and '--check ||' in wrapper,
      "the wrapper checks the token first, then hands over to run_full256.sh unchanged")

if fails:
    print("FAILED:\n - " + "\n - ".join(fails))
    sys.exit(1)
print("hf_telemetry_sync: PASSED (telemetry selection, torn row/json snapshots, restage only moved files, pushed trigger "
      "needs every shard, growth alone never uploads, failed upload retried, re-saved step, saved trigger, final.json and "
      "idle-exit last syncs, /proc probe, preflight no/read token + unreachable repo, --check/--once/--dry-run, lock, "
      "wrapper RUN_DIR defaults)")
