"""Patch 30 (2026-12-09): the consultation collector (verl_integration/consult_rollout.py).

What the collector owes, each checked by RUNNING the patched fork's TrajectoryCollector against the real
SpConsultMultiThreadEnv (scripted patient, ontology judge) with a scripted engine in place of vLLM:

  P1 the patch set on a pristine fork: one anchor each, the markers and the module copy land, a second
     pass reads 'already', no marker is introduced by another edit of the same file
  P2 run_rl.sh, on every launch whatever the panel policy: a fork without Patch 30, or with a copy of the
     module that is not this tree's, stops the launch before any GPU time; so does a switch that cannot be
     read (schedule, linger, a timing path the trainer's config override would misread). Where a POSIX bash
     is at hand the launcher's own lines are run by it
  P3 the patched worker (its three methods run on recorders): the session wakes the engine, calls inside
     it only generate
  R1 schedule 'turns' hands the trainer the same rows as the old loop (schedule 'legacy'), consultation
     by consultation, while only consultations still in progress go to the engine
  R2 the engine is woken once before the first reply and released once after the last, also when the
     engine, the wake or a patient / tool step fails, and never before a call still on its way has
     returned; 'legacy' keeps waking it per call; a worker group without the two methods still works
  R3 one line per collection in rollout_timing.jsonl: prepare input / doctor reply / patient or tool,
     engine wake and release, summing to the wall time, complete groups per hour, and the share of the
     collection the GPU workers spent generating (one scale for every schedule)
  R4 schedule 'ready': a consultation whose patient or tool is slow does not hold the others back, and
     every consultation still gets exactly the rows of its own course; who is called (one worker only
     inside a session, for vLLM, without tensor parallel); when a free worker leaves; the time engine and
     patients were awaited together is its own stage; the clocks are read where things happen
  R5 a prompt over data.max_prompt_length ends that consultation only, under every schedule (the fork's
     own success bookkeeping came up one entry short for such a consultation and failed its length check)
  R6 a group counts as complete only when all its consultations reached a conclusion; a consultation that
     reaches env.max_steps without one stops the collection by name (the old loop stopped there too)
  R7 an environment the collector cannot step one consultation at a time is refused by name
  R8 tools/rollout_timing.py reads the lines the collector writes (no hand-made lines): the three schedules
     side by side on the same step
  R9 schedule 'ready' with shuffled patient / tool and reply times, 1 to 4 workers, every kind of lane,
     with and without an aborted consultation or a failing step (SOAK=<n> runs, default 10): every
     consultation still gets exactly its own rows, the engine is released once, the collection ends
  R10 the switches travel in the trainer config (env.rollout_*, typed as hydra hands them, composed with
     the fork's own trainer config where hydra is installed); the environment variable is the fallback
  R11 a collection that has heard nothing for a while says what it is waiting for

Needs a verl-agent clone with FORK_SHA in its history (FORK_GIT=<clone>, else D:/TrustMed-RL/verl-agent or
D:/Trustmed-RL/_verl_upgrade/verl-agent-next) and tensordict + omegaconf; without them the run sections are
skipped and said so. Path-agnostic otherwise.

    python tests/test_consult_rollout.py
"""
from __future__ import annotations

import ast
import atexit
import copy
import gc
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

GRPO = Path(__file__).resolve().parents[2]
LH = GRPO / "core"
VI = LH / "verl_integration"
_original_env = {k: os.environ.get(k) for k in ("SP_CONSULT_HOME", "INTEGRITY_CHECK")}
os.environ["SP_CONSULT_HOME"] = str(LH)
os.environ["INTEGRITY_CHECK"] = "0"                     # the launcher's value for a run without the check
for _p in (GRPO / "launch", GRPO / "tools", VI, LH):
    sys.path.insert(0, str(_p))

fails: list[str] = []


def check(cond, msg):
    if not cond:
        fails.append(msg)


def section(title):
    def deco(fn):
        fn.title = title
        return fn
    return deco


TMP = Path(tempfile.mkdtemp(prefix="consult_rollout_"))
atexit.register(lambda: shutil.rmtree(TMP, ignore_errors=True))

FORK_FILES = ["agent_system/multi_turn_rollout", "agent_system/environments/__init__.py",
              "agent_system/environments/base.py", "agent_system/environments/env_manager.py",
              "agent_system/environments/prompts", "agent_system/memory", "agent_system/reward_manager",
              "gigpo", "verl"]
P30_MARKERS = {"agent_system/multi_turn_rollout/rollout_loop.py": ["Patch 30a", "Patch 30b"],
               "verl/workers/fsdp_workers.py": ["Patch 30c", "Patch 30d", "Patch 30e"]}


def load_pfx():
    spec = importlib.util.spec_from_file_location("pfx", VI / "patch_fork_extra.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def find_clone() -> Path | None:
    for cand in (os.environ.get("FORK_GIT"), "D:/TrustMed-RL/verl-agent", "D:/Trustmed-RL/_verl_upgrade/verl-agent-next"):
        if cand and (Path(cand) / ".git").exists():
            return Path(cand)
    return None


def build_fork() -> tuple[Path | None, str]:
    """A pristine fork at FORK_SHA with patch_fork.py + patch_fork_extra.py applied, as setup_rl_box.sh does."""
    clone = find_clone()
    m = re.search(r"^FORK_SHA=([0-9a-f]{7,40})", (VI / "setup_rl_box.sh").read_text(encoding="utf-8"), re.M)
    if clone is None or m is None:
        return None, "no verl-agent clone (FORK_GIT)"
    git = ["git", "-c", "safe.directory=*", "-C", str(clone)]
    tar = subprocess.run([*git, "archive", "--format=tar", m.group(1), *FORK_FILES], capture_output=True)
    if tar.returncode != 0:
        return None, f"git archive failed: {tar.stderr.decode(errors='replace')[-200:]}"
    global FORK_TAR
    FORK_TAR = tar.stdout
    fork = TMP / "fork"
    fork.mkdir()
    with tarfile.open(fileobj=io.BytesIO(tar.stdout)) as tf:
        tf.extractall(fork, filter="data")
    log = []
    for script in ("patch_fork.py", "patch_fork_extra.py"):
        r = subprocess.run([sys.executable, str(VI / script), "--fork", str(fork)], capture_output=True, text=True)
        log.append(r.stdout + r.stderr)
        if r.returncode != 0:
            return fork, f"{script} failed on the pristine fork: {(r.stdout + r.stderr)[-400:]}"
    return fork, "\n".join(log)


FORK_TAR = None
FORK, FORK_LOG = build_fork()


@section("P1 the patch set on a pristine fork")
def _p1():
    if FORK is None:
        print(f"   ({FORK_LOG}: skipped)")
        return
    check("failed on the pristine fork" not in FORK_LOG and "anchor count != 1" not in FORK_LOG, FORK_LOG[-400:])
    pfx = load_pfx()
    p30 = [e for e in pfx.EDITS if e.name.startswith("P30")]
    check(len(p30) == 5, f"five P30 edits registered (a-e), got {[e.name for e in p30]}")
    for e in p30:
        check(e.marker in e.repl, f"{e.name}: its own marker {e.marker!r} must be in its replacement")
        for o in pfx.EDITS:
            if o is not e and o.rel == e.rel:
                check(e.marker not in o.repl, f"{e.name}: marker {e.marker!r} is introduced by {o.name}")
                check(o.marker not in e.repl, f"{e.name}: its replacement introduces {o.name}'s marker {o.marker!r}")
    for rel, markers in P30_MARKERS.items():
        txt = (FORK / rel).read_text(encoding="utf-8")
        ast.parse(txt)
        for mk in markers:
            check(txt.count(mk) >= 1, f"{rel}: marker {mk!r} absent after the fresh-fork pass")
    copied = FORK / "agent_system/multi_turn_rollout/consult_rollout.py"
    check(copied.exists() and copied.read_bytes() == (VI / "consult_rollout.py").read_bytes(),
          "patch_fork.py copies verl_integration/consult_rollout.py beside the fork's collector, byte for byte")
    again = subprocess.run([sys.executable, str(VI / "patch_fork_extra.py"), "--fork", str(FORK), "--check"],
                           capture_output=True, text=True)
    rows = [ln for ln in again.stdout.splitlines() if ln.strip().startswith("P30")]
    check(again.returncode == 0 and len(rows) == 5 and all("already" in ln for ln in rows),
          f"post-apply --check: every P30 edit reads 'already': {rows}")
    rl = (FORK / "agent_system/multi_turn_rollout/rollout_loop.py").read_text(encoding="utf-8")
    check("Patch 28" in rl and "Patch 26" in rl and "Patch 11" in rl, "the older collector patches are still in place")
    # the clones that exist today carry every earlier patch and not this one: a second pass adds Patch 30 alone
    # and ends at the same files as a fresh pass
    old = TMP / "fork_before_p30"
    old.mkdir()
    with tarfile.open(fileobj=io.BytesIO(FORK_TAR)) as tf:
        tf.extractall(old, filter="data")
    without = ("import importlib.util, sys\n"
               "spec = importlib.util.spec_from_file_location('pfx', sys.argv[1])\n"
               "mod = importlib.util.module_from_spec(spec)\n"
               "spec.loader.exec_module(mod)\n"
               "mod.EDITS[:] = [e for e in mod.EDITS if not e.name.startswith('P30')]\n"
               "sys.argv = [sys.argv[1], '--fork', sys.argv[2]]\n"
               "sys.exit(mod.main())\n")
    r0 = subprocess.run([sys.executable, str(VI / "patch_fork.py"), "--fork", str(old)], capture_output=True, text=True)
    r1 = subprocess.run([sys.executable, "-c", without, str(VI / "patch_fork_extra.py"), str(old)], capture_output=True, text=True)
    before = {rel: (old / rel).read_text(encoding="utf-8") for rel in P30_MARKERS}
    check(r0.returncode == 0 and r1.returncode == 0 and all("Patch 30" not in t and "Patch 28" in before[
        "agent_system/multi_turn_rollout/rollout_loop.py"] for t in before.values()),
          f"fixture: a clone with every patch but Patch 30: {(r1.stdout + r1.stderr)[-300:]}")
    r2 = subprocess.run([sys.executable, str(VI / "patch_fork_extra.py"), "--fork", str(old)], capture_output=True, text=True)
    done = [ln.strip() for ln in r2.stdout.splitlines() if ln.strip().startswith("+ patched:")]
    check(r2.returncode == 0 and len(done) == 5 and all("P30" in ln for ln in done),
          f"an already-patched clone takes the five Patch 30 edits and nothing else: {done} {r2.stderr[-300:]}")
    for rel in P30_MARKERS:
        check((old / rel).read_bytes() == (FORK / rel).read_bytes(), f"{rel}: the same file as a fresh pass leaves")
    import patch_fork                                    # a skeleton clone (other suites build one) takes the copy too
    bare = TMP / "bare_fork"
    try:
        patch_fork.copy_modules(bare)
        check((bare / "agent_system/multi_turn_rollout/consult_rollout.py").read_bytes() == (VI / "consult_rollout.py").read_bytes(),
              "copy_modules on an empty directory leaves the collector module there")
    except Exception as ex:  # noqa: BLE001
        check(False, f"copy_modules on an empty directory: {type(ex).__name__}: {ex}")


@section("P3 the patched worker: the engine is woken by the session, not by the calls inside it")
def _p3():
    """Runs the three methods of the patched fsdp_workers.py (their own source, cut out of the class) on a
    worker made of recorders: what the sharding manager and the device are asked to do, in order."""
    if FORK is None:
        print(f"   ({FORK_LOG}: skipped)")
        return
    tree = ast.parse((FORK / "verl/workers/fsdp_workers.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ActorRolloutRefWorker")
    names = ("rollout_session_begin", "rollout_session_end", "generate_sequences")
    fns = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    check(sorted(f.name for f in fns) == sorted(names), f"the worker has the three methods: {[f.name for f in fns]}")
    if len(fns) != 3:
        return
    for fn in fns:
        check(any("ONE_TO_ALL" in ast.unparse(d) for d in fn.decorator_list) == (fn.name != "generate_sequences"),
              f"{fn.name}: registered for {'every worker at once' if fn.name != 'generate_sequences' else 'a share of the batch'}")
        fn.decorator_list = []
        fn.returns = None
        for a in fn.args.args:
            a.annotation = None
    mod = ast.fix_missing_locations(ast.Module(body=fns, type_ignores=[]))
    log: list[str] = []

    class Device:
        def current_device(self):
            return "cpu"

        def empty_cache(self):
            log.append("empty_cache")

    class Manager:
        def __enter__(self):
            log.append("enter")

        def __exit__(self, *exc):
            log.append("exit")

        def preprocess_data(self, data):
            return data

        def postprocess_data(self, data):
            return data

    class Moves:
        def __init__(self):
            self.meta_info = {}

        def to(self, device):
            return self

    ns = {"get_torch_device": Device, "log_gpu_memory_usage": lambda *a, **k: None, "logger": None}
    exec(compile(mod, "patched_fsdp_workers", "exec"), ns)
    worker = SimpleNamespace(_is_rollout=True, generation_config=None, rollout_sharding_manager=Manager(),
                             tokenizer=SimpleNamespace(eos_token_id=1, pad_token_id=0),
                             rollout=SimpleNamespace(generate_sequences=lambda prompts: (log.append("generate"), Moves())[1]))
    gen, begin, end = (lambda: ns["generate_sequences"](worker, Moves())), ns["rollout_session_begin"], ns["rollout_session_end"]
    gen()
    check(log == ["enter", "generate", "exit", "empty_cache"], f"no session: the call wakes, generates, releases: {log}")
    log.clear()
    begin(worker)
    begin(worker)
    check(log == ["enter"], f"session begin wakes the engine once, a second begin does nothing: {log}")
    log.clear()
    for _ in range(3):
        gen()
    check(log == ["generate"] * 3,
          f"inside a session a call only generates: no wake, no release, and the device cache is left alone while "
          f"the engine holds its memory: {log}")
    log.clear()
    end(worker)
    end(worker)
    check(log == ["exit", "empty_cache"], f"session end releases once and empties the cache after it: {log}")
    log.clear()
    gen()
    check(log == ["enter", "generate", "exit", "empty_cache"], f"after the session a call is on its own again: {log}")
    log.clear()
    end(worker)
    check(log == [], f"an end without a begin does nothing: {log}")


PREFLIGHT_CALL = 'python3 - "$LH/verl_integration" "$FORK_DIR" "$RUN_DIR" <<\'PY\' || exit 1\n'


def preflight(fork: Path, **env) -> tuple[int, str]:
    """The python the launcher runs for Patch 30, on this test's fork, with the launcher's own argument order."""
    sh = (GRPO / "launch" / "run_rl.sh").read_text(encoding="utf-8")
    head, _, rest = sh.partition("# >>> Patch 30 preflight")
    block, found, _ = rest.partition("# <<< Patch 30 preflight")
    if not found or PREFLIGHT_CALL not in block:
        return -1, "run_rl.sh has no Patch 30 preflight block"
    code = block.split(PREFLIGHT_CALL, 1)[1].split("\nPY\n", 1)[0]
    base = {k: v for k, v in os.environ.items() if not k.startswith("ROLLOUT_")}
    r = subprocess.run([sys.executable, "-X", "utf8", "-", str(VI), str(fork), str(TMP / "some_run")], input=code,
                       capture_output=True, text=True, encoding="utf-8", env=dict(base, **env))
    return r.returncode, r.stdout + r.stderr


def find_bash() -> str | None:
    """A POSIX bash to run the launcher's own lines with. On Windows only inside a Git Bash / MSYS session:
    a bare `bash` elsewhere is the WSL launcher, which does not see these paths."""
    if os.name == "nt" and not os.environ.get("MSYSTEM"):
        return None
    for cand in (os.path.join(os.environ.get("EXEPATH", ""), "bash.exe") if os.name == "nt" else "", shutil.which("bash")):
        if cand and os.path.isfile(cand) and "system32" not in cand.lower():
            return cand
    return None


def launcher_lines(fork: Path, **env) -> tuple[int, str] | None:
    """The launcher's Patch 30 lines as they stand in run_rl.sh (defaults, export, the check), run by bash under
    the launcher's own shell options. None where there is no bash to run them with."""
    bash = find_bash()
    if bash is None:
        return None
    sh = (GRPO / "launch" / "run_rl.sh").read_text(encoding="utf-8")
    block = sh.split("# >>> Patch 30 preflight", 1)[1].split("# <<< Patch 30 preflight", 1)[0]
    script = TMP / "p30_lines.sh"
    script.write_text('set -euo pipefail\npython3() { "$PY" -X utf8 "$@"; }\n# >>> Patch 30 preflight' + block
                      + '\necho "schedule=$ROLLOUT_SCHEDULE session=$ROLLOUT_ENGINE_SESSION linger=$ROLLOUT_LINGER_S '
                        'timing=$ROLLOUT_TIMING"\n', encoding="utf-8", newline="\n")
    base = {k: v for k, v in os.environ.items() if not k.startswith("ROLLOUT_")}
    # Git Bash rewrites a value that looks like a POSIX path before a Windows program sees it: not here
    base.update(MSYS_NO_PATHCONV="1", MSYS2_ARG_CONV_EXCL="*", MSYS2_ENV_CONV_EXCL="*")
    r = subprocess.run([bash, script.as_posix()], capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=dict(base, PY=sys.executable, LH=LH.as_posix(), RUN_DIR=(TMP / "some_run").as_posix(),
                                FORK_DIR=Path(fork).as_posix(), **env))
    return r.returncode, r.stdout + r.stderr


@section("P2 the launcher's Patch 30 preflight")
def _p2():
    if FORK is None:
        print(f"   ({FORK_LOG}: skipped)")
        return
    sh = (GRPO / "launch" / "run_rl.sh").read_text(encoding="utf-8")
    rc, said = preflight(FORK, ROLLOUT_SCHEDULE="turns")
    check(rc == 0 and "FATAL" not in said and "schedule=turns" in said and "rollout_timing.jsonl" in said,
          f"a patched fork passes and the launch log says what will run: {rc} {said[-300:]}")
    if rc == -1:
        return
    block = sh.split("# >>> Patch 30 preflight", 1)[1].split("# <<< Patch 30 preflight", 1)[0]
    crops = sh.split('if [[ "$PANEL_POLICY" == "crops_only" ]]; then', 1)[1].split("\nfi\n", 1)[0]
    check("Patch 30" not in crops, "not inside the crops_only preflight: every launch collects through Patch 30")
    check(sh.index("# <<< Patch 30 preflight") < sh.index("python3 -m verl.trainer.main_ppo"), "before the trainer starts")
    check('ROLLOUT_SCHEDULE="${ROLLOUT_SCHEDULE:-turns}"' in block and "export ROLLOUT_SCHEDULE" in block,
          "the default schedule is settled by the launcher and handed to the trainer")
    check('FORK_DIR="${FORK_DIR:-$PWD}"' in block, "the clone is located here too: no other preflight may have run")
    for bad in ("async", "Turns "):
        rc, said = preflight(FORK, ROLLOUT_SCHEDULE=bad)
        check(rc == 1 and "FATAL" in said and "ROLLOUT_SCHEDULE" in said and "turns" in said and "legacy" in said,
              f"ROLLOUT_SCHEDULE={bad!r} stops the launch and names the three: {rc} {said[-200:]}")
    rc, said = preflight(FORK, ROLLOUT_SCHEDULE="ready", ROLLOUT_ENGINE_SESSION="0", ROLLOUT_LINGER_S="0.5")
    check(rc == 0 and "schedule=ready" in said, f"ready with its two knobs: {rc} {said[-200:]}")
    for name, value in (("ROLLOUT_ENGINE_SESSION", "yes"), ("ROLLOUT_LINGER_S", "soon"), ("ROLLOUT_LINGER_S", "-1"),
                        ("ROLLOUT_LINGER_S", "inf"), ("ROLLOUT_LINGER_S", "nan"), ("ROLLOUT_LINGER_S", "1e12"),
                        ("ROLLOUT_LINGER_S", "601")):
        rc, said = preflight(FORK, ROLLOUT_SCHEDULE="ready", **{name: value})
        check(rc == 1 and "FATAL" in said and name in said, f"{name}={value!r} stops the launch: {rc} {said[-200:]}")
    # ROLLOUT_TIMING travels to the trainer as a config override: a character the override grammar reads as
    # syntax would stop the trainer at start, `null` would come out as a file of that name, and a relative path
    # would land wherever the trainer's actor happens to run
    for value in ("/runs/a,b/t.jsonl", "/runs/(x)/t.jsonl", "/runs/a=b/t.jsonl", "/runs/${x}/t.jsonl", "/runs/a b/t.jsonl",
                  "/runs/[1]/t.jsonl", "/runs/{a}/t.jsonl", "/runs/it's/t.jsonl", "/runs/#1/t.jsonl",
                  "null", "true", "1", "ckpt/t.jsonl", "~/t.jsonl"):
        rc, said = preflight(FORK, ROLLOUT_SCHEDULE="turns", ROLLOUT_TIMING=value)
        check(rc == 1 and "FATAL" in said and "ROLLOUT_TIMING" in said, f"ROLLOUT_TIMING={value!r} stops the launch: {rc} {said[-200:]}")
    for value in ("off", "OFF", "/workspace/runs/gigpo-v2_A.seed2/ckpt/x:y@z+w/t-1.jsonl"):
        rc, said = preflight(FORK, ROLLOUT_SCHEDULE="turns", ROLLOUT_TIMING=value)
        check(rc == 0 and "FATAL" not in said, f"ROLLOUT_TIMING={value!r} passes: {rc} {said[-200:]}")
    # the launcher's own lines, run by bash: what a launch with nothing set, an empty value or a bad one does
    probe = launcher_lines(FORK)
    if probe is None:
        print("   (no POSIX bash here: the launcher's own lines were not run, only their python)")
    else:
        rc, said = probe
        check(rc == 0 and "schedule=turns session=auto linger=auto timing=auto" in said and "rollout: schedule=turns" in said,
              f"nothing set: the launcher settles turns and leaves the other three to the collector: {rc} {said[-300:]}")
        rc, said = launcher_lines(FORK, ROLLOUT_SCHEDULE="", ROLLOUT_LINGER_S="")
        check(rc == 0 and "schedule=turns" in said and "linger=auto" in said, f"an empty value is the default: {rc} {said[-300:]}")
        rc, said = launcher_lines(FORK, ROLLOUT_SCHEDULE="ready", ROLLOUT_ENGINE_SESSION="0", ROLLOUT_LINGER_S="0.5",
                                  ROLLOUT_TIMING="/some/where/t.jsonl")
        check(rc == 0 and "schedule=ready session=0 linger=0.5 timing=/some/where/t.jsonl" in said and "one lane" in said,
              f"the four switches reach the trainer command as given: {rc} {said[-300:]}")
        for name, value in (("ROLLOUT_SCHEDULE", "async"), ("ROLLOUT_LINGER_S", "inf"), ("ROLLOUT_TIMING", "/runs/a,b/t.jsonl")):
            rc, said = launcher_lines(FORK, **{name: value})
            check(rc == 1 and "FATAL" in said and name in said and "schedule=" not in said.split("FATAL", 1)[1],
                  f"{name}={value!r}: the launcher stops before the trainer command: {rc} {said[-300:]}")
        rc, said = launcher_lines(TMP / "no_clone_here")
        check(rc == 1 and "FATAL" in said and "FORK_DIR" in said, f"no clone: the launcher stops: {rc} {said[-300:]}")
    # a clone that was never given Patch 30, one that lost the module, one whose module is an older copy
    for tag, damage, word in (
            ("no_loop_patch", lambda f: (f / "agent_system/multi_turn_rollout/rollout_loop.py").write_text(
                (f / "agent_system/multi_turn_rollout/rollout_loop.py").read_text(encoding="utf-8").replace("Patch 30b", "Patch XXb"),
                encoding="utf-8"), "patch_fork_extra.py"),
            ("no_worker_patch", lambda f: (f / "verl/workers/fsdp_workers.py").write_text(
                (f / "verl/workers/fsdp_workers.py").read_text(encoding="utf-8").replace("Patch 30c", "Patch XXc"),
                encoding="utf-8"), "patch_fork_extra.py"),
            ("no_module", lambda f: (f / "agent_system/multi_turn_rollout/consult_rollout.py").unlink(), "patch_fork.py"),
            ("stale_module", lambda f: (f / "agent_system/multi_turn_rollout/consult_rollout.py").write_bytes(
                (f / "agent_system/multi_turn_rollout/consult_rollout.py").read_bytes() + b"\n# an older copy\n"), "patch_fork.py")):
        clone = TMP / f"p2_{tag}"
        for rel in ("agent_system/multi_turn_rollout/rollout_loop.py", "agent_system/multi_turn_rollout/consult_rollout.py",
                    "verl/workers/fsdp_workers.py", "verl/trainer/ppo/ray_trainer.py"):
            (clone / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(FORK / rel, clone / rel)
        damage(clone)
        rc, said = preflight(clone, ROLLOUT_SCHEDULE="turns")
        check(rc == 1 and "FATAL" in said and "Patch 30" in said and word in said,
              f"{tag}: the launch stops and names the script that repairs it ({word}): {rc} {said[-300:]}")
    rc, said = preflight(TMP / "no_clone_here", ROLLOUT_SCHEDULE="turns")
    check(rc == 1 and "FATAL" in said and "FORK_DIR" in said, f"no clone at FORK_DIR: {rc} {said[-200:]}")
    # the trainer runs in a Ray actor: what the launcher exports reaches it only when Ray starts under the
    # launcher (envs.py says the same of INTEGRITY_CHECK). The switches therefore travel in its config too.
    trainer_cmd = sh.split("python3 -m verl.trainer.main_ppo", 1)[1]
    for key, var in (("rollout_schedule", "ROLLOUT_SCHEDULE"), ("rollout_engine_session", "ROLLOUT_ENGINE_SESSION"),
                     ("rollout_linger_s", "ROLLOUT_LINGER_S"), ("rollout_timing", "ROLLOUT_TIMING")):
        check(f'+env.{key}="${var}"' in trainer_cmd, f"the trainer command hands over env.{key} from {var}")
        check(f'{var}="${{{var}:-' in block, f"{var} has a value before the trainer command is built")
    rc, said = preflight(FORK, ROLLOUT_SCHEDULE="ready", ROLLOUT_ENGINE_SESSION="auto", ROLLOUT_LINGER_S="auto",
                         ROLLOUT_TIMING="auto")
    check(rc == 0 and "schedule=ready" in said, f"the launcher's own defaults pass its check: {rc} {said[-200:]}")
    rc, said = preflight(FORK, ROLLOUT_SCHEDULE="ready", ROLLOUT_ENGINE_SESSION="0")
    check(rc == 0 and "one lane" in said, f"ready without the engine session: the launch log says what will run: {rc} {said[-300:]}")
    rc, said = preflight(FORK, ROLLOUT_SCHEDULE="turns", ROLLOUT_TIMING="/some/where/t.jsonl")
    check(rc == 0 and "/some/where/t.jsonl" in said, f"a timing file named by ROLLOUT_TIMING is the one announced: {rc} {said[-300:]}")
    knobs = sh.split('"$RUN_DIR/launch_knobs.gen${RUN_GENERATION}.json" <<\'PY\'', 1)
    recorded = knobs[1].split("\nPY\n", 1)[0] if len(knobs) == 2 else ""
    for var in ("ROLLOUT_SCHEDULE", "ROLLOUT_ENGINE_SESSION", "ROLLOUT_LINGER_S", "ROLLOUT_TIMING"):
        check(f'"{var}"' in recorded, f"the run's launch record (launch_knobs.json) keeps {var}")


# ----------------------------------------------------------------------------------------------------------
# the run harness: real fork collector + real environment, scripted patient, scripted engine
# ----------------------------------------------------------------------------------------------------------
RUN_SKIP = ""
if FORK is None or not (FORK / "agent_system/multi_turn_rollout/consult_rollout.py").exists():
    RUN_SKIP = "no patched fork with the collector module"
else:
    try:
        import numpy as np
        import torch
        import tensordict  # noqa: F401
        from omegaconf import OmegaConf
        for _name in ("ray", "datasets"):               # imported at module level by the fork, never called here
            if importlib.util.find_spec(_name) is None:
                _m = types.ModuleType(_name)
                _m.ObjectRef = object
                sys.modules[_name] = _m
        sys.path.insert(0, str(FORK))
        from agent_system.multi_turn_rollout import rollout_loop as RL
        from agent_system.multi_turn_rollout import consult_rollout as CR
        from verl import DataProto
        from tensordict import TensorDict
        import sp_consult as m
        from env_package.sp_consult import envs as E
        from env_package.sp_consult import SpConsultEnvironmentManager, sp_consult_projection
    except Exception as _e:  # noqa: BLE001
        RUN_SKIP = f"{type(_e).__name__}: {_e}"

R = "<reasoning>scripted</reasoning>\n"
BEGIN = R + "<action>begin_workup</action>"
ORDER_CT = R + "<action>order_tests: Imaging/Computed Tomography</action>"
CONSULT = R + "<action>consult_specialist: radiology</action>"
FINAL = R + "<action>final_diagnosis: Invasive Aspergillosis</action>"
BAD = "I would rather wait and see."                    # no action tag: a malformed reply
OPEN = json.dumps({"answer": "The swelling started weeks ago.", "used_fact_ids": [], "unknown_topics": []})
KW = {"max_asks": 10, "max_workup_turns": 20, "max_searches": 3, "search_enabled": False}
# six consultations = two groups of three; courses of different length, one with a malformed reply
SCRIPTS = {0: [BEGIN, ORDER_CT, CONSULT, FINAL], 1: [BEGIN, FINAL], 2: [BEGIN, FINAL],
           3: [BEGIN, FINAL], 4: [BEGIN, ORDER_CT, CONSULT, FINAL], 5: [BEGIN, BAD, FINAL]}
GROUP_N, ENV_NUM = 3, 2
N = GROUP_N * ENV_NUM
SLOT = re.compile(r"\[\[slot (\d+)\]\]")


class Scripted:
    def __init__(self, outputs):
        self.outputs, self.model = list(outputs), "scripted"

    def complete(self, messages, pmcid, phase, step=None):
        return self.outputs.pop(0)


class CharTok:
    """One token per character: what the engine returns decodes to exactly the scripted reply."""
    pad_token_id, eos_token_id = 0, 1

    def apply_chat_template(self, chat, add_generation_prompt=True, tokenize=False, **kw):
        return "".join(f"<|{c['role']}|>\n{c['content']}\n" for c in chat) + "<|assistant|>\n"

    def encode(self, text, add_special_tokens=False):
        return [ord(c) + 2 for c in text]

    def __call__(self, text, return_tensors="pt", add_special_tokens=False):
        ids = torch.tensor([self.encode(text)], dtype=torch.long)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(int(i) - 2) for i in ids if int(i) >= 2)

    def batch_decode(self, batch, skip_special_tokens=True):
        return [self.decode(row) for row in batch]


class Engine:
    """Stands where actor_rollout_wg stands. Replies by the script of the consultation a prompt belongs to
    (the test collector writes the slot at the end of every prompt) and keeps a log of what it was asked."""
    RESP = 96

    def __init__(self, scripts, world_size=2, delay=0.0, wake=0.0, release=0.0):
        self.tok, self.scripts = CharTok(), {k: list(v) for k, v in scripts.items()}
        self.world_size, self.delay, self.wake, self.release = world_size, delay, wake, release
        self.turn = {k: 0 for k in scripts}
        self.calls: list[dict] = []                     # one entry per generate call
        self.events: list[str] = []                     # begin / gen / end, in order
        self.workers = [f"worker{i}" for i in range(world_size)]
        self._lanes = {w: ThreadPoolExecutor(max_workers=1) for w in self.workers}
        self.fail_at = None

    # -- the two session methods of the patched worker ---------------------------------------------------
    def rollout_session_begin(self):
        time.sleep(self.wake)
        self.events.append("begin")
        self.t_begin = time.perf_counter()
        return [True] * self.world_size

    def rollout_session_end(self):
        # every worker takes the call in its own order, after the reply it is still generating (a ray actor
        # runs one call at a time); a whole-group call sent from another thread has no such place in line
        for queued in [lane.submit(lambda: None) for lane in self._lanes.values()]:
            queued.result()
        time.sleep(self.release)
        self.events.append("end")
        return [True] * self.world_size

    # -- generation --------------------------------------------------------------------------------------
    def generate_sequences(self, prompts, worker="all"):
        t_in = time.perf_counter()
        time.sleep(self.delay)
        idx = prompts.batch["input_ids"]
        raw = list(prompts.non_tensor_batch["raw_prompt_ids"])
        slots = [int(SLOT.findall(self.tok.decode(ids))[-1]) for ids in raw]
        # the ray worker group cuts a whole-group call into one equal share per worker
        assert worker != "all" or len(slots) % self.world_size == 0, \
            f"a whole-group call of {len(slots)} rows cannot be shared among {self.world_size} workers"
        if self.fail_at is not None and len(self.calls) == self.fail_at:
            raise RuntimeError("engine failure (scripted)")
        replies, in_call = [], {}
        for s in slots:
            if s not in in_call:                        # a padding copy of a row gets the same reply
                script, t = self.scripts.get(s, []), self.turn.get(s, 0)
                in_call[s] = script[t] if t < len(script) else "noop"
                self.turn[s] = t + 1
            replies.append(in_call[s])
        self.calls.append({"rows": len(slots), "slots": slots, "distinct": sorted(in_call), "worker": worker,
                           "prompt_tokens": {s: len(r) for s, r in zip(slots, raw)}, "t0": t_in, "t": time.perf_counter()})
        self.events.append("gen")
        resp = torch.full((len(slots), self.RESP), self.tok.pad_token_id, dtype=torch.long)
        rmask = torch.zeros((len(slots), self.RESP), dtype=prompts.batch["attention_mask"].dtype)
        for j, text in enumerate(replies):
            ids = self.tok.encode(text)[: self.RESP - 1] + [self.tok.eos_token_id]
            resp[j, : len(ids)] = torch.tensor(ids)
            rmask[j, : len(ids)] = 1
        pos = prompts.batch["position_ids"]
        delta = torch.arange(1, self.RESP + 1).unsqueeze(0).expand(len(slots), -1)
        batch = TensorDict({"prompts": idx, "responses": resp, "input_ids": torch.cat([idx, resp], dim=-1),
                            "rollout_log_probs": torch.zeros((len(slots), self.RESP), dtype=torch.float32),
                            "attention_mask": torch.cat([prompts.batch["attention_mask"], rmask], dim=-1),
                            "position_ids": torch.cat([pos, pos[..., -1:] + delta], dim=-1)},
                           batch_size=len(slots))
        rest = {k: v for k, v in prompts.non_tensor_batch.items() if k not in ("raw_prompt_ids", "multi_modal_data")}
        return DataProto(batch=batch, non_tensor_batch=rest)

    # -- one worker at a time, the way the ray worker group hands out a single remote call ---------------
    def _execute_remote_single_worker(self, worker, method_name, *args, **kwargs):
        assert method_name == "generate_sequences", method_name
        fut = self._lanes[worker].submit(self.generate_sequences, *args, worker=worker, **kwargs)
        return SimpleNamespace(future=lambda: fut)


class EngineNoSession(Engine):
    rollout_session_begin = None
    rollout_session_end = None


class EngineOneLane(Engine):
    """A worker group that cannot be called one worker at a time: schedule 'ready' has one lane."""
    _execute_remote_single_worker = None


class EngineBadWake(Engine):
    """The wake fails after some worker has already opened its session."""

    def rollout_session_begin(self):
        self.events.append("begin")
        raise RuntimeError("wake failed (scripted)")


class EngineSpawned(Engine):
    """A spawned colocated worker group (ray/base.py spawn): on the worker the method is called
    `<role>_generate_sequences`; the group carries that attribute and its short alias as ONE object, next to
    the other roles' methods of the same name."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        fn = self.generate_sequences
        self.__dict__["actor_rollout_generate_sequences"] = fn
        self.__dict__["generate_sequences"] = fn
        self.__dict__["ref_generate_sequences"] = lambda *a2, **k2: None
        self.asked: list[str] = []

    def _execute_remote_single_worker(self, worker, method_name, *args, **kwargs):
        self.asked.append(method_name)
        if method_name != "actor_rollout_generate_sequences":
            raise AttributeError(f"'ActorHandle' object has no attribute {method_name!r}")
        fut = self._lanes[worker].submit(self.generate_sequences, *args, worker=worker, **kwargs)
        return SimpleNamespace(future=lambda: fut)


class EngineHandleRefuses(Engine):
    """Per-worker calls are refused at the actor handle."""

    def _execute_remote_single_worker(self, worker, method_name, *args, **kwargs):
        raise AttributeError(f"'ActorHandle' object has no attribute {method_name!r}")


class InFlight:
    """Counts the environment steps that are running right now (`with` around each)."""

    def __init__(self):
        import threading
        self._n, self._cond = 0, threading.Condition()

    def __enter__(self):
        with self._cond:
            self._n += 1

    def __exit__(self, *exc):
        with self._cond:
            self._n -= 1
            self._cond.notify_all()

    def wait_idle(self, timeout: float) -> bool:
        with self._cond:
            return self._cond.wait_for(lambda: self._n == 0, timeout)

    def count(self) -> int:
        return self._n


ALL_STEPPING: list = []                 # one InFlight per run(): what stuck_at_the_end() looks at


def stuck_at_the_end(grace: float = 5.0) -> str | None:
    """Names what would keep this process from ending: an environment step that never returned, or a thread of
    the collector still alive. Executor threads are joined when the interpreter exits, so one of them stuck in
    a step holds the exit for ever (a test run that printed its verdict and then never came back)."""
    import threading
    deadline = time.perf_counter() + grace
    while True:
        threads = sorted(t.name for t in threading.enumerate() if t.name.startswith("consult-"))
        steps = sum(flight.count() for flight in ALL_STEPPING)
        if not threads and not steps:
            return None
        if time.perf_counter() >= deadline:
            return (f"at the end of the tests {steps} environment step(s) had not returned and these collector "
                    f"threads were alive: {threads}; the process is ended without waiting for them")
        time.sleep(0.05)


def synth_row() -> dict:
    row = next(iter(m.load_profiles(GRPO / "core/tests/data/scripted_profile.jsonl")))
    row = copy.deepcopy(row)
    row["images"] = "[]"
    row["Imaging_Results"] = json.dumps([{"test_name": f"CT scan {i}", "findings": f"FINDING-{i} lesion " * 40,
                                          "modality": "ct"} for i in (1, 2)])
    row["Physical_Examination_Findings"] = "{}"
    row["Post_Baseline_Findings"] = "[]"
    return row


def run(schedule: str | None, tag: str, scripts=None, delays=None, max_prompt=8_000, engine_cls=None, world=2,
        fail_at=None, env_extra=None, gen_delay=0.0, wake=0.0, release=0.0, break_env=False, tp=None,
        cfg_env=None, long_open=(), raw=False, step_fail=None, prep_delay=None, rollout_name="vllm"):
    """One collection through the fork's own multi_turn_loop -> what the trainer would receive.
    schedule None = ROLLOUT_SCHEDULE unset; cfg_env = extra keys of the trainer config's `env` node;
    long_open = consultations whose opening prompt is over the budget; raw = stop at the per-consultation
    row lists vanilla_multi_turn_loop returns (res.raw); step_fail = {consultation: which of its steps
    raises}; prep_delay(consultation, turn) = seconds its prompt takes to prepare; rollout_name = the
    config's actor_rollout_ref.rollout.name (run_rl.sh fixes vllm), None = not in the config.
    res.step_ends = when each step of each consultation really returned."""
    scripts = scripts or SCRIPTS
    step_ends: dict = {i: [] for i in range(N)}
    prepared: dict = {}
    stepping = InFlight()
    ALL_STEPPING.append(stepping)
    out_dir = TMP / tag
    out_dir.mkdir()
    prof = out_dir / "profiles.jsonl"
    prof.write_text(json.dumps(synth_row()) + "\n", encoding="utf-8")
    env = E.SpConsultMultiThreadEnv(seed=1, env_num=ENV_NUM, group_n=GROUP_N, is_train=True, env_config=SimpleNamespace(
        profiles=str(prof), out_dir=str(out_dir / "ep"), records_out=str(out_dir / "slim.jsonl"),
        patient_model="scripted", judge="ontology", images_dir=str(out_dir), integrity_check=False,
        anchor_mode="v8_nocheck", coverage_floor=0.10, false_ook=-0.05, zero_workup_wrong=-0.05, format_failure=-0.10))
    env._patient_factory = lambda cfg: Scripted([OPEN] * 8)
    env.score_fn = lambda rec, gold: 1.0

    class Manager(SpConsultEnvironmentManager):
        def reset(self, kwargs):
            out = super().reset(kwargs)
            for i, sess in enumerate(self.envs.sessions):          # a slow or failing patient / tool, by consultation
                if sess is None:
                    continue

                def step(action, _stock=sess.step, _i=i, _d=(delays or {}).get(i, 0.0), _bad=(step_fail or {}).get(i)):
                    with stepping:
                        if _d:
                            time.sleep(_d)
                        if _bad is not None and len(step_ends[_i]) == _bad:
                            raise RuntimeError("patient failure (scripted)")
                        result = _stock(action)
                        step_ends[_i].append(time.perf_counter())
                        return result
                sess.step = step
            return out

    manager = Manager(env, sp_consult_projection, None)
    if break_env:
        manager.projection_f = None

    opened: set = set()

    class Collector(RL.TrajectoryCollector):
        def preprocess_single_sample(self, item, gen_batch, obs):   # the slot rides at the end of the prompt
            turn = prepared.get(item, 0)
            prepared[item] = turn + 1
            if prep_delay is not None and prep_delay(item, turn):
                time.sleep(prep_delay(item, turn))
            texts = obs["text"]
            marked = dict(obs)
            if isinstance(texts, dict):
                marked["text"] = {**texts, item: f"{texts[item]}\n[[slot {item}]]"}
            else:
                texts = list(texts)
                bulk = ""
                if item in long_open and item not in opened:        # this consultation's opening prompt is too long
                    bulk = " filler" * max_prompt
                opened.add(item)
                texts[item] = f"{texts[item]}{bulk}\n[[slot {item}]]"
                marked["text"] = texts
            return super().preprocess_single_sample(item, gen_batch, marked)

    cfg = OmegaConf.create({
        "data": {"max_prompt_length": max_prompt, "truncation": "error", "train_batch_size": ENV_NUM},
        "env": {"env_name": "sp_consult", "max_steps": 12, "rollout": {"n": GROUP_N}, **(cfg_env or {})},
        "algorithm": {"filter_groups": {"enable": False, "max_num_gen_batches": 1}},
        "trainer": {"default_local_dir": str(out_dir / "ckpt")},
        "actor_rollout_ref": {"rollout": {**({"name": rollout_name} if rollout_name is not None else {}),
                                          **({"tensor_model_parallel_size": tp} if tp is not None else {})}}})
    (out_dir / "ckpt").mkdir()
    collector = Collector(config=cfg, tokenizer=CharTok(), processor=None)
    engine = (engine_cls or Engine)(scripts, world_size=world, delay=gen_delay, wake=wake, release=release)
    engine.fail_at = fail_at
    kwargs = [dict(KW, pmcid="PMC1", task_kind="answer", corrupt_rate=0.0, corrupt_seed="0", r_ook=0.15,
                   global_step=7) for _ in range(ENV_NUM)]
    gen_batch = DataProto.from_dict(
        tensors={"input_ids": torch.zeros((ENV_NUM, 4), dtype=torch.long)},
        non_tensors={"raw_prompt": np.array([[{"role": "user", "content": "sp_consult:answer"}]] * ENV_NUM, dtype=object),
                     "data_source": np.array(["sp_consult"] * ENV_NUM, dtype=object),
                     "env_kwargs": np.array(kwargs, dtype=object)},
        meta_info={})
    old = {k: os.environ.get(k) for k in ("ROLLOUT_SCHEDULE", "ROLLOUT_LINGER_S", *(env_extra or {}))}
    os.environ.update({"ROLLOUT_LINGER_S": "0.02", **(env_extra or {})})
    if schedule is None:
        os.environ.pop("ROLLOUT_SCHEDULE", None)
    else:
        os.environ["ROLLOUT_SCHEDULE"] = schedule
    res = SimpleNamespace(engine=engine, collector=collector, env=env, out=None, raw=None, error=None, dir=out_dir, cfg=cfg,
                          step_ends=step_ends)
    t0 = time.perf_counter()
    try:
        if raw:                                         # multi_turn_loop repeats the batch once per group member first
            res.raw = collector.vanilla_multi_turn_loop(gen_batch=gen_batch.repeat(repeat_times=GROUP_N, interleave=True),
                                                        actor_rollout_wg=engine, envs=manager)
        else:
            res.out = collector.multi_turn_loop(gen_batch=gen_batch, actor_rollout_wg=engine, envs=manager, is_train=True)
    except Exception as ex:  # noqa: BLE001
        res.error = ex
    finally:
        res.wall = time.perf_counter() - t0
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        # after a failed collection some steps are still on their way. A step handed to a session while that
        # session is being closed is never answered (sp_consult_gym: the episode thread has left), and the
        # thread that asked would hold the interpreter at exit: let them return first.
        if res.error is not None:
            import threading
            deadline = time.perf_counter() + 10.0
            time.sleep(0.02)
            while time.perf_counter() < deadline and any(t.name.startswith("consult-env") for t in threading.enumerate()):
                time.sleep(0.01)
        check(stepping.wait_idle(10.0), f"{tag}: every environment step has returned 10 s after the collection ended "
                                        f"({stepping.count()} had not)")
        env.close()
    timing = out_dir / "ckpt" / "rollout_timing.jsonl"
    res.timing = [json.loads(ln) for ln in timing.read_text(encoding="utf-8").splitlines()] if timing.exists() else []
    gc.collect()                                        # every prompt row is padded to max_prompt: let go of the last run's
    return res


def courses(res) -> dict:
    """slot -> the rows the trainer receives for that consultation, in order."""
    out = res.out
    tok, by = CharTok(), {}
    nt = out.non_tensor_batch
    for j in range(len(out)):
        by.setdefault(int(nt["index"][j]), []).append({
            "reply": tok.decode(out.batch["responses"][j]),
            "prompt": out.batch["prompts"][j],
            "reward": float(nt["rewards"][j]), "valid": bool(nt["is_action_valid"][j]),
            "boost": bool(nt["dx_boost"][j]), "dx": bool(nt["dx_correct"][j]), "anchor": str(nt["anchor_obs"][j]),
            "active": bool(nt["active_masks"][j]), "uid": str(nt["uid"][j]), "traj": str(nt["traj_uid"][j]),
            "ep_reward": float(nt["episode_rewards"][j]), "ep_len": float(nt["episode_lengths"][j]),
            "success": float(nt["success_rate"][j])})
    return by


def same_courses(a: dict, b: dict, what: str):
    check(sorted(a) == sorted(b), f"{what}: the same consultations reach the trainer: {sorted(a)} vs {sorted(b)}")
    for s in sorted(set(a) & set(b)):
        check(len(a[s]) == len(b[s]), f"{what}: consultation {s} has {len(a[s])} rows vs {len(b[s])}")
        for t, (x, y) in enumerate(zip(a[s], b[s])):
            for k in ("reply", "reward", "valid", "boost", "dx", "anchor", "active", "ep_reward", "ep_len", "success"):
                check(x[k] == y[k], f"{what}: consultation {s} turn {t} {k}: {x[k]!r} vs {y[k]!r}")
            check(bool(torch.equal(x["prompt"], y["prompt"])), f"{what}: consultation {s} turn {t}: same prompt tokens")
    for part in (a, b):                                 # group and trajectory identity
        uids = [{r["uid"] for r in part[s]} for s in sorted(part)]
        check(all(len(u) == 1 for u in uids), f"{what}: one uid per consultation")
        groups = {s: next(iter(u)) for s, u in zip(sorted(part), uids)}
        check(all((groups[x] == groups[y]) == (x // GROUP_N == y // GROUP_N) for x in groups for y in groups),
              f"{what}: consultations of one case share a uid, cases differ: {groups}")
        check(len({r["traj"] for s in part for r in part[s]}) == len(part), f"{what}: one trajectory id per consultation")


def no_threads_left(what: str):
    """The collector's own threads (environment steps, the whole-group lane) end with the collection."""
    import threading
    left, deadline = [], time.perf_counter() + 3.0
    while time.perf_counter() < deadline:
        left = sorted(t.name for t in threading.enumerate() if t.name.startswith("consult-"))
        if not left:
            return
        time.sleep(0.02)
    check(False, f"{what}: collector threads still alive: {left}")


def outside_waits(res) -> float:
    """Seconds the consultations waited for the engine, summed, measured from OUTSIDE the collector: from the
    moment a consultation's patient or tool really answered (the opening of the session for its first turn)
    to the moment the engine was handed the batch that carries its next prompt."""
    total, turn = 0.0, {}
    for call in sorted(res.engine.calls, key=lambda c: c["t0"]):
        for s in call["distinct"]:
            k = turn.get(s, 0)
            turn[s] = k + 1
            total += call["t0"] - (res.engine.t_begin if k == 0 else res.step_ends[s][k - 1])
    return total


def said_during(fn):
    """-> (what fn returns, what was printed meanwhile)."""
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = fn()
    sys.stdout.write(buf.getvalue())
    return out, buf.getvalue()


def rollout_lines(said: str, starts: str = "[rollout] ") -> list[str]:
    return [ln for ln in said.splitlines() if ln.startswith(starts)]


@section("R1 'turns' = the old loop's rows, with only consultations in progress sent to the engine")
def _r1():
    legacy, turns = run("legacy", "r1_legacy"), run("turns", "r1_turns")
    for res, name in ((legacy, "legacy"), (turns, "turns")):
        check(res.error is None, f"{name}: collection failed: {res.error!r}")
    if legacy.error or turns.error:
        return
    a, b = courses(legacy), courses(turns)
    same_courses(a, b, "legacy vs turns")
    check({s: [r["reply"] for r in b[s]] for s in b} == SCRIPTS, "every consultation got exactly its own course")
    lo, to = legacy.out, turns.out
    check(sorted(lo.non_tensor_batch) == sorted(to.non_tensor_batch),
          f"the same non-tensor columns: {sorted(set(lo.non_tensor_batch) ^ set(to.non_tensor_batch))}")
    for k in sorted(set(lo.non_tensor_batch) & set(to.non_tensor_batch)):
        x, y = lo.non_tensor_batch[k], to.non_tensor_batch[k]
        check(x.dtype == y.dtype and x.shape == y.shape, f"column {k}: {x.dtype}{x.shape} vs {y.dtype}{y.shape}")
        check({type(v) for v in x.tolist()} == {type(v) for v in y.tolist()},
              f"column {k}: element types {sorted(t.__name__ for t in {type(v) for v in x.tolist()})} vs "
              f"{sorted(t.__name__ for t in {type(v) for v in y.tolist()})}")
    check(sorted(lo.batch.keys()) == sorted(to.batch.keys()), "the same tensor columns")
    for k in sorted(set(lo.batch.keys()) & set(to.batch.keys())):
        check(lo.batch[k].dtype == to.batch[k].dtype and lo.batch[k].shape == to.batch[k].shape,
              f"tensor {k}: {lo.batch[k].dtype}{tuple(lo.batch[k].shape)} vs {to.batch[k].dtype}{tuple(to.batch[k].shape)}")
    check(b[5][1]["valid"] is False and all(r["valid"] for s in b for i, r in enumerate(b[s]) if (s, i) != (5, 1)),
          "the malformed reply, and only it, is flagged for the trainer")
    live = [sum(1 for s in SCRIPTS.values() if len(s) > t) for t in range(4)]
    assert live == [6, 6, 3, 2], live
    check([c["distinct"].__len__() for c in turns.engine.calls] == live,
          f"turns: each call carries the consultations still in progress {live}: {[len(c['distinct']) for c in turns.engine.calls]}")
    check(all(c["rows"] == len(c["distinct"]) + (-len(c["distinct"])) % 2 for c in turns.engine.calls),
          "turns: rows = consultations in progress, padded to the worker count only")
    check([c["rows"] for c in legacy.engine.calls] == [N] * 4, f"legacy: every call carries all {N} rows: {[c['rows'] for c in legacy.engine.calls]}")
    check(sum(c["rows"] for c in turns.engine.calls) < sum(c["rows"] for c in legacy.engine.calls),
          "turns submits fewer rows than the old loop")
    recs = [json.loads(ln) for ln in (turns.dir / "ep" / "trajectories.jsonl").read_text(encoding="utf-8").splitlines()]
    check(sorted(r["meta"]["rollout_idx"] for r in recs) == [0, 0, 1, 1, 2, 2],
          f"the environment's records carry each consultation's place in its group: {[r['meta']['rollout_idx'] for r in recs]}")


@section("R2 one engine session per collection")
def _r2():
    turns = run("turns", "r2_turns")
    check(turns.error is None and turns.engine.events == ["begin"] + ["gen"] * 4 + ["end"],
          f"turns: woken once, released once: {turns.engine.events} {turns.error!r}")
    legacy = run("legacy", "r2_legacy")
    check(legacy.error is None and legacy.engine.events == ["gen"] * 4,
          f"legacy: the worker wakes the engine itself on every call, no session: {legacy.engine.events}")
    off = run("turns", "r2_off", env_extra={"ROLLOUT_ENGINE_SESSION": "0"})
    check(off.error is None and off.engine.events == ["gen"] * 4, f"ROLLOUT_ENGINE_SESSION=0: no session: {off.engine.events}")
    bare = run("turns", "r2_bare", engine_cls=EngineNoSession)
    check(bare.error is None and bare.engine.events == ["gen"] * 4 and len(bare.out) == sum(map(len, SCRIPTS.values())),
          f"a worker group without the session methods still collects: {bare.engine.events} {bare.error!r}")
    check(bare.timing and bare.timing[-1]["engine_session"] is False, "and the timing line says no session was held")
    failed = run("turns", "r2_failed", fail_at=2)
    check(isinstance(failed.error, RuntimeError) and "engine failure" in str(failed.error),
          f"an engine failure reaches the trainer: {failed.error!r}")
    check(failed.engine.events[0] == "begin" and failed.engine.events[-1] == "end" and failed.engine.events.count("end") == 1,
          f"and the engine is released all the same: {failed.engine.events}")
    bad = run("turns", "r2_badwake", engine_cls=EngineBadWake)
    check(isinstance(bad.error, RuntimeError) and "wake failed" in str(bad.error), f"a failed wake reaches the trainer: {bad.error!r}")
    check(bad.engine.events == ["begin", "end"],
          f"and the workers that did wake are released (one release, no reply asked): {bad.engine.events}")
    # a patient or tool that fails: the error reaches the trainer and the engine is released once, after its
    # last call, whatever the schedule and whoever takes the batches
    for tag, schedule, kw in (("turns", "turns", {}), ("ready", "ready", {}),
                              ("ready_one_lane", "ready", {"engine_cls": EngineOneLane}),
                              ("ready_session_off", "ready", {"env_extra": {"ROLLOUT_ENGINE_SESSION": "0"}}),
                              ("legacy", "legacy", {})):
        broken = run(schedule, f"r2_step_fail_{tag}", step_fail={3: 1}, **kw)
        ev = broken.engine.events
        check(isinstance(broken.error, RuntimeError) and "patient failure" in str(broken.error),
              f"{tag}: a failing patient / tool step reaches the trainer: {broken.error!r}")
        check(ev.count("begin") == ev.count("end") and ("begin" not in ev or (ev[0] == "begin" and ev[-1] == "end")),
              f"{tag}: and the engine is released once, after the last call: {ev}")
        no_threads_left(f"r2_step_fail_{tag}")
    # schedule 'ready' with the whole group as one lane sends its call from a helper thread. After an error the
    # release must not overtake a call that is still on its way to the workers: a worker that got the release
    # first would wake its engine alone for a batch nobody reads.
    late = run("ready", "r2_late_call", engine_cls=EngineOneLane, gen_delay=0.15, delays={0: 0.2}, step_fail={0: 0})
    check(isinstance(late.error, RuntimeError) and "patient failure" in str(late.error),
          f"one lane, a step fails while a call is in flight: {late.error!r}")
    check(late.engine.events == ["begin", "gen", "gen", "end"],
          f"the call in flight returns before the engine is released: {late.engine.events}")
    no_threads_left("r2_late_call")


@section("R3 rollout_timing.jsonl: three stages, engine wake and release, groups per hour")
def _r3():
    res, said = said_during(lambda: run("turns", "r3", delays={0: 0.06}, gen_delay=0.03, wake=0.05, release=0.02))
    check(res.error is None and len(res.timing) == 1, f"one line per collection: {len(res.timing)} {res.error!r}")
    if not res.timing:
        return
    t = res.timing[0]
    st = t["stage_s"]
    check(set(st) == {"env_reset", "engine_wake", "prepare_input", "doctor_generation", "patient_or_tool",
                      "both_at_once", "engine_release", "other"}, f"stage names: {sorted(st)}")
    check(st.get("both_at_once") == 0.0, f"turns: the engine and the patients never work at the same time: {st}")
    eng = t["engine"]
    check(eng.get("workers") == 2 and eng["worker_busy_s"] >= 2 * 4 * 0.03 * 0.9,
          f"a whole-group call keeps every one of its workers busy for its length: {eng}")
    check(eng.get("worker_utilisation") is not None and 0.0 < eng["worker_utilisation"] <= 1.0
          and abs(eng["worker_utilisation"] - eng["worker_busy_s"] / (2 * t["wall_s"])) < 2e-3,
          f"the share of the collection the GPU workers spent generating: {eng}")
    logged = [ln for ln in rollout_lines(said) if "schedule=turns" in ln]
    check(len(logged) == 1 and "GPU workers busy" in logged[0] and "both at once" not in logged[0],
          f"the log line of a turn schedule: {logged}")
    check(abs(sum(st.values()) - t["wall_s"]) < 1e-3 and st["other"] >= -1e-6 and t["wall_s"] <= res.wall + 1e-3,
          f"the stages add up to the wall time: {sum(st.values()):.4f} vs {t['wall_s']:.4f} (other {st['other']:.4f})")
    check(st["engine_wake"] >= 0.045 and st["engine_release"] >= 0.018, f"wake {st['engine_wake']} / release {st['engine_release']}")
    check(st["doctor_generation"] >= 4 * 0.03 * 0.9, f"four replies of 0.03 s each: {st['doctor_generation']}")
    check(st["patient_or_tool"] >= 4 * 0.06 * 0.9, f"consultation 0 answers in 0.06 s, four times: {st['patient_or_tool']}")
    check(st["prepare_input"] > 0 and st["env_reset"] > 0, "input preparation and the environment reset are timed")
    check(t["schedule"] == "turns" and t["split"] == "train" and t["step"] == 7 and t["engine_session"] is True,
          f"what was run: {t['schedule']} {t['split']} step {t['step']} session {t['engine_session']}")
    check(t["consultations"] == N and t["groups"] == ENV_NUM and t["group_n"] == GROUP_N, "batch shape")
    check(t["engine"]["calls"] == 4 and t["engine"]["rows"] == 17 and t["engine"]["padding_rows"] == 1,
          f"engine calls and rows: {t['engine']}")
    check(len(t["calls"]) == 4 and [c["rows"] for c in t["calls"]] == [6, 6, 3, 2],
          f"one entry per call: {[c.get('rows') for c in t['calls']]}")
    pt = t["patient_or_tool"]
    check(pt["steps"] == 17 and pt["session_s"] >= 4 * 0.06 * 0.9 and pt["beyond_median_s"] >= 2 * 0.06 * 0.8,
          f"per-consultation step times, and the time the batch waited beyond its median case: {pt}")
    check(t["finished"] == N and t["aborted"] == 0 and t["groups_complete"] == ENV_NUM, f"outcome counts: {t}")
    check(abs(t["groups_per_hour"] - ENV_NUM / t["wall_s"] * 3600) < 1e-3 * t["groups_per_hour"],
          f"complete groups per hour = groups / wall: {t['groups_per_hour']}")
    legacy = run("legacy", "r3_legacy", gen_delay=0.03)
    check(legacy.error is None and len(legacy.timing) == 1, f"the old loop is timed the same way: {legacy.error!r}")
    if legacy.timing:
        lt = legacy.timing[0]
        check(lt["schedule"] == "legacy" and lt["engine"]["rows"] == 24 and lt["engine"]["calls"] == 4
              and lt["engine"]["rows_after_conclusion"] == 7,
              f"legacy: 24 rows submitted, 7 of them for consultations already concluded: {lt['engine']}")
        check(abs(sum(lt["stage_s"].values()) - lt["wall_s"]) < 1e-3 and lt["stage_s"]["doctor_generation"] >= 4 * 0.03 * 0.9,
              f"legacy stages add up: {lt['stage_s']}")
        check(lt["groups_complete"] == ENV_NUM and lt["groups_per_hour"] > 0, "legacy: groups per hour reported too")
        le = lt["engine"]
        check(le.get("workers") == 2 and le["worker_busy_s"] >= 2 * 4 * 0.03 * 0.9 and le.get("worker_utilisation") is not None
              and abs(le["worker_utilisation"] - le["worker_busy_s"] / (2 * lt["wall_s"])) < 2e-3,
              f"legacy: worker seconds counted the same way as under turns: {le}")
    woken = run("turns", "r3_wake", wake=0.6)
    wt = woken.timing[-1] if woken.timing else None
    check(wt is not None and wt["stage_s"]["engine_wake"] >= 0.55 and wt["queue_wait"]["max_s"] < 0.5,
          f"the wake is its own stage, not a wait of the consultations for the engine: "
          f"{wt and (wt['stage_s']['engine_wake'], wt['queue_wait'])}")
    silent = run("turns", "r3_off", env_extra={"ROLLOUT_TIMING": "off"})
    check(silent.error is None and silent.timing == [], "ROLLOUT_TIMING=off writes nothing")


@section("R4 'ready': a slow consultation does not hold the others back")
def _r4():
    slow = {0: 0.25}
    ready, turns = run("ready", "r4_ready", delays=slow), run("turns", "r4_turns", delays=slow)
    check(ready.error is None and turns.error is None, f"ready {ready.error!r} / turns {turns.error!r}")
    if ready.error or turns.error:
        return
    same_courses(courses(turns), courses(ready), "turns vs ready")

    def nth_call(res, slot, k):                          # index of the call that produced slot's k-th reply
        hits = [i for i, c in enumerate(res.engine.calls) if slot in c["distinct"]]
        return hits[k]
    last_fast = max(nth_call(ready, s, len(SCRIPTS[s]) - 1) for s in SCRIPTS if s != 0)
    check(last_fast < nth_call(ready, 0, 1),
          f"ready: every other consultation got its last reply before consultation 0 got its second "
          f"(call {last_fast} vs {nth_call(ready, 0, 1)})")
    check(max(nth_call(turns, s, len(SCRIPTS[s]) - 1) for s in SCRIPTS if s != 0) >= nth_call(turns, 0, 1),
          "turns: the others wait for consultation 0 every turn")
    check({c["worker"] for c in ready.engine.calls} <= {"worker0", "worker1"} and len({c["worker"] for c in ready.engine.calls}) == 2,
          f"ready sends each batch to one worker, and uses both: {sorted({c['worker'] for c in ready.engine.calls})}")
    check(all(c["rows"] == len(c["distinct"]) for c in ready.engine.calls), "ready: no padding rows")
    check(ready.engine.events[0] == "begin" and ready.engine.events[-1] == "end" and ready.engine.events.count("begin") == 1,
          f"ready: one engine session: {ready.engine.events}")
    t = ready.timing[-1]
    check(t["schedule"] == "ready" and t["lanes"] == 2 and t["groups_complete"] == ENV_NUM and t["finished"] == N,
          f"ready timing line: {t['schedule']} lanes {t['lanes']} groups {t['groups_complete']}")
    check(abs(sum(t["stage_s"].values()) - t["wall_s"]) < 1e-3, "ready: the stages still add up to the wall time")
    check(t["queue_wait"]["turns"] == sum(map(len, SCRIPTS.values())) and t["queue_wait"]["max_s"] < 0.25,
          f"ready: no consultation waited a whole slow step for the engine: {t['queue_wait']}")
    tt = turns.timing[-1]
    check(tt["patient_or_tool"]["beyond_median_s"] >= 4 * 0.25 * 0.8,
          f"turns: the timing line shows the wait on the slowest case: {tt['patient_or_tool']}")
    one = run("ready", "r4_one_lane", delays=slow, engine_cls=EngineOneLane)
    check(one.error is None and one.timing[-1]["lanes"] == 1, f"without per-worker calls 'ready' runs on one lane: {one.error!r}")
    if one.error is None:
        same_courses(courses(turns), courses(one), "turns vs ready on one lane")
    spawned = run("ready", "r4_spawned", engine_cls=EngineSpawned)
    check(spawned.error is None and spawned.timing[-1]["lanes"] == 2
          and set(spawned.engine.asked) == {"actor_rollout_generate_sequences"},
          f"a spawned colocated group is called by its worker-side method name: {spawned.error!r} "
          f"{sorted(set(spawned.engine.asked))}")
    if spawned.error is None:
        check({s: [r["reply"] for r in v] for s, v in courses(spawned).items()} == SCRIPTS, "spawned group: every course intact")
    tp2 = run("ready", "r4_tp2", tp=2)
    check(tp2.error is None and tp2.timing[-1]["lanes"] == 1 and all(c["worker"] == "all" for c in tp2.engine.calls),
          f"an engine spread over several GPUs (tensor parallel) is never called one worker at a time: "
          f"{tp2.error!r} lanes {tp2.timing[-1]['lanes'] if tp2.timing else None}")
    refused = run("ready", "r4_refused", engine_cls=EngineHandleRefuses)
    check(refused.error is None and bool(refused.timing) and refused.timing[-1]["lanes"] == 1,
          f"per-worker calls refused at the handle: the collection goes on with the whole group: {refused.error!r}")
    if refused.error is None:
        check({s: [r["reply"] for r in v] for s, v in courses(refused).items()} == SCRIPTS, "refused handle: every course intact")
    # a worker called alone outside a session would enter the sharding manager alone: with several GPU
    # workers its weight sync is a collective the others never join. No session -> no per-worker call.
    for tag, kw in (("r4_session_off", {"env_extra": {"ROLLOUT_ENGINE_SESSION": "0"}}),
                    ("r4_no_session_methods", {"engine_cls": EngineNoSession})):
        alone = run("ready", tag, **kw)
        line = alone.timing[-1] if alone.timing else {}
        check(alone.error is None and line.get("lanes") == 1 and line.get("engine_session") is False
              and all(c["worker"] == "all" for c in alone.engine.calls) and "begin" not in alone.engine.events,
              f"{tag}: without an engine session the whole group is called, never one worker alone: {alone.error!r} "
              f"lanes {line.get('lanes')} session {line.get('engine_session')} "
              f"workers {sorted({c['worker'] for c in alone.engine.calls})}")
        if alone.error is None:
            check({s: [r["reply"] for r in v] for s, v in courses(alone).items()} == SCRIPTS, f"{tag}: every course intact")
    # when to send a batch: a free worker waits for the consultations that are about to arrive (those with
    # their patient or tool) up to one reply's time shared among the workers, and takes at most its share
    even = {i: 0.05 + 0.01 * i for i in range(N)}
    steady = run("ready", "r4_steady", delays=even, gen_delay=0.3, engine_cls=EngineOneLane)
    per_call = [len(c["distinct"]) for c in steady.engine.calls]      # consultations per call (no padding rows)
    check(steady.error is None and per_call == [6, 6, 3, 2],
          f"one lane, patient / tool answering well inside one reply's time: a turn is not split into several "
          f"calls: {steady.error!r} {per_call}")
    check(steady.error is None and 0.25 <= steady.timing[-1]["queue_wait"]["linger_s"] <= 0.45,
          f"the wait is sized by the reply (0.3 s here, one lane), not by the floor: {steady.timing[-1]['queue_wait']}")
    lag = run("ready", "r4_lag", delays={0: 0.4}, gen_delay=0.03, engine_cls=EngineOneLane)
    check(lag.error is None and max(nth_call(lag, s, len(SCRIPTS[s]) - 1) for s in SCRIPTS if s != 0) < nth_call(lag, 0, 1),
          f"one lane, one case far slower than a reply: the others are not held for it: {lag.error!r} "
          f"{[c['distinct'] for c in lag.engine.calls]}")
    for res, what in ((ready, "two workers"), (spawned, "spawned group")):
        if res.error is None:
            over = [(c["rows"], c["live"]) for c in res.timing[-1]["calls"] if c["rows"] > -(-c["live"] // res.timing[-1]["lanes"])]
            check(not over, f"{what}: no call carries more than a worker's share of the consultations in progress: {over}")
    # one rank generating alone is only known of the vLLM engine (run_rl.sh fixes rollout.name=vllm): any other
    # rollout, or a config that does not say, is never called one worker at a time
    for tag, name in (("r4_hf", "hf"), ("r4_unnamed", None)):
        other = run("ready", tag, rollout_name=name)
        line = other.timing[-1] if other.timing else {}
        check(other.error is None and line.get("lanes") == 1 and all(c["worker"] == "all" for c in other.engine.calls),
              f"{tag}: rollout.name={name!r} -> the whole group is one lane: {other.error!r} lanes {line.get('lanes')} "
              f"workers {sorted({c['worker'] for c in other.engine.calls})}")
        if other.error is None:
            check({s: [r["reply"] for r in v] for s, v in courses(other).items()} == SCRIPTS, f"{tag}: every course intact")
    # what the collecting thread waited on under 'ready': the engine alone, patients / tools alone, or both at
    # once. Consultation 0 is with its patient for 0.3 s while the other five take their turns.
    mix, said = said_during(lambda: run("ready", "r4_mix", delays={0: 0.3}, gen_delay=0.05))
    ms = mix.timing[-1]["stage_s"] if mix.timing else {}
    check(mix.error is None and 0.08 <= ms.get("both_at_once", 0.0) <= 0.45,
          f"ready: the time engine calls and patient / tool steps were in flight together is a stage of its own: "
          f"{mix.error!r} {ms}")
    check(mix.error is None and abs(sum(ms.values()) - mix.timing[-1]["wall_s"]) < 1e-3, f"and the stages still add up: {ms}")
    logged = [ln for ln in rollout_lines(said) if "schedule=ready" in ln]
    check(len(logged) == 1 and "both at once" in logged[0] and "GPU workers busy" in logged[0], f"the log line of 'ready': {logged}")
    me = mix.timing[-1]["engine"] if mix.timing else {}
    check(me.get("workers") == 2 and me.get("worker_utilisation") is not None and 0.0 < me["worker_utilisation"] <= 1.0
          and abs(me["worker_utilisation"] - me["worker_busy_s"] / (2 * mix.timing[-1]["wall_s"])) < 2e-3,
          f"ready: the share of the collection the GPU workers spent generating: {me}")
    # the clocks. A reply's seconds end when the worker answers and a consultation is ready when its patient or
    # tool answers -- not when the collecting thread, busy preparing another batch, gets round to it. Here the
    # second-turn prompts of five consultations take 0.1 s each to prepare; consultation 0 answers meanwhile.
    busy = run("ready", "r4_busy", delays={0: 0.15}, gen_delay=0.02,
               prep_delay=lambda item, turn: 0.1 if turn == 1 and item != 0 else 0.0)
    check(busy.error is None and bool(busy.timing), f"slow input preparation: {busy.error!r}")
    if busy.error is None and busy.timing:
        bl = busy.timing[-1]
        slowest = max(c["doctor_generation_s"] for c in bl["calls"])
        check(slowest < 0.1, f"a reply of 0.02 s is not charged the time its answer lay unread: slowest call {slowest} s")
        reported, outside = bl["queue_wait"]["mean_s"] * bl["queue_wait"]["turns"], outside_waits(busy)
        check(abs(reported - outside) < 0.2,
              f"the waits for the engine as reported ({reported:.3f} s in all) are the waits measured from outside "
              f"({outside:.3f} s)")


def overflow_limit() -> int:
    """A prompt budget that only a workup prompt holding both CT reports exceeds."""
    probe = run("turns", "r5_probe")
    with_ct, without = [], []
    for c in probe.engine.calls:
        for s, n in c["prompt_tokens"].items():
            (with_ct if SCRIPTS[s][:2] == [BEGIN, ORDER_CT] and probe_turn(probe, c, s) >= 2 else without).append(n)
    assert max(without) < min(with_ct), (max(without), min(with_ct))
    return (max(without) + min(with_ct)) // 2


def probe_turn(res, call, slot) -> int:
    return [c for c in res.engine.calls if slot in c["distinct"]].index(call)


@section("R5 a prompt over the budget ends that consultation only")
def _r5():
    limit = overflow_limit()
    over = {0, 4}                                       # the two that ordered the CT
    kept = {}
    for schedule in ("turns", "ready", "legacy"):
        res = run(schedule, f"r5_{schedule}", max_prompt=limit)
        check(res.error is None, f"{schedule}: the collection survives the overflow: {res.error!r}")
        if res.error:
            continue
        got = kept[schedule] = courses(res)
        check(sorted(got) == [1, 2, 3, 5], f"{schedule}: the rows of the aborted consultations are dropped: {sorted(got)}")
        check({s: [r["reply"] for r in got[s]] for s in got} == {s: SCRIPTS[s] for s in (1, 2, 3, 5)},
              f"{schedule}: the other consultations are untouched")
        ev = res.collector.overflow_events
        check(sorted(e["env"] for e in ev) == sorted(over) and all(e["turn"] == 2 and e["seq_len"] > limit for e in ev),
              f"{schedule}: one event per aborted consultation, at its third turn: {ev}")
        check(all(e["reason"] == "prompt_overflow" and e["pmcid"] == "PMC1" and e["rows_dropped"] == 3 for e in ev),
              f"{schedule}: the event carries the visit and the rows lost: {ev}")
        check(set(res.env.aborted) == over, f"{schedule}: the environment closed exactly those sessions: {res.env.aborted}")
        check(len(res.collector._aborted_traj_uids) == 2, f"{schedule}: the trainer can tell the aborted trajectories")
        check(all(r["success"] == 1.0 for s in got for r in got[s]),
              f"{schedule}: aborted consultations stay out of the success mean: {[r['success'] for s in got for r in got[s]]}")
        t = res.timing[-1]
        check(t["aborted"] == 2 and t["finished"] == 4 and t["groups_complete"] == 0,
              f"{schedule}: no group is complete: aborted {t['aborted']} finished {t['finished']} groups {t['groups_complete']}")
    many = run("turns", "r5_fuse", max_prompt=limit, env_extra={})
    many2 = run("turns", "r5_fuse2", max_prompt=10)      # every opening prompt is over: more than the fuse allows
    check(many.error is None, "two overflows in one turn are within the fuse")
    check(isinstance(many2.error, RuntimeError) and "Patch 28" in str(many2.error) and "prompt_overflow_max_per_step" in str(many2.error),
          f"more overflows in one turn than the fuse allows still stop the run: {many2.error!r}")
    many3 = run("ready", "r5_fuse_ready", max_prompt=10)  # under 'ready' the overflows of one turn arrive in several batches
    msg = str(many3.error)
    named = {int(x) for x in re.findall(r"\((\d+), \d+\)", msg)}
    counted = re.search(r"(\d+) prompt overflows in one turn", msg)
    check(isinstance(many3.error, RuntimeError) and "Patch 28" in msg and counted is not None
          and int(counted.group(1)) == len(named) > 3,
          f"ready: the fuse counts the turn across its batches and its message lists every overflow it counts: {msg[:400]}")
    if "legacy" in kept and "turns" in kept:             # the fork's own success bookkeeping came up one short here
        same_courses(kept["legacy"], kept["turns"], "legacy vs turns with an aborted consultation")
    # the opening prompt itself is over the budget: the consultation has no turn at all. The fork's group
    # filter (filter_group_data) reads the first row of EVERY consultation for its group id.
    for schedule in ("turns", "ready", "legacy"):
        first = run(schedule, f"r5_open_{schedule}", long_open={2}, raw=True)
        check(first.error is None, f"{schedule}: an opening prompt over the budget ends that consultation only: {first.error!r}")
        if first.error:
            continue
        rows_of, rewards, lengths, success, traj, tools = first.raw
        check(len(rows_of) == N and all(len(r) >= 1 for r in rows_of) and not any(r["active_masks"] for r in rows_of[2]),
              f"{schedule}: every consultation keeps a first row (inactive for the aborted one): {[len(r) for r in rows_of]}")
        if not all(len(r) >= 1 for r in rows_of):
            continue
        check(all(r[0]["uid"] == rows_of[(i // GROUP_N) * GROUP_N][0]["uid"] and r[0]["traj_uid"] == traj[i]
                  for i, r in enumerate(rows_of)), f"{schedule}: the first row names the group and the trajectory")
        ev = first.collector.overflow_events
        check([(e["env"], e["turn"], e["rows_dropped"]) for e in ev] == [(2, 0, 1)], f"{schedule}: the event: {ev}")
        try:
            kept_rows = RL.filter_group_data(batch_list=rows_of, episode_rewards=rewards, episode_lengths=lengths,
                                             success=success, traj_uid=traj, tool_callings=tools, config=first.cfg)[0]
            check(isinstance(kept_rows, list), f"{schedule}: the group filter reads the batch")
        except Exception as ex:  # noqa: BLE001
            check(False, f"{schedule}: the fork's group filter fails on the batch: {type(ex).__name__}: {ex}")
        whole = run(schedule, f"r5_open_whole_{schedule}", long_open={2})      # ... and through gather_rollout_data
        got = courses(whole) if whole.error is None else {}
        check(whole.error is None and sorted(got) == [0, 1, 3, 4, 5]
              and {s: [r["reply"] for r in got[s]] for s in got} == {s: SCRIPTS[s] for s in got},
              f"{schedule}: the trainer receives the other five consultations whole: {whole.error!r} {sorted(got)}")


@section("R6 complete groups; a consultation that runs out of turns stops the collection, as it did the old loop")
def _r6():
    part = run("turns", "r6_groups", long_open={2})      # consultation 2 never starts: its group is not complete
    check(part.error is None and bool(part.timing), f"{part.error!r}")
    if part.error is None and part.timing:
        t = part.timing[-1]
        check(t["finished"] == 5 and t["aborted"] == 1 and t["cut"] == 0 and t["groups_complete"] == 1,
              f"one consultation has no conclusion: its group is not complete: {t['finished']} {t['aborted']} {t['groups_complete']}")
        check(abs(t["groups_per_hour"] - 1 / t["wall_s"] * 3600) < 1e-3 * t["groups_per_hour"], "groups per hour counts complete groups only")
        check(t["consultation_turns"]["max"] == 4 and t["consultation_turns"]["sum"] == 4 + 2 + 0 + 2 + 4 + 3,
              f"turns per consultation: {t['consultation_turns']}")
    # env.max_steps is a guard above the environment's own caps (run_rl.sh derives it from the schedule): a
    # consultation that reaches it without a conclusion has no terminal reward. The old loop stopped there, on
    # its success bookkeeping (KeyError 'won'); the collector stops too and says what happened, instead of
    # handing the trainer a course without an end.
    cut = dict(SCRIPTS)
    cut[4] = [BEGIN] + [BAD] * 20                        # never concludes within env.max_steps
    for schedule in ("turns", "ready", "legacy"):
        res = run(schedule, f"r6_cut_{schedule}", scripts=cut)
        if schedule == "legacy":
            check(isinstance(res.error, KeyError) and "won" in str(res.error),
                  f"legacy: the old loop stops on its success bookkeeping: {res.error!r}")
            continue
        check(isinstance(res.error, RuntimeError) and "env.max_steps=12" in str(res.error) and "consultation 4" in str(res.error),
              f"{schedule}: the collection stops and names the consultation and the guard: {res.error!r}")
        check(res.engine.events[-1:] == ["end"] and res.engine.events.count("end") == 1,
              f"{schedule}: the engine is released: {res.engine.events}")
        check(res.timing == [], f"{schedule}: no timing line for a collection that did not end")
        no_threads_left(f"r6_cut_{schedule}")


@section("R7 an environment that cannot be stepped one consultation at a time")
def _r7():
    res = run("turns", "r7", break_env=True)
    check(isinstance(res.error, (RuntimeError, AttributeError)), f"refused: {res.error!r}")
    check("ROLLOUT_SCHEDULE=legacy" in str(res.error), f"and the message names the way back: {res.error!r}")


@section("R8 the report reads the collector's own lines")
def _r8():
    import rollout_timing as rt                          # GRPO/tools
    slow = {0: 0.12}
    res = {name: run(name, f"r8_{name}", delays=slow, gen_delay=0.02) for name in ("legacy", "turns", "ready")}
    check(all(r.error is None for r in res.values()), f"{ {k: repr(v.error) for k, v in res.items()} }")
    if any(r.error for r in res.values()):
        return
    runs = {name: rt.read_lines(r.dir / "ckpt") for name, r in res.items()}
    check(all(len(v) == 1 for v in runs.values()), f"one training collection per run: { {k: len(v) for k, v in runs.items()} }")
    rows = {r["run"]: r for r in rt.compare(runs)}
    check(all(r["collections"] == 1 and r["steps"] == "7" for r in rows.values()), "matched on the step the three runs share")
    for name, r in rows.items():
        line = runs[name][0]
        check(abs(sum(r["share"].values()) - 1.0) < 2e-3, f"{name}: stage shares add up: {sum(r['share'].values())}")
        check(r["schedule"] == name and abs(r["groups_per_hour"] - line["groups_per_hour"]) < 1e-2 * line["groups_per_hour"],
              f"{name}: groups per hour as the collector wrote it: {r['groups_per_hour']} vs {line['groups_per_hour']}")
        check(r["groups_complete"] == ENV_NUM and r["consultations"] == N, f"{name}: every group complete")
    check(abs(rows["legacy"]["rows_after_conclusion_share"] - 7 / 24) < 1e-9 and rows["turns"]["rows_after_conclusion_share"] == 0.0,
          f"old loop: 7 of 24 rows for concluded consultations; none after: {rows['legacy']['rows_after_conclusion_share']}")
    check(rows["legacy"]["engine_rows_median"] == 24 and rows["turns"]["engine_rows_median"] == 17 and rows["ready"]["engine_rows_median"] == 17,
          "rows requested per collection: 24 before, 17 after")
    check(rows["turns"]["wait_beyond_median_case_share"] is not None and rows["turns"]["wait_beyond_median_case_share"] > 0.05
          and rows["legacy"]["wait_beyond_median_case_share"] is None,
          f"turns reports the wait on its slowest case: {rows['turns']['wait_beyond_median_case_share']}")
    check(rows["ready"]["lanes"] == 2 and rows["ready"]["queue_wait_p90_s_median"] is not None, "ready: lanes and queue wait")
    check((rows["ready"]["share"].get("both_at_once") or 0.0) > 0.0 and rows["turns"]["share"].get("both_at_once") == 0.0
          and rows["legacy"]["share"].get("both_at_once") == 0.0,
          f"only 'ready' has the engine and the patients at work together: "
          f"{ {k: v['share'].get('both_at_once') for k, v in rows.items()} }")
    check(all(r.get("worker_utilisation") is not None and 0.0 < r["worker_utilisation"] <= 1.0 for r in rows.values()),
          f"the share of the collection the GPU workers spent generating, on one scale for the three schedules: "
          f"{ {k: v.get('worker_utilisation') for k, v in rows.items()} }")
    prof = rt.turn_profile(runs["turns"])
    check([p["rows_median"] for p in prof] == [6, 6, 3, 2] and prof[0]["slowest_case_s_median"] >= 0.1,
          f"per-turn profile from real lines: {[(p['turn'], p['rows_median'], p['slowest_case_s_median']) for p in prof]}")
    old = rt.turn_profile(runs["legacy"])
    check([p["live_median"] for p in old] == [6, 6, 3, 2] and [p["rows_median"] for p in old] == [6, 6, 6, 6],
          f"old loop, per turn: consultations in progress against rows requested: "
          f"{[(p['live_median'], p['rows_median']) for p in old]}")
    check(rt.main([str(r.dir) for r in res.values()] + ["--turns"]) == 0, "the command runs on the three run folders")


@section("R9 'ready' under shuffled timing: every consultation keeps its own rows, nothing waits forever")
def _r9():
    import faulthandler
    import random
    import threading
    ref, ref_open = run("turns", "r9_ref"), run("turns", "r9_ref_open", long_open={2})
    check(ref.error is None and ref_open.error is None, f"reference runs: {ref.error!r} {ref_open.error!r}")
    if ref.error is not None or ref_open.error is not None:
        return
    want, want_open = courses(ref), courses(ref_open)
    # who takes the batches: each GPU worker (the group as the trainer holds it, or a spawned one), or the whole
    # group as one lane (no per-worker call, or no engine session)
    kinds = {"workers": (Engine, {}), "spawned": (EngineSpawned, {}), "one lane": (EngineOneLane, {}),
             "session off": (Engine, {"ROLLOUT_ENGINE_SESSION": "0"})}
    for seed in range(int(os.environ.get("SOAK", "10"))):
        rng = random.Random(seed)
        delays = {i: rng.choice([0.0, 0.0, 0.004, 0.02, 0.06]) for i in range(N)}      # patient or tool, per consultation
        jitter = rng.choice([0.0, 0.003, 0.02])                                        # a reply takes up to this long
        world = rng.choice([1, 2, 3, 4])
        linger = rng.choice(["0", "0.005", "0.05"])
        kind = rng.choice(sorted(kinds))
        abort = rng.random() < 0.3                      # consultation 2's opening prompt is over the budget
        fail = {rng.randrange(N): rng.randrange(2)} if rng.random() < 0.2 else None     # a patient / tool step raises
        base, switches = kinds[kind]

        class EngineJitter(base):
            _rng, _jitter = random.Random(seed + 1000), jitter

            def generate_sequences(self, prompts, worker="all"):
                time.sleep(self._rng.uniform(0.0, self._jitter))
                return super().generate_sequences(prompts, worker=worker)

        what = (f"seed {seed} ({kind}, {world} worker(s), linger {linger}, reply up to {jitter}s, step delays {delays}"
                f"{', opening prompt of 2 too long' if abort else ''}{f', step failure {fail}' if fail else ''})")
        box: dict = {}
        th = threading.Thread(daemon=True, target=lambda: box.update(res=run(
            "ready", f"r9_{seed}", delays=delays, engine_cls=EngineJitter, world=world, step_fail=fail,
            long_open={2} if abort else (), env_extra={"ROLLOUT_LINGER_S": linger, **switches})))
        th.start()
        th.join(90)
        if th.is_alive():
            faulthandler.dump_traceback()
            check(False, f"{what}: the collection did not end within 90 s")
            return                                      # a collection that hangs holds the environment: stop here
        res = box["res"]
        ev, held = res.engine.events, kind != "session off"
        check(ev.count("begin") == ev.count("end") == int(held) and (not held or (ev[0] == "begin" and ev[-1] == "end")),
              f"{what}: {'one engine session, released after the last call' if held else 'no engine session'}: {ev}")
        no_threads_left(what)
        if fail is not None and not (abort and 2 in fail):
            check(isinstance(res.error, RuntimeError) and "patient failure" in str(res.error),
                  f"{what}: the failure reaches the trainer: {res.error!r}")
            continue
        check(res.error is None, f"{what}: {res.error!r}")
        if res.error is not None:
            continue
        same_courses(want_open if abort else want, courses(res), what)
        t = res.timing[-1]
        lanes, rows = (world if kind in ("workers", "spawned") else 1), (15 if abort else 17)
        check(t["finished"] == N - abort and t["aborted"] == int(abort) and t["groups_complete"] == ENV_NUM - abort
              and t["lanes"] == lanes and t["engine"]["rows"] == rows and t["queue_wait"]["turns"] == rows
              and (lanes == 1 or t["engine"]["padding_rows"] == 0),
              f"{what}: every consultation-turn requested once: lanes {t['lanes']} {t['engine']} {t['queue_wait']}")
        check(abs(sum(t["stage_s"].values()) - t["wall_s"]) < 1e-3 and t["stage_s"]["other"] >= -1e-6,
              f"{what}: the stages add up: {t['stage_s']} vs {t['wall_s']}")
        over = [(c["rows"], c["live"]) for c in t["calls"] if c["rows"] > -(-c["live"] // t["lanes"])]
        check(not over, f"{what}: no call carries more than a worker's share of the consultations in progress: {over}")


@section("R10 the switches travel in the trainer config (env.rollout_*); the environment variable is the fallback")
def _r10():
    by_cfg = run(None, "r10_cfg", cfg_env={"rollout_schedule": "legacy"})
    check(by_cfg.error is None and bool(by_cfg.timing) and by_cfg.timing[-1]["schedule"] == "legacy",
          f"env.rollout_schedule alone decides (nothing exported): {by_cfg.error!r} "
          f"{by_cfg.timing[-1]['schedule'] if by_cfg.timing else None}")
    both = run("turns", "r10_both", cfg_env={"rollout_schedule": "ready"})
    check(both.error is None and bool(both.timing) and both.timing[-1]["schedule"] == "ready",
          f"the config is what the trainer was launched with: it wins over a variable of the worker's own shell: {both.error!r}")
    unset = run(None, "r10_unset")
    check(unset.error is None and unset.timing[-1]["schedule"] == "turns" and unset.timing[-1]["engine_session"] is True,
          f"nothing said anywhere: turns, one engine session: {unset.error!r}")
    auto = run(None, "r10_auto", cfg_env={"rollout_schedule": "turns", "rollout_engine_session": "auto",
                                          "rollout_linger_s": "auto", "rollout_timing": "auto"})
    check(auto.error is None and len(auto.timing) == 1 and auto.timing[-1]["engine_session"] is True,
          f"'auto' (the launcher's value for a switch left alone) = the default: {auto.error!r}")
    held_off = run(None, "r10_session_off", cfg_env={"rollout_engine_session": "0"})
    check(held_off.error is None and held_off.timing[-1]["engine_session"] is False and "begin" not in held_off.engine.events,
          f"env.rollout_engine_session=0: the worker wakes the engine per call: {held_off.error!r}")
    elsewhere = TMP / "r10_elsewhere.jsonl"
    moved = run(None, "r10_path", cfg_env={"rollout_timing": str(elsewhere)})
    check(moved.error is None and moved.timing == [] and elsewhere.exists()
          and len(elsewhere.read_text(encoding="utf-8").splitlines()) == 1, "env.rollout_timing names the timing file")
    quiet = run(None, "r10_quiet", cfg_env={"rollout_timing": "off"})
    check(quiet.error is None and quiet.timing == [], "env.rollout_timing=off writes nothing")
    bad = run(None, "r10_bad", cfg_env={"rollout_schedule": "fast"})
    check(isinstance(bad.error, ValueError) and "rollout_schedule" in str(bad.error) and "turns" in str(bad.error),
          f"an unknown schedule in the config is refused by name: {bad.error!r}")
    # one lane, one case at 0.5 s a step: the other five are ready at once, fewer than the lane's share (all six),
    # so they leave when the wait runs out -- the 0.2 s of the config, not the 0 of the variable
    slow = run("ready", "r10_linger", cfg_env={"rollout_linger_s": "0.2"}, delays={0: 0.5},
               env_extra={"ROLLOUT_LINGER_S": "0"}, engine_cls=EngineOneLane)
    waited = slow.timing[-1]["queue_wait"] if slow.timing else {}
    check(slow.error is None and waited.get("linger_s") == 0.2 and 0.15 <= waited.get("max_s", 0.0) < 0.45,
          f"env.rollout_linger_s is the wait that is used: {slow.error!r} {waited}")

    # hydra hands the trainer typed values (0 is an int, 0.5 a float, off a string): every form reads the same
    def knob(env, name, default=""):
        return CR._knob(SimpleNamespace(config=OmegaConf.create({"env": env})), name, default)

    for value, want in ((0, False), (1, True), (False, False), (True, True), ("0", False), ("off", False),
                        ("auto", True), (None, True)):
        got = CR._session_wanted(SimpleNamespace(config=OmegaConf.create({"env": {"rollout_engine_session": value}})), "1")
        check(got is want, f"env.rollout_engine_session={value!r} ({type(value).__name__}) -> session {want}: {got}")
    check(knob({"rollout_linger_s": 0.5}, "rollout_linger_s") == "0.5" and knob({"rollout_linger_s": 0}, "rollout_linger_s") == "0",
          "a number in the config reads as its text")
    try:
        from hydra.core.override_parser.overrides_parser import OverridesParser
    except Exception as ex:  # noqa: BLE001
        print(f"   (hydra is not installed here, the launcher's overrides were not parsed: {type(ex).__name__}: {ex})")
    else:
        parser = OverridesParser.create()
        path = "/workspace/runs/gigpo-v2_A.seed2/ckpt/x:y@z+w/t-1.jsonl"
        for key, text, want in (("rollout_schedule", "ready", "ready"), ("rollout_schedule", "turns", "turns"),
                                ("rollout_engine_session", "0", "0"), ("rollout_engine_session", "1", "1"),
                                ("rollout_engine_session", "auto", ""), ("rollout_linger_s", "0.5", "0.5"),
                                ("rollout_linger_s", "0", "0"), ("rollout_linger_s", "auto", ""),
                                ("rollout_timing", "off", "off"), ("rollout_timing", "auto", ""), ("rollout_timing", path, path)):
            try:
                value = parser.parse_overrides([f"+env.{key}={text}"])[0].value()
                got = knob({key: value}, key)
            except Exception as ex:  # noqa: BLE001
                got = f"{type(ex).__name__}: {ex}"
            check(got == want, f"+env.{key}={text} as the trainer parses it reads {want!r}: {got!r}")
        # ... and the trainer's own composition takes the four: the fork's ppo_trainer.yaml plus the overrides
        # of the launcher's trainer command, read back by the collector
        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra
        keys = ("rollout_schedule", "rollout_engine_session", "rollout_linger_s", "rollout_timing")
        exported = {k: os.environ.pop(k.upper(), None) for k in keys}
        GlobalHydra.instance().clear()
        try:
            with initialize_config_dir(config_dir=str(FORK / "verl" / "trainer" / "config"), version_base=None):
                for given, want in ((("ready", "0", "0.5", path), ("ready", False, 0.5, path)),
                                    (("turns", "auto", "auto", "auto"), ("turns", True, 0.25, "")),
                                    (("legacy", "1", "0", "off"), ("legacy", True, 0.0, "off"))):
                    try:
                        composed = compose(config_name="ppo_trainer", overrides=[f"+env.{k}={v}" for k, v in zip(keys, given)])
                        ns = SimpleNamespace(config=composed)
                        got = (CR.schedule(ns), CR._session_wanted(ns, "1"), CR._linger_floor(ns), CR._knob(ns, "rollout_timing"))
                    except Exception as ex:  # noqa: BLE001
                        got = f"{type(ex).__name__}: {str(ex).splitlines()[0][:200]}"
                    check(got == want, f"the trainer config composed with {given} reads {want}: {got}")
        finally:
            GlobalHydra.instance().clear()
            os.environ.update({k.upper(): v for k, v in exported.items() if v is not None})
    # a wait that is no number of seconds stops the collection by name before anything is collected (the
    # launcher refuses it earlier; inf used to end in an OverflowError after the first turn)
    for k, value in enumerate(("inf", "nan", "-1", "soon", "1e12")):
        odd = run("ready", f"r10_linger_bad{k}", cfg_env={"rollout_linger_s": value})
        check(isinstance(odd.error, ValueError) and "rollout_linger_s" in str(odd.error)
              and odd.engine.events == [] and odd.engine.calls == [],
              f"env.rollout_linger_s={value!r} is refused by name, before the engine is touched: {odd.error!r} {odd.engine.events}")


@section("R11 a collection that has heard nothing for a while says what it is waiting for")
def _r11():
    keep = CR.HEARTBEAT_S
    CR.HEARTBEAT_S = 0.05
    try:
        steps, said = said_during(lambda: run("turns", "r11_turns", delays={i: 0.3 for i in range(N)}))
        call, said2 = said_during(lambda: run("ready", "r11_ready", engine_cls=EngineOneLane, gen_delay=0.3))
    finally:
        CR.HEARTBEAT_S = keep
    waiting = rollout_lines(said, "[rollout] still waiting")
    check(steps.error is None and bool(waiting) and "6 patient / tool step" in waiting[0] and "0 engine call" in waiting[0],
          f"turns, every patient slow: the log says how many steps are out: {steps.error!r} {waiting[:2]}")
    waiting2 = rollout_lines(said2, "[rollout] still waiting")
    check(call.error is None and any("1 engine call" in ln for ln in waiting2),
          f"ready, a slow reply: the log says an engine call is out: {call.error!r} {waiting2[:2]}")
    quiet = said_during(lambda: run("turns", "r11_quiet"))[1]
    check("still waiting" not in quiet, "nothing is said while replies and steps keep returning")


@section("R12 an unavailable-order cost enters the discounted step return on every schedule")
def _r12():
    from unittest.mock import patch
    from gigpo.core_gigpo import compute_step_discounted_returns

    baseline = run("turns", "r12_baseline")
    assert baseline.error is None, baseline.error
    gamma = .99
    base_returns = compute_step_discounted_returns(baseline.out, gamma)
    base_courses = courses(baseline)
    original_step = E.g.SpConsultSession.step

    def charged_step(session, action):
        obs, reward, done, info = original_step(session, action)
        if action == ORDER_CT:
            info["unavailable_order_penalty"] = -.0001
        return obs, reward, done, info

    with patch.object(E.g.SpConsultSession, "step", charged_step):
        for schedule in ("legacy", "turns", "ready"):
            sample = run(schedule, "r12_" + schedule)
            assert sample.error is None, sample.error
            expected = []
            for slot, course in sorted(courses(sample).items()):
                baseline_course = base_courses[slot]
                for i, (before, after) in enumerate(zip(baseline_course, course)):
                    charge = -.0001 if after["reply"] == ORDER_CT else 0.0
                    assert abs(after["reward"] - before["reward"] - charge) < 1e-8
                    assert after["ep_reward"] == before["ep_reward"] and after["valid"] == before["valid"]
                    expected.append(sum(-.0001 * gamma**j for j, later in enumerate(course[i:])
                                        if later["reply"] == ORDER_CT))
            delta = compute_step_discounted_returns(sample.out, gamma) - base_returns
            assert torch.allclose(delta, torch.tensor(expected), atol=1e-7, rtol=0)


_only = os.environ.get("ONLY")
_sections = [_p1, _p2, _p3] + ([] if RUN_SKIP else [_r1, _r2, _r3, _r4, _r5, _r6, _r7, _r8, _r9, _r10, _r11, _r12])
if _only:
    _sections = [f for f in _sections if f.title.split()[0] in _only.split(",")]
for _fn in _sections:
    print(f"== {_fn.title}")
    _before = len(fails)
    try:
        _fn()
    except Exception as _ex:  # noqa: BLE001
        import traceback
        fails.append(f"{_fn.title}: {type(_ex).__name__}: {_ex}\n{traceback.format_exc(limit=6)}")
    print("   ok" if len(fails) == _before else f"   {len(fails) - _before} problem(s)")
if RUN_SKIP:
    print(f"== run sections skipped: {RUN_SKIP}")
_stuck = stuck_at_the_end()
if _stuck:
    fails.append(_stuck)
if fails:
    print("FAILED:\n - " + "\n - ".join(fails), flush=True)
else:
    print("consultation collector (Patch 30): PASSED" + (" (patch checks only)" if RUN_SKIP else ""), flush=True)
for _name, _value in _original_env.items():
    if _value is None:
        os.environ.pop(_name, None)
    else:
        os.environ[_name] = _value
if _stuck:
    sys.stderr.flush()
    os._exit(1)                         # the interpreter's own exit would wait for that thread for ever
if fails:
    sys.exit(1)
