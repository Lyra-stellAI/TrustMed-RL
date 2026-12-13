"""Consultation collector for the sp_consult environment (fork Patch 30, 2026-12-09).

The fork's `TrajectoryCollector.vanilla_multi_turn_loop` hands an sp_consult collection to `collect()`.
patch_fork.py copies this file to `agent_system/multi_turn_rollout/consult_rollout.py`; the five fork
edits (P30a-e) are in patch_fork_extra.py. What changes against the old turn loop:

  stage timing    every collection writes one line to <trainer.default_local_dir>/rollout_timing.jsonl:
                  seconds spent preparing input (chat template, tokenizer, image processor), in doctor
                  replies (the engine), waiting on patient or tool (environment steps), in the environment
                  reset, in waking and releasing the engine; engine calls and rows; per-consultation step
                  times; complete groups per hour. The named stages plus `other` add up to the wall time.
                  Under 'ready' the engine and the patients work at the same time: `doctor_generation` and
                  `patient_or_tool` then count the time only one of the two was awaited, `both_at_once`
                  the time both were (always 0 under the turn schedules). `engine.worker_utilisation`,
                  the share of the collection the GPU workers spent inside a reply, is on one scale for
                  the three schedules.
  engine session  the doctor's weights do not change while consultations are collected, so the engine is
                  woken (weights loaded) once before the first reply and released once after the last,
                  instead of once per turn (rollout_session_begin / rollout_session_end, P30c-d).
  live rows only  a reply is requested only for consultations still in progress. The old loop sent every
                  row every turn and threw the replies for concluded consultations away.
  schedule        ROLLOUT_SCHEDULE=turns (default): every consultation in progress takes its next turn
                  together, as before. ROLLOUT_SCHEDULE=ready: a consultation goes back to the engine as
                  soon as its own patient or tool has answered; each GPU worker takes the consultations
                  that are ready when it is free, so a slow case holds nobody else back. The weights stay
                  fixed for the whole collection in both; the trainer receives the same rows.
                  ROLLOUT_SCHEDULE=legacy: the old loop, unchanged, timed the same way.

  'ready' in this fork is one batch per GPU worker at a time (the worker's offline generate call), not
  a request stream: a worker that has left with a batch is gone for a whole reply. So a free worker
    - leaves at once when nobody is with a patient or tool (nobody is about to arrive), or when its full
      share of the consultations in progress is waiting;
    - otherwise waits for the ones about to arrive, at most one reply's time divided by the number of
      workers (measured in this collection), and never less than ROLLOUT_LINGER_S;
    - never takes more than its share, so no call is bigger than under 'turns'.
  A worker is called alone only inside an engine session, only for the vLLM rollout and only when the
  engine is not spread over several GPUs (tensor parallel); otherwise the whole group is one lane.

  What stops a collection. A consultation that reaches env.max_steps without a conclusion: the guard sits
  above the environment's own caps, such a course has no terminal reward, and the old loop stopped there
  too (KeyError 'won' in its success bookkeeping). More prompts over the budget in one turn than the
  Patch 28 fuse allows. A switch that cannot be read. When nothing has returned for HEARTBEAT_S seconds
  the log says how many engine calls and patient / tool steps are out; the collection goes on waiting.

Switches. Each is read at every collection from the trainer config (`env.rollout_schedule`, ...: run_rl.sh
hands them over as hydra overrides) and, when the config does not say, from the environment variable.
The config comes first because the trainer runs in a Ray actor, which sees what the launcher exports
only when Ray itself was started under the launcher. Empty or `auto` = not set.
  ROLLOUT_SCHEDULE        env.rollout_schedule        turns (default) | ready | legacy
  ROLLOUT_ENGINE_SESSION  env.rollout_engine_session  1 (default; 0 under legacy) / 0 = the worker wakes
                                                      the engine itself on every call
  ROLLOUT_LINGER_S        env.rollout_linger_s        ready: the least a free worker waits for consultations
                                                      about to arrive (default 0.25; 0 to 600)
  ROLLOUT_TIMING          env.rollout_timing          path of the timing file; `off` writes nothing

Nothing here imports verl: the fork's own DataProto / collate / padding helpers are taken from the module
that defines the collector, so the rows are built by the same code as before.
"""
from __future__ import annotations

import copy
import datetime
import json
import math
import os
import statistics
import sys
import time
import uuid
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager

import numpy as np

SCHEDULES = ("turns", "ready", "legacy")
STAGES = ("env_reset", "engine_wake", "prepare_input", "doctor_generation", "patient_or_tool", "both_at_once",
          "engine_release")
LINGER_MAX_S = 600.0                               # the largest rollout_linger_s that is taken
HEARTBEAT_S = 300.0                                # nothing returned for this long: one line in the log, then again
SETTLE_S = 600.0                                   # after an error: how long a whole-group call on its way is waited for
_LEGACY_FLAG = "_consult_rollout_legacy"


def _knob(collector, name: str, default: str = "") -> str:
    """A switch of the collector: the trainer config's `env.<name>` first, then the environment variable
    NAME, then the default. run_rl.sh hands every switch over as a hydra override because the trainer runs
    in a Ray actor, which sees what the launcher exports only when Ray itself was started under the
    launcher. Empty or 'auto' = not set."""
    try:
        configured = collector.config.env.get(name)
    except Exception:  # noqa: BLE001 -- a config without an env node
        configured = None
    for value in (configured, os.environ.get(name.upper())):
        text = "" if value is None else str(value).strip()
        if text and text.lower() != "auto":
            return text
    return default


def schedule(collector=None) -> str:
    s = _knob(collector, "rollout_schedule", "turns").lower()
    if s not in SCHEDULES:
        raise ValueError(f"rollout_schedule (env.rollout_schedule, or ROLLOUT_SCHEDULE) must be one of "
                         f"{SCHEDULES}, got {s!r}")
    return s


def _linger_floor(collector=None) -> float:
    text = _knob(collector, "rollout_linger_s", "0.25")
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not 0.0 <= value <= LINGER_MAX_S:           # nan and inf fail the comparison too
        raise ValueError(f"rollout_linger_s (env.rollout_linger_s, or ROLLOUT_LINGER_S) must be seconds from 0 to "
                         f"{LINGER_MAX_S:g}, got {text!r}")
    return value


def takes(collector) -> bool:
    """Does this collection go through collect()? sp_consult only; not while collect() itself is
    running the old loop."""
    if collector.__dict__.get(_LEGACY_FLAG):
        return False
    try:
        return "sp_consult" in str(collector.config.env.env_name).lower()
    except Exception:  # noqa: BLE001 -- a config without env.env_name is not ours
        return False


# --------------------------------------------------------------------------------------------------------
# timing
# --------------------------------------------------------------------------------------------------------
class _Trace:
    """What one collection spent its time on. The stages are intervals of the collecting thread, so they
    never overlap; work done in parallel (GPU workers, environment threads) is counted beside them."""

    def __init__(self, collector, gen_batch, envs, mode: str):
        self.t0 = time.perf_counter()
        self.mode, self.collector = mode, collector
        self.stage = dict.fromkeys(STAGES, 0.0)
        self.calls: list[dict] = []                # one entry per engine call
        self.rows = self.padding = self.rows_after_conclusion = 0
        self.lane_busy = 0.0                       # seconds GPU workers spent on calls, summed over workers
        self.resp_tokens = self.resp_slots = 0.0   # reply tokens produced / tokens the longest reply of each call took
        self.session_s: list[float] = []           # every single consultation step
        self.beyond_median = None                  # turn schedules: wall time of the step phase past its median case
        self.waits: list[float] = []               # consultation ready -> its batch sent to the engine
        self.linger_s = None                       # schedule 'ready': the wait a free worker allowed, at the end
        self.engine_session, self.lanes = False, 1
        self.workers = 1                           # GPU workers of the group, whoever takes the batches
        env = getattr(envs, "envs", None)
        self.split = "train" if getattr(env, "is_train", True) else "val"
        self.group_n = int(getattr(env, "group_n", 0) or 0)
        try:
            kw = gen_batch.non_tensor_batch.get("env_kwargs")
            self.step = int((kw[0] or {}).get("global_step", -1)) if kw is not None and len(kw) else -1
        except Exception:  # noqa: BLE001 -- the step number is a label only
            self.step = -1

    @contextmanager
    def timed(self, name: str):
        t = time.perf_counter()
        try:
            yield
        finally:
            self.stage[name] += time.perf_counter() - t

    def line(self, n: int, finished, aborted, cut, turns) -> dict:
        wall = time.perf_counter() - self.t0
        stage = {k: round(v, 4) for k, v in self.stage.items()}
        stage["other"] = round(max(0.0, wall - sum(self.stage.values())), 4)
        group_n = self.group_n if self.group_n > 0 else 1
        groups = n // group_n
        complete = sum(1 for g in range(groups) if all((g * group_n + k) in finished for k in range(group_n)))
        sess = sorted(self.session_s)
        waits = sorted(self.waits)

        def pct(xs, q):
            return round(xs[min(len(xs) - 1, int(q * len(xs)))], 4) if xs else None
        turns = [int(t) for t in turns]
        return {
            "time": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "split": self.split, "step": self.step, "schedule": self.mode,
            "engine_session": bool(self.engine_session), "lanes": int(self.lanes),
            "consultations": int(n), "groups": int(groups), "group_n": int(group_n),
            "wall_s": round(wall, 4), "stage_s": stage,
            "engine": {"calls": len(self.calls), "rows": int(self.rows), "padding_rows": int(self.padding),
                       "rows_after_conclusion": int(self.rows_after_conclusion),
                       "workers": int(self.workers), "worker_busy_s": round(self.lane_busy, 4),
                       # share of the collection the GPU workers spent inside a reply: the same measure
                       # under every schedule (a whole-group call counts once per worker)
                       "worker_utilisation": (round(self.lane_busy / (wall * self.workers), 4)
                                              if wall > 0 and self.workers > 0 else None),
                       "reply_tokens": int(self.resp_tokens),
                       # share of generation slots that sat finished while the longest reply of its call ran
                       "slots_waiting_on_longest_reply": (round(1.0 - self.resp_tokens / self.resp_slots, 4)
                                                          if self.resp_slots else None)},
            "patient_or_tool": {"steps": int(sum(turns)), "session_s": round(sum(sess), 4) if sess else None,
                                "p50_s": pct(sess, 0.5), "p90_s": pct(sess, 0.9), "max_s": pct(sess, 1.0),
                                "beyond_median_s": (round(self.beyond_median, 4)
                                                    if self.beyond_median is not None else None)},
            "queue_wait": {"turns": len(waits), "mean_s": round(sum(waits) / len(waits), 4) if waits else None,
                           "p90_s": pct(waits, 0.9), "max_s": pct(waits, 1.0),
                           "linger_s": round(self.linger_s, 4) if self.linger_s is not None else None},
            "consultation_turns": {"sum": int(sum(turns)), "mean": round(sum(turns) / max(1, len(turns)), 2),
                                   "max": int(max(turns)) if turns else 0},
            "finished": len(finished), "aborted": len(aborted), "cut": len(cut),
            "groups_complete": int(complete),
            "groups_per_hour": round(complete / wall * 3600.0, 3) if wall > 0 else 0.0,
            "calls": self.calls,
        }

    def write(self, line: dict) -> None:
        st = line["stage_s"]
        if line["schedule"] == "ready":            # the engine and the patients work at the same time
            awaited = (f"doctor replies alone {st['doctor_generation']:.1f}s, patient/tool alone "
                       f"{st['patient_or_tool']:.1f}s, both at once {st['both_at_once']:.1f}s")
        else:
            awaited = f"doctor replies {st['doctor_generation']:.1f}s, patient/tool {st['patient_or_tool']:.1f}s"
        busy = line["engine"]["worker_utilisation"]
        print(f"[rollout] {line['split']} step {line['step']} schedule={line['schedule']} wall={line['wall_s']:.1f}s | "
              f"prepare input {st['prepare_input']:.1f}s, {awaited}, reset {st['env_reset']:.1f}s, engine wake "
              f"{st['engine_wake']:.1f}s + release {st['engine_release']:.1f}s, other {st['other']:.1f}s | "
              f"{line['engine']['calls']} engine calls, {line['engine']['rows']} rows, GPU workers busy "
              f"{'-' if busy is None else format(busy, '.0%')} | "
              f"{line['groups_complete']}/{line['groups']} groups complete = {line['groups_per_hour']:.1f} per hour",
              flush=True)
        target = _knob(self.collector, "rollout_timing")
        if target.lower() in ("off", "0", "none", "false"):
            return
        try:
            path = target or os.path.join(str(self.collector.config.trainer.default_local_dir), "rollout_timing.jsonl")
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(line) + "\n")
        except Exception as ex:  # noqa: BLE001 -- a timing file must never stop a run
            print(f"[rollout] could not write the timing line: {ex!r}", flush=True)


# --------------------------------------------------------------------------------------------------------
# engine: one session per collection, and who takes a batch
# --------------------------------------------------------------------------------------------------------
class _EngineSession:
    def __init__(self, wg, wanted: bool):
        self.begin_fn = getattr(wg, "rollout_session_begin", None) if wanted else None
        self.end_fn = getattr(wg, "rollout_session_end", None) if wanted else None
        self.held = False

    def begin(self) -> None:
        if callable(self.begin_fn) and callable(self.end_fn):
            self.held = True                       # before the call: a wake that fails on one worker still
            self.begin_fn()                        # has to be followed by a release on the ones that woke

    def end(self) -> None:
        if self.held:
            self.held = False
            self.end_fn()


def _session_wanted(collector, default: str) -> bool:
    return _knob(collector, "rollout_engine_session", default).lower() not in ("0", "false", "off", "no")


def _world_size(wg) -> int:
    return max(1, int(getattr(wg, "world_size", 1) or 1))


# A lane's future resolves to (replies, padding rows, the moment the reply was there). The moment is taken
# where the reply arrives, not where the collecting thread reads it: that thread may be preparing another batch.
class _GroupLane:
    """The whole worker group as one call on the collecting thread: every GPU worker takes its share,
    the batch is padded to the worker count, exactly as the old loop called it."""

    def __init__(self, wg, M):
        self.wg, self.M = wg, M
        self.workers = _world_size(wg)             # GPU workers one call keeps busy

    def call(self, batch_input):
        padded, pad = self.M.pad_dataproto_to_divisor(batch_input, self.wg.world_size)
        out = self.M.unpad_dataproto(self.wg.generate_sequences(padded), pad_size=pad)
        return out, int(pad), time.perf_counter()

    def submit(self, batch_input) -> Future:
        fut: Future = Future()
        try:
            fut.set_result(self.call(batch_input))
        except BaseException as ex:  # noqa: BLE001 -- delivered where the result is read
            fut.set_exception(ex)
        return fut

    def settle(self, timeout: float) -> bool:
        """After an error: has every call of this lane reached the workers and returned? The collecting
        thread's own calls have, and a single worker takes the release after the reply it is generating."""
        return True

    def close(self) -> None:
        pass


class _GroupLaneThread(_GroupLane):
    """The same call on a helper thread, for schedule 'ready' on a worker group that cannot be called
    one worker at a time: consultations keep arriving while the call runs."""

    def __init__(self, wg, M):
        super().__init__(wg, M)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="consult-engine")
        self.last: Future | None = None

    def submit(self, batch_input) -> Future:
        self.last = self.pool.submit(self.call, batch_input)
        return self.last

    def settle(self, timeout: float) -> bool:
        """The helper thread may still be handing its call to the workers. A release sent now could reach a
        worker first, and that worker would then wake its engine alone for the call: wait for it."""
        if self.last is None:
            return True
        done, _ = wait([self.last], timeout=timeout)
        return bool(done)

    def close(self) -> None:
        self.pool.shutdown(wait=False)


class _WorkerLane:
    """One GPU worker. The call returns at once; the batch needs no padding."""
    workers = 1

    def __init__(self, wg, worker, method: str):
        self.wg, self.worker, self.method = wg, worker, method

    def submit(self, batch_input) -> Future:
        inner = self.wg._execute_remote_single_worker(self.worker, self.method, batch_input).future()
        fut: Future = Future()

        def relay(done):
            try:
                fut.set_result((done.result(), 0, time.perf_counter()))
            except BaseException as ex:  # noqa: BLE001 -- the worker's error (or a cancelled call), read by the collector
                fut.set_exception(ex)
        inner.add_done_callback(relay)
        return fut

    def settle(self, timeout: float) -> bool:
        return True                                # sent by the collecting thread: the worker has it before any release

    def close(self) -> None:
        pass


def _worker_method(wg, name: str) -> str:
    """The worker-side name of a worker-group method. A spawned group (ray/base.py spawn) keeps the
    colocated worker's `<role>_<name>` attribute and aliases it as `<name>`; a single worker is called
    by the long name."""
    own = getattr(wg, "__dict__", {}).get(name)
    if own is not None:
        for key, val in vars(wg).items():
            if key != name and key.endswith("_" + name) and val is own:
                return key
    return name


_NO_WORKER_CALLS = "_consult_rollout_no_worker_calls"


def _lanes(collector, wg, mode: str, M, session_held: bool) -> list:
    if mode != "ready":
        return [_GroupLane(wg, M)]
    why = collector.__dict__.get(_NO_WORKER_CALLS)
    if why is None and not session_held:
        # outside a session every call enters the worker's sharding manager, which loads the weights into
        # the engine; with several GPU workers that load is a collective of all of them, so a worker called
        # alone would wait for the others for ever
        why = "no engine session"
    try:                                           # an engine spread over several GPUs answers only when every
        tp = int(collector.config.actor_rollout_ref.rollout.tensor_model_parallel_size or 1)   # one of them is called
    except Exception:  # noqa: BLE001 -- no such setting: one engine per worker
        tp = 1
    workers = list(getattr(wg, "workers", None) or [])
    if why is None and tp > 1:
        why = f"tensor_model_parallel_size={tp}"
    try:                                           # one rank generating alone is only known of the vLLM engine (each
        engine = str(collector.config.actor_rollout_ref.rollout.name).strip().lower()   # rank holds its own); an HF
    except Exception:  # noqa: BLE001 -- the config does not say           # rollout's forward is a collective of the ranks
        engine = ""
    if why is None and engine != "vllm":
        why = f"rollout.name={engine or 'not set'}"
    if why is None and not (workers and callable(getattr(wg, "_execute_remote_single_worker", None))):
        why = "the worker group has no per-worker call"
    if why is None:
        method = _worker_method(wg, "generate_sequences")
        return [_WorkerLane(wg, w, method) for w in workers]
    print(f"[rollout] schedule 'ready': the whole worker group is one lane ({why})", flush=True)
    return [_GroupLaneThread(wg, M)]


# --------------------------------------------------------------------------------------------------------
# environment: one consultation at a time
# --------------------------------------------------------------------------------------------------------
class _Inline:
    """What SpConsultMultiThreadEnv.step needs of its pool when a single consultation is stepped on the
    calling thread."""

    @staticmethod
    def map(fn, items):
        return [fn(x) for x in items]


class _Consultations:
    """Steps ONE consultation through the environment's own step(): a shallow copy of the environment
    that holds only that session, so the stock code runs for it alone (every other slot is answered with
    the stock padding tuple, which is dropped). Rewards, records and the slim line are written by the
    environment exactly as in a batch step; the shared tables are per-slot, as they are for its own pool."""

    def __init__(self, manager):
        env = getattr(manager, "envs", None)
        missing = [a for a in ("sessions", "pool", "n", "step") if not hasattr(env, a)]
        if not callable(getattr(manager, "projection_f", None)):
            missing.append("manager.projection_f")
        if not callable(getattr(manager, "_pack", None)):
            missing.append("manager._pack")
        if missing:
            raise RuntimeError("consult_rollout: this environment cannot be stepped one consultation at a time "
                               f"(missing {', '.join(missing)}); ROLLOUT_SCHEDULE=legacy runs the old turn loop")
        self.manager, self.env, self.n = manager, env, int(env.n)

    def step(self, i: int, text: str):
        t0 = time.perf_counter()
        actions, _valid = self.manager.projection_f([text])
        view = copy.copy(self.env)
        only = [None] * self.n
        only[i] = self.env.sessions[i]
        view.sessions, view.pool = only, _Inline
        acts = [""] * self.n
        acts[i] = actions[0]
        obs, rewards, dones, infos = view.step(acts)
        packed = self.manager._pack([obs[i]], infos=[infos[i]])
        t1 = time.perf_counter()                   # the consultation can take its next turn from here on
        return packed, float(rewards[i]), bool(dones[i]), infos[i], t1 - t0, t1


# --------------------------------------------------------------------------------------------------------
# the collection
# --------------------------------------------------------------------------------------------------------
def collect(collector, gen_batch, actor_rollout_wg, envs):
    """-> (rows per consultation, episode_rewards, episode_lengths, success, traj_uid, tool_callings),
    the tuple vanilla_multi_turn_loop returns."""
    mode = schedule(collector)
    _linger_floor(collector)                       # a switch that cannot be read stops here, before anything is collected
    trace = _Trace(collector, gen_batch, envs, mode)
    trace.workers = _world_size(actor_rollout_wg)
    if mode == "legacy":
        out, outcome = _legacy(collector, gen_batch, actor_rollout_wg, envs, trace)
    else:
        out, outcome = _collect(collector, gen_batch, actor_rollout_wg, envs, mode, trace)
    trace.write(trace.line(len(out[0]), *outcome, turns=out[2]))
    return out


def _prepare(collector, M, gen_batch, obs, take):
    """Prompts for the consultations in `take` -> (their indices, batch, [(consultation, length) over budget])."""
    samples, idx, over = [], [], []
    for item in take:
        try:
            samples.append(collector.preprocess_single_sample(item=item, gen_batch=gen_batch, obs=obs))
        except (NotImplementedError, RuntimeError) as ex:   # Patch 28: data.truncation=error refused this prompt
            msg = str(ex)
            if "larger than" not in msg and "longer than" not in msg:
                raise
            over.append((int(item), next((int(t) for t in msg.replace("=", " ").split() if t.isdigit()), 0)))
            continue
        idx.append(int(item))
    batch = M.DataProto.from_single_dict(data=M.collate_fn(samples), meta_info=gen_batch.meta_info) if samples else None
    return idx, batch, over


def _collect(collector, gen_batch, wg, envs, mode, trace):
    M = sys.modules[type(collector).vanilla_multi_turn_loop.__module__]
    cfg = collector.config
    n = len(gen_batch.batch)
    people = _Consultations(envs)

    with trace.timed("env_reset"):
        obs, _infos = envs.reset(kwargs=gen_batch.non_tensor_batch.get("env_kwargs", None))
    length = len(obs["text"]) if obs["text"] is not None else len(obs["image"])
    assert n == length, f"gen_batch size {n} does not match obs size {length}"
    if people.n != n:
        raise RuntimeError(f"consult_rollout: the environment holds {people.n} consultations, the batch {n}")

    # one uid per group of env.rollout.n consecutive rows, one trajectory id per consultation (as the old loop)
    group = int(cfg.env.rollout.n)
    if group > 0:
        uid_batch = []
        for i in range(n):
            if i % group == 0:
                uid = str(uuid.uuid4())
            uid_batch.append(uid)
        uid_batch = np.array(uid_batch, dtype=object)
    else:
        uid_batch = np.array([str(uuid.uuid4())] * n, dtype=object)
    traj_uid = np.array([str(uuid.uuid4()) for _ in range(n)], dtype=object)

    rows_of: list[list] = [[] for _ in range(n)]
    infos_of: list[list] = [[] for _ in range(n)]
    episode_lengths = np.zeros(n, dtype=np.float32)
    episode_rewards = np.zeros(n, dtype=np.float32)
    tool_callings = np.zeros(n, dtype=np.float32)
    texts = list(obs["text"])
    images = list(obs["image"]) if obs.get("image") is not None else [None] * n
    anchors = list(obs["anchor"]) if obs.get("anchor") is not None else [None] * n

    def view():                                    # the observation table preprocess_single_sample reads
        return {"text": texts, "image": images if any(im is not None for im in images) else None, "anchor": anchors}

    max_steps = int(cfg.env.max_steps)
    fuse = int(cfg.env.get("prompt_overflow_max_per_step", 3))
    linger_floor = _linger_floor(collector)
    turn_locked = mode == "turns"
    if turn_locked:
        trace.beyond_median = 0.0

    live = set(range(n))                           # consultations with no conclusion yet
    ready = deque(range(n))                        # ... whose next prompt can be built now
    t_ready = [time.perf_counter()] * n
    turn_of = [0] * n
    finished, aborted = set(), set()
    gen_f: dict = {}                               # engine call in flight -> (lane, consultations, batch, entry, t)
    env_f: dict = {}                               # environment step in flight -> (consultation, row, turn)
    overflow_at: dict = {}                         # turn -> [(consultation, prompt length)] over the budget

    def abort(i: int, seq_len: int) -> None:       # Patch 28: the episode ends without an action, its rows are dropped
        fn = getattr(envs, "abort_one", None)
        rec = fn(i, "prompt_overflow") if fn is not None else {}
        live.discard(i)
        aborted.add(i)
        for row in rows_of[i]:
            row["active_masks"] = False
        collector.__dict__.setdefault("_aborted_traj_uids", set()).add(str(traj_uid[i]))
        ev = {"turn": int(turn_of[i]), "env": int(i), "seq_len": int(seq_len),
              "max_prompt_length": int(cfg.data.max_prompt_length), "traj_uid": str(traj_uid[i]),
              "rows_dropped": int(len(rows_of[i])) + 1,        # the turns already collected and this one
              **{k: v for k, v in (rec or {}).items() if k != "env"}}
        collector.__dict__.setdefault("overflow_events", []).append(ev)
        print(f"[Patch 28] prompt overflow, episode aborted and dropped: {ev}", flush=True)
        if not rows_of[i]:
            # the opening prompt itself was over the budget. The old loop left such a consultation one
            # inactive row; the fork's group filter reads the first row of every consultation for its uid
            rows_of[i].append({"uid": uid_batch[i], "traj_uid": traj_uid[i], "active_masks": False})

    session = _EngineSession(wg, _session_wanted(collector, "1"))
    lanes: list = []                               # who takes a batch: settled once the session is open
    free: deque = deque()
    pool = ThreadPoolExecutor(max_workers=max(1, n), thread_name_prefix="consult-env")
    gen_s: list[float] = []                        # seconds of the engine calls that have returned

    def share() -> int:
        """What one worker carries when every consultation in progress takes a turn at once (schedule
        'turns'): no call of 'ready' is bigger."""
        return max(1, math.ceil(len(live) / len(lanes)))

    def linger() -> float:
        """How long the oldest ready consultation is kept waiting for those still with their patient or
        tool: one reply's time shared among the workers (about how often a worker frees up), never less
        than the floor. A worker that left with two consultations is gone for a whole reply, so the wait is
        sized by the reply, not by a fixed fraction of a second."""
        return max(linger_floor, statistics.median(gen_s) / len(lanes) if gen_s else 0.0)

    def may_launch() -> bool:
        if not ready or not free:
            return False
        if turn_locked:
            return not gen_f and not env_f         # the turn is complete only when every step has returned
        if not env_f:
            return True                            # nobody is about to arrive
        if len(ready) >= share():
            return True                            # a worker's full share is waiting
        return time.perf_counter() - min(t_ready[i] for i in ready) >= linger()

    def launch() -> None:
        k = len(ready) if turn_locked else min(len(ready), share())
        take = [ready.popleft() for _ in range(k)]
        t_prep = time.perf_counter()
        with trace.timed("prepare_input"):
            idx, batch, over = _prepare(collector, M, gen_batch, view(), take)
        prep_s = time.perf_counter() - t_prep
        if over:
            for i, seq_len in over:
                overflow_at.setdefault(turn_of[i], []).append((i, seq_len))
            # under 'ready' the consultations of one turn arrive in several batches: the fuse counts the turn
            worst = max((overflow_at[turn_of[i]] for i, _len in over), key=len)
            if len(worst) > fuse:
                raise RuntimeError(f"Patch 28: {len(worst)} prompt overflows in one turn (> prompt_overflow_max_per_step="
                                   f"{fuse}): {worst} -- a data or prompt-growth defect, not a rare big-plate case")
            if bool(cfg.algorithm.filter_groups.get("enable", False)):
                print(f"[Patch 28] WARN filter_groups is enabled: {len(over)} aborted episode(s) still count in "
                      "the DAPO group filter", flush=True)
            for i, seq_len in over:
                abort(i, seq_len)
        if not idx:
            return
        keys = ["raw_prompt_ids"] + [k2 for k2 in ("multi_modal_data", "raw_prompt", "tools_kwargs")
                                     if k2 in batch.non_tensor_batch]
        batch_input = batch.pop(batch_keys=["input_ids", "attention_mask", "position_ids"], non_tensor_batch_keys=keys)
        batch_input.meta_info = gen_batch.meta_info
        entry = {"rows": len(idx), "live": len(live), "prepare_input_s": round(prep_s, 4)}
        trace.calls.append(entry)
        lane = free.popleft()
        t_sub = time.perf_counter()
        trace.waits.extend(t_sub - t_ready[i] for i in idx)
        with trace.timed("doctor_generation"):
            try:
                fut = lanes[lane].submit(batch_input)
            except AttributeError as ex:
                # the actor handle has no method of that name: every per-worker call would be refused the
                # same way, so the first one is. Go on with the whole group, in this collection and later ones.
                if gen_f or not isinstance(lanes[lane], _WorkerLane):
                    raise
                collector.__dict__[_NO_WORKER_CALLS] = f"per-worker call refused: {ex}"
                print(f"[rollout] schedule 'ready': per-worker call refused ({ex}); the whole worker group is "
                      "one lane from here on", flush=True)
                lanes[:] = [_GroupLaneThread(wg, M)]
                free.clear()                       # the one lane there is now takes this batch
                lane, trace.lanes = 0, 1
                fut = lanes[lane].submit(batch_input)
        gen_f[fut] = (lane, idx, batch, entry, t_sub)

    def replied(fut) -> None:
        lane, idx, batch, entry, t_sub = gen_f.pop(fut)
        out, pad, t_end = fut.result()
        spent = t_end - t_sub                      # the reply's own seconds, however late this thread reads it
        free.append(lane)
        gen_s.append(spent)
        trace.lane_busy += spent * lanes[lane].workers
        trace.rows += len(idx)
        trace.padding += pad
        batch.non_tensor_batch["uid"] = uid_batch[idx]
        batch.non_tensor_batch["traj_uid"] = traj_uid[idx]
        batch = batch.union(out)
        responses = batch.batch["responses"]
        replies = collector.tokenizer.batch_decode(responses, skip_special_tokens=True)
        tokens = batch.batch["attention_mask"][:, -responses.shape[1]:].sum(-1)
        trace.resp_tokens += float(tokens.sum())
        trace.resp_slots += float(tokens.max()) * len(idx)
        entry.update(doctor_generation_s=round(spent, 4), reply_tokens_mean=round(float(tokens.float().mean()), 1),
                     reply_tokens_max=int(tokens.max()))
        rows = M.to_list_of_dict(batch)
        turn = {"left": len(idx), "t0": time.perf_counter(), "durs": [], "entry": entry}
        for j, i in enumerate(idx):
            env_f[pool.submit(people.step, i, replies[j])] = (i, rows[j], turn)

    def stepped(fut) -> None:
        i, row, turn = env_f.pop(fut)
        packed, reward, done, info, spent, t_end = fut.result()
        trace.session_s.append(spent)
        turn["durs"].append(spent)
        turn["left"] -= 1
        if turn["left"] == 0 and turn_locked:      # the whole turn waited this long for its slowest case
            phase = time.perf_counter() - turn["t0"]
            median = statistics.median(turn["durs"])
            trace.beyond_median += max(0.0, phase - median)
            turn["entry"].update(patient_or_tool_s=round(phase, 4), session_p50_s=round(median, 4),
                                 session_max_s=round(max(turn["durs"]), 4))
        info_d = info if isinstance(info, dict) else {}
        reward = np.float32(reward)
        # the flags of the step that EXECUTED this row's action (Patch 11 / 24 / 26)
        row["is_action_valid"] = np.bool_(info_d.get("is_action_valid", True))
        row["dx_boost"] = np.bool_(bool(info_d.get("dx_boost", False)))
        row["dx_correct"] = np.bool_(bool(info_d.get("dx_correct", False)))
        row["anchor_obs"] = info_d.get("anchor_obs") or ("noanchor:%d" % i)
        # GiGPO discounts this row reward. The episode accumulator below takes the base reward.
        row["rewards"] = float(reward) + info_d.get("unavailable_order_penalty", 0.0)
        row["active_masks"] = True
        rows_of[i].append(row)
        infos_of[i].append(info)
        episode_rewards[i] += reward
        episode_lengths[i] += 1
        turn_of[i] += 1
        if "tool_calling" in info_d:
            tool_callings[i] += np.float32(info_d["tool_calling"])
        texts[i] = packed["text"][0]
        images[i] = packed["image"][0] if packed.get("image") is not None else None
        anchors[i] = packed["anchor"][0] if packed.get("anchor") is not None else None
        if done:
            live.discard(i)
            finished.add(i)
        elif turn_of[i] >= max_steps:
            # env.max_steps is a guard above the environment's own caps: a course that reaches it has no
            # conclusion and so no terminal reward. The old loop stopped here too, less clearly (KeyError 'won'
            # in the fork's success bookkeeping); handing the trainer such a course would be a silent change.
            raise RuntimeError(f"consult_rollout: consultation {i} took env.max_steps={max_steps} turns without a "
                               "conclusion. The environment's own caps end a consultation earlier, so either they "
                               "or env.max_steps (run_rl.sh derives it from the schedule) are wrong for this run.")
        else:
            ready.append(i)
            t_ready[i] = t_end                     # ready since its patient or tool answered

    try:
        with trace.timed("engine_wake"):
            session.begin()
        trace.engine_session = session.held
        lanes[:] = _lanes(collector, wg, mode, M, session.held)
        free.extend(range(len(lanes)))
        trace.lanes = len(lanes)
        t_ready[:] = [time.perf_counter()] * n     # the wake is its own stage, not a wait for the engine
        heard = said = time.perf_counter()         # when something last returned / when the log last said so
        while live:
            while may_launch():
                launch()
            pending = list(gen_f) + list(env_f)
            if not pending:
                if live:
                    raise RuntimeError(f"consult_rollout: {len(live)} consultation(s) neither ready nor in flight")
                break
            timeout = HEARTBEAT_S
            if ready and free and not turn_locked:   # a free worker is lingering for more consultations
                timeout = min(timeout, max(0.001, linger() - (time.perf_counter() - min(t_ready[i] for i in ready))))
            # what the collecting thread is waiting for: under 'ready' that can be the engine and the patients at once
            awaited = "both_at_once" if gen_f and env_f else "doctor_generation" if gen_f else "patient_or_tool"
            with trace.timed(awaited):
                done_now, _ = wait(pending, timeout=timeout, return_when=FIRST_COMPLETED)
            now = time.perf_counter()
            if done_now:
                heard = said = now
            elif now - said >= HEARTBEAT_S:        # a collection that hangs must be told from one that is slow
                said = now
                oldest = max((now - flight[4] for flight in gen_f.values()), default=0.0)
                print(f"[rollout] still waiting: nothing has returned for {now - heard:.0f} s -- {len(gen_f)} engine "
                      f"call(s) in flight (the oldest for {oldest:.0f} s), {len(env_f)} patient / tool step(s) in flight",
                      flush=True)
            for fut in done_now:
                (replied if fut in gen_f else stepped)(fut)
    except BaseException as err:
        if session.held and isinstance(err, Exception):
            for lane in lanes:                     # see _GroupLaneThread.settle: the release must not overtake a call
                if not lane.settle(SETTLE_S):
                    print(f"[rollout] an engine call had not returned {SETTLE_S:.0f} s after an error; the engine is "
                          "released all the same", flush=True)
        try:
            session.end()
        except Exception as ex:  # noqa: BLE001 -- the first error is the one to report
            print(f"[rollout] engine release failed after an error: {ex!r}", flush=True)
        raise
    else:
        with trace.timed("engine_release"):
            session.end()
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        for lane in lanes:
            lane.close()

    if not turn_locked:
        trace.linger_s = linger()
    # success = info['won'] of the concluding step; an aborted consultation has none, scores 0 and is left
    # out of the mean by gather_rollout_data (Patch 28e). Every other consultation concluded (see stepped).
    won = np.zeros(n, dtype=np.float64)
    for i in finished:
        last = infos_of[i][-1] if infos_of[i] else {}
        won[i] = float(bool(last.get("won", False))) if isinstance(last, dict) else 0.0
    out = (rows_of, episode_rewards, episode_lengths, {"success_rate": won}, traj_uid, tool_callings)
    return out, (finished, aborted, set())


# --------------------------------------------------------------------------------------------------------
# the old loop, unchanged, with the same clock around its three calls
# --------------------------------------------------------------------------------------------------------
class _TimedGroup:
    def __init__(self, wg, trace, state):
        self._wg, self._trace, self._state = wg, trace, state

    def __getattr__(self, name):
        return getattr(self._wg, name)

    def generate_sequences(self, batch):
        st, tr = self._state, self._trace
        rows = len(batch)
        pad = max(0, rows - st["n"]) if st["n"] else 0
        t = time.perf_counter()
        with tr.timed("doctor_generation"):
            out = self._wg.generate_sequences(batch)
        spent = time.perf_counter() - t
        tr.lane_busy += spent * max(1, int(getattr(self._wg, "world_size", 1) or 1))
        tr.rows += rows - pad
        tr.padding += pad
        tr.rows_after_conclusion += len(st["over"])
        tr.calls.append({"rows": rows - pad, "live": st["n"] - len(st["over"]),
                         "prepare_input_s": round(st.pop("prep", 0.0), 4), "doctor_generation_s": round(spent, 4)})
        return out


class _TimedEnvs:
    def __init__(self, envs, trace, state):
        self._envs, self._trace, self._state = envs, trace, state

    def __getattr__(self, name):
        return getattr(self._envs, name)

    def reset(self, *args, **kwargs):
        with self._trace.timed("env_reset"):
            out = self._envs.reset(*args, **kwargs)
        obs = out[0]
        self._state["n"] = len(obs["text"]) if obs.get("text") is not None else len(obs["image"])
        return out

    def step(self, actions):
        st = self._state
        t = time.perf_counter()
        with self._trace.timed("patient_or_tool"):
            out = self._envs.step(actions)
        if self._trace.calls:
            self._trace.calls[-1]["patient_or_tool_s"] = round(time.perf_counter() - t, 4)
        for i, d in enumerate(np.asarray(out[2]).reshape(-1)):
            if d and i not in st["over"]:
                st["over"].add(i)
                if i not in st["aborted"]:
                    st["finished"].add(i)
        return out

    def abort_one(self, i, *args, **kwargs):
        self._state["aborted"].add(int(i))
        self._state["over"].add(int(i))
        self._state["finished"].discard(int(i))
        return self._envs.abort_one(i, *args, **kwargs)

    def success_evaluator(self, *args, **kwargs):
        """The fork's bookkeeping (environments/base.py) appends one entry per consultation that has an
        active row. A consultation aborted by Patch 28 has none, the list comes up short and its own length
        check stops the collection. With an abort in the batch the same rule is applied here, 0 for a
        consultation without an active row (gather_rollout_data then leaves the aborted ones out, Patch 28e)."""
        rows, infos = kwargs.get("total_batch_list"), kwargs.get("total_infos")
        if not self._state["aborted"] or rows is None or infos is None:
            return self._envs.success_evaluator(*args, **kwargs)
        won = np.zeros(len(rows), dtype=np.float64)
        for b in range(len(rows)):
            active = [t for t in range(len(rows[b])) if rows[b][t]["active_masks"]]
            info = infos[b][active[-1]] if active else None
            won[b] = float(bool(info.get("won", False))) if isinstance(info, dict) else 0.0
        return {"success_rate": won}


def _legacy(collector, gen_batch, wg, envs, trace):
    state = {"n": 0, "over": set(), "finished": set(), "aborted": set()}
    session = _EngineSession(wg, _session_wanted(collector, "0"))
    stock_prepare = collector.preprocess_batch

    def prepare(*args, **kwargs):
        t = time.perf_counter()
        with trace.timed("prepare_input"):
            out = stock_prepare(*args, **kwargs)
        state["prep"] = time.perf_counter() - t
        return out

    collector.__dict__["preprocess_batch"] = prepare
    collector.__dict__[_LEGACY_FLAG] = True
    try:
        with trace.timed("engine_wake"):
            session.begin()
        trace.engine_session = session.held
        out = collector.vanilla_multi_turn_loop(gen_batch=gen_batch, actor_rollout_wg=_TimedGroup(wg, trace, state),
                                                envs=_TimedEnvs(envs, trace, state))
    except BaseException:
        try:
            session.end()
        except Exception as ex:  # noqa: BLE001
            print(f"[rollout] engine release failed after an error: {ex!r}", flush=True)
        raise
    else:
        with trace.timed("engine_release"):
            session.end()
    finally:
        collector.__dict__.pop("preprocess_batch", None)
        collector.__dict__.pop(_LEGACY_FLAG, None)
    n = len(out[0])
    cut = set(range(n)) - state["finished"] - state["aborted"]
    return out, (state["finished"], state["aborted"], cut)
