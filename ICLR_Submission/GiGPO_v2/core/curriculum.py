"""2D ScalingInter curriculum controller — the offline-testable library.

Two static axes + one online state per task (task = pmcid x task_kind):

  curriculum_score   [0,1], 13-rung spectrum (cases.parquet) — a PRIOR only:
                     it seeds the mastery posterior and nothing else.
  horizon_class      H1..H4 — smallest phase whose env budgets fit the case's
                     interaction-requirement vector (ir_workup, ir_searches).
                     A phase ADMITS columns H1..Hp; the sampler chooses inside.
  mastery            discounted-Beta posterior over normalized terminal reward,
                     updated per visit (one GiGPO group of n rollouts).

The rule: static score decides where a case STARTS; online mastery decides
whether it remains useful. Feasibility ratchets DOWN on observed successes
(2 confirmations, usage-based); repeated failure never raises H — hopeless
tasks are SHELVED by the sampler until the next phase instead.

Everything scheduled lives in ONE file (schedule_v1.json): phase caps, the
corrupt-quota ramp (the corruption curriculum IS the kind quota), the r_ook
ramp, jitter widths, sampler constants. Phase transitions are FIXED-STEP,
snapped to chunk boundaries; the mastery gate is measured and logged, never
acted on (v1 — see docs/plans/2026-08-16-scalinginter-2d-curriculum.md).

Sampler: score = EMA of per-visit group std (unvisited: sqrt(m0(1-m0)) prior
proxy — same quantity for Bernoulli outcomes); rank-based prioritization with
ADDITIVE staleness (PLR): P = (1-rho) * (1/rank)^(1/beta_r) + rho * staleness;
epsilon-uniform floor per kind stratum; hard-ish kind quotas per chunk
(renormalized on empty strata, deviation logged). Retire / shelve decisions
read RAW last-k visit windows, never the smoothed posterior.

Determinism: every stochastic choice keys off sha1(run_seed | purpose | ids).
State is a pure fold over the ingested records log — `ingest` is idempotent
per (task, global_step) visit, so resuming = re-ingesting the log. No wall
clock anywhere.

Slim record contract (one JSON line per EPISODE, written by the trainer's
collector or by score_records over sp_consult trajectories):
  {"pmcid": str, "task_kind": "answer|corrupt|ook", "global_step": int,
   "reward": float,            # terminal proxy reward (judge-free scheme)
   "workup_turns": int,        # metrics.workup_turns (search actions included)
   "searches": int,            # search actions used
   "outcome_kind": str}        # optional, reporting only

CLI (state dir holds state.json + chunk_NNN.jsonl + report_NNN.json):
  python curriculum.py init   --pool tasks.jsonl --schedule schedule_v1.json \
                              --out <dir> --seed 20260814 --total-steps 640
  python curriculum.py ingest --state <dir>/state.json --records slim.jsonl
  python curriculum.py emit   --state <dir>/state.json --chunk 3
  python curriculum.py report --state <dir>/state.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
from pathlib import Path

KINDS = ("answer", "corrupt", "ook")
R_MAX = {"answer": 1.0, "corrupt": 0.9}   # ook: scheduled r_ook at that step
OOK_IR = (2, 0)                           # kind-effective (workup, searches):
                                          # defer is reachable right after
                                          # begin_workup; terminals cost no
                                          # workup turn

# --------------------------------------------------------------------------- #
# schedule
# --------------------------------------------------------------------------- #

def load_schedule(path: Path, integrity_check: bool | None = None) -> dict:
    """The schedule file, validated for the consultation it will plan. None =
    the launcher's exported INTEGRITY_CHECK (unset = with the check), the same
    read the plan, the validation rows and the offline tools make."""
    global _EPS_FLOOR
    sched = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_schedule(sched, integrity_check)
    _EPS_FLOOR = bool(sched["sampler"].get("eps_floor", False))
    return sched


def schedule_integrity(sched: dict, requested: bool | None = None) -> bool:
    if sched.get("integrity_check") is False:
        if requested is True or (requested is None and os.environ.get("INTEGRITY_CHECK")
                                 and integrity_check_from_env()):
            raise ValueError("The diagnostic curriculum requires INTEGRITY_CHECK=0")
        return False
    return integrity_check_from_env() if requested is None else requested


def validate_schedule(s: dict, integrity_check: bool | None = None) -> None:
    """`integrity_check=False`: the rules that speak of a mismatch are read for a
    run that has none -- the abstention price is bounded by a full-credit
    diagnosis (the board without the check: 0 < ook < 1.0) instead of the
    partial catch, and the corrupt ramp, which such a run never plans, may be
    zero and takes nothing from the answer share."""
    integrity_check = schedule_integrity(s, integrity_check)
    ph = s["phases"]
    assert len(ph) == len(s["phase_fracs"]), "phase count mismatch"
    assert abs(sum(s["phase_fracs"]) - 1.0) < 1e-9, "phase_fracs must sum to 1"
    for a, b in zip(ph, ph[1:]):
        for k in ("max_asks", "max_workup_turns", "max_searches"):
            assert a[k] <= b[k], f"caps must be monotone nondecreasing ({k})"
    for i, p in enumerate(ph):
        # ceilings only — there are no action floors (min_asks dropped to 0
        # 2026-08-17; no reference system floors any action)
        assert p["max_asks"] >= 1, "max_asks ceiling must admit an ask"
        assert p["admits"] == i + 1, "admits must be 1..p (columns H1..Hp)"
    last, ev = ph[-1], s["eval_budgets"]
    for k in ("max_asks", "max_workup_turns", "max_searches"):
        assert last[k] == ev[k], \
            "final phase MUST train at the frozen eval budgets"
    q = s["quotas"]
    if integrity_check:
        assert s["r_ook"]["end"] < 0.65, \
            "r_ook must stay below r_mismatch_partial (reward-design invariant)"
        assert 0 < q["ook"] < 1 and 0 < q["corrupt_start"] <= q["corrupt_end"] < 1
    else:
        # read as the plan writes the price into its rows (r_ook_at: the ramp's value at four
        # decimals): 0.99996 is below 1.0 here and 1.0 on the board, which refuses it at the first
        # reset of a late step. Both ends of the ramp AS THE RAMP COMPUTES THEM -- its start, and
        # start + (end - start) once it has run out, which is not `end` to the last bit
        # (0.5 + (0.00005 - 0.5) is a hair under 0.00005 and rounds to 0.0, where 0.00005 written
        # down rounds to 0.0001). Every price it emits lies between these two.
        ends = [round(_ramp(step, 1, s["r_ook"]["start"], s["r_ook"]["end"], 1.0), R_OOK_DECIMALS) for step in (0, 1)]
        assert max(ends) < 1.0, \
            "r_ook must stay below a full-credit diagnosis (the board without the integrity check)"
        # ...and above zero at that precision: ingest divides an abstention's reward by the
        # scheduled price, and 0.00001 is 0.0 in a plan row
        assert min(ends) > 0.0, \
            "r_ook must stay above zero at the precision a plan row carries (the curriculum divides by it)"
        if s.get("integrity_check") is False:
            if set(q) != {"answer", "ook"} or not 0 < q["ook"] < 1 or abs(sum(q.values()) - 1) > 1e-9:
                raise ValueError("Diagnostic quotas must be positive answer and ook shares summing to one")
        else:
            assert 0 < q["ook"] < 1 and 0 <= q["corrupt_start"] <= q["corrupt_end"] < 1
    # without the check the answer share is what ook leaves (quotas_at): the corrupt ramp is never planned
    assert not integrity_check or q["ook"] + q["corrupt_end"] < 1, "answer quota would go negative"
    assert s["jitter"]["workup_width"] >= 0 and s["jitter"]["asks_width"] >= 0


def phase_bounds(sched: dict, total_steps: int) -> list[tuple[int, int]]:
    """[start, end) global-step range per phase, snapped to the chunk grid so
    no advantage batch ever spans a caps change."""
    chunk = sched["chunk_steps"]
    n_chunks = max(len(sched["phases"]), total_steps // chunk)
    cum, bounds, start = 0.0, [], 0
    for i, frac in enumerate(sched["phase_fracs"]):
        cum += frac
        end = (n_chunks if i == len(sched["phase_fracs"]) - 1
               else max(start // chunk + 1, round(cum * n_chunks))) * chunk
        end = min(end, n_chunks * chunk)
        bounds.append((start, end))
        start = end
    return bounds


def phase_at(sched: dict, total_steps: int, step: int) -> int:
    """0-based phase index for a global step."""
    for i, (a, b) in enumerate(phase_bounds(sched, total_steps)):
        if a <= step < b:
            return i
    return len(sched["phases"]) - 1


def _ramp(step: int, total_steps: int, start: float, end: float,
          ramp_frac: float) -> float:
    horizon = max(1.0, total_steps * ramp_frac)
    return start + (end - start) * min(1.0, step / horizon)


R_OOK_DECIMALS = 4      # the precision of the abstention price in a plan row (validate_schedule reads it too)


def r_ook_at(sched: dict, total_steps: int, step: int) -> float:
    r = sched["r_ook"]
    return round(_ramp(step, total_steps, r["start"], r["end"],
                       r["ramp_frac"]), R_OOK_DECIMALS)


def integrity_check_from_env(env=None) -> bool:
    """The launcher's INTEGRITY_CHECK (run_rl.sh exports it), read by the
    trainer-side adapters that hydra config does not reach. Absent / empty /
    1 = with the check, which is every run before 2026-12-07; 0 = without. A
    value that is neither is refused: a typo must not pick a training
    contract."""
    return read_switch((os.environ if env is None else env).get("INTEGRITY_CHECK"),
                       "INTEGRITY_CHECK")


def read_switch(value, name: str) -> bool:
    """An on/off value as a shell or hydra hands it over (bool, int or text).
    None / empty = on."""
    raw = "" if value is None else str(value).strip().lower()
    if raw in ("", "1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be 0 or 1, got {value!r}")


def quotas_at(sched: dict, total_steps: int, step: int,
              integrity_check: bool | None = None) -> dict[str, float]:
    integrity_check = schedule_integrity(sched, integrity_check)
    q = sched["quotas"]
    if sched.get("integrity_check") is False:
        return dict(q)
    if not integrity_check:
        # no corrupt task exists without the integrity check (2026-12-07): its
        # share goes to the answer tasks and ook keeps the schedule's share.
        # Leaving this to emit_chunk's empty-stratum renormalization would pay
        # ook pro rata instead, and the ook share would drift up the corrupt
        # ramp (0.15 -> 0.20 at corrupt_end 0.25).
        return {"ook": q["ook"], "corrupt": 0.0,
                "answer": round(1.0 - q["ook"], 4)}
    corrupt = _ramp(step, total_steps, q["corrupt_start"], q["corrupt_end"],
                    q["ramp_frac"])
    return {"ook": q["ook"], "corrupt": round(corrupt, 4),
            "answer": round(1.0 - q["ook"] - corrupt, 4)}


# --------------------------------------------------------------------------- #
# deterministic randomness
# --------------------------------------------------------------------------- #

def _hint(*parts) -> int:
    return int.from_bytes(hashlib.sha1(
        "|".join(str(p) for p in parts).encode()).digest()[:8], "big")


def _rng(*parts) -> random.Random:
    return random.Random(_hint(*parts))


def ir_effective(task: dict) -> tuple[int, int]:
    if task["task_kind"] == "ook":
        return OOK_IR
    return int(task["ir_workup"]), int(task["ir_searches"])


def fits(caps: dict, ir_workup: int, ir_searches: int) -> bool:
    """Search consumes BOTH a workup turn and the search budget (sp_consult
    run loop + validator), so the workup cap must cover their sum."""
    return (caps["max_workup_turns"] >= ir_workup + ir_searches
            and caps["max_searches"] >= ir_searches)


def horizon_class(sched: dict, task: dict) -> int:
    w, s = ir_effective(task)
    for i, caps in enumerate(sched["phases"]):
        if fits(caps, w, s):
            return i + 1
    return len(sched["phases"]) + 1          # overflow: fits nothing


def jitter_caps(sched: dict, task: dict, step: int, seed: int,
                caps: dict) -> dict:
    """Per-task-VISIT budget jitter under the phase cap (anti-rigidity,
    DoctorAgent-RL). Identical across the visit's rollouts by construction
    (keyed on step, not rollout). Floor >= the task's own feasibility."""
    w, s = ir_effective(task)
    j = sched["jitter"]
    lo_w = min(caps["max_workup_turns"],
               max(caps["max_workup_turns"] - j["workup_width"], w + s, 2))
    lo_a = max(caps["max_asks"] - j["asks_width"], 1)   # ceiling jitter only:
                                                        # no ask floor exists
    r = _rng(seed, "jit", task["pmcid"], task["task_kind"], step)
    return {"max_asks": r.randint(lo_a, caps["max_asks"]),
            "max_workup_turns": r.randint(lo_w, caps["max_workup_turns"]),
            "max_searches": caps["max_searches"],
            "search_enabled": bool(caps["search_enabled"])}


def corrupt_seed_for(task: dict, step: int, seed: int) -> str:
    """Fresh corruption identity per visit: the env contract requires the
    seed to differ across training iterations so case identity never
    predicts the label (sp_consult Config.corrupt_seed)."""
    return f"c{_hint(seed, 'cseed', task['pmcid'], step):016x}"


# --------------------------------------------------------------------------- #
# state
# --------------------------------------------------------------------------- #

def _uid(pmcid: str, kind: str) -> str:
    return f"{pmcid}:{kind}"


def init_state(pool_rows: list[dict], sched: dict, seed: int,
               total_steps: int, integrity_check: bool | None = None) -> dict:
    """`integrity_check=False` (2026-12-07): the curriculum of a run without
    the integrity check. Such a run has no corrupt task, so a pool that still
    holds one is REFUSED rather than filtered: the checkpoint pickers compare
    validation records against the pool FILE, and a pool that is silently
    thinner in memory than on disk is a run nobody can audit. The state
    carries the switch only when it is off, so every stored state replays."""
    integrity_check = schedule_integrity(sched, integrity_check)
    if not integrity_check:
        n_corrupt = sum(1 for row in pool_rows
                        if row.get("task_kind", "answer") == "corrupt")
        if n_corrupt:
            raise ValueError(
                f"the pool holds {n_corrupt} corrupt tasks, which need the integrity check; "
                "this run is without it (INTEGRITY_CHECK=0) -- point it at a pool without "
                "corrupt rows (tools/pool_no_check.py writes one)")
    tasks, overflow = {}, 0
    for row in pool_rows:
        kind = row.get("task_kind", "answer")
        assert kind in KINDS, kind
        h = int(row.get("horizon_class") or horizon_class(
            sched, {**row, "task_kind": kind}))
        if h > len(sched["phases"]):
            overflow += 1
            continue
        m0 = min(0.95, max(0.05, 1.0 - float(row["curriculum_score"])))
        nu = sched["sampler"]["nu"]
        tasks[_uid(row["pmcid"], kind)] = {
            "pmcid": row["pmcid"], "task_kind": kind,
            # 2026-09-11: carried so every RECORD can say how hard the case was. The mastery
            # sampler does not read it (m0 is the curriculum_score prior); it exists so
            # "the policy got this right" can be read per difficulty band without a join
            # against a pool file that is edited in place between runs.
            "difficulty": str(row.get("difficulty") or ""),
            "rung": int(row.get("spectrum_rank", 0)),
            "ir_workup": int(row.get("ir_workup", 2)),
            "ir_searches": int(row.get("ir_searches", 0)),
            "h": h, "m0": round(m0, 4),
            "S": round(nu * m0, 4), "F": round(nu * (1 - m0), 4),
            "ema_std": None,               # unvisited -> prior proxy at draw
            "last_visit": -1, "visits": 0,
            "window": [],                  # last k visits [mu, std, n, step]
            "succ_at": {},                 # phase idx -> usage-certified count
            "retired": False, "shelved": False,
            "ingested": [],                # visit steps folded (idempotence)
        }
    return {"version": 1, "seed": seed, "total_steps": total_steps,
            "overflow_excluded": overflow, "cursor_chunk": 0,
            **({} if integrity_check else {"integrity_check": False}),
            "schedule": sched, "tasks": tasks}


def ingest(state: dict, records: list[dict]) -> dict:
    """Fold slim episode records into the state. Records of one (task, step)
    form one VISIT (a GiGPO group). Idempotent per visit."""
    sched, total = state["schedule"], state["total_steps"]
    smp = sched["sampler"]
    by_visit: dict[tuple[str, int], list[dict]] = {}
    for r in records:
        uid = _uid(r["pmcid"], r.get("task_kind", "answer"))
        if uid in state["tasks"]:
            by_visit.setdefault((uid, int(r["global_step"])), []).append(r)
    stats = {"visits": 0, "skipped_dup": 0, "ratchets": 0,
             "retired": 0, "unretired": 0, "shelved": 0}
    for (uid, step) in sorted(by_visit, key=lambda k: (k[1], k[0])):
        t = state["tasks"][uid]
        if step in t["ingested"]:
            stats["skipped_dup"] += 1
            continue
        group = by_visit[(uid, step)]
        rmax = (r_ook_at(sched, total, step) if t["task_kind"] == "ook"
                else R_MAX[t["task_kind"]])
        rhat = [max(0.0, min(1.0, r["reward"] / rmax)) for r in group]
        mu = statistics.fmean(rhat)
        std = statistics.pstdev(rhat) if len(rhat) > 1 else 0.0
        succ = sum(1 for x in rhat if x >= smp["success_bar"])
        # discounted-Beta posterior (dTS): the prior mass decays with the
        # evidence, so it washes out instead of pinning the estimate
        g = smp["gamma"]
        t["S"] = round(g * t["S"] + succ, 4)
        t["F"] = round(g * t["F"] + (len(rhat) - succ), 4)
        b = smp["ema_beta"]
        t["ema_std"] = round(std if t["ema_std"] is None
                             else (1 - b) * t["ema_std"] + b * std, 4)
        t["window"] = (t["window"] + [[round(mu, 4), round(std, 4),
                                       len(rhat), step]])[-4:]
        t["last_visit"], t["visits"] = step, t["visits"] + 1
        t["ingested"] = sorted(set(t["ingested"] + [step]))[-64:]
        # usage-based feasibility certificates: a SUCCESS that used w workup
        # turns (searches included) and s searches proves the case fits any
        # phase whose caps cover that usage — 2 confirmations ratchet H down
        for r, x in zip(group, rhat):
            if x < smp["success_bar"]:
                continue
            w = int(r.get("workup_turns", 99))
            s = int(r.get("searches", 99))
            for pi, caps in enumerate(sched["phases"]):
                if caps["max_workup_turns"] >= w and caps["max_searches"] >= s:
                    key = str(pi)
                    t["succ_at"][key] = t["succ_at"].get(key, 0) + 1
                    if (t["succ_at"][key] >= smp["ratchet_successes"]
                            and pi + 1 < t["h"]):
                        t["h"] = pi + 1
                        stats["ratchets"] += 1
                    break
        # retire / shelve on RAW recent windows, never the posterior
        ret, shv = smp["retire"], smp["shelve"]
        win = t["window"]
        if t["retired"]:
            if mu < ret["unretire_mu_lt"]:          # replay probe regressed
                t["retired"] = False
                stats["unretired"] += 1
        elif (len(win) >= ret["window"]
                and all(v[0] > ret["mu_gt"] and v[1] < ret["std_lt"]
                        for v in win[-ret["window"]:])):
            t["retired"] = True
            stats["retired"] += 1
        elif (len(win) >= shv["window"]
                and all(v[0] < shv["mu_lt"] and v[1] < shv["std_lt"]
                        for v in win[-shv["window"]:])
                and t["rung"] >= _frontier_rung(state) + shv["rung_gap"]):
            t["shelved"] = True
            stats["shelved"] += 1
        stats["visits"] += 1
    return stats


def mastery(t: dict) -> float:
    return t["S"] / max(1e-9, t["S"] + t["F"])


def _frontier_rung(state: dict) -> float:
    rungs = [t["rung"] for t in state["tasks"].values()
             if not t["retired"] and not t["shelved"]
             and 0.2 <= mastery(t) <= 0.8]
    if not rungs:
        rungs = [t["rung"] for t in state["tasks"].values()]
    return statistics.median(rungs) if rungs else 13


# --------------------------------------------------------------------------- #
# sampling
# --------------------------------------------------------------------------- #

def admitted(state: dict, phase_idx: int) -> list[str]:
    lim = state["schedule"]["phases"][phase_idx]["admits"]
    # sampler.max_visits (2026-08-29, full-run plan): a hard per-task visit cap so no case can be
    # replayed past K group-visits regardless of the priority ranking -- the guarantee "no
    # repeat-overfitting" a held-out-stopped run needs. None/0 = off (every earlier schedule)
    cap = int(state["schedule"]["sampler"].get("max_visits") or 0)
    return [uid for uid, t in state["tasks"].items()
            if t["h"] <= lim and not t["retired"] and not t["shelved"]
            and (cap <= 0 or int(t.get("visits", 0)) < cap)]


def _priorities(state: dict, uids: list[str], step: int) -> dict[str, float]:
    """PLR: rank-based score prioritization + ADDITIVE staleness mix."""
    smp = state["schedule"]["sampler"]
    ts = state["tasks"]

    def score(uid):
        t = ts[uid]
        if t["ema_std"] is not None:
            return t["ema_std"]
        return math.sqrt(t["m0"] * (1 - t["m0"]))    # unvisited prior proxy

    order = sorted(uids, key=lambda u: (-score(u), u))
    ps = {u: (1.0 / (i + 1)) ** (1.0 / smp["beta_r"])
          for i, u in enumerate(order)}
    zs = sum(ps.values()) or 1.0
    pc = {u: float(step - ts[u]["last_visit"]) for u in uids}
    zc = sum(pc.values()) or 1.0
    rho = smp["rho"]
    return {u: (1 - rho) * ps[u] / zs + rho * pc[u] / zc for u in uids}


_EPS_FLOOR = False  # sampler.eps_floor: true (schedule) turns it on; default off = byte-identical draws


def _weighted_draw(rng: random.Random, pri: dict[str, float], k: int,
                   eps: float) -> list[str]:
    """k draws WITHOUT replacement from one stratum: an eps share uniform
    (exploration floor / capacity probes), the rest priority-weighted."""
    pool = dict(pri)
    picked: list[str] = []
    n_eps = int(round(eps * min(k, len(pool))))
    if eps > 0 and n_eps == 0 and min(k, len(pool)) >= 1 and _EPS_FLOOR:
        n_eps = 1                       # exploration floor: a per-step draw of 3 rounded the
                                        # 10 % share to zero, so the draw was purely rank-ordered
    for i in range(min(k, len(pool)) if pool else 0):
        uids = sorted(pool)
        if i < n_eps:
            u = uids[rng.randrange(len(uids))]
        else:
            weights = [pool[x] for x in uids]
            tot = sum(weights)
            if tot <= 0:
                u = uids[rng.randrange(len(uids))]
            else:
                x, acc, u = rng.random() * tot, 0.0, uids[-1]
                for cand, wgt in zip(uids, weights):
                    acc += wgt
                    if x <= acc:
                        u = cand
                        break
        picked.append(u)
        pool.pop(u)
    return picked


def emit_chunk(state: dict, chunk_idx: int) -> dict:
    """Task-visit plan for one chunk. Kind quotas are exact at chunk level
    (largest remainder), sliced into steps; draw is without replacement
    WITHIN a step, refilled across steps, so small admitted strata revisit
    across steps but never inside one batch."""
    sched, total, seed = state["schedule"], state["total_steps"], state["seed"]
    chunk = sched["chunk_steps"]
    per_step = sched["tasks_per_step"]
    start = chunk_idx * chunk
    p_idx = phase_at(sched, total, start)
    caps = sched["phases"][p_idx]
    quotas = quotas_at(sched, total, start,
                       integrity_check=state.get("integrity_check", True))
    smp = sched["sampler"]

    adm = admitted(state, p_idx)
    kinds = tuple(k for k in KINDS if k in quotas)
    by_kind = {k: [u for u in adm if state["tasks"][u]["task_kind"] == k]
               for k in kinds}
    retired = sorted(u for u, t in state["tasks"].items()
                     if t["retired"] and t["h"] <= caps["admits"])

    n_total = chunk * per_step
    n_replay = min(int(round(smp["replay_frac"] * n_total)), len(retired))
    n_live = n_total - n_replay
    # exact kind counts at chunk level (largest remainder), renormalizing
    # away kinds with an EMPTY admitted stratum (deviation is reported)
    avail = {k: q for k, q in quotas.items() if by_kind[k]}
    z = sum(avail.values()) or 1.0
    raw = {k: n_live * q / z for k, q in avail.items()}
    counts = {k: int(raw[k]) for k in avail}
    for k in sorted(avail, key=lambda k: raw[k] - counts[k], reverse=True):
        if sum(counts.values()) < n_live:
            counts[k] += 1
    deviation = {k: round(counts.get(k, 0) / max(1, n_live) - quotas[k], 4)
                 for k in kinds}

    plan, kind_seq = [], []
    for k in kinds:
        kind_seq += [k] * counts.get(k, 0)
    kind_seq += ["replay"] * n_replay
    _rng(seed, "shuffle", chunk_idx).shuffle(kind_seq)

    # 2026-08-29 (full-run plan, review F4/F10): (1) the per-task visit cap counts the visits
    # PLANNED in this chunk too -- `visits` only moves at ingest, so a chunk of 4 steps could
    # otherwise draw one task 4 times past the cap; (2) a step never carries two rows of one
    # PMCID (answer + corrupt of the same case shared a batch before); (3) a step is never short:
    # rows a kind's quota could not fill are topped up from any admitted kind (reported).
    cap = int(smp.get("max_visits") or 0)
    planned: dict[str, int] = {}
    n_short = n_topup = 0

    def _row(uid: str, step: int, replay: bool) -> dict:
        t = state["tasks"][uid]
        kw = jitter_caps(sched, t, step, seed, caps)
        if sched.get("integrity_check") is not False:
            kw["corrupt_rate"] = 1.0 if t["task_kind"] == "corrupt" else 0.0
            kw["corrupt_seed"] = (corrupt_seed_for(t, step, seed)
                                  if t["task_kind"] == "corrupt" else "0")
        # the scheduled abstention price of THIS step rides on the
        # row: the env prices the episode's terminal matrix with it
        # (sp_consult_gym.rewards_for_visit -> ook, blind_cap). Pure
        # function of step, so replay/resume re-emit the same value.
        # Before 2026-08-24 r_ook was chunk-header metadata only and
        # every live episode paid abstention at the end-of-ramp 0.40.
        kw["r_ook"] = r_ook_at(sched, total, step)
        kw["difficulty"] = t.get("difficulty", "")      # rides to the env -> slim record (2026-09-11)
        return {"step": step, "pmcid": t["pmcid"], "task_kind": t["task_kind"],
                "replay": replay, "env_kwargs": kw}

    for si in range(chunk):
        step = start + si
        picked_this_step: set[str] = set()
        picked_pmcids: set[str] = set()

        def _open(uid: str) -> bool:
            t = state["tasks"][uid]
            return (uid not in picked_this_step and t["pmcid"] not in picked_pmcids
                    and (cap <= 0 or t["visits"] + planned.get(uid, 0) < cap))

        def _take(uid: str, replay: bool) -> None:
            picked_this_step.add(uid)
            picked_pmcids.add(state["tasks"][uid]["pmcid"])
            planned[uid] = planned.get(uid, 0) + 1
            plan.append(_row(uid, step, replay))

        step_kinds = kind_seq[si * per_step:(si + 1) * per_step]
        short = 0
        for k in kinds + ("replay",):
            need = step_kinds.count(k)
            if not need:
                continue
            rng = _rng(seed, "draw", chunk_idx, si, k)
            if k == "replay":
                pool = [u for u in retired if _open(u)]
                sel = []
                while pool and len(sel) < need:
                    u = pool[rng.randrange(len(pool))]
                    sel.append(u)
                    pool = [x for x in pool if x != u
                            and state["tasks"][x]["pmcid"] != state["tasks"][u]["pmcid"]]
            else:
                cand = [u for u in by_kind[k] if _open(u)]
                sel = _weighted_draw(rng, _priorities(state, cand, step),
                                     need, smp["eps_uniform"])
            taken = 0
            for uid in sel:
                if _open(uid):            # a second row of a PMCID drawn in the same call
                    _take(uid, k == "replay")
                    taken += 1
            short += need - taken
        if short:
            rng = _rng(seed, "topup", chunk_idx, si)
            filled = 0
            while filled < short:                    # redraw until full or the admitted set runs dry
                cand = [u for kk in kinds for u in by_kind[kk] if _open(u)]
                if not cand:
                    break
                sel = _weighted_draw(rng, _priorities(state, cand, step),
                                     short - filled, smp["eps_uniform"])
                got = 0
                for uid in sel:
                    if _open(uid):                   # a second row of one PMCID in the same draw
                        _take(uid, False)
                        got += 1
                if not got:
                    break
                filled += got
            n_topup += filled
            n_short += short

    frontier = [mastery(state["tasks"][u]) for u in adm]
    monitor = "mastery_monitor" if "mastery_monitor" in sched else "gate_measure_only"
    gate = sched[monitor]
    gate_frac = (sum(1 for m in frontier if m >= gate["mastery_bar"])
                 / len(frontier)) if frontier else 0.0
    header = {"chunk": chunk_idx, "phase": p_idx + 1, "steps": [start,
              start + chunk], "caps": caps, "quotas": quotas,
              "r_ook": r_ook_at(sched, total, start),
              "admitted": len(adm), "replay": n_replay,
              "quota_deviation": deviation,
              "short": n_short, "topup": n_topup, "max_visits": cap,
              monitor: {"frac_mastered": round(gate_frac, 4),
                                    "would_advance": gate_frac
                                    >= gate["frontier_frac"]}}
    return {"header": header, "plan": plan}


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #

def report(state: dict) -> dict:
    cells: dict[str, dict] = {}
    for t in state["tasks"].values():
        key = f"r{t['rung']:02d}xH{t['h']}"
        c = cells.setdefault(key, {"n": 0, "visited": 0, "retired": 0,
                                   "shelved": 0, "m_sum": 0.0})
        c["n"] += 1
        c["visited"] += 1 if t["visits"] else 0
        c["retired"] += t["retired"]
        c["shelved"] += t["shelved"]
        c["m_sum"] += mastery(t)
    for c in cells.values():
        c["m_mean"] = round(c.pop("m_sum") / c["n"], 4)
    ts = state["tasks"].values()
    return {"tasks": len(state["tasks"]),
            "overflow_excluded": state["overflow_excluded"],
            "retired": sum(t["retired"] for t in ts),
            "shelved": sum(t["shelved"] for t in ts),
            "visited": sum(1 for t in ts if t["visits"]),
            "frontier_rung": _frontier_rung(state),
            "cells": dict(sorted(cells.items()))}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).open(encoding="utf-8")
            if l.strip()]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("init")
    pi.add_argument("--pool", type=Path, required=True)
    pi.add_argument("--schedule", type=Path, required=True)
    pi.add_argument("--out", type=Path, required=True)
    pi.add_argument("--seed", type=int, required=True)
    pi.add_argument("--total-steps", type=int, required=True)
    pg = sub.add_parser("ingest")
    pg.add_argument("--state", type=Path, required=True)
    pg.add_argument("--records", type=Path, required=True)
    pe = sub.add_parser("emit")
    pe.add_argument("--state", type=Path, required=True)
    pe.add_argument("--chunk", type=int, required=True)
    pr = sub.add_parser("report")
    pr.add_argument("--state", type=Path, required=True)
    a = p.parse_args()

    if a.cmd == "init":
        sched = load_schedule(a.schedule)
        assert a.total_steps % sched["chunk_steps"] == 0, \
            "total steps must be a chunk multiple"
        # the launcher's INTEGRITY_CHECK, as the trainer's plan reads it (unset = with the check)
        state = init_state(_read_jsonl(a.pool), sched, a.seed, a.total_steps,
                           integrity_check=schedule_integrity(sched))
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "state.json").write_text(json.dumps(state), encoding="utf-8")
        rep = report(state)
        print(json.dumps({k: rep[k] for k in
                          ("tasks", "overflow_excluded", "frontier_rung")}))
        # feasibility: every phase must be able to fill every kind's quota
        for pi_, caps in enumerate(sched["phases"]):
            adm = admitted(state, pi_)
            for k in quotas_at(sched, a.total_steps, 0, state.get("integrity_check", True)):
                n = sum(1 for u in adm
                        if state["tasks"][u]["task_kind"] == k)
                need = quotas_at(sched, a.total_steps, 0,
                                 integrity_check=state.get("integrity_check", True))[k] \
                    * sched["tasks_per_step"]
                flag = "OK" if n >= need else "THIN (will renormalize)"
                print(f"P{pi_ + 1} {k}: admitted {n} vs per-step need "
                      f"~{need:.1f} {flag}")
    elif a.cmd == "ingest":
        state = json.loads(a.state.read_text(encoding="utf-8"))
        stats = ingest(state, _read_jsonl(a.records))
        a.state.write_text(json.dumps(state), encoding="utf-8")
        print(json.dumps(stats))
    elif a.cmd == "emit":
        state = json.loads(a.state.read_text(encoding="utf-8"))
        out = emit_chunk(state, a.chunk)
        path = a.state.parent / f"chunk_{a.chunk:03d}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            f.write(json.dumps(out["header"]) + "\n")
            for row in out["plan"]:
                f.write(json.dumps(row) + "\n")
        state["cursor_chunk"] = a.chunk + 1
        a.state.write_text(json.dumps(state), encoding="utf-8")
        print(json.dumps(out["header"]))
    elif a.cmd == "report":
        state = json.loads(a.state.read_text(encoding="utf-8"))
        rep = report(state)
        path = a.state.parent / f"report_{state['cursor_chunk']:03d}.json"
        path.write_text(json.dumps(rep, indent=1), encoding="utf-8")
        print(json.dumps({k: rep[k] for k in rep if k != "cells"}))


if __name__ == "__main__":
    main()
