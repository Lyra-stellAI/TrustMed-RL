"""Full-run supervisor: fixed step cap, plateau stop with confirmation, terminal collapse, $ cap.

    python launch/full_run_supervisor.py --run-dir <run> --launcher launch/run_full256.sh \\
        --val-pool data/tasks_val_a192.jsonl --val-pool-b data/tasks_val_valB.jsonl --max-steps 256 \\
        --box-usd-per-h 16.8 --max-usd 1200 [--dry-run]

Rule (Amber 2026-08-29 04:17 + 04:58 EDT, plan rev 5.3; written to <run>/supervisor.json at start):
  budget     TOTAL_STEPS 256, 16 tasks x 9 rollouts per step (ppo mini 144) = 4,096 task-visits
  val        every TEST_FREQ (32) steps on val-A (192 rows), SAVE_FREQ = TEST_FREQ; metric = mean
             terminal reward on val-A (per-kind table alongside); a new best needs
             value > best + min_delta, min_delta = the 95 % CI half-width (1.96 x PMCID-cluster
             bootstrap SE) of the best -- re-derived at each new best; a FLAGGED eval never becomes
             the best
  plateau    counted only at evals trained inside P4 (step > plateau_from, 152 for the 256-step
             schedule -> evals 160, 192, 224, 256): 3 consecutive vals without a new best -> trigger;
             earliest confirm = first eligible eval + 2 x TEST_FREQ (224)
  trigger    stop the trainer after its checkpoint; confirm-val (val-B, held out) on BEST and CURRENT:
             current not better on val-B -> STOP, best is final; current better -> best := current
             (its own half-width installed, remembered across rewinds), streak := 0, RESUME from the
             current checkpoint
  collapse   (KL budget v2, docs/2026-08-31-kl-budget-v2.plan.md) two layers over the CURRENT
             segment's metrics (rows appended after its launch), checked every poll and at each eval.
             Layer 1 (update instability): non-finite actor/kl_loss | actor/ppo_kl |
             actor/entropy_loss anywhere in the window; recent-8 median entropy < ENTROPY_MIN;
             recent-8 median ppo_kl >= PPO_KL_HARD or pg_clipfrac >= CLIPFRAC_HARD (backstops).
             Layer 2 (reference drift; actor/kl_loss is k3 ref-KL, NOT update KL): NO stop line
             (Amber 2026-09-12: "we should not have ref_KL stop lines"; the KL_HARD flag and the
             kl_jump rule of KL budget v2 are DELETED -- ref-KL is a cumulative distance that grows
             under healthy learning, so a level/jump test on it fires on any run that learns faster
             than the ones it was tuned on (seed1 warm-start, 2026-09-12) and stayed silent on all
             three real collapses of 2026-09-07, which ran at ref-KL 0.02-0.06). Only an
             informational latched kl_warn EVENT at >= KL_WARN remains (never a flag). Val forfeit /
             over-abstention beyond threshold flag at evals as before. A flag runs the val-B
             diagnostic of the flagged/latest saved step, then (max_collapses=0, the default) STOPS
             with the last ACCEPTED best -- terminal, no LR change, arms stay comparable. The legacy
             rollback (previous checkpoint, LR x 0.5, new generation; one retry) is opt-in via
             --max-collapses >= 1 and is what the box fault gate exercises
  caps       step >= TOTAL_STEPS -> stop (takes precedence over everything); MAX_USD = elapsed
             hours x BOX_USD_PER_H (both required, > 0) -> stop, checked before EVERY launch
             (trainer, evaluator); a budget stop waits for the in-flight save so the best has weights
Identity: every relaunch increments RUN_GENERATION and appends (from_step, generation) to
<run>/lineage.json (atomic writes); the curriculum ingests only lineage records (plan_store); a
validation record is accepted only if its run_generation is the generation the lineage assigns to
its step (a rolled-back segment's validations are never replayed); metrics.jsonl carries no
generation, so a segment's metrics are the rows appended after its launch. Relaunches run with
VAL_BEFORE_TRAIN=False. Stopping the trainer: SIGTERM to <run>/trainer.pgid (the trainer's own
setsid session) and the wrapper's group, then WAIT until the trainer's group is gone (SIGKILL on
timeout) before anything else touches the GPUs. fp32 checkpoints beyond the retained window are
pruned by the supervisor (`max_actor_ckpt_to_keep` is per process). Finalisation merges the best
step if needed and writes <run>/final.json with the path; a best without weights is an error, not
a silent null.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import retain_checkpoints as rc  # noqa: E402

Z95 = 1.96


class BudgetExceeded(Exception):
    pass


def atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def read_metrics(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for line in path.open(encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("step") is not None:
            rows.append(r)
    return rows


def med(rows, key):
    xs = [float(r[key]) for r in rows if r.get(key) is not None]
    if not xs:
        return None
    if any(not math.isfinite(x) for x in xs):
        return float('nan')                        # a non-finite value is a flag, never ignored
    return statistics.median(xs)


def first_eligible_eval(plateau_from: int, test_freq: int) -> int:
    return (plateau_from // test_freq + 1) * test_freq


def val_generation(lineage: list[dict], step: int) -> int:
    """The generation a VALIDATION at trainer step `step` must carry: the last relaunch whose
    from_step < step (the relaunch itself does not re-validate its from_step)."""
    gen = 0
    for e in sorted(lineage, key=lambda e: (int(e["from_step"]), int(e["generation"]))):
        if int(e["from_step"]) < step or (int(e["from_step"]) == 0 and step == 0):
            gen = int(e["generation"])
    return gen if step > 0 else 0


# The selection metric (2026-09-07, docs/2026-09-07-v5-contract-realignment.plan.md section 3): which
# val-summary field ranks checkpoints. `composite` = mean over episodes of terminal_reward +
# step_reward_sum -- the quantity the trainer optimizes (per-turn forfeits included);
# `terminal` = the pre-v5 behaviour (terminal reward only). The seed-3 full256 v4 run promoted the
# SFT policy on terminal 0.154 while its composite was -1.09 (12 forfeits per episode); every
# later checkpoint scored ~0.005 terminal / ~-0.02 composite. Both keys come from
# tools/val_metrics.summarize; the same metric must drive retention (retain_checkpoints --metric).
METRICS = {"composite": ("composite", "composite_se_cluster"),
           "terminal": ("terminal_mean", "terminal_se_cluster")}


class Rule:
    """Pure decision logic (unit-tested). Evals are fed in step order; rollback rewinds."""

    NO_MEDS = {"ref_kl_med": None, "ppo_kl_med": None, "clipfrac_med": None, "ent_med": None}

    def __init__(self, test_freq=32, plateau_from=152, patience=3, max_steps=256,
                 entropy_min=0.3, forfeit_max=0.5, abstain_max=0.5, max_collapses=0,
                 min_window=8, kl_warn=0.20,
                 ppo_kl_hard=0.05, clipfrac_hard=0.30, metric="composite",
                 workup_share_warn_rel=0.85, workup_share_collapse_rel=0.70, workup_share_abs_min=0.50,
                 workup_share_patience=2):
        if metric not in METRICS:
            raise ValueError(f"unknown selection metric {metric!r}; use one of {sorted(METRICS)}")
        # workup-share rail (2026-09-08): val-A share of episodes that entered the workup, against the
        # step-0 (SFT) baseline. The seed-3 collapse read 0.93 -> ~0.05 on this number while terminal
        # stayed flat; the composite metric sees it only after the fact. Two tiers like the KL rails:
        # warn = below baseline x warn_rel for `patience` consecutive evals (latched event, no stop);
        # collapse = below baseline x collapse_rel, or below the absolute floor (a flag: the eval never
        # promotes and the collapse ladder runs). rel thresholds in (0, 1]; abs floor in [0, 1].
        for name, v in (("workup_share_warn_rel", workup_share_warn_rel), ("workup_share_collapse_rel", workup_share_collapse_rel)):
            if not (0.0 < float(v) <= 1.0):
                raise ValueError(f"{name} must be in (0, 1], got {v}")
        if not (0.0 <= float(workup_share_abs_min) <= 1.0):
            raise ValueError(f"workup_share_abs_min must be in [0, 1], got {workup_share_abs_min}")
        if float(workup_share_collapse_rel) > float(workup_share_warn_rel):
            raise ValueError("workup_share_collapse_rel must be <= workup_share_warn_rel")
        self.workup_share_warn_rel, self.workup_share_collapse_rel = float(workup_share_warn_rel), float(workup_share_collapse_rel)
        self.workup_share_abs_min, self.workup_share_patience = float(workup_share_abs_min), int(workup_share_patience)
        self.workup_share_base: float | None = None       # step-0 val-A share; first eval sets it when step 0 is absent
        self.workup_low_streak = 0
        self.workup_warn_latched = False
        self.metric = metric
        self.value_key, self.se_key = METRICS[metric]
        self.test_freq, self.plateau_from, self.patience, self.max_steps = test_freq, plateau_from, patience, max_steps
        self.entropy_min, self.forfeit_max, self.abstain_max = entropy_min, forfeit_max, abstain_max
        self.kl_warn = kl_warn                          # informational event only: no ref-KL stop line (2026-09-12)
        self.ppo_kl_hard, self.clipfrac_hard = ppo_kl_hard, clipfrac_hard
        self.max_collapses, self.min_window = max_collapses, min_window
        self.best_step, self.best_value, self.best_halfwidth = None, None, 0.0
        self.streak = 0
        self.collapses = 0
        self.history: list[dict] = []
        self.warnings: list[dict] = []                 # latched kl_warn / workup_share_warn events; the runner drains
        self.warn_latched, self.warn_latch_step = False, None
        self.last_meds = dict(self.NO_MEDS)

    @property
    def min_stop_step(self) -> int:
        return first_eligible_eval(self.plateau_from, self.test_freq) + self.test_freq * (self.patience - 1)

    def dynamics_flags(self, window_metrics: list[dict]) -> list[str]:
        """Update-instability flags only (KL budget v2 minus its reference-KL stop lines, 2026-09-12).
        Levels use the recent-8 median (last 8 rows of the fed window). actor/kl_loss is the k3
        (low_var_kl) estimator vs the FROZEN SFT reference (drift) and is REPORTED (medians in every
        eval record, a latched kl_warn event at >= kl_warn) but never flags: no KL_HARD level, no
        kl_jump rule. actor/ppo_kl is the old->new update KL; both rank-0 samples with ~2% pad-row
        weight (HANDOFF_GIGPO_8B.md). Flags: a non-finite value of any of the three metrics anywhere
        in the window, recent-8 median entropy < entropy_min, recent-8 median ppo_kl >= ppo_kl_hard
        or pg_clipfrac >= clipfrac_hard."""
        self.last_meds = dict(self.NO_MEDS)
        if len(window_metrics) < self.min_window:
            return []
        flags: list[str] = []

        def add(flag):
            if flag not in flags:
                flags.append(flag)

        for key, flag in (("actor/kl_loss", "kl"), ("actor/ppo_kl", "update"), ("actor/entropy_loss", "entropy")):
            if any(r.get(key) is not None and not math.isfinite(float(r[key])) for r in window_metrics):
                add(flag)                              # non-finite anywhere in the window: immediate
        recent = window_metrics[-8:]
        ref, ppo = med(recent, "actor/kl_loss"), med(recent, "actor/ppo_kl")
        clip, ent = med(recent, "actor/pg_clipfrac"), med(recent, "actor/entropy_loss")
        self.last_meds = {"ref_kl_med": ref, "ppo_kl_med": ppo, "clipfrac_med": clip, "ent_med": ent}
        last_step = int(window_metrics[-1].get("step", 0))
        fin = lambda x: x is not None and math.isfinite(x)
        # ref-KL: reported, never a flag (2026-09-12). The 2026-08-31 KL_HARD level and the kl_jump
        # (base + delta + corroborator) rule were removed: see the module docstring.
        if fin(ent) and ent < self.entropy_min:
            add("entropy")
        if fin(ppo) and ppo >= self.ppo_kl_hard:
            add("update")
        if fin(clip) and clip >= self.clipfrac_hard:
            add("update")
        if fin(ref):                                   # warn band: latched event, never a flag
            if ref >= self.kl_warn:
                if not self.warn_latched:
                    self.warn_latched, self.warn_latch_step = True, last_step
                    self.warnings.append({"kind": "kl_warn", "step": last_step, **self.last_meds})
            elif ref < 0.9 * self.kl_warn:             # hysteresis: re-arms only well below the band
                self.warn_latched, self.warn_latch_step = False, None
        return flags

    def _apply(self, step: int, value: float, halfwidth: float, promoted: bool = False, flagged: bool = False) -> bool:
        improved = (not flagged) and math.isfinite(value) and (promoted or self.best_value is None or value > self.best_value + self.best_halfwidth)
        if improved:
            self.best_step, self.best_value, self.best_halfwidth = step, value, halfwidth
            self.streak = 0
        elif step > self.plateau_from:
            self.streak += 1
        return improved

    def value_of(self, summary: dict) -> tuple[float, float]:
        """(value, CI half-width) of a val summary under the selected metric. A summary without the
        metric's key is a hard error: silently falling back to terminal_mean is how the seed-3 run
        promoted a -1.09-return policy."""
        v = summary.get(self.value_key)
        if v is None:
            raise KeyError(f"val summary lacks {self.value_key!r} (selection metric {self.metric!r}); keys: {sorted(summary)}")
        return float(v), Z95 * float(summary.get(self.se_key) or 0.0)

    def observe_eval(self, step: int, summary: dict, window_metrics: list[dict], generation: int = 0) -> dict:
        value, halfwidth = self.value_of(summary)
        flags = [] if step == 0 else self.dynamics_flags(window_metrics)
        meds = dict(self.NO_MEDS) if step == 0 else dict(self.last_meds)
        if not (math.isfinite(value) and math.isfinite(halfwidth)):
            flags.append("nan")                       # never a best, always a collapse
        if step > 0:
            if float(summary.get("forfeit") or 0.0) > self.forfeit_max:
                flags.append("forfeit")
            if float(summary.get("over_abstain") or 0.0) > self.abstain_max:
                flags.append("abstain")
        ws = summary.get("workup_share")
        ws = float(ws) if ws is not None else None
        if ws is not None and math.isfinite(ws):
            if self.workup_share_base is None:
                # the baseline is the SFT policy's own share: the step-0 eval (VAL_BEFORE_TRAIN) or, failing
                # that, the first eval seen. A baseline eval is never judged against itself.
                self.workup_share_base = ws
            elif step > 0:
                base = self.workup_share_base
                if ws < base * self.workup_share_collapse_rel or ws < self.workup_share_abs_min:
                    flags.append("workup_share")
                    self.workup_low_streak += 1
                elif ws < base * self.workup_share_warn_rel:
                    self.workup_low_streak += 1
                    if self.workup_low_streak >= self.workup_share_patience and not self.workup_warn_latched:
                        self.workup_warn_latched = True
                        self.warnings.append({"kind": "workup_share_warn", "step": step, "workup_share": ws,
                                              "workup_share_base": base, "streak": self.workup_low_streak,
                                              "threshold": round(base * self.workup_share_warn_rel, 4)})
                else:
                    self.workup_low_streak = 0
                    if ws >= base * self.workup_share_warn_rel:
                        self.workup_warn_latched = False       # re-arms once the share is back in band
        improved = self._apply(step, value, halfwidth, flagged=bool(flags))   # a collapsed eval never promotes
        if step >= self.max_steps:
            action = "cap"
        elif flags:
            self.collapses += 1
            action = "stop" if self.collapses > self.max_collapses else "collapse"
        elif self.streak >= self.patience and step >= self.min_stop_step:
            action = "confirm"
        else:
            action = "continue"
        rec = {"step": step, "generation": generation, "value": value, "halfwidth": halfwidth, "metric": self.metric,
               "terminal": summary.get("terminal_mean"), "composite": summary.get("composite"),
               "invalid_turn_eps": summary.get("invalid_turn_eps"), "improved": improved,
               "promoted": False, "flagged": bool(flags), "best_step": self.best_step, "best_value": self.best_value,
               "min_delta": self.best_halfwidth, "streak": self.streak, "flags": flags, "collapses": self.collapses,
               "action": action, "dx_hit": summary.get("dx_hit"), "over_abstain": summary.get("over_abstain"),
               "ook_recall": summary.get("ook_recall"), "mm_recall": summary.get("mm_recall"),
               "forfeit": summary.get("forfeit"), "exposed": summary.get("corrupt_exposed"),
               "workup_share": ws, "workup_share_base": self.workup_share_base,
               "workup_low_streak": self.workup_low_streak, **meds}
        self.history.append(rec)
        return rec

    def mid_window_collapse(self, window_metrics: list[dict]) -> list[str]:
        flags = self.dynamics_flags(window_metrics)
        if flags:
            self.collapses += 1
        return flags

    def confirm(self, best_b: float, current_b: float, current_step: int, current_value: float, current_halfwidth: float) -> str:
        if current_b > best_b:
            self.best_step, self.best_value, self.best_halfwidth = current_step, current_value, current_halfwidth
            self.streak = 0
            for h in self.history:
                if h["step"] == current_step:
                    h["promoted"] = True
            return "continue"
        return "stop"

    def rewind(self, to_step: int) -> None:
        if self.warn_latch_step is not None and self.warn_latch_step > to_step:
            self.warn_latched, self.warn_latch_step = False, None
        # the workup-share streak/latch belong to the discarded evals; the baseline (step 0) survives
        self.workup_low_streak, self.workup_warn_latched = 0, False
        kept = [h for h in self.history if h["step"] <= to_step]
        self.history, self.best_step, self.best_value, self.best_halfwidth, self.streak = [], None, None, 0.0, 0
        for h in kept:
            self._apply(h["step"], h["value"], h["halfwidth"], promoted=bool(h.get("promoted")), flagged=bool(h.get("flagged")))
            self.history.append(dict(h, best_step=self.best_step, best_value=self.best_value, streak=self.streak))


# ---------------------------------------------------------------------------------------------
def group_alive(pgid: int) -> bool:
    """True while a NON-zombie process still belongs to `pgid`. killpg(pgid, 0) alone is not enough: the
    launcher wrapper is our own child, and once it exits it stays a zombie in its group until we reap it,
    so killpg keeps succeeding forever (found by the box budget gate: Trainer.stop stalled on a
    defunct bash)."""
    try:
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            try:
                with open(f"/proc/{entry}/stat", encoding="utf-8", errors="replace") as fh:
                    stat = fh.read()
            except OSError:
                continue
            fields = stat.rsplit(")", 1)[-1].split()   # state ppid pgrp ...
            if len(fields) >= 3 and fields[0] != "Z" and int(fields[2]) == pgid:
                return True
        return False
    except OSError:                                   # no /proc: fall back to the signal probe
        try:
            os.killpg(pgid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True


class Trainer:
    """One launch of the wrapper; stop = SIGTERM to the trainer's own session + the wrapper's, then
    wait until BOTH groups are gone (SIGKILL on timeout)."""

    def __init__(self, launcher: str, run_dir: Path, env: dict):
        self.launcher, self.run_dir, self.env = launcher, run_dir, env
        self.proc = None

    def start(self, resume_from: str | None, generation: int, lr: float, fresh: bool = False) -> None:
        env = dict(os.environ)
        env.update(self.env)
        env.update({"RUN_DIR": str(self.run_dir), "RUN_GENERATION": str(generation), "LR": repr(lr),
                    "ALLOW_USED_RUN_DIR": "1", "SUPERVISED": "0"})
        env.pop("RESUME_FROM", None)
        if resume_from:
            env["RESUME_FROM"] = resume_from
            env["VAL_BEFORE_TRAIN"] = "False"
        elif fresh:
            env["RESUME_MODE"] = "disable"
            env["VAL_BEFORE_TRAIN"] = "False"
        pg = self.run_dir / "trainer.pgid"
        if pg.exists():
            pg.unlink()
        log = open(self.run_dir / "supervisor_trainer.log", "ab")
        self.proc = subprocess.Popen(["bash", self.launcher], env=env, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _groups(self) -> list[int]:
        out = []
        pg = self.run_dir / "trainer.pgid"
        if pg.exists():
            try:
                out.append(int(pg.read_text().strip()))
            except ValueError:
                pass
        if self.proc is not None:
            try:
                out.append(os.getpgid(self.proc.pid))
            except ProcessLookupError:
                pass
        return out

    def stop(self, timeout: int = 900) -> int:
        if self.proc is None:
            return 0
        groups = self._groups()
        for g in groups:
            try:
                os.killpg(g, signal.SIGTERM)
            except ProcessLookupError:
                pass
        t0 = time.time()
        while any(group_alive(g) for g in groups) and time.time() - t0 < timeout:
            self.proc.poll()                          # reap the wrapper as soon as it exits
            time.sleep(5)
        if any(group_alive(g) for g in groups):
            for g in groups:
                try:
                    os.killpg(g, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            t1 = time.time()
            while any(group_alive(g) for g in groups) and time.time() - t1 < 120:
                self.proc.poll()
                time.sleep(5)
        if any(group_alive(g) for g in groups):
            raise RuntimeError(f"trainer process group(s) {groups} survived SIGKILL; refusing to launch anything else")
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            pass
        return self.proc.returncode if self.proc.returncode is not None else -9


def wait_for(pred, timeout: int, poll: int) -> bool:
    t0 = time.time()
    while not pred():
        if time.time() - t0 > timeout:
            return False
        time.sleep(poll)
    return True


def prune_beyond(run_dir: Path, step: int) -> list[int]:
    """After a rollback to `step`: remove fp32 saves and retained merges of the discarded segment
    (steps > step), rewrite the tracker so readiness checks cannot see stale weights."""
    removed = set()
    for base in (run_dir / "ckpt", run_dir / "retained"):
        for d in base.glob("global_step_*") if base.exists() else []:
            try:
                s = int(d.name.split("_")[-1])
            except ValueError:
                continue
            if s > step:
                shutil.rmtree(d, ignore_errors=True)
                removed.add(s)
    tracker = run_dir / "ckpt" / "latest_checkpointed_iteration.txt"
    if step > 0:
        atomic_write(tracker, str(step))
    elif tracker.exists():
        tracker.unlink()
    idx = run_dir / "retained" / "retained.json"
    if idx.exists():
        d = json.loads(idx.read_text(encoding="utf-8"))
        for key in ("steps", "val", "signatures", "pruned"):
            d[key] = {k: v for k, v in d.get(key, {}).items() if int(k) <= step}
        d["kept"] = [k for k in d.get("kept", []) if int(k) <= step]
        atomic_write(idx, json.dumps(d, indent=1))
    return sorted(removed)


def prune_fp32(run_dir: Path, keep_last: int, protect: set[int]) -> list[int]:
    ckpt = run_dir / "ckpt"
    steps = rc.saved_steps(ckpt) if ckpt.exists() else []
    keep = set(sorted(steps)[-keep_last:]) | {s for s in protect if s in steps}
    removed = []
    for s in steps:
        if s not in keep:
            shutil.rmtree(ckpt / f"global_step_{s}", ignore_errors=True)
            removed.append(s)
    return removed


def weights_available(run_dir: Path, step: int, sft_ckpt: str) -> str | None:
    if step == 0:
        return sft_ckpt or None
    ret = run_dir / "retained" / f"global_step_{step}"
    if (ret / "config.json").exists():
        return str(ret)
    if (run_dir / "ckpt" / f"global_step_{step}" / "actor").exists():
        return str(run_dir / "ckpt" / f"global_step_{step}")
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--launcher", type=str, required=True)
    ap.add_argument("--eval-script", type=str, default=str(Path(__file__).resolve().parent / "eval_candidate.sh"))
    ap.add_argument("--val-pool", type=Path, required=True)
    ap.add_argument("--val-pool-b", type=Path, required=True)
    ap.add_argument("--sft-ckpt", type=str, default=os.environ.get("SFT_CKPT", ""))
    ap.add_argument("--test-freq", type=int, default=32)
    ap.add_argument("--plateau-from", type=int, default=152)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=256)
    ap.add_argument("--max-keep", type=int, default=2)
    ap.add_argument("--metric", choices=sorted(METRICS), default="composite",
                    help="val field that ranks checkpoints (best / plateau / confirm / retention): composite = terminal + per-turn penalties (default); terminal = pre-v5 terminal-only")
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--kl-warn", type=float, default=0.20, help="recent-8 median ref-KL >= this -> latched kl_warn EVENT (informational; never a flag)")
    # 2026-09-12 (Amber: "we should not have ref_KL stop lines"): the reference-KL hard level and the kl_jump rule
    # are gone. The old flags are still ACCEPTED so a launcher that predates this change starts, but they do nothing.
    for _dead in ("--kl-hard", "--kl-max", "--kl-jump-base", "--kl-jump-delta", "--ppo-kl-max", "--clipfrac-max", "--entropy-drop"):
        ap.add_argument(_dead, type=float, default=None, dest="dead_" + _dead.strip("-").replace("-", "_"),
                        help=argparse.SUPPRESS)
    ap.add_argument("--ppo-kl-hard", type=float, default=0.05, help="standalone update-instability backstop")
    ap.add_argument("--clipfrac-hard", type=float, default=0.30, help="standalone update-instability backstop")
    ap.add_argument("--max-collapses", type=int, default=0, help="0 (default): first flag is terminal; >=1 enables the legacy rollback+LR*0.5 ladder")
    ap.add_argument("--entropy-min", type=float, default=0.3)
    ap.add_argument("--forfeit-max", type=float, default=0.5)
    ap.add_argument("--abstain-max", type=float, default=0.5)
    ap.add_argument("--workup-share-warn-rel", type=float, default=0.85,
                    help="val-A workup share below step-0 baseline x this for --workup-share-patience evals -> workup_share_warn event")
    ap.add_argument("--workup-share-collapse-rel", type=float, default=0.70,
                    help="val-A workup share below step-0 baseline x this -> collapse flag (default 0.70)")
    ap.add_argument("--workup-share-abs-min", type=float, default=0.50,
                    help="val-A workup share below this absolute floor -> collapse flag regardless of baseline (default 0.50)")
    ap.add_argument("--workup-share-patience", type=int, default=2)
    ap.add_argument("--box-usd-per-h", type=float, required=True)
    ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--min-window", type=int, default=0, help="metrics rows needed before the KL/entropy medians count (0 = min(8, test_freq))")
    ap.add_argument("--poll", type=int, default=60)
    ap.add_argument("--ckpt-wait", type=int, default=3600)
    ap.add_argument("--eval-timeout", type=int, default=3 * 3600, help="seconds a val-B launch may take")
    ap.add_argument("--dry-run", action="store_true", help="evaluate the rule on existing files; never launch/stop; writes supervisor.dryrun.json only")
    a = ap.parse_args()
    if not (math.isfinite(a.box_usd_per_h) and math.isfinite(a.max_usd) and a.box_usd_per_h > 0 and a.max_usd > 0):
        print("FATAL --box-usd-per-h and --max-usd must be positive numbers (the $ cap is part of the rule)")
        return 2

    if a.max_keep < 2:
        print("FATAL --max-keep must be >= 2 (a rollback needs the previous fp32 save)")
        return 2
    a.run_dir.mkdir(parents=True, exist_ok=True)
    expected, expected_b = rc.pool_keys(a.val_pool), rc.pool_keys(a.val_pool_b)
    min_window = a.min_window if a.min_window > 0 else min(8, a.test_freq)   # a cadence shorter than 8 steps would otherwise never arm the KL/entropy guards (box collapse gate)
    dead = {k: v for k, v in vars(a).items() if k.startswith("dead_") and v is not None}
    if dead:
        print(f"WARN: ignored (no reference-KL stop lines since 2026-09-12): {dead}", flush=True)
    rule = Rule(a.test_freq, a.plateau_from, a.patience, a.max_steps, a.entropy_min, a.forfeit_max, a.abstain_max,
                max_collapses=a.max_collapses, min_window=min_window, kl_warn=a.kl_warn,
                workup_share_warn_rel=a.workup_share_warn_rel, workup_share_collapse_rel=a.workup_share_collapse_rel,
                workup_share_abs_min=a.workup_share_abs_min, workup_share_patience=a.workup_share_patience,
                ppo_kl_hard=a.ppo_kl_hard, clipfrac_hard=a.clipfrac_hard, metric=a.metric)
    env = {"TEST_FREQ": str(a.test_freq), "SAVE_FREQ": str(a.test_freq), "VAL_POOL": str(a.val_pool),
           "VAL_POOL_B": str(a.val_pool_b), "TOTAL_STEPS": str(a.max_steps), "SFT_CKPT": a.sft_ckpt,
           "MAX_KEEP": str(a.max_keep), "METRIC": a.metric}   # METRIC: run_rl.sh forwards it to retain_checkpoints
    trainer = Trainer(a.launcher, a.run_dir, env)
    lineage_path = a.run_dir / "lineage.json"
    state = {"generation": 0, "lr": a.lr, "lineage": [{"from_step": 0, "generation": 0}], "events": [],
             "metrics_offset": 0, "collapse_checked_until": 0}
    if a.dry_run and lineage_path.exists():
        state["lineage"] = json.loads(lineage_path.read_text(encoding="utf-8")).get("lineage", state["lineage"])
        state["generation"] = max(int(e["generation"]) for e in state["lineage"])
    seen: set[tuple[int, int]] = set()
    last_eval_step = 0
    t_start = time.time()
    state_file = a.run_dir / ("supervisor.dryrun.json" if a.dry_run else "supervisor.json")

    def elapsed_usd() -> float:
        return (time.time() - t_start) / 3600 * a.box_usd_per_h

    def over_budget() -> bool:
        return elapsed_usd() >= a.max_usd

    def dump(status, extra=None):
        d = {"rule": {"test_freq": a.test_freq, "plateau_from": a.plateau_from, "patience": a.patience,
                      "first_eligible_eval": first_eligible_eval(a.plateau_from, a.test_freq),
                      "min_stop_step": rule.min_stop_step, "max_steps": a.max_steps, "max_keep": a.max_keep,
                      "kl_warn": a.kl_warn, "ref_kl_stop_lines": "none (2026-09-12: KL_HARD level and kl_jump rule deleted; kl_warn is an event)",
                      "ppo_kl_hard": a.ppo_kl_hard, "clipfrac_hard": a.clipfrac_hard,
                      "max_collapses": a.max_collapses, "entropy_min": a.entropy_min, "forfeit_max": a.forfeit_max,
                      "abstain_max": a.abstain_max, "max_usd": a.max_usd, "box_usd_per_h": a.box_usd_per_h,
                      "workup_share_warn_rel": a.workup_share_warn_rel, "workup_share_collapse_rel": a.workup_share_collapse_rel,
                      "workup_share_abs_min": a.workup_share_abs_min, "workup_share_patience": a.workup_share_patience,
                      "workup_share_base": rule.workup_share_base,
                      "ref_kl_metric": "actor/kl_loss = k3 (low_var_kl) KL(policy||frozen SFT ref), token mean; rank-0 sample; pad-duplicate rows carry ~2% weight; coef 0.01 applied in loss, metric raw",
                      "update_kl_metric": "actor/ppo_kl = old->new update KL (masked mean); rank-0 sample",
                      "metric": a.metric,
                      "metric_note": f"val-A {rule.value_key} (metric={a.metric}); new best needs > best + 1.96 x cluster SE of the best; flagged evals never promote"},
             "best_step": rule.best_step, "best_value": rule.best_value, "min_delta": rule.best_halfwidth,
             "generation": state["generation"], "lr": state["lr"], "lineage": state["lineage"],
             "elapsed_h": round((time.time() - t_start) / 3600, 3), "spent_usd": round(elapsed_usd(), 2),
             "history": rule.history, "events": state["events"], "collapses": rule.collapses, "status": status,
             "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        if extra:
            d.update(extra)
        atomic_write(state_file, json.dumps(d, indent=1))
        if not a.dry_run:
            atomic_write(lineage_path, json.dumps({"lineage": state["lineage"]}, indent=1))

    def event(kind, **kw):
        state["events"].append({"kind": kind, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **kw})

    def finish(reason, final_step) -> int:
        path, err, note = None, None, None
        if final_step is None:
            # a stop before any accepted evaluation (a $ cap tripped during the first segment, a
            # step-0 abort): nothing beat the SFT policy, so the SFT policy IS the final -- explicit,
            # not an error (box budget gate WI-F4 d3 expects final.json + exit 0)
            final_step, note = 0, "no completed evaluation: the SFT policy is the final"
            event("no_eval_completed", reason=reason)
        if final_step == 0:
            path = a.sft_ckpt or None
            if path is None:
                err = "no SFT checkpoint path (--sft-ckpt) for the step-0 final"
        elif not a.dry_run:
            ret = a.run_dir / "retained" / f"global_step_{final_step}"
            if not (ret / "config.json").exists() and (a.run_dir / "ckpt" / f"global_step_{final_step}" / "actor").exists():
                try:
                    rc.merge(a.run_dir, final_step, ret, a.sft_ckpt)
                except Exception as e:                        # noqa: BLE001
                    err = f"final merge failed: {e}"
            path = str(ret) if (ret / "config.json").exists() else None
            if path is None:
                err = err or f"no weights for the best step {final_step} (retained/ and ckpt/ both missing)"
        d = {"final_step": final_step, "final_path": path, "reason": reason, "error": err, "note": note, "best_value": rule.best_value,
             "lineage": state["lineage"], "events": state["events"], "spent_usd": round(elapsed_usd(), 2)}
        atomic_write(a.run_dir / ("final.dryrun.json" if a.dry_run else "final.json"), json.dumps(d, indent=1))
        dump("stopped" if err is None else "stopped_with_error", {"final_step": final_step, "final_path": path, "reason": reason, "error": err})
        state["exit_code"] = 0 if err is None else 3
        return state["exit_code"]

    def relaunch(resume_from: str | None, from_step: int, lr: float, fresh: bool = False) -> bool:
        if over_budget():
            finish("max_usd", rule.best_step)
            return False
        state["generation"] += 1
        state["lr"] = lr
        state["lineage"].append({"from_step": from_step, "generation": state["generation"]})
        state["metrics_offset"] = len(read_metrics(a.run_dir / "ckpt" / "metrics.jsonl"))
        state["collapse_checked_until"] = from_step
        prune_fp32(a.run_dir, a.max_keep, protect={from_step, rule.best_step or -1})
        dump("relaunching")
        if not a.dry_run:
            trainer.start(resume_from, state["generation"], lr, fresh=fresh)
        event("relaunch", generation=state["generation"], from_step=from_step, lr=lr, resume_from=resume_from)
        dump("running")
        return True

    def segment_metrics() -> list[dict]:
        return read_metrics(a.run_dir / "ckpt" / "metrics.jsonl")[state["metrics_offset"]:]

    def confirm_val(step: int, generation: int) -> dict:
        """Held-out (val-B) evaluation of a step's weights (keyed by generation); waits for the
        weights of THIS generation; an interrupted / failed evaluation is rerun once from scratch;
        the $ cap is checked before each launch."""
        have = lambda: step == 0 or (rc.latest_saved(a.run_dir / "ckpt") >= step and weights_available(a.run_dir, step, a.sft_ckpt))
        if not wait_for(have, a.ckpt_wait, min(a.poll, 30)):
            raise RuntimeError(f"no weights for step {step} after {a.ckpt_wait}s")
        out_dir = a.run_dir / "valB" / f"global_step_{step}_g{generation}"
        rec = out_dir / "episodes" / "trajectories_val.jsonl"
        done = rc.val_scores(rec, expected_b) if rec.exists() else {}
        attempts = 0
        while not done and attempts < 2:
            if over_budget():
                raise BudgetExceeded()
            if out_dir.exists():
                shutil.rmtree(out_dir, ignore_errors=True)
            attempts += 1
            try:
                eval_env = dict(os.environ)                # layered: launcher knobs, then the evaluator's own
                eval_env.update(env)                       # (dict(os.environ, **env, VAL_POOL_B=...) raised
                eval_env.update({"VAL_POOL_B": "", "CONFIRM_POOL": str(a.val_pool_b), "RUN_GENERATION": str(generation)})   # "multiple values" -- box gate)
                subprocess.run(["bash", a.eval_script, str(a.run_dir), str(step), str(generation)],
                               env=eval_env, check=True, timeout=a.eval_timeout, start_new_session=True)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
                event("confirm_attempt_failed", step=step, generation=generation, attempt=attempts, error=str(e)[:200])
                continue
            done = rc.val_scores(rec, expected_b) if rec.exists() else {}
        if not done:
            raise RuntimeError(f"val-B for step {step} g{generation} failed twice")
        return done[max(done)]

    def collapse_diag(collapsed_step: int | None) -> tuple[int, dict | None, str | None]:
        """val-B diagnostic of the flagged step (or the latest save): (diag_step, result, skipped_reason).
        The trainer must already be stopped -- the evaluator needs the GPUs."""
        saved = rc.saved_steps(a.run_dir / "ckpt")
        diag_step = collapsed_step if collapsed_step is not None else (max(saved) if saved else 0)
        if not diag_step:
            return 0, None, "no_checkpoint"
        if a.dry_run:
            return diag_step, None, "dry_run"
        if over_budget():
            return diag_step, None, "over_budget"
        try:
            return diag_step, confirm_val(diag_step, state["generation"]), None
        except Exception as e:                            # noqa: BLE001
            return diag_step, {"error": str(e)}, None

    def rollback(collapsed_step: int | None, flags: list[str], at_step: int) -> bool:
        nonlocal last_eval_step
        trainer.stop()
        diag_step, diag, diag_skipped = collapse_diag(collapsed_step)
        terminal = rule.collapses > rule.max_collapses
        saved = rc.saved_steps(a.run_dir / "ckpt")
        latest = max(saved) if saved else 0
        if collapsed_step is None:
            target = latest if latest < at_step else max([s for s in saved if s < at_step] or [0])
        else:
            target = max([s for s in saved if s < collapsed_step] or [0])
        event("collapse", flags=flags, at_step=at_step, collapsed_eval_step=collapsed_step, diag_step=diag_step,
              diag_valB=(diag or {}).get(rule.value_key, diag), diag_skipped_reason=diag_skipped,
              terminal=terminal, rollback_to=(None if terminal else target),
              lr=(state["lr"] if terminal else state["lr"] * 0.5))
        if terminal:
            finish("collapse: " + ",".join(flags), rule.best_step)
            return False
        removed = prune_beyond(a.run_dir, target)
        event("pruned_beyond", step=target, removed=removed)
        rule.rewind(target)
        for key in [k for k in seen if k[0] > target]:
            seen.discard(key)
        last_eval_step = target
        if target == 0:
            return relaunch(None, 0, state["lr"] * 0.5, fresh=True)
        return relaunch(str(a.run_dir / "ckpt" / f"global_step_{target}"), target, state["lr"] * 0.5)

    def stop_after_save(step: int) -> bool:
        """Stop the trainer once the save of `step` is complete (never strand an unsaved best).
        Nothing to wait for when `step` is 0 (the SFT policy has no save) or the save is already on
        disk -- found by the box budget gate (WI-F4 d3): latest_saved() is -1 before the first save,
        so a step-0 budget stop waited the whole ckpt_wait for a save that never comes."""
        ok = True
        if step > 0 and rc.latest_saved(a.run_dir / "ckpt") < step:
            ok = wait_for(lambda: rc.latest_saved(a.run_dir / "ckpt") >= step, a.ckpt_wait, min(a.poll, 30))
        trainer.stop()
        return ok

    def drain_warnings() -> None:
        for w in rule.warnings:
            event(w.pop("kind"), **w)
        rule.warnings.clear()

    def handle_eval(step: int, s: dict, generation: int) -> str:
        nonlocal last_eval_step
        window = [r for r in segment_metrics() if last_eval_step < int(r["step"]) <= step]   # 31 rows at cadence 32: the eval step's own row lands after the val
        rec = rule.observe_eval(step, s, window, generation)
        drain_warnings()
        last_eval_step = max(last_eval_step, step)
        state["collapse_checked_until"] = max(state["collapse_checked_until"], step - 1)   # step's own row lands after the val
        print(f"[supervisor] step {step} g{generation} val={rec['value']:+.4f}±{rec['halfwidth']:.4f} "
              f"best={rec['best_value']:+.4f}@{rec['best_step']} streak={rec['streak']} flags={rec['flags']} -> {rec['action']}", flush=True)
        dump("running")
        if rec["action"] == "continue":
            return "continue"
        if a.dry_run:
            event("dry-run", action=rec["action"], step=step)
            return "continue"
        if not stop_after_save(step):
            finish(f"checkpoint for step {step} not complete", rule.best_step)
            return "stopped"
        if rec["action"] == "cap":
            finish("cap", rule.best_step)
            return "stopped"
        if rec["action"] == "stop":
            # a flagged eval past max_collapses: terminal, but still diagnose (the trainer is
            # already stopped by stop_after_save, and step's weights are on disk)
            diag_step, diag, diag_skipped = collapse_diag(step)
            event("collapse", flags=rec["flags"], at_step=step, collapsed_eval_step=step,
                  diag_step=diag_step, diag_valB=(diag or {}).get(rule.value_key, diag),
                  diag_skipped_reason=diag_skipped, terminal=True, rollback_to=None, lr=state["lr"])
            finish("collapse: " + ",".join(rec["flags"]), rule.best_step)
            return "stopped"
        if rec["action"] == "collapse":
            return "continue" if rollback(step, rec["flags"], step) else "stopped"
        try:                                              # confirm
            best_b = confirm_val(rule.best_step, generation)
            cur_b = confirm_val(step, generation)
        except BudgetExceeded:
            finish("max_usd", rule.best_step)
            return "stopped"
        except Exception as e:                            # noqa: BLE001
            event("confirm_failed", step=step, error=str(e))
            finish("confirmation failed", rule.best_step)
            return "stopped"
        best_v, cur_v = rule.value_of(best_b)[0], rule.value_of(cur_b)[0]
        verdict = rule.confirm(best_v, cur_v, step, rec["value"], rec["halfwidth"])
        event("confirm", best_step=rec["best_step"], best_valB=best_v, current_step=step,
              current_valB=cur_v, metric=rule.metric, best_valB_terminal=best_b.get("terminal_mean"),
              current_valB_terminal=cur_b.get("terminal_mean"), verdict=verdict)
        if verdict == "stop":
            finish("plateau confirmed", rule.best_step)
            return "stopped"
        return "continue" if relaunch(str(a.run_dir / "ckpt" / f"global_step_{step}"), step, state["lr"]) else "stopped"

    def drain() -> str:
        for step, s in sorted(rc.val_scores(a.run_dir / "episodes" / "trajectories_val.jsonl", expected).items()):
            gen = int(s.get("generation", 0))
            if gen != val_generation(state["lineage"], step):
                continue                                  # a rolled-back segment's validation: never replayed
            key = (step, gen)
            if key in seen:
                continue
            seen.add(key)
            if handle_eval(step, s, gen) == "stopped":
                return "stopped"
        return "continue"

    state["exit_code"] = 0
    dump("started")
    if not a.dry_run:
        trainer.start(None, 0, a.lr)
    try:
      while True:
        if drain() == "stopped":
            return state["exit_code"]
        recent = [r for r in segment_metrics() if int(r["step"]) > state["collapse_checked_until"]]
        if recent and not a.dry_run:
            flags = rule.mid_window_collapse(recent)
            drain_warnings()
            if flags:
                if not rollback(None, flags, int(recent[-1]["step"])):
                    return state["exit_code"]
                continue
        if not a.dry_run:
            prune_fp32(a.run_dir, a.max_keep, protect={s for s in (rule.best_step, state["lineage"][-1]["from_step"]) if s})   # run-wide fp32 bound
        if not a.dry_run and over_budget():
            stop_after_save(last_eval_step)
            return finish("max_usd", rule.best_step)
        if not a.dry_run and not trainer.alive():
            time.sleep(a.poll)
            if drain() == "stopped":
                return state["exit_code"]
            if trainer.alive():
                continue
            rc_ = trainer.proc.returncode if trainer.proc else 0
            code = finish("trainer exited" if rc_ == 0 else f"trainer failed (rc {rc_})", rule.best_step)
            return code if rc_ == 0 else (code or 1)
        if a.dry_run:
            dump("dry-run:done")
            return 0
        time.sleep(a.poll)
    except Exception as e:                            # noqa: BLE001  -- the supervisor never leaves an uncapped trainer behind
        event("supervisor_error", error=str(e)[:500])
        try:
            trainer.stop()
        except Exception as e2:                       # noqa: BLE001
            event("teardown_error", error=str(e2)[:500])
        finish(f"supervisor error: {e}", rule.best_step)
        return 4


if __name__ == "__main__":
    sys.exit(main())
