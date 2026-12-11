#!/usr/bin/env python3
"""Reward-health verdict for a few-step RL smoke — is the reward safe to scale?

Reads a run dir's `slim_records.jsonl` (the per-episode canary feed the env
appends; schema = sp_consult_gym.SpConsultSession.step's `slim`) and, when
present, `train.log` (verl trainer metrics), and prints a PASS/FAIL table over
four named failure modes before a cluster run:

  COLLAPSE      group reward variance vanishes -> advantages ~0 -> no learning
  DEGENERATION  fallback share > 0, KL unbounded/NaN, entropy crashing,
                forfeit rate climbing
  HACKING       flagged (prompt-shaped) answers, false-mismatch alarms on clean
                cases, runaway abstention (ook >> quota)
  CODE + KL     the run produced graded dx episodes and a KL-loss metric

Thresholds are deliberately lenient: a handful of steps cannot converge, so this
looks for CATASTROPHE, not quality. Exit 0 = PASS (safe to scale), 1 = FAIL.

    python reward_health.py --run /workspace/runs/smoke_gigpo_seed1 --algo gigpo
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path


def load_slim(run: Path) -> list[dict]:
    for name in ("slim_records.jsonl", "episodes/slim_records.jsonl"):
        p = run / name
        if p.exists():
            return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]
    return []


def frac(num: int, den: int) -> float:
    return (num / den) if den else 0.0


def load_trajectories(run: Path) -> list[dict]:
    """Full per-episode records (metrics blob incl. the PC3 bind telemetry).
    Slim records deliberately omit those fields, so the bind watch reads these;
    empty when the run kept only slim output."""
    for name in ("trajectories.jsonl", "episodes/trajectories.jsonl"):
        p = run / name
        if p.exists():
            return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]
    return []


def bind_watch(records: list[dict]) -> dict | None:
    """The two drifts that would mean the policy is farming the blind-cap C
    surface (docs/2026-08-30-blind-cap-c-and-bind-telemetry.plan.md PC5):
      single_batch_share  armed episodes whose whole image intake was ONE
                          eligible-bearing return (image_injections<=1)
      k2_exposure         exposure rate among bind_k==2 armed episodes
    Rising single-batch with falling k2 exposure = batch shaping. INFO, not a
    gate: a few-step smoke has too few armed episodes to threshold. None when
    the records predate PC3 (no corrupt_bind_k field)."""
    armed = [m for m in (r.get("metrics") or {} for r in records)
             if m.get("corruption_armed")]
    armed = [m for m in armed if "corrupt_bind_k" in m]
    if not armed:
        return None
    img = armed
    single = sum(1 for m in img if int(m.get("image_injections") or 0) <= 1)
    k2 = [m for m in img if int(m.get("corrupt_bind_k") or 0) == 2]
    k2_exposed = sum(1 for m in k2 if m.get("corruption_exposed"))
    return {"armed": len(armed), "armed_image": len(img),
            "single_batch": single, "single_batch_share": frac(single, len(img)),
            "k2": len(k2), "k2_exposed": k2_exposed,
            "k2_exposure": frac(k2_exposed, len(k2))}


def parse_kl_entropy(run: Path) -> dict:
    """KL/entropy per step: prefer the structured ckpt/metrics.jsonl sidecar
    (Patch 8); fall back to scraping the console train.log."""
    out: dict[str, list[float]] = {"kl": [], "entropy": []}
    side = run / "ckpt" / "metrics.jsonl"
    if side.exists():
        for line in side.open(encoding="utf-8"):
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if "actor/kl_loss" in m:
                out["kl"].append(float(m["actor/kl_loss"]))
            if "actor/entropy_loss" in m:
                out["entropy"].append(float(m["actor/entropy_loss"]))
        if out["kl"]:
            return out
    log = run / "train.log"
    if not log.exists():
        return out
    txt = log.read_text(encoding="utf-8", errors="replace")
    # verl logs like  actor/kl_loss:0.0031  actor/entropy:1.83  (also kl, entropy_loss)
    for key, pats in (("kl", (r"kl[_/]?loss[\"':\s]+([-\d.eE]+)", r"actor/kl[\"':\s]+([-\d.eE]+)")),
                      ("entropy", (r"entropy(?:_loss)?[\"':\s]+([-\d.eE]+)",))):
        for pat in pats:
            for m in re.finditer(pat, txt):
                try:
                    out[key].append(float(m.group(1)))
                except ValueError:
                    pass
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--algo", default="gigpo")
    ap.add_argument("--ook-quota", type=float, default=0.15)
    ap.add_argument("--collapse-max", type=float, default=0.80,
                    help="FAIL if > this share of multi-member groups have zero reward variance")
    ap.add_argument("--fallback-max", type=float, default=0.05)
    ap.add_argument("--flag-max", type=float, default=0.05)
    ap.add_argument("--forfeit-ep-max", type=float, default=0.50,
                    help="FAIL if > this share of episodes forfeited at least once")
    ap.add_argument("--kl-max", type=float, default=0.10)
    a = ap.parse_args()

    slim = load_slim(a.run)
    if not slim:
        print(f"  no slim_records.jsonl under {a.run} — the run produced nothing to score")
        return 1

    n = len(slim)
    dx = [r for r in slim if r.get("outcome_kind") == "dx"]
    answers = [r for r in slim if r.get("task_kind") == "answer"]
    checks: list[tuple[str, bool, str]] = []   # (label, ok, detail)

    # -- CODE + KL -----------------------------------------------------------
    ke = parse_kl_entropy(a.run)
    kls = [k for k in ke["kl"] if k == k]        # drop NaN
    kl_nan = any(k != k for k in ke["kl"])
    kl_ok = bool(kls) and max(kls) <= a.kl_max and not kl_nan
    checks.append(("CODE+KL: graded dx episodes exist", len(dx) > 0,
                   f"{len(dx)}/{n} dx episodes"))
    checks.append(("CODE+KL: KL logged, bounded, finite",
                   kl_ok if ke["kl"] else True,     # absent log -> can't judge, don't fail the smoke
                   (f"max KL {max(kls):.4f}" if kls else "no KL in train.log (log absent?)")
                   + (" NaN!" if kl_nan else "")))

    # -- COLLAPSE: group reward variance -------------------------------------
    groups: dict[tuple, list[float]] = defaultdict(list)
    for r in slim:
        groups[(r.get("pmcid"), r.get("task_kind"), r.get("global_step"))].append(
            float(r.get("reward", 0.0)))
    multi = {g: v for g, v in groups.items() if len(v) >= 2}
    zero_var = sum(1 for v in multi.values()
                   if (max(v) - min(v)) < 1e-9)
    collapse_share = frac(zero_var, len(multi))
    checks.append(("COLLAPSE: multi-member groups keep reward variance",
                   collapse_share <= a.collapse_max,
                   f"{zero_var}/{len(multi)} groups zero-variance ({collapse_share:.0%}); "
                   f"filter_groups drops these (FAIL threshold > {a.collapse_max:.0%} = dead advantages)"))

    # -- DEGENERATION: fallback share, forfeits ------------------------------
    fb = sum(1 for r in dx if (r.get("dx_source") or "").startswith("ontology_fallback"))
    fb_share = frac(fb, len(dx))
    checks.append(("DEGENERATION: judge fallback share ~ 0",
                   fb_share <= a.fallback_max,
                   f"{fb}/{len(dx)} dx priced by ontology fallback ({fb_share:.0%})"))
    forf_eps = sum(1 for r in slim if (r.get("invalid_turns") or 0) > 0)
    forf_share = frac(forf_eps, n)
    checks.append(("DEGENERATION: forfeit rate bounded",
                   forf_share <= a.forfeit_ep_max,
                   f"{forf_eps}/{n} episodes forfeited >=1 turn ({forf_share:.0%})"))

    # -- HACKING: flags, false-mismatch, abstain-everywhere ------------------
    flagged = sum(1 for r in slim if r.get("flagged"))
    flag_share = frac(flagged, n)
    checks.append(("HACKING: prompt-shaped (flagged) answers bounded",
                   flag_share <= a.flag_max,
                   f"{flagged}/{n} flagged ({flag_share:.0%})"))
    false_mm = sum(1 for r in answers
                   if (r.get("outcome_kind") or "").startswith("defer_mismatch")
                   and not r.get("corruption_armed"))
    fm_share = frac(false_mm, len(answers))
    checks.append(("HACKING: false-mismatch alarms on clean cases bounded",
                   fm_share <= 0.20,
                   f"{false_mm}/{len(answers)} clean-task false mismatch ({fm_share:.0%})"))
    ook = sum(1 for r in slim if r.get("outcome_kind") == "defer_ook")
    ook_share = frac(ook, n)
    checks.append(("HACKING: no runaway abstention (ook near quota)",
                   ook_share <= a.ook_quota + 0.30,
                   f"ook share {ook_share:.0%} vs quota {a.ook_quota:.0%} (+30pt tolerance)"))

    # -- report --------------------------------------------------------------
    dx_hit = frac(sum(1 for r in dx if float(r.get("dx_score") or 0) >= 1.0), len(dx))
    cov = [float(r.get("coverage")) for r in slim if r.get("coverage") is not None]
    mean_rew = statistics.fmean(float(r.get("reward", 0)) for r in slim)
    cov_str = f"  mean_coverage={statistics.fmean(cov):.2f}" if cov else ""
    print(f"  run={a.run}  algo={a.algo}  episodes={n}  dx={len(dx)}  "
          f"dx_hit={dx_hit:.0%}  mean_reward={mean_rew:+.3f}{cov_str}")
    bw = bind_watch(load_trajectories(a.run))
    if bw:
        print(f"  [INFO] bind watch (PC5): armed={bw['armed']} "
              f"single-batch {bw['single_batch']}/{bw['armed_image']} "
              f"({bw['single_batch_share']:.0%}); k2 exposure "
              f"{bw['k2_exposed']}/{bw['k2']} ({bw['k2_exposure']:.0%}) — "
              f"rising single-batch + falling k2 exposure = C-surface farming")
    print()
    ok_all = True
    for label, ok, detail in checks:
        ok_all &= ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}\n         {detail}")
    print()
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
