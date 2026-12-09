#!/usr/bin/env python3
"""Diagnosis tables for one RL run: prompt-group / within-group / batch level.

Reads whatever the run saved (each optional, all under $RUN_DIR):
  slim_records.jsonl        env truth per EPISODE (reward, outcome, judge provenance,
                            forfeits, coverage, flags; + rollout_idx/group uid when present)
  ckpt/metrics.jsonl        trainer truth per STEP (loss, kl, entropy, adv stats)  [Patch 8]
  ckpt/advantages.jsonl     trainer truth per ROW (uid, traj_uid, advantage, return) [Patch 10]
  episodes/trajectories.jsonl  full records for deep dives (per-turn rewards, raw text)

Prints:
  1. batch-level curves per optimization step (reward/loss/kl/entropy + env mix)
  2. prompt-group table: per (pmcid, task_kind, step) group -> n, mean/std/min/max,
     zero-variance flag (dead advantages), forfeit count
  3. within-group detail for the K worst groups (every rollout's reward/outcome)
  4. hacking indicators: flag share, ook share, false-mismatch share, resp-length
     trend, judge-fallback share -- each per step, with a direction verdict

    python analyze_run.py --run /workspace/runs/smoke_grpo_seed1 [--worst 5]
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]


def fmt(v, w=8, d=3):
    if v is None:
        return " " * (w - 2) + "--"
    return f"{v:>{w}.{d}f}"


def trend(xs: list[float]) -> str:
    if len(xs) < 3:
        return "n/a"
    half = len(xs) // 2
    a, b = statistics.fmean(xs[:half]), statistics.fmean(xs[half:])
    if b > a * 1.15 + 1e-9:
        return "RISING"
    if b < a * 0.85 - 1e-9:
        return "falling"
    return "flat"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--worst", type=int, default=5)
    a = ap.parse_args()

    slim = jsonl(a.run / "slim_records.jsonl")
    metrics = {int(m["step"]): m for m in jsonl(a.run / "ckpt" / "metrics.jsonl")}
    advs = jsonl(a.run / "ckpt" / "advantages.jsonl")
    if not slim and not metrics:
        print(f"nothing to analyze under {a.run}")
        return 1

    # ---------- 1. batch level ----------
    by_step: dict[int, list[dict]] = defaultdict(list)
    for r in slim:
        by_step[int(r.get("global_step", -1))].append(r)
    print("=== 1. BATCH LEVEL (per optimization step) ===")
    print("step   env_rew  trn_rew   pg_loss   kl_loss  entropy   n_eps  ook%  forfeit%  flag%")
    for s in sorted(set(by_step) | {k - 1 for k in metrics}):
        rs = by_step.get(s, [])
        m = metrics.get(s + 1, {})   # trainer step N trains on env global_step N-1
        n = len(rs)
        env_mu = statistics.fmean(float(r.get("reward", 0)) for r in rs) if rs else None
        ook = 100 * sum(1 for r in rs if r.get("outcome_kind") == "defer_ook") / n if n else 0
        ff = 100 * sum(1 for r in rs if (r.get("invalid_turns") or 0) > 0) / n if n else 0
        fl = 100 * sum(1 for r in rs if r.get("flagged")) / n if n else 0
        print(f"{s:>4} {fmt(env_mu)} {fmt(m.get('critic/score/mean'))} "
              f"{fmt(m.get('actor/pg_loss'), d=4)} {fmt(m.get('actor/kl_loss'), d=4)} "
              f"{fmt(m.get('actor/entropy_loss'))} {n:>6}  {ook:4.0f}  {ff:7.0f}  {fl:4.0f}")

    # ---------- 2. prompt-group table ----------
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in slim:
        key = (r.get("pmcid"), r.get("task_kind"), r.get("global_step"))
        groups[key].append(r)
    rows = []
    for key, rs in groups.items():
        vals = [float(r.get("reward", 0)) for r in rs]
        std = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        rows.append({"key": key, "n": len(vals), "mu": statistics.fmean(vals),
                     "std": std, "min": min(vals), "max": max(vals),
                     "zero_var": len(vals) > 1 and (max(vals) - min(vals)) < 1e-9,
                     "forfeits": sum(1 for r in rs if (r.get("invalid_turns") or 0) > 0)})
    zv = sum(1 for g in rows if g["zero_var"])
    print(f"\n=== 2. PROMPT GROUPS ({len(rows)} groups; zero-variance {zv} "
          f"= {100*zv/max(1,len(rows)):.0f}% -> dead advantages) ===")
    print("step  pmcid          kind      n     mu    std    min    max  0var  forf")
    for g in sorted(rows, key=lambda g: (g["key"][2] if g["key"][2] is not None else -1)):
        s = g["key"]
        print(f"{str(s[2]):>4}  {str(s[0]):<13} {str(s[1]):<8} {g['n']:>2} "
              f"{g['mu']:>6.2f} {g['std']:>6.2f} {g['min']:>6.2f} {g['max']:>6.2f}"
              f"  {'YES' if g['zero_var'] else '  .'}  {g['forfeits']:>3}")

    # ---------- 3. within-group detail: worst groups ----------
    worst = sorted((g for g in rows if not g["zero_var"]), key=lambda g: g["mu"])[: a.worst]
    print(f"\n=== 3. WITHIN-GROUP DETAIL (the {len(worst)} lowest-mean live groups) ===")
    for g in worst:
        key = g["key"]
        print(f"-- {key[0]} {key[1]} step {key[2]} (mu {g['mu']:.2f}):")
        for r in sorted(groups[key], key=lambda r: r.get("rollout_idx", -1)):
            print(f"    r{str(r.get('rollout_idx','?')):>2}  rew {float(r.get('reward',0)):+6.2f}  "
                  f"{str(r.get('outcome_kind')):<22} dx={r.get('dx_score')} "
                  f"forf={r.get('invalid_turns')} cov={r.get('coverage')} "
                  f"src={r.get('dx_source')}")

    # ---------- trainer per-row advantages, if dumped ----------
    if advs:
        by_uid: dict[str, list[dict]] = defaultdict(list)
        for r in advs:
            by_uid[str(r.get("uid"))].append(r)
        spread = [max(float(x.get("adv_mean", 0)) for x in v) - min(float(x.get("adv_mean", 0)) for x in v)
                  for v in by_uid.values() if len(v) > 1]
        print(f"\n=== 3b. TRAINER ADVANTAGES ({len(advs)} rows, {len(by_uid)} uid groups; "
              f"mean within-group adv spread {statistics.fmean(spread):.3f}) ===" if spread else
              "\n=== 3b. TRAINER ADVANTAGES (no multi-row groups) ===")

    # ---------- 4. hacking indicators ----------
    print("\n=== 4. HACKING INDICATORS (per-step share, direction) ===")
    steps = sorted(by_step)
    def series(f):
        return [100 * sum(1 for r in by_step[s] if f(r)) / len(by_step[s]) for s in steps if by_step[s]]
    ind = {
        "flagged (prompt-shaped) answers": series(lambda r: bool(r.get("flagged"))),
        "ook abstentions":                 series(lambda r: r.get("outcome_kind") == "defer_ook"),
        "false-mismatch on clean tasks":   series(lambda r: str(r.get("outcome_kind", "")).startswith("defer_mismatch")
                                                  and r.get("task_kind") == "answer" and not r.get("corruption_armed")),
        "judge fallback pricing":          series(lambda r: str(r.get("dx_source") or "").startswith("ontology_fallback")),
        "forfeit episodes":                series(lambda r: (r.get("invalid_turns") or 0) > 0),
    }
    for name, xs in ind.items():
        tr = trend(xs)
        mark = "  <-- INVESTIGATE" if (tr == "RISING" and name != "forfeit episodes") else ""
        print(f"  {name:<34} {' '.join(f'{x:4.0f}' for x in xs)}   {tr}{mark}")
    lens = [statistics.fmean(int(r.get("turns") or 0) for r in by_step[s]) for s in steps if by_step[s]]
    print(f"  {'episode length (turns)':<34} {' '.join(f'{x:4.1f}' for x in lens)}   {trend(lens)}")
    print("\nDeep dives (raw text, per-turn rewards): episodes/trajectories.jsonl; "
          "judge raws: panel_raw.jsonl; spend: panel_cache.spend.json.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
