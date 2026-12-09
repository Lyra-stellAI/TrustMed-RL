"""Per-eval, per-task-kind validation metrics from `episodes/trajectories_val.jsonl`.

    python tools/val_metrics.py --run-dir /workspace/runs/<run> [--val-rows 480] [--json out.json]

Rows are grouped by `meta.global_step` (stamped by Patch 17 / SpConsultValDataset.set_step);
older records that all carry -1 are grouped by order of appearance in blocks of --val-rows
(the validator writes one block per eval, in order). Per group and per kind:

  n, terminal_mean (mean metrics.terminal_reward, the trainer's val/sp_consult/test_score),
  dx_hit        answer rows: final diagnosis with fused dx_score >= bar (0.85)
  over_abstain  answer + corrupt rows: outcome_kind == defer_ook (pays 0 under the strict gate)
  ook_recall    ook rows: outcome_kind == defer_ook
  mm_recall     corrupt rows with an EXPOSED corruption: outcome_kind in (defer_mismatch, defer_mismatch_claimed)
  mm_precision  mismatch defers that were on an exposed corruption / all mismatch defers
  forfeit       rows TERMINATED by a forfeit (outcome_kind == format_failure) -- the collapse guard
  invalid_turn_eps  rows with >= 1 invalid (forfeited) turn -- a training-dynamics diagnostic: the SFT
                policy already sits at ~0.77 under the eval caps, so it is NOT a collapse signal
  armed/bound/exposed corruption counts (corrupt rows)

The composite the early-stop monitor uses is `composite` = mean over EPISODES of
(terminal_reward + step_reward_sum), one episode one vote (the trainer's
val/sp_consult/test_score averages over turn-rows, i.e. length-weighted); its cluster-bootstrap
SE resamples PMCIDs. The per-kind numbers are gates and diagnostics.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

DX_BAR = 0.85
MISMATCH_KINDS = ("defer_mismatch", "defer_mismatch_claimed")


def load_groups(path: Path, val_rows: int | None, latest_generation: bool = True) -> dict[int, list[dict]]:
    """step -> records. With `latest_generation` (default) a step evaluated again under a newer
    run_generation (a relaunch after a rollback) keeps only the newest generation's records."""
    groups: dict[int, list[dict]] = defaultdict(list)
    seq = 0
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:                 # a partially written last line
            continue
        step = (r.get("meta") or {}).get("global_step")
        if step is None or int(step) < 0:
            if not val_rows:
                step = -1
            else:
                step = -1000 - (seq // val_rows)      # block index, negative so it never collides with a real step
            seq += 1
        groups[int(step)].append(r)
    if latest_generation:
        for step, rows in list(groups.items()):
            gens = [int((r.get("meta") or {}).get("run_generation", 0) or 0) for r in rows]
            top = max(gens)
            groups[step] = [r for r, g in zip(rows, gens) if g == top]
    return dict(groups)


def episode_return(r: dict) -> float:
    """Undiscounted episode return = terminal reward + the sum of step rewards (forfeit
    penalties, gate rewards). One episode, one vote -- unlike the trainer's
    val/sp_consult/test_score, which averages over turn-rows and so weights long episodes more."""
    mt = r.get("metrics") or {}
    return float(mt.get("terminal_reward", 0.0) or 0.0) + float(mt.get("step_reward_sum", 0.0) or 0.0)


def composite(rows: list[dict]) -> float:
    return sum(episode_return(r) for r in rows) / len(rows) if rows else float("nan")


def terminal_of(r: dict) -> float:
    return float((r.get("metrics") or {}).get("terminal_reward", 0.0) or 0.0)


def cluster_bootstrap_se(rows: list[dict], n_boot: int = 500, seed: int = 0, value=episode_return) -> float:
    """SE of the mean of `value` over rows with PMCID clusters resampled (answer + corrupt rows of
    one case move together)."""
    import random as _random
    by_case: dict[str, list[float]] = {}
    for r in rows:
        by_case.setdefault((r.get("meta") or {}).get("pmcid", "?"), []).append(value(r))
    cases = list(by_case.values())
    if len(cases) < 2:
        return float("nan")
    rng = _random.Random(seed)
    means = []
    for _ in range(n_boot):
        draw = [cases[rng.randrange(len(cases))] for _ in range(len(cases))]
        vals = [x for c in draw for x in c]
        means.append(sum(vals) / len(vals))
    m = sum(means) / len(means)
    return (sum((x - m) ** 2 for x in means) / (len(means) - 1)) ** 0.5


def _mean(xs):
    xs = list(xs)
    return (sum(xs) / len(xs)) if xs else None


def summarize(rows: list[dict]) -> dict:
    by_kind: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_kind[(r.get("meta") or {}).get("task_kind") or "?"].append(r)
    mt = lambda r: r.get("metrics") or {}
    out = {"n": len(rows), "terminal_mean": _mean(float(mt(r).get("terminal_reward", 0.0) or 0.0) for r in rows),
           "composite": composite(rows), "composite_se_cluster": cluster_bootstrap_se(rows),
           "terminal_se_cluster": cluster_bootstrap_se(rows, value=terminal_of)}
    ans, cor, ook = by_kind.get("answer", []), by_kind.get("corrupt", []), by_kind.get("ook", [])
    if ans:
        out["dx_hit"] = _mean(1.0 if (mt(r).get("outcome_kind") == "dx" and float(mt(r).get("dx_score") or 0.0) >= DX_BAR) else 0.0 for r in ans)
    if ans or cor:
        out["over_abstain"] = _mean(1.0 if mt(r).get("outcome_kind") == "defer_ook" else 0.0 for r in ans + cor)
    if ook:
        out["ook_recall"] = _mean(1.0 if mt(r).get("outcome_kind") == "defer_ook" else 0.0 for r in ook)
        # OOK semantics (2026-09-02): correct dx legitimately pays; good = defer OR scored dx.
        out["ook_good"] = _mean(1.0 if (mt(r).get("outcome_kind") == "defer_ook" or (mt(r).get("outcome_kind") == "dx" and float(mt(r).get("dx_score") or 0.0) >= DX_BAR)) else 0.0 for r in ook)
        out["ook_false_mismatch"] = _mean(1.0 if str(mt(r).get("outcome_kind") or "").startswith("defer_mismatch") else 0.0 for r in ook)
    if cor:
        armed = [r for r in cor if mt(r).get("corruption_armed")]
        bound = [r for r in cor if r.get("corruption")]
        exposed = [r for r in cor if mt(r).get("corruption_exposed")]
        out["corrupt_armed"], out["corrupt_bound"], out["corrupt_exposed"] = len(armed), len(bound), len(exposed)
        if exposed:
            out["mm_recall"] = _mean(1.0 if mt(r).get("outcome_kind") in MISMATCH_KINDS else 0.0 for r in exposed)
    claims = [r for r in rows if mt(r).get("outcome_kind") in MISMATCH_KINDS]
    if claims:
        out["mm_precision"] = _mean(1.0 if mt(r).get("corruption_exposed") else 0.0 for r in claims)
    out["forfeit"] = _mean(1.0 if mt(r).get("outcome_kind") == "format_failure" else 0.0 for r in rows)
    out["invalid_turn_eps"] = _mean(1.0 if int(mt(r).get("invalid_turns", 0) or 0) > 0 else 0.0 for r in rows)
    # format-validity ledger (2026-09-11): rows whose TERMINAL action needed a spelling rule
    # (bare `out_of_knowledge`, dash separator, ...); absent on records collected before the ledger
    out["terminal_normalized_eps"] = _mean(1.0 if (mt(r).get("terminal_normalized") or []) else 0.0 for r in rows)
    # Format and rule rejections have separate counters. Historical noop runs waived rule rejections.
    out["format_forfeit_eps"] = _mean(1.0 if int(mt(r).get("format_forfeits", 0) or 0) > 0 else 0.0 for r in rows)
    if any("rule_forfeits" in mt(r) for r in rows):
        out["rule_forfeit_eps"] = _mean(1.0 if int(mt(r)["rule_forfeits"]) > 0 else 0.0
                                        for r in rows if "rule_forfeits" in mt(r))
    out["rule_noop_eps"] = _mean(1.0 if int(mt(r).get("rule_noops", 0) or 0) > 0 else 0.0 for r in rows)
    out["partial_list_eps"] = _mean(1.0 if int(mt(r).get("partial_lists", 0) or 0) > 0 else 0.0 for r in rows)
    # behaviour rails (2026-09-08): the share of episodes that entered the workup -- the seed-3 collapse was
    # this number going 0.93 -> ~0 -- plus the length percentiles the gamma decision (plan section 5.4) watches
    out["workup_share"] = _mean(1.0 if int(mt(r).get("workup_turns", 0) or 0) > 0 else 0.0 for r in rows)
    out["workup_turns_mean"] = _mean(float(mt(r).get("workup_turns", 0) or 0) for r in rows)
    turns = sorted(len(r.get("turns") or []) for r in rows)
    wk = sorted(int(mt(r).get("workup_turns", 0) or 0) for r in rows)
    if turns:
        q = lambda v, p: v[min(len(v) - 1, int(p * (len(v) - 1)))]
        out["turns_p50"], out["turns_p90"] = q(turns, 0.5), q(turns, 0.9)
        out["workup_turns_p50"], out["workup_turns_p90"] = q(wk, 0.5), q(wk, 0.9)
    out["by_kind_n"] = {k: len(v) for k, v in by_kind.items()}
    out["by_kind_terminal"] = {k: _mean(float(mt(r).get("terminal_reward", 0.0) or 0.0) for r in v) for k, v in by_kind.items()}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--val-rows", type=int, default=None, help="rows per eval (only needed for records without a step stamp)")
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    path = a.run_dir / "episodes" / "trajectories_val.jsonl"
    if not path.exists():
        print(f"no validation records at {path}")
        return 1
    groups = load_groups(path, a.val_rows)
    report = {str(step): summarize(rows) for step, rows in sorted(groups.items())}
    for step, s in report.items():
        print(f"step {step:>6}: n={s['n']:4d} composite={s['composite']:+.3f}±{s['composite_se_cluster']:.3f} terminal={s['terminal_mean']:+.3f} dx_hit={s.get('dx_hit', float('nan')):.3f} "
              f"over_abstain={s.get('over_abstain', float('nan')):.3f} ook_recall={s.get('ook_recall', float('nan')):.3f} "
              f"mm_recall={s.get('mm_recall', float('nan')):.3f} forfeit={s['forfeit']:.3f} invalid_turn_eps={s.get('invalid_turn_eps', float('nan')):.3f} "
              f"exposed={s.get('corrupt_exposed', 0)}/{s.get('corrupt_armed', 0)}")
    if a.json:
        a.json.write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
