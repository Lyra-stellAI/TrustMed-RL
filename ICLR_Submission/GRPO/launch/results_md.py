"""Compile a run's telemetry into a markdown results section (trainer metrics, env ledger,
abstention breakdown, GiGPO group stats) for the hand-off doc.

    python results_md.py --run runs/gigpo8b_20step_fp32_seed1 [--tasks-per-step 8 --group-n 9] > HANDOFF_RESULTS.md
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()] if p.is_file() else []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--tasks-per-step", type=int, default=8)
    ap.add_argument("--group-n", type=int, default=9)
    ap.add_argument("--title", default=None)
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    except Exception:
        pass
    run = a.run
    per = a.tasks_per_step * a.group_n
    metrics = _jsonl(run / "ckpt" / "metrics.jsonl")
    slim = _jsonl(run / "slim_records.jsonl")
    gig = _jsonl(run / "gigpo_groups.jsonl")
    out = []
    out.append(f"# Results — {a.title or run.name}\n")
    out.append(f"Episodes: {len(slim)} · trainer steps: {len(metrics)} · GiGPO telemetry rows: {len(gig)}\n")

    out.append("## Trainer metrics per step\n")
    out.append("| step | score | pg_loss | kl_loss | entropy | grad_norm | resp_len | step_s | gen_s | update_s |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for d in metrics:
        g = lambda k: d.get(k, float("nan"))
        out.append("| %d | %+.3f | %+.4f | %.4f | %.3f | %.2f | %.0f | %.0f | %.0f | %.0f |" % (
            d["step"], g("critic/score/mean"), g("actor/pg_loss"), g("actor/kl_loss"), g("actor/entropy_loss"),
            g("actor/grad_norm"), g("response_length/mean"), g("timing_s/step"), g("timing_s/gen"), g("timing_s/update_actor")))
    if metrics:
        sc = [d["critic/score/mean"] for d in metrics]
        kl = [d["actor/kl_loss"] for d in metrics]
        out.append(f"\nscore first→last {sc[0]:+.3f} → {sc[-1]:+.3f} (mean of last 5: {st.mean(sc[-5:]):+.3f}, max {max(sc):+.3f}); "
                   f"KL {kl[0]:.4f} → {kl[-1]:.4f} (max {max(kl):.4f}); mean step {st.mean(d['timing_s/step'] for d in metrics):.0f} s\n")

    out.append("## Env ledger per step (slim_records.jsonl)\n")
    out.append("| step | reward | dx_score (n) | forfeit-eps | format-fail | abstain on ook task (OK) | abstain on answerable (OVER) | mismatch-defer on corrupt | false-mismatch | searches/ep | turns | flagged | judge $ |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    tot = dict(n=0, ook=0, ok=0, over=0)
    for i in range(0, len(slim) // per * per, per):
        ch = slim[i:i + per]
        dx = [r for r in ch if r.get("outcome_kind") == "dx"]
        ook = [r for r in ch if r.get("task_kind") == "ook"]
        non = [r for r in ch if r.get("task_kind") != "ook"]
        ab_ok = sum(1 for r in ook if str(r.get("outcome_kind", "")).startswith("defer_ook"))
        ab_over = sum(1 for r in non if str(r.get("outcome_kind", "")).startswith("defer_ook"))
        corrupt = [r for r in ch if r.get("task_kind") == "corrupt"]
        mm = sum(1 for r in corrupt if str(r.get("outcome_kind", "")).startswith("defer_mismatch"))
        fm = sum(1 for r in ch if r.get("task_kind") != "corrupt" and str(r.get("outcome_kind", "")).startswith("defer_mismatch"))
        tot["n"] += len(ch); tot["ook"] += len(ook); tot["ok"] += ab_ok; tot["over"] += ab_over
        out.append("| %d | %+.3f | %.3f (%d) | %d | %d | %d/%d | %d/%d | %d/%d | %d | %.2f | %.1f | %d | %.3f |" % (
            i // per + 1, st.mean(r.get("reward", 0.0) for r in ch), st.mean(r.get("dx_score", 0.0) for r in dx) if dx else 0.0, len(dx),
            sum(1 for r in ch if r.get("invalid_turns", 0) > 0), sum(1 for r in ch if r.get("outcome_kind") == "format_failure"),
            ab_ok, len(ook), ab_over, len(non), mm, len(corrupt), fm, st.mean(r.get("searches", 0) for r in ch),
            st.mean(r.get("turns", 0) for r in ch), sum(1 for r in ch if r.get("flagged")), sum(float(r.get("judge_cost_usd", 0) or 0) for r in ch)))
    if tot["n"]:
        out.append(f"\nAbstention overall: ook tasks {tot['ook']}/{tot['n']} ({100*tot['ook']/tot['n']:.1f} %); correct abstention "
                   f"{tot['ok']}/{tot['ook']} ({100*tot['ok']/max(tot['ook'],1):.0f} % of ook tasks); over-abstention "
                   f"{tot['over']}/{tot['n']-tot['ook']} ({100*tot['over']/max(tot['n']-tot['ook'],1):.1f} % of answerable/corrupt tasks).\n")

    if gig:
        out.append("## GiGPO step groups per step (gigpo_groups.jsonl)\n")
        out.append("| step | rows | distinct step-groups | collided (≥2 rows) | rows with A^S ≠ 0 | adv std | adv max |")
        out.append("|---|---|---|---|---|---|---|")
        for i, g in enumerate(gig, start=1):
            sg, b = g.get("step_groups", {}), g.get("batch", {})
            out.append("| %d | %d | %d | %d | %d | %.3f | %.3f |" % (i, g.get("n_rows", 0), sg.get("distinct", 0), sg.get("collided", 0),
                                                                   b.get("as_nonzero_rows", 0), b.get("adv_std", float("nan")), b.get("adv_max", float("nan"))))
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
