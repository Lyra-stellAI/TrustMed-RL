"""Side-by-side per-step comparison of two RL arms (e.g. GiGPO vs GRPO) from their
run directories: ckpt/metrics.jsonl (trainer truth), slim_records.jsonl (env
ledger) and, when present, gigpo_groups.jsonl (step-group telemetry).

    python compare_arms.py --a runs/gigpo8b_20step_seed1 --b runs/grpo8b_20step_seed1 \
        --label-a GiGPO --label-b GRPO --out runs/compare_gigpo_vs_grpo

Outputs under --out: per_step.csv (both arms, one row per arm x step), summary.txt,
plots/*.png (score, env reward, dx score, forfeit rate, KL, entropy, pg_loss,
grad_norm, response length, step time, GiGPO step-group collisions / A^S rows).
Steps present in only one arm are kept (the other arm's columns are blank).
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from pathlib import Path

METRIC_KEYS = {
    "score": "critic/score/mean",
    "adv_mean": "critic/advantages/mean",
    "adv_max": "critic/advantages/max",
    "pg_loss": "actor/pg_loss",
    "kl_loss": "actor/kl_loss",
    "entropy": "actor/entropy_loss",
    "grad_norm": "actor/grad_norm",
    "resp_len": "response_length/mean",
    "step_s": "timing_s/step",
    "gen_s": "timing_s/gen",
    "update_s": "timing_s/update_actor",
}


def _jsonl(p: Path) -> list[dict]:
    if not p.is_file():
        return []
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]


def per_step(run: Path, group_n: int) -> dict[int, dict]:
    rows: dict[int, dict] = {}
    for m in _jsonl(run / "ckpt" / "metrics.jsonl"):
        s = int(m.get("step", 0))
        if not s:
            continue
        r = rows.setdefault(s, {"step": s})
        for k, mk in METRIC_KEYS.items():
            v = m.get(mk)
            if isinstance(v, (int, float)):
                r[k] = float(v)
    slim = _jsonl(run / "slim_records.jsonl")
    # the env ledger carries global_step when the env package stamps it; fall back
    # to positional 72-episode chunks (tasks_per_step x group_n) otherwise
    by_step: dict[int, list[dict]] = {}
    if slim and all("global_step" in e for e in slim[:5]) and any(e.get("global_step") for e in slim):
        for e in slim:
            by_step.setdefault(int(e["global_step"]), []).append(e)
    else:
        per = group_n * 8
        for i, e in enumerate(slim):
            by_step.setdefault(i // per + 1, []).append(e)
    for s, eps in by_step.items():
        r = rows.setdefault(s, {"step": s})
        dx = [e for e in eps if e.get("outcome_kind") == "dx"]
        r["env_reward"] = st.mean(e.get("reward", 0.0) for e in eps)
        r["dx_score"] = st.mean(e.get("dx_score", 0.0) for e in dx) if dx else float("nan")
        r["n_dx"] = len(dx)
        r["n_eps"] = len(eps)
        r["forfeit_rate"] = sum(1 for e in eps if e.get("invalid_turns", 0) > 0) / len(eps)
        r["format_failure_rate"] = sum(1 for e in eps if e.get("outcome_kind") == "format_failure") / len(eps)
        r["ook_rate"] = sum(1 for e in eps if str(e.get("outcome_kind", "")).startswith("defer_ook")) / len(eps)
        r["searches_per_ep"] = st.mean(e.get("searches", 0) for e in eps)
        r["turns"] = st.mean(e.get("turns", 0) for e in eps)
        r["flagged"] = sum(1 for e in eps if e.get("flagged"))
        r["fallback"] = sum(1 for e in eps if e.get("dx_source") == "fallback")
        r["judge_usd"] = sum(float(e.get("judge_cost_usd", 0) or 0) for e in eps)
    for i, g in enumerate(_jsonl(run / "gigpo_groups.jsonl"), start=1):
        r = rows.setdefault(i, {"step": i})
        sg, b = g.get("step_groups", {}), g.get("batch", {})
        r["rows"] = g.get("n_rows")
        r["sg_distinct"] = sg.get("distinct")
        r["sg_collided"] = sg.get("collided")
        r["as_nonzero_rows"] = b.get("as_nonzero_rows")
        r["adv_std"] = b.get("adv_std")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--group-n", type=int, default=9)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    A, B = per_step(a.a, a.group_n), per_step(a.b, a.group_n)
    a.out.mkdir(parents=True, exist_ok=True)
    cols = ["arm", "step", "score", "env_reward", "dx_score", "n_dx", "n_eps", "forfeit_rate", "format_failure_rate",
            "ook_rate", "searches_per_ep", "turns", "flagged", "fallback", "judge_usd", "adv_mean", "adv_max",
            "pg_loss", "kl_loss", "entropy", "grad_norm", "resp_len", "step_s", "gen_s", "update_s",
            "rows", "sg_distinct", "sg_collided", "as_nonzero_rows", "adv_std"]
    with (a.out / "per_step.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for label, rows in ((a.label_a, A), (a.label_b, B)):
            for s in sorted(rows):
                w.writerow({"arm": label, **rows[s]})

    def summ(label, rows):
        ks = sorted(k for k in rows if "score" in rows[k])
        if not ks:
            return f"{label}: no trainer metrics yet"
        first, last = rows[ks[0]], rows[ks[-1]]
        sc = [rows[k]["score"] for k in ks]
        kl = [rows[k].get("kl_loss", float("nan")) for k in ks]
        line = (f"{label}: steps {ks[0]}-{ks[-1]} | score {first['score']:+.3f} -> {last['score']:+.3f} "
                f"(mean last 5: {st.mean(sc[-5:]):+.3f}, max {max(sc):+.3f}) | KL max {max(kl):.4f} | "
                f"entropy {first.get('entropy', float('nan')):.3f} -> {last.get('entropy', float('nan')):.3f} | "
                f"mean step {st.mean(rows[k].get('step_s', 0) for k in ks):.0f}s")
        if any("forfeit_rate" in rows[k] for k in ks):
            fr = [rows[k]["forfeit_rate"] for k in ks if "forfeit_rate" in rows[k]]
            dx = [rows[k]["dx_score"] for k in ks if "dx_score" in rows[k] and rows[k]["dx_score"] == rows[k]["dx_score"]]
            line += f" | forfeit-rate {fr[0]:.2f} -> {fr[-1]:.2f} | dx_score {dx[0]:.3f} -> {dx[-1]:.3f}" if fr and dx else ""
        if any("sg_collided" in rows[k] for k in ks):
            col = [rows[k]["sg_collided"] for k in ks if rows[k].get("sg_collided") is not None]
            asn = [rows[k]["as_nonzero_rows"] for k in ks if rows[k].get("as_nonzero_rows") is not None]
            line += f" | step-groups collided/step {st.mean(col):.0f}, A^S rows/step {st.mean(asn):.0f}"
        return line

    summary = "\n".join([summ(a.label_a, A), summ(a.label_b, B)])
    (a.out / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)

    if a.no_plots:
        return 0
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("score", "trainer score (mean episode reward)"), ("env_reward", "env ledger reward"),
              ("dx_score", "dx score (graded episodes)"), ("forfeit_rate", "episodes with a forfeit"),
              ("kl_loss", "KL to SFT ref"), ("entropy", "entropy"), ("pg_loss", "pg loss"),
              ("grad_norm", "grad norm"), ("resp_len", "response length"), ("step_s", "seconds / step"),
              ("sg_collided", "GiGPO step-groups collided"), ("as_nonzero_rows", "rows with A^S != 0")]
    fig, axes = plt.subplots(4, 3, figsize=(15, 14))
    for ax, (k, title) in zip(axes.flat, panels):
        for label, rows, c in ((a.label_a, A, "tab:red"), (a.label_b, B, "tab:blue")):
            xs = sorted(s for s in rows if k in rows[s] and rows[s][k] is not None and rows[s][k] == rows[s][k])
            if xs:
                ax.plot(xs, [rows[s][k] for s in xs], marker="o", ms=3, label=label, color=c)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"{a.label_a} vs {a.label_b} — per optimisation step", fontsize=12)
    fig.tight_layout()
    (a.out / "plots").mkdir(exist_ok=True)
    fig.savefig(a.out / "plots" / "compare.png", dpi=110)
    print("wrote", a.out / "plots" / "compare.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
