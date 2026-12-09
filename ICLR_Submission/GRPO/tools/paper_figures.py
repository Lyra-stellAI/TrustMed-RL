"""Render the four paper figures from step_telemetry.jsonl (GiGPO-paper layout).

    python tools/paper_figures.py --telemetry <run>/step_telemetry.jsonl --out <dir>
    python tools/paper_figures.py --ablation gigpo=<t1.jsonl> grpo=<t2.jsonl> ... --out <dir>

  A  fixed-val primary outcome vs training step (+ train terminal mean)
  B  anchor-group size histogram at early / mid / late checkpoints
  C  credit-assignment diagnostics: A^E vs A^S vs combined — SD, |A|>2 tail,
     A^S nonzero fraction vs step
  D  (--ablation mode) val outcome curves overlaid per arm (GRPO / GiGPO /
     omega / normalization arms); one telemetry file per arm

PNG + PDF per figure. Data contract: tools/step_telemetry.py output.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load(p):
    rows = [json.loads(l) for l in open(p, encoding="utf-8")]
    tr = [r for r in rows if r.get("split") == "train" and r.get("terminal", {}).get("n")]
    va = [r for r in rows if r.get("split") == "val"]
    return tr, va


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("wrote", out / f"{name}.png")


def fig_a(tr, va, out):
    fig, ax = plt.subplots(figsize=(4.2, 3))
    ax.plot([r["step"] for r in tr], [r["terminal"]["mean"] for r in tr],
            "o-", ms=3, lw=1.2, color="#888", label="train terminal (mean)")
    if va:
        ax.plot([r["step"] for r in va], [r["terminal"]["mean"] for r in va],
                "s-", ms=5, lw=1.8, color="#1a6faf", label="val terminal (96 rows)")
    ax.set_xlabel("training step"); ax.set_ylabel("mean terminal reward")
    ax.legend(frameon=False, fontsize=8); ax.grid(alpha=0.25, lw=0.4)
    save(fig, out, "figA_training_performance")


def fig_b(tr, out):
    picks = [tr[0], tr[len(tr) // 2], tr[-1]]
    fig, axes = plt.subplots(1, len(picks), figsize=(9, 2.8), sharey=True)
    labels = [str(k) for k in list(range(1, 10)) + ["10+"]]
    for ax, r in zip(axes, picks):
        h = r["anchor_groups"]["size_hist"]
        tot = sum(h.values()) or 1
        vals = [100 * h.get(str(k), 0) / tot for k in list(range(1, 10)) + [10]]
        ax.bar(range(len(vals)), vals, color="#1a6faf")
        ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels, fontsize=7)
        ax.set_title(f"step {r['step']}  (singleton {r['anchor_groups']['singleton_pct']:.0f}%)",
                     fontsize=9)
        ax.set_xlabel(r"$|G^S(\tilde s)|$")
        ax.grid(alpha=0.25, lw=0.4, axis="y")
    axes[0].set_ylabel("% of anchor groups")
    save(fig, out, "figB_group_dynamics")


def fig_c(tr, out):
    steps = [r["step"] for r in tr]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.8))
    axes[0].plot(steps, [r["ae"]["sd"] for r in tr], "o-", ms=3, label=r"$A^E$")
    axes[0].plot(steps, [r["as"]["sd"] for r in tr], "s-", ms=3, label=r"$A^S$")
    axes[0].plot(steps, [r["adv"]["sd"] for r in tr], "^-", ms=3, label=r"$A^E{+}A^S$ (ledger)")
    axes[0].set_ylabel("SD"); axes[0].legend(frameon=False, fontsize=8)
    axes[1].plot(steps, [100 * r["ae"]["gt2_share"] for r in tr], "o-", ms=3, label=r"$A^E$")
    axes[1].plot(steps, [100 * r["as"]["gt2_share"] for r in tr], "s-", ms=3, label=r"$A^S$")
    axes[1].set_ylabel(r"$|A|>2$ share (%)"); axes[1].legend(frameon=False, fontsize=8)
    axes[2].plot(steps, [100 * r["as"]["nonzero_frac"] for r in tr], "s-", ms=3, color="#1a6faf")
    axes[2].set_ylabel(r"$A^S \neq 0$ turns (%)")
    for ax in axes:
        ax.set_xlabel("training step"); ax.grid(alpha=0.25, lw=0.4)
    save(fig, out, "figC_credit_assignment")


def fig_d(arms, out):
    fig, ax = plt.subplots(figsize=(4.6, 3))
    for name, path in arms:
        tr, va = load(path)
        src = va or tr
        ax.plot([r["step"] for r in src], [r["terminal"]["mean"] for r in src],
                "o-", ms=4, lw=1.5, label=name)
    ax.set_xlabel("training step"); ax.set_ylabel("val terminal (mean)")
    ax.legend(frameon=False, fontsize=8); ax.grid(alpha=0.25, lw=0.4)
    save(fig, out, "figD_ablation")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--telemetry", type=Path)
    ap.add_argument("--ablation", nargs="*", default=[], help="name=telemetry.jsonl per arm")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.telemetry:
        tr, va = load(a.telemetry)
        fig_a(tr, va, a.out)
        fig_b(tr, a.out)
        fig_c(tr, a.out)
    if a.ablation:
        fig_d([tuple(x.split("=", 1)) for x in a.ablation], a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
