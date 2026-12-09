"""Trajectory figure for the identical-input gate transfer: anatomy-only hit rate, false alarm, d' and criterion c vs RL
step, one line per family (seed mean), seeds as light lines, SFT (step 0) and base drawn as reference marks. Four small
multiples on one y-scale each (never a dual axis); family hues in a fixed order; direct end labels + legend.

    draw(trajectory_rows, per_ckpt_rows, out_png)   # called by replay_gate_transfer_summary.py --png
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

FAMILY_ORDER = ["GiGPO", "GRPO", "SFT", "base"]
HUE = {"GiGPO": "#2a78d6", "GRPO": "#eb6834", "SFT": "#1baf7a", "base": "#eda100"}   # dataviz reference palette slots 1-4 (light)
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
PANELS = [("anatomy_only_h", "anatomy-only hit rate (%)", 100.0), ("fa", "false alarm on clean (%)", 100.0),
          ("anatomy_only_dprime", "anatomy-only d'", 1.0), ("anatomy_only_c", "anatomy-only criterion c", 1.0)]


def draw(traj: list[dict], per_ckpt: list[dict], out: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fam_steps: dict[str, list[dict]] = defaultdict(list)
    for r in traj:
        fam_steps[r["family"]].append(r)
    seed_rows: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in per_ckpt:
        if r.get("family") in ("GiGPO", "GRPO") and r.get("seed"):
            seed_rows[(r["family"], r["seed"])].append(r)
    sft = [r for r in per_ckpt if r.get("family") == "SFT"]
    base = [r for r in per_ckpt if r.get("family") == "base"]

    fig, axes = plt.subplots(1, len(PANELS), figsize=(4.2 * len(PANELS), 3.6), dpi=160, facecolor=SURFACE)
    for ax, (key, title, scale) in zip(axes, PANELS):
        ax.set_facecolor(SURFACE)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(GRID)
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("RL step", fontsize=8, color=INK2)
        # seeds: light lines
        for (fam, seed), rows in sorted(seed_rows.items()):
            rows = sorted(rows, key=lambda r: r["step"])
            xs = [r["step"] for r in rows if key in r]
            ys = [r[key] for r in rows if key in r]
            if xs:
                ax.plot(xs, ys, color=HUE[fam], linewidth=1.0, alpha=0.25, zorder=1)
        # family means with markers; end labels pushed apart when two lines end at the same height
        ends = []
        for fam in ("GiGPO", "GRPO"):
            rows = sorted((r for r in fam_steps.get(fam, []) if key in r), key=lambda r: r["step"])
            if not rows:
                continue
            xs, ys = [r["step"] for r in rows], [r[key] for r in rows]
            ax.plot(xs, ys, color=HUE[fam], linewidth=2.0, marker="o", markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.0,
                    label=fam, zorder=3)
            ends.append([fam, xs[-1], ys[-1]])
        # references: SFT (step 0) and base as horizontal marks with the seed spread, labelled at the left axis edge
        for fam, rows in (("SFT", sft), ("base", base)):
            vals = [r[key] for r in rows if key in r]
            if not vals:
                continue
            m = sum(vals) / len(vals)
            ax.axhline(m, color=HUE[fam], linewidth=2.0, linestyle=(0, (4, 3)), label=f"{fam} (n={len(vals)})", zorder=2)
            if len(vals) > 1:
                ax.axhspan(min(vals), max(vals), color=HUE[fam], alpha=0.10, linewidth=0, zorder=0)
            ax.annotate(fam, (0.01, m), xycoords=("axes fraction", "data"), xytext=(0, 3), textcoords="offset points",
                        fontsize=8, color=INK, va="bottom")
        if scale == 100.0:
            ax.set_ylim(0, 100)
        lo, hi = ax.get_ylim()
        gap = 0.07 * (hi - lo)
        ends.sort(key=lambda e: e[2])
        for i in range(1, len(ends)):
            if ends[i][2] - ends[i - 1][2] < gap:
                ends[i][2] = ends[i - 1][2] + gap
        for fam, x_end, y_lab in ends:
            ax.annotate(fam, (x_end, y_lab), xytext=(5, 0), textcoords="offset points", fontsize=8, color=INK, va="center",
                        annotation_clip=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=8, labelcolor=INK,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Identical-input gate transfer: anatomy-only cell over RL training (seed mean; light = seeds; band = SFT/base seed range)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return out
