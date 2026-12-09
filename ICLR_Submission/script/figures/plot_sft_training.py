"""ICLR figure: SFT training curves across the k=3 pipeline seeds.

    python plot_sft_training.py --run seed1=<dir> [--run seed2=<dir> ...] \
        [--out sft_training_curves] [--with-lr]

Each --run dir holds parse_sft_log.py's train_metrics.csv / val_metrics.csv.
Emits <out>.pdf (vector, for the paper) and <out>.png (300 dpi, for review).

Design: one axis per panel; per-seed traces thin and translucent, the
cross-seed mean bold; train and validation in separate panels (they share a
y-quantity but different sampling — overlaying invites misreading); colors
are the validated categorical slots (blue = train, orange = validation) with
identity also carried by direct labels, never color alone.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402

BLUE, ORANGE = "#2a78d6", "#eb6834"     # dataviz categorical slots 1-2
INK, MUTED, GRID = "#222222", "#666666", "#dddddd"


def load(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as fh:
        return [dict(r) for r in csv.DictReader(fh)]


def series(rows: list[dict], y: str) -> tuple[np.ndarray, np.ndarray]:
    pts = [(int(r["step"]), float(r[y])) for r in rows
           if r.get(y) not in (None, "", "None")]
    pts.sort()
    return (np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))


def style(ax, xlabel, ylabel):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_xlabel(xlabel, fontsize=9, color=INK)
    ax.set_ylabel(ylabel, fontsize=9, color=INK)


def mean_curve(per_seed: list[tuple[np.ndarray, np.ndarray]]):
    """Mean across seeds on the union step grid (linear interp per seed)."""
    grids = [x for x, _ in per_seed if len(x)]
    if not grids:
        return np.array([]), np.array([])
    grid = np.unique(np.concatenate(grids))
    ys = [np.interp(grid, x, y) for x, y in per_seed if len(x)]
    return grid, np.mean(ys, axis=0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="append", required=True,
                    metavar="LABEL=DIR")
    ap.add_argument("--out", default="sft_training_curves")
    ap.add_argument("--with-lr", action="store_true",
                    help="add a third panel with the lr schedule")
    a = ap.parse_args()

    runs = []
    for spec in a.run:
        label, _, d = spec.partition("=")
        d = Path(d)
        runs.append((label, load(d / "train_metrics.csv"),
                     load(d / "val_metrics.csv")))

    ncol = 3 if a.with_lr else 2
    fig, axes = plt.subplots(1, ncol, figsize=(3.2 * ncol + 0.4, 2.8),
                             constrained_layout=True)
    fig.patch.set_facecolor("white")
    ax_tr, ax_va = axes[0], axes[1]

    tr_curves, va_curves = [], []
    for label, tr, va in runs:
        x, y = series(tr, "train_loss")
        tr_curves.append((x, y))
        ax_tr.plot(x, y, color=BLUE, linewidth=1.0,
                   alpha=0.35 if len(runs) > 1 else 1.0)
        xv, yv = series(va, "val_loss")
        va_curves.append((xv, yv))
        ax_va.plot(xv, yv, color=ORANGE, linewidth=1.0, marker="o",
                   markersize=3, alpha=0.35 if len(runs) > 1 else 1.0)
    if len(runs) > 1:
        gx, gy = mean_curve(tr_curves)
        ax_tr.plot(gx, gy, color=BLUE, linewidth=2.0)
        gxv, gyv = mean_curve(va_curves)
        ax_va.plot(gxv, gyv, color=ORANGE, linewidth=2.0)
    # direct labels (identity never by color alone)
    if tr_curves and len(tr_curves[0][0]):
        n = "mean of " + ", ".join(l for l, _, _ in runs) if len(runs) > 1 \
            else runs[0][0]
        ax_tr.set_title(f"Training loss ({n})", fontsize=9, color=INK)
        ax_va.set_title("Validation loss", fontsize=9, color=INK)
    style(ax_tr, "step", "loss (assistant-token NLL)")
    style(ax_va, "step", "loss (assistant-token NLL)")

    if a.with_lr:
        ax_lr = axes[2]
        x, y = series(runs[0][1], "lr")
        ax_lr.plot(x, y, color=INK, linewidth=1.2)
        style(ax_lr, "step", "learning rate")
        ax_lr.set_title("LR schedule", fontsize=9, color=INK)

    for ext in ("pdf", "png"):
        fig.savefig(f"{a.out}.{ext}", dpi=300, facecolor="white")
    print(f"-> {a.out}.pdf / .png "
          f"({sum(len(x) for x, _ in tr_curves)} train pts, "
          f"{sum(len(x) for x, _ in va_curves)} val pts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
