"""Compact, reproducible paper figures from TrustMed telemetry.

Default: three main figures, without runtime or cost panels. --appendix adds three complete diagnostics.
No peak selection, inferred GPU-hours, or confidence bands over adjacent updates.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics as st
from pathlib import Path

from training_paper_data import discover_runs, load_run, validation_summary, stitch_seed1

COLORS = {1: "#2267A8", 2: "#CB7134", 3: "#258776"}
ALGORITHM_STYLES = {"gigpo": ("GiGPO", "#2267A8", "-"), "grpo": ("GRPO", "#CB7134", "-")}
RUN_COLORS = {"gigpo": {1: "#2267A8", 2: "#508CC2", 3: "#0B4174"},
              "grpo": {1: "#CB7134", 2: "#E59B5E", 3: "#96501E"}}
INK = "#263443"
PHASE_FILLS = ("#F3F2EF", "#FCFCFB")
GROUP_SIZE_BINS = [(str(k), k, k) for k in range(1, 10)] + [("10–49", 10, 49), ("≥50", 50, None)]
DEFAULT_GROUP_STEPS = (10, 75, 140, 256)

# EDIT Y-AXIS LIMITS HERE. Panel letters match those printed in each figure.
# None = automatic fit to all plotted values.
# (lower, upper) = fixed displayed range, e.g. (10, 45) or (0.05, 0.40).
# A bound can also be None: (None, 45) keeps the automatic lower bound.
# Values use the units printed on the axis: percentages are 0--100;
# main_03 panel b uses KL x 1000. Manual limits are applied AFTER auto-fit.
# A narrow view can clip curves; the caption and manifest record that.
Y_LIMITS = {
    "main_01_learning": {
        "a": (10, 45),  # Training task success (%), example: (10, 45)
        "b": (0.05, 0.40),  # Training terminal reward, example: (0.05, 0.40)
    },
    "main_02_step_credit": {
        "a": (55, 75),  # Nonzero A^S rows (%), example: (55, 75)
        "b": (35, 50),  # Anchor groups >=2 (%), example: (35, 50)
        "c": None,  # Group-size distribution (%); include zero for bars
    },
    "main_03_optimization": {
        "a": (1.15, 1.85),  # Policy entropy, example: (1.15, 1.85)
        "b": (0, 1.5),  # Approximate update KL (x 10^-3), example: (0, 1.5)
    },
    "appendix_01_validation_A": {
        "a": None,  # Terminal reward
        "b": None,  # Diagnosis hit rate (%)
        "c": None,  # Exposed mismatch recall (%)
        "d": None,  # Task success (%)
        "e": None,  # OOK abstention recall (%)
        "f": None,  # Answerable-case false exits (%)
    },
    "appendix_02_validation_B": {
        "a": None,  # Terminal reward
        "b": None,  # Diagnosis hit rate (%)
        "c": None,  # Exposed mismatch recall (%)
        "d": None,  # Task success (%)
        "e": None,  # OOK abstention recall (%)
        "f": None,  # Answerable-case false exits (%)
    },
    "appendix_03_algorithm_diagnostics": {
        "a": None,  # Training success (%)
        "b": None,  # Terminal reward
        "c": None,  # KL to SFT reference
        "d": None,  # PPO clipped tokens (%)
        "e": None,  # Gradient norm before clipping
        "f": None,  # Gradient norm after clipping
    },
}


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def metric(run, key):
    if key == "terminal_reward":
        # The monitor directly averages metrics.terminal_reward over episodes.
        # Never substitute the trainer's episode return when this is absent.
        return monitor(run, "behaviour", "terminal_mean")
    return {s: float(r[key]) for s, r in run.metrics.items() if finite(r.get(key))}


def monitor(run, section, key):
    return {s: float(r[section][key]) for s, r in run.monitor.items()
            if finite(r.get(section, {}).get(key))}


def phase_id(run, step):
    phase = next((i for i, p in enumerate(run.phases) if p["start"] <= step <= p["end"]), -1)
    return (sum(step >= b for b in run.breaks), phase)


def provenance(run, step):
    for segment in run.source_segments:
        if segment["display_start"] <= step <= segment["display_end"]:
            return {"source_update": segment["source_start"] + step - segment["display_start"],
                    "source_paths": " | ".join(str(p) for p in segment["source_paths"])}
    return {"source_update": step, "source_paths": " | ".join(str(p) for p in run.paths)}


def smooth(run, values, window=8):
    """Trailing mean, never crossing a phase boundary or an unobserved update."""
    result = {}
    for s in sorted(values):
        xs = []
        for t in range(s, max(0, s-window), -1):
            if t not in values or phase_id(run, t) != phase_id(run, s):
                break
            xs.append(values[t])
        result[s] = st.mean(xs)
    return result


def segments(run, values):
    """Connect available observations; smoothing still respects run boundaries.

    Keep the run argument for callers, but do not split the drawn path at its
    phase/source changes or missing updates. No values or endpoints are added.
    """
    return [sorted(values)] if values else []


def mean_ci95(values):
    """Pointwise Student-t interval across the supported one-to-three runs.

    Run count, not smoothing-window length, determines the degrees of freedom.
    The df=1 and df=2 quantiles have closed forms, avoiding a SciPy dependency.
    Formula: https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm
    """
    n = len(values)
    if not 1 <= n <= 3 or not all(finite(v) for v in values):
        raise ValueError("95% intervals require one to three finite run values")
    mean = st.mean(values)
    if n == 1:
        return dict(mean=mean, std=None, se=None, ci_low=None, ci_high=None,
                    n=1, df=0, t_critical=None)
    critical = 1 / math.tan(math.pi * .025) if n == 2 else .95 * math.sqrt(2 / (1 - .95**2))
    sd = st.stdev(values)
    se = sd / math.sqrt(n)
    return dict(mean=mean, std=sd, se=se, ci_low=mean-critical*se,
                ci_high=mean+critical*se, n=n, df=n-1, t_critical=critical)


def aggregate_series(runs, values, window):
    """Smooth each run separately, then summarize only fully observed updates."""
    if len(runs) != len(values) or not runs:
        raise ValueError("Provide one value series per run")
    smoothed = [smooth(run, series, window) for run, series in zip(runs, values)]
    common = set.intersection(*(set(series) for series in smoothed))
    summary = {step: mean_ci95([series[step] for series in smoothed]) for step in sorted(common)}
    return smoothed, summary


def aggregate_segments(runs, values):
    """Connect available means and interval endpoints without filling the data."""
    return [sorted(values)] if values else []


def shading_phases(run):
    """Merge adjacent labels for display only; retain all smoothing boundaries."""
    phases = []
    for phase in run.phases:
        if phases and phases[-1]["name"] == phase["name"] and phases[-1]["end"] + 1 == phase["start"]:
            phases[-1]["end"] = phase["end"]
        else:
            phases.append(dict(phase))
    return phases


def group_size_distribution(run, step):
    """Group-weighted histogram with verified padding-only singletons removed."""
    group = run.groups.get(step, {})
    summary = group.get("step_groups") or {}
    padding = group.get("nonpadding_credit") or {}
    raw = summary.get("sizes") or {}
    if not raw or not padding:
        raise ValueError(f"{run.name} update {step}: complete group sizes and padding mask are required")
    counts = {}
    for size, count in raw.items():
        k = int(size)
        if k < 1 or str(k) != str(size) or not finite(count) or count < 0 or int(count) != count:
            raise ValueError(f"{run.name} update {step}: invalid group-size histogram")
        counts[k] = int(count)
    total_rows = sum(k * n for k, n in counts.items())
    total_groups = sum(counts.values())
    pads = padding.get("pad_rows")
    if (total_groups != summary.get("distinct") or total_rows != group.get("n_rows")
            or total_rows != padding.get("total_rows") or not finite(pads)
            or int(pads) != pads or not 0 <= pads <= counts.get(1, 0)
            or total_rows - pads != padding.get("nonpadding_rows")):
        raise ValueError(f"{run.name} update {step}: group counts do not reconcile with padding")
    counts[1] = counts.get(1, 0) - int(pads)
    denominator = sum(counts.values())
    if denominator <= 0:
        raise ValueError(f"{run.name} update {step}: no non-padding groups")
    result = []
    for label, lower, upper in GROUP_SIZE_BINS:
        n = sum(count for size, count in counts.items() if size >= lower and (upper is None or size <= upper))
        result.append({"run": run.name, "step": step, "group_size_bin": label,
                       "group_count": n, "total_groups": denominator, "percentage": 100 * n / denominator,
                       "recorded_groups": total_groups, "padding_groups_removed": int(pads),
                       **provenance(run, step)})
    return result


def aggregate_group_distributions(runs, steps):
    """Average each run's percentages equally, never pool its group counts."""
    raw, summary = [], []
    for step in steps:
        snapshots = [group_size_distribution(run, step) for run in runs]
        raw.extend(row for snapshot in snapshots for row in snapshot)
        for index, (label, _, _) in enumerate(GROUP_SIZE_BINS):
            summary.append({"step": step, "group_size_bin": label,
                            **mean_ci95([snapshot[index]["percentage"] for snapshot in snapshots]),
                            "unit": "percent"})
    return raw, summary


def tighten_y_axis(ax, padding=.03):
    """Fit all plotted values, excluding decorative guides."""
    from matplotlib.container import BarContainer
    from matplotlib.ticker import MaxNLocator
    values = []
    for line in ax.lines:
        # axvline/axhline use mixed data/axes transforms. Their reference
        # coordinates must not force the visible data range to include 0 or 1.
        if line.get_visible() and line.get_transform() == ax.transData:
            values.extend(float(v) for v in line.get_ydata(orig=False) if math.isfinite(float(v)))
    for collection in ax.collections:
        if collection.get_visible():
            values.extend(float(v) for v in collection.get_datalim(ax.transData).intervaly
                          if math.isfinite(float(v)))
    bars = [container for container in ax.containers if isinstance(container, BarContainer)]
    for container in bars:
        for rectangle in container.patches:
            if rectangle.get_visible():
                values.extend((float(rectangle.get_y()), float(rectangle.get_y() + rectangle.get_height())))
    values = [v for v in values if math.isfinite(v)]
    if not values:
        return None
    low, high = min(values), max(values)
    margin = padding * (high - low) if high > low else max(abs(low) * .01, .01)
    limits = (low - margin, high + margin)
    ax.set_ylim(*limits)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    return {"data_min": low, "data_max": high, "y_min": limits[0], "y_max": limits[1],
            "bar_baseline_included": bool(bars)}


def configure_y_axis(ax, figure, panel):
    limits = tighten_y_axis(ax)
    requested = Y_LIMITS.get(figure, {}).get(panel)
    if requested is not None:
        if (not isinstance(requested, (tuple, list)) or len(requested) != 2
                or any(v is not None and not finite(v) for v in requested)):
            raise ValueError(f"Y_LIMITS[{figure!r}][{panel!r}] must be None or (lower, upper)")
        low, high = [auto if bound is None else float(bound)
                     for bound, auto in zip(requested, ax.get_ylim())]
        if low >= high:
            raise ValueError(f"Y_LIMITS[{figure!r}][{panel!r}] requires lower < upper")
        ax.set_ylim(low, high)
    if limits is not None:
        low, high = map(float, ax.get_ylim())
        limits.update(y_min=low, y_max=high, mode="manual" if requested is not None else "auto",
                      clips_plotted_extent=low > limits["data_min"] or high < limits["data_max"],
                      bar_baseline_visible=not limits["bar_baseline_included"] or low <= 0 <= high)
    return limits


class Paper:
    def __init__(self, runs, out, window, group_steps=DEFAULT_GROUP_STEPS):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({
            "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
            "axes.titleweight": "bold", "axes.titlelocation": "left",
            "axes.spines.top": False, "axes.spines.right": False,
            "axes.edgecolor": "#8D98A3", "axes.linewidth": .65,
            "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
            "ytick.color": INK, "legend.frameon": False, "legend.fontsize": 8,
            "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
            "savefig.dpi": 350, "axes.axisbelow": True,
        })
        self.plt, self.runs, self.out, self.window = plt, runs, Path(out), window
        self.ours = [r for r in runs if r.algo == "gigpo"]
        self.group_steps = tuple(group_steps)
        self.group_size_rows, self.group_size_summary = [], []
        # The shared background uses an unstitched reference schedule;
        # smoothing continues to use each run's own phase boundaries.
        self.phase_reference = next((r for r in self.ours if r.phases and not r.breaks), self.ours[0])
        self.rows, self.captions, self.written = [], [], []
        self.axis_limits = []
        self.summary_rows = []
        self.out.mkdir(parents=True, exist_ok=True)
        from matplotlib.backends.backend_pdf import PdfPages
        self.main_pdf = PdfPages(self.out / "main_figures.pdf")

    def figure(self, ncols=2, nrows=1):
        fig, axes = self.plt.subplots(nrows, ncols, figsize=(7.0, 2.8*nrows), squeeze=False)
        for ax in axes.flat:
            ax.grid(axis="y", color="#E5E9ED", linewidth=.55)
            ax.tick_params(length=3, width=.6)
        return fig, list(axes.flat)

    def phases(self, ax, run, reference=None):
        xmax = max(run.metrics, default=256)
        for i, phase in enumerate(shading_phases(reference or self.phase_reference)):
            left = max(0, phase["start"] - .5) if i else 0
            right = min(xmax, phase["end"] + .5)
            if right <= left:
                continue
            ax.axvspan(left, right, facecolor=PHASE_FILLS[i % 2], edgecolor="none", zorder=0)
            ax.text((left + right) / 2, 1.025, phase["name"],
                    transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=7.5, color="#8B8983", clip_on=False)
        if any(r.breaks for r in self.ours):
            ax.axvline(32.5, color="#B5BEC7", lw=.5, ls=":", zorder=1)
        ax.set_xlim(0, xmax)
        ax.set_xticks([0, 64, 128, 192, 256])
        ax.set_xlabel("Optimizer update")

    def phase_caption(self, reference=None):
        selected_only = reference is not None
        reference = reference or self.phase_reference
        if not reference.phases:
            return ""
        seeds = str(reference.seed) if selected_only else ", ".join(str(r.seed) for r in self.ours if r.phases == reference.phases)
        ranges = "; ".join(f"{p['name']}: {p['start']}–{p['end']}" for p in shading_phases(reference))
        note = f" Background shading shows the curriculum for GiGPO seeds {seeds} (updates {ranges})."
        if selected_only:
            return note
        for run in self.ours:
            if run.phases == reference.phases:
                continue
            changes = ", ".join(f"{b['name']} at {b['start']}" for a, b in zip(run.phases, run.phases[1:])
                                if a["name"] != b["name"])
            if changes:
                note += f" GiGPO seed {run.seed} enters {changes} on its displayed timeline."
        return note

    def curve(self, ax, run, values, key, scale=1.0, raw=True, color=None):
        vals = {s: v*scale for s, v in values.items() if finite(v)}
        sm = smooth(run, vals, self.window)
        color = color or COLORS[run.seed]
        for part in segments(run, vals):
            if raw:
                ax.plot(part, [vals[s] for s in part], lw=.3, alpha=.14,
                        color=color, zorder=2)
            ax.plot(part, [sm[s] for s in part], lw=.95,
                    color=color, ls="-", zorder=3)
        self.record_curve(run, vals, sm, key, scale)

    def record_curve(self, run, vals, sm, key, scale):
        for s, v in vals.items():
            self.rows.append({"figure": self.current, "panel_metric": key, "run": run.name,
                              "step": s, "value": v, "display_value": sm[s],
                              **provenance(run, s),
                              "unit": "percent" if scale == 100 else ("native" if scale == 1 else f"native x {scale}")})
            if key == "terminal_reward":
                self.rows[-1]["source_field"] = "monitor_steps.jsonl:behaviour.terminal_mean"

    def algorithm_curve(self, ax, algo, key, scale):
        runs = [r for r in self.runs if r.algo == algo]
        if not runs:
            return
        self.mean_curve(ax, runs, [metric(r, key) for r in runs], key, scale, algo)

    def mean_curve(self, ax, runs, series, key, scale, algo="gigpo", color=None):
        vals = [{s: v*scale for s, v in values.items()} for values in series]
        smoothed, summary = aggregate_series(runs, vals, self.window)
        for run, raw, sm in zip(runs, vals, smoothed):
            self.record_curve(run, raw, sm, key, scale)
        label, default_color, linestyle = ALGORITHM_STYLES[algo]
        color = color or default_color
        for part in aggregate_segments(runs, summary):
            ax.plot(part, [summary[s]["mean"] for s in part], color=color,
                    ls=linestyle, lw=.95, zorder=3)
        for step, stats in summary.items():
            self.summary_rows.append({"figure": self.current, "panel_metric": key,
                                      "algorithm": label, "step": step, **stats,
                                      "unit": "percent" if scale == 100 else ("native" if scale == 1 else f"native x {scale}")})

    def legend(self, fig, all_runs=False, algorithms=False):
        from matplotlib.lines import Line2D
        handles = [Line2D([0], [0], color=COLORS[r.seed], lw=1.0,
                         label=f"Seed {r.seed}")
                   for r in self.ours]
        if all_runs:
            handles = [Line2D([0], [0], color=RUN_COLORS[r.algo][r.seed], lw=1.0,
                             ls="-", label=f"{ALGORITHM_STYLES[r.algo][0]} · Seed {r.seed}")
                       for r in sorted(self.runs, key=lambda r: (r.seed, r.algo))]
        if algorithms:
            present = {r.algo for r in self.runs}
            handles = [Line2D([0], [0], color=color, lw=1.0, ls=style, label=label)
                       for algo, (label, color, style) in ALGORITHM_STYLES.items() if algo in present]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .015),
                   ncol=3 if all_runs and not algorithms else len(handles),
                   handlelength=2.2, columnspacing=1.6)

    def save(self, fig, stem, caption, footnote="", all_runs=False, legend=True, algorithms=False, phase_reference=None):
        manual, cropped, cut_baselines = [], [], []
        for index, ax in enumerate(fig.axes):
            letter = chr(ord("a") + index)
            limits = configure_y_axis(ax, stem, letter)
            if limits is not None:
                self.axis_limits.append({"figure": stem, "panel": index + 1, "title": ax.get_title(loc="left"), **limits})
                if limits["mode"] == "manual":
                    manual.append(letter)
                if limits["clips_plotted_extent"]:
                    cropped.append(letter)
                if not limits["bar_baseline_visible"]:
                    cut_baselines.append(letter)
        caption += (" Y-axis limits can be set per panel in Y_LIMITS. Panels without a manual setting fit "
                    "all plotted values with a 3% margin. "
                    "Actual ranges are recorded in manifest.json.")
        if manual:
            caption += f" Panels {', '.join(manual)} use manually specified y-axis limits."
        if cropped:
            caption += (f" Panels {', '.join(cropped)} are zoomed views: plotted values outside the axis "
                        "limits are clipped in the figure; complete values remain in the CSV exports.")
        if cut_baselines:
            caption += f" The zero bar baseline is outside the displayed range in panels {', '.join(cut_baselines)}."
        if stem.startswith("main_") or stem == "appendix_03_algorithm_diagnostics":
            caption += self.phase_caption(phase_reference)
            caption += (" Curves connect successive available plotted values with straight segments across "
                        "phase boundaries, source joins, and internal missing-update gaps. These visual connections "
                        "add no observations to the exported data; curves are not "
                        "extended before their first or beyond their last observation.")
        caption += " No confidence bands or error bars are drawn."
        if legend:
            self.legend(fig, all_runs, algorithms)
        bottom = .09 if len(fig.axes) <= 2 else .07
        if all_runs and not algorithms:
            bottom = .12
        fig.tight_layout(rect=(0, bottom, 1, .98), w_pad=2.0, h_pad=2.4)
        # Explanatory details belong in the publication caption, leaving the
        # figure compact and preventing notes from colliding with its legend.
        for ext in ("pdf", "png", "svg"):
            fig.savefig(self.out / f"{stem}.{ext}", facecolor="white", bbox_inches="tight", pad_inches=.06)
        if stem.startswith("main_"):
            self.main_pdf.savefig(fig, facecolor="white", bbox_inches="tight", pad_inches=.06)
        self.plt.close(fig)
        rows = [r for r in self.rows if r["figure"] == stem]
        if rows:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            with (self.out / f"{stem}.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, keys)
                w.writeheader()
                w.writerows(rows)
        summaries = [r for r in self.summary_rows if r["figure"] == stem]
        if summaries:
            with (self.out / f"{stem}_summary.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, list(summaries[0]))
                w.writeheader()
                w.writerows(summaries)
        self.captions.append(f"## {stem}\n\n{caption}\n")
        self.written.append(stem)
        print(f"Wrote {stem}", flush=True)

    def learning(self):
        self.current = "main_01_learning"
        fig, axes = self.figure()
        for ax, key, title, ylabel, scale in zip(axes,
                ["episode/success_rate", "terminal_reward"],
                ["a  Training task success", "b  Terminal reward"],
                ["Successful episodes (%)", "Mean terminal reward"], [100, 1]):
            self.phases(ax, self.ours[0])
            for algo in ("grpo", "gigpo"):
                self.algorithm_curve(ax, algo, key, scale)
            ax.set_title(title, pad=23)
            ax.set_ylabel(ylabel)
        self.save(fig, self.current,
            "Training task success and mean terminal reward for three GiGPO and three GRPO runs. "
            "In panels (a–b), blue solid lines denote GiGPO and orange solid lines denote GRPO. "
            "Success uses the environment's episode_won definition. Terminal reward is behaviour.terminal_mean "
            "from monitor_steps.jsonl: the mean of episode metrics.terminal_reward, excluding step_reward_sum. "
            f"Each run is first smoothed using a trailing {self.window}-update mean, reset at its own curriculum boundaries, source joins, and missing updates. "
            "Lines show equal-weight means across the three smoothed runs. Individual run curves are retained "
            "in the appendix diagnostics; raw and smoothed run values accompany these panels in CSV. "
            "Task mix and budgets change across curriculum phases, so early-to-late differences are "
            "descriptive training outcomes rather than controlled estimates of generalization. "
            "GiGPO seed 1 joins 32 original updates to continuation updates 1–224, relabeled 33–256. "
            "In panel (a), GiGPO update 200 has no computed aggregate because seed 2 lacks trainer metrics; "
            "the curve connects the neighboring estimates. Panel (b) uses the independently logged terminal "
            "reward, which is available at all 256 displayed updates for all six runs. "
            "Only updates observed in all three runs are summarized.",
            "Equal-weight mean across three runs per algorithm.", algorithms=True)

    def credit(self):
        self.current = "main_02_step_credit"
        runs = sorted(self.ours, key=lambda r: r.seed)
        if [run.seed for run in runs] != [1, 2, 3]:
            raise ValueError("The step-credit mechanism figure requires GiGPO seeds 1, 2, and 3")
        self.group_size_rows, self.group_size_summary = aggregate_group_distributions(runs, self.group_steps)
        corrected = sum("AS_nonzero_share" in row.get("original_credit", {})
                        for run in runs for row in run.monitor.values())
        fig = self.plt.figure(figsize=(7.0, 5.6))
        layout = fig.add_gridspec(2, 2, height_ratios=(1, 1.1))
        axes = [fig.add_subplot(layout[0, 0]), fig.add_subplot(layout[0, 1]),
                fig.add_subplot(layout[1, :])]
        for ax in axes:
            ax.grid(axis="y", color="#E5E9ED", linewidth=.55)
            ax.tick_params(length=3, width=.6)
        for ax in axes[:2]:
            self.phases(ax, runs[0])
            ax.set_xticks(range(0, 257, 32))
            ax.tick_params(axis="x", labelsize=7)
        self.mean_curve(axes[0], runs, [monitor(r, "credit", "AS_nonzero_share") for r in runs],
                        "AS_nonzero_share", 100)
        shared = []
        for run in runs:
            denominator = monitor(run, "credit", "anchor_groups_distinct")
            numerator = monitor(run, "credit", "anchor_groups_collided")
            shared.append({s: numerator[s] / denominator[s] for s in numerator if denominator.get(s, 0) > 0})
        self.mean_curve(axes[1], runs, shared, "shared_anchor_group_fraction", 100)
        axes[0].set_title("a  Step-level credit availability", pad=23)
        axes[0].set_ylabel(r"Rows with $A^S \ne 0$ (%)")
        axes[1].set_title("b  Repeated anchor groups", pad=23)
        axes[1].set_ylabel("Anchor groups ≥2 (%)")
        axes[0].text(.04, .08, "GiGPO · 3-seed mean", transform=axes[0].transAxes,
                     fontsize=7, color=ALGORITHM_STYLES["gigpo"][1])
        snapshots = [[row for row in self.group_size_summary if row["step"] == step]
                     for step in self.group_steps]
        width = .82 / len(snapshots)
        colors = self.plt.get_cmap("viridis")
        for i, (step, snapshot) in enumerate(zip(self.group_steps, snapshots)):
            x = [j + (i - (len(snapshots) - 1) / 2) * width for j in range(len(GROUP_SIZE_BINS))]
            axes[2].bar(x, [row["mean"] for row in snapshot], width=width,
                        color=colors(.12 + .76 * i / max(1, len(snapshots) - 1)),
                        edgecolor="white", linewidth=.2,
                        label=f"Step {step}", zorder=3)
        axes[2].set_title("c  Step-level group-size distribution", pad=10)
        axes[2].set_ylabel("Anchor groups (%)")
        axes[2].set_xlabel("Group size")
        axes[2].set_xticks(range(len(GROUP_SIZE_BINS)), [b[0] for b in GROUP_SIZE_BINS], fontsize=8)
        axes[2].set_xlim(-.65, len(GROUP_SIZE_BINS) - .35)
        axes[2].legend(loc="upper right", ncol=4, fontsize=7, columnspacing=.8, handlelength=1.4,
                       title="Optimizer update · 3-seed mean", title_fontsize=7)
        for suffix, rows in (("group_sizes", self.group_size_rows), ("group_sizes_summary", self.group_size_summary)):
            with (self.out / f"{self.current}_{suffix}.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        self.save(fig, self.current,
            "Step-level credit mechanism: equal-weight averages of GiGPO seeds 1, 2, and 3 in all three panels. "
            "(a) The share of recorded rows with "
            "nonzero A^S, excluding padding duplicates. Complete gigpo_groups.jsonl records supply the recorded "
            "A^S values and the verified #pad<row> identities; these reproduce the monitor's intended denominator. "
            "(b) The restored proportion of anchor groups with ≥2 occurrences, using the original "
            "credit.anchor_groups_collided / credit.anchor_groups_distinct definition, including logged padding "
            "singletons in its denominator. This preserves the previous per-run values exactly. "
            f"For (a–b), each run is first smoothed with the existing trailing {self.window}-update mean, reset "
            "at its own phase changes, source join, and missing observations. The line averages the three "
            "smoothed runs. "
            "Only updates observed in all three runs are summarized. "
            f"(c) Group-size distributions at displayed updates {', '.join(map(str, self.group_steps))}, "
            "chosen explicitly rather than by performance. The default checkpoints use the same update "
            "numbers as GiGPO Figure 5 (10, 75, 140), plus our final update 256; these are not matched "
            "sample budgets or rescaled training progress across papers. All snapshots share "
            "one axis and the same bins (sizes 1–9, 10–49, and ≥50), following the diagnostic in GiGPO Figure 5 "
            "(https://arxiv.org/html/2505.10978v1). Each run's bin count is divided by its own number of "
            "non-padding anchor groups, then these percentages are averaged equally across the three seeds; "
            "group counts are not pooled. Every per-run and mean distribution sums to 100%. Bars use exact "
            "unsmoothed snapshots without error bars. "
            "Verified padding-only singleton groups are removed from size 1 and the distribution denominator, "
            "as in the preceding distribution revision. Therefore (b) is not exactly the complement of the "
            "singleton bin in (c): (b) retains its original logged denominator. Raw values, counts, source "
            "mappings, and means are exported without clipping. Repeated "
            "occurrences need not come from distinct trajectories and do not by themselves establish improved outcomes. "
            f"{corrected} original monitor A^S percentages were corrected from complete group records; "
            "the originals and their source fields remain in audit.json.",
            legend=False)

    def stability(self):
        self.current = "main_03_optimization"
        fig, axes = self.figure()
        for ax, key, title, ylabel in zip(axes,
                ["actor/entropy_loss", "actor/ppo_kl"],
                ["a  entropy", "b  Approximate update KL"],
                ["policy entropy", r"Approximate update KL ($\times10^{-3}$)"]):
            self.phases(ax, self.ours[0])
            for algo in ("grpo", "gigpo"):
                self.algorithm_curve(ax, algo, key, scale=1000 if key.endswith("ppo_kl") else 1)
            ax.set_title(title, pad=23)
            ax.set_ylabel(ylabel)
            if key.endswith("ppo_kl"):
                ax.axhline(0, color="#C5CED7", lw=.7)
        skip_notes = []
        for algo, (label, _, _) in ALGORITHM_STYLES.items():
            values = [metric(r, "actor/step_skipped_nonfinite") for r in self.runs if r.algo == algo]
            n = sum(len(v) for v in values)
            flagged = sum(sum(x > 0 for x in v.values()) for v in values)
            skip_notes.append(f"{label}: {flagged} of {n} logged updates")
        self.save(fig, self.current,
            "Policy entropy and approximate old-policy/new-policy KL for GiGPO and GRPO. "
            "Both methods use solid lines: blue for GiGPO and orange for GRPO. "
            f"Each run is smoothed separately with a trailing {self.window}-update mean, reset at its own phase boundaries, source joins, and missing updates. "
            "Lines show equal-weight means across three runs. Only updates observed in all three runs are summarized; "
            "GiGPO update 200 has no computed estimate; the curve connects the neighboring estimates. "
            "The sampled KL estimator may be slightly negative. This is distinct from KL to the frozen SFT "
            "reference, reported in the raw export. "
            f"Positive nonfinite-skip flags: {'; '.join(skip_notes)}. "
            "These measurements support a narrow claim of numerical stability, not generalization or clinical robustness.",
            "Equal-weight mean across three runs per algorithm.", algorithms=True)

    def validation(self, split):
        self.current = "appendix_01_validation_A" if split == "val" else "appendix_02_validation_B"
        fig, axes = self.figure(3, 2)
        panels = [("terminal_mean", "a  Terminal reward", "Mean terminal reward", 1),
                  ("dx_hit", "b  Diagnosis", "Diagnosis hit rate (%)", 100),
                  ("mm_recall", "c  Exposed mismatches", "Mismatch recall (%)", 100),
                  ("won", "d  Task success", "Successful episodes (%)", 100),
                  ("ook_recall", "e  OOK abstention", "Abstention recall (%)", 100),
                  ("over_abstain", "f  Answerable-case exits", "False exits (%)", 100)]
        for r in self.runs:
            data = getattr(r, split)
            summaries = {s: validation_summary(rows) for s, rows in data.items()}
            for ax, (key, title, ylabel, scale) in zip(axes, panels):
                vals = {s: v[key]*scale for s, v in summaries.items() if finite(v.get(key))}
                ax.plot(sorted(vals), [vals[s] for s in sorted(vals)],
                        color=RUN_COLORS[r.algo][r.seed], ls="-", marker=None, lw=.75, alpha=.9)
                for s, v in vals.items():
                    prov = provenance(r, s)
                    meta = (data[s][0].get("meta") or {}) if data[s] else {}
                    if "source_step" in meta:
                        prov["source_update"] = meta["source_step"]
                    if "source_paths" in meta:
                        prov["source_paths"] = " | ".join(meta["source_paths"])
                    self.rows.append({"figure": self.current, "panel_metric": key, "run": r.name,
                                      "step": s, "value": v, "n": summaries[s]["n"],
                                      **prov,
                                      "n_answer": summaries[s]["n_answer"],
                                      "n_exposed": summaries[s]["n_exposed"],
                                      "n_ook": summaries[s]["n_ook"],
                                      "n_terminal": summaries[s]["n_terminal"],
                                      "unit": "percent" if scale == 100 else "reward"})
        for ax, (key, title, ylabel, scale) in zip(axes, panels):
            ax.set_title(title)
            ax.set_ylabel(ylabel)
            ax.set_xlabel("Evaluated checkpoint")
            ax.set_xlim(0, 256)
            ax.set_xticks([0, 128, 256])
        self.save(fig, self.current,
            f"Available {'Val-A' if split == 'val' else 'Val-B'} trajectories within the displayed horizon, without smoothing, "
            "outcome-based checkpoint selection, or extrapolation. GiGPO seed 1 is uniformly limited to 256 combined updates. Lines connect observed evaluation checkpoints only; "
            "no values are imputed at the other algorithm's evaluation steps. Terminal reward averages "
            "finite metrics.terminal_reward over evaluation episodes and excludes step_reward_sum; "
            "diagnosis denominator is answer rows; mismatch denominator is exposed "
            "corrupt rows; abstention denominator is OOK rows; false exits use answer plus corrupt rows. "
            "All curves use solid lines without point markers; blue shades identify GiGPO runs and orange shades identify GRPO runs. "
            "GiGPO seed 1 uses the original 32 updates plus 224 continuation updates; its checkpoint coordinates follow that mapping. Available Val-B schedules differ "
            "and cannot establish a matched final-checkpoint ranking. Observed trajectories are shown without "
            "seed confidence bands; three runs with different initializations are not identical-initialization replicates.",
            "Available checkpoints within the displayed horizon; blue GiGPO / orange GRPO.", all_runs=True)

    def comparisons(self):
        self.current = "appendix_03_algorithm_diagnostics"
        fig, axes = self.figure(3, 2)
        panels = [("episode/success_rate", "a  Training success", "Success (%)", 100),
                  ("terminal_reward", "b  Terminal reward", "Mean terminal reward", 1),
                  ("actor/kl_loss", "c  Drift from the SFT reference", "Reference KL", 1),
                  ("actor/pg_clipfrac", "d  PPO clipping", "Clipped tokens (%)", 100),
                  ("actor/grad_norm_preclip", "e  Gradient before clipping", "Gradient norm", 1),
                  ("actor/grad_norm_postclip", "f  Gradient after clipping", "Gradient norm", 1)]
        for ax, (key, title, ylabel, scale) in zip(axes, panels):
            self.phases(ax, self.ours[0])
            for r in self.runs:
                self.curve(ax, r, metric(r, key), key, scale, raw=False, color=RUN_COLORS[r.algo][r.seed])
            ax.set_ylabel(ylabel)
            ax.set_title(title, pad=23)
            ax.set_xticks([0, 128, 256])
        self.save(fig, self.current,
            "Training and optimizer diagnostics for all six runs. Same phase-aware trailing smoothing "
            "as the main figures. All curves are solid, with blue shades for GiGPO and orange shades for GRPO. "
            "Raw source values and original update indices accompany every curve in CSV. "
            "Terminal reward uses behaviour.terminal_mean from monitor_steps.jsonl, excluding step_reward_sum. "
            "For seed 1's original 32 updates, actor/grad_norm supplies the equivalent pre-clipping norm; "
            "the post-clipping norm was not logged and is left blank. "
            "Seed 1 comprises two logged training segments with a join at update 32. The KL reference "
            "changes at that join. Adaptive curriculum realizations differ between runs.",
            f"Trailing {self.window}-update means. Raw values are included in the data export.", all_runs=True)

    def export(self):
        self.main_pdf.close()
        def safe(value):
            if isinstance(value, Path):
                return str(value)
            if isinstance(value, dict):
                return {str(k): safe(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [safe(v) for v in value]
            if isinstance(value, float) and not math.isfinite(value):
                return None
            return value
        evidence = {}
        for r in self.runs:
            vals = {split: {s: validation_summary(rows) for s, rows in getattr(r, split).items()}
                    for split in ("val", "valB")}
            desc = {}
            for key in ("episode/success_rate", "episode/reward/mean", "terminal_reward", "actor/entropy_loss",
                        "actor/ppo_kl", "actor/pg_clipfrac", "actor/step_skipped_nonfinite"):
                v = metric(r, key)
                end = max(r.metrics, default=0)
                early = [y for s, y in v.items() if 1 <= s <= 32]
                late = [y for s, y in v.items() if end-31 <= s <= end]
                desc[key] = {"n": len(v), "first32": st.mean(early) if early else None,
                             "last32": st.mean(late) if late else None,
                             "min": min(v.values(), default=None), "max": max(v.values(), default=None)}
            evidence[r.name] = {"algo": r.algo, "seed": r.seed, "paths": r.paths,
                               "knobs": r.knobs, "phases": r.phases, "warnings": r.warnings,
                               "metrics": r.metrics, "monitor": r.monitor, "validation": vals,
                               "descriptive_windows": desc, "source_segments": r.source_segments, "breaks": r.breaks}
        (self.out/"audit.json").write_text(json.dumps(safe(evidence), indent=2, allow_nan=False), encoding="utf-8")
        (self.out/"captions.md").write_text("# Training figures: publication captions\n\n" +
            "Three main figures emphasize observed training progress, active step credit, "
            "and numerical stability. These are distinct from held-out superiority.\n\n" + "\n".join(self.captions), encoding="utf-8")
        for p in self.out.glob("*.csv"):
            if p.stem in self.written:
                assert p.stat().st_size > 50
        (self.out/"manifest.json").write_text(json.dumps({"figures": self.written, "window": self.window,
            "smoothing": "trailing mean; reset at phase changes, source joins, and missing updates",
            "line_connections": "continuous straight segments between available values, including across phase/source boundaries and internal missing updates; no extrapolation or data imputation",
            "line_width_pt": .95,
            "y_axis_scaling": {"mode": "Y_LIMITS per-panel overrides applied after automatic plotted-data fit",
                               "padding_fraction": .03, "bars": "zero baseline included in auto-fit; manual cropping disclosed",
                               "overrides": Y_LIMITS, "clipping": "manual cropping is recorded per panel and disclosed in captions",
                               "reference_lines": "excluded from range estimation"},
            "axis_limits": self.axis_limits,
            "step_credit": {"seeds": [r.seed for r in sorted(self.ours, key=lambda r: r.seed)],
                            "aggregation": "equal-weight arithmetic mean of all three seeds in every panel",
                            "group_distribution_steps": self.group_steps,
                            "checkpoint_reference": "GiGPO Figure 5 update numbers 10, 75, 140, plus our update 256; no cross-paper budget equivalence implied",
                            "group_size_bins": [b[0] for b in GROUP_SIZE_BINS],
                            "as_denominator": "non-padding rows at each update",
                            "anchor_fraction": "logged anchor_groups_collided / anchor_groups_distinct; original denominator retained",
                            "distribution_denominator": "non-padding anchor groups per seed at each update; percentages averaged, counts not pooled",
                            "padding": "verified padding-only singleton groups removed",
                            "group_size_csv": "main_02_step_credit_group_sizes.csv",
                            "group_size_summary_csv": "main_02_step_credit_group_sizes_summary.csv",
                            "curve_summary_csv": "main_02_step_credit_summary.csv",
                            "shading": "shared reference curriculum; per-run smoothing uses each run's own phases"},
            "phase_shading": {"reference_run": self.phase_reference.name,
                              "phases": safe(self.phase_reference.phases), "fills": PHASE_FILLS},
            "seed1_mapping": safe(next((r.source_segments for r in self.ours if r.seed == 1), [])),
            "source_code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in (Path(__file__), Path(__file__).with_name("training_paper_data.py"))},
            "terminal_reward": {"training_source": "monitor_steps.jsonl:behaviour.terminal_mean",
                                "validation_source": "episode metrics.terminal_reward",
                                "definition": "mean terminal reward; excludes step_reward_sum"},
            "uncertainty": {"shown": False, "bands": False, "error_bars": False,
                            "summary_csv": "across-run summary statistics retained for reproducibility only; not drawn",
                            "exported_ci_formula": "mean +/- t(0.975, n-1) * sample_sd / sqrt(n)",
                            "independent_units": "runs", "smoothing_precedes_aggregation": True,
                            "coverage": "only updates observed in every run of the algorithm",
                            "appendix_figures": "individual runs"},
            "main_figure_count": sum(x.startswith("main_") for x in self.written)}, indent=2), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--telemetry-root", type=Path)
    source.add_argument("--run", action="append", help="name=telemetry path; repeat a name to merge continuations")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--appendix", action="store_true", help="Also render three complete appendix figures")
    parser.add_argument("--main-figs", default="1,2,3", help="Subset of the three main figures")
    parser.add_argument("--seed1-prefix", type=Path, help="Original 32-step seed 1 telemetry to prepend")
    parser.add_argument("--group-steps", default=",".join(map(str, DEFAULT_GROUP_STEPS)),
                        help="Two to eight displayed updates for three-seed group-size comparisons; default 10,75,140,256")
    args = parser.parse_args(argv)
    if args.window < 1:
        parser.error("--window must be positive")
    try:
        group_steps = tuple(int(x) for x in args.group_steps.split(","))
    except ValueError:
        parser.error("--group-steps requires integer updates")
    if not 2 <= len(group_steps) <= 8 or list(group_steps) != sorted(set(group_steps)) or group_steps[0] < 1:
        parser.error("--group-steps requires two to eight distinct increasing positive updates")
    try:
        wanted = {int(x) for x in args.main_figs.split(",")}
    except ValueError:
        parser.error("--main-figs must contain comma-separated integers")
    if not wanted or not wanted <= {1, 2, 3}:
        parser.error("--main-figs must be a nonempty subset of 1,2,3")
    if args.telemetry_root:
        runs = discover_runs(args.telemetry_root)
    else:
        grouped = {}
        for spec in args.run:
            name, sep, path = spec.partition("=")
            if not sep or not name or not path:
                parser.error("--run requires name=path")
            grouped.setdefault(name, []).append(Path(path))
        runs = []
        for name, paths in grouped.items():
            run = load_run(paths)
            run.name = name
            runs.append(run)
        if len({(r.algo, r.seed) for r in runs}) != len(runs):
            parser.error("Duplicate algorithm/seed; repeat the same --run name to merge continuation segments")
    if not runs or not any(r.algo == "gigpo" for r in runs):
        parser.error("No GiGPO telemetry found")
    prefix = args.seed1_prefix
    if prefix is None and args.telemetry_root:
        candidate = args.telemetry_root.parent / "gigpo8b_first32_v6b_seed1" / "telemetry"
        if candidate.is_dir():
            prefix = candidate
    if prefix is not None:
        matches = [r for r in runs if r.algo == "gigpo" and r.seed == 1]
        if len(matches) != 1:
            parser.error("--seed1-prefix requires exactly one GiGPO seed 1 continuation")
        runs = [stitch_seed1(r, prefix) if r is matches[0] else r for r in runs]
    for r in runs:
        print(f"Loaded {r.name}: {len(r.metrics)} trainer rows; Val-A {len(r.val)}, Val-B {len(r.valB)}", flush=True)
    paper = Paper(runs, args.out, args.window, group_steps)
    for n, fn in enumerate([paper.learning, paper.credit, paper.stability], 1):
        if n in wanted:
            fn()
    if args.appendix:
        paper.validation("val")
        paper.validation("valB")
        paper.comparisons()
    paper.export()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
