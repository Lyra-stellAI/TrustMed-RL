"""Measure the step-level groups formed by a saved anchor selection on its original rollouts."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from anchor_rollouts import FEATURE_SCHEMA, PHASES, feature_hashes
from search_anchor_keys import describe, encode, feature_values

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


SIZE_BINS = [(str(n), n, n) for n in range(1, 10)] + [
    ("10–19", 10, 19), ("20–49", 20, 49), ("50+", 50, np.inf)]


def groups_for_seed(selection, model, directory):
    stem = f"{model['arm']}-{model['seed']}"
    if model["schema"] != FEATURE_SCHEMA or feature_hashes(directory, stem) != model["feature_sha256"]:
        raise ValueError(f"The features for {stem} differ from the ranked snapshot")
    frame = pd.read_parquet(directory / f"{stem}.parquet")
    pieces = []
    with np.load(directory / f"{stem}-observations.npz") as bank:
        for index, phase in enumerate(PHASES):
            turns = frame.loc[frame.phase == index]
            parts = selection["winners"][phase]["components"]
            key = encode(parts, feature_values(turns, phase, bank), len(turns)) if parts else 0
            # Each visit already belongs to one seed, update, generation, sampling attempt, case and task draw.
            keyed = turns[["visit", "retry", "roll", "fold"]].assign(anchor=key)
            groups = keyed.groupby(["visit", "retry", "anchor"], sort=False).agg(
                decisions_per_group=("roll", "size"), distinct_rollouts=("roll", "nunique"),
                fold=("fold", "first")).reset_index(drop=True)
            groups["split"] = np.where(groups.pop("fold") == 0, "holdout", "development")
            pieces.append(groups.assign(seed=model["seed"], phase=phase))
    result = pd.concat(pieces, ignore_index=True)
    if result.decisions_per_group.sum() != model["totals"]["eligible_turns"]:
        raise ValueError(f"Decision counts do not reconcile for {stem}")
    return result


def distribution(groups, column, bins):
    values = groups[column]
    rows = []
    for label, low, high in bins:
        members = groups.loc[values.between(low, high), "decisions_per_group"]
        rows.append((label, len(members), int(members.sum())))
    table = pd.DataFrame(rows, columns=["bin", "groups", "decisions"])
    table["group_share"] = table.groups / len(groups)
    table["decision_share"] = table.decisions / groups.decisions_per_group.sum()
    return table


def plot_histograms(sizes, rollouts, path):
    style = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
             "font.size": 10, "axes.spines.right": False, "axes.spines.top": False,
             "svg.fonttype": "none", "svg.hashsalt": "trustmed-anchor-groups"}
    with plt.rc_context(style):
        fig, axes = plt.subplots(2, 1, figsize=(8.3, 6.0), layout="constrained")
        for ax, table, title in zip(axes, (sizes, rollouts),
                                    ("Decision steps per group", "Distinct rollouts per group")):
            x = np.arange(len(table))
            ax.bar(x - .20, table.group_share, .38, label="Share of groups", color="#0F4D92")
            ax.bar(x + .20, table.decision_share, .38, label="Share of decisions", color="#D78A4A",
                   edgecolor="#8A4E28", linewidth=.5)
            ax.set(xticks=x, xticklabels=table.bin, ylabel="Share")
            ax.set_title(title, loc="left")
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.grid(axis="y", alpha=.18)
            ax.set_axisbelow(True)
            ax.margins(x=.015, y=.12)
        axes[0].legend(frameon=True, framealpha=1, facecolor="white", edgecolor="none", loc="upper left")
        fig.savefig(path, metadata={"Date": None})
        plt.close(fig)


def summary_line(label, groups):
    size, rolls = groups.decisions_per_group, groups.distinct_rollouts
    return (f"| {label} | {len(groups):,} | {size.sum():,} | {size.median():g} | "
            f"{size.quantile(.90, interpolation='higher'):g} | {size.max()} | {rolls.median():g} | "
            f"{size[rolls >= 2].sum() / size.sum():.2%} |")


def write_report(groups, sizes, rollouts, selection, out):
    winners = {phase: values["components"] for phase, values in selection["winners"].items()}
    arm = "GiGPO" if selection["arm"] == "gigpo" else "GRPO"
    parent_steps = sum(-source["effective_step_offset"] for model in selection["models"]
                       for source in model["sources"] if source["effective_step_offset"] < 0)
    parent = f", including {parent_steps} parent updates" if parent_steps else ""
    cumulative = groups.groupby("decisions_per_group").decisions_per_group.sum().cumsum()
    total = int(cumulative.iloc[-1])
    middle = [(total + 1) // 2, total // 2 + 1]
    decision_median = np.mean(cumulative.index.to_numpy()[cumulative.searchsorted(middle)])
    lines = ["# Distribution of step-level group sizes", "",
             f"The selected {arm} anchors form **{len(groups):,} groups** from **{total:,} "
             f"v5-eligible pre-action decisions** across {groups.seed.nunique()} seeds{parent}. "
             "Percentages pool counts across seeds. All comparisons stay within one case visit and training update.", "",
             f"The median group contains **{groups.decisions_per_group.median():g} decisions**. "
             f"When each decision gets one vote, the median size of its group is **{decision_median:g}**. "
             "Larger groups contain more of the training decisions.", "",
             "## How decisions are grouped", "",
             "Within each seed, the visit identifies the training update, generation, sampling attempt, case, task and task-specific seed. "
             "Decisions in that visit share a step group whenever their phase and all selected pre-action fields match.", ""]
    for phase in PHASES:
        fields = (["first attempt or retry"] if phase == "conclude" else []) + list(map(describe, winners[phase]))
        lines.append(f"- **{phase.capitalize()}** uses " + (" plus ".join(fields) or "the phase alone") + ".")
    workup = winners["workup"]
    if len(workup) == 1 and workup[0].startswith("written1["):
        categories = workup[0].split("[")[1].rstrip("]").replace("_", " ").split(",")
        example = f"The workup flags allow up to {2**len(categories)} states per visit."
        if len(categories) > 1:
            example += (f" For example, two workup decisions in the same visit with a written {categories[0].lower()} result "
                        "and all other selected flags clear share a group. Receiving the first written result in another "
                        "selected category moves the next decision to a different group.")
        lines += ["", example]
    lines += ["", f"Each visit supplies up to {groups.distinct_rollouts.max()} observed rollouts to a group. "
             "A rollout can revisit an anchor across turns. Every such decision contributes to group size. "
             "A training signal also requires a nonzero advantage and a decision in another rollout with a different legal action, "
             "a different v5 terminal reward and a different discounted return.", "",
             "![Distributions by decision count and distinct rollout count](group-sizes.svg)", "",
             "## Counts pooled across all eligible visits", "",
             "| Decision steps per group | Groups | Share of groups | Decisions | Share of decisions |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for item in sizes.itertuples(index=False):
        lines.append(f"| {item.bin} | {item.groups:,} | {item.group_share:.2%} | {item.decisions:,} | {item.decision_share:.2%} |")
    lines += ["", "## Groups by phase, seed and article split", "",
              "The median and 90th percentile count each group once. The final column counts decisions whose group contains another rollout.", "",
              "| Population | Groups | Decisions | Median steps | P90 steps | Max steps | Median distinct rollouts | Decisions with another rollout |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |", summary_line("All", groups)]
    for phase in PHASES:
        lines.append(summary_line(phase.capitalize(), groups[groups.phase == phase]))
    for seed, part in groups.groupby("seed", sort=True):
        lines.append(summary_line(f"Seed {seed}", part))
    for split, part in groups.groupby("split", sort=True):
        lines.append(summary_line(split.capitalize(), part))
    lines += ["", "## Number of distinct rollouts in each group", "",
              "| Distinct rollouts | Groups | Share of groups | Decisions | Share of decisions |",
              "| ---: | ---: | ---: | ---: | ---: |"]
    for item in rollouts.itertuples(index=False):
        lines.append(f"| {item.bin} | {item.groups:,} | {item.group_share:.2%} | {item.decisions:,} | {item.decision_share:.2%} |")
    lines += ["", "The exact joint counts are available by seed, phase and article split. "
              "Summing the group-count column counts each group once. Summing the decision-count column weights each group by its size. "
              "[Exact distribution](group-sizes.csv) · [Anchor selection and reward replay](report.md)", "",
              "To reproduce from the GRPO directory with the feature cache and saved selection, run", "",
              "```bash", 'python tools/anchor_group_sizes.py --features "$FEATURES" --selection "$RESULTS/selection.json"', "```", ""]
    (out / "group-sizes.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--selection", required=True, type=Path)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    groups = pd.concat([groups_for_seed(selection, model, args.features) for model in selection["models"]], ignore_index=True)
    out = args.selection.parent
    exact = groups.value_counts(["seed", "phase", "split", "decisions_per_group", "distinct_rollouts"],
                                sort=False).rename("group_count").reset_index()
    exact["decision_count"] = exact.decisions_per_group * exact.group_count
    exact.to_csv(out / "group-sizes.csv", index=False)
    sizes = distribution(groups, "decisions_per_group", SIZE_BINS)
    rolls = distribution(groups, "distinct_rollouts", [(str(n), n, n) for n in range(1, groups.distinct_rollouts.max() + 1)])
    plot_histograms(sizes, rolls, out / "group-sizes.svg")
    write_report(groups, sizes, rolls, selection, out)


if __name__ == "__main__":
    main()
