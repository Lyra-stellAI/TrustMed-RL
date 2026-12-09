"""Replay the exact pre-decision history fact-ID anchor used by no-gate v8 and v9."""

import hashlib
import json

import numpy as np
import pandas as pd

from all_phase_inputs import CACHE, MANIFEST, ROOT, stem
from all_phase_metrics import STATS, measure, normalized_episode
from all_phase_report import add_all, rates, rollup, scopes
from estimator import boundaries, candidate_moments, clinical_reference, factor
from history_anchor_facts import IDENTITY, attach_history_counts, load_history_facts
from workup_anchor_backoff import OUT as PREVIOUS

OUT = ROOT / "analysis/history_fact_id_anchor_20261209"
INDEX = ["algorithm", "variant", "seed", "stage", "key", "phase", "split"]
COHORT_INDEX = ["cohort", "algorithm", "key", "phase", "split"]
GROUP_SIZE = ["rows_per_group", "rollouts_per_group"]
COUNTS = STATS + [
    "groups",
    "singleton_groups",
    "episodes_independent_aligned",
    "two_rollout_decisions",
    "three_four_rollout_decisions",
    "five_plus_rollout_decisions",
]


def replay(chunk, bank, run, histograms):
    f = chunk.sort_values(["visit", "roll", "ordinal"], ignore_index=True)
    visit, roll = f.visit.to_numpy(), f["roll"].to_numpy()
    returns = f.rtg.to_numpy()[:, None]
    (support, mean, sd, ptr, pairs), starts, defining = clinical_reference(
        f, bank, returns
    )
    ref = ((returns - mean) / sd)[:, 0]
    episodes = factor(visit, roll)
    stage = "warm_start" if f.checkpoint.iat[0] < 0 else "training"
    hold = f.holdout.to_numpy()
    for name, field in (
        ("asks_archived", "v8"),
        ("fact_count", "facts_n"),
        ("exact_fact_ids", "fact_anchor"),
    ):
        groups = factor(visit, f[field])
        order = np.argsort(groups, kind="stable")
        _, step, _, size, distinct, purity, mismatch = candidate_moments(
            order,
            boundaries(groups[order]),
            roll,
            returns,
            starts,
            defining,
            ptr,
            pairs,
        )
        metrics = measure(
            f,
            step[:, 0],
            ref,
            support,
            f.episode.to_numpy(),
            size,
            distinct,
            purity,
            mismatch,
            False,
            1.0 if stage == "warm_start" else 1.2,
        )
        for phase, active in (
            ("history", np.ones(len(f), bool)),
            ("history_after_opening", f.ordinal.to_numpy() > 0),
        ):
            for split, mask in (
                ("development", active & ~hold),
                ("holdout", active & hold),
            ):
                subset = np.flatnonzero(mask)
                if not subset.size:
                    continue
                _, first, frequencies = np.unique(
                    groups[subset], return_index=True, return_counts=True
                )
                leaders = subset[first]
                stratum = dict(
                    algorithm=run["algorithm"],
                    variant=run["variant"],
                    seed=run["seed"],
                    stage=stage,
                    key=name,
                    phase=phase,
                    split=split,
                )
                sizes = pd.DataFrame(
                    dict(
                        rows_per_group=size[leaders],
                        rollouts_per_group=distinct[leaders],
                        decisions=frequencies,
                    )
                )
                hist = sizes.groupby(GROUP_SIZE, sort=False).decisions.agg(
                    groups="size", decisions="sum"
                )
                histograms.append(hist.reset_index().assign(**stratum))
                counts = metrics.loc[mask].sum().to_dict()
                counts.update(
                    episodes=len(np.unique(episodes[mask])),
                    episodes_aligned=len(
                        np.unique(episodes[mask & metrics.aligned.to_numpy()])
                    ),
                    episodes_independent_aligned=len(
                        np.unique(
                            episodes[mask & metrics.independent_aligned.to_numpy()]
                        )
                    ),
                    groups=len(first),
                    singleton_groups=int((distinct[leaders] == 1).sum()),
                    two_rollout_decisions=int((distinct[mask] == 2).sum()),
                    three_four_rollout_decisions=int(
                        ((distinct[mask] >= 3) & (distinct[mask] <= 4)).sum()
                    ),
                    five_plus_rollout_decisions=int((distinct[mask] >= 5).sum()),
                )
                yield {**stratum, **counts}


def run_one(run, histograms):
    name = stem(run)
    f = pd.read_parquet(CACHE / f"{name}.parquet")
    f["episode"] = normalized_episode(f)[0]
    f["verified_count"] = attach_history_counts(f, run)
    history = f[f.phase == 0]
    known = load_history_facts(run)
    history = history.merge(
        known, on=IDENTITY + ["case", "checkpoint"], how="left", validate="1:1"
    )
    if len(history) != len(known) or history.fact_anchor.isna().any():
        raise ValueError(
            f"Missing or misaligned pre-decision history anchors for {name}"
        )
    np.testing.assert_array_equal(history.facts_n, history.verified_count)
    history["holdout"] = history.case.map(
        {
            c: int.from_bytes(hashlib.sha256(c.encode()).digest()[:4], "big") % 5 == 0
            for c in history.case.unique()
        }
    )
    with np.load(CACHE / f"{name}-observations.npz") as archive:
        bank = dict(archive)
    result = []
    for _, chunk in history.groupby(history.checkpoint // 32, sort=True):
        result.extend(replay(chunk, bank, run, histograms))
    print(name, len(history), "history decisions", flush=True)
    return result


def summarize(rows, histograms):
    by_seed = rollup(add_all(pd.DataFrame(rows), "split"), INDEX, COUNTS)
    totals = rollup(scopes(by_seed), COHORT_INDEX, COUNTS)
    prior = pd.read_csv(PREVIOUS / "metrics.csv")
    on = ["cohort", "algorithm", "phase", "split"]
    for current, previous in (("asks_archived", "v8"), ("fact_count", "fact_count")):
        controls = prior[
            prior.key.eq(previous) & prior.phase.isin(totals.phase.unique())
        ]
        matched = totals[totals.key.eq(current)].merge(
            controls,
            on=on,
            how="outer",
            validate="1:1",
            indicator=True,
            suffixes=("", "_prior"),
        )
        if not matched._merge.eq("both").all():
            raise ValueError("Missing historical reference stratum")
        # The earlier fact-count variant suppressed estimates with one distinct rollout.
        fields = ["episodes", "n", "cross", "valid", "independent_aligned"]
        for field in fields + (["aligned"] if current == "asks_archived" else []):
            np.testing.assert_array_equal(matched[field], matched[field + "_prior"])
    OUT.mkdir(exist_ok=True, parents=True)
    hist = rollup(
        scopes(add_all(pd.concat(histograms, ignore_index=True), "split")),
        COHORT_INDEX + GROUP_SIZE,
        ["groups", "decisions"],
    )
    check = rollup(hist, COHORT_INDEX, ["groups", "decisions"]).merge(
        totals, on=COHORT_INDEX, validate="1:1"
    )
    np.testing.assert_array_equal(check.decisions, check.n)
    np.testing.assert_array_equal(check.groups_x, check.groups_y)
    hist.sort_values(COHORT_INDEX + GROUP_SIZE).to_csv(
        OUT / "group_sizes.csv", index=False
    )
    for frame, name in ((totals, "metrics"), (by_seed, "by_seed")):
        frame = rates(frame)
        frame["singleton_decisions"] = frame.n - frame.cross
        frame["singleton_decision_fraction"] = frame.singleton_decisions / frame.n
        frame["singleton_group_fraction"] = frame.singleton_groups / frame.groups
        frame["independent_episode_reliable_coverage"] = (
            frame.episodes_independent_aligned / frame.episodes
        )
        np.testing.assert_array_equal(
            frame.n,
            frame.singleton_decisions
            + frame.two_rollout_decisions
            + frame.three_four_rollout_decisions
            + frame.five_plus_rollout_decisions,
        )
        frame.to_csv(OUT / f"{name}.csv", index=False)


if __name__ == "__main__":
    rows = []
    histograms = []
    for run in json.loads(MANIFEST.read_text())["runs"]:
        rows.extend(run_one(run, histograms))
    summarize(rows, histograms)
