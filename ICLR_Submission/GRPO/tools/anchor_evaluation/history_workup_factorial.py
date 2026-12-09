"""Combine disjoint phase counts for the four GiGPO anchor arms on identical trajectories."""

from itertools import product
from pathlib import Path

import pandas as pd


ANALYSIS = Path(__file__).resolve().parents[4] / "analysis"
HISTORY = ANALYSIS / "history_granularity_ablation_20261209"
WORKUP = ANALYSIS / "workup_anchor_backoff_20261209"
OUT = ANALYSIS / "history_workup_factorial_20261209"
HISTORY_ARMS = ("exact_only", "overlap_2_of_3")
WORKUP_ARMS = ("v8", "v9")
BINS = ["one_rollout", "two_rollouts", "three_four_rollouts", "five_plus_rollouts"]
WORKUP_BINS = ["one_rollout_rows", "two_rollout_rows", "three_four_rollout_rows", "five_plus_rollout_rows"]
RATES = {
    "singleton_decision_fraction": ("one_rollout", "n"),
    "two_rollout_fraction": ("two_rollouts", "n"),
    "three_four_rollout_fraction": ("three_four_rollouts", "n"),
    "five_plus_rollout_fraction": ("five_plus_rollouts", "n"),
    "independent_decision_coverage": ("cross", "n"),
    "defining_mismatch": ("mismatch_sum", "rubric_group"),
    "training_weighted_purity": ("purity_sum", "rubric_group"),
    "nonzero_coverage": ("nz", "n"),
    "sign_agreement": ("aligned", "valid"),
    "combined_agreement_dx2": ("dx2_aligned", "dx2_valid"),
    "independent_reliable_coverage": ("independent_aligned", "n"),
}
COUNTS = list(dict.fromkeys(field for pair in RATES.values() for field in pair))


def compare(filename, strata):
    history = pd.read_csv(HISTORY / filename)
    workup = pd.read_csv(WORKUP / filename).rename(columns=dict(zip(WORKUP_BINS, BINS)))

    def phase(frame, stage, key):
        rows = frame.loc[(frame.phase == stage) & (frame.key == key)]
        rows = rows.set_index(strata)[COUNTS].sort_index()
        if rows.empty or not rows.index.is_unique:
            raise ValueError(f"Missing or duplicate {stage} strata for {key}")
        return rows

    expected = phase(workup, "all", "v8")
    conclusion = phase(workup, "conclusion", "v8")
    pd.testing.assert_frame_equal(conclusion, phase(workup, "conclusion", "v9"))
    output = []
    for h, w in product(HISTORY_ARMS, WORKUP_ARMS):
        parts = {
            "history": phase(history, "history", h),
            "workup": phase(workup, "workup", w),
            "conclusion": conclusion,
        }
        for stage, rows in parts.items():
            pd.testing.assert_index_equal(rows.index, expected.index)
            pd.testing.assert_series_equal(rows.n, phase(workup, stage, "v8").n)
        parts["all"] = parts["history"] + parts["workup"] + conclusion
        for field in ("n", "valid", "dx2_valid"):
            pd.testing.assert_series_equal(parts["all"][field], expected[field])
        for stage, counts in parts.items():
            output.append(counts.reset_index().assign(history_arm=h, workup_anchor=w, phase=stage))
    result = pd.concat(output, ignore_index=True)
    if not ((result[BINS].sum(axis=1) == result.n) & (result.one_rollout + result.cross == result.n)).all():
        raise ValueError("The unique-rollout bins do not partition the decisions")
    for metric, (num, den) in RATES.items():
        result[metric] = result[num] / result[den].where(result[den] > 0)
    return result[strata + ["history_arm", "workup_anchor", "phase", *COUNTS, *RATES]]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, strata in (
        ("metrics.csv", ["cohort", "algorithm", "split"]),
        ("by_seed.csv", ["algorithm", "variant", "seed", "stage", "split"]),
    ):
        compare(name, strata).to_csv(OUT / name, index=False)
