"""Replay all candidate advantages on one or more complete, isolated behavior-policy seeds."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from estimator import (
    GAMMAS,
    KEYS,
    PROTOCOL,
    Production,
    boundaries,
    candidate_keys,
    candidate_moments,
    clinical_reference,
)

# isort: split
from anchor_rollouts import PHASES, feature_hashes


def sign(x):
    e = PROTOCOL["direction_epsilon"]
    return (x > e).astype(np.int8) - (x < -e).astype(np.int8)


def tally(
    step,
    episode,
    ref,
    ref_mean,
    support,
    minimum,
    mean,
    loo,
    size,
    independent,
    purity,
    mismatch,
    label,
    rubric,
    grouped,
):
    supported = support >= minimum
    r, s = sign(ref), sign(step)
    valid = supported & (r != 0)
    agreement = valid & (s == r)
    e, c, cr = sign(episode), sign(episode + step), sign(episode + ref)
    combined_valid = supported & (cr != 0)
    labelled = label != 0
    old_correct = labelled & (label == e)
    new_correct = labelled & (label == c)
    grouped_rows = grouped & (size > 1)
    has_purity = grouped_rows & rubric
    loo_avail = supported & np.isfinite(loo)
    return {
        "decisions": np.ones(len(step), np.uint8),
        "labelled": labelled,
        "positive_labels": label > 0,
        "negative_labels": label < 0,
        "any_group": grouped_rows,
        "cross": (independent >= 2),
        "nz": np.abs(step) > PROTOCOL["numeric_epsilon"],
        "material": s != 0,
        "same_roll_only_material": (s != 0) & (independent == 1),
        "rubric_group": has_purity,
        "purity_sum": np.where(has_purity, purity, 0),
        "mismatch_sum": np.where(has_purity, mismatch, 0),
        "supported": supported,
        "valid": valid,
        "aligned": agreement,
        "opposed": valid & (s == -r),
        "actual_zero": valid & (s == 0),
        "combined_valid": combined_valid,
        "combined_aligned": combined_valid & (c == cr),
        "combined_opposed": combined_valid & (c == -cr),
        "mae_n": supported & grouped,
        "mae_sum": np.where(supported & grouped, np.abs(mean - ref_mean), 0),
        "loo_n": loo_avail,
        "loo_mae_sum": np.where(loo_avail, np.abs(loo - ref_mean), 0),
        "as_mae_sum": np.where(supported, np.abs(step - ref), 0),
        "combined_mae_sum": np.where(supported, np.abs((episode + step) - (episode + ref)), 0),
        "beneficial": new_correct & ~old_correct,
        "harmful": old_correct & ~new_correct,
        "strict_beneficial": new_correct & (e == -label),
        "strict_harmful": old_correct & (c == -label),
        "label_aligned": new_correct,
        "label_baseline_aligned": old_correct,
    }


class Aggregator:
    def __init__(self, meta):
        tuples = pd.MultiIndex.from_frame(meta)
        self.codes, values = tuples.factorize(sort=False)
        self.keys = values.to_frame(index=False)
        self.keys.columns = meta.columns

    def sums(self, stats, **index):
        columns = {k: np.bincount(self.codes, weights=v, minlength=len(self.keys)) for k, v in stats.items()}
        return pd.concat([self.keys, pd.DataFrame(columns)], axis=1).assign(**index)


def load_inputs(stem, features, states):
    audit = json.loads((features / f"{stem}.json").read_text())
    if audit["feature_sha256"] != feature_hashes(features, stem):
        raise ValueError(f"Modified inputs for {stem}")
    f = pd.read_parquet(features / f"{stem}.parquet")
    s = pd.read_parquet(states / f"{stem}-states.parquet")
    for a, b in (("visit", "visit"), ("roll", "roll"), ("phase", "phase_index")):
        if not np.array_equal(f[a], s[b]):
            raise ValueError(f"Misaligned {a} at {stem}")
    if f.duplicated(["visit", "roll"]).all() or s.duplicated(["visit", "roll", "ordinal"]).any():
        raise ValueError("Decision identity is not unique")
    f = pd.concat([f, s.drop(columns=["visit", "roll", "phase_index"])], axis=1)
    f.sort_values(["visit", "phase", "roll", "ordinal"], inplace=True, ignore_index=True)
    return f, dict(np.load(features / f"{stem}-observations.npz")), audit


def group_tables(f, ids, size, independent, k):
    first = ~pd.Series(ids).duplicated().to_numpy()
    df = f.loc[first, ["phase_name", "split"]].copy()
    df["size"], df["unique_rollouts"] = size[first], independent[first]
    h = df.value_counts(sort=False).rename("groups").reset_index()
    return h.assign(key=k, decisions=h["size"] * h.groups)


def replay(stem, features, states, out, fork):
    f, bank, audit = load_inputs(stem, features, states)
    out = out / stem
    out.mkdir(exist_ok=True, parents=True)
    f["phase_name"] = np.array(PHASES)[f.phase]
    f["split"] = np.where(f.fold == 0, "holdout", "development")
    f["stage"] = np.select([f.checkpoint < 85, f.checkpoint < 170], ["early", "middle"], default="late")
    f["defining_held"] = np.any(bank["defining"] != 0, axis=1)[f.observation]
    remaining = (
        f.groupby(["visit", "roll"], sort=False).ordinal.transform("max").to_numpy() - f.ordinal.to_numpy()
    )
    returns = (
        f.terminal.to_numpy()[:, None] * np.power(GAMMAS[None, :], remaining[:, None])
        - 0.01 * f.cost.to_numpy()[:, None]
    )
    np.testing.assert_allclose(returns[:, 0], f["return"], atol=1e-12, rtol=0)
    production = Production(fork, f)
    stream = np.where(remaining == 0, f.terminal.to_numpy(), 0.0)
    primary_returns = production.discounted(stream, f.cost.to_numpy(), PROTOCOL["primary_gamma"])
    np.testing.assert_allclose(primary_returns, returns[:, 0], atol=2e-6, rtol=0)
    returns[:, 0] = primary_returns
    clinical, starts, dset = clinical_reference(f, bank, returns)
    support, refmean, scale, ptr, pairs = clinical
    ref = (returns - refmean) / scale
    episode = production.episode(
        f.terminal.to_numpy(np.float32) - np.float32(0.01) * f.cost.to_numpy(np.float32)
    )
    ids = candidate_keys(f, bank)
    label = f.action_label.to_numpy()
    rubric = f.has_rubric.to_numpy()
    ledger = f[
        [
            "case",
            "task",
            "checkpoint",
            "generation",
            "attempt",
            "visit",
            "roll",
            "turn",
            "ordinal",
            "phase_name",
            "split",
            "difficulty",
            "action_type",
            "has_rubric",
            "defining_held",
            "source",
            "byte_offset",
            "action_label",
        ]
    ].copy()
    ledger = ledger.assign(
        terminal_v5=f.terminal,
        local_penalty=-0.01 * f.cost,
        discounted_return=returns[:, 0],
        episode_advantage=episode,
        reference_rollouts=support,
        reference_baseline=refmean[:, 0],
        reference_step_advantage=ref[:, 0],
        reference_combined_advantage=episode + ref[:, 0],
    )
    base = f[["phase_name", "split"]]
    phase_agg, case_agg = Aggregator(base), Aggregator(f[["phase_name", "split", "case"]])
    slices = {
        k: Aggregator(f[["phase_name", "split", k]])
        for k in ("stage", "task", "difficulty", "action_type", "defining_held", "action_label")
    }
    summaries, cases, extras, hist, parity = [], [], [], [], {}
    n = len(f)
    threshold = PROTOCOL["primary_support"]
    for k in KEYS:
        if k == "K0":
            step = np.zeros_like(returns)
            mean = loo = np.full_like(returns, np.nan)
            size = independent = np.zeros(n, np.int32)
            purity = mismatch = np.full(n, np.nan)
        else:
            order = np.argsort(ids[k], kind="stable")
            mean, step, loo, size, independent, purity, mismatch = candidate_moments(
                order, boundaries(ids[k][order]), f.roll.to_numpy(), returns, starts, dset, ptr, pairs
            )
            # Every primary candidate row uses the production trainer output. Verify the
            # sufficient-statistics implementation before using it for gamma sensitivity.
            real = production.step(ids[k], returns[:, 0])
            error = float(np.max(np.abs(step[:, 0] - real)))
            if error > 2e-5:
                raise ValueError(f"{stem} {k} trainer disagreement {error}")
            parity[k] = error
            step[:, 0] = real
            hist.append(group_tables(f, ids[k], size, independent, k))
        ledger[k + "_step"] = step[:, 0].astype(np.float32)
        ledger[k + "_combined"] = (episode + step[:, 0]).astype(np.float32)
        if k in ("K3", "K4"):
            ledger[k + "_size"], ledger[k + "_rollouts"] = size, independent
        for j, gamma in enumerate(GAMMAS):
            for required in PROTOCOL["support_sensitivity"]:
                stats = tally(
                    step[:, j],
                    episode,
                    ref[:, j],
                    refmean[:, j],
                    support,
                    required,
                    mean[:, j],
                    loo[:, j],
                    size,
                    independent,
                    purity,
                    mismatch,
                    label,
                    rubric,
                    k != "K0",
                )
                idx = {"key": k, "gamma": gamma, "support": required}
                summaries.append(phase_agg.sums(stats, **idx))
                if j == 0 and required == threshold:
                    cases.append(case_agg.sums(stats, **idx))
                    for field, agg in slices.items():
                        extra = agg.sums(stats, **idx).rename(columns={field: "value"})
                        extras.append(extra.assign(slice=field, value=extra.value.astype(str)))
        print(stem, k, "completed", flush=True)
    pd.concat(summaries).to_parquet(out / "totals.parquet", index=False)
    pd.concat(cases).to_parquet(out / "case_totals.parquet", index=False)
    pd.concat(extras).to_parquet(out / "slice_totals.parquet", index=False)
    pd.concat(hist).to_csv(out / "group_sizes.csv", index=False)
    ledger.to_parquet(out / "decisions.parquet", index=False, compression="zstd")
    (out / "parity.json").write_text(
        json.dumps(
            {"rows": n, "primary_step_max_abs_error": parity, "inputs": audit["feature_sha256"]}, indent=2
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("features", "states", "out", "fork"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--models", nargs="+", required=True)
    a = p.parse_args()
    for stem in a.models:
        replay(stem, a.features, a.states, a.out, a.fork)


if __name__ == "__main__":
    main()
