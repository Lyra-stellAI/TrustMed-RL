"""Verify restored v5 rows, compare production returns and test exact prior-order compatibility."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from estimator import (
    KEYS,
    PROTOCOL,
    Production,
    candidate_keys,
    clinical_reference,
    factor,
)
from replay import Aggregator, load_inputs, sign


def defining_pairs(f, bank, decisions, path):
    """Probability of discordance conditional on either member holding a defining finding."""
    aggregate = Aggregator(decisions[["split", "phase_name"]])
    _, annotation_sets = np.unique(bank["defining"], axis=0, return_inverse=True)
    observed = annotation_sets.ravel()[f.observation.to_numpy()]
    present = decisions.defining_held.to_numpy()
    tables = []
    for key, group in candidate_keys(f, bank).items():
        members = np.bincount(group)[group]
        state = factor(group, observed)
        same = np.bincount(state)[state]
        positive = np.bincount(group, weights=present)[group]
        known = (members > 1) & f.has_rubric.to_numpy()
        weight = np.where(known, 1 / np.maximum(1, members - 1), 0)
        tables.append(
            aggregate.sums(
                {
                    "rubric_targets": known,
                    "mismatch_mass": (members - same) * weight,
                    "defining_exposed_mass": np.where(present, members - 1, positive) * weight,
                },
                key=key,
            )
        )
    pd.concat(tables, ignore_index=True).to_csv(path, index=False)


def verify(stem, features, states, results, fork):
    f, bank, _ = load_inputs(stem, features, states)
    d = pd.read_parquet(results / stem / "decisions.parquet")
    for k in ("visit", "roll", "turn", "case"):
        if not np.array_equal(f[k], d[k]):
            raise ValueError(f"Decision identity mismatch at {stem} {k}")
    hist = f.phase.eq(0)
    max_asks = f.groupby(["visit", "roll"], sort=False).budget.transform("first")
    if not (
        (f.loc[hist, "asks"] == max_asks[hist] - f.loc[hist, "budget"]).all()
        and (f.loc[hist, "asks"] == f.loc[hist, "ordinal"]).all()
        and (f.loc[hist, ["searched", "reports", "h0", "h1", "h2", "h3", "h4"]] == 0).all().all()
    ):
        raise ValueError("v8 history fields cannot be reduced to ask count in this archive")
    trainer = Production(fork, f)
    last = f.groupby(["visit", "roll"], sort=False).ordinal.transform("max") == f.ordinal
    terminal = np.where(last, f.terminal.to_numpy(), 0.0)
    max_error = 0.0
    traj = factor(f.visit, f.roll)
    for ix in trainer.updates:
        batch = SimpleNamespace(
            batch={"input_ids": torch.empty(0)},
            non_tensor_batch={
                "traj_uid": traj[ix],
                "rewards": terminal[ix],
                "active_masks": np.ones(len(ix), bool),
            },
        )
        discounted = trainer.ns["compute_step_discounted_returns"](batch, PROTOCOL["primary_gamma"]).numpy()
        real = discounted - 0.01 * f.cost.to_numpy()[ix]
        max_error = max(max_error, float(np.max(np.abs(real - d.discounted_return.to_numpy()[ix]))))
    if max_error > 2e-6:
        raise ValueError(f"Frozen v5 returns differ from trainer by {max_error}")
    defining_pairs(f, bank, d, results / stem / "defining_exposure.csv")
    # Stronger shared reference. Together with verb/specialty/budget compatibility,
    # require the exact ordered test/PE categories to be equally exhausted.
    f["capabilities"] = factor(f.capabilities, f.ordered)
    returns = d.discounted_return.to_numpy()[:, None]
    (support, mu, scale, _, _), _, _ = clinical_reference(f, bank, returns)
    ref = ((returns - mu) / scale)[:, 0]
    rs = sign(ref)
    supported = support >= PROTOCOL["primary_support"]
    valid = supported & (rs != 0)
    out = []
    pair_cases = []
    agg = Aggregator(d[["split", "phase_name"]])
    per_case = Aggregator(d[["split", "phase_name", "case"]])
    for k in KEYS:
        candidate = sign(d[k + "_step"].to_numpy())
        if k in ("K3", "K4"):
            pair_cases.append(
                per_case.sums({"decisions": np.ones(len(d)), "aligned": (candidate == rs) & valid}, key=k)
            )
        out.append(
            agg.sums(
                {
                    "decisions": np.ones(len(d)),
                    "supported": supported,
                    "valid": valid,
                    "aligned": (candidate == rs) & valid,
                    "opposed": (candidate == -rs) & valid,
                },
                key=k,
                model=stem,
            )
        )
    pd.concat(out, ignore_index=True).to_csv(results / stem / "exact_order_reference.csv", index=False)
    pd.concat(pair_cases, ignore_index=True).to_parquet(
        results / stem / "exact_order_case_totals.parquet", index=False
    )
    n_history = int(hist.sum())
    audit = {
        "primary_gamma": PROTOCOL["primary_gamma"],
        "v5_returns_checked": len(f),
        "max_return_error": max_error,
        "v8_history_verified": n_history,
    }
    (results / stem / "returns_check.json").write_text(json.dumps(audit, indent=2))
    print(stem, len(f), "v5 returns, max error", max_error, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "states", "results", "fork"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--models", nargs="+", required=True)
    a = p.parse_args()
    for stem in a.models:
        verify(stem, a.features, a.states, a.results, a.fork)
