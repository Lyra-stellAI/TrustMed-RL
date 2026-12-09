"""Audit the history available at workup entry in archived v9 comparison groups."""

import hashlib
import json

import numpy as np
import pandas as pd

from all_phase_inputs import CACHE, MANIFEST, ROOT, stem
from all_phase_report import add_all, rollup, scopes
from estimator import (
    PROTOCOL,
    boundaries,
    candidate_moments,
    clinical_reference,
    factor,
)
from event_credit_replay import isolate_unknown
from history_anchor_facts import IDENTITY, load_history_facts
from replay import sign
from workup_anchor_backoff import OUT as PREVIOUS

OUT = ROOT / "analysis/v9_workup_entry_history_20261209"
EPISODE = ["visit", "roll", "case", "checkpoint"]
STRATA = ["algorithm", "seed", "variant", "stage", "key", "phase", "split"]
COHORT = ["cohort", "algorithm", "key", "phase", "split"]
FIELDS = [
    "n",
    "cross",
    "mixed_history",
    "valid",
    "aligned",
    "rubric_group",
    "purity_sum",
    "mismatch_sum",
]


def workup_rows(f, run, bank):
    work = f.loc[f.phase == 1].copy()
    first = work.sort_values("ordinal").drop_duplicates(EPISODE)
    last = f[f.phase == 0].sort_values("ordinal").drop_duplicates(EPISODE, keep="last")
    known = last.merge(
        load_history_facts(run),
        on=IDENTITY + ["case", "checkpoint"],
        how="left",
        validate="1:1",
    )
    transitions = first.merge(
        known[EPISODE + ["ordinal", "observation", "fact_anchor"]],
        on=EPISODE,
        how="left",
        suffixes=("", "_history"),
        validate="1:1",
    )
    if (
        transitions.fact_anchor.isna().any()
        or (transitions.ordinal != transitions.ordinal_history + 1).any()
        or transitions.unbound.any()
        or transitions.v8.ne(0).any()
        or transitions.evidence.ne(0).any()
    ):
        raise ValueError(f"Cannot establish the pre-workup history in {stem(run)}")
    np.testing.assert_array_equal(
        bank["public"][transitions.observation],
        bank["public"][transitions.observation_history],
    )
    entry = transitions[EPISODE + ["fact_anchor", "ordinal"]].rename(
        columns={"ordinal": "first_workup"}
    )
    work = work.merge(entry, on=EPISODE, how="left", validate="m:1")
    if work.fact_anchor.isna().any():
        raise ValueError("Missing entry facts on a workup decision")
    return work


def measure_chunk(f, bank, run):
    f = f.sort_values(["visit", "roll", "ordinal"], ignore_index=True)
    roll = f["roll"].to_numpy()
    v9 = isolate_unknown(factor(f.visit, f.evidence, f.budget), ~f.unbound.to_numpy())
    history = factor(f.fact_anchor)
    rtg = f.rtg.to_numpy()[:, None]
    (support, mean, scale, ptr, pairs), starts, defining = clinical_reference(
        f, bank, rtg
    )
    reference = sign(((rtg - mean) / scale)[:, 0])
    valid = (support >= PROTOCOL["primary_support"]) & (reference != 0)
    stage = "warm_start" if f.checkpoint.iat[0] < 0 else "training"
    hold = f.holdout.to_numpy()
    for key, groups in (
        ("v9", v9),
        ("v9_plus_exact_entry_history", factor(v9, history)),
    ):
        order = np.argsort(groups, kind="stable")
        bounds = boundaries(groups[order])
        _, step, _, size, distinct, purity, mismatch = candidate_moments(
            order, bounds, roll, rtg, starts, defining, ptr, pairs
        )
        np.testing.assert_array_equal(size, distinct)
        ordered_history = history[order]
        mixed = np.empty(len(f), bool)
        spans = np.minimum.reduceat(
            ordered_history, bounds[:-1]
        ) != np.maximum.reduceat(ordered_history, bounds[:-1])
        mixed[order] = np.repeat(spans, np.diff(bounds))
        if key != "v9" and mixed.any():
            raise ValueError("A refined group still mixes fact sets")
        peers = distinct > 1
        rubric = peers & f.has_rubric.to_numpy()
        aligned = peers & valid & (sign(step[:, 0]) == reference)
        for phase, active in (
            ("workup", np.ones(len(f), bool)),
            ("first_workup", f.ordinal.eq(f.first_workup).to_numpy()),
        ):
            for split, mask in (
                ("development", active & ~hold),
                ("holdout", active & hold),
            ):
                if not mask.any():
                    continue
                yield dict(
                    algorithm=run["algorithm"],
                    seed=run["seed"],
                    variant=run["variant"],
                    stage=stage,
                    key=key,
                    phase=phase,
                    split=split,
                    n=mask.sum(),
                    cross=(mask & peers).sum(),
                    mixed_history=(mask & mixed).sum(),
                    valid=(mask & valid).sum(),
                    aligned=(mask & aligned).sum(),
                    rubric_group=(mask & rubric).sum(),
                    purity_sum=purity[mask & rubric].sum(),
                    mismatch_sum=mismatch[mask & rubric].sum(),
                )


def replay_run(run):
    name = stem(run)
    f = pd.read_parquet(CACHE / f"{name}.parquet")
    with np.load(CACHE / f"{name}-observations.npz") as archive:
        bank = dict(archive)
    w = workup_rows(f, run, bank)
    w["holdout"] = w.case.map(
        {
            c: int.from_bytes(hashlib.sha256(c.encode()).digest()[:4], "big") % 5 == 0
            for c in w.case.unique()
        }
    )
    for _, chunk in w.groupby(w.checkpoint // 32, sort=True):
        yield from measure_chunk(chunk, bank, run)
    print(name, len(w), "workup decisions", flush=True)


if __name__ == "__main__":
    runs = json.loads(MANIFEST.read_text())["runs"]
    data = pd.DataFrame(row for run in runs for row in replay_run(run))
    by_seed = rollup(add_all(data, "split"), STRATA, FIELDS)
    totals = rollup(scopes(by_seed), COHORT, FIELDS)
    control = totals.query("phase == 'workup' and key == 'v9'")
    prior = pd.read_csv(PREVIOUS / "metrics.csv").query(
        "phase == 'workup' and key == 'v9'"
    )
    same = control.merge(
        prior,
        on=COHORT,
        how="outer",
        validate="1:1",
        suffixes=("", "_prior"),
        indicator=True,
    )
    assert same._merge.eq("both").all()
    for field in (
        "n",
        "cross",
        "valid",
        "aligned",
        "rubric_group",
        "purity_sum",
        "mismatch_sum",
    ):
        np.testing.assert_allclose(
            same[field], same[field + "_prior"], atol=1e-7, rtol=1e-12
        )
    OUT.mkdir(parents=True, exist_ok=True)
    for name, frame in (("metrics", totals), ("by_seed", by_seed)):
        frame["singleton_decisions"] = frame.n - frame.cross
        frame["singleton_decision_fraction"] = frame.singleton_decisions / frame.n
        frame["mixed_among_peered"] = frame.mixed_history / frame.cross.replace(
            0, np.nan
        )
        frame["reliable_coverage"] = frame.aligned / frame.n
        frame["purity"] = frame.purity_sum / frame.rubric_group.replace(0, np.nan)
        frame["defining_mismatch"] = frame.mismatch_sum / frame.rubric_group.replace(
            0, np.nan
        )
        frame.to_csv(OUT / f"{name}.csv", index=False)
