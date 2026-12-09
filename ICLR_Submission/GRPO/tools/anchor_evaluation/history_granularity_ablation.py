"""Replay history anchors that relax exact fact-ID matching only when an independent peer is missing."""

import hashlib
import json

import numpy as np
import pandas as pd
from numba import njit

from all_phase_inputs import CACHE, MANIFEST, ROOT, stem
from all_phase_metrics import measure, normalized_episode
from all_phase_report import add_all, rates, rollup, scopes
from estimator import (
    EPS,
    FLOOR,
    boundaries,
    candidate_moments,
    clinical_reference,
    factor,
)
from history_anchor_facts import IDENTITY, load_history_facts
from history_anchor_ablation import ARMS, encode, history_step_values
from history_fact_id_metrics import OUT as EXACT_REPORT
from search_anchor_keys import counts
from workup_anchor_backoff import Moments, use_fallback

OUT = ROOT / "analysis/history_granularity_ablation_20261209"
SEED = ["algorithm", "variant", "seed", "stage", "key", "phase", "split"]
COHORT = ["cohort", "algorithm", "key", "phase", "split"]
THRESHOLDS = [
    ("overlap_2_of_3", 2, 3),
    ("overlap_1_of_2", 1, 2),
    ("any_overlap", 0, 1),
    ("count_budget", 0, 0),
]


@njit(cache=True)
def nearby(
    order,
    bounds,
    needs_peer,
    acquired,
    returns,
    starts,
    defining,
    ptr,
    comparable,
    numerator,
    denominator,
):
    """Within a visit, fact count and exact ask budget, each rollout has at most one row."""
    size = np.ones(len(order), dtype=np.int32)
    step = np.zeros(len(order))
    purity = np.full(len(order), np.nan)
    mismatch = np.full(len(order), np.nan)
    for block in range(len(bounds) - 1):
        rows = order[bounds[block] : bounds[block + 1]]
        for i in rows:
            if not needs_peer[i]:
                continue
            mean, m2 = returns[i], 0.0
            similar = different = 0
            for j in rows:
                if i == j:
                    continue
                if denominator:
                    shared, total = counts(acquired, i, j)
                    if shared == 0 or denominator * shared < numerator * total:
                        continue
                size[i] += 1
                delta = returns[j] - mean
                mean += delta / size[i]
                m2 += delta * (returns[j] - mean)
                similar += comparable[ptr[i] + j - starts[i]]
                different += defining[i] != defining[j]
            n = size[i] - 1
            if n:
                step[i] = (returns[i] - mean) / (
                    max(FLOOR, np.sqrt(max(0.0, m2) / n)) + EPS
                )
                purity[i], mismatch[i] = similar / n, different / n
    return step, size, purity, mismatch


def public_ids(words):
    return [
        str(64 * block + bit)
        for block, word in enumerate(words)
        for bit in range(int(word).bit_length())
        if int(word) & (1 << bit)
    ]


def evaluate(f, bank, run, checks):
    f = f.sort_values(["visit", "roll", "ordinal"], ignore_index=True)
    visit, roll = f.visit.to_numpy(), f["roll"].to_numpy()
    returns = f.rtg.to_numpy()[:, None]
    (support, mean, scale, ptr, pairs), starts, defining = clinical_reference(
        f, bank, returns
    )
    ref = ((returns - mean) / scale)[:, 0]
    exact = factor(visit, f.fact_anchor)
    public = bank["public"][f.observation.to_numpy()]
    # In history the public bank encodes fact IDs apart from constant demographics.
    # Verify the partition against the exact hashes rebuilt from original patient replies.
    np.testing.assert_array_equal(exact, factor(visit, *public.T))
    openings = f[f.ordinal == 0]
    if openings.groupby("visit").fact_anchor.nunique().max() != 1:
        raise ValueError("Different opening histories within a visit")
    if f.duplicated(["visit", "roll", "budget"]).any():
        raise ValueError("A rollout repeated an ask budget inside one visit")
    opening_obs = openings.drop_duplicates("visit").set_index("visit").observation
    opening = bank["public"][f.visit.map(opening_obs).to_numpy()]
    if np.any(opening & ~public):
        raise ValueError("An opening fact disappeared")
    acquired = public & ~opening
    sample = f.checkpoint.isin([-32, 0, 128, 255]).to_numpy()
    sampled_states = [
        (public_ids(o), public_ids(p), int(b))
        for o, p, b in zip(opening[sample], public[sample], f.budget.to_numpy()[sample])
    ]

    def moments(groups):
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
        return Moments(step[:, 0], size, distinct, purity, mismatch)

    fine = moments(exact)
    keep = fine.distinct > 1
    coarse = moments(factor(visit, f.facts_n))
    none = np.zeros(len(f), bool)
    all_rows = ~none
    # One common estimator contract for all arms. One independent rollout per group gives A_step = 0.
    methods = [
        ("exact_only", use_fallback(keep, none, fine, fine), none),
        ("count_only", use_fallback(coarse.distinct > 1, none, coarse, coarse), none),
    ]
    parent = factor(visit, f.facts_n, f.budget)
    order = np.argsort(parent, kind="stable")
    bounds = boundaries(parent[order])
    last_size = np.ones(len(f), int)
    for key, numerator, denominator in THRESHOLDS:
        step, size, purity, mismatch = nearby(
            order,
            bounds,
            ~keep,
            acquired,
            returns[:, 0],
            starts,
            defining,
            ptr,
            pairs,
            numerator,
            denominator,
        )
        if (size < last_size).any():
            raise ValueError("Relaxing overlap reduced peer support")
        last_size = size
        other = Moments(step, size, size, purity, mismatch)
        methods.append((key, use_fallback(keep, size > 1, fine, other), size > 1))
    if not np.array_equal(last_size[~keep], moments(parent).distinct[~keep]):
        raise ValueError(
            "The unrestricted fallback differs from the count-and-budget group"
        )

    episodes = factor(visit, roll)
    stage = "warm_start" if f.checkpoint.iat[0] < 0 else "training"
    hold = f.holdout.to_numpy()
    for key, data, rescued in methods:
        if sampled_states and key in ARMS:
            observations = [
                encode("v8_history_" + key, o, p, b) for o, p, b in sampled_states
            ]
            _, live, structure = history_step_values(
                observations,
                visit[sample],
                roll[sample],
                returns[sample, 0],
                FLOOR,
                EPS,
            )
            np.testing.assert_allclose(live, data.step[sample], atol=1e-8, rtol=1e-8)
            distinct, counts_by_size = np.unique(
                data.distinct[sample], return_counts=True
            )
            assert structure["decisions_by_unique_rollouts"] == dict(
                zip(distinct, counts_by_size)
            )
            assert structure["routes"].get("fallback", 0) == int(rescued[sample].sum())
            checks["row_arm_comparisons"] += len(live)
            checks["max_absolute_error"] = max(
                checks["max_absolute_error"],
                float(np.max(np.abs(live - data.step[sample]))),
            )
        m = measure(
            f,
            data.step,
            ref,
            support,
            f.episode.to_numpy(),
            data.size,
            data.distinct,
            data.purity,
            data.mismatch,
            False,
            1.0 if stage == "warm_start" else 1.2,
        )
        m["rescued"] = rescued
        m["one_rollout"] = data.distinct == 1
        m["two_rollouts"] = data.distinct == 2
        m["three_four_rollouts"] = (data.distinct >= 3) & (data.distinct <= 4)
        m["five_plus_rollouts"] = data.distinct >= 5
        aligned = m.aligned.to_numpy()
        for phase, active in (
            ("history", all_rows),
            ("history_after_opening", f.ordinal.to_numpy() > 0),
            ("fallback_only", rescued),
        ):
            for split, mask in (
                ("development", active & ~hold),
                ("holdout", active & hold),
            ):
                if mask.any():
                    stats = m.loc[mask].sum().to_dict()
                    stats.update(
                        episodes=np.unique(episodes[mask]).size,
                        episodes_aligned=np.unique(episodes[mask & aligned]).size,
                    )
                    yield dict(
                        algorithm=run["algorithm"],
                        variant=run["variant"],
                        seed=run["seed"],
                        stage=stage,
                        key=key,
                        phase=phase,
                        split=split,
                        **stats,
                    )


def run_one(run, checks):
    name = stem(run)
    frame = pd.read_parquet(CACHE / f"{name}.parquet")
    frame["episode"] = normalized_episode(frame)[0]
    history = frame.loc[frame.phase == 0].merge(
        load_history_facts(run),
        on=IDENTITY + ["case", "checkpoint"],
        validate="1:1",
        how="left",
    )
    if history.fact_anchor.isna().any():
        raise ValueError(f"Missing history fact sets in {name}")
    history["holdout"] = history.case.map(
        {
            c: int.from_bytes(hashlib.sha256(c.encode()).digest()[:4], "big") % 5 == 0
            for c in history.case.unique()
        }
    )
    with np.load(CACHE / f"{name}-observations.npz") as archive:
        bank = dict(archive)
    for _, chunk in history.groupby(history.checkpoint // 32, sort=True):
        yield from evaluate(chunk, bank, run, checks)
    print(name, len(history), "history decisions", flush=True)


def summarize(rows):
    fields = [c for c in rows if c not in SEED]
    by_seed = rollup(add_all(rows, "split"), SEED, fields)
    totals = rollup(scopes(by_seed), COHORT, fields)
    prev = pd.read_csv(EXACT_REPORT / "metrics.csv")
    controls = totals[totals.key.isin(["exact_only", "count_only"])].copy()
    controls["key"] = controls.key.map(
        {"exact_only": "exact_fact_ids", "count_only": "fact_count"}
    )
    reference = prev[prev.key.isin(controls.key.unique())]
    checked = controls.merge(
        reference, on=COHORT, suffixes=("", "_prior"), validate="1:1"
    )
    if len(checked) != len(controls) or len(checked) != len(reference):
        raise ValueError("Missing historical control")
    for field in ("n", "cross", "valid", "independent_aligned"):
        np.testing.assert_array_equal(checked[field], checked[field + "_prior"])
    OUT.mkdir(parents=True, exist_ok=True)
    for name, frame in (("metrics", totals), ("by_seed", by_seed)):
        rates(frame)
        frame["singleton_decision_fraction"] = frame.one_rollout / frame.n
        np.testing.assert_array_equal(
            frame.n,
            frame.one_rollout
            + frame.two_rollouts
            + frame.three_four_rollouts
            + frame.five_plus_rollouts,
        )
        np.testing.assert_array_equal(frame.aligned, frame.independent_aligned)
        frame.to_csv(OUT / f"{name}.csv", index=False)


if __name__ == "__main__":
    runs = json.loads(MANIFEST.read_text())["runs"]
    checks = {"row_arm_comparisons": 0, "max_absolute_error": 0.0}
    summarize(pd.DataFrame(row for run in runs for row in run_one(run, checks)))
    (OUT / "validation.json").write_text(
        json.dumps(checks, indent=2) + "\n", encoding="utf-8"
    )
