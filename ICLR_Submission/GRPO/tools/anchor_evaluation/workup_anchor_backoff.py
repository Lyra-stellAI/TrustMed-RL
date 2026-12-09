"""Compare exact-first GiGPO workup baselines on the archived behavior trajectories."""

import argparse
import hashlib
import json
from typing import NamedTuple

import numpy as np
import pandas as pd

from all_phase_inputs import CACHE, MANIFEST, OUT as PREVIOUS, ROOT, stem
from all_phase_metrics import STATS, measure, normalized_episode
from all_phase_report import add_all, rates, rollup, scopes
from estimator import Production, boundaries, candidate_moments, clinical_reference, factor
from event_credit_replay import isolate_unknown
from history_anchor_facts import attach_history_counts

OUT = ROOT / "analysis/workup_anchor_backoff_20261209"
INDEX = ["algorithm", "variant", "seed", "stage", "key", "phase", "split"]
FIELDS = STATS + [
    "exact_peer_rows",
    "fallback_rows",
    "unmatched_workup",
    "one_rollout_rows",
    "two_rollout_rows",
    "three_four_rollout_rows",
    "five_plus_rollout_rows",
    "revisited_rows",
]


class Moments(NamedTuple):
    step: np.ndarray
    size: np.ndarray
    distinct: np.ndarray
    purity: np.ndarray
    mismatch: np.ndarray


def has_rollout_peer(ids, rollout):
    """True if another distinct trajectory occurs in the row's training group."""
    count = int(ids.max()) + 1
    low = np.full(count, rollout.max(), dtype=rollout.dtype)
    high = np.full(count, rollout.min(), dtype=rollout.dtype)
    np.minimum.at(low, ids, rollout)
    np.maximum.at(high, ids, rollout)
    return low[ids] != high[ids]


def use_fallback(keep, available, exact, coarse):
    """Use a single normalization per decision. The two support masks depend only on states."""
    return Moments(
        *(
            np.where(keep, first, np.where(available, second, alone))
            for first, second, alone in zip(exact, coarse, (0.0, 1, 1, np.nan, np.nan))
        )
    )


def evaluate_chunk(f, bank, run, sums, checks):
    f = f.sort_values(["visit", "phase", "roll", "ordinal"], ignore_index=True)
    visit, phase, roll = (f[k].to_numpy() for k in ("visit", "phase", "roll"))
    work = phase == 1
    original = factor(phase, f.retry, f.v8)
    v8 = factor(visit, phase, original)
    budget = factor(v8, np.where(work, f.budget, 0))
    exact_state = factor(f.evidence, f.budget)
    v9 = isolate_unknown(factor(visit, phase, np.where(work, exact_state, original)), ~f.unbound.to_numpy())
    exact_peer = has_rollout_peer(v9, roll) & work
    keep = ~work | exact_peer
    returns = f.rtg.to_numpy()[:, None]
    (support, refmean, scale, ptr, comparable), starts, defining = clinical_reference(f, bank, returns)
    ref = ((returns - refmean) / scale)[:, 0]
    episode, _ = normalized_episode(f)
    sample = f.checkpoint.isin([-32, 0, 128, 255]).to_numpy()
    trainer = Production(ROOT / "verl-agent", f[sample]) if sample.any() else None

    def moments(ids):
        order = np.argsort(ids, kind="stable")
        _, step, _, size, distinct, purity, mismatch = candidate_moments(
            order, boundaries(ids[order]), roll, returns, starts, defining, ptr, comparable
        )
        raw = trainer.step(ids[sample], returns[sample, 0]) if trainer else None
        return Moments(step[:, 0], size, distinct, purity, mismatch), raw

    exact, t_exact = moments(v9)
    if not np.array_equal(exact.distinct[work], exact.size[work]) or np.any(exact_peer & f.unbound):
        raise ValueError("Unexpected recurrent budget or unresolved exact match")
    ep_ids = factor(visit, roll)
    stage = "warm_start" if f.checkpoint.iat[0] < 0 else "training"
    dx_scale = 1.0 if stage == "warm_start" else 1.2
    hold = f.holdout.to_numpy()
    area = {
        "all": np.ones(len(f), bool),
        "workup": work,
        "history": phase == 0,
        "history_after_opening": (phase == 0) & (f.ordinal.to_numpy() > 0),
        "conclusion": phase == 2,
        "after_result": work & ((f.evidence != 0) | f.unbound).to_numpy(),
        "no_v9_peer": work & ~exact_peer,
        "exact_peer": exact_peer,
    }

    def tally(name, data, tstep, fallback):
        if trainer:
            diff = float(np.max(np.abs(data.step[sample] - tstep)))
            checks["max_step_error"] = max(checks["max_step_error"], diff)
            checks["verified_step_comparisons"] += int(sample.sum())
            if diff > 2e-5:
                raise ValueError(f"{name} differs from training normalization by {diff}")
        rows = measure(
            f,
            data.step,
            ref,
            support,
            episode,
            data.size,
            data.distinct,
            data.purity,
            data.mismatch,
            False,
            dx_scale,
        )
        rows["exact_peer_rows"] = exact_peer
        rows["fallback_rows"] = fallback
        rows["unmatched_workup"] = work & (data.distinct <= 1)
        rows["one_rollout_rows"] = data.distinct == 1
        rows["two_rollout_rows"] = data.distinct == 2
        rows["three_four_rollout_rows"] = (data.distinct >= 3) & (data.distinct <= 4)
        rows["five_plus_rollout_rows"] = data.distinct >= 5
        rows["revisited_rows"] = data.size > data.distinct
        aligned = rows.aligned.to_numpy()
        for label, subset in {**area, "fallback_used": fallback}.items():
            for split, mask in (("development", subset & ~hold), ("holdout", subset & hold)):
                if not mask.any():
                    continue
                stats = rows.loc[mask].sum().to_dict()
                stats.update(
                    episodes=np.unique(ep_ids[mask]).size,
                    episodes_aligned=np.unique(ep_ids[mask & aligned]).size,
                )
                sums.append(
                    dict(
                        algorithm=run["algorithm"],
                        variant=run["variant"],
                        seed=run["seed"],
                        stage=stage,
                        key=name,
                        phase=label,
                        split=split,
                        **stats,
                    )
                )

    zero = np.zeros(len(f), bool)
    tally("v9", exact, t_exact, zero)
    for label, coarse_ids in (("v8", v8), ("v8_budget", budget)):
        full, t_full = moments(coarse_ids)
        if label == "v8":
            tally("v8", full, t_full, zero)
        for pool in ("full", "residual"):
            if pool == "full":
                coarse, t_coarse, peers = full, t_full, has_rollout_peer(coarse_ids, roll)
            else:
                # A single disjoint partition. Exact-supported rows are unavailable to the fallback group.
                ids = factor(keep, np.where(keep, v9, coarse_ids))
                coarse, t_coarse = moments(ids)
                peers = has_rollout_peer(ids, roll)
            fallback = ~keep & peers
            data = use_fallback(keep, fallback, exact, coarse)
            if (
                not np.array_equal(data.step[keep], exact.step[keep])
                or np.any((~keep & ~fallback) & (data.step != 0))
                or not np.array_equal(fallback, ~keep & (data.distinct >= 2))
            ):
                raise ValueError("Backoff changed an exact group or included a dependent-only group")
            if label == "v8_budget" and np.any(data.size[work] != data.distinct[work]):
                raise ValueError("The same rollout occurred twice at one workup budget")
            actual = (
                np.where(keep[sample], t_exact, np.where(fallback[sample], t_coarse, 0.0))
                if trainer
                else None
            )
            tally(f"{pool}_{label}", data, actual, fallback)
            if pool == "full" and label == "v8_budget":
                history = phase == 0
                can_ask = (f.capabilities.to_numpy() & 1) != 0
                if not np.array_equal(can_ask[history], f.budget.to_numpy()[history] > 0):
                    raise ValueError("History ask capability and remaining ask budget differ")
                for history_key, extra in (
                    ("fact_count", np.zeros(len(f), int)),
                    ("fact_count_can_ask", can_ask),
                    ("fact_count_budget", f.budget.to_numpy()),
                ):
                    feature = factor(f.facts_n, extra)
                    ids = factor(visit, phase, np.where(history, feature, original))
                    hist, t_hist = moments(ids)
                    history_peers = history & has_rollout_peer(ids, roll)
                    joint = use_fallback(~history, history_peers, data, hist)
                    expected = (
                        np.where(~history[sample], actual, np.where(history_peers[sample], t_hist, 0.0))
                        if trainer
                        else None
                    )
                    tally(history_key, joint, expected, fallback)


def run_one(run):
    name = stem(run)
    f = pd.read_parquet(CACHE / f"{name}.parquet")
    f["facts_n"] = attach_history_counts(f, run)
    with np.load(CACHE / f"{name}-observations.npz") as archive:
        bank = dict(archive)
    hold = {
        c: int.from_bytes(hashlib.sha256(c.encode()).digest()[:4], "big") % 5 == 0 for c in f.case.unique()
    }
    f["holdout"] = f.case.map(hold)
    sums, checks = [], {"max_step_error": 0.0, "verified_step_comparisons": 0}
    for _, chunk in f.groupby(f.checkpoint // 32, sort=True):
        evaluate_chunk(chunk, bank, run, sums, checks)
    out = OUT / "per_run"
    out.mkdir(parents=True, exist_ok=True)
    counts = rollup(pd.DataFrame(sums), INDEX, FIELDS)
    counts.to_csv(out / f"{name}.csv", index=False)
    (out / f"{name}.json").write_text(json.dumps(checks, indent=2))
    print(name, len(f), checks, flush=True)


def summarize(runs):
    counts = pd.concat([pd.read_csv(OUT / "per_run" / f"{stem(r)}.csv") for r in runs], ignore_index=True)
    counts = rollup(add_all(counts, "split"), INDEX, FIELDS)
    previous = pd.read_csv(PREVIOUS / "by_seed.csv")
    controls = previous[
        previous.key.isin(["v9_v8_other", "v8_all"])
        & previous.phase.isin(["all", "workup", "history", "conclusion"])
    ].copy()
    controls["key"] = controls.key.map({"v9_v8_other": "v9", "v8_all": "v8"})
    joined = controls.merge(counts, on=INDEX, validate="1:1", suffixes=("_prior", ""))
    if len(joined) != len(controls):
        raise ValueError("Missing archived baseline rows")
    for field in STATS:
        np.testing.assert_allclose(joined[field], joined[field + "_prior"], atol=1e-7, rtol=1e-12)
    rates(counts).to_csv(OUT / "by_seed.csv", index=False)
    index = ["cohort", "algorithm", "key", "phase", "split"]
    pooled = rates(rollup(scopes(counts), index, FIELDS))
    pooled["fallback_fraction"] = pooled.fallback_rows / pooled.n
    pooled["one_rollout_fraction"] = pooled.one_rollout_rows / pooled.n
    if not (pooled.valid == pooled.aligned + pooled.opposed + pooled.silent).all():
        raise ValueError("Reference direction accounting failed")
    for (cohort, arm, split), frame in pooled.groupby(["cohort", "algorithm", "split"], sort=False):
        for phase in ("history", "conclusion", "exact_peer"):
            rows = frame[(frame.phase == phase) & (frame.key != "v8")]
            if phase == "history":
                rows = rows[~rows.key.str.startswith("fact_count")]
            if len(rows):
                np.testing.assert_allclose(
                    rows[STATS],
                    np.broadcast_to(rows[STATS].iloc[0], (len(rows), len(STATS))),
                    atol=1e-7,
                    rtol=1e-12,
                )
        whole = frame[frame.phase == "workup"].set_index("key")
        newly = frame[frame.phase == "fallback_used"].set_index("key")
        for key, row in newly.iterrows():
            if (
                whole.at[key, "aligned"] - whole.at["v9", "aligned"] != row.aligned
                or whole.at[key, "cross"] - whole.at["v9", "cross"] != row.n
            ):
                raise ValueError(f"New steps do not reconcile for {cohort}/{arm}/{split}/{key}")
    pooled.to_csv(OUT / "metrics.csv", index=False)
    parity = [json.loads((OUT / "per_run" / f"{stem(r)}.json").read_text()) for r in runs]
    result = {
        "prior_comparison_rows": len(joined),
        "normalized_step_comparisons": sum(p["verified_step_comparisons"] for p in parity),
        "max_step_error": max(p["max_step_error"] for p in parity),
        "all_exact_supported_steps_preserved": True,
    }
    (OUT / "validation.json").write_text(json.dumps(result, indent=2))
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stems", nargs="*")
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()
    runs = json.loads(MANIFEST.read_text())["runs"]
    if not args.report_only:
        for selected in runs:
            if not args.stems or stem(selected) in args.stems:
                run_one(selected)
    if args.report_only or not args.stems:
        summarize(runs)
