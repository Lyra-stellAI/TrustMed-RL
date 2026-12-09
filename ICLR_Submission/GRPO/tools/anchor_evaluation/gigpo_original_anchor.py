"""Compare the actual GiGPO log key with v8, v9 and the fact-count/backoff design."""

import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from all_phase_inputs import CACHE, MANIFEST, ROOT, stem
from all_phase_metrics import PHASES
from all_phase_report import add_all, rollup, scopes
from estimator import PROTOCOL, Production, boundaries, candidate_moments, clinical_reference, factor
from event_credit_replay import isolate_unknown
from history_anchor_facts import attach_history_counts
from replay import sign
from workup_anchor_backoff import OUT as BACKOFF, has_rollout_peer

OUT = ROOT / "analysis/gigpo_original_anchor_20261209"
INDEX = ["algorithm", "variant", "seed", "stage", "key", "phase", "split"]
DIM = ["route", "pool_rows", "unique_rollouts"]
COUNTS = [
    "episodes",
    "episodes_aligned",
    "decisions",
    "reference_direction",
    "aligned",
    "aligned_independent",
    "independent_peer",
    "rubric_group",
    "purity_sum",
    "mismatch_sum",
]


class Pool(NamedTuple):
    ids: np.ndarray
    step: np.ndarray
    size: np.ndarray
    distinct: np.ndarray
    purity: np.ndarray
    mismatch: np.ndarray


def block(f, bank, run, totals, histograms, audit):
    f = f.sort_values(["visit", "phase", "roll", "ordinal"], ignore_index=True)
    phase = f.phase.to_numpy()
    visit = f.visit.to_numpy()
    roll = f["roll"].to_numpy()
    rtg = f.rtg.to_numpy()[:, None]
    (support, mean, scale, ptr, pairs), starts, defining = clinical_reference(f, bank, rtg)
    ref = sign(((rtg - mean) / scale)[:, 0])
    valid = (support >= PROTOCOL["primary_support"]) & (ref != 0)
    all_rows = np.ones(len(f), bool)
    history, work, conclusion = (phase == i for i in range(3))
    phase_names = np.array(PHASES)[phase]
    hold = f.holdout.to_numpy()
    splits = np.where(hold, "holdout", "development")
    ep_ids = factor(visit, roll)
    meta = dict(
        algorithm="gigpo",
        variant=run["variant"],
        seed=run["seed"],
        stage="warm_start" if f.checkpoint.iat[0] < 0 else "training",
    )

    def make_pool(ids):
        order = np.argsort(ids, kind="stable")
        bounds = boundaries(ids[order])
        if np.any(
            np.minimum.reduceat(phase[order], bounds[:-1]) != np.maximum.reduceat(phase[order], bounds[:-1])
        ):
            raise ValueError("A key mixed decision phases")
        _, step, _, size, distinct, purity, mismatch = candidate_moments(
            order, bounds, roll, rtg, starts, defining, ptr, pairs
        )
        return Pool(ids, step[:, 0], size, distinct, purity, mismatch)

    orig = factor(phase, f.retry, f.v8)
    v8 = make_pool(factor(visit, orig))
    v7 = make_pool(factor(visit, f.logged))
    exact = factor(f.evidence, f.budget)
    v9 = make_pool(isolate_unknown(factor(visit, phase, np.where(work, exact, orig)), ~f.unbound.to_numpy()))
    budget = make_pool(factor(v8.ids, np.where(work, f.budget, 0)))
    facts = factor(f.facts_n, (f.capabilities.to_numpy() & 1) != 0)
    interview = make_pool(factor(visit, phase, np.where(history, facts, orig)))
    exact_peer = work & has_rollout_peer(v9.ids, roll)
    coarse_peer = work & ~exact_peer & has_rollout_peer(budget.ids, roll)
    history_peer = history & has_rollout_peer(interview.ids, roll)
    alone = ~(history_peer | exact_peer | coarse_peer | conclusion)
    ones = np.ones(len(f), np.int32)
    nan = np.full(len(f), np.nan)
    single = Pool(np.arange(len(f)), np.zeros(len(f)), ones, ones, nan, nan)
    sample = f.checkpoint.isin([-32, 0, 128, 255]).to_numpy()
    if sample.any():
        trainer = Production(ROOT / "verl-agent", f[sample])
        logged_step = trainer.step(v7.ids[sample], rtg[sample, 0])
        error = float(np.abs(logged_step - v7.step[sample]).max())
        audit["trainer_max_abs_error"] = max(audit["trainer_max_abs_error"], error)
        audit["trainer_rows"] += int(sample.sum())
        if error > 2e-5:
            raise ValueError("Archived key normalization differs from the GiGPO trainer")

    methods = {
        "v7_logged": [("original", v7, all_rows)],
        "v8": [("v8", v8, all_rows)],
        "v9": [("v9_and_original_other_phases", v9, all_rows)],
        "fact_count_can_ask": [
            ("history_facts", interview, history_peer),
            ("v9", v9, exact_peer),
            ("v8_same_budget", budget, coarse_peer),
            ("conclusion_v8", v8, conclusion),
            ("no_independent_peer", single, alone),
        ],
    }
    for key, routes in methods.items():
        assigned = np.zeros(len(f), np.int8)
        step = np.empty(len(f))
        nr = np.empty(len(f), np.int32)
        purity = np.empty(len(f))
        mismatch = np.empty(len(f))
        for label, pool, mask in routes:
            ii = np.flatnonzero(mask)
            if not ii.size:
                continue
            step[ii], nr[ii], purity[ii], mismatch[ii] = (
                x[ii] for x in (pool.step, pool.distinct, pool.purity, pool.mismatch)
            )
            assigned[ii] += 1
            _, first, targets = np.unique(pool.ids[ii], return_index=True, return_counts=True)
            ix = ii[first]
            # A support pool is counted once if at least one decision actually selects it.
            # All members count towards its baseline, including exact-match donors on the fallback branch.
            sizes = pd.DataFrame(
                dict(
                    phase=phase_names[ix],
                    split=splits[ix],
                    pool_rows=pool.size[ix],
                    unique_rollouts=pool.distinct[ix],
                    targets=targets,
                )
            )
            if np.any(targets > pool.size[ix]) or (
                key != "fact_count_can_ask" and np.any(targets != pool.size[ix])
            ):
                raise ValueError("Invalid donor or target multiplicities")
            h = (
                sizes.groupby(["phase", "split", "pool_rows", "unique_rollouts"])
                .targets.agg(pools="size", decisions_using_pool="sum")
                .reset_index()
            )
            histograms.append(h.assign(key=key, route=label, **meta))
        if not (assigned == 1).all():
            raise ValueError("Every focal decision must use exactly one baseline")
        aligned = valid & (ref == sign(step))
        grouped = np.isfinite(purity) & f.has_rubric.to_numpy()
        for p, pm in [("all", all_rows), *[(PHASES[i], phase == i) for i in range(3)]]:
            for split, m in [("development", pm & ~hold), ("holdout", pm & hold)]:
                if not m.any():
                    continue
                totals.append(
                    dict(
                        key=key,
                        phase=p,
                        split=split,
                        **meta,
                        episodes=np.unique(ep_ids[m]).size,
                        episodes_aligned=np.unique(ep_ids[m & aligned]).size,
                        decisions=m.sum(),
                        reference_direction=(m & valid).sum(),
                        aligned=(m & aligned).sum(),
                        aligned_independent=(m & aligned & (nr > 1)).sum(),
                        independent_peer=(m & (nr > 1)).sum(),
                        rubric_group=(m & grouped).sum(),
                        purity_sum=purity[m & grouped].sum(),
                        mismatch_sum=mismatch[m & grouped].sum(),
                    )
                )


def run_one(run):
    name = stem(run)
    modes = {
        json.loads((Path(src["path"]).parents[1] / "launch_knobs.json").read_bytes())["ANCHOR_MODE"]
        for src in run["files"]
    }
    if modes != {"v7_phase_batch"}:
        raise ValueError(f"Different archived anchor mode in {name}: {modes}")
    f = pd.read_parquet(CACHE / f"{name}.parquet")
    f["facts_n"] = attach_history_counts(f, run)
    f["holdout"] = f.case.map(
        {c: int.from_bytes(hashlib.sha256(c.encode()).digest()[:4], "big") % 5 == 0 for c in f.case.unique()}
    )
    with np.load(CACHE / f"{name}-observations.npz") as data:
        bank = dict(data)
    totals, hist, audit = (
        [],
        [],
        {"run": name, "archived_mode": next(iter(modes)), "trainer_max_abs_error": 0.0, "trainer_rows": 0},
    )
    for _, chunk in f.groupby(f.checkpoint // 32, sort=True):
        block(chunk, bank, run, totals, hist, audit)
    print(name, len(f), "decisions", flush=True)
    return (
        rollup(pd.DataFrame(totals), INDEX, COUNTS),
        rollup(pd.concat(hist), INDEX + DIM, ["pools", "decisions_using_pool"]),
        audit,
    )


def summarize(stats, hist, audits):
    by_seed = rollup(add_all(stats, "split"), INDEX, COUNTS)
    prior = pd.read_csv(BACKOFF / "by_seed.csv").query(
        "algorithm=='gigpo' and key in ['v8','v9','fact_count_can_ask'] and phase in ['all','history','workup','conclusion']"
    )
    controls = by_seed[by_seed.key != "v7_logged"].merge(
        prior, on=INDEX, how="outer", indicator=True, validate="1:1", suffixes=("", "_prior")
    )
    if not controls._merge.eq("both").all():
        raise ValueError("Missing or unmatched prior evaluation")
    for current, previous in [
        ("decisions", "n"),
        ("aligned", "aligned_prior"),
        ("independent_peer", "cross"),
        ("purity_sum", "purity_sum_prior"),
        ("mismatch_sum", "mismatch_sum_prior"),
        ("episodes", "episodes_prior"),
        ("episodes_aligned", "episodes_aligned_prior"),
        ("aligned_independent", "independent_aligned"),
        ("reference_direction", "valid"),
    ]:
        np.testing.assert_allclose(controls[current], controls[previous], rtol=1e-12, atol=1e-7)
    index = ["cohort", "key", "phase", "split"]
    pooled = rollup(scopes(by_seed), index, COUNTS)
    for t in (by_seed, pooled):
        t["reliable_coverage"] = t.aligned / t.decisions
        t["independent_reliable_coverage"] = t.aligned_independent / t.decisions
        t["independent_peer_coverage"] = t.independent_peer / t.decisions
        t["episode_reliable_coverage"] = t.episodes_aligned / t.episodes
        t["training_weighted_purity"] = t.purity_sum / t.rubric_group
        t["defining_mismatch"] = t.mismatch_sum / t.rubric_group
    pools = rollup(
        scopes(add_all(add_all(hist, "phase"), "split")), index + DIM, ["pools", "decisions_using_pool"]
    )
    n = rollup(pools, index, ["pools", "decisions_using_pool"])
    pooled = pooled.merge(n, on=index, validate="1:1")
    if not np.array_equal(pooled.decisions, pooled.decisions_using_pool):
        raise ValueError("Pool target counts do not reconcile to the decision census")
    if (pools.key != "fact_count_can_ask").any():
        standard = pools[pools.key != "fact_count_can_ask"]
        if not np.array_equal(standard.decisions_using_pool, standard.pools * standard.pool_rows):
            raise ValueError("Fixed-key census failed")
    bins = []
    for field in ("pool_rows", "unique_rollouts"):
        groups = pools.assign(
            size_bin=pd.cut(
                pools[field], [0, 1, 2, 4, 9, np.inf], labels=["1", "2", "3-4", "5-9", "10+"], ordered=True
            ).astype(str)
        )
        bands = rollup(groups, index + ["size_bin"], ["pools", "decisions_using_pool"])
        for col in ("pools", "decisions_using_pool"):
            bands["share_of_" + col] = bands[col] / bands.groupby(index)[col].transform("sum")
        bins.append(bands.assign(size_unit=field))
    by_seed.to_csv(OUT / "by_seed.csv", index=False)
    pooled.to_csv(OUT / "metrics.csv", index=False)
    pools.to_csv(OUT / "exact_group_sizes.csv", index=False)
    pd.concat(bins, ignore_index=True).to_csv(OUT / "group_size_distribution.csv", index=False)
    audit = {
        "archived_mode": "v7_phase_batch",
        "prior_comparisons": len(controls),
        "checked_trainer_rows": sum(a["trainer_rows"] for a in audits),
        "max_trainer_error": max(a["trainer_max_abs_error"] for a in audits),
        "runs": audits,
    }
    (OUT / "validation.json").write_text(json.dumps(audit, indent=2))
    print(audit["prior_comparisons"], "control rows matched", flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    runs = [r for r in json.loads(MANIFEST.read_text())["runs"] if r["algorithm"] == "gigpo"]
    stats, hist, audits = zip(*(run_one(r) for r in runs))
    summarize(pd.concat(stats), pd.concat(hist), audits)
