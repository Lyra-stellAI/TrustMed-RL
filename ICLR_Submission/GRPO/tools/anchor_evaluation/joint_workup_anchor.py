"""Test simultaneous acquired-result and held-record matching on the no-gate workup replay."""

import hashlib
import json

import numpy as np
import pandas as pd
from numba import njit

from all_phase_inputs import CACHE, MANIFEST, ROOT, stem
from all_phase_metrics import RATES, STATS, measure, normalized_episode
from all_phase_report import add_all, rollup, scopes
from cumulative_evidence import STEP, reconstruct
from estimator import EPS, FLOOR, boundaries, candidate_moments, clinical_reference, factor
from event_credit_replay import isolate_unknown
from ordered_results_extract import EVENT_RUN, OUT as ORDERS
from workup_anchor_backoff import OUT as PREVIOUS, Moments, use_fallback

OUT = ROOT / "analysis/joint_workup_anchor_20261209"
RUN = ["algorithm", "variant", "seed", "stage", "key", "split"]
COHORT = ["cohort", "algorithm", "key", "split"]
EXTRA = ["v9_pool_reduced", "v9_peer_lost", "exact_used", "fallback_used"]
COUNTS = [col for col in STATS if col not in ("episodes", "episodes_aligned")] + EXTRA
BINS = ["1", "2", "3-4", "5-9"]
OVERLAP = "joint_then_two_thirds"
SAME_TOTAL = "joint_then_two_thirds_same_total"
COMPARISONS = [
    ("v9", "joint_exact"),
    ("v8", "joint_exact"),
    ("joint_exact", OVERLAP),
    ("v9", OVERLAP),
    ("v8", OVERLAP),
    ("full_v8_budget", OVERLAP),
    (OVERLAP, SAME_TOTAL),
]


def result_sets(frame, name, catalog):
    """Reconstruct visible result ID sets from the six main runs' order and receipt ledgers."""
    work = frame.loc[(frame.phase == 1) & (frame.checkpoint >= 0), STEP + ["case", "evidence", "unbound"]]
    states = pd.read_parquet(ORDERS / f"{name}-steps.parquet", columns=STEP + ["turn", "held", "bad_all"])
    work = work.merge(states, on=STEP, how="left", validate="1:1").sort_values(STEP, ignore_index=True)
    if len(work) != len(states) or work.turn.isna().any() or not np.array_equal(work.bad_all, work.unbound):
        raise ValueError("Decision identities differ across the result and trajectory ledgers")
    receipts = pd.read_parquet(ORDERS / f"{name}-receipts.parquet")
    _, route, _, paths = reconstruct(work, receipts, catalog)
    members = [frozenset(e for batch in path for e in batch) for path in paths]
    binding = {}
    known = ~work.unbound.to_numpy()
    for code, path in np.unique(np.column_stack((work.evidence.to_numpy()[known], route[known])), axis=0):
        if binding.setdefault(code, members[path]) != members[path]:
            raise ValueError("An exact evidence ID refers to two different public sets")
    if len(set(binding.values())) != len(binding):
        raise ValueError("The same public result set was encoded under two evidence IDs")
    dictionary, flat, offsets = {}, [], [0]
    for code in range(work.evidence.max() + 1):
        flat.extend(sorted(dictionary.setdefault(e, len(dictionary)) for e in binding.get(code, ())))
        offsets.append(len(flat))
    return np.array(offsets), np.array(flat, dtype=np.int32)


@njit(cache=True)
def two_thirds(left, right, offsets, events):
    a, end_a = offsets[left], offsets[left + 1]
    b, end_b = offsets[right], offsets[right + 1]
    lengths = end_a - a + end_b - b
    if a == end_a or b == end_b:
        return False
    shared = 0
    while a < end_a and b < end_b:
        if events[a] == events[b]:
            shared += 1
            a += 1
            b += 1
        elif events[a] < events[b]:
            a += 1
        else:
            b += 1
    return 3 * shared >= 2 * (lengths - shared)


@njit(cache=True)
def nearby_pools(
    order, bounds, needs_peer, known, evidence, offsets, events, roll, rtg, starts, defining, ptr, pairs
):
    n = len(roll)
    step, size = np.zeros(n), np.ones(n, np.int32)
    purity, mismatch = np.full(n, np.nan), np.full(n, np.nan)
    members = np.zeros(n, np.int64)
    for b in range(len(bounds) - 1):
        ids = order[bounds[b] : bounds[b + 1]]
        for i in ids:
            members[i] = 1 << roll[i]
            if not (needs_peer[i] and known[i]):
                continue
            mean, m2, similar, different = rtg[i], 0.0, 0, 0
            for j in ids:
                if i == j or not known[j] or not two_thirds(evidence[i], evidence[j], offsets, events):
                    continue
                size[i] += 1
                members[i] |= 1 << roll[j]
                delta = rtg[j] - mean
                mean += delta / size[i]
                m2 += delta * (rtg[j] - mean)
                similar += pairs[ptr[i] + j - starts[i]]
                different += defining[i] != defining[j]
            if size[i] > 1:
                peers = size[i] - 1
                step[i] = (rtg[i] - mean) / (max(FLOOR, np.sqrt(max(0.0, m2) / peers)) + EPS)
                purity[i], mismatch[i] = similar / peers, different / peers
    return step, size, purity, mismatch, members


def paired_changes(states, splits, meta):
    for old, new in COMPARISONS:
        if old not in states or new not in states:
            continue
        prior, current = states[old], states[new]
        lost = prior.aligned & ~current.aligned
        gained = current.aligned & ~prior.aligned
        counts = dict(
            old_reliable=prior.aligned,
            new_reliable=current.aligned,
            became_singleton=prior.cross & ~current.cross,
            found_peer=~prior.cross & current.cross,
            retained=prior.aligned & current.aligned,
            lost_now_singleton=lost & ~current.cross,
            lost_now_weak=lost & current.cross & current.silent,
            lost_now_opposed=lost & current.cross & current.opposed,
            gained_previously_singleton=gained & ~prior.cross,
            gained_previously_weak=gained & prior.cross & prior.silent,
            gained_previously_opposed=gained & prior.cross & prior.opposed,
        )
        for split, mask in splits:
            yield dict(
                **meta,
                from_key=old,
                to_key=new,
                split=split,
                decisions=int(mask.sum()),
                **{label: int(np.count_nonzero(flag.to_numpy()[mask])) for label, flag in counts.items()},
            )


def evaluate(f, bank, run, event_sets, totals, histogram, transitions):
    f = f.sort_values(["visit", "phase", "roll", "ordinal"], ignore_index=True)
    episode = normalized_episode(f)[0][f.phase == 1]
    f = f.loc[f.phase == 1].reset_index(drop=True)
    visit, roll, budget = (f[k].to_numpy() for k in ("visit", "roll", "budget"))
    returns = f.rtg.to_numpy()[:, None]
    (support, mean, scale, ptr, pairs), starts, defining = clinical_reference(f, bank, returns)
    ref = ((returns - mean) / scale)[:, 0]
    original = factor(visit, f.v8, f.retry)
    count_budget = factor(original, budget)
    exact = isolate_unknown(factor(visit, f.evidence, budget), ~f.unbound.to_numpy())
    joint = factor(exact, f.v8)

    def moments(ids):
        order = np.argsort(ids, kind="stable")
        _, step, _, size, distinct, purity, mismatch = candidate_moments(
            order, boundaries(ids[order]), roll, returns, starts, defining, ptr, pairs
        )
        return Moments(step[:, 0], size, distinct, purity, mismatch)

    v8, limited, v9, both = (moments(ids) for ids in (original, count_budget, exact, joint))
    if any(np.any(m.size != m.distinct) for m in (limited, v9, both)):
        raise ValueError("Repeated workup budget in one rollout")
    if np.any(both.size > np.minimum(v9.size, limited.size)):
        raise ValueError("Joint pool must be an intersection")
    all_rows = np.ones(len(f), bool)
    none = ~all_rows
    stage = "warm_start" if f.checkpoint.iat[0] < 0 else "training"
    base = dict(algorithm=run["algorithm"], variant=run["variant"], seed=run["seed"], stage=stage)
    fallback_methods = {}
    for name, codes, fine in (("full_v8_budget", exact, v9), ("joint_then_v8_budget", joint, both)):
        keep = fine.distinct > 1
        backoff = ~keep & (limited.distinct > 1)
        data = use_fallback(keep, backoff, fine, limited)
        # At an exact remaining budget a pool without a peer is a single row.
        fallback_methods[name] = (data, [(codes, fine, keep), (count_budget, limited, ~keep)], keep, backoff)
    methods = {
        "v8": (v8, [(original, v8, all_rows)], none, none),
        "v9": (v9, [(exact, v9, all_rows)], v9.distinct > 1, none),
        "joint_exact": (both, [(joint, both, all_rows)], both.distinct > 1, none),
        **fallback_methods,
    }
    if event_sets is not None and stage == "training":
        keep = both.distinct > 1
        evidence = f.evidence.to_numpy()
        result_counts = np.diff(event_sets[0])[evidence]
        for name, parent in ((OVERLAP, count_budget), (SAME_TOTAL, factor(count_budget, result_counts))):
            order = np.argsort(parent, kind="stable")
            step, size, purity, mismatch, members = nearby_pools(
                order,
                boundaries(parent[order]),
                ~keep,
                ~f.unbound.to_numpy(),
                evidence,
                *event_sets,
                roll,
                returns[:, 0],
                starts,
                defining,
                ptr,
                pairs,
            )
            if roll.min() < 0 or roll.max() >= 63 or np.any(size > limited.size):
                raise ValueError("Invalid rollout membership in a focal overlap pool")
            peer = size > 1
            near = Moments(step, size, size, purity, mismatch)
            local_ids = factor(parent, members)
            methods[name] = (
                use_fallback(keep, peer, both, near),
                [(joint, both, keep), (local_ids, near, ~keep)],
                keep,
                peer,
            )
    hold = f.holdout.to_numpy()
    splits = (("development", ~hold), ("holdout", hold))
    states = {}
    for key, (data, routes, exact_used, fallback_used) in methods.items():
        metrics = measure(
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
            1.0 if stage == "warm_start" else 1.2,
        )
        metrics["v9_pool_reduced"] = both.size < v9.size
        metrics["v9_peer_lost"] = (both.distinct == 1) & (v9.distinct > 1)
        metrics["exact_used"], metrics["fallback_used"] = exact_used, fallback_used
        states[key] = metrics[["aligned", "cross", "silent", "opposed"]]
        for split, selected in splits:
            meta = dict(**base, key=key, split=split)
            totals.append(dict(**meta, **metrics.loc[selected, COUNTS].sum().to_dict()))
            for ids, pool, route in routes:
                indices = np.flatnonzero(selected & route)
                if not len(indices):
                    continue
                _, first, targets = np.unique(ids[indices], return_index=True, return_counts=True)
                distinct = pool.distinct[indices[first]]
                if distinct.max() > 9 or np.any(targets > pool.size[indices[first]]):
                    raise ValueError("Unexpected pool size")
                band = np.searchsorted([1, 2, 4, 9], distinct)
                for i, label in enumerate(BINS):
                    take = band == i
                    histogram.append(
                        dict(
                            **meta, size_bin=label, groups=int(take.sum()), decisions=int(targets[take].sum())
                        )
                    )
    transitions.extend(paired_changes(states, splits, base))


def cohorts(rows):
    pooled = scopes(rows)
    # The complete source-ID receipt ledgers cover the main training runs.
    return pooled[~pooled.key.isin([OVERLAP, SAME_TOTAL]) | (pooled.cohort == "main_training")]


def summarize(totals, histogram, transitions):
    by_seed = rollup(add_all(pd.DataFrame(totals), "split"), RUN, COUNTS)
    metrics = rollup(cohorts(by_seed), COHORT, COUNTS)
    for table in (metrics, by_seed):
        for rate, (num, den) in RATES.items():
            if num in table:
                table[rate] = table[num] / table[den].replace(0, np.nan)
    hist = rollup(
        cohorts(add_all(pd.DataFrame(histogram), "split")), COHORT + ["size_bin"], ["groups", "decisions"]
    )
    for key in ["groups", "decisions"]:
        hist["share_of_" + key] = hist[key] / hist.groupby(COHORT)[key].transform("sum")
    reconciled = metrics.merge(rollup(hist, COHORT, ["decisions"]), on=COHORT, validate="1:1")
    np.testing.assert_array_equal(reconciled.n, reconciled.decisions)
    base = pd.read_csv(PREVIOUS / "metrics.csv").query(
        "phase=='workup' and key in ['v8','v9','full_v8_budget']"
    )
    controls = metrics[metrics.key.isin(base.key)].merge(
        base, on=COHORT, how="outer", validate="1:1", indicator=True, suffixes=("", "_prior")
    )
    if not controls._merge.eq("both").all():
        raise ValueError("Missing prior workup stratum")
    for field in [c for c in COUNTS if c not in EXTRA]:
        np.testing.assert_allclose(controls[field], controls[field + "_prior"], atol=1e-6, rtol=1e-12)
    pairs = scopes(add_all(pd.DataFrame(transitions), "split"))
    main_only = pairs.from_key.isin([OVERLAP, SAME_TOTAL]) | pairs.to_key.isin([OVERLAP, SAME_TOTAL])
    pairs = pairs[(~main_only) | (pairs.cohort == "main_training")]
    fields = ["cohort", "algorithm", "split", "from_key", "to_key"]
    pairs = rollup(pairs, fields, [k for k in pairs if k not in fields + ["variant", "stage", "seed"]])
    np.testing.assert_array_equal(
        pairs.old_reliable,
        pairs.retained + pairs.lost_now_singleton + pairs.lost_now_weak + pairs.lost_now_opposed,
    )
    np.testing.assert_array_equal(
        pairs.new_reliable,
        pairs.retained
        + pairs.gained_previously_singleton
        + pairs.gained_previously_weak
        + pairs.gained_previously_opposed,
    )
    for key, count in (("from_key", "old_reliable"), ("to_key", "new_reliable")):
        ref = metrics[COHORT + ["n", "aligned", "cross"]].rename(columns={"key": key})
        matched = pairs.merge(ref, how="left", on=["cohort", "algorithm", "split", key], validate="m:1")
        np.testing.assert_array_equal(matched.aligned, matched[count])
        np.testing.assert_array_equal(matched.n, matched.decisions)
    OUT.mkdir(exist_ok=True, parents=True)
    metrics.to_csv(OUT / "metrics.csv", index=False)
    hist.to_csv(OUT / "group_size_distribution.csv", index=False)
    by_seed.to_csv(OUT / "by_seed.csv", index=False)
    pairs.to_csv(OUT / "paired_coverage_changes.csv", index=False)
    print(len(controls), "prior workup strata matched", flush=True)


if __name__ == "__main__":
    totals, histogram, transitions = [], [], []
    source = pd.read_parquet(
        EVENT_RUN / "archive_source_events.parquet", columns=["case", "rid", "event_ids"]
    )
    catalog = {(case, rid): tuple(events) for case, rid, events in source.itertuples(index=False, name=None)}
    for run in json.loads(MANIFEST.read_text())["runs"]:
        name = stem(run)
        f = pd.read_parquet(CACHE / f"{name}.parquet")
        f["holdout"] = f.case.map(
            {
                c: int.from_bytes(hashlib.sha256(c.encode()).digest()[:4], "big") % 5 == 0
                for c in f.case.unique()
            }
        )
        with np.load(CACHE / f"{name}-observations.npz") as archive:
            bank = dict(archive)
        event_sets = result_sets(f, name, catalog) if run["variant"] == "main" else None
        for _, chunk in f.groupby(f.checkpoint // 32, sort=True):
            evaluate(chunk, bank, run, event_sets, totals, histogram, transitions)
        print(name, "evaluated", flush=True)
    summarize(totals, histogram, transitions)
