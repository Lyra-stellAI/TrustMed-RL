"""Replay the exact pre-action acquired result set and remaining workup budget."""

import argparse
import json
from collections import defaultdict
from itertools import combinations, pairwise

import numpy as np
import pandas as pd
from estimator import EPS, FLOOR, Production, factor
from event_credit_replay import isolate_unknown
from ordered_results_extract import OUT as ORDERS
from ordered_results_extract import PRIOR, ROOT, SEEDS
from workup_anchors import get_data, other_action, v8_signature
from workup_extract import input_paths

OUT = ROOT / "analysis/cumulative_evidence_anchor_20261208"
STEP = ["visit", "roll", "ordinal"]


def reconstruct(f, receipts, catalog):
    """Union source IDs at the first workup decision strictly after public delivery."""
    states = {}
    routes = {}
    state_id = np.empty(len(f), dtype=np.int32)
    route_id = np.empty_like(state_id)
    last_id = np.empty_like(state_id)
    stride = max(f.turn.max(), receipts.receipt_turn.max()) + 2
    width = int(f["roll"].max()) + 1
    episode = f.visit.to_numpy() * width + f["roll"].to_numpy()
    row_time = episode * stride + f.turn.to_numpy()
    if np.any(np.diff(row_time) <= 0):
        raise ValueError("Expected chronological workup steps within each rollout")
    rec_episode = receipts.visit.to_numpy() * width + receipts["roll"].to_numpy()
    after = np.searchsorted(row_time, rec_episode * stride + receipts.receipt_turn.to_numpy(), side="right")
    used = (after < len(f)) & (rec_episode == episode[after.clip(max=len(f) - 1)])
    if (receipts.receipt_turn < receipts.order_turn).any():
        raise ValueError("Result predates order")
    batches = defaultdict(lambda: defaultdict(set))
    unbound_rows = set()
    public = receipts.loc[used, ["receipt_turn", "rid", "event_ids"]]
    case_ids = f.case.to_numpy()
    for i, (turn, rid, ids) in zip(after[used], public.itertuples(index=False, name=None)):
        if not len(ids):
            unbound_rows.add(i)
            continue
        if tuple(ids) != catalog[case_ids[i], int(rid)]:
            raise ValueError("Archived receipt differs from its source record")
        batches[i][turn].update(ids)

    held = f.held.to_numpy()
    bad = f.bad_all.to_numpy()
    for i in range(len(f)):
        if i == 0 or episode[i] != episode[i - 1]:
            evidence, path, unbound = frozenset(), (), False
            last = ()
        unbound |= i in unbound_rows
        for _, batch in sorted(batches.get(i, {}).items()):
            new = tuple(sorted(batch.difference(evidence)))
            if new:
                evidence = evidence.union(new)
                path = (*path, new)
                last = new
        if unbound != bad[i] or (not unbound and len(evidence) != held[i]):
            raise ValueError(f"Acquired IDs disagree with the independent public receipt ledger at {i}")
        state_id[i] = states.setdefault(evidence, len(states))
        route_id[i] = routes.setdefault(path, len(routes))
        last_id[i] = states.setdefault(frozenset(last), len(states))
    return state_id, route_id, last_id, list(routes)


def opposite_order(left, right):
    """Find results whose relative delivery order really reversed across rollouts."""
    before = {eid: t for t, bundle in enumerate(left) for eid in bundle}
    after = {eid: t for t, bundle in enumerate(right) for eid in bundle}
    for a, b in combinations(sorted(before), 2):
        if (before[a] - before[b]) * (after[a] - after[b]) < 0:
            return [a, b]
    return []


def example(f, ids, good, route, paths, completed, choices, adv):
    eligible = good & f.fold.eq(0).to_numpy() & completed & f.legal.to_numpy() & (f.held.to_numpy() >= 2)
    rows = np.flatnonzero(eligible & (abs(adv) > 0.05))
    rows = rows[np.argsort(ids[rows], kind="stable")]
    bounds = np.r_[0, np.flatnonzero(np.diff(ids[rows])) + 1, len(rows)]
    roll = f["roll"].to_numpy()
    for start, end in pairwise(bounds):
        group = rows[start:end]
        if len(group) < 2 or adv[group].min() * adv[group].max() >= 0:
            continue
        for i, j in combinations(group, 2):
            if (
                roll[i] == roll[j]
                or choices[i] == choices[j]
                or route[i] == route[j]
                or adv[i] * adv[j] >= 0
            ):
                continue
            reversed_ids = opposite_order(paths[route[i]], paths[route[j]])
            if not reversed_ids:
                continue
            return [
                {
                    "case": f.at[k, "case"],
                    "visit": int(f.at[k, "visit"]),
                    "roll": int(f.at[k, "roll"]),
                    "turn": int(f.at[k, "turn"]),
                    "budget": int(f.at[k, "budget"]),
                    "receipts": paths[route[k]],
                    "reversed_pair": reversed_ids,
                    "acquired": sorted(v for bundle in paths[route[k]] for v in bundle),
                    "next_returned_categories": f.at[k, "returned_categories"],
                    "rtg": float(f.at[k, "rtg"]),
                    "step_advantage": float(adv[k]),
                }
                for k in (i, j)
            ]
    return []


def run(stem, catalog):
    f = get_data(stem, PRIOR / "features")
    steps = pd.read_parquet(
        ORDERS / f"{stem}-steps.parquet", columns=STEP + ["turn", "bad_all", "held", "last_n"]
    )
    f = f.merge(steps, on=STEP, validate="1:1").sort_values(STEP, ignore_index=True)
    if len(f) != len(steps):
        raise ValueError("Workup steps failed to align")
    orders = pd.read_parquet(
        ORDERS / f"{stem}-orders.parquet", columns=STEP + ["turn", "returned_categories"]
    )
    f = f.merge(orders, on=STEP + ["turn"], how="left", validate="1:1")
    base, _ = input_paths(stem)
    hist = pd.read_parquet(
        base / f"{stem}.parquet", columns=["visit", "roll", "phase", "history", "ordered"]
    )
    hist = hist[hist.phase == 1].copy()
    hist["workup_index"] = hist.groupby(["visit", "roll"], sort=False).cumcount()
    f["workup_index"] = f.groupby(["visit", "roll"], sort=False).cumcount()
    f = f.merge(
        hist, on=["visit", "roll", "workup_index"], how="left", validate="1:1", suffixes=("", "_native")
    )
    if f.history.isna().any():
        raise ValueError("Historical context failed to align")
    rec = pd.read_parquet(ORDERS / f"{stem}-receipts.parquet")
    evidence, route, last, paths = reconstruct(f, rec, catalog)
    print(stem, "reconstructed", len(f), "pre-action evidence sets", flush=True)
    valid = ~f.bad_all.to_numpy()
    exact = factor(f.visit, evidence, f.budget)
    # Extra fields are a separate sensitivity analysis of the equal-context assumption.
    opportunities = factor(f.ordered, f.capabilities, f.pending, f.unread, f.searches_left)
    context = factor(f.history, opportunities)
    methods = {
        "v8": (factor(f.visit, v8_signature(f)), np.ones(len(f), bool)),
        "evidence_budget": (isolate_unknown(exact, valid), valid),
        "evidence_budget_history": (isolate_unknown(factor(exact, f.history), valid), valid),
        "evidence_budget_opportunities": (isolate_unknown(factor(exact, opportunities), valid), valid),
        "evidence_budget_context": (isolate_unknown(factor(exact, context), valid), valid),
    }
    roll = f["roll"].to_numpy()
    rtg = f.rtg.to_numpy()
    completed = f.returned_categories.fillna("").ne("").to_numpy()
    choice = factor(f.returned_categories.fillna(""))
    legal = f.legal.to_numpy()
    subsets = {
        "all_workup": np.ones(len(f), bool),
        "before_first_result": f.held.eq(0).to_numpy(),
        "already_has_results": f.held.gt(0).to_numpy(),
        "just_received": f.last_n.gt(0).to_numpy(),
    }
    summaries, sizes = [], []
    splits = np.where(f.fold == 0, "holdout", "development")
    checkpoints = np.sort(f.checkpoint.unique())
    sample = f.checkpoint.isin(checkpoints[[0, len(checkpoints) // 2, -1]]).to_numpy()
    trainer = Production(ROOT / "verl-agent", f[sample])
    checks = {}
    for method, (ids, known) in methods.items():
        meta = pd.DataFrame({"group": ids, "roll": roll, "rtg": rtg, "split": splits})
        groups = meta.groupby("group").agg(
            n=("roll", "size"),
            rollouts=("roll", "nunique"),
            split=("split", "first"),
            mean=("rtg", "mean"),
            sd=("rtg", "std"),
        )
        group_size = groups.n.to_numpy()[ids]
        nr = groups.rollouts.to_numpy()[ids]
        cross = known & (nr >= 2)
        raw = (rtg - groups["mean"].to_numpy()[ids]) / (
            groups.sd.fillna(1.0).clip(lower=FLOOR).to_numpy()[ids] + EPS
        )
        error = float(np.max(abs(raw[sample] - trainer.step(ids[sample], rtg[sample]))))
        if not np.isfinite(error) or error > 1e-5:
            raise ValueError(f"Group normalization differs from trainer for {stem}/{method}: {error}")
        checks[method] = error
        if method != "v8" and np.any(known & (nr != group_size)):
            raise ValueError("A rollout visited the same exact remaining budget twice")
        adv = np.where(cross, raw, 0.0)
        material = abs(adv) > 0.05
        different = other_action(ids, roll, f.action.to_numpy(), legal, len(groups))
        different_order = other_action(ids, roll, choice, legal & completed, len(groups))
        different_history = other_action(ids, roll, factor(f.history), known, len(groups))
        different_context = other_action(ids, roll, context, known, len(groups))
        different_last = other_action(ids, roll, last, valid & known & f.held.gt(0).to_numpy(), len(groups))
        metrics = {
            "decisions": np.ones(len(f), int),
            "unknown": ~known,
            "one_rollout": known & ~cross,
            "peer": cross,
            "material": material,
            "alternate_step": material & different,
            "completed_orders": completed,
            "alternate_order": material & different_order,
            "peer_with_different_history": cross & different_history,
            "peer_with_different_context": cross & different_context,
            "peer_with_different_last": cross & different_last,
        }
        for split in ("holdout", "development"):
            for cohort, eligible in subsets.items():
                select = (splits == split) & eligible
                summaries.append(
                    dict(
                        stem=stem,
                        method=method,
                        split=split,
                        cohort=cohort,
                        **{field: int(np.sum(values[select])) for field, values in metrics.items()},
                    )
                )
        known_groups = groups.loc[np.unique(ids[known])]
        counts = known_groups.value_counts(["split", "rollouts"], sort=False).rename("groups").reset_index()
        sizes.append(counts.assign(stem=stem, method=method))
        if method in ("evidence_budget", "evidence_budget_context"):
            pair = example(f, ids, known, route, paths, completed, choice, adv)
            (OUT / f"{stem}-{method}-example.json").write_text(json.dumps(pair, indent=2), encoding="utf-8")
    pd.DataFrame(summaries).to_csv(OUT / f"{stem}-metrics.csv", index=False)
    pd.concat(sizes).to_csv(OUT / f"{stem}-sizes.csv", index=False)
    (OUT / f"{stem}-checks.json").write_text(json.dumps(checks, indent=2))
    print(stem, len(f), checks, flush=True)


def summarize():
    for name, dimensions in (
        ("metrics", ["method", "split", "cohort"]),
        ("sizes", ["method", "split", "rollouts"]),
    ):
        data = pd.concat([pd.read_csv(OUT / f"{s}-{name}.csv") for s in SEEDS], ignore_index=True)
        data["algorithm"] = data.stem.str.split("-").str[0]
        out = (
            data.drop(columns="stem")
            .groupby(["algorithm", *dimensions], as_index=False)
            .sum(numeric_only=True)
        )
        if name == "metrics":
            if not (out.peer + out.one_rollout + out.unknown).eq(out.decisions).all():
                raise ValueError("Decision support does not sum to the denominator")
            for field in ["peer", "one_rollout", "material", "alternate_step", "peer_with_different_last"]:
                out[field + "_rate"] = out[field] / out.decisions
            out["alternate_order_rate"] = out.alternate_order / out.completed_orders
        else:
            out["fraction_of_groups"] = out["groups"] / out.groupby(["algorithm", "method", "split"])[
                "groups"
            ].transform("sum")
        out.to_csv(OUT / f"{name}.csv", index=False)


def check_native():
    from collections import Counter

    from diagnostic_sufficiency import has_finding
    from event_id_alignment import RELEASE, lines, reward, staged

    path = RELEASE / "rl_train_cases.jsonl"
    manifest = json.loads((RELEASE / "manifest.json").read_bytes())
    if reward.file_hash(path) != manifest["files"][path.name]["sha256"]:
        raise ValueError("Native chart snapshot differs from the release manifest")
    cfg = staged.S.Config(
        profiles=path,
        out=OUT,
        images_dir=RELEASE / "media",
        panel_assets=RELEASE / "sources/panel_assets.parquet",
        panel_assets_dir=RELEASE / "media",
        menu_version=2,
        prompt_version=3,
        prompt_contract=3,
        integrity_check=False,
        anchor_mode=staged.S.ANCHOR_V9,
        corrupt_rate=0,
    )
    images = staged.load_image_index(RELEASE / "sources/image_index.jsonl")
    counts = Counter()
    for row in lines(path):
        ep = staged.parse_profile(staged.adapt_row(row, images, lines=True), cfg)
        if (ep.patient_case_id or ep.pmcid) != row["case_id"]:
            raise ValueError("Runtime case namespace differs from the patient ID")
        identities = Counter()
        env = staged.S.Env(cfg, ep)
        _, ids = env.workup_result_catalog
        if env.acquired_result_ids():
            raise ValueError("Result entered the anchor before the first order")
        for r, item in zip(ep.records, ep.source_items, strict=True):
            event = item["event_id"]
            if (
                not event
                or r.event_id != event
                or (has_finding(r.findings) and ids[r.rid] != f"event/{event}")
            ):
                raise ValueError(f"Native result identity was lost in {ep.pmcid}/{r.rid}")
            identities[event] += 1
        counts.update(
            patients=1,
            records=len(ep.records),
            distinct_events=len(identities),
            multiple_views=sum(n > 1 for n in identities.values()),
        )
    (OUT / "native_ids.json").write_text(json.dumps(dict(release=manifest["version"], **counts), indent=2))
    print(dict(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stems", nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--check-native", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if args.check_native:
        check_native()
    elif not args.summarize_only:
        chart = pd.read_parquet(
            ROOT / "analysis/workup_event_credit_20261208/archive_source_events.parquet"
        )
        sources = chart.explode("event_ids")
        if sources.event_ids.isna().any() or sources.duplicated(["case", "event_ids"]).any():
            raise ValueError("Cannot identify an archived result with its source record")
        catalog = {
            (case, rid): tuple(ids)
            for case, rid, ids in chart[["case", "rid", "event_ids"]].itertuples(index=False, name=None)
        }
        for stem in args.stems:
            run(stem, catalog)
    if not args.check_native and (args.summarize_only or set(args.stems) == set(SEEDS)):
        summarize()
