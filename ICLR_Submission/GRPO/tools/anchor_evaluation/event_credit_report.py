"""Summarize the six offline event-anchor replays without mixing their training groups."""
import json

import numpy as np
import pandas as pd

from event_credit_extract import OUT, PRIOR, SEEDS
from event_credit_replay import KEYS, RATIOS


def load_part(part):
    frame = pd.concat([pd.read_parquet(OUT / f"{stem}-{part}.parquet") for stem in SEEDS], ignore_index=True)
    frame["source"] = frame.stem.str.split("-").str[0]
    return frame


def totals(frame, dimensions, counts, by_seed=False):
    parts = []
    for split in ("development", "holdout", "all"):
        sel = frame if split == "all" else frame[frame.split == split]
        groupings = [["stem"]] if by_seed else [["source"], []]
        for grouping in groupings:
            fields = [*grouping, "key", *dimensions]
            groups = sel.groupby(fields, observed=True, sort=False)
            results = groups[counts].sum()
            if "case" in sel:
                results["patients"] = groups.case.nunique()
            results = results.reset_index()
            if not grouping:
                results["source"] = "pooled"
            parts.append(results.assign(split=split))
    return pd.concat(parts, ignore_index=True)


def step_rates(frame, dimensions=(), by_seed=False):
    counts = list(dict.fromkeys(v for pair in RATIOS.values() for v in pair))
    out = totals(frame, dimensions, counts, by_seed=by_seed)
    for name, (num, den) in RATIOS.items():
        out[name] = out[num] / out[den].replace(0, np.nan)
    np.testing.assert_array_equal(out.one_roll + out.cross + out.unknown, out.n)
    assert (out.one_roll >= out.single).all()
    assert (out.alt_mat <= out.cross_mat).all() and (out.cross_mat <= out.mat).all()
    assert (out.loc[out.key.isin(["ihc_backoff", "event_supported"]), "self_mat"] == 0).all()
    assert (out.exact_cross <= out.cross).all() and (out.exact_alt_mat <= out.alt_mat).all()
    exact = out[out.key == "all_events"]
    np.testing.assert_array_equal(exact.exact_cross, exact.cross)
    return out


def group_sizes(frame, credit):
    measures = ["groups", "decisions"]
    exact = totals(frame, ["steps", "rollouts"], measures)
    idx = ["split", "source", "key"]
    counts = exact.groupby(idx)[measures].sum().rename(columns={"groups": "all_groups", "decisions": "mapped"})
    all_steps = credit.set_index(idx)[["n", "unknown", "single", "one_roll"]]
    checked = counts.join(all_steps)
    np.testing.assert_array_equal(checked.mapped + checked.unknown, checked.n)
    for col, measure in (("steps", "single"), ("rollouts", "one_roll")):
        singleton = exact[exact[col] == 1].groupby(idx).decisions.sum().reindex(checked.index, fill_value=0)
        np.testing.assert_array_equal(singleton, checked[measure])
    binned = []
    for col, breaks, bins in [
        ("steps", [0, 1, 2, 4, 8, 16, np.inf], ["1", "2", "3-4", "5-8", "9-16", "17+"]),
        ("rollouts", [0, 1, 2, 4, 9], ["1", "2", "3-4", "5-9"]),
    ]:
        size = pd.cut(exact[col], breaks, labels=bins, ordered=True)
        grouped = exact.assign(size_bin=size).groupby([*idx, "size_bin"], observed=True)[measures].sum().reset_index()
        joined = grouped.merge(checked[["all_groups", "mapped", "n"]], on=idx, validate="m:1")
        joined["fraction_of_groups"] = joined.groups / joined.all_groups
        joined["fraction_of_mapped_decisions"] = joined.decisions / joined.mapped
        joined["fraction_of_all_decisions"] = joined.decisions / joined.n
        binned.append(joined.assign(dimension=col))
    exact.to_csv(OUT / "group_sizes_exact.csv", index=False)
    pd.concat(binned, ignore_index=True).to_csv(OUT / "group_sizes_binned.csv", index=False)


def paired_intervals(cases):
    # Re-sample whole held-out patients, keeping all their visits, methods and seeds paired.
    metrics = ["one_rollout_decisions", "cross_material", "different_action_material",
               "independent_aligned", "purity", "defining_mismatch", "exact_events_with_peer",
               "exact_events_different_action_material"]
    counts = list(dict.fromkeys(v for m in metrics for v in RATIOS[m]))
    by_case = cases[cases.split == "holdout"].groupby(["case", "key"])[counts].sum()
    num_patients = by_case.index.get_level_values("case").nunique()
    rng = np.random.default_rng(20261208)
    weights = rng.multinomial(num_patients, np.full(num_patients, 1 / num_patients), size=2000).astype(float)
    fields = {col: by_case[col].unstack().reindex(columns=KEYS).to_numpy() for col in counts}
    draws = {col: weights @ val for col, val in fields.items()}
    rows = []
    for metric in metrics:
        num, den = RATIOS[metric]
        estimate = fields[num].sum(axis=0) / fields[den].sum(axis=0)
        bootstrap = draws[num] / draws[den]
        for a, b in [("ihc_event", "v8"), ("all_events", "v8"), ("ihc_backoff", "v8"),
                     ("ihc_backoff", "ihc_event"), ("all_events", "ihc_event"), ("ihc_event", "context"),
                     ("event_supported", "ihc_event"), ("event_supported", "ihc_backoff"),
                     ("event_supported", "all_events"), ("event_supported", "v8")]:
            i, j = KEYS.index(a), KEYS.index(b)
            low, high = np.quantile(100 * (bootstrap[:, i] - bootstrap[:, j]), [.025, .975])
            rows.append(dict(key=a, comparator=b, metric=metric, paired_patients=num_patients,
                             difference_pp=100*(estimate[i]-estimate[j]), low_pp=low, high_pp=high))
    pd.DataFrame(rows).to_csv(OUT / "holdout_paired_intervals.csv", index=False)


def example():
    frame = pd.read_parquet(OUT / "gigpo-1-example.parquet")
    detail = pd.read_csv(PRIOR / "observation_anchor_example.csv").rename(columns={"rollout": "roll"})
    detail = detail.loc[(detail.stem == "gigpo-1") & (detail.visit == 1086),
                        ["stem", "visit", "roll", "turn", "request", "pre_action_context", "pre_action_study_observations"]]
    joined = frame.merge(detail, on=["stem", "visit", "roll", "turn"], validate="m:1", how="left")
    if joined.pre_action_context.isna().any():
        raise ValueError("No published observations for the worked example")
    focus = joined[joined.key == "ihc_event"].copy()
    selected = focus.loc[(focus["roll"] == 8) & (focus.turn == 12), "group"].item()
    peers = focus[focus.group == selected].copy()
    assert peers.group_steps.eq(len(peers)).all() and peers.group_rollouts.eq(peers["roll"].nunique()).all()
    assert peers.ihc_state.eq("unseen").all() and peers.pre_action_context.nunique() == 1
    np.testing.assert_allclose(peers.step_advantage,
                               (peers.rtg - peers.rtg.mean()) / (max(.125, peers.rtg.std()) + 1e-6), atol=1e-6)
    peers.to_csv(OUT / "example_same_anchor.csv", index=False)
    selected_actions = ((joined["roll"] == 8) & (joined.turn == 12)) | ((joined["roll"] == 5) & (joined.turn == 13))
    joined[selected_actions].to_csv(OUT / "example_anchor_comparison.csv", index=False)
    exact = joined[joined.key == "all_events"]
    exam_group = exact.loc[(exact["roll"] == 2) & (exact.turn == 8), "group"].item()
    exam = exact[exact.group == exam_group]
    assert exam.dx_label.min() == 0 and exam.dx_label.max() == 1 and exam["roll"].nunique() == 4
    exam.to_csv(OUT / "example_exact_events.csv", index=False)
    focus.to_csv(OUT / "example_visit.csv", index=False)


def main():
    by_case = load_part("by_case")
    credit = step_rates(by_case)
    credit.to_csv(OUT / "credit_by_method.csv", index=False)
    step_rates(by_case, by_seed=True).to_csv(OUT / "credit_by_seed.csv", index=False)
    step_rates(load_part("by_action"), ["verb"]).to_csv(OUT / "credit_by_action.csv", index=False)
    step_rates(load_part("by_exposure"), ["ihc_state"]).to_csv(OUT / "credit_by_event_status.csv", index=False)
    native = step_rates(by_case[by_case.verified_native])
    native.to_csv(OUT / "native_ihc_check.csv", index=False)
    group_sizes(load_part("sizes"), credit)
    paired_intervals(by_case)
    example()
    cohort = json.loads((PRIOR / "cohort.json").read_text())
    audits = {s: json.loads((OUT / f"{s}-audit.json").read_text()) for s in SEEDS}
    all_v8 = credit.query("key == 'v8' and split == 'all' and source == 'pooled'").iloc[0]
    ho_v8 = credit.query("key == 'v8' and split == 'holdout' and source == 'pooled'").iloc[0]
    assert sum(v["n"] for v in audits.values()) == all_v8.n == cohort["workup_decisions"]
    assert all_v8.patients == cohort["scored_patients"] and ho_v8.n == 419153
    previous = pd.read_csv(PRIOR / "anchor_candidates.csv")
    for split in ("development", "holdout"):
        check = credit.query("key == 'v8' and source == 'pooled' and split == @split").iloc[0]
        old = previous.query("key == 'v8' and split == @split").iloc[0]
        np.testing.assert_allclose([check.cross_rollout, check.different_legal_action, check.independent_aligned,
                                    check.defining_mismatch], [old.independent, old.different_action,
                                                               old.independent_useful, old.defining_mismatch], atol=1e-9)
    episodes = pd.concat([pd.read_parquet(PRIOR / "features" / f"{s}-episodes.parquet",
                                          columns=["visit", "roll", "decisions"]).assign(stem=s) for s in SEEDS])
    entered = episodes[episodes.decisions > 0]
    visits = episodes.groupby(["stem", "visit"]).size()
    workup_visits = entered.groupby(["stem", "visit"]).size()
    assert len(episodes) == cohort["scored_episodes"] and entered.decisions.sum() == all_v8.n
    validation = dict(episodes=len(episodes), visits=len(visits), rollouts_with_workup=len(entered),
                      visits_with_workup=len(workup_visits), patients=int(all_v8.patients),
                      workup_decisions=int(all_v8.n), holdout_patients=int(ho_v8.patients),
                      holdout_workup_decisions=int(ho_v8.n), runs=audits,
                      max_trainer_abs_error=max(max(a["trainer_max_abs_error"].values()) for a in audits.values()))
    (OUT / "validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    print(f"Verified {int(all_v8.n):,} decisions on {int(all_v8.patients):,} patients", flush=True)


if __name__ == "__main__":
    main()
