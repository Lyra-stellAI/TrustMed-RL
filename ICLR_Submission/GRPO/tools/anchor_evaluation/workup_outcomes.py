"""Compare correct and incorrect workups within the same original visit, then weight patients equally."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from workup_extract import CLASSES, EP_COLS, LIST_COLS, OLD, OUT, SEEDS, input_paths

VISIT = ["stem", "visit"]
PAIR = VISIT + ["correct"]


def load(out):
    rows = pd.concat([pd.read_parquet(out / "features" / f"{s}-episodes.parquet").assign(stem=s)
                      for s in SEEDS], ignore_index=True)
    rows["algorithm"] = rows.stem.str.split("-").str[0]
    rows["fold"] = rows.case.map({c: int.from_bytes(hashlib.sha256(c.encode()).digest()[:4], "big") % 5
                                  for c in rows.case.unique()})
    rows["split"] = np.where(rows.fold == 0, "holdout", "development")
    return rows


def match(rows, where=None):
    use = (rows.task == "answer") & (rows.outcome == "dx") & rows.diagnosis_score.isin([0., 1.]) & (rows.decisions > 0)
    cohort = rows[use if where is None else (use & where)].copy()
    cohort["correct"] = cohort.diagnosis_score.astype(int)
    return cohort[cohort.groupby(VISIT).correct.transform("nunique") == 2].copy()


def attach_metrics(f):
    for col in ("test_items", "exam_items", "new_test_reports", "new_exam_reports", "new_pictures",
                "new_defining", "new_major", "orders_no_new", "consults", "searches",
                "first2_defining", "first2_major"):
        f["any_" + col] = (f[col] > 0).astype(float)
    for col in LIST_COLS:
        f["distinct_" + col] = f[col].map(len)
    f["no_yield_fraction"] = f.orders_no_new / f.order_actions.replace(0, np.nan)
    f["new_defining_if_available"] = (f.new_defining > 0).astype(float).where(f.defining_available > 0)
    f["new_major_if_available"] = (f.new_major > 0).astype(float).where(f.major_available > 0)


def bootstrap(weights, terms):
    # Different conditional measures can have different patient denominators.
    vals = terms.to_numpy()
    valid = np.isfinite(vals)
    value = np.divide(weights @ np.nan_to_num(vals), weights @ valid.astype(float))
    return np.quantile(value, [.025, .975], axis=0)


def comparison(f, label, interval, metrics=None):
    if metrics is None:
        metrics = [k for k in EP_COLS if k != "final_reports_id"] + [k for k in f.columns if k.startswith(("any_", "distinct_"))]
        metrics += ["no_yield_fraction", "new_defining_if_available", "new_major_if_available"]
    means = f.groupby(["case_id"] + PAIR, observed=True)[metrics].mean().unstack("correct")
    a, b = means.xs(1, axis=1, level=1), means.xs(0, axis=1, level=1)
    both = a.notna() & b.notna()
    c = a.where(both).groupby("case_id").mean()
    i = b.where(both).groupby("case_id").mean()
    result = pd.DataFrame(dict(correct=c.mean(), incorrect=i.mean(), difference=(c-i).mean(),
                               patients=(c-i).count(), visits=both.sum()))
    if interval:
        rng = np.random.default_rng(20261208)
        n = len(c)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=2000).astype(float)
        result["low"], result["high"] = bootstrap(weights, c-i)
    return result.rename_axis("metric").reset_index().assign(cohort=label)


def item_rates(f):
    # Each side totals one vote per patient; then one vote per matched visit for that patient.
    f = f.copy()
    f["group_n"] = f.groupby(PAIR).correct.transform("size")
    n_visits = f[["case_id"] + VISIT].drop_duplicates().groupby("case_id").size()
    f["weight"] = 1 / (len(n_visits) * f.case_id.map(n_visits) * f.group_n)
    np.testing.assert_allclose(f.groupby("correct").weight.sum().to_numpy(), [1., 1.])
    out = []
    for col in LIST_COLS:
        e = f[["case_id", "correct", "weight", col]].explode(col).dropna(subset=[col])
        rates = e.groupby([col, "correct"]).weight.sum().unstack(fill_value=0).reindex(columns=[0, 1], fill_value=0)
        rates.columns = ["incorrect", "correct"]
        rates["difference"] = rates.correct - rates.incorrect
        rates["mean_prevalence"] = (rates.correct + rates.incorrect) / 2
        rates["exposed_patients"] = e.groupby(col).case_id.nunique()
        rates["exposed_rollouts"] = e.groupby(col).size()
        out.append(rates.rename_axis("item").reset_index().assign(kind=col))
    return pd.concat(out, ignore_index=True).sort_values(["kind", "mean_prevalence"], ascending=[True, False])


def overlap(f):
    f = f.copy()
    f["order_set"] = [tuple(a) + tuple(b) for a, b in zip(f.test_orders, f.exam_orders)]
    den = f.groupby(["case_id"] + PAIR).size().unstack()
    den = den[1] * den[0]
    out = []
    for label, cols in dict(same_order_categories=["order_set"], same_written_findings=["final_reports_id"],
                            same_categories_and_findings=["order_set", "final_reports_id"]).items():
        groups = f.groupby(["case_id"] + VISIT + cols + ["correct"]).size().unstack(fill_value=0)
        equal = (groups[0] * groups[1]).groupby(["case_id"] + VISIT).sum()
        visit_rate = equal / den
        patient = visit_rate.groupby("case_id").mean()
        any_pair = (equal > 0).groupby("case_id").mean().mean()
        rng = np.random.default_rng(20261208)
        n = len(patient)
        draws = rng.multinomial(n, np.full(n, 1 / n), size=2000)
        lo, hi = np.quantile(draws @ patient.to_numpy() / n, [.025, .975])
        out.append(dict(match=label, patient_weighted_pair_rate=patient.mean(), low=lo, high=hi,
                        patient_weighted_visits_with_matching_pair=any_pair, matched_pairs=int(equal.sum()),
                        possible_pairs=int(den.sum()), visits=len(den), patients=n))
    return pd.DataFrame(out)


def ordering_sequence(f):
    pieces = []
    for stem, matched in f.groupby("stem"):
        base, _ = input_paths(stem)
        ids = ["visit", "roll"]
        s = pd.read_parquet(OLD / f"{stem}-states.parquet", columns=ids + [
            "ordinal", "phase_index", "action_type", "pending", "action_label"])
        order_cols = [f"o{j}" for j in range(len(CLASSES))]
        native = pd.read_parquet(base / f"{stem}.parquet", columns=ids + order_cols + ["reports", "unread"])
        if not np.array_equal(s[ids], native[ids]):
            raise ValueError(f"Timing snapshots out of order in {stem}")
        s = pd.concat([s, native.drop(columns=ids)], axis=1)
        s = s.merge(matched[ids], on=ids, validate="m:1").sort_values(ids + ["ordinal"])
        last = s.drop_duplicates(ids, keep="last").set_index(ids)
        if not last.action_type.eq("final_diagnosis").all():
            raise ValueError("Expected the final snapshot before the scored diagnosis")
        stats = pd.DataFrame(index=last.index)
        stats["image_linked_written_reports"] = last.reports
        stats["unread_at_diagnosis"] = last.unread
        for j, klass in enumerate(CLASSES):
            stats["ever_ordered_" + klass] = (last[f"o{j}"] > 0).astype(float)
        subsequent = s.groupby(ids, sort=False)[order_cols].shift(-1)
        placed = (s.phase_index == 1) & s.action_type.isin(["order_tests", "physical_examination"])
        changes = (subsequent[placed] - s.loc[placed, order_cols])
        if changes.isna().any().any() or (changes.min().min() < 0) or (changes.max().max() > 1):
            raise ValueError("Expected one transition from each executed order")
        first = pd.concat([s.loc[placed, ids], changes], axis=1).drop_duplicates(ids).set_index(ids)
        for j, klass in enumerate(CLASSES):
            stats["first_order_" + klass] = first[f"o{j}"].reindex(stats.index, fill_value=0)
        wait = s[(s.phase_index == 1) & s.pending.ne("")].copy()
        wait["match"] = wait.action_label.eq(1).astype(float)
        g = wait.groupby(ids, sort=False)["match"]
        stats["ever_offered_specialist"] = stats.index.isin(g.size().index).astype(float)
        stats["first_offered_consult_taken"] = g.first()
        stats["ever_consulted_when_offered"] = g.max()
        stats["fraction_pending_steps_consulted"] = g.mean()
        pieces.append(stats.reset_index().assign(stem=stem))
    events = pd.concat(pieces, ignore_index=True)
    metrics = [k for k in events if k not in VISIT + ["roll"]]
    joined = f.merge(events, on=VISIT + ["roll"], validate="1:1")
    return pd.concat([comparison(rows, name, True, metrics) for name, rows in
                      [("all", joined), ("gigpo", joined[joined.algorithm == "gigpo"]),
                       ("grpo", joined[joined.algorithm == "grpo"])]])


def main(out):
    eps = load(out)
    eps["diagnostic_group"] = np.select(
        [(eps.outcome == "dx") & (eps.diagnosis_score == n) for n in (1, 0, .5)],
        ["fully correct", "incorrect", "partial"], default=eps.outcome.astype(str).to_numpy())
    eps["entered_workup"] = eps.decisions > 0
    eps.groupby(["algorithm", "task", "diagnostic_group", "entered_workup"]).size().rename("episodes").to_csv(out / "cohort_flow.csv")
    f = match(eps)
    attach_metrics(f)
    two = match(eps, eps.decisions >= 2)
    attach_metrics(two)
    sub = {"all": f, "gigpo": f[f.algorithm == "gigpo"], "grpo": f[f.algorithm == "grpo"],
           "at_least_two_decisions": two, "holdout": f[f.split == "holdout"],
           "development": f[f.split == "development"]}
    tables = [comparison(frame, name, True) for name, frame in sub.items()]
    pd.concat(tables).to_csv(out / "within_visit_outcomes.csv", index=False)
    item_rates(f).to_csv(out / "orders_and_returned_finding_names.csv", index=False)
    overlap(f).to_csv(out / "opposite_diagnosis_pairs.csv", index=False)
    ordering_sequence(f).to_csv(out / "ordering_and_interpretation.csv", index=False)
    counts = []
    for name, frame in sub.items():
        counts.append(dict(cohort=name, episodes=len(frame), correct=int(frame.correct.sum()),
                           incorrect=int((1-frame.correct).sum()), visits=len(frame[VISIT].drop_duplicates()),
                           patients=frame.case_id.nunique()))
    direct = eps[(eps.task == "answer") & (eps.outcome == "dx") & eps.diagnosis_score.isin([0, 1])]
    audit = dict(scored_episodes=len(eps), scored_patients=eps.case_id.nunique(), workup_decisions=int(eps.decisions.sum()),
                 binary_answer_episodes=len(direct), binary_answer_workup=int((direct.decisions > 0).sum()),
                 partial_answer_workup=int(((eps.task == "answer") & (eps.diagnosis_score == .5) & (eps.decisions > 0)).sum()),
                 cohorts=counts)
    (out / "cohort.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    main(parser.parse_args().out)
