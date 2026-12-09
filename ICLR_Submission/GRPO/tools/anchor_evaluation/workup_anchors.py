"""Evaluate prespecified workup keys against the v6 clinical-reference advantage."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from workup_extract import CLASSES, OLD, OUT, ROOT, SEEDS, input_paths, ledger, reward
from estimator import EPS, FLOOR, PROTOCOL, Production, boundaries, candidate_moments, clinical_reference, factor

DESCRIPTIONS = {
    "v8": "Capped held counts in five classes, capped image-report count, any unread image",
    "orders": "Five flags for classes ever ordered",
    "results4": "Written record exists in laboratory, pathology, imaging and physical exam",
    "results": "Five substantive written-finding flags and any unread image",
    "orders_results": "Results plus five flags for classes ever requested",
    "results_last_yield": "Results plus yield of the last order (no prior order, no new return, text, image, both)",
    "results_cues": "Results plus explicit report-word flags for tests and physical exams",
    "results_opportunity": "Results plus allowed actions, pending specialist types and remaining workup budget band",
    "results_yield_opportunity": "Results/opportunity plus last order yield",
    "last_report": "Set of exact public class, name and finding triples newly returned by the last order",
    "all_reports": "Cumulative set of exact public class, name and finding triples",
    "latest": "Exact last visible feedback and attachments",
    "v8_last_yield": "v8 plus yield of the last order",
    "v8_opportunity": "v8 plus allowed actions, pending specialist types and remaining workup budget band",
    "v8_cues": "v8 plus explicit report-word flags for tests and physical exams",
}
# One fixed selection pass. All candidates and thresholds are defined independently of holdout.
RATIOS = dict(independent=("cross", "n"), different_action=("alternatives", "n"),
              mixed_dx=("mix_dx", "dx_steps"), useful=("aligned", "n"),
              independent_useful=("ind_aligned", "n"), sign_agreement=("aligned", "valid"),
              reference_direction=("valid", "n"), purity=("purity_sum", "group_eval"),
              defining_mismatch=("mismatch_sum", "group_eval"), operational_net=("net", "labelled"))
SPEC = ("Select on development patients only. Maximize reference-aligned decisions per all decisions, "
        "requiring purity and sign agreement at least v8, defining mismatch at most v8 and nonnegative "
        "net change in operationally labelled action alignment. Use v8 for exact ties. Check once on holdout.")


def v8_signature(f):
    v8 = np.minimum(f.reports.to_numpy(dtype=int), 3)
    for j in range(5):
        v8 = 4 * v8 + np.minimum(f[f"h{j}"].to_numpy(dtype=int), 3)
    return 2 * v8 + f.unread.to_numpy()


def key_fields(f):
    v8 = v8_signature(f)
    four = sum((1 << j) * (f[f"w{j}"] > 0).astype(int) for j in (0, 1, 2, 4))
    result = 2 * f.written_mask + f.unread
    band = np.select([f.budget <= 0, f.budget <= 2], [0, 1], default=2)
    opportunity = factor(f.capabilities, f.pending, band)
    return dict(v8=v8, orders=f.orders_mask, results4=four, results=result,
                orders_results=factor(result, f.orders_mask), results_last_yield=factor(result, f.last_yield),
                results_cues=factor(result, f.cue_mask), results_opportunity=factor(result, opportunity),
                results_yield_opportunity=factor(result, f.last_yield, opportunity),
                last_report=f.last_bundle, all_reports=f.all_reports, latest=f.latest,
                v8_last_yield=factor(v8, f.last_yield), v8_opportunity=factor(v8, opportunity),
                v8_cues=factor(v8, f.cue_mask))


def sign(x):
    tol = PROTOCOL["direction_epsilon"]
    return (x > tol).astype(np.int8) - (x < -tol).astype(np.int8)


def get_data(stem, directory):
    base, _ = input_paths(stem)
    cols = ["visit", "roll", "phase", "fold", "unread", "reports", "action", "legal", "retry"]
    cols += [f"{prefix}{j}" for prefix in ("h", "w") for j in range(5)]
    native = pd.read_parquet(base / f"{stem}.parquet", columns=cols)
    s = pd.read_parquet(OLD / f"{stem}-states.parquet",
                        columns=["case", "checkpoint", "phase_index", "visit", "roll", "ordinal",
                                 "capabilities", "pending", "budget", "searches_left", "latest", "action_label"])
    for a, b in [("visit", "visit"), ("roll", "roll"), ("phase", "phase_index")]:
        if not np.array_equal(native[a], s[b]):
            raise ValueError(f"Misaligned {a} in {stem}")
    use = (native.phase == 1) & (s.checkpoint >= 0)
    f = pd.concat([native[use], s.loc[use].drop(columns=["visit", "roll", "phase_index"])], axis=1)
    x = pd.read_parquet(directory / f"{stem}-workup.parquet")
    f = f.merge(x, on=["visit", "roll", "ordinal"], how="outer", validate="1:1", indicator=True)
    if not f._merge.eq("both").all():
        raise ValueError("Missing v6 decisions")
    roster, _ = ledger(stem)
    # Mirror the trainer's one vote per trajectory (its largest unpenalized terminal score).
    roster["terminal"] = roster.v6_env_rewards.map(lambda x: x.sum())
    roster["best"] = roster.terminal + roster.local_action_penalties.map(max)
    grp = roster.groupby("visit").best
    roster["mu"] = grp.transform("mean").where(grp.transform("size") > 1, 0)
    roster["sd"] = grp.transform("std").fillna(1.).clip(lower=FLOOR)
    roster["dx_label"] = np.where((roster.task == "answer") & (roster.outcome == "dx") &
                                  roster.diagnosis_score.isin([0., 1.]), roster.diagnosis_score, -1)
    penalty = roster[["visit", "roll", "local_action_penalties"]].explode("local_action_penalties")
    penalty["ordinal"] = penalty.groupby(["visit", "roll"], sort=False).cumcount()
    f = f.merge(roster[["visit", "roll", "mu", "sd", "terminal", "dx_label"]], on=["visit", "roll"], validate="m:1")
    f = f.merge(penalty, on=["visit", "roll", "ordinal"], validate="1:1")
    if len(f) != len(x):
        raise ValueError("Episode joins changed the row count")
    f["episode_adv"] = (f.terminal + f.local_action_penalties.astype(float) - f.mu) / (f.sd + EPS)
    return f.sort_values(["visit", "roll", "ordinal"], ignore_index=True)


def evaluate(stem, directory, out):
    f = get_data(stem, directory)
    bank = dict(np.load(directory / f"{stem}-observations.npz"))
    returns = f.rtg.to_numpy()[:, None].copy()
    clinical, starts, dset = clinical_reference(f, bank, returns)
    support, mean_ref, scale, ptr, pairs = clinical
    reference = sign(((returns - mean_ref) / scale)[:, 0])
    valid = (support >= PROTOCOL["primary_support"]) & (reference != 0)
    label = f.action_label.to_numpy()
    ep_adv = f.episode_adv.to_numpy()
    dx = f.dx_label.to_numpy()
    rubric = f.has_rubric.to_numpy()
    codes, cases = pd.factorize(f.case, sort=False)
    meta = f[["case", "fold"]].drop_duplicates().set_index("case").loc[cases].rename_axis("case").reset_index()
    meta["split"] = np.where(meta.fold == 0, "holdout", "development")
    stage = np.select([f.written_mask != 0, f.orders_mask != 0], ["written result available", "ordered, no written result"],
                      default="before first order")
    slices = pd.DataFrame(dict(split=np.where(f.fold == 0, "holdout", "development"), state=stage))
    slice_codes, levels = pd.MultiIndex.from_frame(slices).factorize(sort=False)
    slice_meta = levels.to_frame(index=False)
    slice_meta.columns = slices.columns
    summaries, stratified = [], []
    candidates = key_fields(f)
    if set(candidates) != set(DESCRIPTIONS):
        raise ValueError("Candidate catalog is incomplete")
    roll = f.roll.to_numpy()
    for name, fields in candidates.items():
        group = factor(f.visit, fields)
        ix = np.argsort(group, kind="stable")
        bounds = boundaries(group[ix])
        _, adv, _, size, rolls, purity, mismatch = candidate_moments(ix, bounds, roll, returns, starts, dset, ptr, pairs)
        if name == "v8":
            # Cross-check the numerical estimator on one complete checkpoint with the training fork.
            sample = f.checkpoint == f.checkpoint.min()
            native = Production(ROOT / "verl-agent", f.loc[sample])
            actual = native.step(group[sample], returns[sample, 0])
            np.testing.assert_allclose(adv[sample, 0], actual, atol=1e-5, rtol=0)
        step = adv[:, 0]
        aligned = valid & (sign(step) == reference)
        group_eval = (size > 1) & rubric
        ngrp = len(bounds) - 1
        # Existence of a different legal action in a different rollout, not just another timestamp.
        alternatives = other_action(group, roll, f.action.to_numpy(), f.legal.to_numpy(), ngrp)
        # A trajectory has one final diagnosis, so opposite labels automatically imply different rollouts.
        correct = np.bincount(group, weights=(dx == 1), minlength=ngrp) > 0
        incorrect = np.bincount(group, weights=(dx == 0), minlength=ngrp) > 0
        stats = dict(n=np.ones(len(f)), cross=rolls >= 2, alternatives=alternatives, dx_steps=dx >= 0,
                     mix_dx=(dx >= 0) & correct[group] & incorrect[group], valid=valid, aligned=aligned,
                     ind_aligned=aligned & (rolls >= 2), group_eval=group_eval,
                     purity_sum=np.where(group_eval, purity, 0), mismatch_sum=np.where(group_eval, mismatch, 0),
                     labelled=label != 0, net=((label != 0) & (sign(ep_adv + step) == label)).astype(int)
                     - ((label != 0) & (sign(ep_adv) == label)).astype(int))
        block = meta.copy()
        sliced = slice_meta.copy()
        for col, value in stats.items():
            block[col] = np.bincount(codes, weights=value)
            sliced[col] = np.bincount(slice_codes, weights=value)
        summaries.append(block.assign(key=name, stem=stem))
        stratified.append(sliced.assign(key=name, stem=stem))
    pd.concat(summaries, ignore_index=True).to_parquet(out / f"{stem}-anchor-tallies.parquet", index=False)
    pd.concat(stratified, ignore_index=True).to_parquet(out / f"{stem}-anchor-states.parquet", index=False)
    print(stem, len(f), "workup decisions evaluated", flush=True)


@njit(cache=True)
def other_action(group, roll, action, legal, ng):
    # Two distinct legal action IDs per rollout suffice to answer each "exists another" query.
    first = np.full((ng, roll.max() + 1), -1, np.int32)
    multiple = np.zeros(first.shape, np.bool_)
    for i in range(len(group)):
        if legal[i]:
            g, r, a = group[i], roll[i], action[i]
            if first[g, r] == -1:
                first[g, r] = a
            elif first[g, r] != a:
                multiple[g, r] = True
    result = np.zeros(len(group), np.bool_)
    for i in range(len(group)):
        if legal[i]:
            g = group[i]
            for r in range(first.shape[1]):
                if r != roll[i] and first[g, r] >= 0 and (multiple[g, r] or first[g, r] != action[i]):
                    result[i] = True
                    break
    return result


def rates(frame, by):
    sums = frame.groupby(by, as_index=False, observed=True)[list({v for pair in RATIOS.values() for v in pair})].sum()
    for k, (num, den) in RATIOS.items():
        sums[k] = sums[num] / sums[den].replace(0, np.nan)
    return sums[by + ["n"] + list(RATIOS)]


def verify_inventory(out):
    inventory = pd.read_csv(OLD.parent / "report/v8_anchor_key_inventory.csv").query("phase == 'workup'").copy()
    fields = inventory.state_json.map(json.loads)
    raw = pd.DataFrame(fields.to_list()).fillna(0).rename(columns={
        **{k: f"h{j}" for j, k in enumerate(CLASSES)}, "image_reports": "reports", "unread_images": "unread"})
    signatures = v8_signature(raw.assign(unread=raw.unread.astype(int)))
    assert len(set(signatures)) == len(inventory)
    arms = {}
    for arm in ("gigpo", "grpo"):
        counts = np.zeros(8192, dtype=np.int64)
        for stem in [s for s in SEEDS if s.startswith(arm + "-")]:
            base, _ = input_paths(stem)
            s = pd.read_parquet(OLD / f"{stem}-states.parquet", columns=["phase_index", "checkpoint"])
            f = pd.read_parquet(base / f"{stem}.parquet", columns=["reports", "unread"] + [f"h{j}" for j in range(5)])
            counts += np.bincount(v8_signature(f[(s.phase_index == 1) & (s.checkpoint >= 0)]), minlength=len(counts))
        expected = np.zeros_like(counts)
        expected[signatures] = inventory[arm + "_main_decisions"]
        np.testing.assert_array_equal(counts, expected)
        arms[arm] = dict(states=int((counts > 0).sum()), decisions=int(counts.sum()))
    tiers = ["defining", "major"]
    cols = [t + suffix for t in tiers for suffix in ("_observed", "_observed_upper")]
    filters = [(k, "=", v) for k, v in dict(variant="main", stage="training", status="scored", outcome="dx").items()]
    rows = pd.read_parquet(reward.DEFAULT_OUT / "episode_rewards.parquet", columns=cols, filters=filters)
    audit = dict(v8_all_states_equal_stored_inventory_by_arm=arms,
                 observed_v8_workup_keys=int(((inventory.gigpo_main_decisions + inventory.grpo_main_decisions) > 0).sum()),
                 scored_dx=len(rows))
    for t in tiers:
        audit[f"scored_dx_with_distinct_{t}_upper_bound"] = int((rows[t+"_observed"] != rows[t+"_observed_upper"]).sum())
    (out / "verification.json").write_text(json.dumps(audit, indent=2))


def summarize(directory, out):
    all_rows = pd.concat([pd.read_parquet(directory / f"{s}-anchor-tallies.parquet") for s in SEEDS])
    dev = rates(all_rows[all_rows.split == "development"], ["key"]).set_index("key")
    baseline = dev.loc["v8"]
    feasible = ((dev.purity >= baseline.purity - 1e-12) &
                (dev.defining_mismatch <= baseline.defining_mismatch + 1e-12) &
                (dev.sign_agreement >= baseline.sign_agreement - 1e-12) & (dev.operational_net >= -1e-12))
    ranking = dev.loc[feasible].assign(tie=lambda x: x.index == "v8").sort_values(["useful", "tie"], ascending=False)
    winner = str(ranking.index[0]) if len(ranking) else "v8"
    out.mkdir(parents=True, exist_ok=True)
    (out / "anchor_selection.json").write_text(json.dumps(dict(rule=SPEC, development_pick=winner,
                                        feasible=feasible[feasible].index.tolist(), candidates=DESCRIPTIONS), indent=2))
    dev.assign(feasible=feasible).to_csv(out / "anchor_development.csv")
    all_rows["algorithm"] = all_rows.stem.str.split("-").str[0]
    rates(all_rows, ["split", "key"]).to_csv(out / "anchor_candidates.csv", index=False)
    rates(all_rows, ["stem", "split", "key"]).to_csv(out / "anchor_by_seed.csv", index=False)
    rates(all_rows, ["algorithm", "split", "key"]).to_csv(out / "anchor_by_algorithm.csv", index=False)
    by_state = pd.concat([pd.read_parquet(directory / f"{s}-anchor-states.parquet") for s in SEEDS])
    rates(by_state, ["state", "split", "key"]).to_csv(out / "anchor_by_observed_state.csv", index=False)
    held = all_rows[all_rows.split == "holdout"].groupby(["key", "case"]).sum(numeric_only=True)
    b = held.loc["v8"].sort_index()
    rng = np.random.default_rng(PROTOCOL["bootstrap_seed"])
    draws = rng.multinomial(len(b), np.full(len(b), 1 / len(b)), size=PROTOCOL["bootstrap_replicates"]).astype(float)
    intervals = []
    for key in DESCRIPTIONS:
        c = held.loc[key].loc[b.index]
        for metric, (num, den) in RATIOS.items():
            def boot(rows):
                return (draws @ rows[num].to_numpy()) / (draws @ rows[den].to_numpy())
            value = c[num].sum() / c[den].sum() - b[num].sum() / b[den].sum()
            low, high = np.quantile(boot(c) - boot(b), [.025, .975])
            intervals.append(dict(key=key, metric=metric, diff=value, low=low, high=high, patients=len(b)))
    pd.DataFrame(intervals).to_csv(out / "anchor_holdout_intervals.csv", index=False)
    verify_inventory(out)
    print("Development selection", winner, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stems", nargs="*", default=SEEDS)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    features = args.out / "features"
    for stem in args.stems:
        evaluate(stem, features, features)
    if args.summarize:
        summarize(features, args.out)
