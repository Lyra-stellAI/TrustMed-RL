"""Offline workup group-size and local-credit replay, including a two-rollout backoff."""
import argparse
import json

import numpy as np
import pandas as pd

from estimator import PROTOCOL, Production, boundaries, candidate_moments, clinical_reference, factor
from event_credit_extract import OUT, PRIOR, ROOT, SEEDS
from workup_anchors import get_data, other_action, sign, v8_signature

KEYS = ["v8", "context", "ihc_event", "all_events", "ihc_backoff", "event_supported"]
RATIOS = {
    "one_step_decisions": ("single", "n"), "one_rollout_decisions": ("one_roll", "n"),
    "cross_rollout": ("cross", "n"), "unmapped": ("unknown", "n"),
    "nonzero": ("nz", "n"), "material": ("mat", "n"), "same_rollout_material": ("self_mat", "n"),
    "cross_material": ("cross_mat", "n"), "different_legal_action": ("alt", "n"),
    "different_action_material": ("alt_mat", "n"), "different_terminal_score": ("diff_terminal", "n"),
    "positive": ("pos", "n"), "negative": ("neg", "n"), "zero": ("zero_n", "n"),
    "reference_supported": ("ref_valid", "n"), "aligned": ("ref_aligned", "n"),
    "independent_aligned": ("cross_aligned", "n"), "opposed": ("ref_opposed", "n"),
    "purity": ("purity_sum", "quality_n"), "defining_mismatch": ("different_sum", "quality_n"),
    "suppressed_same_rollout_material": ("suppressed", "n"), "at_equal_return": ("equal_return", "n"),
    "backed_off": ("backoff_n", "n"), "mean_abs_adv": ("abs_adv_sum", "n"),
    "exact_events_with_peer": ("exact_cross", "n"), "exact_events_different_action_material": ("exact_alt_mat", "n"),
}


def isolate_unknown(group, valid):
    keys = group.copy()
    if not valid.all():
        keys[~valid] = keys.max() + 1 + np.arange((~valid).sum())
    return factor(keys)


def distinct_rollouts(group, roll, valid):
    pairs = pd.DataFrame({"group": group[valid], "roll": roll[valid]}).drop_duplicates()
    return np.bincount(pairs["group"].to_numpy(), minlength=group.max() + 1)


def split_with_peers(parent, detail, known_detail, eligible, roll):
    """Keep repeated detailed states if the remaining fallback bucket also has a peer."""
    child = factor(parent, detail)
    known = eligible & known_detail
    common = known & (distinct_rollouts(child, roll, known)[child] >= 2)
    remaining = distinct_rollouts(parent, roll, eligible & ~common)
    split = common & (remaining[parent] != 1)
    return factor(split, np.where(split, child, parent))


def candidates(f):
    visit, roll = f.visit.to_numpy(), f.roll.to_numpy()
    band = np.select([f.budget <= 0, f.budget <= 2], [0, 1], default=2)
    base = factor(visit, f.capabilities, f.pending, f.unread, band)
    context = factor(base, f.written_mask)
    parent = factor(base, f.focus)
    child = factor(parent, f.written_mask)
    valid_focus = ~f.bad_focus.to_numpy()
    all_valid = np.ones(len(f), bool)
    no = np.zeros(len(f), bool)
    # A partition, with one label per row. If any clean child has only one rollout,
    # pool the entire parent instead. No returns or chosen actions enter this decision.
    peers = pd.DataFrame(dict(child=child[valid_focus], roll=roll[valid_focus])).groupby("child").roll.nunique()
    rare_child = np.isin(child, peers.index[peers == 1]) & valid_focus
    backed = np.isin(parent, np.unique(parent[rare_child])) & valid_focus
    adaptive = factor(backed, np.where(backed, parent, child))
    # "Backed off" counts only decisions where the partition actually changed.
    changed = np.zeros(len(f), bool)
    sizes = pd.DataFrame(dict(parent=parent[valid_focus], child=child[valid_focus])).groupby("parent").child.nunique()
    changed[backed] = np.isin(parent[backed], sizes.index[sizes > 1])
    known_events = ~(f.bad_all | f.bad_focus).to_numpy()
    by_class = split_with_peers(parent, f.written_mask, all_valid, valid_focus, roll)
    full_detail = factor(f.written_mask, f.all_events)
    by_event = split_with_peers(by_class, full_detail, known_events, valid_focus, roll)
    offered = distinct_rollouts(parent, roll, valid_focus)[parent] >= 2
    retained = distinct_rollouts(by_event, roll, valid_focus)[by_event] >= 2
    if not np.array_equal(offered[valid_focus], retained[valid_focus]):
        raise ValueError("Refinement lost an independent rollout")
    full_ids = full_detail.copy()
    full_ids[~known_events] = -1
    coarse = pd.DataFrame({"group": by_event[valid_focus], "detail": full_ids[valid_focus]}).groupby("group").detail.agg(["min", "max"])
    relaxed = valid_focus & np.isin(by_event, coarse.index[(coarse["min"] < 0) | (coarse["min"] != coarse["max"])])
    opts = dict(v8=(factor(visit, v8_signature(f)), all_valid, no), context=(context, all_valid, no),
                ihc_event=(child, valid_focus, no),
                all_events=(factor(context, f.all_events), known_events, no),
                ihc_backoff=(adaptive, valid_focus, changed), event_supported=(by_event, valid_focus, relaxed))
    return {k: (isolate_unknown(ids, good), good, back) for k, (ids, good, back) in opts.items()}


def tally_frame(meta, stats, key):
    ids, index = pd.MultiIndex.from_frame(meta).factorize(sort=False)
    part = index.to_frame(index=False)
    part.columns = meta.columns
    for col, vals in stats.items():
        part[col] = np.bincount(ids, weights=vals, minlength=len(part))
    return part.assign(key=key)


def run(stem):
    f = get_data(stem, PRIOR / "features")
    e = pd.read_parquet(OUT / f"{stem}-events.parquet")
    keys = ["visit", "roll", "ordinal"]
    f = f.merge(e, on=keys, how="outer", indicator="event_join", validate="1:1").sort_values(keys, ignore_index=True)
    if not f.event_join.eq("both").all():
        raise ValueError("Unaligned workup state ledger")
    f["split"] = np.where(f.fold == 0, "holdout", "development")
    bank = dict(np.load(PRIOR / "features" / f"{stem}-observations.npz"))
    returns = np.ascontiguousarray(f.rtg.to_numpy()[:, None])
    (support, ref_mean, scale, ptr, pairs), starts, dset = clinical_reference(f, bank, returns)
    ref_sign = sign(((returns-ref_mean)/scale)[:, 0])
    valid_ref = (support >= 2) & (ref_sign != 0)
    roll, split = f.roll.to_numpy(), f.split.to_numpy()
    outputs = {k: [] for k in ("by_case", "by_action", "by_exposure", "sizes", "example")}
    opts = candidates(f)
    # Validate native renaming on patients with a verified one-to-one mapping of ALL archived IHC events.
    iv = f.verified_native.to_numpy() & ~f.bad_focus.to_numpy()
    if iv.any():
        native = factor(opts["context"][0][iv], f.native_focus.to_numpy()[iv])
        check = pd.DataFrame(dict(archive=opts["ihc_event"][0][iv], native=native))
        if check.groupby("archive").native.nunique().max() != 1 or check.groupby("native").archive.nunique().max() != 1:
            raise ValueError("Native ID relabelling changed groups")
    if stem == "gigpo-1":
        prior = pd.read_csv(PRIOR / "event_id_anchor_example.csv")
        p = f.assign(local_group=opts["ihc_event"][0])
        q = prior[prior.stem == stem].merge(p[["visit","roll","turn","local_group"]], left_on=["visit","rollout","turn"],
                                           right_on=["visit","roll","turn"], validate="1:1")
        if len(q) != (prior.stem == stem).sum() or q.groupby("local_group").event_key.nunique().max() != 1 or q.groupby(["visit","event_key"]).local_group.nunique().max() != 1:
            raise ValueError("Full replay differs from the previous trace-level validation")
    audit = {"n": len(f), "patients": f.case.nunique(), "visits": f.visit.nunique(), "bad_all": int(f.bad_all.sum()),
             "bad_focus": int(f.bad_focus.sum()), "verified_native_decisions": int(iv.sum()), "trainer_max_abs_error": {}}
    # Full checkpoints, keeping every workup decision and trajectory in that phase.
    checkpoints = np.sort(f.checkpoint.unique())
    sample = f.checkpoint.isin(checkpoints[[0, len(checkpoints)//2, -1]]).to_numpy()
    production = Production(ROOT / "verl-agent", f.loc[sample])
    for key, (ids, good, backed) in opts.items():
        order = np.argsort(ids, kind="stable")
        bounds = boundaries(ids[order])
        first = order[bounds[:-1]]
        mean, raw, _, size, nr, purity, mismatch = candidate_moments(order, bounds, roll, returns, starts, dset, ptr, pairs)
        raw, mean = raw[:, 0], mean[:, 0]
        native = production.step(ids[sample], returns[sample, 0])
        error = np.max(np.abs(native-raw[sample]))
        if not np.isfinite(error) or error > 1e-5:
            raise ValueError(f"Disagreement with training fork: {stem} {key} {error}")
        audit["trainer_max_abs_error"][key] = float(error)
        cross = good & (nr >= 2)
        requires_peer = key in ("ihc_backoff", "event_supported")
        adv = np.where(cross if requires_peer else good, raw, 0.)
        material = np.abs(adv) > PROTOCOL["direction_epsilon"]
        quality = good & (size > 1) & f.has_rubric.to_numpy()
        n_group = len(first)
        different_action = good & other_action(ids, roll, f.action.to_numpy(), f.legal.to_numpy(), n_group)
        def different(values):
            return (np.maximum.reduceat(values[order], bounds[:-1]) -
                    np.minimum.reduceat(values[order], bounds[:-1]))[ids] > 1e-6
        all_known = np.logical_and.reduceat((~(f.bad_all | f.bad_focus)).to_numpy()[order], bounds[:-1])[ids]
        exact_peers = cross & all_known & ~different(f.all_events.to_numpy())
        aligned = good & valid_ref & (sign(adv) == ref_sign)
        stats = dict(n=np.ones(len(f)), single=good & (size==1), one_roll=good & (nr==1), cross=cross,
                     unknown=~good, nz=np.abs(adv)>1e-6, mat=material, self_mat=material & ~cross,
                     cross_mat=material & cross, alt=different_action, alt_mat=material & different_action,
                     diff_terminal=cross & different(f.terminal.to_numpy()), pos=adv>1e-6, neg=adv< -1e-6,
                     zero_n=np.abs(adv)<=1e-6, ref_valid=valid_ref, ref_aligned=aligned, cross_aligned=aligned & cross,
                     ref_opposed=good & valid_ref & (sign(adv) == -ref_sign), quality_n=quality,
                     purity_sum=np.where(quality, purity, 0), different_sum=np.where(quality, mismatch, 0),
                     suppressed=good & (np.abs(raw)>0.05) & ~material,
                     equal_return=good & ~different(f.rtg.to_numpy()), backoff_n=backed, abs_adv_sum=np.abs(adv),
                     exact_cross=exact_peers, exact_alt_mat=exact_peers & different_action & material)
        outputs["by_case"].append(tally_frame(f[["case","split","verified_native"]], stats, key))
        outputs["by_action"].append(tally_frame(f[["verb","split"]], stats, key))
        outputs["by_exposure"].append(tally_frame(f[["ihc_state","split"]], stats, key))
        h = pd.DataFrame(dict(split=split[first], steps=size[first], rollouts=nr[first], mapped=good[first]))
        hist = h[h.mapped].value_counts(["split","steps","rollouts"], sort=False).rename("groups").reset_index()
        hist["decisions"] = hist.steps * hist.groups
        if hist.decisions.sum() != good.sum() or np.any((nr>size) | (nr>9)):
            raise ValueError("Group histogram and step ledger disagree")
        outputs["sizes"].append(hist.assign(key=key))
        ex = (f.case == "PMC4144218") & (f.visit == 1086) if stem=="gigpo-1" else np.zeros(len(f),bool)
        if np.any(ex):
            exdf = f.loc[ex, ["case","visit","roll","turn","ordinal","verb","ihc_state","dx_label","terminal","rtg",
                              "local_action_penalties"]].copy()
            exdf["key"], exdf["group"] = key, ids[ex]
            exdf["group_steps"], exdf["group_rollouts"] = size[ex], nr[ex]
            exdf["group_mean"], exdf["step_advantage"] = mean[ex], adv[ex]
            exdf["backed_off"] = backed[ex]
            outputs["example"].append(exdf)
    for part, frames in outputs.items():
        if frames:
            pd.concat(frames, ignore_index=True).assign(stem=stem).to_parquet(OUT/f"{stem}-{part}.parquet",index=False)
    (OUT/f"{stem}-audit.json").write_text(json.dumps(audit, indent=2))
    print(stem, "verified", len(f), "decisions; trainer error", max(audit["trainer_max_abs_error"].values()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stems", nargs="+", default=SEEDS)
    args = parser.parse_args()
    for selected in args.stems:
        run(selected)
