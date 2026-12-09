"""Evaluate original and cumulative-evidence anchors on whole archived episodes."""

import argparse
import hashlib
import json
from collections import Counter

import numpy as np
import pandas as pd
import torch

from all_phase_inputs import CACHE, MANIFEST, OUT, stem
from estimator import (
    EPS,
    FLOOR,
    PROTOCOL,
    Production,
    boundaries,
    candidate_moments,
    clinical_reference,
    factor,
)
from event_credit_replay import isolate_unknown
from replay import sign
from workup_extract import OUT as WORK, ROOT

PHASES = ("history", "workup", "conclusion")
INDEX = ["algorithm", "seed", "variant", "stage", "key", "phase", "split"]
STATS = [
    "episodes",
    "episodes_aligned",
    "n",
    "cross",
    "unbound",
    "rubric_group",
    "mismatch_sum",
    "purity_sum",
    "mismatch_inclusive_sum",
    "purity_inclusive_sum",
    "nz",
    "material",
    "supported",
    "valid",
    "aligned",
    "opposed",
    "silent",
    "combined_valid",
    "combined_aligned",
    "dx2_valid",
    "dx2_aligned",
    "raw_joint_valid",
    "raw_joint_aligned",
    "independent_aligned",
]
RATES = {
    "nonzero_coverage": ("nz", "n"),
    "independent_decision_coverage": ("cross", "n"),
    "defining_mismatch": ("mismatch_sum", "rubric_group"),
    "training_weighted_purity": ("purity_sum", "rubric_group"),
    "defining_mismatch_including_self": ("mismatch_inclusive_sum", "rubric_group"),
    "purity_including_self": ("purity_inclusive_sum", "rubric_group"),
    "reference_direction_coverage": ("valid", "n"),
    "sign_agreement": ("aligned", "valid"),
    "combined_agreement": ("combined_aligned", "combined_valid"),
    "combined_agreement_dx2": ("dx2_aligned", "dx2_valid"),
    "combined_agreement_unboosted": ("raw_joint_aligned", "raw_joint_valid"),
    "reliable_coverage": ("aligned", "n"),
    "independent_reliable_coverage": ("independent_aligned", "n"),
    "episode_reliable_coverage": ("episodes_aligned", "episodes"),
}
GROUP = ["rows_per_group", "rollouts_per_group", "unresolved_group"]


def normalized_episode(f):
    best = f.groupby(["visit", "roll"], sort=False).score.max().rename("best").reset_index()
    group = best.groupby("visit", sort=False).best
    mean, sd = group.mean(), group.std()
    mean = mean.where(group.size() > 1, 0.0)
    centered = f.score.to_numpy() - f.visit.map(mean).to_numpy()
    normalized = centered / (f.visit.map(sd.fillna(1.0).clip(lower=FLOOR)).to_numpy() + EPS)
    return normalized, centered


def combined(ae, step, eligible, scale):
    joint = ae + step
    return np.where(eligible & (ae > 0) & (joint > 0), ae * scale + step, joint)


def measure(f, step, ref, support, ae, size, distinct, purity, mismatch, native, archived_scale):
    s, rs = sign(step), sign(ref)
    supported = support >= PROTOCOL["primary_support"]
    valid = supported & (rs != 0)
    aligned = valid & (s == rs)
    group = (size > 1) & f.has_rubric.to_numpy()
    peer_weight = (size - 1) / np.maximum(1, size)
    boost = f.boost.to_numpy()
    fields = {
        "n": np.ones(len(f), np.int8),
        "cross": distinct > 1,
        "unbound": f.unbound.to_numpy(),
        "rubric_group": group,
        "mismatch_sum": np.where(group, mismatch, 0),
        "purity_sum": np.where(group, purity, 0),
        "mismatch_inclusive_sum": np.where(group, peer_weight * mismatch, 0),
        "purity_inclusive_sum": np.where(group, peer_weight * purity + 1 / np.maximum(1, size), 0),
        "nz": abs(step) > PROTOCOL["numeric_epsilon"],
        "material": s != 0,
        "supported": supported,
        "valid": valid,
        "aligned": aligned,
        "opposed": valid & (s == -rs),
        "silent": valid & (s == 0),
        "independent_aligned": aligned & (distinct > 1),
    }
    for scale, den, num in (
        (archived_scale, "combined_valid", "combined_aligned"),
        (2.0, "dx2_valid", "dx2_aligned"),
        (1.0, "raw_joint_valid", "raw_joint_aligned"),
    ):
        target = sign(combined(ae, ref, boost, scale))
        actual = sign(combined(ae, step, boost, scale))
        good = supported & (target != 0)
        fields[den], fields[num] = good, good & (target == actual)
    if native and fields["nz"].any():
        raise ValueError("Native GRPO has no step estimator")
    return pd.DataFrame(fields)


def segment(f, bank, run, stage, summaries, histogram, parity):
    f = f.sort_values(["visit", "phase", "roll", "ordinal"], ignore_index=True)
    returns = f.rtg.to_numpy()[:, None]
    phase, roll = f.phase.to_numpy(), f["roll"].to_numpy()
    work = phase == 1
    (support, mean, scale, ptr, pairs), starts, dset = clinical_reference(f, bank, returns)
    ref = ((returns - mean) / scale)[:, 0]
    ae, centered_episode = normalized_episode(f)
    visits, episodes = f.visit.to_numpy(), factor(f.visit, roll)
    original = factor(phase, f.retry, f.v8)
    exact = factor(f.evidence, f.budget)

    # Always include visit and phase outside either signature's namespace.
    def hybrid(outside):
        selected = np.where(work, exact, outside)
        return isolate_unknown(factor(visits, phase, selected), ~f.unbound.to_numpy())

    keys = {
        "v9_v8_other": hybrid(original),
        "v9_logged_other": hybrid(f.logged.to_numpy()),
        "v8_all": factor(visits, phase, original),
    }
    if run["algorithm"] == "grpo":
        keys["native_grpo"] = None
    if run["variant"] == "meannorm":
        keys["v9_archived_mean_norm"] = keys["v9_v8_other"]
    holdout = f.holdout.to_numpy()
    folds = np.where(holdout, "holdout", "development")
    names = np.array(PHASES)[phase]
    common = dict(algorithm=run["algorithm"], seed=run["seed"], variant=run["variant"], stage=stage)
    archived_scale = np.where(f.checkpoint.to_numpy() < 0, 1.0, 1.2)
    checks = f.checkpoint.isin([-32, 0, 128, 255]).to_numpy()
    prod = Production(ROOT / "verl-agent", f[checks]) if checks.any() else None
    if prod:
        other = prod.episode(f.score.to_numpy()[checks])
        parity["episode_max_error"] = max(parity["episode_max_error"], float(np.max(abs(ae[checks] - other))))
        parity["episode_verified_rows"] += int(checks.sum())
        if run["algorithm"] == "grpo":
            from replay_pen_local import load_fork

            _, grpo, _ = load_fork(ROOT / "verl-agent")
            r = torch.tensor(f.score.to_numpy()[checks], dtype=torch.float32)[:, None]
            native = grpo(r, torch.ones_like(r), visits[checks], traj_index=roll[checks], epsilon=EPS)[0][
                :, 0
            ].numpy()
            parity["native_episode_max_error"] = max(
                parity["native_episode_max_error"], float(np.max(abs(ae[checks] - native)))
            )
    for key, ids in keys.items():
        native = ids is None
        mean_only = key == "v9_archived_mean_norm"
        candidate_episode, reference_step = ae, ref
        if native:
            step = np.zeros(len(f))
            size = distinct = np.zeros(len(f), dtype=int)
            purity = mismatch = np.full(len(f), np.nan)
        else:
            order = np.argsort(ids, kind="stable")
            bounds = boundaries(ids[order])
            baseline, step, _, size, distinct, purity, mismatch = candidate_moments(
                order, bounds, roll, returns, starts, dset, ptr, pairs
            )
            step = step[:, 0]
            if mean_only:
                step = (returns - baseline)[:, 0]
                candidate_episode, reference_step = centered_episode, (returns - mean)[:, 0]
            first = order[bounds[:-1]]
            bins = pd.DataFrame(
                dict(
                    phase=names[first],
                    split=folds[first],
                    rows_per_group=size[first],
                    rollouts_per_group=distinct[first],
                    unresolved_group=f.unbound.to_numpy()[first] & key.startswith("v9"),
                )
            )
            histogram.append(
                bins.value_counts(sort=False).rename("groups").reset_index().assign(key=key, **common)
            )
            if key.startswith("v9") and np.any(work & (size != distinct)):
                raise ValueError("One workup rollout visited the same exact budget twice")
            if prod:
                if mean_only:
                    from contextlib import redirect_stdout
                    from io import StringIO

                    with redirect_stdout(StringIO()):
                        groups = prod.ns["build_step_group"](ids[checks], visits[checks], False)
                    rtg = torch.tensor(returns[checks, 0], dtype=torch.float32)
                    mask = torch.ones((len(rtg), 1))
                    trainer = prod.ns["step_norm_reward"](rtg, mask, groups, EPS, True)[:, 0].numpy()
                    score = torch.tensor(f.score.to_numpy()[checks], dtype=torch.float32)[:, None]
                    centered = prod.ns["episode_norm_reward"](
                        score, mask, visits[checks], roll[checks], EPS, True
                    )[:, 0].numpy()
                    parity["episode_max_error"] = max(
                        parity["episode_max_error"], float(np.max(abs(centered - candidate_episode[checks])))
                    )
                else:
                    trainer = prod.step(ids[checks], returns[checks, 0])
                parity["step_max_error"] = max(
                    parity["step_max_error"], float(np.max(abs(step[checks] - trainer)))
                )
                parity["step_verified_rows"] += int(checks.sum())
        measure_rows = measure(
            f,
            step,
            reference_step,
            support,
            candidate_episode,
            size,
            distinct,
            purity,
            mismatch,
            native,
            archived_scale,
        )
        phases = [(name, phase == j) for j, name in enumerate(PHASES)]
        phases.extend(
            [
                ("all", np.ones(len(f), bool)),
                ("workup_before_first", work & f.evidence.eq(0).to_numpy() & ~f.unbound.to_numpy()),
                ("workup_after_result", work & ((f.evidence != 0) | f.unbound).to_numpy()),
            ]
        )
        for ph, scope in phases:
            for split, mask in (("holdout", scope & holdout), ("development", scope & ~holdout)):
                if mask.any():
                    counts = measure_rows[mask].sum().to_dict()
                    counts["episodes"] = np.unique(episodes[mask]).size
                    counts["episodes_aligned"] = np.unique(
                        episodes[mask & measure_rows.aligned.to_numpy()]
                    ).size
                    summaries.append(dict(**common, key=key, phase=ph, split=split, **counts))


def check_v6_workup(f, name):
    candidate = f[(f.phase == 1) & (f.checkpoint >= 0)]
    base = pd.read_parquet(
        WORK / "features" / f"{name}-workup.parquet", columns=["visit", "roll", "ordinal", "rtg"]
    )
    numbers = candidate.merge(base, on=["visit", "roll", "ordinal"], validate="1:1")
    if not (len(base) == len(numbers) == len(candidate)) or not np.array_equal(numbers.rtg_x, numbers.rtg_y):
        raise ValueError("Workup returns differ from the locked archived order study")
    return len(base)


def run_one(run):
    name = stem(run)
    f = pd.read_parquet(CACHE / f"{name}.parquet")
    bank = dict(np.load(CACHE / f"{name}-observations.npz"))
    source = json.loads((CACHE / f"{name}.json").read_text())
    if not all(
        float(k["STEP_ADV_W"] or 1) == 1
        and float(k["GIGPO_STD_FLOOR"] or 0) == FLOOR
        and float(k["GAMMA"] or 0.99) == 0.99
        and float(k["DX_ADV_SCALE"] or 1) in (1.0, 1.2)
        for k in source["sources"]
    ):
        raise ValueError("Unexpected recorded training knobs")
    if (
        f.duplicated(["visit", "roll", "ordinal"]).any()
        or f[["visit", "roll"]].drop_duplicates().shape[0] != source["episodes"]
    ):
        raise ValueError("Rollout roster or decision identity differs")
    holdout = {
        c: int.from_bytes(hashlib.sha256(c.encode()).digest()[:4], "big") % 5 == 0 for c in f.case.unique()
    }
    f["holdout"] = f.case.map(holdout)
    first_work = f[f.phase.eq(1)].groupby(["visit", "roll"], sort=False).head(1)
    if not (first_work.evidence.eq(0).all() and not first_work.unbound.any()):
        raise ValueError("The first workup anchor must have an empty acquired result set")
    summaries, histogram, parity = [], [], Counter()
    if run["variant"] == "main":
        parity["prior_workup_returns_verified"] = check_v6_workup(f, name)
    for block, sub in f.groupby(f.checkpoint // 32, sort=True):
        segment(sub, bank, run, "warm_start" if block < 0 else "training", summaries, histogram, parity)
    if max(parity[k] for k in ("episode_max_error", "native_episode_max_error", "step_max_error")) > 2e-5:
        raise ValueError(f"Trainer estimator parity failed for {name}: {dict(parity)}")
    table = pd.DataFrame(summaries).groupby(INDEX, as_index=False)[STATS].sum()
    hist = pd.concat(histogram)
    hist = hist.groupby(INDEX + GROUP, as_index=False)["groups"].sum()
    output = OUT / "per_run"
    output.mkdir(exist_ok=True, parents=True)
    table.to_csv(output / f"{name}-counts.csv", index=False)
    hist.to_csv(output / f"{name}-groups.csv", index=False)
    (output / f"{name}-parity.json").write_text(json.dumps(dict(parity), indent=2))
    print(name, source["episodes"], "episodes evaluated", dict(parity), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stems", nargs="*")
    a = parser.parse_args()
    for run in json.loads(MANIFEST.read_text())["runs"]:
        if not a.stems or stem(run) in a.stems:
            run_one(run)


if __name__ == "__main__":
    main()
