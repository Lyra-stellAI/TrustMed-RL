"""Measure how the local GiGPO term changes the episode-only direction on matched workup steps."""

import hashlib
import json

import numpy as np
import pandas as pd

from all_phase_inputs import CACHE, MANIFEST, OUT as PHASE_RESULTS, ROOT, stem
from all_phase_metrics import combined, normalized_episode
from all_phase_report import add_all, rollup, scopes
from estimator import PROTOCOL, boundaries, candidate_moments, clinical_reference, factor
from event_credit_replay import isolate_unknown
from replay import sign
from workup_anchor_backoff import OUT as BACKOFF

OUT = ROOT / "analysis/gigpo_original_anchor_20261209"
COUNTS = [
    "decisions",
    "independent_peer",
    "reliable_step",
    "local_agrees_with_episode",
    "local_opposes_episode",
    "local_when_episode_neutral",
    "reference_decisions",
    "episode_matches",
    "joint_matches",
    "gained",
    "lost",
]
BY = ["cohort", "algorithm", "key", "split"]


def evaluate(frame, bank, run):
    # An episode can terminate before workup. Keep it in the task-level normalization.
    frame = frame.sort_values(["visit", "roll", "ordinal"], ignore_index=True)
    frame["episode"] = normalized_episode(frame)[0]
    f = frame[frame.phase == 1]
    visit = f.visit.to_numpy()
    roll = f["roll"].to_numpy()
    budget = f.budget.to_numpy()
    returns = f.rtg.to_numpy()[:, None]
    (support, mean, sd, ptr, pairs), starts, defining = clinical_reference(f, bank, returns)
    reference = ((returns - mean) / sd)[:, 0]
    supported = support >= PROTOCOL["primary_support"]
    episode = f.episode.to_numpy()
    boost = f.boost.to_numpy()
    episode_direction = sign(episode)
    reference_direction = sign(reference)
    reference_joint = sign(combined(episode, reference, boost, 2.0))
    assess = supported & (reference_joint != 0)
    episode_hit = assess & (sign(combined(episode, 0.0, boost, 2.0)) == reference_joint)
    stage = "warm_start" if f.checkpoint.iat[0] < 0 else "training"

    def step_and_peers(ids):
        order = np.argsort(ids, kind="stable")
        _, step, _, _, distinct, _, _ = candidate_moments(
            order, boundaries(ids[order]), roll, returns, starts, defining, ptr, pairs
        )
        return step[:, 0], distinct > 1

    exact_ident = isolate_unknown(factor(visit, f.evidence, budget), ~f.unbound.to_numpy())
    exact, exact_peer = step_and_peers(exact_ident)
    coarse_ident = factor(visit, f.retry, f.v8)
    coarse, coarse_peer = step_and_peers(coarse_ident)
    same_budget, budget_peer = step_and_peers(factor(coarse_ident, budget))
    methods = {
        "v8": (coarse, coarse_peer),
        "v9": (exact, exact_peer),
        "full_v8_budget": (
            np.where(exact_peer, exact, np.where(budget_peer, same_budget, 0.0)),
            exact_peer | budget_peer,
        ),
        "full_v8": (
            np.where(exact_peer, exact, np.where(coarse_peer, coarse, 0.0)),
            exact_peer | coarse_peer,
        ),
    }
    holdout = f.holdout.to_numpy()
    for key, (step, peer) in methods.items():
        reliable = supported & (reference_direction != 0) & (sign(step) == reference_direction)
        joint_hit = assess & (sign(combined(episode, step, boost, 2.0)) == reference_joint)
        flags = dict(
            independent_peer=peer,
            reliable_step=reliable,
            local_agrees_with_episode=reliable & (reference_direction == episode_direction),
            local_opposes_episode=reliable & (reference_direction == -episode_direction),
            local_when_episode_neutral=reliable & (episode_direction == 0),
            reference_decisions=assess,
            episode_matches=episode_hit,
            joint_matches=joint_hit,
            gained=joint_hit & ~episode_hit,
            lost=episode_hit & ~joint_hit,
        )
        for split, mask in (("development", ~holdout), ("holdout", holdout)):
            yield dict(
                algorithm=run["algorithm"],
                variant=run["variant"],
                seed=run["seed"],
                stage=stage,
                key=key,
                split=split,
                decisions=int(mask.sum()),
                **{k: int((v & mask).sum()) for k, v in flags.items()},
            )


def summarize(rows):
    totals = rollup(scopes(add_all(pd.DataFrame(rows), "split")), BY, COUNTS)
    if not (totals.joint_matches - totals.episode_matches == totals.gained - totals.lost).all():
        raise ValueError("Paired changes do not reconcile to the two marginal counts")
    if not (
        totals.local_agrees_with_episode + totals.local_opposes_episode + totals.local_when_episode_neutral
        == totals.reliable_step
    ).all():
        raise ValueError("Episode directions do not partition reliable local credit")
    previous_metrics = pd.read_csv(BACKOFF / "metrics.csv")
    archived = previous_metrics.query("phase == 'workup' and key in ['v8','v9','full_v8','full_v8_budget']")
    joined = totals.merge(archived, on=BY, validate="1:1", how="outer", indicator=True)
    if not joined._merge.eq("both").all():
        raise ValueError("Missing a prior workup evaluation stratum")
    for current, previous in dict(
        decisions="n",
        independent_peer="cross",
        reliable_step="aligned",
        reference_decisions="dx2_valid",
        joint_matches="dx2_aligned",
    ).items():
        np.testing.assert_array_equal(joined[current], joined[previous])
    native = pd.read_csv(PHASE_RESULTS / "metrics.csv").query("phase == 'workup' and key == 'native_grpo'")
    compared = totals[totals.algorithm == "grpo"].merge(
        native, on=["cohort", "algorithm", "split"], how="left", validate="m:1"
    )
    np.testing.assert_array_equal(compared.episode_matches, compared.dx2_aligned)
    totals["episode_agreement"] = totals.episode_matches / totals.reference_decisions
    totals["joint_agreement"] = totals.joint_matches / totals.reference_decisions
    totals["net_increment"] = (totals.gained - totals.lost) / totals.reference_decisions
    # All four candidates use the same two non-workup phases for the full-trajectory comparison.
    scope = ["cohort", "algorithm", "split"]
    other_phases = previous_metrics.query(
        "(phase == 'history' and key == 'fact_count_can_ask') or (phase == 'conclusion' and key == 'v8')"
    )
    if not other_phases.groupby(scope).size().eq(2).all():
        raise ValueError("Missing a common history or conclusion phase")
    other_counts = (
        other_phases.groupby(scope, as_index=False)[["n", "aligned"]].sum().astype({"n": int, "aligned": int})
    )
    totals = totals.merge(other_counts, on=scope, how="left", validate="m:1")
    totals["all_phase_decisions"] = totals.decisions + totals.pop("n")
    totals["all_phase_reliable"] = totals.reliable_step + totals.pop("aligned")
    totals["all_phase_reliable_coverage"] = totals.all_phase_reliable / totals.all_phase_decisions
    totals = totals.merge(archived[BY + ["training_weighted_purity"]], on=BY, validate="1:1")
    control = totals[totals.key == "full_v8_budget"].merge(
        previous_metrics.query("phase == 'all' and key == 'fact_count_can_ask'"),
        on=scope,
        validate="1:1",
    )
    np.testing.assert_array_equal(control.all_phase_decisions, control.n)
    np.testing.assert_array_equal(control.all_phase_reliable, control.aligned)
    OUT.mkdir(exist_ok=True, parents=True)
    totals.to_csv(OUT / "no_gate_step_increment.csv", index=False)
    print(len(joined), "previous workup strata matched", flush=True)


if __name__ == "__main__":
    rows = []
    for run in json.loads(MANIFEST.read_text())["runs"]:
        name = stem(run)
        frame = pd.read_parquet(CACHE / f"{name}.parquet")
        frame["holdout"] = frame.case.map(
            {
                case: int.from_bytes(hashlib.sha256(case.encode()).digest()[:4], "big") % 5 == 0
                for case in frame.case.unique()
            }
        )
        with np.load(CACHE / f"{name}-observations.npz") as archive:
            bank = dict(archive)
        for _, chunk in frame.groupby(frame.checkpoint // 32, sort=True):
            rows.extend(evaluate(chunk, bank, run))
        print(name, "evaluated", flush=True)
    summarize(rows)
