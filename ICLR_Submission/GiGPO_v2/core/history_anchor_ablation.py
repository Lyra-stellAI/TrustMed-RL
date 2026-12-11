"""Opt-in GiGPO history comparison groups. All state fields precede the doctor's action."""

import json
import os
import warnings
from collections import Counter, defaultdict
from pathlib import Path

PREFIX = "history-study:"
ARMS = ("exact_only", "overlap_2_of_3", "overlap_1_of_2", "count_budget", "count_only")
MODES = tuple(f"{workup}_history_{arm}" for workup in ("v8", "v9") for arm in ARMS)


def encode(mode, opening, facts, remaining):
    return PREFIX + json.dumps(
        [
            mode.split("_history_", 1)[1],
            sorted(opening),
            sorted(set(facts)),
            remaining,
        ],
        separators=(",", ":"),
    )


def history_step_values(
    observations, tasks, trajectories, returns, std_floor, epsilon, remove_std=False
):
    """Form the actual pool for each focal row. An unsupported history row receives zero local credit."""
    import numpy as np

    primary, parents = defaultdict(list), defaultdict(list)
    states = {}
    for i, obs in enumerate(observations):
        if not isinstance(obs, str) or not obs.startswith(PREFIX):
            continue
        arm, opening, facts, budget = json.loads(obs[len(PREFIX) :])
        if arm not in ARMS:
            raise ValueError(f"Unknown history study arm {arm!r}")
        opening, facts = frozenset(opening), frozenset(facts)
        group = (tasks[i], arm, len(facts) if arm == "count_only" else facts)
        parent = (tasks[i], arm, opening, len(facts), budget)
        states[i] = (arm, group, parent, facts - opening)
        primary[group].append(i)
        parents[parent].append(i)

    primary_rolls = {
        key: len({trajectories[i] for i in rows}) for key, rows in primary.items()
    }
    scales = {}

    def center(values):
        scale = (
            1.0
            if remove_std
            else max(std_floor, float(np.std(values, ddof=1))) + epsilon
        )
        return float(np.mean(values)), scale

    values = []
    routes, sizes = Counter(), Counter()
    for i, (arm, group, parent, acquired) in states.items():
        nroll = primary_rolls[group]
        if nroll > 1:
            if group not in scales:
                scales[group] = center(returns[primary[group]])
            mean, scale = scales[group]
            advantage = (returns[i] - mean) / scale
            route = "count" if arm == "count_only" else "exact"
        else:
            peers = defaultdict(list)
            if arm not in ("count_only", "exact_only"):
                for j in parents[parent]:
                    if trajectories[j] == trajectories[i]:
                        continue
                    if arm != "count_budget":
                        other = states[j][3]
                        shared = len(acquired & other)
                        total = len(acquired | other)
                        a, b = (2, 3) if arm == "overlap_2_of_3" else (1, 2)
                        if not shared or b * shared < a * total:
                            continue
                    peers[trajectories[j]].append(returns[j])
            nroll = len(peers) + 1
            route, advantage = "singleton", 0.0
            if peers:
                # A rollout that revisits a fallback state contributes one mean return.
                mean, scale = center(
                    [returns[i], *(np.mean(v) for v in peers.values())]
                )
                route, advantage = "fallback", (returns[i] - mean) / scale
        values.append(advantage)
        routes[route] += 1
        sizes[nroll] += 1
    return (
        list(states),
        values,
        {"routes": dict(routes), "decisions_by_unique_rollouts": dict(sizes)},
    )


def apply_history_steps(
    observations,
    tasks,
    trajectories,
    rewards,
    response_mask,
    result,
    epsilon,
    remove_std,
):
    """Replace only the history rows in the fork's pre-boost step advantages."""
    import torch

    rows, values, summary = history_step_values(
        observations,
        tasks,
        trajectories,
        rewards.detach().to(device="cpu", dtype=torch.float64).numpy(),
        float(os.environ.get("GIGPO_STD_FLOOR") or 0),
        epsilon,
        remove_std,
    )
    indices = torch.as_tensor(rows, dtype=torch.long, device=result.device)
    estimates = result.new_tensor(values)[:, None]
    mask = response_mask.index_select(0, indices).to(dtype=result.dtype)
    result.index_copy_(0, indices, estimates * mask)
    if path := os.environ.get("GIGPO_TELEMETRY"):
        log = Path(path).with_name("history_anchor_groups.jsonl")
        try:
            with log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(summary) + "\n")
        except OSError as error:
            warnings.warn(f"Could not log history groups to {log}: {error}", stacklevel=2)


def check_fork(root):
    module = Path(root) / "gigpo/core_gigpo.py"
    if (
        not module.is_file()
        or "from history_anchor_ablation import apply_history_steps"
        not in module.read_text(encoding="utf-8")
    ):
        raise SystemExit(
            f"Install the history estimator in {root} with "
            f"{Path(__file__).resolve().parent / 'verl_integration' / 'patch_fork_extra.py'} --fork {root}"
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-fork", required=True)
    check_fork(parser.parse_args().check_fork)
