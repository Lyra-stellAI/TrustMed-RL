"""Candidate grouping, independent clinical reference and production GiGPO replay."""

import json
import os
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from numba import njit

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
from replay_pen_local import load_fork
from search_anchor_keys import clinical_lookup

PROTOCOL = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf8"))
GAMMAS = np.array(PROTOCOL["gammas"])
FLOOR, EPS = PROTOCOL["std_floor"], PROTOCOL["normalization_epsilon"]
KEYS = ["K0", "K1", "K2", "K3", "K4", "K5", "K6", "K7"]


def factor(*arrays):
    if len(arrays) == 1:
        return pd.factorize(arrays[0], sort=False)[0]
    return pd.MultiIndex.from_arrays(arrays).factorize(sort=False)[0]


def boundaries(values):
    return np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1, len(values)]


def candidate_keys(f, bank):
    phase, retry, visit = (f[k].to_numpy() for k in ("phase", "retry", "visit"))
    history = phase == 0
    count = np.array([x.bit_count() for x in range(256)], np.uint8)[bank["public"].view(np.uint8)].sum(axis=1)
    turn = f.groupby(["visit", "roll", "phase"], sort=False).cumcount().to_numpy()
    v8 = np.minimum(f.reports.to_numpy(), 3)
    for j in range(5):
        v8 = 4 * v8 + np.minimum(f[f"h{j}"].to_numpy(), 3)
    v8 = np.where(history, f.asks, 2 * v8 + f.unread)
    four = np.zeros(len(f), dtype=np.int64)
    for j in (0, 1, 2, 4):
        four = 2 * four + (f[f"w{j}"].to_numpy() > 0)
    four = np.where(history, np.minimum(2, count[f.observation.to_numpy()]), np.where(phase == 2, 0, four))
    evidence = factor(f.history, f.findings)
    caps = factor(f.capabilities, f.pending)
    values = (
        turn,
        f.latest,
        v8,
        four,
        evidence,
        factor(evidence, caps, f.ordered, f.budget, f.searches_left),
        f.context,
    )
    return {k: factor(visit, phase, retry, v).astype(np.int32) for k, v in zip(KEYS[1:], values)}


@njit(cache=True)
def reference(
    bounds, roll, dset, sim, offsets, columns, rubric, caps, budget, search, retry, returns, overlap, distance
):
    """Select comparable rows independently of any candidate or realized action/return."""
    n, ng = returns.shape
    nroll = roll.max() + 1
    support = np.zeros(n, np.int16)
    ref = np.full((n, ng), np.nan)
    scale = np.full((n, ng), np.nan)
    ptr = np.zeros(n + 1, np.int64)
    # Store pairwise relation in compact, per-visit/phase squares for reuse by all keys.
    for l in range(len(bounds) - 1):
        start, stop = bounds[l], bounds[l + 1]
        for i in range(start, stop):
            ptr[i + 1] = ptr[i] + stop - start
    pairs = np.zeros(ptr[-1], np.bool_)
    for l in range(len(bounds) - 1):
        start, stop = bounds[l], bounds[l + 1]
        for i in range(start, stop):
            if not rubric[i]:
                continue
            counts = np.zeros(nroll, np.int32)
            sums = np.zeros((nroll, ng))
            for j in range(start, stop):
                if (
                    dset[i] != dset[j]
                    or caps[i] != caps[j]
                    or retry[i] != retry[j]
                    or abs(budget[i] - budget[j]) > distance
                    or abs(search[i] - search[j]) > distance
                    or sim[offsets[i] + columns[j]] < overlap
                ):
                    continue
                pairs[ptr[i] + j - start] = True
                other = roll[j]
                if other != roll[i]:
                    counts[other] += 1
                    for g in range(ng):
                        sums[other, g] += returns[j, g]
            nr = (counts > 0).sum()
            support[i] = nr
            if nr:
                for g in range(ng):
                    total = squares = 0.0
                    for other in range(nroll):
                        if counts[other]:
                            mean = sums[other, g] / counts[other]
                            total += mean
                            squares += mean * mean
                    ref[i, g] = total / nr
                    var = max(0.0, (squares - total * total / nr) / max(1, nr - 1))
                    scale[i, g] = max(FLOOR, np.sqrt(var)) + EPS
    return support, ref, scale, ptr, pairs


def clinical_reference(f, bank, returns):
    # The input is sorted by visit, phase, rollout, ordinal; annotation IDs are local to the case.
    block = f.visit.to_numpy() * 3 + f.phase.to_numpy()
    obs = f.observation.to_numpy()
    lookup = clinical_lookup(block, obs, bank)
    _, defining = np.unique(bank["defining"], axis=0, return_inverse=True)
    dset = defining.ravel()[obs]
    bounds = boundaries(block)
    block_start = np.repeat(bounds[:-1], np.diff(bounds))
    vals = reference(
        bounds,
        f.roll.to_numpy(),
        dset,
        *lookup,
        f.has_rubric.to_numpy(),
        factor(f.capabilities, f.pending),
        f.budget.to_numpy(),
        f.searches_left.to_numpy(),
        f.retry.to_numpy(),
        returns,
        PROTOCOL["jaccard_min"],
        PROTOCOL["max_budget_difference"],
    )
    return vals, block_start, dset


@njit(cache=True)
def candidate_moments(order, bounds, roll, returns, starts, dset, ptr, comparable):
    n, ng = returns.shape
    mean = np.empty((n, ng))
    advantage = np.zeros((n, ng))
    loo = np.full((n, ng), np.nan)
    size = np.zeros(n, np.int32)
    distinct = np.zeros(n, np.int16)
    purity = np.full(n, np.nan)
    mismatch = np.full(n, np.nan)
    nroll = roll.max() + 1
    for b in range(len(bounds) - 1):
        ix = order[bounds[b] : bounds[b + 1]]
        rows = len(ix)
        counts = np.zeros(nroll, np.int32)
        sums = np.zeros((nroll, ng))
        total = np.zeros(ng)
        for j in ix:
            counts[roll[j]] += 1
            for g in range(ng):
                sums[roll[j], g] += returns[j, g]
                total[g] += returns[j, g]
        nr = (counts > 0).sum()
        group_mean = total / rows
        sq = np.zeros(ng)
        for j in ix:
            for g in range(ng):
                sq[g] += (returns[j, g] - group_mean[g]) ** 2
        for i in ix:
            size[i], distinct[i] = rows, nr
            if rows > 1:
                similar = different = 0
                for j in ix:
                    if j != i:
                        similar += comparable[ptr[i] + j - starts[i]]
                        different += dset[i] != dset[j]
                purity[i], mismatch[i] = similar / (rows - 1), different / (rows - 1)
            for g in range(ng):
                mean[i, g] = group_mean[g]
                advantage[i, g] = (returns[i, g] - mean[i, g]) / (
                    max(FLOOR, np.sqrt(sq[g] / max(1, rows - 1))) + EPS
                )
                if nr > 1:
                    loo[i, g] = (total[g] - sums[roll[i], g]) / (rows - counts[roll[i]])
    return mean, advantage, loo, size, distinct, purity, mismatch


class Production:
    def __init__(self, fork, f):
        os.environ["GIGPO_STD_FLOOR"] = str(FLOOR)
        torch.set_num_threads(1)
        self.ns, _, _ = load_fork(fork)
        self.visit = f.visit.to_numpy()
        self.roll = f.roll.to_numpy()
        self.updates = list(f.groupby("checkpoint", sort=False).indices.values())

    def discounted(self, terminal_stream, cost, gamma):
        trajectories = factor(self.visit, self.roll)
        out = np.empty(len(cost), np.float32)
        for ix in self.updates:
            batch = SimpleNamespace(
                batch={"input_ids": torch.empty(0)},
                non_tensor_batch={
                    "traj_uid": trajectories[ix],
                    "rewards": terminal_stream[ix],
                    "active_masks": np.ones(len(ix), bool),
                },
            )
            raw = self.ns["compute_step_discounted_returns"](batch, gamma)
            out[ix] = (raw - 0.01 * torch.from_numpy(cost[ix].astype(np.float32))).numpy()
        return out

    def episode(self, scores):
        out = np.empty(len(scores), np.float32)
        for ix in self.updates:
            reward = torch.from_numpy(scores[ix].astype(np.float32))[:, None]
            out[ix] = self.ns["episode_norm_reward"](
                reward, torch.ones_like(reward), self.visit[ix], self.roll[ix], EPS, False
            )[:, 0].numpy()
        return out

    def step(self, keys, returns):
        out = np.empty(len(keys), np.float32)
        for ix in self.updates:
            with redirect_stdout(StringIO()):
                groups = self.ns["build_step_group"](keys[ix], self.visit[ix], False)
            reward = torch.from_numpy(returns[ix].astype(np.float32))
            out[ix] = self.ns["step_norm_reward"](reward, torch.ones((len(ix), 1)), groups, EPS, False)[
                :, 0
            ].numpy()
        return out
