"""Check archived advantages before interpreting a counterfactual anchor comparison."""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import orjson
import pandas as pd
import torch
from estimator import load_fork
from replay_pen_local import build, estimate, gx
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def ends(path):
    with path.open("rb") as f:
        start = orjson.loads(f.readline())["meta"]["global_step"]
        f.seek(0, 2)
        end = f.tell()
        size = min(512_000, end)
        while True:
            f.seek(end - size)
            lines = f.read().splitlines()
            if len(lines) > 1 or size == end:
                return start, orjson.loads(lines[-1])["meta"]["global_step"]
            size = min(2 * size, end)


def best_match(predicted, stored, fields):
    # Actors rebalance rows and assign random IDs. Verify the JOINT multiset, including
    # multiplicity, with a one-to-one match inside each frozen reward stratum.
    a, b = np.asarray(predicted), np.asarray(stored)
    if a.shape != b.shape:
        raise ValueError(f"Logged and replayed row shapes differ {a.shape} {b.shape}")
    aa, bb = np.round(a[:, 0], 4), np.round(b[:, 0], 4)
    errors = []
    for price in set(aa) | set(bb):
        l, r = a[aa == price], b[bb == price]
        if len(l) != len(r):
            raise ValueError(f"Archived reward {price}: expected {len(l)} rows, logged {len(r)}")
        cost = cdist(l, r, metric="chebyshev")
        ii, jj = linear_sum_assignment(cost)
        errors.extend(np.abs(l[ii] - r[jj]))
    err = np.asarray(errors)
    return dict(
        rows=len(a),
        matched=int((err.max(axis=1) < 0.0002).sum()),
        **{k + "_max_abs": float(e) for k, e in zip(fields, err.max(axis=0))},
    )


def validate(stem, audit, archive, ns, grpo, apply):
    arm = stem.split("-")[0]
    results = []
    for src in audit["sources"]:
        path = archive / src["file"]
        directory = path.parents[1]
        first, last = ends(path)
        lineage = [(0, 0)] if src["effective_step_offset"] else audit["lineage"]
        targets = {first, last, (first + last) // 2}
        for cut, _ in lineage:
            if first < cut <= last:
                targets.update((cut - 1, cut))
        records = defaultdict(list)
        with path.open("rb") as f:
            for line in f:
                rec = orjson.loads(line)
                m = rec["meta"]
                step = m["global_step"]
                if step in targets and m["run_generation"] == max((s, g) for s, g in lineage if s <= step)[1]:
                    records[step].append(rec)
        knobs = orjson.loads((directory / "launch_knobs.json").read_bytes())
        os.environ["GIGPO_STD_FLOOR"] = str(knobs.get("GIGPO_STD_FLOOR") or 0)
        rows = defaultdict(list)
        rowfile = directory / "ckpt/advantages.jsonl"
        if rowfile.exists():
            with rowfile.open("rb") as f:
                for line in f:
                    row = orjson.loads(line)
                    if row["step"] - 1 in targets and not row["pad_dup"]:
                        rows[row["step"] - 1].append(row)
        groups = {}
        groupfile = directory / "gigpo_groups.jsonl"
        if groupfile.exists():
            with groupfile.open("rb") as f:
                for n, line in enumerate(f, first):
                    if n in targets:
                        groups[n] = orjson.loads(line)["groups"]
        for step, recs in sorted(records.items()):
            if len(recs) != 144:
                raise ValueError(f"Incomplete raw validation visit {stem} {step}: {len(recs)}")
            coef = float(knobs.get("PEN_COEF") or "0.01")
            local = bool(int(knobs.get("PEN_LOCAL") or 0))
            batch, raw, mapping = build(recs, local, coef)
            ae, step_adv, _, ret, _ = estimate(
                batch, raw, arm, ns, grpo, apply, local, coef, float(knobs.get("GAMMA") or 0.99)
            )
            ae, step_adv = np.asarray(ae), np.asarray(step_adv)
            boost = [
                gx.dx_credit_branch(r, gx.matrix_for_record(r)) == "full"
                and float(r["metrics"].get("outcome_reward") or 0) >= 1
                and r["meta"]["task_kind"] != "ook"
                for r in recs
            ]
            elig = np.array([boost[i] and raw[k]["valid"] for k, (i, _) in enumerate(mapping)])
            w = float(knobs.get("STEP_ADV_W") or 1)
            ae = np.where(
                elig & (ae > 0) & (ae + w * step_adv > 0), ae * float(knobs.get("DX_ADV_SCALE") or 1), ae
            )
            score = batch.batch["token_level_scores"].sum(-1).numpy()
            fields = ["reward"]
            pred = [score]
            lookup = {}
            if arm == "gigpo":
                lookup = {
                    i: (x, y, p)
                    for uid, g in groups[step].items()
                    if "#pad" not in uid
                    for i, x, y, p in zip(g["row"], g["ae"], g["as"], g["ret"])
                }
                fields += ["ae", "as"]
                pred.extend([ae, step_adv])
            stored = []
            if rowfile.exists():
                fields += ["valid", "combined"]
                pred.extend([[r["valid"] for r in raw], ae + w * step_adv])
                if arm == "gigpo":
                    fields.append("return")
                    pred.append(ret)
                for r in rows[step]:
                    values = [r["reward_sum"]]
                    if lookup:
                        values.extend(lookup[r["row"]][:2])
                    values.extend([r["valid"], r["adv_mean"]])
                    if lookup:
                        values.append(r["step_ret"])
                    stored.append(values)
            else:
                stored = [[price, x, y] for x, y, price in lookup.values()]
            result = best_match(np.column_stack(pred), stored, fields)
            if result["matched"] != result["rows"]:
                raise ValueError(f"Historical parity failed for {stem} update {step}: {result}")
            results.append(
                dict(model=stem, source=src["file"], checkpoint=step + src["effective_step_offset"], **result)
            )
            print(stem, results[-1]["checkpoint"], result["matched"], "/", result["rows"], flush=True)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("archive", "fork", "features", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--models", nargs="+", required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    ns, grpo, apply = load_fork(a.fork)
    a.out.mkdir(exist_ok=True, parents=True)
    for stem in a.models:
        audit = json.loads((a.features / f"{stem}.json").read_text())
        rows = validate(stem, audit, a.archive, ns, grpo, apply)
        pd.DataFrame(rows).to_csv(a.out / f"{stem}-historical-parity.csv", index=False)


if __name__ == "__main__":
    main()
