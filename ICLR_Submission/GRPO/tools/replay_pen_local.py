"""Offline replay of the advantage estimator on a finished run's trajectories: what every row's
advantage WAS (the run's own contract: penalties inside the return stream, PEN_LOCAL=0) versus what it
WOULD BE under P15-lite (row-local forfeit charge, P12c unpenalised group vote), using the patched
fork's own estimator code (compute_step_discounted_returns, apply_invalid_action_penalty,
episode_norm_reward / step_norm_reward / build_step_group, or compute_grpo_outcome_advantage for a
GRPO run). One line of JSON per training step + a summary table.

    python tools/replay_pen_local.py --data <run>/data --fork <patched fork copy> --algo gigpo --out replay.jsonl

Faithful to the trainer up to: no pad-dup rows (P13), rows of one step are a single batch, the
anchors are the record's own `turn.anchor` (what the env package handed the collector), GIGPO_STD_FLOOR
from launch_knobs.json.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "core"))
import export_gigpo as gx  # noqa: E402


class _Item:
    def __init__(self, b, nt, i):
        self.batch = {k: v[i] for k, v in b.items()}
        self.non_tensor_batch = {k: v[i] for k, v in nt.items()}


class _Batch:
    def __init__(self, b, nt):
        self.batch, self.non_tensor_batch = b, nt

    def __len__(self):
        return len(self.non_tensor_batch["traj_uid"])

    def __getitem__(self, i):
        return _Item(self.batch, self.non_tensor_batch, i)


def load_fork(fork: Path):
    ns = {}
    src = (fork / "gigpo/core_gigpo.py").read_text(encoding="utf-8").replace("from verl import DataProto", "DataProto = object")
    exec(compile(src, "core_gigpo", "exec"), ns)
    ca = {}
    src2 = (fork / "verl/trainer/ppo/core_algos.py").read_text(encoding="utf-8")
    tree = ast.parse(src2)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "compute_grpo_outcome_advantage")
    ca.update({"np": np, "torch": torch, "defaultdict": defaultdict})
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "core_algos", "exec"), ca)
    rt = ast.parse((fork / "verl/trainer/ppo/ray_trainer.py").read_text(encoding="utf-8"))
    fn2 = next(n for n in rt.body if isinstance(n, ast.FunctionDef) and n.name == "apply_invalid_action_penalty")
    pen = {"np": np, "torch": torch, "DataProto": object}
    exec(compile(ast.Module(body=[fn2], type_ignores=[]), "ray_trainer", "exec"), pen)
    return ns, ca["compute_grpo_outcome_advantage"], pen["apply_invalid_action_penalty"]


def rows_of(rec: dict):
    turns = rec.get("turns") or []
    term = float((rec.get("metrics") or {}).get("terminal_reward") or 0.0)
    out = []
    for k, t in enumerate(turns):
        r = float(t.get("reward") or 0.0)
        out.append(dict(k=k, verb=t.get("verb"), phase=t.get("phase"), anchor=t.get("anchor") or f"none:{k}",
                        reward=r, valid=r >= 0, last=(k == len(turns) - 1)))
    return out, term


def build(records, local: bool, coef: float):
    """One batch = every row of every record of one training step, in collection order."""
    rows, traj, uid, ep, env_r, valid, anchors, meta = [], [], [], [], [], [], [], []
    for ri, rec in enumerate(records):
        rs, term = rows_of(rec)
        if not rs:
            continue
        nf = sum(1 for r in rs if not r["valid"])
        g = gx.episode_group_uid(rec)
        for r in rs:
            rows.append(r); traj.append(f"{g}#{ri}"); uid.append(g)
            ep.append(term if local else term - coef * nf)
            env_r.append((term if r["last"] else 0.0) + (0.0 if (local or r["valid"]) else -coef))
            valid.append(r["valid"] if local else True)
            anchors.append(r["anchor"]); meta.append((ri, r["k"]))
    n, L = len(rows), 2
    b = {"prompts": torch.zeros(n, 1, dtype=torch.long), "responses": torch.zeros(n, L, dtype=torch.long),
         "input_ids": torch.zeros(n, 1 + L, dtype=torch.long), "attention_mask": torch.ones(n, 1 + L, dtype=torch.long)}
    tls = torch.zeros(n, L); tls[:, -1] = torch.tensor(ep, dtype=torch.float32); b["token_level_scores"] = tls
    nt = {"traj_uid": np.array(traj, dtype=object), "uid": np.array(uid, dtype=object),
          "active_masks": np.ones(n, dtype=bool), "rewards": np.array(env_r, dtype=object),
          "is_action_valid": np.array(valid), "anchor_obs": np.array(anchors, dtype=object)}
    return _Batch(b, nt), rows, meta


def estimate(batch, rows, algo, ns, grpo_fn, apply_pen, local, coef, gamma):
    n = len(rows); L = 2
    mask = torch.ones(n, L)
    nt = batch.non_tensor_batch
    if algo == "gigpo":
        batch.batch["step_rewards"] = ns["compute_step_discounted_returns"](batch, gamma)
    if local:
        apply_pen(batch, invalid_action_penalty_coef=coef)
    if algo == "gigpo":
        ae = ns["episode_norm_reward"](batch.batch["token_level_scores"], mask, nt["uid"], nt["traj_uid"], 1e-6, False)[:, 0]
        sg = ns["build_step_group"](nt["anchor_obs"], nt["uid"], False, 0.95)
        as_ = ns["step_norm_reward"](batch.batch["step_rewards"], mask, sg, 1e-6, False)[:, 0]
        G = batch.batch["step_rewards"]
        return ae.tolist(), as_.tolist(), (ae + as_).tolist(), G.tolist(), sg
    adv, _ = grpo_fn(token_level_rewards=batch.batch["token_level_scores"], response_mask=mask,
                     index=nt["uid"], traj_index=nt["traj_uid"], epsilon=1e-6, norm_adv_by_std_in_grpo=True)
    a = adv[:, 0].tolist()
    return a, [0.0] * n, a, [0.0] * n, None


def summarise(rows, old, new, G_old, G_new):
    """Per-step diagnostics: what moved, for whom."""
    n = len(rows)
    ae_o, as_o, a_o = old; ae_n, as_n, a_n = new
    forfeit = [i for i in range(n) if not rows[i]["valid"]]
    legal = [i for i in range(n) if rows[i]["valid"]]
    wk = [i for i in legal if rows[i]["phase"] in ("workup", "gate")]
    hist = [i for i in legal if rows[i]["phase"] == "history" and rows[i]["verb"] != "begin_workup"]
    bw = [i for i in legal if rows[i]["verb"] == "begin_workup"]
    def m(v, idx): return float(st.fmean(v[i] for i in idx)) if idx else float("nan")
    def neg_mass_share(v, idx):
        tot = sum(-v[i] for i in range(n) if v[i] < 0)
        return float(sum(-v[i] for i in idx if v[i] < 0) / tot) if tot > 0 else float("nan")
    flips = sum(1 for i in legal if (a_o[i] < 0) != (a_n[i] < 0))
    # "clean twin" effect: legal rows of trajectories WITH forfeits vs the same rows' new value
    tr_forf = {rows[i]["k"] for i in forfeit}
    return {
        "rows": n, "forfeit_rows": len(forfeit), "eps_with_forfeit": len({i for i in forfeit}),
        "A_legal_mean_old": m(a_o, legal), "A_legal_mean_new": m(a_n, legal),
        "A_forfeit_mean_old": m(a_o, forfeit), "A_forfeit_mean_new": m(a_n, forfeit),
        "A_workup_legal_mean_old": m(a_o, wk), "A_workup_legal_mean_new": m(a_n, wk),
        "A_history_mean_old": m(a_o, hist), "A_history_mean_new": m(a_n, hist),
        "A_begin_workup_mean_old": m(a_o, bw), "A_begin_workup_mean_new": m(a_n, bw),
        "AS_begin_workup_mean_old": m(as_o, bw), "AS_begin_workup_mean_new": m(as_n, bw),
        "neg_mass_share_workup_old": neg_mass_share(a_o, wk), "neg_mass_share_workup_new": neg_mass_share(a_n, wk),
        "neg_mass_share_forfeit_old": neg_mass_share(a_o, forfeit), "neg_mass_share_forfeit_new": neg_mass_share(a_n, forfeit),
        "legal_sign_flips": flips, "legal_rows": len(legal),
        "G_legal_mean_old": m(G_old, legal), "G_legal_mean_new": m(G_new, legal),
        "A_abs_mean_old": float(st.fmean(abs(x) for x in a_o)), "A_abs_mean_new": float(st.fmean(abs(x) for x in a_n)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--fork", type=Path, required=True)
    ap.add_argument("--algo", choices=("gigpo", "grpo"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--coef", type=float, default=None,
                    help="forfeit magnitude; default = -FORFEIT_PENALTY from the run's launch_knobs.json (0.1 for pre-knob runs)")
    ap.add_argument("--gamma", type=float, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    a = ap.parse_args()
    knobs = json.loads((a.data / "launch_knobs.json").read_text(encoding="utf-8"))
    os.environ["GIGPO_STD_FLOOR"] = str(knobs.get("GIGPO_STD_FLOOR") or "0")
    gamma = a.gamma if a.gamma is not None else float(knobs.get("GAMMA") or 0.99)
    if a.coef is None:
        a.coef = -float(knobs.get("FORFEIT_PENALTY") or -0.1)
    ns, grpo_fn, apply_pen = load_fork(a.fork)
    by_step = defaultdict(list)
    with (a.data / "trajectories.jsonl").open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            by_step[(rec.get("meta") or {}).get("global_step")].append(rec)
    steps = sorted(s for s in by_step if s is not None)
    if a.max_steps:
        steps = steps[: a.max_steps]
    print(f"{a.data}: {sum(len(v) for v in by_step.values())} episodes over {len(steps)} steps; floor {os.environ['GIGPO_STD_FLOOR']} gamma {gamma} algo {a.algo}", flush=True)
    with a.out.open("w", encoding="utf-8") as out:
        for s in steps:
            recs = by_step[s]
            b_old, rows, _ = build(recs, local=False, coef=a.coef)
            ae_o, as_o, a_o, G_o, _ = estimate(b_old, rows, a.algo, ns, grpo_fn, apply_pen, False, a.coef, gamma)
            b_new, rows2, _ = build(recs, local=True, coef=a.coef)
            ae_n, as_n, a_n, G_n, _ = estimate(b_new, rows2, a.algo, ns, grpo_fn, apply_pen, True, a.coef, gamma)
            d = summarise(rows, (ae_o, as_o, a_o), (ae_n, as_n, a_n), G_o, G_n)
            d.update(step=s, episodes=len(recs))
            out.write(json.dumps(d) + "\n")
            if s % 16 == 0:
                print(f"step {s:>3}: rows {d['rows']:>5} forfeit rows {d['forfeit_rows']:>4} | legal A old {d['A_legal_mean_old']:+.3f} new {d['A_legal_mean_new']:+.3f} | "
                      f"forfeit A old {d['A_forfeit_mean_old']:+.3f} new {d['A_forfeit_mean_new']:+.3f} | begin_workup A^S old {d['AS_begin_workup_mean_old']:+.3f} new {d['AS_begin_workup_mean_new']:+.3f} | "
                      f"neg mass on workup old {d['neg_mass_share_workup_old']:.2f} new {d['neg_mass_share_workup_new']:.2f} | flips {d['legal_sign_flips']}/{d['legal_rows']}", flush=True)
    print("done", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
