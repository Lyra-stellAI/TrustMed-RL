# -*- coding: utf-8 -*-
"""Same 9-rollout group, three estimators: pre-v5 (ours before P15-lite), now (P15-lite + P12b/P12c),
upstream GiGPO (row-local penalty + cross-steps A^E grouping, no P12b). Prints markdown tables."""
import ast, sys, types, statistics as st
from pathlib import Path
import numpy as np, torch

PATCHED = Path("C:/Users/Amber/AppData/Local/Temp/claude/D--Agent/5897295b-cf42-4e95-801b-2624c9ce625d/scratchpad/fork_copy")
UPSTREAM = Path("C:/Users/Amber/AppData/Local/Temp/claude/D--Agent/18adeecb-436b-4d3a-91f6-66e82f166026/scratchpad/verl-agent")

def load(fork):
    ns = {}
    src = (fork / "gigpo/core_gigpo.py").read_text(encoding="utf-8").replace("from verl import DataProto", "DataProto = object")
    exec(compile(src, "core_gigpo", "exec"), ns)
    rt = ast.parse((fork / "verl/trainer/ppo/ray_trainer.py").read_text(encoding="utf-8"))
    fn = next(n for n in rt.body if isinstance(n, ast.FunctionDef) and n.name == "apply_invalid_action_penalty")
    pen = {"np": np, "torch": torch, "DataProto": object}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "rt", "exec"), pen)
    return ns, pen["apply_invalid_action_penalty"]

class Item:
    def __init__(s, b, nt, i): s.batch = {k: v[i] for k, v in b.items()}; s.non_tensor_batch = {k: v[i] for k, v in nt.items()}
class Batch:
    def __init__(s, b, nt): s.batch, s.non_tensor_batch = b, nt
    def __len__(s): return len(s.non_tensor_batch["traj_uid"])
    def __getitem__(s, i): return Item(s.batch, s.non_tensor_batch, i)

gamma, coef = 0.99, 0.1
def traj(uid, term, rows):
    return [dict(traj=uid, verb=v, anchor=a, valid=va, terminal=term, k=i) for i, (v, a, va) in enumerate(rows)]
H = [("ask", "h1", True), ("begin_workup", "h2", True)]
GATES = [("gate", "g1", True), ("gate", "g2", True), ("gate", "g3", True)]
F = traj("F", 1.0, H + [("invalid(超cap)", "F_w1", False), ("order_tests", "F_w2", True)] + GATES + [("invalid(错科)", "F_w3", False), ("consult", "F_w4", True), ("final_dx", "F_w5", True)])
D = traj("D", 1.0, H + [("order_tests", "D_w1", True)] + GATES + [("consult", "D_w2", True), ("final_dx", "D_w3", True)])
S1 = traj("S1", 0.0, H + [("order_tests", "S1_w1", True)] + GATES + [("consult", "S1_w2", True), ("final_dx", "S1_w3", True)])
S2 = traj("S2", 0.1, [("ask", "h1", True), ("final_dx", "S2_f", True)])
S3 = traj("S3", 0.0, [("ask", "h1", True), ("final_dx", "S3_f", True)])
S4 = traj("S4", 0.85, H + [("order_tests", "S4_w1", True)] + GATES + [("consult", "S4_w2", True), ("final_dx", "S4_w3", True)])
S5 = traj("S5", 0.1, H + [("order_tests", "S5_w1", True)] + GATES + [("final_dx", "S5_w2", True)])
S6 = traj("S6", -0.1, H + [("abstention", "S6_w1", True)])
S7 = traj("S7", 1.0, H + [("order_tests", "S7_w1", True)] + GATES + [("invalid(重复)", "S7_w2", False), ("consult", "S7_w3", True), ("final_dx", "S7_w4", True)])
rows = F + D + S1 + S2 + S3 + S4 + S7 + S5 + S6
n, L = len(rows), 3
last = {}
for i, r in enumerate(rows): last[r["traj"]] = i
nforf = {t: sum(1 for r in rows if r["traj"] == t and not r["valid"]) for t in last}

def run(variant):
    """variant: 'pre' (ours before), 'now' (P15-lite on the patched fork), 'up' (upstream estimator)."""
    ns, apply_pen = load(PATCHED if variant != "up" else UPSTREAM)
    local = variant != "pre"
    ep = [r["terminal"] - (0.0 if local else coef * nforf[r["traj"]]) for r in rows]
    env_r = [((r["terminal"] if last[r["traj"]] == i else 0.0) - (0.0 if (local or r["valid"]) else coef)) for i, r in enumerate(rows)]
    b = {"prompts": torch.zeros(n, 2, dtype=torch.long), "responses": torch.zeros(n, L, dtype=torch.long),
         "input_ids": torch.zeros(n, 2 + L, dtype=torch.long), "attention_mask": torch.ones(n, 2 + L, dtype=torch.long)}
    tls = torch.zeros(n, L); tls[:, -1] = torch.tensor(ep); b["token_level_scores"] = tls
    nt = {"traj_uid": np.array([r["traj"] for r in rows], dtype=object), "uid": np.array(["case"] * n, dtype=object),
          "active_masks": np.ones(n, dtype=bool), "rewards": np.array(env_r, dtype=object),
          "is_action_valid": np.array([r["valid"] if local else True for r in rows]),
          "anchor_obs": np.array([r["anchor"] for r in rows], dtype=object)}
    B = Batch(b, nt)
    B.batch["step_rewards"] = ns["compute_step_discounted_returns"](B, gamma)
    if local:
        apply_pen(B, invalid_action_penalty_coef=coef)
    G = B.batch["step_rewards"]; sc = B.batch["token_level_scores"]
    cross = (variant == "up")                    # upstream default: every row votes; ours: one vote per trajectory
    ae = ns["episode_norm_reward"](sc, torch.ones(n, L), nt["uid"], nt["traj_uid"], 1e-6, False, cross)[:, 0]
    sg = ns["build_step_group"](nt["anchor_obs"], nt["uid"], False, 0.95)
    as_ = ns["step_norm_reward"](G, torch.ones(n, L), sg, 1e-6, False)[:, 0]
    return G.tolist(), sc[:, -1].tolist(), ae.tolist(), as_.tolist(), sg

out = {v: run(v) for v in ("pre", "now", "up")}
idxF = [i for i, r in enumerate(rows) if r["traj"] == "F"]
idxD = [i for i, r in enumerate(rows) if r["traj"] == "D"]
def fmt(x): return f"{x:+.3f}"
print("| 行 | F 的动作 | G 改前 | A^E 改前 | A^S 改前 | A 改前 | G 现在 | ep 现在 | A^E 现在 | A^S 现在 | **A 现在** | G 原版 | A^E 原版 | A^S 原版 | A 原版 |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for i in idxF:
    r = rows[i]
    Gp, sp, aep, asp, _ = out["pre"]; Gn, sn, aen, asn, _ = out["now"]; Gu, su, aeu, asu, _ = out["up"]
    print(f"| {r['k']+1} | {r['verb']} | {Gp[i]:.4f} | {fmt(aep[i])} | {fmt(asp[i])} | {fmt(aep[i]+asp[i])} | {Gn[i]:.4f} | {sn[i]:.2f} | {fmt(aen[i])} | {fmt(asn[i])} | **{fmt(aen[i]+asn[i])}** | {Gu[i]:.4f} | {fmt(aeu[i])} | {fmt(asu[i])} | {fmt(aeu[i]+asu[i])} |")
print()
print("| 行 | D 的动作 | A 改前 | A 现在 | A 原版 | F 对应行 A 改前 | F 对应行 A 现在 | F 对应行 A 原版 |")
print("|---|---|---|---|---|---|---|---|")
# align D rows with F rows: D k -> F k' (skip F's invalid rows)
Fmap = [i for i in idxF if rows[i]["valid"]]
for j, i in enumerate(idxD):
    r = rows[i]; fi = Fmap[j]
    cells = []
    for v in ("pre", "now", "up"):
        G_, s_, ae_, as_, _ = out[v]; cells.append(fmt(ae_[i] + as_[i]))
    fcells = []
    for v in ("pre", "now", "up"):
        G_, s_, ae_, as_, _ = out[v]; fcells.append(fmt(ae_[fi] + as_[fi]))
    print(f"| {r['k']+1} | {r['verb']} | {cells[0]} | {cells[1]} | {cells[2]} | {fcells[0]} | {fcells[1]} | {fcells[2]} |")
print()
# group statistics used by each variant's A^E
def gstats(v):
    G_, s_, ae_, as_, _ = out[v]
    if v == "up":
        vals = s_                                  # every row votes
    else:
        vals = [s_[last[t]] if v == "pre" else max(s_[i] for i in range(n) if rows[i]["traj"] == t) for t in last]
    return st.fmean(vals), st.stdev(vals), len(vals)
for v, name in (("pre", "改前"), ("now", "现在"), ("up", "原版")):
    mu, sd, k = gstats(v)
    print(f"{name}: A^E 组统计 n={k} mean={mu:.4f} std={sd:.4f}")
