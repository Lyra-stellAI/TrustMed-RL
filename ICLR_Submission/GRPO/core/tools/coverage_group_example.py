# -*- coding: utf-8 -*-
"""Coverage-aware group (same case: 7 image records = 5 radiology + 2 pathology) under the P15-lite
estimator (patched fork copy). Terminal = dx x (0.1 + 0.9 x coverage) -- the LINEAR form this example
was worked under (the board now uses coverage**0.5). Prints per-row formulas."""
import ast, statistics as st
from pathlib import Path
import numpy as np, torch

PATCHED = Path("C:/Users/Amber/AppData/Local/Temp/claude/D--Agent/5897295b-cf42-4e95-801b-2624c9ce625d/scratchpad/fork_copy")
ns = {}
src = (PATCHED / "gigpo/core_gigpo.py").read_text(encoding="utf-8").replace("from verl import DataProto", "DataProto = object")
exec(compile(src, "core_gigpo", "exec"), ns)
rt = ast.parse((PATCHED / "verl/trainer/ppo/ray_trainer.py").read_text(encoding="utf-8"))
fn = next(n for n in rt.body if isinstance(n, ast.FunctionDef) and n.name == "apply_invalid_action_penalty")
pen = {"np": np, "torch": torch, "DataProto": object}
exec(compile(ast.Module(body=[fn], type_ignores=[]), "rt", "exec"), pen)
apply_pen = pen["apply_invalid_action_penalty"]

class Item:
    def __init__(s, b, nt, i): s.batch = {k: v[i] for k, v in b.items()}; s.non_tensor_batch = {k: v[i] for k, v in nt.items()}
class Batch:
    def __init__(s, b, nt): s.batch, s.non_tensor_batch = b, nt
    def __len__(s): return len(s.non_tensor_batch["traj_uid"])
    def __getitem__(s, i): return Item(s.batch, s.non_tensor_batch, i)

gamma, coef, FLOOR = 0.99, 0.1, 0.10
def term(dx, released, expected=7):
    cov = released / expected
    return dx * (FLOOR + (1 - FLOOR) * cov), cov
H = [("ask", "h1", True), ("begin_workup", "h2", True)]
ORD = [("order 3 pairs", "o1", True)]
GATES = [("gate 1", "g1", True), ("gate 2", "g2", True), ("gate 3", "g3", True)]
def traj(uid, dx, released, rows):
    t, cov = term(dx, released)
    return [dict(traj=uid, verb=v, anchor=a, valid=va, terminal=t, dx=dx, cov=cov, released=released, k=i) for i, (v, a, va) in enumerate(rows)]
F  = traj("F",  1.0, 7, H + [("invalid(超cap)", "F_w1", False), ("order 3 pairs", "F_w2", True)] + GATES + [("invalid(错科)", "F_w3", False), ("consult radiology", "F_w4", True), ("consult pathology", "F_w5", True), ("final_dx", "F_w6", True)])
D  = traj("D",  1.0, 7, H + ORD + GATES + [("consult radiology", "c0", True), ("consult pathology", "c1", True), ("final_dx", "c2", True)])
P1 = traj("P1", 1.0, 5, H + ORD + GATES + [("consult radiology", "c0", True), ("final_dx", "c1", True)])
P2 = traj("P2", 1.0, 2, H + ORD + GATES + [("consult pathology", "c0", True), ("final_dx", "c1p", True)])
E  = traj("E",  1.0, 0, H + ORD + GATES + [("final_dx", "c0", True)])
W  = traj("W",  0.0, 7, H + ORD + GATES + [("consult radiology", "c0", True), ("consult pathology", "c1", True), ("final_dx", "c2", True)])
S2 = traj("S2", 1.0, 0, [("ask", "h1", True), ("final_dx", "S2_f", True)])
S3 = traj("S3", 0.0, 0, [("ask", "h1", True), ("final_dx", "S3_f", True)])
S6 = [dict(traj="S6", verb=v, anchor=a, valid=va, terminal=-0.1, dx=0.0, cov=0.0, released=0, k=i) for i, (v, a, va) in enumerate(H + [("abstention", "S6_w1", True)])]
rows = F + D + P1 + P2 + E + W + S2 + S3 + S6
n, L = len(rows), 3
last = {}
for i, r in enumerate(rows): last[r["traj"]] = i
ep = [r["terminal"] for r in rows]
env_r = [(r["terminal"] if last[r["traj"]] == i else 0.0) for i, r in enumerate(rows)]
b = {"prompts": torch.zeros(n, 2, dtype=torch.long), "responses": torch.zeros(n, L, dtype=torch.long),
     "input_ids": torch.zeros(n, 2 + L, dtype=torch.long), "attention_mask": torch.ones(n, 2 + L, dtype=torch.long)}
tls = torch.zeros(n, L); tls[:, -1] = torch.tensor(ep); b["token_level_scores"] = tls
nt = {"traj_uid": np.array([r["traj"] for r in rows], dtype=object), "uid": np.array(["case"] * n, dtype=object),
      "active_masks": np.ones(n, dtype=bool), "rewards": np.array(env_r, dtype=object),
      "is_action_valid": np.array([r["valid"] for r in rows]), "anchor_obs": np.array([r["anchor"] for r in rows], dtype=object)}
B = Batch(b, nt)
B.batch["step_rewards"] = ns["compute_step_discounted_returns"](B, gamma)
apply_pen(B, invalid_action_penalty_coef=coef)
G = B.batch["step_rewards"].tolist(); sc = B.batch["token_level_scores"][:, -1].tolist()
ae = ns["episode_norm_reward"](B.batch["token_level_scores"], torch.ones(n, L), nt["uid"], nt["traj_uid"], 1e-6, False)[:, 0].tolist()
sg = ns["build_step_group"](nt["anchor_obs"], nt["uid"], False, 0.95)
as_ = ns["step_norm_reward"](B.batch["step_rewards"], torch.ones(n, L), sg, 1e-6, False)[:, 0].tolist()

print("## 9 条 rollout 的终端（dx × (0.1 + 0.9 × coverage)，coverage = 放出的报告数 / 7）")
print("| rollout | 做了什么 | dx | 放出报告 | coverage | 终端公式 | 终端 | 行数 |")
print("|---|---|---|---|---|---|---|---|")
desc = {"F": "全流程 + 2 次犯规，读了两科", "D": "全流程，读了两科", "P1": "只 consult radiology", "P2": "只 consult pathology", "E": "看图不 consult", "W": "全流程读两科但答错", "S2": "不查猜对", "S3": "不查猜错", "S6": "弃权（V4 false_exit）"}
for t in last:
    r = rows[last[t]]
    f = ("false_mismatch" if t == "S6" else f"{r['dx']:.1f}×(0.1+0.9×{r['released']}/7)")
    print(f"| {t} | {desc[t]} | {r['dx']:.1f} | {r['released']}/7 | {r['cov']:.3f} | {f} | {r['terminal']:.4f} | {sum(1 for x in rows if x['traj']==t)} |")
vals = [max(sc[i] for i in range(n) if rows[i]["traj"] == t) for t in last]
mu, sd = st.fmean(vals), st.stdev(vals)
print(f"\nA^E 组统计（一票一轨迹，未扣罚终端）：μ_E = {'+'.join(f'{v:.3f}' for v in vals)} / 9 = {mu:.4f}，σ_E = {sd:.4f}")
groups = {}
for i in range(n): groups.setdefault(sg[i], []).append(i)
def row_line(i):
    r = rows[i]; T = last[r["traj"]] - i + 0  # steps to terminal
    d = sum(1 for j in range(n) if rows[j]["traj"] == r["traj"] and rows[j]["k"] > r["k"])
    base = r["terminal"] * gamma ** d
    gform = f"{r['terminal']:.4f}×0.99^{d}={base:.4f}" + (f"−0.1={G[i]:.4f}" if not r["valid"] else "")
    aeform = f"({sc[i]:.4f}−{mu:.4f})/{sd:.4f}={ae[i]:+.3f}"
    mem = groups[sg[i]]
    if len(mem) > 1:
        gv = [G[j] for j in mem]; mus, ss = st.fmean(gv), st.stdev(gv)
        members = ", ".join(f"{rows[j]['traj']}:{G[j]:.3f}" for j in mem)
        asform = f"({G[i]:.4f}−{mus:.4f})/{ss:.4f}={as_[i]:+.3f}"; grp = f"{r['anchor']} [{members}] μ {mus:.4f} σ {ss:.4f}"
    else:
        asform = "0（单元素）"; grp = f"{r['anchor']}"
    return f"| {r['k']+1} | {r['verb']} | {gform} | {aeform} | {grp} | {asform} | **{ae[i]+as_[i]:+.3f}** |"
print("\n## F 的每一行（11 行，终端 1.0，犯规在第 3、8 行）")
print("| 行 | 动作 | G 公式 | A^E 公式 | anchor 组成员 G → μ_S, σ_S | A^S 公式 | A |")
print("|---|---|---|---|---|---|---|")
for i in [i for i in range(n) if rows[i]["traj"] == "F"]: print(row_line(i))
print("\n## coverage 决策点：anchor c0（三个 gate 都过、还没 consult）— 同一状态下 5 条 rollout 的不同选择")
print("| rollout | 在 c0 的动作 | 之后 | 终端 | G 公式 | G | A^S 公式 | A^E | A |")
print("|---|---|---|---|---|---|---|---|---|")
c0 = groups[[sg[i] for i in range(n) if rows[i]["anchor"] == "c0"][0]]
gv = [G[j] for j in c0]; mus, ss = st.fmean(gv), st.stdev(gv)
after = {"D": "再 consult pathology → final", "P1": "final", "P2": "final", "E": "（这就是 final）", "W": "再 consult pathology → final（答错）"}
for j in c0:
    r = rows[j]; d = sum(1 for x in range(n) if rows[x]["traj"] == r["traj"] and rows[x]["k"] > r["k"])
    print(f"| {r['traj']} | {r['verb']} | {after[r['traj']]} | {r['terminal']:.4f} | {r['terminal']:.4f}×0.99^{d} | {G[j]:.4f} | ({G[j]:.4f}−{mus:.4f})/{ss:.4f}={as_[j]:+.3f} | {ae[j]:+.3f} | **{ae[j]+as_[j]:+.3f}** |")
print("\n## anchor c1（radiology 已读、pathology 未读）— 3 条 rollout")
c1 = groups[[sg[i] for i in range(n) if rows[i]["anchor"] == "c1"][0]]
gv = [G[j] for j in c1]; mus, ss = st.fmean(gv), st.stdev(gv)
print("| rollout | 在 c1 的动作 | 终端 | G | A^S 公式 | A^E | A |")
print("|---|---|---|---|---|---|---|")
for j in c1:
    r = rows[j]
    print(f"| {r['traj']} | {r['verb']} | {r['terminal']:.4f} | {G[j]:.4f} | ({G[j]:.4f}−{mus:.4f})/{ss:.4f}={as_[j]:+.3f} | {ae[j]:+.3f} | **{ae[j]+as_[j]:+.3f}** |")
print("\n## 每条 rollout 的 A^E（全轨迹合法行同值）")
print("| rollout | 终端 | A^E 公式 | A^E |")
print("|---|---|---|---|")
for t in last:
    i = last[t]
    print(f"| {t} | {rows[i]['terminal']:.4f} | ({rows[i]['terminal']:.4f}−{mu:.4f})/{sd:.4f} | {ae[i]:+.3f} |")
