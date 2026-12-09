"""P15-lite (2026-09-08, docs/2026-09-07-v5-contract-realignment.plan.md section 5): a forfeit is
charged on ITS OWN ROW only. The env keeps turn.reward = -0.1 in the record (composite / export /
rails), emits NO penalty in the trainer-facing step reward when Config.local_penalty is on, and flags
the row (info.forfeit -> is_action_valid=False); the fork's apply_invalid_action_penalty deducts the
coefficient on that row's episode score and on its post-discount step return. Nothing reaches
earlier rows, later rows, or the episode return. Levels: gym, envs bridge, estimator (the PATCHED
fork copy: P12b + P12c + P10c on the 2026-08-28 box snapshot), export, launcher knobs.
Path-agnostic: `python tests/test_pen_local.py`. The estimator section is skipped when no patched
fork copy is found (FORK_COPY env var or the session scratchpad)."""
import ast
import json
import os
import sys
import tempfile
import traceback
import types
from pathlib import Path
from types import SimpleNamespace

LH = Path(__file__).resolve().parents[1]
os.environ["SP_CONSULT_HOME"] = str(LH)
sys.path.insert(0, str(LH))
sys.path.insert(0, str(LH / "verl_integration"))
sys.path.insert(0, str(LH / "tools"))
sys.path.insert(0, str(LH.parent / "tools"))
sys.path.insert(0, str(LH.parent / "launch"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import export_gigpo as gx                                    # noqa: E402
import gigpo_sim as sim                                      # noqa: E402
import sp_consult as m                                       # noqa: E402
import sp_consult_gym as g                                   # noqa: E402
import val_metrics as vm                                     # noqa: E402
import inherit_knobs as ik                                   # noqa: E402
from env_package.sp_consult import envs as E                 # noqa: E402

PROFILES = Path(os.environ.get("TRUSTMED_PROFILES_SAMPLE",
                               str(Path(__file__).resolve().parents[2] / "data" / "profiles_sample_30.jsonl")))
TMP = Path(tempfile.mkdtemp())
FAILED: list[str] = []
R = "<reasoning>scripted</reasoning>\n"
OPEN = json.dumps({"answer": "The swelling started weeks ago.", "used_fact_ids": [], "unknown_topics": []})
KW = {"max_asks": 10, "max_workup_turns": 20, "max_searches": 3, "search_enabled": False}
ROWS = {r["pmcid"]: r for r in m.load_profiles(PROFILES)}
ROW = ROWS["PMC555544"]
ACTS = [R + "<action>begin_workup</action>",
        R + "<action>order_tests: Laboratory/Hematology, Laboratory/Clinical Chemistry, Imaging/Radiography, "
            "Pathology/Histopathology, Laboratory/Microbiology</action>",          # 5 pairs > cap 4: FORFEIT
        R + "<action>order_tests: Laboratory/Clinical Chemistry</action>",
        R + "<action>consult_specialist: cardiology</action>",                     # nothing pending: FORFEIT
        R + "<action>final_diagnosis: Invasive aspergillosis</action>"]


def section(name):
    def deco(fn):
        try:
            fn()
            print(f"{name}: PASSED")
        except Exception:                                    # noqa: BLE001
            FAILED.append(name)
            print(f"{name}: FAILED\n" + traceback.format_exc())
        return fn
    return deco


class Scripted:
    def __init__(self, outputs):
        self.outputs, self.model = list(outputs), "scripted"

    def complete(self, messages, pmcid, phase, step=None):
        return self.outputs.pop(0)


def run_session(local_penalty: bool):
    cfg = g.kwargs_to_config(KW, profiles=PROFILES, out=TMP / f"s{int(local_penalty)}",
                             max_items_per_action=4, local_penalty=local_penalty)
    sess = g.SpConsultSession(cfg, ROW, Scripted([OPEN] * 3), score_fn=g.score_fn_for("ontology"),
                              rewards={"coverage_floor": 0.10}, model_name="scripted", task_kind="answer")
    sess.reset()
    out = []
    for a in ACTS:
        _, reward, done, info = sess.step(a)
        out.append((reward, done, info))
    assert out[-1][1], "episode should end on the final diagnosis"
    return cfg, out, out[-1][2]["record"]


@section("L1 gym: forfeit rows flagged, trainer-facing reward 0, record keeps invalid_penalty (composite unchanged)")
def _l1():
    cfg, out, rec = run_session(local_penalty=True)
    p = cfg.invalid_penalty                                              # -0.01 since 2026-09-10 (was -0.1)
    rewards = [r for r, _d, _i in out]
    flags = [bool(i.get("forfeit")) for _r, _d, i in out]
    assert flags == [False, True, False, True, False], flags
    assert rewards[:4] == [0.0, 0.0, 0.0, 0.0], rewards
    term = rec["metrics"]["terminal_reward"]
    assert abs(rewards[4] - term) < 1e-9, (rewards[4], term)
    tr = [t.get("reward", 0.0) for t in rec["turns"]]
    assert tr.count(p) == 2 and abs(sum(tr) - 2 * p) < 1e-9, tr        # the RECORD keeps the penalties
    assert abs(rec["metrics"]["step_reward_sum"] - 2 * p) < 1e-9, rec["metrics"]["step_reward_sum"]
    assert abs(vm.episode_return(rec) - (term + 2 * p)) < 1e-9, "composite reads the record, not the trainer scalar"
    assert rec["budgets"]["local_penalty"] is True, rec["budgets"]
    # pre-v5 path: the same episode puts the -0.1s into the trainer stream
    cfg0, out0, rec0 = run_session(local_penalty=False)
    rewards0 = [r for r, _d, _i in out0]
    assert rewards0[:4] == [0.0, p, 0.0, p], rewards0
    assert [bool(i.get("forfeit")) for _r, _d, i in out0] == flags, "the flag is honest under both paths"
    assert rec0["budgets"]["local_penalty"] is False
    assert abs(vm.episode_return(rec0) - vm.episode_return(rec)) < 1e-9, "the record's return is path-independent"


@section("L2 envs bridge: local_penalty reaches the session Config; is_action_valid mirrors the flag")
def _l2():
    env = E.SpConsultMultiThreadEnv.__new__(E.SpConsultMultiThreadEnv)
    for k, v in dict(profiles_path=PROFILES, session_out=TMP / "l2", search_url=None, gate_bank_dir=None,
                     images_dir=None, post_baseline=False, identity_anchor=False, panel_policy=None,
                     patient_model="scripted", patient_base_url=None, panel_assets=None, panel_assets_dir=None,
                     donor_list=None, invalid_penalty=-0.1, anchor_mode=None,
                     max_items_per_action=4, deliver_mode=None, deliver_chunk=None, max_batches_per_order=None).items():
        setattr(env, k, v)
    for raw, want in (("1", True), (1, True), ("true", True), ("0", False), (0, False), ("", False), (None, False)):
        env.local_penalty = str(raw if raw is not None else "0").strip().lower() in ("1", "true", "yes")
        cfg = env.session_cfg(0, {"max_asks": 4, "max_workup_turns": 8, "max_searches": 1, "search_enabled": False})
        assert cfg.local_penalty is want, (raw, cfg.local_penalty)
    # the same parse the constructor applies to the hydra value
    src = (LH / "verl_integration/env_package/sp_consult/envs.py").read_text(encoding="utf-8")
    assert 'str(getattr(ec, "local_penalty", "0")).strip().lower() in ("1", "true", "yes")' in src
    assert '"is_action_valid": not bool(info.get("forfeit"))' in src, "step() must flag forfeit rows"
    assert 'reward=round(float(rec["metrics"].get("terminal_reward", 0.0) or 0.0)' in src, "slim.reward = record return"


def _load_patched_fork():
    cand = [os.environ.get("FORK_COPY", "")]
    scratch = Path(os.environ.get("LOCALAPPDATA", "")) / "Temp" / "claude" / "D--Agent"
    if scratch.exists():
        cand += [str(p) for p in scratch.glob("*/scratchpad/fork_copy")]
    for c in cand:
        if c and (Path(c) / "gigpo/core_gigpo.py").exists():
            txt = (Path(c) / "gigpo/core_gigpo.py").read_text(encoding="utf-8")
            if "Patch 12c" in txt:
                return Path(c)
    return None


class _Item:
    def __init__(self, batch, nt, i):
        self.batch = {k: v[i] for k, v in batch.items()}
        self.non_tensor_batch = {k: v[i] for k, v in nt.items()}


class _Batch:
    def __init__(self, batch, nt):
        self.batch, self.non_tensor_batch = batch, nt

    def __len__(self):
        return len(self.non_tensor_batch["traj_uid"])

    def __getitem__(self, i):
        return _Item(self.batch, self.non_tensor_batch, i)


@section("L3 estimator (patched fork copy): the deduction lands on the forfeit row only")
def _l3():
    fork = _load_patched_fork()
    if fork is None:
        print("   (no patched fork copy found: skipped; the box test covers this)")
        return
    import numpy as np
    import torch
    sys.modules.setdefault("verl", types.SimpleNamespace(DataProto=object))
    ns = {}
    src = (fork / "gigpo/core_gigpo.py").read_text(encoding="utf-8").replace("from verl import DataProto", "DataProto = object")
    exec(compile(src, "core_gigpo", "exec"), ns)
    rt = ast.parse((fork / "verl/trainer/ppo/ray_trainer.py").read_text(encoding="utf-8"))
    fn = next(n for n in rt.body if isinstance(n, ast.FunctionDef) and n.name == "apply_invalid_action_penalty")
    pen_ns = {"np": np, "torch": torch, "DataProto": object}   # annotation only
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "ray_trainer", "exec"), pen_ns)
    apply_pen = pen_ns["apply_invalid_action_penalty"]

    # three trajectories of one task: T1 legal (terminal .8), T2 = T1 with row 2 forfeited (terminal .8),
    # T3 legal (terminal 0). The trainer computes the discounted returns on the COLLECTION order
    # (chronological within a trajectory: compute_step_discounted_returns walks a trajectory's rows in
    # batch order), then adjust_batch/_balance_batch permute the rows, then apply_invalid_action_penalty
    # and the advantage run on the permuted batch -- the test reproduces that order, with T2's
    # forfeit row landing FIRST after the permutation (review G3).
    gamma, coef = 0.99, 0.1
    def traj(uid, term, n=4, forfeit_row=None):
        rows = []
        for k in range(n):
            rows.append(dict(traj=uid, step=k, anchor=f"s{k}", terminal=term,
                             valid=(k != forfeit_row), env_r=(term if k == n - 1 else 0.0)))
        return rows
    chron = traj("T1", 0.8) + traj("T2", 0.8, forfeit_row=2) + traj("T3", 0.0)
    perm = [6] + [i for i in range(len(chron)) if i != 6]           # T2 step 2 first, the rest in order
    rows = [chron[i] for i in perm]
    n = len(rows)
    L = 3
    def build(local: bool):
        def mk(rs):
            ep = [r["terminal"] - (0.0 if local else coef * sum(1 for q in rs if q["traj"] == r["traj"] and not q["valid"]))
                  for r in rs]                                             # collector episode_rewards per row
            env_r = [r["env_r"] - (0.0 if (local or r["valid"]) else coef) for r in rs]
            batch = {"prompts": torch.zeros(n, 2, dtype=torch.long), "responses": torch.zeros(n, L, dtype=torch.long),
                     "input_ids": torch.zeros(n, 2 + L, dtype=torch.long),
                     "attention_mask": torch.ones(n, 2 + L, dtype=torch.long)}
            tls = torch.zeros(n, L); tls[:, -1] = torch.tensor(ep)
            batch["token_level_scores"] = tls
            nt = {"traj_uid": np.array([r["traj"] for r in rs], dtype=object),
                  "uid": np.array(["u1"] * n, dtype=object),
                  "active_masks": np.ones(n, dtype=bool),
                  "rewards": np.array(env_r, dtype=object),
                  "is_action_valid": np.array([r["valid"] if local else True for r in rs]),
                  "anchor_obs": np.array([r["anchor"] for r in rs], dtype=object)}
            return _Batch(batch, nt)
        # 1. returns on the collection order (no penalty in the stream under PEN_LOCAL=1)
        bc = mk(chron)
        sr_chron = ns["compute_step_discounted_returns"](bc, gamma)
        # 2. balance_batch permutes rows; 3. the row-local deduction; 4. the advantage
        b = mk(rows)
        nt = b.non_tensor_batch
        b.batch["step_rewards"] = sr_chron[torch.tensor(perm)]
        if local:
            apply_pen(b, invalid_action_penalty_coef=coef)
        adv, _ = ns["compute_gigpo_outcome_advantage"](
            token_level_rewards=b.batch["token_level_scores"], step_rewards=b.batch["step_rewards"],
            response_mask=torch.ones(n, L), anchor_obs=nt["anchor_obs"], index=nt["uid"],
            traj_index=nt["traj_uid"], epsilon=1e-6, step_advantage_w=1.0, mode="mean_std_norm")
        return b, adv[:, 0].tolist()
    b1, adv = build(local=True)
    by = {(r["traj"], r["step"]): (i, adv[i]) for i, r in enumerate(rows)}
    G = b1.batch["step_rewards"].tolist()
    # exactly-once: only T2 step 2 carries the deduction, in both tensors
    i_f = by[("T2", 2)][0]
    assert abs(float(b1.batch["token_level_scores"][i_f, -1]) - (0.8 - coef)) < 1e-6
    assert abs(G[i_f] - (0.8 * gamma ** 1 - coef)) < 1e-6, G[i_f]
    for k in (0, 1, 3):
        i1, i2 = by[("T1", k)][0], by[("T2", k)][0]
        assert abs(float(b1.batch["token_level_scores"][i2, -1]) - 0.8) < 1e-6, "legal rows keep the full episode score"
        assert abs(G[i1] - G[i2]) < 1e-9, f"legal row {k}: step return must not carry a later/earlier forfeit"
        assert abs(by[("T1", k)][1] - by[("T2", k)][1]) < 1e-6, f"legal row {k}: advantage identical to the clean twin"
    assert by[("T2", 2)][1] < by[("T1", 2)][1], "the forfeit row itself is lower than its clean twin"
    # regression: the pre-v5 path (penalty in the stream + episode return) contaminates every T2 row
    b0, adv0 = build(local=False)
    by0 = {(r["traj"], r["step"]): adv0[i] for i, r in enumerate(rows)}
    G0 = b0.batch["step_rewards"].tolist()
    i1, i2 = by[("T1", 0)][0], by[("T2", 0)][0]
    assert G0[i2] < G0[i1] - 1e-6, "pre-v5: the first row pays for a forfeit two steps later"
    assert by0[("T2", 0)] < by0[("T1", 0)] - 1e-6 and by0[("T2", 3)] < by0[("T1", 3)] - 1e-6, "pre-v5: A^E smears"
    print(f"   fork copy {fork}: forfeit-row deduction {by[('T1', 2)][1] - by[('T2', 2)][1]:+.3f} adv units, legal rows equal")


@section("L4 gigpo_sim pen_local mirrors the fork: legal rows equal the clean twin, forfeit row alone lower")
def _l4():
    A = sim.Traj([0, 0, 0, 0, 0], 0.8, ["s0", "s1", "s2", "s3", "s4"])
    B = sim.Traj([0, -0.1, 0, -0.1, 0], 0.8, ["s0", "s1", "s2", "s3", "s4"])
    C = sim.Traj([0, 0, 0, 0, 0], 0.0, ["s0", "s1", "s2", "s3", "s4"])
    loc = sim.advantages([A, B, C], "mean_std_floor", gamma=0.99, std_floor=0.125, pen_local=True)
    for k in (0, 2, 4):
        assert abs(loc[0][k] - loc[1][k]) < 1e-9, f"pen_local: legal row {k} equal to twin: {loc[0][k]} vs {loc[1][k]}"
    for k in (1, 3):
        assert loc[1][k] < loc[0][k] - 0.1, f"pen_local: forfeit row {k} lower: {loc[1][k]} vs {loc[0][k]}"
    old = sim.advantages([A, B, C], "mean_std_floor", gamma=0.99, std_floor=0.125, pen_local=False)
    assert all(old[1][k] < old[0][k] - 1e-6 for k in range(5)), "pre-v5 sim: every B row below A"


@section("L5 export_steps: reward (record) vs trainer_reward (stream), valid flag, pen_local stamp")
def _l5():
    cfg, out, rec = run_session(local_penalty=True)
    paths = {}
    try:
        from export_sft import asset_paths_for
        paths = asset_paths_for(rec, ROW, cfg)
    except Exception:                                          # noqa: BLE001
        pass
    steps = gx.export_steps(rec, ROW, cfg, paths, scheme="board")
    assert [s["valid"] for s in steps] == [True, False, True, False, True], [s["valid"] for s in steps]
    assert all(s["pen_local"] for s in steps)
    fr = [s["reward"] for s in steps]; tr = [s["trainer_reward"] for s in steps]
    assert (fr[1] == cfg.invalid_penalty and fr[3] == cfg.invalid_penalty and cfg.invalid_penalty < 0 and tr[1] == 0.0 and tr[3] == 0.0), (fr, tr)
    assert tr[0] == fr[0] and tr[2] == fr[2] and abs(tr[4] - fr[4]) < 1e-9, (fr, tr)
    # forced pre-v5 view of the same record
    steps0 = gx.export_steps(rec, ROW, cfg, paths, scheme="board", pen_local=False)
    assert [s["trainer_reward"] for s in steps0] == [s["reward"] for s in steps0]


@section("L6 launcher knobs: PEN_COEF derived from FORFEIT_PENALTY; inherit_knobs defaults old runs to the global path")
def _l6():
    import subprocess
    snippet = "import sys; v=float(sys.argv[1]); sys.exit('FATAL FORFEIT_PENALTY must be < 0 (got %s)' % v) if v >= 0 else print(-v)"
    ok = subprocess.run([sys.executable, "-c", snippet, "-0.1"], capture_output=True, text=True)
    assert ok.returncode == 0 and ok.stdout.strip() == "0.1", ok
    bad = subprocess.run([sys.executable, "-c", snippet, "0.05"], capture_output=True, text=True)
    assert bad.returncode != 0, "a non-negative FORFEIT_PENALTY must be refused"
    knobs = {k: "x" for k in ik.CONTRACT_KEYS}
    lines = ik.render(knobs)
    assert "export PEN_LOCAL=0" in lines and "export FORFEIT_PENALTY=-0.1" in lines and "export GAMMA=0.99" in lines, lines
    lines2 = ik.render(dict(knobs, PEN_LOCAL="1", GAMMA="1.0"))
    assert "export PEN_LOCAL=1" in lines2 and "export GAMMA=1.0" in lines2, lines2
    sh = (LH.parent / "launch" / "run_rl.sh").read_text(encoding="utf-8")
    assert 'use_invalid_action_penalty="$USE_INVALID_PENALTY"' in sh and 'invalid_action_penalty_coef="$PEN_COEF"' in sh
    assert '+env.sp_consult.local_penalty="$PEN_LOCAL"' in sh and '("PEN_LOCAL", str(k.get("PEN_LOCAL") or "0")' in sh
    _keys = sh.split("keys = [", 1)[1].split("]", 1)[0]
    for _k in ("PEN_LOCAL", "PEN_COEF", "FORFEIT_PENALTY", "GAMMA"):
        assert f'"{_k}"' in _keys, f"{_k} stamped in launch_knobs.json"


if FAILED:
    print("FAILED: " + ", ".join(FAILED))
    sys.exit(1)
print("pen_local: PASSED (gym flag + zeroed stream + record intact, envs bridge, patched-fork estimator, "
      "gigpo_sim parity, export views, launcher knobs)")
