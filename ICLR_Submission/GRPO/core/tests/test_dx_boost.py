"""Patch 26 / DX_ADV_SCALE: a post-normalisation multiplier on the A^E of the rows whose
trajectory ended in a FULL-credit correct diagnosis (Amber 2026-09-11).

  D1 env: the terminal row carries dx_boost = judge full score & credit branch "full" & task has an answer
  D2 launcher: knob (default 1.0), exported, recorded, resume-guarded; full256.env sets 1.2; wrappers forward
  D3 estimator (patched fork copy): only eligible rows with A^E > 0 and joint > 0 are scaled; A^S untouched;
     forfeit rows / pad dups / negative-A^E winners untouched; scale 1.0 byte-identical; GRPO arm the same
  D4 fresh-fork replay: git archive FORK_SHA + patch_fork.py + patch_fork_extra.py exactly as setup_rl_box.sh
     runs them -- every P26 anchor resolves, every marker lands, the post-apply --check reads all 'already';
     plus marker hygiene (no P26 marker introduced by another edit of the same file)

Run: python tests/test_dx_boost.py   (D3 needs a patched fork copy: FORK_COPY=<dir> or a scratchpad copy;
     D4 needs a verl-agent clone with FORK_SHA in its history: FORK_GIT=<clone> or D:/TrustMed-RL/verl-agent)
"""
from __future__ import annotations
import ast
import io
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve()
LH = HERE.parents[1]                       # GRPO/core
GRPO = LH.parent
sys.path.insert(0, str(LH))
sys.path.insert(0, str(GRPO / "launch"))

fails: list[str] = []


def check(cond, msg):
    if not cond:
        fails.append(msg)


def section(title):
    def deco(fn):
        def run():
            before = len(fails)
            try:
                fn()
            except Exception as e:                       # noqa: BLE001
                fails.append(f"{title}: {type(e).__name__}: {e}")
            print(f"{title}: {'PASSED' if len(fails) == before else 'FAILED'}")
        return run
    return deco


@section("D1 env: terminal-row dx_boost flag")
def _d1():
    src = (LH / "verl_integration/env_package/sp_consult/envs.py").read_text(encoding="utf-8")
    check("_br = gx.dx_credit_branch(rec, gx.matrix_for_record(rec))" in src, "envs.py asks the board which credit branch the dx took")
    check('_dx_boost = (_br == "full"' in src and 'float(_mt.get("outcome_reward") or 0.0) >= 1.0' in src
          and '!= "ook"' in src, "dx_boost = full branch & judge full score & task has an answer")
    check("dx_boost=bool(_dx_boost)" in src and "dx_credit_branch=_br" in src, "both ride the terminal info")
    import export_gigpo as gx
    check(gx.DX_CREDIT_BRANCHES[-1] == "full" and callable(gx.dx_credit_branch), "helper exported")


@section("D2 launcher: knob, export, record, guard, config, inheritance")
def _d2():
    rl = (GRPO / "launch/run_rl.sh").read_text(encoding="utf-8")
    check('DX_ADV_SCALE="${DX_ADV_SCALE:-1.0}"' in rl, "run_rl.sh default 1.0 (no boost)")
    check("STEP_ADV_W DX_ADV_SCALE RESUME_MODE" in rl.split("export ALGO SEED_IDX", 1)[1].split("\n", 1)[0],
          "exported to the trainer driver (read like GIGPO_STD_FLOOR)")
    check('"STEP_ADV_W","DX_ADV_SCALE"' in rl, "recorded in launch_knobs.json")
    # "${WAVED_DX:-0}": a launch without the integrity check has no waved-dx price (WAVED_DX is empty there)
    check('"${WAVED_DX:-0}" "$DX_ADV_SCALE" "$GIGPO_STD_FLOOR" "$RUN_GENERATION" <<' in rl
          and '("DX_ADV_SCALE", str(float(k.get("DX_ADV_SCALE") or 1.0)), str(float(sys.argv[16]))' in rl,
          "resume-guarded as an objective knob (absent = 1.0)")
    check('("GIGPO_STD_FLOOR", str(float(k.get("GIGPO_STD_FLOOR") or 0)), str(float(sys.argv[17]))' in rl
          and 'GEN_WAIVABLE = {"GIGPO_STD_FLOOR"}' in rl,
          "GIGPO_STD_FLOOR resume-guarded too (absent = 0), waivable under a registered generation")
    for w in ("run_full256.sh",):
        check("WAVED_DX DX_ADV_SCALE BLIND_CAP_MODE" in (GRPO / "launch" / w).read_text(encoding="utf-8"), f"{w} forwards it")
    env = (GRPO / "launch/configs/full256.env").read_text(encoding="utf-8")
    check('DX_ADV_SCALE="${DX_ADV_SCALE:-1.2}"' in env, "full256.env: 1.2 (Amber 2026-09-11)")
    import inherit_knobs as ik
    check("DX_ADV_SCALE" in ik.OPTIONAL_KEYS, "inherit_knobs forwards a recorded value")
    pfx = (LH / "verl_integration/patch_fork_extra.py").read_text(encoding="utf-8")
    for tag in ("P26a rollout dx_boost", "P26b GRPO branch mask + kwargs", "P26c GiGPO branch mask",
                "P26c GiGPO branch kwargs", "P26 core_gigpo signature", "P26 core_gigpo boost",
                "P26 core_algos signature", "P26 core_algos boost"):
        check(f'Edit("{tag}"' in pfx, f"patch registered: {tag}")
    check("_won26 = set(_tj26[" in pfx and "traj_uid" in pfx.split("_won26 = set(_tj26[")[0][-400:],
          "broadcast keyed on traj_uid (rollout identity), not uid")


def _load_fork():
    cand = [os.environ.get("FORK_COPY", "")]
    scratch = Path(os.environ.get("LOCALAPPDATA", "")) / "Temp" / "claude" / "D--Agent"
    if scratch.exists():
        cand += [str(p) for p in scratch.glob("*/scratchpad/fork_copy")]
    for c in cand:
        if c and (Path(c) / "gigpo/core_gigpo.py").exists():
            txt = (Path(c) / "gigpo/core_gigpo.py").read_text(encoding="utf-8")
            if "Patch 26: dx boost" in txt and "Patch 12c" in txt:
                return Path(c)
    return None


@section("D3 estimator (patched fork copy): who gets scaled")
def _d3():
    fork = _load_fork()
    if fork is None:
        print("   (no fork copy with Patch 26 found: skipped; apply patch_fork_extra.py to a copy)")
        return
    import numpy as np
    import torch
    sys.modules.setdefault("verl", types.SimpleNamespace(DataProto=object))
    ns: dict = {}
    src = (fork / "gigpo/core_gigpo.py").read_text(encoding="utf-8").replace("from verl import DataProto", "DataProto = object")
    exec(compile(src, "core_gigpo", "exec"), ns)
    f = ns["compute_gigpo_outcome_advantage"]
    # one task, 9 rollouts, 2 turns each (18 rows); terminal on the second row; forfeit on row 1 of traj 4
    T = 3
    rows = []
    for r in range(9):
        for t in range(2):
            rows.append((r, t))
    n = len(rows)
    rewards = torch.zeros(n, T)
    resp = torch.ones(n, T)
    term = {0: 1.0, 1: 1.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: -0.05, 6: 0.0, 7: 0.0, 8: 0.0}   # two correct, one abstain
    for i, (r, t) in enumerate(rows):
        if t == 1:
            rewards[i, -1] = term[r]
    step_rewards = rewards.sum(-1)          # the fork's step return is one scalar per row
    uid = np.array(["case"] * n, dtype=object)
    tid = np.array([f"traj{r}" for r, _ in rows], dtype=object)
    anchor = np.array([f"s{t}" for _, t in rows], dtype=object)
    base_kwargs = dict(token_level_rewards=rewards, step_rewards=step_rewards, response_mask=resp,
                       anchor_obs=anchor, index=uid, traj_index=tid, step_advantage_w=1.0, mode="mean_std_norm")
    os.environ["GIGPO_STD_FLOOR"] = "0"
    a0, _ = f(**base_kwargs)
    # eligibility: traj0 and traj1 are correct; traj1's first row is a forfeit row (excluded); traj4 wrong
    boost = np.array([(r in (0, 1)) and not (r == 1 and t == 0) for r, t in rows], dtype=bool)
    a1, _ = f(**base_kwargs, boost_mask=boost, boost_scale=1.0)
    check(torch.equal(a0, a1), "scale 1.0 is byte-identical")
    a2, _ = f(**base_kwargs, boost_mask=boost, boost_scale=1.2)
    # recover A^E rows: the joint minus A^S; simpler: compare rows that are NOT eligible -> unchanged
    for i, (r, t) in enumerate(rows):
        if not boost[i]:
            check(torch.allclose(a0[i], a2[i]), f"row {i} (traj{r} t{t}) not eligible: unchanged")
    # eligible rows: joint = 1.2*A^E + A^S when A^E>0 and joint>0
    ns2: dict = {}
    exec(compile(src, "core_gigpo", "exec"), ns2)
    ae = ns2["episode_norm_reward"](rewards, resp, uid, tid, 1e-6, False)
    sg = ns2["build_step_group"](anchor, uid, False, 0.95)
    as_ = ns2["step_norm_reward"](step_rewards, resp, sg, 1e-6, False)
    for i, (r, t) in enumerate(rows):
        if boost[i]:
            want = 1.2 * ae[i] + as_[i] if (ae[i].sum() > 0 and (ae[i] + as_[i]).sum() > 0) else ae[i] + as_[i]
            check(torch.allclose(a2[i], want, atol=1e-6), f"row {i} (traj{r} t{t}) eligible: A^E x1.2, A^S untouched")
    check((a2 - a0).abs().sum() > 0, "the boost changed something")
    # a winner with NEGATIVE A^E (all nine correct but one, the odd one out is the loser): eligible rows with A^E<=0 stay
    rew3 = torch.zeros(n, T)
    for i, (r, t) in enumerate(rows):
        if t == 1:
            rew3[i, -1] = 1.0 if r != 8 else 0.0
    kw3 = dict(base_kwargs, token_level_rewards=rew3, step_rewards=rew3.sum(-1))
    b3 = np.array([r != 8 for r, _ in rows], dtype=bool)
    x0, _ = f(**kw3)
    x2, _ = f(**kw3, boost_mask=b3, boost_scale=1.2)
    ae3 = ns2["episode_norm_reward"](rew3, resp, uid, tid, 1e-6, False)
    for i, (r, t) in enumerate(rows):
        if b3[i] and ae3[i].sum() <= 0:
            check(torch.allclose(x0[i], x2[i]), f"row {i}: eligible but A^E <= 0 -> untouched")
    # GRPO arm
    ca = fork / "verl/trainer/ppo/core_algos.py"
    if ca.exists():
        tree = ast.parse(ca.read_text(encoding="utf-8"))
        fn = next(n_ for n_ in tree.body if isinstance(n_, ast.FunctionDef) and n_.name == "compute_grpo_outcome_advantage")
        mod = ast.Module(body=[fn], type_ignores=[])
        g: dict = {"torch": torch, "np": np, "defaultdict": __import__("collections").defaultdict}
        exec(compile(mod, "core_algos", "exec"), g)
        gf = g["compute_grpo_outcome_advantage"]
        y0, _ = gf(token_level_rewards=rewards, response_mask=resp, index=uid, traj_index=tid)
        y1, _ = gf(token_level_rewards=rewards, response_mask=resp, index=uid, traj_index=tid, boost_mask=boost, boost_scale=1.0)
        y2, _ = gf(token_level_rewards=rewards, response_mask=resp, index=uid, traj_index=tid, boost_mask=boost, boost_scale=1.2)
        check(torch.equal(y0, y1), "GRPO: scale 1.0 byte-identical")
        for i in range(n):
            if boost[i] and y0[i].sum() > 0:
                check(torch.allclose(y2[i], y0[i] * 1.2), f"GRPO row {i}: eligible positive row x1.2")
            else:
                check(torch.allclose(y2[i], y0[i]), f"GRPO row {i}: untouched")


@section("D4 fresh-fork replay: every P26 anchor resolves in the order the box applies them")
def _d4():
    """patch_fork_extra.main() counts every anchor against the fork BEFORE the pass writes anything, so an
    edit anchored on ANOTHER edit's output (the 2026-09-11 P26b / P26g defect: x0 on a pristine clone,
    'nothing written', setup_rl_box.sh:70 dead on every fresh box) only shows on a pristine fork -- the
    already-patched local clone reads x1 for everything. Replay the box flow on a git archive."""
    import importlib.util
    vi = LH / "verl_integration"
    spec = importlib.util.spec_from_file_location("pfx", vi / "patch_fork_extra.py")
    pfx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pfx)
    p26 = [e for e in pfx.EDITS if e.name.startswith("P26")]
    check(len(p26) == 8, "eight P26 edits registered")
    # marker hygiene (string-level, always runs): a marker that ANOTHER edit of the same file introduces
    # makes this edit read as 'already' and silently skips it
    for e in p26:
        for o in p26:
            if o is not e and o.rel == e.rel:
                check(e.marker not in o.repl, f"{e.name}: marker {e.marker!r} is introduced by {o.name}")
    clone = Path(os.environ.get("FORK_GIT") or "D:/TrustMed-RL/verl-agent")
    m = re.search(r"^FORK_SHA=([0-9a-f]{7,40})", (vi / "setup_rl_box.sh").read_text(encoding="utf-8"), re.M)
    if m is None or not (clone / ".git").exists():
        print("   (no verl-agent clone at FORK_GIT / D:/TrustMed-RL/verl-agent: fresh-fork replay skipped)")
        return
    sha = m.group(1)
    with tempfile.TemporaryDirectory() as td:
        fork = Path(td) / "fork"
        fork.mkdir()
        tar = subprocess.run(["git", "-C", str(clone), "archive", "--format=tar", sha, "agent_system", "gigpo", "verl"],
                             capture_output=True, check=True).stdout
        with tarfile.open(fileobj=io.BytesIO(tar)) as tf:
            try:
                tf.extractall(fork, filter="data")
            except TypeError:                                # < 3.12
                tf.extractall(fork)
        base = subprocess.run([sys.executable, str(vi / "patch_fork.py"), "--fork", str(fork)], capture_output=True, text=True)
        check(base.returncode == 0, f"patch_fork.py on the pristine fork: rc={base.returncode} {base.stderr[-300:]}")
        extra = subprocess.run([sys.executable, str(vi / "patch_fork_extra.py"), "--fork", str(fork)], capture_output=True, text=True)
        out = extra.stdout + extra.stderr
        check(extra.returncode == 0 and "anchor count != 1" not in out,
              f"patch_fork_extra.py on pristine+base: rc={extra.returncode} {out[-400:]}")
        for e in p26:
            check(e.marker in (fork / e.rel).read_text(encoding="utf-8"), f"{e.name}: marker {e.marker!r} absent after the fresh-fork pass")
        again = subprocess.run([sys.executable, str(vi / "patch_fork_extra.py"), "--fork", str(fork), "--check"], capture_output=True, text=True)
        rows = [ln for ln in again.stdout.splitlines() if ln.strip().startswith("P26")]
        check(again.returncode == 0 and len(rows) == 8 and all("already" in ln for ln in rows),
              "post-apply --check: every P26 edit reads 'already'")


for _fn in (_d1, _d2, _d3, _d4):
    _fn()
if fails:
    print("FAILED:\n - " + "\n - ".join(fails))
    sys.exit(1)
print("dx boost: PASSED")
