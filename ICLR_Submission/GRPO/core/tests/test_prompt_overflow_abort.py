"""Patch 28 (a prompt over data.max_prompt_length aborts THAT episode, never the run, never truncates)
and the prompt-budget deny list (2026-09-12).

  T1 marker hygiene: no P28 edit's marker is introduced by another edit of the same file
  T2 fresh-fork replay: git archive FORK_SHA + patch_fork.py + patch_fork_extra.py exactly as
     setup_rl_box.sh; the four P28 markers land, both files ast-parse, --check reads 'already'
     (needs a verl-agent clone with FORK_SHA in its history: FORK_GIT=<clone> or D:/TrustMed-RL/verl-agent;
     skipped otherwise)
  T3 the except-branch length parse handles both error shapes (verl_F's NotImplementedError and the
     fork's own RuntimeError) and the placeholder obs shape the branch feeds preprocess_single_sample
  T4 SpConsultMultiThreadEnv.abort_one closes a live session exactly once, leaves a finished one alone,
     records the reason, returns the visit identity; the manager forwards (and tolerates an env without it)
  T5 tools/prompt_budget_deny.py: the deny list is exactly the 10 cases, the filtered pools are clean,
     the kept .bak still carries them (--check exits 1), no val pool has one
Path-agnostic; stdlib + pandas/pyarrow for T5."""
from __future__ import annotations

import ast
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

GRPO = Path(__file__).resolve().parents[2]
VI = GRPO / "core" / "verl_integration"
fails: list[str] = []


def check(cond, msg):
    if not cond:
        fails.append(msg)


def section(title):
    def deco(fn):
        fn.title = title
        return fn
    return deco


def load_pfx():
    spec = importlib.util.spec_from_file_location("pfx", VI / "patch_fork_extra.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@section("T1 marker hygiene")
def _t1():
    pfx = load_pfx()
    p28 = [e for e in pfx.EDITS if e.name.startswith("P28")]
    check(len(p28) == 5, f"five P28 edits registered (a-e), got {len(p28)}")
    for e in p28:
        check(e.marker in e.repl, f"{e.name}: its own marker {e.marker!r} must be in its replacement")
        if e.name.startswith("P28c"):
            check(e.repl.startswith(e.find), f"{e.name}: appends after the untouched anchor (the gen call block)")
        for o in pfx.EDITS:
            if o is not e and o.rel == e.rel:
                check(e.marker not in o.repl, f"{e.name}: marker {e.marker!r} is introduced by {o.name}")
    # the two ray_trainer edits both mention 'Patch 28', which run_rl.sh greps as the fork marker
    check(all("Patch 28" in e.repl for e in p28), "every P28 replacement carries the 'Patch 28' launcher marker")


@section("T2 fresh-fork replay")
def _t2():
    pfx = load_pfx()
    p28 = [e for e in pfx.EDITS if e.name.startswith("P28")]
    clone = Path(os.environ.get("FORK_GIT") or "D:/TrustMed-RL/verl-agent")
    m = re.search(r"^FORK_SHA=([0-9a-f]{7,40})", (VI / "setup_rl_box.sh").read_text(encoding="utf-8"), re.M)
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
        base = subprocess.run([sys.executable, str(VI / "patch_fork.py"), "--fork", str(fork)], capture_output=True, text=True)
        check(base.returncode == 0, f"patch_fork.py on the pristine fork: rc={base.returncode} {base.stderr[-300:]}")
        extra = subprocess.run([sys.executable, str(VI / "patch_fork_extra.py"), "--fork", str(fork)], capture_output=True, text=True)
        out = extra.stdout + extra.stderr
        check(extra.returncode == 0 and "anchor count != 1" not in out,
              f"patch_fork_extra.py on pristine+base: rc={extra.returncode} {out[-400:]}")
        for e in p28:
            txt = (fork / e.rel).read_text(encoding="utf-8")
            check(e.marker in txt, f"{e.name}: marker {e.marker!r} absent after the fresh-fork pass")
            ast.parse(txt)
        rl = (fork / "agent_system/multi_turn_rollout/rollout_loop.py").read_text(encoding="utf-8")
        rt = (fork / "verl/trainer/ppo/ray_trainer.py").read_text(encoding="utf-8")
        check(rl.count("Patch 28") >= 2 and rt.count("Patch 28") >= 2, "run_rl.sh marker 'Patch 28' present in both files")
        check("abort_one" in rl and "prompt_overflow_max_per_step" in rl, "the step loop calls envs.abort_one and reads the per-turn fuse")
        check("_aborted_traj_uids" in rl and "Patch 28e" in rl and "_v[_keep]" in rl,
              "P28e: aborted trajectories (by traj_uid) are excluded from the success means in gather_rollout_data")
        check("filter_groups" in rl and "DAPO group filter" in rl, "the dynamic-sampling limitation is announced at runtime")
        check("rollout/prompt_overflow_aborts" in rt and "val/prompt_overflow_aborts" in rt, "train + val metrics wired")
        check(rt.count("_aborted_traj_uids = set()") == 2, "train and val paths both reset the aborted-uid set after logging")
        envp = fork / "agent_system/environments/env_package/sp_consult/envs.py"
        check("def abort_one" in envp.read_text(encoding="utf-8"), "patch_fork.py copied the env package with abort_one")
        again = subprocess.run([sys.executable, str(VI / "patch_fork_extra.py"), "--fork", str(fork), "--check"], capture_output=True, text=True)
        rows = [ln for ln in again.stdout.splitlines() if ln.strip().startswith("P28")]
        check(again.returncode == 0 and len(rows) == 5 and all("already" in ln for ln in rows),
              f"post-apply --check: every P28 edit reads 'already': {rows}")


@section("T3 except-branch contract")
def _t3():
    pfx = load_pfx()
    expr = "next((int(t) for t in _msg.replace('=', ' ').split() if t.isdigit()), 0)"
    check(expr in pfx.P28A_NEW, "the length parse in the patch is the expression under test")

    def parse_len(_msg: str) -> int:                     # the same expression, spelled out (no eval)
        return next((int(t) for t in _msg.replace('=', ' ').split() if t.isdigit()), 0)
    for _msg, want in (("sequence_length=21690 is larger than max_length=15360", 21690),
                       ("Prompt length 21690 is longer than 15360.", 21690),
                       ("no numbers here", 0)):
        check(parse_len(_msg) == want, f"length parse of {_msg!r} -> {want}")
    check("if 'larger than' not in _msg and 'longer than' not in _msg:" in pfx.P28A_NEW
          and "raise" in pfx.P28A_NEW, "only the two length errors are caught; anything else re-raises")
    check("obs={'text': {item: 'noop'}}" in pfx.P28A_NEW,
          "placeholder obs is a dict keyed by item (preprocess_single_sample indexes obs['text'][item]; image/anchor absent)")
    check("_row['active_masks'] = False" in pfx.P28B_NEW and "is_done[_oi] = True" in pfx.P28B_NEW
          and "active_masks[_oi] = False" in pfx.P28B_NEW, "the whole trajectory is de-activated, not only the overflow turn")
    check("prompt_overflow_max_per_step" in pfx.P28B_NEW and "raise RuntimeError" in pfx.P28B_NEW,
          "more overflows than the per-turn fuse still stop the run")


class _FakeSess:
    def __init__(self, done=False):
        self._done, self.closed = done, 0

    def close(self):
        self.closed += 1
        self._done = True


@section("T4 abort_one on the env and the manager")
def _t4():
    envs_py = VI / "env_package" / "sp_consult" / "envs.py"
    mgr_py = VI / "env_package" / "sp_consult" / "manager.py"
    os.environ.setdefault("SP_CONSULT_HOME", str(GRPO / "core"))
    try:
        spec = importlib.util.spec_from_file_location("sp_envs", envs_py)
        envs = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(envs)
    except Exception as e:                                   # noqa: BLE001 -- deps of the env package missing locally
        print(f"   (env package import skipped: {type(e).__name__}: {str(e)[:120]})")
        envs = None
    if envs is not None:
        obj = envs.SpConsultMultiThreadEnv.__new__(envs.SpConsultMultiThreadEnv)
        live, done = _FakeSess(False), _FakeSess(True)
        obj.sessions = [live, None, done]
        obj.meta = [{"pmcid": "PMC6013965", "task_kind": "answer", "global_step": 20, "attempt": 0, "difficulty": "hard"}, {}, {}]
        obj.aborted = {}
        rec = obj.abort_one(0, "prompt_overflow")
        check(live.closed == 1 and live._done, "a live session is closed exactly once and reads done")
        check(obj.aborted == {0: "prompt_overflow"}, f"the reason is recorded per env: {obj.aborted}")
        check(rec["pmcid"] == "PMC6013965" and rec["env"] == 0 and rec["reason"] == "prompt_overflow" and rec["global_step"] == 20,
              f"the returned identity carries pmcid/env/reason/global_step: {rec}")
        obj.abort_one(2)
        check(done.closed == 0 and obj.aborted.get(2) == "prompt_overflow", "an already-finished session is not closed again but still recorded")
        obj.abort_one(1)
        check(obj.aborted.get(1) == "prompt_overflow", "a None session (never booted) is tolerated")
    # manager passthrough: pure python, no fork base class needed
    spec = importlib.util.spec_from_file_location("sp_mgr", mgr_py)
    mgr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mgr)
    m = mgr.SpConsultEnvironmentManager.__new__(mgr.SpConsultEnvironmentManager)

    class _Env:
        def abort_one(self, i, reason="prompt_overflow"):
            return {"reason": reason, "env": i, "pmcid": "PMCX"}
    m.envs = _Env()
    check(m.abort_one(3) == {"reason": "prompt_overflow", "env": 3, "pmcid": "PMCX"}, "manager forwards abort_one to the env")
    m.envs = object()
    check(m.abort_one(3) == {}, "an env without abort_one yields {} (rows still de-activated by the loop)")


@section("T5 prompt-budget deny list + filtered pools")
def _t5():
    tool = GRPO / "tools" / "prompt_budget_deny.py"
    deny = GRPO / "data" / "prompt_overflow_deny_v1.jsonl"
    if not deny.exists():
        fails.append("data/prompt_overflow_deny_v1.jsonl missing (run tools/prompt_budget_deny.py --assets ... --write-deny)")
        return
    rows = [json.loads(ln) for ln in deny.read_text(encoding="utf-8").splitlines() if ln.strip()]
    want = {"PMC6013965", "PMC4026872", "PMC3863574", "PMC4119910", "PMC3965925",
            "PMC3171926", "PMC3420659", "PMC3747380", "PMC3583063", "PMC3655510"}
    check({r["pmcid"] for r in rows} == want, f"deny list is exactly the 10 cases: {sorted(r['pmcid'] for r in rows)}")
    check(max(r["top6_img_tokens"] for r in rows) == 21560 and all(r["top6_img_tokens"] > 12000 for r in rows),
          "PMC6013965 tops the list at 21,560 image tokens; every entry exceeds the 12,000 budget")
    pools = [GRPO / "data" / p for p in ("rl_train.jsonl", "tasks_train_v4.jsonl", "rl_val.jsonl", "rl_val_extended.jsonl",
                                          "tasks_val_v4.jsonl", "tasks_val_full256_v4.jsonl", "tasks_smoke_v4.jsonl")]
    pools = [p for p in pools if p.exists()]
    r = subprocess.run([sys.executable, str(tool), "--deny", str(deny), "--check", *map(str, pools)], capture_output=True, text=True)
    check(r.returncode == 0, f"--check on the shipped pools passes: rc={r.returncode} {r.stdout[-300:]}")
    bak = GRPO / "data" / "rl_train.jsonl.pre_prompt_deny.bak"
    if bak.exists():
        r2 = subprocess.run([sys.executable, str(tool), "--deny", str(deny), "--check", str(bak)], capture_output=True, text=True)
        check(r2.returncode == 1 and "PMC6013965" in r2.stdout, "--check on the pre-fix backup fails and names the case")
        n_bak = sum(1 for ln in bak.read_text(encoding="utf-8").splitlines() if ln.strip())
        n_now = sum(1 for ln in (GRPO / "data" / "rl_train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
        check(n_bak - n_now == 16, f"rl_train.jsonl lost exactly the 16 task-visit rows of the 10 cases: {n_bak} -> {n_now}")


for _fn in (_t1, _t2, _t3, _t4, _t5):
    print(f"== {_fn.title}")
    _fn()
if fails:
    print("FAILED:\n - " + "\n - ".join(fails))
    sys.exit(1)
print("prompt overflow abort + deny list: PASSED")
