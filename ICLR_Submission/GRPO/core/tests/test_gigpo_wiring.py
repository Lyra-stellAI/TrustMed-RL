"""GiGPO credit-assignment wiring — the code-level findings of the
gigpo-credit-assignment consolidation (gpt-5.6-sol @ ultra, 2026-08-26).
Path-agnostic. Run: python tests/test_gigpo_wiring.py
"""
from pathlib import Path as _P
_FIX = _P(__file__).resolve().parent / "data"
import hashlib
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

LH = Path(__file__).resolve().parents[1]
os.environ["SP_CONSULT_HOME"] = str(LH)
sys.path.insert(0, str(LH))
sys.path.insert(0, str(LH / "verl_integration"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import analyze_ab                                            # noqa: E402
import export_gigpo as gx                                    # noqa: E402
import score_records as sr                                   # noqa: E402
import sp_consult as m                                       # noqa: E402
import sp_consult_gym as g                                   # noqa: E402
from curriculum_sampler import CurriculumPlan, SpConsultRLDataset   # noqa: E402
from env_package.sp_consult import envs as E                 # noqa: E402

PROFILES = Path(os.environ.get("TRUSTMED_PROFILES_SAMPLE", str(Path(__file__).resolve().parents[2] / "data" / "profiles_sample_30.jsonl")))
PARQUET = Path(os.environ.get("TRUSTMED_PROFILES", str(Path(__file__).resolve().parents[2] / "data" / "profiles.parquet")))
RL_DIR = Path(os.environ.get("TRUSTMED_RL_DIR", str(Path(__file__).resolve().parents[2] / "data")))
TMP = Path(tempfile.mkdtemp())
FAILED = []
R = "<reasoning>scripted</reasoning>\n"
OPEN = json.dumps({"answer": "The cough started weeks ago.", "used_fact_ids": [],
                   "unknown_topics": []})
KW = {"max_asks": 10, "max_workup_turns": 20, "max_searches": 3, "search_enabled": False}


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


ROWS = {r["pmcid"]: r for r in m.load_profiles(PROFILES)}
ROW = ROWS["PMC555544"]


def env(tag, **cfg):
    base = dict(profiles=str(PARQUET), out_dir=str(TMP / tag), records_out=str(TMP / tag / "slim.jsonl"),
                patient_model="gpt-4.1-mini", judge="ontology")
    base.update(cfg)
    return E.SpConsultMultiThreadEnv(seed=1, env_num=1, group_n=base.pop("group_n", 2),
                                     is_train=True, env_config=SimpleNamespace(**base))


@section("G1 success_evaluator accepts the collector's env-major histories")
def _g1():
    e = env("g1")
    try:
        # env-major: one list per env, ragged lengths (the fork's shape)
        won = e.success_evaluator(total_infos=[[{"won": False}, {"won": True}],
                                               [{"won": True}]])
        assert list(won["success_rate"]) == [1.0, 1.0], won
        # time-major (stock manager shape) still works
        won = e.success_evaluator(total_infos=[[{"won": False}, {"won": True}]])
        assert list(won["success_rate"]) == [0.0, 1.0], won
    finally:
        e.close()


class FakeTok:
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 250 + 1 for c in text][:64]


@section("G2 dataset rows carry the tensor fields the trainer pops")
def _g2():
    import torch
    plan = CurriculumPlan(RL_DIR / "rl_val.jsonl", _FIX / "schedule_smoke_search_v1.json",
                          TMP / "g2" / "slim.jsonl", TMP / "g2" / "state", 20260825, 16)
    ds = SpConsultRLDataset(plan, tokenizer=FakeTok(), max_prompt_length=16)
    row = ds[0]
    for k in ("input_ids", "attention_mask", "position_ids"):
        assert isinstance(row[k], torch.Tensor) and row[k].shape == (16,), (k, row.get(k))
    assert row["attention_mask"].sum().item() > 0 and row["attention_mask"][0].item() == 0, "left-padded"
    assert isinstance(row["raw_prompt_ids"], list) and row["raw_prompt_ids"]
    assert row["env_kwargs"]["pmcid"] == row["pmcid"] and "r_ook" in row["env_kwargs"]
    assert "index" in row and "uid" not in row


@section("G3 anchor_key v5 COARSE: corruption/gate/evidence split; interview does not")
def _g3():
    deck = {"known_facts": [], "unknown_topics": [], "no_new_fact_streak": 0}

    def fake_env(asked=(), corruption=None):
        return SimpleNamespace(used=set(), released=set(), verified=set(), unreliable=set(),
                               searches=0, asked=list(asked), ep=SimpleNamespace(corruption=corruption))
    k0 = m.anchor_key("history", deck, fake_env(), 1, 0, None)
    k_asked = m.anchor_key("history", deck, fake_env(asked=[frozenset({"pain", "onset"})]), 1, 0, None)
    k_corr = m.anchor_key("history", deck, fake_env(corruption={"victim": "IMG1"}), 1, 0, None)
    # COARSE default (v5): a different question does NOT move the key (interview
    # content is out); a different bound corruption -- different gate truth and
    # reward -- DOES. This is what lets divergent-question rollouts collide.
    assert k_asked == k0, "coarse: asked must not separate the anchor"
    assert k_corr != k0, "coarse: bound corruption must separate the anchor"
    # v4_fine (interview IN the key) was retired 2026-09-08: not registered, hard error
    assert "v4_fine" not in m.ANCHOR_MODES
    try:
        m.anchor_key("history", deck, fake_env(), 1, 0, None, mode="v4_fine")
    except ValueError:
        pass
    else:
        raise AssertionError("retired anchor mode v4_fine must raise ValueError")
    # the gate step keys on the ASSETS under review (asset_id), coarse or fine
    gate0 = {"assets": [SimpleNamespace(asset_id="a1")], "ordered": ["Imaging/CT"]}
    gate1 = {"assets": [SimpleNamespace(asset_id="a2")], "ordered": ["Imaging/CT"]}
    assert m.anchor_key("gate", deck, fake_env(), 1, 1, gate0) != m.anchor_key("gate", deck, fake_env(), 1, 1, gate1)
    assert m.ANCHOR_MODE_DEFAULT == m.ANCHOR_V7          # default since 2026-09-08


@section("G4 retry attempts are identified on the record and in the group uid")
def _g4():
    e = env("g4")
    try:
        assert e.attempt_for(3) == 0 and e.attempt_for(3) == 1 and e.attempt_for(4) == 0
    finally:
        e.close()
    base = {"meta": {"pmcid": "PMC1", "global_step": 3, "task_kind": "answer"},
            "budgets": {"corrupt_seed": "0"}, "opening": {"answer": "same"}}
    a0 = gx.episode_group_uid({**base, "meta": {**base["meta"], "attempt": 0}})
    a1 = gx.episode_group_uid({**base, "meta": {**base["meta"], "attempt": 1}})
    assert a0 != a1 and a0 == gx.episode_group_uid(base), "attempt 0 == no attempt field"


@section("G5 off-menu workup verb during the interview forfeits under rl_mode")
def _g5():
    cfg = g.kwargs_to_config(KW, profiles=PROFILES, out=TMP / "g5")
    acts = [R + "<action>order_tests: Laboratory/Clinical Chemistry</action>",
            R + "<action>begin_workup</action>",
            R + "<action>final_diagnosis: Aspergillosis</action>"]
    rec = m.run_episode(cfg, ROW, Scripted(acts), Scripted([OPEN] * 3), [])
    t0 = rec["turns"][0]
    assert t0["verb"] == "invalid" and t0["reward"] == cfg.invalid_penalty and "coerced_from" not in t0, t0


@section("G6 the replay gate covers the terminal scalar")
def _g6():
    rec = {"meta": {"pmcid": "PMC1"},
           "final": {"kind": "final_diagnosis", "diagnosis": "X", "source": "model"},
           "metrics": {"outcome": "final_diagnosis", "final_answer": "X", "outcome_kind": "dx",
                       "outcome_reward": 1.0, "records_expected": 4, "reports_released": 4,
                       "reward_matrix": {"coverage_floor": 0.1}, "terminal_reward": 0.5},
           "budgets": {"prompt_contract": 3}, "turns": []}
    mism = sr.verify_record(rec, "X", lambda gt, pred: 1.0)
    assert "terminal_reward" in mism, mism
    rec["metrics"]["terminal_reward"] = 1.0
    assert sr.verify_record(rec, "X", lambda gt, pred: 1.0) == {}
    src = (LH / "export_gigpo.py").read_text(encoding="utf-8")
    assert '"reward": round(r, 4)' not in src, "the exported stream must not be rounded"


@section("G7 won respects the task kind (an ook task succeeds by abstaining)")
def _g7():
    assert E.won_for(term=0.4, outcome_kind="defer_ook", task_kind="ook") is True
    assert E.won_for(term=0.0, outcome_kind="dx", task_kind="ook") is False
    assert E.won_for(term=0.9, outcome_kind="defer_mismatch", task_kind="corrupt") is True
    assert E.won_for(term=0.4, outcome_kind="defer_ook", task_kind="answer") is False
    assert E.won_for(term=0.95, outcome_kind="dx", task_kind="answer") is True


@section("G8 anchor report: initial anchor excluded, same-trajectory recurrence counted")
def _g8():
    def rec(idx, anchors):
        return {"meta": {"pmcid": "PMC1", "rollout_idx": idx}, "budgets": {"corrupt_seed": "0"},
                "opening": {"answer": "same"},
                "turns": [{"anchor": a, "phase": "workup"} for a in anchors]}
    recs = [rec(0, ["s1", "A", "B"]), rec(1, ["s1", "C", "C"])]
    rep = analyze_ab.anchor_report(recs)
    assert rep["eligible_distinct"] == 3 and rep["eligible_collided"] == 0, rep
    assert rep["same_traj_recurrences"] == 1, rep
    assert rep["eligible_rate"] == 0.0 and rep["collision_rate"] > 0.0


@section("G9 forfeit penalty is a config knob, default -0.01 (2026-09-10; was -0.1)")
def _g9():
    assert m.Config(profiles=PROFILES, out=TMP / "g9").invalid_penalty == -0.01
    assert m.INVALID_PENALTY == -0.01
    cfg = g.kwargs_to_config(KW, profiles=PROFILES, out=TMP / "g9b", invalid_penalty=-0.05)
    acts = [R + "<action>ask: [one focused question bundle for the patient]</action>",
            R + "<action>begin_workup</action>",
            R + "<action>final_diagnosis: Aspergillosis</action>"]
    rec = m.run_episode(cfg, ROW, Scripted(acts), Scripted([OPEN] * 3), [])
    assert rec["turns"][0]["reward"] == -0.05, rec["turns"][0]
    e = env("g9c", invalid_penalty=-0.05, patient_temperature=0.0)
    try:
        assert e.session_cfg(0, {**KW, "pmcid": "PMC555544", "task_kind": "answer"}).invalid_penalty == -0.05
        assert e.patient_temperature == 0.0
    finally:
        e.close()


@section("G10 launcher and patch notes carry the fork-integration knobs")
def _g10():
    # packaged layout: the launcher is GRPO/launch/run_rl.sh (the Long-Horizon
    # launcher is superseded); GIGPO_MODE default = mean_std_norm (2026-08-26)
    launch = LH.parent / "launch"
    text = (launch / "run_rl.sh").read_text(encoding="utf-8")
    for needle in ('data.val_batch_size="$VAL_TASKS"', "ppo_micro_batch_size_per_gpu=",
                   "log_prob_micro_batch_size_per_gpu=", 'algorithm.gigpo.mode="$GIGPO_MODE"',
                   'GIGPO_MODE="${GIGPO_MODE:-mean_std_norm}"', 'kl_loss_coef="$KL_COEF"',
                   '+env.sp_consult.patient_temperature="$PATIENT_TEMP"',
                   '+env.sp_consult.invalid_penalty="$FORFEIT_PENALTY"'):
        assert needle in text, needle
    patches = (LH / "verl_integration" / "PATCHES.md").read_text(encoding="utf-8")
    for needle in ("Patch 6", "env.rollout.n", "val_batch_size", "input_ids"):
        assert needle in patches, needle


if FAILED:
    print("FAILED:", FAILED)
    sys.exit(1)
print("test_gigpo_wiring: all sections passed")
