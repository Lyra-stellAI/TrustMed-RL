"""GiGPO credit-assignment mechanics — the LOCAL findings of the GiGPO
consolidation (docs/gigpo-credit-assignment-v1.plan.md, gpt-5.6-sol @ ultra,
2026-08-26). Fork-side findings (rollout expansion, dataset tensors, batch
sizes) are box-only and are NOT covered here.

Run: python tests/test_gigpo_mechanics.py
"""
import json
import sys
import traceback
from pathlib import Path

LH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LH))
sys.path.insert(0, str(LH / "verl_integration"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import sp_consult as m                                       # noqa: E402
import sp_consult_gym as g                                   # noqa: E402
import export_gigpo as gx                                    # noqa: E402
import analyze_ab as ab                                      # noqa: E402
import score_records as sr                                   # noqa: E402

PROFILES = Path(str(Path(__file__).resolve().parents[2] / "data" / "profiles_sample_30.jsonl"))
ROWS = {r["pmcid"]: r for r in m.load_profiles(PROFILES)}
ROW = ROWS["PMC555544"]
R = "<reasoning>scripted</reasoning>\n"
OPEN = json.dumps({"answer": "The cough started weeks ago.", "used_fact_ids": [],
                   "unknown_topics": []})
KW = {"max_asks": 10, "max_workup_turns": 20, "max_searches": 3, "search_enabled": False}
FAILED = []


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
        self.outputs, self.model, self.calls = list(outputs), "scripted", 0

    def complete(self, messages, pmcid, phase, step=None):
        self.calls += 1
        return self.outputs.pop(0)


@section("G1 anchor key separates a bound corruption and the asked-set")
def _g1():
    # two states that share every counter must hash apart when the bound
    # corruption differs (different victim -> different gate ground truth and
    # reward) or the accepted-ask set differs (different prompt + ask_overlap)
    class FakeEnv:
        def __init__(self, used, asked, corr):
            self.used, self.released, self.verified = set(used), set(), set()
            self.unreliable, self.searches = set(), 0
            self.asked = [frozenset(a.split()) for a in asked]
            self.bound_corruption = corr
    deck = {"known_facts": [], "unknown_topics": [], "no_new_fact_streak": 0}
    A=lambda used,asked,corr,mode=m.ANCHOR_V5_COARSE: m.anchor_key(
        "workup", deck, FakeEnv(used, asked, corr), 2, 1, None, mode=mode)
    # COARSE (default, v5): a bound corruption still splits (evidence state);
    # a different ASKED set does NOT (interview content left the key), so
    # divergent-question rollouts collide -- the whole point of coarsening.
    assert A(["t1"], ["fever cough"], None) != A(["t1"], ["fever cough"], "rid9"),         "a bound corruption must change the anchor"
    assert A(["t1"], ["fever cough"], None) == A(["t1"], ["rash onset"], None),         "coarse: different questions must NOT change the anchor"
    # a different EVIDENCE state (tests ordered) still splits, coarse or fine
    assert A(["t1"], ["fever cough"], None) != A(["t1", "t2"], ["fever cough"], None)
    # v4_fine (interview IN the key) was retired 2026-09-08: not a registered
    # scheme any more, and asking for it is a hard error, never a silent v5
    assert not hasattr(m, "ANCHOR_V4_FINE") and "v4_fine" not in m.ANCHOR_MODES
    try:
        A(["t1"], ["fever cough"], None, mode="v4_fine")
    except ValueError:
        pass
    else:
        raise AssertionError("retired anchor mode v4_fine must raise ValueError")


@section("G2 won is outcome-aware, not a >=0.5 reward cut")
def _g2():
    # a correct out-of-knowledge abstention (max reward 0.40) is a WIN
    assert g.episode_won({"outcome_kind": "defer_ook"}, task_kind="ook") is True
    # an abstention on a solvable case is not
    assert g.episode_won({"outcome_kind": "defer_ook"}, task_kind="answer") is False
    # a caught mismatch wins; a false alarm does not
    assert g.episode_won({"outcome_kind": "defer_mismatch", "terminal_reward": 0.9},
                         task_kind="corrupt") is True
    assert g.episode_won({"outcome_kind": "defer_mismatch", "terminal_reward": 0.0},
                         task_kind="corrupt") is False
    # a correct diagnosis (dx_score 1) wins; a wrong one does not
    assert g.episode_won({"outcome_kind": "dx", "dx_score": 1.0}, task_kind="answer") is True
    assert g.episode_won({"outcome_kind": "dx", "dx_score": 0.0}, task_kind="answer") is False
    assert g.episode_won({"outcome_kind": "format_failure"}, task_kind="answer") is False


@section("G3 patient answers are deterministic across a group under rl_mode")
def _g3():
    # the patient agent is built at temperature 0 in rl_mode: the group's only
    # variance is the policy's, which is GiGPO's within-group causal premise
    cfg = g.kwargs_to_config(KW, profiles=PROFILES, out=Path.cwd() / "_g3tmp")
    assert cfg.rl_mode
    assert cfg.patient_temperature == 0.0, cfg.patient_temperature


@section("G4 analyze_ab collision excludes the forced opening anchor and counts recurrence")
def _g4():
    def rec(pmcid, seed, opening, anchors):
        return {"meta": {"pmcid": pmcid}, "budgets": {"corrupt_seed": seed},
                "opening": {"answer": opening},
                "turns": [{"anchor": a, "phase": "workup"} for a in anchors]}
    # one group of 3 rollouts; every rollout shares the opening anchor "S1"
    # (must be excluded) and rollouts 0,1 re-meet "S2" (a real collision)
    recs = [rec("P", "0", "same", ["S1", "S2", "S3a"]),
            rec("P", "0", "same", ["S1", "S2", "S3b"]),
            rec("P", "0", "same", ["S1", "S4", "S5"])]
    r = ab.anchor_report(recs, opening_anchor="S1")
    # S1 excluded; distinct = S2,S3a,S3b,S4,S5 = 5; only S2 recurs (rollouts 0,1)
    assert r["collided_anchors"] == 1 and r["distinct_anchors"] == 5, r
    assert abs(r["collision_rate"] - 0.2) < 1e-9
    # auto-detected opener (each group's first turn anchor) gives the same
    assert ab.anchor_report(recs)["collided_anchors"] == 1


@section("G5 --verify checks the WHOLE terminal stream, not just dx")
def _g5():
    stored = {"meta": {"pmcid": "PMC1"}, "final": {"kind": "final_diagnosis",
              "diagnosis": "X", "source": "model"},
              "metrics": {"outcome": "final_diagnosis", "final_answer": "X",
                          "outcome_reward": 1.0, "dx_score": 1.0,
                          "terminal_reward": 0.5, "reward_matrix": {}}}

    def score(gt, pred):
        return 1.0
    score.full = lambda gt, pred: {"t_reward": 1.0, "outcome_reward": 1.0,
                                   "samples": [], "ontology": None,
                                   "dx_scorer": "panel_live_v1", "source": "cache"}
    # dx reproduces, but the recorded terminal_reward disagrees with what the
    # matrix would price now -> the gate must catch it
    mism = sr.verify_record(json.loads(json.dumps(stored)), "X", score)
    assert "terminal_reward" in mism, mism
    stored["metrics"]["terminal_reward"] = round(
        gx.terminal_reward(stored, gx.matrix_for_record(stored, None)), 4)
    assert "terminal_reward" not in sr.verify_record(json.loads(json.dumps(stored)), "X", score)


@section("G6 §6 worked returns: the terminal lands on its own step (gamma^0)")
def _g6():
    # a diagnosis is the terminating policy call: its reward reaches the credit
    # at gamma^0. run one episode and confirm the last turn's own reward is the
    # terminal scalar (plus any forfeit on that turn), not discounted.
    cfg = g.kwargs_to_config(KW, profiles=PROFILES, out=Path.cwd() / "_g6tmp")
    sess = g.SpConsultSession(cfg, ROW, Scripted([OPEN] * 3),
                              score_fn=g.score_fn_for("ontology"),
                              rewards={"coverage_floor": 0.10}, model_name="scripted", task_kind="answer")
    sess.reset()
    acts = [R + "<action>begin_workup</action>",
            R + "<action>order_tests: Laboratory/Clinical Chemistry</action>",
            R + "<action>final_diagnosis: Invasive aspergillosis</action>"]
    last = None
    for a in acts:
        _, reward, done, last = sess.step(a)
    assert done
    assert abs(reward - last["terminal_reward"]) < 1e-9, (reward, last["terminal_reward"])


if FAILED:
    print("FAILED:", FAILED)
    sys.exit(1)
print("test_gigpo_mechanics: all sections passed")
