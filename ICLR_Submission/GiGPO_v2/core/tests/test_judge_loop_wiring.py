"""Judge-in-the-loop wiring (docs/judge-in-the-loop-v1.plan.md §3.4): the
gym prices a live episode with the panel, non-dx episodes never call it,
the env package builds the panel from config, separates validation from
training feeds, halts only at reset(), and the exporter refuses a group
priced by two different scorers.

Script-style; every section runs, exit 1 if any failed.
Run: python tests/test_judge_loop_wiring.py
"""
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

LH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LH))
sys.path.insert(0, str(LH / "verl_integration"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import export_gigpo as gx                                    # noqa: E402
import live_panel as lp                                      # noqa: E402
import panel_judge as pj                                     # noqa: E402
import score_records as sr                                   # noqa: E402
import sp_consult as m                                       # noqa: E402
import sp_consult_gym as g                                   # noqa: E402

PROFILES = Path(__file__).resolve().parent / "data" / "scripted_profile.jsonl"
TMP = Path(tempfile.mkdtemp())
JUDGES = list(pj.PANEL)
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


def reply(level=None):
    m_ = [] if level is None else [{"level": level, "ground_truth": "a", "predicted": "b"}]
    return json.dumps({"gt_count": 1, "pred_count": 1, "matches": m_})


class Provider:
    def __init__(self, level="full"):
        self.level, self.calls = level, 0

    def __call__(self, judge, prompt):
        self.calls += 1
        return reply(self.level), {"input_tokens": 550, "output_tokens": 120}


def canned_check(a, b):
    return {"verdict": "NONE", "confidence": "high", "direction": None, "depth": None,
            "per_source": {"mondo": {"a": {"match": "label"}, "b": {"match": "label"}}}}


def make_panel(provider, tag, **kw):
    kw.setdefault("cache_path", TMP / f"{tag}_cache.jsonl")
    kw.setdefault("raw_out", TMP / f"{tag}_raw.jsonl")
    kw.setdefault("retry_backoff", 0.0)
    kw.setdefault("judges", JUDGES)
    return lp.LivePanel(_call=provider, _check=canned_check, **kw)


ROWS = {r["pmcid"]: r for r in m.load_profiles(PROFILES)}
ROW = ROWS["PMC1"]
R = "<reasoning>scripted</reasoning>\n"
OPEN = json.dumps({"answer": "The cough started weeks ago.", "used_fact_ids": [],
                   "unknown_topics": []})


class Scripted:
    def __init__(self, outputs):
        self.outputs, self.model = list(outputs), "scripted"

    def complete(self, messages, pmcid, phase, step=None):
        return self.outputs.pop(0)


def run_session(actions, score_fn, tag):
    kw = {"max_asks": 10, "max_workup_turns": 20, "max_searches": 3, "search_enabled": False}
    cfg = g.kwargs_to_config(kw, profiles=PROFILES, out=TMP / tag)
    sess = g.SpConsultSession(cfg, ROW, Scripted([OPEN]), score_fn=score_fn,
                              rewards={"coverage_floor": 0.10}, model_name="scripted", task_kind="answer")
    sess.reset()
    steps, done = [], False
    for act in actions:
        assert not done
        _, r, done, info = sess.step(act)
        steps.append((r, info))
    assert done
    return steps[-1][1]


DX = [R + "<action>begin_workup</action>",
      R + "<action>order_tests: Laboratory/Clinical Chemistry</action>",
      R + "<action>final_diagnosis: Invasive aspergillosis</action>"]
DEFER = [R + "<action>begin_workup</action>",
         R + "<action>order_tests: Laboratory/Clinical Chemistry</action>",
         R + "<action>abstention: out_of_knowledge — the labs do not separate "
             "the candidate rare diagnoses</action>"]


@section("W1 gym: a dx episode is priced by the panel and the record says so")
def _w1():
    prov = Provider("full")
    panel = make_panel(prov, "w1")
    info = run_session(DX, g.panel_score_fn(panel), "w1")
    rec, mt = info["record"], info["record"]["metrics"]
    assert prov.calls == 3, prov.calls
    assert mt["outcome_reward"] == 1.0 and mt["dx_score"] == 1.0
    assert mt["dx_scorer"] == lp.DX_SCORER_PANEL and mt["dx_source"] == "panel"
    assert mt["fused_t_reward"] == 1.0 and mt["panel"]["n_judges"] == 3
    assert "injection_flags" in mt and "judge_latency_ms" in mt
    cov = gx.evidence_coverage(rec)
    assert abs(info["terminal_reward"] - (0.10 + 0.90 * cov)) < 1e-9, (info["terminal_reward"], cov)
    slim = info["slim"]
    assert slim["dx_score"] == 1.0 and slim["dx_scorer"] == lp.DX_SCORER_PANEL \
        and slim["dx_source"] == "panel" and slim["n_judges"] == 3


@section("W2 gym: a defer never reaches the panel")
def _w2():
    prov = Provider("full")
    info = run_session(DEFER, g.panel_score_fn(make_panel(prov, "w2")), "w2")
    assert prov.calls == 0, prov.calls
    mt = info["record"]["metrics"]
    assert mt["outcome_reward"] == 0.0 and mt.get("dx_scorer") is None
    assert info["outcome_kind"].startswith("defer")


@section("W3 gym: score_fn_for selects strict / ontology / panel")
def _w3():
    assert g.score_fn_for("strict") is g.lexical_outcome_reward
    onto = g.score_fn_for("ontology")
    rec = {"final": {"kind": "final_diagnosis", "diagnosis": "Anderson-Fabry disease",
                     "source": "model"},
           "metrics": {"outcome": "final_diagnosis", "final_answer": "Anderson-Fabry disease"},
           "budgets": {"prompt_contract": 3}, "turns": []}
    assert onto(rec, "Fabry disease") == 1.0 and rec["metrics"]["dx_scorer"] == sr.DX_SCORER_ONTOLOGY
    synth = {"final": {"kind": "final_diagnosis", "diagnosis": "Fabry disease",
                       "source": "synthesized"},
             "metrics": {"outcome": "final_diagnosis", "final_answer": "Fabry disease"},
             "budgets": {"prompt_contract": 3}, "turns": []}
    assert onto(synth, "Fabry disease") == 0.0, "a synthesized terminal is a format failure"
    try:
        g.score_fn_for("panel")
        raise AssertionError("panel mode needs a LivePanel")
    except ValueError:
        pass


@section("W4 envs: panel from config, validation feeds separated, halt at reset only")
def _w4():
    from env_package.sp_consult.envs import SpConsultMultiThreadEnv
    prov = Provider("full")
    base = dict(profiles=str(PROFILES), out_dir=str(TMP / "env" / "ep"), donor_min_per_category=0,
                records_out=str(TMP / "env" / "slim.jsonl"),
                patient_model="gpt-4.1-mini", coverage_floor=0.10, judge="panel",
                judge_cache=str(TMP / "env" / "panel_cache.jsonl"),
                judge_raw_out=str(TMP / "env" / "panel_raw.jsonl"),
                judge_concurrency=4,
                panel_factory=lambda **kw: make_panel(prov, "w4", **kw))
    env = SpConsultMultiThreadEnv(seed=1, env_num=1, group_n=1, is_train=True,
                                  env_config=SimpleNamespace(**base))
    try:
        assert isinstance(env.panel, lp.LivePanel) and env.judge_mode == "panel"
        env.panel.halt_reason = "flag share: test"
        try:
            env.reset([{"pmcid": ROW["pmcid"], "task_kind": "answer", "max_asks": 4,
                        "max_workup_turns": 6, "max_searches": 0, "search_enabled": False}])
            raise AssertionError("reset must refuse to boot after a halt request")
        except lp.PanelHalt:
            pass
    finally:
        env.close()
    val = SpConsultMultiThreadEnv(seed=1, env_num=1, group_n=1, is_train=False,
                                  env_config=SimpleNamespace(**base))
    try:
        assert val.records_out.name == "slim_val.jsonl", val.records_out
        assert val.panel.cache_path.name == "panel_cache_val.jsonl", val.panel.cache_path
        assert not val.ingest_records, "validation never feeds the mastery sampler"
    finally:
        val.close()
    onto = SpConsultMultiThreadEnv(seed=1, env_num=1, group_n=1, is_train=True,
                                   env_config=SimpleNamespace(**{**base, "judge": "ontology"}))
    try:
        assert onto.panel is None and onto.judge_mode == "ontology"
    finally:
        onto.close()


@section("W5 export: a group priced by two scorers is refused")
def _w5():
    def rec(i, scorer):
        return {"meta": {"pmcid": "PMC1", "rollout_idx": i},
                "budgets": {"corrupt_seed": "0"}, "opening": {"answer": "same"},
                "metrics": {"dx_scorer": scorer}}
    gx.assert_uniform_scorers([rec(0, "panel_live_v1"), rec(1, "panel_live_v1")])
    gx.assert_uniform_scorers([rec(0, None), rec(1, None)])       # legacy records
    try:
        gx.assert_uniform_scorers([rec(0, "panel_live_v1"), rec(1, "ontology_fallback_v2")])
        raise AssertionError("mixed scorers inside one group must be refused")
    except ValueError as e:
        assert "dx_scorer" in str(e)
    gx.assert_uniform_scorers([rec(0, "panel_live_v1"), rec(1, "ontology_fallback_v2")],
                              allow_mixed=True)


@section("W6 envs + launcher: the judge set is configurable, default gpt-4.1-mini alone")
def _w6():
    from env_package.sp_consult.envs import SpConsultMultiThreadEnv
    seen = {}

    def factory(**kw):
        seen.update(kw)
        return make_panel(Provider("full"), "w6", **kw)

    base = dict(profiles=str(PROFILES), out_dir=str(TMP / "env6" / "ep"), donor_min_per_category=0,
                records_out=str(TMP / "env6" / "slim.jsonl"),
                patient_model="gpt-4.1-mini", coverage_floor=0.10, judge="panel",
                panel_factory=factory)
    env = SpConsultMultiThreadEnv(seed=1, env_num=1, group_n=1, is_train=True,
                                  env_config=SimpleNamespace(**base))
    try:
        # 2026-09-11 (Amber): the online default is the model the TEST-SET EVAL runs, so the reward
        # and the reported number are one scorer (live_panel.DEFAULT_JUDGES)
        assert seen["judges"] == ["gpt-4.1-mini"], seen.get("judges")
    finally:
        env.close()
    env = SpConsultMultiThreadEnv(seed=1, env_num=1, group_n=1, is_train=True,
                                  env_config=SimpleNamespace(**{**base, "judges": "gpt-4.1-mini, medgemma-27b"}))
    try:
        assert seen["judges"] == ["gpt-4.1-mini", "medgemma-27b"], seen.get("judges")
    finally:
        env.close()
    # packaged layout: the launcher is GRPO/launch/run_rl.sh
    text = (LH.parent / "launch" / "run_rl.sh").read_text(encoding="utf-8")
    assert 'JUDGES="${JUDGES:-gpt-4.1-mini}"' in text
    assert '+env.sp_consult.judges="$JUDGES"' in text
    assert "medgemma" in text.lower() and "ANTHROPIC_API_KEY" in text


if FAILED:
    print("FAILED:", FAILED)
    sys.exit(1)
print("test_judge_loop_wiring: all sections passed")
