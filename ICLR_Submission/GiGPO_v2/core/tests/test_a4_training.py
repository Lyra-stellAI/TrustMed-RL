"""CPU integration of the released case reader, RL policy queue, A4 and reward v6."""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

CORE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CORE))
import a4_case_environment
import export_gigpo as gx
import sp_consult
import sp_consult_gym as gym

if os.environ.get("A4_SOURCE"):
    SOURCE = Path(os.environ["A4_SOURCE"])
else:
    from subprocess import check_output
    SOURCE = Path(check_output([sys.executable, str(CORE.parent / "tools/materialize_parquet.py"),
                                str(CORE.parents[2] / "data/rl")], text=True).strip())
DATA = SOURCE / "a4_training"
HOME = DATA / "runtime"


def patient_row(filename, case_id):
    with (DATA / filename).open(encoding="utf-8") as stream:
        return next(r for line in stream if (r := json.loads(line))["case_id"] == case_id)


@pytest.fixture(scope="module")
def runtime():
    if not (DATA / "catalog.json").exists():
        pytest.skip("A4 integration requires the prepared six-stage training pack")
    return a4_case_environment.load(HOME, DATA / "catalog.json")


def config(tmpdir, turns=12):
    return gym.kwargs_to_config(dict(max_asks=4, max_workup_turns=turns, max_searches=0),
                                profiles=DATA / "profiles.jsonl", out=tmpdir, integrity_check=False,
                                anchor_mode="v8_nocheck", local_penalty=True,
                                images_dir=SOURCE / "media", panel_assets=SOURCE / "sources/panel_assets.parquet",
                                panel_assets_dir=SOURCE / "media", panel_policy="crops_only")


def action(body):
    return f"<reasoning>Consider the history and available findings.</reasoning>\n<action>{body}</action>"


class Patient:
    model = "scripted"

    def complete(self, *args, **kwargs):
        return json.dumps(dict(answer="I feel unwell.", used_fact_ids=[], unknown_topics=[]))


def session(runtime, tmpdir, turns=12):
    case = "PMC1242259"
    row, rubric = patient_row("profiles.jsonl", case), patient_row("key_evidence.jsonl", case)
    board = dict(gx.REWARDS_NO_CHECK, coverage_mode="key_evidence", key_evidence_version=6)
    return gym.SpConsultSession(config(tmpdir, turns), row, Patient(), rewards=board, task_kind="answer",
                                required_test_rubric=rubric, episode_runner=runtime.run_episode)


def text(request):
    content = request["messages"][0]["content"]
    return content if isinstance(content, str) else "".join(p["text"] for p in content if p["type"] == "text")


def test_every_menu_item_executes_as_listed(runtime, tmp_path):
    core = runtime.core
    cfg = config(tmp_path)
    env = core.Env(cfg, core.parse_profile(patient_row("profiles.jsonl", "PMC1242259"), cfg))
    assert set(core.test_pairs()) == set(runtime.harness.CHOOSER.tests)
    assert set(core.PE_MENU_MAP) == set(runtime.harness.CHOOSER.exams)
    assert (len(core.test_pairs()), len(core.PE_MENU_MAP)) == (82, 21)
    # Fingerprints recorded in testset_1519_sol_a4/shards/s0/launcher.json.
    prompt_hash = "69a8e5589d480150deadd52799f1be9995b9ac72333c4032a64742d9af9748c4"
    assert runtime.harness.PROMPT_SHA == runtime.harness.PROMPT_LATER_SHA == prompt_hash
    assert runtime.harness.CHOOSER.sha256 == "1ae4d3729b55036861e671a61143980c5d0ce90992689711d9174612777ba221"
    assert sp_consult.Env is not core.Env
    for verb, names in (("order_tests", core.test_pairs()), ("physical_examination", core.PE_MENU_MAP)):
        for name in names:
            parsed = core.parse_doctor_ex(action(f"{verb}: [{name}]"), 3, 2)
            assert (parsed.error, parsed.payload, parsed.dropped) == (None, [name], ())
            assert env.validate(verb, parsed.payload, "workup", 2, False) is None


def test_real_selector_and_rl_budget(runtime, tmp_path):
    sess = session(runtime, tmp_path, turns=2)
    try:
        request, _ = sess.reset()
        assert request["phase"] == "history" and "<action>order_tests:" not in text(request)
        request, *_ = sess.step(action("begin_workup"))
        assert "Imaging/Computed tomography" in text(request)
        request, *_ = sess.step(action("order_tests: Imaging/Computed tomography"))
        request, *_ = sess.step(action("physical_examination: abdomen"))
        assert request["phase"] == "conclude"
        _, _, done, info = sess.step(action("final_diagnosis: Angiosarcoma"))
        assert done
        rec = info["record"]
        assert rec["budgets"]["decision_sha256"] == runtime.harness.CHOOSER.sha256
        for turn in rec["turns"][1:3]:
            assert turn["order_entry"]["error"] is None
            assert turn["verb"] in {"order_tests", "physical_examination"}
    finally:
        sess.close()


def test_adaptive_credit_and_replay(runtime, monkeypatch, tmp_path):
    # Force one specific trajectory: empty lab and exam, then an order with results.
    # The separate test above exercises the unmodified checkpoint on both verbs.
    choice = dict(tests=[], exams=[], scores={}, top={}, n_history=0, n_workup=0, seconds=0.0)
    monkeypatch.setattr(runtime.harness.CHOOSER, "choose", lambda *args, **kwargs: choice)
    order = "order_tests: Pathology/Immunohistochemistry"
    cfg = config(tmp_path)
    profile = runtime.core.parse_profile(patient_row("profiles.jsonl", "PMC1242259"), cfg)
    chart = runtime.core.Env(cfg, profile)
    first_report = min(chart.timeline.available[rid] for group in profile.steps["test:pathology/immunohistochemistry"]
                       for rid in group if rid in chart.timeline.available)
    assert first_report > 0
    bodies = ["begin_workup", "order_tests: Imaging/Ultrasonography", "physical_examination: skin", order,
              *(["reassess: Abdominal mass of uncertain cause"] * first_report), order, "consult_specialist: pathology",
              "consult_specialist",
              "final_diagnosis: Angiosarcoma | alternative", "final_diagnosis: Angiosarcoma"]
    sess = session(runtime, tmp_path, turns=len(bodies) + 2)
    try:
        request, _ = sess.reset()
        prompts, infos = [], []
        for body in bodies:
            prompts.append(text(request))
            request, _, done, info = sess.step(action(body))
            infos.append(info)
        assert done
        rec = infos[-1]["record"]
        strict = runtime.harness.strict_text()
        assert rec["turns"][3]["timeline"]["returned"] == []
        assert rec["turns"][-5]["timeline"]["returned"]
        assert rec["turns"][-4]["timeline"]["written_events"] == ["PATH-06"]
        assert strict in prompts[3] and strict not in prompts[-3]
        assert rec["metrics"]["strict_prompts"] == sum(strict in p for p in prompts)
        assert rec["turns"][-3]["reward"] == pytest.approx(-0.01)
        assert rec["turns"][-2]["reward"] == 0
        m = rec["metrics"]["key_evidence"]
        assert m["defining_available"] and m["major_available"]
        assert m["defining_observed"] + m["major_observed"] > 0
        fraction = .75*m["defining_observed"]/m["defining_available"] + .25*(m["major_observed"]/m["major_available"])**.5
        assert infos[-1]["terminal_reward"] == pytest.approx(.9 + .1*fraction)
        steps = gx.export_steps(rec, sess.row, sess.cfg, {})
        old = dict(rec, budgets={k: v for k, v in rec["budgets"].items() if k != "case_environment"})
        assert gx.episode_group_uid(old) != gx.episode_group_uid(rec)
        assert [step["prompt"] for step in steps] == prompts
        assert [step["action"] for step in steps] == list(map(action, bodies))
        assert steps[-1]["reward"] == pytest.approx(infos[-1]["terminal_reward"])
    finally:
        sess.close()


def test_collector_records_the_sampled_action_and_attached_image(runtime, monkeypatch, tmp_path):
    sys.path.insert(0, str(CORE / "verl_integration"))
    from env_package.sp_consult.envs import SpConsultMultiThreadEnv

    monkeypatch.setenv("INTEGRITY_CHECK", "0")
    selected = dict(tests=["Imaging/Computed tomography"], exams=[], scores={}, top={},
                    n_history=0, n_workup=0, seconds=0.0)
    monkeypatch.setattr(runtime.harness.CHOOSER, "choose", lambda *args, **kwargs: selected)
    ec = SimpleNamespace(case_environment="testset_a4", a4_home=HOME, a4_catalog=DATA / "catalog.json",
                         profiles=DATA / "profiles.jsonl", out_dir=tmp_path, records_out=tmp_path / "slim.jsonl",
                         patient_model="scripted", required_test_rubrics=DATA / "key_evidence.jsonl", key_evidence_version=6,
                         judge="strict", integrity_check=False, local_penalty="1", images_dir=SOURCE / "media",
                         panel_assets=SOURCE / "sources/panel_assets.parquet", panel_assets_dir=SOURCE / "media",
                         panel_policy="crops_only")
    env = SpConsultMultiThreadEnv(seed=1, env_num=1, group_n=1, is_train=True, env_config=ec)
    env._patient_factory = lambda cfg: Patient()
    kw = dict(pmcid="PMC1242259", task_kind="answer", max_asks=4, max_workup_turns=5, max_searches=0)
    try:
        env.reset([kw])
        env.step([action("begin_workup")])
        original = action("order_tests: Laboratory/Hematology")
        obs, _, dones, _ = env.step([original])
        assert not dones[0] and obs[0]["multi_modal"]
        env.step([action("consult_specialist: radiology")])
        env.step([action("final_diagnosis: Angiosarcoma")])
        rec = json.loads(env.records_full.read_text(encoding="utf-8"))
        order, consult = rec["turns"][1:3]
        assert order["raw"] == original and "Imaging/Computed tomography" in order["executed_raw"]
        assert consult["policy_prompt"] == obs[0]["text"]
        assert all(Path(path).is_file() for path in consult["policy_images"])
        assert len(consult["policy_asset_ids"]) == len(obs[0]["multi_modal"])
        assert consult["timeline"]["written_events"] == ["IMG-02"]
        m = rec["metrics"]["key_evidence"]
        # The rubric credits the later CT (IMG-04). Only IMG-02 was interpreted.
        assert m["major_available"] > 0
        assert m["defining_observed"] + m["major_observed"] == 0
        assert rec["metrics"]["reward_matrix"]["key_evidence_version"] == 6
        assert all(t.get("anchor") for t in rec["turns"])
    finally:
        env.close()


def test_partial_panel_is_observed_when_its_whole_finding_was_delivered(runtime):
    record = runtime.core.Record(l1="Laboratory", category="Panel", name="Panel", findings="A and B", rid=3)
    ep = SimpleNamespace(records=[record], source_items=[dict(test_name="Panel")],
                         steps={"order": [[3]]}, lines={3: ["A", "B"]})
    env = SimpleNamespace(ep=ep, released=set(), text_result_ids={3}, units_out={(3, 0): "order"})
    chart = runtime.core.Env.reward_chart
    assert chart(env)[1] == set()
    env.units_out[3, 1] = "other order"
    assert chart(env)[1] == {3}


def test_reextraction_binds_matching_content_even_if_the_source_id_changed():
    sys.path.insert(0, str(CORE.parent / "tools"))
    from prepare_a4_training import bind_patient, content_key

    prior = dict(event_id="LAB-01", Test_Name="Serum sodium", Finding="Low sodium")
    raw = {"profile": {"Case_Profile": [dict(prior, Finding="High sodium"), dict(prior, event_id="LAB-09")]}}
    flat = {"OSCE_Examination": {}, "Physical_Examination_Findings": {},
            "Laboratory_Test_Results": [dict(event_id=e["event_id"], test_name=e["Test_Name"], findings=e["Finding"])
                                        for e in raw["profile"]["Case_Profile"]]}
    old = dict(case_id="P1", evidence={"E1": dict(source_ids=["LAB-01"], bindings=[])})
    rebound = bind_patient(old, "P1", raw, flat, {"LAB-01": content_key(prior)})
    assert rebound["evidence"]["E1"]["bindings"] == [dict(name="Serum sodium", finding="Low sodium")]
    raw["profile"]["Case_Profile"].append(dict(prior, event_id="LAB-10"))
    assert not bind_patient(old, "P1", raw, flat, {"LAB-01": content_key(prior)})["evidence"]["E1"]["bindings"]
