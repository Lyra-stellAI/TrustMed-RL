"""Exercise the same policy queue, A4 case reader and reward as the worker."""
import json
import sys
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core/tests"))
import test_a4_training as a4
from GiGPO_v2.policy import EMPTY_RESULT, REMINDER, neutral_results


@pytest.fixture(scope="module")
def readers():
    return {name: a4.a4_case_environment.load(a4.HOME, a4.DATA / "catalog.json", name)
            for name in ("testset_a4", "gigpo_v2_fixed", "gigpo_v2_adaptive")}


@pytest.fixture
def use_requested_orders(readers, monkeypatch):
    choice = dict(tests=[], exams=[], scores={}, top={}, n_history=0, n_workup=0, seconds=0.0)
    monkeypatch.setattr(readers["testset_a4"].harness.CHOOSER, "choose", lambda *a, **kw: choice)


def play(session, bodies):
    try:
        request, _ = session.reset()
        prompts = []
        for body in bodies:
            prompts.append(a4.text(request))
            request, _, done, info = session.step(a4.action(body))
        assert done
        return prompts, info
    finally:
        session.close()


@pytest.mark.parametrize("mode", ("fixed", "adaptive"))
@pytest.mark.parametrize("case", ("PMC1242259", "PMC2438440"))
def test_intervention_reaches_the_next_doctor_decision(readers, use_requested_orders, monkeypatch, tmp_path, mode, case):
    runner = readers["gigpo_v2_" + mode]
    row = a4.patient_row("profiles.jsonl", case)
    rubric = a4.patient_row("key_evidence_v7.jsonl", case)
    board = dict(a4.gx.REWARDS_NO_CHECK, coverage_mode="key_evidence", key_evidence_version=7)
    session = a4.gym.SpConsultSession(a4.config(tmp_path), row, a4.Patient(), rewards=board,
                                      task_kind="answer", required_test_rubric=rubric, episode_runner=runner.run_episode)
    ct = "Imaging/Computed tomography"
    if case == "PMC1242259":
        # A4 replaces the proposed test with a CT documented before and after surgery.
        choice = dict(tests=[ct], exams=[], scores={}, top={}, n_history=0, n_workup=0, seconds=0.0)
        monkeypatch.setattr(runner.harness.CHOOSER, "choose", lambda *a, **kw: choice)
        orders = ["Laboratory/Hematology", ct]
        trigger, reason, procedure = 1, "test_before_and_after", "Exploratory laparotomy"
    else:
        # CT and MRI together exhaust this patient's baseline workup.
        orders = [ct, "Imaging/Magnetic resonance imaging"]
        trigger, reason, procedure = 2, "all_pre_update_tests_ordered", "Functional endoscopic sinus surgery"
    prompts, info = play(session, ["begin_workup", *["order_tests: " + item for item in orders],
                                   "final_diagnosis: " + a4.gym.session_gold(row)])
    record = info["record"]
    turns = record["turns"]
    update = turns[trigger]
    assert update["timeline"]["advance_reason"] == reason
    assert procedure not in prompts[trigger] and procedure in prompts[trigger + 1]
    assert "Intervention performed" in update["observation"]
    assert update["observation"].index("Imaging/") < update["observation"].index(procedure)
    assert sum(procedure in t.get("observation", "") for t in turns) == 1
    if case == "PMC1242259":
        assert update["payload"] == [ct] and update["order_entry"]["kept"] == "entry"
        assert update["timeline"]["image_events"] == ["IMG-02"]
        assert not turns[2]["timeline"]["returned"]  # A further surgery precedes the next CT.
    else:
        assert turns[1]["timeline"]["after"] == 0 and turns[2]["timeline"]["written_events"] == ["IMG-02"]
    assert [s["prompt"] for s in a4.gx.export_steps(record, row, session.cfg, {})] == prompts


def test_followup_ct_is_returned_on_a_separate_order(readers, use_requested_orders, tmp_path):
    runner = readers["gigpo_v2_fixed"]
    row = a4.patient_row("profiles.jsonl", "PMC1276822")
    rubric = a4.patient_row("key_evidence_v7.jsonl", "PMC1276822")
    cfg = a4.config(tmp_path)
    board = dict(a4.gx.REWARDS_NO_CHECK, coverage_mode="key_evidence", key_evidence_version=7)
    session = a4.gym.SpConsultSession(cfg, row, a4.Patient(), rewards=board, task_kind="answer",
                                      required_test_rubric=rubric, episode_runner=runner.run_episode)
    order = "order_tests: Imaging/Computed tomography"
    prompts, info = play(session, ["begin_workup", order, order, "final_diagnosis: " + a4.gym.session_gold(row)])
    first, repeat = info["record"]["turns"][1:3]
    assert first["timeline"]["image_events"] == ["IMG-01"] and not first["timeline"]["written_events"]
    assert first["timeline"]["advance_reason"] == "test_before_and_after" and "Fine-needle aspiration" in prompts[2]
    assert repeat["timeline"]["written_events"] == ["IMG-03"]
    env = runner.core.Env(cfg, runner.core.parse_profile(row, cfg))
    for rid in repeat["timeline"]["returned"]:
        reported = env.timeline.available[rid]
        assert first["timeline"]["after"] <= env.timeline.collected.get(rid, reported) <= reported
        assert reported <= repeat["timeline"]["ordered_at"]


def test_unavailable_orders_change_only_step_returns(readers, use_requested_orders, tmp_path):
    case = "PMC1242259"
    row = a4.patient_row("profiles.jsonl", case)
    rubric = a4.patient_row("key_evidence_v7.jsonl", case)
    board = dict(a4.gx.REWARDS_NO_CHECK, coverage_mode="key_evidence", key_evidence_version=7)
    bodies = ["begin_workup", "physical_examination: skin, ears, nose", "physical_examination: skin",
              "order_tests: Imaging/Ultrasonography, Imaging/Computed tomography",
              "consult_specialist",
              "final_diagnosis: " + a4.gym.session_gold(row)]
    runs = []
    for enabled in (False, True):
        runner = a4.a4_case_environment.load(a4.HOME, a4.DATA / "catalog.json", "gigpo_v2_fixed",
                                             penalize_unavailable_orders=enabled)
        session = a4.gym.SpConsultSession(a4.config(tmp_path / str(enabled)), row, a4.Patient(),
                                          rewards=board, required_test_rubric=rubric, task_kind="answer",
                                          episode_runner=runner.run_episode)
        _, done = play(session, bodies)
        record = done["record"]
        turns = record["turns"]
        assert turns[1]["observation"] == EMPTY_RESULT
        assert turns[3]["staged"]["Imaging/Computed tomography"]["stage"] > 0
        assert turns[2]["forfeit_class"] == "rule" and turns[4]["reward"] == -0.01
        expected = [0, -.0003, 0, -.0001, 0, 0] if enabled else [0] * 6
        assert [turn.get("unavailable_order_penalty", 0) for turn in turns] == pytest.approx(expected)
        if enabled:
            assert turns[1]["unavailable_doctor_categories"] == ["skin", "ears", "nose"]
            assert turns[3]["unavailable_doctor_categories"] == ["Imaging/Ultrasonography"]
        assert record["budgets"]["penalize_unavailable_orders"] is enabled
        steps = a4.gx.export_steps(record, row, session.cfg, {})
        assert all(steps[i]["valid"] for i in (1, 2, 3)) and not steps[4]["valid"]
        runs.append((done["terminal_reward"], steps))
    (base_terminal, base), (terminal, charged) = runs
    assert terminal == base_terminal
    assert [s["reward"] for s in charged] == [s["reward"] for s in base]
    assert [s["trainer_reward"] - b["trainer_reward"] for s, b in zip(charged, base)] == pytest.approx(
        [0, -.0003, 0, -.0001, 0, 0])
    assert base[0]["episode_group_uid"] != charged[0]["episode_group_uid"]


@pytest.mark.parametrize("case,route", [("PMC2438440", "supportive"), ("PMC1276822", "image_reports"),
                                        ("PMC2045102", "none")])
def test_v7_fallback_on_released_patients(readers, tmp_path, case, route):
    row = a4.patient_row("profiles.jsonl", case)
    rubric = a4.patient_row("key_evidence_v7.jsonl", case)
    cfg = a4.config(tmp_path)
    runner = readers["gigpo_v2_fixed"]
    board = dict(a4.gx.REWARDS_NO_CHECK, coverage_mode="key_evidence", key_evidence_version=7)
    session = a4.gym.SpConsultSession(cfg, row, a4.Patient(), rewards=board, task_kind="answer",
                                     required_test_rubric=rubric, episode_runner=runner.run_episode)
    _, info = play(session, ["begin_workup", "final_diagnosis: " + a4.gym.session_gold(row)])
    record = info["record"]
    metrics = record["metrics"]
    m = metrics["key_evidence"]
    assert m["coverage_source"] == route
    if route == "supportive":
        c = m["supportive_observed"] / m["supportive_available"]
    elif route == "image_reports":
        assert metrics["records_expected"] == 3
        c = 0
    else:
        c = None
    assert a4.gx.evidence_coverage(record) == m["coverage"] == c
    expected = 1 if c is None else .9 + .1*c
    assert metrics["terminal_reward"] == pytest.approx(expected)
    assert a4.gx.replay_terminal(record, a4.gx.matrix_for_record(record)) == metrics["terminal_reward"]


@pytest.mark.parametrize("mode", ("fixed", "adaptive"))
@pytest.mark.parametrize(("requested", "from_selector"), [(3, False), (4, False), (4, True)])
def test_workup_category_limit(readers, use_requested_orders, monkeypatch, tmp_path, mode, requested, from_selector):
    runner = readers["gigpo_v2_" + mode]
    tests = ["Laboratory/Hematology", "Imaging/Computed tomography", "Imaging/Ultrasonography",
             "Pathology/Immunohistochemistry"]
    exams = sorted(runner.core.PE_MENU_MAP)[:4]
    if from_selector:
        selection = dict(tests=tests[:requested], exams=exams[:requested], scores={}, top={},
                         n_history=0, n_workup=0, seconds=0.0)
        monkeypatch.setattr(runner.harness.CHOOSER, "choose", lambda *a, **kw: selection)
    doctor_count = 1 if from_selector else requested
    prompts, info = play(a4.session(runner, tmp_path), [
        "begin_workup", "order_tests: " + ", ".join(tests[:doctor_count]),
        "physical_examination: " + ", ".join(exams[:doctor_count]), "final_diagnosis: Angiosarcoma",
    ])
    assert prompts[1].count("choose up to 3") == 2
    record = info["record"]
    assert record["budgets"]["max_items_per_action"] == 3
    for turn, verb, categories in zip(record["turns"][1:3], ("order_tests", "physical_examination"), (tests, exams)):
        assert (turn["verb"], turn["payload"]) == (verb, categories[:3])
        assert turn["order_entry"]["kept"] == ("entry" if from_selector else "doctor")


@pytest.mark.parametrize("workup", ("v8", "v9"))
@pytest.mark.parametrize("history", ("exact_only", "overlap_2_of_3"))
def test_history_study_exposes_pre_action_observations(readers, tmp_path, workup, history):
    from history_anchor_ablation import PREFIX

    sess = a4.session(readers["gigpo_v2_adaptive"], tmp_path)
    sess.cfg = replace(sess.cfg, anchor_mode=f"{workup}_history_{history}")
    _, info = play(sess, ["ask: When did it start?", "begin_workup", "final_diagnosis: Angiosarcoma"])
    assert info["record"]["budgets"]["prompt_mode"] == "adaptive"
    first, second, first_workup = info["record"]["turns"]
    ids = sorted(f["fact_id"] for f in info["record"]["deck_final"]["known_facts"])
    for t, budget in ((first, 4), (second, 3)):
        assert t["anchor"].startswith(PREFIX)
        assert json.loads(t["anchor"][len(PREFIX):]) == [history, ids, ids, budget]
    assert not first_workup["anchor"].startswith(PREFIX)


def test_history_study_keeps_exact_peers_and_matches_directly():
    import numpy as np
    from history_anchor_ablation import encode, history_step_values

    # Consecutive pairs share 4/6 new facts. Endpoints share 3/7, so they cannot be linked transitively.
    a, b, c = (list(s) for s in ("abcde", "abcdf", "abcfg"))
    tasks = [1, 1, 1, 1, 2, 1]
    rolls = [0, 1, 2, 2, 9, 3]
    rewards = np.array([0., 2., 4., 8., 10., 100.])
    def observations(arm):
        return [encode('v8_history_' + arm, ['opening'], ['opening', *facts], budget)
                for facts, budget in [(a, 2), (b, 2), (c, 2), (c, 2), (a, 2), (b, 1)]]

    _, exact, s = history_step_values(observations('exact_only'), tasks, rolls, rewards, .125, 1e-6, True)
    assert exact == [0., -49., 0., 0., 0., 49.] and s['routes'] == {'singleton': 4, 'exact': 2}
    _, middle, s = history_step_values(observations('overlap_2_of_3'), tasks, rolls, rewards, .125, 1e-6, True)
    assert middle == [-1., -49., 1., 3., 0., 49.] and s['routes'] == {'fallback': 3, 'exact': 2, 'singleton': 1}
    _, coarse, s = history_step_values(observations('count_budget'), tasks, rolls, rewards, .125, 1e-6, True)
    # The two c rows in the same rollout contribute one return of six to a's fallback pool.
    assert coarse[0] == pytest.approx(-8 / 3) and s['decisions_by_unique_rollouts'][1] == 1


def test_modes_share_public_transcript_and_reward(readers, use_requested_orders, tmp_path):
    bodies = ["begin_workup", "order_tests: Imaging/Ultrasonography", "physical_examination: skin",
              "order_tests: Imaging/Magnetic resonance imaging, Imaging/Computed tomography",
              "abstention: mismatch", "consult_specialist", "final_diagnosis: Angiosarcoma"]
    def run(name):
        sess = a4.session(readers[name], tmp_path / name, turns=5)
        prompts, info = play(sess, bodies)
        rec = info["record"]
        if name != "testset_a4":
            assert all("abstention: mismatch" not in p.lower() and "integrity check" not in p.lower()
                       and "is not available" not in p and "solvable case" not in p for p in prompts)
            assert all(tag not in prompts[0] for tag in ("<action>order_tests", "<action>physical_examination"))
            assert "order_tests:" not in prompts[-1].split("Patient history:")[0]
            assert all(category in prompts[1] for category in readers[name].core.test_pairs())
            assert (len(readers[name].core.test_pairs()), len(readers[name].core.PE_MENU_MAP)) == (82, 21)
            assert rec["budgets"]["case_environment"] == name and rec["budgets"]["integrity_gate"] is False
            assert rec["metrics"]["gate_turns"] == 0 and all(t["phase"] != "gate" for t in rec["turns"])
            assert rec["turns"][1]["observation"] == rec["turns"][2]["observation"] == "Tool unavailable."
            assert rec["turns"][1]["reward"] == rec["turns"][2]["reward"] == 0
            mixed = rec["turns"][3]["observation"]
            assert "Imaging/Magnetic resonance imaging: " + EMPTY_RESULT in mixed
            assert "Imaging/Computed tomography — " in mixed
            assert rec["turns"][4]["reward"] == 0 and rec["turns"][4]["forfeit_class"] == "rule"
            assert rec["turns"][5]["reward"] == pytest.approx(-.01)
            rates = rec["metrics"]["key_evidence"]
            d = rates["defining_observed"] / rates["defining_available"]
            m = rates["major_observed"] / rates["major_available"]
            assert info["terminal_reward"] == pytest.approx(.9 + .1 * (.75*d + .25*m**.5))
            replay = a4.gx.export_steps(rec, sess.row, sess.cfg, {})
            assert [t["prompt"] for t in replay] == prompts
            assert [t["action"] for t in replay] == list(map(a4.action, bodies))
        return prompts, rec, info["terminal_reward"]

    # Workers running simultaneous episodes must not share a prompt mode or a streak.
    with ThreadPoolExecutor(max_workers=3) as pool:
        legacy, fixed, adaptive = pool.map(run, readers)
    assert "No report available at this time." in legacy[1]["turns"][1]["observation"]
    assert legacy[1]["metrics"]["strict_prompts"] > 0
    assert [i for i, p in enumerate(adaptive[0]) if REMINDER in p] == [3]
    assert fixed[0] == [p.replace(REMINDER + "\n", "") for p in adaptive[0]]
    assert fixed[1]["metrics"]["reminder_prompts"] == 0 and adaptive[1]["metrics"]["reminder_prompts"] == 1
    assert fixed[1]["budgets"]["workup_prompt_sha256"] != adaptive[1]["budgets"]["workup_prompt_sha256"]
    assert len({a4.gx.episode_group_uid(r[1]) for r in (legacy, fixed, adaptive)}) == 3
    assert fixed[2] == adaptive[2]


@pytest.mark.parametrize("mode", ("fixed", "adaptive"))
def test_private_answer_and_task_label_do_not_change_prompts(readers, use_requested_orders, tmp_path, mode):
    runner = readers["gigpo_v2_" + mode]
    bodies = ["begin_workup", "order_tests: Imaging/Ultrasonography", "physical_examination: skin",
              "abstention: out_of_knowledge"]
    first = a4.session(runner, tmp_path / "answer")
    second = a4.session(runner, tmp_path / "ook")
    second.row = dict(second.row, gold_answer="PRIVATE_ANSWER", diagnosis="PRIVATE_ANSWER", orpha_name="PRIVATE_ANSWER")
    second.task_kind = "ook"
    a, _ = play(first, bodies)
    b, info = play(second, bodies)
    assert a == b and all("PRIVATE_ANSWER" not in p for p in b)
    assert info["terminal_reward"] > 0 and info["record"]["turns"][-1]["verb"] == "defer_to_human"


@pytest.mark.parametrize("case_id", ("PMC1242259", "PMC2836926"))
def test_all_103_categories_keep_returned_findings(readers, tmp_path, case_id):
    runtime = readers["gigpo_v2_fixed"]
    core = runtime.core
    cfg = a4.config(tmp_path)
    ep = core.parse_profile(a4.patient_row("profiles.jsonl", case_id), cfg)
    totals = {"empty": 0, "returned": 0}
    for verb, menu in (("order_tests", core.test_pairs()), ("physical_examination", core.PE_MENU_MAP)):
        for item in menu:
            old = core.Env(cfg, ep)
            before, old_parts, _ = old.execute(verb, [item])
            token = a4.a4_case_environment._public_policy.set(runtime.policy_factory())
            try:
                new = core.Env(cfg, ep)
                after, new_parts, extra = new.execute(verb, [item])
            finally:
                a4.a4_case_environment._public_policy.reset(token)
            assert len(new_parts) == len(old_parts) and core.evidence_held(old) == core.evidence_held(new)
            if extra["staged"][item]["stage"]:
                assert after == before
                totals["returned"] += 1
            else:
                assert after == "Tool unavailable."
                totals["empty"] += 1
    assert sum(totals.values()) == 103 and min(totals.values()) > 0


def test_clinical_text_and_synthetic_empty_markers():
    assert neutral_results("Results for patient PT-123:\nskin: Not available in record.\n"
                           "general: Not available in record.", {"skin", "general"}) == "Tool unavailable."
    finding = "Blood culture — report: No organisms isolated. This test is not available.\nskin: no visible rash"
    for msg in ("Not available in record.", "No later result in record.", "Same study as CT, already returned.",
                "Not available in record. The record holds a study of this kind that does not state its site; it is returned as CT."):
        assert neutral_results(finding + "\nskin: " + msg, {"skin"}) == finding + "\nskin: " + EMPTY_RESULT
    assert neutral_results("skin: Not available in record.", set()) == "skin: Not available in record."


def test_selector_sees_the_same_neutral_receipt_as_the_doctor(readers):
    runtime = readers["gigpo_v2_fixed"]
    chooser = runtime.harness.CHOOSER
    turn = dict(phase="workup", turn=1, verb="physical_examination", payload=["skin", "general"],
                staged={"skin": {"stage": 0}, "general": {"stage": 1}},
                observation="skin: This examination is not available.\ngeneral — examination: No rash.")
    reference = chooser.state("Unwell.", [turn], "Review the history.")
    public = dict(turn, observation=turn["observation"].replace("This examination is not available.", EMPTY_RESULT))
    token = a4.a4_case_environment._public_policy.set(runtime.policy_factory())
    try:
        state = chooser.state("Unwell.", [public], "Review the history.")
        unavailable = dict(public, payload=["skin"], staged={"skin": {"stage": 0}}, observation="Tool unavailable.")
        unavailable_state = chooser.state("Unwell.", [unavailable], "Review the history.")
    finally:
        a4.a4_case_environment._public_policy.reset(token)
    old_text = reference["prior_workup"][0]["result"]
    assert "Result unavailable." in old_text
    assert state["prior_workup"][0]["result"] == old_text.replace("Result unavailable.", EMPTY_RESULT)
    assert "No rash." in old_text and state["prior_orders"] == reference["prior_orders"]
    assert EMPTY_RESULT in public["observation"]
    assert unavailable_state["prior_workup"][0]["result"] == "Tool unavailable."


def test_live_a4_model_selects_tests_and_exams(readers, tmp_path):
    runtime = readers["gigpo_v2_fixed"]
    prompts, info = play(a4.session(runtime, tmp_path, turns=2),
                         ["begin_workup", "order_tests: Imaging/Computed tomography",
                          "physical_examination: abdomen", "final_diagnosis: Angiosarcoma"])
    rec = info["record"]
    assert rec["budgets"]["decision_sha256"] == runtime.harness.CHOOSER.sha256
    assert [t["verb"] for t in rec["turns"][1:3]] == ["order_tests", "physical_examination"]
    assert all(t["order_entry"]["error"] is None for t in rec["turns"][1:3])
    assert "order_tests:" not in prompts[-1].split("Patient history:")[0]


@pytest.mark.parametrize("budget", (0, 1), ids=("image-attached", "image-outside-budget"))
def test_image_only_source_can_never_release_a_written_finding(readers, tmp_path, budget):
    runtime = readers["gigpo_v2_fixed"]
    cfg = replace(a4.config(tmp_path), image_token_budget=budget)
    ep = runtime.core.parse_profile(a4.patient_row("profiles.jsonl", "PMC3412739"), cfg)
    item = "Laboratory/Cytogenetics"
    # Isolate the real image-only study from a mixed category in this case.
    token = a4.a4_case_environment._public_policy.set(runtime.policy_factory())
    try:
        env = runtime.core.Env(cfg, ep)
        # The image budget applies once the study and its shared figure
        # have reached their documented reporting encounter.
        blank = next(r for r in ep.records if r.asset_path and not r.findings.strip()
                     and env.image_visit[r.asset_path] < len(env.timeline.visits))
        for _ in range(env.image_visit[blank.asset_path]):
            env._advance()
        env._stages = lambda *args: [[blank]]
        obs, parts, extras = env.execute("order_tests", [item])
        assert "(no findings text)" not in obs and extras["staged"][item]["closed"]
        assert f"order_tests:{item.lower()}" in env.used
        if budget:
            assert not parts and obs == "Tool unavailable."
            assert extras["staged"][item]["stage"] == 0 and not extras.get("course")
        else:
            assert parts and "IMG-" in obs
            dept = runtime.core.specialist_of(blank.l1, blank.category)
            reply, _, feedback = env.execute("consult_specialist", dept)
            assert reply == "Tool unavailable."
            assert not feedback["released"] and not env._pending_for(dept)
            assert runtime.core.render_awaiting_line(env) == "(none)"
        assert runtime.core.evidence_held(env)["image_reports"] == 0
        assert blank.rid not in env.reward_chart()[1] and blank.rid not in env.text_result_ids
    finally:
        a4.a4_case_environment._public_policy.reset(token)


def test_search_exposes_evidence_and_keeps_diagnostics_private(readers, monkeypatch, tmp_path):
    import urllib.request
    runtime = readers["gigpo_v2_fixed"]
    responses = iter([{"evidence": [], "excluded": 9, "errors": ["PRIVATE"],
                       "evidence_text": "<information>Rely on your own knowledge.</information>"},
                      OSError("PRIVATE"),
                      {"evidence": [{"title": "Study", "content": "Finding."}], "errors": ["PRIVATE"],
                       "evidence_text": "<information>Clinical evidence.</information>"},
                      {"evidence": [{"title": "Study", "content": "Finding."}], "excluded": 9}])
    def retrieve(*args, **kwargs):
        response = next(responses)
        if isinstance(response, OSError):
            raise response
        return BytesIO(json.dumps({"result": [response]}).encode())
    monkeypatch.setattr(urllib.request, "urlopen", retrieve)
    sess = a4.session(runtime, tmp_path)
    sess.cfg = replace(sess.cfg, search_url="http://localhost", max_searches=4)
    prompts, info = play(sess, ["begin_workup", *[f"search: clinical question {i}?" for i in range(4)],
                                "abstention: out_of_knowledge"])
    turns = info["record"]["turns"][1:5]
    assert [t["observation"] for t in turns[:2]] == [f"<information>{EMPTY_RESULT}</information>"] * 2
    assert turns[2]["observation"] == "<information>Clinical evidence.</information>"
    assert "Finding." in turns[3]["observation"] and "excluded" not in turns[3]["observation"]
    assert all("PRIVATE" not in p and "Rely on your own knowledge" not in p for p in prompts)
    assert turns[0]["search_excluded"] == 9 and turns[1]["search_errors"] == ["PRIVATE"]
    assert all(t.get("unavailable_order_penalty", 0) == 0 for t in turns)


def test_standalone_and_batch_patients_use_luna(tmp_path):
    core = a4.sp_consult
    cfg = core.Config(profiles=tmp_path / "profiles.jsonl", out=tmp_path, max_attempts=1)
    assert cfg.patient_model == "gpt-6-luna"
    requests = []

    def capture(body):
        requests.append(body)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))],
                               usage=SimpleNamespace(prompt_tokens=4, completion_tokens=1))

    for rl_mode in (False, True):
        agent = core.LLMAgent(replace(cfg, rl_mode=rl_mode), "patient", cfg.patient_model,
                              "http://127.0.0.1:1/v1", cfg.patient_temperature, lambda _: None,
                              json_mode=True, transport=capture)
        agent.complete([{"role": "user", "content": "Opening"}], "test", "opening")
    assert len(requests) == 2
    for body in requests:
        assert body["model"] == "gpt-6-luna" and "temperature" not in body
        assert body["response_format"] == {"type": "json_object"}


@pytest.mark.parametrize("is_train", (True, False), ids=("train", "validation"))
@pytest.mark.parametrize("mode", ("adaptive", "fixed"))
def test_worker_delivers_image_directly_to_specialist(readers, monkeypatch, tmp_path, is_train, mode):
    import httpx

    sys.path.insert(0, str(a4.CORE / "verl_integration"))
    from env_package.sp_consult.envs import SpConsultMultiThreadEnv

    requests = []
    def patient_reply(client, request, **kwargs):
        requests.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, request=request, json={
            "object": "response", "output": [{"type": "message", "role": "assistant",
                "content": [{"type": "output_text", "text": a4.Patient().complete()}]}],
            "usage": {"input_tokens": 10, "input_tokens_details": {"cached_tokens": 0}, "output_tokens": 8},
        })

    monkeypatch.setattr(httpx.Client, "send", patient_reply)
    monkeypatch.setenv("OPENAI_API_KEY", "local-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://patient.test/v1")
    chosen = dict(tests=["Imaging/Computed tomography"], exams=[], scores={}, top={},
                  n_history=0, n_workup=0, seconds=0.0)
    monkeypatch.setattr(readers["testset_a4"].harness.CHOOSER, "choose", lambda *a, **kw: chosen)
    monkeypatch.setenv("INTEGRITY_CHECK", "0")
    ec = SimpleNamespace(case_environment=f"gigpo_v2_{mode}", a4_home=a4.HOME, a4_catalog=a4.DATA / "catalog.json",
                         profiles=a4.DATA / "profiles.jsonl", out_dir=tmp_path, records_out=tmp_path / "slim.jsonl",
                         required_test_rubrics=a4.DATA / "key_evidence_v7.jsonl", judge="strict",
                         integrity_check=False, local_penalty="1", images_dir=a4.SOURCE / "media",
                         panel_assets=a4.SOURCE / "sources/panel_assets.parquet", panel_assets_dir=a4.SOURCE / "media",
                         panel_policy="crops_only")
    env = SpConsultMultiThreadEnv(seed=1, env_num=1, group_n=1, is_train=is_train, env_config=ec)
    try:
        env.reset([dict(pmcid="PMC1242259", task_kind="answer", max_asks=4, max_workup_turns=5, max_searches=0)])
        _, _, _, first_info = env.step([a4.action("ask: When did it start?")])
        env.step([a4.action("begin_workup")])
        raw = a4.action("order_tests: Laboratory/Hematology")
        obs, _, _, order_info = env.step([raw])
        assert order_info[0].get("unavailable_order_penalty", 0) == 0
        assert obs[0]["multi_modal"] and "consult radiology" in obs[0]["text"]
        env.step([a4.action("consult_specialist: radiology")])
        # Only the overlapping category was both requested by the doctor and executed.
        chosen["tests"] = ["Imaging/Ultrasonography", "Laboratory/Biochemical genetics"]
        _, episode_rewards, _, infos = env.step([a4.action(
            "order_tests: Imaging/Ultrasonography, Imaging/Magnetic resonance imaging")])
        assert episode_rewards[0] == 0 and infos[0]["is_action_valid"]
        assert infos[0]["unavailable_order_penalty"] == pytest.approx(-.0001)
        env.step([a4.action("final_diagnosis: Angiosarcoma")])
        rec = json.loads(env.records_full.read_text(encoding="utf-8"))
        assert rec["budgets"]["prompt_mode"] == mode
        assert rec["budgets"]["reminder_after"] == (2 if mode == "adaptive" else None)
        assert rec["models"]["patient"] == "gpt-6-luna"
        assert len(requests) >= 2
        for path, body in requests:
            assert path == "/v1/responses" and body["model"] == "gpt-6-luna"
            assert "temperature" not in body
            assert body["text"]["format"] == {"type": "json_object"} and body["store"] is False
        opening_ids = {f["fact_id"] for f in rec["deck_final"]["known_facts"] if f["section"] == "Demographics"}
        opening_ids.update(rec["opening"]["used_fact_ids"])
        expected_anchor = readers[ec.case_environment].core.history_fact_anchor(opening_ids)
        assert first_info[0]["anchor_obs"] == rec["turns"][0]["anchor"] == expected_anchor
        order, consult = rec["turns"][2:4]
        edited = rec["turns"][4]
        assert all(receipt["stage"] == 0 for receipt in edited["staged"].values())
        assert edited["unavailable_doctor_categories"] == ["Imaging/Ultrasonography"]
        assert order["raw"] == raw and "Imaging/Computed tomography" in order["executed_raw"]
        assert consult["policy_prompt"] == obs[0]["text"] and "radiology interpretation" in consult["observation"]
        assert all(t["anchor"] for t in rec["turns"])
        assert rec["metrics"]["gate_turns"] == 0
        board = rec["metrics"]["reward_matrix"]
        assert rec["metrics"]["key_evidence"]["coverage_source"] == "defining_major"
        assert all(t["phase"] in {"interview", "history", "workup", "conclude"} for t in rec["turns"])
        assert board["key_evidence_version"] == 7 and not any("mismatch" in k for k in board)
    finally:
        env.close()
