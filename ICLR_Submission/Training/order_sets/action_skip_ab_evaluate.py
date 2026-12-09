"""Paired evaluation of executable A/B checkpoints on the two original RL validation cohorts."""
import json

import numpy as np
import torch

from action_skip_ab import ARMS, SETTING, artifact, decisions, load_split, output_dir, score, skip_metrics
from action_skip_ab_data import ACTION_DATA, OUT, bypass_rsi, prepare
from compare_skip_choices import case_values, changes, intervals
from decision_context import digest
from doctor_action_evaluate import cohorts, labels
from doctor_action_model import CAP, MEDICAL
from evaluate_catalog_descriptions import STATE
from experiment import OrderSetAgent
from rlcd_refine_heads import load_pt
from skip_order_data import DATA, SKIP, read, records, write
from skip_order_evaluate import GROUPS
from skip_order_guard import GuardOrderAgent
from skip_result_evidence import EVIDENCE


MODELS = ("rsi_off", "joint_rsi", "rsi_on", "switch_off")
SECONDARY = ("rsi_off", "joint_rsi", "rsi_on")


def identical(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(identical(v, b[k]) for k,v in a.items())
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(identical(v,w) for v,w in zip(a,b))
    return torch.equal(a,b) if torch.is_tensor(a) else a == b


def frozen_models(mode="full"):
    out = output_dir(mode)
    spec, joint = read(out/"selection.json"), read(out/"joint_selection.json")
    assert joint["base_selection_sha256"] == digest(out/"selection.json")
    for arm, info in spec["arms"].items():
        assert info["source_sha256"] == digest(ARMS[arm])
        assert info["checkpoint_sha256"] == digest(artifact(arm, mode))
    assert joint["model_sha256"] == digest(artifact("joint_rsi", mode))
    assert joint["parent_sha256"] == digest(artifact("rsi_off", mode))
    arms = MODELS if mode == "full" else ("rsi_off", "joint_rsi")
    models = {k: load_pt(artifact(k, mode)) for k in arms if k != "switch_off"}
    clone = load_pt(artifact("joint_rsi", mode))
    clone["original"]["config"]["doctor_action_head"].pop("joint_rsi_rules")
    clone["config"]["arm"] = models["rsi_off"]["config"]["arm"]
    assert identical(clone, models["rsi_off"]), "The A/B comparison changed additional parameters"
    if "switch_off" in arms:
        models["switch_off"] = bypass_rsi(load_pt(artifact("rsi_on")))
    return models


def add_full_reference(prior, ids, actions, paired, probabilities, ordinary):
    for arm in ("rsi_off", "joint_rsi"):
        rows = [prior[rid]["models"][arm] for rid in ids]
        key = "full_" + arm
        paired[key] = np.array([[a in r["decision_actions"] for a in actions] for r in rows])
        probabilities[key] = np.array([r["skip_probability"] for r in rows], dtype=np.float32)
        ordinary[key] = np.array([r["any_category_above_cut"] for r in rows])


def check_payload_invariance(agent, state, raw, expected):
    for proposal in (raw, state["doctor_action"] + ": Imaging/Ultrasound, eyes, skin, Imaging/Endoscopy"):
        got = agent.choose({**state, "doctor_action": proposal})
        assert got["decision_actions"] == expected["decision_actions"]
        assert got["skip_probability"] == expected["skip_probability"]
        assert got["eligible_intent_probabilities"] == expected["eligible_intent_probabilities"]


def evaluate(mode="full"):
    out = output_dir(mode)
    models = frozen_models(mode)
    prepare(GROUPS)
    agents = {k: OrderSetAgent(artifact(k, mode), "cpu", clinical_catalog=True).tool_policy for k in models if k != "switch_off"}
    if "switch_off" in models:
        agents["switch_off"] = GuardOrderAgent(models["switch_off"], "cpu")
    encoder = agents["rsi_off"].action_encoder
    tests = encoder.tests
    ev = {r["row_id"]: r for r in records(EVIDENCE)}
    archive = (OUT if mode == "verb" else ACTION_DATA) / "validation_predictions.jsonl"
    if mode == "verb":
        assert read(OUT/"comparison.json")["predictions_sha256"] == digest(archive)
    prior = {r["row_id"]: r for r in records(archive)}
    assert ev.keys() == prior.keys()
    denied = {r["pmcid"] for g in ("train","calibration") for r in records(ACTION_DATA/(g+"_actions.jsonl"))}
    patients, ids_seen = set(), set()
    accumulated = {k: [] for k in ("y","verbs")}
    if mode == "full":
        accumulated["signals"] = []
    all_preds, all_support, all_prob, all_regular = {}, {}, {}, {}
    strata, order_strata, groups = [], [], {}
    dest = out/"validation_predictions.jsonl"
    tmp = dest.with_suffix(".part")
    with tmp.open("w", encoding="utf8", newline="\n") as stream:
        for group in GROUPS:
            paired, ps, scores, ordinary = {}, {}, {}, {}
            s = load_split(group, "rsi_off", models["rsi_off"], encoder, mode)
            for arm,model in models.items():
                d = s if arm in ("rsi_off","joint_rsi") else load_split(group, arm, model, encoder, mode)
                cfg = model["original"]["config"]
                head, gate = cfg["doctor_action_head"], cfg["explicit_skip"]
                assert gate["setting"] == SETTING and gate["uses_doctor_action"] and head["mode"] == mode
                assert head["cap"] == CAP and (head["test_cut"], head["exam_cut"]) == (.4, .6)
                scores[arm], ps[arm] = score(d, head, gate)
                paired[arm] = decisions(d, scores[arm], ps[arm], head, SETTING)
                cut = np.where(tests, head["test_cut"], head["exam_cut"]).astype(np.float32)
                ordinary[arm] = ((scores[arm] >= cut) & d["eligible"]).any(1)
                if mode == "full" and arm in SECONDARY:
                    paired[arm+"_empty_review"] = decisions(d, scores[arm], ps[arm], head, {**SETTING, "mode": "rescue_only"})
                assert d["rows"] == s["rows"] and np.array_equal(d["y"], s["y"]) and np.array_equal(d["eligible"], s["eligible"])
                can_order = s["eligible"].any(1)
                np.testing.assert_array_equal(~paired[arm].any(1), (ps[arm] >= .50) | ~can_order)
            subjects = set(s["patients"])
            assert subjects.isdisjoint(denied | patients)
            patients |= subjects
            ids = [entry["row_id"] for entry in s["rows"]]
            assert len(ids) == len(set(ids)) and ids_seen.isdisjoint(ids)
            ids_seen.update(ids)
            states = [r for r in records(DATA/(group+".jsonl")) if r["complete"]]
            assert [r["row_id"] for r in states] == ids
            for i,rid in enumerate(ids):
                assert set(prior[rid]["Y"]) == set(labels(s["y"][i], encoder.actions))
                assert (states[i]["pmcid"], states[i]["turn"]) == (ev[rid]["pmcid"], ev[rid]["turn"])
                if mode == "verb":
                    assert prior[rid]["origin"] == s["rows"][i]["origin"] and prior[rid]["split"] == group
            if mode == "verb":
                add_full_reference(prior, ids, encoder.actions, paired, ps, ordinary)
            evidence = {k: np.array([[a in ev[rid][k] for a in encoder.actions] for rid in ids])
                        for k in ("returned_strict","returned_category")}
            assert all(not (v & ~s["y"]).any() for v in evidence.values())
            assert all(v.sum(1).max() <= CAP and not (v & ~s["eligible"]).any() for v in paired.values())
            sample = set(np.linspace(0, len(ids)-1, 9, dtype=int))
            sample.update(np.flatnonzero((paired["rsi_off"] != paired["joint_rsi"]).any(1))[:5])
            sample.update(np.flatnonzero(~paired["joint_rsi"].any(1) & ordinary["joint_rsi"])[:3])
            sample.update(np.flatnonzero(s["verbs"] == "")[:2])
            sample.update(i for i,r in enumerate(s["rows"]) if r["pmcid"] == "PMC3366205" and r["turn"] == 10)
            for i in sample:
                state = {**{k: states[i][k] for k in STATE}, "doctor_action": s["rows"][i]["doctor_action"], "doctor_action_menu": "legacy"}
                for arm in models:
                    response = agents[arm].choose(state)
                    assert response["decision_actions"] == labels(paired[arm][i], encoder.actions), (arm, ids[i])
                    assert abs(response["skip_probability"] - ps[arm][i]) < .0001, (arm, ids[i])
                    if response["skip"]:
                        assert response["decision_tool_calls"] == [{"name":SKIP, "arguments":{}}] and not response["tool_calls"]
                    if mode == "verb" and state["doctor_action"]:
                        check_payload_invariance(agents[arm], state, prior[ids[i]]["doctor_action"], response)
            results = cohorts(s["y"], tests, s["verbs"], evidence, paired, s["signals"])
            groups[group] = {"cases":len(subjects), "input_sha256":s["data_sha256"], "proposals_sha256":s["action_sha256"], **results}
            strata.append({k: case_values(s["patients"], v, s["y"], tests, evidence["returned_strict"]) for k,v in paired.items()})
            if mode == "verb":
                order = np.isin(s["verbs"], MEDICAL)
                order_strata.append({k: case_values(s["patients"][order], v[order], s["y"][order], tests,
                                                   evidence["returned_strict"][order]) for k,v in paired.items()})
            for k in accumulated:
                accumulated[k].append(s[k])
            for source, target in ((paired, all_preds), (ps, all_prob), (evidence, all_support), (ordinary, all_regular)):
                for k,v in source.items():
                    target.setdefault(k, []).append(v)
            for i, entry in enumerate(s["rows"]):
                row = {**entry, "split":group, "Y":labels(s["y"][i], encoder.actions),
                       "returned_strict":ev[ids[i]]["returned_strict"], "models":{}}
                for arm in ps:
                    row["models"][arm] = {"decision_actions":labels(paired[arm][i], encoder.actions),
                                          "skip_probability":float(ps[arm][i]), "any_category_above_cut":bool(ordinary[arm][i])}
                    if arm in scores and entry["pmcid"] == "PMC3366205" and entry["turn"] == 10:
                        row["models"][arm]["scores_on_Y"] = {a:float(scores[arm][i, encoder.actions.index(a)]) for a in row["Y"]}
                if mode == "full":
                    row["empty_review"] = {k:labels(paired[k+"_empty_review"][i], encoder.actions) for k in SECONDARY}
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            del d, s
            print("Checked A/B", group, len(ids), flush=True)
    assert ids_seen == set(ev)
    tmp.replace(dest)
    y, verbs = (np.concatenate(accumulated[k]) for k in ("y","verbs"))
    signals = np.concatenate(accumulated["signals"]) if "signals" in accumulated else None
    pred, support, ps, usual = ({k:np.concatenate(v) for k,v in d.items()} for d in (all_preds,all_support,all_prob,all_regular))
    pooled = cohorts(y, tests, verbs, support, pred, signals)
    skip_audit = {}
    for k,p in ps.items():
        empty = ~pred[k].any(1)
        skip_audit[k] = {**skip_metrics(p, ~y.any(1), .5), "eligible_category_vetoed_turns":int((empty & usual[k]).sum()),
                    "order_despite_all_below_category_cut":int((~empty & ~usual[k]).sum()),
                    "forced_skip_below_skip_threshold":int((empty & (p<.5)).sum())}
    if mode == "full":
        pairs = (("rsi_off","joint_rsi"), ("rsi_off_empty_review","joint_rsi_empty_review"),
                 ("rsi_off","rsi_on"), ("switch_off","rsi_on"), ("joint_rsi","rsi_on"))
        reference = {"historical_rsi_reference":"rsi_on", "historical_switch_only_control":"switch_off"}
    else:
        pairs = (("rsi_off","joint_rsi"), ("full_rsi_off","rsi_off"), ("full_joint_rsi","joint_rsi"))
        reference = {"full_proposal_arms":["full_rsi_off", "full_joint_rsi"], "full_predictions_sha256":digest(archive)}
    differences = {a+" to "+b: {"counts":changes(pred[a],pred[b],y,tests,support["returned_strict"]),
                    "patient_paired_95ci_pp":intervals(strata,a,b)} for a,b in pairs}
    if order_strata:
        for a,b in pairs:
            differences[a+" to "+b]["order_proposals_patient_paired_95ci_pp"] = intervals(order_strata, a, b)
    write(out/"comparison.json", {"primary":{"A":"rsi_off", "B":"joint_rsi"}, **reference,
          "identical_A_B_except_joint_rules":True, "cases":len(patients),
          "selection_sha256":digest(out/"selection.json"), "joint_selection_sha256":digest(out/"joint_selection.json"),
          "evidence_sha256":digest(EVIDENCE), "predictions_sha256":digest(dest), "groups":groups, "pooled":pooled,
          "explicit_skip_audit":skip_audit, "paired":differences})
    print({k:(r["exact_sets"], r["false_skip"]) for k,r in pooled["metrics"]["all"].items()}, flush=True)
