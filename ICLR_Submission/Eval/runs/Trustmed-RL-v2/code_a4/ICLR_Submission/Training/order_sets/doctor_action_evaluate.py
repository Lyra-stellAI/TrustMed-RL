"""Paired top-three decisions and same-turn result verification on archived RL trajectories."""
import json
from collections import Counter

import numpy as np

from compare_doctor_action import OPTIONS, SELECTION, inputs, model_path
from compare_skip_choices import RESCUE, case_values, changes, intervals, measured
from decision_context import digest
from doctor_action_data import OUT
from doctor_action_model import CAP, MEDICAL, ActionFeatures, design, limit_orders, logits, posterior, selection
from evaluate_catalog_descriptions import STATE
from experiment import OrderSetAgent
from rlcd_refine_heads import load_pt
from skip_order_data import DATA, SKIP, read, records, write
from skip_order_evaluate import GROUPS
from skip_result_evidence import EVIDENCE


def labels(row, actions):
    return [actions[i] for i in np.flatnonzero(row)] or [SKIP]


def cohorts(y, tests, verbs, outcomes, predictions, signals):
    medical = np.isin(verbs, MEDICAL)
    subset = {k: v[medical] for k,v in outcomes.items()}
    family = ((verbs[medical, None] == MEDICAL[0]) & tests) | ((verbs[medical, None] == MEDICAL[1]) & ~tests)
    same_family_y = y[medical] & family
    tied_to_family = {k: v & family for k,v in subset.items()}
    report = {"all": {}, "order_proposals": {}, "dispatched_family": {}}
    if signals is not None:
        covered = signals[:, :, :2].any(2)
        report["proposal_agreement"] = {}
    for name, p in predictions.items():
        report["all"][name] = measured(p, y, tests, outcomes)
        report["order_proposals"][name] = measured(p[medical], y[medical], tests, subset)
        report["dispatched_family"][name] = measured(p[medical] & family, same_family_y, tests, tied_to_family)
        if signals is None:
            continue
        agreement = {}
        for typ, cols in (("tests", tests), ("exams", ~tests)):
            valid = same_family_y[:, cols]
            compatible = covered[medical][:, cols]
            hits = p[medical][:, cols]
            agreement[typ] = {k: {"target_items": int(m.sum()), "selected": int((hits & m).sum())}
                              for k,m in (("listed_or_compatible", valid & compatible),
                                          ("outside_listed_categories", valid & ~compatible))}
        report["proposal_agreement"][name] = agreement
    counts = y.sum(1)
    return {"metrics": report, "turns": len(y), "proposed_order_turns": int(medical.sum()),
            "raw_verbs": dict(Counter(verbs)), "Y_size": dict(sorted(Counter(counts.tolist()).items())),
            "Y_exceeds_three_turns": int((counts > CAP).sum()), "unavoidable_item_misses": int(np.maximum(counts-CAP, 0).sum()),
            "maximum_exact_sets_with_cap": int((counts <= CAP).sum()),
            "outside_proposed_family_Y": int(y[medical].sum()-same_family_y.sum())}


def evaluate():
    selection_record = read(SELECTION)
    assert digest(RESCUE) == selection_record["base_sha256"] and selection_record["cap"] == CAP
    ck = load_pt(RESCUE)
    assert digest(model_path("rescue")) == selection_record["capped_parent_sha256"]
    reference_agent = OrderSetAgent(model_path("rescue"), "cpu", clinical_catalog=True)
    heads, agents = {}, {}
    for mode in OPTIONS:
        assert digest(model_path(mode)) == selection_record["options"][mode]["checkpoint_sha256"]
        agents[mode] = OrderSetAgent(model_path(mode), "cpu", clinical_catalog=True)
        heads[mode] = agents[mode].tool_policy.intent.cfg["doctor_action_head"]
    encoder = ActionFeatures(ck["clinical_catalog"], heads["full"]["legacy_crosswalk"])
    ev = {r["row_id"]: r for r in records(EVIDENCE)}
    old = {r["row_id"]: r for r in records(RESCUE.parent/"validation_predictions.jsonl")}
    seen_ids = set()
    excluded = {s["pmcid"] for g in ("train", "calibration") for s in records(OUT/(g+"_actions.jsonl"))}
    patients_seen = set()
    totals = {k: [] for k in ("y", "verbs", "signals")}
    freq, pred_all, supp_all, strata = {}, {}, {}, []
    dest = OUT / "validation_predictions.jsonl"
    temp = dest.with_suffix(".part")
    with temp.open("w", encoding="utf8", newline="\n") as stream:
        for group in GROUPS:
            s = inputs(group, ck, encoder)
            ids = [r["row_id"] for r in s["rows"]]
            patients = set(s["patients"])
            assert patients.isdisjoint(excluded | patients_seen)
            assert len(set(ids)) == len(ids) and seen_ids.isdisjoint(ids)
            patients_seen |= patients
            seen_ids.update(ids)
            ctx, p, tests, y = s["context"], s["base"], s["tests"], s["y"]
            actions = s["actions"]
            unbounded = (p >= s["cuts"]) & ctx[0]
            for i,rid in enumerate(ids):
                assert set(labels(unbounded[i], actions)) == set(old[rid]["rsi"])
                assert set(labels(ctx[4][i], actions)) == set(old[rid]["rescue_only"])
                assert set(labels(y[i], actions)) == set(old[rid]["target"])
            preds = {"rsi": limit_orders(unbounded, p), "rescue": limit_orders(ctx[4], p)}
            scores = {"rsi": p, "rescue": p}
            for name, head in heads.items():
                off, x = design(p, s["verbs"], s["signals"], head["mode"])
                q = posterior(logits(off, x, head), head, tests)
                cuts = np.where(tests, head["test_cut"], head["exam_cut"]).astype(np.float32)
                preds[name], scores[name] = selection(q, cuts, ctx, head)
            states = [r for r in records(DATA/(group+".jsonl")) if r["complete"]]
            assert [r["row_id"] for r in states] == ids
            for name, agent in {"rescue": reference_agent, **agents}.items():
                picked = set(np.linspace(0, len(y)-1, 9, dtype=int))
                picked.update(np.flatnonzero((preds["rescue"] != preds[name]).any(1))[:5])
                picked.update(i for i,row in enumerate(s["rows"]) if row["pmcid"] == "PMC3366205" and row["turn"] == 10)
                for i in picked:
                    state = {k: states[i][k] for k in STATE}
                    got = agent.choose({**state, "doctor_action": s["rows"][i]["doctor_action"], "doctor_action_menu": "legacy"})
                    assert got["decision_actions"] == labels(preds[name][i], actions), (ids[i], name, got["decision_actions"])
            assert all(pred.sum(1).max() <= CAP and not (pred & ~ctx[7]).any() for pred in preds.values())
            outcomes = {k: np.array([[a in ev[rid][k] for a in actions] for rid in ids])
                        for k in ("returned_strict", "returned_category")}
            assert all(not (v & ~y).any() for v in outcomes.values())
            freq[group] = {"cases": len(patients), **cohorts(y, tests, s["verbs"], outcomes, preds, s["signals"])}
            strata.append({k: case_values(s["patients"], v, y, tests, outcomes["returned_strict"]) for k,v in preds.items()})
            for k in totals:
                totals[k].append(s[k])
            for k,v in preds.items():
                pred_all.setdefault(k, []).append(v)
            for k,v in outcomes.items():
                supp_all.setdefault(k, []).append(v)
            for i, entry in enumerate(s["rows"]):
                row = {**entry, "split": group, "raw_verb": s["verbs"][i], "Y": labels(y[i], actions),
                       "returned_strict": ev[ids[i]]["returned_strict"],
                       "compatible_candidates": [actions[j] for j in np.flatnonzero(s["signals"][i, :, :2].any(1))],
                       "predictions": {k: labels(m[i], actions) for k,m in preds.items()}}
                if row["pmcid"] == "PMC3366205" and row["turn"] == 10:
                    row["scores_on_Y"] = {k: {a: round(float(scores[k][i, actions.index(a)]), 6) for a in row["Y"]}
                                          for k in preds}
                    write(OUT/"example_state.json", {**{k: states[i][k] for k in STATE},
                          "doctor_action": row["doctor_action"], "doctor_action_menu": "legacy"})
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(group, len(patients), len(ids), "validated", flush=True)
    assert seen_ids == set(ev) == set(old)
    temp.replace(dest)
    totals = {k: np.concatenate(v) for k,v in totals.items()}
    pred = {k: np.concatenate(v) for k,v in pred_all.items()}
    support = {k: np.concatenate(v) for k,v in supp_all.items()}
    y = totals["y"]
    pairs = (("rescue", "no_action"), ("rescue", "verb"), ("rescue", "full"), ("no_action", "full"),
             ("verb", "full"), ("action_only", "full"), ("rescue", "full_if_empty"))
    paired = {a + " to " + b: {"changes": changes(pred[a], pred[b], y, tests, support["returned_strict"]),
              "case_paired_95ci_pp": intervals(strata, a, b)} for a,b in pairs}
    report = {"selection_sha256": digest(SELECTION), "evidence_sha256": digest(EVIDENCE), "predictions_sha256": digest(dest),
              "cases": len(patients_seen), "cap": CAP, "groups": freq, "paired": paired,
              "pooled": cohorts(y, tests, totals["verbs"], support, pred, totals["signals"])}
    write(OUT/"comparison.json", report)
    print({k: (m["exact_accuracy"], m["false_skip"]) for k,m in report["pooled"]["metrics"]["all"].items()}, flush=True)
