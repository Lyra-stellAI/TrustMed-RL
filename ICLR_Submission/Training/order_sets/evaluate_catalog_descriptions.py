"""Compare test menus on the same completed RL validation turns using the frozen medium guard."""
import json

import numpy as np
import torch

from clinical_catalog import catalog_digest
from decision_context import digest
from experiment import OrderSetAgent
from rlcd_model import marginal
from rlcd_refinement import add_rules, calibrated, to_margin
from rsi_learning import PhraseIndex
from skip_order_data import DATA, OUT, ROOT, SKIP, records, write
from skip_order_evaluate import GROUPS
from skip_order_model import ledger_mask
from tool_catalog import PE
from tool_selector import WORDS


REPORT = ROOT / "analysis/order_tools_clinical_l3_20261206"
CHECKPOINT = OUT / "models/archived_medium_guard.pt"
STATE = ("turn", "prior_history", "prior_workup", "prior_orders", "reasoning")


@torch.inference_mode()
def select_batches(agent, states, seen, *, return_scores=False):
    scorer = agent.tool_policy.intent
    cfg = scorer.cfg
    selected = []
    for start in range(0, len(states), 96):
        chunk = states[start:start + 96]
        z, lp = scorer.net(scorer.encoder.batch(chunk))
        texts = [scorer.encoder.clinical.clean.reasoning(row["reasoning"]).strip() for row in chunk]
        margin = add_rules(to_margin(marginal(z, lp)), PhraseIndex(texts, scorer.vocabulary),
                           cfg["rules"], cfg["actions"])
        p = calibrated(margin, cfg["affine"]).numpy()
        p[[not WORDS.search(s.lower()) for s in texts]] = 0
        if return_scores:
            selected.append(p)
        else:
            selected.append((p >= cfg["threshold"]) & ~seen[start:start + len(chunk)])
    return np.concatenate(selected)


def summarize(pred, gold, tests):
    ordered, target = pred[:, tests], gold[:, tests]
    selected, hits, expected = int(ordered.sum()), int((ordered & target).sum()), int(target.sum())
    return {"turns": len(gold), "exact_sets": int((pred == gold).all(1).sum()),
            "exact_accuracy": float((pred == gold).all(1).mean()),
            "test_only_exact": float((ordered == target).all(1).mean()),
            "selected_tests": selected, "test_hits": hits, "test_target_count": expected,
            "test_precision": hits / selected, "test_recall": hits / expected,
            "extra_tests": selected - hits, "missed_tests": expected - hits,
            "selected_tests_and_exams": int(pred.sum()), "hits_tests_and_exams": int((pred & gold).sum()),
            "precision_tests_and_exams": float((pred & gold).sum() / pred.sum()),
            "skip_turns": int((~pred.any(1)).sum())}


def evaluate():
    torch.set_num_threads(3)
    REPORT.mkdir(exist_ok=True, parents=True)
    original = OrderSetAgent(CHECKPOINT, "cpu")
    full = OrderSetAgent(CHECKPOINT, "cpu", clinical_catalog=True)
    prose = OrderSetAgent(CHECKPOINT, "cpu", descriptions_only=True)
    agents = {"original": original, "clinical_l3": full, "descriptions_only": prose}
    cfg = prose.tool_policy.intent.cfg
    actions = cfg["actions"]
    tests = [not a.startswith(PE) for a in actions]
    assert all(a.tool_policy.intent.cfg["actions"] == actions and
               a.tool_policy.intent.cfg["threshold"] == cfg["threshold"] for a in agents.values())
    for old, new in zip(full.clinical_catalog, prose.clinical_catalog, strict=True):
        assert old["action"] == new["action"] and old["description"] == new["description"]
        if new["function"] == "order_tests":
            assert not new["examples"] and not new["aliases"]
        else:
            assert old == new
    report = {"checkpoint_sha256": digest(CHECKPOINT), "threshold": cfg["threshold"],
              "catalog_sha256": {k: catalog_digest(v.tool_policy.intent.catalog) for k,v in agents.items()},
              "definitions": {"exact_accuracy": "All 82 test and 21 examination selections match the turn target, including an empty set (Skip).",
                              "test_precision": "Selected test categories in Y divided by all selected test categories, summed over turns.",
                              "descriptions_only": "Exact L1/L2 name and unedited clinical scope, with empty example and alias lists. The patient inputs, exam catalog, learned RSI rules, weights, threshold and ledger are fixed."},
              "groups": {}}
    outcomes = {key: [] for key in agents}
    targets = []
    patients = set()
    dest = REPORT / "rl_category_description_predictions.jsonl"
    tmp = dest.with_suffix(".part")
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        for group in GROUPS:
            rows = [row for row in records(DATA / (group + ".jsonl")) if row["complete"]]
            cases = {row["pmcid"] for row in rows}
            assert patients.isdisjoint(cases)
            patients.update(cases)
            states = [{k: row[k] for k in STATE} for row in rows]
            seen = ledger_mask(states, actions).numpy()
            gold = np.array([[a in row["target"] for a in actions] for row in rows], dtype=bool)
            pred = {key: select_batches(agent, states, seen) for key, agent in agents.items()}
            result = {"cases": len(cases), "data_sha256": digest(DATA / (group + ".jsonl"))}
            for key, values in pred.items():
                assert not (seen & values).any()
                for i in (0, len(rows)//3, len(rows)//2, len(rows)-1):
                    expected = [a for a, on in zip(actions, values[i]) if on] or [SKIP]
                    assert agents[key].choose(states[i])["decision_actions"] == expected
                result[key] = summarize(values, gold, tests)
                outcomes[key].append(values)
            for i, row in enumerate(rows):
                item = {k: row[k] for k in ("row_id", "pmcid", "turn", "target")}
                item.update({key: [a for a, on in zip(actions, values[i]) if on] or [SKIP]
                             for key, values in pred.items()})
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
            targets.append(gold)
            report["groups"][group] = result
            print(group, result["descriptions_only"], flush=True)
    report["pooled"] = {key: summarize(np.concatenate(arrays), np.concatenate(targets), tests)
                        for key, arrays in outcomes.items()}
    report["cases"] = len(patients)
    tmp.replace(dest)
    write(REPORT / "rl_category_description_ablation.json", report)
    print("pooled", report["pooled"], flush=True)


if __name__ == "__main__":
    evaluate()
