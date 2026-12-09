"""Count excess and missed orders and verified same-turn results for the frozen encoder trial."""
import csv
from collections import Counter, defaultdict

import numpy as np
import torch

from brier_action_original import intent_metrics
from brier_action_supervised import VALIDATION
from decision_context import digest
from embedding_evaluate import hash_predictions
from embedding_inputs import GUARD, OUT, REFITS, VectorInputs, load, rows_from
from embedding_train import CACHE, HEADS, ClinicalHead
from experiment import read_json, write_json
from rlcd_data import KEYS, ROOT, parent_path
from skip_order_data import SKIP, records
from tool_catalog import PE


AUDIT = ROOT / "analysis/order_tools_semantic_recovery_20261207/result_yield"
TURN_EVIDENCE = ROOT / "analysis/order_tools_all_models_20261207/turn_evidence.jsonl"
DEST = OUT / "result_yield"


def evidence_index():
    manifest = read_json(AUDIT / "summary.json")
    assert digest(AUDIT / "Y_items.csv") == manifest["Y_items_sha256"]
    assert digest(TURN_EVIDENCE) == manifest["prior_audit_sha256"]
    by_item = {}
    with (AUDIT / "Y_items.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["group"] in VALIDATION:
                key = (row["group"], row["row_id"], row["tool"])
                assert key not in by_item
                by_item[key] = row
    by_turn = {row["row_id"]: row for row in records(TURN_EVIDENCE)}
    assert len(by_turn) == manifest["verified_prior_audit_turns"]
    return by_item, by_turn


def frozen_predictions(split, data, text, inputs, reference):
    scores, _ = hash_predictions(split, data)
    for mode in REFITS:
        pack = load(CACHE / f"{mode}_{split}.pt")
        assert pack["ids"] == data["row_id"] and pack["patients"] == data["pmcid"]
        assert all(torch.equal(pack[k], data[k]) for k in ("y", "seen"))
        for arm in HEADS:
            head = ClinicalHead(mode, arm, inputs)
            chunks = []
            for start in range(0, len(text), 128):
                sl = slice(start, start + 128)
                chunks.append(head.scores({k: pack[k][sl] for k in KEYS}, text[sl]))
            scores[f"{mode}_{arm}"] = torch.cat(chunks).numpy()
    y, seen = data["y"].numpy(), data["seen"].numpy()
    n = reference["equal_orders"]
    predicted = {}
    for name, score in scores.items():
        assert score.shape == y.shape and np.isfinite(score).all()
        order = np.argsort(-np.where(seen, -np.inf, score).ravel(), kind="stable")
        select = np.zeros_like(y, dtype=bool)
        select.flat[order[:n]] = True
        assert not (select & seen).any()
        assert intent_metrics(y, select) == reference["matched"][name]
        predicted[name] = select
    assert predicted.keys() == reference["matched"].keys()
    return predicted


def join_outcomes(split, rows, y, actions, by_item, by_turn):
    returned, empty = np.zeros_like(y), np.zeros_like(y)
    statuses, checked = {}, set()
    for i, row in enumerate(rows):
        rid = row["row_id"]
        cols = np.flatnonzero(y[i])
        targets = {actions[j] for j in cols}
        assert targets == set(row["target"]) - {SKIP}
        origin = row["origin"]
        for j in cols:
            tool = actions[j]
            item = by_item[split, rid, tool]
            assert (item["pmcid"], int(item["turn"])) == (row["pmcid"], row["turn"])
            assert (item["source_file"], int(item["episode_line"])) == (origin["episode_file"], origin["episode_line"])
            assert item["family"] == ("exams" if tool.startswith(PE) else "tests")
            status = item["status"]
            statuses[i, j] = status
            returned[i, j] = item["same_turn_result"] == "1"
            empty[i, j] = item["explicit_unavailable"] == "1"
            assert returned[i, j] == (status == "returned_patient_result") == bool(item["same_turn_proof"])
            assert empty[i, j] == (status == "explicit_unavailable")
        if rid in by_turn:
            prior = by_turn[rid]
            assert (row["pmcid"], row["turn"], origin) == (prior["pmcid"], prior["turn"], prior["origin"])
            assert targets == set(prior["Y82"])
            assert {actions[j] for j in np.flatnonzero(returned[i])} == targets.intersection(prior["patient82"])
            checked.add(rid)
    assert len(statuses) == int(y.sum())
    return returned, empty, statuses, checked


def measures(y, selected, returned, empty):
    hits = selected & y
    tp = int(hits.sum())
    confirmed = int((selected & returned).sum())
    explicit_empty = int((selected & empty).sum())
    return Counter(orders=int(selected.sum()), targets=int(y.sum()), hits=tp,
                   extra=int(selected.sum()) - tp, missed=int(y.sum()) - tp,
                   returned_targets=int(returned.sum()), returned_hits=confirmed,
                   returned_missed=int(returned.sum()) - confirmed, explicitly_empty_hits=explicit_empty,
                   unconfirmed_hits=tp - confirmed - explicit_empty)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    reference = read_json(OUT / "intent.json")
    for name, sha in read_json(OUT / "frozen_models.json")["models"].items():
        assert digest(OUT / name) == sha
    by_item, by_turn = evidence_index()
    inputs = VectorInputs(None, load(parent_path()))
    actions = inputs.actions
    exam = np.array([a.startswith(PE) for a in actions])
    families = {"all": slice(None), "tests": ~exam, "exams": exam}
    result, pooled, cases = {}, defaultdict(lambda: defaultdict(Counter)), set()
    item_rows, verified = [], set()
    for split in VALIDATION:
        data = load(GUARD / "work" / f"{split}.pt")
        y = data["y"].numpy()
        assert y.dtype == bool and not (y & data["seen"].numpy()).any()
        rows = list(rows_from(split))
        assert [r["row_id"] for r in rows] == data["row_id"]
        assert [r["pmcid"] for r in rows] == data["pmcid"]
        assert len(set(data["row_id"])) == len(rows)
        split_cases = set(data["pmcid"])
        assert not (split_cases & cases)
        cases.update(split_cases)
        text = [inputs.legacy.clinical.clean.reasoning(row["reasoning"]).strip() for row in rows]
        predicted = frozen_predictions(split, data, text, inputs, reference[split])
        returned, empty, statuses, checked = join_outcomes(split, rows, y, actions, by_item, by_turn)
        verified.update(checked)
        report = {}
        for family, cols in families.items():
            report[family] = {}
            for name, select in predicted.items():
                counts = measures(y[:, cols], select[:, cols], returned[:, cols], empty[:, cols])
                report[family][name] = counts
                pooled[family][name].update(counts)
        result[split] = {"turns": len(rows), "patients": len(split_cases), "metrics": report}
        for i, j in zip(*np.nonzero(np.logical_or.reduce([y, *predicted.values()])), strict=True):
            row = rows[i]
            item_rows.append((split, row["row_id"], row["pmcid"], row["turn"], actions[j],
                              int(y[i, j]), statuses.get((i, j), ""),
                              *(int(select[i, j]) for select in predicted.values())))
        print(f"{split}: {y.sum()} audited Y, {returned.sum()} with same-turn results", flush=True)
    assert verified == set(by_turn)
    assert len(cases) == reference["pooled"]["patients"]
    for name, counts in pooled["all"].items():
        baseline = reference["pooled"]["matched"][name]
        assert (counts["hits"], counts["extra"], counts["missed"]) == (
            baseline["true_positives"], baseline["false_positives"], baseline["false_negatives"])
        assert counts == pooled["tests"][name] + pooled["exams"][name]
    result["pooled"] = {"patients": len(cases), "turns": sum(result[s]["turns"] for s in VALIDATION),
                        "verified_turns_in_second_index": len(verified), "metrics": pooled}
    DEST.mkdir(exist_ok=True)
    detail = DEST / "items.csv"
    tmp = detail.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "row_id", "pmcid", "turn", "tool", "Y", "Y_result_status", *predicted])
        writer.writerows(item_rows)
    tmp.replace(detail)
    write_json(DEST / "summary.json", result)


if __name__ == "__main__":
    main()
