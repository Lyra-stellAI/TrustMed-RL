"""Fit the legacy 2,048-dimensional decision model with history, previous results and reasoning."""
import hashlib
import time
from functools import lru_cache

import numpy as np
import torch

from context_inputs import ClinicalText, state_events
from experiment import SEED, dataset, evaluate, labelled, read_json, write_json
from tool_catalog import tool_text
from tool_selector import CatalogTerms, PairHead, WORDS, encode, predict_scores, signed_bag, train_head


CONTEXT_WEIGHTS = (.15, .35, .65)


@lru_cache(maxsize=8192)
def event_vector(kind, text):
    # The prefix distinguishes an already observed finding from a new request with the same name.
    counts = signed_bag(WORDS.findall(text.lower()), ("history|", "workup|")[kind])
    return (counts / max(1., np.linalg.norm(counts))).astype(np.float32)


class ClinicalHash:
    def __init__(self, actions, legacy=None):
        self.clean = ClinicalText(actions, legacy)

    def transform(self, rows):
        fields = [np.zeros((len(rows), 2048), dtype=np.float32) for _ in range(2)]
        texts = []
        for i, row in enumerate(rows):
            reasoning, events = state_events(row, self.clean)
            texts.append(reasoning)
            for kind, text in events:
                fields[kind][i] += event_vector(kind, text)
        for field in fields:
            norms = np.linalg.norm(field, axis=1, keepdims=True)
            field /= np.where(norms > 0, norms, 1.)
        return (encode(texts, "decision", "cpu"), *(torch.from_numpy(v) for v in fields)), texts


def combine(parts, history_weight, workup_weight):
    reasoning, history, workup = parts
    out = reasoning
    if history_weight:
        out = out + history_weight * history
    if workup_weight:
        out = out + workup_weight * workup
    return out


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fit(root, out, device, baseline_checkpoint=None):
    start = time.monotonic()
    manifest = read_json(root / "experiment_splits.json")
    if manifest["case_input"] != ["prior_history", "prior_workup", "reasoning"]:
        raise ValueError("decision_context needs rows with prior_history, prior_workup and reasoning")
    catalog = read_json(root / "tool_catalog.json")
    actions = [t["action"] for t in catalog]
    clinical, terms = ClinicalHash(actions), CatalogTerms(catalog, True)
    tools = encode([tool_text(t) for t in catalog], "decision", device)
    groups = dataset(root)
    parts, matches, targets, ids = {}, {}, {}, {}
    for g, rows in groups.items():
        parts[g], texts = clinical.transform(rows)
        matches[g] = terms.transform(texts)
        targets[g] = labelled(rows, actions)
        ids[g] = [r["row_id"] for r in rows]
        groups[g] = None
        print("Encoded", g, len(rows), flush=True)
    del groups, rows
    out.mkdir(exist_ok=True, parents=True)
    training_hash = digest(root / manifest["files"]["train"])
    metric = {"arm":"decision_context", "train_sha256":training_hash,
              "catalog_sha256":digest(root / "tool_catalog.json"),
              "sets":{g:len(v) for g,v in ids.items()}, "seed":SEED, "torch":str(torch.__version__),
              "device":torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU",
              "calibration_trials":{}, "evaluation":{}}
    # All fits use the identical legacy trainer. Only select the context weight and epoch on calibration.
    core = ("train", "calibration")
    selected_score = -1.
    for weight in (0., *CONTEXT_WEIGHTS):
        print("Training with history and workup weight", weight, flush=True)
        x = {g:combine(parts[g], weight, weight) for g in core}
        model, state, threshold, history = train_head(x, matches, tools, targets, device, actions)
        chosen = max(history, key=lambda e:e["calibration_f1"])
        score = chosen["calibration_f1"]
        metric["calibration_trials"][str(weight)] = {"selected_epoch":chosen["epoch"], "threshold":threshold,
                                                       "best_f1":score, "history":history}
        if weight == 0:
            control_model, control_cut = model, threshold
        elif score > selected_score:
            selected_score, selected_weight = score, weight
            selected_model, selected_state, selected_cut = model, state, threshold
    metric["context_weight"] = selected_weight
    metric["thresholds"] = {"context":selected_cut, "reasoning_refit":control_cut}
    metric["parameters"] = sum(p.numel() for p in selected_model.parameters())
    cfg = {"mode":"reasoning_tools", "arm":"decision_context", "encoder":"decision", "width":2048,
           "input_format":"clinical_hash_v1", "actions":actions, "tools":catalog,
           "context_weight":selected_weight, "threshold":selected_cut, "seed":SEED, "train_sha256":training_hash,
           "trainable_parameters":metric["parameters"], "legacy_arguments":clinical.clean.reasoning.legacy}
    torch.save({"config":cfg, "state_dict":selected_state, "tool_vectors":tools.cpu()}, out / "decision_context.pt")
    arms = {"reasoning_refit":(control_model, 0., 0., control_cut),
            "context":(selected_model, selected_weight, selected_weight, selected_cut),
            "without_history":(selected_model, 0., selected_weight, selected_cut),
            "without_workup":(selected_model, selected_weight, 0., selected_cut)}
    if baseline_checkpoint:
        ck = torch.load(baseline_checkpoint, map_location="cpu", weights_only=True)
        orig = ck["config"]
        if (orig["arm"] != "decision" or orig["input_format"] != "prose_only_v1" or orig["tools"] != catalog
                or orig["actions"] != actions or orig["width"] != 2048 or not torch.equal(tools, ck["tool_vectors"])):
            raise ValueError("The archived control must use the same legacy model and described tool menu")
        baseline = PairHead(2048).to(device)
        baseline.load_state_dict(ck["state_dict"])
        arms["archived_reasoning"] = baseline, 0., 0., orig["threshold"]
        metric["thresholds"]["archived_reasoning"] = orig["threshold"]
        metric["archived_checkpoint_sha256"] = digest(baseline_checkpoint)
    probabilities = {g+"_ids":np.asarray(v) for g,v in ids.items() if g != "train"}
    t = tools.to(device)
    for arm, (net, hw, ww, cut) in arms.items():
        metric["evaluation"][arm] = {}
        for g, vectors in parts.items():
            if g == "train":
                continue
            pp = predict_scores(net, combine(vectors, hw, ww), t, matches[g], device)
            probabilities[arm+"_"+g] = pp.numpy()
            metric["evaluation"][arm][g] = evaluate(pp, *targets[g], cut, actions)
    np.savez_compressed(out / "decision_context_scores.npz", **probabilities)
    metric["elapsed_seconds"] = round(time.monotonic()-start, 2)
    write_json(out / "decision_context_metrics.json", metric)
    print("Selected weight", selected_weight, "threshold", selected_cut, "elapsed", metric["elapsed_seconds"], flush=True)
