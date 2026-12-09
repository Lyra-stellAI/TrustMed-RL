"""Fit the original PairHead, six-view RLCD/RSI, BCE, and BCE+Brier with new text vectors."""
import argparse
import gc
import hashlib
import itertools
import random
from pathlib import Path

import numpy as np
import torch

from brier_action_supervised import ToolReadout, probabilities, train_head
from decision_context import combine, digest
from embedding_inputs import GUARD, MODES, OUT, REFITS, MedicalVectors, VectorInputs, joined, load, rows_from
from experiment import labelled, read_json, write_json
from objective import set_loss
from rlcd_data import DATA, KEYS, OUT as ORIGINAL, parent_path, save_pt
from rlcd_model import EvidenceEncoder, affine, marginal
from rlcd_refinement import add_rules, calibrated, selector, to_margin
from rlcd_rsi import development_partitions, improve
from rlcd_train import PROTOCOL as RL_PROTOCOL, budget_cut, cpu_state, fit, fit_affine, predict
from rsi_feedback import FOLDS, SEED, case_bucket, crossfit_logits, logits, run_lock
from rsi_learning import PhraseIndex
from tool_selector import PairHead


SPLITS = ("train", "calibration", "rl_validation", "rl_validation_extended")
HEADS = ("original", "bce", "bce_brier")
CACHE = OUT / "features"
PARENT_EPOCHS = 5  # The selected parent of the three archived hash models used this epoch.


def batches(items, n=128):
    iterator = iter(items)
    while chunk := list(itertools.islice(iterator, n)):
        yield chunk


def id_digest(ids):
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def prepare_pairs(encoder, spec, split, lexical=False):
    receipt = CACHE / (f"{split}_lexical.json" if lexical else f"{split}.json")
    if receipt.exists():
        metadata = read_json(receipt)
        assert metadata["source"] == spec["sources"][split]["sha256"] and metadata["count"] == spec["sources"][split]["rows"]
        return
    count = spec["sources"][split]["rows"]
    dims = {"hash": (count, 2048), "match": (count, 103, 3)} if lexical else {"semantic": (count, 768)}
    files = {k: CACHE / f"{split}_{k}.npy" for k in dims}
    arrays = {k: np.lib.format.open_memmap(path, "w+", dtype="uint8" if k == "match" else "float32", shape=dims[k])
              for k, path in files.items()}
    ids, offset = [], 0
    for rows in batches(rows_from(split)):
        if lexical:
            parts, text = encoder.clinical.transform(rows)
            w = encoder.cfg["context_weight"]
            block = {"hash": combine(parts, w, w), "match": encoder.terms.transform(text)}
        else:
            block = {"semantic": encoder.semantic_queries(rows)}
        for k, x in block.items():
            arrays[k][offset:offset+len(rows)] = x.numpy()
        ids.extend(r["row_id"] for r in rows)
        offset += len(rows)
    assert offset == count and len(set(ids)) == count
    if not lexical:
        assert id_digest(ids) == read_json(CACHE / f"{split}_lexical.json")["ids"]
    for value in arrays.values():
        value.flush()
    write_json(receipt, {"source": spec["sources"][split]["sha256"], "count": count, "ids": id_digest(ids),
                         "arrays": {k: digest(path) for k, path in files.items()}})
    print("Pair inputs cached", list(dims), split, count, flush=True)


def read_pair(split, mode, device):
    def tensor(suffix):
        return torch.from_numpy(np.load(CACHE / f"{split}_{suffix}.npy", mmap_mode="c")).to(device)
    if mode == "hash_refit":
        return tensor("hash"), tensor("match")
    s = tensor("semantic")
    q = s if mode == "semantic" else joined(tensor("hash"), s, mode)
    return q, tensor("match")


def parent_models(inp, mode, device):
    path = OUT / mode / "pairhead.pt"
    rawfile = CACHE / f"{mode}_logits.pt"
    if path.exists() and rawfile.exists():
        return
    actions, tools = inp.actions, inp.tools_for(mode).to(device)
    metadata = [{k: r[k] for k in ("row_id", "pmcid", "target", "complete")} for r in rows_from("train")]
    assert id_digest([r["row_id"] for r in metadata]) == read_json(CACHE / "train_lexical.json")["ids"]
    y, complete = labelled(metadata, actions)
    folds = np.array([case_bucket(r["pmcid"], "rsi-training-v1", FOLDS) for r in metadata])
    q, m = read_pair("train", mode, device)
    print("Fitting held-patient PairHeads", mode, flush=True)
    oof = crossfit_logits(q, m, tools, y, complete, folds, device, epochs=PARENT_EPOCHS)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    net = PairHead(q.shape[1]).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0009, weight_decay=.01)
    order = list(range(len(q)))
    for _ in range(PARENT_EPOCHS):
        rng.shuffle(order)
        for start in range(0, len(order), 128):
            ids = order[start:start+128]
            loss = set_loss(net(q[ids], tools, m[ids]), y[ids].to(device), complete[ids].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
            optimizer.step()
    width = q.shape[1]
    del q, m, optimizer
    raw = {"train": oof}
    for split in SPLITS[1:]:
        q, m = read_pair(split, mode, device)
        raw[split] = logits(net, q, m, tools, device)
    assert all(torch.isfinite(t).all() for t in raw.values())
    save_pt(rawfile, raw)
    save_pt(path, {"state": cpu_state(net), "width": width, "actions": actions, "pair_epochs": PARENT_EPOCHS,
                   "mode": mode, "context_weight": inp.legacy.cfg["context_weight"],
                   "oof_folds": FOLDS, "raw_sha256": digest(rawfile), "seed": SEED})
    print("Froze PairHead", mode, width, flush=True)


def downstream_inputs(inp, mode, raw, split):
    path = CACHE / f"{mode}_{split}.pt"
    if path.exists():
        return
    ids, kept, offset = [], [], 0
    chunks = {k: [] for k in KEYS}
    for rows in batches(rows_from(split)):
        subset = [i for i, r in enumerate(rows) if r["complete"]]
        if subset:
            active = [rows[i] for i in subset]
            feat = inp.features(active, raw[[offset+i for i in subset]].numpy(), mode)
            for k in KEYS:
                chunks[k].append(feat[k])
            kept.extend(r["row_id"] for r in active)
        ids.extend(r["row_id"] for r in rows)
        offset += len(rows)
    assert len(raw) == offset and id_digest(ids) == read_json(CACHE / f"{split}_lexical.json")["ids"]
    pack = {k: torch.cat(values) for k, values in chunks.items()}
    if split in ("train", "calibration"):
        source = load(ORIGINAL / f"prepared_{split}.pt")
        pack["y"] = source["y"]
        assert len(kept) == len(source["y"])
        if split == "calibration":
            pack.update(prob_fit=source["prob_fit"], cut_fit=source["cut_fit"])
    else:
        source = load(GUARD / "work" / f"{split}.pt")
        assert source["row_id"] == kept
        pack.update(y=source["y"], seen=source["seen"], patients=source["pmcid"])
    pack["ids"] = kept
    save_pt(path, pack)
    print("Evidence inputs ready", mode, split, len(kept), flush=True)


def readout_heads(mode, train, cal, device, budget):
    for arm, weight in (("bce", 0.), ("bce_brier", .5)):
        dest = OUT / mode / f"{arm}.pt"
        if dest.exists():
            continue
        torch.manual_seed(41)
        net, history = train_head(ToolReadout(103).to(device), train["common"].to(device),
                                  train["y"].float().to(device), 41, weight)
        p = probabilities(net, cal["common"], device)
        cf, ct = cal["prob_fit"], cal["cut_fit"]
        transform = fit_affine(p[cf], cal["y"][cf])
        cut = budget_cut(affine(p[ct], **transform), cal["y"][ct], budget["orders_cap"], budget["extra_orders_cap"])
        save_pt(dest, {"weights": cpu_state(net), "affine": transform, "threshold": cut["threshold"],
                       "num_tools": 103, "arm": arm, "mode": mode, "training_loss": history, "seed": 41})
        print("Froze", mode, arm, "cut", cut["threshold"], flush=True)


def medium_head(mode, inputs, train, cal, device, budget):
    dest = OUT / mode / "original.pt"
    if dest.exists():
        return
    torch.manual_seed(73)
    net = selector("medium", 103).to(device)
    tensor = {k: train[k].to(device) for k in (*KEYS, "y")}
    logs = {"stage1": fit(net, tensor, "stage1", 73, RL_PROTOCOL["warmup_epochs"]),
            "rlcd": fit(net, tensor, "rlcd", 10073, RL_PROTOCOL["continuation_epochs"])}
    margins = {"train": predict(net, tensor, device)[0], "cal": predict(net, cal, device)[0]}
    del tensor
    def texts_and_labels(split, data):
        records = []
        for row in rows_from(split):
            if row["complete"]:
                records.append({**{k: row[k] for k in ("row_id", "pmcid", "target", "complete", "reasoning")},
                                "source": row["origin"]["source"]})
        assert data["ids"] == [r["row_id"] for r in records]
        assert torch.equal(data["y"], labelled(records, inputs.actions)[0].bool())
        return records
    tr, ca = texts_and_labels("train", train), texts_and_labels("calibration", cal)
    clean = inputs.legacy.clinical.clean
    trix = PhraseIndex([clean.reasoning(r["reasoning"]).strip() for r in tr])
    caix = PhraseIndex([clean.reasoning(r["reasoning"]).strip() for r in ca], set(trix.terms))
    groups = development_partitions(ca, cal)
    folds = np.array([case_bucket(r["pmcid"], "rlcd-rsi-affine-1", 3) for r in ca])
    cases = [r["pmcid"] for r in tr]
    discovery = np.array([case_bucket(s,"rlcd-rsi-discovery-1",3) != 0 for s in cases])
    _, ids = np.unique(cases, return_inverse=True)
    _, finish, rules, rounds = improve(margins, tr, train["y"].numpy(), cal["y"].float(), (trix,caix),
                                       discovery, ids, inputs.actions, groups, folds, budget)
    save_pt(dest, {"weights": cpu_state(net), "affine": finish["affine"], "threshold": finish["threshold"],
                   "rules": rules, "arm": "original", "mode": mode, "seed": 73, "num_tools": 103,
                   "logs": logs, "rsi_accepted": [r["accepted"] for r in rounds]})
    print("Froze", mode, "six-view RLCD/RSI", len(rules), "rules", flush=True)


class ClinicalHead:
    def __init__(self, mode, arm, inp):
        self.arm, self.inp = arm, inp
        ck = load(OUT / mode / f"{arm}.pt")
        assert ck["arm"] == arm and ck["mode"] == mode
        self.net = selector("medium", 103) if arm == "original" else ToolReadout(103)
        self.net.load_state_dict(ck["weights"])
        self.net.eval()
        self.rules = ck.get("rules", [])
        self.vocab = {r["term"] for r in self.rules}
        self.affine, self.threshold = ck["affine"], ck["threshold"]

    @torch.inference_mode()
    def scores(self, features, reasoning):
        if self.arm == "original":
            z, lp = self.net(features)
            margin = to_margin(marginal(z, lp))
            if self.rules:
                ix = PhraseIndex(reasoning, self.vocab)
                margin = add_rules(margin, ix, self.rules, self.inp.actions)
            return calibrated(margin, self.affine)
        raw = self.net(features["common"]).sigmoid()
        return affine(raw, **self.affine)


def run(lexical_only=False, hash_control=False):
    spec = read_json(OUT / "input_protocol.json")
    assert digest(parent_path()) == spec["parent_sha256"]
    CACHE.mkdir(exist_ok=True)
    if lexical_only:
        encoder = EvidenceEncoder(load(parent_path()))
        for split in SPLITS:
            prepare_pairs(encoder, spec, split, lexical=True)
        return
    inp = VectorInputs(None if hash_control else MedicalVectors(), load(parent_path()))
    source_hashes = {f.name: digest(f) for f in (Path(__file__), Path(__file__).with_name("embedding_inputs.py"))}
    settings = {"embedding_protocol": digest(OUT / "input_protocol.json"), "representations": list(REFITS),
                "input_widths": [2048, 768, 2816], "downstream_seeds": {"original": 73, "bce": 41, "bce_brier": 41},
                "parent_seed": SEED, "parent_epochs": PARENT_EPOCHS, "patient_folds": FOLDS,
                "upstream_rsi": "frozen 280-rule hash-parent policy, applied to representation-specific PairHead logits",
                "downstream_rsi": "refit with the original development acceptance criteria",
                "code_sha256": source_hashes}
    path = OUT / "training_protocol.json"
    if path.exists() and settings != read_json(path):
        raise ValueError("Different training settings in this directory")
    write_json(path, settings)
    for split in SPLITS:
        prepare_pairs(inp.legacy, spec, split, lexical=True)
        if not hash_control:
            prepare_pairs(inp, spec, split)
    device = torch.device("cuda")
    budget = read_json(ORIGINAL / "selection.json")["threshold_fit"]
    for mode in (("hash_refit",) if hash_control else MODES):
        (OUT / mode).mkdir(exist_ok=True)
        parent_models(inp, mode, device)
        raw = load(CACHE / f"{mode}_logits.pt")
        for split in SPLITS:
            downstream_inputs(inp, mode, raw[split], split)
        del raw
        train, cal = [load(CACHE / f"{mode}_{s}.pt") for s in SPLITS[:2]]
        readout_heads(mode, train, cal, device, budget)
        medium_head(mode, inp, train, cal, device, budget)
        del train, cal
        gc.collect()
    if not hash_control:
        files = {f"{mode}/{name}.pt": digest(OUT / mode / f"{name}.pt")
                 for mode in REFITS for name in ("pairhead", *HEADS)}
        write_json(OUT / "frozen_models.json", {"models": files, "training_protocol": digest(path)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--lexical-only", action="store_true")
    cli.add_argument("--hash-control", action="store_true")
    arg = cli.parse_args()
    torch.set_num_threads(2)
    with run_lock(OUT / ("hash_refit" if arg.hash_control else "training")):
        run(lexical_only=arg.lexical_only, hash_control=arg.hash_control)
