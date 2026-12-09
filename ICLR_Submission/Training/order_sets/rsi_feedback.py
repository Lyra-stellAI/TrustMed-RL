"""Create patient-out-of-fold base predictions for the order selector's improvement loop."""
import argparse
import hashlib
import json
import os
import random
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from decision_context import ClinicalHash, combine, digest
from experiment import SEED, labelled, read_json, write_json
from objective import set_loss
from tool_selector import CatalogTerms, PairHead


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "analysis/order_tools_history_gru_20261204"
PARENT = ROOT / "analysis/order_tools_decision_context_20261204/models/decision_context.pt"
OUT = ROOT / "analysis/order_tools_rsi_20261204"
FOLDS = 3
FOLD_EPOCHS = 5


@contextmanager
def run_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a+b") as f:
        if f.tell() == 0:
            f.write(b"\0")
            f.flush()
        f.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == "nt":
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f, fcntl.LOCK_UN)


def case_bucket(case, salt, n):
    return int.from_bytes(hashlib.sha256((salt+"|"+case).encode()).digest()[:8], "big") % n


def rows_for(data, group):
    file = read_json(data / "experiment_splits.json")["files"][group]
    with (data / file).open(encoding="utf-8") as f:
        return [{k:r[k] for k in ("row_id","pmcid","turn","prior_history","prior_workup","reasoning","target","complete")}
                for r in map(json.loads, f)]


def provenance(data, parent):
    files = read_json(data / "experiment_splits.json")["files"]
    return {"version":1, "parent_sha256":digest(parent), "catalog_sha256":digest(data / "tool_catalog.json"),
            "train_sha256":digest(data / files["train"]), "calibration_sha256":digest(data / files["calibration"]),
            "folds":FOLDS, "fold_epochs":FOLD_EPOCHS, "seed":SEED}


def load_parent(parent, data):
    ck = torch.load(parent, map_location="cpu", weights_only=True)
    cfg = ck["config"]
    if (cfg["input_format"] != "clinical_hash_v1" or cfg["encoder"] != "decision"
            or cfg["tools"] != read_json(data / "tool_catalog.json")
            or cfg["actions"] != [t["action"] for t in cfg["tools"]]):
        raise ValueError("The starting checkpoint must use the same context-aware decision model and catalog.")
    return ck


def base_inputs(rows, cfg):
    clinical = ClinicalHash(cfg["actions"], cfg["legacy_arguments"])
    fields, texts = clinical.transform(rows)
    q = combine(fields, cfg["context_weight"], cfg["context_weight"])
    return q, CatalogTerms(cfg["tools"], True).transform(texts), texts


@torch.inference_mode()
def logits(head, q, m, vectors, device, indices=None):
    head.eval()
    indices = np.arange(len(q)) if indices is None else indices
    return torch.cat([head(q[ids].to(device), vectors, m[ids].to(device)).cpu()
                      for ids in np.array_split(indices, max(1, (len(indices)+191)//192))])


def crossfit_logits(q, m, tools, y, complete, fold, device, *, epochs=FOLD_EPOCHS):
    """Score every row with its held-patient head. Only the labelled archive prefix fits a head."""
    n = len(y)
    if not (0 < n <= len(q) == len(m) == len(fold)) or len(complete) != n:
        raise ValueError("Mismatched archive and visited-state inputs for cross-fitting")
    if set(np.unique(fold[:n])) != set(range(FOLDS)) or not np.isin(fold, np.arange(FOLDS)).all():
        raise ValueError("Expected a registered patient fold on every row")
    oof = torch.empty(len(q), len(tools), dtype=y.dtype)
    for k in range(FOLDS):
        order = np.flatnonzero(fold[:n] != k).tolist()
        held = np.flatnonzero(fold == k)
        torch.manual_seed(SEED+k)
        rng = random.Random(SEED+k)
        net = PairHead(q.shape[1]).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=.0009, weight_decay=.01)
        for _ in range(epochs):
            rng.shuffle(order)
            for start in range(0, len(order), 128):
                idx = order[start:start+128]
                z = net(q[idx].to(device), tools, m[idx].to(device))
                loss = set_loss(z, y[idx].to(device), complete[idx].to(device))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
                opt.step()
        oof[held] = logits(net, q, m, tools, device, held)
        print(f"Patient fold {k} fitted on {len(order)} rows, held out {len(held)}", flush=True)
    if not torch.isfinite(oof).all():
        raise FloatingPointError("Nonfinite held-patient logits")
    return oof


def prepare(data, parent, out, device):
    key = provenance(data, parent)
    meta, cache = out / "feedback.json", out / "feedback.npz"
    if meta.exists():
        saved = read_json(meta)
        if key != saved["inputs"]:
            raise ValueError("This run belongs to a different checkpoint or dataset. Use a separate output directory.")
        if cache.is_file() and digest(cache) == saved["cache_sha256"]:
            return saved
    ck = load_parent(parent, data)
    cfg = ck["config"]
    if key["train_sha256"] != cfg["train_sha256"]:
        raise ValueError("Patient-out-of-fold feedback needs the training split recorded in the parent checkpoint.")
    train, cal = rows_for(data, "train"), rows_for(data, "calibration")
    assert {r["pmcid"] for r in train}.isdisjoint({r["pmcid"] for r in cal})
    fold = np.asarray([case_bucket(r["pmcid"], "rsi-training-v1", FOLDS) for r in train])
    tuning = np.asarray([case_bucket(r["pmcid"], "rsi-calibration-v1", 2) == 0 for r in cal])
    q, m, _ = base_inputs(train, cfg)
    y, c = labelled(train, cfg["actions"])
    tools = ck["tool_vectors"].to(device)
    oof = crossfit_logits(q, m, tools, y, c, fold, device)
    fold_stats = []
    for k in range(FOLDS):
        fit_ids, held = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        assert set(train[i]["pmcid"] for i in fit_ids).isdisjoint(train[i]["pmcid"] for i in held)
        fold_stats.append({"fold":k,"fit_rows":len(fit_ids),"held_rows":len(held),
                           "held_cases":len({train[i]["pmcid"] for i in held})})
        print("Out-of-fold feedback", fold_stats[-1], flush=True)
    del q, m
    q, m, _ = base_inputs(cal, cfg)
    net = PairHead(cfg["width"]).to(device)
    net.load_state_dict(ck["state_dict"])
    cal_logits = logits(net, q, m, tools, device)
    tmp = cache.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f, train=oof.numpy(), calibration=cal_logits.numpy(), fold=fold, tuning=tuning,
                            train_ids=[r["row_id"] for r in train], calibration_ids=[r["row_id"] for r in cal])
    tmp.replace(cache)
    result = {"inputs":key,"cache_sha256":digest(cache),"folds":fold_stats,
              "training_sources":dict(Counter("SFT" if r["row_id"].startswith("sft-") else "RL" for r in train)),
              "tuning_cases":len({r["pmcid"] for i,r in enumerate(cal) if tuning[i]}),
              "promotion_cases":len({r["pmcid"] for i,r in enumerate(cal) if not tuning[i]})}
    write_json(meta, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--parent", type=Path, default=PARENT)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with run_lock(args.out):
        prepare(args.data, args.parent, args.out, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
